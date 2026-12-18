# -*- coding: utf-8 -*-
"""동시 이동용 들고 가는 길 계획기 (2026-12-16, 하드웨어 없음, 실물 미시험).

    python3 route_plan.py <scene_*.json ...> [--json 결과.json] [--commands]

전제: 들어 올린 뒤 상자 위까지 옮기는 수평 구간은 8 mm 경유점마다 1~6번을 write6 으로 함께 보낸다(pick_yolo --smooth 방식,
경유점마다 읽어 확인). 그래서 끝 궤적이 경유점 직선과 맞고(motion_compare: 0.2 mm 안), 맵에서 검사한 통로를 그대로 지난다.

흐름 (물체마다)
 1. 후보 길: 곧장, 그리고 1번 축 기준 반지름 r 로 먼저 옮겨 r 에서 돌아간 뒤 상자로 가는 길(r: carry.radii_mm + 시작 반지름).
    기존 grip_plan.plan_carry 의 "안쪽 먼저" 를 모든 반지름으로 일반화한 것.
 2. 후보마다 이동 높이 후보: 발자국 안 실측·모델 셀 꼭대기 기준(need_solid), 팔 스캔만 찍은 셀까지 넘는 높이(need_weak), 그림자까지 넘는 높이(need_cons).
    각각 물체값 safe 이상.
 3. (길, 높이) 마다: 닿는지(pick_yolo.reachable), 8 mm 경유점 IK(pick_yolo.segment, 들어올리기·수평·내려가기), 동시 이동 끝 궤적로 든 물체 원기둥 쓸기,
    팔 링크(어깨-팔꿈치-손목-끝)를 반지름 LINK_R 캡슐로 보고 맵과 겹치는 셀, 걸리는 시간(관절 최대 변화 / 20°/s, 경유점 최소 0.25 s).
 4. 점수 = 시간 + W_WEAK x 팔만 찍은 셀 + W_SHADOW x 그림자 셀. 실측·모델 셀에 닿거나 링크가 닿으면 탈락. 가장 낮은 점수를 고른다.
 5. 고른 길을 write6 명령 목록 [서보 6개, ms] 과 pick_yolo.plan_path 꼴 단계로 낸다 (execute_smooth 로 실행 가능).
팔·카메라를 쓰지 않는다. vla_agent·l2_sort_v2·calib 는 import 만 한다.
"""
from __future__ import print_function
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import carry_check                                   # noqa: E402  (sys.path·빈 모듈 설정 포함)
import map_scene                                     # noqa: E402
import build_map                                     # noqa: E402
from voxel_map import OCC, PRIOR                     # noqa: E402
from calib_bridge import mat_to_base, base_to_mat    # noqa: E402

C, SB = carry_check.C, carry_check.SB
VIA_MM = 8.0            # 경유점 간격 (pick_yolo.SEG_STEP 과 같음)
LINK_R = 20.0           # 팔 링크를 둘러싼 캡슐 반지름 mm (링크 굵기 + 여유)
LINK_SKIP_TIP = 40.0    # 끝에서 이만큼은 링크 검사에서 뺀다 (그리퍼가 든 물체 자리)
MIN_MS = 250            # 경유점 하나의 최소 이동 시간 (pick_yolo.SMOOTH_MIN_MS)
JOINT_JUMP = 8.0        # 경유점 사이 관절 변화가 이 값을 넘으면 "뛰는 경유점" 으로 센다 (동시 이동에선 끝 궤적은 유지되지만 속도가 빨라짐)
W_WEAK = 0.2            # 점수: 팔 스캔만 찍은 셀 하나 = 0.2 s (임시값)
W_SHADOW = 0.005        # 점수: 그림자 셀 하나 = 0.005 s (임시값, 1000 셀 = 5 s)
SAMPLES = 4             # 동시 이동 궤적 표본 수 (경유점 사이)
LINK_RAISE = 20.0       # 링크만 닿을 때 이동 높이를 올려 다시 보는 간격 mm
FLOOR_SKIP_MM = 10.0    # 쓸기에서 이 높이 아래 셀은 보지 않는다 (바닥 점 잡음·모델의 바닥층; stereo_bridge obstacle_mm 과 같음). 매트에 내려놓는 길(task_plan)에서만 영향


# ------------------------------------------------------------ 길 후보
def polar_track(p0, p1, step=VIA_MM):
    """pick_yolo.segment 와 같은 반지름·방향각 보간. p0 제외, p1 포함."""
    r0, r1 = math.hypot(*p0), math.hypot(*p1)
    a0, a1 = math.atan2(p0[1], p0[0]), math.atan2(p1[1], p1[0])
    d = math.sqrt((r1 - r0) ** 2 + (0.5 * (r0 + r1) * (a1 - a0)) ** 2)
    n = max(1, int(math.ceil(d / step)))
    return [((r0 + (r1 - r0) * k / n) * math.cos(a0 + (a1 - a0) * k / n), (r0 + (r1 - r0) * k / n) * math.sin(a0 + (a1 - a0) * k / n)) for k in range(1, n + 1)]


def candidates(start, dst, radii):
    """[(이름, [경유점 (로봇 좌표)...])]: 곧장, 반지름 r 로 당기거나 밀어 r 에서 돌아감."""
    a0, a1 = math.atan2(start[1], start[0]), math.atan2(dst[1], dst[0])
    out = [("곧장", [start, dst])]
    rs = sorted(set([float(v) for v in radii] + [round(math.hypot(*start))]))
    for r in rs:
        v0, v1 = (r * math.cos(a0), r * math.sin(a0)), (r * math.cos(a1), r * math.sin(a1))
        out.append(("반지름 %.0f" % r, [start, v0, v1, dst]))
    return out


# ------------------------------------------------------------ 맵 검사
def column_tops(vm, m):
    """발자국 m(ny,nx) 안에서 실측(팔만 제외)·모델, 팔만, 그림자 셀의 꼭대기 높이."""
    st = vm.state
    shadow, _, _ = vm.shadow_mask()
    zt = vm.z_top()
    strong = (((st == OCC) & ~vm.weak_mask) | (st == PRIOR) | wall_mask(vm))[:, m]      # 상자 벽도 넘어야 할 장애물
    weak = vm.weak_mask[:, m]
    sh = shadow[:, m]

    def top(a):
        if not a.any():
            return 0.0
        return float(zt[np.nonzero(a.any(axis=1))[0].max()])
    return top(strong), top(weak), top(sh)


def sweep_cells(vm, pts_base, radius, z_off_bottom, h, exclude, exclude_mask=None):
    """끝 위치 표본마다 든 물체 원기둥이 차지하는 셀을 모아 상태별로 센다 (motion_compare.sweep_traj 와 같음)."""
    swept = np.zeros(vm.shape(), bool)
    for x, y, z in pts_base:
        X, Y = base_to_mat(x, y)
        m = vm.footprint([(X, Y)], radius, exclude, exclude_mask)
        zb, zt = z - z_off_bottom - 5.0, z - z_off_bottom + h
        iz0 = max(int(math.ceil((FLOOR_SKIP_MM - vm.z0) / vm.cell)), int(math.floor((zb - vm.z0) / vm.cell)))
        iz1 = min(vm.nz, int(math.ceil((zt - vm.z0) / vm.cell)))
        if iz1 > iz0:
            swept[iz0:iz1][:, m] = True
    return count_states(vm, swept)


def wall_mask(vm, cfg=None):
    """상자 벽이 차지하는 셀 (nz, ny, nx). 벽은 점군 맵에 없다(작업 영역 밖이라 모델로 채우지 않는다): 설정의 상자 자리·크기(pick_yolo.BOX,
    stereo_bridge.box_geom)로 격자 안에 들어오는 부분만 채운다 (왼쪽·오른쪽 상자의 매트 쪽 벽과 옆벽 일부). 한 번 만들어 vm 에 붙여 둔다.
    2026-12-17 기구학 재생(play_plan)에서 찾은 문제: 작은 물체의 이동 높이 80 은 든 물체 바닥(60)이 벽 꼭대기(60)에 닿고, 격자 길은 벽보다 낮게 넘어갔다."""
    m = getattr(vm, "_wall_mask", None)
    if m is not None:
        return m
    cfg = cfg or carry_check.load_cfg()
    P = C.load_pick()
    g = SB.box_geom(cfg)
    ix, iy, t, wh = float(g["inner"][0]), float(g["inner"][1]), float(g["wall_t"]), float(g["wall_h"])
    xs, ys = vm.centers_xy()
    X, Y = np.meshgrid(xs, ys)
    cols = np.zeros((vm.ny, vm.nx), bool)
    for iy_ in range(vm.ny):
        for ix_ in range(vm.nx):
            x, y = mat_to_base(X[iy_, ix_], Y[iy_, ix_])
            for side in ("left", "right"):
                c = P.BOX.get(side)
                if c is None:
                    continue
                dx, dy = abs(x - c[0]), abs(y - c[1])
                # 벽 띠: 안쪽 반 크기 ~ 바깥 반 크기 사이에 셀 가운데가 드는 열 (벽 두께 5 mm = 한 셀)
                if dx <= ix / 2 + t and dy <= iy / 2 + t and (dx >= ix / 2 or dy >= iy / 2):
                    cols[iy_, ix_] = True
    m = np.zeros(vm.shape(), bool)
    iz1 = min(vm.nz, int(math.ceil((wh - vm.z0) / vm.cell)))
    m[:iz1][:, cols] = True
    vm._wall_mask = m
    return m


def count_states(vm, mask):
    st = vm.state
    shadow, _, _ = vm.shadow_mask()
    return {"cells": int(mask.sum()), "occ": int((mask & (st == OCC) & ~vm.weak_mask).sum()), "weak": int((mask & vm.weak_mask).sum()),
            "prior": int((mask & (st == PRIOR)).sum()), "shadow": int((mask & shadow).sum()), "wall": int((mask & wall_mask(vm)).sum())}


def link_points(P, s6, step=10.0):
    """서보 자세의 팔 링크(어깨→팔꿈치→손목→끝) 위 점들 (로봇 좌표). 끝에서 LINK_SKIP_TIP 은 뺀다."""
    K = P.K
    q = K.servo_to_q(list(s6[:5]))
    T = K.rot_z(q[0]) @ K.trans(0, 0, K.H)
    p1 = T[:3, 3].copy()
    T = T @ K.rot_y(q[1]) @ K.trans(0, 0, K.L2)
    p2 = T[:3, 3].copy()
    T = T @ K.rot_y(q[2]) @ K.trans(0, 0, K.L3)
    p3 = T[:3, 3].copy()
    T = T @ K.rot_y(q[3]) @ K.rot_z(q[4]) @ K.trans(K.D4, 0, K.L4)
    p4 = T[:3, 3].copy()
    pts = []
    for a, b, cut in ((p1, p2, 0.0), (p2, p3, 0.0), (p3, p4, LINK_SKIP_TIP)):
        L = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(L / step)))
        for k in range(n + 1):
            t = k / float(n)
            if cut and t * L > L - cut:
                break
            pts.append(a + (b - a) * t)
    return pts


def link_cells(vm, P, sols, exclude, exclude_mask=None):
    """경유점 자세마다 링크 캡슐(반지름 LINK_R)이 차지하는 셀을 모아 상태별로 센다."""
    mask = np.zeros(vm.shape(), bool)
    r_cells = int(math.ceil(LINK_R / vm.cell))
    for s6 in sols:
        for x, y, z in link_points(P, s6):
            X, Y = base_to_mat(x, y)
            m = vm.footprint([(X, Y)], LINK_R, exclude, exclude_mask)
            iz0 = max(0, int(math.floor((z - LINK_R - vm.z0) / vm.cell)))
            iz1 = min(vm.nz, int(math.ceil((z + LINK_R - vm.z0) / vm.cell)))
            if iz1 > iz0 and m.any():
                mask[iz0:iz1][:, m] = True
    return count_states(vm, mask)


# ------------------------------------------------------------ IK · 시간
def tip(P, s):
    x, y, z, _ = P.K.fk(P.K.servo_to_q(list(s[:5])))
    return (x, y, z)


def solve(P, legs, roll, grip):
    """legs: [(설명, p0(x,y,z), p1(x,y,z))...] → [(설명, [서보 6개...])]. 기울기는 구간을 이어 가며 고른다."""
    P._LAST_SOL[:] = []
    steps, pitch = [], None
    for label, p0, p1 in legs:
        sol, pitch = P.segment(p0, p1, step=VIA_MM, pitch0=pitch, roll=roll)
        steps.append(("%s (기울기 %d)" % (label, pitch), [list(s) + [grip] for s in sol]))
    return steps


def flatten(steps):
    return [s6 for _, rows in steps for s6 in rows]


def timing(P, sols):
    """동시 이동: 경유점마다 관절 최대 변화 / 속도 (최소 MIN_MS). 반환 (총 초, [ms...], 뛰는 경유점 수)"""
    ms, jumps = [], 0
    for a, b in zip(sols[:-1], sols[1:]):
        d = max(abs(q - p) for p, q in zip(a[:5], b[:5]))
        ms.append(int(max(MIN_MS, d / P.SPEED * 1000)))
        jumps += d > JOINT_JUMP
    return sum(ms) / 1000.0, ms, jumps


def traj(P, sols, n=SAMPLES):
    pts = [tip(P, sols[0])]
    for a, b in zip(sols[:-1], sols[1:]):
        for k in range(1, n + 1):
            pts.append(tip(P, [p + (q - p) * k / float(n) for p, q in zip(a, b)]))
    return pts


# ------------------------------------------------------------ 계획
def plan_item(vm, P, me, cfg, scene, log=print, dst=None, z_drop=None, place_label="상자 안으로"):
    """물체 me 를 dst(로봇 좌표, 기본 spec 의 상자)로 옮기는 길. z_drop: 내려놓는 쥐는 면 높이(기본 spec drop). scene 이 None 이면
    태블릿 밑점(scene.objects)을 자기 자리 제외에 쓰지 않는다 (치워 둔 자리에서 다시 집을 때: task_plan)."""
    spec = me["spec"]
    k = carry_check.GP.settings(cfg, "carry", carry_check.GP.CARRY)
    radii = k.get("radii_mm", [165, 190, 215, 240, 265, 290])
    start = (float(me["gp"][0]), float(me["gp"][1]))
    dst = tuple(dst) if dst is not None else tuple(spec.get("target_xy") or P.BOX[spec["box"]])
    roll, z_g = float(spec["roll"]), float(spec["z"])
    z_d = float(z_drop) if z_drop is not None else float(spec["drop"])
    r_me = SB.object_radius(me)
    rad = r_me + carry_check.SWEEP_MARGIN
    gpm = base_to_mat(start[0], start[1])
    exclude = [((me["mat"][0], me["mat"][1]), r_me + carry_check.SKIP_START), ((gpm[0], gpm[1]), r_me + carry_check.SKIP_START)]
    obj = next((o for o in scene.objects if o.get("id") == me["id"] and o.get("base_xy")), None) if scene is not None else None
    if obj:
        exclude.append(((obj["base_xy"][0], obj["base_xy"][1]), r_me + carry_check.SKIP_START))
    self_mask = me.get("_self_mask")
    if self_mask is None:
        self_mask = vm.self_blob([c for c, _ in exclude], r_me + carry_check.SKIP_START)
    max_safe = float(k.get("max_safe_mm", 240))
    rows = []
    for name, via in candidates(start, dst, radii):
        track = [start]
        for p0, p1 in zip(via[:-1], via[1:]):
            track += polar_track(p0, p1)
        track_mat = [base_to_mat(x, y) for x, y in track]
        m = vm.footprint(track_mat[1:], rad, exclude, self_mask)
        t_solid, t_weak, t_sh = column_tops(vm, m)
        need = {"solid": t_solid + carry_check.SWEEP_MARGIN + z_g, "weak": max(t_solid, t_weak) + carry_check.SWEEP_MARGIN + z_g,
                "cons": max(t_solid, t_weak, t_sh) + carry_check.SWEEP_MARGIN + z_g}
        queue = sorted(set(round(max(float(spec["safe"]), v)) for v in need.values()))
        tried = set()
        while queue:
            h = queue.pop(0)
            tried.add(h)
            row = dict(route=name, via=[[round(x, 1), round(y, 1)] for x, y in via[1:-1]], height=h, need=dict((a, round(b)) for a, b in need.items()),
                       track_mat=[[round(X, 1), round(Y, 1)] for X, Y in track_mat], ok=False)
            rows.append(row)
            if h > max_safe:
                row["why"] = "최대 이동 높이 %.0f 초과" % max_safe
                continue
            if not all(P.reachable(x, y, h, h, roll) for x, y in via):
                row["why"] = "닿지 않음"
                continue
            legs = [("들어올리기", (start[0], start[1], z_g), (start[0], start[1], float(h)))]
            prev = start
            for i, v in enumerate(via[1:], 1):
                legs.append(("옮기기 (%s %d/%d)" % (name, i, len(via) - 1), (prev[0], prev[1], float(h)), (v[0], v[1], float(h))))
                prev = v
            legs.append((place_label, (dst[0], dst[1], float(h)), (dst[0], dst[1], z_d)))
            try:
                steps = solve(P, legs, roll, int(spec["close"]))
            except RuntimeError as e:
                row["why"] = "IK 실패: %s" % e
                continue
            sols = flatten(steps)
            t_total, ms, jumps = timing(P, sols)
            # 쓸기·링크 검사는 들어올린 뒤부터 (carry_check 와 같다): 들어올리는 동안 원기둥 안에 있는 것은 물체 자신이거나 이미 닿아 있던 것
            sols_h = [steps[0][1][-1]] + flatten(steps[1:])
            sw = sweep_cells(vm, traj(P, sols_h), rad, z_g, float(me["h"]), exclude, self_mask)
            lk = link_cells(vm, P, sols_h, exclude, self_mask)
            blocked = sw["occ"] + sw["prior"] + sw["wall"] + lk["occ"] + lk["prior"] + lk["wall"]
            score = t_total + W_WEAK * (sw["weak"] + lk["weak"]) + W_SHADOW * sw["shadow"]
            row.update(ok=blocked == 0, time=round(t_total, 1), n_via=len(sols), jumps=jumps, sweep=sw, link=lk, score=round(score, 2),
                       z_bottom=round(h - z_g, 1), _steps=steps, _ms=ms)
            if blocked:
                row["why"] = "닿음: 물체 원기둥 %d·링크 %d 셀 (그중 상자 벽 %d·%d)" % (sw["occ"] + sw["prior"] + sw["wall"], lk["occ"] + lk["prior"] + lk["wall"], sw["wall"], lk["wall"])
                # 링크(손목·그리퍼 몸체)만 닿으면 더 높이 들어 다시 본다 (08:31 탁구공: 끝 125 로 병(140) 옆을 지나면 그리퍼 몸체가 병 뚜껑에 닿음)
                if sw["occ"] + sw["prior"] + sw["wall"] == 0 and h + LINK_RAISE <= max_safe and (h + LINK_RAISE) not in tried and (h + LINK_RAISE) not in queue:
                    queue.append(h + LINK_RAISE)
    good = [r for r in rows if r["ok"]]
    best = min(good, key=lambda r: r["score"]) if good else None
    out = dict(id=me["id"], cls=me["cls"], ko=C.KO.get(me["cls"], me["cls"]), box=spec["box"], r=r_me, n_candidates=len(rows), n_ok=len(good),
               self_cols=int(self_mask.sum()))
    if best is None:
        out.update(verdict="길 없음", chosen=None)
        log("  %-8s 길 없음 (후보 %d개 모두 탈락: %s)" % (out["ko"], len(rows), "; ".join(sorted(set(r.get("why", "?") for r in rows)))[:160]))
    else:
        sw, lk = best["sweep"], best["link"]
        verdict = "팔 스캔 걸림" if (sw["weak"] + lk["weak"]) else ("그림자 통과" if sw["shadow"] else "통과")
        cmds = [[int(v) for v in s6] + [int(t)] for s6, t in zip(flatten(best["_steps"])[1:], best["_ms"])]
        out.update(verdict=verdict, chosen=dict((a, b) for a, b in best.items() if not a.startswith("_")),
                   steps=[(label, rows_) for label, rows_ in best["_steps"]], commands=cmds, fine=carry_check.fine_snapshot(best["_steps"]))
        log("  %-8s %-10s 높이 %3.0f  %.1f s  경유점 %d(뛰는 곳 %d)  쓸기 장애물 %d·팔만 %d·모델 %d·그림자 %d  링크 장애물 %d·팔만 %d  → %s   (후보 %d, 가능 %d; 필요 높이 실측·벽 %.0f)" % (
            out["ko"], best["route"], best["height"], best["time"], best["n_via"], best["jumps"], sw["occ"], sw["weak"], sw["prior"], sw["shadow"],
            lk["occ"] + lk["prior"], lk["weak"], verdict, len(rows), len(good), best["need"]["solid"]))
    out["candidates"] = [dict((a, b) for a, b in r.items() if not a.startswith("_") and a != "track_mat") for r in rows]
    return out


def plan_scene(scene, vm, res, cfg=None, log=print):
    """carry_check.check_scene 결과(items 포함)로 물체마다 계획. 반환 {id: 계획}"""
    cfg = cfg or carry_check.load_cfg()
    P = C.load_pick()
    out = {}
    for me in [i for i in res["items"] if i.get("spec")]:
        out[me["id"]] = plan_item(vm, P, me, cfg, scene, log=log)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--commands", action="store_true", help="고른 길의 write6 명령 목록 출력")
    a = ap.parse_args()
    results = {}
    for folder, d in map_scene.group(a.scenes).items():
        cloud_sc, model_sc = map_scene.pick(d)
        sc = map_scene.Merged(cloud_sc, model_sc, arm_sc=d.get("up_as"))
        vm = build_map.build(sc, log=lambda s: None)
        res = carry_check.check_scene(sc, vm, log=lambda s: None)
        print("== %s" % folder)
        plans = plan_scene(sc, vm, res)
        results[folder] = plans
        if a.commands:
            for pid, p in plans.items():
                if not p.get("commands"):
                    continue
                print("  -- %s %s: write6 [s1..s6, ms] x %d" % (p["ko"], pid, len(p["commands"])))
                for label, rows in p["steps"]:
                    print("     %s: %d 경유점" % (label, len(rows)))
                for c in p["commands"][:3] + [["..."]] + p["commands"][-2:]:
                    print("       ", c)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))
        print("저장 %s" % a.json)


if __name__ == "__main__":
    main()
