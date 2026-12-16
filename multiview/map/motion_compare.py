# -*- coding: utf-8 -*-
"""들고 옮기는 길을 '한 관절씩' 과 '여러 관절 동시' 로 움직일 때 그리퍼 끝이 실제로 지나는 궤적 비교 (2026-12-16, 하드웨어 없음).

    python3 motion_compare.py <scene_*.json ...> [--json 결과.json]

흐름
 1. map_scene 과 같은 방법으로 장면의 복셀 맵을 만들고 carry_check 로 물체마다 들고 가는 길(경유점, 이동 높이)을 받는다.
 2. 그 길을 pick_yolo.segment 로 8 mm 간격 경유점의 서보 각도로 푼다 (대회용 IK 그대로).
 3. 경유점 사이를 두 방식으로 보간해 끝 궤적을 찍는다.
      한 관절씩: pick_yolo.best_order 의 순서로 한 관절씩 (seq_dip 와 같은 방식, 관절마다 5 표본)
      동시: 여섯 관절을 같은 시간에 선형 보간 (write6 의 서보 보간, 10 표본)
 4. 궤적마다 계획한 길(경유점 직선)에서 옆으로 벗어난 거리와 아래로 내려간 양, 든 물체 원기둥이 맵에서 닿는 셀 수, 걸리는 시간(20°/s)을 센다.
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
from calib_bridge import mat_to_base                 # noqa: E402

C = carry_check.C
GRIP_CLOSED = 60       # 궤적 계산용 6번(그리퍼) 값. 끝 위치에는 영향 없음 (fk 는 1~5번만 본다)
SAMPLES_SEQ = 5        # 한 관절씩: 관절마다 표본 수 (pick_yolo.seq_dip 와 같음)
SAMPLES_SIM = 10       # 동시: 경유점 사이 표본 수


def tip(P, s):
    x, y, z, _ = P.K.fk(P.K.servo_to_q(list(s[:5])))
    return np.array([x, y, z])


def solve_track(P, track_base, z, roll):
    """경유점(로봇 좌표 XY, 높이 z) 을 8 mm 간격 서보 목록으로. (서보 목록, 끝 위치 목록(계획))"""
    P._LAST_SOL[:] = []
    sol, pitch = [], None
    pts = [(x, y, z) for x, y in track_base]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        s, pitch = P.segment(p0, p1, step=P.SEG_STEP, pitch0=pitch, roll=roll)
        sol += s
    return [list(s) + [GRIP_CLOSED] for s in sol]


def traj_sequential(P, sol):
    """한 관절씩 (best_order). 반환: 표본 끝 위치 (N,3), 걸리는 시간 s, 경유점마다 (관절 순서, 최저 높이)"""
    pts, t, orders = [tip(P, sol[0])], 0.0, []
    for a, b in zip(sol[:-1], sol[1:]):
        order, zmin = P.best_order(a, b)
        orders.append((order, zmin))
        cur = list(a)
        for j in order:
            nxt = list(cur)
            nxt[j] = b[j]
            for k in range(1, SAMPLES_SEQ + 1):
                pts.append(tip(P, [c + (n - c) * k / float(SAMPLES_SEQ) for c, n in zip(cur, nxt)]))
            t += abs(b[j] - a[j]) / P.SPEED
            cur = nxt
    return np.array(pts), t, orders


def traj_simultaneous(P, sol):
    """여섯 관절을 같은 시간에 선형 보간. 반환: 표본 끝 위치 (N,3), 걸리는 시간 s"""
    pts, t = [tip(P, sol[0])], 0.0
    for a, b in zip(sol[:-1], sol[1:]):
        for k in range(1, SAMPLES_SIM + 1):
            pts.append(tip(P, [p + (q - p) * k / float(SAMPLES_SIM) for p, q in zip(a, b)]))
        t += max(abs(q - p) for p, q in zip(a[:5], b[:5])) / P.SPEED
    return np.array(pts), t


def deviation(pts, plan):
    """표본마다 계획 폴리라인(XY)까지의 거리와 계획 높이 차. 반환: (옆 최대, 아래 최대(음수=내려감), 위 최대)"""
    P2 = plan[:, :2]
    best = np.full(len(pts), np.inf)
    for a, b in zip(P2[:-1], P2[1:]):
        d = b - a
        L2 = float(d @ d)
        tt = np.clip(((pts[:, :2] - a) @ d) / L2, 0.0, 1.0) if L2 > 1e-9 else np.zeros(len(pts))
        proj = a[None, :] + tt[:, None] * d[None, :]
        best = np.minimum(best, np.hypot(*(pts[:, :2] - proj).T))
    dz = pts[:, 2] - plan[0, 2]
    return float(best.max()), float(dz.min()), float(dz.max())


def sweep_traj(vm, pts_base, radius, z_off_bottom, h, exclude):
    """표본 끝 위치마다 든 물체 원기둥(바닥 = 끝 - z_off_bottom, 높이 h)이 차지하는 셀을 모아 상태별로 센다."""
    swept = np.zeros(vm.shape(), bool)
    for x, y, z in pts_base:
        X, Y = carry_check.base_to_mat(x, y)
        m = vm.footprint([(X, Y)], radius, exclude)
        zb, zt = z - z_off_bottom - 5.0, z - z_off_bottom + h
        iz0 = max(0, int(math.floor((zb - vm.z0) / vm.cell)))
        iz1 = min(vm.nz, int(math.ceil((zt - vm.z0) / vm.cell)))
        if iz1 > iz0:
            swept[iz0:iz1][:, m] = True
    st = vm.state
    shadow, _, _ = vm.shadow_mask()
    return {"cells": int(swept.sum()), "occ": int((swept & (st == OCC) & ~vm.weak_mask).sum()), "weak": int((swept & vm.weak_mask).sum()),
            "prior": int((swept & (st == PRIOR)).sum()), "shadow": int((swept & shadow).sum())}


def compare(folder, d, log=print):
    cloud_sc, model_sc = map_scene.pick(d)
    sc = map_scene.Merged(cloud_sc, model_sc, arm_sc=d.get("up_as"))
    vm = build_map.build(sc, log=lambda s: None)
    res = carry_check.check_scene(sc, vm, log=lambda s: None)
    P = C.load_pick()
    out = []
    log("== %s" % folder)
    for r in res["rows"]:
        spec = P.OBJ[r["cls"]]
        z = float(r["safe_plan"])
        track_base = [mat_to_base(X, Y) for X, Y in r["track_mat"]]
        try:
            sol = solve_track(P, track_base, z, float(spec["roll"]))
        except RuntimeError as e:
            log("  %-8s 높이 %.0f: IK 실패 (%s)" % (r["ko"], z, e))
            out.append(dict(id=r["id"], ko=r["ko"], safe=z, error=str(e)))
            continue
        plan = np.array([tip(P, s) for s in sol])
        seq, t_seq, orders = traj_sequential(P, sol)
        sim, t_sim = traj_simultaneous(P, sol)
        dev_seq, dev_sim = deviation(seq, plan), deviation(sim, plan)
        exclude = [((r["mat"][0], r["mat"][1]), r["r"] + carry_check.SKIP_START)]
        obj = next((o for o in sc.objects if o.get("id") == r["id"] and o.get("base_xy")), None)
        if obj:
            exclude.append(((obj["base_xy"][0], obj["base_xy"][1]), r["r"] + carry_check.SKIP_START))
        rad = r["r"] + carry_check.SWEEP_MARGIN
        sw = {"계획": sweep_traj(vm, plan[1:], rad, float(spec["z"]), r["h"], exclude),
              "한 관절씩": sweep_traj(vm, seq, rad, float(spec["z"]), r["h"], exclude),
              "동시": sweep_traj(vm, sim, rad, float(spec["z"]), r["h"], exclude)}
        max_step = max(max(abs(q - p) for p, q in zip(a[:5], b[:5])) for a, b in zip(sol[:-1], sol[1:]))
        worst = min(orders, key=lambda o: o[1]) if orders else ((), z)
        row = dict(id=r["id"], ko=r["ko"], safe=z, verdict=r["verdict"], n_via=len(sol), max_joint_step=round(float(max_step), 1),
                   seq=dict(lateral=round(dev_seq[0], 1), dip=round(dev_seq[1], 1), rise=round(dev_seq[2], 1), time=round(t_seq, 1), sweep=sw["한 관절씩"]),
                   sim=dict(lateral=round(dev_sim[0], 1), dip=round(dev_sim[1], 1), rise=round(dev_sim[2], 1), time=round(t_sim, 1), sweep=sw["동시"]),
                   plan=dict(sweep=sw["계획"]))
        out.append(row)
        log("  %-6s 높이 %3.0f 경유점 %2d (관절 최대 %4.1f°/경유)  한 관절씩: 옆 %4.1f 아래 %5.1f 위 %4.1f mm, %5.1f s  |  동시: 옆 %4.1f 아래 %5.1f 위 %4.1f mm, %5.1f s" % (
            r["ko"], z, len(sol), max_step, dev_seq[0], dev_seq[1], dev_seq[2], t_seq, dev_sim[0], dev_sim[1], dev_sim[2], t_sim))
        log("         쓸기(장애물·팔만·모델·그림자): 계획 %d·%d·%d·%d  한 관절씩 %d·%d·%d·%d  동시 %d·%d·%d·%d" % tuple(
            sw[k][f] for k in ("계획", "한 관절씩", "동시") for f in ("occ", "weak", "prior", "shadow")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    results = {}
    for folder, d in map_scene.group(a.scenes).items():
        results[folder] = compare(folder, d)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        print("저장 %s" % a.json)


if __name__ == "__main__":
    main()
