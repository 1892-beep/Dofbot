# -*- coding: utf-8 -*-
"""계획한 길을 DOFBOT 모델로 재생·검사 (기구학만, 물리 없음) (2026-12-17, 하드웨어 없음, 실물 미시험, 대회 이후 개인 시험 항목).

    python3 play_plan.py <scene_*.json ...> [--cache 피클] [--json 결과.json]

물체마다 route_plan(후보 길)·value_plan(격자 탐색)이 고른 길에 집기 앞뒤 동작을 붙여 '집어 옮기기 한 번' 전체를 만든다:
  관측 자세 → 물체 위(관절 보간) → 내려가기(집게 열림) → 집기 → [계획기의 길: 들어올리기 · 옮기기 · 상자 안으로] → 놓기 → 올라오기 → 관측 자세
앞뒤 동작은 pick_yolo.plan_path 와 같은 방식(관절 보간, 수직 구간 8 mm IK)이고, 계획기의 길은 그대로 쓴다. 물체 값·상자 자리는 vla_agent 와 같은 설정이다
(carry_check.apply_agent_config: sort_config.json 의 손목 270° 집기 등). 시간은 대회 코드(sort_core.run_plan + TrajRunner)와 같은 방식의 궤적이다 (timeline 참고, 2026-12-18):
집게가 그대로인 단계들을 하나로 이어 30°/s, 가속·감속 0.6 초(최소 저크), 모서리 깎기, 소수 각도 경유점. 집게 단계는 한 번에 보내고 닫은 뒤 0.5 s.

검사 (기구학 재생): arm_model 의 실측 치수 모델(calib/homography/dofbot_simple.xml 의 도형)을 그 자세들로 움직이며
  팔 도형 표면 표본점(8 mm)과 든 물체(두 가지로 본다: 집는 순간의 자세로 그리퍼에 고정 / 쥔 점에 매달려 수직 유지 = 계획기의 가정)의 표면이
  복셀 맵의 실측·모델 장애물 셀(자기 자리·바닥층·팔 자신이 찍힌 셀 제외), 상자 벽(도형), 바닥과 겹치는지, 가장 가까운 거리가 얼마인지 센다.
  든 물체 ↔ 바닥 (2026-12-18): 집은 자리에서 수평 FLOOR_FREE_MM(10) 넘게 벗어난 뒤(놓는 자리 둘레 10 mm 안은 내려놓기라 빼고) 든 물체의 가장 낮은 점이 작업대 위 FLOOR_TOUCH_MM(5) 아래면 닿음으로 센다.
  계획기의 검사(끝점 아래 수직 원기둥 + 링크 캡슐)와 다른 형상으로 다시 보는 것이라 서로 견줄 수 있다.
  한계: 모델은 강체(처짐 없음, 명령 각도 그대로), 도형은 기본 도형 근사, 집게 관절부의 폭은 없다. 물리(미끄러짐·떨어짐·밀림)는 보지 않는다.
단면 (뷰어의 길 단면): 끝 궤적을 따라 간 수평 거리 - 높이. 든 물체가 쓰는 높이 띠와 발자국(반지름 + 여유) 아래 맵 꼭대기(실측·모델 / 팔만 / 그림자).
팔·카메라를 쓰지 않는다. vla_agent·l2_sort_v2·calib 는 import 만 한다.
"""
from __future__ import print_function
import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import carry_check                                   # noqa: E402
import build_map                                     # noqa: E402
import arm_model as AM                               # noqa: E402
import route_plan as RP                              # noqa: E402  (값은 부를 때만 읽는다: map_scene 를 스크립트로 돌리면 import 시점엔 아직 초기화 중)
from voxel_map import OCC, PRIOR                     # noqa: E402
from calib_bridge import base_to_mat, mat_to_base    # noqa: E402

C, SB, GP = carry_check.C, carry_check.SB, carry_check.GP
VIA_MM = 8.0            # route_plan.VIA_MM (import 시점에 route_plan 을 읽지 않는다: map_scene 를 스크립트로 돌리면 아직 초기화 중)
MIN_MS = 250            # route_plan.MIN_MS
FLOOR_SKIP_MM = 10.0    # route_plan.FLOOR_SKIP_MM
GRIP_SETTLE_MS = 500    # 집게를 닫은 뒤 기다리는 시간 (pick_yolo.SMOOTH_SETTLE_S)
STEP_DEG = 3.0          # 검사 표본 간격: 경유점 사이를 관절 최대 변화가 이 값 이하가 되게 나눈다
PT_STEP = 8.0           # 도형 표면 표본점 간격 mm
ARM_SELF = (60.0, 150.0)  # 관측 자세의 팔 자신이 찍힌 셀 (map_scene.self_cells: |X| < 60, Y < 150) 은 검사에서 뺀다
HIT_MM = 0.5            # 상자 벽(도형)까지 이 거리 안이면 닿음
FLOOR_TOUCH_MM = 5.0    # 든 물체의 가장 낮은 점이 작업대 위 이 높이보다 낮으면 바닥에 닿는 것으로 센다: 계획기의 쓸기(route_plan.sweep_cells)가 든 물체 아래로 보는 여유 5 mm,
                        #   명령 각도에 든 처짐 보정(약 5 mm)과 같은 크기. 04:08 비타500 격자 길(2026-12-18)은 바닥 여유 0~3 mm 로 80 mm 넘게 갔고 MuJoCo 에서 병이 작업대에 끌렸다
FLOOR_FREE_MM = 10.0    # 집은 자리에서 수평으로 이만큼 벗어나기 전에는 바닥 닿음을 세지 않는다 (집는 순간 물체는 바닥에 놓여 있다)
PLAY_SPEED = 30.0       # 재생 속도 deg/s: vla_agent/agent.py 의 --speed 기본값 (motion.max_speed 45 가 상한, 든 동안은 motion.carry_speed)
TICK_MS = 100.0         # 궤적을 찍는 간격: 실물이 명령을 보내는 간격 (motion.tick 0.1 초)
SAMPLES = 4             # 단면 표본 (경유점 사이, route_plan.SAMPLES 와 같음)


def pitch_of(P, s):
    return P.K.fk(P.K.servo_to_q(list(s[:5])))[3]


def continue_from(P, pose, p0, p1, roll):
    """pose(= p0 의 자세)에서 이어서 p0 → p1 직선을 푼다. 반환 서보 5개 목록 (p0 제외, p1 포함)."""
    P._LAST_SOL[:] = [float(v) for v in pose[:5]]
    sol, _ = P.segment(p0, p1, step=VIA_MM, pitch0=pitch_of(P, pose), roll=roll)
    return sol


def vertical_from(P, pose, x, y, z0, z_want, roll, z_min_gain=20.0):
    """pose(= (x, y, z0))에서 수직으로 z_want 까지. 닿지 않으면 10 mm 씩 낮춰 본다. 반환 (서보 목록, 도달 높이) 또는 ([], z0)."""
    z = float(z_want)
    while z >= z0 + z_min_gain:
        try:
            return continue_from(P, pose, (x, y, z0), (x, y, z), roll), z
        except RuntimeError:
            z -= 10.0
    return [], z0


# ------------------------------------------------------------ 집어 옮기기 한 번
def cycle(P, me, plan, cfg, others, kind):
    """계획(plan: route_plan / value_plan 의 결과) → 단계 목록 [(이름, 종류, [서보 6개...])] 와 집게 정보."""
    spec = me["spec"]
    roll, z_g = float(spec["roll"]), float(spec["z"])
    steps = plan["steps"]
    close = int(spec["close"])
    a0 = [int(v) for v in steps[0][1][0]]
    x0, y0 = float(me["gp"][0]), float(me["gp"][1])
    z_app = float(plan["chosen"]["height"]) if kind == "route" else float(spec["safe"])
    notes = []
    # 집게 열림 (이웃 앞에서 멈추는 폭). 열 공간이 없으면 작업 계획기(task_plan)가 이웃을 먼저 치우는 경우다: 여기서는 끝까지 연 것으로 그린다.
    open_deg, roll_o, why_open, how = GP.choose_open(me, others, spec, cfg)
    if open_deg is None or roll_o != spec["roll"]:
        notes.append("집게: %s → 끝까지 연 것으로 그림 (작업 계획에서는 이웃을 먼저 치운다)" % (why_open or "손목을 돌려야 함"))
        open_deg, how = P.GRIP_OPEN, "끝까지 열기"
    g = int(open_deg)
    how = (how or "").replace("obstacle", "검출에 없는 덩어리")
    notes = [n.replace("obstacle", "검출에 없는 덩어리") for n in notes]
    geom = SB.box_geom(cfg)
    last = [int(v) for v in steps[-1][1][-1]]
    dst = tuple(spec.get("target_xy") or P.BOX[spec["box"]])
    z_d = float(spec["drop"])
    if spec.get("release") is not None:                   # 낮게 놓기(grip_plan.place_height)가 정한 값: 벽 안에서도 끝까지 열 수 있으면 끝까지
        rel = int(spec["release"])
    else:
        rel = int(P.GRIP_OPEN) if (z_d - P.GRASP_BACK) >= float(geom["wall_h"]) else int(GP.release_deg(me, spec, cfg))
    if spec.get("place_note"):
        notes.append("놓기 높이 %.0f mm (%s%s)" % (z_d, spec["place_note"], "" if spec.get("drop_spec") is None else ", 물체 값 %.0f" % spec["drop_spec"]))
    # 내려가기 = 집는 자세에서 수직으로 올라가는 길을 거꾸로 (집는 자세가 계획기의 첫 자세와 정확히 이어지게)
    up, z_top = vertical_from(P, a0, x0, y0, z_g, z_app, roll)
    if z_top < z_app - 1:
        notes.append("물체 위 %.0f mm 에 닿지 않아 %.0f mm 에서 내려감" % (z_app, z_top))
    down = ([a0] + up)[::-1]
    look = [int(v) for v in P.arm.LOOK]
    phases = []
    if g != P.GRIP_OPEN:
        phases.append(("집게 열림 맞추기 (%s)" % how, "open", [look + [g]]))
    phases.append(("물체 위 %.0f mm 로 (관절 보간)" % z_top, "approach", [v + [g] for v in P.joint_path(look, down[0][:5])]))
    if len(down) > 1:
        phases.append(("내려가기", "descend", [list(v[:5]) + [g] for v in down[1:]]))
    phases.append(("집기 (서보6 %d)" % close, "grasp", [a0[:5] + [close]]))
    n = len(steps)
    for i, (label, rows) in enumerate(steps):
        rows = [[int(v) for v in r] for r in rows]
        if i == 0:
            rows = rows[1:]                               # 첫 자세는 집는 자세 그대로
        if rows:
            phases.append((label, "lift" if i == 0 else ("lower" if i == n - 1 else "carry"), rows))
    phases.append(("놓기 (서보6 %d)" % rel, "release", [last[:5] + [rel]]))
    up2, z_top2 = vertical_from(P, last, dst[0], dst[1], z_d, z_app, roll)
    if up2:
        phases.append(("상자 위 %.0f mm 로" % z_top2, "ascend", [list(v) + [rel] for v in up2]))
    else:
        notes.append("상자 위로 수직으로 올라가는 해가 없어 바로 관측 자세로 감")
    tail = (up2[-1] if up2 else last[:5])
    phases.append(("관측 자세로 (관절 보간)", "home", [v + [rel] for v in P.joint_path(tail, look)]))
    if rel != P.GRIP_OPEN:
        phases.append(("집게 열기", "open", [look + [int(P.GRIP_OPEN)]]))
    grip = dict(open=g, open_mm=round(GP.width_of(g, cfg), 1), how=how, close=close, close_mm=round(GP.width_of(close, cfg), 1),
                release=rel, release_mm=round(GP.width_of(rel, cfg), 1), obj_mm=round(GP.object_width(me, spec), 1))
    return phases, grip, notes, dict(z_app=z_top, z_up=z_top2, z_drop=z_d)


def motion_opt(cfg):
    """sort_core.MOTION 위에 sort_config.json 의 motion 을 덮어쓴 값 (TrajRunner 의 opt 와 같다)"""
    o = dict(C.MOTION)
    o.update({k: v for k, v in ((cfg or {}).get("motion") or {}).items() if not k.startswith("_")})
    return o


def fine_of(s5, fine=None):
    """경유점(서보 1~5 정수)의 반올림 전 값: 계획기가 남긴 것(plan["fine"]) → sort_core.FINE_WP → 정수 그대로"""
    key = tuple(int(v) for v in s5[:5])
    f = (fine or {}).get(key)
    return [float(v) for v in f] if f else C.fine_wp(key)


def _locate(orig, pts, cum):
    """원래 경유점(orig)이 모서리를 깎은 꺾은선(pts, 누적 거리 cum) 위 어디인가 → 지난 거리 목록. 깎여 없어진 점은 가장 가까운 자리."""
    line = C.path_fn(pts, cum, 0.0)
    out, idx = [], 0
    for q in orig:
        j = next((i for i in range(idx, len(pts)) if pts[i] == q), None)
        out.append(None if j is None else cum[j])
        idx = idx if j is None else j
    out[0], out[-1] = 0.0, cum[-1]
    i = 1
    while i < len(out):
        if out[i] is not None:
            i += 1
            continue
        j = i
        while out[j] is None:
            j += 1
        lo, hi = out[i - 1], out[j]
        for m in range(i, j):
            f = min((k / 60.0 for k in range(61)), key=lambda f: sum((u - v) ** 2 for u, v in zip(line(lo + (hi - lo) * f)[:5], orig[m][:5])))
            out[m] = max(out[m - 1], lo + (hi - lo) * f)
        i = j
    return out


def timeline(P, phases, cfg=None, fine=None):
    """단계 → 키프레임·단계 범위·표시·궤적. 대회 코드(vla_agent 가 쓰는 l2_sort_v2/sort_core.py)의 run_plan + TrajRunner 와 같은 방식으로 시간을 정한다 (2026-12-18).
      - 집게가 그대로이고 관절이 움직이는 이어진 단계들은 하나의 동작이다(TrajRunner.traj): 경유점을 반올림 전 값으로 바꾸고(fine_path), 단계가 꺾이는 모서리를 깎고(blend_path),
        관절 공간 길이(구간마다 관절 최대 변화의 합)를 가속·감속 구간이 있는 속도 곡선(profile: scurve 면 최소 저크)으로 가며, 경유점에서 꺾이는 방향은 fillet 창으로 둥글린다(path_fn).
        동작이 끝나면 max(ahead, settle) 초 기다린다(실물은 그동안 각도를 읽는다).
      - 집기·놓기·집게 맞추기는 한 번에 보낸다(FlowRunner.go): max(MIN_MS, 관절 변화 / 속도, 집게 변화 / GRIP_DPS), 닫을 때는 GRIP_SETTLE_MS 를 더 기다린다.
      - 막힐 때까지 닫기(close_until_blocked)는 서보를 읽어야 해서 따라 하지 않는다: 정한 각도(close)로 한 번에 닫는다.
    kf: [[t_ms, s1..s6]...] 경유점마다 하나 (예전과 같은 번호. 값은 궤적 위의 자리라 소수다). tr: 궤적을 TICK_MS(실물의 명령 간격)마다 찍은 [[t_ms, s1..s6]...] — 재생·검사·물리가 이것을 따라간다.
    2026-12-18 까지는 경유점마다 max(250 ms, 관절 변화 / 20°/s) 로 끊어 갔다(pick_yolo --smooth 방식): 정수 도 반올림 때문에 관절 속도가 경유점마다 오르내렸다."""
    o = motion_opt(cfg)
    speed = min(float(C.SPEED_MAX), PLAY_SPEED)
    look = [int(v) for v in P.arm.LOOK] + [int(P.GRIP_OPEN)]
    kf, tr, ranges, marks = [[0] + look], [[0.0] + [float(v) for v in look]], [], {}
    st = dict(t=0.0, cur=[float(v) for v in look], carrying=False)
    stats = dict(moves=0, blends=0, fine=0, points=0)

    def put(s6):
        tr.append([round(st["t"], 1)] + [round(float(v), 2) for v in s6])

    def key(s6):
        kf.append([int(round(st["t"]))] + [round(float(v), 2) for v in s6])

    def go(s6):
        cur = st["cur"]
        dmax = max(abs(a - b) for a, b in zip(cur[:5], s6[:5]))
        v = min(speed, float(o["carry_speed"])) if st["carrying"] else speed
        ms = int(max(MIN_MS, dmax / v * 1000, abs(s6[5] - cur[5]) / C.GRIP_DPS * 1000))
        closing = s6[5] > cur[5]
        st["t"] += ms
        st["cur"] = [float(x) for x in s6]
        put(s6)
        key(s6)
        if closing:
            st["t"] += GRIP_SETTLE_MS
            put(s6)
            key(s6)

    def traj(group):
        """group = [rows, ...] (단계마다). 경유점마다 키프레임을 넣는다."""
        cur = st["cur"]
        grip = float(group[-1][-1][5])
        pts, corners = [list(cur[:5]) + [grip]], []
        for rows in group:
            pts.extend([float(v) for v in r[:5]] + [grip] for r in rows)
            corners.append(len(pts) - 1)
        corners = corners[:-1]
        stats["points"] += len(pts) - 1
        if o.get("fine_path"):
            for i in range(1, len(pts) - 1):
                f = fine_of(pts[i], fine) + [grip]
                if f != pts[i] and P.tip_z(f) >= P.Z_FLOOR:
                    pts[i] = f
                    stats["fine"] += 1
        orig = [list(q) for q in pts]
        pts, _, info = C.blend_path(pts, corners, float(o["blend"]), float(o["blend_mm"]))
        stats["blends"] += sum(1 for _, used, _ in info if used)
        cum = [0.0]
        for a, b in zip(pts, pts[1:]):
            cum.append(cum[-1] + C._seglen(a, b))
        total = cum[-1]
        if total < 0.5:
            for q in orig[1:]:
                go(q)
            return
        v = min(speed, float(o["carry_speed"])) if st["carrying"] else speed
        dur, dist = C.profile(total, v, float(o["ramp"]), float(o["min_dur"]), bool(o.get("scurve")))
        where = C.path_fn(pts, cum, float(o.get("fillet") or 0.0))
        t0 = st["t"]
        for k in range(1, int(math.ceil(dur * 1000.0 / TICK_MS))):
            st["t"] = t0 + k * TICK_MS
            put(where(dist(k * TICK_MS / 1000.0)))
        for s_i in _locate(orig, pts, cum)[1:-1]:
            lo, hi = 0.0, dur
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if dist(mid) < s_i else (lo, mid)
            st["t"] = t0 + hi * 1000.0
            key(where(s_i))
        goal = [float(int(q)) for q in group[-1][-1][:5]] + [grip]
        st["t"] = t0 + dur * 1000.0
        put(goal)
        key(goal)
        st["cur"] = goal
        st["t"] += 1000.0 * max(float(o["ahead"]), float(o["settle"]))
        put(goal)
        stats["moves"] += 1

    def chainable(kind, rows):
        return kind not in ("grasp", "release", "open") and bool(rows) and all(int(r[5]) == int(rows[-1][5]) for r in rows)

    i = 0
    while i < len(phases):
        label, kind, rows = phases[i]
        if kind == "grasp":
            st["carrying"] = True
        elif kind == "release":
            st["carrying"] = False
            marks["t_release"] = int(round(st["t"]))               # 열기 시작하는 순간 물체가 떨어진다
        cur = st["cur"]
        moves = any(int(r[c]) != int(round(cur[c])) for r in rows for c in range(5))
        if chainable(kind, rows) and moves and (not st["carrying"] or int(rows[-1][5]) == int(round(cur[5]))):
            j = i + 1
            while j < len(phases) and chainable(phases[j][1], phases[j][2]) and int(phases[j][2][-1][5]) == int(rows[-1][5]) and phases[j][0] != phases[j - 1][0]:
                j += 1
            k0 = len(kf)
            traj([ph[2] for ph in phases[i:j]])
            for ph in phases[i:j]:
                ranges.append(dict(label=ph[0], kind=ph[1], k0=k0, k1=k0 + len(ph[2]) - 1))
                k0 += len(ph[2])
            i = j
            continue
        k0 = len(kf)
        for s6 in rows:
            go(s6)
        if kind == "grasp":
            marks["t_grasp"], marks["k_grasp"] = int(round(st["t"])), len(kf) - 1   # 닫고 기다린 뒤부터 물체가 그리퍼에 붙는다
        ranges.append(dict(label=label, kind=kind, k0=k0, k1=len(kf) - 1))
        i += 1
    for k in range(1, len(kf)):                                # 반올림으로 시각이 뒤집히지 않게
        kf[k][0] = max(kf[k][0], kf[k - 1][0])
    return kf, ranges, marks, tr, stats


def track_fn(tr):
    """궤적 tr → 시각(ms) → 서보 6개"""
    a = np.array(tr, float)
    return lambda t: [float(np.interp(t, a[:, 0], a[:, c])) for c in range(1, 7)]


# ------------------------------------------------------------ 든 물체 도형
def shape_of(me, models):
    """물체의 도형 (뷰어·검사용): {"kind": "box"|"rev"|"sphere", ...} 과 방향(매트 좌표 yaw 도)."""
    md = next((m for m in (models or []) if m.get("id") == me["id"] and m.get("fitted")), None)
    sh = build_map.shape_for(me["cls"], md.get("variant") if md else None, me.get("h"))
    yaw = float(md["yaw_deg"]) if (md and md.get("yaw_deg") is not None) else 0.0
    if sh is None:
        r = SB.object_radius(me)
        return dict(kind="rev", profile=[[0.0, r], [float(me["h"]), r]]), yaw
    kind, dim = sh
    if kind == "box":
        return dict(kind="box", size=[float(v) for v in dim]), yaw
    if kind == "rev":
        return dict(kind="rev", profile=[[float(z), float(r)] for z, r in dim]), yaw
    return dict(kind="sphere", r=float(dim)), yaw


def shape_points(sh, step=6.0):
    """도형 표면 표본점 (물체 좌표: 원점 = 바닥 가운데, z 위)"""
    pts = []
    if sh["kind"] == "box":
        L, W, h = sh["size"]
        g = dict(t="box", s=[L / 2.0, W / 2.0, h / 2.0], p=[0, 0, h / 2.0])
        return AM.geom_points(g, step)
    if sh["kind"] == "sphere":
        g = dict(t="sphere", s=[sh["r"]], p=[0, 0, sh["r"]])
        return AM.geom_points(g, step)
    prof = sh["profile"]
    for (z0, r0), (z1, r1) in zip(prof[:-1], prof[1:]):
        n = max(1, int(math.ceil(math.hypot(z1 - z0, r1 - r0) / step)))
        for k in range(n + 1):
            z, r = z0 + (z1 - z0) * k / float(n), r0 + (r1 - r0) * k / float(n)
            m = max(6, int(math.ceil(2 * math.pi * max(r, 1.0) / step)))
            th = np.arange(m) * 2 * math.pi / m
            pts.append(np.stack([r * np.cos(th), r * np.sin(th), np.full(m, z)], 1))
    pts.append(np.array([[0.0, 0.0, prof[0][0]], [0.0, 0.0, prof[-1][0]]]))
    return np.concatenate(pts)


def object_pose0(me, yaw_mat):
    """집기 전 물체 자세 (로봇 좌표 4x4): 검출 중심, 바닥 위, 매트 yaw 를 로봇 좌표로."""
    X, Y = float(me["mat"][0]), float(me["mat"][1])
    x, y = mat_to_base(X, Y)
    a = math.radians(yaw_mat)
    x1, y1 = mat_to_base(X + math.cos(a), Y + math.sin(a))
    yaw_b = math.atan2(y1 - y, x1 - x)
    T = np.eye(4)
    T[:3, :3] = AM.rot_axis((0.0, 0.0, 1.0), math.degrees(yaw_b))
    T[:3, 3] = [x, y, 0.0]
    return T


# ------------------------------------------------------------ 기구학 재생 검사
class World(object):
    """검사용 맵: 장애물 셀(물체 자신·바닥층·팔 자신 제외)과 거리 변환, 상자 벽."""

    def __init__(self, vm, model, ex_cols):
        st = vm.state
        xs, ys = vm.centers_xy()
        X, Y = np.meshgrid(xs, ys)
        cols = ex_cols | ((np.abs(X) < ARM_SELF[0]) & (Y < ARM_SELF[1]))
        iz_floor = int(math.ceil((FLOOR_SKIP_MM - vm.z0) / vm.cell))
        strong = ((st == OCC) & ~vm.weak_mask) | (st == PRIOR)
        weak = vm.weak_mask.copy()
        for a in (strong, weak):
            a[:, cols] = False
            a[:iz_floor] = False
        self.vm, self.strong, self.weak = vm, strong, weak
        self.dist = ndimage.distance_transform_edt(~strong, sampling=vm.cell).astype(np.float32) if strong.any() else np.full(strong.shape, 999.0, np.float32)
        M = np.array(model["mat_from_base"])
        self.A, self.b = M[:, :2], M[:, 2]
        # 상자 벽 (바닥판 제외): 가운데·반 크기 (로봇 좌표)
        walls = [g for g in model["boxes"] if g["s"][2] > 5.0]
        self.wc = np.array([g["p"] for g in walls], float).reshape(-1, 3)
        self.wh = np.array([g["s"] for g in walls], float).reshape(-1, 3)
        self.wn = [g.get("box") for g in walls]

    def query(self, p):
        """점 (N,3 로봇 좌표) → (맵 장애물까지 거리 (N,), 장애물 셀 안 여부, 팔만 셀 안 여부, 벽까지 거리 (N,), 가장 가까운 벽 번호)"""
        XY = p[:, :2].dot(self.A.T) + self.b
        vm = self.vm
        ix = np.floor((XY[:, 0] - vm.x0) / vm.cell).astype(int)
        iy = np.floor((XY[:, 1] - vm.y0) / vm.cell).astype(int)
        iz = np.floor((p[:, 2] - vm.z0) / vm.cell).astype(int)
        ok = (ix >= 0) & (ix < vm.nx) & (iy >= 0) & (iy < vm.ny) & (iz >= 0) & (iz < vm.nz)
        d = np.full(len(p), 999.0, np.float32)
        hit = np.zeros(len(p), bool)
        wk = np.zeros(len(p), bool)
        d[ok] = self.dist[iz[ok], iy[ok], ix[ok]]
        hit[ok] = self.strong[iz[ok], iy[ok], ix[ok]]
        wk[ok] = self.weak[iz[ok], iy[ok], ix[ok]]
        if len(self.wc):
            q = np.abs(p[:, None, :] - self.wc[None, :, :]) - self.wh[None, :, :]
            dw_all = np.linalg.norm(np.maximum(q, 0.0), axis=2)
            wi = dw_all.argmin(axis=1)
            dw = dw_all[np.arange(len(p)), wi]
        else:
            dw, wi = np.full(len(p), 999.0), np.zeros(len(p), int)
        return d, hit, wk, dw, wi, XY


GROUP_KO = {"pre": "접근·집기", "carry": "옮기기", "post": "놓기·복귀"}
BODY_KO = {"link1": "1번 축 몸체", "link2": "위팔(2→3번 축)", "link3": "아래팔(3→4번 축)", "link4": "손목(카메라 쪽)", "link5": "그리퍼 몸체",
           "finger_l": "집게 손가락(왼쪽)", "finger_r": "집게 손가락(오른쪽)"}
SIDE_KO = {"left": "왼쪽", "right": "오른쪽"}


def _owner(XY, items):
    """맵 장애물에 닿은 자리(매트 XY)가 어느 물체의 자리인가: 가장 가까운 물체(반지름 + 25 mm 안) 의 (id, 이름), 없으면 (None, '검출에 없는 덩어리')"""
    best = None
    for o in items:
        if o.get("mat") is None:
            continue
        d = math.hypot(XY[0] - o["mat"][0], XY[1] - o["mat"][1])
        r = SB.object_radius(o) + 25.0
        if d <= r and (best is None or d < best[0]):
            best = (d, o)
    if best is None or best[1].get("cls") == "obstacle":
        return None, "검출에 없는 덩어리"
    return best[1].get("id"), C.KO.get(best[1].get("cls"), best[1].get("cls"))


def replay_check(world, model, kf, marks, obj_pts, T_obj0, items=(), per_kf=True, tr=None):
    """키프레임을 따라 모델을 움직이며 검사. 구간(접근·집기 / 옮기기 / 놓기·복귀)마다 닿은 표본 수·최소 여유를 낸다.
    든 물체는 두 가지로 본다: rigid = 집는 순간의 자세로 그리퍼에 고정(그리퍼가 기울면 같이 기운다), up = 쥔 점에 매달려 수직 유지(계획기의 가정)."""
    grip = model["grip"]
    parts = AM.sample_points(model, PT_STEP)
    i5 = next(i for i, b in enumerate(model["bodies"]) if b["name"] == "link5")
    p_g = np.array(model["tcp"]["pos"], float) - np.array([0.0, 0.0, grip["grasp_back"]])     # 쥐는 면 가운데 (link5 좌표)
    t_g, t_r = marks.get("t_grasp"), marks.get("t_release")
    T_rel, g_obj, q1_g = None, None, 0.0
    at = track_fn(tr) if tr else None                             # 궤적이 있으면 키프레임 사이를 직선으로 잇지 않고 궤적을 따라간다
    xy_put = None                                                 # 놓는 순간 쥔 점의 자리: 그 둘레(FLOOR_FREE_MM)에서 내려가는 것은 내려놓기다 (낮게 놓기: 물체 바닥이 상자 바닥 위 5 mm 까지 간다)
    if t_r is not None:
        s_r = at(t_r) if at else next(([p + (q - p) * ((t_r - a[0]) / max(1e-9, b[0] - a[0])) for p, q in zip(a[1:], b[1:])] for a, b in zip(kf[:-1], kf[1:]) if a[0] <= t_r <= b[0]), kf[-1][1:])
        T5 = AM.body_poses(model, AM.qvec(s_r, grip))[i5]
        xy_put = (T5[:3, :3].dot(p_g) + T5[:3, 3])[:2]

    def blank(with_obj):
        d = dict(arm=dict(hit=0, weak=0, clear=999.0, at=None), wall=dict(hit=0, clear=999.0, at=None), floor=dict(hit=0, min_z=999.0, at=None), owners=[], n=0)
        if with_obj:
            # floor: 집은 자리를 벗어난 뒤 바닥 여유가 FLOOR_TOUCH_MM 아래인 표본 수, floor_z: 그 구간의 가장 낮은 점 높이 (벗어난 적이 없으면 None)
            d["obj"] = dict(hit=0, weak=0, wall=0, floor=0, floor_z=None, floor_at=None, clear=999.0, at=None)
            d["obj_up"] = dict(hit=0, weak=0, wall=0, floor=0, floor_z=None, floor_at=None, clear=999.0, at=None)
        return d
    G = dict(pre=blank(False), carry=blank(True), post=blank(False))
    first = None
    c_arm, c_obj, c_up = [999.0] * len(kf), [999.0] * len(kf), [999.0] * len(kf)
    n_s = 0

    def note(d, val, t, who, p_xy, z, field="clear"):
        if val < d[field]:
            d[field] = round(float(val), 1)
            d["at"] = dict(t=int(t), who=who, mat=[round(float(p_xy[0]), 1), round(float(p_xy[1]), 1), round(float(z), 1)])

    def own(g, XY):
        oid, name = _owner(XY, items)
        if (oid, name) not in g["_own"]:
            g["_own"].append((oid, name))
        return name
    for g in G.values():
        g["_own"] = []
    for k in range(1, len(kf)):
        a, b = kf[k - 1], kf[k]
        d = max(abs(q - p) for p, q in zip(a[1:6], b[1:6]))
        n = max(1, int(math.ceil(d / STEP_DEG)))
        for j in range(1, n + 1):
            f = j / float(n)
            t = a[0] + (b[0] - a[0]) * f
            s6 = at(t) if at else [p + (q - p) * f for p, q in zip(a[1:], b[1:])]
            qv = AM.qvec(s6, grip)
            poses = AM.body_poses(model, qv)
            carrying = t_g is not None and t >= t_g and (t_r is None or t <= t_r)
            g = G["carry" if carrying else ("pre" if (t_g is None or t < t_g) else "post")]
            g["n"] += 1
            n_s += 1
            hit_now = None
            seen = set()                                                 # 이 표본에서 이미 센 종류 (몸체마다 겹쳐 세지 않는다)

            def count(d, key, tag):
                if tag not in seen:
                    seen.add(tag)
                    d[key] += 1
            for bi, name, pts in parts:
                name = BODY_KO.get(name, name)
                T = poses[bi]
                p = pts.dot(T[:3, :3].T) + T[:3, 3]
                dm, hit, wk, dw, wi, XY = world.query(p)
                i = int(dm.argmin())
                note(g["arm"], dm[i], t, name, XY[i], p[i, 2])
                c_arm[k] = min(c_arm[k], float(min(dm[i], dw.min())))
                iw = int(dw.argmin())
                note(g["wall"], dw[iw], t, "팔 %s ↔ %s 상자 벽" % (name, SIDE_KO.get(world.wn[wi[iw]], "-") if len(world.wn) else "-"), XY[iw], p[iw, 2])
                iz = int(p[:, 2].argmin())
                note(g["floor"], p[iz, 2], t, name, XY[iz], p[iz, 2], field="min_z")
                if hit.any():
                    count(g["arm"], "hit", "arm")
                    who = own(g, XY[hit].mean(axis=0))
                    hit_now = hit_now or ("팔 %s ↔ %s" % (name, who), XY[hit][0], p[hit][0, 2])
                if wk.any():
                    count(g["arm"], "weak", "armw")
                if (dw < HIT_MM).any():
                    count(g["wall"], "hit", "wall")
                    hit_now = hit_now or ("팔 %s ↔ 상자 벽" % name, XY[iw], p[iw, 2])
                if p[iz, 2] < -1.0:
                    count(g["floor"], "hit", "floor")
                    hit_now = hit_now or ("팔 %s ↔ 바닥" % name, XY[iz], p[iz, 2])
            if t_g is not None and T_rel is None and t >= t_g:
                T_rel = np.linalg.inv(poses[i5]).dot(T_obj0)             # 집는 순간의 물체 자세를 그리퍼(link5)에 고정
                Gw = poses[i5][:3, :3].dot(p_g) + poses[i5][:3, 3]
                g_obj = T_obj0[:3, :3].T.dot(Gw - T_obj0[:3, 3])         # 쥔 점 (물체 좌표)
                q1_g = qv[0]
            if carrying and T_rel is not None:
                T = poses[i5].dot(T_rel)
                Tu = np.eye(4)                                           # 수직 유지: 방향은 1번 축이 돈 만큼만, 자리는 쥔 점을 따라
                Tu[:3, :3] = AM.rot_axis((0.0, 0.0, 1.0), qv[0] - q1_g).dot(T_obj0[:3, :3])
                Tu[:3, 3] = poses[i5][:3, :3].dot(p_g) + poses[i5][:3, 3] - Tu[:3, :3].dot(g_obj)
                for key, TT, arr in (("obj", T, c_obj), ("obj_up", Tu, c_up)):
                    p = obj_pts.dot(TT[:3, :3].T) + TT[:3, 3]
                    dm, hit, wk, dw, wi, XY = world.query(p)
                    i = int(dm.argmin())
                    iw = int(dw.argmin())
                    if dw[iw] < dm[i]:
                        note(g[key], dw[iw], t, "%s 상자 벽" % (SIDE_KO.get(world.wn[wi[iw]], "-") if len(world.wn) else "-"), XY[iw], p[iw, 2])
                    else:
                        note(g[key], dm[i], t, "맵 장애물", XY[i], p[i, 2])
                    arr[k] = min(arr[k], float(min(dm[i], dw[iw])))
                    label = "든 물체(%s)" % ("그리퍼에 고정" if key == "obj" else "수직 유지")
                    if hit.any():
                        g[key]["hit"] += 1
                        who = own(g, XY[hit].mean(axis=0))
                        hit_now = hit_now or ("%s ↔ %s" % (label, who), XY[hit][0], p[hit][0, 2])
                    if wk.any():
                        g[key]["weak"] += 1
                    if (dw < HIT_MM).any():
                        g[key]["wall"] += 1
                        hit_now = hit_now or ("%s ↔ 상자 벽" % label, XY[iw], p[iw, 2])
                    # 든 물체 ↔ 바닥: 집은 자리에서 벗어난 뒤(들어 올리지 않고 옆으로 가면 끌린다)
                    Gn = poses[i5][:3, :3].dot(p_g) + poses[i5][:3, 3]
                    landing = xy_put is not None and math.hypot(Gn[0] - xy_put[0], Gn[1] - xy_put[1]) <= FLOOR_FREE_MM
                    if math.hypot(TT[0, 3] - T_obj0[0, 3], TT[1, 3] - T_obj0[1, 3]) > FLOOR_FREE_MM and not landing:
                        il = int(p[:, 2].argmin())
                        zl = float(p[il, 2])
                        if g[key]["floor_z"] is None or zl < g[key]["floor_z"]:
                            g[key]["floor_z"] = round(zl, 1)
                            g[key]["floor_at"] = dict(t=int(t), mat=[round(float(XY[il, 0]), 1), round(float(XY[il, 1]), 1), round(zl, 1)])
                        if zl < FLOOR_TOUCH_MM:
                            g[key]["floor"] += 1
                            hit_now = hit_now or ("%s ↔ 바닥" % label, XY[il], zl)
            if hit_now and first is None:
                first = dict(t=int(t), what=hit_now[0], mat=[round(float(hit_now[1][0]), 1), round(float(hit_now[1][1]), 1), round(float(hit_now[2]), 1)])
    verdicts = {}
    for key, g in G.items():
        g["owners"] = [dict(id=oid, name=name) for oid, name in g.pop("_own")]
        hard = g["arm"]["hit"] + g["wall"]["hit"] + g["floor"]["hit"] + (g["obj_up"]["hit"] + g["obj_up"]["wall"] + g["obj_up"]["floor"] if "obj_up" in g else 0)
        soft = (g["obj"]["hit"] + g["obj"]["wall"] + g["obj"]["floor"]) if "obj" in g else 0
        weak = g["arm"]["weak"] + (g["obj_up"]["weak"] if "obj_up" in g else 0)
        verdicts[key] = "닿음" if hard else ("기울면 닿음" if soft else ("팔 스캔 걸림" if weak else "통과"))
    res = dict(samples=n_s, groups=G, verdict=verdicts, first_hit=first)
    if per_kf:
        f = lambda arr: [None if v > 900 else round(v, 1) for v in arr]   # noqa: E731
        res.update(clear_arm=f(c_arm), clear_obj=f(c_obj), clear_up=f(c_up))
    return res


# ------------------------------------------------------------ 길 단면
def top_maps(vm, ex_cols, rad):
    """발자국(반지름 rad) 아래 꼭대기 높이 맵 (ny, nx) 셋: 실측·모델, 팔만, 그림자. 자기 자리 열과 바닥층은 뺀다."""
    st = vm.state
    shadow, _, _ = vm.shadow_mask()
    zt = vm.z_top()
    iz_floor = int(math.ceil((FLOOR_SKIP_MM - vm.z0) / vm.cell))
    k = int(math.ceil(rad / vm.cell))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    disc = (xx ** 2 + yy ** 2) * vm.cell ** 2 <= rad ** 2
    out = []
    wall = RP.wall_mask(vm)
    for i, a in enumerate(((((st == OCC) & ~vm.weak_mask) | (st == PRIOR)), vm.weak_mask, shadow)):
        a = a.copy()
        a[:iz_floor] = False
        a[:, ex_cols] = False
        if i == 0:
            a |= wall                                        # 상자 벽 (계획기와 같은 벽 셀)
        top = np.where(a.any(axis=0), zt[a.shape[0] - 1 - a[::-1].argmax(axis=0)], 0.0)
        out.append(ndimage.maximum_filter(top, footprint=disc, mode="constant", cval=0.0))
    return out


def profile(vm, P, model, plan, kf, marks, tops, z_g, h):
    """계획기의 길(들어올리기 ~ 상자 안으로)의 단면. 끝 = 그리퍼 끝(FK). 반환 dict(배열은 표본마다)."""
    sols = [s6 for _, rows in plan["steps"] for s6 in rows]
    k0 = marks["k_grasp"]                                   # sols[i] 의 키프레임 번호 = k0 + i
    M = np.array(model["mat_from_base"])
    K = P.K
    s, zt, tt, gs, gw, gh, xy = [], [], [], [], [], [], []
    dist, prev = 0.0, None
    n_lift = len(plan["steps"][0][1]) - 1
    for i in range(len(sols)):
        subs = [0.0] if i == 0 else [k / float(SAMPLES) for k in range(1, SAMPLES + 1)]
        for f in subs:
            a = sols[i - 1] if i else sols[0]
            b = sols[i]
            x, y, z, _ = K.fk(K.servo_to_q([p + (q - p) * f for p, q in zip(a[:5], b[:5])]))
            if prev is not None:
                dist += math.hypot(x - prev[0], y - prev[1])
            prev = (x, y)
            X, Y = M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]
            ix, iy = int(math.floor((X - vm.x0) / vm.cell)), int(math.floor((Y - vm.y0) / vm.cell))
            inside = 0 <= ix < vm.nx and 0 <= iy < vm.ny
            t0 = kf[k0 + i - 1][0] if i else kf[k0][0]
            s.append(round(dist, 1)); zt.append(round(z, 1)); tt.append(int(round(t0 + (kf[k0 + i][0] - t0) * f)))
            gs.append(round(float(tops[0][iy, ix]), 1) if inside else 0.0)
            gw.append(round(float(tops[1][iy, ix]), 1) if inside else 0.0)
            gh.append(round(float(tops[2][iy, ix]), 1) if inside else 0.0)
            xy.append([round(X, 1), round(Y, 1)])
    lo, hi = -z_g - 5.0, -z_g + h                            # 든 물체가 쓰는 높이: 끝 높이에 더하는 값 (route_plan.sweep_cells 와 같다)
    j0 = n_lift * SAMPLES                                    # 들어올린 뒤부터 (계획기의 쓸기 검사 구간)
    best = None
    for j in range(j0, len(s)):
        if gs[j] <= 0.0:
            continue                                         # 발자국 아래에 장애물·벽이 없는 곳(바닥뿐)은 여유를 따지지 않는다
        c = zt[j] + lo - gs[j]
        if best is None or c < best[0]:
            best = (c, j)
    return dict(s=s, zt=zt, t=tt, gs=gs, gw=gw, gh=gh, xy=xy, band=[round(lo, 1), round(hi, 1)], j_lift=j0,
                min_clear=dict(mm=round(best[0], 1), j=best[1], s=s[best[1]], mat=xy[best[1]]) if best else None, length=round(dist, 0))


# ------------------------------------------------------------ 장면
def sim_line(sim):
    """검사 요약 한 줄"""
    out = []
    for key in ("pre", "carry", "post"):
        g = sim["groups"][key]
        txt = "%s %s" % (GROUP_KO[key], sim["verdict"][key])
        det = ["팔 여유 %.0f" % g["arm"]["clear"]]
        if "obj_up" in g:
            det.append("물체 여유 수직 %.0f·고정 %.0f" % (g["obj_up"]["clear"], g["obj"]["clear"]))
            if g["obj_up"]["floor_z"] is not None:
                det.append("물체 바닥 여유 수직 %.0f·고정 %.0f" % (g["obj_up"]["floor_z"], g["obj"]["floor_z"]))
        det.append("벽 %.0f" % g["wall"]["clear"])
        n_hit = g["arm"]["hit"] + g["wall"]["hit"] + g["floor"]["hit"] + (g["obj_up"]["hit"] + g["obj_up"]["wall"] + g["obj_up"]["floor"] if "obj_up" in g else 0)
        if "obj_up" in g and g["obj_up"]["floor"]:
            det.append("든 물체가 바닥에 닿는 표본 %d" % g["obj_up"]["floor"])
        if n_hit:
            det.append("닿은 표본 %d/%d (%s)" % (n_hit, g["n"], ", ".join(o["name"] for o in g["owners"]) or "벽·바닥"))
        if "obj" in g and (g["obj"]["hit"] + g["obj"]["wall"] + g["obj"]["floor"]):
            det.append("고정이면 닿는 표본 %d" % (g["obj"]["hit"] + g["obj"]["wall"] + g["obj"]["floor"]))
        out.append(txt + " [" + ", ".join(det) + "]")
    return " · ".join(out)


def play_item(vm, P, me, cfg, items, walls, plan, kind, model, world, tops, yaw, obj_pts, world_task=None, log=print):
    if not plan or not plan.get("steps"):
        return None
    spec = me["spec"]
    others = [o for o in items if o is not me and o.get("xy") is not None] + walls
    try:
        phases, grip, notes, zs = cycle(P, me, plan, cfg, others, kind)
    except RuntimeError as e:
        log("  %-8s %s 재생 실패: %s" % (C.KO.get(me["cls"], me["cls"]), kind, e))
        return dict(error="앞뒤 동작 IK 실패: %s" % e)
    kf, ranges, marks, tr, mstat = timeline(P, phases, cfg, plan.get("fine"))
    T0 = object_pose0(me, yaw)
    sim = replay_check(world, model, kf, marks, obj_pts, T0, items, tr=tr)
    prof = profile(vm, P, model, plan, kf, marks, tops, float(spec["z"]), float(me["h"]))
    out = dict(kf=kf, tr=tr, motion=mstat, phases=ranges, t_grasp=marks["t_grasp"], t_release=marks["t_release"], total=round(tr[-1][0] / 1000.0, 1), grip=grip, notes=notes,
               heights=zs, sim=sim, profile=prof)
    log("  %-8s %-5s 전체 %.1f s (키프레임 %d, 궤적 %d점: 동작 %d·깎은 모서리 %d·소수 경유점 %d/%d, 표본 %d)  %s" % (
        C.KO.get(me["cls"], me["cls"]), "후보 길" if kind == "route" else "격자", out["total"], len(kf), len(tr), mstat["moves"], mstat["blends"], mstat["fine"], mstat["points"],
        sim["samples"], sim_line(sim)))
    if world_task is not None:
        st = replay_check(world_task[0], model, kf, marks, obj_pts, T0, items, tr=tr)
        st["gone"] = world_task[1]
        out["sim_task"] = st
        log("  %-8s %-5s   └ 작업 순서 기준(%s 없음): %s" % ("", "", ", ".join(world_task[1]), sim_line(st)))
    return out


def task_order(tasks, items):
    """작업 계획 '모두 옮기기' 에서 물체마다 {id: dict(n=순서, gone=[그 전에 자리를 비운 물체 id...])} 또는 {id: dict(excluded=이유)}"""
    out = {}
    if not tasks:
        return out
    t = tasks[0]
    away = []                                              # 잠시 치워져 원래 자리가 빈 물체
    for st in t["steps"]:
        if st.get("status") == "제외":
            out.setdefault(st["id"], dict(excluded=st.get("why") or "제외"))
            continue
        if st["kind"] in ("치우기", "다시 치우기"):
            if st["id"] not in away:
                away.append(st["id"])
        elif st["kind"] == "되돌리기":
            away = [i for i in away if i != st["id"]]
        elif st["kind"] == "옮기기":
            gone = sorted(set(list(st.get("assumed_gone") or []) + [i for i in away if i != st["id"]]))
            out[st["id"]] = dict(n=st["n"], gone=gone)
    return out


def self_columns(vm, it):
    """물체가 차지한 열 (ny, nx): check_scene 이 붙여 둔 자기 자리 (이어진 덩어리 + 중심 둘레)"""
    xs, ys = vm.centers_xy()
    X, Y = np.meshgrid(xs, ys)
    m = it["_self_mask"].copy() if it.get("_self_mask") is not None else np.zeros((vm.ny, vm.nx), bool)
    for (ex, ey), er in (it.get("_self_zone") or []):
        m |= (X - ex) ** 2 + (Y - ey) ** 2 <= er ** 2
    return m


def static_lumps(vm, items):
    """물리 시뮬레이션(sim/mj_play.py)용: 집는 물체의 자리가 아닌 실측 장애물 셀을 열마다 이어진 구간으로 [[X, Y, z0, z1], ...] (매트 좌표 mm, 열 가운데).
    집는 물체는 시뮬레이션에서 움직이는 몸체로 따로 넣으므로 그 자기 자리 열은 뺀다. 팔 스캔만 찍은 셀·모델 채움·관측 자세의 팔 자신·바닥층(10 mm 아래)도 뺀다
    (기구학 재생 검사의 World 와 같은 기준). 남는 것은 검출에 없는 덩어리와 점군 잡음이다."""
    xs, ys = vm.centers_xy()
    X, Y = np.meshgrid(xs, ys)
    cols = (np.abs(X) < ARM_SELF[0]) & (Y < ARM_SELF[1])
    for it in items:
        if it.get("spec"):
            cols |= self_columns(vm, it)
    strong = (vm.state == OCC) & ~vm.weak_mask
    strong[:int(math.ceil((FLOOR_SKIP_MM - vm.z0) / vm.cell))] = False
    strong[:, cols] = False
    out = []
    iy, ix = np.nonzero(strong.any(axis=0))
    for j, i in zip(iy, ix):
        ks = np.nonzero(strong[:, j, i])[0]
        k0 = prev = int(ks[0])
        for k in list(ks[1:]) + [None]:
            if k is None or int(k) != prev + 1:
                out.append([round(float(xs[i]), 1), round(float(ys[j]), 1), round(float(vm.z0 + k0 * vm.cell), 1), round(float(vm.z0 + (prev + 1) * vm.cell), 1)])
                k0 = None if k is None else int(k)
            prev = None if k is None else int(k)
    return out


def play_scene(scene, vm, res, plans, grids, tasks=None, cfg=None, log=print):
    """물체마다 {"route": 재생, "grid": 재생, "shape": 도형, "start": 자리, "self_cols": 자기 자리 열 번호, "order": 작업 순서}. 반환 {id: ...}"""
    cfg = cfg or carry_check.load_cfg()
    P = C.load_pick()
    model = AM.measured_model(cfg)
    items = res["items"]
    walls = SB.wall_items(cfg)
    order = task_order(tasks, items)
    by_id = dict((i.get("id"), i) for i in items if i.get("spec"))
    out = {}
    for me in [i for i in items if i.get("spec")]:
        r_me = SB.object_radius(me)
        ex_cols = self_columns(vm, me)
        world = World(vm, model, ex_cols)
        tops = top_maps(vm, ex_cols, r_me + carry_check.SWEEP_MARGIN)
        sh, yaw = shape_of(me, getattr(scene, "models", None))
        obj_pts = shape_points(sh)
        iy, ix = np.nonzero(ex_cols)
        od = order.get(me["id"]) or {}
        world_task = None
        if od.get("gone"):
            ex2 = ex_cols.copy()
            for oid in od["gone"]:
                if oid in by_id:
                    ex2 |= self_columns(vm, by_id[oid])
            world_task = (World(vm, model, ex2), od["gone"])
        d = dict(shape=sh, start=dict(mat=[round(float(me["mat"][0]), 1), round(float(me["mat"][1]), 1)], yaw=round(yaw, 1)),
                 self_cols=[int(v) for v in (iy * vm.nx + ix)], rad=round(r_me + carry_check.SWEEP_MARGIN, 1), order=od, z_g=float(me["spec"]["z"]), h=round(float(me["h"]), 1))
        for kind, plan in (("route", (plans or {}).get(me["id"])), ("grid", ((grids or {}).get(me["id"]) or {}).get("grid"))):
            d[kind] = play_item(vm, P, me, cfg, items, walls, plan, kind, model, world, tops, yaw, obj_pts, world_task=world_task, log=log)
        out[me["id"]] = d
    return out


def main():
    import map_scene
    import route_plan
    import value_plan
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--cache", default=None, help="맵·물체·계획 피클 (없으면 만들어 저장, 있으면 읽음)")
    ap.add_argument("--replan", action="store_true", help="피클의 맵은 쓰고 계획(route_plan·value_plan)만 다시 세워 저장")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cache and os.path.exists(a.cache):
        with open(a.cache, "rb") as f:
            groups = pickle.load(f)
    else:
        groups = {}
        for folder, d in map_scene.group(a.scenes).items():
            cloud_sc, model_sc = map_scene.pick(d)
            sc = map_scene.Merged(cloud_sc, model_sc, arm_sc=d.get("up_as"))
            vm = build_map.build(sc, log=lambda s: None)
            res = carry_check.check_scene(sc, vm, log=lambda s: None)
            groups[folder] = dict(folder=folder, vm=vm, res=res, objects=sc.objects, models=sc.models)
    dirty = False
    results = {}
    for folder, d in groups.items():
        print("== %s" % folder)

        class _Sc(object):
            objects, models = d["objects"], d["models"]
        if a.replan or "plans" not in d:
            print("동시 이동 계획기 (route_plan):")
            d["plans"] = route_plan.plan_scene(_Sc(), d["vm"], d["res"])
            print("값 맵 + 격자 탐색 (value_plan):")
            d["grids"] = value_plan.compare(_Sc(), d["vm"], d["res"], plans=d["plans"])
            dirty = True
        t0 = time.time()
        print("기구학 재생 검사 (play_plan):")
        if a.replan or "tasks" not in d:
            import task_plan
            d["tasks"] = task_plan.plan_scene(_Sc(), d["vm"], d["res"], plans=d["plans"], log=lambda s: None)
            dirty = True
        results[folder] = play_scene(_Sc(), d["vm"], d["res"], d["plans"], d["grids"], tasks=d["tasks"])
        print("  (%.1f s)" % (time.time() - t0))
    if a.cache and dirty:
        with open(a.cache, "wb") as f:
            pickle.dump(groups, f, protocol=2)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, ensure_ascii=False, separators=(",", ":"))
        print("저장 %s (%d KB)" % (a.json, os.path.getsize(a.json) // 1024))


if __name__ == "__main__":
    main()
