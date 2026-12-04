# -*- coding: utf-8 -*-
"""모션 스테레오 높이 맵을 분류 작업에 잇는 다리 (VLA_pipeline_v2.md 2-2, 2-3).

- scan(run, camera, cfg, log): 관측 자세에서 1번 관절만 돌려 쌍을 찍고(motion_stereo/stereo_capture.py 의 --scan 과 같은 자세·파일 형식)
  stereo_capture.merge_scan 으로 높이 맵을 만든다. 구동은 sort_core 의 run_plan(TrajRunner) 을 그대로 쓴다(관절 보간 계획 → check_traj → run_plan).
  실패하면 None 을 돌려주고, 쓰는 쪽은 클래스 상수(sort_core.DIM)로 돌아간다.
- apply_heights(items, hm, cfg): 물체의 h 를 실측 높이로 덮어쓰고, 검출되지 않은 장애물 덩어리를 items 에 물체 항목으로 끼워 넣는다.
- cell_empty(hm, mat_xy, cfg): 그 자리(매트 좌표)가 비었는지 (높이 < obstacle_mm).
- wall_items(cfg, gp, neighbor_mm): 상자 벽을 clearance() 가 보도록 물체 항목으로 만든다.

sort_core.py 는 수정하지 않는다. Python 3.6.
"""
from __future__ import print_function
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
for _p in (os.path.join(SRC, "l2_sort_v2"), os.path.join(SRC, "motion_stereo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sort_core as C  # noqa: E402

DEFAULT = {
    "enabled": False,
    "centers": [-18, 0, 18],      # 1번 회전 중심 (deg). 2026-12-04 결정: 작업 영역 X ±150, Y 150~300 은 세 쌍이면 된다
    "yaw": 8,                     # 쌍마다 1번 ±yaw
    "approach_back": 6,           # A 자세 앞에 1번을 이만큼 아래로 갔다가 올라온다 (유격 방향 통일, stereo_capture.APPROACH_BACK)
    "settle_s": 0.5,
    "axis_fit": True,
    "web": False,                 # 뷰어용 web/ 내보내기(약 2.4초). 실행 중엔 끄고, 보려면 stereo_capture.py --merge-only DIR --axis-fit
    "bounds": [-150, 150, 150, 300],   # 작업 영역 (매트 X0, X1, Y0, Y1)
    "cell_mm": 5,
    "obstacle_mm": 10,
    "min_valid": 0.3,             # 작업 영역 관측 셀 비율이 이보다 낮으면 실패
    "speed": 45,
    "out_dir": None,              # 결과 폴더 (기본 vla_agent/runs/stereo_<시각>)
    "blob_min_cells": 4,          # 미검출 장애물로 볼 최소 셀 수
    "object_r_mm": 30,            # 검출 물체 중심에서 이 거리 안의 장애물 셀은 그 물체로 본다
}


def settings(cfg):
    s = dict(DEFAULT)
    s.update({k: v for k, v in (cfg.get("stereo") or {}).items() if not k.startswith("_")})
    return s


# ------------------------------------------------------------------ 촬영
def _fresh_frame(camera, settle, min_new=2, wait=3.0):
    """stereo_capture.fresh_frame 과 같다: settle 초 쉰 뒤 count 가 min_new 이상 는 새 프레임"""
    time.sleep(settle)
    _, c0, status, _ = camera.latest()
    t0 = time.time()
    while time.time() - t0 < wait:
        frame, c, status, _ = camera.latest()
        if frame is not None and c >= c0 + min_new:
            return frame.copy()
        time.sleep(0.01)
    raise RuntimeError("카메라 프레임 없음 (%s)" % status)


def _leg(P, start, s5_to, grip, label):
    """start(서보 6개) -> s5_to(서보 5개) 관절 보간 계획. check_traj 를 통과해야 한다."""
    pts = [list(v) + [grip] for v in P.joint_path(start[:5], list(s5_to))]
    plan = P.with_orders([(label, pts)], start)
    bad = C.check_traj(plan, start)
    if bad:
        raise RuntimeError("스테레오 이동 경로 위험: %s" % bad[0])
    return plan


def _go(run, P, start, s5_to, grip, label, log):
    """관절 보간 계획을 run_plan 으로 보내고 도착 각도를 돌려준다."""
    start = [int(v) for v in start]
    target = [int(v) for v in s5_to] + [grip]
    if start[:5] == target[:5]:
        return start
    plan = _leg(P, start, target[:5], grip, label)
    log("  > %s" % label)
    C.run_plan(plan, start, run)
    run.drain()
    now = run.angles()
    if any(v is None for v in now):
        raise RuntimeError("%s 뒤 각도를 읽지 못함" % label)
    now = [int(v) for v in now]
    for i in range(5):
        if abs(now[i] - target[i]) > P.SMOOTH_TOL:
            raise RuntimeError("%s: %d번 목표 %d° 인데 %d° - 정지" % (label, i + 1, target[i], now[i]))
    return now


def scan(run, camera, cfg, log=print, execute=True):
    """관측 자세에서 세 쌍(기본)을 찍어 높이 맵을 만든다. 끝나면 관측 자세로 돌아온다.
    반환: HeightMap 또는 None (실패. 이유는 log 에). run 은 sort_core.TrajRunner, camera 는 latest() 가 있는 객체.
    execute=False 면 팔을 움직이지 않고 계획만 검사한다(None 반환)."""
    import numpy as np
    import cv2
    s = settings(cfg)
    if not s["enabled"]:
        return None
    P = C.load_pick()
    look = list(P.arm.LOOK)
    now = run.angles()
    if not run.usable() or any(v is None for v in now):
        log("스테레오: 위치를 모르는 관절이 있어 건너뜀")
        return None
    cur = [int(v) for v in now]
    if not C.at_look(cur):
        log("스테레오: 관측 자세가 아니라 건너뜀 (%s)" % cur)
        return None
    grip = cur[5]
    yaw = int(s["yaw"])
    pairs = []
    for c in s["centers"]:
        c = int(round(c))
        pa, pb = [look[0] + c - yaw] + look[1:], [look[0] + c + yaw] + look[1:]
        if not (0 <= pa[0] <= 180 and 0 <= pb[0] <= 180):
            log("스테레오: 1번 범위 밖 (중심 %+d°) - 건너뜀" % c)
            return None
        pairs.append((c, pa, pb))
    # 경로 검사 (실행 전 전체)
    prev = cur
    for c, pa, pb in pairs:
        pre = [max(0, pa[0] - int(s["approach_back"]))] + pa[1:]
        for tgt, lab in ((pre, "접근"), (pa, "A"), (pb, "B")):
            _leg(P, prev, tgt, grip, "중심 %+d° %s" % (c, lab))
            prev = list(tgt) + [grip]
    _leg(P, prev, look, grip, "관측 자세로")
    if not execute:
        log("스테레오: 계획 검사 통과 (쌍 %d개, 1번 %s)" % (len(pairs), [(pa[0], pb[0]) for _, pa, pb in pairs]))
        return None

    out = s.get("out_dir") or os.path.join(HERE, "runs", time.strftime("stereo_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    import stereo_capture as SC
    import jetson_adapter as JA
    import motion_stereo as ms
    cam_model, mm = JA.load_defaults()
    t_start = time.time()
    speed0 = run.speed
    run.set_speed(min(C.SPEED_MAX, float(s["speed"])))
    try:
        prev = cur
        for c, pa, pb in pairs:
            sub = os.path.join(out, "scan", "c%+03d" % c)
            os.makedirs(sub, exist_ok=True)
            recs = []
            pre = [max(0, pa[0] - int(s["approach_back"]))] + pa[1:]
            prev = _go(run, P, prev, pre, grip, "중심 %+d° 접근 %s" % (c, pre), log)
            prev = _go(run, P, prev, pa, grip, "중심 %+d° A 자세 %s" % (c, pa), log)
            for lab, s5, path in (("A", pa, os.path.join(sub, "A.jpg")),):
                frame = _fresh_frame(camera, float(s["settle_s"]))
                cv2.imwrite(path, frame)
                pose, info = ms.estimate_pose_aruco(frame, cam_model, mm)
                recs.append({"label": lab, "planned": list(s5), "tries": [{"servo_cmd": list(s5), "servo_read": run.angles(),
                             "markers": info["markers_used"], "reproj_px": info["reproj_err_px"]}]})
                log("  %s: 마커 %s 재투영 %s px" % (lab, info["markers_used"], info["reproj_err_px"]))
            prev = _go(run, P, prev, pb, grip, "중심 %+d° B 자세 %s" % (c, pb), log)
            frame = _fresh_frame(camera, float(s["settle_s"]))
            cv2.imwrite(os.path.join(sub, "B.jpg"), frame)
            pose, info = ms.estimate_pose_aruco(frame, cam_model, mm)
            recs.append({"label": "B", "planned": list(pb), "tries": [{"servo_cmd": list(pb), "servo_read": run.angles(),
                         "markers": info["markers_used"], "reproj_px": info["reproj_err_px"]}]})
            log("  B: 마커 %s 재투영 %s px" % (info["markers_used"], info["reproj_err_px"]))
            with open(os.path.join(sub, "poses.json"), "w") as f:
                json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": "yaw", "center": c, "yaw": [-yaw, yaw], "poses": recs},
                          f, ensure_ascii=False, indent=1)
        _go(run, P, prev, look, grip, "관측 자세로", log)
        with open(os.path.join(out, "scan.json"), "w") as f:
            json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "centers": [c for c, _, _ in pairs], "yaw": [-yaw, yaw]}, f)
    finally:
        run.set_speed(speed0)
    t_cap = time.time() - t_start
    if not C.at_look(run.angles()):
        raise RuntimeError("스테레오 뒤 관측 자세로 돌아오지 못함: %s" % run.angles())
    log("스테레오 촬영 %.0f초 (쌍 %d개) → %s" % (t_cap, len(pairs), out))
    hm = compute(out, s, log)
    log("스테레오 전체 %.0f초" % (time.time() - t_start))
    return hm


def compute(out, s, log=print):
    """찍어 둔 스캔 폴더를 stereo_capture.merge_scan 으로 계산해 HeightMap 으로. 실패하면 None."""
    import numpy as np
    import stereo_capture as SC
    import motion_stereo as ms
    yaw = int(s["yaw"])
    SC.YAW_A, SC.YAW_B = -yaw, yaw
    t = time.time()
    devnull = None
    try:
        SC.merge_scan(out, axis_fit=bool(s["axis_fit"]), web=bool(s.get("web", False)))
    except SystemExit as e:
        log("스테레오 계산 실패: %s" % e)
        return None
    except Exception as e:
        log("스테레오 계산 오류: %s" % e)
        return None
    path = os.path.join(out, "height_map.npy")
    if not os.path.exists(path):
        log("스테레오: height_map.npy 없음")
        return None
    h = np.load(path)
    (bx0, bx1), (by0, by1) = SC.MAP_BOUNDS
    hm = ms.HeightMap(bx0, by0, 5.0, h.astype(np.float32), np.zeros(h.shape, np.int32))
    x0, x1, y0, y1 = s["bounds"]
    sub = _window(hm, x0, x1, y0, y1)
    valid = float(np.isfinite(sub).mean()) if sub.size else 0.0
    log("스테레오 계산 %.0f초: 작업 영역 관측 셀 %.0f %% (기준 %.0f %%)" % (time.time() - t, valid * 100, s["min_valid"] * 100))
    if valid < float(s["min_valid"]):
        log("스테레오: 관측 셀이 모자라 높이 맵을 쓰지 않음")
        return None
    hm.valid = valid
    hm.out_dir = out
    return hm


# ------------------------------------------------------------------ 높이 맵 읽기
def _idx(hm, X, Y):
    ix = int(math.floor((X - hm.x0) / hm.cell))
    iy = int(math.floor((Y - hm.y0) / hm.cell))
    ny, nx = hm.height.shape
    if 0 <= ix < nx and 0 <= iy < ny:
        return iy, ix
    return None


def _window(hm, x0, x1, y0, y1):
    ny, nx = hm.height.shape
    ix0 = max(0, int(math.floor((x0 - hm.x0) / hm.cell)))
    ix1 = min(nx, int(math.ceil((x1 - hm.x0) / hm.cell)))
    iy0 = max(0, int(math.floor((y0 - hm.y0) / hm.cell)))
    iy1 = min(ny, int(math.ceil((y1 - hm.y0) / hm.cell)))
    return hm.height[iy0:iy1, ix0:ix1]


def height_at(hm, mat_xy, r_mm=15.0, pct=90):
    """매트 좌표 둘레 r_mm 안 셀 높이의 pct 백분위 (mm). 관측 셀이 없으면 None."""
    import numpy as np
    X, Y = mat_xy
    w = _window(hm, X - r_mm, X + r_mm, Y - r_mm, Y + r_mm)
    v = w[np.isfinite(w)]
    if v.size == 0:
        return None
    return float(np.percentile(v, pct))


def cell_empty(hm, mat_xy, cfg, r_mm=15.0):
    """그 자리가 비었나. (True/False, 높이 mm 또는 None). 관측 셀이 없으면 (None, None) - 판단 보류."""
    s = settings(cfg)
    h = height_at(hm, mat_xy, r_mm, pct=90)
    if h is None:
        return None, None
    return h < float(s["obstacle_mm"]), h


def apply_heights(items, hm, cfg, log=None):
    """items 의 h 를 실측(셀 90 백분위)으로 덮어쓰고, 검출되지 않은 장애물 덩어리를 items 에 더한다. 돌려주는 값: 더한 장애물 수.
    높이 맵이 없으면 아무것도 바꾸지 않는다."""
    if hm is None:
        return 0
    import numpy as np
    s = settings(cfg)
    for it in items:
        if it.get("mat") is None:
            continue
        h = height_at(hm, it["mat"], r_mm=s["object_r_mm"] * 0.6)
        if h is not None and h >= float(s["obstacle_mm"]) * 0.5:
            it["h_measured"], it["h_class"] = h, it["h"]
            it["h"] = max(float(h), 5.0)
            if log and abs(h - it["h_class"]) > 15:
                log("  높이 실측 %s: 상수 %.0f → %.0f mm" % (C.KO.get(it["cls"], it["cls"]), it["h_class"], h))
    # 미검출 장애물: 작업 영역 안 obstacle_mm 넘는 셀 중 검출 물체 근처가 아닌 것을 덩어리로 묶는다
    x0, x1, y0, y1 = s["bounds"]
    mask = hm.obstacle_mask(float(s["obstacle_mm"]))
    ny, nx = mask.shape
    ix0, ix1 = max(0, int((x0 - hm.x0) / hm.cell)), min(nx, int((x1 - hm.x0) / hm.cell))
    iy0, iy1 = max(0, int((y0 - hm.y0) / hm.cell)), min(ny, int((y1 - hm.y0) / hm.cell))
    known = [it["mat"] for it in items if it.get("mat") is not None]
    cells = []
    for iy in range(iy0, iy1):
        for ix in range(ix0, ix1):
            if not mask[iy, ix]:
                continue
            X, Y = hm.cell_center(iy, ix)
            if any(math.hypot(X - kx, Y - ky) < s["object_r_mm"] for kx, ky in known):
                continue
            cells.append((iy, ix))
    blobs = _blobs(cells)
    from calib_bridge import mat_to_base
    added = 0
    for b in blobs:
        if len(b) < int(s["blob_min_cells"]):
            continue
        pts = [hm.cell_center(iy, ix) for iy, ix in b]
        X = sum(p[0] for p in pts) / len(pts)
        Y = sum(p[1] for p in pts) / len(pts)
        h = float(np.nanmax([hm.height[iy, ix] for iy, ix in b]))
        items.append(dict(cls="obstacle", score=1.0, box=None, status="obstacle", base=None, guessed=False, cap_unknown=False, cap=None,
                          xy=mat_to_base(X, Y), mat=(X, Y), gp=None, dest=None, ok=False, note="미검출 장애물 (높이 맵)", cost=None,
                          spec=None, h=h, cells=len(b)))
        added += 1
        if log:
            log("  미검출 장애물: 매트 (%.0f, %.0f) 높이 %.0f mm, 셀 %d개" % (X, Y, h, len(b)))
    return added


def _blobs(cells):
    """4-이웃으로 이어진 셀 묶음"""
    todo, out = set(cells), []
    while todo:
        seed = todo.pop()
        blob, stack = [seed], [seed]
        while stack:
            iy, ix = stack.pop()
            for n in ((iy + 1, ix), (iy - 1, ix), (iy, ix + 1), (iy, ix - 1)):
                if n in todo:
                    todo.discard(n)
                    blob.append(n)
                    stack.append(n)
        out.append(blob)
    return out


# ------------------------------------------------------------------ 상자 벽
BOX_GEOM = {"inner": [120, 80], "wall_h": 60, "wall_t": 5, "margin": 15, "floor_clear": 5}


def box_geom(cfg):
    g = dict(BOX_GEOM)
    g.update({k: v for k, v in (cfg.get("box_geom") or {}).items() if not k.startswith("_")})
    return g


def wall_points(cfg, box, step_mm=10.0):
    """상자 벽 가운데선의 점들 (로봇 좌표). inner = [x 방향 안쪽 길이, y 방향 안쪽 길이]."""
    P = C.load_pick()
    g = box_geom(cfg)
    c = P.BOX.get(box)
    if c is None:
        return []
    hx, hy = g["inner"][0] / 2.0 + g["wall_t"] / 2.0, g["inner"][1] / 2.0 + g["wall_t"] / 2.0
    pts = []
    n = max(1, int(round(2 * hx / step_mm)))
    for k in range(n + 1):
        x = c[0] - hx + 2 * hx * k / float(n)
        pts.append((x, c[1] - hy))
        pts.append((x, c[1] + hy))
    n = max(1, int(round(2 * hy / step_mm)))
    for k in range(n + 1):
        y = c[1] - hy + 2 * hy * k / float(n)
        pts.append((c[0] - hx, y))
        pts.append((c[0] + hx, y))
    return pts


def wall_items(cfg, gp=None, neighbor_mm=None):
    """상자 벽을 clearance() 가 '키 큰 물체' 로 보게 하는 물체 항목들. gp(집는 점) 둘레 neighbor_mm 안의 점은 뺀다
    (벽이 바로 옆이라고 '그것부터' 로 미루지 않게. 들고 가는 길의 높이 검사에는 남은 점으로 충분하다)."""
    P = C.load_pick()
    g = box_geom(cfg)
    out = []
    for box in ("left", "right"):
        for x, y in wall_points(cfg, box):
            if gp is not None and neighbor_mm and math.hypot(x - gp[0], y - gp[1]) < neighbor_mm:
                continue
            out.append(dict(cls="box_wall", score=1.0, box=None, status="wall", base=None, guessed=False, cap_unknown=False, cap=None,
                            xy=(x, y), mat=None, gp=None, dest=None, ok=False, note="%s 상자 벽" % box, cost=None, spec=None, h=float(g["wall_h"])))
    return out


def slot_clearance(cfg, box, slot, radius):
    """상자 자리(slot 번호)에 반지름 radius 물체를 놓을 때 벽까지의 여유 (mm, 음수면 벽에 걸침)"""
    P = C.load_pick()
    g = box_geom(cfg)
    dx, dy = P.BOX_SLOTS[slot % len(P.BOX_SLOTS)]
    return min(g["inner"][0] / 2.0 - abs(dx), g["inner"][1] / 2.0 - abs(dy)) - radius


def object_radius(it):
    d = C.DIM.get(it.get("base") or "", None)
    if it.get("lying"):
        return 70.0           # 누운 병: 길이 141 의 절반
    return max(d[0], d[1]) if d else 25.0


def drop_check(cfg, spec):
    """놓기 높이 검사: 물체 바닥(놓기 높이 - 매달린 길이 z)이 상자 바닥 위 floor_clear 이상인가. (문제 또는 None)
    벽을 넘는 높이는 wall_items 를 clearance 에 넣어 safe 로 보장한다 (safe >= z + wall_h + margin)."""
    g = box_geom(cfg)
    bottom = float(spec["drop"]) - float(spec["z"])
    if bottom < float(g["floor_clear"]):
        return "놓기 높이 %.0f 에서 물체 바닥이 상자 바닥 위 %.0f mm (여유 %.0f 필요)" % (spec["drop"], bottom, g["floor_clear"])
    return None
