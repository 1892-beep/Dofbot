# -*- coding: utf-8 -*-
"""뚜껑 확인 자세: 관측 자세에서 윗부분이 화면 밖이라 뚜껑 판정을 보류한 병을, 카메라를 그 병 꼭대기로 돌려 다시 본다.

관측 자세(LOOK)의 카메라 보정(extrinsics)과 기구학으로 '카메라가 그리퍼에 어떻게 달려 있는지'(T_tcp_cam)를 구하고,
그것으로 다른 서보 자세에서 카메라가 어디를 보는지 계산한다. 그래서 보정 없이도 병 꼭대기가 화면 어디에 올지 미리 안다.

카메라 화각이 좁아(세로 약 28°) 병 전체(140 mm)를 한 화면에 넣을 수 있는 자세는 팔 범위 안에 없다(2026-12-06 계산).
그래서 병 윗부분(목·뚜껑)만 화면 가운데 위쪽에 오게 1번(방향)과 4번(기울기)을 돌려 찍고, 그 '위쪽 끝'만 본다:
주황이고 좁으면 뚜껑 있음(정상), 좁고 주황이 아니면 뚜껑 없음(결함). 어느 끝이 위인지는 자세로 아니까 cap_check 의
'양 끝이 다 보여야 open' 제한을 여기서는 두지 않는다. 좌표는 이 자세에서 쓰지 않는다(관측 자세 촬영 것을 그대로 쓴다).

흐름(confirm): 보류 병마다 자세 계산 → 경로 검사 → 이동 → 촬영·판정 → 관측 자세 복귀. 결과는 (관측 자세 박스, 판정) 목록으로
돌려주고, VisionThread.cap_override 에 넣어 다시 검출하면 merge 가 그 판정을 쓴다.
가상 장면(--sim)은 다른 자세를 그릴 수 없어 가짜 팔 이동만 하고 판정은 가상 검출기의 참 클래스로 정한다.
계획 모드(dry: 실제 카메라 + 가짜 팔)는 자세를 못 바꾸므로 건너뛴다. 실물 미시험.
"""
from __future__ import print_function
import itertools
import math
import time

import numpy as np

import sort_core as C

DEFAULT = {
    "enable": True,
    "max_bottles": 3,       # 한 번의 관측에서 확인하러 가는 병 수 상한 (병마다 왕복 10초 안팎)
    "settle_s": 1.0,        # 자세 도착 뒤 촬영 전 대기
    "speed": 20.0,          # 이동 속도 (deg/s, SPEED_MAX 이하)
    "top_v": 150,           # 병 꼭대기를 화면 세로 어디에 둘지 (px, 위에서)
    "margin_px": 20,        # 꼭대기 주변(±22 mm)이 화면 가장자리에서 이만큼 안쪽이어야 함
    "match_px": 80,         # 예상 꼭대기 픽셀과 판정한 끝의 허용 거리
    "min_tip_z": 100,       # 확인 자세에서 그리퍼 끝 최소 높이 (mm) - 물체와 부딪히지 않게
    "open_orange": 0.45,    # 위쪽 끝의 주황 비율이 이 이하면 뚜껑 없음. CAP_ORANGE(0.78) 이상이면 뚜껑 있음, 사이는 모름
    "yolo": "yolo",         # 확인 자세 화면의 YOLO 분류(vita500 / defect_cap)를 쓰는 법 (2026-12-08):
                            #   yolo: 색 검사를 쓰지 않고 YOLO 만. 신뢰도 yolo_conf 미만이거나 검출이 없으면 모름 (기본. 실물에서 호박색 병목을
                            #         색 판정이 주황 100 % 로 재어 '뚜껑 있음' 으로 틀렸고 YOLO 는 defect_cap 97 % 로 맞았다 - 2026-12-08 13:45)
                            #   fill: 색 판정이 모름일 때만 YOLO 가 정한다 (색 판정과 어긋나면 색 판정을 쓰고 비고에 적음)
                            #   vote: 색 판정과 YOLO 가 어긋나면 모름으로 둔다 (보수적), 모름이면 YOLO 가 정한다
                            #   off:  YOLO 를 보지 않는다 (이전 동작)
    "yolo_conf": 0.6,       # YOLO 분류를 믿는 최소 신뢰도. 모델은 관측 자세 사진으로만 학습해 확인 자세 화면은 학습 분포 밖이다
}
BOTTLE_H = 140.0
_FR = {}


def settings(cfg):
    s = dict(DEFAULT)
    s.update({k: v for k, v in (cfg.get("cap_look") or {}).items() if not k.startswith("_")})
    return s


# ------------------------------------------------------------------ 기하
def _frames():
    """T_tcp_cam(그리퍼 끝 좌표계에서 본 카메라), T_base_mat(매트 -> 로봇), K, dist, 화면 크기. 저장 보정 기준(refresh 와 무관)."""
    if _FR:
        return _FR
    import cv2
    P = C.load_pick()
    import calib_bridge as B
    import dofbot_kin as K
    m = B._m()
    R, _ = cv2.Rodrigues(m.rvec0)
    T_cam_mat = np.eye(4)
    T_cam_mat[:3, :3], T_cam_mat[:3, 3] = R, m.tvec0.reshape(3)

    def h(X, Y):
        x, y = B.mat_to_base(X, Y)
        return np.array([x, y, 0.0])
    p0, px, py = h(0, 0), h(1, 0), h(0, 1)
    T_base_mat = np.eye(4)
    T_base_mat[:3, 0], T_base_mat[:3, 1], T_base_mat[:3, 3] = px - p0, py - p0, p0
    T_base_tcp = K.fk_matrix(K.servo_to_q(list(P.arm.LOOK)))
    _FR.update(T_tcp_cam=np.linalg.inv(T_base_tcp) @ T_base_mat @ np.linalg.inv(T_cam_mat), T_base_mat=T_base_mat,
               K=m.K, dist=m.dist, size=m.size, kin=K)
    return _FR


def project(servo5, pts):
    """서보 자세에서 매트 좌표 점들(N x 3)의 화면 픽셀(N x 2)과 카메라 앞 거리(N)."""
    import cv2
    F = _frames()
    K = F["kin"]
    T_base_cam = K.fk_matrix(K.servo_to_q(list(servo5))) @ F["T_tcp_cam"]
    Tcm = np.linalg.inv(T_base_cam) @ F["T_base_mat"]
    rv, _ = cv2.Rodrigues(Tcm[:3, :3])
    pts = np.asarray(pts, float).reshape(-1, 3)
    uv = cv2.projectPoints(pts, rv, Tcm[:3, 3], F["K"], F["dist"])[0].reshape(-1, 2)
    Z = (Tcm[:3, :3] @ pts.T + Tcm[:3, 3][:, None])[2]
    return uv, Z


def pose_for(X, Y, h=BOTTLE_H, s=None):
    """매트 (X, Y) 에 선 높이 h 병의 꼭대기를 화면 (가운데, top_v) 근처에 두는 서보 자세 [s1..s5].
    1번은 병 방향으로, 2~4번은 관측 자세 근처(4번 위주)에서 찾는다. 반환 (자세, 꼭대기 예상 픽셀) 또는 None."""
    s = s or DEFAULT
    P = C.load_pick()
    import calib_bridge as B
    F = _frames()
    K = F["kin"]
    W, Hh = F["size"]
    look = list(P.arm.LOOK)
    x, y = B.mat_to_base(X, Y)
    s1 = int(round(90 + math.degrees(math.atan2(y, x))))
    if not 0 <= s1 <= 180:
        return None
    top = [[X, Y, h], [X - 22, Y, h], [X + 22, Y, h], [X, Y - 22, h], [X, Y + 22, h], [X, Y, h - 40]]
    best = None
    for d2, d3, d4 in itertools.product((0, -10, 10), (0, -10, 10), range(-10, 71, 2)):
        pose = [s1, look[1] + d2, look[2] + d3, look[3] + d4, look[4]]
        if not (0 <= pose[1] <= 180 and 0 <= pose[2] <= 180 and -47 <= pose[3] <= 180):
            continue
        tz = K.fk(K.servo_to_q(pose))[2]
        if tz < float(s["min_tip_z"]):
            continue
        uv, Z = project(pose, top)
        if (Z <= 30).any():
            continue
        mg = float(s["margin_px"])
        if not ((uv[:, 0] >= mg) & (uv[:, 0] < W - mg) & (uv[:, 1] >= mg) & (uv[:, 1] < Hh - mg)).all():
            continue
        cost = abs(uv[0, 1] - float(s["top_v"])) + 0.5 * abs(uv[0, 0] - W / 2.0) + 2.0 * (abs(d2) + abs(d3)) + 0.3 * abs(d4)
        if best is None or cost < best[0]:
            best = (cost, pose, (float(uv[0, 0]), float(uv[0, 1])))
    return None if best is None else (best[1], best[2])


# ------------------------------------------------------------------ 이동 (stereo_bridge 와 같은 방식)
def _leg(P, start, s5_to, grip, label):
    pts = [list(v) + [grip] for v in P.joint_path(start[:5], list(s5_to))]
    plan = P.with_orders([(label, pts)], start)
    bad = C.check_traj(plan, start)
    if bad:
        raise RuntimeError("뚜껑 확인 이동 경로 위험: %s" % bad[0])
    return plan


def _go(run, P, start, s5_to, grip, label, log):
    start = [int(v) for v in start]
    target = [int(v) for v in s5_to] + [grip]
    if start[:5] == target[:5]:
        return start
    plan = _leg(P, start, target[:5], grip, label)
    log("  > %s %s" % (label, target[:5]))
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


# ------------------------------------------------------------------ 판정
def _yolo_vote(votes, top_uv, s):
    """확인 자세 화면의 YOLO 검출 중 예상 꼭대기를 품는 병 박스의 분류 -> ("cap"|"open", 분류, 신뢰도). 없으면 None."""
    mp = float(s["match_px"])
    tu, tv = top_uv
    hits = [(box, cls, sc) for box, cls, sc in (votes or []) if cls in ("vita500", "defect_cap")
            and box[0] - mp <= tu <= box[2] + mp and box[1] - mp <= tv <= box[3] + mp]
    if not hits:
        return None
    box, cls, sc = max(hits, key=lambda h: h[2])
    return ("open" if cls == "defect_cap" else "cap"), cls, float(sc)


def with_yolo(res, votes, top_uv, s=None):
    """색 판정(res)에 확인 자세 화면의 YOLO 분류를 결합한다. votes: [(box, 모델 분류, 신뢰도)]. 설정 yolo(yolo/fill/vote/off)·yolo_conf.
    규칙은 관측 자세의 merge 와 같다(sort_core.yolo_cap)."""
    s = s or DEFAULT
    mode = str(s.get("yolo", "yolo")).lower()
    if mode == "off":
        return res
    got = _yolo_vote(votes, top_uv, s)
    if got is None:
        return res
    _yv, cls, sc = got
    return C.yolo_cap(res, cls, sc, mode, float(s.get("yolo_conf", 0.6)))


def judge(frame, boxes, top_uv, s=None, votes=None):
    """확인 자세 촬영에서 병의 '위쪽 끝'을 보고 뚜껑을 정한다. boxes: 그 화면의 병 검출 박스들(없으면 예상 픽셀로 박스를 만든다).
    votes: [(박스, 모델 분류, 신뢰도)] 를 주면 with_yolo 로 YOLO 분류를 결합한다. 반환 dict(verdict, reason)."""
    s = s or DEFAULT
    if votes is not None and str(s.get("yolo", "yolo")).lower() == "yolo":
        # YOLO 만(2026-12-08): 색 검사를 돌리지 않는다. 예상 꼭대기 근처의 병 검출이 없거나 신뢰도가 낮으면 모름
        got = _yolo_vote(votes, top_uv, s)
        if got is None:
            return dict(verdict="unknown", reason="확인 자세: 예상 꼭대기 근처에 병 검출 없음 (YOLO %d개)" % len(votes))
        return C.yolo_cap(dict(verdict="unknown", reason=""), got[1], got[2], "yolo", float(s.get("yolo_conf", 0.6)))
    res = _judge_color(frame, boxes, top_uv, s)
    return with_yolo(res, votes, top_uv, s) if votes is not None else res


def _judge_color(frame, boxes, top_uv, s):
    P = C.load_pick()
    cc = P.cap_check
    H, W = frame.shape[:2]
    tu, tv = top_uv
    cands = [b for b in boxes if b[0] - s["match_px"] <= tu <= b[2] + s["match_px"] and b[1] - s["match_px"] <= tv <= b[3] + s["match_px"]]
    if cands:
        box = min(cands, key=lambda b: abs((b[0] + b[2]) / 2.0 - tu))
        src = "검출 박스"
    else:
        box = [max(0, tu - 70), max(0, tv - 40), min(W - 1, tu + 70), H - 1]
        src = "예상 위치 박스"
    res = cc.check_cap(frame, box)
    ends = res.get("ends") or []
    if not ends:
        return dict(verdict="unknown", reason="확인 자세: %s (%s)" % (res.get("reason") or "끝을 못 찾음", src))
    up = min(ends, key=lambda e: e["tip"][1])                      # 선 병: 화면에서 위쪽 끝이 꼭대기
    dist = math.hypot(up["tip"][0] - tu, up["tip"][1] - tv)
    mp = float(s["match_px"])
    dx, dy = abs(up["tip"][0] - tu), up["tip"][1] - tv                  # dy > 0: 예상보다 화면 아래(= 실제 꼭대기가 낮음)
    # 예상 꼭대기는 병 높이 140 기준이다. 뚜껑 없는 병은 그만큼 낮아 끝이 아래로 벗어나므로(2026-12-08 실물: 82 px, 허용 80), 아래쪽은 2배까지 허용한다
    near = dist <= mp or (dx <= 0.75 * mp and -0.5 * mp <= dy <= 2.0 * mp)
    if not up["visible"] or not near:
        return dict(verdict="unknown", reason="확인 자세: 위쪽 끝이 화면 밖이거나 예상과 %.0f px 다름 (%s)" % (dist, src))
    if up["n"] < 30:
        return dict(verdict="unknown", reason="확인 자세: 끝 전경 부족 (%d px, %s)" % (up["n"], src))
    # 위쪽 끝이 꼭대기인 것은 자세로 아니까 폭(NECK_RATIO)은 보지 않는다: 확인 자세에서는 뚜껑이 카메라에 가까워 몸통보다 넓어 보일 수 있다.
    # 주황이면 뚜껑, 주황이 거의 없으면(유리 병목) 뚜껑 없음, 그 사이(그늘진 뚜껑·빛 비친 병목 0.4~0.76)는 모름으로 둔다.
    if up["orange"] >= cc.CAP_ORANGE:
        return dict(verdict="cap", reason="확인 자세: 끝 주황 {:.0%} 폭 {:.2f} ({})".format(up["orange"], up["ratio"], src))
    if up["orange"] <= float(s["open_orange"]):
        return dict(verdict="open", reason="확인 자세: 끝 주황 {:.0%} 폭 {:.2f} ({})".format(up["orange"], up["ratio"], src))
    return dict(verdict="unknown", reason="확인 자세: 끝 주황 {:.0%} 로 애매함 ({})".format(up["orange"], src))


def _sim_verdict(vision, box):
    """가상 장면: 마지막 촬영의 가상 검출기 참 클래스로 정한다."""
    P = C.load_pick()
    best, iou = None, 0.0
    for o in getattr(vision, "last_raw", []) or []:
        v = P.vision.iou(o["box"], box)
        if v > iou:
            best, iou = o, v
    if best is None or iou < 0.5:
        return dict(verdict="unknown", reason="확인 자세(가상): 대응하는 물체 없음")
    return dict(verdict="open" if best["class"] == "defect_cap" else "cap", reason="확인 자세(가상): 참 클래스 %s" % best["class"])


# ------------------------------------------------------------------ 흐름
def confirm(run, vision, items, cfg, log, mode, tscale=1.0, speed=20.0):
    """보류된 병들을 확인 자세에서 다시 보고 (관측 자세 박스, 판정) 목록을 돌려준다. 끝나면 관측 자세로 돌아온다.
    돌려준 목록을 vision.cap_override 에 넣고 다시 검출하면 그 판정이 쓰인다. 아무것도 안 했으면 []."""
    s = settings(cfg)
    if not s["enable"]:
        return []
    P = C.load_pick()
    targets = [it for it in items if it.get("cap_unknown") and (it.get("base") or it["cls"]) in P.cap_check.BOTTLE_CLASSES
               and not it.get("lying") and it.get("mat") is not None]
    if not targets:
        return []
    if mode == "dry":
        log("뚜껑 확인: 계획 모드(가짜 팔 + 실제 카메라)라 자세를 바꿀 수 없어 건너뜀 (%d개 보류 유지)" % len(targets))
        return []
    targets = targets[:int(s["max_bottles"])]
    now = run.angles()
    if not run.usable() or any(v is None for v in now):
        log("뚜껑 확인: 위치를 모르는 관절이 있어 건너뜀")
        return []
    cur = [int(v) for v in now]
    if not C.at_look(cur):
        log("뚜껑 확인: 관측 자세가 아니라 건너뜀 (%s)" % cur)
        return []
    grip = cur[5]
    sim = getattr(getattr(vision, "det", None), "cap_check", True) is False
    plans = []
    for it in targets:
        X, Y = it["mat"]
        got = pose_for(X, Y, float(it.get("h") or BOTTLE_H), s)
        if got is None:
            log("뚜껑 확인: %s 매트 (X %.0f, Y %.0f) 꼭대기를 볼 자세가 없어 건너뜀" % (C.KO.get(it["cls"], it["cls"]), X, Y))
            continue
        plans.append((it, got[0], got[1]))
    if not plans:
        return []
    # 경로 검사 (실행 전 전체)
    prev = cur
    for it, pose, _ in plans:
        _leg(P, prev, pose, grip, "뚜껑 확인 자세")
        prev = list(pose) + [grip]
    _leg(P, prev, list(P.arm.LOOK), grip, "관측 자세로")
    log("뚜껑 확인: 보류 병 %d개를 확인 자세에서 다시 봅니다 (%s)" % (len(plans), "가상" if sim else "실제 카메라"))
    out = []
    speed0 = run.speed
    run.set_speed(min(C.SPEED_MAX, float(s["speed"]), float(speed)))
    vision.live = False
    try:
        prev = cur
        for it, pose, top_uv in plans:
            X, Y = it["mat"]
            prev = _go(run, P, prev, pose, grip, "뚜껑 확인 자세 (X %.0f, Y %.0f)" % (X, Y), log)
            time.sleep(float(s["settle_s"]) / tscale)
            if sim:
                cap = _sim_verdict(vision, it["box"])
            else:
                vision.refresh_off = True                        # 이 자세는 보정 자세가 아니므로 마커 자세 갱신을 하지 않는다
                try:
                    items2, frame = vision.snapshot(2)
                finally:
                    vision.refresh_off = False
                bottles = [i for i in items2 if (i.get("base") or i["cls"]) in P.cap_check.BOTTLE_CLASSES]
                boxes = [i["box"] for i in bottles]
                votes = [(i["box"], i.get("yolo") or i["cls"], i["score"]) for i in bottles]   # 모델 분류(색 판정이 덮기 전)
                cap = judge(frame, boxes, top_uv, s, votes)
            it["cap"], it["cap_unknown"] = cap, cap["verdict"] == "unknown"
            log("  뚜껑 확인 결과 (X %.0f, Y %.0f): %s - %s" % (X, Y, {"cap": "뚜껑 있음", "open": "뚜껑 없음", "unknown": "여전히 모름"}[cap["verdict"]], cap["reason"]))
            out.append((list(it["box"]), cap))
    finally:
        try:
            _go(run, P, run.angles(), list(P.arm.LOOK), grip, "관측 자세로", log)
        finally:
            run.set_speed(speed0)
    if not C.at_look(run.angles()):
        raise RuntimeError("뚜껑 확인 뒤 관측 자세에 도착하지 못함: %s" % run.angles())
    return out
