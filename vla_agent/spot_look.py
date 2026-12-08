# -*- coding: utf-8 -*-
"""치운 자리 확인 (2026-12-08): 작업 영역 바깥 자리(PL·PR)에 잠시 치운 물체를 되돌리기 전에, 카메라를 그 자리로 돌려 실제 위치를 다시 잰다.
종이컵은 놓을 때 떨어지며 앞으로 더 나가므로(사용자 관찰) 기억한 좌표로 집으면 빗나갈 수 있다. 바깥 자리는 관측 자세의 화면 밖이라 따로 가서 본다.

흐름: 관측 자세 → cap_look.pose_for 로 그 자리(높이 h)가 화면에 들어오는 자세 → 촬영·검출 → 같은 품목 중 예상 픽셀에 가장 가까운 박스 →
박스 가운데를 높이 h/2 평면에 내려 매트 좌표 → 관측 자세로 복귀. 돌려주는 값: (X, Y, 기억한 자리와의 차이 mm) 또는 None(못 봄·자세 없음).
cap_look 과 같은 이동(_go: joint_path + check_traj)·촬영(refresh_off) 방식. 가상 팔(sim)·계획 모드(dry)에서는 None."""
from __future__ import print_function
import math

import numpy as np

import sort_core as C
import cap_look as CL

DEFAULT = {"enable": True, "match_mm": 70.0, "settle_s": 0.8, "speed": 20.0}


def settings(cfg):
    s = dict(DEFAULT)
    s.update({k: v for k, v in ((cfg or {}).get("spot_look") or {}).items() if not k.startswith("_")})
    return s


def unproject(servo5, u, v, z):
    """서보 자세에서 화면 픽셀 (u, v) 의 시선이 매트 높이 z 평면과 만나는 매트 좌표 (X, Y). 카메라 뒤면 None."""
    import cv2
    F = CL._frames()
    K = F["kin"]
    T_base_cam = K.fk_matrix(K.servo_to_q(list(servo5))) @ F["T_tcp_cam"]
    T_cam_mat = np.linalg.inv(T_base_cam) @ F["T_base_mat"]          # 매트 → 카메라
    T_mat_cam = np.linalg.inv(T_cam_mat)                            # 카메라 → 매트
    pt = cv2.undistortPoints(np.array([[[float(u), float(v)]]]), F["K"], F["dist"]).reshape(2)
    d_cam = np.array([pt[0], pt[1], 1.0])
    c = T_mat_cam[:3, 3]
    d = T_mat_cam[:3, :3] @ d_cam
    if abs(d[2]) < 1e-9:
        return None
    t = (float(z) - c[2]) / d[2]
    if t <= 0:
        return None
    p = c + t * d
    return float(p[0]), float(p[1])


def locate(run, vision, base, X, Y, h, cfg, log, mode, tscale=1.0, speed=20.0):
    """치운 자리 (X, Y) 의 품목 base(높이 h)를 확인 자세에서 보고 실제 (X2, Y2, 차이 mm) 를 돌려준다. 끝나면 관측 자세로 돌아온다."""
    s = settings(cfg)
    if not s["enable"] or mode != "execute":
        return None
    P = C.load_pick()
    now = run.angles()
    if not run.usable() or any(v is None for v in now):
        log("치운 자리 확인: 위치를 모르는 관절이 있어 건너뜀")
        return None
    cur = [int(v) for v in now]
    if not C.at_look(cur):
        log("치운 자리 확인: 관측 자세가 아니라 건너뜀 (%s)" % cur)
        return None
    got = CL.pose_for(X, Y, float(h), CL.settings(cfg))
    if got is None:
        log("치운 자리 확인: (X %.0f, Y %.0f) 를 볼 자세가 없어 기억한 좌표로 집습니다" % (X, Y))
        return None
    pose, _ = got
    grip = cur[5]
    speed0 = run.speed
    run.set_speed(min(C.SPEED_MAX, float(s["speed"]), float(speed)))
    vision.live = False
    out = None
    try:
        CL._go(run, P, cur, pose, grip, "치운 자리 확인 자세 (X %.0f, Y %.0f)" % (X, Y), log)
        import time
        time.sleep(float(s["settle_s"]) / tscale)
        vision.refresh_off = True                                   # 보정 자세가 아니므로 마커 자세 갱신을 하지 않는다
        try:
            items2, frame = vision.snapshot(2)
        finally:
            vision.refresh_off = False
        now2 = [int(v) for v in run.angles()]
        exp_uv, _ = CL.project(now2, [[X, Y, float(h) / 2.0]])
        eu, ev = float(exp_uv[0, 0]), float(exp_uv[0, 1])
        cands = [i for i in items2 if (i.get("base") or i.get("cls")) == base and i.get("box") is not None]
        best = None
        for i in cands:
            b = i["box"]
            cu, cv = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            p = unproject(now2, cu, cv, float(h) / 2.0)
            if p is None:
                continue
            d = math.hypot(p[0] - X, p[1] - Y)
            if best is None or d < best[0]:
                best = (d, p, (cu, cv))
        if best is None:
            log("치운 자리 확인: 화면에 %s 가 없음 (예상 픽셀 %.0f, %.0f; 검출 %s) → 기억한 좌표로 집습니다"
                % (C.KO.get(base, base), eu, ev, [i.get("cls") for i in items2]))
        elif best[0] > float(s["match_mm"]):
            log("치운 자리 확인: 가장 가까운 %s 가 %.0f mm 떨어져 있어(허용 %.0f) 기억한 좌표로 집습니다" % (C.KO.get(base, base), best[0], s["match_mm"]))
        else:
            out = (best[1][0], best[1][1], best[0])
            log("치운 자리 확인: 기억 (X %.0f, Y %.0f) → 실제 (X %.0f, Y %.0f), 차이 %.0f mm" % (X, Y, out[0], out[1], out[2]))
    finally:
        try:
            CL._go(run, P, run.angles(), list(P.arm.LOOK), grip, "관측 자세로", log)
        finally:
            run.set_speed(speed0)
            vision.live = True
    if not C.at_look(run.angles()):
        raise RuntimeError("치운 자리 확인 뒤 관측 자세에 도착하지 못함: %s" % run.angles())
    return out
