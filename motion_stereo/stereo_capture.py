#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""정면 한 방향 모션 스테레오 한 쌍 촬영 (JETSON_TEST_REQUEST.md 2-3) 와 pair 실행 (2-4). Python 3.6.

기본 실행은 계획만 출력한다 (팔·카메라와 통신하지 않음). --execute 가 있어야 움직이고, MOVE 를 입력해야 한다.

자세 A/B 를 고른 근거 (2026-12-03, dofbot_kin 계산 + extrinsics.yaml 의 카메라 자세):
  - 요청 문서의 "TCP 를 매트 X ±30 mm 평행이동" 은 이 로봇에서 1번 관절 ±18.8° 회전이 된다 (LOOK 의 TCP 가 1번 축에서
    88 mm, 카메라는 48 mm 뿐). 카메라는 15 mm 만 옆으로 가고 시선이 19° 돌아가 "1번 관절 회전" 과 같은 사용 불가 조건이다.
  - 대신 팔 평면(매트 Y-Z) 안에서 광축(수평 아래 49.8°)에 수직인 방향 perp = (0, 0.765, 0.644) 으로 그리퍼 기울기(pitch)를
    유지한 채 TCP 를 옮긴다. 카메라도 같은 양만큼 평행이동하고 시선은 그대로다 (영상 세로 방향 베이스라인).
      (처음 계획: A +15 / B -40 → 실물에서 B 의 기울기가 9.5° 어긋나 실패. 지금 값은 SHIFT_A / SHIFT_B 주석 참고)
      세 번째(위 값)는 3번 8° 에서 모터 하우징이 걸렸다. 지금 기본(MODE="yaw")은 1번(베이스 회전)만 ±8° 돌린다 - MODE 주석 참고
구동: touch_test.py 와 같은 방식 (경유점마다 1~5번 write6, 속도 45°/s 이하, hardware.lock, 경유점마다 읽어 8° 넘게 다르면 정지,
  실행 전 끝 높이 검사). 관측 자세(LOOK)에서 시작해야 하고, 끝나면 LOOK 으로 돌아온다. 6번(그리퍼)은 읽은 값을 그대로 보낸다.
카메라: servo_ui/camera_view.Camera 스레드로 계속 읽고, 멈춘 뒤 --settle 초 기다린 다음 카운터가 2번 바뀐 프레임을 저장한다.

  cd ~/src/motion_stereo
  python3 stereo_capture.py                       # 계획만 (자세 A/B, 경로, 예상 베이스라인)
  python3 stereo_capture.py --execute             # LOOK → A 촬영 → B 촬영 → LOOK, 그 뒤 pair 실행
  python3 stereo_capture.py --execute --no-pair   # 촬영만
  python3 stereo_capture.py --pair-only out_pair  # 이미 찍은 A.jpg B.jpg 로 pair 만
  python3 stereo_capture.py --execute --scan=-50,-25,0,25,50   # 정면 약 120° 스캔: 1번 중심마다 ±8° 쌍을 찍어 한 맵으로 합침 (약 40 초)
  python3 stereo_capture.py --merge-only out_pair             # 찍어 둔 스캔(out_pair/scan/c*/)을 다시 계산해 합치기만
  (--scan 값이 - 로 시작하면 반드시 = 로 붙여 쓴다. 측면 쌍은 마커가 안 보일 수 있고 그때는 관측 자세 보정값 + 1번 명령 각도로 자세를 잡는다)
주의: 4번이 0° 아래인 자세들이다. 처음 실행할 때 링크·그리퍼가 걸리지 않는지 지켜보고, 걸리는 소리가 나면 Ctrl+C.
"""
from __future__ import print_function
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("servo_ui", os.path.join("calib", "homography"), "calib"):
    p = os.path.join(os.path.expanduser("~/src"), sub)
    if p not in sys.path:
        sys.path.insert(0, p)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

LOOK = [90, 130, 38, -39, 90]
CALIB_DIR_WEB = os.environ.get("DOFBOT_CALIB_DIR", os.path.expanduser("~/src/calib"))
YAW_SCALE = 1.0                                # 1번 명령 회전각 → 실제 회전각 비율(마커 없는 쌍에만 쓰임).
# 2026-12-03: 단일 쌍(LOOK→A 내려갔다 B 로 올라감, 방향 반전)은 7자유도 맞춤 실측이 14.7°(명령 16°) 로 0.919 였지만, 스캔(한 방향으로 계속 돎)은
#   마커 기준 약 16° 였다. 1번 유격이 방향 반전 때만 1.3° 를 먹는 것으로 보인다. 그래서 스캔은 A 자세를 항상 같은 방향(아래→위)에서
#   접근하게 하고(APPROACH_BACK) 비율은 1.0 으로 둔다. 0.919 로 고정해 스캔을 합치자 테이블이 -18 mm 로 더 나빠졌다(기록용).
APPROACH_BACK = 6                              # 스캔에서 A 자세로 가기 전에 1번을 이만큼 아래로 갔다가 올라온다(유격을 한쪽으로 몰아 두기)
CLEAN = True                                   # 경계 번짐(치마) 후처리와 strict SGBM. --no-clean 으로 끈다 (2026-12-03)
MAP_BOUNDS = ((-300.0, 300.0), (0.0, 300.0))   # 높이 맵·뷰어의 전체 범위 (매트 mm). 2026-12-03 사용자 요청으로 X ±300, Y 0~300 으로 확장
FINGER_ZONE = (170.0, 100.0)                   # 화면 아래 그리퍼 손가락: 매트 y < 170 이면서 높이 > 100 mm 인 점은 버린다 (실물 4회 모두 y 125~160, 165~175 mm)


def ramp_keep(disp, max_grad=1.0, grow=1):
    """시차 영상에서 경사(ramp)·불연속 가장자리를 뺀다. 평면은 기울기가 작고(테이블 약 0.17 px/px) 물체 경계의 번짐은 0.7~1 이다.
    반환: 유효 픽셀(시차 finite)과 같은 순서의 keep 마스크 (points_table 과 길이가 같다)."""
    import cv2
    d = np.where(np.isfinite(disp), disp, 0).astype(np.float32)
    gx = np.abs(cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)) / 8.0
    gy = np.abs(cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    bad = ((gx > max_grad) | (gy > max_grad)).astype(np.uint8)
    bad = cv2.dilate(bad, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    return (bad.ravel() == 0)[np.isfinite(disp).ravel()]


def remove_skirt(p, rgb, cell=5.0, high=15.0, frac=0.6, min_pts=4, grow=1):
    """물체 발자국 밖에 떠 있는 점(치마) 제거. 5 mm 셀마다 높은(>high) 점의 비율이 frac 이상이면 물체 셀로 보고 grow 셀 넓힌다.
    그 밖의 높은 점은 버린다. 반환 (p, rgb, 버린 점 수)."""
    import cv2
    if len(p) == 0:
        return p, rgb, 0
    (x0, x1), (y0, y1) = MAP_BOUNDS
    nx, ny = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1
    ix = np.clip(((p[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((p[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    key = iy * nx + ix
    tot = np.bincount(key, minlength=nx * ny)
    hi = np.bincount(key[p[:, 2] > high], minlength=nx * ny)
    obj = ((tot >= min_pts) & (hi >= frac * np.maximum(tot, 1))).reshape(ny, nx).astype(np.uint8)
    obj = cv2.dilate(obj, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)).ravel() > 0
    keep = ~((p[:, 2] > high) & ~obj[key])
    return p[keep], rgb[keep], int((~keep).sum())


def level_table(p, thr=25.0, iters=3, min_pts=2000, max_tilt=5.0, max_off=40.0):
    """점군에서 테이블 평면(z≈0 근처 점)을 맞춰 그 평면이 정확히 z=0 이 되게 점군 전체를 돌리고 옮긴다.
    스캔의 측면 쌍은 관측 자세 보정값으로 자세를 잡아 쌍마다 몇 mm~20 mm 의 높이 오프셋과 약간의 기울기가 남았다(2026-12-03 실물).
    매트가 화면 대부분을 차지하므로 평면 맞춤이 안정적이다. 반환 (p, info dict) - 못 맞추면 그대로 돌려준다."""
    import math
    if len(p) < min_pts:
        return p, dict(applied=False, reason="점 부족")
    sel = np.abs(p[:, 2]) < thr
    coef = None
    for _ in range(iters):
        q = p[sel]
        if len(q) < min_pts:
            return p, dict(applied=False, reason="테이블 점 부족")
        A = np.c_[q[:, 0], q[:, 1], np.ones(len(q))]
        coef = np.linalg.lstsq(A, q[:, 2], rcond=-1)[0]
        resid = p[:, 2] - (coef[0] * p[:, 0] + coef[1] * p[:, 1] + coef[2])
        s = max(6.0, 2.0 * float(np.std(resid[sel])))
        sel = np.abs(resid) < s
    a, b, d = [float(v) for v in coef]
    tilt = math.degrees(math.atan(math.hypot(a, b)))
    off = a * 0.0 + b * 200.0 + d                       # 작업 영역 가운데(y 200) 에서의 높이 오프셋
    if tilt > max_tilt or abs(off) > max_off:
        return p, dict(applied=False, reason="기울기 %.1f° / 오프셋 %.0f mm 가 한계 밖" % (tilt, off), tilt=tilt, offset=off)
    n = np.array([-a, -b, 1.0]); n /= np.linalg.norm(n)
    ez = np.array([0.0, 0.0, 1.0])
    axis = np.cross(n, ez); sa = np.linalg.norm(axis); ca = float(n @ ez)
    if sa < 1e-9:
        R = np.eye(3)
    else:
        k = axis / sa; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + sa * K + (1 - ca) * K @ K
    q = (p - np.array([0.0, 0.0, d])) @ R.T
    return q, dict(applied=True, tilt=round(tilt, 2), offset=round(off, 1), n_table=int(sel.sum()))


MERGE_MIN_FLAT = 40.0                          # 스캔 합칠 때 테이블(|z|<40) 점 중 |z|<6 mm 비율이 이보다 낮은 쌍은 깊이가 틀린 것으로 보고 뺀다 (2026-12-03 c+35: 16 %)
MERGE_MAX_DIST = 420.0                         # 스캔 합칠 때 카메라에서 이보다 먼 점은 버린다 (먼 쪽은 시차가 탐색 하한에 걸려 엉뚱한 깊이가 된다)
MERGE_FILL_BAD = False                         # --fill-bad: 평탄 기준에 걸린 쌍을 버리지 않고 테이블 층(|z|<MERGE_FILL_Z) 점만, 좋은 쌍이 못 본 셀에 보충한다 (2026-12-04)
MERGE_FILL_Z = 10.0


def drop_finger2(p, *extras):
    keep = ~((p[:, 1] < FINGER_ZONE[0]) & (p[:, 2] > FINGER_ZONE[1]))
    return p[keep], tuple(e[keep] for e in extras)


def drop_finger(p, extra=None):
    """그리퍼 손가락으로 생기는 가짜 점 제거. extra 는 같은 길이의 배열(색 등)로 같이 거른다."""
    keep = ~((p[:, 1] < FINGER_ZONE[0]) & (p[:, 2] > FINGER_ZONE[1]))
    return (p[keep], extra[keep]) if extra is not None else p[keep]
MODE = "yaw"                            # "yaw": 1번(베이스 회전)만 돌려 베이스라인 (기본, 아래 설명). "lift": 2·3·4번으로 TCP 를 옮기는 이전 방식
YAW_A, YAW_B = -8, 8                    # yaw: 관측 자세에서 1번을 이만큼 돌린 자세 (deg). 관측 자세 90
# 2026-12-03 세 번째 실물(lift, B = TCP (-20, -33) → 서보 [90,158,8,-37,90]): 3번 8° 근처에서 모터 하우징끼리 걸려 더 못 갔다(사용자 관찰).
#   그래서 2·3·4번은 쓰지 않는다. 5번(손목 회전)은 카메라가 4번-5번 연결부에 고정되어 있어 카메라가 돌지 않으므로 쓸 수 없다(사용자 확인).
#   남는 것은 1번 회전: 관측 자세에서 카메라가 1번 축에서 48 mm 떨어져 있어 ±8° 면 카메라가 13 mm 옆으로 가고 두 광축이 10° 벌어진다.
#   합성 장면(매트 무늬 + 95 mm 컵 윗면, 실제 보정값·카메라 자세)으로 확인(2026-12-03): 확대 없는 정류(alpha=-1) 로
#     ±8°  베이스라인 13 mm, 유효 531x396 px, 테이블 |z|<5 mm 96 %, 컵 윗면 94.9 mm, 장애물 셀 99/153   ← 기본
#     ±10° 베이스라인 17 mm, 유효 503x369 px, 96 %, 94.9 mm, 83/153 / ±15° 는 유효 영역이 좁아져 26/153
#   시차 1 px 당 깊이는 ±8° 에서 약 7 mm(300 mm 거리)라 거칠지만 장애물(10 mm 이상) 판정에는 쓸 수 있다. 1번 유격은 ArUco 자세로 흡수된다.
#   보이는 마커는 자세마다 2~3개(12·13 이 옆으로 빠질 수 있음). 2개(8점)로도 PnP 는 되지만 정밀도가 떨어지므로 재투영 오차를 본다.
SHIFT_A = 0.0                           # lift: A = 관측 자세 그대로
SHIFT_B = (-20.0, -33.0)                # B = 관측 자세 TCP 를 (매트 Y 정면, Z 위) 로 이만큼 옮긴 자세 (mm), 그리퍼 기울기 유지
# 2026-12-03 실물 두 번 (A +15 / B -40, A 0 / B -30 을 광축 수직 방향 (0, 0.765, 0.644) 로 계획):
#   서보는 명령대로 갔는데(읽은 값 1~2° 차이) 카메라는 계획보다 덜 내려오고(Z 변화가 계획의 0.55~0.60 배, Y 는 1.15 배)
#   기울기가 얕아졌다(계획 하강 1 mm 당 약 0.25°, -30 에서 4.6°, -40 에서 9.5°). 2번 유격·처짐으로 보인다.
#   그래서 실측 비율을 넣어 "실제 이동이 광축에 수직" 이 되게 계획 방향을 (-0.665, -1.11) 로 바꿨다: 계획 (-20, -33) → 실제 약 (-23, -19), 30 mm.
#   기울기 차이는 도착 뒤 ArUco 로 재서 4번을 고친다(아래). 이 자세는 4번이 -37° 라 -8° 까지 고칠 여유가 있다(전에는 -43° 라 못 고쳤다).
#   앞·위(+) 로 가면 마커 12·13 이 화면 아래로 빠져 + 쪽은 쓰지 않는다.
TILT_TOL, TILT_ITERS = 2.0, 2
MAX_REL_ROT, MIN_BASE_ANGLE = (14.0, 78.0) if MODE == "yaw" else (3.0, 80.0)  # pair 전 검사: A-B 상대 회전(deg) 상한, 베이스라인과 광축 사이 각(deg) 하한
SPEED = 45.0
SETTLE = 0.5
TOL_SERVO4 = (-47, 180)


def optical_perp():
    """extrinsics.yaml 의 카메라 광축에 수직이고 팔 평면(매트 Y-Z) 안에 있는 단위 벡터 (매트 좌표). 위쪽 성분이 + 가 되게."""
    import cv2
    import calib_all
    rvec, tvec, _ = calib_all.load_ext(os.path.expanduser("~/src/calib/extrinsics.yaml"))
    R, _ = cv2.Rodrigues(rvec)
    axis = R.T @ np.array([0.0, 0.0, 1.0])
    perp = np.array([0.0, axis[2], -axis[1]])
    perp /= np.linalg.norm(perp)
    return perp if perp[2] >= 0 else -perp, axis


def pose_for_shift(K, d, perp):
    """LOOK 의 TCP 를 perp 방향으로 d mm 옮긴 서보 각도 (정수 5개). 기구학 x(정면) = 매트 Y, z 는 같다."""
    x, y, z, pitch = K.fk(K.servo_to_q(LOOK))
    sol = K.ik(x + perp[1] * d, y, z + perp[2] * d, pitch, +1)
    if sol is None:
        raise RuntimeError("IK 해 없음: shift %+.0f mm" % d)
    sv = [int(round(v)) for v in K.q_to_servo(sol + [0.0])]
    if not (TOL_SERVO4[0] <= sv[3] <= TOL_SERVO4[1]) or not all(0 <= v <= 180 for v in sv[:3]):
        raise RuntimeError("서보 범위 밖: shift %+.0f mm -> %s" % (d, sv))
    return sv


def math_sin(deg):
    import math
    return abs(math.sin(math.radians(deg / 2.0)))


def JA_cam_center():
    import jetson_adapter as JA
    return JA.extrinsics_cam_center()


def pose_for_delta(K, dy, dz):
    """LOOK 의 TCP 를 매트 Y(정면) dy, Z dz 만큼 옮긴 서보 각도 (정수 5개), 기울기 유지."""
    x, y, z, pitch = K.fk(K.servo_to_q(LOOK))
    sol = K.ik(x + dy, y, z + dz, pitch, +1)
    if sol is None:
        raise RuntimeError("IK 해 없음: delta (%+.0f, %+.0f)" % (dy, dz))
    sv = [int(round(v)) for v in K.q_to_servo(sol + [0.0])]
    if not (TOL_SERVO4[0] <= sv[3] <= TOL_SERVO4[1]) or not all(0 <= v <= 180 for v in sv[:3]):
        raise RuntimeError("서보 범위 밖: delta (%+.0f, %+.0f) -> %s" % (dy, dz, sv))
    return sv


def plan(P, K):
    perp, axis = optical_perp()
    if MODE == "yaw":
        A, B = list(LOOK), list(LOOK)
        A[0], B[0] = LOOK[0] + YAW_A, LOOK[0] + YAW_B
        import math
        C = JA_cam_center()
        r = math.hypot(C[0], C[1])
        print("광축(매트) %s  카메라-1번 축 거리 %.0f mm" % (axis.round(3), r))
        print("  자세 A: 서보 %s (1번 %+d°)   자세 B: 서보 %s (1번 %+d°)" % (A, YAW_A, B, YAW_B))
        print("  예상 베이스라인 %.0f mm (가로 방향), 두 광축 사이 각 약 %.0f°" % (2 * r * math_sin(YAW_B - YAW_A), (YAW_B - YAW_A) * 0.64))
        return A, B
    A = pose_for_shift(K, SHIFT_A, perp)
    B = pose_for_delta(K, SHIFT_B[0], SHIFT_B[1])
    print("광축(매트) %s  수직 방향 %s" % (axis.round(3), perp.round(3)))
    print("  자세 A (shift %+.0f mm): 서보 %s  끝 높이 %.0f mm" % (SHIFT_A, A, K.fk(K.servo_to_q(A))[2]))
    print("  자세 B (TCP 계획 이동 Y %+.0f, Z %+.0f mm): 서보 %s  끝 높이 %.0f mm" % (SHIFT_B[0], SHIFT_B[1], B, K.fk(K.servo_to_q(B))[2]))
    act = (SHIFT_B[0] * 1.15, SHIFT_B[1] * 0.58)
    print("  예상 실제 카메라 이동 (실측 비율 Y 1.15, Z 0.58 적용) (%.0f, %.0f) → 베이스라인 약 %.0f mm (영상 세로 방향)"
          % (act[0], act[1], (act[0] ** 2 + act[1] ** 2) ** 0.5))
    return A, B


def check_free(P, s5_from, s5_to, label):
    """touch_test.check_free 와 같은 검사: 경유점 사이를 5등분해 끝 높이를 본다."""
    prev = list(s5_from)
    for s5 in P.joint_path(prev, list(s5_to)):
        za, zb = K_tip(P, prev), K_tip(P, s5)
        zmin = min(K_tip(P, [a + (b - a) * k / 5.0 for a, b in zip(prev, s5)]) for k in range(6))
        if zmin < P.Z_FLOOR or zmin < min(za, zb) - P.Z_DIP:
            raise RuntimeError("%s: 이동 중 작업대에 닿을 위험 (끝 높이 %.0f mm)" % (label, zmin))
        prev = s5


def K_tip(P, s5):
    return P.tip_z(list(s5) + [0])


def fresh_frame(camera, settle=SETTLE, min_new=2, wait=3.0):
    time.sleep(settle)
    _, c0, status, _ = camera.latest()
    t0 = time.time()
    while time.time() - t0 < wait:
        frame, c, status, _ = camera.latest()
        if frame is not None and c >= c0 + min_new:
            return frame.copy()
        time.sleep(0.01)
    raise RuntimeError("카메라 프레임 없음 (%s)" % status)


def go(run, P, s5_from, s5_to, grip, label):
    print("  > %s" % label)
    now = None
    for s5 in P.joint_path(list(s5_from), list(s5_to)):
        now = run.move5([int(v) for v in s5] + [grip])
    return [int(v) for v in now] if now else None


def cam_tilt(pose):
    """카메라 광축이 수평 아래로 기운 각 (deg)."""
    import math
    axis = pose.R.T @ np.array([0.0, 0.0, 1.0])
    return math.degrees(math.asin(-float(axis[2])))


def look_tilt():
    _, axis = optical_perp()
    import math
    return math.degrees(math.asin(-float(axis[2])))


def capture_checked(run, P, cam, s5, grip, label, settle, out_path, ms, JA, cam_model, mm, log, iters=TILT_ITERS):
    """자세 s5 에 도착한 상태에서 찍고 ArUco 로 기울기를 잰다. 관측 자세의 기울기와 TILT_TOL 넘게 다르면
    4번을 그 차이만큼 고쳐(한계 안에서) 다시 찍는다. 반환: (마지막 서보 5개, 기록 dict)."""
    import cv2
    from arm_io import LIMITS
    want = look_tilt()
    s5 = list(s5)
    rec = {"label": label, "planned": list(s5), "tries": []}
    for k in range(iters + 1):
        frame = fresh_frame(cam, settle)
        cv2.imwrite(out_path, frame)
        pose, info = ms.estimate_pose_aruco(frame, cam_model, mm)
        read = run.angles()
        t = {"servo_cmd": list(s5), "servo_read": read, "markers": info["markers_used"], "reproj_px": info["reproj_err_px"]}
        if pose is None:
            t["tilt"] = None
            rec["tries"].append(t)
            log("  %s: ArUco 마커 %s - 자세 추정 실패, 보정 없이 둠" % (label, info["markers_used"]))
            break
        tilt = cam_tilt(pose)
        t.update(tilt=tilt, cam=[float(v) for v in pose.cam_center_in_table()])
        rec["tries"].append(t)
        log("  %s: 명령 %s 읽음 %s | 카메라 %s 기울기 %.1f° (관측 자세 %.1f°) 마커 %s 재투영 %.2f px"
            % (label, s5, read, np.round(t["cam"], 1).tolist(), tilt, want, info["markers_used"], info["reproj_err_px"]))
        d = want - tilt
        if abs(d) <= TILT_TOL or k == iters:
            break
        # 기울기가 얕으면(tilt < want) 더 숙여야 한다: q4 ↑ = 서보4 ↓
        s4 = int(round(s5[3] - d))
        lo, hi = LIMITS[4]
        if not lo <= s4 <= hi:
            log("  4번 보정 %+.1f° 는 범위 %d~%d 밖 (%d) - 보정 없이 둠" % (-d, lo, hi, s4))
            break
        log("  4번 %d → %d 로 보정해 다시 찍음" % (s5[3], s4))
        new = list(s5)
        new[3] = s4
        go(run, P, s5, new, grip, "%s 4번 보정" % label)
        s5 = new
    return s5, rec


def main():
    global YAW_A, YAW_B, CLEAN, MERGE_FILL_BAD
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--speed", type=float, default=SPEED)
    ap.add_argument("--settle", type=float, default=SETTLE)
    ap.add_argument("--out", default=os.path.join(HERE, "out_pair"))
    ap.add_argument("--no-pair", action="store_true")
    ap.add_argument("--pair-only", metavar="DIR", help="DIR 의 A.jpg B.jpg 로 pair 만 실행")
    ap.add_argument("--scan", default=None, metavar="CENTERS",
                    help="여러 쌍 스캔: 1번 회전 중심 목록(도, 쉼표). 예 -50,-25,0,25,50 → 중심마다 ±YAW 쌍을 찍고 한 맵으로 합친다 (정면 약 120°)")
    ap.add_argument("--merge-only", metavar="DIR", help="이미 찍은 스캔 폴더(DIR/scan/c*/)를 다시 계산해 합치기만")
    ap.add_argument("--no-clean", action="store_true", help="경계 번짐 후처리와 strict SGBM 끄기 (비교용)")
    ap.add_argument("--axis-fit", action="store_true", help="스캔 합치기(--scan 직후, --merge-only) 전에 fit_scan_axis.py 로 스캔 전체의 1번 축·자세를 맞추고 그 자세로 쌍을 계산 (2026-12-04 권장)")
    ap.add_argument("--fill-bad", action="store_true", help="합칠 때 평탄 기준에 걸린 쌍을 버리지 않고 테이블 층 점만 빈 셀에 보충 (2026-12-04)")
    ap.add_argument("--yaw", type=float, default=None, help="yaw 모드에서 1번 회전 ±각도 (기본 %d). 10 이면 베이스라인 17 mm, 유효 영역은 줄어든다" % YAW_B)
    a = ap.parse_args()
    if a.no_clean:
        CLEAN = False
    if a.fill_bad:
        MERGE_FILL_BAD = True
    if a.yaw is not None:
        YAW_A, YAW_B = -int(round(abs(a.yaw))), int(round(abs(a.yaw)))   # 서보 각도는 정수

    import pick_yolo as P                 # 팔과 통신하지 않는 import
    import dofbot_kin as K
    import touch_test

    if a.pair_only:
        return run_pair(a.pair_only)
    if a.merge_only:
        return merge_scan(a.merge_only, axis_fit=a.axis_fit)
    A, B = plan(P, K)
    look = list(LOOK)
    centers = None
    if a.scan:
        if MODE != "yaw":
            sys.exit("--scan 은 yaw 모드에서만 됩니다.")
        centers = [int(round(float(v))) for v in a.scan.split(",")]
        pairs = [(c, [look[0] + c + YAW_A] + look[1:], [look[0] + c + YAW_B] + look[1:]) for c in centers]
        for c, pa, pb in pairs:
            if not (0 <= pa[0] <= 180 and 0 <= pb[0] <= 180):
                sys.exit("1번 범위 밖: 중심 %+d° → 서보 %d / %d" % (c, pa[0], pb[0]))
        print("스캔: 중심 %s, 쌍마다 1번 %+d/%+d° → 서보 1번 %s" % (centers, YAW_A, YAW_B, [(pa[0], pb[0]) for _, pa, pb in pairs]))
        print("  예상 시간: 이동 %d 번 약 %.0f 초 + 촬영·계산" % (2 * len(pairs) + 1, sum(abs(centers[0]) + 2 * abs(YAW_B - YAW_A) * len(centers) + abs(centers[-1]) for _ in [0]) / a.speed + 1.2 * (2 * len(pairs) + 1)))
        prev = look
        for _, pa, pb in pairs:
            check_free(P, prev, pa, "-> A(%d)" % pa[0])
            check_free(P, pa, pb, "A -> B")
            prev = pb
        check_free(P, prev, look, "B -> LOOK")
    else:
        check_free(P, look, A, "LOOK -> A")
        check_free(P, A, B, "A -> B")
        check_free(P, B, look, "B -> LOOK")
    print("경로 검사 통과 (끝 높이 %.0f mm 이상, 5 mm 넘게 내려가지 않음)" % P.Z_FLOOR)
    if not a.execute:
        print("\n계획만 출력했습니다 (--execute 로 실행).")
        return 0

    from camera_view import Camera
    os.makedirs(a.out, exist_ok=True)
    run = touch_test.make_free_runner(P, a.speed)
    try:
        now = run.angles()
        if not run.usable() or any(v is None for v in now):
            sys.exit("[정지] 위치를 모르는 관절이 있습니다. servo_ui 로 확인하세요.")
        cur = [int(v) for v in now]
        if max(abs(c - l) for c, l in zip(cur[:5], look)) > P.LOOK_TOL:
            sys.exit("[정지] 관측 자세 %s 가 아닙니다 (지금 %s). servo_ui 의 '관측 자세로' 로 옮긴 뒤 다시 실행하세요." % (look, cur[:5]))
        grip = cur[5]
        cam = Camera()
        cam.start()
        t0 = time.time()
        while cam.latest()[0] is None and time.time() - t0 < 5:
            time.sleep(0.05)
        if cam.latest()[0] is None:
            sys.exit("[정지] 카메라를 열지 못했습니다: %s" % cam.latest()[2])
        print("구동: 1~5번 함께 write6, 속도 %.0f도/초, 6번 %d도 유지" % (run.speed, grip))
        if touch_test.ask("팔 주변을 비우고 %s 으로 움직이려면 MOVE 입력: " % ("스캔 %d 쌍 → LOOK" % len(pairs) if centers else "LOOK → A → B → LOOK")) != "MOVE":
            sys.exit("취소했습니다.")
        import json
        import jetson_adapter as JA
        import motion_stereo as ms
        cam_model, mm = JA.load_defaults()
        log = print
        times, recs = {}, []
        iters = 0 if MODE == "yaw" else TILT_ITERS      # yaw 는 기울기가 안 바뀌므로 4번 보정 없음
        if centers:
            prev = cur[:5]
            t_start = time.time()
            for c, pa, pb in pairs:
                sub = os.path.join(a.out, "scan", "c%+03d" % c)
                os.makedirs(sub, exist_ok=True)
                recs = []
                pre = [max(0, pa[0] - APPROACH_BACK)] + pa[1:]           # A 보다 조금 아래로 먼저 가서 올라오며 도착 (1번 유격 방향 통일)
                go(run, P, prev, pre, grip, "중심 %+d° 접근 %s" % (c, pre))
                go(run, P, pre, pa, grip, "중심 %+d° A 자세 %s" % (c, pa))
                A2, rec = capture_checked(run, P, cam, pa, grip, "A", a.settle, os.path.join(sub, "A.jpg"), ms, JA, cam_model, mm, log, 0)
                recs.append(rec)
                go(run, P, A2, pb, grip, "중심 %+d° B 자세 %s" % (c, pb))
                B2, rec = capture_checked(run, P, cam, pb, grip, "B", a.settle, os.path.join(sub, "B.jpg"), ms, JA, cam_model, mm, log, 0)
                recs.append(rec)
                with open(os.path.join(sub, "poses.json"), "w") as f:
                    json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": MODE, "center": c, "yaw": [YAW_A, YAW_B], "poses": recs}, f, ensure_ascii=False, indent=1)
                prev = B2
            go(run, P, prev, look, grip, "관측 자세로")
            with open(os.path.join(a.out, "scan.json"), "w") as f:
                json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "centers": centers, "yaw": [YAW_A, YAW_B]}, f)
            print("스캔 촬영 완료: %d 쌍, %.0f 초 → %s/scan/" % (len(pairs), time.time() - t_start, a.out))
            cam.shutdown()
            cam.join(3)                       # 카메라 스레드가 cv2.read 중에 인터프리터가 끝나면 "FATAL: exception not rethrown" 으로 죽는다 (2026-12-03)
            return 0 if a.no_pair else merge_scan(a.out, axis_fit=a.axis_fit)
        if A != look:
            go(run, P, cur[:5], A, grip, "A 자세 %s" % A)
        times["A_arrived"] = time.time()
        A2, rec = capture_checked(run, P, cam, A, grip, "A", a.settle, os.path.join(a.out, "A.jpg"), ms, JA, cam_model, mm, log, iters)
        recs.append(rec)
        go(run, P, A2, B, grip, "B 자세 %s" % B)
        times["B_arrived"] = time.time()
        B2, rec = capture_checked(run, P, cam, B, grip, "B", a.settle, os.path.join(a.out, "B.jpg"), ms, JA, cam_model, mm, log, iters)
        recs.append(rec)
        go(run, P, B2, look, grip, "관측 자세로")
        with open(os.path.join(a.out, "poses.json"), "w") as f:
            json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": MODE, "yaw": [YAW_A, YAW_B], "shift": [SHIFT_A, list(SHIFT_B)], "poses": recs}, f, ensure_ascii=False, indent=1)
        print("촬영 완료: %s/A.jpg, B.jpg, poses.json  (A→B 이동 %.1f s)" % (a.out, times["B_arrived"] - times["A_arrived"]))
        cam.shutdown()
        cam.join(3)
    except (RuntimeError, KeyboardInterrupt) as e:
        print("\n[정지] %s\n팔은 지금 위치에 있습니다. servo_ui 로 확인한 뒤 관측 자세로 올려 주세요." % e)
        return 1
    finally:
        run.close()
    if not a.no_pair:
        return run_pair(a.out)
    return 0


def marker_points(img, mm, ms):
    """영상에서 검출한 마커의 (3D 매트 좌표 Nx3, 픽셀 Nx2, id 목록)."""
    corners, ids = ms.detect_markers(img)
    obj, pix, used = [], [], []
    for c, i in zip(corners, ids.ravel()):
        if int(i) in mm:
            obj.append(mm[int(i)])
            pix.append(np.asarray(c).reshape(4, 2))
            used.append(int(i))
    if not used:
        return np.zeros((0, 3)), np.zeros((0, 2)), []
    return np.concatenate(obj).astype(np.float64), np.concatenate(pix).astype(np.float64), used


def yaw_pose(poseA, theta_deg, axis_xy, ms):
    """A 자세를 1번 축(매트 (ax, ay), Z 방향) 둘레로 theta 만큼 돌린 자세 (매트→카메라)."""
    import cv2
    Rw = cv2.Rodrigues(np.array([0.0, 0.0, 1.0]) * np.radians(theta_deg))[0]
    p0 = np.array([axis_xy[0], axis_xy[1], 0.0])
    # 월드에서 카메라 강체가 돈다: X' = Rw (X - p0) + p0 → 새 자세 R' = R Rw^T, t' = t - R' (p0 - Rw p0)... 정리: p_cam = R Rw^T (p - p0) + R (-p0)... 아래 식으로 직접 만든다
    Cn = Rw @ (poseA.cam_center_in_table() - p0) + p0
    Rn = poseA.R @ Rw.T
    return ms.Pose(Rn, -Rn @ Cn)


def fit_yaw_pair(objA, pixA, objB, pixB, cam, pA0, theta0, axis_xy, ms, window=4.0):
    """두 영상의 마커 코너를 (A 자세 6자유도 + 1번 회전각 1자유도) 로 함께 맞춘다. 반환 (poseA, poseB, theta, rms_px)."""
    import cv2
    from scipy.optimize import least_squares
    rv0, _ = cv2.Rodrigues(pA0.R)
    x0 = np.r_[rv0.ravel(), pA0.t, theta0]

    def resid(x):
        R, _ = cv2.Rodrigues(x[:3])
        pa = ms.Pose(R, x[3:6])
        pb = yaw_pose(pa, x[6], axis_xy, ms)
        ra, _ = cv2.projectPoints(objA, x[:3], x[3:6], cam.K, cam.dist)
        rvb, _ = cv2.Rodrigues(pb.R)
        rb, _ = cv2.projectPoints(objB, rvb, pb.t, cam.K, cam.dist)
        return np.r_[(ra.reshape(-1, 2) - pixA).ravel(), (rb.reshape(-1, 2) - pixB).ravel()]

    lo = np.r_[-np.inf * np.ones(6), theta0 - window]
    hi = np.r_[np.inf * np.ones(6), theta0 + window]
    sol = least_squares(resid, x0, bounds=(lo, hi), loss="huber", f_scale=2.0)
    R, _ = cv2.Rodrigues(sol.x[:3])
    pa = ms.Pose(R, sol.x[3:6])
    pb = yaw_pose(pa, sol.x[6], axis_xy, ms)
    rms = float(np.sqrt(np.mean(resid(sol.x) ** 2)))
    return pa, pb, float(sol.x[6]), rms


def fit_yaw_from_look(look_pose, objA, pixA, objB, pixB, cam, thA0, thB0, axis_xy, ms, window=4.0):
    """관측 자세(extrinsics)를 1번 축 둘레로 돌린 것이 A, B 라고 본다. 두 자세 사이 회전각은 YAW_SCALE x (명령 차이) 로 고정하고
    (스테레오 기하에 중요한 값. 마커 1개로는 못 잰다 - 2026-12-03 스캔에서 1.2° 틀려 테이블 전체가 떴다), 두 영상의 마커를 모두 써서
    공통 오프셋 θA 하나만 맞춘다. 마커가 전혀 없으면 θA = YAW_SCALE x 명령. 반환 (poseA, poseB, θA, θB, rms_px)."""
    import cv2
    from scipy.optimize import least_squares
    dth = YAW_SCALE * (thB0 - thA0)
    thA_init = YAW_SCALE * thA0

    def proj(theta, obj):
        p = yaw_pose(look_pose, theta, axis_xy, ms)
        rv, _ = cv2.Rodrigues(p.R)
        r, _ = cv2.projectPoints(obj, rv, p.t, cam.K, cam.dist)
        return r.reshape(-1, 2)

    def resid(x):
        parts = []
        if len(objA):
            parts.append((proj(x[0], objA) - pixA).ravel())
        if len(objB):
            parts.append((proj(x[0] + dth, objB) - pixB).ravel())
        return np.concatenate(parts)

    if len(objA) == 0 and len(objB) == 0:
        thA, rms = thA_init, float("nan")
    else:
        sol = least_squares(resid, np.array([thA_init]), bounds=([thA_init - window], [thA_init + window]), loss="huber", f_scale=2.0)
        thA = float(sol.x[0])
        rms = float(np.sqrt(np.mean(resid(sol.x) ** 2)))
    thB = thA + dth
    return (yaw_pose(look_pose, thA, axis_xy, ms), yaw_pose(look_pose, thB, axis_xy, ms), thA, thB, rms)


FLATTEN = True


def flatten_yaw(A, B, cam, pA, pB, axis_xy, ms, span=0.6, step=0.1, max_dist=400.0):
    """pB 를 pA 둘레(1번 축) 회전각만 바꿔 가며 테이블(|z|<40 점)의 |z|<6 mm 비율이 최대인 각을 찾는다. 반환 (pB', Δ, 전 %, 후 %)."""
    import math
    # pA 기준 현재 상대 회전각
    R, _ = ms.relative_pose(pA, pB)
    th0 = math.degrees(math.atan2(R[1, 0], R[0, 0]))          # z 축 둘레 성분 (yaw 모드에서는 이것이 전부)
    # yaw_pose 는 look 자세를 돌리므로 pA 를 기준으로 th 만큼 돌린 자세를 만든다
    def score(pb):
        res = ms.stereo_pair(A, B, cam, pA, pb, z_range_mm=(80.0, 450.0), alpha=-1)
        p = res.points_table
        if len(p) == 0:
            return 0.0
        d = np.linalg.norm(p - pA.cam_center_in_table(), axis=1)
        p = p[d < max_dist]
        low = p[np.abs(p[:, 2]) < 40]
        if len(low) < 500:
            return 0.0
        return float((np.abs(low[:, 2]) < 6).mean() * 100)
    base = score(pB)
    best = (0.0, base, pB)
    for dd in np.arange(-span, span + 1e-9, step):
        if abs(dd) < 1e-9:
            continue
        pb = yaw_pose(pA, th0 + dd, axis_xy, ms)              # pA 를 1번 축 둘레로 th0+dd 돌린 자세
        s = score(pb)
        if s > best[1] + 1e-6:
            best = (float(dd), s, pb)
    if best[1] < base + 10.0:                                   # 10 %p 이상 좋아질 때만 바꾼다
        return pB, 0.0, base, base
    return best[2], best[0], base, best[1]


def run_pair(out_dir, quiet=False):
    import cv2
    import json
    import jetson_adapter as JA
    import motion_stereo as ms
    cam, mm = JA.load_defaults()
    A, B = cv2.imread(os.path.join(out_dir, "A.jpg")), cv2.imread(os.path.join(out_dir, "B.jpg"))
    if A is None or B is None:
        sys.exit("%s 에 A.jpg / B.jpg 가 없습니다." % out_dir)
    t = time.time()
    pA, iA = ms.estimate_pose_aruco(A, cam, mm)
    pB, iB = ms.estimate_pose_aruco(B, cam, mm)
    t_aruco = time.time() - t
    print("poseA:", iA, "\nposeB:", iB, "\nArUco %.0f ms (두 장)" % (t_aruco * 1000))
    if MODE != "yaw" and (pA is None or pB is None):
        sys.exit("ArUco 자세 추정 실패 (마커 2개 이상 필요). 2-2 부터 다시 확인.")
    if MODE == "yaw":
        # 2026-12-03 실물: 베이스라인 13 mm 에 자세를 따로 PnP 로 풀면(마커 2개, 재투영 3 px) 수 mm 오차로 기하가 무너졌다(유효 4.9 %).
        # 두 자세는 "1번 축 둘레 회전 하나" 로 묶여 있으므로 함께 맞춘다. 축 위치는 터치 보정값 calib_bridge.BASE_IN_MAT.
        #  (1) 두 영상 모두 마커 2개 이상: A 자세 6자유도 + 회전각 1자유도 (fit_yaw_pair)
        #  (2) 아니면: 관측 자세의 보정값(extrinsics.yaml)을 기준으로 A·B 의 회전각 θA·θB 2자유도만 맞춘다 (fit_yaw_from_look).
        #      프레임마다 마커 1개(코너 4점)면 되고, 마커가 없는 프레임은 서보 1번 읽은 값으로 둔다. 관측 자세 복원 오차(수 mm·1°)는
        #      두 자세에 똑같이 들어가므로 상대 자세(스테레오 기하)에는 영향이 없고 높이 맵이 조금 치우칠 뿐이다.
        import calib_bridge
        axis_xy = calib_bridge.BASE_IN_MAT
        readA, readB = None, None
        pj = os.path.join(out_dir, "poses.json")
        if os.path.exists(pj):
            rec = json.load(open(pj))["poses"]
            try:
                # 명령 값을 쓴다: 2026-12-03 run2 에서 ArUco 실측 -7.27/+7.45° 에 명령 ±8 은 0.6° 차이, 읽은 값(-6/+7)은 1~2° 차이
                readA = float(rec[0]["tries"][-1]["servo_cmd"][0]) - LOOK[0]
                readB = float(rec[1]["tries"][-1]["servo_cmd"][0]) - LOOK[0]
            except (KeyError, IndexError, TypeError):
                pass
        if readA is None:
            readA, readB = float(YAW_A), float(YAW_B)
        theta0 = readB - readA
        objA, pixA, idsA = marker_points(A, mm, ms)
        objB, pixB, idsB = marker_points(B, mm, ms)
        # 7자유도 맞춤 조건 완화(2026-12-03): 양쪽 2개씩이 아니라 합쳐서 3개(각각 1개 이상)면 미지수 7개에 식 24개라 충분하다.
        # 따로 푼 자세가 없는 쪽은 관측 자세 모델로 초기값을 만든다.
        pf = os.path.join(out_dir, "poses_fit.json")
        if os.path.exists(pf):
            # fit_scan_axis.py 가 스캔 전체(10장)로 1번 축과 자세를 함께 맞춘 결과. 쌍마다 따로 맞추는 것보다 상대 기하가 안정적이다 (2026-12-04)
            fj = json.load(open(pf))
            pA = ms.Pose(np.array(fj["A"]["R"]), np.array(fj["A"]["t"]))
            pB = ms.Pose(np.array(fj["B"]["R"]), np.array(fj["B"]["t"]))
            theta = fj["B"]["theta"] - fj["A"]["theta"]
            run_pair.fit_note = "스캔 전체 축 맞춤(poses_fit.json), 회전각 %.2f°, 재투영 A %.2f B %.2f px" % (theta, fj["A"]["rms"], fj["B"]["rms"])
            print("스캔 전체 축 맞춤 자세 사용(poses_fit.json): 회전각 %.2f° (서보 차이 %.0f°), 축 (%.1f, %.1f) 기울기 X %.2f° Y %.2f°, 재투영 A %.2f B %.2f px"
                  % (theta, theta0, fj["ax"], fj["ay"], fj["tx"], fj["ty"], fj["A"]["rms"], fj["B"]["rms"]))
        elif len(idsA) >= 1 and len(idsB) >= 1 and len(idsA) + len(idsB) >= 3:
            if pA is None:
                pA = yaw_pose(JA.extrinsics_pose(ms), readA, axis_xy, ms)
            if pB is None:
                pB = yaw_pose(JA.extrinsics_pose(ms), readB, axis_xy, ms)
            pA_sep, pB_sep = pA, pB
            pA, pB, theta, rms = fit_yaw_pair(objA, pixA, objB, pixB, cam, pA_sep, theta0, axis_xy, ms)
            run_pair.fit_note = "7자유도 맞춤, 회전각 %.2f°, 재투영 RMS %.2f px" % (theta, rms)
            print("1번 회전 제약 맞춤(7자유도): 회전각 %.2f° (서보 차이 %.0f°), 재투영 RMS %.2f px, 축 %s | 따로 푼 자세와의 차이 A %.1f mm, B %.1f mm"
                  % (theta, theta0, rms, axis_xy, np.linalg.norm(pA.cam_center_in_table() - pA_sep.cam_center_in_table()),
                     np.linalg.norm(pB.cam_center_in_table() - pB_sep.cam_center_in_table())))
        else:
            if len(idsA) == 0 and len(idsB) == 0:
                if not os.path.exists(pj):
                    sys.exit("두 영상 모두 마커가 없고 poses.json 도 없어 자세를 정할 수 없습니다.")
                print("경고: 두 영상 모두 마커가 없어 관측 자세 보정값 + 1번 명령 각도(%.0f°/%.0f°)로만 자세를 잡습니다 (스캔 측면 쌍)" % (readA, readB))
            look_pose = JA.extrinsics_pose(ms)
            pA, pB, thA, thB, rms = fit_yaw_from_look(look_pose, objA, pixA, objB, pixB, cam, readA, readB, axis_xy, ms)
            run_pair.fit_note = "상대 회전 고정 맞춤(마커 A %s B %s), 회전각 %.2f°, 재투영 RMS %.2f px" % (idsA, idsB, thB - thA, rms)
            print("관측 자세 기준 맞춤(상대 회전 %.3f x 명령 고정, 마커 A %s B %s): θA %.2f° θB %.2f° (명령 %.0f°/%.0f°), 회전각 %.2f°, 재투영 RMS %.2f px"
                  % (YAW_SCALE, idsA, idsB, thA, thB, readA, readB, thB - thA, rms))
    fit_note = run_pair.fit_note if hasattr(run_pair, "fit_note") else ""
    used_fit = MODE == "yaw" and os.path.exists(os.path.join(out_dir, "poses_fit.json"))
    if used_fit and FLATTEN:
        # 스캔 전체 축 맞춤 자세는 상대 회전각이 이미 결정돼 있어 평탄도 탐색(SGBM 12회, 쌍마다 약 3초)이 각도를 바꾸지 않았다(2026-12-04 두 스캔 모두). 건너뛴다.
        print("평탄도 탐색 생략 (스캔 전체 축 맞춤 자세)")
    if MODE == "yaw" and FLATTEN and not used_fit:
        # 베이스라인 12 mm 에서는 상대 회전 0.2° 가 시차 3 px, 먼 쪽 테이블 높이 15~20 mm 로 번진다(2026-12-03 스캔 측면 쌍: 가장자리가 떠 보임).
        # 마커 맞춤의 각도 정밀도가 그보다 거칠므로, 매트(테이블)가 가장 평평해지는 상대 회전각을 ±0.6° 안에서 0.1° 씩 찾아 쓴다.
        import calib_bridge as _cb
        pB, dd, f0, f1 = flatten_yaw(A, B, cam, pA, pB, _cb.BASE_IN_MAT, ms)
        if dd != 0.0:
            fit_note += " | 테이블 평탄도로 회전각 %+.1f° 조정 (평탄 %.0f → %.0f %%)" % (dd, f0, f1)
            print("테이블 평탄도 조정: 상대 회전각 %+.1f° (|z|<6 mm 비율 %.0f → %.0f %%)" % (dd, f0, f1))
    cA, cB = pA.cam_center_in_table(), pB.cam_center_in_table()
    print("camA %s camB %s  baseline %.1f mm  extrinsics(LOOK) %s" % (cA.round(1), cB.round(1), np.linalg.norm(cA - cB), JA.extrinsics_cam_center().round(1)))
    # 기하 검사: 상대 회전이 크거나 베이스라인이 광축에 가까우면 정류가 무너지므로 SGBM 전에 멈춘다 (2026-12-03 첫 실물에서 9.5° / 70°)
    import math
    # 상대 회전은 두 광축 사이의 각으로 잰다 (yaw 모드는 광축이 약 10° 벌어지는 수렴 배치이고 합성에서 확인했으므로 상한을 14° 로 둔다)
    base = cB - cA
    axisA = pA.R.T @ np.array([0.0, 0.0, 1.0])
    axisB = pB.R.T @ np.array([0.0, 0.0, 1.0])
    rel_rot = math.degrees(math.acos(max(-1.0, min(1.0, float(axisA @ axisB)))))
    base_angle = math.degrees(math.acos(min(1.0, abs(float(base @ axisA)) / max(1e-9, np.linalg.norm(base)))))
    print("기울기 A %.1f° B %.1f° | 광축 사이 각 %.2f° (상한 %.0f) | 베이스라인-광축 각 %.1f° (하한 %.0f)"
          % (cam_tilt(pA), cam_tilt(pB), rel_rot, MAX_REL_ROT, base_angle, MIN_BASE_ANGLE))
    if rel_rot > MAX_REL_ROT or base_angle < MIN_BASE_ANGLE:
        sys.exit("[중단] 두 자세의 기하가 스테레오에 맞지 않습니다 (광축 사이 각 %.1f°, 베이스라인 각 %.1f°). poses.json 을 확인하세요."
                 % (rel_rot, base_angle))
    t = time.time()
    # zmin 80: 카메라 높이 246 mm 에서 비타500(141 mm) 뚜껑까지 약 105 mm 라 120 이면 범위 밖이었다 (2026-12-03)
    res = ms.stereo_pair(A, B, cam, pA, pB, z_range_mm=(80.0, 500.0), alpha=(-1 if MODE == "yaw" else 0), strict=False)   # yaw: 확대 없이 유효 ROI 만. strict SGBM 은 실물에서 치마가 늘어 안 쓴다(2026-12-03)
    t_sgbm = time.time() - t
    valid = np.isfinite(res.disparity).mean() * 100
    print("axis=%s B=%.1fmm zoom=%.2fx valid=%.1f%% disp %d..%d  정류+SGBM %.0f ms" % (
        res.axis, res.baseline_mm, res.rect["zoom"], valid, res.rect["min_disp"], res.rect["min_disp"] + res.rect["num_disp"], t_sgbm * 1000))
    # 전체 범위 MAP_BOUNDS. 화면 아래 그리퍼 손가락(매트 y 125~160, 높이 165~175 mm 의 가짜 덩어리)은 drop_finger 로 점 단계에서 뺀다
    m = np.isfinite(res.disparity).ravel()
    rgb = res.rect["rect_ref"].reshape(-1, 3)[m][:, ::-1] if m.sum() == len(res.points_table) else np.full((len(res.points_table), 3), 128, np.uint8)
    pts = res.points_table
    if CLEAN:
        n0 = len(pts)
        keep = ramp_keep(res.disparity)
        pts, rgb = pts[keep], rgb[keep]
        pts, rgb = drop_finger(pts, rgb)
        pts, lv = level_table(pts)
        pts, rgb, n_skirt = remove_skirt(pts, rgb)
        print("후처리: 경사·가장자리 %d 점, 치마 %d 점 제거 → %d 점 남음 (%.0f%%) | 테이블 평면 보정 %s" % (
            n0 - int(keep.sum()), n_skirt, len(pts), 100.0 * len(pts) / max(1, n0),
            ("기울기 %.2f° 오프셋 %.1f mm" % (lv["tilt"], lv["offset"])) if lv["applied"] else "안 함(%s)" % lv["reason"]))
    else:
        pts, rgb = drop_finger(pts, rgb)
    hm = ms.build_height_map(pts, bounds=MAP_BOUNDS, cell_mm=5.0)
    np.save(os.path.join(out_dir, "height_map.npy"), hm.height)
    np.save(os.path.join(out_dir, "points_table.npy"), pts)
    np.save(os.path.join(out_dir, "points_rgb.npy"), rgb.astype(np.uint8))   # 점마다 기준(정류) 영상의 색 (색 점군 보기용)
    for name, img in (("rect_ref.png", res.rect["rect_ref"]), ("rect_oth.png", res.rect["rect_oth"])):
        cv2.imwrite(os.path.join(out_dir, name), img)
    d = np.where(np.isfinite(res.disparity), res.disparity, 0).astype(np.float32)
    d = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "disparity.png"), cv2.applyColorMap(d, cv2.COLORMAP_JET))
    vis = np.where(np.isfinite(hm.height), hm.height, -1)
    vis = (np.clip(vis, 0, 150) / 150.0 * 255).astype(np.uint8)
    vis = cv2.resize(vis, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(out_dir, "height_map.png"), cv2.applyColorMap(np.flipud(vis), cv2.COLORMAP_VIRIDIS))
    obs = np.isfinite(hm.height)
    tab = hm.height[obs]
    print("height map: 관측 셀 %.1f%%, 테이블(<10mm) 중앙값 %.1f mm, 장애물 셀(>10mm) %d" % (
        obs.mean() * 100, np.median(tab[tab < 10]) if (tab < 10).any() else float("nan"), int(hm.obstacle_mask().sum())))
    meta = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), mode=MODE, yaw=[YAW_A, YAW_B], fit=fit_note, clean=CLEAN,
                baseline=float(res.baseline_mm), rel_rot=float(rel_rot), base_angle=float(base_angle), valid=float(valid),
                markers_A=iA["markers_used"], markers_B=iB["markers_used"], camA=[float(v) for v in cA], camB=[float(v) for v in cB])
    run_pair.last = dict(points=pts, rgb=rgb, hm=hm, meta=meta)
    if quiet:
        return 0
    try:
        export_web(out_dir, pts, rgb, hm, meta)
        print("뷰어: ./view.sh %s  (Chromium 은 --disable-gpu 가 필요해 스크립트로 연다)" % out_dir)
    except Exception as exc:
        print("web/ 내보내기 실패 (결과 파일은 그대로):", exc)
    print("저장:", out_dir)
    return 0


def merge_scan(out_dir, axis_fit=False, web=True):
    """DIR/scan/c*/ 의 쌍을 각각 계산해 매트 좌표에서 합친다 → DIR/points_table.npy, points_rgb.npy, height_map.npy, web/.
    axis_fit: 먼저 fit_scan_axis 로 스캔 전체의 1번 축·자세를 맞추고(scan/c*/poses_fit.json) 그 자세로 쌍을 계산한다 (2026-12-04 권장).
    web: 브라우저 뷰어용 web/ 를 내보낸다(약 2.4초). vla_agent 는 실행 중에 끈다(2026-12-04)."""
    import glob
    import json
    if axis_fit:
        import fit_scan_axis                                   # 같은 프로세스에서 호출 (subprocess 보다 약 1초 빠름, 2026-12-04)
        try:
            rc = fit_scan_axis.run(out_dir)
        except SystemExit as e:
            sys.exit("fit_scan_axis 실패: %s" % e)
        if rc:
            sys.exit("fit_scan_axis 실패 (%s)" % rc)
    import jetson_adapter as JA
    import motion_stereo as ms
    subs = sorted(glob.glob(os.path.join(out_dir, "scan", "c*")))
    sj = os.path.join(out_dir, "scan.json")
    if os.path.exists(sj):                                         # 이번 스캔의 중심만 (이전 스캔의 폴더가 남아 있을 수 있다, 2026-12-03 19:02)
        want = set("c%+03d" % int(v) for v in json.load(open(sj))["centers"])
        stale = [s for s in subs if os.path.basename(s) not in want]
        subs = [s for s in subs if os.path.basename(s) in want]
        if stale:
            print("이번 스캔(scan.json)에 없는 폴더는 제외: %s" % [os.path.basename(s) for s in stale])
    if not subs:
        sys.exit("%s/scan/ 에 쌍 폴더가 없습니다." % out_dir)
    pts, rgbs, fits, cams, pid = [], [], [], [], []
    fill_pts, fill_rgb = [], []
    for sub in subs:
        print("\n=== %s" % os.path.relpath(sub, out_dir))
        try:
            run_pair(sub, quiet=True)
        except SystemExit as e:
            print("  건너뜀:", e)
            continue
        r = run_pair.last
        low = r["points"][np.abs(r["points"][:, 2]) < 40]
        flat = float((np.abs(low[:, 2]) < 6).mean() * 100) if len(low) else 0.0
        if flat < MERGE_MIN_FLAT:
            if MERGE_FILL_BAD:
                # 깊이가 두 층으로 갈라진 쌍(2026-12-04 c+35): 테이블 층만 남겨 좋은 쌍이 못 본 셀에 보충한다. 물체 점은 믿을 수 없어 버린다.
                camc = np.array(r["meta"]["camA"])
                q = r["points"]
                k = (np.linalg.norm(q - camc, axis=1) < MERGE_MAX_DIST) & (np.abs(q[:, 2]) < MERGE_FILL_Z)
                fill_pts.append(q[k])
                fill_rgb.append(r["rgb"][k])
                print("  보충용: 테이블 평탄 비율 %.0f %% < %.0f %% → 테이블 층(|z|<%.0f mm) %d 점만 보충" % (flat, MERGE_MIN_FLAT, MERGE_FILL_Z, int(k.sum())))
                fits.append(dict(center=os.path.basename(sub) + "(보충)", fit="평탄 %.0f %% 로 테이블 층만 보충" % flat, baseline=round(r["meta"]["baseline"], 1), valid=round(r["meta"]["valid"], 1), markers=[r["meta"]["markers_A"], r["meta"]["markers_B"]]))
                continue
            print("  제외: 테이블 평탄 비율 %.0f %% < %.0f %% (깊이가 틀린 쌍. 이웃 쌍이 덮는다)" % (flat, MERGE_MIN_FLAT))
            fits.append(dict(center=os.path.basename(sub) + "(제외)", fit="평탄 %.0f %% 로 제외" % flat, baseline=round(r["meta"]["baseline"], 1), valid=round(r["meta"]["valid"], 1), markers=[r["meta"]["markers_A"], r["meta"]["markers_B"]]))
            continue
        print("  테이블 평탄 비율 %.0f %%" % flat)
        camc = np.array(r["meta"]["camA"])
        dist = np.linalg.norm(r["points"] - camc, axis=1)
        keep = dist < MERGE_MAX_DIST
        pts.append(r["points"][keep])
        rgbs.append(r["rgb"][keep])
        cams.append(camc)
        pid.append(np.full(int(keep.sum()), len(cams) - 1, np.int32))
        fits.append(dict(center=os.path.basename(sub), fit=r["meta"]["fit"], baseline=round(r["meta"]["baseline"], 1), valid=round(r["meta"]["valid"], 1),
                         markers=[r["meta"]["markers_A"], r["meta"]["markers_B"]]))
    if not pts:
        sys.exit("합칠 쌍이 없습니다.")
    p = np.concatenate(pts)
    rgb = np.concatenate(rgbs)
    pid = np.concatenate(pid)
    p, (rgb, pid) = drop_finger2(p, rgb, pid)
    # 셀(10 mm)마다 그 셀을 가장 가까이서 본 쌍의 점만 남긴다 (먼 쪽 가장자리의 부풀림을 이웃 쌍의 가까운 관측으로 덮는다)
    cell = 10.0
    (bx0, bx1), (by0, by1) = MAP_BOUNDS
    nx = int((bx1 - bx0) / cell) + 1
    key = ((p[:, 1] - by0) / cell).astype(int) * nx + ((p[:, 0] - bx0) / cell).astype(int)
    dist = np.linalg.norm(p - np.array(cams)[pid], axis=1)
    order = np.lexsort((dist, key))
    key_s, pid_s = key[order], pid[order]
    first = np.r_[True, key_s[1:] != key_s[:-1]]
    best_pid = {}
    for k, q in zip(key_s[first], pid_s[first]):
        best_pid[int(k)] = int(q)
    keep = np.array([best_pid.get(int(k), -1) == int(q) for k, q in zip(key, pid)])
    print("가까운 쌍 우선 합치기: 점 %d → %d" % (len(p), int(keep.sum())))
    p, rgb = p[keep], rgb[keep]
    if fill_pts:
        fp = np.concatenate(fill_pts)
        fr = np.concatenate(fill_rgb)
        fkey = ((fp[:, 1] - by0) / cell).astype(int) * nx + ((fp[:, 0] - bx0) / cell).astype(int)
        fk = ~np.isin(fkey, np.unique(key[keep]))
        print("보충: 평탄 기준에 걸린 쌍의 테이블 층 %d 점 중 좋은 쌍이 못 본 셀의 %d 점 추가" % (len(fp), int(fk.sum())))
        p = np.concatenate([p, fp[fk]])
        rgb = np.concatenate([rgb, fr[fk]])
    if CLEAN:
        p, rgb, n_skirt = remove_skirt(p, rgb)
        print("합친 뒤 치마 제거 %d 점" % n_skirt)
    hm = ms.build_height_map(p, bounds=MAP_BOUNDS, cell_mm=5.0)
    np.save(os.path.join(out_dir, "points_table.npy"), p)
    np.save(os.path.join(out_dir, "points_rgb.npy"), rgb.astype(np.uint8))
    np.save(os.path.join(out_dir, "height_map.npy"), hm.height)
    obs = np.isfinite(hm.height)
    tab = hm.height[obs]
    print("\n합친 맵: 쌍 %d, 점 %d, 관측 셀 %.1f%%, 테이블(<10mm) 중앙값 %.1f mm, 장애물 셀(>10mm) %d" % (
        len(cams), len(p), obs.mean() * 100, np.median(tab[tab < 10]) if (tab < 10).any() else float("nan"), int(hm.obstacle_mask().sum())))
    look = JA.extrinsics_cam_center()
    meta = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), mode="scan", yaw=[YAW_A, YAW_B], fit="스캔 %d 쌍 합침: " % len(cams) + "; ".join("%s %s" % (f["center"], f["fit"]) for f in fits),
                baseline=float(np.mean([f["baseline"] for f in fits])), rel_rot=0.0, base_angle=90.0, valid=float(np.mean([f["valid"] for f in fits])),
                markers_A=sorted(set(i for f in fits for i in f["markers"][0])), markers_B=sorted(set(i for f in fits for i in f["markers"][1])),
                camA=[float(v) for v in look], camB=[float(v) for v in look], pairs=fits)
    if web:
        try:
            export_web(out_dir, p, rgb, hm, meta, n_points=120000)
            print("뷰어: ./view.sh %s" % out_dir)
        except Exception as exc:
            print("web/ 내보내기 실패 (결과 파일은 그대로):", exc)
    else:
        print("web/ 내보내기 생략 (나중에 보려면: python3 stereo_capture.py --merge-only %s --axis-fit)" % out_dir)
    print("저장:", out_dir)
    return 0


def export_web(out_dir, points, rgb_in, hm, meta, n_points=80000):
    """브라우저로 바로 여는 3D 뷰어용 데이터: web/scene.js (5 mm·2 mm 격자, 색 점군, 자동 물체 표) + viewer/index.html 복사."""
    import base64
    import json
    import shutil
    import cv2
    web = os.path.join(out_dir, "web")
    os.makedirs(web, exist_ok=True)
    p, rgb = points, rgb_in
    (bx0, bx1), (by0, by1) = MAP_BOUNDS
    keep = (p[:, 0] > bx0) & (p[:, 0] < bx1) & (p[:, 1] > by0) & (p[:, 1] < by1) & (p[:, 2] > -25) & (p[:, 2] < 200)
    p, rgb = drop_finger(p[keep], rgb[keep])
    if len(p) > n_points:
        idx = np.random.RandomState(0).choice(len(p), n_points, replace=False)
        p, rgb = p[idx], rgb[idx]
    xyz = np.round(p * 2).astype(np.int16)                                   # 0.5 mm 단위

    def grid(cell, x0=MAP_BOUNDS[0][0], y0=MAP_BOUNDS[1][0], nx=None, ny=None, min_count=2):
        nx = nx or int((MAP_BOUNDS[0][1] - MAP_BOUNDS[0][0]) / cell)
        ny = ny or int((MAP_BOUNDS[1][1] - MAP_BOUNDS[1][0]) / cell)
        ix = ((p[:, 0] - x0) / cell).astype(int)
        iy = ((p[:, 1] - y0) / cell).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        h = np.full(nx * ny, np.nan, np.float32)
        key = iy[ok] * nx + ix[ok]
        z = p[ok, 2]
        order = np.argsort(key, kind="mergesort")
        key, z = key[order], z[order]
        if len(key):
            starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
            ends = np.r_[starts[1:], len(key)]
            for s, e in zip(starts, ends):
                if e - s >= min_count:
                    h[key[s]] = np.percentile(z[s:e], 90)
        h = h.reshape(ny, nx)
        return dict(x0=x0, y0=y0, cell=cell, nx=nx, ny=ny, z=[[None if not np.isfinite(v) else round(float(v), 1) for v in row] for row in h]), h

    hm5, h5 = dict(x0=hm.x0, y0=hm.y0, cell=hm.cell, nx=hm.height.shape[1], ny=hm.height.shape[0],
                   z=[[None if not np.isfinite(v) else round(float(v), 1) for v in row] for row in hm.height]), hm.height
    hm2, _ = grid(2.0)
    # 자동 물체 표: 5 mm 격자에서 20 mm 넘는 셀의 덩어리
    zz = np.where(np.isfinite(h5), h5, 0)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(((zz > 20)).astype(np.uint8))
    objs = []
    for i in range(1, n):
        if stats[i, 4] < 5:
            continue
        sel = lab == i
        iy, ix = np.where(sel)
        x = hm.x0 + (ix + 0.5) * hm.cell
        y = hm.y0 + (iy + 0.5) * hm.cell
        z = zz[sel]
        objs.append(dict(cells=int(sel.sum()), cx=round(float(x.mean()), 0), cy=round(float(y.mean()), 0),
                         x=[float(x.min()), float(x.max())], y=[float(y.min()), float(y.max())],
                         z50=round(float(np.percentile(z, 50)), 1), z75=round(float(np.percentile(z, 75)), 1), z90=round(float(np.percentile(z, 90)), 1), zmax=round(float(z.max()), 1)))
    objs.sort(key=lambda o: -o["cells"])
    tab = h5[np.isfinite(h5) & (np.abs(zz) < 15)]
    meta.update(table_rms=round(float(np.sqrt(np.mean(tab ** 2))), 1) if len(tab) else None, observed=round(float(np.isfinite(h5).mean() * 100), 1), n_cloud=int(len(p)))
    layout = os.path.join(CALIB_DIR_WEB, "aruco_mat_layout.json")
    markers = {}
    if os.path.exists(layout):
        markers = {str(mm["id"]): mm["corners"] for mm in json.load(open(layout))["markers"] if mm["id"] in (12, 13, 18, 19)}
    scene = dict(meta=meta, hm5=hm5, hm2=hm2, objects=objs, markers=markers,
                 cloud=dict(n=int(len(p)), xyz=base64.b64encode(xyz.tobytes()).decode("ascii"), rgb=base64.b64encode(rgb.astype(np.uint8).tobytes()).decode("ascii")))
    with open(os.path.join(web, "scene.js"), "w", encoding="utf-8") as f:
        f.write("const SCENE = " + json.dumps(scene, ensure_ascii=False, separators=(",", ":")) + ";\n")
    src = os.path.join(HERE, "viewer", "index.html")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(web, "index.html"))


if __name__ == "__main__":
    sys.exit(main())
