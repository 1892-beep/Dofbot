# -*- coding: utf-8 -*-
"""calib_all.py 보정 결과를 12주차 실습 코드에서 그대로 쓰기 위한 연결 파일

calib_homography.pix2base(H, u, v, h, cam) 와 같은 이름 · 같은 사용법이다.
안에서는 calib_all.py 의 보정값(렌즈 왜곡 + 카메라 자세 + 높이 보정)을 쓰고,
매트 좌표를 강의 좌표로 바꿔 돌려준다.

    매트(calib_all) 좌표 : X = 로봇 오른쪽, Y = 로봇 정면, Z = 위   (원점: 베이스 회전축)
    강의(dofbot_kin) 좌표 : x = 로봇 정면,  y = 로봇 왼쪽,  z = 위   (원점: 같음)
    →  x = Y,  y = -X

사용법
    from calib_bridge import pix2base          # 강의 코드의 import 한 줄만 바꾸면 된다
    x, y = pix2base(None, u, v, h)              # H, cam 인자는 무시 (호환용)

    python3 calib_bridge.py                     # 보정값 확인 + 호환용 H.npy 저장

보정 파일 위치: 환경 변수 DOFBOT_CALIB_DIR, 없으면 ~/src/calib
  (camera_calib.yaml, extrinsics.yaml, calib_all.py 가 있는 폴더)
"""
from __future__ import print_function
import os
import sys
import numpy as np

CALIB_DIR = os.environ.get("DOFBOT_CALIB_DIR", os.path.expanduser("~/src/calib"))
for _p in (CALIB_DIR, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
try:
    import calib_all as _ca
except ImportError:
    sys.exit("calib_all.py 를 찾을 수 없습니다. DOFBOT_CALIB_DIR 를 calib_all.py 가 있는 폴더로 지정하세요 (현재: %s)" % CALIB_DIR)

# 1번 서보 회전축의 매트 좌표 (X, Y) mm.  매트 원점(베이스 중심 십자)이 축과 정확히 맞으면 (0, 0).
# 2026-11-20 터치 측정 11점 + 실습 A 5자세: 축이 매트 원점보다 정면으로 약 10.5 mm 앞 (좌우·방향 어긋남은 측정 오차 수준)
# 매트를 옮겨 원점을 축에 맞추고 extrinsics 를 다시 했다면 (0.0, 0.0) 으로 바꿀 것.
BASE_IN_MAT = (0.8, 2.0)
# 매트 좌표축과 로봇 정면 방향 사이의 회전 (도). 팔이 목표보다 시계 방향(위에서 볼 때)으로 w 도 돌아가 찍히면 +w 를 넣는다.
# 매트가 로봇 정면과 나란하지 않게 놓였거나 1번 서보의 정면(90도)이 어긋난 양이다. touch_test.py fit 이 제안한다. 0 이면 전과 같다.
BASE_YAW_DEG = 0.32

_mapper = [None]


def _m():
    if _mapper[0] is None:
        j = lambda f: os.path.join(CALIB_DIR, f)
        for f in ("camera_calib.yaml", "extrinsics.yaml"):
            if not os.path.exists(j(f)):
                sys.exit("%s 가 없습니다 (%s). calib_all.py intrinsics / extrinsics 를 먼저 실행하세요." % (f, CALIB_DIR))
        _mapper[0] = _ca.Mapper(calib=j("camera_calib.yaml"), ext=j("extrinsics.yaml"),
                                aux=j("aux_markers.json"), layout=j("aruco_mat_layout.json"), use_layout=True)   # 매트 마커(0~21)도 refresh 에 쓴다 (2026-12-05)
    return _mapper[0]


def _yaw():
    a = np.radians(BASE_YAW_DEG)
    return float(np.cos(a)), float(np.sin(a))


def mat_to_base(X, Y):
    c, s = _yaw()
    vx, vy = X - BASE_IN_MAT[0], Y - BASE_IN_MAT[1]           # 1번 축에서 본 매트 좌표
    vx, vy = c * vx - s * vy, s * vx + c * vy                 # 반시계로 BASE_YAW_DEG 돌려 팔의 어긋남을 상쇄
    return vy, -vx


def base_to_mat(x, y):
    c, s = _yaw()
    vx, vy = -y, x
    vx, vy = c * vx + s * vy, -s * vx + c * vy                # mat_to_base 의 역
    return BASE_IN_MAT[0] + vx, BASE_IN_MAT[1] + vy


def pix2base(H, u, v, h=0.0, cam=None):
    """픽셀 (원본 카메라 영상, 640x480) -> 강의 베이스 좌표 (x, y) mm.
    h : 그 픽셀이 가리키는 점의 높이 mm (bbox 중심이면 물체 높이의 절반)
    H, cam : 강의 코드와의 호환용. 사용하지 않는다 (보정값에 이미 들어 있음)."""
    X, Y = _m().to_mm(float(u), float(v), z=float(h or 0.0))
    x, y = mat_to_base(X, Y)
    return float(x), float(y)


LAST_REFRESH = {"n": 0, "dx": 0.0, "dy": 0.0, "seen": [], "known": []}   # 마지막 refresh 결과 (사용한 마커 수, 저장 보정 대비 화면 가운데 지면 점의 이동 mm, 화면에서 본 마커 id, 그중 등록된 것)


def refresh(frame_bgr):
    """화면에 보이는 매트 마커(0~21)·보조 마커(40~47)로 카메라 자세를 다시 푼다. 사용한 마커 수 반환(0 이면 이전 자세 유지).
    관측 자세의 반복 오차·카메라 마운트 틀어짐·매트 밀림으로 저장 보정(extrinsics.yaml)과 실제가 어긋나면
    지면 좌표가 거리에 비례해 치우친다(2026-12-05: 1.8° 기울기 차이로 5~9 mm 멀게 읽힘). 촬영마다 이 함수를 부른다.
    마커가 2개 미만이거나 카메라 위치가 저장 보정에서 30 mm 넘게 튀면 갱신하지 않는다(오검출 보호)."""
    m = _m()
    seen = []
    try:                                                     # 어떤 마커가 보였는지 기록 (부족할 때 원인 확인용: 물체에 가려짐 등)
        if m._det is None:
            m._det = _ca.make_detector()
        g = _ca.cv2.cvtColor(frame_bgr, _ca.cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        _, ids = m._det(g)
        seen = sorted(int(i) for i in ids.ravel()) if ids is not None else []
    except Exception:
        pass
    LAST_REFRESH.update(seen=seen, known=[i for i in seen if i in m.known])
    n = m.refresh(frame_bgr)
    if n:
        w, h = m.size
        rv, tv = m.rvec, m.tvec
        m.rvec, m.tvec = m.rvec0, m.tvec0
        x0, y0 = m.to_mm(w / 2.0, h / 2.0, 0.0)
        m.rvec, m.tvec = rv, tv
        x1, y1 = m.to_mm(w / 2.0, h / 2.0, 0.0)
        LAST_REFRESH.update(n=int(n), dx=float(x1 - x0), dy=float(y1 - y0))
    return n


def camera_base():
    """관측 자세에서 카메라 렌즈의 강의 좌표 (x, y, z) mm  (강의 코드의 CAM 에 해당)."""
    m = _m()
    C = _ca.camera_center(m.rvec, m.tvec)
    x, y = mat_to_base(C[0], C[1])
    return float(x), float(y), float(C[2])


def export_H(path="H.npy", nx=17, ny=13):
    """원본 픽셀 -> 강의 좌표 호모그래피를 근사해서 저장 (np.load('H.npy') 호환용).
    렌즈 왜곡은 호모그래피로 표현되지 않으므로, 근사 오차를 함께 돌려준다."""
    m = _m()
    w, h = m.size
    us, vs = np.meshgrid(np.linspace(20, w - 20, nx), np.linspace(20, h - 20, ny))
    px = np.c_[us.ravel(), vs.ravel()]
    XY = m.to_mm_many(px, z=0.0)
    base = np.c_[mat_to_base(XY[:, 0], XY[:, 1])]
    Hm, _ = _ca.cv2.findHomography(px.astype(np.float32), base.astype(np.float32), 0)
    p = (Hm @ np.c_[px, np.ones(len(px))].T).T
    err = np.linalg.norm(p[:, :2] / p[:, 2:3] - base, axis=1)
    np.save(path, Hm)
    return Hm, err


if __name__ == "__main__":
    m = _m()
    print("보정 폴더:", CALIB_DIR)
    print("1번 축 위치 (매트 좌표) = (%.1f, %.1f) mm  ← BASE_IN_MAT,  방향 보정 %.2f 도 ← BASE_YAW_DEG" % (BASE_IN_MAT + (BASE_YAW_DEG,)))
    print("카메라 위치 (강의 좌표 x, y, z) = (%.0f, %.0f, %.0f) mm   ← 강의 코드의 CAM" % camera_base())
    w, h = m.size
    for name, (u, v) in [("화면 중앙", (w / 2, h / 2)), ("왼쪽 위", (40, 40)), ("오른쪽 위", (w - 40, 40)),
                         ("왼쪽 아래", (40, h - 40)), ("오른쪽 아래", (w - 40, h - 40))]:
        print("  %-6s pixel (%3.0f, %3.0f) -> base (%6.1f, %6.1f) mm" % ((name, u, v) + pix2base(None, u, v)))
    Hm, err = export_H("H.npy")
    print("H.npy 저장 (호환용). 렌즈 왜곡을 무시한 근사 오차: 평균 %.1f / 최대 %.1f mm" % (err.mean(), err.max()))
    print("  → 실제 좌표 변환은 pix2base()가 왜곡까지 반영하므로 이 근사 오차와 무관합니다.")
