"""
synth_scene.py — 정답 깊이를 아는 가상 테이블 장면 렌더러 (motion_stereo 검증용)

장면: 400x300mm 테이블(무늬 + ArUco 4개), 종이컵(원기둥 r=35, h=95), 상자(60x40x60)
렌더링: 표면을 0.5mm 간격 점으로 샘플링 → 투영 → z-버퍼 (외부 렌더러 불필요)
"""
from __future__ import annotations

import cv2
import numpy as np

from motion_stereo import ARUCO_DICT, CameraModel, Pose

TABLE_X = (-200.0, 200.0)
TABLE_Y = (0.0, 300.0)
MARKER_SIZE = 40.0
QUIET_MM = 8.0
MARKERS = {0: (-170.0, 30.0), 1: (130.0, 30.0), 2: (150.0, 250.0), 3: (-190.0, 250.0), 4: (10.0, 30.0), 5: (10.0, 250.0)}  # (x_min, y_min)

CUP = {"center": (-60.0, 150.0), "r": 35.0, "h": 95.0}
BOX = {"center": (90.0, 190.0), "size": (60.0, 40.0, 60.0)}   # (sx, sy, sz)


def default_camera() -> CameraModel:
    K = np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1]])
    dist = np.array([-0.05, 0.01, 0.0, 0.0, 0.0])
    return CameraModel(K, dist, (640, 480))


def look_at(center: np.ndarray, target: np.ndarray, roll_deg: float = 0.0) -> Pose:
    """테이블 좌표계의 카메라 위치/주시점 → table→cam Pose"""
    z = target - center; z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])                      # rows: cam axes in table coords
    if roll_deg:
        c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
    t = -R @ center
    return Pose(R, t)


def perturb_pose(p: Pose, rot_deg: float, trans_mm: float, rng: np.random.Generator) -> Pose:
    """서보 오차 흉내: 회전 rot_deg(각 축 정규분포), 이동 trans_mm"""
    rv = rng.normal(0, np.radians(rot_deg), 3)
    dR, _ = cv2.Rodrigues(rv)
    R = dR @ p.R
    C = p.cam_center_in_table() + rng.normal(0, trans_mm, 3)
    return Pose(R, -R @ C)


# ----------------------------------------------------------------------------
# 테이블 텍스처 (1mm/px)
# ----------------------------------------------------------------------------
def make_table_texture(rng: np.random.Generator, res_mm: float = 1.0) -> np.ndarray:
    w = int((TABLE_X[1] - TABLE_X[0]) / res_mm); h = int((TABLE_Y[1] - TABLE_Y[0]) / res_mm)
    base = rng.integers(150, 200, (h, w), dtype=np.uint8)
    tex = cv2.GaussianBlur(base, (0, 0), 1.2)             # 종이결 같은 약한 무늬
    tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    # 모눈종이 선 (10mm 간격)
    for x in range(0, w, int(10 / res_mm)):
        cv2.line(tex, (x, 0), (x, h - 1), (120, 120, 120), 1)
    for y in range(0, h, int(10 / res_mm)):
        cv2.line(tex, (0, y), (w - 1, y), (120, 120, 120), 1)
    dic = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    s = int(MARKER_SIZE / res_mm)
    q = int(QUIET_MM / res_mm)                                     # 흰 여백(quiet zone)
    for mid, (xm, ym) in MARKERS.items():
        mk = cv2.aruco.generateImageMarker(dic, mid, s)
        u0 = int((xm - TABLE_X[0]) / res_mm)
        v0 = int((TABLE_Y[1] - (ym + MARKER_SIZE)) / res_mm)      # 이미지 위 = +Y
        tex[max(v0 - q, 0):v0 + s + q, max(u0 - q, 0):u0 + s + q] = 245
        tex[v0:v0 + s, u0:u0 + s] = cv2.cvtColor(mk, cv2.COLOR_GRAY2BGR)
    return tex


def table_lookup(tex: np.ndarray, x: np.ndarray, y: np.ndarray, res_mm: float = 1.0) -> np.ndarray:
    u = np.clip(((x - TABLE_X[0]) / res_mm).astype(int), 0, tex.shape[1] - 1)
    v = np.clip(((TABLE_Y[1] - y) / res_mm).astype(int), 0, tex.shape[0] - 1)
    return tex[v, u]


# ----------------------------------------------------------------------------
# 장면 표면 점 샘플링
# ----------------------------------------------------------------------------
def sample_scene(rng: np.random.Generator, step: float = 0.5, textured_objects: bool = True):
    tex = make_table_texture(rng)
    pts, cols = [], []

    # 테이블
    xs = np.arange(TABLE_X[0], TABLE_X[1], step); ys = np.arange(TABLE_Y[0], TABLE_Y[1], step)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    C = table_lookup(tex, P[:, 0], P[:, 1])
    pts.append(P); cols.append(C)

    # 컵(원기둥) — 측면 + 윗면(열린 컵이지만 단순화해 뚜껑 처리)
    cx, cy = CUP["center"]; r, hgt = CUP["r"], CUP["h"]
    th = np.arange(0, 2 * np.pi, step / r); zs = np.arange(0, hgt, step)
    TH, ZZ = np.meshgrid(th, zs)
    side = np.stack([cx + r * np.cos(TH).ravel(), cy + r * np.sin(TH).ravel(), ZZ.ravel()], 1)
    if textured_objects:
        stripe = ((ZZ.ravel() // 8).astype(int) % 2) * 60 + ((TH.ravel() * 6).astype(int) % 2) * 40
        sc = np.stack([200 - stripe, 180 - stripe, 120 - stripe // 2], 1)
    else:
        sc = np.full((len(side), 3), 215)
    pts.append(side); cols.append(sc)
    rr = np.arange(0, r, step)
    RR, TH2 = np.meshgrid(rr, th)
    top = np.stack([cx + RR.ravel() * np.cos(TH2).ravel(), cy + RR.ravel() * np.sin(TH2).ravel(),
                    np.full(RR.size, hgt)], 1)
    tc = np.full((len(top), 3), 230) if not textured_objects else \
        np.stack([230 - (RR.ravel() // 6 % 2) * 50] * 3, 1)
    pts.append(top); cols.append(tc)

    # 상자
    bx, by = BOX["center"]; sx, sy, sz = BOX["size"]
    def face(u, v, const_axis, const_val, ulim, vlim):
        U, V = np.meshgrid(np.arange(*ulim, step), np.arange(*vlim, step))
        P = np.zeros((U.size, 3)); P[:, u] = U.ravel(); P[:, v] = V.ravel(); P[:, const_axis] = const_val
        return P
    faces = [
        face(0, 1, 2, sz, (bx - sx / 2, bx + sx / 2), (by - sy / 2, by + sy / 2)),   # top
        face(0, 2, 1, by - sy / 2, (bx - sx / 2, bx + sx / 2), (0, sz)),              # front(-Y)
        face(0, 2, 1, by + sy / 2, (bx - sx / 2, bx + sx / 2), (0, sz)),              # back
        face(1, 2, 0, bx - sx / 2, (by - sy / 2, by + sy / 2), (0, sz)),              # left
        face(1, 2, 0, bx + sx / 2, (by - sy / 2, by + sy / 2), (0, sz)),              # right
    ]
    for F in faces:
        if textured_objects:
            # 시점에 무관한 고정 무늬 (표면 좌표의 함수) — 인쇄된 상자 무늬처럼
            U = np.floor(F[:, 0] / 3.0) + np.floor(F[:, 1] / 3.0); V = np.floor(F[:, 2] / 3.0)
            n = 80 + 40 * ((U + V) % 2) + 25 * ((np.floor(F[:, 0] / 7) * 31 + np.floor(F[:, 2] / 7) * 17) % 3)
            n = n.astype(np.int32)[:, None]
            c = np.concatenate([n + 40, n, n + 10], 1)
        else:
            c = np.full((len(F), 3), 90)
        pts.append(F); cols.append(c)

    P = np.concatenate(pts).astype(np.float64)
    C = np.concatenate(cols).astype(np.uint8)
    return P, C


# ----------------------------------------------------------------------------
# 렌더 (z-버퍼)
# ----------------------------------------------------------------------------
def render(P: np.ndarray, C: np.ndarray, cam: CameraModel, pose: Pose,
           noise_sigma: float = 2.0, rng: np.random.Generator | None = None):
    """반환: (BGR 이미지, 정답 깊이맵 Z(mm) in cam frame, nan=배경)"""
    w, h = cam.size
    pc = P @ pose.R.T + pose.t
    front = pc[:, 2] > 1.0
    pc, Cc = pc[front], C[front]
    rvec = np.zeros(3); tvec = np.zeros(3)
    uv, _ = cv2.projectPoints(pc, rvec, tvec, cam.K, cam.dist)
    uv = uv.reshape(-1, 2)
    u = np.round(uv[:, 0]).astype(int); v = np.round(uv[:, 1]).astype(int)
    m = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z, Cc = u[m], v[m], pc[m, 2], Cc[m]
    # painter: 먼 것부터 그려서 가까운 것이 덮어쓰게
    order = np.argsort(-z)
    img = np.zeros((h, w, 3), np.uint8)
    depth = np.full((h, w), np.nan, np.float32)
    img[v[order], u[order]] = Cc[order]
    depth[v[order], u[order]] = z[order]
    # 샘플 틈 메우기
    hole = np.isnan(depth)
    if hole.any():
        depth_f = np.nan_to_num(depth, nan=0).astype(np.float32)
        depth_f = cv2.medianBlur(depth_f, 3)
        depth[hole] = np.where(depth_f[hole] > 0, depth_f[hole], np.nan)
        img = cv2.inpaint(img, hole.astype(np.uint8), 2, cv2.INPAINT_TELEA)
    img = cv2.GaussianBlur(img, (0, 0), 0.6)                    # 렌즈 흐림 흉내
    if noise_sigma > 0:
        rng = rng or np.random.default_rng(0)
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise_sigma, img.shape), 0, 255).astype(np.uint8)
    return img, depth


def gt_height_map_truth(x: float, y: float) -> float:
    """테이블 좌표 (x,y) 의 정답 높이"""
    cx, cy = CUP["center"]
    if (x - cx) ** 2 + (y - cy) ** 2 <= CUP["r"] ** 2:
        return CUP["h"]
    bx, by = BOX["center"]; sx, sy, sz = BOX["size"]
    if abs(x - bx) <= sx / 2 and abs(y - by) <= sy / 2:
        return sz
    return 0.0
