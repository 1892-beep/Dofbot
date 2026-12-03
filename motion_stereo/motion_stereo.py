"""
motion_stereo.py — eye-in-hand 모션 스테레오로 테이블 좌표계 높이 맵 생성

파이프라인 (한 방향, 한 쌍 기준):
  1. 두 프레임(자세 A/B)에서 ArUco로 카메라 자세(table→cam) 추정
  2. 두 자세로부터 상대 변환 R, t 계산
  3. cv2.stereoRectify → SGBM → 시차 → 깊이 (수직/수평 베이스라인 모두 처리)
  4. 점군을 테이블 좌표계로 변환 → 높이 맵 → 장애물 마스크
  5. (선택) 단안 깊이(Depth Anything 등)를 스테레오 점으로 스케일 피팅해 구멍 메우기

좌표계:
  table: X 오른쪽, Y 로봇에서 멀어지는 방향, Z 위 (단위 mm)
  cam  : OpenCV 관례 (Z 전방, X 오른쪽, Y 아래)

Jetson 사용 예 (Python 3.6, cv2.aruco 없어도 됨):
  python3 motion_stereo.py capture --cam 0 --out A.jpg            # 자세 A 에서
  python3 motion_stereo.py capture --cam 0 --out B.jpg            # 자세 B 에서
  python3 motion_stereo.py pair A.jpg B.jpg --calib calib/intrinsics.yaml \
      --markers calib/aruco_mat_layout.json --detector calib_all:detect_markers --out out/
"""
import json
import sys

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50 if hasattr(cv2, "aruco") else 0   # Jetson(aruco 없음) 호환


# ----------------------------------------------------------------------------
# 데이터 구조
# ----------------------------------------------------------------------------
class CameraModel:
    """K: 3x3, dist: 왜곡 계수 (n,), size: (w, h)"""
    def __init__(self, K, dist, size):
        self.K = np.asarray(K, dtype=np.float64)
        self.dist = np.asarray(dist, dtype=np.float64).ravel()
        self.size = (int(size[0]), int(size[1]))


class Pose:
    """table → cam 변환: p_cam = R @ p_table + t"""
    def __init__(self, R, t):
        self.R = np.asarray(R, dtype=np.float64)
        self.t = np.asarray(t, dtype=np.float64).ravel()

    @property
    def T(self):
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T

    def cam_center_in_table(self):
        return -self.R.T @ self.t

    def to_table(self, p_cam):
        """(N,3) cam → table"""
        return (p_cam - self.t) @ self.R          # (R^T (p - t))^T


class StereoResult:
    def __init__(self, points_table, depth_ref, disparity, ref_index, baseline_mm, axis, rect=None):
        self.points_table = points_table   # (N,3) 테이블 좌표 점군
        self.depth_ref = depth_ref         # (H,W) 기준 카메라 정류 좌표계의 Z (mm), 무효 = nan
        self.disparity = disparity         # (H,W) float px
        self.ref_index = ref_index         # 0: 1번 프레임이 기준, 1: 2번 프레임이 기준
        self.baseline_mm = baseline_mm
        self.axis = axis                   # "horizontal" | "vertical"
        self.rect = rect or {}             # R1,R2,P1,P2, zoom 등


# ----------------------------------------------------------------------------
# 1. ArUco 자세 추정
# ----------------------------------------------------------------------------
def make_marker_map(markers, size_mm):
    """
    markers: {id: (x_min, y_min)}  — 마커 왼쪽아래(테이블 좌표) 위치
    반환: {id: (4,3)} 코너 3D 좌표, ArUco 검출 코너 순서(TL,TR,BR,BL)와 일치.
    마커 이미지를 테이블 위에 '위쪽 = +Y' 방향으로 붙였다고 가정.
    """
    out = {}
    s = size_mm
    for mid, (x, y) in markers.items():
        out[int(mid)] = np.array([
            [x,     y + s, 0.0],   # TL
            [x + s, y + s, 0.0],   # TR
            [x + s, y,     0.0],   # BR
            [x,     y,     0.0],   # BL
        ], dtype=np.float64)
    return out


_MARKER_DETECTOR = None


def set_marker_detector(fn):
    """
    외부 ArUco 검출기 등록. fn(gray_uint8) -> (corners, ids)
      corners: 길이 N 의 리스트, 각 원소 (4,2) float — 코너 순서 TL,TR,BR,BL (cv2.aruco 와 동일)
      ids:     길이 N 의 int 리스트/배열
    Jetson 처럼 cv2.aruco 가 없는 환경에서 calib_all.py 의 내장 검출기를 감싸서 등록한다.
    """
    global _MARKER_DETECTOR
    _MARKER_DETECTOR = fn


def detect_markers(img):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if _MARKER_DETECTOR is not None:
        corners, ids = _MARKER_DETECTOR(gray)
        corners = [np.asarray(c, dtype=np.float32).reshape(4, 2) for c in corners]
        return corners, np.asarray(ids, dtype=int).reshape(-1, 1)
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco 가 없습니다. set_marker_detector() 로 외부 검출기를 등록하세요.")
    dic = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    if hasattr(cv2.aruco, "ArucoDetector"):            # OpenCV >= 4.7
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.ArucoDetector(dic, params).detectMarkers(gray)
    else:                                              # OpenCV 4.1 ~ 4.6
        params = cv2.aruco.DetectorParameters_create()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dic, parameters=params)
    if ids is None:
        return [], np.zeros((0, 1), int)
    return [c.reshape(4, 2) for c in corners], ids


def estimate_pose_aruco(img, cam, marker_map, min_markers=2):
    """ArUco 마커들로 table→cam 자세를 PnP로 추정. 재투영 오차(px)도 반환."""
    corners, ids = detect_markers(img)
    obj, imgp, used = [], [], []
    for c, i in zip(corners, ids.ravel()):
        if int(i) in marker_map:
            obj.append(marker_map[int(i)])
            imgp.append(np.asarray(c).reshape(4, 2))
            used.append(int(i))
    info = {"markers_used": used, "reproj_err_px": None}
    if len(used) < min_markers:
        return None, info
    obj = np.concatenate(obj).astype(np.float64)
    imgp = np.concatenate(imgp).astype(np.float64)
    flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj, imgp, cam.K, cam.dist, flags=flag)
    if not ok:
        return None, info
    if hasattr(cv2, "solvePnPRefineLM"):
        rvec, tvec = cv2.solvePnPRefineLM(obj, imgp, cam.K, cam.dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, cam.dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - imgp, axis=1)
    info["reproj_err_px"] = float(err.mean())
    R, _ = cv2.Rodrigues(rvec)
    return Pose(R, tvec.ravel()), info


# ----------------------------------------------------------------------------
# 2~3. 상대 자세 → 정류 → SGBM → 깊이
# ----------------------------------------------------------------------------
def relative_pose(p1, p2):
    """cam1 → cam2: p_c2 = R @ p_c1 + t"""
    R = p2.R @ p1.R.T
    t = p2.t - R @ p1.t
    return R, t


def refine_relative_pose(img1, img2, cam, pose1, pose2,
                         max_angle_diff_deg = 3.0):
    """
    ArUco 로 구한 두 자세의 상대 변환(R, t)을 테이블 평면 호모그래피로 정밀화.
    - 테이블 장면은 평면이 지배적이라 Essential matrix 는 퇴화하지만, 호모그래피는 잘 맞는다.
    - H = K (R - t n^T / d) K^-1 를 분해하면 R, t/d, n 이 나오고, 평면 법선 n 과 거리 d 는
      ArUco 자세(pose1)에서 알고 있으므로 해를 고르고 스케일을 복원할 수 있다.
    - 결과가 ArUco 상대 자세와 max_angle_diff_deg 이상 다르면 ArUco 값을 그대로 둔다.
    반환: (정밀화된 pose2, info)
    """
    R0, t0 = relative_pose(pose1, pose2)
    info = {"refined": False, "matches": 0, "inliers": 0, "angle_change_deg": 0.0}
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if img1.ndim == 3 else img1
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if img2.ndim == 3 else img2
    if hasattr(cv2, "SIFT_create"):
        det = cv2.SIFT_create(nfeatures=3000); norm = cv2.NORM_L2
    else:                                              # Jetson 구버전 OpenCV: ORB 로 대체
        det = cv2.ORB_create(nfeatures=3000); norm = cv2.NORM_HAMMING
    k1, d1 = det.detectAndCompute(g1, None); k2, d2 = det.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return pose2, info
    bf = cv2.BFMatcher(norm)
    good = [m for m, n in bf.knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    info["matches"] = len(good)
    if len(good) < 30:
        return pose2, info
    p1 = np.float32([k1[m.queryIdx].pt for m in good]); p2 = np.float32([k2[m.trainIdx].pt for m in good])
    p1u = cv2.undistortPoints(p1.reshape(-1, 1, 2), cam.K, cam.dist, P=cam.K).reshape(-1, 2)
    p2u = cv2.undistortPoints(p2.reshape(-1, 1, 2), cam.K, cam.dist, P=cam.K).reshape(-1, 2)
    H, inl = cv2.findHomography(p1u, p2u, cv2.RANSAC, 1.0)
    if H is None:
        return pose2, info
    info["inliers"] = int(inl.sum())
    if info["inliers"] < 30:
        return pose2, info
    # 테이블 평면(z=0, 법선 +Z)을 cam1 좌표계로: n_c = R1 ez, d = n_c · (-t1)... 평면 위 점 X: n_c·X = d
    n_c = pose1.R @ np.array([0.0, 0.0, 1.0])
    d = float(n_c @ pose1.t)                   # 평면 위 점 X_c = R1 X_t + t1 → n_c·X_c = n_c·t1 (X_t 의 z=0)
    if d < 0:
        n_c, d = -n_c, -d
    nsol, Rs, ts, ns = cv2.decomposeHomographyMat(H, cam.K)
    best, best_score = None, 1e9
    for R, tn, n in zip(Rs, ts, ns):
        n = n.ravel(); tn = tn.ravel()
        if n @ n_c < 0:                        # 법선 부호 통일
            n, tn = -n, -tn
        dR = R @ R0.T
        ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        nang = np.degrees(np.arccos(np.clip(n @ n_c, -1, 1)))
        score = ang + nang
        if score < best_score:
            best_score, best = score, (R, tn * d, ang)
    if best is None:
        return pose2, info
    R, t, ang = best
    info["angle_change_deg"] = float(ang)
    if ang > max_angle_diff_deg or np.linalg.norm(t - t0) > 0.5 * np.linalg.norm(t0):
        return pose2, info
    info["refined"] = True
    return Pose(R @ pose1.R, R @ pose1.t + t), info


def _sgbm(num_disp, min_disp, block = 5, strict=False):
    """strict: 경계 번짐(전경 치마)을 줄이는 설정 (2026-12-03 Jetson 실물). 작은 창, 작은 P1(경사보다 계단을 선호),
    좌우 일관성 0 px, uniqueness 15. 유효 영역은 줄어든다."""
    if strict:
        return cv2.StereoSGBM_create(
            minDisparity=min_disp, numDisparities=num_disp, blockSize=block,
            P1=4 * block * block, P2=8 * block * block,
            disp12MaxDiff=0, uniquenessRatio=15, speckleWindowSize=200, speckleRange=1,
            preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
    return cv2.StereoSGBM_create(
        minDisparity=min_disp, numDisparities=num_disp, blockSize=block,
        P1=8 * block * block, P2=32 * block * block,
        disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def stereo_pair(img1, img2, cam, pose1, pose2,
                z_range_mm = (150.0, 700.0), block=5, alpha=0, strict=False):
    """
    두 프레임 + 두 자세 → 테이블 좌표계 점군.
    베이스라인 방향(수평/수직)과 카메라 순서는 자동 판정.
    alpha: cv2.stereoRectify 의 alpha. 0 = 유효 영역만 남게 잘라 확대(기본). 두 영상이 광축 둘레로 많이 돌아 있으면(손목 회전 베이스라인)
      0 은 확대율이 폭발하므로 -1(확대 없음, 두 영상 모두 유효한 ROI 밖은 무효 처리) 을 쓴다. 2026-12-03 Jetson 실물 대응.
    """
    R, t = relative_pose(pose1, pose2)
    w, h = cam.size
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        cam.K, cam.dist, cam.K, cam.dist, (w, h), R, t.reshape(3, 1),
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)

    # 베이스라인 축: P2[idx,3] = f * Tb, Tb = 정류된 cam1 좌표계에서 본 cam2 의 상대 이동(부호 포함)
    idx = 0 if abs(P2[0, 3]) > abs(P2[1, 3]) else 1
    axis = "horizontal" if idx == 0 else "vertical"
    f = P1[idx, idx]
    Tb = P2[idx, 3] / f
    B = abs(Tb)

    # SGBM 규약: 기준(left) 카메라 기준으로 상대 카메라가 +축 쪽에 있어야 시차가 양수.
    # OpenCV 표준 스테레오(cam2 가 오른쪽)에서는 T[0] = -B → Tb < 0 → 기준 = cam1.
    # Tb > 0 이면 cam2 가 왼쪽/위쪽 → 기준 = cam2 로 바꿔 매칭.
    if Tb < 0:
        ref = 0
        Rr, Ro, Pr, Po = R1, R2, P1, P2
        img_ref, img_oth, pose_ref = img1, img2, pose1
        roi_ref = roi1
    else:
        ref = 1
        Rr, Ro, Pr, Po = R2, R1, P2, P1
        img_ref, img_oth, pose_ref = img2, img1, pose2
        roi_ref = roi2

    mapRx, mapRy = cv2.initUndistortRectifyMap(cam.K, cam.dist, Rr, Pr, (w, h), cv2.CV_32FC1)
    mapOx, mapOy = cv2.initUndistortRectifyMap(cam.K, cam.dist, Ro, Po, (w, h), cv2.CV_32FC1)
    rect_ref = cv2.remap(img_ref, mapRx, mapRy, cv2.INTER_LINEAR)
    rect_oth = cv2.remap(img_oth, mapOx, mapOy, cv2.INTER_LINEAR)
    g_ref = cv2.cvtColor(rect_ref, cv2.COLOR_BGR2GRAY) if rect_ref.ndim == 3 else rect_ref
    g_oth = cv2.cvtColor(rect_oth, cv2.COLOR_BGR2GRAY) if rect_oth.ndim == 3 else rect_oth

    # 정류 후 초점거리가 원래보다 크게 커지면 베이스라인이 시선(광축)과 너무 가깝다는 뜻
    zoom = f / cam.K[0, 0]
    if zoom > 2.0:
        print(f"[motion_stereo] 경고: 정류 확대율 {zoom:.1f}x — 베이스라인이 광축에 가깝습니다. "
              f"카메라 이동 방향을 시선과 수직으로 잡으세요.")

    # 예상 시차 범위 → SGBM 파라미터
    d_max = f * B / z_range_mm[0]
    d_min = f * B / z_range_mm[1]
    min_disp = int(np.floor(d_min / 16.0) * 16)
    num_disp = int(np.ceil((d_max - min_disp) / 16.0) * 16)
    if axis == "vertical":        # 수직 베이스라인은 전치해서 '수평'으로 매칭
        g_ref_m, g_oth_m = np.ascontiguousarray(g_ref.T), np.ascontiguousarray(g_oth.T)
    else:
        g_ref_m, g_oth_m = g_ref, g_oth
    # 시차 탐색 범위는 매칭 방향 영상 폭을 넘을 수 없음
    width_m = g_ref_m.shape[1]
    num_disp = int(np.clip(num_disp, 16, 512))
    if min_disp + num_disp > width_m - 16:
        num_disp = max(16, int((width_m - 16 - min_disp) // 16) * 16)
    if min_disp + num_disp > width_m - 16 or min_disp < 0:
        print(f"[motion_stereo] 경고: 시차 범위({min_disp}..{min_disp+num_disp}px)가 영상 폭({width_m})을 넘음 — 매칭 생략")
        empty = np.full((h, w), np.nan, np.float32)
        return StereoResult(np.zeros((0, 3)), empty, empty, 0, float(B), axis,
                            {"R1": R1, "R2": R2, "P1": P1, "P2": P2, "R_ref": Rr, "P_ref": Pr,
                             "min_disp": min_disp, "num_disp": num_disp, "rect_ref": rect_ref, "rect_oth": rect_oth, "zoom": float(zoom), "roi_ref": roi_ref})

    sgbm = _sgbm(num_disp, min_disp, block, strict)
    # SGBM 은 왼쪽 (min+num)px 를 무효 처리 → 왼쪽에 패딩을 붙여 계산 후 잘라냄
    pad = min_disp + num_disp
    pr = cv2.copyMakeBorder(g_ref_m, 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0)
    po = cv2.copyMakeBorder(g_oth_m, 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0)
    disp = sgbm.compute(pr, po).astype(np.float32)[:, pad:] / 16.0
    if axis == "vertical":
        disp = np.ascontiguousarray(disp.T)

    valid = disp > min_disp
    if alpha != 0 and roi_ref is not None and roi_ref[2] > 0 and roi_ref[3] > 0:
        rx, ry, rw, rh = roi_ref                      # 정류 뒤 기준 영상에서 유효한 사각형 밖(검은 띠)은 매칭 결과를 버린다
        m = np.zeros_like(valid)
        m[ry:ry + rh, rx:rx + rw] = True
        valid &= m
    disp[~valid] = np.nan

    fx, fy = Pr[0, 0], Pr[1, 1]
    cx, cy = Pr[0, 2], Pr[1, 2]
    Z = f * B / disp                                   # (H,W), nan 무효
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    pts_rect = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    m = np.isfinite(pts_rect).all(axis=1)
    pts_rect = pts_rect[m]
    pts_cam = pts_rect @ Rr                            # (Rr^T p)^T : 정류계 → 원 카메라계
    pts_table = pose_ref.to_table(pts_cam)

    return StereoResult(
        points_table=pts_table, depth_ref=Z, disparity=disp, ref_index=ref,
        baseline_mm=float(B), axis=axis,
        rect={"R1": R1, "R2": R2, "P1": P1, "P2": P2, "rect_ref": rect_ref, "rect_oth": rect_oth,
              "R_ref": Rr, "P_ref": Pr, "min_disp": min_disp, "num_disp": num_disp, "zoom": float(zoom), "roi_ref": roi_ref},
    )


# ----------------------------------------------------------------------------
# 4. 높이 맵 / 장애물 그리드
# ----------------------------------------------------------------------------
class HeightMap:
    def __init__(self, x0, y0, cell, height, count):
        self.x0, self.y0, self.cell = x0, y0, cell
        self.height = height               # (ny,nx) mm, 관측 없음 = nan
        self.count = count

    def obstacle_mask(self, thresh_mm = 10.0):
        return np.where(np.isfinite(self.height), self.height, 0.0) > thresh_mm

    def cell_center(self, iy, ix):
        return self.x0 + (ix + 0.5) * self.cell, self.y0 + (iy + 0.5) * self.cell


def build_height_map(pts_table, bounds=((-200, 200), (0, 300)), cell_mm = 5.0,
                     z_clip=(-30.0, 300.0), percentile = 90.0, min_count=3):
    (x0, x1), (y0, y1) = bounds
    nx = int(np.ceil((x1 - x0) / cell_mm)); ny = int(np.ceil((y1 - y0) / cell_mm))
    p = pts_table
    m = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1) & \
        (p[:, 2] >= z_clip[0]) & (p[:, 2] <= z_clip[1])
    p = p[m]
    ix = ((p[:, 0] - x0) / cell_mm).astype(int)
    iy = ((p[:, 1] - y0) / cell_mm).astype(int)
    key = iy * nx + ix
    order = np.argsort(key, kind="mergesort")   # numpy 1.13: "stable" 없음 (mergesort 가 안정 정렬)
    key, z = key[order], p[order, 2]
    height = np.full(nx * ny, np.nan, np.float32)
    count = np.zeros(nx * ny, np.int32)
    if len(key):
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        ends = np.r_[starts[1:], len(key)]
        for s, e in zip(starts, ends):
            if e - s >= min_count:
                height[key[s]] = np.percentile(z[s:e], percentile)
            count[key[s]] = e - s
    return HeightMap(x0, y0, cell_mm, height.reshape(ny, nx), count.reshape(ny, nx))


def merge_height_maps(maps):
    """여러 방향 스캔 결과 병합 (같은 격자 가정). 관측된 셀은 최대 높이."""
    h = np.stack([m.height for m in maps])
    c = np.stack([m.count for m in maps])
    out = np.nanmax(np.where(np.isnan(h), -np.inf, h), axis=0)
    out[np.isinf(out)] = np.nan
    return HeightMap(maps[0].x0, maps[0].y0, maps[0].cell, out.astype(np.float32), c.sum(0))


# ----------------------------------------------------------------------------
# 5. 단안 상대 깊이 → metric 스케일 피팅 (Depth Anything 출력용)
# ----------------------------------------------------------------------------
def fit_mono_to_metric(mono_disp, metric_depth, iters = 200,
                       inlier_tol = 0.08, seed = 0):
    """
    1/Z_metric ≈ s * mono_disp + t  를 RANSAC + 최소제곱으로 피팅.
    mono_disp: 단안 모델 출력(상대 역깊이), metric_depth: 스테레오 깊이(nan 무효). 같은 해상도.
    반환: (s, t, metric_depth_full)
    """
    m = np.isfinite(metric_depth) & (metric_depth > 0) & np.isfinite(mono_disp)
    d = mono_disp[m].astype(np.float64)
    inv = 1.0 / metric_depth[m].astype(np.float64)
    if len(d) < 50:
        raise ValueError("스테레오 유효 점이 너무 적음")
    rng = np.random.RandomState(seed)   # numpy 1.13 호환
    best, best_in = None, 0
    for _ in range(iters):
        i = rng.choice(len(d), 2, replace=False)
        if abs(d[i[0]] - d[i[1]]) < 1e-9:
            continue
        s = (inv[i[0]] - inv[i[1]]) / (d[i[0]] - d[i[1]])
        t = inv[i[0]] - s * d[i[0]]
        pred = s * d + t
        inl = np.abs(pred - inv) < inlier_tol * inv
        n = int(inl.sum())
        if n > best_in:
            best_in, best = n, inl
    A = np.stack([d[best], np.ones(best.sum())], 1)
    s, t = np.linalg.lstsq(A, inv[best], rcond=-1)[0]
    full = 1.0 / (s * mono_disp.astype(np.float64) + t)
    full[~np.isfinite(full) | (full <= 0)] = np.nan
    return float(s), float(t), full.astype(np.float32)


# ----------------------------------------------------------------------------
# 파일 로더 (여러 형식 허용) 와 CLI — Jetson 에서 사용
# ----------------------------------------------------------------------------
def _find_key(d, names):
    for n in names:
        if n in d:
            return d[n]
    raise KeyError("키를 찾지 못함: %s (있는 키: %s)" % (names, list(d.keys())))


def load_calib(path, size=(640, 480)):
    """
    카메라 내부 파라미터 로드. .npz / .json / .yaml(.yml) 지원.
    키 이름은 K | camera_matrix | mtx,  dist | dist_coeffs | distortion 중 아무거나.
    """
    if path.endswith(".npz"):
        d = dict(np.load(path))
    elif path.endswith(".json"):
        d = json.load(open(path))
    elif open(path, "rb").read(9).startswith(b"%YAML:1.0"):     # OpenCV FileStorage (calib_all.py 의 camera_calib.yaml)
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        d = {"K": fs.getNode("K").mat(), "dist": fs.getNode("dist").mat()}
        for k in ("width", "height"):
            n = fs.getNode(k)
            if not n.empty():
                d[k] = int(n.real())
        fs.release()
    else:
        import yaml
        d = yaml.safe_load(open(path))
        if isinstance(d, dict) and "camera_matrix" in d and isinstance(d["camera_matrix"], dict):
            d["camera_matrix"] = d["camera_matrix"].get("data")   # OpenCV FileStorage 스타일
        if isinstance(d, dict) and "dist_coeffs" in d and isinstance(d["dist_coeffs"], dict):
            d["dist_coeffs"] = d["dist_coeffs"].get("data")
    K = np.asarray(_find_key(d, ["K", "camera_matrix", "mtx"]), dtype=np.float64).reshape(3, 3)
    dist = np.asarray(_find_key(d, ["dist", "dist_coeffs", "distortion", "D"]), dtype=np.float64).ravel()
    if "size" in d:
        size = tuple(int(x) for x in np.asarray(d["size"]).ravel()[:2])
    elif "width" in d and "height" in d:
        size = (int(d["width"]), int(d["height"]))
    return CameraModel(K, dist, size)


def load_markers(path):
    """
    마커 맵 로드 → {id: (4,3) 코너 테이블 좌표(mm)}.
    지원 형식:
      (a) {"size_mm": 40, "markers": {"0": [x_min, y_min], ...}}       — 마커 왼쪽아래, 위쪽 = +Y
      (b) {"size_mm": 40, "markers": {"0": {"x": .., "y": ..}, ...}}   — 마커 중심
      (c) {"markers": [{"id": 0, "corners": [[x,y],[x,y],[x,y],[x,y]]}, ...]} — 코너 직접 (TL,TR,BR,BL)
      (d) {"markers": [{"id": 0, "x": .., "y": .., "size": 40}, ...]} — 중심 + 크기
    aruco_mat_layout.json 이 다른 형식이면 이 함수에 분기를 하나 추가하면 된다.
    """
    j = json.load(open(path))
    size = float(j.get("size_mm", j.get("marker_size_mm", j.get("size", 40.0))))
    m = j["markers"]
    out = {}
    if isinstance(m, dict):
        for k, v in m.items():
            if isinstance(v, dict):                       # (b) 중심
                cx, cy = float(v["x"]), float(v["y"]); s = float(v.get("size", size))
                out.update(make_marker_map({int(k): (cx - s / 2, cy - s / 2)}, s))
            else:                                          # (a) 왼쪽아래
                out.update(make_marker_map({int(k): (float(v[0]), float(v[1]))}, size))
    else:
        for e in m:
            mid = int(e["id"])
            if "corners" in e:                             # (c)
                c = np.asarray(e["corners"], dtype=np.float64)
                out[mid] = np.c_[c, np.zeros(4)] if c.shape[1] == 2 else c
            else:                                          # (d)
                s = float(e.get("size", size))
                out.update(make_marker_map({mid: (float(e["x"]) - s / 2, float(e["y"]) - s / 2)}, s))
    return out


def load_external_detector(spec):
    """'모듈:함수' 문자열로 외부 검출기 등록. 예: --detector calib_all:detect_markers"""
    mod, fn = spec.split(":")
    import importlib
    set_marker_detector(getattr(importlib.import_module(mod), fn))


def grab_latest(cap, flush=6):
    """V4L2 버퍼에 쌓인 오래된 프레임을 버리고 최신 프레임 1장"""
    for _ in range(flush):
        cap.grab()
    ok, frame = cap.read()
    return frame if ok else None


def _cli_capture(args):
    import argparse
    ap = argparse.ArgumentParser(description="카메라에서 최신 프레임 1장 저장 (팔을 멈춘 뒤 실행)")
    ap.add_argument("--cam", type=int, default=0); ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480); ap.add_argument("--out", required=True)
    ap.add_argument("--settle", type=float, default=0.5, help="저장 전 대기(초)")
    a = ap.parse_args(args)
    import time
    cap = cv2.VideoCapture(a.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    time.sleep(a.settle)
    frame = grab_latest(cap)
    cap.release()
    if frame is None:
        sys.exit("프레임을 읽지 못함")
    cv2.imwrite(a.out, frame); print("saved", a.out, frame.shape)


def _cli_pair(args):
    import argparse
    ap = argparse.ArgumentParser(description="두 프레임 → ArUco 자세 → 스테레오 → 높이 맵")
    ap.add_argument("imgA"); ap.add_argument("imgB")
    ap.add_argument("--calib", required=True); ap.add_argument("--markers", required=True)
    ap.add_argument("--detector", default=None, help="cv2.aruco 가 없을 때 '모듈:함수'")
    ap.add_argument("--out", default="out")
    ap.add_argument("--zmin", type=float, default=120.0); ap.add_argument("--zmax", type=float, default=600.0)
    ap.add_argument("--bounds", type=float, nargs=4, default=[-300, 300, 0, 300], metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    ap.add_argument("--cell", type=float, default=5.0)
    ap.add_argument("--refine", action="store_true", help="호모그래피로 상대 자세 정밀화 (마커가 3개 이하일 때만 권장)")
    a = ap.parse_args(args)
    import os; os.makedirs(a.out, exist_ok=True)
    if a.detector:
        load_external_detector(a.detector)
    cam = load_calib(a.calib); mm = load_markers(a.markers)
    A, B = cv2.imread(a.imgA), cv2.imread(a.imgB)
    if A is None or B is None:
        sys.exit("이미지를 읽지 못함")
    cam.size = (A.shape[1], A.shape[0])
    pA, iA = estimate_pose_aruco(A, cam, mm); pB, iB = estimate_pose_aruco(B, cam, mm)
    print("poseA:", iA); print("poseB:", iB)
    if pA is None or pB is None:
        sys.exit("ArUco 자세 추정 실패 (마커 2개 이상 필요)")
    print("camA(table):", pA.cam_center_in_table().round(1), " camB(table):", pB.cam_center_in_table().round(1))
    print("baseline(mm): %.1f" % np.linalg.norm(pA.cam_center_in_table() - pB.cam_center_in_table()))
    if a.refine:
        pB, rinfo = refine_relative_pose(A, B, cam, pA, pB); print("refine:", rinfo)
    res = stereo_pair(A, B, cam, pA, pB, z_range_mm=(a.zmin, a.zmax))
    valid = np.isfinite(res.disparity).mean() * 100
    print("axis=%s B=%.1fmm zoom=%.2fx valid=%.1f%% disp %d..%d" % (
        res.axis, res.baseline_mm, res.rect["zoom"], valid, res.rect["min_disp"], res.rect["min_disp"] + res.rect["num_disp"]))
    bx = ((a.bounds[0], a.bounds[1]), (a.bounds[2], a.bounds[3]))
    hm = build_height_map(res.points_table, bounds=bx, cell_mm=a.cell)
    np.save(os.path.join(a.out, "points_table.npy"), res.points_table)
    np.save(os.path.join(a.out, "height_map.npy"), hm.height)
    np.save(os.path.join(a.out, "disparity.npy"), res.disparity)
    for name, img in (("rect_ref.png", res.rect["rect_ref"]), ("rect_oth.png", res.rect["rect_oth"])):
        cv2.imwrite(os.path.join(a.out, name), img)
    d = np.where(np.isfinite(res.disparity), res.disparity, 0).astype(np.float32); d = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, "disparity.png"), cv2.applyColorMap(d, cv2.COLORMAP_JET))
    vis = np.where(np.isfinite(hm.height), hm.height, -1); vis = np.clip(vis, 0, 150) / 150.0 * 255
    vis = cv2.resize(vis.astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(a.out, "height_map.png"), cv2.applyColorMap(np.flipud(vis), cv2.COLORMAP_VIRIDIS))
    obs = np.isfinite(hm.height)
    tab = hm.height[obs]
    print("height map: observed %.1f%% cells, table-level median %.1fmm, obstacle cells(>10mm) %d" % (
        obs.mean() * 100, np.median(tab[tab < 10]) if (tab < 10).any() else float("nan"), int(hm.obstacle_mask().sum())))
    print("saved to", a.out)


if __name__ == "__main__":
    cmds = {"pair": _cli_pair, "capture": _cli_capture}
    if len(sys.argv) > 1 and sys.argv[1] in cmds:
        cmds[sys.argv[1]](sys.argv[2:])
    else:
        print(__doc__); print("commands:", ", ".join(cmds))
