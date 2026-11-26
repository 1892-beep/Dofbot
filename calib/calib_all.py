#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DOFBOT L2 통합 좌표 보정: 렌즈 왜곡 → ArUco 매트 호모그래피·카메라 자세 → 검증점 오차

좌표계: 원점 = 로봇 베이스 중심, +X 오른쪽, +Y 로봇 정면, +Z 위, 단위 mm (작업대 = Z 0)

명령 (Jetson에서 SSH로 실행, 화면 불필요)
  0) 실시간 확인 (Jetson 모니터, SSH면 export DISPLAY=:1)
     python3 calib_all.py preview --cam 0 [--chess]
  1) 렌즈 왜곡  (미리보기 창에서 SPACE로 저장, --auto = 자동 저장, --no-preview = 창 없이 자동)
     python3 calib_all.py intrinsics-capture --cam 0 --width 640 --height 480
     python3 calib_all.py intrinsics --square 25
  2) 매트 호모그래피 + 카메라 자세 (팔은 관측 자세, 매트를 깔고)
     python3 calib_all.py extrinsics --cam 0  [--mat_scale 1.01 1.0  ← 매트 인쇄 배율 실측값]
       → extrinsics.yaml, aux_markers.json(가장자리 마커 30~33 위치), extrinsics_check.jpg
  3) 검증점 오차 (검증 마커 40~47을 격자 교차점에 놓고)
     python3 calib_all.py verify --cam 0          (처음 실행하면 verify_points.csv 양식 생성)
  4) 매트 제거 → 가장자리 마커 30~33을 작업대에 붙이고 등록
     python3 calib_all.py register-aux --cam 0
  5) 관측 자세 재현성 (HOME을 오갈 때마다 Enter)
     python3 calib_all.py repeat --cam 0 --n 10
  * 카메라 대신 저장된 사진으로: --image "snaps/*.jpg"  (여러 장이면 마커 코너를 평균)
  * 사진만 찍어 두기:  python3 calib_all.py snap --cam 0 --n 15 --dir snaps

다른 코드에서 쓰기 (L2 파이프라인)
  from calib_all import Mapper
  m = Mapper()                       # camera_calib.yaml + extrinsics.yaml (+ aux_markers.json)
  m.refresh(frame)                   # 선택: 보이는 마커로 카메라 자세 갱신 (aruco 필요)
  x, y = m.to_mm(u, v, z=0)          # 원본 이미지 픽셀(u,v) → 높이 z 평면 위의 (x, y) mm

Python 3.6+ / OpenCV 4.x. OpenCV에 aruco 모듈이 없으면(JetPack 기본 OpenCV) 내장 마커 검출기를 자동으로 씁니다.
"""
from __future__ import print_function
import argparse, csv, glob, json, os, sys, time
import numpy as np
import cv2

CALIB_YAML = "camera_calib.yaml"
EXT_YAML = "extrinsics.yaml"
AUX_JSON = "aux_markers.json"
LAYOUT_JSON = "aruco_mat_layout.json"
VERIFY_CSV = "verify_points.csv"
IMG_DIR = "calib_images"
PATTERN = (9, 6)
EDGE_IDS = [30, 31, 32, 33]
VERIFY_IDS = list(range(40, 48))


# =============================================================== 공통 유틸
def open_cam(args):
    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    try:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    except Exception:
        pass
    if not cap.isOpened():
        sys.exit("카메라를 열 수 없습니다 (--cam 번호 확인)")
    for _ in range(10):          # 노출 안정화
        cap.read()
    return cap


def grab_frames(args, n):
    """--image가 있으면 그 파일들, 없으면 카메라에서 n장."""
    if getattr(args, "image", None):
        files = sorted(glob.glob(args.image))
        if not files:
            sys.exit("이미지를 찾을 수 없습니다: " + args.image)
        return [cv2.imread(f) for f in files]
    cap = open_cam(args)
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if ok:
            frames.append(f)
        time.sleep(0.03)
    cap.release()
    return frames


def load_calib(path=CALIB_YAML):
    if not os.path.exists(path):
        sys.exit(path + " 이 없습니다. 먼저 intrinsics 단계를 실행하세요.")
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    K = fs.getNode("K").mat()
    dist = fs.getNode("dist").mat()
    size = (int(fs.getNode("width").real()), int(fs.getNode("height").real()))
    fs.release()
    return K, dist, size


def undistort_px(pts, K, dist):
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(p, K, dist, P=K).reshape(-1, 2)


def check_size(frame, size):
    if (frame.shape[1], frame.shape[0]) != tuple(size):
        sys.exit("이미지 해상도 %dx%d 가 렌즈 보정 해상도 %dx%d 와 다릅니다."
                 % (frame.shape[1], frame.shape[0], size[0], size[1]))


# ---------------------------------------------------------- ArUco (버전 호환 + 내장 검출기)
# DICT_4X4_50 마커 50개의 안쪽 4x4 비트 (행 우선, 흰색=1). OpenCV aruco 모듈에서 추출한 값.
_DICT44 = [46386, 3994, 13101, 39238, 21662, 31181, 40494, 50418, 65242, 53078, 63889, 4519, 3767, 10767, 9393,
           9790, 18021, 26112, 27742, 30383, 34443, 45099, 52437, 56706, 65095, 38001, 44260, 42324, 8483, 13423,
           17429, 22450, 40655, 61643, 2222, 2345, 6261, 1279, 3574, 7258, 5912, 10792, 12940, 14514, 9448, 12011,
           11583, 19300, 20526, 20499]
_DICT44_BITS = np.array([[int(b) for b in format(c, "016b")] for c in _DICT44], np.uint8).reshape(-1, 4, 4)


def _order_quad(q):
    """네 점을 화면 기준 시계 방향, 왼쪽 위 근처부터 정렬."""
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]                      # 화면 좌표(y 아래)에서 각도 증가 = 시계 방향
    k = int(np.argmin(q[:, 0] + q[:, 1]))
    return np.roll(q, -k, axis=0)


def _refine_quad(gf, q, n_pts=20, half=4.0, step=0.25):
    """사각형 네 변의 경계를 서브픽셀로 찾고, 각 모서리마다 그 모서리에 가까운 절반 구간의 직선 두 개를
    맞춘 교점을 모서리로 사용 (렌즈 왜곡으로 변이 살짝 휘어도 모서리 근처 기울기를 따라감)."""
    offs = np.arange(-half, half + step / 2, step, dtype=np.float32)
    ts = np.linspace(0.08, 0.92, n_pts, dtype=np.float32)
    edges = []
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        L = np.linalg.norm(b - a)
        if L < 8:
            return None
        u = (b - a) / L
        nrm = np.array([-u[1], u[0]], np.float32)
        base = a[None] + (b - a)[None] * ts[:, None]
        pts = base[:, None, :] + offs[None, :, None] * nrm[None, None]
        prof = cv2.remap(gf, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        der = np.abs(np.diff(prof, axis=1))
        idx = der.argmax(1)
        ok = (idx > 0) & (idx < der.shape[1] - 1)
        rows = np.where(ok)[0]
        y0, y1, y2 = der[rows, idx[rows] - 1], der[rows, idx[rows]], der[rows, idx[rows] + 1]
        den = y0 - 2 * y1 + y2
        sub = np.where(np.abs(den) > 1e-6, 0.5 * (y0 - y2) / den, 0.0)
        o = offs[idx[rows]] + step * (0.5 + sub)
        edges.append((ts[rows], base[rows] + o[:, None] * nrm[None]))

    def fit(pts):
        if len(pts) < 4:
            return None
        vx, vy, x0, y0_ = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        return np.array([x0, y0_]), np.array([vx, vy])

    out = []
    for k in range(4):                    # 모서리 k = 변(k-1)의 끝쪽 절반과 변 k의 앞쪽 절반
        t1, e1 = edges[(k - 1) % 4]
        t2, e2 = edges[k]
        l1, l2 = fit(e1[t1 >= 0.5]), fit(e2[t2 <= 0.5])
        if l1 is None or l2 is None:
            return None
        (p1, d1), (p2, d2) = l1, l2
        A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        s_ = np.linalg.solve(A, p2 - p1)
        out.append(p1 + d1 * s_[0])
    out = np.array(out, np.float32)
    return out if np.abs(out - q).max() < 4.0 else None


def _builtin_detect(gray):
    """OpenCV 기본 기능만으로 DICT_4X4_50 마커 검출. 반환 형식은 cv2.aruco.detectMarkers와 같음."""
    found = {}
    h, w = gray.shape
    gf = gray.astype(np.float32)
    for block in (13, 23, 43):
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 7)
        contours = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
        for cnt in contours:
            per = cv2.arcLength(cnt, True)
            if per < 48 or per > 4 * max(h, w):
                continue
            ap = cv2.approxPolyDP(cnt, 0.05 * per, True)
            if len(ap) != 4 or not cv2.isContourConvex(ap):
                continue
            q = _order_quad(ap.reshape(4, 2).astype(np.float32))
            sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
            if sides.min() < 10 or sides.min() < 0.25 * sides.max():
                continue
            if (q < 2).any() or (q[:, 0] > w - 3).any() or (q[:, 1] > h - 3).any():
                continue
            # 6x6 칸으로 펴서 읽기 (칸당 10px)
            M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [60, 0], [60, 60], [0, 60]]))
            warp = cv2.warpPerspective(gray, M, (60, 60), flags=cv2.INTER_LINEAR)
            _, bw = cv2.threshold(warp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            cells = bw.reshape(6, 10, 6, 10)[:, 2:8, :, 2:8].mean(axis=(1, 3)) > 127
            border = np.r_[cells[0], cells[5], cells[1:5, 0], cells[1:5, 5]]
            if border.sum() > 1:                      # 테두리는 검은색이어야 함
                continue
            inner = cells[1:5, 1:5].astype(np.uint8)
            best = None
            for r in range(4):
                d = (_DICT44_BITS != np.rot90(inner, r)[None]).reshape(50, -1).sum(1)
                i = int(np.argmin(d))
                if best is None or d[i] < best[0]:
                    best = (int(d[i]), i, r)
            if best[0] > 1:                           # 최소 해밍 거리 4 → 1비트까지 정정
                continue
            dist_, mid, r = best
            corners = _refine_quad(gf, np.roll(q, -r, axis=0))
            if corners is None:
                continue
            area = cv2.contourArea(corners)
            if mid not in found or (dist_, -area) < (found[mid][0], -found[mid][1]):
                found[mid] = (dist_, area, corners)
    if not found:
        return [], None
    ids = sorted(found)
    return [found[i][2].reshape(1, 4, 2).astype(np.float32) for i in ids], np.array(ids, np.int32).reshape(-1, 1)


_warned_builtin = [False]


def make_detector():
    if not hasattr(cv2, "aruco"):
        if not _warned_builtin[0]:
            print("(이 OpenCV에는 aruco 모듈이 없어 내장 마커 검출기를 사용합니다)")
            _warned_builtin[0] = True
        return _builtin_detect
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "ArucoDetector"):                       # OpenCV >= 4.7
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(d, p)
        return lambda g: det.detectMarkers(g)[:2]
    p = cv2.aruco.DetectorParameters_create()                     # 구버전
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)[:2]


def draw_markers(img, corners, ids):
    for c, i in zip(corners, ids.ravel()):
        q = c.reshape(4, 2)
        cv2.polylines(img, [q.astype(np.int32)], True, (0, 255, 0), 2)
        cv2.circle(img, tuple(int(v) for v in q[0]), 4, (0, 0, 255), -1)
        cv2.putText(img, str(int(i)), tuple(int(v) for v in q.mean(0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)


def detect_avg(frames, min_ratio=0.5):
    """여러 프레임에서 마커를 검출해 id별 코너(4x2, 원본 픽셀)를 평균."""
    det = make_detector()
    acc = {}
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
        corners, ids = det(g)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            acc.setdefault(int(i), []).append(c.reshape(4, 2))
    out, spread = {}, {}
    for i, cs in acc.items():
        if len(cs) >= max(1, min_ratio * len(frames)):
            arr = np.array(cs)
            out[i] = arr.mean(0)
            spread[i] = float(arr.std(0).max()) if len(cs) > 1 else 0.0
    return out, spread


def load_layout(path=LAYOUT_JSON):
    if not os.path.exists(path):
        sys.exit(path + " 이 없습니다 (보정 매트와 함께 받은 파일).")
    js = json.load(open(path, encoding="utf-8"))
    return {m["id"]: np.array(m["corners"], np.float64) for m in js["markers"]}


def load_aux(path=AUX_JSON):
    if not os.path.exists(path):
        return {}
    js = json.load(open(path, encoding="utf-8"))
    return {int(k): np.array(v, np.float64) for k, v in js["markers"].items()}


# ---------------------------------------------------------- 자세·광선 계산
def solve_pose(world_xy, img_px, K, dist):
    """world_xy: Nx2 mm (Z=0), img_px: Nx2 원본 픽셀 → rvec, tvec (월드→카메라)."""
    obj = np.c_[world_xy, np.zeros(len(world_xy))].astype(np.float64)
    img = np.asarray(img_px, np.float64).reshape(-1, 1, 2)
    flag = cv2.SOLVEPNP_IPPE if hasattr(cv2, "SOLVEPNP_IPPE") else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=flag)
    if not ok:
        raise RuntimeError("solvePnP 실패")
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
    return rvec, tvec


def px_to_world(px, K, dist, rvec, tvec, z=0.0):
    """원본 픽셀 → 광선 → 평면 Z=z 교점 (x, y) mm. px: Nx2."""
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec).ravel()                       # 카메라 위치 (월드)
    n = cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    d = (R.T @ np.c_[n, np.ones(len(n))].T).T       # 광선 방향 (월드)
    s = (z - C[2]) / d[:, 2]
    return C[:2] + d[:, :2] * s[:, None]


def camera_center(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    return (-R.T @ tvec).ravel()


def save_ext(rvec, tvec, H, size, ids, stats):
    fs = cv2.FileStorage(EXT_YAML, cv2.FILE_STORAGE_WRITE)
    fs.write("width", size[0]); fs.write("height", size[1])
    fs.write("rvec", rvec); fs.write("tvec", tvec); fs.write("H_undist_px_to_mm", H)
    fs.write("marker_ids", np.array(sorted(ids), np.int32))
    for k, v in stats.items():
        fs.write(k, float(v))
    fs.write("created", time.strftime("%Y-%m-%d %H:%M:%S"))
    fs.release()


def saved_mat_scale(path=EXT_YAML):
    if not os.path.exists(path):
        return 1.0, 1.0
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    nx, ny = fs.getNode("mat_scale_x"), fs.getNode("mat_scale_y")
    out = (nx.real() if not nx.empty() else 1.0, ny.real() if not ny.empty() else 1.0)
    fs.release()
    return out


def load_ext(path=EXT_YAML):
    if not os.path.exists(path):
        sys.exit(path + " 이 없습니다. 먼저 extrinsics 단계를 실행하세요.")
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    rvec = fs.getNode("rvec").mat(); tvec = fs.getNode("tvec").mat()
    H = fs.getNode("H_undist_px_to_mm").mat()
    fs.release()
    return rvec, tvec, H


# =============================================================== 1) 렌즈 왜곡
def find_chess(gray):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(gray, PATTERN, flags)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    return cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), crit)


WIN = "DOFBOT calib"
CELL_NAMES = ["왼쪽 위", "위", "오른쪽 위", "왼쪽", "중앙", "오른쪽", "왼쪽 아래", "아래", "오른쪽 아래"]
TILT_MIN = 0.10      # 이 값 이상이면 '기울임'으로 셈 (카메라 기준 원근 지표, 대략 15° 이상)


def has_display():
    return os.name == "nt" or bool(os.environ.get("DISPLAY"))


def open_window():
    try:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, 960, 720)
        return True
    except cv2.error as e:
        print("미리보기 창을 열 수 없습니다 (%s). 화면 없이 계속합니다." % str(e).strip().splitlines()[-1])
        return False


def tilt_index(p):
    """보드 네 변 길이의 비대칭 = 카메라 기준 기울기 지표. 0 = 정면, 0.15 ≈ 20°, 0.3 ≈ 40° (대략)."""
    tl, tr, bl, br = p[0], p[PATTERN[0] - 1], p[-PATTERN[0]], p[-1]
    top, bot = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    lef, rig = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    return max(max(top, bot) / max(min(top, bot), 1e-6), max(lef, rig) / max(min(lef, rig), 1e-6)) - 1.0


def cell_of(p, w, h):
    cx, cy = p[:, 0].mean(), p[:, 1].mean()
    return min(int(cy / (h / 3.0)), 2) * 3 + min(int(cx / (w / 3.0)), 2)


def put(img, text, org, color=(255, 255, 255), scale=0.5, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_grid(vis):
    h, w = vis.shape[:2]
    for k in (1, 2):
        cv2.line(vis, (int(w * k / 3), 0), (int(w * k / 3), h), (160, 160, 160), 1)
        cv2.line(vis, (0, int(h * k / 3)), (w, int(h * k / 3)), (160, 160, 160), 1)


def draw_capture_view(frame, cover, cells, corners, found, status, color, n, total, ti, flash):
    vis = frame.copy()
    h, w = vis.shape[:2]
    if cover is not None and cover.any():                       # 지금까지 찍힌 영역 = 초록
        tint = vis.copy(); tint[cover > 0] = (0, 200, 0)
        vis = cv2.addWeighted(tint, 0.25, vis, 0.75, 0)
    draw_grid(vis)
    for k in range(9):                                          # 칸별 평평(F)/기울임(T) 장수
        r, c = divmod(k, 3)
        f_, t_ = cells[k]
        ok = f_ >= 1 and t_ >= 1
        put(vis, "F%d T%d" % (f_, t_), (int(c * w / 3) + 6, int(r * h / 3) + 18),
            (0, 255, 0) if ok else (0, 200, 255) if (f_ or t_) else (255, 255, 255), 0.5)
    if corners is not None:
        cv2.drawChessboardCorners(vis, PATTERN, corners, found)
    cv2.rectangle(vis, (0, h - 46), (w, h), (0, 0, 0), -1)
    put(vis, "saved %d/%d   cover %d%%   %s" % (n, total, int(100 * (cover > 0).mean()) if cover is not None else 0,
                                                ti if isinstance(ti, str) else "-"),
        (8, h - 28), (255, 255, 255), 0.5)
    put(vis, status, (8, h - 8), color, 0.55)
    put(vis, "[SPACE] save  [Q] quit", (w - 190, h - 8), (200, 200, 200), 0.45)
    if time.time() - flash < 0.4:                               # 저장 순간 테두리 깜빡임
        cv2.rectangle(vis, (2, 2), (w - 3, h - 3), (0, 255, 0), 6)
    return vis


FLAT_MAX_DEG, STEEP_DEG = 20.0, 55.0      # 카메라 기준 보드 기울기: <20 평평, 20~55 기울임, >55 너무 가파름


def board_angle(p, K, dist):
    """보정값(K, dist)이 있으면 보드 면과 카메라 사이 각도(°). 칸 크기와 무관."""
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float64)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * 20.0
    try:
        ok, rv, tv = cv2.solvePnP(objp, p.reshape(-1, 1, 2).astype(np.float64), K, dist)
    except cv2.error:
        return None
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rv)
    return float(np.degrees(np.arccos(min(1.0, abs(R[2, 2])))))


def classify(p, K, dist):
    """(종류, 화면 문구) 종류: 0 평평, 1 기울임, 2 너무 가파름."""
    if K is not None:
        ang = board_angle(p, K, dist)
        if ang is not None:
            kind = 0 if ang < FLAT_MAX_DEG else (1 if ang <= STEEP_DEG else 2)
            return kind, ang, "angle %d deg (%s)" % (round(ang), ["flat", "TILT", "TOO STEEP"][kind])
    ti = tilt_index(p)
    return (1 if ti >= TILT_MIN else 0), None, "tilt idx %.2f (%s)" % (ti, "TILT" if ti >= TILT_MIN else "flat")


def cmd_intrinsics_capture(args):
    if not os.path.isdir(IMG_DIR):
        os.makedirs(IMG_DIR)
    cap = open_cam(args)
    show = False
    if not args.no_preview:
        if has_display():
            show = open_window()
        else:
            print("DISPLAY가 없어 미리보기 없이 진행합니다. SSH 접속이라면 먼저 export DISPLAY=:1 (Jetson 모니터 화면 번호)")
    auto = args.auto or not show          # 미리보기가 있으면 기본은 수동(SPACE) 촬영
    Kc = dc = None
    if os.path.exists(CALIB_YAML):        # 이전 보정값이 있으면 실제 기울기 각도를 표시
        Kc, dc, sz = load_calib()
        if tuple(sz) != (args.width, args.height):
            Kc = dc = None
        else:
            print("기존 camera_calib.yaml로 보드 각도를 표시합니다 (평평 <%d°, 기울임 %d~%d°, 그 이상은 저장 안 함)."
                  % (FLAT_MAX_DEG, FLAT_MAX_DEG, STEEP_DEG))
    existing = sorted(glob.glob(IMG_DIR + "/*.png"))
    st = {"n": len(existing), "last": 0.0, "flash": 0.0, "msg": "", "msg_until": 0.0}
    sigs, cover = [], None
    cells = [[0, 0] for _ in range(9)]
    if existing:
        print("calib_images에 기존 사진 %d장이 있습니다. 이어서 저장합니다 (새로 하려면 폴더를 비우세요)." % st["n"])
    print("목표 %d장. 9칸 모두 평평(F)·기울임(T) 사진을 1장 이상, 특히 네 모서리를 채워 주세요." % args.count)
    if show:
        print("미리보기 창: %s, Q = 종료. 보드는 손으로 들지 말고 받침에 세워 둔 채 찍으세요." % ("자동 저장 + SPACE = 바로 저장" if auto else "SPACE를 누를 때만 저장"))

    def save(frame, p, kind, label, sig, w, h):
        st["n"] += 1
        sigs.append(sig); st["last"] = st["flash"] = time.time()
        cv2.imwrite("%s/calib_%02d.png" % (IMG_DIR, st["n"]), frame)
        cv2.fillConvexPoly(cover, cv2.convexHull(p.astype(np.int32)), 255)
        k = cell_of(p, w, h)
        if kind < 2:
            cells[k][kind] += 1
        print("  [%2d/%d] 저장  %s · %s (%s)  화면 커버 %.0f%%"
              % (st["n"], args.count, CELL_NAMES[k], ["평평", "기울임", "가파름"][kind], label, 100 * (cover > 0).mean()))
        st["msg"], st["msg_until"] = "SAVED %d" % st["n"], time.time() + 0.8

    try:
        while st["n"] < args.count:
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if cover is None:
                cover = np.zeros((h, w), np.uint8)
                for f in existing:                              # 기존 사진도 커버 영역·칸 집계에 반영
                    g0 = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
                    c0 = find_chess(g0) if g0 is not None and g0.shape == (h, w) else None
                    if c0 is not None:
                        p0 = c0.reshape(-1, 2); t0 = tilt_index(p0); k0 = classify(p0, Kc, dc)[0]
                        cv2.fillConvexPoly(cover, cv2.convexHull(p0.astype(np.int32)), 255)
                        if k0 < 2:
                            cells[cell_of(p0, w, h)][k0] += 1
                        s0 = np.sqrt(cv2.contourArea(cv2.convexHull(p0.astype(np.float32))) / (w * h))
                        sigs.append(np.array([p0[:, 0].mean() / w, p0[:, 1].mean() / h, s0, t0]))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            c = find_chess(gray)
            p = sig = None
            ti, kind, label = None, 0, "-"
            sharp, similar, moving = 0.0, False, 0.0
            status, color = "board not found (whole board must be visible)", (0, 0, 255)
            if c is not None:
                p = c.reshape(-1, 2)
                kind, _, label = classify(p, Kc, dc)
                ti = label
                moving = float(np.abs(p - st["prev"]).max()) if st.get("prev") is not None and st["prev"].shape == p.shape else 99.0
                sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
                size = np.sqrt(cv2.contourArea(cv2.convexHull(p.astype(np.float32))) / (w * h))
                sig = np.array([p[:, 0].mean() / w, p[:, 1].mean() / h, size, tilt_index(p)])
                similar = bool(sigs) and min(np.linalg.norm(sig - t) for t in sigs) < args.min_diff
                if sharp < args.min_sharp:
                    status, color = "blurry - hold still (sharp %.0f)" % sharp, (0, 200, 255)
                elif moving > args.max_motion:
                    status, color = "moving - hold still (%.1f px)" % min(moving, 99), (0, 200, 255)
                elif kind == 2:
                    status, color = "too steep - tilt less (max %d deg)" % STEEP_DEG, (0, 0, 255)
                elif auto and not similar and time.time() - st["last"] >= 0.7:
                    save(frame, p, kind, label, sig, w, h)
                elif similar:
                    status, color = "similar to an earlier shot" + ("" if auto else " - SPACE saves anyway"), (0, 200, 255)
                else:
                    status, color = "board OK" + ("" if auto else " - press SPACE to save"), (0, 255, 0)
            st["prev"] = p
            if time.time() < st["msg_until"]:
                status = st["msg"]
                color = (0, 255, 0) if status.startswith("SAVED") else (0, 0, 255)
            if not show:
                continue
            cv2.imshow(WIN, draw_capture_view(frame, cover, cells, c, c is not None, status, color,
                                              st["n"], args.count, ti, st["flash"]))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):                                  # 지금 화면에 보이는 프레임을 저장
                if c is None:
                    st["msg"], st["msg_until"] = "NOT SAVED - board not found", time.time() + 1.0
                elif sharp < args.min_sharp:
                    st["msg"], st["msg_until"] = "NOT SAVED - blurry, hold still", time.time() + 1.0
                elif moving > args.max_motion:
                    st["msg"], st["msg_until"] = "NOT SAVED - board moving, hold still", time.time() + 1.0
                elif kind == 2:
                    st["msg"], st["msg_until"] = "NOT SAVED - too steep, tilt less", time.time() + 1.0
                elif time.time() - st["last"] < 0.3:
                    pass
                else:
                    save(frame, p, kind, label, sig, w, h)
    except KeyboardInterrupt:
        print("\n중단")
    cap.release()
    if show:
        cv2.destroyAllWindows()
    if cover is not None:
        cv2.imwrite("calib_coverage.png", cover)
        print("\n화면 커버율 %.0f%% (calib_coverage.png). 70%% 이상이면 좋습니다." % (100 * (cover > 0).mean()))
        print("칸별 장수 (평평/기울임):")
        for r in range(3):
            print("   " + "   ".join("%s %d/%d" % (CELL_NAMES[r * 3 + c], cells[r * 3 + c][0], cells[r * 3 + c][1]) for c in range(3)))
        miss = [CELL_NAMES[k] for k in (0, 2, 6, 8) if cells[k][0] == 0 or cells[k][1] == 0]
        if miss:
            print("  ⚠ 평평·기울임이 모두 있어야 하는 모서리 중 부족한 곳: " + ", ".join(miss))


def cmd_preview(args):
    """실시간 확인용: 체커보드(--chess)·ArUco 마커 검출, 선명도, 3x3 격자 표시. S = 사진 저장, Q = 종료."""
    if not has_display():
        sys.exit("DISPLAY가 없습니다. Jetson 모니터에서 실행하거나 SSH라면 export DISPLAY=:1 후 실행하세요.")
    if not open_window():
        sys.exit(1)
    cap = open_cam(args)
    det = make_detector()
    if not os.path.isdir(args.dir):
        os.makedirs(args.dir)
    saved = len(glob.glob(args.dir + "/*.jpg"))
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        vis = frame.copy()
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        info = ["sharp %.0f" % cv2.Laplacian(g, cv2.CV_64F).var()]
        if args.chess:
            c = find_chess(g)
            if c is not None:
                cv2.drawChessboardCorners(vis, PATTERN, c, True)
                info.append("board OK tilt %.2f" % tilt_index(c.reshape(-1, 2)))
            else:
                info.append("no board")
        if det is not None:
            corners, ids = det(g)
            if ids is not None:
                draw_markers(vis, corners, ids)
            info.append("markers %d" % (0 if ids is None else len(ids)))
        draw_grid(vis)
        cv2.rectangle(vis, (0, h - 26), (w, h), (0, 0, 0), -1)
        put(vis, "   ".join(info), (8, h - 8), (255, 255, 255), 0.5)
        put(vis, "[S] snap  [Q] quit", (w - 160, h - 8), (200, 200, 200), 0.45)
        cv2.imshow(WIN, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("s"):
            fn = "%s/snap_%02d.jpg" % (args.dir, saved); saved += 1
            cv2.imwrite(fn, frame, [cv2.IMWRITE_JPEG_QUALITY, 98]); print("저장: " + fn)
    cap.release()
    cv2.destroyAllWindows()


def cmd_intrinsics(args):
    files = sorted(glob.glob(IMG_DIR + "/*.png") + glob.glob(IMG_DIR + "/*.jpg"))
    if len(files) < 10:
        sys.exit("사진이 %d장입니다. 최소 10장, 권장 20장 이상." % len(files))
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    sx = args.square_x if args.square_x else args.square
    sy = args.square_y if args.square_y else args.square
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * np.array([sx, sy], np.float32)
    print("칸 크기 가로 %.3f mm, 세로 %.3f mm 사용" % (sx, sy))
    obj, img, used, size = [], [], [], None
    for f in files:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if size is None:
            size = g.shape[::-1]
        elif g.shape[::-1] != size:
            sys.exit(f + ": 해상도가 다릅니다.")
        c = find_chess(g)
        if c is None:
            print("  코너 검출 실패, 제외: " + f); continue
        obj.append(objp); img.append(c); used.append(f)
    flags = 0 if args.k3 else cv2.CALIB_FIX_K3

    def run(o, i):
        rms, K, d, rv, tv = cv2.calibrateCamera(o, i, size, None, None, flags=flags)
        e = [np.sqrt(np.mean(np.sum((cv2.projectPoints(o[k], rv[k], tv[k], K, d)[0] - i[k]) ** 2, 2))) for k in range(len(o))]
        return rms, K, d, np.array(e)

    rms, K, dist, errs = run(obj, img)
    bad = errs > max(2.0 * np.median(errs), 0.5)
    if bad.any() and (~bad).sum() >= 10:
        for f, e in zip(np.array(used)[bad], errs[bad]):
            print("  오차 큼(%.2fpx), 제외: %s" % (e, f))
        obj = [o for o, b in zip(obj, bad) if not b]; img = [i for i, b in zip(img, bad) if not b]
        used = [u for u, b in zip(used, bad) if not b]
        rms, K, dist, errs = run(obj, img)
    fs = cv2.FileStorage(CALIB_YAML, cv2.FILE_STORAGE_WRITE)
    fs.write("width", size[0]); fs.write("height", size[1]); fs.write("K", K); fs.write("dist", dist)
    fs.write("rms_px", rms); fs.write("n_images", len(used)); fs.write("square_mm", args.square); fs.write("square_x_mm", sx); fs.write("square_y_mm", sy)
    fs.release()
    diag = np.full((size[1], size[0], 3), 255, np.uint8)
    for i in img:
        for p in i.reshape(-1, 2):
            cv2.circle(diag, (int(p[0]), int(p[1])), 2, (200, 80, 0), -1)
    cv2.imwrite("calib_corner_spread.png", diag)
    w, h = size
    probe = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], np.float64)
    shift = np.linalg.norm(undistort_px(probe, K, dist) - probe, axis=1).max()
    print("\n완료: %s (사용 %d장, %dx%d)" % (CALIB_YAML, len(used), w, h))
    print("  RMS 재투영 오차 %.3f px → %s" % (rms, "좋음" if rms < 0.5 else "사용 가능" if rms < 1 else "재촬영 권장"))
    print("  fx=%.1f fy=%.1f cx=%.1f cy=%.1f" % (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    print("  dist = %s" % np.round(dist.ravel(), 4).tolist())
    print("  화면 모서리 왜곡 보정량 %.1f px" % shift)
    if abs(K[0, 2] - w / 2) > 0.15 * w or abs(K[1, 2] - h / 2) > 0.15 * h:
        print("  ⚠ 주점이 화면 중앙에서 많이 벗어났습니다. 모서리·기울인 사진을 더 찍으세요.")


# =============================================================== 2) 매트 호모그래피·자세
def cmd_extrinsics(args):
    K, dist, size = load_calib()
    layout = load_layout(args.layout)
    sx, sy = args.mat_scale
    if (sx, sy) != (1.0, 1.0):
        layout = {i: c * [sx, sy] for i, c in layout.items()}
        print("매트 인쇄 배율 보정: X x%.4f, Y x%.4f" % (sx, sy))
    frames = grab_frames(args, args.frames)
    check_size(frames[0], size)
    found, spread = detect_avg(frames)
    mat_ids = sorted(i for i in found if i in layout)
    aux_ids = sorted(i for i in found if i not in layout)
    print("검출: 매트 마커 %d개 %s, 보조 마커 %s (프레임 %d장 평균)" % (len(mat_ids), mat_ids, aux_ids, len(frames)))
    if len(mat_ids) < 2:
        sys.exit("매트 마커가 2개 이상 보여야 합니다. 조명·초점·관측 자세를 확인하세요.")
    jitter = max(spread[i] for i in mat_ids)
    if jitter > 1.0:
        print("  ⚠ 프레임 간 코너 흔들림 %.2f px — 팔이 완전히 멈춘 뒤 다시 실행하세요." % jitter)

    W = np.vstack([layout[i] for i in mat_ids])
    P = np.vstack([found[i] for i in mat_ids])
    Pu = undistort_px(P, K, dist)
    H, inl = cv2.findHomography(Pu, W, cv2.RANSAC, 3.0)     # 왜곡 제거 픽셀 → mm
    outl = [mat_ids[k // 4] for k in np.where(inl.ravel() == 0)[0]]
    if outl:
        print("  ⚠ RANSAC 이상치 코너가 있는 마커: %s (매트가 들떴거나 조립이 어긋났는지 확인)" % sorted(set(outl)))
    rvec, tvec = solve_pose(W, P, K, dist)

    # 재투영 오차 (보정에 쓴 점 — 낙관적인 값)
    proj = cv2.projectPoints(np.c_[W, np.zeros(len(W))], rvec, tvec, K, dist)[0].reshape(-1, 2)
    rep_px = np.linalg.norm(proj - P, axis=1)
    fit_mm = np.linalg.norm(px_to_world(P, K, dist, rvec, tvec) - W, axis=1)
    h_mm = np.linalg.norm(cv2.perspectiveTransform(Pu.reshape(-1, 1, 2), H).reshape(-1, 2) - W, axis=1)

    # 마커 하나씩 빼고 계산 → 뺀 마커 예측 (실제 정확도에 가까운 값)
    loo = []
    if len(mat_ids) >= 3:
        for k, i in enumerate(mat_ids):
            keep = [j for j in mat_ids if j != i]
            rv, tv = solve_pose(np.vstack([layout[j] for j in keep]), np.vstack([found[j] for j in keep]), K, dist)
            e = np.linalg.norm(px_to_world(found[i], K, dist, rv, tv) - layout[i], axis=1)
            loo.append((i, e.mean(), e.max()))
    C = camera_center(rvec, tvec)
    stats = {"reproj_px_mean": rep_px.mean(), "fit_mm_mean": fit_mm.mean(), "fit_mm_max": fit_mm.max(),
             "homography_mm_mean": h_mm.mean(), "cam_x_mm": C[0], "cam_y_mm": C[1], "cam_z_mm": C[2]}
    if loo:
        stats["loo_mm_mean"] = float(np.mean([l[1] for l in loo])); stats["loo_mm_max"] = float(max(l[2] for l in loo))
    stats["mat_scale_x"], stats["mat_scale_y"] = sx, sy
    save_ext(rvec, tvec, H, size, mat_ids, stats)

    # 보조 마커(가장자리 30~33 등) 위치 등록
    edge_ids = [i for i in aux_ids if 30 <= i < 40]          # 가장자리 기준 마커만 등록 (검증 마커 40~ 제외)
    if edge_ids:
        aux = {str(i): px_to_world(found[i], K, dist, rvec, tvec).round(2).tolist() for i in edge_ids}
        json.dump({"frame": "origin=base center, +X right, +Y forward, mm", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "markers": aux}, open(AUX_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 확인 이미지: 매트 50 mm 격자를 다시 투영해 겹쳐 그림
    vis = frames[-1].copy()
    for gx in range(-300, 301, 50):
        pts = np.array([[gx, y, 0] for y in np.linspace(0, 300, 31)], np.float64)
        cv2.polylines(vis, [cv2.projectPoints(pts, rvec, tvec, K, dist)[0].astype(np.int32)], False, (0, 200, 255), 1)
    for gy in range(0, 301, 50):
        pts = np.array([[x, gy, 0] for x in np.linspace(-300, 300, 61)], np.float64)
        cv2.polylines(vis, [cv2.projectPoints(pts, rvec, tvec, K, dist)[0].astype(np.int32)], False, (0, 200, 255), 1)
    for i in mat_ids + aux_ids:
        c = found[i].mean(0)
        cv2.polylines(vis, [found[i].astype(np.int32)], True, (0, 255, 0) if i in layout else (255, 0, 255), 2)
        cv2.putText(vis, str(i), (int(c[0]) - 8, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.imwrite("extrinsics_check.jpg", vis)

    print("\n완료: %s%s, extrinsics_check.jpg" % (EXT_YAML, (", " + AUX_JSON + " (가장자리 마커 %s)" % edge_ids) if edge_ids else ""))
    print("  재투영 오차 평균 %.2f px" % rep_px.mean())
    print("  보정점 오차 평균 %.2f / 최대 %.2f mm  (호모그래피만 썼을 때 평균 %.2f mm)" % (fit_mm.mean(), fit_mm.max(), h_mm.mean()))
    if loo:
        print("  마커 하나씩 빼고 예측한 오차 평균 %.2f / 최대 %.2f mm  ← 실제 정확도에 더 가까운 값" % (stats["loo_mm_mean"], stats["loo_mm_max"]))
        worst = sorted(loo, key=lambda l: -l[2])[:3]
        print("    가장 큰 마커: " + ", ".join("ID %d %.1fmm" % (i, mx) for i, _, mx in worst))
    print("  카메라 위치 (x, y, z) = (%.0f, %.0f, %.0f) mm" % tuple(C))
    print("  extrinsics_check.jpg: 주황 격자선이 매트 격자와 겹쳐야 합니다. 가장자리에서 벌어지면 렌즈 보정을 다시 하세요.")


# =============================================================== Mapper (운용)
class Mapper(object):
    def __init__(self, calib=CALIB_YAML, ext=EXT_YAML, aux=AUX_JSON, layout=LAYOUT_JSON, use_layout=True):
        self.K, self.dist, self.size = load_calib(calib)
        self.rvec, self.tvec, _ = load_ext(ext)
        self.rvec0, self.tvec0 = self.rvec.copy(), self.tvec.copy()
        self.known = load_aux(aux)
        if use_layout and os.path.exists(layout):
            sx, sy = saved_mat_scale(ext)
            self.known.update({i: c * [sx, sy] for i, c in load_layout(layout).items()})
        self._det = None

    def refresh(self, frame, min_markers=2, max_jump_mm=30.0):
        """보이는 기준 마커(가장자리 30~33, 매트)로 카메라 자세를 다시 계산. 사용한 마커 수 반환(0=갱신 안 함)."""
        if self._det is None:
            self._det = make_detector()
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids = self._det(g)
        if ids is None:
            return 0
        use = [(self.known[int(i)], c.reshape(4, 2)) for c, i in zip(corners, ids.ravel()) if int(i) in self.known]
        if len(use) < min_markers:
            return 0
        rv, tv = solve_pose(np.vstack([u[0] for u in use]), np.vstack([u[1] for u in use]), self.K, self.dist)
        if np.linalg.norm(camera_center(rv, tv) - camera_center(self.rvec0, self.tvec0)) > max_jump_mm:
            return 0                     # 비정상 (오검출 등) → 이전 자세 유지
        self.rvec, self.tvec = rv, tv
        return len(use)

    def to_mm(self, u, v, z=0.0):
        """원본(왜곡 있는) 이미지 픽셀 → 높이 z 평면 위 (x, y) mm."""
        x, y = px_to_world([[u, v]], self.K, self.dist, self.rvec, self.tvec, z)[0]
        return float(x), float(y)

    def to_mm_many(self, pts, z=0.0):
        return px_to_world(pts, self.K, self.dist, self.rvec, self.tvec, z)

    def camera_shift_mm(self):
        """저장된 자세 대비 현재 카메라 위치 변화(mm)."""
        return float(np.linalg.norm(camera_center(self.rvec, self.tvec) - camera_center(self.rvec0, self.tvec0)))


# =============================================================== 3) 검증점 오차
def cmd_verify(args):
    if not os.path.exists(args.truth):
        with open(args.truth, "w") as f:
            f.write("id,x_mm,y_mm\n")
            for i, (x, y) in zip(VERIFY_IDS, [(-150, 100), (-50, 150), (50, 150), (150, 100),
                                               (-100, 250), (0, 200), (100, 250), (0, 120)]):
                f.write("%d,%d,%d\n" % (i, x, y))
        sys.exit("%s 양식을 만들었습니다. 검증 마커(ID 40~47)를 매트 격자 교차점에 놓고, "
                 "실제로 놓은 좌표로 파일을 고친 뒤 다시 실행하세요. 화면에 보이는 마커만 평가합니다." % args.truth)
    truth = {}
    for r in csv.DictReader(open(args.truth)):
        if r.get("x_mm", "").strip():
            truth[int(r["id"])] = np.array([float(r["x_mm"]), float(r["y_mm"])])
    sx, sy = args.mat_scale if args.mat_scale else saved_mat_scale()
    if (sx, sy) != (1.0, 1.0):
        truth = {i: p * [sx, sy] for i, p in truth.items()}
        print("검증 좌표에 매트 인쇄 배율 적용: X x%.4f, Y x%.4f" % (sx, sy))
    m = Mapper(use_layout=False)
    frames = grab_frames(args, args.frames)
    check_size(frames[0], m.size)
    found, _ = detect_avg(frames)
    if args.refresh:
        n = m.refresh(frames[-1])
        print("자세 갱신: 기준 마커 %d개 사용, 카메라 이동 %.1f mm" % (n, m.camera_shift_mm()))
    rows = []
    for i in sorted(truth):
        if i not in found:
            print("  ID %d: 화면에서 찾지 못함 (제외)" % i); continue
        est = m.to_mm_many(found[i], z=args.z).mean(0)      # 네 코너를 mm로 바꾼 뒤 평균 = 중심
        err = est - truth[i]
        rows.append([i, truth[i][0], truth[i][1], est[0], est[1], err[0], err[1], np.linalg.norm(err)])
    if not rows:
        sys.exit("평가할 검증 마커가 없습니다.")
    e = np.array([r[-1] for r in rows])
    with open("verify_result.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["id", "true_x", "true_y", "est_x", "est_y", "err_x", "err_y", "err_mm"])
        for r in rows:
            w.writerow([r[0]] + ["%.2f" % v for v in r[1:]])
    summary = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "n": len(rows), "mean_mm": float(e.mean()),
               "rms_mm": float(np.sqrt((e ** 2).mean())), "max_mm": float(e.max()),
               "bias_x_mm": float(np.mean([r[5] for r in rows])), "bias_y_mm": float(np.mean([r[6] for r in rows])),
               "pass": bool(e.mean() <= args.mean_tol and e.max() <= args.max_tol)}
    json.dump(summary, open("verify_summary.json", "w"), indent=1)
    print("\n  ID   실제(x, y)        추정(x, y)          오차")
    for r in rows:
        print("  %2d  (%6.1f,%6.1f)  (%7.2f,%7.2f)  %5.2f mm" % (r[0], r[1], r[2], r[3], r[4], r[7]))
    print("\n  %d점  평균 %.2f / RMS %.2f / 최대 %.2f mm   평균 치우침 (x %.2f, y %.2f) mm"
          % (len(rows), summary["mean_mm"], summary["rms_mm"], summary["max_mm"], summary["bias_x_mm"], summary["bias_y_mm"]))
    print("  판정 (평균 ≤ %.1f, 최대 ≤ %.1f mm): %s" % (args.mean_tol, args.max_tol, "합격" if summary["pass"] else "불합격"))
    if abs(summary["bias_x_mm"]) > 1.5 or abs(summary["bias_y_mm"]) > 1.5:
        print("  ⚠ 오차가 한 방향으로 치우쳐 있습니다 → 매트/베이스가 밀렸거나 검증 좌표 입력을 확인하세요.")
    print("  저장: verify_result.csv, verify_summary.json")


# =============================================================== 4) 관측 자세 재현성
def cmd_repeat(args):
    m = Mapper()
    files = sorted(glob.glob(args.image)) if args.image else None
    cap = None if files else open_cam(args)
    total = len(files) if files else args.n
    ref = None
    shifts, refs = [], []
    for k in range(total):
        if cap is not None:
            try:
                (input if sys.version_info[0] >= 3 else raw_input)(
                    "[%d/%d] 팔을 다른 자세로 움직였다가 HOME으로 돌아온 뒤 Enter... " % (k + 1, total))
            except (EOFError, KeyboardInterrupt):
                break
            for _ in range(5):
                cap.read()
            frames = []
            while len(frames) < 5:
                ok, f = cap.read()
                if ok:
                    frames.append(f)
        else:
            frames = [cv2.imread(files[k])]
        found, _ = detect_avg(frames)
        ids = [i for i in found if i in m.known]
        if not ids:
            print("  기준 마커가 보이지 않습니다"); continue
        ref = ref if ref is not None else ids[0]
        if ref in found:
            m.rvec, m.tvec = m.rvec0, m.tvec0
            refs.append(m.to_mm_many(found[ref]).mean(0))      # 저장된 자세로 본 기준 마커 위치
        m.refresh(frames[-1], max_jump_mm=1e9)
        shifts.append(m.camera_shift_mm())
        print("  기준 마커 ID %d 위치 (%.1f, %.1f) mm, 카메라 이동 %.1f mm" % (ref, refs[-1][0], refs[-1][1], shifts[-1]))
    if cap is not None:
        cap.release()
    if len(refs) >= 2:
        r = np.array(refs)
        spread = np.linalg.norm(r - r.mean(0), axis=1)
        print("\n  기준 마커 위치 흔들림: 평균 %.2f / 최대 %.2f mm (갱신 없이 저장된 자세만 쓸 때 생기는 오차)"
              % (spread.mean(), spread.max()))
        print("  → 최대값이 1~2 mm를 넘으면 운용 중 Mapper.refresh()로 매 촬영마다 자세를 갱신하세요.")


def cmd_register_aux(args):
    """매트를 치운 뒤 작업대에 붙인 가장자리 마커(30~39)를 저장된 카메라 자세로 측정해 등록."""
    K, dist, size = load_calib()
    rvec, tvec, _ = load_ext()
    frames = grab_frames(args, args.frames)
    check_size(frames[0], size)
    found, spread = detect_avg(frames)
    edge_ids = sorted(i for i in found if 30 <= i < 40)
    if len(edge_ids) < 2:
        sys.exit("가장자리 마커(ID 30~39)가 2개 이상 보여야 합니다. 지금 보이는 ID: %s" % sorted(found))
    aux = {str(i): px_to_world(found[i], K, dist, rvec, tvec).round(2).tolist() for i in edge_ids}
    json.dump({"frame": "origin=base center, +X right, +Y forward, mm", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "markers": aux}, open(AUX_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("등록: %s → %s" % (edge_ids, AUX_JSON))
    for i in edge_ids:
        c = np.array(aux[str(i)]).mean(0)
        print("  ID %d 중심 (%.1f, %.1f) mm" % (i, c[0], c[1]))
    if len(edge_ids) < 4:
        print("  ⚠ 4개(네 귀퉁이)를 권장합니다. 한쪽에만 있으면 자세 갱신 정확도가 떨어집니다.")


def cmd_snap(args):
    if not os.path.isdir(args.dir):
        os.makedirs(args.dir)
    for k, f in enumerate(grab_frames(args, args.n)):
        cv2.imwrite("%s/snap_%02d.jpg" % (args.dir, k), f, [cv2.IMWRITE_JPEG_QUALITY, 98])
    print("저장: %s/ (%d장)" % (args.dir, args.n))


# =============================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    def cam_args(p, image=True):
        p.add_argument("--cam", type=int, default=0)
        p.add_argument("--width", type=int, default=640)
        p.add_argument("--height", type=int, default=480)
        if image:
            p.add_argument("--image", help="카메라 대신 사진 파일(글롭 패턴 가능, 따옴표로 감싸기)")

    p = sub.add_parser("intrinsics-capture"); cam_args(p, image=False)
    p.add_argument("--count", type=int, default=25); p.add_argument("--min_diff", type=float, default=0.08)
    p.add_argument("--min_sharp", type=float, default=80.0)
    p.add_argument("--no-preview", dest="no_preview", action="store_true", help="미리보기 창 없이 실행")
    p.add_argument("--auto", action="store_true", help="미리보기 창이 있어도 자동 저장 (기본은 SPACE를 누를 때만 저장)")
    p.add_argument("--max_motion", type=float, default=0.7, help="이전 프레임 대비 코너 이동 허용치(px). 넘으면 저장 안 함")
    p = sub.add_parser("preview"); cam_args(p, image=False); p.add_argument("--chess", action="store_true", help="체커보드도 검출해 표시")
    p.add_argument("--dir", default="snaps")
    p = sub.add_parser("intrinsics"); p.add_argument("--square", type=float, default=25.0, help="칸 크기 mm (가로·세로 같을 때)")
    p.add_argument("--square_x", type=float, default=None, help="칸 가로 실측 mm (있으면 --square보다 우선)")
    p.add_argument("--square_y", type=float, default=None, help="칸 세로 실측 mm (있으면 --square보다 우선)")
    p.add_argument("--k3", action="store_true")
    p = sub.add_parser("extrinsics"); cam_args(p); p.add_argument("--frames", type=int, default=15)
    p.add_argument("--layout", default=LAYOUT_JSON)
    p.add_argument("--mat_scale", type=float, nargs=2, default=[1.0, 1.0], metavar=("SX", "SY"),
                   help="매트 인쇄 배율 (실측/설계). 예: 가로 200mm가 202mm면 --mat_scale 1.01 1.0")
    p = sub.add_parser("verify"); cam_args(p); p.add_argument("--frames", type=int, default=15)
    p.add_argument("--truth", default=VERIFY_CSV); p.add_argument("--z", type=float, default=0.0,
                                                                  help="검증 마커 윗면 높이 mm (종이면 0)")
    p.add_argument("--refresh", action="store_true", help="보이는 기준 마커로 자세를 갱신한 뒤 평가")
    p.add_argument("--mat_scale", type=float, nargs=2, default=None, metavar=("SX", "SY"),
                   help="검증 좌표(매트 격자)에 곱할 배율. 생략하면 extrinsics.yaml에 저장된 값 사용")
    p.add_argument("--mean_tol", type=float, default=3.0); p.add_argument("--max_tol", type=float, default=5.0)
    p = sub.add_parser("repeat"); cam_args(p); p.add_argument("--n", type=int, default=10)
    p = sub.add_parser("register-aux"); cam_args(p); p.add_argument("--frames", type=int, default=15)
    p = sub.add_parser("snap"); cam_args(p, image=False); p.add_argument("--n", type=int, default=15)
    p.add_argument("--dir", default="snaps")
    args = ap.parse_args()
    if not args.cmd:
        ap.print_help(); sys.exit(1)
    {"intrinsics-capture": cmd_intrinsics_capture, "intrinsics": cmd_intrinsics, "extrinsics": cmd_extrinsics,
     "verify": cmd_verify, "repeat": cmd_repeat, "register-aux": cmd_register_aux, "preview": cmd_preview, "snap": cmd_snap}[args.cmd](args)


if __name__ == "__main__":
    main()
