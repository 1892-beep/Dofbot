#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""태블릿(IP Webcam) 카메라 내부 파라미터 보정. Python 3.6, 표준 라이브러리 + OpenCV. 팔은 쓰지 않는다.

팔 카메라 보정(calib/calib_all.py intrinsics)과 같은 체커보드(안쪽 코너 9x6)를 쓴다. 태블릿은 거치한 채 두고 체커보드를 움직인다.
초점·해상도는 촬영에 쓸 값 그대로(초점 모드 수동, focus_auto.py 로 맞춘 값)여야 한다. 초점 값이 바뀌면 다시 보정한다.

  1) 촬영:  python3 calib_tablet.py capture 192.168.219.103 [--count 25]
       /shot.jpg 를 계속 받아 체커보드가 보이고, 멈춰 있고, 선명하고, 앞서 저장한 것과 자리가 다르면 저장한다(자동).
       화면 3x3 구역을 고루 채우고 절반쯤은 15° 넘게 기울인다. 거리는 초점이 맞는 범위(작업 영역 거리 둘레)에서.
       저장 폴더: multiview/runs/tablet_calib/<시각>/ (git 제외)
  2) 계산:  python3 calib_tablet.py solve [폴더] --square_x 19.4 --square_y 19.1
       결과: multiview/calib/tablet_calib.yaml (calib/camera_calib.yaml 과 같은 형식 + 초점 값)
  3) 확인:  python3 focus_auto.py 192.168.219.103 --calib ../calib/tablet_calib.yaml   (매트 마커 재투영 오차)
"""
from __future__ import print_function
import argparse
import glob
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "runs", "tablet_calib")
OUT_YAML = os.path.join(ROOT, "calib", "tablet_calib.yaml")
PATTERN = (9, 6)
CELLS = ["왼쪽 위", "위", "오른쪽 위", "왼쪽", "가운데", "오른쪽", "왼쪽 아래", "아래", "오른쪽 아래"]
TILT_MIN = 0.10


def find_chess(gray, scale=0.5):
    """작게 줄여 찾고(빠름) 원본에서 코너를 다듬는다. 없으면 None."""
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else gray
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    ok, c = cv2.findChessboardCorners(small, PATTERN, flags)
    if not ok:
        return None
    c = (c / scale).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    return cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), crit)


def tilt_index(c):
    """원근 지표: 마주 보는 변 길이의 비가 1 에서 벗어난 정도 (calib_all.tilt_index 와 같은 뜻)"""
    p = c.reshape(PATTERN[1], PATTERN[0], 2)
    top, bot = np.linalg.norm(p[0, -1] - p[0, 0]), np.linalg.norm(p[-1, -1] - p[-1, 0])
    left, right = np.linalg.norm(p[-1, 0] - p[0, 0]), np.linalg.norm(p[-1, -1] - p[0, -1])
    return max(abs(top - bot) / max(top, bot), abs(left - right) / max(left, right))


def cell_of(c, w, h):
    u, v = c.reshape(-1, 2).mean(0)
    return min(2, int(3 * v / h)) * 3 + min(2, int(3 * u / w))


def cmd_capture(args):
    base = "http://%s:%d" % (args.ip, args.port)
    get = lambda p: urllib.request.urlopen(base + p, timeout=5).read()
    cur = json.loads(get("/status.json").decode())["curvals"]
    print("태블릿: 해상도 %s, 초점 모드 %s, 초점 값 %s" % (cur.get("video_size"), cur.get("focusmode"), cur.get("focus_distance")))
    if cur.get("focusmode") != "off":
        sys.exit("초점 모드가 수동(off)이 아닙니다. focus_auto.py --set 으로 먼저 맞추세요.")
    out = args.dir or os.path.join(RUNS, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": {k: cur.get(k) for k in ("video_size", "focusmode", "focus_distance", "quality", "antibanding", "orientation")}},
              open(os.path.join(out, "settings.json"), "w"), ensure_ascii=False, indent=1)
    print("저장 폴더: %s\n체커보드(9x6)를 태블릿 앞에서 천천히 옮기며 멈추세요. 목표 %d장, 제한 %d초. Ctrl+C 로 끝냄." % (out, args.count, args.timeout))
    saved, cells, tilted, prev, t0, last_msg = [], [0] * 9, 0, None, time.time(), 0.0
    try:
        while len(saved) < args.count and time.time() - t0 < args.timeout:
            img = cv2.imdecode(np.frombuffer(get("/shot.jpg"), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h, w = g.shape
            c = find_chess(g)
            why = None
            if c is None:
                prev, why = None, "체커보드 안 보임"
            else:
                move = None if prev is None else float(np.linalg.norm(c - prev, axis=2).mean())
                prev = c
                x0, y0 = np.floor(c.reshape(-1, 2).min(0)).astype(int)
                x1, y1 = np.ceil(c.reshape(-1, 2).max(0)).astype(int)
                sharp = float(cv2.Laplacian(g[max(0, y0):y1, max(0, x0):x1], cv2.CV_64F).var())
                diff = min([float(np.linalg.norm(c - s, axis=2).mean()) for s in saved] or [1e9]) / w
                if move is None or move > args.max_motion:
                    why = "움직이는 중" if move is not None else "보임 - 멈추세요"
                elif sharp < args.min_sharp:
                    why = "흐림 (선명도 %.0f)" % sharp
                elif diff < args.min_diff:
                    why = "앞서 저장한 자리와 비슷함 - 옮기세요"
                else:
                    saved.append(c)
                    k, ti = cell_of(c, w, h), tilt_index(c)
                    cells[k] += 1
                    tilted += ti >= TILT_MIN
                    cv2.imwrite(os.path.join(out, "calib_%02d.png" % len(saved)), img)
                    need = [CELLS[i] for i in range(9) if cells[i] == 0]
                    print("[%2d/%d] 저장: %s, %s (선명도 %.0f) | 기울인 것 %d장 | 빈 구역: %s"
                          % (len(saved), args.count, CELLS[k], "기울임" if ti >= TILT_MIN else "정면", sharp, tilted, ", ".join(need) or "없음"), flush=True)
                    last_msg = time.time()
                    continue
            if time.time() - last_msg > 3.0:
                print("   … %s" % why, flush=True)
                last_msg = time.time()
    except KeyboardInterrupt:
        pass
    print("\n촬영 끝: %d장 (%s). 구역별 %s, 기울인 것 %d장" % (len(saved), out, cells, tilted))
    if len(saved) >= 10:
        print("계산: python3 calib_tablet.py solve %s --square_x <가로 mm> --square_y <세로 mm>" % out)


def cmd_solve(args):
    folder = args.dir or (sorted(glob.glob(os.path.join(RUNS, "*")))[-1] if glob.glob(os.path.join(RUNS, "*")) else None)
    if folder is None:
        sys.exit("촬영 폴더가 없습니다.")
    files = sorted(glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg")))
    if len(files) < 10:
        sys.exit("사진이 %d장입니다. 최소 10장, 권장 20장 이상." % len(files))
    sx, sy = args.square_x or args.square, args.square_y or args.square
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * np.array([sx, sy], np.float32)
    print("폴더 %s (%d장), 칸 가로 %.2f mm · 세로 %.2f mm" % (folder, len(files), sx, sy))
    obj, img, used, size = [], [], [], None
    for f in files:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if size is None:
            size = g.shape[::-1]
        elif g.shape[::-1] != size:
            sys.exit(f + ": 해상도가 다릅니다.")
        c = find_chess(g, 0.5 if size[0] > 1000 else 1.0)
        if c is None:
            print("  코너 검출 실패, 제외: " + os.path.basename(f))
            continue
        obj.append(objp); img.append(c); used.append(f)
    flags = 0 if args.k3 else cv2.CALIB_FIX_K3

    def run(o, i):
        rms, K, d, rv, tv = cv2.calibrateCamera(o, i, size, None, None, flags=flags)
        e = [np.sqrt(np.mean(np.sum((cv2.projectPoints(o[k], rv[k], tv[k], K, d)[0] - i[k]) ** 2, 2))) for k in range(len(o))]
        return rms, K, d, np.array(e)

    rms, K, dist, errs = run(obj, img)
    bad = errs > max(2.0 * np.median(errs), 0.5 * size[0] / 640.0)
    if bad.any() and (~bad).sum() >= 10:
        for f, e in zip(np.array(used)[bad], errs[bad]):
            print("  오차 큼(%.2f px), 제외: %s" % (e, os.path.basename(f)))
        obj = [o for o, b in zip(obj, bad) if not b]; img = [i for i, b in zip(img, bad) if not b]
        used = [u for u, b in zip(used, bad) if not b]
        rms, K, dist, errs = run(obj, img)
    w, h = size
    cells = [0] * 9
    for c in img:
        cells[cell_of(c, w, h)] += 1
    tilted = sum(tilt_index(c) >= TILT_MIN for c in img)
    print("\n사용 %d장 (%dx%d), 구역별 %s, 기울인 것 %d장" % (len(used), w, h, cells, tilted))
    print("  RMS 재투영 오차 %.3f px (640 폭 환산 %.3f px)" % (rms, rms * 640.0 / w))
    print("  fx=%.1f fy=%.1f cx=%.1f cy=%.1f" % (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    print("  dist = %s" % np.round(dist.ravel(), 4).tolist())
    if abs(K[0, 2] - w / 2) > 0.15 * w or abs(K[1, 2] - h / 2) > 0.15 * h:
        print("  [주의] 주점이 화면 중앙에서 많이 벗어났습니다. 모서리·기울인 사진을 더 찍으세요.")
    if min(cells) == 0:
        print("  [주의] 사진이 없는 구역이 있습니다. 그 구역의 왜곡 보정은 믿기 어렵습니다.")
    out = args.out or OUT_YAML
    if args.dry:
        print("--dry: 저장하지 않음")
        return
    st = {}
    sp = os.path.join(folder, "settings.json")
    if os.path.exists(sp):
        st = json.load(open(sp)).get("settings", {})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fs = cv2.FileStorage(out, cv2.FILE_STORAGE_WRITE)
    fs.write("width", w); fs.write("height", h); fs.write("K", K); fs.write("dist", dist)
    fs.write("rms_px", rms); fs.write("n_images", len(used)); fs.write("square_x_mm", sx); fs.write("square_y_mm", sy)
    fs.write("focus_distance", str(st.get("focus_distance", ""))); fs.write("date", time.strftime("%Y-%m-%d"))
    fs.release()
    print("저장: %s (초점 값 %s 에서 유효)" % (out, st.get("focus_distance", "?")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("capture")
    p.add_argument("ip"); p.add_argument("--port", type=int, default=8080)
    p.add_argument("--count", type=int, default=25); p.add_argument("--timeout", type=int, default=480)
    p.add_argument("--dir", default=None)
    p.add_argument("--max_motion", type=float, default=2.0, help="연속 두 장 사이 코너 이동 허용 px (넘으면 움직이는 중)")
    p.add_argument("--min_sharp", type=float, default=80.0)
    p.add_argument("--min_diff", type=float, default=0.05, help="앞서 저장한 것과의 코너 평균 거리 하한 (화면 폭 비율)")
    p = sub.add_parser("solve")
    p.add_argument("dir", nargs="?", default=None)
    p.add_argument("--square", type=float, default=25.0); p.add_argument("--square_x", type=float, default=None); p.add_argument("--square_y", type=float, default=None)
    p.add_argument("--k3", action="store_true"); p.add_argument("--out", default=None); p.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if args.cmd == "capture":
        cmd_capture(args)
    elif args.cmd == "solve":
        cmd_solve(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
