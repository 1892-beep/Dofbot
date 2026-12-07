#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""태블릿 사진 한 장 → 단안 깊이(Depth Anything V2) → 바닥 평면으로 실제 치수 맞춤 → 매트 좌표 점군. 노트북에서 실행한다.

입력: Jetson 의 tablet_cam.py 가 남긴 폴더(frame.jpg + frame.json: 보정 K·dist, 매트 → 카메라 자세 R·t).
방법: 모델이 주는 값 p 는 상대 역깊이(가까울수록 큼)라 실제 깊이 z 와 1/z = a*p + b 관계로 본다.
      바닥(z=0 평면)에 닿는 화소는 자세에서 실제 깊이를 알므로, 그 화소들로 a, b 를 튼튼하게(벗어난 화소를 버리며) 맞춘다.
      맞춘 뒤 모든 화소를 3차원으로 올려 매트 좌표(mm)로 옮긴다.
출력(같은 폴더, <꼬리표> = small/base/…): depth_points_<꼬리표>.ply(색 점군, 매트 mm), depth_views_<꼬리표>.png(위에서·옆에서 본 그림),
      depth_summary_<꼬리표>.json(바닥 오차·시간), depth_pred_<꼬리표>.npy(모델 출력: --pred 로 뒤 단계만 다시 계산)
판정: 바닥 화소의 높이 오차(중앙값·90 %)가 몇 mm 인지가 이 방식이 쓸 만한지의 첫 기준이다.

설치 (Windows PowerShell, Python 3.13):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers pillow opencv-python numpy
실행:
    python X:\\src\\multiview\\laptop\\depth_probe.py                 # runs 의 가장 최근 tablet_* 폴더
    python X:\\src\\multiview\\laptop\\depth_probe.py <폴더> --model depth-anything/Depth-Anything-V2-Base-hf
    (--fake: 모델 없이 바닥 평면에서 만든 가짜 깊이로 계산 경로만 시험)
Python 3.6 에서도 --fake 는 돈다(Jetson 시험용).
"""
from __future__ import print_function
import argparse
import glob
import json
import os
import struct
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "runs")


def load_frame(folder):
    rec = json.load(open(os.path.join(folder, "frame.json"), encoding="utf-8"))
    img = cv2.imread(os.path.join(folder, "frame.jpg"))
    if img is None:
        sys.exit("frame.jpg 를 읽지 못함: %s" % folder)
    if not rec.get("calib") or not rec.get("pose"):
        sys.exit("frame.json 에 보정이나 자세가 없습니다 (tablet_cam.py 가 마커로 자세를 풀어야 함)")
    K, dist = np.array(rec["calib"]["K"], float), np.array(rec["calib"]["dist"], float)
    R, t = np.array(rec["pose"]["R"], float), np.array(rec["pose"]["t"], float)
    return img, K, dist, R, t, rec


def pixel_rays(K, dist, w, h, ww, hh):
    """작업 해상도(ww x hh) 격자의 화소마다 카메라 좌표 방향 (x, y, 1). 왜곡을 푼다."""
    u = (np.arange(ww) + 0.5) * w / float(ww) - 0.5
    v = (np.arange(hh) + 0.5) * h / float(hh) - 0.5
    uu, vv = np.meshgrid(u, v)
    pts = np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float64).reshape(-1, 1, 2)
    n = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
    return np.concatenate([n, np.ones((n.shape[0], 1))], 1)             # (N, 3)


def predict(img, model, log):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    t0 = time.time()
    proc = AutoImageProcessor.from_pretrained(model)
    net = AutoModelForDepthEstimation.from_pretrained(model).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net.to(dev)
    t_load = time.time() - t0
    t0 = time.time()
    inp = proc(images=Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), return_tensors="pt").to(dev)
    with torch.no_grad():
        out = net(**inp).predicted_depth
    p = out.squeeze().float().cpu().numpy()
    log("모델 %s (%s): 적재 %.1f초, 추론 %.2f초, 출력 %dx%d" % (model, dev, t_load, time.time() - t0, p.shape[1], p.shape[0]))
    return p, {"load_s": round(t_load, 2), "infer_s": round(time.time() - t0, 2), "device": dev}


def robust_affine(p, y, rounds=6, k=2.5):
    """y ≈ a*p + b. 벗어난 점을 버리며 반복. (a, b, 쓰인 점 mask)"""
    keep = np.ones(p.shape[0], bool)
    a = b = 0.0
    for _ in range(rounds):
        A = np.stack([p[keep], np.ones(int(keep.sum()))], 1)
        a, b = np.linalg.lstsq(A, y[keep], rcond=-1)[0]
        r = y - (a * p + b)
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) * 1.4826 + 1e-12
        new = np.abs(r - np.median(r[keep])) < k * mad
        if new.sum() < 100 or (new == keep).all():
            break
        keep = new
    return float(a), float(b), keep


def write_ply(path, pts, bgr):
    rec = np.zeros(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["r"], rec["g"], rec["b"] = bgr[:, 2], bgr[:, 1], bgr[:, 0]
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(pts)).encode("ascii"))
        f.write(rec.tobytes())


def edge_mask(z, hh, ww, thr):
    """깊이가 이웃 화소와 thr(비율) 넘게 차이 나는 화소 = 물체와 배경의 경계(중간 깊이로 번지는 점). True 가 버릴 화소. 한 화소 넓힌다."""
    g = z.reshape(hh, ww)
    bad = np.zeros((hh, ww), bool)
    dx = np.abs(g[:, 1:] - g[:, :-1]) / np.minimum(g[:, 1:], g[:, :-1])
    dy = np.abs(g[1:, :] - g[:-1, :]) / np.minimum(g[1:, :], g[:-1, :])
    jx, jy = ~(dx < thr), ~(dy < thr)                                    # NaN 도 경계로
    bad[:, 1:] |= jx; bad[:, :-1] |= jx
    bad[1:, :] |= jy; bad[:-1, :] |= jy
    bad = cv2.dilate(bad.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return bad.reshape(-1)


def draw_views(pts, bgr, vol, scale=2.0):
    """왼쪽: 위에서 본 그림(X 오른쪽, Y 위 = 로봇에서 멀어지는 쪽, 높은 점이 위에 그려짐). 오른쪽: 옆에서 본 그림(Y 가로, 높이 세로)."""
    x0, x1, y0, y1, z0, z1 = vol
    W, H, Z = int((x1 - x0) * scale), int((y1 - y0) * scale), int((z1 - z0) * scale)
    top = np.full((H, W, 3), 40, np.uint8)
    side = np.full((Z, H, 3), 40, np.uint8)
    o = np.argsort(pts[:, 2])
    px = ((pts[o, 0] - x0) * scale).astype(int).clip(0, W - 1)
    py = (H - 1 - (pts[o, 1] - y0) * scale).astype(int).clip(0, H - 1)
    top[py, px] = bgr[o]
    o = np.argsort(-pts[:, 0])
    sx = ((pts[o, 1] - y0) * scale).astype(int).clip(0, H - 1)
    sz = (Z - 1 - (pts[o, 2] - z0) * scale).astype(int).clip(0, Z - 1)
    side[sz, sx] = bgr[o]
    zf = int(Z - 1 + z0 * scale)
    cv2.line(side, (0, zf), (H - 1, zf), (0, 200, 255), 1)                 # 바닥 z = 0
    canvas = np.full((max(H, Z) + 30, W + H + 30, 3), 0, np.uint8)
    canvas[30:30 + H, :W] = top
    canvas[30:30 + Z, W + 30:W + 30 + H] = side
    cv2.putText(canvas, "top (X right, Y up)", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(canvas, "side (Y right, Z up, line = floor)", (W + 35, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", nargs="?", default=None)
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf")
    ap.add_argument("--width", type=int, default=960, help="점군을 만드는 해상도(가로)")
    ap.add_argument("--floor", type=float, nargs=4, default=[-230, 230, 120, 400], metavar=("X0", "X1", "Y0", "Y1"), help="바닥 맞춤에 쓰는 매트 영역 mm")
    ap.add_argument("--volume", type=float, nargs=6, default=[-260, 260, 60, 440, -30, 260], help="점군으로 남기는 범위 X0 X1 Y0 Y1 Z0 Z1 mm")
    ap.add_argument("--edge", type=float, default=0.02, help="이웃 화소와 깊이가 이 비율 넘게 다르면 경계로 보고 버림 (0 이면 끔)")
    ap.add_argument("--pred", default=None, help="저장해 둔 모델 출력(depth_pred_*.npy)을 다시 씀: 모델 없이 뒤 단계만 다시 계산")
    ap.add_argument("--tag", default=None, help="출력 파일 이름에 붙일 꼬리표 (기본: 모델 이름의 Small/Base/Large, fake)")
    ap.add_argument("--fake", action="store_true", help="모델 없이 바닥 평면에서 만든 가짜 깊이로 계산 경로 시험")
    args = ap.parse_args()
    folder = args.folder or (sorted(glob.glob(os.path.join(RUNS, "tablet_*")))[-1] if glob.glob(os.path.join(RUNS, "tablet_*")) else None)
    if folder is None:
        sys.exit("tablet_* 폴더가 없습니다. Jetson 에서 tablet_cam.py 를 먼저 실행하세요.")
    log = lambda s: print(s, flush=True)
    t_all = time.time()
    img, K, dist, R, t, rec = load_frame(folder)
    h, w = img.shape[:2]
    ww = int(args.width)
    hh = int(round(h * ww / float(w)))
    log("입력 %s: %dx%d, 마커 %d개, 재투영 %.2f px → 작업 해상도 %dx%d" % (folder, w, h, len(rec["pose"]["markers"]), rec["pose"]["reproj_px"], ww, hh))

    rays = pixel_rays(K, dist, w, h, ww, hh)                              # 카메라 좌표 방향
    C = -R.T.dot(t)
    dm = rays.dot(R)                                                      # 매트 좌표 방향 (R^T d)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(dm[:, 2] < -1e-6, -C[2] / dm[:, 2], np.nan)          # 바닥에 닿는 깊이 (광축 방향 mm)
    np.seterr(invalid="ignore")                                           # NaN 비교 경고 끔 (바닥에 닿지 않는 화소)
    hit = C[None, :] + dm * s[:, None]
    x0, x1, y0, y1 = args.floor
    cand = np.isfinite(s) & (hit[:, 0] > x0) & (hit[:, 0] < x1) & (hit[:, 1] > y0) & (hit[:, 1] < y1)

    timing = {}
    tag = args.tag or ("fake" if args.fake else (os.path.basename(args.pred)[len("depth_pred_"):-4] if args.pred else args.model.split("-")[-2].lower()))
    if args.fake:
        p = np.where(np.isfinite(s), 3.0 / np.where(np.isfinite(s), s, 1.0) + 0.002, 0.002).reshape(hh, ww)
        log("가짜 깊이 사용 (--fake)")
    elif args.pred:
        pr = np.load(args.pred if os.path.exists(args.pred) else os.path.join(folder, args.pred)).astype(np.float32)
        p = cv2.resize(pr, (ww, hh), interpolation=cv2.INTER_LINEAR)
        log("저장된 모델 출력 사용: %s (%dx%d)" % (args.pred, pr.shape[1], pr.shape[0]))
    else:
        pr, timing = predict(img, args.model, log)
        np.save(os.path.join(folder, "depth_pred_%s.npy" % tag), pr.astype(np.float32))      # 뒤 단계만 다시 돌릴 수 있게 (Jetson 에서도)
        p = cv2.resize(pr.astype(np.float32), (ww, hh), interpolation=cv2.INTER_LINEAR)
    p = p.reshape(-1).astype(np.float64)

    t0 = time.time()
    a, b, keep = robust_affine(p[cand], 1.0 / s[cand])
    inv = a * p + b
    z = np.where(inv > 1e-6, 1.0 / np.where(inv > 1e-6, inv, 1.0), np.nan)
    pm = (rays * z[:, None] - t[None, :]).dot(R)                          # 매트 좌표: R^T (p_cam - t)
    fz = pm[cand, 2]
    inl = fz[keep]
    summary = {"folder": folder, "model": None if args.fake else args.model, "fit": {"a": a, "b": b},
               "floor": {"pixels": int(cand.sum()), "inlier_ratio": round(float(keep.mean()), 3),
                         "inlier_abs_median_mm": round(float(np.median(np.abs(inl))), 2), "inlier_abs_p90_mm": round(float(np.percentile(np.abs(inl), 90)), 2),
                         "all_abs_median_mm": round(float(np.median(np.abs(fz[np.isfinite(fz)]))), 2)}}
    log("바닥 맞춤: 후보 화소 %d개 중 %.0f %% 사용 | 사용한 화소의 높이 오차 중앙값 %.1f mm, 90 %% %.1f mm | 후보 전체 중앙값 %.1f mm (물체·팔 포함)"
        % (cand.sum(), keep.mean() * 100, summary["floor"]["inlier_abs_median_mm"], summary["floor"]["inlier_abs_p90_mm"], summary["floor"]["all_abs_median_mm"]))
    # 거리별 바닥 오차 (가까운 쪽·먼 쪽이 따로 휘는지)
    bands = []
    for lo, hi in ((y0, y0 + (y1 - y0) / 3), (y0 + (y1 - y0) / 3, y0 + 2 * (y1 - y0) / 3), (y0 + 2 * (y1 - y0) / 3, y1)):
        m = keep & (hit[cand, 1] >= lo) & (hit[cand, 1] < hi)
        if m.sum() > 50:
            bands.append({"Y": [round(lo), round(hi)], "bias_mm": round(float(np.median(fz[m])), 2)})
    summary["floor"]["bias_by_Y"] = bands
    log("  매트 Y 구간별 높이 치우침(중앙값): %s" % ", ".join("Y %d~%d: %+.1f mm" % (q["Y"][0], q["Y"][1], q["bias_mm"]) for q in bands))

    vx0, vx1, vy0, vy1, vz0, vz1 = args.volume
    ok = np.isfinite(pm).all(1) & (pm[:, 0] > vx0) & (pm[:, 0] < vx1) & (pm[:, 1] > vy0) & (pm[:, 1] < vy1) & (pm[:, 2] > vz0) & (pm[:, 2] < vz1)
    n_before = int(ok.sum())
    if args.edge > 0:
        ok &= ~edge_mask(z, hh, ww, args.edge)
        log("경계 필터(%.3f): %d개 중 %d개 버림" % (args.edge, n_before, n_before - int(ok.sum())))
    summary["edge"] = {"thr": args.edge, "dropped": n_before - int(ok.sum())}
    small = cv2.resize(img, (ww, hh), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    pts, col = pm[ok], small[ok]
    write_ply(os.path.join(folder, "depth_points_%s.ply" % tag), pts, col)
    cv2.imwrite(os.path.join(folder, "depth_views_%s.png" % tag), draw_views(pts, col, args.volume))
    above = pts[pts[:, 2] > 10.0]
    summary["points"] = int(len(pts))
    summary["above_10mm"] = int(len(above))
    timing["fit_s"] = round(time.time() - t0, 2)
    timing["total_s"] = round(time.time() - t_all, 2)
    summary["timing"] = timing
    json.dump(summary, open(os.path.join(folder, "depth_summary_%s.json" % tag), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("점 %d개 (바닥 위 10 mm 넘는 점 %d개) → depth_points_%s.ply, depth_views_%s.png, depth_summary_%s.json | 전체 %.1f초" % (len(pts), len(above), tag, tag, tag, timing["total_s"]))


if __name__ == "__main__":
    main()
