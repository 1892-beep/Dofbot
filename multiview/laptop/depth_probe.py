#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""태블릿 사진 한 장 → 단안 깊이(Depth Anything V2) → 바닥 평면으로 실제 치수 맞춤 → 매트 좌표 점군. 노트북에서 실행한다.

입력: Jetson 의 tablet_cam.py 가 남긴 폴더(frame.jpg + frame.json: 보정 K·dist, 매트 → 카메라 자세 R·t).
방법: 모델이 주는 값 p 는 상대 역깊이(가까울수록 큼)라 실제 깊이 z 와 1/z = a*p + b 관계로 본다.
      바닥(z=0 평면)에 닿는 화소는 자세에서 실제 깊이를 알므로, 그 화소들로 a, b 를 튼튼하게(벗어난 화소를 버리며) 맞춘다.
      맞춘 뒤 모든 화소를 3차원으로 올려 매트 좌표(mm)로 옮긴다.
출력(같은 폴더, <꼬리표> = small/base/…): depth_points_<꼬리표>.ply(색 점군, 매트 mm), depth_views_<꼬리표>.png(위에서·옆에서 본 그림),
      depth_summary_<꼬리표>.json(바닥 오차·물체별 위치·높이·폭·시간), depth_objects_<꼬리표>.png(윤곽·치수 그림),
      depth_pred_<꼬리표>.npy(모델 출력: --pred 로 뒤 단계만 다시 계산)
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
sys.path.insert(0, HERE)
import depth_geom as G      # noqa: E402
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


def predict(img, model, log, size=518):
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
    S = int(round(size / 14.0)) * 14
    inp = proc(images=Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), return_tensors="pt", size={"height": S, "width": S}).to(dev)
    with torch.no_grad():
        out = net(**inp).predicted_depth
    p = out.squeeze().float().cpu().numpy()
    log("모델 %s (%s): 적재 %.1f초, 추론 %.2f초, 출력 %dx%d" % (model, dev, t_load, time.time() - t0, p.shape[1], p.shape[0]))
    return p, {"load_s": round(t_load, 2), "infer_s": round(time.time() - t0, 2), "device": dev}


def write_ply(path, pts, bgr):
    rec = np.zeros(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["r"], rec["g"], rec["b"] = bgr[:, 2], bgr[:, 1], bgr[:, 0]
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(pts)).encode("ascii"))
        f.write(rec.tobytes())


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
    ap.add_argument("--size", type=int, default=518, help="모델 입력의 짧은 변 화소 (서버 기본은 406)")
    ap.add_argument("--width", type=int, default=960, help="점군을 만드는 해상도(가로)")
    ap.add_argument("--floor", type=float, nargs=4, default=[-230, 230, 120, 400], metavar=("X0", "X1", "Y0", "Y1"), help="바닥 맞춤에 쓰는 매트 영역 mm")
    ap.add_argument("--volume", type=float, nargs=6, default=[-260, 260, 60, 440, -30, 260], help="점군으로 남기는 범위 X0 X1 Y0 Y1 Z0 Z1 mm")
    ap.add_argument("--objects", type=float, nargs=4, default=[-235, 235, 90, 430], metavar=("X0", "X1", "Y0", "Y1"), help="물체를 찾는 매트 영역 mm")
    ap.add_argument("--detections", default=None, help="팔 카메라 검출 목록 JSON [{id, cls, mat:[X,Y]}] (기본: 폴더의 detections.json 이 있으면 씀)")
    ap.add_argument("--edge", type=float, default=0.02, help="이웃 화소와 깊이가 이 비율 넘게 다르면 경계로 보고 버림 (0 이면 끔)")
    ap.add_argument("--upright", choices=["off", "vertical", "arm"], default="off",
                    help="물체 면을 세운 점군을 따로 저장(꼬리표 뒤에 _up 또는 _uparm). vertical: 밑점 위로 품목 모양대로, arm: 꼭대기를 팔 카메라 검출 자리에 맞춤. 측정값은 그대로")
    ap.add_argument("--fit", action="store_true", help="품목 모델 맞춤(model_fit.py): 품목 도형을 태블릿 윤곽과 팔 스캔 점군(폴더의 stereo.json)에 맞춰 depth_models_<꼬리표>.npz 로 저장")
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

    timing = {}
    tag = args.tag or ("fake" if args.fake else (os.path.basename(args.pred)[len("depth_pred_"):-4] if args.pred else args.model.split("-")[-2].lower()))
    if args.fake:
        r0 = G.pixel_rays(K, dist, w, h, ww, hh).dot(R)
        s0 = np.where(r0[:, 2] < -1e-6, (R.T.dot(t))[2] / np.where(r0[:, 2] < -1e-6, r0[:, 2], 1.0), np.nan)       # 바닥까지의 깊이 (-C_z / d_z)
        pr = np.where(np.isfinite(s0), 3.0 / np.where(np.isfinite(s0), s0, 1.0) + 0.002, 0.002).reshape(hh, ww)
        log("가짜 깊이 사용 (--fake)")
    elif args.pred:
        pr = np.load(args.pred if os.path.exists(args.pred) else os.path.join(folder, args.pred)).astype(np.float32)
        log("저장된 모델 출력 사용: %s (%dx%d)" % (args.pred, pr.shape[1], pr.shape[0]))
    else:
        pr, timing = predict(img, args.model, log, args.size)
        np.save(os.path.join(folder, "depth_pred_%s.npy" % tag), pr.astype(np.float32))      # 뒤 단계만 다시 돌릴 수 있게 (Jetson 에서도)
    t0 = time.time()
    rec3 = G.reconstruct((w, h), K, dist, R, t, pr, ww, args.floor)
    pm, z, fl = rec3["pm"], rec3["z"], rec3["floor"]
    summary = {"folder": folder, "model": None if args.fake else args.model, "fit": rec3["fit"], "floor": fl}
    log("바닥 맞춤: 후보 화소 %d개 중 %.0f %% 사용 | 사용한 화소의 높이 오차 중앙값 %.1f mm, 90 %% %.1f mm | 후보 전체 중앙값 %.1f mm (물체·팔 포함)"
        % (fl["pixels"], fl["inlier_ratio"] * 100, fl["inlier_abs_median_mm"], fl["inlier_abs_p90_mm"], fl["all_abs_median_mm"]))
    log("  매트 Y 구간별 높이 치우침(중앙값): %s" % ", ".join("Y %d~%d: %+.1f mm" % (q["Y"][0], q["Y"][1], q["bias_mm"]) for q in fl["bias_by_Y"]))

    dets = None
    dpath = args.detections or os.path.join(folder, "detections.json")
    if os.path.exists(dpath):
        dets = json.load(open(dpath, encoding="utf-8"))
        dets = dets.get("objects", dets) if isinstance(dets, dict) else dets
        log("검출 목록 %d개 사용: %s" % (len(dets), dpath))
    objs, owner, _mask = G.measure(rec3, bounds=args.objects, edge=args.edge if args.edge > 0 else 0.02, detections=dets)
    summary["objects"] = objs
    log("물체 %d개 (윤곽으로 잰 값. 높이는 깊이 점 / 윤곽 두 가지):" % len(objs))
    f1 = lambda x: "  -  " if x is None else "%5.1f" % x
    for o in objs:
        if "base_xy" not in o:
            log("  %s: %s" % (o["id"], "; ".join(o["flags"])))
            continue
        log("  %s: 밑점 매트 (X %4.0f, Y %3.0f) | 높이 %s / %s mm | 폭 아래 %s 가운데 %s 위 %s mm%s%s"
            % (o["id"], o["base_xy"][0], o["base_xy"][1], f1(o["height_depth_mm"]), f1(o["height_outline_mm"]),
               f1(o["width_mm"]["low"]), f1(o["width_mm"]["mid"]), f1(o["width_mm"]["top"]),
               (" | 기준 높이 %.0f·폭 %.0f, 보이는 비율 %.2f" % (o["expected"]["height_mm"], o["expected"]["width_low_mm"], o["visible_ratio"])) if o.get("expected") else "",
               (" | " + "; ".join(o["flags"])) if o.get("flags") else ""))
    cv2.imwrite(os.path.join(folder, "depth_objects_%s.png" % tag), G.draw_objects(img, rec3, objs, owner))
    if args.upright != "off":
        pm, up = G.upright(rec3, objs, owner, mode=args.upright, edge=args.edge if args.edge > 0 else 0.02)
        summary["upright"] = {"mode": args.upright, "objects": up}
        tag += "_up" if args.upright == "vertical" else "_uparm"
        log("세움 보정(%s): 꼭대기에서 면이 밀린 거리 → 옮긴 거리 → 남은 거리 mm, 깊이 점 높이" % args.upright)
        for q in up:
            log("  %s: %s" % (q["id"], q.get("note") if q["mode"] == "none" else "[%s] %s밀림 %+.1f (%+.0f°) → 옮김 %+.1f → 남음 %s | 높이 %s → %s %s"
                % (q["mode"], ("자리 %+.1f mm, " % q["anchor_shift_mm"]) if q["mode"] == "anchor" else "", q["lean_before_mm"], q["tilt_before_deg"], q["shift_top_mm"], q["lean_after_mm"], q["height_before_mm"], q["height_after_mm"], (("| 곡선: 휨 %+.1f → %s mm " % (q["bend_before_mm"], q["bend_after_mm"])) if q.get("curve") else "") + q["note"])))

    if args.fit:
        import model_fit as MF
        arm = None
        sp = os.path.join(folder, "stereo.json")
        if os.path.exists(sp):
            arm = np.load(os.path.join(json.load(open(sp, encoding="utf-8"))["folder"], "points_table.npy"))
            arm = arm[np.isfinite(arm).all(1)]
        t1 = time.time()
        models, surfs = MF.fit_objects(rec3, objs, owner, _mask, arm, edge=args.edge if args.edge > 0 else 0.02)
        summary["models"] = models
        log("품목 모델 맞춤 (%s, %.1f초):" % ("태블릿 윤곽 + 팔 스캔 점군" if arm is not None else "태블릿 윤곽만", time.time() - t1))
        fitted = [m for m in models if m.get("fitted")]
        for m in models:
            if not m.get("fitted"):
                log("  %s: %s" % (m["id"], "; ".join(m["flags"])))
                continue
            log("  %s: %s, 중심 (X %.1f, Y %.1f)%s | 윤곽 겹침 %.0f %% | 팔 검출과 %s mm | 점군까지 팔 %s·태블릿 %s mm%s"
                % (m["id"], m["variant"], m["center_xy"][0], m["center_xy"][1], "" if m["yaw_deg"] is None else ", 방향 %.0f°" % m["yaw_deg"], m["iou"] * 100,
                   m["offset_from_det_mm"], m["arm_dist_mm"], m["tablet_dist_mm"], (" | " + "; ".join(m["flags"])) if m["flags"] else ""))
        if surfs:
            np.savez(os.path.join(folder, "depth_models_%s.npz" % tag), pts=np.concatenate(surfs).astype(np.float32),
                     obj=np.concatenate([np.full(len(s), i, np.int16) for i, s in enumerate(surfs)]), ids=np.array([m["id"] for m in fitted]))

    vx0, vx1, vy0, vy1, vz0, vz1 = args.volume
    ok = np.isfinite(pm).all(1) & (pm[:, 0] > vx0) & (pm[:, 0] < vx1) & (pm[:, 1] > vy0) & (pm[:, 1] < vy1) & (pm[:, 2] > vz0) & (pm[:, 2] < vz1)
    n_before = int(ok.sum())
    if args.edge > 0:
        ok &= ~G.edge_mask(z, hh, ww, args.edge)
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
