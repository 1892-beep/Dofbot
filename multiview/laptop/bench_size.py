#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPU 없는 노트북에서 속도를 줄일 방법 비교: 모델(Small/Base) x 모델 입력 크기(짧은 변 화소). 노트북에서 실행한다.

묶음 폴더(frame.jpg, frame.json, detections.json) 하나를 조합마다 돌려 추론 시간과 측정값(바닥 오차, 물체별 폭·높이)을 표로 내고
같은 폴더의 bench_size.json 에 남긴다.

    python X:\\src\\multiview\\laptop\\bench_size.py X:\\src\\multiview\\runs\\pair_20261208_043439
"""
from __future__ import print_function
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import depth_geom as G      # noqa: E402


def main():
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--models", nargs="*", default=["Base", "Small"])
    ap.add_argument("--sizes", type=int, nargs="*", default=[518, 406, 322, 266], help="모델 입력의 짧은 변 (14 의 배수로 맞춰짐)")
    ap.add_argument("--repeat", type=int, default=2)
    args = ap.parse_args()
    rec = json.load(open(os.path.join(args.folder, "frame.json"), encoding="utf-8"))
    img = cv2.imread(os.path.join(args.folder, "frame.jpg"))
    h, w = img.shape[:2]
    K, dist = np.array(rec["calib"]["K"]), np.array(rec["calib"]["dist"])
    R, t = np.array(rec["pose"]["R"]), np.array(rec["pose"]["t"])
    d = json.load(open(os.path.join(args.folder, "detections.json"), encoding="utf-8"))
    dets = d.get("objects", d) if isinstance(d, dict) else d
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    print("CPU 스레드 %d" % torch.get_num_threads(), flush=True)
    rows = []
    for m in args.models:
        name = "depth-anything/Depth-Anything-V2-%s-hf" % m
        proc = AutoImageProcessor.from_pretrained(name)
        net = AutoModelForDepthEstimation.from_pretrained(name).eval()
        for S in args.sizes:
            S14 = int(round(S / 14.0)) * 14
            try:
                inp = proc(images=pil, return_tensors="pt", size={"height": S14, "width": S14})
            except Exception as e:
                print("%s %d: 입력 크기를 바꾸지 못함 (%s)" % (m, S, e), flush=True)
                continue
            shape = tuple(inp["pixel_values"].shape[-2:])
            ts = []
            for _ in range(args.repeat):
                t0 = time.time()
                with torch.no_grad():
                    out = net(**inp).predicted_depth
                ts.append(time.time() - t0)
            pred = out.squeeze().float().cpu().numpy()
            t0 = time.time()
            r3 = G.reconstruct((w, h), K, dist, R, t, pred, 960, (-230, 230, 120, 400))
            objs, _, _ = G.measure(r3, detections=dets)
            t_meas = time.time() - t0
            row = {"model": m, "size": S14, "input": [int(shape[1]), int(shape[0])], "infer_s": round(min(ts), 2), "measure_s": round(t_meas, 2),
                   "floor_med_mm": r3["floor"]["inlier_abs_median_mm"], "floor_p90_mm": r3["floor"]["inlier_abs_p90_mm"], "objects": objs}
            rows.append(row)
            cells = []
            for o in objs:
                if "base_xy" not in o:
                    cells.append("%s 가림" % o["id"].split("_")[0][:4])
                else:
                    cells.append("%s w%.0f h%.0f/%.0f%s" % (o["id"].split("_")[0][:4], o["width_mm"]["low"] or 0, o["height_depth_mm"] or 0, o["height_outline_mm"], "!" if o.get("flags") else ""))
            print("%-5s 입력 %4dx%-4d | 추론 %5.2f초 + 계산 %.2f초 | 바닥 %.1f/%.1f mm | %s"
                  % (m, shape[1], shape[0], min(ts), t_meas, row["floor_med_mm"], row["floor_p90_mm"], " | ".join(cells)), flush=True)
    json.dump(rows, open(os.path.join(args.folder, "bench_size.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("저장: %s" % os.path.join(args.folder, "bench_size.json"))


if __name__ == "__main__":
    main()
