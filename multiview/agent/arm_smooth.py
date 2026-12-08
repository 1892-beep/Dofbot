#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""팔 카메라 스캔 점군을 매끈하게: 스캔 사진마다 깊이 모델(노트북 서버)을 돌리고, 그 쌍의 스테레오 점으로 눈금을 맞춘다. Python 3.6, Jetson. 팔과 통신하지 않는다.

스테레오 점군은 실제 거리를 재지만 한 칸이 약 8 mm 라 층이 지고 군데군데 빈다. 깊이 모델은 화소마다 이어진 면을 주지만 눈금이 없다.
사진의 화소마다 (모델 값 p, 스테레오가 잰 깊이 z)를 모아 1/z = c p² + a p + b 를 벗어난 점을 빼 가며 맞추면, 면은 모델처럼 매끈하고 거리는 스테레오에 맞는다.
(태블릿은 바닥으로만 눈금을 맞추지만 여기는 물체 위의 스테레오 점도 기준이 된다. 팔 카메라 사진은 바닥만으로는 맞지 않았다: 09:10 장면 바닥 오차 25 mm.)

  python3 arm_smooth.py <scan_pair.py 폴더 또는 vla_agent/runs/stereo_* 폴더>
출력: <스캔 폴더가 아닌 multiview/runs 쪽 폴더>/arm_smooth.npz (pts 매트 mm, rgb) + arm_smooth.json. web/make_scene.py 가 있으면 이 점군을 팔 점군으로 쓴다.
"""
from __future__ import print_function
import argparse
import base64
import glob
import io
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "laptop"))
sys.path.insert(0, HERE)
import depth_geom as G  # noqa: E402
import back_view as BV  # noqa: E402


def fit_scale(p, inv, rounds=5):
    """1/z = c p² + a p + b (벗어난 점 제외). (계수, 쓰인 점 mask)"""
    a, b, keep = G.robust_affine(p, inv)
    co = np.array([0.0, a, b])
    for _ in range(rounds):
        co = np.polyfit(p[keep], inv[keep], 2)
        r = inv - np.polyval(co, p)
        sd = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-12
        keep = np.abs(r) < 2.5 * sd
    return co, keep


def roughness(P, cell=10.0, bounds=(-150, 150, 150, 300)):
    """바닥(|z| < 12)의 거칠기: 10 mm 칸마다 높이의 표준편차, 그 중앙값"""
    m = (np.abs(P[:, 2]) < 12) & (P[:, 0] > bounds[0]) & (P[:, 0] < bounds[1]) & (P[:, 1] > bounds[2]) & (P[:, 1] < bounds[3])
    Q = P[m]
    if len(Q) < 500:
        return None
    key = ((Q[:, 0] - bounds[0]) // cell).astype(int) * 1000 + ((Q[:, 1] - bounds[2]) // cell).astype(int)
    o = np.argsort(key)
    key, z = key[o], Q[o, 2]
    cut = np.nonzero(np.diff(key))[0] + 1
    sd = [g.std() for g in np.split(z, cut) if len(g) >= 8]
    return float(np.median(sd)) if sd else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--server", default=BV.SERVER)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--edge", type=float, default=0.03)
    ap.add_argument("--max-dist", type=float, default=420.0, help="카메라에서 이보다 먼 점은 버림 (스테레오 합치기와 같은 값)")
    a = ap.parse_args()
    out = a.folder
    sp = os.path.join(a.folder, "stereo.json")
    st = json.load(open(sp, encoding="utf-8"))["folder"] if os.path.exists(sp) else a.folder
    sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "motion_stereo"))
    import jetson_adapter as JA                                       # 팔 카메라 보정 (대회용 코드는 읽기만)
    cam, _ = JA.load_defaults()
    K, dist = np.array(cam.K, float), np.array(cam.dist, float).ravel()
    pts, cols, info = [], [], []
    for d in sorted(glob.glob(os.path.join(st, "scan", "c*"))):
        pf = json.load(open(os.path.join(d, "poses_fit.json")))["A"]
        R, t = np.array(pf["R"]), np.array(pf["t"])
        img = cv2.imread(os.path.join(d, "A.jpg"))
        h, w = img.shape[:2]
        body = {"image_jpg_b64": base64.b64encode(open(os.path.join(d, "A.jpg"), "rb").read()).decode("ascii"), "calib": {"K": K.tolist(), "dist": dist.tolist()},
                "pose": {"R": R.tolist(), "t": t.tolist()}, "detections": [], "options": {"return_pred": True, "upright": "off"}}
        res = BV.post(a.server, body, 20.0)
        if res.get("fallback") or not res.get("pred_npy_b64"):
            sys.exit("서버에서 깊이를 받지 못함 (%s): %s" % (os.path.basename(d), res.get("reason", "pred 없음 - 서버를 새 판으로 다시 띄워야 함")))
        pred = np.load(io.BytesIO(base64.b64decode(res["pred_npy_b64"]))).astype(np.float32)
        ww = a.width
        hh = int(round(h * ww / float(w)))
        rays = G.pixel_rays(K, dist, w, h, ww, hh)
        p = cv2.resize(pred, (ww, hh), interpolation=cv2.INTER_LINEAR).reshape(-1).astype(np.float64)
        A = np.load(os.path.join(d, "points_table.npy"))
        A = A[np.isfinite(A).all(1)]
        Xc = A.dot(R.T) + t
        rec = {"size": (w, h), "ww": ww, "hh": hh, "K": K, "dist": dist, "R": R, "t": t}
        uv = np.round(G.project(rec, A)).astype(int)
        ok = (Xc[:, 2] > 50) & (uv[:, 0] >= 0) & (uv[:, 0] < ww) & (uv[:, 1] >= 0) & (uv[:, 1] < hh)
        ps, inv = p[uv[ok, 1] * ww + uv[ok, 0]], 1.0 / Xc[ok, 2]
        co, keep = fit_scale(ps, inv)
        iv = np.polyval(co, p)
        z = np.where(iv > 1e-6, 1.0 / np.where(iv > 1e-6, iv, 1.0), np.nan)
        pm = (rays * z[:, None] - t[None, :]).dot(R)
        res_mm = float(np.median(np.abs(1.0 / np.polyval(co, ps[keep]) - Xc[ok, 2][keep])))
        good = np.isfinite(pm).all(1) & (z < a.max_dist) & ~G.edge_mask(z, hh, ww, a.edge)
        # 스테레오가 잰 깊이 범위 밖은 눈금을 믿을 수 없다
        good &= (z > np.percentile(Xc[ok, 2], 0.5) - 15) & (z < np.percentile(Xc[ok, 2], 99.5) + 15)
        small = cv2.resize(img, (ww, hh), interpolation=cv2.INTER_AREA).reshape(-1, 3)[:, ::-1]
        pts.append(pm[good])
        cols.append(small[good])
        info.append({"pair": os.path.basename(d), "anchors": int(ok.sum()), "used": round(float(keep.mean()), 3), "residual_median_mm": round(res_mm, 1), "points": int(good.sum()),
                     "round_trip_ms": res.get("round_trip_ms")})
        print("%s: 스테레오 기준점 %d개 중 %.0f %% 사용, 잔차 중앙값 %.1f mm, 점 %d개 (왕복 %.1f초)" % (os.path.basename(d), ok.sum(), keep.mean() * 100, res_mm, good.sum(), res.get("round_trip_ms", 0) / 1000.0))
    P, Cc = np.concatenate(pts), np.concatenate(cols)
    raw = np.load(os.path.join(st, "points_table.npy"))
    raw = raw[np.isfinite(raw).all(1)]
    r0, r1 = roughness(raw), roughness(P)
    fl0 = raw[(np.abs(raw[:, 2]) < 12), 2]
    fl1 = P[(np.abs(P[:, 2]) < 12), 2]
    print("바닥 거칠기(10 mm 칸 안의 높이 표준편차, 중앙값): 스테레오 원본 %s → 매끈한 점군 %s mm | 바닥 높이 중앙값 %.1f → %.1f" % (
        "-" if r0 is None else "%.1f" % r0, "-" if r1 is None else "%.1f" % r1, np.median(fl0), np.median(fl1)))
    np.savez(os.path.join(out, "arm_smooth.npz"), pts=P.astype(np.float32), rgb=Cc.astype(np.uint8))
    json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stereo": st, "pairs": info, "roughness_raw_mm": r0, "roughness_smooth_mm": r1, "points": int(len(P))},
              open(os.path.join(out, "arm_smooth.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("점 %d개 → %s" % (len(P), os.path.join(out, "arm_smooth.npz")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
