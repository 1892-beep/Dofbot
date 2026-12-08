#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""기준 탑(원목 큐브 4단: 검정·빨강·노랑·파랑, 30 x 30 x 120 mm)으로 태블릿 점군과 팔 스캔 점군의 정확도를 잰다. Python 3.6, Jetson. 팔과 통신하지 않는다.

  python3 ref_check.py <scan_pair.py 가 만든 폴더>      # depth_pred_base.npy(back_view.py --save-pred)와 stereo.json 이 있어야 한다

검출 목록은 쓰지 않는다: 가운데 띠(|X| < --xr, Y --y0~--y1)에서 태블릿이 본 가장 큰 덩어리를 탑으로 본다.
출력: 태블릿(깊이 점 높이·윤곽 높이·폭·밑점·면 기울기·색 경계의 높이), 팔 스캔(윗면 높이·범위·팔 쪽 면 Y), 두 면 사이 두께. <폴더>/ref_check.json 에도 남긴다.
"""
from __future__ import print_function
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "laptop"))
import depth_geom as G  # noqa: E402

NAMES = ["검정", "빨강", "노랑", "파랑"]


def color_label(bgr):
    b, g, r = bgr[:, 0].astype(int), bgr[:, 1].astype(int), bgr[:, 2].astype(int)
    return np.where((r > 120) & (g > 120) & (b < 110), 2, np.where((r > 120) & (g < 90), 1, np.where((b > 110) & (r < 90), 3, np.where((r < 70) & (g < 70) & (b < 70), 0, -1))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--xr", type=float, default=200.0)
    ap.add_argument("--y0", type=float, default=110.0)
    ap.add_argument("--y1", type=float, default=400.0)
    ap.add_argument("--side", type=float, default=30.0, help="큐브 한 변 mm")
    a = ap.parse_args()
    F = a.folder
    fr = json.load(open(os.path.join(F, "frame.json"), encoding="utf-8"))
    img = cv2.imread(os.path.join(F, "frame.jpg"))
    h, w = img.shape[:2]
    K, dist = np.array(fr["calib"]["K"]), np.array(fr["calib"]["dist"])
    R, t = np.array(fr["pose"]["R"]), np.array(fr["pose"]["t"])
    pred = np.load(os.path.join(F, "depth_pred_base.npy")).astype(np.float32)
    rec = G.reconstruct((w, h), K, dist, R, t, pred, 960, (-230, 230, 120, 400))
    objs, owner, _ = G.measure(rec, bounds=(-a.xr, a.xr, a.y0, a.y1))
    small = cv2.resize(img, (rec["ww"], rec["hh"]), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    own = owner.reshape(-1)
    # 탑 = 네 색 화소가 가장 많은 덩어리
    best, bk = None, -1
    for k, o in enumerate(objs):
        idx = np.nonzero(own == k)[0]
        n = int((color_label(small[idx]) >= 1).sum())
        if n > bk:
            best, bk = k, n
    o = objs[best]
    idx = np.nonzero(own == best)[0]
    C, pm, dm = rec["C"], rec["pm"], rec["dm"]
    B = np.array(o["base_xy"])
    n = C[:2] - B
    dist_h = float(np.linalg.norm(n))
    n /= dist_h
    perp = np.array([-n[1], n[0]])
    lam = dist_h / dm[idx, :2].dot(-n)
    hit = C[None, :] + dm[idx] * lam[:, None]
    u, hg = (hit[:, :2] - B).dot(perp), hit[:, 2]
    core = np.abs(u - np.median(u)) < 8
    lab = color_label(small[idx])
    out = {"floor_median_mm": rec["floor"]["inlier_abs_median_mm"], "tablet": {"base_xy": o["base_xy"], "dist_mm": round(dist_h, 1),
           "height_depth_mm": o["height_depth_mm"], "height_outline_mm": o["height_outline_mm"], "width_mm": o["width_mm"]}}
    print("태블릿: 바닥 오차 중앙값 %.1f mm | 밑점 (X %.1f, Y %.1f), 태블릿에서 %.0f mm" % (rec["floor"]["inlier_abs_median_mm"], B[0], B[1], dist_h))
    print("  높이 깊이 점 %.1f / 윤곽 %.1f (실제 %.0f) | 폭 %s (실제 %.0f)" % (o["height_depth_mm"], o["height_outline_mm"], 4 * a.side,
          " · ".join("%.1f" % v for v in (o["width_mm"]["low"], o["width_mm"]["mid"], o["width_mm"]["top"]) if v is not None), a.side))
    rng = {}
    for c in (1, 2, 3):
        m = core & (lab == c)
        if m.sum() > 20:
            rng[c] = (float(np.percentile(hg[m], 2)), float(np.percentile(hg[m], 98)))
    bnd = {}
    for lo, hi, true in ((1, 2, 2 * a.side), (2, 3, 3 * a.side)):
        if lo in rng and hi in rng:
            bnd[int(true)] = round((rng[lo][1] + rng[hi][0]) / 2.0, 1)
    if 1 in rng:
        bnd[int(a.side)] = round(rng[1][0] - 1.5, 1)                     # 검정-빨강 경계: 빨강의 아래 끝(색 문턱의 틈 절반 약 1.5 mm)
    out["tablet"]["color_boundary_mm"] = bnd
    print("  색 경계의 높이(기하만, 실제 → 측정): %s" % ", ".join("%d → %.1f (%+.1f)" % (k, v, v - k) for k, v in sorted(bnd.items())))
    q, z = (pm[idx, :2] - B).dot(n), pm[idx, 2]
    qs = {}
    for c in range(4):
        m = core & (lab == c) & np.isfinite(z) & ((z < a.side * 1.1) if c == 0 else True)
        if m.sum() > 20:
            qs[c] = float(np.median(q[m]))
    if 0 in qs and 3 in qs:
        lean = qs[3] - qs[0]
        out["tablet"]["lean_top_mm"] = round(lean, 1)
        print("  면 기울기: 맨 위 큐브가 맨 아래보다 %+.1f mm (태블릿 쪽 +, 약 %+.0f°) | 색별 %s" % (lean, np.degrees(np.arctan(lean / (3 * a.side))),
              ", ".join("%s %+.1f" % (NAMES[c], v) for c, v in sorted(qs.items()))))

    sp = os.path.join(F, "stereo.json")
    if os.path.exists(sp):
        st = json.load(open(sp, encoding="utf-8"))["folder"]
        A, col = np.load(os.path.join(st, "points_table.npy")), np.load(os.path.join(st, "points_rgb.npy"))
        ok = np.isfinite(A).all(1)
        A, col = A[ok], col[ok][:, ::-1]                                 # RGB → BGR
        ctr = B - n * a.side / 2.0
        m = (np.abs(A[:, 0] - ctr[0]) < 45) & (np.abs(A[:, 1] - ctr[1]) < 60) & (A[:, 2] > 10)
        T, lab2 = A[m], color_label(col[m])
        flo = A[np.abs(A[:, 2]) < 10, 2]
        top = (lab2 == 3) & (T[:, 2] > 3 * a.side)
        res = {"floor_median_mm": round(float(np.median(flo)), 1), "points": int(m.sum())}
        print("팔 스캔: 바닥 높이 중앙값 %.1f mm | 탑 둘레 점 %d개" % (np.median(flo), m.sum()))
        if top.sum() > 30:
            tx, ty = np.percentile(T[top, 0], [5, 95]), np.percentile(T[top, 1], [5, 95])
            res.update(top_z_median=round(float(np.median(T[top, 2])), 1), top_z_p99=round(float(np.percentile(T[:, 2], 99)), 1),
                       top_x=[round(float(v), 1) for v in tx], top_y=[round(float(v), 1) for v in ty])
            print("  윗면(파랑): 높이 중앙값 %.1f, 99 %% %.1f (실제 %.0f) | X %.0f ~ %.0f (폭 %.0f), Y %.0f ~ %.0f" % (np.median(T[top, 2]), np.percentile(T[:, 2], 99), 4 * a.side, tx[0], tx[1], tx[1] - tx[0], ty[0], ty[1]))
        ys = []
        for z0 in range(25, int(4 * a.side) - 10, 15):                   # 팔 쪽 면: 높이 띠마다 Y 의 아래쪽 10 %
            s = (T[:, 2] >= z0) & (T[:, 2] < z0 + 15) & (np.abs(T[:, 0] - ctr[0]) < 12)
            if s.sum() > 30:
                ys.append((z0, float(np.percentile(T[s, 1], 10))))
        if ys:
            face = float(np.median([y for _, y in ys]))
            res.update(arm_face_y=round(face, 1), arm_face_by_z=[(z0, round(y, 1)) for z0, y in ys], thickness_mm=round(float(B[1] - face), 1),
                       center_x_diff_mm=round(float(B[0] - (tx[0] + tx[1]) / 2.0), 1) if top.sum() > 30 else None)
            print("  팔 쪽 면 Y %.1f (높이별 %s)" % (face, ", ".join("%d: %.0f" % (z0, y) for z0, y in ys)))
            print("두 면 사이 두께: 태블릿 쪽 면 Y %.1f - 팔 쪽 면 Y %.1f = %.1f mm (실제 %.0f)%s" % (B[1], face, B[1] - face, a.side,
                  (" | 가운데 X 차이 %+.1f mm" % res["center_x_diff_mm"]) if res.get("center_x_diff_mm") is not None else ""))
        out["arm"] = res
    json.dump(out, open(os.path.join(F, "ref_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
