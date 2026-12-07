# -*- coding: utf-8 -*-
"""태블릿 단안 깊이의 기하 계산 (모델 없음, numpy + OpenCV, Python 3.6 에서도 돈다).

reconstruct(): 모델 출력(상대 역깊이)을 바닥 평면으로 실제 치수에 맞춰 화소마다 매트 좌표 점으로.
measure():     바닥 위로 솟은 화소 덩어리(물체)마다 위치·높이·폭을 잰다. 폭과 위치는 깊이가 아니라 화면의 윤곽에서 잰다:
  - 밑점: 윤곽의 맨 아래 화소(가운데 열들)의 시선이 바닥과 만나는 점 = 물체가 바닥에 닿는 앞쪽 점. 깊이 추정과 무관하다.
  - 폭:   밑점을 지나고 태블릿을 향해 선 수직 평면에 윤곽을 올려, 높이 구간별 좌우 끝의 거리.
          둥근 물체는 윤곽의 좌우 끝이 중심 깊이에 있어 최대 (반지름 / 거리) 만큼 작게 나온다(지름 43·거리 350 에서 약 6 %).
  - 높이: (1) 깊이 점의 99 % 높이, (2) 윤곽 꼭대기를 "윗면이 평평하고 깊이 = 윗부분 폭" 으로 가정해 고친 높이. 둘을 함께 낸다.
  - 깊이 어긋남: 깊이 점으로 본 앞면이 밑점에서 시선 방향으로 얼마나 떨어졌나 (단안 깊이의 물체별 오차).
"""
from __future__ import print_function
import math

import cv2
import numpy as np


def pixel_rays(K, dist, w, h, ww, hh):
    u = (np.arange(ww) + 0.5) * w / float(ww) - 0.5
    v = (np.arange(hh) + 0.5) * h / float(hh) - 0.5
    uu, vv = np.meshgrid(u, v)
    pts = np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float64).reshape(-1, 1, 2)
    n = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
    return np.concatenate([n, np.ones((n.shape[0], 1))], 1)


def robust_affine(p, y, rounds=6, k=2.5):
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


def edge_mask(z, hh, ww, thr):
    """깊이가 이웃 화소와 thr(비율) 넘게 차이 나는 화소(한 화소 넓힘). True 가 버릴 화소."""
    g = z.reshape(hh, ww)
    bad = np.zeros((hh, ww), bool)
    dx = np.abs(g[:, 1:] - g[:, :-1]) / np.minimum(g[:, 1:], g[:, :-1])
    dy = np.abs(g[1:, :] - g[:-1, :]) / np.minimum(g[1:, :], g[:-1, :])
    jx, jy = ~(dx < thr), ~(dy < thr)
    bad[:, 1:] |= jx; bad[:, :-1] |= jx
    bad[1:, :] |= jy; bad[:-1, :] |= jy
    return (cv2.dilate(bad.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).reshape(-1)


def reconstruct(size, K, dist, R, t, pred, ww, floor):
    """size = (w, h) 원본, pred = 모델 출력(2차원, 아무 해상도), ww = 작업 가로 해상도, floor = 바닥 맞춤 영역 (X0, X1, Y0, Y1)."""
    np.seterr(invalid="ignore", divide="ignore")
    w, h = size
    hh = int(round(h * ww / float(w)))
    rays = pixel_rays(K, dist, w, h, ww, hh)
    C = -R.T.dot(t)
    dm = rays.dot(R)
    s = np.where(dm[:, 2] < -1e-6, -C[2] / dm[:, 2], np.nan)
    hit = C[None, :] + dm * s[:, None]
    x0, x1, y0, y1 = floor
    cand = np.isfinite(s) & (hit[:, 0] > x0) & (hit[:, 0] < x1) & (hit[:, 1] > y0) & (hit[:, 1] < y1)
    p = cv2.resize(np.asarray(pred, np.float32), (ww, hh), interpolation=cv2.INTER_LINEAR).reshape(-1).astype(np.float64)
    a, b, keep = robust_affine(p[cand], 1.0 / s[cand])
    inv = a * p + b
    z = np.where(inv > 1e-6, 1.0 / np.where(inv > 1e-6, inv, 1.0), np.nan)
    pm = (rays * z[:, None] - t[None, :]).dot(R)
    fz = pm[cand, 2]
    bands = []
    for lo, hi in ((y0, y0 + (y1 - y0) / 3.0), (y0 + (y1 - y0) / 3.0, y0 + 2 * (y1 - y0) / 3.0), (y0 + 2 * (y1 - y0) / 3.0, y1)):
        m = keep & (hit[cand, 1] >= lo) & (hit[cand, 1] < hi)
        if m.sum() > 50:
            bands.append({"Y": [int(round(lo)), int(round(hi))], "bias_mm": round(float(np.median(fz[m])), 2)})
    floor_stats = {"pixels": int(cand.sum()), "inlier_ratio": round(float(keep.mean()), 3),
                   "inlier_abs_median_mm": round(float(np.median(np.abs(fz[keep]))), 2),
                   "inlier_abs_p90_mm": round(float(np.percentile(np.abs(fz[keep]), 90)), 2),
                   "all_abs_median_mm": round(float(np.median(np.abs(fz[np.isfinite(fz)]))), 2), "bias_by_Y": bands}
    return {"ww": ww, "hh": hh, "rays": rays, "C": C, "dm": dm, "z": z, "pm": pm, "fit": {"a": a, "b": b}, "floor": floor_stats,
            "px_mm_per_mm": float(K[0, 0]) * ww / float(w)}


def measure(rec, bounds=(-235, 235, 90, 430), h_thr=6.0, min_px=150, edge=0.02, min_h=10.0):
    """물체 목록 (X 순). 좌표는 매트 mm."""
    ww, hh, C, dm, pm, z = rec["ww"], rec["hh"], rec["C"], rec["dm"], rec["pm"], rec["z"]
    f = rec["px_mm_per_mm"]
    H = pm[:, 2]
    x0, x1, y0, y1 = bounds
    mask = np.isfinite(H) & (H > h_thr) & (pm[:, 0] > x0) & (pm[:, 0] < x1) & (pm[:, 1] > y0) & (pm[:, 1] < y1)
    core_ok = ~edge_mask(z, hh, ww, edge) if edge > 0 else np.ones(len(H), bool)
    n, lab = cv2.connectedComponents(mask.reshape(hh, ww).astype(np.uint8), connectivity=8)
    lab = lab.reshape(-1)
    out = []
    for i in range(1, n):
        idx = np.nonzero(lab == i)[0]
        if len(idx) < min_px:
            continue
        rows, cols = idx // ww, idx % ww
        # 밑점: 열마다 가장 아래 화소, 그 시선이 높이 h_thr 평면과 만나는 점 중 태블릿에 가까운 쪽
        low = np.full(ww, -1, int)
        np.maximum.at(low, cols, rows)
        cc = np.nonzero(low >= 0)[0]
        bi = low[cc] * ww + cc
        d = dm[bi]
        okb = d[:, 2] < -1e-6
        if okb.sum() < 3:
            continue
        lam = (h_thr - C[2]) / d[okb, 2]
        bp = C[None, :] + d[okb] * lam[:, None]
        hd = np.hypot(bp[:, 0] - C[0], bp[:, 1] - C[1])
        near = bp[hd <= np.percentile(hd, 25)]
        B = np.array([np.median(near[:, 0]), np.median(near[:, 1]), 0.0])
        view = B[:2] - C[:2]
        dist_h = float(np.linalg.norm(view))
        view /= dist_h
        perp = np.array([-view[1], view[0]])
        # 윤곽을 밑점의 수직 평면에 올림
        den = dm[idx, :2].dot(view)
        lam = dist_h / np.where(np.abs(den) > 1e-9, den, np.nan)
        hitp = C[None, :] + dm[idx] * lam[:, None]
        u, hg = (hitp[:, :2] - B[None, :2]).dot(perp), hitp[:, 2]
        good = np.isfinite(u) & np.isfinite(hg)
        u, hg = u[good], hg[good]
        if len(u) < min_px:
            continue
        sil_top = float(np.percentile(hg, 99.5))
        px = dist_h / f                                              # 화소 하나의 크기 (mm, 밑점 거리에서)

        def width(lo, hi):
            m = (hg >= lo * sil_top) & (hg < hi * sil_top)
            if m.sum() < 8:
                return None
            return float(np.percentile(u[m], 99) - np.percentile(u[m], 1) + px)

        w_low, w_mid, w_top = width(0.08, 0.35), width(0.35, 0.65), width(0.70, 0.95)
        # 깊이 점 (경계 화소 제외)
        ci = idx[core_ok[idx]]
        h_depth = float(np.percentile(H[ci], 99)) if len(ci) >= 20 else None
        off = thick = None
        if len(ci) >= 20:
            v = (pm[ci, :2] - B[None, :2]).dot(view)
            lowm = H[ci] < max(h_thr + 6.0, 0.3 * (h_depth or sil_top))
            off = float(np.median(v[lowm])) if lowm.sum() >= 10 else float(np.median(v))
            midm = (H[ci] > 0.35 * h_depth) & (H[ci] < 0.65 * h_depth)
            if midm.sum() >= 10:
                thick = float(np.percentile(v[midm], 95) - np.percentile(v[midm], 5))
        # 윤곽 꼭대기는 윗면의 먼 가장자리: 윗면이 평평하고 깊이가 윗부분 폭과 같다고 보고 고친다
        D = w_top or w_mid or 0.0
        h_flat = float(C[2] - (C[2] - sil_top) * (dist_h + D) / dist_h)
        if max(h_depth or 0.0, h_flat) < min_h:
            continue
        cx = B[:2] + perp * float(np.median(u)) + view * ((w_mid or w_low or 0.0) / 2.0)
        r = lambda x: None if x is None else round(x, 1)
        out.append({"base_xy": [r(B[0]), r(B[1])], "center_xy": [r(cx[0]), r(cx[1])], "dist_mm": r(dist_h), "pixels": int(len(idx)),
                    "height_depth_mm": r(h_depth), "height_outline_mm": r(h_flat), "outline_top_mm": r(sil_top),
                    "width_mm": {"low": r(w_low), "mid": r(w_mid), "top": r(w_top)},
                    "depth_offset_mm": r(off), "thickness_mm": r(thick),
                    "bbox_px": [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())]})
    out.sort(key=lambda o: o["base_xy"][0])
    for k, o in enumerate(out):
        o["id"] = k
    return out, lab.reshape(hh, ww), mask.reshape(hh, ww)


def draw_objects(img, rec, objs, mask):
    """원본 사진 위에 윤곽과 번호·치수를 그린 그림 (작업 해상도)."""
    ww, hh = rec["ww"], rec["hh"]
    vis = cv2.resize(img, (ww, hh), interpolation=cv2.INTER_AREA)
    found = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, found[-2], -1, (0, 255, 255), 1)
    for o in objs:
        x0, y0, x1, y1 = o["bbox_px"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 200, 0), 1)
        w = o["width_mm"]["mid"] or o["width_mm"]["low"] or 0
        txt = "%d: h%.0f/%.0f w%.0f" % (o["id"], o["height_depth_mm"] or 0, o["height_outline_mm"], w)
        cv2.putText(vis, txt, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(vis, txt, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return vis
