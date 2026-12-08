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
            "px_mm_per_mm": float(K[0, 0]) * ww / float(w), "K": K, "dist": dist, "R": R, "t": t, "size": (w, h)}


# 품목별 겉모양 (바닥 반지름, 윗 반지름, 높이 mm). l2_sort_v2/sort_core.DIM 과 같은 값(실측 2026-12-04). 노트북은 sort_core 를 import 하지 못해 여기 둔다.
DIMS = {"battery": (7, 2.5, 49), "eraser": (10, 10, 11), "wood_cube": (15, 15, 30), "pingpong_ball": (19.5, 19.5, 39),
        "vita500": (21.5, 14, 140), "paper_cup": (25.5, 36, 71),
        "ref_tower": (15, 15, 120)}       # 기준 물체: 원목 큐브 4단 탑 (정확도 확인용, 2026-12-08)
BASE_H = 6.0                           # 윤곽의 가장 아래 화소가 있다고 보는 높이 mm (밑점 계산). measure 의 h_thr 기본값과 같다.
#   2026-12-08 기준 탑의 색 경계는 0~1.5 가 맞았지만(±1.6 mm), 팔 카메라 검출 위치와의 차이는 6 에서 평균 +1.9, 0 에서 -9.0 mm 이고
#   이전 장면의 윤곽 높이도 6 이 가장 맞아 바꾸지 않았다(README '밑점 높이 가정').
ROUND = ("pingpong_ball",)             # 둥근 품목: 서 있는 면이 없어 세움 보정을 하지 않는다
REGION_R = {"eraser": 32.0}            # 원기둥으로 보기 어려운 긴 물체가 놓임새와 무관하게 들어가는 반지름 (지우개 60 x 19.5 의 대각선 절반)
ALT_W = {"eraser": (11.0, 19.5, 60.0)}  # 놓임새·보는 방향에 따라 달라지는 폭
ALT_H = {"eraser": (11.0, 19.5, 60.0)}  # 놓임새에 따라 달라지는 높이 (눕힘 / 옆으로 세움 / 끝으로 세움)


def project(rec, pts):
    """매트 좌표 점들 → 작업 해상도 화소 (u, v)"""
    w, h = rec["size"]
    px, _ = cv2.projectPoints(np.asarray(pts, np.float64).reshape(-1, 1, 3), cv2.Rodrigues(rec["R"])[0], rec["t"], rec["K"], rec["dist"])
    px = px.reshape(-1, 2)
    return np.stack([(px[:, 0] + 0.5) * rec["ww"] / float(w) - 0.5, (px[:, 1] + 0.5) * rec["hh"] / float(h) - 0.5], 1)


def expected_region(rec, xy, dim, margin=6.0, radius=None):
    """그 자리에 그 크기의 물체(세운 원기둥으로 봄)가 태블릿 화면에서 차지할 영역 (화소 mask). dim = (바닥 반지름, 윗 반지름, 높이).
    margin 은 검출 좌표(약 3 mm)와 태블릿 자세 오차 몫이다. 크게 잡으면 옆 물체·배경이 딸려 온다."""
    r, hgt = (radius or max(dim[0], dim[1])) + margin, dim[2] + margin + 4.0
    ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    ring = np.stack([xy[0] + r * np.cos(ang), xy[1] + r * np.sin(ang)], 1)
    pts = np.concatenate([np.c_[ring, np.full(len(ang), -2.0)], np.c_[ring, np.full(len(ang), hgt)]])
    uv = project(rec, pts)
    m = np.zeros((rec["hh"], rec["ww"]), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    return m.reshape(-1) > 0


def _measure_pixels(rec, idx, core_ok, h_thr, min_px, base=None):
    """화소 묶음 하나(물체)의 밑점·폭·높이. 잴 수 없으면 None. base = (X, Y) 를 주면 윤곽에서 밑점을 찾지 않고 그 자리를 밑점으로 쓴다(밑동이 가려진 물체)."""
    ww, C, dm, pm = rec["ww"], rec["C"], rec["dm"], rec["pm"]
    f, H = rec["px_mm_per_mm"], rec["pm"][:, 2]
    rows, cols = idx // ww, idx % ww
    low = np.full(ww, -1, int)
    np.maximum.at(low, cols, rows)                                   # 열마다 가장 아래 화소
    cc = np.nonzero(low >= 0)[0]
    d = dm[low[cc] * ww + cc]
    okb = d[:, 2] < -1e-6
    if okb.sum() < 3:
        return None
    lam = (BASE_H - C[2]) / d[okb, 2]
    bp = C[None, :] + d[okb] * lam[:, None]                          # 그 시선이 높이 BASE_H 평면과 만나는 점
    hd = np.hypot(bp[:, 0] - C[0], bp[:, 1] - C[1])
    near = bp[hd <= np.percentile(hd, 25)]                           # 태블릿에 가까운 쪽 = 앞쪽 밑점
    B = np.array([np.median(near[:, 0]), np.median(near[:, 1]), 0.0])
    if base is not None:
        B = np.array([float(base[0]), float(base[1]), 0.0])
    view = B[:2] - C[:2]
    dist_h = float(np.linalg.norm(view))
    view /= dist_h
    perp = np.array([-view[1], view[0]])
    den = dm[idx, :2].dot(view)
    lam = dist_h / np.where(np.abs(den) > 1e-9, den, np.nan)
    hitp = C[None, :] + dm[idx] * lam[:, None]                       # 윤곽을 밑점의 수직 평면에 올림
    u, hg = (hitp[:, :2] - B[None, :2]).dot(perp), hitp[:, 2]
    good = np.isfinite(u) & np.isfinite(hg)
    u, hg = u[good], hg[good]
    if len(u) < min_px:
        return None
    sil_top = float(np.percentile(hg, 99.5))
    px = dist_h / f

    def width(lo, hi):
        m = (hg >= lo * sil_top) & (hg < hi * sil_top)
        if m.sum() < 8:
            return None
        return float(np.percentile(u[m], 99) - np.percentile(u[m], 1) + px)

    w_low, w_mid, w_top = width(0.08, 0.35), width(0.35, 0.65), width(0.70, 0.95)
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
    D = w_top or w_mid or 0.0                                         # 윤곽 꼭대기는 윗면의 먼 가장자리: 윗면 깊이 = 윗부분 폭으로 보고 고친다
    h_flat = float(C[2] - (C[2] - sil_top) * (dist_h + D) / dist_h)
    cx = B[:2] + perp * float(np.median(u)) + view * ((w_mid or w_low or 0.0) / 2.0)
    r = lambda x: None if x is None else round(float(x), 1)
    return {"base_xy": [r(B[0]), r(B[1])], "center_xy": [r(cx[0]), r(cx[1])], "dist_mm": r(dist_h), "pixels": int(len(idx)),
            "height_depth_mm": r(h_depth), "height_outline_mm": r(h_flat), "outline_top_mm": r(sil_top),
            "width_mm": {"low": r(w_low), "mid": r(w_mid), "top": r(w_top)},
            "depth_offset_mm": r(off), "thickness_mm": r(thick),
            "bbox_px": [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())]}


def foot_hidden(idx, k, owner, mask, ww, hh, gap=(2, 7)):
    """물체 k 의 밑동이 다른 솟은 물체에 가려졌는지. (가려진 열의 비율, 가린 쪽의 owner 번호 목록).
    열마다 가장 아래 화소의 바로 밑(gap 줄)이 바닥이 아니라 다른 물체의 솟은 화소이면 그 열은 밑동이 가려진 것으로 본다."""
    rows, cols = idx // ww, idx % ww
    low = np.full(ww, -1, int)
    np.maximum.at(low, cols, rows)
    cc = np.nonzero(low >= 0)[0]
    if len(cc) < 5:
        return 0.0, []
    hit, who = np.zeros(len(cc), bool), []
    for g in range(gap[0], gap[1]):
        r = low[cc] + g
        ok = r < hh
        j = np.where(ok, r, 0) * ww + cc
        m = ok & mask[j] & (owner[j] != k)
        hit |= m
        who.extend(owner[j[m]].tolist())
    return float(hit.mean()), [int(v) for v in sorted(set(who), key=who.count, reverse=True)]


def measure(rec, bounds=(-235, 235, 90, 430), h_thr=6.0, min_px=150, edge=0.02, min_h=12.0, detections=None, dims=None, tol=(8.0, 0.2), depth_slack=45.0, hide_skip=0.5, pos_tol=12.0, foot_skip=0.5):
    """물체 목록, 화소 → 물체 번호 그림(-1 = 없음), 바닥 위로 솟은 화소 mask. 좌표는 매트 mm.

    detections 가 없으면: 솟은 화소의 이어진 덩어리 하나가 물체 하나 (화면에서 붙어 있으면 한 덩어리가 된다).
    detections = [{"id", "cls", "mat": [X, Y]}, …] (팔 카메라 검출) 가 있으면: 검출마다 그 자리·그 품목 크기가 화면에서 차지할 영역을 계산해
      그 안의 솟은 화소를 그 물체로 배정한다(영역이 겹치는 화소는 자기 3차원 점이 더 가까운 검출 쪽). 물체마다 품목 기준 치수와의 차이를 붙이고,
      어느 검출에도 들지 않은 덩어리는 cls 없는 항목("unassigned": 팔이거나 팔 카메라가 못 본 물체)으로 따로 낸다.
    tol = (mm, 비율): 폭·높이가 기준에서 max(mm, 비율 x 기준) 넘게 다르면 flags 에 적는다."""
    ww, hh, pm, z = rec["ww"], rec["hh"], rec["pm"], rec["z"]
    H = pm[:, 2]
    x0, x1, y0, y1 = bounds
    mask = np.isfinite(H) & (H > h_thr) & (pm[:, 0] > x0) & (pm[:, 0] < x1) & (pm[:, 1] > y0) & (pm[:, 1] < y1)
    core_ok = ~edge_mask(z, hh, ww, edge) if edge > 0 else np.ones(len(H), bool)
    owner = np.full(len(H), -1, int)
    out = []
    dims = dims or DIMS
    if detections:
        best = np.full(len(H), np.inf)
        regions, geos = [], []
        for k, det in enumerate(detections):
            dim = dims.get(det.get("cls"), (25.0, 25.0, 80.0))
            rr = REGION_R.get(det.get("cls")) or max(dim[0], dim[1])
            hmax = max(ALT_H.get(det.get("cls"), (dim[2],)))
            # 영역 안의 솟은 화소 중 자기 3차원 점이 검출 자리 둘레(반지름 + depth_slack)에 있는 것만: 물체 뒤로 보이는 배경을 뺀다.
            # depth_slack 은 단안 깊이의 물체별 오차(실측 최대 약 15 mm)와 경계의 번진 점 몫
            dxy = np.hypot(pm[:, 0] - det["mat"][0], pm[:, 1] - det["mat"][1])
            geo = expected_region(rec, det["mat"], (dim[0], dim[1], hmax), radius=rr)
            geos.append(geo)
            reg = geo & np.isfinite(H) & (H > h_thr) & (dxy < rr + depth_slack)
            regions.append(reg)
            dist = dxy / (rr + 10.0)
            take = reg & (dist < best)
            owner[take], best[take] = k, dist[take]
        # 가림: 이 검출의 예상 영역을 태블릿에 더 가까운 검출의 물체가 덮은 비율
        owner0 = owner.copy()
        cdist = [math.hypot(det["mat"][0] - rec["C"][0], det["mat"][1] - rec["C"][1]) for det in detections]
        for k, det in enumerate(detections):
            dim = dims.get(det.get("cls"))
            # 이 검출의 영역 안에서, 더 가까운 검출의 것으로 배정된 화소(실제 윤곽)의 비율
            by, cover = [], np.zeros(len(H), bool)
            for j in range(len(detections)):
                if j != k and cdist[j] < cdist[k]:
                    m = geos[k] & (owner0 == j)
                    if m.sum() >= 20:
                        cover |= m
                        by.append(detections[j].get("id", j))
            hidden = float(cover.sum()) / max(1, int(geos[k].sum()))
            idx = np.nonzero(owner == k)[0]
            if hidden >= hide_skip:                                   # 거의 다 가려짐: 남은 조각은 앞 물체의 가장자리일 수 있어 재지 않는다
                out.append({"id": det.get("id", k), "cls": det.get("cls"), "det_xy": [round(float(det["mat"][0]), 1), round(float(det["mat"][1]), 1)],
                            "pixels": int(len(idx)), "visible_ratio": round(1.0 - hidden, 2), "occluded_by": by,
                            "flags": ["다른 물체에 가려 태블릿에서 재지 못함 (%s)" % ", ".join(str(b) for b in by)]})
                owner[idx] = -2
                continue
            # 밑동이 가려졌으면(검출에 없는 물체 포함) 윤곽의 가장 아래는 바닥에 닿는 자리가 아니다 → 팔 카메라 검출 자리 + 반지름을 밑점으로 쓴다
            foot, who = foot_hidden(idx, k, owner0, mask, ww, hh) if len(idx) >= 30 else (0.0, [])
            base = None
            if foot >= foot_skip and dim is not None:
                nv = rec["C"][:2] - np.asarray(det["mat"], float)
                base = np.asarray(det["mat"], float) + nv / np.linalg.norm(nv) * dim[0]   # 공도 같다: 윤곽 아래 접선이 바닥과 만나는 자리가 중심보다 태블릿 쪽으로 약 반지름만큼 앞이다(08:31 탁구공 16 mm)
            o = _measure_pixels(rec, idx, core_ok, h_thr, 30, base=base) if len(idx) >= 30 else None
            if o is None:
                o = {"pixels": int(len(idx)), "flags": ["태블릿에서 보이지 않음"]}
            else:
                o["flags"] = []
                if base is not None:
                    names = [str(detections[j].get("id", j)) if j >= 0 else "검출에 없는 물체" for j in who[:2]]
                    o["base_from"], o["foot_hidden"], o["foot_hidden_by"] = "arm", round(foot, 2), names
                    o["flags"].append("밑동이 가려 팔 카메라 검출 자리를 밑점으로 씀 (%s)" % ", ".join(names))
                o["visible_ratio"] = round(1.0 - hidden, 2)
                if by:
                    o["occluded_by"] = by
                    if hidden >= 0.15:
                        o["flags"].append("일부 가려짐 (%s, %.0f %%): 치수가 작게 나올 수 있음" % (", ".join(str(b) for b in by), hidden * 100))
                if dim is not None:
                    hs = [v for v in (o["height_depth_mm"], o["height_outline_mm"]) if v is not None]
                    alts = ALT_H.get(det.get("cls"), (dim[2],))
                    # 두 높이 중 기준(놓임새가 여럿이면 그중 하나)에 가까운 쪽. 어느 쪽이 맞는지는 모양에 따라 다르다
                    pair = min(((v, a) for v in hs for a in alts), key=lambda q: abs(q[0] - q[1])) if hs else None
                    hbest = pair[0] if pair else None
                    dim = (dim[0], dim[1], pair[1] if pair else dim[2])
                    o["expected"] = {"height_mm": dim[2], "width_low_mm": 2 * dim[0], "width_top_mm": 2 * dim[1]}
                    o["delta"] = {"height_mm": None if hbest is None else round(hbest - dim[2], 1),
                                  "width_low_mm": None if o["width_mm"]["low"] is None else round(o["width_mm"]["low"] - 2 * dim[0], 1)}
                    lim = lambda ref: max(tol[0], tol[1] * ref)
                    if hbest is not None and abs(hbest - dim[2]) > lim(dim[2]) and hidden < 0.15:
                        o["flags"].append("높이가 기준과 다름 (%+.0f mm)" % (hbest - dim[2]))
                    wl = o["width_mm"]["low"]
                    wref = min(ALT_W.get(det.get("cls"), (2 * dim[0],)), key=lambda a: abs(a - wl)) if wl is not None else None
                    if wl is not None:
                        o["expected"]["width_low_mm"], o["delta"]["width_low_mm"] = wref, round(wl - wref, 1)
                    if wl is not None and abs(wl - wref) > lim(wref) and hidden < 0.15:
                        o["flags"].append("폭이 기준과 다름 (%+.0f mm)" % (wl - wref))
                    c = o["center_xy"]
                    o["center_offset_mm"] = round(math.hypot(c[0] - det["mat"][0], c[1] - det["mat"][1]), 1)
                    if o["center_offset_mm"] > pos_tol and hidden < 0.15:
                        o["flags"].append("위치가 팔 카메라 검출과 다름 (%.0f mm)" % o["center_offset_mm"])
            o.update(id=det.get("id", k), cls=det.get("cls"), det_xy=[round(float(det["mat"][0]), 1), round(float(det["mat"][1]), 1)])
            out.append(o)
    # 남은 덩어리 (검출이 없으면 전부)
    rest = mask & (owner < 0)
    n, lab = cv2.connectedComponents(rest.reshape(hh, ww).astype(np.uint8), connectivity=8)
    lab = lab.reshape(-1)
    extra = []
    for i in range(1, n):
        idx = np.nonzero(lab == i)[0]
        if len(idx) < min_px:
            continue
        o = _measure_pixels(rec, idx, core_ok, h_thr, min_px)
        # 깊이 점 높이로 거른다: 윤곽 높이는 얇은 조각(물체 옆의 번진 화소)에서 크게 부풀 수 있다
        if o is None or (o["height_depth_mm"] or 0.0) < min_h:
            continue
        o.update(cls=None, flags=["검출에 없음 (팔이거나 팔 카메라가 못 본 물체)"] if detections else [])
        extra.append((o, idx))
    extra.sort(key=lambda q: q[0]["base_xy"][0])
    for k, (o, idx) in enumerate(extra):
        o["id"] = ("unassigned_%d" % k) if detections else k
        owner[idx] = len(detections or []) + k                        # 목록(out + extra)에서의 순서와 같게
    extra = [q[0] for q in extra]
    return out + extra, owner.reshape(hh, ww), mask.reshape(hh, ww)


def wall_lean(rec, o, idx, core_ok, dims=None):
    """물체 하나의 태블릿 쪽 면이 높이에 따라 앞뒤로 밀리는 정도. (q0, m, m_t, h, n) 또는 None.
    q = 밑점에서 태블릿 쪽으로 잰 수평 거리(mm). 면 가운데 띠의 점에 q = q0 + m z 를 맞춘다. m_t 는 품목 모양이 원래 갖는 기울기(위로 벌어지는 컵)."""
    pm, C = rec["pm"], rec["C"]
    B = np.asarray(o["base_xy"], float)
    n = C[:2] - B
    n /= np.linalg.norm(n)
    perp = np.array([-n[1], n[0]])
    h = o.get("height_depth_mm") or o.get("height_outline_mm")
    if not h or h < 15.0:
        return None
    ci = idx[core_ok[idx]]
    P = pm[ci]
    q, u, z = (P[:, :2] - B).dot(n), (P[:, :2] - B).dot(perp), P[:, 2]
    w = (o.get("width_mm") or {}).get("low") or 20.0
    dim = (dims or DIMS).get(o.get("cls"))
    hi = 0.55 if dim and dim[1] < dim[0] else 0.8                     # 위가 좁아지는 품목(병 목)은 몸통만 쓴다
    if o.get("base_from") == "arm":                                    # 밑동이 가려진 물체: 아래쪽에는 가린 물체의 화소가 섞이므로 위쪽 띠의 자리만 본다(기울기는 맞추지 않음)
        m_t = (dim[1] - dim[0]) / float(dim[2]) if dim and dim[1] > dim[0] else 0.0
        band = np.isfinite(q) & (z > 0.45 * h) & (z < 0.7 * h) & (np.abs(u - np.median(u[z > 0.45 * h]) if (z > 0.45 * h).any() else u) < max(4.0, 0.3 * w))
        if band.sum() < 30:
            return None
        return float(np.median(q[band] - m_t * z[band])), m_t, m_t, float(h), n
    band = np.isfinite(q) & (z > 0.15 * h) & (z < hi * h) & (np.abs(u - np.median(u)) < max(4.0, 0.3 * w))
    if band.sum() < 30:
        return None
    m, q0, _ = robust_affine(z[band], q[band])
    m_t = (dim[1] - dim[0]) / float(dim[2]) if dim and dim[1] > dim[0] else 0.0
    return float(q0), float(m), float(m_t), float(h), n


def wall_curve(rec, o, idx, core_ok, dims=None, min_h=50.0):
    """면이 높이에 따라 휘는 모양 q = q0 + m z + c z² 의 (q0, m, c, h). 맞출 수 없거나 맞지 않는 물체면 None.
    단안 깊이는 바닥에서 멀수록 틀어져 면이 직선으로 기울기보다 위쪽에서 더 꺾인다(기준 탑 실측: 60 mm 아래 ±2.5, 꼭대기 -7 ~ +11 mm).
    옆면이 곧게 서지 않은 품목(병 목, 벌어지는 컵), 낮은 물체(min_h 미만), 밑동이 가려진 물체는 직선만 쓴다."""
    dim = (dims or DIMS).get(o.get("cls"))
    h = o.get("height_depth_mm") or o.get("height_outline_mm")
    if not h or h < min_h or o.get("base_from") == "arm" or (dim and dim[1] != dim[0]):
        return None                                                    # 옆면이 곧게 선 품목만: 벌어지는 컵은 2차식이 안쪽·테두리 점에 끌려 불안정했다(04:08 장면)
    pm, C = rec["pm"], rec["C"]
    B = np.asarray(o["base_xy"], float)
    n = C[:2] - B
    n /= np.linalg.norm(n)
    perp = np.array([-n[1], n[0]])
    P = pm[idx[core_ok[idx]]]
    q, u, z = (P[:, :2] - B).dot(n), (P[:, :2] - B).dot(perp), P[:, 2]
    w = (o.get("width_mm") or {}).get("low") or 20.0
    band = np.isfinite(q) & (z > 0.08 * h) & (z < 0.93 * h) & (np.abs(u - np.median(u)) < max(4.0, 0.3 * w))
    if band.sum() < 60:
        return None
    zb, qb = z[band], q[band]
    keep = np.ones(len(zb), bool)
    for _ in range(4):                                                # 벗어난 점(윗면·경계의 번진 점)을 빼 가며 2차식
        co = np.polyfit(zb[keep], qb[keep], 2)
        r = qb - np.polyval(co, zb)
        sd = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-6
        keep = np.abs(r) < 2.5 * sd
        if keep.sum() < 40:
            return None
    return float(co[2]), float(co[1]), float(co[0]), float(h)


def upright(rec, objs, owner, mode="vertical", dims=None, edge=0.02, pos_tol=12.0, max_shift=35.0, max_tilt=25.0, curve=True, max_bend=15.0):
    """물체마다 태블릿 쪽 면을 세운 점군(pm 사본)과 물체별 기록. 측정값(measure)은 바꾸지 않는다.

    단안 깊이는 바닥에만 눈금을 맞췄으므로 물체 면이 태블릿 시선 방향으로 밀려 기울어 보인다. 점을 자기 시선을 따라 옮겨 고친다(옮김량은 높이에 비례, 밑점은 그대로).
      mode "vertical": 면이 밑점 위로 품목 모양대로 서 있다고 본다(컵은 위로 벌어짐, 나머지는 수직).
      mode "arm":      꼭대기에서 면이 팔 카메라 검출 자리(det_xy) + 품목 반지름에 오게 한다. 두 카메라의 위치 차이가 pos_tol 을 넘거나 검출이 없으면 vertical 로 한다.
    curve: 높이 50 mm 넘고 위가 좁아지지 않는 물체는 직선 대신 2차 곡선으로 맞춰 위쪽에서 꺾이는 것까지 편다(휨 1~max_bend mm 일 때만).
    실제로 기운 물체도 세워지므로 형상 확인용이다. 둥근 품목(ROUND), 검출에 없는 덩어리, 기울기가 max_tilt 를 넘는 물체는 그대로 둔다."""
    ww, hh, pm, dm, C = rec["ww"], rec["hh"], rec["pm"], rec["dm"], rec["C"]
    core_ok = ~edge_mask(rec["z"], hh, ww, edge) if edge > 0 else np.ones(len(pm), bool)
    own = owner.reshape(-1)
    out, info = pm.copy(), []
    dims = dims or DIMS
    for k, o in enumerate(objs):
        if "base_xy" not in o:
            continue
        if not o.get("cls"):                                          # 검출에 없는 덩어리(팔 등)는 모양을 모르므로 그대로 둔다
            info.append({"id": o.get("id"), "mode": "none", "note": "검출에 없는 덩어리라 세우지 않음"})
            continue
        if o.get("cls") in ROUND:
            info.append({"id": o.get("id"), "mode": "none", "note": "둥근 품목이라 세우지 않음"})
            continue
        idx = np.nonzero(own == k)[0]
        fit = wall_lean(rec, o, idx, core_ok, dims) if len(idx) else None
        if fit is None:
            info.append({"id": o.get("id"), "mode": "none", "note": "면의 점이 모자라 세우지 않음"})
            continue
        q0, m, m_t, h, n = fit
        tilt = float(np.degrees(np.arctan(m - m_t)))
        anchor = -q0 if o.get("base_from") == "arm" else 0.0          # 밑동이 가려진 물체: 면 전체를 팔 카메라 기준 밑점으로 옮긴다
        if abs(anchor) > 3 * max_shift:
            info.append({"id": o.get("id"), "mode": "none", "note": "팔 카메라 자리와 깊이 차이 %.0f mm 가 너무 커서 옮기지 않음" % anchor})
            continue
        if abs(tilt) > max_tilt and anchor != 0.0:
            m, tilt = m_t, 0.0                                        # 기울기는 믿지 못하니 자리만 옮긴다
        if abs(tilt) > max_tilt:                                      # 단안 깊이의 밀림은 실측 15° 안. 이보다 크면 다른 물체가 섞였거나(앞을 가린 미검출 물체) 실제로 누운 것
            info.append({"id": o.get("id"), "mode": "none", "tilt_before_deg": round(tilt, 1),
                         "note": "면의 기울기 %.0f° 가 커서 세우지 않음 (앞을 가린 물체가 섞였거나 누운 물체)" % tilt})
            continue
        top = (m_t - m) * h                                           # 꼭대기에서 옮길 수평 거리 (태블릿 쪽 +)
        used = "vertical"
        cv_fit = wall_curve(rec, o, idx, core_ok, dims) if (curve and anchor == 0.0 and mode != "arm") else None
        bend = 0.0
        if cv_fit is not None:
            _, m2, c2, _ = cv_fit
            bend = c2 * h * h / 4.0                                   # 휨: 곡선이 밑과 꼭대기를 잇는 직선에서 가장 벗어나는 거리
            if 1.0 <= abs(bend) <= max_bend and abs(np.degrees(np.arctan(m2 + c2 * h - m_t))) <= max_tilt:
                top = (m_t - m2) * h - c2 * h * h
            else:
                cv_fit = None
        dim = dims.get(o.get("cls"))
        if mode == "arm" and o.get("det_xy") and dim and (o.get("center_offset_mm") or 0.0) <= pos_tol:
            top += (np.asarray(o["det_xy"], float) - np.asarray(o["base_xy"], float)).dot(n) + dim[0] - q0
            used = "arm"
        note = ""
        if abs(top) > max_shift:
            top, note = float(np.sign(top) * max_shift), "옮김량이 커서 %d mm 로 제한" % max_shift
        den = dm[idx, :2].dot(n)
        tfrac = np.clip(pm[idx, 2] / h, 0.0, 1.15)
        prof = top * tfrac                                            # 높이별로 옮길 수평 거리
        if cv_fit is not None and abs(top) <= max_shift:
            zc = np.clip(pm[idx, 2], 0.0, 1.05 * h)
            prof = (m_t - cv_fit[1]) * zc - cv_fit[2] * zc * zc
        dz = np.where(np.abs(den) > 1e-6, (anchor + prof) / np.where(np.abs(den) > 1e-6, den, 1.0), 0.0)
        good = np.isfinite(dz) & np.isfinite(pm[idx, 2])
        out[idx[good]] = pm[idx[good]] + dm[idx[good]] * dz[good, None]
        rec2 = dict(rec, pm=out)
        after = wall_lean(rec2, o, idx, core_ok, dims)
        cv_after = wall_curve(rec2, o, idx, core_ok, dims) if cv_fit is not None else None
        ci = idx[core_ok[idx]]
        r1 = lambda x: round(float(x), 1)
        info.append({"id": o.get("id"), "mode": used if anchor == 0.0 else "anchor", "anchor_shift_mm": r1(anchor), "lean_before_mm": r1((m - m_t) * h), "tilt_before_deg": r1(np.degrees(np.arctan(m - m_t))),
                     "shift_top_mm": r1(top), "lean_after_mm": None if after is None else r1((after[1] - after[2]) * h),
                     "height_before_mm": o.get("height_depth_mm"), "height_after_mm": r1(np.percentile(out[ci, 2], 99)) if len(ci) >= 20 else None, "note": note,
                     "curve": cv_fit is not None, "bend_before_mm": r1(bend) if cv_fit is not None else None,
                     "bend_after_mm": None if cv_after is None else r1(cv_after[2] * h * h / 4.0)})
    return out, info


def draw_objects(img, rec, objs, owner):
    """원본 사진 위에 물체별 윤곽과 이름·치수를 그린 그림 (작업 해상도). owner 는 measure 가 준 화소 → 물체 번호."""
    ww, hh = rec["ww"], rec["hh"]
    vis = cv2.resize(img, (ww, hh), interpolation=cv2.INTER_AREA)
    for k, o in enumerate(objs):
        if "bbox_px" not in o:
            continue
        col = (0, 255, 255) if o.get("cls") else (255, 0, 255)             # 검출과 맞춘 물체 노랑, 검출에 없는 덩어리 자홍
        found = cv2.findContours((owner == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, found[-2], -1, col, 1)
        x0, y0 = o["bbox_px"][0], o["bbox_px"][1]
        w = o["width_mm"]["mid"] or o["width_mm"]["low"] or 0
        txt = "%s h%.0f/%.0f w%.0f%s" % (o["id"], o["height_depth_mm"] or 0, o["height_outline_mm"], w, " !" if o.get("flags") and o.get("cls") else "")
        cv2.putText(vis, txt, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(vis, txt, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return vis
