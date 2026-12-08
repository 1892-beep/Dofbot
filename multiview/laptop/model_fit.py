#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""품목 모델 맞춤: 품목마다 정해진 도형(상자·회전체·공)을 태블릿 윤곽과 팔 스캔 점군에 맞춰 자리와 방향을 구한다. numpy·cv2 만 (Python 3.6).

깊이를 재는 대신 "이 품목은 이 모양"이라는 지식을 쓴다. 맞춘 도형은 안 보이는 뒷면까지 채워진 형상이다.
  - 태블릿 윤곽(솟은 화소 mask): 좌우 위치·겉보기 크기(= 거리)·방향을 잡는다. 단안 깊이의 밀림·휨과 무관하다.
  - 팔 스캔 점군(있으면): 태블릿 시선 방향의 자리를 잡아 준다(윤곽만으로는 폭 1 화소가 거리 약 6 mm).
  - 치수는 품목 값 고정. 실제 모양이 다르면(찌그러진 공, 구겨진 컵) 겹침(IoU)이 낮게 나온다.

fit_objects(rec, objs, owner, mask, arm_pts=None) → 물체별 {"id", "cls", "variant", "center_xy", "yaw_deg", "iou", "arm_dist_mm", "tablet_dist_mm",
  "offset_from_det_mm", "size_mm", "flags"} 와 표면 점(매트 mm) 목록.
"""
from __future__ import print_function
import math

import cv2
import numpy as np

import depth_geom as G

# 품목 도형. box: (X 길이, Y 길이, 높이) / rev: 회전체의 옆모습 [(높이, 반지름), …] / sphere: 반지름. 여러 개면 놓임새 후보.
SHAPES = {
    "wood_cube": [("세움", "box", (30.0, 30.0, 30.0))],
    "ref_tower": [("세움", "box", (30.0, 30.0, 120.0))],
    "eraser": [("눕힘", "box", (60.0, 19.5, 11.0)), ("옆으로 세움", "box", (60.0, 11.0, 19.5)), ("끝으로 세움", "box", (19.5, 11.0, 60.0))],
    "battery": [("세움", "rev", [(0.0, 7.0), (47.0, 7.0), (47.0, 2.5), (49.0, 2.5)])],
    "paper_cup": [("세움", "rev", [(0.0, 25.5), (71.0, 36.0)])],
    "vita500": [("세움", "rev", [(0.0, 21.5), (82.0, 21.5), (104.0, 13.0), (140.0, 13.0)])],   # 몸통·어깨·목(뚜껑 포함)의 근사
    "pingpong_ball": [("공", "sphere", 19.5)],
}


def _ring(z, r, n=20):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1)


def parts_of(kind, dim):
    """볼록한 조각들의 꼭짓점 (물체 좌표: 바닥 가운데가 원점, z 위). 윤곽은 조각마다 볼록 껍질을 칠해 만든다."""
    if kind == "box":
        lx, ly, lz = dim
        return [np.array([[sx * lx / 2, sy * ly / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, lz)])]
    if kind == "sphere":
        out = [_ring(dim + dim * math.sin(t), dim * math.cos(t)) for t in np.linspace(-1.4, 1.4, 9)]
        return [np.concatenate(out)]
    return [np.concatenate([_ring(z0, r0), _ring(z1, r1)]) for (z0, r0), (z1, r1) in zip(dim[:-1], dim[1:]) if z1 > z0]


def surface_of(kind, dim, step=3.0):
    """표면 위의 점 (물체 좌표). 뷰어 표시와 점군까지의 거리 계산용."""
    pts = []
    if kind == "box":
        lx, ly, lz = dim
        gx, gy, gz = [np.linspace(-l / 2, l / 2, max(2, int(round(l / step)) + 1)) for l in (lx, ly)] + [np.linspace(0, lz, max(2, int(round(lz / step)) + 1))]
        for s in (-1, 1):
            a, b = np.meshgrid(gy, gz)
            pts.append(np.stack([np.full(a.size, s * lx / 2), a.ravel(), b.ravel()], 1))
            a, b = np.meshgrid(gx, gz)
            pts.append(np.stack([a.ravel(), np.full(a.size, s * ly / 2), b.ravel()], 1))
        a, b = np.meshgrid(gx, gy)
        pts.append(np.stack([a.ravel(), b.ravel(), np.full(a.size, lz)], 1))
    elif kind == "sphere":
        n = int(4 * math.pi * dim * dim / (step * step))
        i = np.arange(n) + 0.5
        ph, th = np.arccos(1 - 2 * i / n), math.pi * (1 + 5 ** 0.5) * i
        pts.append(np.stack([dim * np.sin(ph) * np.cos(th), dim * np.sin(ph) * np.sin(th), dim + dim * np.cos(ph)], 1))
    else:
        for (z0, r0), (z1, r1) in zip(dim[:-1], dim[1:]):
            length = math.hypot(z1 - z0, r1 - r0)
            for f in np.linspace(0, 1, max(2, int(round(length / step)) + 1)):
                r = r0 + (r1 - r0) * f
                if r > 0.5:
                    pts.append(_ring(z0 + (z1 - z0) * f, r, max(8, int(round(2 * math.pi * r / step)))))
        zt, rt = dim[-1]
        for r in np.arange(step, rt, step):                             # 윗면
            pts.append(_ring(zt, r, max(6, int(round(2 * math.pi * r / step)))))
    return np.concatenate(pts)


def place(pts, x, y, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c, pts[:, 2]], 1)


def _nearest(a, b):
    """a 의 점마다 b 에서 가장 가까운 점까지의 거리"""
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(2)
    return np.sqrt(d.min(1))


def fit_one(rec, obs, ignore, shapes, center0, arm_pts=None, w_arm=0.3, span=24.0, w_prior=0.1):
    """윤곽 mask(obs)와 팔 점군에 가장 잘 맞는 (놓임새, x, y, yaw). ignore = 다른 물체가 차지해 비교에서 빼는 화소."""
    hh, ww = rec["hh"], rec["ww"]
    ys, xs = np.nonzero(obs)
    if len(xs) < 30:
        return None
    pad = 40
    x0, x1, y0, y1 = max(0, xs.min() - pad), min(ww, xs.max() + pad), max(0, ys.min() - pad), min(hh, ys.max() + pad)
    ob, ig = obs[y0:y1, x0:x1], ignore[y0:y1, x0:x1]
    ob_v = ob & ~ig
    C = rec["C"]
    v = np.asarray(center0, float) - C[:2]
    v /= np.linalg.norm(v)                                              # 태블릿에서 멀어지는 방향
    lat = np.array([-v[1], v[0]])
    off = np.array([x0, y0], float)
    c0 = np.asarray(center0, float)

    def score(parts, surf, x, y, yaw):
        m = np.zeros(ob.shape, np.uint8)
        for p in parts:
            uv = G.project(rec, place(p, x, y, yaw)) - off
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
        m = (m > 0) & ~ig
        inter, union = float((m & ob_v).sum()), float((m | ob_v).sum())
        iou = inter / union if union > 0 else 0.0
        da = None
        if arm_pts is not None and len(arm_pts) >= 20:
            da = float(np.mean(np.minimum(_nearest(arm_pts, place(surf, x, y, yaw)), 12.0)))
        if da is not None:
            return (1.0 - iou) + w_arm * da / 12.0, iou, da
        # 팔 점군이 없으면 시선 방향 자리는 윤곽 크기뿐이라 약하다(윤곽이 1 화소 깎이면 약 10 mm 멀어짐, 04:27 장면 8~13 mm) → 바닥 접점에서 구한 중심 쪽으로 약하게 당긴다
        return (1.0 - iou) + w_prior * min(abs(float((np.array([x, y]) - c0).dot(v))), 24.0) / 12.0, iou, None

    best = None
    for name, kind, dim in shapes:
        parts, surf = parts_of(kind, dim), surface_of(kind, dim, 5.0)
        if kind == "box":
            yaws = list(range(0, 90 if abs(dim[0] - dim[1]) < 1e-6 else 180, 15))
        else:
            yaws = [0]
        cur = None
        for dv in np.arange(-span, span + 1, 6.0):                      # 거친 격자
            for dl in np.arange(-9.0, 9.1, 4.5):
                for yaw in yaws:
                    x, y = np.asarray(center0, float) + v * dv + lat * dl
                    s = score(parts, surf, x, y, yaw)
                    if cur is None or s[0] < cur[0][0]:
                        cur = (s, x, y, yaw)
        for st, sy in ((3.0, 5.0), (1.0, 2.0)):                          # 좁혀 가며 다시
            (s, bx, by, byaw) = cur
            for dv in (-2 * st, -st, 0.0, st, 2 * st):
                for dl in (-st, 0.0, st):
                    for dyaw in ((-2 * sy, -sy, 0.0, sy, 2 * sy) if kind == "box" else (0.0,)):
                        x, y = np.array([bx, by]) + v * dv + lat * dl
                        s2 = score(parts, surf, x, y, byaw + dyaw)
                        if s2[0] < cur[0][0]:
                            cur = (s2, x, y, byaw + dyaw)
        if best is None or cur[0][0] < best[1][0][0]:
            best = ((name, kind, dim), cur)
    (name, kind, dim), ((cost, iou, da), x, y, yaw) = best
    return {"variant": name, "kind": kind, "dim": dim, "x": float(x), "y": float(y), "yaw": float(yaw), "iou": float(iou), "arm_mean_mm": da, "cost": float(cost)}


def fit_objects(rec, objs, owner, mask, arm_pts=None, edge=0.02, min_iou=0.75):
    """measure() 의 결과에서 품목이 있는 물체마다 모델을 맞춘다. (물체별 기록 목록, 표면 점 목록[(N,3) 매트 mm])"""
    hh, ww, pm = rec["hh"], rec["ww"], rec["pm"]
    own = owner.reshape(-1)
    core_ok = ~G.edge_mask(rec["z"], hh, ww, edge)
    out, surfs = [], []
    for k, o in enumerate(objs):
        shapes = SHAPES.get(o.get("cls"))
        if not shapes or not (o.get("det_xy") or o.get("center_xy")):
            continue
        if "base_xy" not in o:
            out.append({"id": o.get("id"), "cls": o.get("cls"), "fitted": False, "flags": ["태블릿에서 재지 못해 모델을 맞추지 않음"]})
            continue
        # 윤곽: 이 물체의 화소 + 붙어 있는 주인 없는 솟은 화소(품목 영역 밖으로 나간 부분). 다른 물체의 화소는 비교에서 뺀다
        mine = (own == k).reshape(hh, ww)
        free = (mask.reshape(-1) & (own == -1)).reshape(hh, ww)
        n, lab = cv2.connectedComponents((mine | free).astype(np.uint8), connectivity=8)
        keep = np.unique(lab[mine])
        obs = np.isin(lab, keep[keep > 0])
        ignore = ((own >= 0) & (own != k)).reshape(hh, ww) | (own == -2).reshape(hh, ww)
        c0 = o.get("det_xy") if (o.get("base_from") == "arm" or not o.get("center_xy")) else o["center_xy"]
        ap = None
        hmax = max(s[2][2] if s[1] == "box" else (2 * s[2] if s[1] == "sphere" else s[2][-1][0]) for s in shapes)
        if arm_pts is not None:
            m = (np.hypot(arm_pts[:, 0] - c0[0], arm_pts[:, 1] - c0[1]) < 50.0) & (arm_pts[:, 2] > 8.0) & (arm_pts[:, 2] < hmax + 12.0)
            ap = arm_pts[m]
            if len(ap) > 300:
                ap = ap[np.random.RandomState(0).choice(len(ap), 300, replace=False)]
        f = fit_one(rec, obs, ignore, shapes, c0, ap)
        if f is None:
            out.append({"id": o.get("id"), "cls": o.get("cls"), "fitted": False, "flags": ["윤곽 화소가 모자라 모델을 맞추지 않음"]})
            continue
        surf = place(surface_of(f["kind"], f["dim"], 2.5), f["x"], f["y"], f["yaw"])
        ci = np.nonzero((own == k) & core_ok & np.isfinite(pm).all(1))[0]
        if len(ci) > 400:
            ci = ci[np.random.RandomState(0).choice(len(ci), 400, replace=False)]
        tab_d = float(np.median(_nearest(pm[ci], surf))) if len(ci) >= 20 else None
        arm_d = float(np.median(_nearest(ap, surf))) if ap is not None and len(ap) >= 20 else None
        kind, dim = f["kind"], f["dim"]
        size = list(dim) if kind == "box" else ([2 * dim, 2 * dim, 2 * dim] if kind == "sphere" else [2 * dim[0][1], 2 * dim[-1][1], dim[-1][0]])
        r1 = lambda x: None if x is None else round(float(x), 1)
        rec_o = {"id": o.get("id"), "cls": o.get("cls"), "fitted": True, "variant": f["variant"], "kind": kind, "size_mm": [r1(s) for s in size],
                 "center_xy": [r1(f["x"]), r1(f["y"])], "yaw_deg": r1(f["yaw"]) if kind == "box" else None, "iou": round(f["iou"], 3),
                 "arm_points": 0 if ap is None else int(len(ap)), "arm_dist_mm": r1(arm_d), "tablet_dist_mm": r1(tab_d),
                 "offset_from_det_mm": r1(math.hypot(f["x"] - o["det_xy"][0], f["y"] - o["det_xy"][1])) if o.get("det_xy") else None, "flags": []}
        if arm_d is not None and arm_d > 10.0:
            rec_o["flags"].append("팔 점군과 덜 맞음 (중앙값 %.0f mm)" % arm_d)
        if f["iou"] < min_iou:
            rec_o["flags"].append("윤곽이 품목 모델과 덜 맞음 (겹침 %.0f %%): 모양이 다르거나 가려짐" % (f["iou"] * 100))
        out.append(rec_o)
        surfs.append(surf)
    return out, surfs
