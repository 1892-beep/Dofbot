# -*- coding: utf-8 -*-
"""누운 병(비타500) 찾기: 검출 박스 안의 영상으로 병이 누웠는지, 어느 방향인지, 몸통 가운데가 어디인지 구한다. Python 3.6 호환.

YOLO 박스만으로는 병이 놓인 방향을 알 수 없다. 그래서
  1) 화면 전체의 바탕색(매트)과 다른 픽셀을 병으로 보고, 박스 안에서 가장 큰 덩어리를 고른다.
  2) 덩어리 윤곽을 병 축 높이(반지름)의 평면에 투영해 매트 mm 좌표로 바꾸고, 가장 좁게 감싸는 직사각형의 긴 변을 병 축으로 본다.
  3) 긴 변이 병 길이쯤이면 누운 병이다. 선 병은 카메라에서 멀어지는 방향으로 훨씬 길게(약 250 mm 이상) 투영된다.
  4) 축의 양 끝 중 폭이 좁은 쪽이 병목이다. 바닥 끝에서 body_mm 만큼 들어간 점(몸통 가운데)을 집는 점으로 한다.

판정할 수 없는 경우(덩어리가 화면 가장자리에 걸렸는데 보이는 길이만으로는 선 병과 구분이 안 될 때 등)는 None 을 돌려주고,
호출한 쪽은 지금까지처럼 선 병으로 다룬다.
"""
from __future__ import print_function
import math

import cv2
import numpy as np

DEFAULT = {
    "enable": True,
    "z": 18, "close": 113, "safe": 100, "drop": 70, "speed": 1.0,   # 집기 값 (몸통 Ø45 를 위에서 가로로 잡는다)
    "roll_sign": 1,          # 손목이 반대로 돌면 -1
    "body_mm": 48,           # 병 바닥 끝에서 집는 점까지 (몸통 가운데)
    "length_mm": 141, "radius_mm": 22.5,
    "len_min_mm": 95, "len_max_mm": 185,     # 축 평면에 투영한 길이가 이 사이면 누운 병
    "width_max_mm": 85, "width_min_mm": 38,
    "len_cut_min_mm": 80,    # 화면 가장자리에 걸린 병은 보이는 길이가 이만큼은 되어야 판정한다
    "color_thr": 20.0,       # 바탕색과의 색 차이 (Lab 의 a, b)
    "dark_thr": 40.0,        # 바탕색보다 이만큼 넘게 어둡고
    "dark_sat": 100,         #   채도(HSV S, 0~255)가 이보다 높으면 병 (갈색 유리). 검은 마커·그림자는 채도가 낮다
}


def _mask(frame, box, thr, dark, sat):
    """박스(조금 넓힘) 안에서 바탕색과 다른 가장 큰 덩어리. 반환: (마스크, (x0, y0)) 또는 None.
    색 변환은 박스 영역과 8칸마다 뽑은 화면에만 한다 (전체 화면을 병마다 변환하면 화면이 끊겼다)."""
    h, w = frame.shape[:2]
    bg = np.median(cv2.cvtColor(np.ascontiguousarray(frame[::8, ::8]), cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0).astype(np.float32)
    pad = 4
    x0, y0 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    x1, y1 = min(w, int(box[2]) + pad + 1), min(h, int(box[3]) + pad + 1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    roi = np.ascontiguousarray(frame[y0:y1, x0:x1])
    d = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32) - bg
    # 병 = 바탕보다 훨씬 어둡거나(갈색 유리) 색이 진한(주황 라벨·뚜껑) 픽셀. 흰 물체(컵, 탁구공)와 옅은 그림자는 빠진다
    # 어두운 픽셀은 채도도 높아야 한다: 갈색 유리는 어두워도 채도가 높고(실물 HSV S 160~250), 매트에 인쇄된 검은 마커는
    # 무채색(S 40~70)이다. 마커가 병에 붙어 한 덩어리가 되면 폭이 넓어져 판정에서 빠졌다 (2026-11-24 실물).
    sat_img = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]
    m = (((d[:, :, 0] < -dark) & (sat_img > sat)) | (d[:, :, 1] ** 2 + d[:, :, 2] ** 2 > thr * thr)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)                       # 라벨의 흰 부분 같은 구멍 메우기
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab_img, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < 0.12 * (box[2] - box[0]) * (box[3] - box[1]):
        return None
    return (lab_img == best), (x0, y0)


def _to_px(mapper, X, Y, z):
    uv, _ = cv2.projectPoints(np.array([[[X, Y, z]]], float), mapper.rvec, mapper.tvec, mapper.K, mapper.dist)
    return float(uv[0, 0, 0]), float(uv[0, 0, 1])


def _cam_xy(mapper):
    """카메라 바로 아래 점의 매트 좌표"""
    R, _ = cv2.Rodrigues(np.array(mapper.rvec, float))
    c = -R.T.dot(np.array(mapper.tvec, float).reshape(3))
    return float(c[0]), float(c[1])


def find(frame, box, mapper, cfg=None, dbg=None):
    """누운 병이면 dict, 아니거나 판정할 수 없으면 None.
    반환 dict: center (집는 점, 매트 X, Y mm), axis_deg (매트 좌표에서 병 축 방향, X 축 기준), length_mm, width_mm,
              neck (병목 끝 매트 좌표 또는 None), ends (축 양 끝 매트 좌표), ends_px (화면 표시용), why (설명)"""
    c = dict(DEFAULT)
    c.update(cfg or {})
    if frame is None or not c["enable"]:
        return None
    got = _mask(frame, box, c["color_thr"], c["dark_thr"], c["dark_sat"])
    if got is None:
        return None
    m, (ox, oy) = got
    h, w = frame.shape[:2]
    ys, xs = np.nonzero(m)
    edge = dict(left=bool((xs + ox <= 1).any()), right=bool((xs + ox >= w - 2).any()),
                top=bool((ys + oy <= 1).any()), bottom=bool((ys + oy >= h - 2).any()))
    step = max(1, len(xs) // 800)
    px = np.c_[xs[::step] + ox, ys[::step] + oy].astype(np.float32)
    r = float(c["radius_mm"])
    mm = np.array(mapper.to_mm_many(px, r), np.float32).reshape(-1, 2)                # 병 축 높이의 평면에 투영
    (cx, cy), (s0, s1), ang = cv2.minAreaRect(mm.reshape(-1, 1, 2))
    if s0 < s1:
        s0, s1, ang = s1, s0, ang + 90.0
    length, width = float(s0), float(s1)
    a = math.radians(ang)
    ux, uy = math.cos(a), math.sin(a)
    t = (mm[:, 0] - cx) * ux + (mm[:, 1] - cy) * uy                   # 축 방향 좌표
    s = -(mm[:, 0] - cx) * uy + (mm[:, 1] - cy) * ux                  # 축에 수직인 좌표
    t0, t1 = float(t.min()), float(t.max())
    cut = any(edge.values())
    if dbg is not None:
        dbg.update(length=length, width=width, edge=[k for k in edge if edge[k]])
    if width > c["width_max_mm"] or length > c["len_max_mm"]:
        return None                                                    # 선 병(길게 투영됨)이거나 다른 물체와 붙은 덩어리
    if length < c["len_min_mm"] and not cut:
        return None
    if cut and length < c["len_cut_min_mm"]:
        return None                                                    # 보이는 부분이 너무 짧다
    if width < c["width_min_mm"]:
        return None                                                    # 화면 가장자리에 걸린 좁은 조각 (선 병의 일부일 수 있다)
    if cut:
        # 선 병도 화면 밖으로 잘리면 짧게 보인다. 선 병은 카메라 바로 아래 점에서 멀어지는 방향으로 투영되므로
        # 축이 그 방향(±25도)이고 어느 한 끝이 화면 가장자리에 걸렸으면 구분할 수 없다 -> 선 병으로 둔다.
        # (누운 병을 선 병으로 보면 못 집을 뿐이지만, 선 병을 누운 병으로 보면 집게가 병 위로 내려온다)
        cam = _cam_xy(mapper)
        rad = math.atan2(cy - cam[1], cx - cam[0])
        if abs(math.cos(a - rad)) > math.cos(math.radians(25)):
            for tt in (t0, t1):
                u, v = _to_px(mapper, cx + ux * tt, cy + uy * tt, r)
                if u <= 8 or u >= w - 9 or v <= 8 or v >= h - 9:
                    return None

    def half_width(lo, hi):
        sel = s[(t >= lo) & (t <= hi)]
        return float(np.percentile(sel, 95) - np.percentile(sel, 5)) if len(sel) >= 8 else None

    # 양 끝에서 12~40 mm 구간의 폭을 비교한다 (병목 쪽 Ø26~35, 바닥 쪽 몸통 Ø45). 맨 끝은 둥글거나 비스듬히 잘려 쓰지 않는다
    qa, qb = 12.0, min(40.0, (t1 - t0) * 0.33)
    w0, w1 = half_width(t0 + qa, t0 + qb), half_width(t1 - qb, t1 - qa)
    neck_sign = 0                                                      # +1: 병목이 t1 쪽, -1: t0 쪽
    if dbg is not None:
        dbg.update(w0=w0, w1=w1)
    if w0 and w1 and min(w0, w1) / max(w0, w1) < (0.72 if cut else 0.86):   # 잘린 병은 끝이 실제 끝이 아닐 수 있어 더 엄격히
        neck_sign = 1 if w1 < w0 else -1
    full, body = float(c["length_mm"]), float(c["body_mm"])
    e0, e1 = (cx + ux * t0, cy + uy * t0), (cx + ux * t1, cy + uy * t1)

    def end_cut(e):                                                    # 그 끝이 화면 가장자리에 걸렸는가
        u, v = _to_px(mapper, e[0], e[1], r)
        return u <= 6 or u >= w - 7 or v <= 6 or v >= h - 7

    why = "길이 %.0f mm, 폭 %.0f mm" % (length, width)
    if neck_sign == 0:
        tg = (t0 + t1) / 2.0                                           # 병목을 못 찾음 -> 보이는 길이의 가운데
        neck = None
        why += ", 병목 방향 모름(가운데를 집음)"
    else:
        base_t, neck_t = (t0, t1) if neck_sign > 0 else (t1, t0)
        neck = (cx + ux * neck_t, cy + uy * neck_t)
        base_e = (cx + ux * base_t, cy + uy * base_t)
        if cut and end_cut(base_e):
            tg = neck_t - neck_sign * (full - body)                    # 바닥 끝이 잘림 -> 병목 끝에서 잰다
            why += ", 바닥 끝이 화면 밖(병목에서 잼)"
        else:
            tg = base_t + neck_sign * body
    gx, gy = cx + ux * tg, cy + uy * tg
    ends_px = [_to_px(mapper, e[0], e[1], r) for e in (e0, e1)] + [_to_px(mapper, gx, gy, r)]
    return dict(center=(float(gx), float(gy)), axis_deg=float(ang) % 180.0, length_mm=length, width_mm=width,
                neck=neck, ends=(e0, e1), ends_px=ends_px, why=why)


def wrist_roll(center_base, axis_deg_mat, sign=1):
    """집는 점(로봇 좌표 x 정면, y 왼쪽)과 병 축 방향(매트 좌표) -> 손목 회전 roll (deg, -90 ~ 90).
    roll 0 에서 손가락은 팔 방향에 수직으로(옆으로) 닫히고, roll 90 에서 팔 방향으로 닫힌다(종이컵 테두리 집기).
    손가락이 병 축에 수직으로 닫히려면 roll = (팔 방향각 - 병 축 방향각). 기구학에서 q5 는 수직 아래를 볼 때 위에서 보아 시계 방향."""
    a = math.radians(axis_deg_mat)
    phi = math.degrees(math.atan2(-math.cos(a), math.sin(a)))          # 매트 (dX, dY) -> 로봇 (dY, -dX)
    alpha = math.degrees(math.atan2(center_base[1], center_base[0]))
    roll = sign * (alpha - phi)
    return (roll + 90.0) % 180.0 - 90.0
