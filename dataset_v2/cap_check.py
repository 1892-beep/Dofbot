#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""병(비타500) 박스 안에서 뚜껑 유무를 색·형태로 판정한다 (YOLO 와 별개의 2단계 판정).

YOLO 11클래스 모델은 vita500 / defect_cap 을 구분하지 못했다(2026-11-24, 병목이 보이는 병도 대부분 vita500).
뚜껑은 병목 끝의 작은 주황 고리이고 뚜껑 없는 병은 같은 자리가 어두운 유리라서, 병 박스 안에서
  1) 전경(주황 + 어두운 유리) 픽셀의 주축(PCA)을 구해 병의 길이 방향을 잡고,
  2) 길이 방향으로 잘라 폭을 재서 좁은 쪽(병목) 끝을 찾고,
  3) 병목 끝 몇 조각이 주황이면 'cap', 유리면 'open' 으로 본다. 끝이 화면 가장자리에 닿으면 'unknown'.
라벨(몸통의 주황)은 폭이 넓은 조각에 있으므로 뚜껑과 구분한다.

    python3 cap_check.py                      # 저장 데이터셋의 병 라벨 전체로 채점 (정답: vita500=cap, defect_cap=open, 잘린 병=unknown)
    python3 cap_check.py --save-fail DIR      # 틀린 것의 그림을 DIR 에 저장
    python3 cap_check.py --image a.jpg --box x0 y0 x1 y1   # 한 장 판정

코드에서: result = check_cap(frame_bgr, [x0, y0, x1, y1]) → dict(verdict='cap'|'open'|'unknown', reason, tip=(x, y), ...)
          apply(frame_bgr, objects) → 검출 목록의 vita500/defect_cap 을 판정대로 바꾼다 (pick_yolo.detect_all, yolo_check 가 씀)

저장 사진 채점(2026-11-24, 라벨 박스 기준): 뚜껑 유무를 아는 병 60개 중 35개 맞음, 1개 반대(S23_sc29 뚜껑이 어두워 안 잡힘), 24개 보류.
보류는 거의 한쪽 끝이 화면 밖인 병이다. 양 끝이 다 보이는 병은 35/36. 보류는 정상으로 간주한다(집어서 우측).
"""
from __future__ import print_function
import argparse
import os
import sys

import cv2
import numpy as np

# 색 기준 (2026-11-24 저장 사진 측정: 유리 H 11~15 S ~210 V 33~58, 뚜껑·라벨 주황 H 15~18 S 190~244 V 180~250)
ORANGE_H = (3, 30)
ORANGE_S, ORANGE_V = 100, 110
GLASS_V, GLASS_S = 120, 100   # 그림자(S 40~70)는 빼고 유리(S 150~215)만
MARGIN = 12          # 박스 바깥으로 넓혀 보는 픽셀 (라벨 박스가 뚜껑을 살짝 놓쳤을 때)
EDGE_PX = 4          # 병목 끝이 화면 가장자리에서 이 안이면 unknown
TIP_LEN = 10         # 끝에서 이 길이(px)까지의 폭을 잰다
CAP_LEN = 18         # 끝에서 이 길이(px)까지의 주황 비율로 뚜껑을 본다
NECK_RATIO = 0.65    # 끝 폭 / 몸통 폭이 이 이하여야 뚜껑 (라벨 끝은 넓다)
CAP_ORANGE = 0.78    # 끝 CAP_LEN 안 전경 픽셀의 주황 비율 하한. 빛이 비친 호박색 병목은 0.4~0.76 (2026-11-24 측정)
MIN_FG = 150         # 전경 픽셀 최소


def masks(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    orange = (h >= ORANGE_H[0]) & (h <= ORANGE_H[1]) & (s >= ORANGE_S) & (v >= ORANGE_V)
    glass = (v < GLASS_V) & (s >= GLASS_S) & ~orange
    return orange, glass


def check_cap(frame, box, margin=MARGIN):
    """frame: BGR 640x480, box: [x0, y0, x1, y1] 픽셀. 반환 dict(verdict, reason, tip, ...).

    병의 양 끝 중 한쪽이라도 주황 끝(뚜껑)이면 cap, 양 끝이 다 보이는데 주황 끝이 없으면 open,
    한쪽 끝이 화면 밖이고 보이는 끝이 좁고 어두우면(열린 병목) open, 그 밖에는 unknown.
    어느 쪽이 병목인지 폭으로 맞히는 방식은 둥근 바닥·그림자 때문에 믿을 수 없어서(2026-11-24) 쓰지 않는다.
    """
    H, W = frame.shape[:2]
    x0, y0 = int(max(0, box[0] - margin)), int(max(0, box[1] - margin))
    x1, y1 = int(min(W, box[2] + margin)), int(min(H, box[3] + margin))
    out = dict(verdict="unknown", reason="", tip=None, crop=(x0, y0, x1, y1), ends=[])
    if x1 - x0 < 10 or y1 - y0 < 10:
        out["reason"] = "박스 너무 작음"
        return out
    crop = frame[y0:y1, x0:x1]
    orange, glass = masks(crop)
    fg = (orange | glass).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n < 2:
        out["reason"] = "병 전경 없음"
        return out
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = int(np.argmax(areas)) + 1
    keep = lab == big
    for i in range(1, n):  # 라벨의 흰 부분에 끊긴 조각도 합친다 (큰 것의 30% 이상)
        if i != big and areas[i - 1] >= 0.3 * areas[big - 1]:
            keep |= lab == i
    ys, xs = np.nonzero(keep)
    if len(xs) < MIN_FG:
        out["reason"] = "병 전경 부족"
        return out
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    mean = pts.mean(axis=0)
    _w, v = np.linalg.eigh(np.cov((pts - mean).T))
    u = v[:, 1]
    nrm = np.array([-u[1], u[0]])
    t = (pts - mean) @ u
    q = (pts - mean) @ nrm
    is_or = orange[ys, xs]
    out["axis"] = (float(u[0]), float(u[1]))
    body_w = float(np.percentile(q, 97.5) - np.percentile(q, 2.5))
    ends = []
    for sign, t_end in ((1, t.min()), (-1, t.max())):
        d = (t - t_end) * sign                      # 끝에서 안쪽으로 거리
        tip = d <= TIP_LEN
        tip_pt = mean + u * t_end + nrm * float(np.median(q[tip]))
        tx, ty = float(tip_pt[0] + x0), float(tip_pt[1] + y0)
        visible = EDGE_PX < tx < W - 1 - EDGE_PX and EDGE_PX < ty < H - 1 - EDGE_PX
        band = d <= CAP_LEN
        o_frac = float(is_or[band].mean()) if band.sum() > 10 else 0.0
        tip_w = float(np.percentile(q[tip], 95) - np.percentile(q[tip], 5)) if tip.sum() > 5 else body_w
        ends.append(dict(tip=(tx, ty), visible=visible, orange=round(o_frac, 2), n=int(band.sum()),
                         tip_width=round(tip_w, 1), ratio=round(tip_w / max(1.0, body_w), 2)))
    out["ends"] = ends
    out["body_width"] = round(body_w, 1)
    length = float(t.max() - t.min())
    cap_ends = []
    for i, e in enumerate(ends):
        if not (e["visible"] and e["orange"] >= CAP_ORANGE and e["ratio"] <= NECK_RATIO and e["n"] >= 30):
            continue
        # 거의 세로로 선 병의 아래쪽 끝이 좁고 주황이면 원근으로 작아진 바닥 쪽 라벨이다 (세운 병의 뚜껑은 위쪽).
        # 카메라 쪽으로 누워 뚜껑이 아래쪽 끝에 오는 경우는 가까워서 넓게 보이므로 ratio 조건에 안 걸린다.
        other = ends[1 - i]
        if e["tip"][1] - other["tip"][1] > 0.8 * length:
            e["note"] = "아래쪽 끝 주황: 바닥 쪽 라벨로 봄"
            continue
        cap_ends.append(e)
    if cap_ends:
        e = max(cap_ends, key=lambda e: e["orange"])
        out.update(verdict="cap", reason="끝 주황 {:.0%} 폭 {:.2f}".format(e["orange"], e["ratio"]), tip=e["tip"])
        return out
    if all(e["visible"] for e in ends):
        e = min(ends, key=lambda e: e["ratio"])
        out.update(verdict="open", reason="양 끝 보임, 뚜껑 없음 (주황 {:.0%}/{:.0%} 폭 {:.2f}/{:.2f})".format(
            ends[0]["orange"], ends[1]["orange"], ends[0]["ratio"], ends[1]["ratio"]), tip=e["tip"])
        return out
    vis = [e for e in ends if e["visible"]]
    out["reason"] = "끝이 화면 밖 (보이는 끝 주황 {})".format(", ".join("%.0f%%" % (100 * e["orange"]) for e in vis) or "-")
    if vis:
        out["tip"] = vis[0]["tip"]
    return out


BOTTLE_CLASSES = ("vita500", "defect_cap")


def apply(frame, objects, classes=BOTTLE_CLASSES):
    """검출 결과(vision.decode 형식 dict 목록)의 병 클래스를 색 판정으로 덮어쓴다. 그 자리에서 바꾸고 같은 목록을 돌려준다.
    cap → vita500, open → defect_cap, unknown → vita500 + cap_unknown=True (정상으로 간주). 판정 내용은 o["cap"] 에 남긴다.
    YOLO 가 둘 중 무엇이라 했든 무시한다 (11클래스 모델은 둘을 못 가른다, 2026-11-24)."""
    for o in objects:
        if o.get("class") not in classes:
            continue
        res = check_cap(frame, o["box"])
        o["cap"] = dict(verdict=res["verdict"], reason=res["reason"], tip=res.get("tip"),
                        ends=[(e["orange"], e["ratio"], e["visible"]) for e in res.get("ends", [])])
        o["cap_unknown"] = res["verdict"] == "unknown"
        o["class"] = "defect_cap" if res["verdict"] == "open" else "vita500"
    return objects


def draw(frame, box, res, color=None):
    vis = frame.copy()
    col = {"cap": (60, 220, 60), "open": (0, 0, 255), "unknown": (0, 200, 255)}[res["verdict"]]
    x0, y0, x1, y1 = [int(v) for v in box]
    cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
    if res.get("tip"):
        cv2.circle(vis, (int(res["tip"][0]), int(res["tip"][1])), 6, col, 2)
    cv2.putText(vis, "{} {}".format(res["verdict"], res["reason"]), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return vis


def evaluate(args):
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from v2_common import load_config, load_classes, Store, scenes_of
    from label_editor import read_label_boxes
    cfg = load_config()
    store = Store(args.root or cfg["root"])
    cl = load_classes()
    names = list(cl.names11)
    ok_cls, cap_cls = names.index("vita500"), names.index("defect_cap")
    caps = store.load_captures()
    conf = {}
    fails = []
    for scene, info in scenes_of(store.load_plan()):
        c = caps.get(scene)
        if not c or c.get("label_status") != "ok":
            continue
        boxes = read_label_boxes(store.label(info["session"], scene), len(names))
        if not any(b[0] in (ok_cls, cap_cls) for b in boxes):
            continue
        frame = cv2.imread(store.image(info["session"], scene))
        for b in boxes:
            if b[0] not in (ok_cls, cap_cls):
                continue
            exp = "open" if b[0] == cap_cls else ("unknown" if b[2] <= 3 else "cap")
            res = check_cap(frame, b[1:])
            key = (exp, res["verdict"])
            conf[key] = conf.get(key, 0) + 1
            if exp != res["verdict"]:
                fails.append((scene, exp, res))
                if args.save_fail:
                    os.makedirs(args.save_fail, exist_ok=True)
                    cv2.imwrite(os.path.join(args.save_fail, "{}_{}_{}.jpg".format(scene, exp, res["verdict"])), draw(frame, b[1:], res))
    print("정답 → 판정 : 수")
    for k in sorted(conf):
        print("  {:<8} → {:<8} {}".format(k[0], k[1], conf[k]))
    tot = sum(v for k, v in conf.items() if k[0] != "unknown")
    right = sum(v for k, v in conf.items() if k[0] == k[1] and k[0] != "unknown")
    wrong = sum(v for k, v in conf.items() if k[0] != "unknown" and k[1] != "unknown" and k[0] != k[1])
    print("뚜껑 유무를 아는 병 {}개: 맞음 {} ({:.0%}), 반대로 판정 {}, 보류 {}".format(tot, right, right / float(max(1, tot)), wrong, tot - right - wrong))
    print("(정답 unknown = 윗부분이 잘려 vita500 으로 둔 병. 양 끝이 보이면 cap/open 판정이 나올 수 있고 그것이 틀린 것은 아니다)")
    for scene, exp, res in fails:
        if exp != "unknown":
            print("  틀림 {:<10} 정답 {:<8} 판정 {:<8} {}".format(scene, exp, res["verdict"], res["reason"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--save-fail", default=None)
    p.add_argument("--image", default=None)
    p.add_argument("--box", type=float, nargs=4, default=None)
    p.add_argument("--out", default=None, help="--image 결과 그림 저장")
    args = p.parse_args()
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit("이미지 없음: " + args.image)
        box = args.box or [0, 0, frame.shape[1], frame.shape[0]]
        res = check_cap(frame, box)
        print(res)
        if args.out:
            cv2.imwrite(args.out, draw(frame, box, res))
        return
    evaluate(args)


if __name__ == "__main__":
    main()
