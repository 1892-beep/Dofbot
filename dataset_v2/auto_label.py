#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""저장된 프레임을 촬영 계획과 대조해 자동으로 YOLO 라벨을 만든다.

원리: 배경·시점이 고정이므로 계획의 칸·자세로 각 물체가 화면 어디쯤 어떤 크기로 보일지(기대 박스)를
보정값으로 투영할 수 있다. 박스 후보는 두 곳에서 얻는다.
  1) 배경 비교: 세션 배경 사진(물체 없음)과의 차이에서 덩어리를 찾는다 (조명이 같은 세션 안에서 정확).
  2) 기존 YOLO 모델(선택, --model): 약한 모델이라도 박스 위치는 쓸 만하다. 클래스는 참고만 한다.
후보 박스를 기대 박스와 겹침(IoU)으로 짝지어 계획의 클래스를 붙인다. 클래스는 계획에서 오므로 YOLO 가
틀려도 라벨이 틀리지 않는다. 짝이 안 맞거나 남는 큰 덩어리가 있으면 'review' 로 표시해 사람이 본다.

    python3 auto_label.py --root ~/dofbot_dataset/v2                 # 아직 라벨 없는 장면만
    python3 auto_label.py --root ... --session S21 --rerun           # 그 세션 전부 다시
    python3 auto_label.py --root ... --scene S21_sc05 --rerun --show # 한 장면, 결과 그림 저장 후 경로 출력
    python3 auto_label.py ... --model ~/dofbot_ai/yolo_v5n_initial/last.engine   # YOLO 후보도 사용
capture_ui.py 는 촬영 직후 이 모듈의 label_scene() 을 그대로 부른다.
"""
from __future__ import print_function
import argparse
import datetime
import os
import sys

import cv2
import numpy as np

from v2_common import load_config, load_classes, Store, scenes_of, IMG_W, IMG_H
from geometry import SceneGeom

FINAL = os.path.expanduser("~/src/final_20261119_82tlth")
MIN_AREA = 350          # 배경 비교 덩어리 최소 넓이(px²). 건전지(약 20x60px)보다 작게
MIN_IOU = 0.12          # 기대 박스와 이만큼은 겹쳐야 짝으로 본다
YOLO_CONF = 0.15        # YOLO 후보 최소 신뢰도 (클래스는 참고용이라 낮게)
LEFTOVER_AREA = 1200    # 짝이 없는 후보가 이보다 크면 review


# ----------------------------------------------------------------- 후보 박스
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def bgsub_boxes(frame, bg, thresh=28, min_area=MIN_AREA):
    """배경 사진과의 차이로 물체 덩어리 박스를 찾는다. [{box, src:'bg', mask}]"""
    if bg is None or bg.shape != frame.shape:
        return [], None
    f = cv2.GaussianBlur(frame, (5, 5), 0)
    b = cv2.GaussianBlur(bg, (5, 5), 0)
    diff = cv2.absdiff(f, b).max(axis=2)
    # 밝기 차이만으로는 그림자도 잡히므로 채도 차이도 더한다
    hf = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.int16)
    hb = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.int16)
    sdiff = np.abs(hf - hb).astype(np.uint8)
    mask = ((diff > thresh) | (sdiff > thresh + 12)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[-2]
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < min_area:
            continue
        out.append(dict(box=[float(x), float(y), float(x + w), float(y + h)], src="bg", score=1.0, cls7=None))
    return out, mask


class Yolo(object):
    """final 프로젝트의 vision.Detector 를 후보 박스 생성기로 쓴다 (낮은 신뢰도, 클래스는 참고용)."""

    def __init__(self, model):
        if FINAL not in sys.path:
            sys.path.insert(0, FINAL)
        import vision
        self.vision = vision
        meta = model + ".json"
        if not os.path.exists(meta):
            raise IOError("모델 설정 파일 없음: " + meta)
        self.det = vision.Detector(model, meta)

    def boxes(self, frame, conf=YOLO_CONF):
        blob, tr = self.vision.preprocess(frame)
        out = self.det.model(blob)
        objs = self.vision.decode(out, tr, confidence=conf)
        return [dict(box=list(o["box"]), src="yolo", score=float(o["score"]), cls7=o["class"]) for o in objs]

    def close(self):
        self.det.close()


def rect_dist2(px, py, box):
    """픽셀 좌표 배열 → 박스까지의 거리 제곱(안이면 0)"""
    dx = np.maximum(np.maximum(box[0] - px, px - box[2]), 0)
    dy = np.maximum(np.maximum(box[1] - py, py - box[3]), 0)
    return dx * dx + dy * dy


def split_blobs(cands, mask, expected_boxes, min_area=MIN_AREA):
    """이웃한 물체가 한 덩어리로 붙었을 때(기대 박스 2개 이상과 겹침) 덩어리 픽셀을 가장 가까운 기대 박스로 나눈다."""
    if mask is None or not expected_boxes:
        return cands
    out = []
    for c in cands:
        hits = [e for e in expected_boxes if iou(c["box"], e) >= MIN_IOU or
                (e[0] >= c["box"][0] and e[2] <= c["box"][2] and e[1] >= c["box"][1] and e[3] <= c["box"][3])]
        if len(hits) < 2:
            out.append(c)
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in c["box"]]
        sub = mask[y0:y1, x0:x1]
        ys, xs = np.nonzero(sub)
        if len(xs) == 0:
            out.append(c)
            continue
        px, py = xs.astype(float) + x0, ys.astype(float) + y0
        d = np.stack([rect_dist2(px, py, e) for e in hits], axis=1)
        owner = d.argmin(axis=1)
        for k in range(len(hits)):
            sel = owner == k
            if sel.sum() * 1.0 < min_area:
                continue
            bx = [float(px[sel].min()), float(py[sel].min()), float(px[sel].max()) + 1, float(py[sel].max()) + 1]
            out.append(dict(box=bx, src="bg-split", score=1.0, cls7=None))
    return out


# ----------------------------------------------------------------- 짝짓기
NAME7_ALIAS = {"pingpong_ball": "pingpong", "defect_cap": "defect", "defect_label": "defect", "defect_dent": "defect",
               "defect_stain": "defect", "defect_crush": "defect"}   # 모델 클래스 이름(7종/11종) → classes.yaml names7


def label_scene(frame, items, geom, classes, bg=None, yolo=None):
    """프레임 + 계획 물체 목록 → 라벨.

    items: plan 행 [{item, class11, cell, angle, pose}, ...]
    돌려주는 값: dict(labels=[(cls11, [u0,v0,u1,v1])...], matches=[{item, box, src, iou, expected}], missing=[item 행...],
                     leftovers=[후보...], status='ok'|'review', reasons=[...], method='bg+yolo'|...)
    """
    cands = []
    methods = []
    expected = []
    for it in items:
        box = geom.expected_box(it["item"], it["pose"], it["cell"], it["angle"])
        name7 = classes.names7[classes.map11to7[int(it["class11"])]]
        expected.append(dict(row=it, box=box, name7=name7))
    if bg is not None:
        c, mask = bgsub_boxes(frame, bg)
        cands += split_blobs(c, mask, [e["box"] for e in expected])
        methods.append("bg")
    if yolo is not None:
        cands += yolo.boxes(frame)
        methods.append("yolo")
    pairs = []
    for i, e in enumerate(expected):
        for j, c in enumerate(cands):
            v = iou(e["box"], c["box"])
            if v < MIN_IOU:
                continue
            cost = 1.0 - v
            if c["src"] == "yolo":
                same = NAME7_ALIAS.get(c["cls7"], c["cls7"]) == e["name7"]
                cost += -0.08 if same else 0.15
                cost += 0.05            # 같은 조건이면 배경 비교 박스를 우선 (경계가 더 정확)
            pairs.append((cost, i, j))
    pairs.sort()
    used_e, used_c, matches = set(), set(), []
    for cost, i, j in pairs:
        if i in used_e or j in used_c:
            continue
        used_e.add(i)
        used_c.add(j)
        c = cands[j]
        matches.append(dict(item=expected[i]["row"], box=c["box"], src=c["src"], iou=iou(expected[i]["box"], c["box"]),
                            expected=expected[i]["box"]))
    missing = [expected[i]["row"] for i in range(len(expected)) if i not in used_e]
    chosen = [m["box"] for m in matches]
    leftovers = []
    for j, c in enumerate(cands):
        if j in used_c:
            continue
        b = c["box"]
        if (b[2] - b[0]) * (b[3] - b[1]) < LEFTOVER_AREA:
            continue
        if any(iou(b, k) > 0.3 for k in chosen):
            continue                                   # 같은 물체를 두 방법이 모두 찾은 경우
        if c["src"] == "yolo" and c["score"] < 0.4:
            continue                                   # 약한 YOLO 오검출은 무시
        leftovers.append(c)
    reasons = []
    if missing:
        reasons.append("못 찾음: " + ", ".join("{}({})".format(m["item"], m["cell"]) for m in missing))
    if leftovers:
        reasons.append("계획에 없는 덩어리 {}개".format(len(leftovers)))
    low = [m for m in matches if m["iou"] < 0.3]
    if low:
        reasons.append("기대 위치와 많이 다름: " + ", ".join("{}({})".format(m["item"]["item"], m["item"]["cell"]) for m in low))
    if items and not methods:
        reasons.append("후보 박스 없음(배경 사진·모델 둘 다 없음)")
    labels = [(int(m["item"]["class11"]), m["box"]) for m in matches]
    return dict(labels=labels, matches=matches, missing=missing, leftovers=leftovers,
                status="review" if reasons else "ok", reasons=reasons, method="+".join(methods) or "none")


# ----------------------------------------------------------------- 저장·그림
def to_yolo_line(cls, box, w=IMG_W, h=IMG_H):
    x0, y0, x1, y1 = box
    x0, x1 = max(0.0, min(w, x0)), max(0.0, min(w, x1))
    y0, y1 = max(0.0, min(h, y0)), max(0.0, min(h, y1))
    return "{} {:.6f} {:.6f} {:.6f} {:.6f}".format(cls, (x0 + x1) / 2.0 / w, (y0 + y1) / 2.0 / h, (x1 - x0) / w, (y1 - y0) / h)


def write_label(path, labels, w=IMG_W, h=IMG_H):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for cls, box in labels:
            f.write(to_yolo_line(cls, box, w, h) + "\n")


def draw_result(frame, result, classes, geom=None):
    """확인용 그림: 초록 = 라벨, 빨강 점선 = 못 찾은 기대 박스, 노랑 = 계획에 없는 덩어리"""
    vis = frame.copy()
    for m in result["matches"]:
        x0, y0, x1, y1 = [int(round(v)) for v in m["box"]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (60, 220, 60), 2)
        cv2.putText(vis, "{} {}".format(classes.names11[int(m["item"]["class11"])], m["item"]["cell"]),
                    (x0, max(12, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 220, 60), 1)
    for it in result["missing"]:
        if geom is None:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in geom.expected_box(it["item"], it["pose"], it["cell"], it["angle"])]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 1)
        cv2.putText(vis, "MISSING {} {}".format(classes.names11[int(it["class11"])], it["cell"]), (x0, min(IMG_H - 4, y1 + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    for c in result["leftovers"]:
        x0, y0, x1, y1 = [int(round(v)) for v in c["box"]]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 255), 1)
        cv2.putText(vis, "? " + (c.get("cls7") or c["src"]), (x0, max(12, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
    cv2.putText(vis, "{} [{}]".format(result["status"].upper(), result["method"]), (6, IMG_H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255) if result["status"] == "ok" else (0, 0, 255), 1)
    return vis


def label_saved_scene(store, scene_info, geom, classes, yolo=None, bg_cache=None):
    """저장된 이미지 한 장면을 라벨링하고 라벨·확인 그림을 쓴다. 결과 dict 또는 None(이미지 없음)."""
    sess, scene = scene_info["session"], scene_info["scene"]
    img_path = store.image(sess, scene)
    if not os.path.exists(img_path):
        return None
    frame = cv2.imread(img_path)
    if frame is None:
        return None
    bg = None
    if scene_info["scene_type"] != "background":
        bg_path = store.background(sess)
        if bg_cache is not None and bg_path in bg_cache:
            bg = bg_cache[bg_path]
        elif os.path.exists(bg_path):
            bg = cv2.imread(bg_path)
            if bg_cache is not None:
                bg_cache[bg_path] = bg
    result = label_scene(frame, scene_info["items"], geom, classes, bg=bg, yolo=yolo)
    write_label(store.label(sess, scene), result["labels"], frame.shape[1], frame.shape[0])
    vis = draw_result(frame, result, classes, geom)
    os.makedirs(os.path.dirname(store.review(sess, scene)), exist_ok=True)
    cv2.imwrite(store.review(sess, scene), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--session", default=None)
    p.add_argument("--scene", default=None)
    p.add_argument("--model", default=None, help="YOLO .engine/.onnx (+ .json). 없으면 배경 비교만")
    p.add_argument("--rerun", action="store_true", help="이미 라벨이 있어도 다시 만든다")
    p.add_argument("--show", action="store_true", help="결과 그림 경로를 출력")
    args = p.parse_args()
    cfg = load_config()
    store = Store(args.root or cfg["root"])
    classes = load_classes()
    geom = SceneGeom(cfg)
    yolo = Yolo(os.path.expanduser(args.model)) if args.model else None
    captures = store.load_captures()
    bg_cache = {}
    n_ok = n_rev = n_skip = 0
    for scene, info in scenes_of(store.load_plan()):
        if args.session and info["session"] != args.session:
            continue
        if args.scene and scene != args.scene:
            continue
        if not args.rerun and os.path.exists(store.label(info["session"], scene)):
            n_skip += 1
            continue
        result = label_saved_scene(store, info, geom, classes, yolo, bg_cache)
        if result is None:
            continue
        row = captures.get(scene) or dict(scene=scene, session=info["session"], split=info["split"], light=info["light"],
                                          scene_type=info["scene_type"], file=os.path.relpath(store.image(info["session"], scene), store.root),
                                          captured_at="", blur="", note="")
        row.update(label_file=os.path.relpath(store.label(info["session"], scene), store.root),
                   planned_classes11=" ".join(str(it["class11"]) for it in info["items"]),
                   n_boxes=len(result["labels"]), label_status=result["status"], label_method=result["method"])
        store.save_capture(row)
        if result["status"] == "ok":
            n_ok += 1
        else:
            n_rev += 1
        print("{:<10} {:<7} {} 박스 {}  {}".format(scene, result["status"], result["method"], len(result["labels"]),
                                                 "; ".join(result["reasons"])))
        if args.show:
            print("   그림:", store.review(info["session"], scene))
    print("완료: ok {} / review {} / 건너뜀(라벨 있음) {}".format(n_ok, n_rev, n_skip))
    if yolo:
        yolo.close()


if __name__ == "__main__":
    main()
