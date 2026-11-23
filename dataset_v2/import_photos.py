#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""휴대폰 등으로 찍은 '물체 하나 + 단색 바닥' 사진 묶음을 보조 학습 자료로 가공한다.

    python3 import_photos.py <사진 폴더 또는 zip> --item 원목큐브_얼룩 --name wood_stain
      → ~/dofbot_dataset/v2/extra/wood_stain/{images,labels}/{train,val}/WOOD_STAIN_000.jpg|txt + review.jpg
    python3 export_dataset.py --copy --out ~/dofbot_dataset/v2/colab --extra ~/dofbot_dataset/v2/extra/wood_stain
    python3 import_photos.py ~/Downloads/attachments.zip --item 원목큐브 --name wood_clean --boxes boxes.json --crops 4
      → 사진이 적고 다른 물체(병 등)가 같이 찍혔을 때: 손으로 친 박스 JSON 을 주고 사진마다 창을 4개 잘라낸다

하는 일 (사진마다):
  1. 바닥 색(아래 75% 의 Lab 중앙값)과 색 차이가 큰 가장 큰 덩어리를 물체 박스로 잡는다 (물체 하나, 단색 바닥 전제).
  2. 물체를 가운데 두고 4:3 으로 잘라 640x480 으로 줄인다. 잘라낸 영역 안에서 사진 위쪽 --skip-top 비율(기본 0.17)에
     걸친 부분은 흐리게 해서 뒤쪽 잡동사니(라벨 없는 다른 물건)가 학습에 섞이지 않게 한다.
  3. 라벨은 --item 의 11클래스 번호 하나. --val 비율(기본 0.2)만큼 val 로 나눈다.
  4. review.jpg 에 전부 박스를 그려 사람이 훑어볼 수 있게 한다.
주의: 고정 시점 데이터(v2 본편)와 카메라·배경이 달라 보조 자료일 뿐이다. 실제 작업대 성능은 yolo_check.py 로 따로 확인한다.
"""
from __future__ import print_function
import argparse
import glob
import os
import random
import shutil
import sys
import tempfile
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from v2_common import load_config, load_classes, IMG_W, IMG_H  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png")


def find_object(im, skip_top=0.17, chroma_thresh=28, light_thresh=70):
    """바닥 색과 다른 가장 큰 덩어리의 박스 [x0, y0, x1, y1] (없으면 None)"""
    H, W = im.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    region = lab[int(H * 0.25):, :]
    L0, a0, b0 = [int(np.median(region[:, :, i])) for i in range(3)]
    chroma = np.sqrt((lab[:, :, 1] - a0) ** 2 + (lab[:, :, 2] - b0) ** 2)
    mask = ((chroma > chroma_thresh) | (lab[:, :, 0] > L0 + light_thresh)).astype(np.uint8) * 255
    mask[:int(H * skip_top), :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 0.001 * W * H or w > 0.8 * W:
            continue
        cx, cy = cent[i]
        dist = np.hypot((cx - W / 2.0) / W, (cy - H * 0.6) / H)     # 가운데에 가까운 큰 덩어리 (손가락 등 가장자리 제외)
        score = a / (1 + 6 * dist)
        if best is None or score > best[0]:
            best = (score, int(x), int(y), int(x + w), int(y + h))
    return None if best is None else list(best[1:])


def crop_resize(im, boxes, rng, skip_top=0.17, tries=40):
    """boxes[0](주 물체)을 가운데 두고 4:3 으로 잘라 640x480. 다른 박스는 잘라낸 영역에 거의 다 들어오면 라벨로 남기고,
    걸치면(5~95% 만 들어옴) 다른 창을 다시 뽑는다. 돌려주는 값: (이미지, [(cls, 새 박스)...]) 또는 (None, None)"""
    H, W = im.shape[:2]
    cls0, (x0, y0, x1, y1) = boxes[0][0], boxes[0][1:]
    bw, bh = x1 - x0, y1 - y0
    for _ in range(tries):
        cw = int(min(W, max(bw * rng.uniform(3.2, 5.8), bh * 4 / 3.0 * 1.3)))
        ch = int(cw * 3 / 4)
        if ch > H:
            ch = H
            cw = int(ch * 4 / 3)
        cx = (x0 + x1) / 2.0 + rng.uniform(-0.2, 0.2) * cw
        cy = (y0 + y1) / 2.0 + rng.uniform(-0.2, 0.2) * ch
        cx0 = int(min(max(0, cx - cw / 2.0), W - cw))
        cy0 = int(min(max(0, cy - ch / 2.0), H - ch))
        kept, reject = [], False
        for cls, bx0, by0, bx1, by1 in boxes:
            ix = max(0, min(bx1, cx0 + cw) - max(bx0, cx0))
            iy = max(0, min(by1, cy0 + ch) - max(by0, cy0))
            frac = ix * iy / float(max(1, (bx1 - bx0) * (by1 - by0)))
            if frac >= 0.95:
                kept.append((cls, bx0, by0, bx1, by1))
            elif frac > 0.05:
                reject = True
                break
        if reject or not kept or kept[0][0] != cls0:
            continue
        crop = im[cy0:cy0 + ch, cx0:cx0 + cw].copy()
        top = int(H * skip_top) - cy0
        if top > 2:
            crop[:top] = cv2.GaussianBlur(crop[:top], (0, 0), 25)
        s = IMG_W / float(cw)
        out = cv2.resize(crop, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        labels = []
        for cls, bx0, by0, bx1, by1 in kept:
            nb = [(bx0 - cx0) * s, (by0 - cy0) * s, (bx1 - cx0) * s, (by1 - cy0) * s]
            nb = [min(max(0.0, nb[0]), IMG_W), min(max(0.0, nb[1]), IMG_H), min(max(0.0, nb[2]), IMG_W), min(max(0.0, nb[3]), IMG_H)]
            labels.append((cls, nb))
        return out, labels
    return None, None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="사진 폴더 또는 zip")
    p.add_argument("--item", required=True, help="classes.yaml items 의 실물 이름 (예: 원목큐브_얼룩)")
    p.add_argument("--name", required=True, help="출력 폴더 이름 (extra/<name>). 파일 이름 접두어로도 쓴다")
    p.add_argument("--root", default=None)
    p.add_argument("--val", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--skip-top", type=float, default=0.17, help="사진 위쪽 이 비율은 물체 탐색에서 빼고 흐리게 한다")
    p.add_argument("--boxes", default=None, help="손으로 친 박스 JSON {파일이름: [[실물이름 또는 class11, x0, y0, x1, y1], ...]} (첫 박스가 주 물체). 없으면 자동 탐색")
    p.add_argument("--crops", type=int, default=1, help="사진 한 장에서 만들 잘라낸 장면 수 (사진이 적을 때 2~4)")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    cfg = load_config()
    cl = load_classes()
    if args.item not in cl.items:
        sys.exit("classes.yaml items 에 없는 이름: {} (가능: {})".format(args.item, ", ".join(cl.items)))
    cls = int(cl.items[args.item])
    root = os.path.expanduser(args.root or cfg["root"])
    dest = os.path.join(root, "extra", args.name)
    if os.path.exists(dest):
        if not args.force:
            sys.exit("이미 있음: {} (--force 로 덮어쓰기)".format(dest))
        shutil.rmtree(dest)
    tmp = None
    src = os.path.expanduser(args.src)
    if src.lower().endswith(".zip"):
        tmp = tempfile.mkdtemp(prefix="import_photos_")
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                if n.startswith("/") or ".." in n:
                    sys.exit("zip 경로 오류: " + n)
            z.extractall(tmp)
        src = tmp
    files = sorted(f for f in glob.glob(os.path.join(src, "**", "*"), recursive=True) if f.lower().endswith(EXTS))
    if not files:
        sys.exit("사진 없음: " + src)
    manual = None
    if args.boxes:
        import json
        with open(os.path.expanduser(args.boxes), encoding="utf-8") as f:
            manual = json.load(f)
    rng = random.Random(args.seed)
    order = list(range(len(files)))
    rng.shuffle(order)
    n_val = int(round(len(files) * args.val))
    val_idx = set(order[:n_val])
    prefix = args.name.upper()
    tiles, skipped, counts = [], [], {"train": 0, "val": 0}
    for i, path in enumerate(files):
        im = cv2.imread(path)
        if im is None:
            skipped.append((path, "읽기 실패"))
            continue
        if manual is not None:
            raw = manual.get(os.path.basename(path))
            if not raw:
                skipped.append((path, "--boxes 에 없음"))
                continue
            boxes = []
            for b in raw:
                c = int(cl.items[b[0]]) if isinstance(b[0], str) else int(b[0])
                boxes.append((c, int(b[1]), int(b[2]), int(b[3]), int(b[4])))
        else:
            box = find_object(im, args.skip_top)
            if box is None:
                skipped.append((path, "물체 못 찾음"))
                continue
            boxes = [(cls, box[0], box[1], box[2], box[3])]
        split = "val" if i in val_idx else "train"
        for k in range(args.crops):
            out, labels = crop_resize(im, boxes, rng, args.skip_top)
            if out is None:
                skipped.append((path, "다른 물체가 걸치지 않는 창을 못 찾음 (crop %d)" % k))
                continue
            if any(nb[2] - nb[0] < 20 or nb[3] - nb[1] < 20 for _c, nb in labels):
                skipped.append((path, "박스가 너무 작음"))
                continue
            stem = "{}_{:03d}".format(prefix, i) + ("" if args.crops == 1 else "_{}".format(k))
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(dest, sub, split), exist_ok=True)
            cv2.imwrite(os.path.join(dest, "images", split, stem + ".jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(dest, "labels", split, stem + ".txt"), "w") as f:
                for c, nb in labels:
                    cx, cy, w, h = (nb[0] + nb[2]) / 2.0 / IMG_W, (nb[1] + nb[3]) / 2.0 / IMG_H, (nb[2] - nb[0]) / IMG_W, (nb[3] - nb[1]) / IMG_H
                    f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(c, cx, cy, w, h))
            counts[split] += 1
            vis = out.copy()
            for c, nb in labels:
                cv2.rectangle(vis, (int(nb[0]), int(nb[1])), (int(nb[2]), int(nb[3])), (60, 220, 60), 2)
                cv2.putText(vis, cl.names11[c], (int(nb[0]), max(12, int(nb[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 220, 60), 1)
            cv2.putText(vis, "{} {}".format(stem, split), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(cv2.resize(vis, (320, 240)))
    if tiles:
        while len(tiles) % 6:
            tiles.append(np.zeros((240, 320, 3), np.uint8))
        mont = np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)])
        cv2.imwrite(os.path.join(dest, "review.jpg"), mont, [cv2.IMWRITE_JPEG_QUALITY, 75])
    with open(os.path.join(dest, "source.txt"), "w", encoding="utf-8") as f:
        f.write("source: {}\nitem: {} (class11 {})\nfiles: {}\ntrain: {} val: {}\nskipped: {}\n".format(
            args.src, args.item, cls, len(files), counts["train"], counts["val"], skipped))
    if tmp:
        shutil.rmtree(tmp)
    print("사진 {}장 → train {} / val {} (클래스 {} {}), 건너뜀 {}".format(len(files), counts["train"], counts["val"], cls, cl.names11[cls], len(skipped)))
    for s in skipped:
        print("  건너뜀:", s)
    print("저장:", dest, "(확인 그림 review.jpg)")


if __name__ == "__main__":
    main()
