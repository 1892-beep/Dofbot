#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""장수 집계: split × 클래스별 "등장 이미지 수"와 "박스 수"를 11클래스·7클래스 기준으로 출력한다.

  python3 stats.py --data dataset11
  python3 stats.py --data dataset11 --min-train 50 --out reports/stats.md

표시: ⚠ = train 이미지 수가 --min-train 미만, ✖ = val/test 이미지 수 0
(val/test는 세션 하나뿐이라 장수가 원래 적으므로 0일 때만 경고한다.)
"""
import argparse
import os
from collections import Counter

from dataset_common import IMAGE_EXTS, SPLITS, load_classes, parse_label_file


def collect(data_dir, cl):
    """split별로 (이미지 수, {클래스11: 이미지 수}, {클래스11: 박스 수}, {클래스7: 이미지 수}, 빈 이미지 수, 잘못된 줄 수)."""
    out = {}
    for split in SPLITS:
        img_dir = os.path.join(data_dir, "images", split)
        lab_dir = os.path.join(data_dir, "labels", split)
        n_img, empty, bad = 0, 0, 0
        img11, box11, img7 = Counter(), Counter(), Counter()
        names = sorted(os.listdir(img_dir)) if os.path.isdir(img_dir) else []
        for name in names:
            stem, ext = os.path.splitext(name)
            if ext.lower() not in IMAGE_EXTS:
                continue
            n_img += 1
            lab = os.path.join(lab_dir, stem + ".txt")
            boxes, problems = parse_label_file(lab, len(cl.names11)) if os.path.exists(lab) else ([], [])
            bad += len(problems)
            if not boxes:
                empty += 1
            present = set()
            for b in boxes:
                box11[b[0]] += 1
                present.add(b[0])
            for c in present:
                img11[c] += 1
            for c in {cl.map11to7[c] for c in present}:
                img7[c] += 1
        out[split] = dict(images=n_img, img11=img11, box11=box11, img7=img7, empty=empty, bad=bad)
    return out


def mark(split, n, min_train):
    if split == "train" and n < min_train:
        return " ⚠"
    if split != "train" and n == 0:
        return " ✖"
    return ""


def table(title, names, img, box, data, min_train):
    lines = ["### " + title, "",
             "| ID | 클래스 | " + " | ".join("{} 이미지 | {} 박스".format(s, s) for s in SPLITS) + " |",
             "|---|---|" + "---:|---:|" * len(SPLITS)]
    flagged = 0
    for i, name in enumerate(names):
        cells = []
        for s in SPLITS:
            n = img(s, i)
            m = mark(s, n, min_train)
            flagged += bool(m)
            cells += ["{}{}".format(n, m), str(box(s, i))]
        lines.append("| {} | {} | {} |".format(i, name, " | ".join(cells)))
    return lines, flagged


def main():
    ap = argparse.ArgumentParser(description="split × 클래스 장수 집계 (11·7클래스)")
    ap.add_argument("--data", default="dataset11", help="split_by_session.py로 만든 11클래스 폴더")
    ap.add_argument("--classes", help="classes.yaml (기본: 스크립트 옆)")
    ap.add_argument("--min-train", type=int, default=50, help="train 클래스당 최소 이미지 수 (기본 50)")
    ap.add_argument("--out", default="reports/stats.md")
    args = ap.parse_args()

    cl = load_classes(args.classes)
    d = collect(args.data, cl)
    box7 = {s: Counter() for s in SPLITS}
    for s in SPLITS:
        for c, n in d[s]["box11"].items():
            box7[s][cl.map11to7[c]] += n

    md = ["# 데이터셋 장수 집계", "", "데이터: `{}`".format(os.path.abspath(args.data)), "",
          "| split | 이미지 | 박스 없는 이미지 | 잘못된 라벨 줄 |", "|---|---:|---:|---:|"]
    for s in SPLITS:
        md.append("| {} | {} | {} | {} |".format(s, d[s]["images"], d[s]["empty"], d[s]["bad"]))
    md.append("")
    t11, f11 = table("11클래스 (라벨링 기준)", cl.names11,
                     lambda s, i: d[s]["img11"][i], lambda s, i: d[s]["box11"][i], d, args.min_train)
    t7, f7 = table("7클래스 (학습 기준)", cl.names7,
                   lambda s, i: d[s]["img7"][i], lambda s, i: box7[s][i], d, args.min_train)
    md += t11 + [""] + t7 + ["",
           "⚠ train 이미지 {}장 미만, ✖ val/test 이미지 0장. 이미지 수 = 그 클래스 박스가 1개 이상 있는 이미지 수.".format(args.min_train)]
    text = "\n".join(md) + "\n"

    folder = os.path.dirname(args.out)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("경고 칸: 11클래스 {}개, 7클래스 {}개 → {}".format(f11, f7, args.out))


if __name__ == "__main__":
    main()
