#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""11클래스 → 7클래스 합치기 (방식 A: 새 폴더를 만든다).

  python3 merge_labels.py --src dataset11 --out dataset7          # 이미지는 심볼릭 링크
  python3 merge_labels.py --src dataset11 --out dataset7 --copy   # 이미지 복사

라벨 ID는 classes.yaml의 map11to7로 바꾼다. 원본 dataset11은 읽기만 하고 절대 수정하지 않는다.
잘못된 라벨 줄이 하나라도 있으면 아무것도 쓰지 않고 멈춘다(check_labels.py로 먼저 고칠 것).
"""
import argparse
import os
import sys
from collections import Counter

from dataset_common import (IMAGE_EXTS, SPLITS, load_classes, parse_label_file, place_file,
                            read_data_yaml_names, require_empty_dir, write_data_yaml)


def main():
    ap = argparse.ArgumentParser(description="11클래스 → 7클래스 (원본 유지)")
    ap.add_argument("--src", default="dataset11")
    ap.add_argument("--out", default="dataset7")
    ap.add_argument("--copy", action="store_true", help="이미지를 링크 대신 복사")
    ap.add_argument("--classes", help="classes.yaml (기본: 스크립트 옆)")
    args = ap.parse_args()

    cl = load_classes(args.classes)
    src, out = os.path.abspath(args.src), os.path.abspath(args.out)
    if out == src or out.startswith(src + os.sep) or src.startswith(out + os.sep):
        sys.exit("--out은 --src와 겹치지 않는 폴더여야 함")
    src_yaml = os.path.join(src, "data.yaml")
    if not os.path.exists(src_yaml):
        sys.exit("{}가 없음. split_by_session.py로 만든 dataset11을 지정하세요.".format(src_yaml))
    if read_data_yaml_names(src_yaml) != cl.names11:
        sys.exit("{}의 클래스 이름이 classes.yaml의 names11과 다름".format(src_yaml))

    # 1단계: 전부 읽고 검사만 한다(아직 아무것도 쓰지 않음)
    work, bad = [], []
    for split in SPLITS:
        img_dir = os.path.join(src, "images", split)
        lab_dir = os.path.join(src, "labels", split)
        if not os.path.isdir(img_dir):
            continue
        for name in sorted(os.listdir(img_dir)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in IMAGE_EXTS:
                continue
            lab = os.path.join(lab_dir, stem + ".txt")
            boxes = []
            if os.path.exists(lab):
                boxes, problems = parse_label_file(lab, len(cl.names11))
                bad += ["{}:{} {}".format(lab, no, d) for no, _c, d in problems]
            work.append((split, os.path.join(img_dir, name), stem, boxes))
    if bad:
        for b in bad[:20]:
            print(b, file=sys.stderr)
        sys.exit("잘못된 라벨 줄 {}개. 아무것도 쓰지 않음.".format(len(bad)))

    # 2단계: 새 폴더에 쓴다
    require_empty_dir(out)
    imgs, boxes11, boxes7, modes = Counter(), Counter(), Counter(), Counter()
    for split, img, stem, boxes in work:
        dst_img = os.path.join(out, "images", split, os.path.basename(img))
        modes[place_file(img, dst_img, link=not args.copy)] += 1
        dst_lab = os.path.join(out, "labels", split, stem + ".txt")
        os.makedirs(os.path.dirname(dst_lab), exist_ok=True)
        with open(dst_lab, "w", encoding="utf-8") as f:
            for cls, cx, cy, w, h, _no in boxes:
                new = cl.map11to7[cls]
                f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(new, cx, cy, w, h))
                boxes11[cls] += 1
                boxes7[new] += 1
        imgs[split] += 1
    for split in SPLITS:
        os.makedirs(os.path.join(out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", split), exist_ok=True)
    write_data_yaml(os.path.join(out, "data.yaml"), cl.names7,
                    "7클래스 학습용 데이터셋 (merge_labels.py가 {}에서 생성).".format(os.path.basename(src)))

    print("7클래스 데이터셋 → {}  (이미지 {})".format(out, ", ".join("{} {}".format(k, v) for k, v in modes.items())))
    print("  " + ", ".join("{} {}장".format(s, imgs[s]) for s in SPLITS))
    print("  박스: 11클래스 합계 {} = 7클래스 합계 {}".format(sum(boxes11.values()), sum(boxes7.values())))
    print("  defect(6) 박스 {}개 = ".format(boxes7[6]) + " + ".join(
        "{} {}".format(cl.names11[i], boxes11[i]) for i in range(len(cl.names11)) if cl.map11to7[i] == 6))


if __name__ == "__main__":
    main()
