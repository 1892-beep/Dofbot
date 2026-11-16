#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""세션 단위 분할: 파일명의 세션 ID(S01 등)로만 train/val/test를 정한다. 무작위 분할 없음.

  python3 split_by_session.py --images raw --labels cvat_export/labels --out dataset11
  python3 split_by_session.py ... --link     # 복사 대신 심볼릭 링크

출력: dataset11/images/{train,val,test}, dataset11/labels/{train,val,test}, dataset11/data.yaml(11클래스)
라벨 파일이 없는 이미지는 건너뛴다(--empty-missing이면 빈 라벨 = 배경 이미지로 넣는다).
"""
import argparse
import os
import sys
from collections import Counter

from dataset_common import (IMAGE_EXTS, SPLITS, index_files, load_classes, place_file,
                            require_empty_dir, session_of, write_data_yaml)

# 세션 → split. 바꿀 때는 이 표만 고친다.
SESSION_SPLIT = {
    "S01": "train", "S02": "train", "S03": "train", "S04": "train",
    "S05": "train", "S06": "train", "S07": "train", "S08": "train",
    "S09": "val",
    "S10": "test",
}


def main():
    ap = argparse.ArgumentParser(description="세션 단위 train/val/test 분할 (11클래스)")
    ap.add_argument("--images", default="raw", help="이미지 폴더 (하위 폴더 포함)")
    ap.add_argument("--labels", required=True, help="11클래스 YOLO txt 폴더 (하위 폴더 포함)")
    ap.add_argument("--out", default="dataset11")
    ap.add_argument("--link", action="store_true", help="복사 대신 심볼릭 링크")
    ap.add_argument("--empty-missing", action="store_true",
                    help="라벨이 없는 이미지를 빈 라벨(배경)로 넣는다")
    ap.add_argument("--classes", help="classes.yaml (기본: 스크립트 옆)")
    args = ap.parse_args()

    cl = load_classes(args.classes)
    images, img_dups = index_files(args.images, IMAGE_EXTS)
    labels, lab_dups = index_files(args.labels, (".txt",))
    for special in ("classes", "train", "val", "test"):
        labels.pop(special, None)
    if img_dups or lab_dups:
        for stem, paths in list(img_dups.items()) + list(lab_dups.items()):
            print("이름 중복: {} -> {}".format(stem, paths), file=sys.stderr)
        sys.exit("같은 이름의 파일이 여러 개라 분할하지 않음")

    plan, skipped = [], []
    for stem, img in sorted(images.items()):
        sess = session_of(stem)
        split = SESSION_SPLIT.get(sess)
        if split is None:
            skipped.append((stem, "세션 ID 없음 또는 표에 없음 ({})".format(sess)))
            continue
        lab = labels.get(stem)
        if lab is None and not args.empty_missing:
            skipped.append((stem, "라벨 없음"))
            continue
        plan.append((stem, img, lab, split))
    orphans = sorted(set(labels) - set(images))

    require_empty_dir(args.out)
    count, modes = Counter(), Counter()
    for stem, img, lab, split in plan:
        dst_img = os.path.join(args.out, "images", split, os.path.basename(img))
        dst_lab = os.path.join(args.out, "labels", split, stem + ".txt")
        modes[place_file(img, dst_img, args.link)] += 1
        if lab is None:
            os.makedirs(os.path.dirname(dst_lab), exist_ok=True)
            open(dst_lab, "w").close()
        else:
            place_file(lab, dst_lab, args.link)
        count[split] += 1
    for split in SPLITS:
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)
    write_data_yaml(os.path.join(args.out, "data.yaml"), cl.names11,
                    "11클래스 데이터셋 (split_by_session.py 생성). 학습에는 merge_labels.py로 만든 7클래스를 쓴다.")

    print("분할 완료 → {}  ({})".format(args.out, ", ".join("{} {}".format(k, v) for k, v in modes.items())))
    for split in SPLITS:
        print("  {:5} {}장".format(split, count[split]))
    if skipped:
        print("건너뛴 이미지 {}장:".format(len(skipped)))
        for stem, why in skipped[:20]:
            print("  {}: {}".format(stem, why))
        if len(skipped) > 20:
            print("  ... 외 {}장".format(len(skipped) - 20))
    if orphans:
        print("이미지가 없는 라벨 {}개 (무시함): {}".format(len(orphans), ", ".join(orphans[:10])))
    empty = [s for s in SPLITS if count[s] == 0]
    if empty:
        print("경고: 비어 있는 split: {}".format(", ".join(empty)))


if __name__ == "__main__":
    main()
