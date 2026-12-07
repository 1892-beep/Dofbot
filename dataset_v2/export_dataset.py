#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 촬영 결과(images/, labels/)를 학습용 데이터셋 폴더로 묶는다.

- dataset7/  : 11클래스 라벨을 7클래스(정상 6 + defect)로 합친 학습용 (Ultralytics data.yaml 포함)
- dataset11/ : 11클래스 그대로 (불량 유형별 학습을 시도할 때)
split 은 plan.csv 의 세션별 split 을 따른다. 기본은 심볼릭 링크(이미지 복사 안 함), --copy 면 복사.
label_status 가 review 인 장면은 기본으로 뺀다 (--include-review 로 포함). skipped 는 항상 뺀다.

    python3 export_dataset.py                       # root/dataset7, root/dataset11
    python3 export_dataset.py --copy --out ~/export # zip 으로 PC·Colab 에 옮길 때
    python3 export_dataset.py --copy --out ~/dofbot_dataset/v2/colab --extra ~/dofbot_dataset/v2/extra/wood_stain   # 보조 자료 포함
"""
from __future__ import print_function
import argparse
import glob
import os
import sys
from collections import Counter

from v2_common import load_config, load_classes, Store, scenes_of
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset_tools"))
from dataset_common import place_file, require_empty_dir, write_data_yaml, parse_label_file  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--out", default=None, help="출력 상위 폴더 (기본 root)")
    p.add_argument("--copy", action="store_true", help="링크 대신 복사")
    p.add_argument("--include-review", action="store_true")
    p.add_argument("--exclude-session", action="append", default=[],
                   help="이 세션은 ok 장면도 모두 뺀다 (예: --exclude-session S41). 여러 번 가능")
    p.add_argument("--extra", action="append", default=[],
                   help="보조 자료 폴더 (import_photos.py 출력: images/{train,val}, labels/{train,val}, 11클래스 라벨). 여러 번 가능")
    args = p.parse_args()
    cfg = load_config()
    store = Store(args.root or cfg["root"])
    cl = load_classes()
    out = os.path.expanduser(args.out or store.root)
    d7, d11 = os.path.join(out, "dataset7"), os.path.join(out, "dataset11")
    require_empty_dir(d7)
    require_empty_dir(d11)
    caps = store.load_captures()
    used = Counter()
    boxes7 = Counter()
    excluded = Counter()
    for scene, info in scenes_of(store.load_plan()):
        c = caps.get(scene)
        if info["session"] in args.exclude_session:
            excluded["세션 제외"] += 1
            continue
        if not c or c.get("label_status") == "skipped" or not c.get("file"):
            excluded["안 찍음/건너뜀"] += 1
            continue
        if c.get("label_status") == "review" and not args.include_review:
            excluded["review"] += 1
            continue
        img = os.path.join(store.root, c["file"])
        lbl = store.label(info["session"], scene)
        if not (os.path.exists(img) and os.path.exists(lbl)):
            excluded["파일 없음"] += 1
            continue
        split = info["split"]
        name = os.path.basename(img)
        for d in (d7, d11):
            place_file(img, os.path.join(d, "images", split, name), link=not args.copy)
        boxes, problems = parse_label_file(lbl, len(cl.names11))
        if problems:
            print("라벨 형식 오류 {}: {}".format(lbl, problems), file=sys.stderr)
        os.makedirs(os.path.join(d11, "labels", split), exist_ok=True)
        os.makedirs(os.path.join(d7, "labels", split), exist_ok=True)
        stem = os.path.splitext(name)[0] + ".txt"
        with open(os.path.join(d11, "labels", split, stem), "w") as f:
            for b in boxes:
                f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(*b[:5]))
        with open(os.path.join(d7, "labels", split, stem), "w") as f:
            for b in boxes:
                c7 = cl.map11to7[b[0]]
                boxes7[(split, c7)] += 1
                f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(c7, *b[1:5]))
        used[split] += 1
    extra_used = Counter()
    for ex in args.extra:
        ex = os.path.expanduser(ex)
        for split in ("train", "val", "test"):
            for img in sorted(glob.glob(os.path.join(ex, "images", split, "*.jpg"))):
                name = os.path.basename(img)
                lbl = os.path.join(ex, "labels", split, os.path.splitext(name)[0] + ".txt")
                if not os.path.exists(lbl):
                    print("보조 자료 라벨 없음, 건너뜀: " + img, file=sys.stderr)
                    continue
                for d in (d7, d11):
                    place_file(img, os.path.join(d, "images", split, name), link=not args.copy)
                boxes, problems = parse_label_file(lbl, len(cl.names11))
                if problems:
                    print("라벨 형식 오류 {}: {}".format(lbl, problems), file=sys.stderr)
                os.makedirs(os.path.join(d11, "labels", split), exist_ok=True)
                os.makedirs(os.path.join(d7, "labels", split), exist_ok=True)
                stem = os.path.splitext(name)[0] + ".txt"
                with open(os.path.join(d11, "labels", split, stem), "w") as f:
                    for b in boxes:
                        f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(*b[:5]))
                with open(os.path.join(d7, "labels", split, stem), "w") as f:
                    for b in boxes:
                        c7 = cl.map11to7[b[0]]
                        boxes7[(split, c7)] += 1
                        f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(c7, *b[1:5]))
                used[split] += 1
                extra_used[(os.path.basename(ex), split)] += 1
    note = "dataset_v2 (고정 시점, 조명 세션별) export_dataset.py 생성" + (" + 보조 자료 " + ",".join(os.path.basename(os.path.expanduser(e)) for e in args.extra) if args.extra else "")
    write_data_yaml(os.path.join(d7, "data.yaml"), cl.names7, note + " / 11→7 합침")
    write_data_yaml(os.path.join(d11, "data.yaml"), cl.names11, note + " / 11클래스")
    print("이미지:", dict(used), " 제외:", dict(excluded), (" 보조: " + str(dict(extra_used))) if extra_used else "")
    for split in ("train", "val", "test"):
        row = ["{}:{}".format(cl.names7[c], boxes7[(split, c)]) for c in range(len(cl.names7))]
        print("  {:<5} 박스".format(split), " ".join(row))
    print("저장:", d7, d11)


if __name__ == "__main__":
    main()
