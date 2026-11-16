#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""라벨 검수: 배치표(metadata.csv)와 CVAT 11클래스 YOLO 라벨을 이미지마다 비교한다.

  python3 check_labels.py --metadata raw/metadata.csv --labels cvat_export/labels

오류(ERROR)
  NO_LABEL          이미지에 라벨 파일이 없음
  BAD_LINE/BAD_ID/OUT_OF_RANGE/ZERO_SIZE  잘못된 줄 (형식, ID 0~10 밖, 좌표 0~1 밖, 크기 0)
  UNEXPECTED_CLASS  배치표에 없는 클래스가 라벨에 있음 (정상·불량 혼동 가능성)
  DUP_LABEL_NAME    같은 이름의 라벨 파일이 여러 개
경고(WARN)
  MISSING_CLASS     배치표에 있는데 라벨에 없음 (자세에 따라 화면 밖일 수 있음)
  DUPLICATE_CLASS   같은 클래스 박스가 2개 이상 (실물은 종류별 1개)
  NO_METADATA       메타데이터에 없는 라벨 파일

결과는 reports/label_check.csv. 종료 코드: 0 오류 없음 / 1 오류 있음.
"""
import argparse
import os
import sys
from collections import Counter

from dataset_common import index_files, load_classes, parse_label_file, read_csv, write_csv

FIELDS = ["level", "file", "code", "class_id", "class_name", "detail"]


def main():
    ap = argparse.ArgumentParser(description="라벨 검수 (배치표 vs 라벨)")
    ap.add_argument("--metadata", default="raw/metadata.csv", help="collect.py가 만든 metadata.csv")
    ap.add_argument("--labels", required=True, help="11클래스 YOLO txt 폴더 (하위 폴더 포함)")
    ap.add_argument("--classes", help="classes.yaml (기본: 스크립트 옆)")
    ap.add_argument("--out", default="reports/label_check.csv")
    args = ap.parse_args()

    cl = load_classes(args.classes)
    n = len(cl.names11)
    meta = read_csv(args.metadata)
    labels, dups = index_files(args.labels, (".txt",))
    for special in ("classes", "train", "val", "test"):   # CVAT 내보내기의 목록 파일
        labels.pop(special, None)

    rows = []

    def add(level, file, code, cid="", detail=""):
        rows.append({"level": level, "file": file, "code": code,
                     "class_id": cid, "class_name": cl.name11(cid) if cid != "" else "",
                     "detail": detail})

    for stem, paths in sorted(dups.items()):
        add("ERROR", stem, "DUP_LABEL_NAME", detail=" | ".join(paths))

    seen = set()
    checked = 0
    for m in meta:
        stem = os.path.splitext(m["file"])[0]
        if stem in seen:
            continue
        seen.add(stem)
        checked += 1
        placed = {int(x) for x in m["classes11"].split()}
        if stem not in labels:
            add("ERROR", m["file"], "NO_LABEL", detail="라벨 파일 없음")
            continue
        boxes, problems = parse_label_file(labels[stem], n)
        for no, code, detail in problems:
            add("ERROR", m["file"], code, detail="{}번째 줄: {}".format(no, detail))
        counts = Counter(b[0] for b in boxes)
        for cid in sorted(set(counts) - placed):
            detail = "배치표에 없는 클래스"
            base = cl.defect_of.get(cid)
            if base is not None and base in placed:
                detail += " (정상 {}만 배치함 → 정상·불량 혼동 가능)".format(cl.name11(base))
            normal_defects = [d for d, b in cl.defect_of.items() if b == cid and d in placed]
            if normal_defects:
                detail += " (불량 {}을 배치함 → 정상·불량 혼동 가능)".format(
                    ", ".join(cl.name11(d) for d in normal_defects))
            add("ERROR", m["file"], "UNEXPECTED_CLASS", cid, detail)
        for cid in sorted(placed - set(counts)):
            add("WARN", m["file"], "MISSING_CLASS", cid, "배치했지만 박스 없음 (화면 밖이면 정상)")
        for cid, c in sorted(counts.items()):
            if c > 1:
                add("WARN", m["file"], "DUPLICATE_CLASS", cid, "박스 {}개".format(c))

    for stem in sorted(set(labels) - seen):
        add("WARN", os.path.basename(labels[stem]), "NO_METADATA", detail="metadata.csv에 없는 라벨")

    write_csv(args.out, FIELDS, rows)
    errors = sum(r["level"] == "ERROR" for r in rows)
    warns = len(rows) - errors
    print("검사한 이미지 {}장, 라벨 파일 {}개".format(checked, len(labels)))
    print("오류 {}건, 경고 {}건 → {}".format(errors, warns, args.out))
    for (level, code), c in sorted(Counter((r["level"], r["code"]) for r in rows).items()):
        print("  {:5} {:17} {}".format(level, code, c))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
