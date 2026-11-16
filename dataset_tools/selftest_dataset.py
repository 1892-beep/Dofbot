#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""데이터셋 도구 자체 시험: 가짜 이미지·라벨로 4개 도구를 돌려 결과를 확인한다. 하드웨어 불필요.

  python3 selftest_dataset.py            # 임시 폴더에서 실행하고 지움
  python3 selftest_dataset.py --keep     # 임시 폴더를 남겨서 직접 볼 수 있게
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

from dataset_common import METADATA_FIELDS, load_classes, read_csv, write_csv

HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


def run(script, *args, expect=0):
    cmd = [sys.executable, os.path.join(HERE, script)] + list(args)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(p.returncode == expect, "{} 종료 코드 {} (기대 {})".format(script, p.returncode, expect))
    if p.returncode != expect:
        print(p.stdout, p.stderr)
    return p


def tree_hash(root):
    h = hashlib.md5()
    for dirpath, dirs, files in sorted(os.walk(root)):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(dirpath, name)
            h.update(os.path.relpath(path, root).encode())
            if os.path.islink(path):
                h.update(os.readlink(path).encode())
            else:
                with open(path, "rb") as f:
                    h.update(f.read())
    return h.hexdigest()


# 장면: (세션, 장면, 배치 클래스, 자세별 라벨)
# 라벨 줄은 (클래스, cx, cy, w, h)
GOOD = 0.5, 0.5, 0.2, 0.2


def box(c, cx=0.5, cy=0.5):
    return (c, cx, cy, 0.2, 0.2)


SCENES = [
    # train: 정상 비타500(3)+탁구공(4)+불량 라벨손상(7)
    ("S01", "S01_sc01", [3, 4, 7], [[box(3), box(4, .2), box(7, .8)],
                                    [box(3), box(4, .2)]]),          # pose2: 7 화면 밖 → MISSING 경고
    # train: 정상 비타500만 놓았는데 defect_label 박스 → 혼동 오류
    ("S02", "S02_sc01", [3, 0], [[box(7), box(0, .2)],
                                 [box(3), box(0, .2), box(0, .8)]]),  # pose2: 0 중복 → 경고
    # val
    ("S09", "S09_sc01", [8, 1], [[box(8), box(1, .2)], [box(8), box(1, .2)]]),
    # test: pose1 라벨 파일 없음, pose2 잘못된 줄들
    ("S10", "S10_sc01", [10, 5], [None, "BAD"]),
]
BAD_LINES = "5 0.5 0.5 0.2\n11 0.5 0.5 0.2 0.2\n5 1.2 0.5 0.2 0.2\n10 0.5 0.5 0.2 0.2\n"


def write_label(path, boxes):
    with open(path, "w", encoding="utf-8") as f:
        for b in boxes:
            f.write("{} {} {} {} {}\n".format(*b))


def build(root):
    raw = os.path.join(root, "raw")
    lab = os.path.join(root, "cvat", "labels", "train")   # CVAT 내보내기 모양
    os.makedirs(lab)
    rows = []
    for sess, scene, placed, poses in SCENES:
        folder = "{}_가짜_배경_조명".format(sess)
        os.makedirs(os.path.join(raw, folder), exist_ok=True)
        for i, labels in enumerate(poses, 1):
            name = "{}_pose{}.jpg".format(scene, i)
            with open(os.path.join(raw, folder, name), "wb") as f:
                f.write(b"\xff\xd8fake" + name.encode())
            stem = name[:-4]
            if labels == "BAD":
                with open(os.path.join(lab, stem + ".txt"), "w") as f:
                    f.write(BAD_LINES)
            elif labels is not None:
                write_label(os.path.join(lab, stem + ".txt"), labels)
            row = {k: "" for k in METADATA_FIELDS}
            row.update(file=name, folder=folder, session=sess, scene=scene, pose_idx=i,
                       classes11=" ".join(str(c) for c in sorted(placed)), mode="selftest")
            rows.append(row)
    with open(os.path.join(lab, "..", "..", "train.txt"), "w") as f:   # CVAT 목록 파일(무시돼야 함)
        f.write("x\n")
    write_csv(os.path.join(raw, "metadata.csv"), METADATA_FIELDS, rows)
    return raw, os.path.join(root, "cvat", "labels")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    cl = load_classes()
    check(cl.map11to7 == [0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6], "classes.yaml 11→7 매핑")
    check(cl.items["비타500_라벨손상"] == 7 and cl.names11[7] == "defect_label", "실물 이름 → ID")

    root = tempfile.mkdtemp(prefix="dt_selftest_")
    try:
        raw, labels = build(root)
        os.chdir(root)

        print("\n[check_labels] 일부러 넣은 오류 찾기")
        run("check_labels.py", "--metadata", "raw/metadata.csv", "--labels", labels, expect=1)
        rep = read_csv("reports/label_check.csv")
        got = {(r["file"], r["code"], r["class_id"]) for r in rep}
        check(("S02_sc01_pose1.jpg", "UNEXPECTED_CLASS", "7") in got, "정상만 놓았는데 불량 박스 → 오류")
        conf = [r for r in rep if r["code"] == "UNEXPECTED_CLASS"]
        check(conf and "혼동" in conf[0]["detail"], "혼동 가능성 문구")
        check(("S01_sc01_pose2.jpg", "MISSING_CLASS", "7") in got, "배치했는데 박스 없음 → 경고")
        check(("S02_sc01_pose2.jpg", "DUPLICATE_CLASS", "0") in got, "같은 클래스 2개 → 경고")
        check(("S10_sc01_pose1.jpg", "NO_LABEL", "") in got, "라벨 파일 없음 → 오류")
        codes = [r["code"] for r in rep if r["file"] == "S10_sc01_pose2.jpg"]
        check(all(c in codes for c in ("BAD_LINE", "BAD_ID", "OUT_OF_RANGE")), "형식·ID·좌표 오류")
        check(not any(r["code"] == "NO_METADATA" for r in rep), "CVAT 목록 파일(train.txt)은 무시")
        levels = {(r["code"], r["level"]) for r in rep}
        check(("MISSING_CLASS", "ERROR") not in levels and ("UNEXPECTED_CLASS", "WARN") not in levels,
              "오류/경고 구분")

        print("\n[split_by_session] 세션으로만 분할")
        run("split_by_session.py", "--images", "raw", "--labels", labels, "--out", "dataset11")
        def ls(p):
            return sorted(os.listdir(p)) if os.path.isdir(p) else []
        check(ls("dataset11/images/train") == ["S01_sc01_pose1.jpg", "S01_sc01_pose2.jpg",
                                               "S02_sc01_pose1.jpg", "S02_sc01_pose2.jpg"], "train = S01, S02")
        check(ls("dataset11/images/val") == ["S09_sc01_pose1.jpg", "S09_sc01_pose2.jpg"], "val = S09")
        check(ls("dataset11/images/test") == ["S10_sc01_pose2.jpg"], "test = S10 (라벨 없는 pose1 제외)")
        check(os.path.exists("dataset11/data.yaml"), "data.yaml(11클래스)")
        run("split_by_session.py", "--images", "raw", "--labels", labels, "--out", "dataset11",
            expect=1)  # 출력 폴더가 비어 있지 않으면 거부

        # merge는 잘못된 줄이 있으면 멈춰야 한다 → 그 상태 그대로 시험
        print("\n[merge_labels] 잘못된 라벨이 있으면 아무것도 쓰지 않음")
        before = tree_hash("dataset11")
        run("merge_labels.py", "--src", "dataset11", "--out", "dataset7_bad", expect=1)
        check(not os.path.exists("dataset7_bad"), "dataset7_bad를 만들지 않음")

        print("\n[merge_labels] 정상 데이터로 다시 (S10 잘못된 라벨 고치고 --link 분할)")
        write_label(os.path.join(labels, "train", "S10_sc01_pose2.txt"), [box(10), box(5, .2)])
        run("split_by_session.py", "--images", "raw", "--labels", labels, "--out", "d11", "--link")
        check(os.path.islink("d11/images/train/S01_sc01_pose1.jpg"), "--link면 심볼릭 링크")
        before = tree_hash("d11")
        run("merge_labels.py", "--src", "d11", "--out", "d7")
        check(tree_hash("d11") == before, "원본 dataset11 변경 없음")
        with open("d7/labels/train/S01_sc01_pose1.txt") as f:
            ids = [int(l.split()[0]) for l in f if l.strip()]
        check(ids == [3, 4, 6], "11→7 변환 (3,4,7 → 3,4,6)")
        with open("d7/labels/test/S10_sc01_pose2.txt") as f:
            check([int(l.split()[0]) for l in f] == [6, 5], "defect_crush(10) → 6")
        img = "d7/images/train/S01_sc01_pose1.jpg"
        with open(img, "rb") as f:
            check(f.read().startswith(b"\xff\xd8fake"), "링크된 이미지가 열림(링크의 링크)")
        names7 = open("d7/data.yaml", encoding="utf-8").read()
        check("nc: 7" in names7 and "6: defect" in names7, "dataset7/data.yaml 7클래스")
        run("merge_labels.py", "--src", "d11", "--out", "d7c", "--copy")
        check(not os.path.islink("d7c/images/train/S01_sc01_pose1.jpg"), "--copy면 실제 파일")

        print("\n[stats]")
        p = run("stats.py", "--data", "d11", "--out", "reports/stats.md")
        md = open("reports/stats.md", encoding="utf-8").read()
        check("| 7 | defect_label | 2 ⚠ | 2 | 0 ✖ | 0 | 0 ✖ | 0 |" in md, "11클래스 칸 + 경고 표시")
        check("| 6 | defect | 2 ⚠ | 2 | 2 | 2 | 1 | 1 |" in md, "7클래스 defect 합산")
        check("| 0 | battery | 2 ⚠ | 3 |" in md, "이미지 수와 박스 수 구분 (중복 박스)")
    finally:
        os.chdir(HERE)
        if args.keep:
            print("\n임시 폴더: " + root)
        else:
            shutil.rmtree(root)

    print("\n결과: " + ("모두 통과" if not FAILS else "실패 {}건: {}".format(len(FAILS), FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
