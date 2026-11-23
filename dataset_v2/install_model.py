#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Colab 학습 결과(dofbot_v2_results.zip)를 Jetson 에 설치하고 TensorRT 엔진을 만든다.

    python3 install_model.py ~/dofbot_v2_results.zip                 # → ~/dofbot_ai/yolo_v5n_v2_YYYYMMDD/
    python3 install_model.py results.zip --name yolo_v5n_v2_try2
    python3 install_model.py results.zip --no-build                  # ONNX 만 풀고 엔진은 안 만듦

하는 일: zip 안의 best.onnx / best.onnx.json / classes.txt 를 꺼내 해시·클래스표(7종 또는 11종)·입력 크기를 확인하고,
`final_20261119_82tlth/vision.py build` 와 같은 함수로 FP16 엔진을 만든다(Jetson Nano 에서 약 9분). 끝나면 쓰는 법을 출력한다.
로봇팔·카메라는 쓰지 않는다.
"""
from __future__ import print_function
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(os.path.dirname(HERE), "final_20261119_82tlth")
AI_DIR = os.path.expanduser("~/dofbot_ai")
NEEDED = ("best.onnx", "best.onnx.json", "classes.txt")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("zip")
    p.add_argument("--name", default=None, help="설치 폴더 이름 (기본 yolo_v5n_v2_오늘날짜)")
    p.add_argument("--no-build", action="store_true")
    p.add_argument("--force", action="store_true", help="같은 이름 폴더가 있으면 덮어쓴다")
    args = p.parse_args()

    if FINAL not in sys.path:
        sys.path.insert(0, FINAL)
    from contract import MODEL_CLASS_SETS  # noqa: E402

    name = args.name or "yolo_v5n_v2_" + datetime.datetime.now().strftime("%Y%m%d")
    dest = os.path.join(AI_DIR, name)
    if os.path.exists(dest):
        if not args.force:
            sys.exit("이미 있음: {} (--force 로 덮어쓰기, --name 으로 다른 이름)".format(dest))
        shutil.rmtree(dest)
    os.makedirs(dest)
    with zipfile.ZipFile(args.zip) as z:
        names = z.namelist()
        missing = [n for n in NEEDED if n not in names]
        if missing:
            sys.exit("zip 에 없음: {}".format(missing))
        for n in names:
            if n.startswith("/") or ".." in n:
                sys.exit("zip 경로 오류: " + n)
        z.extractall(dest)
    onnx = os.path.join(dest, "best.onnx")
    meta_path = os.path.join(dest, "best.onnx.json")
    with open(meta_path, encoding="utf-8-sig") as f:
        meta = json.load(f)
    problems = []
    if tuple(meta.get("classes", ())) not in MODEL_CLASS_SETS:
        problems.append("클래스표가 contract.py 의 CLASSES(7종)/CLASSES11(11종) 과 다름: {}".format(meta.get("classes")))
    if meta.get("size") != 416:
        problems.append("입력 크기가 416 이 아님: {}".format(meta.get("size")))
    actual = sha256(onnx)
    if meta.get("sha256") != actual:
        problems.append("ONNX 해시 불일치 (json {} / 파일 {})".format(str(meta.get("sha256"))[:12], actual[:12]))
    if problems:
        shutil.rmtree(dest)
        sys.exit("설치 중단:\n  " + "\n  ".join(problems))
    print("ONNX 확인: {} ({} KB, sha256 {}...)".format(onnx, os.path.getsize(onnx) // 1024, actual[:12]))
    print("학습 정보: epochs={} commit={} val={}".format(meta.get("epochs"), str(meta.get("yolov5_commit"))[:10], meta.get("val")))

    engine = os.path.join(dest, "best.engine")
    if args.no_build:
        print("엔진은 만들지 않음 (--no-build). 나중에: python3 {}/vision.py build {} {} {}".format(FINAL, onnx, meta_path, engine))
    else:
        import vision  # noqa: E402  (tensorrt 필요)
        print("TensorRT 엔진 생성 중 (Jetson Nano 약 9분)...")
        vision.build(onnx, meta_path, engine)
        print("엔진 완성: {} ({} KB)".format(engine, os.path.getsize(engine) // 1024))
    print()
    print("쓰는 법:")
    print("  카메라 검출 확인:  python3 ~/src/calib/homography/yolo_check.py --model {}".format(engine))
    print("  촬영 UI 후보 모델: python3 ~/src/dataset_v2/capture_ui.py --model {}".format(engine))
    print("  저장 사진 재라벨:  python3 ~/src/dataset_v2/auto_label.py --rerun --model {}".format(engine))
    print("  (yolo_check/pick_yolo 의 기본 모델 경로를 바꾸려면 그 파일의 DEFAULT_MODEL/--model 을 이 경로로)")


if __name__ == "__main__":
    main()
