#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""여러 촬영 결과 폴더의 web/scene.js 를 모아 웹 페이지(claude.ai 아티팩트)용 데이터 묶음을 만든다. Python 3.6.

사용 흐름 (2026-12-03 정함): 촬영은 stereo_capture.py 가 하고, 결과 폴더마다 web/scene.js 가 생긴다.
사용자가 "웹에 올려 줘" 라고 하면 Claude 가 이 스크립트로 묶음을 만들고 그 폴더를 아티팩트에 게시한다. 자동으로 올라가지는 않는다.

  python3 make_web_index.py runs/pair_A runs/pair_B --label "종이컵" --label "비타500" --out web_all
  python3 make_web_index.py --all --out web_all          # runs/ 아래 web/scene.js 가 있는 폴더 전부 (폴더 이름이 라벨)
  python3 make_web_index.py --list                       # 올릴 수 있는 폴더 목록

만드는 것 (out 폴더):
  index.json                 [{"key", "label", "time", "file", "note"}]  - 페이지가 먼저 읽는 목록
  scene_<key>.json           scene.js 의 내용 그대로(JSON). 높이 맵 5 mm·2 mm, 색 점군, 자동 물체 표, 촬영 조건, 마커
index.json 의 note 는 사람이 적는 설명(실제 높이 등). 이미 있는 index.json 의 note 는 같은 key 면 유지한다.
"""
from __future__ import print_function
import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_scene(folder):
    path = os.path.join(folder, "web", "scene.js")
    if not os.path.exists(path):
        return None
    text = open(path, encoding="utf-8").read().strip()
    text = text[text.index("{"):text.rindex("}") + 1]
    return json.loads(text)


def key_of(folder):
    name = os.path.basename(os.path.normpath(folder))
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="*", help="결과 폴더 (web/scene.js 가 있어야 함)")
    ap.add_argument("--all", action="store_true", help="runs/ 아래 전부")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--label", action="append", default=[], help="폴더 순서대로 라벨 (없으면 폴더 이름)")
    ap.add_argument("--out", default=os.path.join(HERE, "web_all"))
    a = ap.parse_args()
    folders = list(a.folders)
    if a.all or a.list:
        folders = sorted(d for d in glob.glob(os.path.join(HERE, "runs", "*")) if os.path.exists(os.path.join(d, "web", "scene.js")))
    if a.list:
        for d in folders:
            sc = load_scene(d)
            print("%-45s %s  %s" % (os.path.relpath(d, HERE), sc["meta"].get("time", ""), sc["meta"].get("fit", "")))
        return 0
    if not folders:
        sys.exit("폴더를 지정하거나 --all 을 주세요 (--list 로 확인).")
    os.makedirs(a.out, exist_ok=True)
    old = {}
    idx_path = os.path.join(a.out, "index.json")
    if os.path.exists(idx_path):
        try:
            old = {e["key"]: e for e in json.load(open(idx_path, encoding="utf-8"))}
        except Exception:
            old = {}
    index = []
    for i, d in enumerate(folders):
        sc = load_scene(d)
        if sc is None:
            print("건너뜀 (web/scene.js 없음, stereo_capture.py --pair-only 로 만들 수 있음):", d)
            continue
        key = key_of(d)
        label = a.label[i] if i < len(a.label) else os.path.basename(os.path.normpath(d))
        fname = "scene_%s.json" % key
        with open(os.path.join(a.out, fname), "w", encoding="utf-8") as f:
            json.dump(sc, f, ensure_ascii=False, separators=(",", ":"))
        entry = dict(key=key, label=label, time=sc["meta"].get("time", ""), file=fname, note=old.get(key, {}).get("note", ""))
        index.append(entry)
        print("%-45s -> %s (%d KB)" % (os.path.relpath(d, HERE), fname, os.path.getsize(os.path.join(a.out, fname)) // 1024))
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    print("index.json: %d 장면 -> %s" % (len(index), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
