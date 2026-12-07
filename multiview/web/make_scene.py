#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""태블릿 점군(depth_probe.py 결과)을 웹 뷰어(web/index.html)용 데이터 묶음으로 만든다. Python 3.6, Jetson 에서 실행.

  python3 make_scene.py ../runs/pair_20261208_042726 --label "물체 5개 (작업 칸)"
  python3 make_scene.py ../runs/tablet_A ../runs/pair_B --label "A" --label "B" --tag base
  python3 make_scene.py --list                 # 점군이 있는 폴더 목록

읽는 것 (폴더마다): depth_points_<꼬리표>.ply, depth_summary_<꼬리표>.json, frame.json, frame.jpg, (있으면) detections.json, arm.jpg
만드는 것 (--out, 기본 web/data): index.json [{key, label, time, file, note}], scene_<key>.json
  scene: meta(시각·모델·바닥 오차·태블릿 위치), cloud(xyz int16 0.5 mm 단위·rgb, base64), objects(depth_summary 그대로),
         detections(팔 카메라 검출), markers(매트 마커 네 귀), cam(태블릿 위치와 시야 네 귀), photos(줄인 사진)
index.json 의 note 는 사람이 적는 설명이며 같은 key 면 유지한다. 게시(아티팩트)는 자동으로 하지 않는다.
"""
from __future__ import print_function
import argparse
import base64
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "runs")
SRC = os.path.dirname(os.path.dirname(HERE))


def read_ply(path):
    b = open(path, "rb").read()
    i = b.index(b"end_header\n") + 11
    return np.frombuffer(b[i:], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])


def photo(path, width):
    if not os.path.exists(path):
        return None
    img = cv2.imread(path)
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, int(round(h * width / float(w)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def marker_corners():
    """매트 위(z = 0) 마커의 네 귀 {id: [[x, y] * 4]}. 대회용 코드는 읽기만 한다."""
    try:
        sys.path.insert(0, os.path.join(SRC, "motion_stereo"))
        import jetson_adapter
        _, mm = jetson_adapter.load_defaults()
    except Exception as e:  # 마커 없이도 뷰어는 동작한다
        print("마커 배치를 읽지 못함 (%s) → 마커 없이 만듦" % e)
        return {}
    out = {}
    for k, c in mm.items():
        c = np.asarray(c, float)
        if np.abs(c[:, 2]).max() < 1.0:
            out[str(int(k))] = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in c]
    return out


def build(folder, tag, markers):
    ply = os.path.join(folder, "depth_points_%s.ply" % tag)
    if not os.path.exists(ply):
        return None
    a = read_ply(ply)
    summ = json.load(open(os.path.join(folder, "depth_summary_%s.json" % tag), encoding="utf-8"))
    fr = json.load(open(os.path.join(folder, "frame.json"), encoding="utf-8"))
    xyz = np.clip(np.round(np.c_[a["x"], a["y"], a["z"]] * 2.0), -32000, 32000).astype("<i2")
    rgb = np.c_[a["r"], a["g"], a["b"]].astype(np.uint8)
    K = np.asarray(fr["calib"]["K"], float)
    R = np.asarray(fr["pose"]["R"], float)
    C = np.asarray(fr["pose"]["center"], float)
    w, h = fr["size"]
    corners = []
    for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
        d = R.T.dot(np.linalg.inv(K).dot([u, v, 1.0]))
        corners.append([round(float(x), 1) for x in C + d * 70.0])
    dets = []
    dpath = os.path.join(folder, "detections.json")
    if os.path.exists(dpath):
        d = json.load(open(dpath, encoding="utf-8"))
        dets = d.get("objects", d) if isinstance(d, dict) else d
    seen = set(fr["pose"].get("markers", []))
    fl = summ["floor"]
    return {
        "meta": {"time": fr.get("time", ""), "folder": os.path.basename(os.path.normpath(folder)), "tag": tag,
                 "points": int(len(a)), "above_10mm": int((a["z"] > 10).sum()),
                 "floor_median_mm": fl["inlier_abs_median_mm"], "floor_p90_mm": fl["inlier_abs_p90_mm"],
                 "tablet_markers": len(seen), "reproj_px": round(fr["pose"]["reproj_px"], 2),
                 "arm_detections": len(dets), "edge": summ.get("edge", {}).get("thr")},
        "cloud": {"n": int(len(a)), "scale": 0.5, "xyz": base64.b64encode(xyz.tobytes()).decode("ascii"),
                  "rgb": base64.b64encode(rgb.tobytes()).decode("ascii")},
        "objects": summ.get("objects", []),
        "upright": summ.get("upright"),
        "detections": [{"id": d.get("id"), "cls": d.get("cls"), "mat": d.get("mat")} for d in dets],
        "markers": {k: {"c": v, "seen": int(k) in seen} for k, v in markers.items()},
        "cam": {"center": [round(float(x), 1) for x in C], "corners": corners},
        "photos": {"tablet": photo(os.path.join(folder, "frame.jpg"), 480), "arm": photo(os.path.join(folder, "arm.jpg"), 480)},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tag", default="base", help="depth_points_<꼬리표>.ply 의 꼬리표")
    ap.add_argument("--label", action="append", default=[], help="폴더 순서대로 라벨")
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    a = ap.parse_args()
    if a.list:
        for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
            tags = sorted(os.path.basename(p)[len("depth_points_"):-4] for p in glob.glob(os.path.join(d, "depth_points_*.ply")))
            if tags:
                print("%-28s %s" % (os.path.basename(d), " ".join(tags)))
        return 0
    if not a.folders:
        sys.exit("폴더를 지정하세요 (--list 로 확인).")
    os.makedirs(a.out, exist_ok=True)
    idx_path = os.path.join(a.out, "index.json")
    old = []
    if os.path.exists(idx_path):
        old = json.load(open(idx_path, encoding="utf-8"))
    by_key = {e["key"]: e for e in old}
    markers = marker_corners()
    for i, d in enumerate(a.folders):
        sc = build(d, a.tag, markers)
        if sc is None:
            print("건너뜀 (depth_points_%s.ply 없음, 노트북에서 depth_probe.py 를 먼저 실행):" % a.tag, d)
            continue
        key = re.sub(r"[^A-Za-z0-9_-]", "_", sc["meta"]["folder"] + "_" + a.tag)
        fname = "scene_%s.json" % key
        with open(os.path.join(a.out, fname), "w", encoding="utf-8") as f:
            json.dump(sc, f, ensure_ascii=False, separators=(",", ":"))
        e = by_key.get(key, {})
        entry = dict(key=key, label=a.label[i] if i < len(a.label) else e.get("label", sc["meta"]["folder"]),
                     time=sc["meta"]["time"], file=fname, note=e.get("note", ""))
        if key in by_key:
            old[[x["key"] for x in old].index(key)] = entry
        else:
            old.append(entry)
        by_key[key] = entry
        print("%-30s -> %s (%d KB, 점 %d개)" % (sc["meta"]["folder"], fname, os.path.getsize(os.path.join(a.out, fname)) // 1024, sc["cloud"]["n"]))
    old.sort(key=lambda e: e["time"], reverse=True)
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=1)
    print("index.json: %d 장면 -> %s" % (len(old), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
