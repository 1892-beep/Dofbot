#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""보조 마커(42~47 등) 위치 등록 - 자로 재지 않고 사진으로. Python 3.6.

원리: 매트 마커(위치를 아는 것)가 2개 이상 보이는 사진에서 카메라 자세를 풀고, 같은 사진에 보이는 새 마커의 네 코너를
바닥 평면(z=0)으로 역투영하면 매트 좌표가 나온다. 여러 사진의 값을 중앙값으로 합치고 퍼짐을 보고한다.
한 번 등록한 마커도 "아는 마커" 가 되므로, 매트 마커가 안 보이는 구석 사진은 이미 등록된 보조 마커로 자세를 풀어 연쇄 등록할 수 있다.

절차 (2026-12-03)
  1. 마커를 붙인다 (테이프, 매트 마커와 같은 방향: 위쪽 = 로봇 정면 +Y, 종이가 평평하게).
  2. 사진을 모은다: python3 stereo_capture.py --execute --scan=-50,-25,0,25,50 --no-pair   (out_pair/scan/c*/A.jpg, B.jpg)
  3. python3 register_aux.py out_pair/scan [--ids 42 43 44 45 46 47] [--dry]
     → ~/src/calib/aux_markers.json 에 {"markers": {"42": [[x,y],...TL,TR,BR,BL]}} 로 저장. jetson_adapter.load_defaults 가 자동으로 합친다.
  4. 확인: python3 register_aux.py --check out_pair/scan   (등록된 마커로 자세를 풀어 매트 마커 재투영 오차를 본다)
사진은 폴더(재귀로 *.jpg) 나 파일을 여러 개 줄 수 있다.
"""
from __future__ import print_function
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import jetson_adapter as JA      # noqa: E402  (calib_all, motion_stereo 경로 설정 포함)
import calib_all                 # noqa: E402
import motion_stereo as ms       # noqa: E402

AUX_JSON = os.path.join(JA.CALIB_DIR, "aux_markers.json")


def collect(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "**", "*.jpg"), recursive=True))
        elif os.path.exists(p):
            out.append(p)
    return out


def load_aux():
    if not os.path.exists(AUX_JSON):
        return {}
    return {int(k): np.array(v, float) for k, v in json.load(open(AUX_JSON))["markers"].items()}


def main():
    import cv2
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="사진 파일 또는 폴더")
    ap.add_argument("--ids", type=int, nargs="*", default=list(range(40, 48)), help="등록할 마커 id (기본 40~47)")
    ap.add_argument("--min-known", type=int, default=2, help="자세를 풀 때 필요한 아는 마커 수")
    ap.add_argument("--max-reproj", type=float, default=3.0, help="자세 재투영 오차(px)가 이보다 크면 그 사진은 안 씀")
    ap.add_argument("--dry", action="store_true", help="파일에 쓰지 않음")
    ap.add_argument("--check", action="store_true", help="등록 대신 검증: 보조 마커만으로 자세를 풀어 매트 마커 재투영 오차")
    a = ap.parse_args()

    cam = ms.load_calib(JA.CAMERA_YAML)
    layout = {int(k): v[:, :2] for k, v in ms.load_markers(JA.LAYOUT_JSON).items()}   # id -> (4,2) 매트 mm
    aux = load_aux()
    known = dict(layout)
    known.update(aux)
    files = collect(a.paths)
    if not files:
        sys.exit("사진이 없습니다.")
    det = calib_all.make_detector()
    found = {}            # id -> [ (4,2) 추정 코너 ... ]

    def solve(ids_corners, use_ids):
        obj = np.vstack([known[i] for i, _ in ids_corners if i in use_ids])
        img = np.vstack([c for i, c in ids_corners if i in use_ids])
        rv, tv = calib_all.solve_pose(obj, img, cam.K, cam.dist)
        proj, _ = cv2.projectPoints(np.c_[obj, np.zeros(len(obj))], rv, tv, cam.K, cam.dist)
        return rv, tv, float(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean())

    for f in files:
        g = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
        corners, ids = det(g)
        if ids is None:
            continue
        ic = [(int(i), np.asarray(c, float).reshape(4, 2)) for c, i in zip(corners, np.asarray(ids).ravel())]
        if a.check:
            auxs = [i for i, _ in ic if i in aux]
            mats = [i for i, _ in ic if i in layout]
            if len(auxs) >= 1 and len(mats) >= 1:
                rv, tv, _ = solve(ic, set(aux))
                obj = np.vstack([layout[i] for i in mats]); img = np.vstack([c for i, c in ic if i in layout])
                proj, _ = cv2.projectPoints(np.c_[obj, np.zeros(len(obj))], rv, tv, cam.K, cam.dist)
                err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean()
                print("%-50s 보조 %s 로 푼 자세 → 매트 %s 재투영 %.2f px" % (os.path.relpath(f), auxs, mats, err))
            continue
        use = [i for i, _ in ic if i in known and i not in a.ids]
        new = [(i, c) for i, c in ic if i in a.ids]
        if len(use) < a.min_known or not new:
            continue
        rv, tv, err = solve(ic, set(use))
        if err > a.max_reproj:
            print("%-50s 자세 재투영 %.1f px 커서 제외 (마커 %s)" % (os.path.relpath(f), err, use))
            continue
        for i, c in new:
            xy = calib_all.px_to_world(c, cam.K, cam.dist, rv, tv, z=0.0)
            found.setdefault(i, []).append(xy)
            print("%-50s 아는 마커 %s (%.2f px) → %d 코너 추정, 중심 (%.1f, %.1f)" % (os.path.relpath(f), use, err, i, xy[:, 0].mean(), xy[:, 1].mean()))
    if a.check:
        return 0
    if not found:
        sys.exit("등록할 마커를 찾지 못했습니다 (아는 마커 2개 이상과 새 마커가 같은 사진에 있어야 함).")
    result = dict(aux)
    print("\n등록 결과 (매트 좌표 mm):")
    for i in sorted(found):
        arr = np.array(found[i])                 # (n,4,2)
        med = np.median(arr, axis=0)
        spread = np.linalg.norm(arr - med, axis=2).mean(axis=1)
        side = np.linalg.norm(med[0] - med[1])
        print("  id %d: 사진 %d장, 중심 (%.1f, %.1f), 한 변 %.1f mm (인쇄 40), 사진 간 퍼짐 평균 %.1f / 최대 %.1f mm%s"
              % (i, len(arr), med[:, 0].mean(), med[:, 1].mean(), side, spread.mean(), spread.max(), "  ← 퍼짐 큼, 사진 확인" if spread.max() > 5 else ""))
        result[i] = med
    if a.dry:
        print("(--dry: 저장 안 함)")
        return 0
    with open(AUX_JSON, "w", encoding="utf-8") as fp:
        json.dump({"frame": "origin=base center, +X right, +Y robot forward, mm (calib_all register)", "markers": {str(k): np.round(v, 2).tolist() for k, v in result.items()}}, fp, ensure_ascii=False, indent=1)
    print("저장:", AUX_JSON, "(마커 %d개)" % len(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
