#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""태블릿(IP Webcam) 초점을 바닥 마커로 잰 거리에 맞춘다. Python 3.6, 표준 라이브러리 + OpenCV. 팔은 쓰지 않는다.

원리 (2026-12-08 실측): 이 앱의 수동 초점 값 focus_distance(0~10)는 1000 / 거리(mm), 즉 디옵터와 같다.
  두 거치 위치에서 선명도를 훑은 최적값(4.6, 2.6)이 마커 자세로 계산한 값과 0.1~0.5 안에서 맞았다.
  마커는 초점이 맞지 않아도 검출되므로(0.0 에서도 검출), 사진 한 장으로 거리를 재고 초점을 정할 수 있다.

순서: /shot.jpg 한 장 → 매트·보조 마커 검출 → 카메라 자세(PnP) → 목표 점(기본 작업 영역 가운데, 매트 X 0, Y 225)까지 광축 거리
      → 초점 값 = 1000 / 거리. --set 이 있어야 태블릿 설정을 바꾼다(초점 모드가 수동(off)이 아니면 함께 바꾼다).
      --sweep 이면 계산값 둘레를 훑어 목표 점 둘레 선명도가 가장 높은 값으로 고른다.
      주의: 목표 점에 물체가 서 있으면 훑기가 그 물체 표면(카메라에 더 가까움)에 끌려간다(2026-12-08: 병이 서 있을 때 계산 2.5, 훑기 3.3).
            작업 영역 바닥 전체에 맞추려면 --sweep 없이 계산값을 쓰고, 훑기는 목표 점을 비운 뒤에 쓴다.

    python3 focus_auto.py 192.168.219.103                 # 거리·권장 초점만 출력
    python3 focus_auto.py 192.168.219.103 --set           # 계산값으로 맞춤
    python3 focus_auto.py 192.168.219.103 --set --sweep   # 계산값 ±0.4 를 0.2 간격으로 훑어 가장 선명한 값으로

태블릿 내부 파라미터 보정 전이라 초점거리(px)는 재투영 오차가 가장 작은 값을 훑어 쓴다(왜곡 0, 주점 = 화면 중앙).
보정 파일(--calib, motion_stereo.load_calib 형식)이 있으면 그것을 쓴다.
"""
from __future__ import print_function
import argparse
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SRC, "motion_stereo"))
import jetson_adapter as JA      # noqa: E402  (마커 검출기 등록, 마커 지도)
import motion_stereo as ms       # noqa: E402

FOCUS_MIN, FOCUS_MAX = 0.0, 10.0


class Tablet(object):
    def __init__(self, ip, port=8080, timeout=5.0):
        self.base, self.timeout = "http://%s:%d" % (ip, port), timeout

    def get(self, path):
        return urllib.request.urlopen(self.base + path, timeout=self.timeout).read()

    def settings(self):
        return json.loads(self.get("/status.json").decode())["curvals"]

    def set(self, name, value):
        self.get("/settings/%s?set=%s" % (name, value))

    def shot(self):
        self.get("/shot.jpg")                                  # 설정을 바꾼 직후의 묵은 프레임을 버린다
        time.sleep(0.2)
        img = cv2.imdecode(np.frombuffer(self.get("/shot.jpg"), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("JPEG 디코딩 실패")
        return img


def solve_pose(img, marker_map, calib=None):
    """(Pose, CameraModel, 정보). 보정이 없으면 초점거리를 훑어 재투영 오차가 가장 작은 값을 쓴다. 마커가 모자라면 Pose 는 None."""
    h, w = img.shape[:2]
    if calib is not None:
        cam = ms.load_calib(calib, size=(w, h))
        if tuple(cam.size) != (w, h):
            raise RuntimeError("해상도 불일치: 받은 %dx%d, 보정 %dx%d" % (w, h, cam.size[0], cam.size[1]))
        pose, info = ms.estimate_pose_aruco(img, cam, marker_map)
        return pose, cam, info
    best = (None, None, {"markers_used": [], "reproj_err_px": None})
    for f in range(900, 2601, 50):
        cam = ms.CameraModel([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], np.zeros(5), (w, h))
        pose, info = ms.estimate_pose_aruco(img, cam, marker_map)
        if pose is None:
            return None, None, info
        if best[0] is None or info["reproj_err_px"] < best[2]["reproj_err_px"]:
            best = (pose, cam, info)
    return best


def sharpness(img, cam, pose, target, half=140):
    """목표 점(매트 mm)이 찍힌 자리 둘레 (2*half)^2 px 의 Laplacian 분산"""
    p, _ = cv2.projectPoints(np.array([target], float), cv2.Rodrigues(pose.R)[0], pose.t, cam.K, cam.dist)
    u, v = [int(round(x)) for x in p.ravel()]
    h, w = img.shape[:2]
    u, v = min(max(u, half), w - half), min(max(v, half), h - half)
    g = cv2.cvtColor(img[v - half:v + half, u - half:u + half], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ip")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--target", type=float, nargs=2, default=[0.0, 225.0], metavar=("X", "Y"), help="초점을 맞출 매트 좌표 mm (기본 작업 영역 가운데)")
    ap.add_argument("--calib", default=None, help="태블릿 카메라 보정 파일 (없으면 초점거리 근사)")
    ap.add_argument("--set", action="store_true", help="태블릿 초점 설정을 바꾼다 (없으면 출력만)")
    ap.add_argument("--sweep", action="store_true", help="계산값 둘레를 훑어 가장 선명한 값으로 (--set 필요)")
    ap.add_argument("--span", type=float, default=0.4)
    ap.add_argument("--step", type=float, default=0.2)
    args = ap.parse_args()

    tab = Tablet(args.ip, args.port)
    cur = tab.settings()
    print("현재: 초점 모드 %s, 초점 값 %s, 해상도 %s" % (cur.get("focusmode"), cur.get("focus_distance"), cur.get("video_size")))
    _, mm = JA.load_defaults()
    img = tab.shot()
    pose, cam, info = solve_pose(img, mm, args.calib)
    print("마커 %d개 %s" % (len(info["markers_used"]), sorted(info["markers_used"])))
    if pose is None:
        print("마커가 2개 미만이라 거리를 잴 수 없습니다. 태블릿 위치를 바꾸거나 초점을 손으로 맞추세요.")
        return 1
    C = -pose.R.T.dot(pose.t)
    target = (args.target[0], args.target[1], 0.0)
    depth = float((pose.R.dot(np.array(target)) + pose.t)[2])
    print("재투영 %.2f px (f %.0f px%s) | 카메라 위치 매트 X %.0f, Y %.0f, 높이 %.0f mm"
          % (info["reproj_err_px"], cam.K[0, 0], "" if args.calib else ", 근사", C[0], C[1], C[2]))
    if depth <= 50:
        print("목표 점이 카메라 뒤이거나 너무 가깝습니다 (광축 거리 %.0f mm)." % depth)
        return 1
    want = round(min(FOCUS_MAX, max(FOCUS_MIN, 1000.0 / depth)), 1)
    print("목표 (X %.0f, Y %.0f) 까지 광축 거리 %.0f mm → 초점 값 %.1f" % (target[0], target[1], depth, want))
    if not args.set:
        print("출력만 했습니다. 맞추려면 --set")
        return 0
    if cur.get("focusmode") != "off":
        tab.set("focusmode", "off")
        time.sleep(1.0)
    best = want
    if args.sweep:
        scores = {}

        def measure(v):
            v = round(min(FOCUS_MAX, max(FOCUS_MIN, v)), 1)
            if v not in scores:
                tab.set("focus_distance", "%.2f" % v)
                time.sleep(1.0)
                scores[v] = sharpness(tab.shot(), cam, pose, target)
                print("  %.1f → 선명도 %.0f" % (v, scores[v]))
            return v

        n = int(round(args.span / args.step))
        for k in range(-n, n + 1):
            measure(want + k * args.step)
        for _ in range(8):                                   # 가장 선명한 값이 훑은 범위의 끝이면 그 쪽으로 더 넓힌다
            best = max(scores, key=lambda v: scores[v])
            edge = best + args.step if best >= max(scores) else (best - args.step if best <= min(scores) else None)
            if edge is None or not (FOCUS_MIN <= edge <= FOCUS_MAX):
                break
            measure(edge)
        best = max(scores, key=lambda v: scores[v])
    tab.set("focus_distance", "%.2f" % best)
    time.sleep(1.0)
    got = tab.settings()
    s = sharpness(tab.shot(), cam, pose, target)
    print("맞춤: 초점 모드 %s, 초점 값 %s (목표 둘레 선명도 %.0f)" % (got.get("focusmode"), got.get("focus_distance"), s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
