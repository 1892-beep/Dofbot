#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""태블릿(IP Webcam) 정지 사진 수신 + 매트 좌표 자세. Python 3.6, 표준 라이브러리 + OpenCV. 팔은 쓰지 않는다.

작업지시서 부록 A 의 tablet_cam.py 를 이 태블릿에서 확인한 내용(2026-12-08)으로 고친 것:
- /shot.jpg 만 쓴다(1920x1080, 한 장 0.03~0.1초). /photo.jpg 는 같은 해상도에 0.8초라 쓰지 않는다.
- 제한 시간을 짧게(요청당 1초 x 최대 2번): 태블릿이 꺼져 있어도 약 2초 안에 실패를 알린다(폴백용).
- 보정 파일의 해상도와 받은 사진이 다르면 오류.
- pose(): 바닥 마커(매트 + 보조)로 매트 → 카메라 자세를 푼다. 좌표계는 팔 카메라와 같은 매트 좌표(mm, 원점 = 베이스 중심).

    from tablet_cam import TabletCam
    cam = TabletCam("192.168.219.103")          # 보정은 multiview/calib/tablet_calib.yaml
    img = cam.grab()                             # BGR
    pose, info = cam.pose(img)                   # motion_stereo.Pose (p_cam = R p_mat + t), {"markers_used", "reproj_err_px"}

    python3 tablet_cam.py 192.168.219.103        # 한 장 받아 runs/tablet_<시각>/frame.jpg + frame.json(자세·보정·설정) 저장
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
ROOT = os.path.dirname(HERE)
SRC = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(SRC, "motion_stereo"))
import jetson_adapter as JA      # noqa: E402  (마커 검출기 등록, 마커 지도)
import motion_stereo as ms       # noqa: E402

CALIB_YAML = os.path.join(ROOT, "calib", "tablet_calib.yaml")


class TabletCam(object):
    def __init__(self, ip, port=8080, timeout=1.0, retries=2, calib=CALIB_YAML):
        self.base = "http://%s:%d" % (ip, port)
        self.timeout, self.retries = float(timeout), int(retries)
        self.calib_path = calib
        self.cam = ms.load_calib(calib) if calib and os.path.exists(calib) else None     # motion_stereo.CameraModel
        self._markers = None

    def _get(self, path, timeout=None):
        return urllib.request.urlopen(self.base + path, timeout=timeout or self.timeout).read()

    def is_alive(self):
        try:
            self._get("/status.json")
            return True
        except Exception:
            return False

    def settings(self):
        return json.loads(self._get("/status.json").decode())["curvals"]

    def set(self, name, value):
        self._get("/settings/%s?set=%s" % (name, value))

    def grab(self):
        """한 장(BGR). 실패하면 RuntimeError (최대 timeout x retries 초)."""
        last = None
        for _ in range(self.retries):
            try:
                img = cv2.imdecode(np.frombuffer(self._get("/shot.jpg"), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("JPEG 디코딩 실패")
                break
            except Exception as e:
                last, img = e, None
        if img is None:
            raise RuntimeError("태블릿 프레임 수신 실패 (%s): %s" % (self.base, last))
        h, w = img.shape[:2]
        if self.cam is not None and tuple(self.cam.size) != (w, h):
            raise RuntimeError("해상도 불일치: 받은 %dx%d, 보정 %dx%d" % (w, h, self.cam.size[0], self.cam.size[1]))
        return img

    def grab_fresh(self, settle=0.2):
        """설정을 바꾼 직후나 장면이 막 멈춘 뒤: 한 장 버리고 settle 초 뒤의 것을 받는다."""
        self.grab()
        time.sleep(settle)
        return self.grab()

    def pose(self, img, min_markers=2):
        """(Pose 또는 None, 정보). 보정 파일이 있어야 한다."""
        if self.cam is None:
            raise RuntimeError("태블릿 보정 파일이 없습니다: %s" % self.calib_path)
        if self._markers is None:
            self._markers = JA.load_defaults()[1]
        return ms.estimate_pose_aruco(img, self.cam, self._markers, min_markers)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ip")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--calib", default=CALIB_YAML)
    ap.add_argument("--out", default=None, help="저장 폴더 (기본 multiview/runs/tablet_<시각>)")
    args = ap.parse_args()
    cam = TabletCam(args.ip, args.port, calib=args.calib)
    t0 = time.time()
    try:
        img = cam.grab_fresh()
    except RuntimeError as e:
        print("%s (%.1f초)" % (e, time.time() - t0))
        return 1
    t_grab = time.time() - t0
    out = args.out or os.path.join(ROOT, "runs", time.strftime("tablet_%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "frame.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    st = cam.settings()
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": cam.base, "size": [img.shape[1], img.shape[0]],
           "settings": {k: st.get(k) for k in ("video_size", "focusmode", "focus_distance", "quality", "antibanding", "orientation")},
           "calib": None, "pose": None}
    print("받음: %dx%d, %.2f초 → %s" % (img.shape[1], img.shape[0], t_grab, out))
    if cam.cam is None:
        print("보정 파일이 없어 자세는 풀지 않았습니다 (%s)" % args.calib)
    else:
        rec["calib"] = {"file": os.path.relpath(args.calib, ROOT), "K": cam.cam.K.tolist(), "dist": cam.cam.dist.tolist()}
        t0 = time.time()
        pose, info = cam.pose(img)
        if pose is None:
            print("마커 %d개 - 자세를 풀 수 없음" % len(info["markers_used"]))
        else:
            C = -pose.R.T.dot(pose.t)
            rec["pose"] = {"frame": "mat mm (p_cam = R p_mat + t)", "R": pose.R.tolist(), "t": pose.t.tolist(), "center": C.tolist(),
                           "markers": sorted(info["markers_used"]), "reproj_px": info["reproj_err_px"]}
            print("자세: 마커 %d개, 재투영 %.2f px, 카메라 위치 매트 X %.0f, Y %.0f, 높이 %.0f mm (%.2f초)"
                  % (len(info["markers_used"]), info["reproj_err_px"], C[0], C[1], C[2], time.time() - t0))
    json.dump(rec, open(os.path.join(out, "frame.json"), "w"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
