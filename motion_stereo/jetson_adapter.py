# -*- coding: utf-8 -*-
"""Jetson(OpenCV 4.1.1, cv2.aruco 없음) 용 motion_stereo 어댑터.

- calib_all.py 의 내장 ArUco 검출기(_builtin_detect)를 motion_stereo.set_marker_detector 규약으로 감싼다.
  코너 순서: calib_all 은 레이아웃 파일(TL,TR,BR,BL)과 같은 순서로 Mapper.refresh 에서 바로 쓰므로 그대로 둔다.
- import 하는 것만으로 등록된다.  CLI 에서는 --detector jetson_adapter:detect
사용: import jetson_adapter 뒤에 motion_stereo 를 쓰면 된다. calib_all.py 는 ~/src/calib (DOFBOT_CALIB_DIR) 에서 찾는다.
"""
import os
import sys

import numpy as np

CALIB_DIR = os.environ.get("DOFBOT_CALIB_DIR", os.path.expanduser("~/src/calib"))
if CALIB_DIR not in sys.path:
    sys.path.insert(0, CALIB_DIR)
import calib_all  # noqa: E402
import motion_stereo  # noqa: E402

_det = calib_all.make_detector()


def detect(gray):
    """fn(gray) -> (corners, ids). corners: (4,2) float 리스트(TL,TR,BR,BL), ids: int 리스트."""
    corners, ids = _det(gray)
    if ids is None or len(corners) == 0:
        return [], []
    return [np.asarray(c, np.float32).reshape(4, 2) for c in corners], [int(i) for i in np.asarray(ids).ravel()]


motion_stereo.set_marker_detector(detect)

CAMERA_YAML = os.path.join(CALIB_DIR, "camera_calib.yaml")
LAYOUT_JSON = os.path.join(CALIB_DIR, "aruco_mat_layout.json")
EXT_YAML = os.path.join(CALIB_DIR, "extrinsics.yaml")


AUX_JSON = os.path.join(CALIB_DIR, "aux_markers.json")


def load_defaults():
    """(CameraModel, marker_map) 를 ~/src/calib 기본 파일에서. aux_markers.json(register_aux.py 로 등록한 보조 마커)이 있으면 합친다."""
    mm = motion_stereo.load_markers(LAYOUT_JSON)
    if os.path.exists(AUX_JSON):
        import json
        for k, v in json.load(open(AUX_JSON))["markers"].items():
            c = np.asarray(v, float)
            mm[int(k)] = np.c_[c, np.zeros(4)] if c.shape[1] == 2 else c
    return motion_stereo.load_calib(CAMERA_YAML), mm


def extrinsics_cam_center():
    """extrinsics.yaml(관측 자세) 의 카메라 위치 (매트 좌표 mm)."""
    rvec, tvec, _ = calib_all.load_ext(EXT_YAML)
    return calib_all.camera_center(rvec, tvec)


def extrinsics_pose(ms):
    """extrinsics.yaml(관측 자세) 을 motion_stereo.Pose (매트→카메라) 로."""
    import cv2
    rvec, tvec, _ = calib_all.load_ext(EXT_YAML)
    R, _ = cv2.Rodrigues(rvec)
    return ms.Pose(R, np.asarray(tvec).ravel())
