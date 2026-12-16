# -*- coding: utf-8 -*-
"""뷰어 장면 파일(web/data/scene_*.json) 읽기 (2026-12-16).

하드웨어 없이 저장된 장면만으로 맵을 만들기 위한 입력 계층이다. 장면 파일은 web/make_scene.py 가 만든 것으로,
점군은 int16(xyz, scale 배) + base64, 색은 uint8 base64 다. 좌표는 매트 mm (원점 로봇 베이스, X 오른쪽, Y 정면, Z 위).
Python 3.6, numpy 만.
"""
from __future__ import print_function
import base64
import json

import numpy as np


def _cloud(c):
    if not c or not c.get("xyz"):
        return None, None
    q = np.frombuffer(base64.b64decode(c["xyz"]), dtype=np.int16).reshape(-1, 3).astype(np.float32) * float(c.get("scale", 1.0))
    rgb = np.frombuffer(base64.b64decode(c["rgb"]), dtype=np.uint8).reshape(-1, 3) if c.get("rgb") else None
    return q, rgb


def pack_cloud(xyz, rgb=None, scale=0.5):
    """numpy 점군 → 장면 파일의 cloud 형식 (뷰어가 그대로 읽는다)."""
    q = np.clip(np.round(np.asarray(xyz, np.float64) / scale), -32000, 32000).astype(np.int16)
    out = {"n": int(len(q)), "scale": scale, "xyz": base64.b64encode(q.tobytes()).decode("ascii")}
    if rgb is not None:
        out["rgb"] = base64.b64encode(np.asarray(rgb, np.uint8).tobytes()).decode("ascii")
    return out


class Scene(object):
    """장면 하나. tablet/arm/model: (N,3) float32 매트 mm 또는 None."""

    def __init__(self, path):
        self.path = path
        with open(path, "r") as f:
            self.raw = json.load(f)
        r = self.raw
        self.meta = r.get("meta", {})
        self.tablet, self.tablet_rgb = _cloud(r.get("cloud"))
        self.arm, self.arm_rgb = _cloud(r.get("cloud_arm"))
        self.model, self.model_rgb = _cloud(r.get("cloud_model"))
        self.cam = np.array(r["cam"]["center"], np.float64) if r.get("cam") else None    # 태블릿 렌즈 위치 (매트 mm)
        self.detections = r.get("detections") or []       # 팔 카메라 검출 [{id, cls, mat:[X,Y], h?}]
        self.objects = r.get("objects") or []             # 태블릿 측정 [{id, cls, base_xy, height_*, width_mm, flags}]
        self.models = r.get("models") or []               # 품목 모델 맞춤 [{id, variant, center_xy, yaw_deg, fitted}]
        self.arm_info = r.get("arm")                      # 팔 스캔 정보 (centers, yaw ...) 또는 None

    def key(self):
        return "%s_%s" % (self.meta.get("folder", "scene"), self.meta.get("tag", ""))

    def summary(self):
        return "%s: 태블릿 %s점, 팔 %s점, 모델 %s점, 검출 %d, 측정 %d, 맞춤 %d" % (
            self.key(), "-" if self.tablet is None else len(self.tablet), "-" if self.arm is None else len(self.arm),
            "-" if self.model is None else len(self.model), len(self.detections), len(self.objects), len(self.models))
