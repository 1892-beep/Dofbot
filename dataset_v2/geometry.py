# -*- coding: utf-8 -*-
"""격자 칸·물체의 기대 위치를 카메라 영상에 투영한다 (관측 자세 LOOK 의 extrinsics 기준).

calib/calib_all.py 의 보정값(camera_calib.yaml, extrinsics.yaml)을 calib_bridge 를 통해 쓴다.
관측 자세가 보정 때와 다르면 투영이 맞지 않는다 (CLAUDE.md '관측 자세와 좌표 보정').
"""
from __future__ import print_function
import math
import os
import sys

import numpy as np

HOMOG = os.path.expanduser("~/src/calib/homography")
if HOMOG not in sys.path:
    sys.path.insert(0, HOMOG)


class SceneGeom(object):
    def __init__(self, cfg, mapper=None):
        if mapper is None:
            import calib_bridge
            mapper = calib_bridge._m()
        self.m = mapper
        # 칸 이름 → 좌표. 보충 설정(plan_config_*.yaml)만의 칸(P3 보강의 n3a 등)도 알도록 모든 설정의 grid 를 합친다
        from v2_common import known_grid
        self.cols, self.rows = known_grid(cfg)
        self.cell_mm = float(cfg["grid"].get("cell_mm", 50))
        # 치수 조회용. 보충 설정(plan_config_*.yaml)에만 있는 물체(원목큐브 변형 등)도 알도록 모든 설정의 objects 를 합친다
        from v2_common import known_objects
        self.objects = dict(known_objects())
        self.objects.update(cfg["objects"])
        self.w, self.h = self.m.size

    def cell_xy(self, cell):
        """칸 이름(A1 등) → 매트 좌표 (X, Y) mm"""
        return self.cols[cell[1:]], self.rows[cell[0]]

    def project(self, pts):
        """[(X, Y, Z) ...] 매트 좌표 → [(u, v) ...] 픽셀 (화면 밖도 그대로)"""
        import cv2
        arr = np.array(pts, float).reshape(-1, 1, 3)
        uv, _ = cv2.projectPoints(arr, self.m.rvec, self.m.tvec, self.m.K, self.m.dist)
        return uv.reshape(-1, 2)

    def cell_polygon(self, cell):
        X, Y = self.cell_xy(cell)
        d = self.cell_mm / 2.0
        return self.project([(X - d, Y - d, 0), (X + d, Y - d, 0), (X + d, Y + d, 0), (X - d, Y + d, 0)])

    def dims(self, item, pose):
        spec = self.objects.get(item)
        if not spec:
            return (40.0, 40.0, 40.0)
        d = spec["dims"].get(pose) or list(spec["dims"].values())[0]
        return tuple(float(v) for v in d)

    def expected_box(self, item, pose, cell, angle, clip=True):
        """계획한 자리의 물체 외형(직육면체)을 투영한 박스 [u0, v0, u1, v1]. 화면 밖은 잘라낸다."""
        X, Y = self.cell_xy(cell)
        lx, ly, lz = self.dims(item, pose)
        a = math.radians(float(angle) if angle not in ("", None) else 0.0)
        ca, sa = math.cos(a), math.sin(a)
        pts = []
        for sx in (-0.5, 0.5):
            for sy in (-0.5, 0.5):
                x, y = sx * lx, sy * ly
                rx, ry = X + x * ca - y * sa, Y + x * sa + y * ca
                pts += [(rx, ry, 0.0), (rx, ry, lz)]
        uv = self.project(pts)
        box = [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
        if clip:
            box = [min(max(box[0], 0), self.w - 1), min(max(box[1], 0), self.h - 1),
                   min(max(box[2], 0), self.w - 1), min(max(box[3], 0), self.h - 1)]
        return [float(v) for v in box]

    def anchor(self, item, pose, cell):
        """물체 중심(높이의 절반)의 픽셀 위치"""
        X, Y = self.cell_xy(cell)
        lz = self.dims(item, pose)[2]
        return tuple(float(v) for v in self.project([(X, Y, lz / 2.0)])[0])

    def heading(self, cell, angle, length_mm=25.0):
        """회전 각도 표시용 화살표: 칸 중앙 → angle 방향 (angle 0 = +X 방향, 반시계)"""
        X, Y = self.cell_xy(cell)
        a = math.radians(float(angle))
        p = self.project([(X, Y, 0.0), (X + length_mm * math.cos(a), Y + length_mm * math.sin(a), 0.0)])
        return tuple(p[0]), tuple(p[1])
