# -*- coding: utf-8 -*-
"""장면 파일 → 복셀 맵 (2026-12-16).

    python3 build_map.py <scene.json> [--out 폴더] [--cell 5] [--no-prior] [--no-carve]

태블릿 점군은 태블릿 렌즈 위치(장면의 cam.center)에서 시선을 지워 빈 곳/미관측을 가른다. 팔 스캔 점군(있으면)은
관측 자세의 팔 카메라 위치(calib_bridge.camera_base, 없으면 수직 지우기)에서 지운다. 품목 모델(models)이 있으면 그 도형으로,
없으면 팔 카메라 검출 위치에 품목 기본 도형으로 속을 채운다(PRIOR). 가려져 태블릿이 못 잰 물체(건전지)도 이렇게 들어간다.
Python 3.6, numpy 만. 팔·카메라를 쓰지 않는다.
"""
from __future__ import print_function
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "laptop"))
from scene_io import Scene, pack_cloud           # noqa: E402
from voxel_map import VoxelMap, OCC, PRIOR, UNKNOWN, FREE, FLOOR   # noqa: E402

try:
    from model_fit import SHAPES                   # multiview/laptop/model_fit.py (품목 도형)
except Exception:
    SHAPES = {}

PRIOR_EXTRA = 3.0        # 모델을 채울 때 부풀리는 양 mm (두 카메라 위치 차 2~5 mm 를 덮는다)


def shape_for(cls, variant=None, h=None):
    """품목과 놓임새 이름(없으면 높이 h 에 가장 가까운 놓임새, 그것도 없으면 첫 번째)의 (kind, dim)"""
    lst = SHAPES.get(cls)
    if not lst:
        return None
    if variant:
        for name, kind, dim in lst:
            if name == variant:
                return kind, dim
    if h is not None and len(lst) > 1:
        def hz(e):
            kind, dim = e[1], e[2]
            return dim[2] if kind == "box" else (max(z for z, _ in dim) if kind == "rev" else 2 * dim)
        name, kind, dim = min(lst, key=lambda e: abs(hz(e) - h))
        return kind, dim
    return lst[0][1], lst[0][2]


def arm_cam_center():
    """관측 자세의 팔 카메라 위치 (매트 mm). 보정 파일이 없으면 None."""
    try:
        root = os.path.abspath(os.path.join(HERE, "..", ".."))
        os.environ.setdefault("DOFBOT_CALIB_DIR", os.path.join(root, "calib"))
        sys.path.insert(0, os.path.join(root, "calib", "homography"))
        from calib_bridge import camera_base, base_to_mat
        x, y, z = camera_base()
        X, Y = base_to_mat(x, y)
        return np.array([X, Y, z], np.float64)
    except Exception as e:
        return None


def build(scene, cell=5.0, bounds=None, prior=True, carve=True, prior_extra=PRIOR_EXTRA, log=print):
    vm = VoxelMap(bounds=bounds or ((-200.0, 200.0), (0.0, 350.0), (-10.0, 220.0)), cell=cell)
    # 1) 태블릿 점군
    if scene.tablet is not None:
        vm.add_points(scene.tablet, "태블릿")
        if carve and scene.cam is not None:
            corners = (scene.raw.get("cam") or {}).get("corners")
            if corners and len(corners) == 4:
                vm.carve_view(scene.tablet, scene.cam, corners, name="태블릿")
            else:
                vm.carve(scene.tablet, scene.cam, stride=2, name="태블릿")
    # 2) 팔 스캔 점군
    if scene.arm is not None:
        # 스테레오 원본은 바닥 점의 약 8 % 가 10 mm 위에 떠 있고 40 mm 높이의 가짜 덩어리도 있다(09:09 장면 (90, 270)).
        # 태블릿이 있으면 약한 출처로 넣어, 태블릿 시야가 빈 곳으로 본 셀에서는 점유로 치지 않는다. 매끈한 점군(_as)도 같은 취급.
        vm.add_points(scene.arm, "팔 스캔", weak=scene.tablet is not None)
        if carve:
            c = arm_cam_center()
            if c is not None:
                # 1번 회전 중심마다 카메라가 1번 축 둘레를 돈다: 스캔 중심 각도로 돌린 위치에서 지운다
                centers = (scene.arm_info or {}).get("centers") or [0]
                for deg in centers:
                    a = math.radians(float(deg))
                    cx, cy = c[0] * math.cos(a) - c[1] * math.sin(a), c[0] * math.sin(a) + c[1] * math.cos(a)
                    vm.carve(scene.arm, (cx, cy, c[2]), stride=max(2, 2 * len(centers)), name="팔 스캔(1번 %+.0f°)" % float(deg))
            else:
                vm.carve_vertical(scene.arm, name="팔 스캔")
    # 3) 품목 모델 / 검출 사전 정보
    if prior:
        done = set()
        for m in scene.models:
            if not m.get("fitted") or m.get("center_xy") is None:
                continue
            cls = next((d.get("cls") for d in scene.detections if d.get("id") == m.get("id")), None) or \
                next((o.get("cls") for o in scene.objects if o.get("id") == m.get("id")), None)
            sh = shape_for(cls, m.get("variant"))
            if sh is None:
                continue
            vm.fill_prior(sh[0], sh[1], m["center_xy"][0], m["center_xy"][1], float(m.get("yaw_deg") or 0.0), extra=prior_extra, tag=m.get("id", ""))
            done.add(m.get("id"))
        for d in scene.detections:
            if d.get("id") in done or d.get("mat") is None:
                continue
            obj = next((o for o in scene.objects if o.get("id") == d.get("id")), None)
            h = d.get("h")
            if h is None and obj and obj.get("height_depth_mm"):
                h = obj["height_depth_mm"]
            sh = shape_for(d.get("cls"), None, h)
            if sh is None:
                continue
            # 자리: 태블릿이 잰 밑점이 있으면 그것(1~2 mm), 없으면 팔 카메라 검출 위치
            xy = (obj or {}).get("base_xy") or d["mat"]
            vm.fill_prior(sh[0], sh[1], xy[0], xy[1], 0.0, extra=prior_extra, tag=d.get("id", "") + ("(검출 위치)" if not (obj or {}).get("base_xy") else ""))
    vm.finalize()
    for line in vm.log:
        log("  " + line)
    return vm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: 장면 파일 옆 map_<key>/)")
    ap.add_argument("--cell", type=float, default=5.0)
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--no-carve", action="store_true")
    a = ap.parse_args()
    sc = Scene(a.scene)
    print(sc.summary())
    vm = build(sc, cell=a.cell, prior=not a.no_prior, carve=not a.no_carve)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.scene)), "map_" + sc.key())
    if not os.path.isdir(out):
        os.makedirs(out)
    vm.save_npz(os.path.join(out, "voxels.npz"))
    height, height_cons, unknown_top, observed = vm.height_maps()
    s = vm.summary()
    s["height_stats"] = {"observed_cols": int(observed.sum()), "cols": int(observed.size),
                         "max_height": float(np.nanmax(height)), "obstacle_cols_10mm": int((np.nan_to_num(height) > 10).sum()),
                         "unknown_cols": int(np.isfinite(unknown_top).sum())}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)
    print(json.dumps(s["height_stats"], ensure_ascii=False))
    print("저장:", out)


if __name__ == "__main__":
    main()
