# -*- coding: utf-8 -*-
"""장면 파일들 → 3D 맵 장면 (뷰어용) (2026-12-16).

    python3 map_scene.py <scene_*.json ...> --out <web/data 폴더>

같은 촬영(폴더)의 장면이 여러 개면(원본 base, 세움 보정 base_up, 팔 매끈 _as) 점군은 **원본(base)** 에서, 품목 모델·검출은 보정 장면에서
가져온다. 세움 보정은 점을 시선 방향으로 옮긴 것이라 물체 앞에 가짜 조각을 남길 수 있다 (04:27 장면: 병 앞 Y 196~224 에 472점).
결과 장면 `scene_<폴더>_map.json` 에는 원본 장면의 점군·검출·마커·사진에 더해
  cloud_map : 맵 셀 점군 (실측 장애물 주황, 모델 채움 자주, 그림자 미관측 회색)
  map       : 격자 정보·셀 수·높이 맵 통계
  carry     : 물체별 들고 가는 길 검사 (경로 매트 좌표, 든 물체 바닥 높이, 판정, 필요 높이)
가 붙고, index.json 에 "3D 맵" 항목이 더해진다. 팔·카메라를 쓰지 않는다.
"""
from __future__ import print_function
import argparse
import json
import os
import re
import sys
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scene_io import Scene, pack_cloud           # noqa: E402
from voxel_map import OCC, PRIOR, UNKNOWN        # noqa: E402
import build_map                                 # noqa: E402
import carry_check                               # noqa: E402

KO = {"vita500": "비타500", "paper_cup": "종이컵", "wood_cube": "원목 큐브", "battery": "건전지", "eraser": "지우개", "pingpong_ball": "탁구공", "ref_tower": "기준 탑"}


def group(paths):
    """폴더별 {folder: {"base": Scene, "up": Scene, ...}}"""
    g = OrderedDict()
    for p in paths:
        sc = Scene(p)
        folder, tag = sc.meta.get("folder"), sc.meta.get("tag", "")
        kind = "base" if tag == "base" else ("up_as" if tag.endswith("_as") else "up")
        g.setdefault(folder, {})[kind] = sc
    return g


def pick(d):
    """점군을 줄 장면(원본 우선)과 모델·검출을 줄 장면(보정 우선)"""
    cloud_sc = d.get("base") or d.get("up") or d.get("up_as")
    model_sc = d.get("up") or d.get("up_as") or d.get("base")
    return cloud_sc, model_sc


class Merged(object):
    """build_map.build / carry_check.check_scene 가 읽는 속성만 갖춘 합성 장면"""

    def __init__(self, cloud_sc, model_sc):
        self.raw = cloud_sc.raw
        self.meta = dict(cloud_sc.meta)
        self.tablet, self.tablet_rgb = cloud_sc.tablet, cloud_sc.tablet_rgb
        self.arm, self.arm_rgb = cloud_sc.arm, cloud_sc.arm_rgb
        if self.arm is None and model_sc.arm is not None:
            self.arm, self.arm_rgb = model_sc.arm, model_sc.arm_rgb
        self.model = model_sc.model
        self.cam = cloud_sc.cam
        self.detections = model_sc.detections or cloud_sc.detections
        self.objects = cloud_sc.objects
        self.models = model_sc.models
        self.arm_info = cloud_sc.arm_info or model_sc.arm_info
        self.src = {"cloud": cloud_sc.meta.get("tag"), "models": model_sc.meta.get("tag")}

    def key(self):
        return "%s_map" % self.meta.get("folder", "scene")


def make(folder, d, out_dir, log=print):
    cloud_sc, model_sc = pick(d)
    sc = Merged(cloud_sc, model_sc)
    log("== %s: 점군 %s, 모델 %s" % (folder, sc.src["cloud"], sc.src["models"]))
    vm = build_map.build(sc, log=log)
    res = carry_check.check_scene(sc, vm, log=log)
    height, height_cons, unknown_top, observed = vm.height_maps()
    shadow, _, _ = vm.shadow_mask()
    # 맵 셀 점군: 실측·모델 전부, 그림자는 바닥 위 150 mm 까지
    xs, ys = vm.centers_xy()
    zs = vm.z0 + (np.arange(vm.nz) + 0.5) * vm.cell
    pts, cols = [], []
    for state, color in ((OCC, (235, 90, 40)), (PRIOR, (190, 70, 210))):
        iz, iy, ix = np.nonzero(vm.state == state)
        pts.append(np.stack([xs[ix], ys[iy], zs[iz]], 1)); cols.append(np.tile(np.array(color, np.uint8), (len(iz), 1)))
    iz, iy, ix = np.nonzero(shadow & (zs[:, None, None] <= 150))
    pts.append(np.stack([xs[ix], ys[iy], zs[iz]], 1)); cols.append(np.tile(np.array((120, 132, 145), np.uint8), (len(iz), 1)))
    P = np.concatenate(pts); Cc = np.concatenate(cols)
    scene = dict(cloud_sc.raw)
    scene["meta"] = dict(scene["meta"], tag="map", map_sources=sc.src)
    scene["detections"] = sc.detections
    scene["cloud_map"] = pack_cloud(P, Cc, scale=0.5)
    scene["cloud_model"] = model_sc.raw.get("cloud_model")
    scene["models"] = model_sc.raw.get("models")
    scene["skin"] = model_sc.raw.get("skin")
    scene["map"] = {"cell": vm.cell, "bounds": vm.summary()["bounds"], "counts": vm.summary()["counts"],
                    "obstacle_cols_10mm": int((np.nan_to_num(height) > 10).sum()), "shadow_cols": int(np.isfinite(unknown_top).sum()),
                    "observed_cols": int(observed.sum()), "cols": int(observed.size), "max_height": float(np.nanmax(height)),
                    "conflict_cells": int(getattr(vm, "conflict", 0)), "log": vm.log, "sources": sc.src}
    scene["carry"] = res["rows"]
    scene["obstacles"] = res["obstacles"]
    fname = "scene_%s_map.json" % folder
    with open(os.path.join(out_dir, fname), "w") as f:
        json.dump(scene, f, ensure_ascii=False, separators=(",", ":"))
    log("  저장 %s (%d KB, 맵 셀 %d)" % (fname, os.path.getsize(os.path.join(out_dir, fname)) // 1024, len(P)))
    n_hit = sum(1 for r in res["rows"] if r["verdict"] == "충돌")
    n_sh = sum(1 for r in res["rows"] if r["verdict"] == "그림자 통과")
    note = "3D 맵: 실측 장애물 %d열, 그림자 %d열. 들고 가는 길 %d개 중 충돌 %d, 그림자 통과 %d (점군 %s, 모델 %s)" % (
        scene["map"]["obstacle_cols_10mm"], scene["map"]["shadow_cols"], len(res["rows"]), n_hit, n_sh, sc.src["cloud"], sc.src["models"])
    return {"key": "%s_map" % folder, "label": None, "time": scene["meta"].get("time", ""), "file": fname, "note": note}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default=None, help="갱신할 index.json (기본 out/index.json)")
    a = ap.parse_args()
    if not os.path.isdir(a.out):
        os.makedirs(a.out)
    idx_path = a.index or os.path.join(a.out, "index.json")
    index = json.load(open(idx_path)) if os.path.exists(idx_path) else []
    g = group(a.scenes)
    for folder, d in g.items():
        ent = make(folder, d, a.out)
        base_label = next((e["label"] for e in index if e.get("file") == "scene_%s_base.json" % folder), folder)
        ent["label"] = re.sub(r"\s*\(\d\d:\d\d\)\s*$", "", base_label) + " · 3D 맵"
        index = [e for e in index if e.get("key") != ent["key"]]
        # 같은 폴더의 장면들 바로 앞에 넣는다
        pos = next((i for i, e in enumerate(index) if e.get("file", "").startswith("scene_%s_" % folder)), 0)
        index.insert(pos, ent)
    with open(idx_path, "w") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    print("index.json: %d 장면 → %s" % (len(index), idx_path))


if __name__ == "__main__":
    main()
