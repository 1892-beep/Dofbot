# -*- coding: utf-8 -*-
"""장면 파일들 → 3D 맵 장면 (뷰어용) (2026-12-16).

    python3 map_scene.py <scene_*.json ...> --out <web/data 폴더>

같은 촬영(폴더)의 장면이 여러 개면(원본 base, 세움 보정 base_up, 팔 매끈 _as) 태블릿 점군은 **원본(base)** 에서, 품목 모델·검출은 보정 장면에서,
팔 스캔 점군은 **매끈한 장면(_as)** 이 있으면 그것에서 가져온다. 세움 보정은 점을 시선 방향으로 옮긴 것이라 물체 앞에 가짜 조각을 남길 수 있다 (04:27 장면: 병 앞 Y 196~224 에 472점).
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
import route_plan                                # noqa: E402
import task_plan                                 # noqa: E402
import value_plan                                # noqa: E402
import arm_model                                 # noqa: E402
import play_plan                                 # noqa: E402

KO = {"vita500": "비타500", "paper_cup": "종이컵", "wood_cube": "원목 큐브", "battery": "건전지", "eraser": "지우개", "pingpong_ball": "탁구공", "ref_tower": "기준 탑"}


def group(paths):
    """폴더별 {folder: {"base": Scene, "up": Scene, ...}}"""
    g = OrderedDict()
    for p in paths:
        sc = Scene(p)
        folder, tag = sc.meta.get("folder"), sc.meta.get("tag", "")
        # 매끈한 팔 스캔 장면(_as)은 meta.tag 가 base_up 그대로라 파일 이름으로 가린다
        as_file = os.path.basename(p).endswith("_as.json")
        kind = "base" if tag == "base" else ("up_as" if (as_file or tag.endswith("_as")) else "up")
        g.setdefault(folder, {})[kind] = sc
    return g


def pick(d):
    """점군을 줄 장면(원본 우선)과 모델·검출을 줄 장면(보정 우선)"""
    cloud_sc = d.get("base") or d.get("up") or d.get("up_as")
    model_sc = d.get("up") or d.get("up_as") or d.get("base")
    return cloud_sc, model_sc


class Merged(object):
    """build_map.build / carry_check.check_scene 가 읽는 속성만 갖춘 합성 장면"""

    def __init__(self, cloud_sc, model_sc, arm_sc=None):
        self.raw = cloud_sc.raw
        self.meta = dict(cloud_sc.meta)
        self.tablet, self.tablet_rgb = cloud_sc.tablet, cloud_sc.tablet_rgb
        # 팔 스캔 점군: 매끈한 장면(_as, 깊이 모델 + 스테레오 눈금)이 있으면 그것. 원본 스테레오는 바닥 점 8 % 가 10 mm 위에 뜬다.
        arm_sc = arm_sc if (arm_sc is not None and arm_sc.arm is not None) else cloud_sc
        self.arm, self.arm_rgb = arm_sc.arm, arm_sc.arm_rgb
        if self.arm is None and model_sc.arm is not None:
            arm_sc = model_sc
            self.arm, self.arm_rgb = model_sc.arm, model_sc.arm_rgb
        self.model = model_sc.model
        self.cam = cloud_sc.cam
        self.detections = model_sc.detections or cloud_sc.detections
        self.objects = cloud_sc.objects
        self.models = model_sc.models
        self.arm_info = cloud_sc.arm_info or model_sc.arm_info
        self.src = {"cloud": cloud_sc.meta.get("tag"), "models": model_sc.meta.get("tag"),
                    "arm": (arm_sc.meta.get("tag") if self.arm is not None else None)}

    def key(self):
        return "%s_map" % self.meta.get("folder", "scene")


def self_cells(vm, x_half=60.0, y_max=150.0):
    """관측 자세의 팔 자체로 보이는 실측 셀 수: 1번 축 가까이(|X| < x_half, Y < y_max)의 장애물 셀. 태블릿이 팔(손목·그리퍼)을 본다
    (09:09 장면: X -42~18, Y 62~118, 높이 110 mm). 작업 영역(Y 150~300) 밖이라 들고 가는 길 검사에는 들어가지 않는다."""
    iz, iy, ix = np.nonzero(vm.state == OCC)
    xs, ys = vm.centers_xy()
    return int(((np.abs(xs[ix]) < x_half) & (ys[iy] < y_max)).sum())


def make(folder, d, out_dir, log=print):
    cloud_sc, model_sc = pick(d)
    sc = Merged(cloud_sc, model_sc, arm_sc=d.get("up_as"))
    log("== %s: 점군 %s, 모델 %s, 팔 스캔 %s" % (folder, sc.src["cloud"], sc.src["models"], sc.src["arm"] or "없음"))
    vm = build_map.build(sc, log=log)
    res = carry_check.check_scene(sc, vm, log=log)
    log("동시 이동 계획기 (route_plan):")
    plans = route_plan.plan_scene(sc, vm, res, log=log)
    for r in res["rows"]:
        p = plans.get(r["id"])
        if p is None:
            continue
        ch = p.get("chosen")
        r["route"] = dict(verdict=p["verdict"], n_candidates=p["n_candidates"], n_ok=p["n_ok"],
                          **(dict(name=ch["route"], height=ch["height"], z_bottom=ch["z_bottom"], time=ch["time"], n_via=ch["n_via"], jumps=ch["jumps"],
                                  sweep=ch["sweep"], link=ch["link"], track_mat=ch["track_mat"], need=ch["need"]) if ch else {}))
    log("값 맵 + 격자 탐색 (value_plan, VoxPoser 식):")
    grids = value_plan.compare(sc, vm, res, log=log, plans=plans)
    for r in res["rows"]:
        if r["id"] in grids:
            r["grid"] = value_plan.compact(grids[r["id"]]["grid"])
    log("작업 계획기 (task_plan: 잠시 치우기·집게 열림·맵 갱신):")
    tasks = task_plan.plan_scene(sc, vm, res, plans=plans, log=log)
    log("기구학 재생 검사 (play_plan: DOFBOT 모델로 집어 옮기기 한 번 전체, 물리 없음):")
    plays = play_plan.play_scene(sc, vm, res, plans, grids, tasks=tasks, log=log)
    for r in res["rows"]:
        if r["id"] in plays:
            r["play"] = plays[r["id"]]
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
                    "conflict_cells": int(getattr(vm, "conflict", 0)), "log": vm.log, "sources": sc.src,
                    "weak": vm.summary().get("weak"), "self_cells": self_cells(vm)}
    scene["carry"] = res["rows"]
    scene["obstacles"] = res["obstacles"]
    scene["tasks"] = tasks
    cfg_ = carry_check.load_cfg()
    scene["park_spots"] = dict((k, list(v)) for k, v in task_plan.park_spots(cfg_).items())
    scene["cells"] = task_plan.cells_cfg(cfg_)
    scene["arm_model"] = arm_model.measured_model(cfg_)
    scene["sim_static"] = play_plan.static_lumps(vm, res["items"])   # 물리 시뮬레이션(sim/mj_play.py)이 고정 장애물로 넣는 셀 구간
    fname = "scene_%s_map.json" % folder
    with open(os.path.join(out_dir, fname), "w") as f:
        json.dump(scene, f, ensure_ascii=False, separators=(",", ":"))
    log("  저장 %s (%d KB, 맵 셀 %d)" % (fname, os.path.getsize(os.path.join(out_dir, fname)) // 1024, len(P)))
    n_hit = sum(1 for r in res["rows"] if r["verdict"] == "충돌")
    n_sh = sum(1 for r in res["rows"] if r["verdict"] == "그림자 통과")
    n_wk = sum(1 for r in res["rows"] if r["verdict"] == "팔 스캔 걸림")
    rv = [r["route"]["verdict"] for r in res["rows"] if r.get("route")]
    note = "3D 맵: 실측 장애물 %d열, 그림자 %d열. 들고 가는 길 %d개 중 충돌 %d, %s그림자 통과 %d (점군 %s, 모델 %s%s). 동시 이동 계획기: 통과 %d, 그림자 통과 %d, 팔 스캔 걸림 %d, 길 없음 %d" % (
        scene["map"]["obstacle_cols_10mm"], scene["map"]["shadow_cols"], len(res["rows"]), n_hit, ("팔 스캔 걸림 %d, " % n_wk) if n_wk else "",
        n_sh, sc.src["cloud"], sc.src["models"],
        (", 팔 스캔 %s" % sc.src["arm"]) if sc.src.get("arm") else "",
        rv.count("통과"), rv.count("그림자 통과"), rv.count("팔 스캔 걸림"), rv.count("길 없음"))
    gv = [r["grid"]["verdict"] for r in res["rows"] if r.get("grid")]
    if gv:
        note += ". 격자 탐색(값 맵): 통과 %d, 그림자 통과 %d, 팔 스캔 걸림 %d, 닿음·길 없음 %d" % (gv.count("통과"), gv.count("그림자 통과"), gv.count("팔 스캔 걸림"), len(gv) - gv.count("통과") - gv.count("그림자 통과") - gv.count("팔 스캔 걸림"))
    pv = [(k, p[k]["sim"]["verdict"], (p[k].get("sim_task") or {}).get("verdict")) for p in plays.values() for k in ("route", "grid") if p.get(k) and p[k].get("sim")]
    if pv:
        n_carry = sum(1 for _, v, _ in pv if v["carry"] in ("통과", "팔 스캔 걸림"))
        n_tilt = sum(1 for _, v, _ in pv if v["carry"] == "기울면 닿음")
        n_pre = sum(1 for _, v, _ in pv if v["pre"] == "닿음")
        n_pre_ok = sum(1 for _, v, vt in pv if v["pre"] == "닿음" and vt and vt["pre"] != "닿음")
        note += ". 기구학 재생 검사(DOFBOT 모델, 물리 없음) %d개 길: 옮기기 구간 통과 %d%s, 닿음 %d; 접근 구간 닿음 %d (그중 작업 순서대로면 통과 %d)" % (
            len(pv), n_carry, (", 기울면 닿음 %d" % n_tilt) if n_tilt else "", len(pv) - n_carry - n_tilt, n_pre, n_pre_ok)
    t0 = tasks[0]
    note += ". 작업 계획(모두 옮기기): 단계 %d, 잠시 치우기·되돌리기 %d, 제외 %d, 총 %.0f s" % (t0["n_steps"], t0["n_temp"], len(t0["excluded"]), t0["time_total"])
    if len(tasks) > 1:
        note += " (물체 하나만 옮기는 변형 %d개: %s)" % (len(tasks) - 1, ", ".join("%s 단계 %d·치우기 %d" % (t["name"].split(" (")[0], t["n_steps"], t["n_temp"]) for t in tasks[1:]))
    ent = {"key": "%s_map" % folder, "label": None, "time": scene["meta"].get("time", ""), "file": fname, "note": note}
    mj = "scene_%s_mj.json" % folder                    # sim/mj_play.py 가 만든 MuJoCo 재생 파일이 있으면 index 에 남겨 둔다 (맵을 다시 만들면 물리 결과도 다시 돌려야 맞다)
    if os.path.exists(os.path.join(out_dir, mj)):
        ent["mj"] = mj
    return ent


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
        index = [e for e in index if e.get("key") != ent["key"]]
        # 이름: 같은 폴더의 원본(base) 장면 이름에서 시각을 뺀 것. 원본이 없으면(08:31 은 base_up 만 있다) 그 폴더의 첫 장면 이름에서 뒤의 " · ..." 도 뺀다
        base_label = next((e["label"] for e in index if e.get("file") == "scene_%s_base.json" % folder), None)
        if base_label is None:
            base_label = next((e["label"] for e in index if e.get("file", "").startswith("scene_%s_" % folder)), folder)
            base_label = base_label.split(" · ")[0]
        ent["label"] = re.sub(r"\s*\(\d\d:\d\d\)\s*(·.*)?$", "", base_label) + " · 3D 맵"
        # 같은 폴더의 장면들 바로 앞에 넣는다
        pos = next((i for i, e in enumerate(index) if e.get("file", "").startswith("scene_%s_" % folder)), 0)
        index.insert(pos, ent)
    with open(idx_path, "w") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    print("index.json: %d 장면 → %s" % (len(index), idx_path))


if __name__ == "__main__":
    main()
