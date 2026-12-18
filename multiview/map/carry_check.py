# -*- coding: utf-8 -*-
"""복셀 맵으로 '들고 가는 길' 계획을 세우고 검증한다 (2026-12-16, 하드웨어 없음).

    python3 carry_check.py <scene.json> [--out 폴더] [--json 결과.json]

흐름
 1. build_map.build 로 장면의 복셀 맵을 만든다.
 2. 팔 카메라 검출 → sort_core 와 같은 물체 항목(items)을 만들고, 맵의 높이 맵으로 stereo_bridge.apply_heights 를 돌린다
    (검출 물체의 높이를 실측·모델 값으로 덮어쓰고, 검출에 없는 장애물 덩어리를 items 에 더한다). 상자 벽도 넣는다.
 3. 물체마다 grip_plan.plan_carry 로 경유점과 이동 높이를 받는다 (대회용 코드 그대로 import, 수정 없음).
 4. 그 경로를 복셀 맵에서 쓸어 본다: 든 물체의 원기둥(반지름 + 여유)이 지나는 셀 중 실측/모델 장애물(충돌)과 미관측(위험) 셀 수,
    발자국 안 장애물 꼭대기로 다시 계산한 필요 높이(실측 기준·미관측 포함 보수 기준).
팔·카메라를 쓰지 않는다. vla_agent·l2_sort_v2·calib 는 import 만 한다.
"""
from __future__ import print_function
import argparse
import json
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
for p in ("l2_sort_v2", "calib/homography", "vla_agent", "final_20261119_82tlth", "servo_ui", "motion_stereo", "calib", "dataset_v2", "multiview/laptop"):
    sys.path.insert(0, os.path.join(ROOT, p))
os.environ.setdefault("DOFBOT_CALIB_DIR", os.path.join(ROOT, "calib"))
for m in ("tensorrt", "pycuda", "pycuda.driver", "pycuda.autoinit", "Arm_Lib"):   # 하드웨어·추론 라이브러리는 빈 모듈로 가린다
    sys.modules.setdefault(m, types.ModuleType(m))

from scene_io import Scene                    # noqa: E402
from voxel_map import OCC, PRIOR, UNKNOWN     # noqa: E402
import build_map                              # noqa: E402
import sort_core as C                         # noqa: E402
import stereo_bridge as SB                    # noqa: E402
import grip_plan as GP                        # noqa: E402
from calib_bridge import mat_to_base, base_to_mat   # noqa: E402
import grip_link                              # noqa: E402

SWEEP_MARGIN = 15.0       # 든 물체 반지름에 더하는 여유 mm (grip_plan clearance.margin_mm 과 같은 값)
SKIP_START = 8.0          # 시작점 둘레 (물체 반지름 + 이만큼) 는 자기 자신이라 쓸기에서 뺀다
MAP_CFG = {"stereo": {"object_r_mm": 50}}


def load_cfg():
    """vla_agent 와 같은 설정: l2_sort_v2/sort_config.json 위에 vla_agent/agent_config.json 을 덮어쓴다 (agent.load_config 와 같은 합치기. 두 파일은 읽기만 한다).
    2026-12-18 까지는 agent_config.json 만 읽어, sort_config.json 의 물체별 값(손목 270° 로 집기 = roll 180, 집는 점 보정 off, 컵 테두리 rim_r, close_max),
    상자 좌표, motion(이어서 움직이는 궤적), grip_feel 이 빠져 있었다."""
    cfg = C.load_config()
    with open(os.path.join(ROOT, "vla_agent", "agent_config.json"), "r") as f:
        user = json.load(f)
    for k, v in user.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict) and isinstance(cfg.get(k), dict) and k != "objects":
            cfg[k].update(v)
        else:
            cfg[k] = v
    for k in ("stereo", "box_geom", "llm"):
        cfg.setdefault(k, {})
    # 2안 전용 덮어쓰기 (설정 파일은 고치지 않는다)
    # clearance: 3D 맵 계획기를 만들 때부터 쓰던 값(길에서 60 mm 안의 물체는 넘어간다)을 그대로 둔다. sort_config.json 은 50 이다.
    cfg["clearance"] = dict(cfg.get("clearance") or {}, track_mm=60, margin_mm=15)
    # stereo.object_r_mm: 검출 중심에서 이 거리 안의 장애물 셀은 그 물체로 본다.
    # 기본 30 은 종이컵(윗지름 72)·병 뚜껑의 바깥 셀을 "미검출 장애물" 로 떼어 놓는다 → 50 (품목 간격은 그보다 넓다).
    cfg["stereo"] = dict(cfg.get("stereo") or {}, **MAP_CFG["stereo"])
    # grip: 집게 폭을 CAD 링크식으로 (grip_link.py). 턱 사이 최대 45.4 mm, 끝의 턱 두께 11, 관절부 여유 20.7 mm. 대회 설정은 70 / 8 / 20 이다.
    cfg["grip"] = dict(cfg.get("grip") or {}, open_max_mm=grip_link.OPEN_MAX_MM, pad_mm=grip_link.PAD_MM, knuckle_extra_mm=grip_link.KNUCKLE_EXTRA_MM)
    return cfg


APPLIED = []
GRIP_ORIG = []            # 대회 코드의 원래 grip_plan.width_of, deg_for (직선식)
C.FINE_WP_MAX = 400000    # sort_core 가 기억하는 '반올림 전 경유점' 수 (기본 5만에서 비운다): 계획기가 후보를 많이 풀어도 고른 길의 값이 남게 한다 (이 프로세스 안에서만)


def fine_snapshot(steps):
    """계획기가 고른 길의 경유점(서보 정수) → 반올림 전 값. play_plan.timeline 이 대회 코드의 fine_path 처럼 쓴다."""
    out = {}
    for _, rows in steps:
        for r in rows:
            key = tuple(int(v) for v in r[:5])
            f = C.fine_wp(key)
            if any(abs(a - b) > 1e-9 for a, b in zip(f, key)):
                out[key] = f
    return out


def apply_agent_config():
    """vla_agent 가 시작할 때 하는 것(agent.main: C.apply_config(cfg))을 이 프로세스의 pick_yolo 에 한 번 적용한다. 바뀐 항목 목록을 돌려준다.
    이것이 없으면 원목 큐브·건전지·지우개·탁구공을 손목 90° 로 집는 계획이 나온다 (대회 코드는 270°)."""
    if not APPLIED:
        P = C.load_pick()
        APPLIED.append(C.apply_config(load_cfg()))
        GRIP_ORIG.extend(grip_link.install(GP, P))           # 폭 ↔ 서보6 을 CAD 링크식으로 (이 프로세스 안에서만)
    return APPLIED[0]


apply_agent_config()


def make_items(scene, P):
    items = []
    for d in scene.detections:
        cls = d.get("cls")
        if d.get("mat") is None:
            continue
        if cls not in P.OBJ:
            # 검출은 됐지만 집는 품목이 아닌 것(기준 탑): 자리를 아는 장애물. 높이는 apply_heights 가 맵에서 덮어쓴다.
            X, Y = float(d["mat"][0]), float(d["mat"][1])
            items.append(dict(id=d.get("id"), cls=cls, score=1.0, box=None, status="fixed", base=cls, guessed=False, cap_unknown=False, cap=None,
                              xy=mat_to_base(X, Y), mat=(X, Y), gp=None, dest=None, ok=False, note="검출 장애물 (집지 않는 품목)", cost=None,
                              spec=None, h=float(d.get("h") or 50.0), fixed=True))
            continue
        spec = dict(P.OBJ[cls])
        X, Y = float(d["mat"][0]), float(d["mat"][1])
        x, y = mat_to_base(X, Y)
        gp = P.grasp_point(x, y, spec)
        items.append(dict(id=d.get("id"), cls=cls, base=cls, score=1.0, box=None, status="ok", guessed=False, cap_unknown=False, cap=None,
                          xy=(x, y), mat=(X, Y), gp=(gp[0], gp[1]) if gp else (x, y), gp_note=(gp[2] if gp else "집는 점 없음(중심 사용)"),
                          dest=spec["box"], ok=True, note="", cost=None, spec=spec, h=float(d.get("h") or spec["h"]), lying=False))
    return items


def track_of(start, via, dst):
    pts = []
    chain = [start] + list(via) + [dst]
    for p0, p1 in zip(chain[:-1], chain[1:]):
        seg = C._track(p0, p1)
        pts += seg if not pts else seg[1:]
    return pts


def check_scene(scene, vm=None, cfg=None, log=print):
    cfg = cfg or load_cfg()
    P = C.load_pick()
    if vm is None:
        vm = build_map.build(scene, log=lambda s: None)
    hm = vm.to_height_map()
    hm_cons = vm.to_height_map(conservative=True)
    items = make_items(scene, P)
    n_obs = SB.apply_heights(items, hm, cfg, log=log)
    walls = SB.wall_items(cfg)
    log("물체 %d개 (검출), 검출 장애물 %d개, 미검출 장애물 %d개, 상자 벽 점 %d개" % (
        len([i for i in items if i.get("spec")]), len([i for i in items if i.get("fixed")]), n_obs, len(walls)))
    for it in [i for i in items if i.get("fixed")]:
        log("  검출 장애물 %s %s: 매트 (%.0f, %.0f) 높이 %.0f mm%s" % (C.KO.get(it["cls"], it["cls"]), it["id"], it["mat"][0], it["mat"][1], it["h"],
                                                       "" if it.get("h_measured") is None else " (실측)"))
    rows = []
    for me in [i for i in items if i.get("spec")]:                    # 낮게 놓기 (대회 코드 agent.plan_pick 과 같은 호출: 빈 상자의 첫 자리, 쌓인 것 없음)
        spec = me["spec"]
        if spec.get("box") in P.BOX and not spec.get("target_xy"):
            spec["drop_spec"] = float(spec["drop"])
            spec["drop"], spec["release"], spec["place_note"] = GP.place_height(me, spec, spec["box"], 0, 0.0, cfg)
    for me in [i for i in items if i.get("spec")]:
        spec = me["spec"]
        others = [o for o in items if o is not me] + walls
        via, safe, route = GP.plan_carry(me, items + walls, cfg)
        dst = tuple(spec.get("target_xy") or P.BOX[spec["box"]])
        start = (me["gp"][0], me["gp"][1])
        track_base = track_of(start, via, dst)
        track_mat = [base_to_mat(x, y) for x, y in track_base]
        r_me = SB.object_radius(me)
        far = track_mat[1:]                               # 첫 점(집는 자리에서 수직으로 드는 구간)은 뺀다
        # 자기 자신의 셀은 장애물이 아니다: 팔 카메라 검출 중심과 태블릿이 잰 밑점(있으면) 둘레를 뺀다 (둘은 2~20 mm 어긋날 수 있다)
        gpm = base_to_mat(start[0], start[1])                 # 집는 점은 검출 중심에서 25 mm 까지 떨어질 수 있다 (04:08 병: 중심 (-145, 252), 집는 점 (-156, 230))
        self_zone = [((me["mat"][0], me["mat"][1]), r_me + SKIP_START), ((gpm[0], gpm[1]), r_me + SKIP_START)]
        obj = next((o for o in scene.objects if o.get("id") == me["id"] and o.get("base_xy")), None)
        if obj:
            self_zone.append(((obj["base_xy"][0], obj["base_xy"][1]), r_me + SKIP_START))
        self_mask = vm.self_blob([c for c, _ in self_zone], r_me + SKIP_START)   # 자기 자리에서 이어진 장애물 열 (태블릿 깊이가 민 윗부분까지)
        z_bot = float(safe) - float(spec["z"])          # 든 물체 바닥 높이 (쥐는 면 가운데 z 에서 spec z 만큼 아래)
        z_top = z_bot + float(me["h"])
        sw = vm.sweep(far, r_me + SWEEP_MARGIN, z_bot - 5.0, z_top, exclude=self_zone, exclude_mask=self_mask)
        need_vox = (sw["top_solid"] or 0.0) + SWEEP_MARGIN + float(spec["z"])
        m = vm.footprint(far, r_me + SWEEP_MARGIN, exclude=self_zone, exclude_mask=self_mask)
        hc = hm_cons.height[m]
        hc = hc[np.isfinite(hc)]
        top_cons = float(hc.max()) if hc.size else 0.0
        need_cons = top_cons + SWEEP_MARGIN + float(spec["z"])
        reach = P.reachable(dst[0], dst[1], max(safe, need_cons), max(safe, need_cons), float(spec["roll"]))
        # 팔 스캔만 찍은 셀(태블릿 그림자 안)은 스테레오가 틀린 곳일 수 있어(08:31 병 앞 Y 142~170 의 가짜 면) 충돌과 따로 "팔 스캔 걸림" 으로 둔다
        verdict = "충돌" if (sw["occ"] + sw["prior"]) > 0 else ("팔 스캔 걸림" if sw.get("weak", 0) > 0 else ("그림자 통과" if sw["unknown"] > 0 else "통과"))
        me["_self_zone"], me["_self_mask"] = self_zone, self_mask                  # route_plan 이 같은 자기 자리 제외를 쓴다
        row = dict(id=me["id"], cls=me["cls"], ko=C.KO.get(me["cls"], me["cls"]), mat=[round(v, 1) for v in me["mat"]], self_cols=int(self_mask.sum()),
                   h=round(float(me["h"]), 1), h_measured=me.get("h_measured"), h_class=me.get("h_class"), r=r_me, box=spec["box"],
                   drop=float(spec["drop"]), drop_spec=spec.get("drop_spec"), place_note=spec.get("place_note"),
                   route=route, via_base=[[round(v, 1) for v in p] for p in via], safe_plan=round(float(safe), 1), safe_spec=float(spec["safe"]),
                   z_bottom=round(z_bot, 1), sweep=sw, need_voxel=round(need_vox, 1), need_conservative=round(need_cons, 1),
                   reachable_at_need=bool(reach), verdict=verdict,
                   track_mat=[[round(X, 1), round(Y, 1)] for X, Y in track_mat])
        rows.append(row)
        log("  %-8s %-6s 높이 %5.1f  계획 %s  이동 높이 %.0f (물체값 %.0f)  쓸기: 장애물 %d·팔만 %d·모델 %d·그림자 %d·시야밖 %d 셀  필요 높이 실측 %.0f / 보수 %.0f  → %s" % (
            row["ko"], me["id"], me["h"], ("경유 %d" % len(via)) if via else "곧장", safe, spec["safe"], sw["occ"], sw.get("weak", 0), sw["prior"], sw["unknown"], sw["sky"],
            need_vox, need_cons, verdict))
    obstacles = [dict(mat=[round(v, 1) for v in o["mat"]], h=round(float(o["h"]), 1), cells=o.get("cells"),
                      cls=(o.get("cls") if o.get("fixed") else None), id=(o.get("id") if o.get("fixed") else None))
                 for o in items if o.get("cls") == "obstacle" or o.get("fixed")]
    return dict(scene=scene.key(), rows=rows, obstacles=obstacles, map=vm.summary(), items=items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--json", default=None, help="결과 JSON 저장 경로")
    a = ap.parse_args()
    sc = Scene(a.scene)
    print(sc.summary())
    vm = build_map.build(sc, log=print)
    res = check_scene(sc, vm)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("저장:", a.json)


if __name__ == "__main__":
    main()
