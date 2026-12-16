# -*- coding: utf-8 -*-
"""작업 계획기: 실제 동작용 규칙(잠시 치우기·집게 열림)을 3D 맵 위에서 순서대로 적용 (2026-12-16, 하드웨어 없음, 실물 미시험).

    python3 task_plan.py <scene_*.json ...> [--targets id,id,...] [--ordered] [--json 결과.json]

vla_agent/agent.py 의 add_relocations·blockers_for·parking_cells·plan_pick 과 grip_plan 의 choose_open·side_blockers 가 쓰는 규칙을
그대로 쓰되(설정은 agent_config.json 의 relocate·grip·place·cells), 자리 판단과 길 검사는 3D 복셀 맵으로 한다. vla_agent 는 import 만 한다.

규칙 (agent 와 같다, 2026-12-08 실물 반영분)
 - 대상보다 로봇 쪽(row_gap_mm 안)에 높이 min_h_mm 이상의 물체가 통로(corridor_mm + 반지름) 안에 있으면 잠시 치운다 (앞줄 키 큰 물체).
 - 집게를 열 공간을 막는 옆 물체(side_blockers: 끝 폭 - 관절부 여유 < 물체 폭 + min_margin)는 높이와 상관없이 치운다.
   종이컵이 집는 점 always_park_mm(75) 안이면 계산 없이 치운다.
 - 치울 물체가 뒷 대상이면 그것부터 옮긴다. 순서 명령(--ordered)이면 순서를 지키고 치운다 (치울 자리가 없을 때만 순서를 바꾼다).
 - 치울 자리: 바깥 자리 PL·PR 먼저, 그다음 가까운 빈 칸(P1~P6). 팔이 닿고, 이웃과 반지름 합 + 2 mm 비고, 남은 대상의 통로·집게 옆을 막지 않는 자리.
 - 치워 둔 물체가 칸에서 다음 대상을 막으면 다른 자리로 다시 옮긴다 (바깥 자리는 막지 않는 것으로 본다).
 - 대상을 다 옮긴 뒤 나중에 치운 것부터 원래 자리로 되돌린다. 종이컵은 매트에 놓을 때 로봇 쪽으로 pull_mm(40) 당긴다.
 - 집게 열림 폭은 choose_open (이웃 앞에서 멈추는 폭). 열 공간이 없으면 그 물체는 제외.
3D 맵이 더하는 것
 - 치울 자리의 발자국(반지름 + 15 mm)에 맵의 장애물(실측·모델·팔만)이 PARK_FREE_MM 넘게 있으면 그 자리는 쓰지 않는다 (검출에 없는 덩어리도 걸러진다).
 - 집게가 내려가는 자리(두 손가락이 쓰는 띠, 손가락 끝 높이부터 JAW_H 위까지)에 남는 장애물 셀을 센다. 치울 수 없는 것(미검출 덩어리·기준 탑)이면 제외.
 - 모든 이동(치우기·대상·되돌리기)의 길은 route_plan.plan_item (동시 이동, 든 물체 원기둥 + 팔 링크 쓸기, 곧장·반지름 우회 후보).
 - 물체를 옮길 때마다 맵을 고친다: 집은 물체의 열을 비우고(상자로 가면 그대로 빈 곳), 치운 자리에는 품목 반지름·높이의 원기둥을 모델 셀로 채운다.
   그래서 뒤 대상의 길은 치운 물체를 넘거나 피하고, 먼저 상자로 간 물체는 없는 셈 친다 (agent 의 assumed_gone).
팔·카메라를 쓰지 않는다.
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
import carry_check                                   # noqa: E402  (sys.path·빈 모듈 설정 포함)
import route_plan                                    # noqa: E402
import map_scene                                     # noqa: E402
import build_map                                     # noqa: E402
from calib_bridge import mat_to_base, base_to_mat    # noqa: E402

C, SB, GP = carry_check.C, carry_check.SB, carry_check.GP
PARK_MARGIN = 2.0       # 치울 자리에서 이웃과 반지름 합에 더해 비워 둘 거리 (agent.Agent.PARK_MARGIN)
PARK_FREE_MM = 10.0     # 치울 자리 발자국 안 맵 장애물 허용 높이 mm (이보다 높으면 그 자리는 쓰지 않는다)
JAW_H = 50.0            # 집게 자리 검사: 손가락 끝부터 위로 이 높이까지 본다
JAW_TIP_H = 25.0        # 그중 아래 이 높이는 손가락 끝 폭(반 폭 + 패드)만, 그 위는 관절부 여유(knuckle_extra/2)까지 넓게 본다 (관절부는 손가락 위쪽에 있다)
MAX_HOPS = 8            # 순서 바꾸기 최대 횟수 (agent 와 같음)
RESTORE_MARGIN = -15.0  # 되돌릴 때 이웃 여유 (원래 그 자리에 있었으므로 겹쳐 보여도 되돌린다, agent 12-08)


def ko(it):
    return C.KO.get(it.get("cls"), it.get("cls"))


def cells_cfg(cfg):
    return {k: v for k, v in (cfg.get("cells") or {}).items() if not k.startswith("_")}


def park_spots(cfg):
    rc = GP.settings(cfg, "relocate", GP.RELOCATE)
    return dict((k, (float(v[0]), float(v[1]))) for k, v in (rc.get("park_spots") or {}).items() if not k.startswith("_"))


def cell_of(cells, mat):
    for name, (x0, y0, x1, y1) in sorted(cells.items()):
        if x0 <= mat[0] <= x1 and y0 <= mat[1] <= y1:
            return name
    return None


def place_name(name):
    if name in ("left", "right"):
        return "왼쪽 상자" if name == "left" else "오른쪽 상자"
    if name in ("PL", "PR"):
        return "바깥 자리 %s" % name
    if name == "home":
        return "원래 자리"
    return "%s 칸" % name


def pickable(it):
    return bool(it.get("spec")) and bool(it.get("ok")) and it.get("gp") is not None


def moved_item(it, X, Y, P):
    """it 를 매트 (X, Y) 로 옮긴 항목 (집는 점 다시 계산). 자기 자리 마스크는 부르는 쪽이 넣는다."""
    x, y = mat_to_base(X, Y)
    gp = P.grasp_point(x, y, dict(it["spec"])) if it.get("spec") else None
    new = dict(it, mat=(float(X), float(Y)), xy=(x, y), gp=(gp[0], gp[1]) if gp else (x, y), moved=True)
    new.pop("_self_mask", None)
    new.pop("_self_zone", None)
    return new


# ------------------------------------------------------------ 막는 물체 (agent.blockers_for / _would_block 와 같은 규칙)
def front_blockers(it, items, exclude, cfg):
    """대상보다 로봇 쪽 앞줄의 키 큰 물체 [(물체, 이유)]."""
    rc = GP.settings(cfg, "relocate", GP.RELOCATE)
    if not rc["enabled"] or it.get("mat") is None:
        return []
    tx, ty = it["mat"]
    out = []
    for o in items:
        oid = o.get("id")
        if o is it or not oid or oid in exclude or o.get("mat") is None or o.get("cls") in ("obstacle", "box_wall"):
            continue
        if float(o.get("h") or 0) < float(rc["min_h_mm"]) or C.same_object(o, it):
            continue
        bx, by = o["mat"]
        if by < ty - 20 and ty - by < float(rc["row_gap_mm"]) and abs(bx - tx) < float(rc["corridor_mm"]) + SB.object_radius(o):
            out.append((o, "앞줄 키 큰 물체 (높이 %.0f, 통로 안 %.0f mm)" % (float(o["h"]), abs(bx - tx))))
    return out


def blockers_for(it, items, exclude, cfg):
    """[(물체, 이유)]: 앞줄 키 큰 물체 + 집게를 열 공간을 막는 옆 물체."""
    out = front_blockers(it, items, exclude, cfg)
    ids = set(o["id"] for o, _ in out)
    if it.get("gp") is not None and it.get("spec"):
        g = GP.settings(cfg, "grip", GP.GRIP)
        others = [o for o in items if o is not it and o.get("id") and o["id"] not in exclude and o.get("mat") is not None and not C.same_object(o, it)]
        for o in GP.side_blockers(it, others, it["spec"], cfg):
            if o.get("id") and o["id"] not in ids:
                d = math.hypot(o["xy"][0] - it["gp"][0], o["xy"][1] - it["gp"][1])
                always = (o.get("cls") in (g.get("always_park") or [])) and d < float(g.get("always_park_mm", 85))
                out.append((o, ("종이컵 바로 옆 (%.0f mm)" % d) if always else ("집게 열 공간을 막음 (%.0f mm 옆)" % d)))
                ids.add(o["id"])
    return out


def would_block(ghost, t, cfg):
    rc = GP.settings(cfg, "relocate", GP.RELOCATE)
    if t.get("mat") is None or ghost.get("mat") is None:
        return False
    tx, ty = t["mat"]
    bx, by = ghost["mat"]
    if float(ghost.get("h") or 0) >= float(rc["min_h_mm"]) and by < ty - 20 and ty - by < float(rc["row_gap_mm"]) and abs(bx - tx) < float(rc["corridor_mm"]) + SB.object_radius(ghost):
        return True
    if t.get("gp") is not None and t.get("spec") and ghost.get("xy") is not None:
        return bool(GP.side_blockers(t, [ghost], t["spec"], cfg))
    return False


# ------------------------------------------------------------ 치울 자리
def parking_cells(vm, b, targets, items, exclude_ids, taken_cells, cfg, P):
    """b 를 잠시 둘 자리 후보 [(이름, (X, Y), 바깥 자리인지, 맵 검사)] 가까운 순서(바깥 자리 먼저) 와 거른 자리 [(이름, 이유)].
    agent.parking_cells 와 같은 2D 규칙에 더해, 발자국(반지름 + 15) 안 맵 장애물이 PARK_FREE_MM 를 넘는 자리는 뺀다."""
    cells = cells_cfg(cfg)
    spots = park_spots(cfg)
    own = cell_of(cells, b["mat"])
    taken = set(cell_of(cells, o["mat"]) for o in items if o.get("mat") is not None and o is not b and o.get("id") not in exclude_ids)
    taken |= set(cell_of(cells, t["mat"]) for t in targets if t.get("mat") is not None)
    taken |= set(taken_cells)
    r_me = SB.object_radius(b)
    cands = [(n, xy, True) for n, xy in sorted(spots.items())] + \
            [(n, ((x0 + x1) / 2.0, (y0 + y1) / 2.0), False) for n, (x0, y0, x1, y1) in sorted(cells.items())]
    out, rejected = [], []
    for name, (X, Y), is_spot in cands:
        if is_spot:
            if name in taken_cells or math.hypot(X - b["mat"][0], Y - b["mat"][1]) < 30:
                continue
        elif name == own or name in taken:
            continue
        tx, ty = mat_to_base(X, Y)
        if not P.reachable(tx, ty, b["spec"]["z"], b["spec"]["safe"], b["spec"]["roll"]):
            rejected.append((name, "닿지 않음"))
            continue
        near = [o for o in items if o is not b and o.get("mat") is not None and o.get("id") not in exclude_ids and not C.same_object(o, b)
                and math.hypot(o["mat"][0] - X, o["mat"][1] - Y) < r_me + SB.object_radius(o) + PARK_MARGIN]
        if near:
            rejected.append((name, "%s 가까움" % ko(near[0])))
            continue
        ghost = moved_item(b, X, Y, P)
        ghost["id"] = None
        if not is_spot and any(would_block(ghost, t, cfg) for t in targets):
            rejected.append((name, "남은 대상을 막음"))
            continue
        m = vm.footprint([(X, Y)], r_me + carry_check.SWEEP_MARGIN, exclude_mask=b.get("_self_mask"))
        t_solid, t_weak, t_sh = route_plan.column_tops(vm, m)
        if max(t_solid, t_weak) > PARK_FREE_MM:
            rejected.append((name, "맵에 장애물 %.0f mm" % max(t_solid, t_weak)))
            continue
        on_path = sum(1 for t in targets if t.get("gp") is not None and t.get("spec") and _near_carry_path(t, (tx, ty), r_me, cfg, P))
        out.append((0 if is_spot else 1, on_path, math.hypot(X - b["mat"][0], Y - b["mat"][1]), name, (X, Y), is_spot,
                    dict(top=round(max(t_solid, t_weak)), shadow_top=round(t_sh), on_path=on_path)))
    out.sort(key=lambda r: (r[0], r[1], r[2]))
    return [(n, xy, sp, chk) for _, _, _, n, xy, sp, chk in out], rejected


def _near_carry_path(t, p_base, r_b, cfg, P):
    """치울 물체를 p_base(로봇 좌표)에 두면 대상 t 가 상자로 곧장 가는 길(집는 점 → 상자) 옆을 지나게 되는가.
    agent 에는 없는 3D 계획기용 선호 규칙: 자리를 거르지는 않고 뒤 순위로 미룬다 (08:31: 병을 PL 에 두면 큐브가 왼쪽 상자로 가는 길 위라 우회함)."""
    spec = t["spec"]
    dst = tuple(spec.get("target_xy") or P.BOX[spec["box"]])
    track = C._track((t["gp"][0], t["gp"][1]), dst)
    near = r_b + SB.object_radius(t) + float(GP.settings(cfg, "carry", GP.CARRY).get("side_margin_mm", 25))
    return min(math.hypot(p_base[0] - x, p_base[1] - y) for x, y in track) < near


def place_point(it, X, Y, cfg, P):
    """매트 (X, Y) 에 내려놓을 실제 점 (종이컵은 로봇 쪽으로 pull_mm 당김, 닿지 않으면 10 mm 씩 줄임)과 내려놓는 쥐는 면 높이.
    반환 (Xp, Yp, 당긴 mm, z_put). agent.plan_place_point 와 같다."""
    pl_ = GP.settings(cfg, "place", GP.PLACE)
    sp = it["spec"]
    z_put = round(float(pl_["floor_z"]) + float(SB.box_geom(cfg)["floor_clear"]) + float(sp["z"]), 1)
    pull = float(pl_.get("pull_mm") or 0)
    Xp, Yp, used = float(X), float(Y), 0.0
    if pull and (it.get("base") or it.get("cls")) in (pl_.get("pull_classes") or []):
        bX, bY = base_to_mat(0.0, 0.0)
        d = math.hypot(bX - X, bY - Y) or 1.0
        for cand in [pull - 10.0 * k for k in range(int(pull // 10) + 1)]:
            cx, cy = X + (bX - X) / d * cand, Y + (bY - Y) / d * cand
            bx, by = mat_to_base(cx, cy)
            if cand <= 0 or P.reachable(bx, by, z_put, float(sp["safe"]), sp["roll"]):
                Xp, Yp, used = cx, cy, max(cand, 0.0)
                break
    return Xp, Yp, used, z_put


# ------------------------------------------------------------ 집게 자리 (3D)
def jaw_check(vm, it, spec, open_deg, cfg, self_mask):
    """열린 집게 두 손가락이 내려가는 띠(집게 축 방향 ±[반 폭 - 2, 반 폭 + 패드 + 관절부 여유/2], 수직 방향 손가락 폭)의
    손가락 끝 높이 ~ +JAW_H 셀 수를 상태별로 센다. 자기 자리 열은 뺀다."""
    g = GP.settings(cfg, "grip", GP.GRIP)
    P = C.load_pick()
    gx, gy = float(it["gp"][0]), float(it["gp"][1])
    axis, perp = GP.jaw_axes(gx, gy, float(spec["roll"]))
    w = float(g["open_max_mm"]) if spec.get("rim_r") else GP.width_of(open_deg, cfg)
    half = w / 2.0
    outer = half + float(g["pad_mm"]) + float(g.get("knuckle_extra_mm", 0)) / 2.0
    tip_z = float(spec["z"]) - P.GRASP_BACK
    G = np.array(base_to_mat(gx, gy), float)
    A = np.array(base_to_mat(gx + axis[0], gy + axis[1]), float) - G
    Q = np.array(base_to_mat(gx + perp[0], gy + perp[1]), float) - G
    xs, ys = vm.centers_xy()
    Xg, Yg = np.meshgrid(xs, ys)
    along = (Xg - G[0]) * A[0] + (Yg - G[1]) * A[1]
    across = (Xg - G[0]) * Q[0] + (Yg - G[1]) * Q[1]
    band = (np.abs(along) >= half - 2.0) & (np.abs(across) <= float(g["finger_w_mm"]) / 2.0)
    m_tip = band & (np.abs(along) <= half + float(g["pad_mm"]))          # 손가락 끝 구간
    m_top = band & (np.abs(along) <= outer)                              # 관절부 구간 (더 넓다)
    if self_mask is not None:
        m_tip &= ~self_mask
        m_top &= ~self_mask
    mask3 = np.zeros(vm.shape(), bool)
    iz0 = max(0, int(math.floor((tip_z - vm.z0) / vm.cell)))
    iz_k = min(vm.nz, int(math.ceil((tip_z + JAW_TIP_H - vm.z0) / vm.cell)))
    iz1 = min(vm.nz, int(math.ceil((tip_z + JAW_H - vm.z0) / vm.cell)))
    if iz_k > iz0 and m_tip.any():
        view = mask3[iz0:iz_k]
        view[:, m_tip] = True
    if iz1 > iz_k and m_top.any():
        view = mask3[iz_k:iz1]
        view[:, m_top] = True
    cnt = route_plan.count_states(vm, mask3)
    cnt.update(width=round(w, 1), tip_z=round(tip_z, 1), cols=int(m_top.sum()))
    return cnt


# ------------------------------------------------------------ 계획
def plan_task(scene, vm0, res, cfg, P, targets=None, ordered=False, plans=None, name="모두 옮기기", log=print):
    """대상(기본: 집을 수 있는 물체 전부)을 상자로 옮기는 단계 목록. 반환 dict(name, steps, excluded, notes, time_total, ...)."""
    vm = vm0.copy()
    items = [dict(i) for i in res["items"]]
    for k, i in enumerate(items):                           # 미검출 장애물 덩어리에도 이름을 붙여 세계(world)에 둔다: 집게 열림·치울 자리 판단의 이웃이 된다 (치울 수는 없다)
        if not i.get("id"):
            i["id"] = "%s_%d" % (i.get("cls") or "obstacle", k + 1)
    world = dict((i["id"], i) for i in items)
    walls = SB.wall_items(cfg)
    all_ids = [i["id"] for i in items if pickable(i)]
    order = list(all_ids) if not targets else [t for t in targets]
    steps, notes, excluded = [], [], []
    parked, parked_pos, restore, done, taken_cells = set(), {}, [], set(), set()
    hops = [0]
    map_ver = [0]
    cache = {}
    spots = park_spots(cfg)
    cells = cells_cfg(cfg)

    def say(s):
        notes.append(s)
        log("    " + s)

    def cur_items(exclude=()):
        return [world[k] for k in world if k not in done and k not in exclude]

    def route_for(it, dst_base, z_drop, label):
        key = (it["id"], round(it["gp"][0]), round(it["gp"][1]), round(dst_base[0]), round(dst_base[1]), round(z_drop), map_ver[0])
        if key in cache:
            return cache[key]
        if plans and map_ver[0] == 0 and not it.get("moved") and it["id"] in plans and label == "상자 안으로":
            p = plans[it["id"]]                                   # 맵이 그대로고 물체도 그대로면 물체별 계획과 같다
        else:
            p = route_plan.plan_item(vm, P, it, cfg, None if it.get("moved") else scene, log=lambda s: None, dst=dst_base, z_drop=z_drop, place_label=label)
        cache[key] = p
        return p

    def route_row(p):
        ch = p.get("chosen") if p else None
        if not ch:
            whys = sorted(set(c.get("why", "?") for c in (p or {}).get("candidates", [])))
            return dict(verdict=(p or {}).get("verdict", "계획 없음"), n_candidates=(p or {}).get("n_candidates"), n_ok=(p or {}).get("n_ok"), whys=whys)
        return dict(verdict=p["verdict"], name=ch["route"], height=ch["height"], z_bottom=ch["z_bottom"], time=ch["time"], n_via=ch["n_via"], jumps=ch["jumps"],
                    sweep=ch["sweep"], link=ch["link"], track_mat=ch["track_mat"], need=ch["need"], n_candidates=p["n_candidates"], n_ok=p["n_ok"])

    def record(kind, it, to, to_mat, plan, temp, status, **extra):
        row = dict(n=len(steps) + 1, kind=kind, id=it["id"], cls=it["cls"], ko=ko(it), frm_mat=[round(float(v), 1) for v in it["mat"]],
                   to=to, to_name=place_name(to), to_mat=([round(float(v), 1) for v in to_mat] if to_mat else None), temp=temp, status=status,
                   r=SB.object_radius(it), h=round(float(it["h"]), 1), route=route_row(plan))
        row.update(extra)
        steps.append(row)
        return row

    def self_mask_of(it):
        m = it.get("_self_mask")
        if m is None:
            m = vm.self_blob([it["mat"]], SB.object_radius(it) + carry_check.SKIP_START)
        return m

    def apply_move(it, X, Y, to_box):
        vm.remove_columns(self_mask_of(it), tag=it["id"])
        map_ver[0] += 1
        if to_box:
            done.add(it["id"])
            return None
        new = moved_item(it, X, Y, P)
        new["_self_mask"] = vm.add_cylinder(X, Y, SB.object_radius(it), float(it["h"]), tag=it["id"])
        world[it["id"]] = new
        return new

    def spot_name_at(XY):
        for n, xy in spots.items():
            if abs(xy[0] - XY[0]) < 1 and abs(xy[1] - XY[1]) < 1:
                return n
        return cell_of(cells, XY)

    def do_park(b, cands, rejected, kind, why, target_id):
        """후보 자리를 가까운 순서로 보며 길이 서는 첫 자리로 치운다."""
        tried = []
        for pname, (X, Y), is_spot, chk in cands:
            Xp, Yp, used, z_put = place_point(b, X, Y, cfg, P)
            p = route_for(b, mat_to_base(Xp, Yp), z_put, "자리에 내려놓기")
            if p["verdict"] == "길 없음":
                tried.append("%s: 길 없음" % pname)
                continue
            if b["id"] not in parked:
                restore.append((b["id"], (float(b["mat"][0]), float(b["mat"][1]))))
            old = parked_pos.get(b["id"])
            if old is not None:
                taken_cells.discard(spot_name_at(old))
            parked.add(b["id"])
            taken_cells.add(pname)
            parked_pos[b["id"]] = (X, Y)
            record(kind, b, pname, (Xp, Yp), p, True, "계획", why=why, for_id=target_id, pull=used, park_check=chk,
                   rejected=[list(r) for r in rejected] + tried)
            say("[%s] %s %s → %s%s: %s %s 높이 %.0f, %.1f s (%s)" % (target_id, kind, ko(b), place_name(pname), (" (로봇 쪽으로 %.0f mm 당김)" % used) if used else "",
                                                               p["chosen"]["route"], p["verdict"], p["chosen"]["height"], p["chosen"]["time"], why))
            apply_move(b, Xp, Yp, False)
            return True
        say("[%s] %s 를 치울 자리 없음: %s" % (target_id, ko(b), "; ".join(tried + ["%s: %s" % r for r in rejected]) or "후보 없음"))
        return False

    while order:
        oid = order.pop(0)
        it = world.get(oid)
        if it is None or not it.get("spec"):
            excluded.append(dict(id=oid, why="집는 품목이 아니거나 검출에 없음"))
            continue
        if not pickable(it):
            excluded.append(dict(id=oid, why=it.get("note") or "집을 수 없음"))
            continue
        was_parked = oid in parked
        bl = blockers_for(it, cur_items(), parked | done, cfg) if not was_parked else []
        later = [(b, w) for b, w in bl if b["id"] in order]
        remaining = [world[o] for o in order if o in world] + [it]
        if later and ordered:
            keep = []
            for b, w in later:
                c1, _ = parking_cells(vm, b, remaining, cur_items(), parked | done, taken_cells, cfg, P)
                c2, _ = parking_cells(vm, b, [it], cur_items(), parked | done, taken_cells, cfg, P) if not c1 else (c1, None)
                if not (c1 or c2):
                    keep.append((b, w))
            later = keep
            if later:
                say("[%s] 순서 명령이지만 앞의 %s 를 치울 자리가 없어 그것부터 옮깁니다" % (oid, ", ".join(b["id"] for b, _ in later)))
        if later and hops[0] < MAX_HOPS:
            hops[0] += 1
            order.insert(0, oid)
            for b, _ in reversed(later):
                order.insert(0, order.pop(order.index(b["id"])))
            say("[%s] 앞의 %s 가 계획에 있어 그것부터 옮깁니다 (%s)" % (oid, ", ".join(b["id"] for b, _ in later), "; ".join(w for _, w in later)))
            continue
        stuck = None
        # 치워 둔 물체가 칸에서 이 대상을 막으면 다른 자리로 다시 옮긴다 (바깥 자리는 막지 않는 것으로 본다)
        for bid in sorted(parked):
            bo = world[bid]
            XY = parked_pos.get(bid)
            if XY is None or any(abs(XY[0] - sx) < 1 and abs(XY[1] - sy) < 1 for sx, sy in spots.values()):
                continue
            if not would_block(bo, it, cfg):
                continue
            cands, rej = parking_cells(vm, bo, remaining, cur_items(), parked | done, taken_cells, cfg, P)
            if not cands:
                cands, rej = parking_cells(vm, bo, [it], cur_items(), parked | done, taken_cells, cfg, P)
            if not cands or not do_park(bo, cands, rej, "다시 치우기", "치워 둔 자리에서 이 대상을 막음", oid):
                stuck = "치워 둔 %s 가 %s 에서 막는데 옮길 자리가 없음" % (ko(bo), place_name(spot_name_at(XY) or "?"))
                say("[%s] %s → 이 물체는 제외" % (oid, stuck))
        for b, why in bl:
            if not pickable(b):
                say("[%s] 앞의 %s 는 집지 않는 품목이라 치울 수 없음 → 길은 그 위를 넘거나 돌아간다 (%s)" % (oid, ko(b), why))
                continue
            cands, rej = parking_cells(vm, b, remaining, cur_items(), parked | done, taken_cells, cfg, P)
            if not cands:
                cands, rej = parking_cells(vm, b, [it], cur_items(), parked | done, taken_cells, cfg, P)   # 뒤 대상을 막는 칸이라도 두고, 그때 다시 옮긴다
            if not cands:
                say("[%s] 앞의 %s 를 치울 자리가 없습니다: %s" % (oid, ko(b), "; ".join("%s: %s" % r for r in rej) or "후보 없음"))
                continue
            do_park(b, cands, rej, "치우기", why, oid)
        # 대상 자신: 집게 열림 폭 → 집게 자리(3D) → 상자까지 길
        spec = dict(it["spec"])
        others = [o for o in cur_items((oid,)) if o.get("xy") is not None and not (it.get("xy") is not None and C.same_object(o, it))] + walls
        open_deg, roll, why_open, how = GP.choose_open(it, others, spec, cfg)
        jaw = jaw_check(vm, it, spec, open_deg if open_deg is not None else P.GRIP_OPEN, cfg, self_mask_of(it))
        grip = dict(open=open_deg, width=(round(GP.width_of(open_deg, cfg), 1) if open_deg is not None else None), how=how)
        dst = tuple(spec.get("target_xy") or P.BOX[spec["box"]])
        if stuck:
            record("옮기기", it, spec["box"], None, None, False, "제외", why=stuck, grip=grip, jaw=jaw)
            excluded.append(dict(id=oid, why=stuck))
            continue
        if why_open is not None:
            record("옮기기", it, spec["box"], None, None, False, "제외", why=why_open, grip=grip, jaw=jaw)
            excluded.append(dict(id=oid, why=why_open))
            say("[%s] 제외: %s" % (oid, why_open))
            continue
        if jaw["occ"] + jaw["prior"] > 0:
            w = "집게 자리에 치울 수 없는 장애물 %d 셀 (실측 %d·모델 %d; 손가락 끝 %.0f 위)" % (jaw["occ"] + jaw["prior"], jaw["occ"], jaw["prior"], jaw["tip_z"])
            record("옮기기", it, spec["box"], None, None, False, "제외", why=w, grip=grip, jaw=jaw)
            excluded.append(dict(id=oid, why=w))
            say("[%s] 제외: %s" % (oid, w))
            continue
        p = route_for(it, dst, float(spec["drop"]), "상자 안으로")
        if p["verdict"] == "길 없음":
            record("옮기기", it, spec["box"], None, p, False, "제외", why="상자까지 길 없음", grip=grip, jaw=jaw, from_park=was_parked)
            excluded.append(dict(id=oid, why="상자까지 길 없음"))
            say("[%s] 제외: 상자까지 길 없음" % oid)
            continue
        record("옮기기", it, spec["box"], None, p, False, "계획", grip=grip, jaw=jaw, from_park=was_parked, assumed_gone=sorted(done))
        say("[%s] 옮기기 %s → %s: %s %s 높이 %.0f, %.1f s%s%s" % (oid, ko(it), place_name(spec["box"]), p["chosen"]["route"], p["verdict"], p["chosen"]["height"], p["chosen"]["time"],
                                                     (" · 집게 %s" % how) if open_deg != P.GRIP_OPEN else "",
                                                     (" · 집게 자리 팔만 %d·그림자 %d 셀" % (jaw["weak"], jaw["shadow"])) if (jaw["weak"] or jaw["shadow"]) else ""))
        if was_parked:
            restore = [(b, m) for b, m in restore if b != oid]
            parked.discard(oid)
            XY = parked_pos.pop(oid, None)
            if XY is not None:
                taken_cells.discard(spot_name_at(XY))
        apply_move(it, None, None, True)
    # 되돌리기: 나중에 치운 것부터 (먼저 치운 물체의 원래 자리 옆에 나중 물체가 있을 수 있음)
    for bid, (X0, Y0) in reversed(restore):
        bo = world[bid]
        Xp, Yp, used, z_put = place_point(bo, X0, Y0, cfg, P)
        p = route_for(bo, mat_to_base(Xp, Yp), z_put, "원래 자리에 내려놓기")
        if p["verdict"] == "길 없음":
            record("되돌리기", bo, "home", (Xp, Yp), p, True, "제외", why="원래 자리까지 길 없음", pull=used)
            say("[%s] 되돌리기 %s: 길 없음 → %s 에 남겨 둠" % (bid, ko(bo), place_name(spot_name_at(parked_pos.get(bid, (0, 0))) or "?")))
            continue
        record("되돌리기", bo, "home", (Xp, Yp), p, True, "계획", pull=used)
        say("[%s] 되돌리기 %s → 원래 자리 (X %.0f, Y %.0f)%s: %s %s 높이 %.0f, %.1f s" % (bid, ko(bo), Xp, Yp, (" (로봇 쪽으로 %.0f mm 당김)" % used) if used else "",
                                                                  p["chosen"]["route"], p["verdict"], p["chosen"]["height"], p["chosen"]["time"]))
        apply_move(bo, Xp, Yp, False)
    planned = [s for s in steps if s["status"] == "계획"]
    time_total = sum(float(s["route"].get("time") or 0) for s in planned)
    verdicts = [s["route"]["verdict"] for s in planned]
    out = dict(name=name, targets=list(targets) if targets else list(all_ids), ordered=bool(ordered), steps=steps, excluded=excluded, notes=notes,
               n_steps=len(planned), n_temp=sum(1 for s in planned if s["temp"]), n_moves=sum(1 for s in planned if not s["temp"]),
               time_total=round(time_total, 1), verdicts=dict((v, verdicts.count(v)) for v in set(verdicts)),
               map_log=[l for l in vm.log if l.startswith(("물체 비움", "물체 채움"))])
    log("  작업 '%s': 단계 %d (치우기·되돌리기 %d, 상자로 %d), 제외 %d, 총 %.1f s, 판정 %s" % (
        name, out["n_steps"], out["n_temp"], out["n_moves"], len(excluded), time_total, ", ".join("%s %d" % kv for kv in sorted(out["verdicts"].items()))))
    return out


def plan_scene(scene, vm, res, plans=None, cfg=None, log=print):
    """장면의 작업 계획 목록: '모두 옮기기' 와, 치울 물체가 있거나 집게가 막히는 물체마다 그 물체 하나만 옮기는 계획 (치우기 → 옮기기 → 되돌리기 가 드러난다)."""
    cfg = cfg or carry_check.load_cfg()
    P = C.load_pick()
    tasks = [plan_task(scene, vm, res, cfg, P, plans=plans, log=log)]
    items = res["items"]
    for it in [i for i in items if pickable(i)]:
        bl = blockers_for(it, items, (), cfg)
        others = [o for o in items if o is not it and o.get("xy") is not None and not C.same_object(o, it)] + SB.wall_items(cfg)
        _, _, why_open, _ = GP.choose_open(it, others, dict(it["spec"]), cfg)
        if bl or why_open is not None:
            tasks.append(plan_task(scene, vm, res, cfg, P, targets=[it["id"]], plans=plans, name="%s만 (%s)" % (ko(it), it["id"]), log=log))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--targets", default=None, help="옮길 물체 id (쉼표). 기본: 집을 수 있는 물체 전부")
    ap.add_argument("--ordered", action="store_true", help="순서 명령: 대상 순서를 지키고 막는 뒷 대상은 잠시 치운다")
    ap.add_argument("--all-variants", action="store_true", help="plan_scene 처럼 '모두' 와 물체별 변형을 모두 계산")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    results = {}
    for folder, d in map_scene.group(a.scenes).items():
        cloud_sc, model_sc = map_scene.pick(d)
        sc = map_scene.Merged(cloud_sc, model_sc, arm_sc=d.get("up_as"))
        vm = build_map.build(sc, log=lambda s: None)
        res = carry_check.check_scene(sc, vm, log=lambda s: None)
        print("== %s" % folder)
        cfg = carry_check.load_cfg()
        P = C.load_pick()
        if a.all_variants:
            tasks = plan_scene(sc, vm, res, cfg=cfg)
        else:
            targets = a.targets.split(",") if a.targets else None
            tasks = [plan_task(sc, vm, res, cfg, P, targets=targets, ordered=a.ordered, name=("모두 옮기기" if not targets else ", ".join(targets)))]
        results[folder] = tasks
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))
        print("저장 %s" % a.json)


if __name__ == "__main__":
    main()
