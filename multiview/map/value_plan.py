# -*- coding: utf-8 -*-
"""VoxPoser 식 값 맵 + 격자 탐색 길 (2026-12-17, 하드웨어 없음, 실물 미시험, 대회 이후 개인 시험 항목).

    python3 value_plan.py <scene_*.json ...> [--json 결과.json] [--cache 피클]

VoxPoser(voxposer.github.io)의 "복셀 값 맵 위에서 끝점 궤적을 탐색한다" 를 지금 복셀 맵(voxel_map.VoxelMap)으로 흉내 낸다.
LLM 이 값 맵을 짜는 부분은 아직 없고, 값 맵은 규칙으로 만든다 (다음 단계).

값 맵 (끝점이 격자 셀에 있을 때의 비용, 든 물체마다 하나씩)
  피하기   : 든 물체 원기둥(반지름 + 여유, 쥐는 면 기준 아래 z_g+5 · 위 h)이 실측·모델 장애물 셀과 겹치면 막힘(∞),
             겹치지 않아도 CLEAR_MM 안이면 가까울수록 비용. 자기 자리(self_blob·검출 중심·집는 점 둘레)와 바닥층(10 mm 아래)은 뺀다.
  손목     : 끝 위 WRIST_Z 구간의 반지름 WRIST_R 원기둥(그리퍼 몸체·손목)이 장애물과 겹치면 막힘. 08:31 탁구공이 병 뚜껑 옆을 지날 때 걸린 것.
  팔만 찍음: 팔 스캔만 찍은 셀(태블릿 그림자 안)과 겹치면 비용 W_WEAK (막지 않음, route_plan 과 같다).
  그림자   : 바닥에 붙은 미관측 셀과 겹치면 비용 W_SHADOW.
  닿음     : 1번 축 반지름·정면 각 1차 거름 뒤, 탐색 중 처음 꺼내는 셀마다 pick_yolo.reachable 로 IK 가 되는지 본다 (안 되면 막힘).
탐색: 10 mm 격자(맵 5 mm 를 2x2x2 로 묶어 최악값), 26-이웃 다익스트라, 변 비용 = 길이 x 두 셀 비용 평균. 시작 (집는 점 위 들어올린 높이) → 목적지 (상자, 내려놓는 높이).
들어올리기 (2026-12-18): 길의 첫 구간은 집는 점에서 수직으로 LIFT_MM 이상 올리는 구간이고, 탐색은 그 꼭대기 셀에서 시작한다. 탐색 중에는 그 층보다 낮은 셀을
  목적지 열(내려놓는 자리 바로 위)에서만 쓴다 = 옮기는 동안 든 물체 바닥이 작업대 위 LIFT_MM 이상. 그 전에는 집는 점 높이에서 탐색을 시작하고 바닥 여유를
  비용에 넣지 않아, 집은 뒤 들어 올리지 않고 옆으로 가는 길이 나왔다 (04:08 비타500: 끝이 10 mm 오르기 전에 수평 115 mm, MuJoCo 재생에서 병이 작업대에 끌림 8.8 s).
검증: 나온 셀 열을 직선으로 줄이고(3D 더글러스-포이커) route_plan 과 같은 8 mm IK·동시 이동 끝 궤적 쓸기·링크 검사·시간으로 판정해 route_plan 의 고른 길과 비교한다.
팔·카메라를 쓰지 않는다. vla_agent·l2_sort_v2·calib 는 import 만 한다.
"""
from __future__ import print_function
import argparse
import heapq
import json
import math
import os
import pickle
import sys
import time

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import carry_check                                   # noqa: E402
import map_scene                                     # noqa: E402
import build_map                                     # noqa: E402
import route_plan as RP                              # noqa: E402
from voxel_map import OCC, PRIOR                     # noqa: E402
from calib_bridge import base_to_mat                 # noqa: E402

C, SB = carry_check.C, carry_check.SB
SEARCH_CELL = 10.0      # 탐색 격자 mm (맵 5 mm 의 2배)
CLEAR_MM = 30.0         # 피하기 비용이 미치는 거리 (원기둥 바깥에서)
W_AVOID = 1.5           # 장애물에 붙었을 때 더해지는 비용 배율 (거리 0 → 1.5, CLEAR_MM → 0)
W_WEAK = 1.0            # 팔만 찍은 셀과 겹칠 때
W_SHADOW = 0.15         # 그림자 셀과 겹칠 때
WRIST_R = 20.0          # 손목·그리퍼 몸체 반지름 (route_plan LINK_R 과 같은 값. import 시점에 RP 를 읽지 않는다: map_scene 를 스크립트로 돌리면 route_plan 이 아직 초기화 중)
WRIST_Z = (20.0, 110.0) # 끝 위 이 구간을 손목으로 본다 (링크 검사가 끝에서 40 mm 를 빼는 것과 비슷하게)
REACH_R = (150.0, 310.0)
REACH_ANG = 88.0        # 정면 ±도 (거친 1차 거름. 셀마다 P.reachable 로 다시 본다). 80 이던 때는 실측 상자 자리(sort_config.json: 정면 24·22 mm, 옆 ±215 → 83.6°)가 통째로 막혔다
LIFT_MM = 30.0          # 옆으로 가기 전에 수직으로 올리는 높이의 하한 (탐색 격자 층 가운데에 맞춰 올림: 30~40 mm). 옮기는 동안 든 물체 바닥의 최소 높이이기도 하다.
                        #   20 으로는 04:08 지우개가 들어올린 자리에서 자기 그림자 셀 5개(높이 10~15 층)에 든 물체 아래 여유 띠가 걸려 "그림자 통과" 가 됐다
SIMPLIFY_MM = 5.0       # 셀 열 → 직선 줄이기 허용 오차
TIP_BELOW = 5.0         # 검증(route_plan.sweep_cells)은 그리퍼 끝(FK) 높이로 든 물체 바닥을 잡는다: 끝은 쥐는 면보다 GRASP_BACK(10) 아래, 처짐 보정으로 약 5 위
                        #   → 쥐는 면 기준인 값 맵보다 약 5 mm 낮게 본다. 값 맵도 그만큼 낮춰 탐색한 길이 검증에서 걸리지 않게 한다 (2026-12-17: 상자 벽 꼭대기를 스치던 길)
NEIGH = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dy, dx) != (0, 0, 0)]


# ------------------------------------------------------------ 값 맵
def layer_edt(mask, cell):
    """층마다 가장 가까운 True 셀까지의 xy 거리 (mm). 그 층에 True 가 없으면 inf."""
    out = np.full(mask.shape, np.inf, np.float32)
    for jz in range(mask.shape[0]):
        if mask[jz].any():
            out[jz] = ndimage.distance_transform_edt(~mask[jz], sampling=cell)
    return out


def band_min(d, vm, lo_off, hi_off):
    """끝점이 층 iz(가운데 zc)에 있을 때 [zc+lo_off, zc+hi_off] 구간 층들의 d 최소."""
    out = np.full(d.shape, np.inf, np.float32)
    for iz in range(vm.nz):
        zc = vm.z0 + (iz + 0.5) * vm.cell
        j0 = max(0, int(math.ceil((zc + lo_off - vm.z0) / vm.cell - 0.5)))
        j1 = min(vm.nz - 1, int(math.floor((zc + hi_off - vm.z0) / vm.cell - 0.5)))
        if j1 >= j0:
            out[iz] = d[j0:j1 + 1].min(axis=0)
    return out


def value_maps(vm, me, exclude, self_mask, rad, z_g, h):
    """끝점 셀마다 (막힘, 비용) 과 재료 거리 맵. 반환 dict."""
    st = vm.state
    shadow, _, _ = vm.shadow_mask()
    xs, ys = vm.centers_xy()
    X, Y = np.meshgrid(xs, ys)
    ex_cols = self_mask.copy()
    for (ex, ey), er in exclude:
        ex_cols |= (X - ex) ** 2 + (Y - ey) ** 2 <= er ** 2
    strong = (((st == OCC) & ~vm.weak_mask) | (st == PRIOR))
    weak = vm.weak_mask.copy()
    sh = shadow.copy()
    for a in (strong, weak, sh):
        a[:, ex_cols] = False
    strong |= RP.wall_mask(vm)                               # 상자 벽 (맵에는 없고 설정의 상자 자리로 채운다. 자기 자리 제외와 상관없이 막는다)
    iz_floor = int(math.ceil((RP.FLOOR_SKIP_MM - vm.z0) / vm.cell))
    strong[:iz_floor] = False
    weak[:iz_floor] = False
    d_strong, d_weak, d_sh = layer_edt(strong, vm.cell), layer_edt(weak, vm.cell), layer_edt(sh, vm.cell)
    lo = -z_g - 5.0 - TIP_BELOW
    D_obj = band_min(d_strong, vm, lo, -z_g + h)
    D_wk = band_min(d_weak, vm, lo, -z_g + h)
    D_sh = band_min(d_sh, vm, lo, -z_g + h)
    D_wr = band_min(d_strong, vm, WRIST_Z[0], WRIST_Z[1])
    blocked = (D_obj <= rad) | (D_wr <= WRIST_R)
    avoid = np.clip(1.0 - (D_obj - rad) / CLEAR_MM, 0.0, 1.0)
    cost = 1.0 + W_AVOID * avoid + W_WEAK * (D_wk <= rad) + W_SHADOW * (D_sh <= rad)
    # 닿음 1차 거름 (로봇 좌표: x 정면, y 왼쪽)
    Xb = np.zeros_like(X); Yb = np.zeros_like(Y)
    for iy in range(vm.ny):
        for ix in range(vm.nx):
            Xb[iy, ix], Yb[iy, ix] = carry_check.mat_to_base(X[iy, ix], Y[iy, ix])
    r = np.hypot(Xb, Yb)
    ang = np.degrees(np.arctan2(Yb, Xb))
    unreach = (r < REACH_R[0]) | (r > REACH_R[1]) | (np.abs(ang) > REACH_ANG)
    blocked |= unreach[None, :, :]
    return dict(blocked=blocked, cost=cost.astype(np.float32), D_obj=D_obj, D_wk=D_wk, D_sh=D_sh, D_wr=D_wr, ex_cols=ex_cols, unreach=unreach,
                n_strong=int(strong.sum()), n_weak=int(weak.sum()))


def downsample(vm, blocked, cost, f):
    """맵 격자 → 탐색 격자 (f 배): 막힘은 하나라도, 비용은 최댓값."""
    nz, ny, nx = vm.nz // f, vm.ny // f, vm.nx // f
    b = blocked[:nz * f, :ny * f, :nx * f].reshape(nz, f, ny, f, nx, f).any(axis=(1, 3, 5))
    c = cost[:nz * f, :ny * f, :nx * f].reshape(nz, f, ny, f, nx, f).max(axis=(1, 3, 5))
    return b, c


# ------------------------------------------------------------ 탐색
class Grid(object):
    def __init__(self, vm, f):
        self.f, self.cell = f, vm.cell * f
        self.x0, self.y0, self.z0 = vm.x0, vm.y0, vm.z0
        self.nz, self.ny, self.nx = vm.nz // f, vm.ny // f, vm.nx // f

    def cell_of(self, X, Y, z):
        return (int(np.clip(math.floor((z - self.z0) / self.cell), 0, self.nz - 1)), int(np.clip(math.floor((Y - self.y0) / self.cell), 0, self.ny - 1)),
                int(np.clip(math.floor((X - self.x0) / self.cell), 0, self.nx - 1)))

    def center(self, k):
        kz, ky, kx = k
        return (self.x0 + (kx + 0.5) * self.cell, self.y0 + (ky + 0.5) * self.cell, self.z0 + (kz + 0.5) * self.cell)


def dijkstra(g, blocked, cost, start, goal, z_lo, z_hi, reach_fn, log, kz_min=0):
    """26-이웃 다익스트라. reach_fn(X,Y,z) → bool (처음 꺼낼 때 한 번). kz_min 보다 낮은 층은 목적지 열에서만 쓴다. 반환 (셀 열, 비용, 통계)"""
    kz_lo = max(0, int(math.floor((z_lo - g.z0) / g.cell)))
    kz_hi = min(g.nz - 1, int(math.floor((z_hi - g.z0) / g.cell)))
    dist = {start: 0.0}
    prev = {}
    done = set()
    heap = [(0.0, start)]
    pops, unreach = 0, 0
    while heap:
        d, k = heapq.heappop(heap)
        if k in done:
            continue
        done.add(k)
        pops += 1
        if k != start and k != goal:
            X, Y, z = g.center(k)
            if not reach_fn(X, Y, z):
                unreach += 1
                continue
        if k == goal:
            path = [k]
            while path[-1] in prev:
                path.append(prev[path[-1]])
            return path[::-1], d, dict(pops=pops, unreach=unreach, visited=len(dist))
        kz, ky, kx = k
        ck = cost[k]
        for dz, dy, dx in NEIGH:
            n = (kz + dz, ky + dy, kx + dx)
            if not (kz_lo <= n[0] <= kz_hi and 0 <= n[1] < g.ny and 0 <= n[2] < g.nx) or n in done:
                continue
            if blocked[n] and n != goal:
                continue
            if n[0] < kz_min and (n[1], n[2]) != (goal[1], goal[2]):
                continue
            nd = d + g.cell * math.sqrt(dz * dz + dy * dy + dx * dx) * 0.5 * (ck + cost[n])
            if nd < dist.get(n, float("inf")):
                dist[n] = nd
                prev[n] = k
                heapq.heappush(heap, (nd, n))
    return None, None, dict(pops=pops, unreach=unreach, visited=len(dist))


def simplify(pts, tol):
    """3D 더글러스-포이커"""
    if len(pts) <= 2:
        return list(pts)
    a, b = np.array(pts[0]), np.array(pts[-1])
    ab = b - a
    L2 = float(ab.dot(ab))
    best, bi = -1.0, -1
    for i in range(1, len(pts) - 1):
        p = np.array(pts[i])
        t = float((p - a).dot(ab)) / L2 if L2 > 0 else 0.0
        dd = float(np.linalg.norm(p - (a + np.clip(t, 0, 1) * ab)))
        if dd > best:
            best, bi = dd, i
    if best <= tol:
        return [pts[0], pts[-1]]
    return simplify(pts[:bi + 1], tol)[:-1] + simplify(pts[bi:], tol)


def volume(g, blocked, cost, unreach=None):
    """값 맵 덩어리 (뷰어의 높이 단면용): 탐색 격자 셀마다 1바이트. 255 = 막힘(장애물·벽·손목), 254 = 닿지 않는 곳(1차 거름), 0~250 = 비용 1 ~ COST_TOP (선형).
    순서 z, y, x. 반환 {"cell", "n": [nz, ny, nx], "o": [x0, y0, z0], "top": COST_TOP, "b64"}"""
    import base64
    top = 1.0 + W_AVOID + W_WEAK + W_SHADOW
    v = np.clip(np.round((cost - 1.0) / (top - 1.0) * 250.0), 0, 250).astype(np.uint8)
    v[blocked] = 255
    if unreach is not None:
        f = g.f
        u = unreach[:g.ny * f, :g.nx * f].reshape(g.ny, f, g.nx, f).any(axis=(1, 3))
        v[:, u] = 254
    return {"cell": g.cell, "n": [g.nz, g.ny, g.nx], "o": [g.x0, g.y0, g.z0], "top": round(top, 2), "b64": base64.b64encode(v.tobytes()).decode("ascii")}


def surface(g, blocked, cost, z_lo, z_hi, z_g):
    """값 맵 면 (뷰어용): 탐색 격자 열마다 끝점이 지날 수 있는 가장 낮은 층의 (든 물체 바닥 높이, 비용). 전부 막힌 열은 z None.
    반환 {"cell": mm, "pts": [[X, Y, z_bottom|None, cost], ...]}"""
    kz_lo = max(0, int(math.floor((z_lo - g.z0) / g.cell)))
    kz_hi = min(g.nz - 1, int(math.floor((z_hi - g.z0) / g.cell)))
    pts = []
    for ky in range(g.ny):
        for kx in range(g.nx):
            X, Y, _ = g.center((0, ky, kx))
            if Y < 100.0:
                continue
            free = np.nonzero(~blocked[kz_lo:kz_hi + 1, ky, kx])[0]
            if free.size:
                kz = kz_lo + int(free[0])
                pts.append([round(X, 1), round(Y, 1), round(g.z0 + (kz + 0.5) * g.cell - z_g, 1), round(float(cost[kz, ky, kx]), 2)])
            else:
                pts.append([round(X, 1), round(Y, 1), None, None])
    return {"cell": g.cell, "pts": pts}


# ------------------------------------------------------------ 물체 하나
def plan_item(vm, P, me, cfg, scene, log=print, dst=None, z_drop=None):
    spec = me["spec"]
    k = carry_check.GP.settings(cfg, "carry", carry_check.GP.CARRY)
    max_safe = float(k.get("max_safe_mm", 240))
    start = (float(me["gp"][0]), float(me["gp"][1]))
    dst = tuple(dst) if dst is not None else tuple(spec.get("target_xy") or P.BOX[spec["box"]])
    roll, z_g = float(spec["roll"]), float(spec["z"])
    z_d = float(z_drop) if z_drop is not None else float(spec["drop"])
    r_me = SB.object_radius(me)
    rad = r_me + carry_check.SWEEP_MARGIN
    gpm = base_to_mat(start[0], start[1])
    exclude = [((me["mat"][0], me["mat"][1]), r_me + carry_check.SKIP_START), ((gpm[0], gpm[1]), r_me + carry_check.SKIP_START)]
    obj = next((o for o in scene.objects if o.get("id") == me["id"] and o.get("base_xy")), None) if scene is not None else None
    if obj:
        exclude.append(((obj["base_xy"][0], obj["base_xy"][1]), r_me + carry_check.SKIP_START))
    self_mask = me.get("_self_mask")
    if self_mask is None:
        self_mask = vm.self_blob([c for c, _ in exclude], r_me + carry_check.SKIP_START)
    out = dict(id=me["id"], cls=me["cls"], ko=C.KO.get(me["cls"], me["cls"]), box=spec["box"], r=r_me)
    t0 = time.time()
    V = value_maps(vm, me, exclude, self_mask, rad, z_g, float(me["h"]))
    f = int(round(SEARCH_CELL / vm.cell))
    g = Grid(vm, f)
    blocked, cost = downsample(vm, V["blocked"], V["cost"], f)
    t_maps = time.time() - t0
    s_mat, d_mat = base_to_mat(start[0], start[1]), base_to_mat(dst[0], dst[1])
    # 들어올리기: 집는 점에서 수직으로 LIFT_MM 이상 (탐색 격자 층 가운데까지). 탐색은 그 꼭대기 셀에서 시작한다
    kz_lift = min(g.nz - 1, int(math.ceil((z_g + LIFT_MM - g.z0) / g.cell - 0.5)))
    z_lift = g.z0 + (kz_lift + 0.5) * g.cell
    kg = g.cell_of(d_mat[0], d_mat[1], z_d)
    ks = g.cell_of(s_mat[0], s_mat[1], z_lift)
    notes = []
    for name, kk in (("들어올린 자리", ks), ("목적지", kg)):
        if blocked[kk]:
            notes.append("%s 셀이 막혀 있어 억지로 연다" % name)
            blocked[kk] = False
    # 낮게 놓기: 상자 안으로 내려가는 목적지 열. 큰 물체(종이컵 반지름 36 + 여유)는 쓸기 반지름이 벽 셀에 걸려 열 전체가 막힌다.
    # 대회 코드는 상자 자리 여유(stereo_bridge.slot_clearance >= 0)만 보고 내려가므로 같은 조건이면 벽 높이까지의 목적지 열을 연다 (실제로 닿는지는 재생 검사가 본다).
    if spec.get("box") in P.BOX and dst == tuple(P.BOX[spec["box"]]) and SB.slot_clearance(cfg, spec["box"], 0, r_me) >= 0:
        kz_top = min(g.nz - 1, int(math.ceil((z_g + float(SB.box_geom(cfg)["wall_h"]) + 15.0 - g.z0) / g.cell)))
        col = [(kz, kg[1], kg[2]) for kz in range(kg[0] + 1, kz_top + 1) if blocked[kz, kg[1], kg[2]]]
        for kk in col:
            blocked[kk] = False
        if col:
            notes.append("목적지 열의 막힌 셀 %d개를 연다 (상자 안으로 내려가기: 벽까지 여유 %.0f mm)" % (len(col), SB.slot_clearance(cfg, spec["box"], 0, r_me)))
    cache = {}

    def reach_fn(X, Y, z):
        key = (round(X), round(Y), round(z))
        if key not in cache:
            x, y = carry_check.mat_to_base(X, Y)
            cache[key] = bool(P.reachable(x, y, z, z, roll))
        return cache[key]

    z_lo, z_hi = min(z_g, z_d) - 5.0, max_safe + 5.0
    t0 = time.time()
    cells, dcost, stat = dijkstra(g, blocked, cost, ks, kg, z_lo, z_hi, reach_fn, log, kz_min=kz_lift)
    t_search = time.time() - t0
    out.update(n_blocked=int(blocked.sum()), n_cells=int(blocked.size), t_maps=round(t_maps, 1), t_search=round(t_search, 1), search=stat, notes=notes,
               surface=surface(g, blocked, cost, z_lo, z_hi, z_g), z_off=z_g, vol=volume(g, blocked, cost, V["unreach"]))
    if cells is None:
        out.update(verdict="길 없음", why="격자 탐색 실패 (꺼낸 셀 %d, 닿지 않음 %d)" % (stat["pops"], stat["unreach"]))
        log("  %-8s 격자 길 없음 (%s)" % (out["ko"], out["why"]))
        return out
    pts_mat = [g.center(kk) for kk in cells]
    lift_top = (start[0], start[1], z_lift)                 # 집는 점 바로 위 (셀 가운데가 아니라 집는 점의 xy: 첫 구간이 수직이 되게)
    pts = [(start[0], start[1], z_g), lift_top] + [tuple(carry_check.mat_to_base(X, Y)) + (z,) for X, Y, z in pts_mat[1:-1]] + [(dst[0], dst[1], z_d)]
    wps = [pts[0]] + simplify(pts[1:], SIMPLIFY_MM)         # 들어올린 자리는 줄이지 않고 경유점으로 남긴다
    legs = []
    for i, (p0, p1) in enumerate(zip(wps[:-1], wps[1:])):
        label = "들어올리기" if i == 0 else ("상자 안으로" if i == len(wps) - 2 else "격자 %d/%d" % (i, len(wps) - 2))
        legs.append((label, p0, p1))
    row = dict(n_cells_path=len(cells), n_wps=len(wps), wps=[[round(v, 1) for v in p] for p in wps], grid_cost=round(dcost, 1),
               max_z=round(max(p[2] for p in pts), 1),
               lift=round(z_lift - z_g, 1),
               track_mat=[[round(X, 1), round(Y, 1), round(z - z_g, 1)] for X, Y, z in ([(s_mat[0], s_mat[1], z_g), (s_mat[0], s_mat[1], z_lift)] + pts_mat[1:-1] + [(d_mat[0], d_mat[1], z_d)])])  # z 는 든 물체 바닥
    try:
        steps = RP.solve(P, legs, roll, int(spec["close"]))
    except RuntimeError as e:
        out.update(verdict="길 없음", why="IK 실패: %s" % e, **row)
        log("  %-8s 격자 길 IK 실패: %s" % (out["ko"], e))
        return out
    sols = RP.flatten(steps)
    t_total, ms, jumps = RP.timing(P, sols)
    sols_h = [steps[0][1][-1]] + RP.flatten(steps[1:])
    sw = RP.sweep_cells(vm, RP.traj(P, sols_h), rad, z_g, float(me["h"]), exclude, self_mask)
    lk = RP.link_cells(vm, P, sols_h, exclude, self_mask)
    blocked_n = sw["occ"] + sw["prior"] + sw["wall"] + lk["occ"] + lk["prior"] + lk["wall"]
    score = t_total + RP.W_WEAK * (sw["weak"] + lk["weak"]) + RP.W_SHADOW * sw["shadow"]
    tips = [RP.tip(P, s) for s in sols]
    row.update(time=round(t_total, 1), n_via=len(sols), jumps=jumps, sweep=sw, link=lk, score=round(score, 2), ok=blocked_n == 0,
               tip_max_z=round(max(p[2] for p in tips), 1), length=round(sum(float(np.linalg.norm(np.subtract(a, b))) for a, b in zip(tips[:-1], tips[1:])), 0))
    if blocked_n:
        verdict = "닿음"
        row["why"] = "닿음: 물체 원기둥 %d·링크 %d 셀 (그중 상자 벽 %d·%d)" % (sw["occ"] + sw["prior"] + sw["wall"], lk["occ"] + lk["prior"] + lk["wall"], sw["wall"], lk["wall"])
    else:
        verdict = "팔 스캔 걸림" if (sw["weak"] + lk["weak"]) else ("그림자 통과" if sw["shadow"] else "통과")
    cmds = [[int(v) for v in s6] + [int(t)] for s6, t in zip(sols[1:], ms)]
    out.update(verdict=verdict, chosen=row, steps=[(label, rows_) for label, rows_ in steps], commands=cmds, fine=carry_check.fine_snapshot(steps))
    log("  %-8s 격자 %d셀→경유 %d  끝 최고 %3.0f  %.1f s  경유점 %d(뛰는 곳 %d)  쓸기 장애물 %d·팔만 %d·모델 %d·그림자 %d·벽 %d  링크 장애물 %d·팔만 %d·벽 %d  → %s   (값 맵 %.0fs, 탐색 %.0fs, 꺼냄 %d·닿지 않음 %d)" % (
        out["ko"], len(cells), len(wps), row["tip_max_z"], t_total, len(sols), jumps, sw["occ"], sw["weak"], sw["prior"], sw["shadow"], sw["wall"],
        lk["occ"] + lk["prior"], lk["weak"], lk["wall"], verdict, t_maps, t_search, stat["pops"], stat["unreach"]))
    return out


def compact(gp):
    """장면 JSON(뷰어)용 요약"""
    c = gp.get("chosen") or {}
    d = dict(verdict=gp["verdict"], why=gp.get("why"), t_search=gp.get("t_search"), n_blocked=gp.get("n_blocked"), n_cells=gp.get("n_cells"),
             surface=gp.get("surface"), z_off=gp.get("z_off"), notes=gp.get("notes"), vol=gp.get("vol"))
    if c:
        d.update(lift=c.get("lift"), n_wps=c["n_wps"], tip_max_z=c["tip_max_z"], time=c.get("time"), jumps=c.get("jumps"), n_via=c.get("n_via"), sweep=c.get("sweep"), link=c.get("link"),
                 length=c.get("length"), track_mat=c["track_mat"], wps=c["wps"], score=c.get("score"))
    return d


def compare(scene, vm, res, cfg=None, log=print, plans=None):
    """물체마다 route_plan(후보 길) 과 격자 탐색을 나란히. 반환 {id: {"route": ..., "grid": ...}}"""
    cfg = cfg or carry_check.load_cfg()
    P = C.load_pick()
    out = {}
    for me in [i for i in res["items"] if i.get("spec")]:
        rp = (plans or {}).get(me["id"]) or RP.plan_item(vm, P, me, cfg, scene, log=lambda s: None)
        gp = plan_item(vm, P, me, cfg, scene, log=log)
        out[me["id"]] = dict(route=rp, grid=gp)
    return out


def table(cmp):
    lines = ["%-8s | %-26s | %-26s" % ("물체", "route_plan (후보 길)", "격자 탐색 (값 맵)"),
             "%-8s | %-26s | %-26s" % ("", "판정 · 길 · 높이 · 시간", "판정 · 경유 · 끝 최고 · 시간")]
    for pid, d in cmp.items():
        r, g = d["route"], d["grid"]
        rc, gc = r.get("chosen"), g.get("chosen")
        rs = "%s · %s · %.0f · %.1f s" % (r["verdict"], rc["route"], rc["height"], rc["time"]) if rc else r["verdict"]
        gs = "%s · %d · %.0f · %.1f s" % (g["verdict"], gc["n_wps"], gc["tip_max_z"], gc["time"]) if gc else "%s (%s)" % (g["verdict"], g.get("why", ""))
        lines.append("%-8s | %-26s | %-26s" % (r["ko"], rs, gs))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--json", default=None)
    ap.add_argument("--cache", default=None, help="맵·물체 피클 (없으면 만들어 저장, 있으면 읽음)")
    a = ap.parse_args()
    results = {}
    if a.cache and os.path.exists(a.cache):
        with open(a.cache, "rb") as f:
            cache = pickle.load(f)
        groups = {cache["folder"]: cache}
    else:
        groups = {}
        for folder, d in map_scene.group(a.scenes).items():
            cloud_sc, model_sc = map_scene.pick(d)
            sc = map_scene.Merged(cloud_sc, model_sc, arm_sc=d.get("up_as"))
            vm = build_map.build(sc, log=lambda s: None)
            res = carry_check.check_scene(sc, vm, log=lambda s: None)
            groups[folder] = dict(folder=folder, vm=vm, res=res, objects=sc.objects)
            if a.cache:
                with open(a.cache, "wb") as f:
                    pickle.dump(groups[folder], f, protocol=2)
    for folder, d in groups.items():
        print("== %s" % folder)

        class _Sc(object):
            objects = d["objects"]
        cmp = compare(_Sc(), d["vm"], d["res"])
        print(table(cmp))
        results[folder] = cmp
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else (o.tolist() if hasattr(o, "tolist") else str(o)))
        print("저장 %s" % a.json)


if __name__ == "__main__":
    main()
