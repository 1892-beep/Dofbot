# -*- coding: utf-8 -*-
"""집게 열림·놓기 높이 계획 (2026-12-07). sort_core 는 바꾸지 않고 vla_agent 의 plan_pick 에서 쓴다.

1) clearance(it, items, cfg): sort_core.clearance 와 같되 '바로 옆에 키 큰 물체 - 그것부터' 로 미루지 않는다.
   들고 가는 길(track) 근처의 키 큰 물체·상자 벽은 전처럼 이동 높이를 올린다.
2) choose_open(it, others, spec, cfg): 집게를 열 때 좌우(집게 축 방향)의 이웃을 건드리지 않게 열림 폭을 정한다.
   기본은 끝까지 열기(GRIP_OPEN). 손가락이 쓸고 지나는 자리에 이웃(윗면이 손가락 끝보다 높은 것)이 있으면 그 이웃 앞에서 멈추는 폭으로
   줄이고, 그래도 물체 폭 + min_margin 이 안 나오면 손목을 90° 돌려 다시 본다(회전 대칭인 물체만). 둘 다 안 되면 막힌 이유를 돌려준다.
   폭 ↔ 서보6 각도는 pick_yolo.DEG_PER_MM 의 선형 관계(40 mm 122°, 30 mm 139°)를 쓴다. 40 mm 밖에서는 외삽이므로 open_max_mm 로 막는다.
3) place_height(it, spec, box, slot, pile_h, cfg): 놓기 높이. 물체 바닥이 상자 바닥(또는 그 자리에 먼저 놓인 더미) 위 floor_clear 에 오도록
   drop = pile_h + floor_clear + z(쥐는 면이 물체 바닥에서 떨어진 높이 = 집을 때의 z). 그리퍼가 벽 안으로 들어가는데 손가락이 벽에 닿으면
   벽 위로 올려 놓는다(전처럼 떨어뜨리되 이유를 적는다).
Python 3.6.
"""
from __future__ import print_function
import math

import sort_core as C
import stereo_bridge as SB

CARRY = {"radii_mm": [165, 190, 215, 240, 265, 290], "max_safe_mm": 240, "margin_mm": 15, "inner_first": True, "inner_gap_mm": 10, "side_margin_mm": 25}
RELOCATE = {"enabled": True, "min_h_mm": 100, "corridor_mm": 75, "row_gap_mm": 120,
            "park_spots": {"PL": [-140, 200], "PR": [140, 200]}}   # 잠시 치울 자리: 작업 영역 좌우 바깥(매트 좌표). 칸(P1~P6)보다 먼저 쓴다 (2026-12-08 사용자: 컵을 P5 에 두면 뒤 물체를 가린다)   # min_h 100: 앞줄 통로는 비타500(140)만 치운다. 컵(71)은 넘어간다 (2026-12-08)
GRIP = {"open_margin_mm": 30, "min_margin_mm": 12, "open_max_mm": 70, "pad_mm": 8, "finger_w_mm": 20, "release_margin_mm": 20, "knuckle_extra_mm": 20,
        "always_park": ["paper_cup", "defect_crush"], "always_park_mm": 75}   # 이 품목이 집는 점에서 always_park_mm 안(바로 옆 칸 60~67)에 있으면 계산과 상관없이 잠시 치운다 (2026-12-08 사용자)   # 관절부는 손가락 끝보다 20 mm 더 벌어진다(끝 70 → 관절부 90, 2026-12-08 사용자 측정)   # open_max 90: 끝까지 열면 관절부가 90 mm 까지 벌어진다 (2026-12-08 사용자)
PLACE = {"low": True, "floor_z": 0.0, "pull_mm": 40, "pull_classes": ["paper_cup", "defect_crush"]}   # 매트에 놓을 때(상자 제외) 종이컵은 로봇 쪽으로 40 mm 당겨 놓는다 (2026-12-08 사용자)


def settings(cfg, key, base):
    s = dict(base)
    s.update({k: v for k, v in ((cfg or {}).get(key) or {}).items() if not k.startswith("_")})
    return s


# ------------------------------------------------------------------ 폭 ↔ 서보6
def width_of(deg, cfg=None):
    P = C.load_pick()
    g = settings(cfg, "grip", GRIP)
    return min(float(g["open_max_mm"]), 40.0 + (122.0 - float(deg)) / P.DEG_PER_MM)


def deg_for(width, cfg=None):
    P = C.load_pick()
    g = settings(cfg, "grip", GRIP)
    width = min(float(width), float(g["open_max_mm"]))
    return int(round(min(180.0, max(float(P.GRIP_OPEN), 122.0 - (width - 40.0) * P.DEG_PER_MM))))


def object_width(it, spec):
    """집게 축 방향의 물체 폭 (mm). 상자 모델은 짧은 변 W, 원기둥은 쥐는 높이의 지름."""
    if spec.get("ref") == "box":
        return float(spec.get("W") or 2 * SB.object_radius(it))
    prof = spec.get("profile")
    if prof:
        z = float(spec["z"])
        r = prof[0][1]
        for h, rr in prof:
            if h <= z:
                r = rr
        return 2.0 * float(r)
    return 2.0 * float(spec.get("r") or SB.object_radius(it))


def width_check(it, spec, cfg=None):
    """집은 직후 서보6 각도로 '계획한 높이를 잡았나' 를 보는 기준 (2026-12-07, 비타500 어깨를 잡고 미끄러지던 문제).
    반환 {"expect": 기대 각도, "tol": 허용, "up_mm": 다시 잡을 때 올릴 높이, "max": 최대 횟수, "width": 폭} 또는 None(검사 안 함)."""
    P = C.load_pick()
    g = settings(cfg, "grip", GRIP)
    wc = g.get("width_check") or {}
    cls = it.get("base") or it.get("cls")
    if cls not in (wc.get("classes") or []):
        return None
    w = object_width(it, spec)
    return {"expect": 122.0 - (w - 40.0) * P.DEG_PER_MM, "tol": float(wc.get("tol_deg", 10)), "up_mm": float(wc.get("up_mm", 12)),
            "max": int(wc.get("max", 2)), "width": w}


def drop_min(it, spec, cfg=None):
    """물체별 놓침 판정 하한 각도(이보다 덜 닫힌 상태에서는 '더 닫힘' 을 놓침으로 보지 않음). 비타500: 목보다 얇은 폭(약 152°)에 가야 놓침. 없으면 None."""
    g = settings(cfg, "grip", GRIP)
    d = g.get("drop_min_deg") or {}
    cls = it.get("base") or it.get("cls")
    v = d.get(cls)
    return float(v) if v is not None else None


WRIST_ALT = False      # 손목을 90° 돌린 대체 자세를 쓸지. 2026-12-08 사용자 결정으로 끔: 물체마다 정한 손목(sort_config roll)만 쓴다. 옆 물체가 막으면 치우거나 거부


def symmetric(spec):
    """손목을 90° 돌려 집어도 되는 물체: 원기둥·공·정육면체. 누운 병·지우개·컵 테두리 집기는 아니다. WRIST_ALT 가 꺼져 있으면 항상 False."""
    if not WRIST_ALT:
        return False
    if spec.get("rim_r") or spec.get("lying"):
        return False
    if float(spec.get("roll", 0)) >= 180:                    # 뒤집어 집는 물체(손목 270°)는 돌린 자세를 쓰지 않는다 (2026-12-08 실물: 큐브 옆에 컵이 있자 180° 로 바꿔 집게가 바닥에 닿음)
        return False
    if spec.get("ref") == "box":
        return abs(float(spec.get("L", 0)) - float(spec.get("W", 1))) < 1e-6
    return True


def jaw_axes(gx, gy, roll):
    """집는 점에서 집게가 열리는 축(단위 벡터)과 그 수직 방향. roll 0: 1번 축 기준 접선 방향(좌우), roll 90: 팔 방향."""
    r = math.hypot(gx, gy) or 1.0
    rad = (gx / r, gy / r)
    tan = (-gy / r, gx / r)
    a = math.radians(roll)
    axis = (math.cos(a) * tan[0] + math.sin(a) * rad[0], math.cos(a) * tan[1] + math.sin(a) * rad[1])
    perp = (-axis[1], axis[0])
    return axis, perp


def _limit(gx, gy, roll, tip_z, others, g):
    """이웃 때문에 허용되는 최대 열림 폭 (mm) 과 막는 이웃 이름. 이웃이 없으면 (open_max, None)."""
    axis, perp = jaw_axes(gx, gy, roll)
    limit, who = float(g["open_max_mm"]), None
    for o in others:
        if o.get("xy") is None or o.get("h") is None or float(o["h"]) <= tip_z:
            continue
        dx, dy = o["xy"][0] - gx, o["xy"][1] - gy
        along, across = abs(dx * axis[0] + dy * axis[1]), abs(dx * perp[0] + dy * perp[1])
        r = 2.5 if o.get("cls") == "box_wall" else SB.object_radius(o)
        if across - r < g["finger_w_mm"] / 2.0:
            w = 2.0 * (along - r - g["pad_mm"]) - float(g.get("knuckle_extra_mm", 0))   # 관절부가 끝보다 넓은 만큼 뺀 '끝 폭'
            if w < limit:
                limit, who = w, (C.KO.get(o.get("cls"), o.get("cls")) if o.get("cls") != "box_wall" else "상자 벽")
    return limit, who


def choose_open(it, others, spec, cfg=None):
    """(열림 서보6 각도, roll, 막힌 이유 또는 None, 설명). spec 은 바꾸지 않는다."""
    P = C.load_pick()
    g = settings(cfg, "grip", GRIP)
    if spec.get("rim_r"):
        return P.GRIP_OPEN, spec["roll"], None, "테두리 집기: 끝까지 열기"
    gx, gy = it["gp"][0], it["gp"][1]
    w_obj = object_width(it, spec)
    need = w_obj + float(g["min_margin_mm"])
    tip_z = float(spec["z"]) - P.GRASP_BACK
    rolls = [spec["roll"]] + ([(spec["roll"] + 90) % 180] if symmetric(spec) else [])
    tried = []
    for roll in rolls:
        limit, who = _limit(gx, gy, roll, tip_z, others, g)
        if who is None:
            return P.GRIP_OPEN, roll, None, ("끝까지 열기" if roll == spec["roll"] else "손목 %d°: 끝까지 열기" % (90 + roll))
        if limit >= need:
            w = min(limit, float(g["open_max_mm"]))
            return deg_for(w, cfg), roll, None, "옆 %s 때문에 %.0f mm 만 열기(서보6 %d%s)" % (who, w, deg_for(w, cfg), "" if roll == spec["roll"] else ", 손목 %d°" % (90 + roll))
        tried.append("손목 %d°: %s %.0f mm" % (90 + roll, who, max(0.0, limit)))
    return None, None, "옆 물체가 가까워 집게를 열 공간이 없음 (필요 %.0f mm; %s)" % (need, ", ".join(tried)), ""


def side_blockers(it, others, spec, cfg=None):
    """spec 의 손목으로 집을 때 집게를 열 공간을 막는 옆 물체들 (작업대 물체만, 상자 벽 제외). 치워서 집을 수 있는지는 부르는 쪽이 본다 (2026-12-08)."""
    P = C.load_pick()
    g = settings(cfg, "grip", GRIP)
    if spec.get("rim_r") or it.get("gp") is None:
        return []
    gx, gy = it["gp"][0], it["gp"][1]
    need = object_width(it, spec) + float(g["min_margin_mm"])
    tip_z = float(spec["z"]) - P.GRASP_BACK
    axis, perp = jaw_axes(gx, gy, spec["roll"])
    out = []
    always = set(g.get("always_park") or [])
    for o in others:
        if o.get("cls") in ("obstacle", "box_wall") or o.get("xy") is None or o.get("h") is None or float(o["h"]) <= tip_z:
            continue
        dx, dy = o["xy"][0] - gx, o["xy"][1] - gy
        if always and (o.get("cls") in always or o.get("base") in always) and math.hypot(dx, dy) < float(g.get("always_park_mm", 85)):
            out.append(o)                                    # 종이컵이 바로 옆이면 방향·폭 계산과 상관없이 치운다
            continue
        along, across = abs(dx * axis[0] + dy * axis[1]), abs(dx * perp[0] + dy * perp[1])
        r = SB.object_radius(o)
        room = 2.0 * (along - r - g["pad_mm"]) - float(g.get("knuckle_extra_mm", 0))   # 끝 폭 기준 (관절부 여유를 뺀 값). 컵(r 36)이 67 mm 옆이면 26 → 큐브(42)·공(51)·지우개(32)는 치움, 건전지(26)는 좁혀 집음
        if across - r < g["finger_w_mm"] / 2.0 and room < need:
            out.append(o)
    return out


def _leg_safe(it, p0, p1, items, cfg, away_ok=False):
    """p0 → p1 (반지름·방향각 보간) 구간을 들고 지날 때 필요한 이동 높이와 걸리는 물체 이름. 들고 가는 물체 반지름 + 장애물 반지름 + 여유로 부풀린다.
    away_ok: 시작점 옆에 있던 물체(집을 때 이미 이웃)로부터 멀어지는 구간이면 그 물체는 세지 않는다 (안쪽으로 당기는 첫 구간)."""
    c, spec = cfg["clearance"], it["spec"]
    r_me = SB.object_radius(it)
    safe, hit = float(spec["safe"]), []
    track = C._track(p0, p1)
    for o in items:
        if o is it or o.get("xy") is None or (it.get("xy") is not None and o.get("cls") != "box_wall" and C.same_object(o, it)):
            continue
        ox, oy = o["xy"]
        if away_ok and o.get("cls") != "box_wall" and math.hypot(ox - p1[0], oy - p1[1]) > math.hypot(ox - p0[0], oy - p0[1]) + 5:
            continue
        r_o = 2.5 if o.get("cls") == "box_wall" else SB.object_radius(o)
        near = max(float(c["track_mm"]), r_me + r_o + max(float(c["margin_mm"]), float(settings(cfg, "carry", CARRY).get("side_margin_mm", 25))))
        if min(math.hypot(ox - tx, oy - ty) for tx, ty in track) < near:
            need = spec["z"] + o["h"] + c["margin_mm"]
            if need > safe:
                safe = need
            if o.get("cls") != "box_wall":
                hit.append(C.KO.get(o.get("cls"), o.get("cls")))
    return safe, hit


def clearance(it, items, cfg):
    """sort_core.clearance 에서 '그것부터' 를 뺀 것: (None, 필요한 이동 높이). 길 위의 물체는 반지름을 더해(부풀려) 본다."""
    P = C.load_pick()
    spec = it["spec"]
    dst = tuple(spec.get("target_xy") or P.BOX[spec["box"]])
    safe, _ = _leg_safe(it, (it["gp"][0], it["gp"][1]), dst, items, cfg)
    return None, safe


def plan_carry(it, items, cfg):
    """들고 가는 길 (2026-12-07): 곧장 가는 길에 키 큰 물체가 있어 이동 높이가 닿지 않거나 carry.max_safe_mm 를 넘으면,
    반지름을 먼저 바꿔(1번 축 기준 r) 그 반지름에서 돌아간 뒤 목적지로 가는 우회로를 찾는다. 반환 (경유점 [(x, y)...], 이동 높이, 설명).
    우회로가 없으면 곧장 가는 길과 그 높이를 돌려준다 (닿는지는 부르는 쪽이 grasp_point 로 본다)."""
    P = C.load_pick()
    spec = it["spec"]
    k = settings(cfg, "carry", CARRY)
    start = (it["gp"][0], it["gp"][1])
    dst = tuple(spec.get("target_xy") or P.BOX[spec["box"]])
    direct, hit = _leg_safe(it, start, dst, items, cfg)
    roll = spec["roll"]

    def reach(x, y, z):
        return P.reachable(x, y, z, z, roll)

    a0, a1 = math.atan2(start[1], start[0]), math.atan2(dst[1], dst[0])
    if hit and k.get("inner_first", True):
        # 곧장 가는 길 옆에 물체가 있으면(넘어가야 함) 1번 축 쪽으로 먼저 당겨(안쪽 반지름) 아무것도 없는 반지름에서 돌아간 뒤 목적지로 간다.
        # 2026-12-08 실물: 1열에서 집어 상자로 가는 동안 든 물체의 끝이 2열 물체에 닿았다. 안쪽 반지름 중 가장 바깥(이동이 적은) 것을 고른다
        r_lim = min(math.hypot(*start), math.hypot(*dst)) - float(k.get("inner_gap_mm", 10))
        best_in = None
        for r in sorted((float(v) for v in k["radii_mm"]), reverse=True):
            if r >= r_lim:
                continue
            v0 = (r * math.cos(a0), r * math.sin(a0))
            v1 = (r * math.cos(a1), r * math.sin(a1))
            need, names = float(spec["safe"]), []
            for i_, (p_, q_) in enumerate(((start, v0), (v0, v1), (v1, dst))):
                s_, h_ = _leg_safe(it, p_, q_, items, cfg, away_ok=(i_ == 0))
                need = max(need, s_)
                names += h_
            if names or need > float(k["max_safe_mm"]):
                continue
            if not all(reach(x, y, need) for x, y in (start, v0, v1, dst)):
                continue
            best_in = ([v0, v1], need, r)
            break
        if best_in is not None:
            via, need, r = best_in
            return via, need, "안쪽 반지름 %.0f 으로 당겨 돌아감 (곧장 가면 %s 옆을 지남; 높이 %.0f)" % (r, ", ".join(hit), need)
    if direct <= float(k["max_safe_mm"]) and reach(start[0], start[1], direct) and reach(dst[0], dst[1], direct):
        return [], direct, ("곧장 (높이 %.0f, 넘는 물체: %s)" % (direct, ", ".join(hit))) if hit else "곧장"
    best = None
    for r in [float(v) for v in k["radii_mm"]]:
        v0 = (r * math.cos(a0), r * math.sin(a0))
        v1 = (r * math.cos(a1), r * math.sin(a1))
        legs = [(start, v0), (v0, v1), (v1, dst)]
        need, names = float(spec["safe"]), []
        for p, q in legs:
            s, h = _leg_safe(it, p, q, items, cfg)
            need = max(need, s)
            names += h
        if need > float(k["max_safe_mm"]):
            continue
        if not all(reach(x, y, need) for x, y in (start, v0, v1, dst)):
            continue
        key = (need, abs(r - math.hypot(*start)))
        if best is None or key < best[0]:
            best = (key, [v0, v1], need, names, r)
    if best is None:
        return [], direct, "우회로 없음 (곧장 높이 %.0f, 넘는 물체: %s)" % (direct, ", ".join(hit))
    _, via, need, names, r = best
    return via, need, "반지름 %.0f 으로 우회 (높이 %.0f%s)" % (r, need, (", 넘는 물체: " + ", ".join(names)) if names else "")


def release_deg(it, spec, cfg=None):
    """놓을 때 열림 각도: 쥔 폭(물체 폭 또는 닫힘 각도의 폭) + release_margin 만 연다."""
    P = C.load_pick()
    g = settings(cfg, "grip", GRIP)
    w_obj = object_width(it, spec) if not spec.get("rim_r") else 0.0
    w_held = max(w_obj, 40.0 + (122.0 - float(spec["close"])) / P.DEG_PER_MM)
    return deg_for(w_held + float(g["release_margin_mm"]), cfg)


def place_height(it, spec, box, slot, pile_h, cfg=None):
    """(놓기 높이 drop, 놓을 때 열림 각도 release, 설명). drop 은 쥐는 면 가운데 높이(spec z·drop 과 같은 기준)."""
    P = C.load_pick()
    p = settings(cfg, "place", PLACE)
    g = settings(cfg, "grip", GRIP)
    geom = SB.box_geom(cfg or {})
    release = release_deg(it, spec, cfg)
    if not p["low"]:
        return float(spec["drop"]), P.GRIP_OPEN, "설정(place.low=false): 물체 값 놓기 높이"
    z = float(spec["z"])
    drop = float(p["floor_z"]) + float(pile_h) + float(geom["floor_clear"]) + z
    note = "바닥%s 위 %.0f mm 에 바닥이 오게" % ((" 더미 %.0f" % pile_h) if pile_h else "", geom["floor_clear"])
    tip = drop - P.GRASP_BACK
    if tip < float(geom["wall_h"]):
        # 손가락이 벽 안으로 들어간다: 열린 손가락 끝이 안쪽 벽에 닿지 않는지 (집게 축 방향 반 폭 + 패드, 수직 방향 손가락 두께 반)
        bx, by = P.BOX[box]
        dx, dy = P.BOX_SLOTS[slot % len(P.BOX_SLOTS)]
        axis, perp = jaw_axes(bx + dx, by + dy, spec["roll"])
        half_t = float(g["finger_w_mm"]) / 2.0

        def fits(deg):
            half_w = width_of(deg, cfg) / 2.0 + float(g["pad_mm"])
            for sx, sy in ((half_w, half_t), (half_w, -half_t), (-half_w, half_t), (-half_w, -half_t)):
                px = dx + sx * axis[0] + sy * perp[0]
                py = dy + sx * axis[1] + sy * perp[1]
                if abs(px) > geom["inner"][0] / 2.0 - 2 or abs(py) > geom["inner"][1] / 2.0 - 2:
                    return False
            return True
        if fits(P.GRIP_OPEN):
            release = P.GRIP_OPEN                       # 벽 안에서도 끝까지 열 수 있으면 놓을 때 바로 끝까지 연다 → 올라오기·복귀가 한 궤적 (중간 정지 없음, 2026-12-07)
        elif not fits(release):
            drop = max(drop, float(geom["wall_h"]) + P.GRASP_BACK + 5.0)
            release = P.GRIP_OPEN
            note = "손가락이 벽에 닿아 벽 위(%.0f)에서 놓음" % drop
    else:
        release = P.GRIP_OPEN                           # 벽 위면 끝까지 열어도 걸릴 것이 없다
    drop = min(drop, float(spec["drop"]))                      # 물체 값의 놓기 높이보다 높이 놓지는 않는다
    return round(drop, 1), release, note
