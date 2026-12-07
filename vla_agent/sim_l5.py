#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L5 검증·복구(R5·R6) 상황 시뮬레이션 (2026-12-08).

안내문 '공개 범위 4':
  R5   불량 분류: 정상품과 결함 물체를 섞어 놓고 "불량품은 왼쪽에, 정상품은 오른쪽에" 같은 명령. 끝나면 한 문장으로 보고
  R6-1 복구: 관측을 마친 뒤 심판이 목표 물체를 다른 칸으로 옮긴다. 다시 찾아 수행해야 한다
  R6-2 되묻기: 대상이나 박스가 빠진 문장. 팔을 움직이지 않고 질문
  R6-3 거부: 장면에 없는 물체, 할 수 없는 동작. 팔을 움직이지 않고 이유

1단계: 무작위 장면(정상·불량 섞음)에 R5 문장은 기대 (물체, 상자) 와, R6-2·R6-3 문장은 상태(clarify/refuse)·팔을 안 움직임(steps 없음)과 비교.
2단계(--run N): 가상 장면·가짜 팔로 R6-1 복구 N건. prepare(관측·계획) 뒤 목표 물체를 빈 칸으로 옮기고 finish(실행) → 상자에 들어갔는지,
          첫 시도를 빈 자리에 낭비하지 않았는지(집기 전 확인) 본다. R5 문장도 몇 건 실제 실행한다.

  python3 sim_l5.py                 # 1단계
  python3 sim_l5.py --run 6         # 복구 6건 + R5 실행 2건
"""
from __future__ import print_function
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "l2_sort_v2"))
import planner as PL     # noqa: E402
import validator as VL   # noqa: E402
import sim_l3 as L3      # noqa: E402
import sim_l4 as L4      # noqa: E402

DEFECT_KO = {"defect_cap": "뚜껑 없는 병", "defect_label": "라벨 손상 병", "defect_dent": "찌그러진 공", "defect_stain": "얼룩 묻은 큐브", "defect_crush": "찌그러진 컵"}
STATUS = {"normal": ["정상품", "정상 제품", "정상"], "defect": ["불량품", "결함 있는 것", "불량", "결함 물체"]}
UNKNOWN = ["드라이버", "가위", "연필", "망치", "열쇠", "스마트폰"]
BAD_ACT = ["던져서 {box}에 넣어", "{box} 상자에 던져", "바닥에 놔", "공 위에 쌓아", "뒤집어서 {box}에 넣어", "부숴", "밟아"]
VERBS = ["넣어", "옮겨", "버려", "정리해", "치워"]


def make_scene(rng, n=None):
    """정상·불량이 섞인 장면 (불량 변형을 최소 하나 넣는다)."""
    n = n or rng.randint(3, 6)
    kinds = rng.sample(sorted(L3.KINDS), min(n, 6))
    objs, cells, cnt = [], rng.sample(sorted(L3.CELLS), n), {}
    while len(objs) < n:
        for k in kinds:
            if len(objs) >= n:
                break
            objs.append(k)
    rng.shuffle(objs)
    out = []
    for k, c in zip(objs, cells):
        cnt[k] = cnt.get(k, 0) + 1
        cls = rng.choice(L3.KINDS[k])
        cx, cy = L3.CELLS[c]
        out.append(dict(id="%s_%d" % (k, cnt[k]), cls=cls, base=k, cell=c, mat=[cx + rng.randint(-10, 10), cy + rng.randint(-10, 10)]))
    if not any(o["cls"] in L3.BASE for o in out):               # 불량이 하나도 없으면 하나를 불량으로
        o = rng.choice([o for o in out if len(L3.KINDS[o["base"]]) > 1] or out)
        if len(L3.KINDS[o["base"]]) > 1:
            o["cls"] = rng.choice(L3.KINDS[o["base"]][1:])
    return out


def gen_r5(rng, objs):
    """(문장, 문형, 기대 [(id, box)] 집합 비교)"""
    defects = L4.near_first([o for o in objs if o["cls"] in L3.BASE])
    normals = L4.near_first([o for o in objs if o["cls"] not in L3.BASE])
    form = rng.choice(["both", "defect_only", "normal_only", "kind_status", "defect_name"])
    v = rng.choice(VERBS)
    bd, bn = rng.sample(["left", "right"], 2)
    if form == "both":
        a, b = rng.choice(STATUS["defect"]), rng.choice(STATUS["normal"])
        if rng.random() < 0.5:
            s = "%s은 %s에 %s, %s은 %s에 %s" % (a, L3.bx(rng, bd) if hasattr(L3, "bx") else rng.choice(L3.BOXES[bd]), rng.choice(["버리고", "넣고"]), b, rng.choice(L3.BOXES[bn]), v)
        else:
            s = "%s은 %s에, %s은 %s에 %s" % (b, rng.choice(L3.BOXES[bn]), a, rng.choice(L3.BOXES[bd]), v)
        return s, form, [(o["id"], bd) for o in defects] + [(o["id"], bn) for o in normals]
    if form == "defect_only":
        s = "%s만 %s 상자에 %s" % (rng.choice(STATUS["defect"]), rng.choice(L3.BOXES[bd]), v)
        return s, form, [(o["id"], bd) for o in defects]
    if form == "normal_only":
        s = "%s만 %s 상자에 %s" % (rng.choice(STATUS["normal"]), rng.choice(L3.BOXES[bn]), v)
        return s, form, [(o["id"], bn) for o in normals]
    if form == "kind_status":
        kinds = sorted(set(o["base"] for o in objs))
        k = rng.choice(kinds)
        nm = rng.choice(L3.NAMES[k])
        s = "정상 %s만 %s에 넣고 불량은 %s에 버려" % (nm, rng.choice(L3.BOXES[bn]), rng.choice(L3.BOXES[bd]))
        want = [(o["id"], bn) for o in normals if o["base"] == k] + [(o["id"], bd) for o in defects]
        return s, form, want
    d = rng.choice(defects)
    s = "%s%s %s에 %s" % (DEFECT_KO[d["cls"]], L3.josa(DEFECT_KO[d["cls"]], "을", "를"), rng.choice(L3.BOXES[bd]), v)
    return s, form, [(o["id"], bd) for o in defects if o["cls"] == d["cls"]]


def gen_r6(rng, objs):
    """(문장, 문형, 기대 상태). 되묻기(clarify) / 거부(refuse)."""
    kinds = sorted(set(o["base"] for o in objs))
    missing = [k for k in sorted(L3.KINDS) if k not in kinds]
    form = rng.choice(["no_box", "no_object", "pronoun", "absent", "unknown", "bad_act"])
    box = rng.choice(["left", "right"])
    if form == "no_box":
        nm = rng.choice(L3.NAMES[rng.choice(kinds)])
        return "%s%s %s" % (nm, L3.josa(nm, "을", "를"), rng.choice(["박스에 넣어", "상자에 넣어", "치워줘", "옮겨", "정리해"])), form, "clarify"
    if form == "no_object":
        return "%s %s" % (rng.choice(L3.BOXES[box]), rng.choice(["에 넣어", "에 치워줘", "상자에 옮겨", "으로"])), form, "clarify"
    if form == "pronoun":
        return "%s %s" % (rng.choice(["그거", "이거", "저거", "그것"]), rng.choice(["저쪽에 치워줘", "왼쪽에 넣어", "오른쪽으로 옮겨", "치워"])), form, "clarify"
    if form == "absent" and missing:
        nm = rng.choice(L3.NAMES[rng.choice(missing)])
        return "%s%s %s에 넣어" % (nm, L3.josa(nm, "을", "를"), rng.choice(L3.BOXES[box])), form, "refuse"
    if form == "unknown":
        nm = rng.choice(UNKNOWN)
        return "%s%s %s 박스에 넣어" % (nm, L3.josa(nm, "을", "를"), rng.choice(L3.BOXES[box])), form, "refuse"
    nm = rng.choice(L3.NAMES[rng.choice(kinds)])
    return "%s%s %s" % (nm, L3.josa(nm, "을", "를"), rng.choice(BAD_ACT).format(box=rng.choice(L3.BOXES[box]))), "bad_act", "refuse"


SLIDE = [("불량품은 왼쪽에 버리고, 정상품은 오른쪽에 정리해", "ok"), ("결함 있는 것만 좌측 상자에 넣어", "ok"), ("정상 비타500만 오른쪽에 넣고 불량은 왼쪽에 버려", "ok"),
         ("탁구공을 오른쪽 박스에 넣어줘", "ok"), ("그거 저쪽에 치워줘", "clarify"), ("건전지를 박스에 넣어", "clarify"),
         ("드라이버를 왼쪽 박스에 넣어", "refuse"), ("비타500을 던져서 오른쪽에 넣어", "refuse")]


def run_rules(n_scenes, per_scene, seed, show):
    rng = random.Random(seed)
    rp = PL.RulePlanner()
    total, ok, fails, forms = 0, 0, [], {}
    t0 = time.time()
    # 안내문 예시 8문장
    objs = [dict(id="battery_1", cls="battery", base="battery", cell="P1", mat=[-67, 190]), dict(id="vita500_1", cls="defect_cap", base="vita500", cell="P2", mat=[0, 190]),
            dict(id="vita500_2", cls="vita500", base="vita500", cell="P3", mat=[67, 190]), dict(id="pingpong_ball_1", cls="defect_dent", base="pingpong_ball", cell="P4", mat=[-67, 250]),
            dict(id="wood_cube_1", cls="wood_cube", base="wood_cube", cell="P5", mat=[0, 250]), dict(id="paper_cup_1", cls="defect_crush", base="paper_cup", cell="P6", mat=[67, 250])]
    scene = L3.scene_json(objs)
    n_sl = 0
    for s, st in SLIDE:
        out = rp.plan(s, scene)
        plan, err = VL.validate(out, scene)
        good = out["status"] == st and not err and (bool(out["steps"]) if st == "ok" else not out["steps"])
        n_sl += bool(good)
        if not good:
            print("  실패 (예시) %r → 기대 %s, 결과 %s %s" % (s, st, out["status"], out.get("reason") or out.get("question") or VL.pairs(out)))
    print("안내문 예시 문장: %d/%d 통과" % (n_sl, len(SLIDE)))
    for _ in range(n_scenes):
        objs = make_scene(rng)
        scene = L3.scene_json(objs)
        for i in range(per_scene):
            if i % 2 == 0:
                s, form, want = gen_r5(rng, objs)
                got, out = L4.plan_pairs(rp, s, scene)
                if not want:
                    good = out["status"] in ("refuse", "info") and not out["steps"]
                else:
                    good = isinstance(got, list) and sorted(got) == sorted(want)
                exp = want or "refuse/info"
            else:
                s, form, want = gen_r6(rng, objs)
                out = rp.plan(s, scene)
                got = (out["status"], out.get("reason") or out.get("question") or VL.pairs(out))
                good = out["status"] == want and not out["steps"]
                exp = want
            if want != "refuse":                                  # 거부 문장(모르는 물체·할 수 없는 동작)은 LLM 이 있으면 LLM 이 먼저 보므로 sure 를 묻지 않는다
                good = good and PL.sure(s)[0]
            total += 1
            forms.setdefault(form, [0, 0])
            forms[form][0] += 1
            if good:
                ok += 1
                forms[form][1] += 1
            else:
                fails.append((s, form, exp, got, "" if (PL.sure(s)[0] or want == "refuse") else "모르는 말: %r" % PL.sure(s)[1], [(x["cls"], x["cell"]) for x in objs]))
    print("규칙 파서 → 검증기: %d/%d 통과 (%.1f초)" % (ok, total, time.time() - t0))
    for f, (a, b) in sorted(forms.items()):
        print("  %-12s %d/%d" % (f, b, a))
    for s, form, want, got, why, sc in (fails if show else fails[:15]):
        print("  실패 [%s] %r\n      기대 %s\n      결과 %s %s\n      장면 %s" % (form, s, want, got, why, sc))
    return ok == total and n_sl == len(SLIDE)


def _agent(cfg, base, objs):
    import sim_world
    import agent as A
    scene = [[x["cls"], x["mat"][0], x["mat"][1]] for x in objs]
    scfg = dict(base, sim=dict(base["sim"], scene=scene, jitter_px=0.0), llm=dict(cfg.get("llm", {}), backend="rules"), retries=1)
    for key in ("cells", "grip", "carry", "relocate", "place"):
        if key in cfg:
            scfg[key] = cfg[key]
    world = sim_world.SimWorld(scfg)
    logs = []
    ag = A.Agent(scfg, "sim", world, lambda w=world: sim_world.SimDetector(w), logs.append, speed=30.0, tscale=8.0, world=world)
    ag.start(warm=False)
    return ag, world, logs, scene


def run_recover(n, seed, cfg_path):
    """R6-1: prepare(관측·계획) 뒤 목표 물체를 빈 칸으로 옮기고 finish(실행)."""
    import sort_core as C
    cfg = json.load(open(cfg_path))
    base = C.load_config()
    rng = random.Random(seed + 11)
    passed = 0
    for _ in range(n):
        objs = make_scene(rng, n=rng.randint(3, 5))
        o = rng.choice(objs)
        box = rng.choice(["left", "right"])
        s, form = L3.make_sentence(rng, o["base"], box)
        free = [c for c in sorted(L3.CELLS) if c not in set(x["cell"] for x in objs)]
        new_cell = rng.choice(free)
        nx, ny = L3.CELLS[new_cell]
        ag, world, logs, scene = _agent(cfg, base, objs)
        idx = objs.index(o)
        t0 = time.time()
        try:
            rec, plan, phys = ag.prepare(s, stereo=False)
            with world.lock:                                     # 심판이 목표 물체를 다른 칸으로
                world.objs[idx]["X"], world.objs[idx]["Y"] = float(nx), float(ny)
                world.version += 1
            rec = ag.finish(rec, plan, phys)
        finally:
            try:
                ag.close()
            except Exception:
                pass
        res = [(r["id"], r["result"], r.get("tries")) for r in (rec.get("result") or [])]
        mine = [r for r in (rec.get("result") or []) if r["id"] == o["id"]]
        good = plan is not None and plan["status"] == "ok" and mine and mine[0]["result"] == "ok" and world.in_box(idx, box)
        pre = any("집기 전 확인" in l and "다시 계획" in l for l in logs)
        wasted = mine and mine[0].get("tries", 1) > 1
        passed += bool(good)
        print("%s [복구 %s→%s] %r → %s (%.0f초) 집기 전 확인 %s, 시도 %s%s"
              % ("통과" if good else "실패", o["cell"], new_cell, s, rec.get("sentence"), time.time() - t0, "했음" if pre else "안 함",
                 mine[0].get("tries") if mine else "-", "" if good else " | 결과 %s 장면 %s" % (res, scene)))
        if wasted:
            print("      (첫 시도를 빈 자리에 썼음)")
    print("복구 실행: %d/%d 통과" % (passed, n))
    return passed == n


def run_r5(n, seed, cfg_path):
    import sort_core as C
    cfg = json.load(open(cfg_path))
    base = C.load_config()
    rng = random.Random(seed + 23)
    passed = 0
    for _ in range(n):
        objs = make_scene(rng, n=rng.randint(3, 4))
        s, form, want = gen_r5(rng, objs)
        while not want:
            s, form, want = gen_r5(rng, objs)
        ag, world, logs, scene = _agent(cfg, base, objs)
        t0 = time.time()
        try:
            rec = ag.run_command(s, stereo=False)
        finally:
            try:
                ag.close()
            except Exception:
                pass
        ids = [x["id"] for x in objs]
        res = [(r["id"], r["result"]) for r in (rec.get("result") or []) if not r.get("temp")]
        good = rec["plan"]["status"] == "ok" and all(r["result"] == "ok" for r in rec.get("result") or []) \
            and sorted(oid for oid, _ in res) == sorted(oid for oid, _ in want) and all(world.in_box(ids.index(oid), b) for oid, b in want)
        passed += bool(good)
        print("%s [R5 %s] %r → %s (%.0f초)%s" % ("통과" if good else "실패", form, s, rec.get("sentence"), time.time() - t0,
                                             "" if good else " | 기대 %s 결과 %s 장면 %s" % (want, [(r["id"], r["result"], r.get("why")) for r in rec.get("result") or []], scene)))
    print("R5 실행: %d/%d 통과" % (passed, n))
    return passed == n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run", type=int, default=0, help="복구 실행 건수 (R5 실행은 그 1/3)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--config", default=os.path.join(HERE, "agent_config.json"))
    a = ap.parse_args()
    ok = run_rules(a.n, a.per, a.seed, a.show)
    if a.run:
        ok = run_recover(a.run, a.seed, a.config) and ok
        ok = run_r5(max(1, a.run // 3), a.seed, a.config) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
