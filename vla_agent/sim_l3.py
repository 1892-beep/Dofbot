#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L3 단일 명령(R1·R2) 상황 시뮬레이션 (2026-12-08).

안내문 '공개 범위 2': 장면에는 물체 3~5개(같은 종류는 하나뿐), 명령은 물체 하나·상자 하나.
  R1  [물체]를 [박스]에 [동작]            지우개를 왼쪽 박스에 넣어줘
  R2  [박스]에 [물체] [동작]  (어순 바꿈)  오른쪽 상자에 비타500을 놓아줘
      [물체]는 [박스]로      (동사 생략)  건전지는 왼쪽으로
      별칭(배터리·나무 블록·병·공·컵…), 말끝(~해줘·~해·~하세요) 변화

1단계(기본): 무작위 장면 x 문장을 규칙 파서 → 검증기까지 돌려 (물체, 상자) 가 기대와 같은지 센다. 팔·카메라 없음, 수백 개도 몇 초.
2단계(--run N): 그중 N개를 가상 장면·가짜 팔(SimWorld)로 실제 실행해 물체가 그 상자에 들어갔는지 본다 (한 명령 약 10~20초).

  python3 sim_l3.py                 # 장면 40개 x 문장 (기본 240건)
  python3 sim_l3.py --n 100 --seed 3
  python3 sim_l3.py --run 6         # 가상 장면 실행 6건 추가
  python3 sim_l3.py --show          # 실패한 문장을 모두 출력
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

# 종류(기본 클래스) → [정상, 불량 변형…]. 장면에는 종류마다 하나만 둔다 (같은 종류가 하나뿐인 물체만 지목)
KINDS = {
    "battery": ["battery"],
    "wood_cube": ["wood_cube", "defect_stain"],
    "eraser": ["eraser"],
    "vita500": ["vita500", "defect_cap", "defect_label"],
    "pingpong_ball": ["pingpong_ball", "defect_dent"],
    "paper_cup": ["paper_cup", "defect_crush"],
}
BASE = {"defect_cap": "vita500", "defect_label": "vita500", "defect_dent": "pingpong_ball", "defect_stain": "wood_cube", "defect_crush": "paper_cup"}
# 명령에서 부르는 이름 (안내문 공개 범위 1 낱말표). 불량 변형도 종류 이름으로 부른다 ("공을 왼쪽에" = 찌그러진 공도 해당)
NAMES = {
    "battery": ["건전지", "배터리", "AA 건전지"],
    "wood_cube": ["원목 큐브", "큐브", "나무 블록"],
    "eraser": ["지우개"],
    "vita500": ["비타500", "비타민 음료", "병"],
    "pingpong_ball": ["탁구공", "공"],
    "paper_cup": ["종이컵", "컵"],
}
BOXES = {"left": ["왼쪽", "좌측"], "right": ["오른쪽", "우측"]}
BOX_NOUN = ["", " 박스", " 상자"]
VERBS = ["넣어", "옮겨", "놓아", "치워", "정리해", "버려", "모아"]
ENDS = ["", "줘", " 줘", "주세요", " 주세요", "라", "요"]
CELLS = {"P1": (-67, 190), "P2": (0, 190), "P3": (67, 190), "P4": (-67, 250), "P5": (0, 250), "P6": (67, 250)}


def josa(word, a, b):
    """받침 있으면 a, 없으면 b (영문·숫자로 끝나면 b)"""
    ch = word[-1]
    if "가" <= ch <= "힣":
        return a if (ord(ch) - 0xAC00) % 28 else b
    return b if ch.isdigit() and ch not in "0136789" else a if ch.isdigit() else b


def make_scene(rng):
    """물체 3~5개, 종류마다 하나, 칸 P1~P6 에 하나씩 (칸 가운데에서 ±15 mm)."""
    n = rng.randint(3, 5)
    kinds = rng.sample(sorted(KINDS), n)
    cells = rng.sample(sorted(CELLS), n)
    objs = []
    for i, (k, cell) in enumerate(zip(kinds, cells)):
        cls = rng.choice(KINDS[k])
        cx, cy = CELLS[cell]
        X, Y = cx + rng.randint(-15, 15), cy + rng.randint(-15, 15)
        objs.append(dict(id="%s_1" % k, cls=cls, base=k, cell=cell, mat=[X, Y]))
    return objs


def scene_json(objs):
    """planner / validator 가 보는 장면 (agent.observe 와 같은 형식)"""
    out = []
    for o in objs:
        d = dict(id=o["id"], **{"class": o["base"]})
        d["status"] = "defect" if o["cls"] in BASE else "normal"
        if o["cls"] in BASE:
            d["defect"] = o["cls"]
        d["reachable"] = True
        d["cell"] = o["cell"]
        d["mat"] = o["mat"]
        out.append(d)
    return {"boxes": ["left", "right"], "robot": {"gripper": "open", "holding": None}, "objects": out}


def make_sentence(rng, kind, box):
    """(문장, 문형 이름). R1 기본 문형, R2 별칭·어순·동사 생략."""
    name = rng.choice(NAMES[kind])
    bw = rng.choice(BOXES[box]) + rng.choice(BOX_NOUN)
    verb = rng.choice(VERBS)
    end = rng.choice(ENDS)
    form = rng.choice(["R1", "R2-order", "R2-short", "R2-topic"])
    if form == "R1":                                   # [물체]를 [박스]에 [동작]
        s = "%s%s %s에 %s%s" % (name, josa(name, "을", "를"), bw, verb, end)
    elif form == "R2-order":                           # [박스]에 [물체] [동작]  ("좌측 박스로 종이컵 치워")
        s = "%s%s %s%s %s%s" % (bw, rng.choice(["에", "로" if bw.endswith(("박스", "상자", "쪽")) else "으로"]),
                                 name, rng.choice(["", josa(name, "을", "를")]), verb, end)
    elif form == "R2-short":                           # [물체]는 [박스]로
        s = "%s%s %s%s" % (name, josa(name, "은", "는"), bw, rng.choice(["으로", "로", "에"]))
    else:                                              # [물체]는 [박스]로 [동작]  ("탁구공은 우측으로 옮겨")
        s = "%s%s %s%s %s%s" % (name, josa(name, "은", "는"), bw, rng.choice(["에", "로" if bw.endswith(("박스", "상자", "쪽")) else "으로"]), verb, end)
    return s, form


SLIDE = [("지우개를 왼쪽 박스에 넣어줘", "eraser", "left"), ("탁구공은 우측으로 옮겨", "pingpong_ball", "right"),
         ("오른쪽 상자에 비타500을 놓아줘", "vita500", "right"), ("좌측 박스로 종이컵 치워", "paper_cup", "left"),
         ("큐브를 오른쪽에 놓아", "wood_cube", "right"), ("건전지는 왼쪽으로", "battery", "left"),
         ("병을 좌측 상자에 넣어", "vita500", "left"), ("나무 블록 오른쪽 박스에 정리해", "wood_cube", "right"),
         ("공을 왼쪽 박스로 옮겨줘", "pingpong_ball", "left")]


def run_slide():
    """안내문 예시 9문장: 여섯 종류가 모두 있는 장면(불량 변형 섞음)에서."""
    rng = random.Random(0)
    objs = [dict(id="%s_1" % k, cls=rng.choice(v), base=k, cell=c, mat=list(CELLS[c]))
            for (k, v), c in zip(sorted(KINDS.items()), ["P1", "P2", "P3", "P4", "P5", "P6"])]
    scene = scene_json(objs)
    rp = PL.RulePlanner()
    ok = 0
    for s, kind, box in SLIDE:
        out = rp.plan(s, scene)
        plan, err = VL.validate(out, scene)
        got = VL.pairs(plan) if (plan and plan.get("status") == "ok" and not err) else (err or out.get("status"), out.get("reason") or out.get("question"))
        good = got == [("%s_1" % kind, box)] and PL.sure(s)[0]
        ok += bool(good)
        if not good:
            print("  실패 (예시) %r → 기대 %s, 결과 %s" % (s, [(kind, box)], got))
    print("안내문 예시 문장: %d/%d 통과 (장면 %s)" % (ok, len(SLIDE), [(o["cls"], o["cell"]) for o in objs]))
    return ok == len(SLIDE)


def run_rules(n_scenes, per_scene, seed, show):
    rng = random.Random(seed)
    rp = PL.RulePlanner()
    total, ok, fails, forms = 0, 0, [], {}
    t0 = time.time()
    for _ in range(n_scenes):
        objs = make_scene(rng)
        scene = scene_json(objs)
        for _ in range(per_scene):
            o = rng.choice(objs)
            box = rng.choice(["left", "right"])
            s, form = make_sentence(rng, o["base"], box)
            sure, rest = PL.sure(s)
            out = rp.plan(s, scene)
            plan, err = VL.validate(out, scene)
            got = VL.pairs(plan) if (plan and plan.get("status") == "ok" and not err) else (err or out.get("status"), out.get("reason") or out.get("question"))
            want = [(o["id"], box)]
            good = (got == want) and sure
            total += 1
            forms.setdefault(form, [0, 0])
            forms[form][0] += 1
            if good:
                ok += 1
                forms[form][1] += 1
            else:
                fails.append((s, form, want, got, "" if sure else "규칙 파서가 모르는 말: %r" % rest, [(x["cls"], x["cell"]) for x in objs]))
    print("규칙 파서 → 검증기: %d/%d 통과 (%.1f초)" % (ok, total, time.time() - t0))
    for f, (a, b) in sorted(forms.items()):
        print("  %-9s %d/%d" % (f, b, a))
    for s, form, want, got, why, sc in (fails if show else fails[:15]):
        print("  실패 [%s] %r → 기대 %s, 결과 %s %s | 장면 %s" % (form, s, want, got, why, sc))
    if not show and len(fails) > 15:
        print("  … 실패 %d건 더 (--show 로 전부)" % (len(fails) - 15))
    return ok == total


def run_sim(n, seed, cfg_path):
    """가상 장면·가짜 팔로 실제 실행. 장면마다 명령 하나."""
    import sort_core as C
    import sim_world
    import agent as A
    cfg = json.load(open(cfg_path))
    base = C.load_config()
    rng = random.Random(seed + 7)
    passed = 0
    for k in range(n):
        objs = make_scene(rng)
        o = rng.choice(objs)
        box = rng.choice(["left", "right"])
        s, form = make_sentence(rng, o["base"], box)
        scene = [[x["cls"], x["mat"][0], x["mat"][1]] for x in objs]
        scfg = dict(base, sim=dict(base["sim"], scene=scene, jitter_px=0.0), llm=dict(cfg.get("llm", {}), backend="rules"), retries=1)
        for key in ("cells", "grip", "carry", "relocate", "place"):
            if key in cfg:
                scfg[key] = cfg[key]
        world = sim_world.SimWorld(scfg)
        logs = []
        ag = A.Agent(scfg, "sim", world, lambda w=world: sim_world.SimDetector(w), logs.append, speed=30.0, tscale=8.0, world=world)
        ag.start(warm=False)
        t0 = time.time()
        try:
            rec = ag.run_command(s, stereo=False)
        finally:
            try:
                ag.close()
            except Exception:
                pass
        idx = objs.index(o)
        res = [(r["id"], r["result"]) for r in (rec.get("result") or [])]
        # 지목한 물체가 그 상자에 들어가고, 잠시 치운 물체까지 모두 ok (skip·fail 없음)
        good = rec["plan"]["status"] == "ok" and (o["id"], "ok") in res and all(r == "ok" for _, r in res) and world.in_box(idx, box)
        passed += bool(good)
        print("%s [%s] %r → %s (%.0f초) %s" % ("통과" if good else "실패", form, s, rec.get("sentence"), time.time() - t0,
                                           "" if good else "| 결과 %s 오류 %s | 장면 %s" % (res, rec.get("errors"), scene)))
        if not good:
            for line in logs[-12:]:
                print("      " + line)
    print("가상 장면 실행: %d/%d 통과" % (passed, n))
    return passed == n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40, help="장면 수 (기본 40)")
    ap.add_argument("--per", type=int, default=6, help="장면마다 문장 수 (기본 6)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run", type=int, default=0, help="가상 장면·가짜 팔로 실제 실행할 건수")
    ap.add_argument("--show", action="store_true", help="실패를 모두 출력")
    ap.add_argument("--config", default=os.path.join(HERE, "agent_config.json"))
    a = ap.parse_args()
    ok = run_slide()
    ok = run_rules(a.n, a.per, a.seed, a.show) and ok
    if a.run:
        ok = run_sim(a.run, a.seed, a.config) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
