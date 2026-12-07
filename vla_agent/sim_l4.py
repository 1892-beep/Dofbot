#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L4 다단계 명령(R3·R4) 상황 시뮬레이션 (2026-12-08).

안내문 '공개 범위 3': 두 가지 이상을 한 문장에, 옮길 물체 3~4개. 채점은 물체 하나가 하위 작업 하나.
  R3  [A]는 [박스], [B]는 [박스]      건전지 2개는 왼쪽에, 종이컵은 오른쪽에 넣어
      [물체] [N]개를 [박스]에         같은 종류가 여럿일 때 정확히 그 수만큼
      묶음                           지우개와 큐브를 왼쪽에 모으고, 탁구공은 오른쪽으로
  R4  먼저 … 그다음 …                 말한 순서대로
      [물체]만 빼고 전부 / [물체]가 있으면 … 없으면 …  / 하나만 … 나머지는 그대로 둬 / 전부 / 그 밖의 것은

장면은 3~6개(같은 종류 둘까지), 문장마다 기대 (물체, 상자) 목록을 장면에서 계산해 규칙 파서 → 검증기 결과와 비교한다.
순서가 있는 문형(먼저·그다음, A 는 … B 는 …)은 steps 순서까지, 그 밖에는 집합으로 비교한다.

  python3 sim_l4.py                # 장면 60개 x 문장 5개
  python3 sim_l4.py --run 6        # 가상 장면·가짜 팔 실행 6건 추가
  python3 sim_l4.py --show         # 실패를 모두 출력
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
import sim_l3 as L3      # noqa: E402  (KINDS, NAMES, BOXES, CELLS, josa, scene_json)

VERBS = ["넣어", "옮겨", "놓아", "치워", "정리해", "버려", "모아"]
ENDS = ["", "줘", " 주세요", "라"]


def make_scene(rng):
    """3~6개. 종류마다 하나, 그중 한두 종류는 둘(같은 종류 여럿 → 개수 문형). 칸 P1~P6 에 하나씩."""
    n = rng.randint(3, 6)
    kinds = rng.sample(sorted(L3.KINDS), min(n, 6))
    objs = []
    while len(objs) < n:
        for k in kinds:
            if len(objs) >= n:
                break
            objs.append(k)
    objs = objs[:n]
    rng.shuffle(objs)
    cells = rng.sample(sorted(L3.CELLS), n)
    out, cnt = [], {}
    for k, cell in zip(objs, cells):
        cnt[k] = cnt.get(k, 0) + 1
        cls = rng.choice(L3.KINDS[k])
        cx, cy = L3.CELLS[cell]
        out.append(dict(id="%s_%d" % (k, cnt[k]), cls=cls, base=k, cell=cell, mat=[cx + rng.randint(-10, 10), cy + rng.randint(-10, 10)]))
    return out


def near_first(objs):
    """규칙 파서의 순서: 같은 대상 안에서는 가까운 줄(매트 Y 작은 것)부터"""
    return sorted(objs, key=lambda o: o["mat"][1])


def name(rng, kind):
    return rng.choice(L3.NAMES[kind])


def bx(rng, box):
    return rng.choice(L3.BOXES[box]) + rng.choice(["", " 박스", " 상자"])


def gen(rng, objs):
    """(문장, 문형, 기대 [(id, box)], 순서 비교 여부). 기대가 빈 문장은 만들지 않는다."""
    kinds = sorted(set(o["base"] for o in objs))
    by_kind = {k: near_first([o for o in objs if o["base"] == k]) for k in kinds}
    form = rng.choice(["pair", "pair3", "count", "group", "order", "exclude", "ifelse", "onlykeep", "all", "others"])
    v, e = rng.choice(VERBS), rng.choice(ENDS)
    if form in ("pair", "pair3") and len(kinds) >= (2 if form == "pair" else 3):
        ks = rng.sample(kinds, 2 if form == "pair" else 3)
        parts, want = [], []
        for k in ks:
            b = rng.choice(["left", "right"])
            nm = name(rng, k)
            parts.append("%s%s %s에" % (nm, L3.josa(nm, "은", "는"), bx(rng, b)))
            want += [(o["id"], b) for o in by_kind[k]]
        return ", ".join(parts) + " %s%s" % (v, e), form, want, True
    if form == "count":
        multi = [k for k in kinds if len(by_kind[k]) >= 2]
        if multi:
            k = rng.choice(multi)
            n = rng.randint(1, len(by_kind[k]))
            b = rng.choice(["left", "right"])
            nm = name(rng, k)
            s = "%s %d개%s %s에 %s%s" % (nm, n, rng.choice(["를", "는", ""]), bx(rng, b), v, e)
            return s, form, [(o["id"], b) for o in by_kind[k][:n]], True
    if form == "group" and len(kinds) >= 3:
        a, b2, c = rng.sample(kinds, 3)
        b1, b3 = rng.choice(["left", "right"]), rng.choice(["left", "right"])
        na, nb, nc = name(rng, a), name(rng, b2), name(rng, c)
        s = "%s%s %s%s %s에 %s, %s%s %s로 %s%s" % (na, L3.josa(na, "과", "와"), nb, L3.josa(nb, "을", "를"), bx(rng, b1), rng.choice(["모으고", "넣고", "놓고"]),
                                               nc, L3.josa(nc, "은", "는"), bx(rng, b3), v, e)
        want = [(o["id"], b1) for o in by_kind[a] + by_kind[b2]] + [(o["id"], b3) for o in by_kind[c]]   # 말한 종류 순서, 종류 안에서는 가까운 줄부터
        return s, form, want, True
    if form == "order" and len(kinds) >= 2:
        ks = rng.sample(kinds, min(len(kinds), rng.choice([2, 3])))
        words = ["먼저 ", "그다음 ", "마지막에 "][:len(ks)]
        parts, want = [], []
        for w, k in zip(words, ks):
            b = rng.choice(["left", "right"])
            nm = name(rng, k)
            parts.append("%s%s%s %s에 %s" % (w, nm, L3.josa(nm, "을", "를"), bx(rng, b), rng.choice(["넣고", "놓고", "옮기고"]) if w != words[-1] else v + e))
            want += [(o["id"], b) for o in by_kind[k]]
        return ", ".join(parts), form, want, True
    if form == "exclude" and len(kinds) >= 2:
        k = rng.choice(kinds)
        b = rng.choice(["left", "right"])
        nm = name(rng, k)
        s = "%s만 빼고 전부 %s에 %s%s" % (nm, bx(rng, b), v, e)
        want = [(o["id"], b) for o in near_first([o for o in objs if o["base"] != k])]
        return s, form, want, False
    if form == "ifelse" and len(kinds) >= 1:
        k_if = rng.choice(sorted(L3.KINDS))             # 장면에 있을 수도 없을 수도
        k_else = rng.choice(kinds)
        b1, b2 = rng.choice(["left", "right"]), rng.choice(["left", "right"])
        n1, n2 = name(rng, k_if), name(rng, k_else)
        s = "%s%s 있으면 %s에, 없으면 %s%s %s에 %s%s" % (n1, L3.josa(n1, "이", "가"), bx(rng, b1), n2, L3.josa(n2, "을", "를"), bx(rng, b2), v, e)
        if k_if in by_kind:
            want = [(o["id"], b1) for o in by_kind[k_if]]
        else:
            want = [(o["id"], b2) for o in by_kind[k_else]]
        return s, form, want, True
    if form == "onlykeep":
        k = rng.choice(kinds)
        b = rng.choice(["left", "right"])
        nm = name(rng, k)
        s = "%s 하나만 %s에 %s 나머지는 %s" % (nm, bx(rng, b), rng.choice(["넣고", "놓고", "옮기고"]), rng.choice(["그대로 둬", "그대로 놔둬", "건드리지 마", "가만히 둬"]))
        return s, form, [(by_kind[k][0]["id"], b)], True
    if form == "all":
        b = rng.choice(["left", "right"])
        s = "%s %s로 %s%s" % (rng.choice(["전부", "모두", "다"]), bx(rng, b), v, e)
        return s, form, [(o["id"], b) for o in near_first(objs)], False
    if form == "others" and len(kinds) >= 3:
        a, c = rng.sample(kinds, 2)
        b1, b2 = rng.choice(["left", "right"]), rng.choice(["left", "right"])
        na, nc = name(rng, a), name(rng, c)
        s = "%s%s %s%s %s에, %s %s에 %s%s" % (na, L3.josa(na, "과", "와"), nc, L3.josa(nc, "은", "는"), bx(rng, b1),
                                           rng.choice(["그 밖의 것은", "나머지는", "그 외는", "다른 것들은"]), bx(rng, b2), v, e)
        want = [(o["id"], b1) for o in by_kind[a] + by_kind[c]] + [(o["id"], b2) for o in near_first([o for o in objs if o["base"] not in (a, c)])]
        return s, form, want, False
    return None


SLIDE = [
    ("건전지 2개는 왼쪽에, 종이컵은 오른쪽에 넣어", lambda bk: [(bk["battery"][0]["id"], "left"), (bk["battery"][1]["id"], "left")] + [(o["id"], "right") for o in bk["paper_cup"]]),
    ("지우개와 큐브를 왼쪽에 모으고, 탁구공은 오른쪽으로 옮겨", lambda bk: [(o["id"], "left") for o in bk["eraser"] + bk["wood_cube"]] + [(o["id"], "right") for o in bk["pingpong_ball"]]),
    ("먼저 큐브를 왼쪽에 놓고, 그다음 비타500을 오른쪽에 넣어", lambda bk: [(o["id"], "left") for o in bk["wood_cube"]] + [(o["id"], "right") for o in bk["vita500"]]),
    ("건전지 하나만 오른쪽에 넣고 나머지는 그대로 둬", lambda bk: [(bk["battery"][0]["id"], "right")]),
    ("탁구공만 빼고 전부 왼쪽 박스에 정리해", lambda bk: [(o["id"], "left") for k in bk if k != "pingpong_ball" for o in bk[k]]),
    ("비타500이 있으면 오른쪽에, 없으면 종이컵을 오른쪽에 넣어", lambda bk: [(o["id"], "right") for o in bk["vita500"]] if bk.get("vita500") else [(o["id"], "right") for o in bk["paper_cup"]]),
    ("전부 오른쪽 상자로 옮겨", lambda bk: [(o["id"], "right") for k in bk for o in bk[k]]),
    ("컵과 병은 우측에, 그 밖의 것은 좌측에 넣어", lambda bk: [(o["id"], "right") for o in bk["paper_cup"] + bk["vita500"]] + [(o["id"], "left") for k in bk if k not in ("paper_cup", "vita500") for o in bk[k]]),
]


def plan_pairs(rp, s, scene):
    out = rp.plan(s, scene)
    plan, err = VL.validate(out, scene)
    if plan and plan.get("status") == "ok" and not err:
        return VL.pairs(plan), out
    return (err or out.get("status"), out.get("reason") or out.get("question") or out.get("report")), out


def same(got, want, ordered):
    if not isinstance(got, list):
        return False
    return got == want if ordered else sorted(got) == sorted(want)


def run_slide():
    """안내문 예시 8문장: 건전지 둘·종이컵·지우개·큐브·탁구공 장면(병 없음)과 병이 있는 장면 둘 다."""
    scenes = {
        "병 없음": [("battery", "P1"), ("battery", "P4"), ("paper_cup", "P2"), ("eraser", "P3"), ("wood_cube", "P5"), ("pingpong_ball", "P6")],
        "병 있음": [("battery", "P1"), ("vita500", "P4"), ("paper_cup", "P2"), ("eraser", "P3"), ("wood_cube", "P5"), ("pingpong_ball", "P6")],
    }
    rp = PL.RulePlanner()
    ok, n = 0, 0
    for label, lst in sorted(scenes.items()):
        cnt, objs = {}, []
        for k, c in lst:
            cnt[k] = cnt.get(k, 0) + 1
            objs.append(dict(id="%s_%d" % (k, cnt[k]), cls=k, base=k, cell=c, mat=list(L3.CELLS[c])))
        bk = {k: near_first([o for o in objs if o["base"] == k]) for k in set(o["base"] for o in objs)}
        scene = L3.scene_json(objs)
        for s, f in SLIDE:
            try:
                want = f(bk)
            except (KeyError, IndexError):
                continue                                    # 그 장면에 없는 종류·개수를 지목하는 문장은 건너뜀
            n += 1
            got, out = plan_pairs(rp, s, scene)
            good = sorted(got) == sorted(want) if isinstance(got, list) else False
            ok += bool(good)
            if not good:
                print("  실패 (예시, %s) %r → 기대 %s, 결과 %s" % (label, s, want, got))
    print("안내문 예시 문장: %d/%d 통과" % (ok, n))
    return ok == n


def run_rules(n_scenes, per_scene, seed, show):
    rng = random.Random(seed)
    rp = PL.RulePlanner()
    total, ok, fails, forms = 0, 0, [], {}
    t0 = time.time()
    for _ in range(n_scenes):
        objs = make_scene(rng)
        scene = L3.scene_json(objs)
        made = 0
        while made < per_scene:
            g = gen(rng, objs)
            if g is None:
                continue
            s, form, want, ordered = g
            made += 1
            got, out = plan_pairs(rp, s, scene)
            sure, rest = PL.sure(s)
            good = same(got, want, ordered) and sure
            total += 1
            forms.setdefault(form, [0, 0])
            forms[form][0] += 1
            if good:
                ok += 1
                forms[form][1] += 1
            else:
                fails.append((s, form, want, got, "" if sure else "모르는 말: %r" % rest, [(x["cls"], x["cell"]) for x in objs]))
    print("규칙 파서 → 검증기: %d/%d 통과 (%.1f초)" % (ok, total, time.time() - t0))
    for f, (a, b) in sorted(forms.items()):
        print("  %-9s %d/%d" % (f, b, a))
    for s, form, want, got, why, sc in (fails if show else fails[:15]):
        print("  실패 [%s] %r\n      기대 %s\n      결과 %s %s\n      장면 %s" % (form, s, want, got, why, sc))
    if not show and len(fails) > 15:
        print("  … 실패 %d건 더 (--show 로 전부)" % (len(fails) - 15))
    return ok == total


def run_sim(n, seed, cfg_path):
    import sort_core as C
    import sim_world
    import agent as A
    cfg = json.load(open(cfg_path))
    base = C.load_config()
    rng = random.Random(seed + 7)
    passed = 0
    for _ in range(n):
        objs = make_scene(rng)
        g = None
        while g is None:
            g = gen(rng, objs)
        s, form, want, ordered = g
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
        res = [(r["id"], r["result"]) for r in (rec.get("result") or []) if not r.get("temp")]
        ids = [o["id"] for o in objs]
        want_ids = dict(want)
        in_box = all(world.in_box(ids.index(oid), b) for oid, b in want)
        done = [(oid, r) for oid, r in res]
        good = rec["plan"]["status"] == "ok" and all(r["result"] == "ok" for r in (rec.get("result") or [])) and sorted(oid for oid, _ in done) == sorted(want_ids) and in_box
        if ordered and good:
            good = [oid for oid, _ in done] == [oid for oid, _ in want]
        passed += bool(good)
        print("%s [%s] %r → %s (%.0f초)%s" % ("통과" if good else "실패", form, s, rec.get("sentence"), time.time() - t0,
                                         "" if good else "\n      기대 %s 결과 %s 오류 %s 장면 %s" % (want, [(r["id"], r["result"], r.get("why")) for r in rec.get("result") or []], rec.get("errors"), scene)))
    print("가상 장면 실행: %d/%d 통과" % (passed, n))
    return passed == n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--per", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--config", default=os.path.join(HERE, "agent_config.json"))
    a = ap.parse_args()
    ok = run_slide()
    ok = run_rules(a.n, a.per, a.seed, a.show) and ok
    if a.run:
        ok = run_sim(a.run, a.seed, a.config) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
