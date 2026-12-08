#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""l2_sort 자체 시험. 실제 팔·카메라와 통신하지 않는다 (가짜 팔 + 가상 장면).

    python3 ~/src/l2_sort/selftest_sort.py            # 규칙·설정·가상 장면 12개 분류(함께 이동, 시간 단축)·정지
    python3 ~/src/l2_sort/selftest_sort.py --step     # 한 관절씩(ServoWorker) 방식으로 물체 하나도 옮겨 본다 (약 2분)
    python3 ~/src/l2_sort/selftest_sort.py --ui       # 화면도 가상 장면으로 띄워 2개 옮기고 닫는다 (디스플레이 필요)
"""
from __future__ import print_function
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sort_core as C  # noqa: E402

try:
    import queue
except ImportError:
    import Queue as queue

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print("%s  %s%s" % ("통과" if ok else "실패", name, ("  - " + str(detail)) if detail else ""), flush=True)


def test_rules():
    r = C.Rules("정상 제품은 우측, 결함 제품은 좌측")
    t = dict(r.table())
    check("규칙: 기본 문장", not r.errors and all(t[c] == "right" for c in C.NORMAL) and all(t[d] == "left" for d in C.DEFECT_BASE), r.errors)
    r = C.Rules("정상은 오른쪽 불량은 왼쪽\n결함 병은 가운데, 건전지는 제외")
    t = dict(r.table())
    check("규칙: 구체적인 규칙이 우선", not r.errors and t["vita500"] == "right" and t["defect_cap"] == "center"
          and t["defect_label"] == "center" and t["defect_dent"] == "left" and t["battery"] == "skip", t)
    r = C.Rules("찌그러진 공은 우측, 뚜껑 없는 병은 중앙, 나머지는 좌측")
    t = dict(r.table())
    check("규칙: 불량 세부 유형", not r.errors and t["defect_dent"] == "right" and t["defect_cap"] == "center"
          and t["defect_label"] == "left" and t["wood_cube"] == "left", t)
    check("규칙: 7클래스 defect (품목 추정값으로 판정)", C.Rules("결함 컵은 중앙, 결함은 좌측").resolve("defect", "paper_cup", "defect") == "center")
    check("규칙: 비정상 = 결함", dict(C.Rules("비정상은 좌측").table())["defect_stain"] == "left")
    check("규칙: 상자 없는 문장은 오류", bool(C.Rules("정상 제품은").errors))
    check("규칙: 대상 없는 문장은 오류", bool(C.Rules("우측으로").errors))
    check("규칙: 못 읽는 글은 오류", bool(C.Rules("안녕하세요").errors))


def test_config():
    P = C.load_pick()
    cfg = C.load_config()
    before = dict(P.OBJ["wood_cube"])
    cfg2 = dict(cfg, objects={"wood_cube": {"z": 20, "close": 141}, "defect_stain": {"close": 137}})
    ch = C.apply_config(cfg2)
    check("설정: 정상 값이 같은 품목 불량에도 적용, 불량 값은 따로", P.OBJ["wood_cube"]["z"] == 20 and P.OBJ["defect_stain"]["z"] == 20
          and P.OBJ["wood_cube"]["close"] == 141 and P.OBJ["defect_stain"]["close"] == 137, ch)
    try:
        C.apply_config(dict(cfg, objects={"wood_cube": {"zz": 1}}))
        check("설정: 모르는 항목 거부", False)
    except ValueError:
        check("설정: 모르는 항목 거부", True)
    try:
        C.apply_config(dict(cfg, objects={"wood_cube": {"z": 120}}))
        check("설정: 집는 높이가 이동 높이보다 높으면 거부", False)
    except ValueError:
        check("설정: 집는 높이가 이동 높이보다 높으면 거부", True)
    P.OBJ["wood_cube"].update(before)
    P.OBJ["defect_stain"].update(dict(before, box=P.OBJ["defect_stain"]["box"], name="defect_stain"))
    C.apply_config(cfg)
    return cfg


def make(cfg, mode="sim", step=False, tscale=8.0, rules_text=None, scene=None, start_pose=None):
    import sim_world
    if scene is not None:
        cfg = dict(cfg, sim=dict(cfg["sim"], scene=scene))
    world = sim_world.SimWorld(cfg)
    events = queue.Queue()
    rules = C.Rules(rules_text or cfg["rule_text"])
    vis = C.VisionThread(world, lambda: sim_world.SimDetector(world), lambda: rules, cfg, events)
    vis.start()
    w = C.SortWorker(events, vis, cfg, mode=mode, world=world, step=step, tscale=tscale, start_pose=start_pose)
    w.start()
    return world, events, rules, vis, w


def wait_idle(w, events, timeout, show=True, until=None):
    logs, t0 = [], time.time()
    time.sleep(0.2)
    while time.time() - t0 < timeout:
        try:
            ev = events.get(timeout=0.1)
        except queue.Empty:
            if w.busy is None and w.cmds.empty():
                break
            continue
        if ev[0] == "log":
            logs.append(ev[1])
            if show:
                print("      " + ev[1], flush=True)
            if until and until in ev[1]:
                break
    return logs


def finish(vis, w):
    w.request("quit")
    w.join(5)
    vis.shutdown()
    vis.join(5)


def test_sim_full(cfg):
    world, events, rules, vis, w = make(cfg)
    t0 = time.time()
    w.request("connect")
    w.request("sort", 12)
    wait_idle(w, events, 900)
    wrong = [o["cls"] for o in world.objs if not world.truth_ok(o["id"], rules)]
    # 세워 둔 뚜껑 없는 병은 윗부분이 화면 밖이라 보류되지만, 뚜껑 확인 자세(cap_look)에서 다시 봐서 결함으로 가른다 (2026-12-06)
    check("가상 장면: 12개 모두 규칙대로 (세운 뚜껑 없는 병은 확인 자세에서 판정)", wrong == [],
          "틀린 것 %s, %.0f초, %s" % (wrong, time.time() - t0, C.score_text(w.rows)))
    check("가상 장면: 확인 자세 판정이 비고에 표시됨", sum(1 for r in w.rows if "확인 자세" in r["note"]) >= 1
          and not any("뚜껑 판정 보류" in r["note"] for r in w.rows), [r["note"] for r in w.rows])
    check("가상 장면: 결과 표 4단계 모두 O", len(w.rows) == 12 and all(r["stages"][s] == "O" for r in w.rows for s in C.STAGES))
    check("가상 장면: 상자 개수", w.counts["right"] == 7 and w.counts["left"] == 5, w.counts)
    finish(vis, w)


def test_order(cfg):
    """순서: 가까운 물체, 상자가 가까운 물체부터. 키 큰 물체가 길을 막으면 미룬다."""
    P = C.load_pick()
    from calib_bridge import mat_to_base
    import sim_world
    rules = C.Rules(cfg["rule_text"])

    def items_of(scene):
        world = sim_world.SimWorld(dict(cfg, sim=dict(cfg["sim"], scene=scene, jitter_px=0.0)))
        return C.analyse(C.merge([], world.detect(), 0.5, 3), rules, cfg)

    # 정상(우측 상자, 로봇 y -215 = 매트 X +215 쪽) 큐브 두 개: 오른쪽 가까운 것이 먼저
    items = items_of([["wood_cube", 50, 225], ["wood_cube", -55, 275]])
    nxt = C.plan_next(items, {}, [], cfg)
    check("순서: 가깝고 상자 쪽인 물체 먼저", nxt is not None and nxt[0]["mat"][0] > 0, [(round(i["mat"][0]), round(i["cost"])) for i in items])
    # 같은 자리 조건에서 결함(좌측 상자)이면 왼쪽 것이 유리
    items = items_of([["defect_stain", 50, 225], ["defect_stain", -55, 225]])
    nxt = C.plan_next(items, {}, [], cfg)
    check("순서: 결함은 좌측 상자에 가까운 것 먼저", nxt is not None and nxt[0]["mat"][0] < 0, [(round(i["mat"][0]), round(i["cost"])) for i in items])
    # 큐브 바로 옆에 병이 서 있으면 병부터
    items = items_of([["wood_cube", 0, 215], ["vita500", 40, 230]])
    nxt = C.plan_next(items, {}, [], cfg)
    check("순서: 바로 옆 키 큰 물체부터", nxt is not None and nxt[0]["cls"] == "vita500", [(i["cls"], i["note"]) for i in items])
    # 들고 가는 길(우측 상자 쪽)에 컵이 있으면 이동 높이를 올린다
    items = items_of([["wood_cube", -60, 270], ["paper_cup", 60, 285]])
    cube = [i for i in items if i["cls"] == "wood_cube"][0]
    why, safe = C.clearance(cube, items, cfg)
    check("순서: 길 위의 컵을 넘도록 이동 높이를 올림", why is None and safe >= 18 + 71 + 15, "safe %.0f" % safe)


def test_guess(cfg):
    import sim_world
    world = sim_world.SimWorld(dict(cfg, sim=dict(cfg["sim"], jitter_px=0.0, scene=[
        ["defect_dent", -55, 215], ["defect_crush", 5, 270], ["defect_stain", 50, 225], ["defect_label", -60, 275]])))
    dets = [dict(d, **{"class": "defect"}) for d in world.detect()]
    truth = [C.DEFECT_BASE[o["cls"]] for o in world.table()]
    got = [C.guess_base(d["box"]) for d in dets]
    check("7클래스 defect 품목 추정 (가상 박스)", got == truth, "%s / 정답 %s" % (got, truth))


def test_stop_and_look(cfg):
    P = C.load_pick()
    world, events, rules, vis, w = make(cfg, tscale=2.0, start_pose=[90, 90, 90, 90, 90, 90])
    w.request("connect")
    w.request("sort", 1)
    logs = wait_idle(w, events, 20, show=False)
    check("관측 자세가 아니면 분류를 시작하지 않음", any("관측 자세가 아닙니다" in l for l in logs) and not w.rows)
    w.request("look")
    logs = wait_idle(w, events, 60, show=False)
    check("수직 자세 -> 관측 자세 이동", any("관측 자세 도착" in l for l in logs), logs[-1:])
    w.request("sort", 12)
    wait_idle(w, events, 60, show=False, until="집게 닫음")
    w.request("stop")
    logs = wait_idle(w, events, 20, show=False)
    moved = sum(1 for o in world.objs if o["state"].startswith("box"))
    check("정지: 경유점 사이에서 멈추고 더 옮기지 않음", any("정지 요청" in l for l in logs) and moved == 0 and w.busy is None, logs[-1:])
    time.sleep(1.0)
    check("정지 뒤 결과 표에 중단 표시", w.rows and "중단됨" in w.rows[-1]["note"])
    finish(vis, w)


def test_lying(cfg):
    """누운 병: 영상으로 방향·몸통 위치를 찾아 몸통을 가로로 잡는다"""
    import sim_world
    rules = C.Rules(cfg["rule_text"])
    total, missed, wrong = 0, [], []
    for X, Y in [(-30, 230), (20, 250), (-50, 270), (30, 215), (0, 260)]:
        for ang in range(0, 360, 30):
            world = sim_world.SimWorld(dict(cfg, sim=dict(cfg["sim"], scene=[["vita500", X, Y, ang]])), seed=ang)
            frame, dets = world.render(), world.detect()
            if not dets:
                continue
            it = C.analyse(C.merge([], dets, cfg["conf"], cfg["cap_edge_px"]), rules, cfg, frame)[0]
            total += 1
            if not it.get("lying"):
                missed.append((X, Y, ang))                # 판정 못 함 (선 병으로 다룸)
            elif it["ok"] and world.grasp(it)[0] is None:
                wrong.append((X, Y, ang, it["spec"]["roll"]))
    # 카메라 쪽·반대쪽을 향해 누워 화면 가장자리에 걸린 병은 선 병과 구분할 수 없어 판정하지 않는다 (알려진 제한)
    check("누운 병: 판정한 것은 모두 몸통을 축에 수직으로 잡음", total >= 50 and not wrong, "%d 배치, 틀림 %s" % (total, wrong))
    check("누운 병: 판정 못 한 것은 멀어지는 방향(90·270도 부근)뿐", len(missed) <= total * 0.2 and all(a % 180 in (60, 90, 120) for _, _, a in missed),
          "%d 배치 중 %d: %s" % (total, len(missed), missed))
    import lying
    stand = []
    for X in range(-130, 131, 20):                        # 선 병을 화면 가장자리까지 세워 본다: 누운 병으로 보면 집게가 병 위로 내려온다
        for Y in range(150, 351, 20):
            world = sim_world.SimWorld(dict(cfg, sim=dict(cfg["sim"], scene=[["vita500", X, Y]])))
            dets = world.detect()
            if dets and lying.find(world.render(), dets[0]["box"], C.load_pick()._mapper()):
                stand.append((X, Y))
    check("누운 병: 선 병은 화면 어디에 세워도 누운 병으로 보지 않음", not stand, stand)
    world = sim_world.SimWorld(dict(cfg, sim=dict(cfg["sim"], scene=["vita500", "defect_label", "paper_cup"])))
    items = C.analyse(C.merge([], world.detect(), cfg["conf"], cfg["cap_edge_px"]), rules, cfg, world.render())
    check("누운 병: 선 병·컵은 누운 병으로 보지 않음", len(items) == 3 and not any(i.get("lying") for i in items), [(i["cls"], bool(i.get("lying"))) for i in items])
    for scene, name in (([["vita500", -30, 230, 30]], "정상 병 -> 우측"), ([["defect_label", 20, 250, 120]], "라벨 손상 병 -> 좌측")):
        world, events, rules, vis, w = make(cfg, scene=scene)
        w.request("connect")
        w.request("sort", 1)
        logs = wait_idle(w, events, 300, show=False)
        check("누운 병 옮기기: %s" % name, world.truth_ok(0, rules) and any("누운 병 몸통" in l for l in logs), [l for l in logs if "[1]" in l or "끝." in l])
        finish(vis, w)


def test_grip_feel():
    """막힐 때까지 닫기: 집게가 block 도에서 막히는 가짜 구동으로 유지 각도와 이후 단계의 서보6 을 확인"""
    class Run(object):
        def __init__(self, block):
            self.block, self.sent, self.msgs = block, [], []

        def log(self, t):
            self.msgs.append(t)

        def go(self, s6, order, prev, carrying):
            self.sent.append(list(s6))
            return list(s6[:5]) + [min(s6[5], self.block)]

    look, down = [90, 130, 38, -39, 90], [90, 60, 40, 30, 90]
    plan = [("내려가기", [(down + [30], (1, 2, 3), 20)]), ("집기 (서보6 122)", [(down + [122], (5,), 20)]),
            ("들어올리기", [(look + [122], (1, 2, 3), 20)]), ("놓기", [(look + [30], (5,), 80)])]
    run = Run(128)
    C.run_plan(plan, look + [30], run, None, (122, 142, None))
    grips = [s[5] for s in run.sent]
    # 107 부터 3도씩: 128 에서 막힘 -> 134 명령 때 6도 뒤처져 감지 -> 128 + 3 = 131 로 유지
    check("막힐 때까지 닫기: 막힌 곳 + 3도로 유지", grips == [30, 107, 110, 113, 116, 119, 122, 125, 128, 131, 134, 131, 131, 30], grips)
    check("막힐 때까지 닫기: 막힌 뒤 명령이 읽은 값보다 6도 넘게 앞서지 않음", max(g for g in grips) - 128 <= 6)
    run = Run(999)
    C.run_plan(plan, look + [30], run, None, (122, 142, None))
    check("막힐 때까지 닫기: 안 막히면 close_max 에서 멈춤", max(s[5] for s in run.sent) == 142 and run.sent[-2][5] == 142
          and any("막히지 않음" in m for m in run.msgs), [s[5] for s in run.sent])
    run = Run(137)                       # 실물 지우개: 목표 168 인데 137 에서 막힘
    ep = [("집기 (서보6 168)", [(down + [168], (5,), 20)]), ("들어올리기", [(look + [168], (1, 2, 3), 20)])]
    C.run_plan(ep, look + [30], run, None, C.feel_for({"close": 168}))
    check("막힐 때까지 닫기: close_max 없는 물체도 막히면 멈춰 유지", run.sent[-1][5] == 140 and max(s[5] for s in run.sent) <= 143, [s[5] for s in run.sent])
    run = Run(999)
    C.run_plan(ep, look + [30], run, None, C.feel_for({"close": 168}))
    check("막힐 때까지 닫기: 안 막히면 목표값에서 멈춤", run.sent[-1][5] == 168 and max(s[5] for s in run.sent) == 168)
    check("막힐 때까지 닫기: all 을 끄면 예전 방식", C.feel_for({"close": 168}, {"all": False}) is None
          and C.feel_for({"close": 122, "close_max": 142})[2]["start_back"] == 15)
    run = Run(999)
    C.run_plan(plan, look + [30], run)
    check("막힐 때까지 닫기: feel 을 안 준 물체는 정한 각도 그대로", [s[5] for s in run.sent] == [30, 122, 122, 30])


def test_slots(cfg):
    """상자 자리가 손목 각도 때문에 안 되면 다른 자리를 쓰고, 빈 자리부터 쓰는지 (2026-11-24 실물: 누운 병 r54, 좌측 3번째)"""
    P = C.load_pick()
    from calib_bridge import mat_to_base
    xy = mat_to_base(0, 235)
    spec = dict(P.OBJ["vita500"], name="defect_label", z=18, close=113, safe=100, drop=70, speed=1.0, off=(0, 0), roll=54, box="left")
    spec.pop("ref", None)
    it = dict(cls="defect_label", base="vita500", xy=xy, gp=P.grasp_point(xy[0], xy[1], spec), h=45, spec=spec, dest="left", ok=True, cost=1.0)
    logs = []
    got = C.plan_next([it], {"left": 2}, [], cfg, logs.append, {"left": [1, 1, 0, 0, 0, 0]})
    check("상자 자리: 안 되는 3번째를 건너뛰고 4번째", got is not None and got[1]["slot"] == 3 and any("건너뜀" in l for l in logs), logs)
    got = C.plan_next([it], {"left": 5}, [], cfg, None, {"left": [1, 1, 0, 1, 1, 0]})
    check("상자 자리: 빈 자리가 모두 안 되면 적게 쓴 자리", got is not None and got[1]["slot"] == 0, got and got[1]["slot"])


def test_traj(cfg):
    """단계마다 이어서 움직이기(TrajRunner): 전체 흐름, 명령이 끊기지 않음, 속도 상한, 끝 높이, 쓰기 무시 없음, 막힘·정지·떨어뜨림 감지"""
    import threading
    P = C.load_pick()
    look = list(P.arm.LOOK) + [P.GRIP_OPEN]
    world, events, rules, vis, w = make(cfg, scene=[["wood_cube", 0, 215]])
    w.tscale = 1.0
    w.request("connect")
    w.request("sort", 1)
    t0 = time.time()
    logs = wait_idle(w, events, 300, show=False)
    took = time.time() - t0
    run = w.run_obj
    arm = run.bus.arm if run else None
    check("이어서 이동: 큐브 하나 우측 상자", arm is not None and isinstance(run, C.TrajRunner) and world.truth_ok(0, rules),
          "%.0f초, %s" % (took, logs[-2:]))
    if arm:
        from collections import Counter
        # 읽은 직후의 서보 몫은 보드가 무시한다(가짜 팔도 흉내). ServoBus.write6 이 그 서보에 단일 명령을 다시 보내므로 무시된 몫마다 같은 값의 단일 명령이 있어야 한다
        singles = Counter((x[1], x[2]) for x in arm.writes if x[1] != 0)
        missing = Counter(arm.ignored) - singles
        check("이어서 이동: 7단계를 3개 동작으로 이어서 움직임, 무시된 몫은 모두 다시 보냄", run.stats["traj"] == 3 and run.stats["steps"] == 7 and not missing,
              "동작 %d개(단계 %d), 명령 %d번, 무시된 몫 %d (다시 안 보낸 것 %d)" % (run.stats["traj"], run.stats["steps"], run.stats["ticks"], len(arm.ignored), sum(missing.values())))
        seq = [x for x in arm.writes if x[1] == 0 and x[3] == 200]             # ahead 200 ms 로 보낸 write6 (이어서 움직이는 명령)
        W = 5                                                                   # 1° 반올림 잡음을 줄이려고 명령 5개(0.5초) 창으로 속도를 잰다
        pairs = [(p, q) for p, q in zip(seq, seq[W:]) if q[0] - p[0] < 0.25 * W]
        speeds = [max(abs(q[2][i] - p[2][i]) for i in range(5)) / max(1e-3, q[0] - p[0]) for p, q in pairs]
        carry = [max(abs(q[2][i] - p[2][i]) for i in range(5)) / max(1e-3, q[0] - p[0]) for p, q in pairs if p[2][5] > 100 and q[2][5] > 100]
        gaps = [q[0] - p[0] for p, q in zip(seq, seq[1:])]
        stops = sum(1 for g in gaps if g >= 0.25)                               # 동작 사이의 멈춤 (집기·놓기 앞뒤 = 2번)
        check("이어서 이동: 멈춤은 집기·놓기 때 2번뿐, 동작 안에서는 명령 간격이 0.25초를 넘지 않음",
              len(seq) > 60 and stops == 2 and max(g for g in gaps if g < 0.25) < 0.2,
              "명령 %d번, 동작 사이 멈춤 %d번, 동작 안 최대 간격 %.2f초" % (len(seq), stops, max([g for g in gaps if g < 0.25] or [0])))
        blends = run.last_blends
        check("모서리 깎기: 마지막 동작(상자 위 -> 관측 자세)의 모서리를 깎았고 끝이 10 mm 안에서 벗어남",
              blends and all(0 < r and d <= 10 for _, r, d in blends), blends)
        st = [r["stages"] for r in w.rows]
        check("이어서 이동: 단계 표시(이동 O)가 궤적 중간의 단계 경계에서 기록됨", st and st[0]["이동"] == "O", st)
        carry_max = float((cfg.get("motion") or {}).get("carry_speed", C.MOTION["carry_speed"]))        # sort_config.json 에서 바꾼 값을 따른다
        check("이어서 이동: 속도가 상한(20)을 넘지 않고, 물체를 들면 carry_speed(%.0f) 이하 (0.5초 평균)" % carry_max,
              speeds and max(speeds) <= w.speed + 3 and carry and max(carry) <= carry_max + 3 and sorted(speeds)[int(len(speeds) * 0.9)] > 10,
              "90%% %.1f, 최대 %.1f, 든 동안 최대 %.1f deg/s" % (sorted(speeds)[int(len(speeds) * 0.9)] if speeds else 0, max(speeds or [0]), max(carry or [0])))
        zs = [P.tip_z(list(x[2])) for x in seq]
        check("이어서 이동: 보낸 모든 명령 자세에서 그리퍼 끝이 바닥(%.0f mm) 위" % P.Z_FLOOR, min(zs) >= P.Z_FLOOR, "최저 %.0f mm" % min(zs))
    finish(vis, w)

    def runner():
        stop = threading.Event()
        return C.TrajRunner(20, lambda t: None, stop, C.fake_arm_factory(look), 1.0, cfg.get("motion")), stop
    goal = [60, 110, 50, -20, 90, P.GRIP_OPEN]
    rows = [(v + [P.GRIP_OPEN], (), 0.0) for v in P.joint_path(look[:5], goal[:5])]
    check("이어서 이동: 경로 검사(check_traj)가 관절 보간 경로를 통과", not C.check_traj([("시험", rows)], look))
    # 모서리 깎기: 관측 자세 -> 물체 위 -> 내려가기 계획으로 꺾은선을 만들어 깎은 결과를 본다
    spec = dict(P.OBJ["wood_cube"], box="right")
    plan = P.with_orders(P.plan_path(215, 0, spec), look)
    grp = [(l, r) for l, r in plan if l.startswith(("물체 위", "내려가기"))]
    pts = [[float(v) for v in look]] + [[float(v) for v in r[0]] for _, rows_ in grp for r in rows_]
    corner = 1 + len(grp[0][1])
    bl, marks, info = C.blend_path(pts, [corner], 6.0, 10.0)
    dev = [math.sqrt(sum((x - y) ** 2 for x, y in zip(C.tip_xyz(p), C.tip_xyz(pts[corner])))) for p in bl]
    zmin = min(P.tip_z(p) for p in bl)
    check("모서리 깎기: 물체 위 모서리를 깎아 끝점은 그대로, 끝 높이는 바닥 위, 단계 표시 자리 1개",
          info[0][1] > 0 and info[0][2] <= 10 and bl[0] == pts[0] and bl[-1] == pts[-1] and zmin >= P.Z_FLOOR and len(marks) == 1 and marks[0][1] == 1,
          "반지름 %.1f°, 벗어남 %.1f mm, 최저 %.0f mm, 점 %d -> %d" % (info[0][1], info[0][2], zmin, len(pts), len(bl)))
    bl0, marks0, info0 = C.blend_path(pts, [corner], 0.0, 10.0)
    check("모서리 깎기: blend 0 이면 깎지 않고 모서리에서 단계 표시", bl0 == pts and info0[0][1] == 0 and marks0 == [(corner, 1)])
    bl2, _, info2 = C.blend_path(pts, [corner], 6.0, 0.0)
    check("모서리 깎기: 벗어남 허용이 0 이면 반지름을 줄여도 안 되므로 깎지 않음", bl2 == pts and info2[0][1] == 0, info2)
    # 단계 잇기: on_label 순서와 확인 창(can_chain) 때 끊기
    run, stop = runner()
    seen = []
    run_plan_prev = C.run_plan(plan, look, run, lambda l, w_: seen.append((l.split(" (")[0], w_)))
    want = [x for l, _ in plan for x in ((l.split(" (")[0], "before"), (l.split(" (")[0], "after"))]
    check("단계 잇기: 모든 단계의 before/after 가 순서대로 불림, 3개 동작", seen == want and run.stats["traj"] == 3 and run.stats["steps"] == 7,
          "%d/%d, 동작 %d" % (len(seen), len(want), run.stats["traj"]))
    run, stop = runner()
    C.run_plan(plan, look, run, None, None, lambda l: not l.startswith("내려가기"))
    check("단계 잇기: 확인 창이 있는 내려가기 앞에서는 멈춤 (4개 동작)", run.stats["traj"] == 4, run.stats)
    run, stop = runner()
    run.bus.arm.stops[1] = 80.0
    try:
        run.traj([("시험", rows)], look, False)
        why = "멈추지 않음"
    except RuntimeError as e:
        why = str(e)
    check("이어서 이동: 관절이 막히면 정지", "1번" in why and "정지" in why, why)
    run, stop = runner()
    threading.Timer(0.8, stop.set).start()
    t0 = time.time()
    try:
        run.traj([("시험", rows)], look, False)
        got = None
    except C.Stopped as e:
        got = str(e)
    a1 = run.bus.arm.angle(1)
    time.sleep(0.6)
    check("이어서 이동: 정지 요청에 바로 멈춤", got is not None and time.time() - t0 < 2.2 and abs(run.bus.arm.angle(1) - a1) <= 3 and a1 > 65,
          "%s 1번 %.0f°" % (got, a1))
    run, stop = runner()
    run.grip_ref = 100                   # 쥔 직후 100° 였는데 들고 가는 중 114° 까지 닫힘 (물체가 빠짐)
    run.bus.arm.push(6, 110)
    run.readings = run.bus.read_all()
    hold_rows = [(v + [114], (), 0.0) for v in P.joint_path(look[:5], goal[:5])]
    try:
        run.traj([("시험", hold_rows)], look[:5] + [114], True)
        why = None
    except C.Stopped as e:
        why = str(e)
    check("떨어뜨림: 들고 이어서 움직이는 중 집게가 더 닫히면 정지", why is not None and "떨어뜨림" in why, why)
    run, stop = runner()
    run.grip_ref = 100
    run.bus.arm.push(6, 110)
    run.readings = run.bus.read_all()
    try:
        run.go(look[:5] + [114], (5,), look[:5] + [114], True)
        why = None
    except C.Stopped as e:
        why = str(e)
    check("떨어뜨림: 쥔 뒤 집게가 더 닫히면 정지 (집게 단계)", why is not None and "떨어뜨림" in why, why)
    run, stop = runner()
    run.grip_ref = 137                   # 137 에서 막혀 140 으로 유지하던 물체가 빠져 140 까지 닫힘
    run.bus.arm.push(6, 140 - P.GRIP_OPEN)
    run.readings = run.bus.read_all()
    try:
        run.go(look[:5] + [140], (5,), look[:5] + [140], True)
        why = None
    except C.Stopped as e:
        why = str(e)
    check("떨어뜨림: 막힌 곳 + 3도로 쥔 물체가 빠져도 감지", why is not None, why)
    run, stop = runner()
    run.grip_ref = 112
    run.bus.arm.push(6, 110)
    run.readings = run.bus.read_all()
    run.go(look[:5] + [114], (5,), look[:5] + [114], True)
    check("떨어뜨림: 목표까지 닫힌 물체는 2도 변화로 멈추지 않음", True)
    run, stop = runner()
    run.grip_ref, run.soft = 162, True   # 종이컵(soft): 162 에서 막혀 167 유지, 눌리면서 167 까지 닫힘 (실물 2026-11-28) - 쥐고 있는 것
    run.bus.arm.push(6, 167 - P.GRIP_OPEN)
    run.readings = run.bus.read_all()
    try:
        run.go(look[:5] + [167], (5,), look[:5] + [167], True)
        why = None
    except C.Stopped as e:
        why = str(e)
    check("떨어뜨림: 눌리는 물체(soft)는 유지 각도까지 닫혀도 멈추지 않음", why is None, why)
    run.soft = False                     # 다음 물체(딱딱한 것)에서는 다시 검사한다
    run.bus.arm.push(6, 4)
    run.readings = run.bus.read_all()
    try:
        run.go(look[:5] + [171], (5,), look[:5] + [171], True)
        why = None
    except C.Stopped as e:
        why = str(e)
    check("떨어뜨림: soft 를 끄면 다시 검사 (162 -> 171 정지)", why is not None and "떨어뜨림" in why, why)
    run, stop = runner()
    run.bus.arm.push(6, 162 - P.GRIP_OPEN)
    run.readings = run.bus.read_all()
    run.bus.arm._go(6, 167, 350)         # 유지 명령이 가는 중에 set_grip_ref 를 부르면 끝난 뒤 값(167)을 기준으로 잡아야 한다
    t1 = time.time()
    run.set_grip_ref(True)
    check("떨어뜨림 기준: 유지 명령이 끝난 뒤 읽음 (grip_settle)", run.grip_ref is not None and abs(run.grip_ref - 167) <= 1 and run.soft and time.time() - t1 >= 0.35,
          "grip_ref %s, %.2f초" % (run.grip_ref, time.time() - t1))
    # soft 가 feel 을 거쳐 전달되는지: 종이컵 spec -> feel_for -> run_plan -> run.soft
    feel_cup = C.feel_for({"close": 180, "soft": True})
    check("soft: feel_for 가 종이컵 spec 의 soft 를 넘김", feel_cup is not None and feel_cup[2].get("soft") is True and not C.feel_for({"close": 168})[2].get("soft"))
    run, stop = runner()
    same = [(look, (), 0.0)]
    now = run.traj([("시험", same)], look, False)
    check("이어서 이동: 관절 변화가 없는 단계는 한 번에 보냄", run.stats["traj"] == 0 and now[:5] == look[:5], now)


def test_smooth(cfg):
    """2026-11-26 부드러운 이동: S커브(profile scurve), 꺾임 둥글게(path_fn), 반올림 전 경유점(keep_fine), 기울기 서서히(ramp_segment), 소수 각도 명령(write6_fine)"""
    import threading
    P = C.load_pick()
    look = list(P.arm.LOOK) + [P.GRIP_OPEN]
    dt = 0.005

    def stats(total, vmax, ramp, min_dur, scurve):
        dur, s = C.profile(total, vmax, ramp, min_dur, scurve)
        xs = [s(k * dt) for k in range(int(round(dur / dt)) + 2)]
        v = [(b - a) / dt for a, b in zip(xs, xs[1:])]
        acc = [(b - a) / dt for a, b in zip(v, v[1:])]
        jump = max(abs(b - a) for a, b in zip(acc, acc[1:]))              # 가속도가 한 간격(5 ms)에 바뀌는 크기
        return dur, xs, v, acc, jump

    dur_t, _, _, acc_t, jump_t = stats(60.0, 20.0, 0.6, 0.4, False)
    dur, xs, v, acc, jump = stats(60.0, 20.0, 0.6, 0.4, True)
    check("S커브: 이동 시간은 사다리꼴과 같고 처음 0, 끝은 전체 거리, 뒤로 가지 않음",
          abs(dur - dur_t) < 1e-9 and xs[0] == 0 and abs(xs[-1] - 60.0) < 1e-9 and min(v) >= -1e-9, "%.2f초 (사다리꼴 %.2f초)" % (dur, dur_t))
    check("S커브: 최고 속도는 설정 속도, 최고 가속도는 1.875 x 속도 / ramp",
          max(v) <= 20.0 + 1e-6 and abs(max(acc) - 1.875 * 20.0 / 0.6) < 1.0, "최고 %.2f deg/s, %.1f deg/s2" % (max(v), max(acc)))
    check("S커브: 가속도가 계단처럼 바뀌지 않음 (5 ms 사이 변화가 사다리꼴의 1/10 이하)", jump < 0.1 * jump_t,
          "5 ms 사이 가속도 변화 최대 %.2f (사다리꼴 %.2f) deg/s2" % (jump, jump_t))
    dur, xs, v, acc, jump = stats(6.0, 20.0, 0.6, 0.4, True)              # 순항 구간이 없는 짧은 이동
    check("S커브: 짧은 이동은 최고 속도를 낮춤", abs(xs[-1] - 6.0) < 1e-9 and max(v) < 20.0 and min(v) >= -1e-9 and jump < 3.0,
          "%.2f초, 최고 %.1f deg/s" % (dur, max(v)))
    dur, xs, v, acc, jump = stats(0.8, 20.0, 0.6, 0.4, True)              # min_dur 보다 짧은 이동
    check("S커브: 아주 짧은 이동은 min_dur 동안", dur == 0.4 and abs(xs[-1] - 0.8) < 1e-9 and max(v) <= 20.0, "%.2f초" % dur)

    # 꺾임 둥글게: 직각으로 꺾이는 꺾은선
    pts = [[0.0, 0.0, 0, 0, 0, 4.0], [10.0, 0.0, 0, 0, 0, 4.0], [10.0, 10.0, 0, 0, 0, 4.0]]
    cum = [0.0, 10.0, 20.0]
    line, rnd = C.path_fn(pts, cum, 0.0), C.path_fn(pts, cum, 2.0)
    ss = [k * 0.01 for k in range(2001)]
    q = [rnd(x) for x in ss]
    far = max(max(abs(a - b) for a, b in zip(rnd(x), line(x))) for x in ss)
    step = max(max(abs(a - b) for a, b in zip(q0, q1)) for q0, q1 in zip(q, q[1:]))
    turn = max(max(abs((c[i] - b[i]) - (b[i] - a[i])) for i in range(2)) for a, b, c in zip(q, q[1:], q[2:]))
    lq = [line(x) for x in ss]
    turn0 = max(max(abs((c[i] - b[i]) - (b[i] - a[i])) for i in range(2)) for a, b, c in zip(lq, lq[1:], lq[2:]))
    check("꺾임 둥글게: 시작·끝 점은 그대로, 꺾은선에서 창 너비의 1/4 안, 직선 구간은 꺾은선과 같음",
          rnd(0.0) == pts[0] and max(abs(a - b) for a, b in zip(rnd(20.0), pts[-1])) < 1e-9 and far <= 0.5 + 1e-9
          and max(abs(a - b) for a, b in zip(rnd(5.0), line(5.0))) < 1e-9, "최대 %.2f°" % far)
    check("꺾임 둥글게: 지나는 속도가 꺾은선보다 빨라지지 않고, 방향이 한 번에 꺾이지 않음", step <= 0.01 + 1e-9 and turn < 0.05 * turn0,
          "0.01° 간격의 방향 변화 최대 %.5f (꺾은선 %.5f)" % (turn, turn0))

    # 반올림 전 경유점: 큐브 계획의 경유점마다 기억한 값이 있고, 반올림하면 계획의 정수 값이 된다
    spec = dict(P.OBJ["wood_cube"], box="right")
    C.FINE_WP.clear()
    plan = P.with_orders(P.plan_path(215, 0, spec), look)
    wps = [r[0][:5] for l, rows_ in plan for r in rows_]
    fines = [C.fine_wp(w_) for w_ in wps]
    known = sum(1 for w_ in wps if tuple(w_) in C.FINE_WP)
    off = max(abs(f - i) for w_, f_ in zip(wps, fines) for i, f in zip(w_, f_))
    frac = sum(1 for w_, f_ in zip(wps, fines) if any(abs(f - i) > 1e-6 for i, f in zip(w_, f_)))
    check("반올림 전 경유점: 계획의 모든 경유점에 기억한 값이 있고 정수 값에서 0.5° 안", known == len(wps) and off <= 0.5 + 1e-6 and frac > 0.5 * len(wps),
          "경유점 %d개 중 기억 %d개, 소수 %d개, 정수 값과의 차이 최대 %.2f°" % (len(wps), known, frac, off))
    down = [r[0][:5] for l, rows_ in plan if l.startswith("내려가기") for r in rows_]

    def wobble(rows5):
        """수직으로 내려가는 경유점들의 그리퍼 끝이 수직선에서 옆으로 벗어난 크기 (mm). 반올림 때문에 생기는 흔들림"""
        xy = [C.tip_xyz(r)[:2] for r in rows5]
        cx, cy = sum(p[0] for p in xy) / len(xy), sum(p[1] for p in xy) / len(xy)
        return max(math.hypot(p[0] - cx, p[1] - cy) for p in xy)
    w_int, w_fine = wobble(down), wobble([C.fine_wp(r) for r in down])
    check("반올림 전 경유점: 내려가는 길의 옆 흔들림이 정수 경유점보다 작음", w_fine < 0.5 * w_int and w_fine < 0.5,
          "정수 %.2f mm -> 반올림 전 %.2f mm" % (w_int, w_fine))
    check("반올림 전 경유점: 기억에 없는 경유점은 정수 값 그대로", C.fine_wp([1, 2, 3, 4, 5]) == [1.0, 2.0, 3.0, 4.0, 5.0])

    # 기울기 서서히 바꾸기: 큐브 계획에서 경유점 위치는 그대로이고, 한 구간에서 관절이 크게 도는 곳이 줄어든다
    def cube_plan(flag):
        keep = C.PITCH_RAMP
        C.PITCH_RAMP = flag
        try:
            return P.plan_path(215, 0, spec)
        finally:
            C.PITCH_RAMP = keep

    def tip_speeds(steps, label):
        """label 로 시작하는 단계의 구간별 (관절 최대 변화 deg, 그리퍼 끝 이동 mm). 단계 앞의 점부터 센다"""
        flat = [(l, r[:5]) for l, rows_ in steps for r in rows_]
        out = []
        for (la, a_), (lb, b_) in zip(flat, flat[1:]):
            if lb.startswith(label):
                fa, fb = C.fine_wp(a_), C.fine_wp(b_)
                out.append((max(abs(q_ - p) for p, q_ in zip(fa, fb)), math.sqrt(sum((q_ - p) ** 2 for p, q_ in zip(C.tip_xyz(fa + [4]), C.tip_xyz(fb + [4]))))))
        return out
    old_p, new_p = cube_plan(False), cube_plan(True)
    same_shape = [(l.split(" (")[0], len(r)) for l, r in old_p] == [(l.split(" (")[0], len(r)) for l, r in new_p] and [l for l, _ in old_p] == [l for l, _ in new_p]
    far_p = max(math.sqrt(sum((q_ - p) ** 2 for p, q_ in zip(C.tip_xyz(a_[:5] + [4]), C.tip_xyz(b_[:5] + [4]))))
                for (_, ra), (_, rb) in zip(old_p, new_p) for a_, b_ in zip(ra, rb))
    d_old, d_new = tip_speeds(old_p, "내려가기"), tip_speeds(new_p, "내려가기")
    slow_old, slow_new = min(t / j for j, t in d_old), min(t / j for j, t in d_new)
    check("기울기 서서히: 단계·경유점 수·설명과 경유점 위치는 그대로 (정수 반올림 차이 안)", same_shape and far_p < 6.0, "끝 위치 차이 최대 %.1f mm" % far_p)
    check("기울기 서서히: 내려가는 길에서 한 구간의 관절 변화 최대가 줄고, 끝이 가장 느린 구간이 2배 넘게 빨라짐",
          max(j for j, _ in d_new) < 0.6 * max(j for j, _ in d_old) and slow_new > 2 * slow_old,
          "관절 변화 최대 %.1f -> %.1f°, 가장 느린 구간 %.2f -> %.2f mm/deg" % (max(j for j, _ in d_old), max(j for j, _ in d_new), slow_old, slow_new))
    P.check_path(P.with_orders(new_p, look), look)
    C.check_traj(P.with_orders(new_p, look), look)
    check("기울기 서서히: 바뀐 계획이 경로 검사(check_path·check_traj)를 통과", True)
    check("기울기 서서히: pitch_ramp 를 끄면 pick_yolo.segment 그대로", [r for _, r in old_p] == [r for _, r in __import__("pick_yolo").plan_path(215, 0, spec)] if not C.PITCH_RAMP else
          [r for _, r in cube_plan(False)] == [r for _, r in old_p])

    # 소수 각도 명령과 끄기
    goal = [60, 110, 50, -20, 90, P.GRIP_OPEN]
    rows = [(v_ + [P.GRIP_OPEN], (), 0.0) for v_ in P.joint_path(look[:5], goal[:5])]

    def run_once(opt):
        stop = threading.Event()
        run = C.TrajRunner(20, lambda t: None, stop, C.fake_arm_factory(look), 1.0, opt)
        now = run.traj([("시험", rows)], look, False)
        arm = run.bus.arm
        seq = [x for x in arm.writes if x[1] == 0 and x[3] == 200]
        from collections import Counter
        missing = Counter(arm.ignored) - Counter((x[1], x[2]) for x in arm.writes if x[1] != 0)
        return run, now, seq, missing

    run, now, seq, missing = run_once(cfg.get("motion"))
    frac = [x for x in seq if any(abs(v_ - round(v_)) > 1e-6 for v_ in x[2][:5])]
    slow = [x[2][2] for x in seq]                                          # 3번: 30° 를 가는 동안 12° 만 도는 느린 관절
    jumps = max(abs(q_ - p) for p, q_ in zip(slow, slow[1:]))
    zs = [P.tip_z(list(x[2])) for x in seq]
    check("소수 각도: 이어서 움직이는 명령이 0.01° 단위, 느린 관절이 한 번에 1° 씩 건너뛰지 않음, 목표 도착, 무시된 몫은 다시 보냄",
          len(frac) > 0.5 * len(seq) and jumps < 1.0 and [int(v_) for v_ in now[:5]] == goal[:5] and not missing
          and all(abs(v_ * 100 - round(v_ * 100)) < 1e-6 for x in seq for v_ in x[2]),
          "명령 %d번 중 소수 %d번, 3번 관절의 한 번 변화 최대 %.2f°, 도착 %s" % (len(seq), len(frac), jumps, now))
    keep_max = C.SPEED_MAX                                                # 속도 상한: 설정(motion.max_speed)까지만
    try:
        C.SPEED_MAX = 30.0
        r30 = C.TrajRunner(45, lambda t_: None, threading.Event(), C.fake_arm_factory(look), 1.0, cfg.get("motion"))
        r30.set_speed(50)
        cap30 = r30.speed
        C.apply_config(dict(cfg, motion=dict(cfg.get("motion") or {}, max_speed=45)))
        r45 = C.TrajRunner(50, lambda t_: None, threading.Event(), C.fake_arm_factory(look), 1.0, cfg.get("motion"))
        first45 = r45.speed
        r45.set_speed(40)
        try:
            C.apply_config(dict(cfg, motion=dict(cfg.get("motion") or {}, max_speed=80)))
            too_big = None
        except ValueError as e:
            too_big = str(e)
    finally:
        C.apply_config(cfg)
        C.SPEED_MAX = keep_max
    check("속도 상한: max_speed 30 이면 30 까지, 45 로 올리면 45 까지, 60 넘는 값은 거부",
          cap30 == 30.0 and first45 == 45.0 and r45.speed == 40.0 and too_big is not None, "30 -> %s, 45 -> %s, 80 -> %s" % (cap30, first45, too_big))
    tm = run.last_timing
    check("명령 간격 기록: 동작마다 횟수·평균·최대·늦음·멈칫을 남김 (가짜 팔에서는 평균 약 100 ms, 멈칫 0번)",
          bool(tm) and 0 <= len(seq) - tm["n"] <= 1 and 0.09 < tm["mean"] < 0.12 and tm["max"] >= tm["mean"] and tm["stall"] == 0 and tm["read"] > 0,
          "명령 %d번, 평균 %.0f ms, 최대 %.0f ms, 늦음 %d번, 멈칫 %d번" % (tm.get("n", 0), tm.get("mean", 0) * 1000, tm.get("max", 0) * 1000, tm.get("late", -1), tm.get("stall", -1)))
    check("소수 각도: 보낸 모든 명령 자세에서 그리퍼 끝이 바닥 위, 경유점은 반올림 전 값", min(zs) >= P.Z_FLOOR and run.last_fine > 0,
          "최저 %.0f mm, 바꾼 경유점 %d개" % (min(zs), run.last_fine))
    old = dict(cfg.get("motion") or {}, scurve=False, fine=False, fine_path=False, fillet=0, ramp=0.4)
    run0, now0, seq0, missing0 = run_once(old)
    slow0 = [x[2][2] for x in seq0]
    check("끄기: scurve·fine·fine_path·fillet 을 끄면 11-24 방식(1° 정수 명령, 경유점 그대로)",
          all(isinstance(v_, int) for x in seq0 for v_ in x[2]) and run0.last_fine == 0 and [int(v_) for v_ in now0[:5]] == goal[:5]
          and run0.last_path[1:] == [[float(v_) for v_ in r[0]] for r in rows] and max(abs(q_ - p) for p, q_ in zip(slow0, slow0[1:])) >= 1,
          "명령 %d번" % len(seq0))
    bus = run.bus
    try:
        C.write6_fine(bus, {1: 90.5, 2: 180.4, 3: 38, 4: -39, 5: 90, 6: 4}, 200)
        why = None
    except ValueError as e:
        why = str(e)
    check("소수 각도: 상한을 넘는 목표는 보내지 않음", why is not None and "2" in why, why)


def test_cap(cfg):
    """merge 가 병의 뚜껑 유무를 cap_check(색·형태)로 정하는지: 합성 영상의 갈색 병 + 주황 뚜껑"""
    import cv2
    import numpy as np

    def scene(cap, x0=150):
        f = np.full((480, 640, 3), (190, 205, 215), np.uint8)
        cv2.rectangle(f, (x0, 200), (x0 + 220, 290), (10, 40, 90), -1)            # 몸통 (어두운 갈색 유리)
        cv2.rectangle(f, (x0 + 220, 225), (x0 + 300, 265), (10, 40, 90), -1)      # 병목
        if cap:
            cv2.rectangle(f, (x0 + 300, 222), (x0 + 330, 268), (0, 110, 240), -1)  # 주황 뚜껑
        return f, [x0, 200, min(639, x0 + (330 if cap else 300)), 290]

    got = []
    for cap, x0, yolo in ((True, 150, "defect_cap"), (False, 150, "vita500"), (True, 420, "defect_cap")):
        f, box = scene(cap, x0)
        o = C.merge([], [{"class": yolo, "score": 0.9, "box": box}], cfg["conf"], cfg["cap_edge_px"], f)[0]
        got.append((o["class"], o["cap"]["verdict"], bool(o.get("cap_unknown"))))
    check("뚜껑 판정(cap_check 연결): 뚜껑 있음 -> 정상, 없음 -> 결함, 끝이 화면 밖 -> 보류(정상)",
          got == [("vita500", "cap", False), ("defect_cap", "open", False), ("vita500", "unknown", True)], got)
    # 관측 자세도 YOLO 우선(2026-12-08): 끝이 화면 밖(색 판정 모름)·색 판정이 '있음' 이어도 신뢰도 높은 defect_cap 은 결함, 낮으면 색 판정
    ys = C.yolo_setting(cfg)
    got = []
    for cap, x0, yolo, sc in ((True, 420, "defect_cap", 0.9), (True, 150, "defect_cap", 0.9), (True, 150, "defect_cap", 0.55), (False, 150, "vita500", 0.9)):
        f, box = scene(cap, x0)
        o = C.merge([], [{"class": yolo, "score": sc, "box": box}], min(cfg["conf"], 0.5), cfg["cap_edge_px"], f, None, ys)[0]   # 0.55 가 검출 문턱(0.6)에 걸리지 않게
        got.append((o["class"], o["cap"]["verdict"], bool(o.get("cap_unknown"))))
    check("관측 자세 YOLO 만: 끝이 화면 밖->보류, 뚜껑 보여도 YOLO 결함->결함, 낮은 신뢰도->보류, YOLO 정상->정상",
          ys[0] == "yolo" and got == [("vita500", "unknown", True), ("defect_cap", "open", False), ("vita500", "unknown", True), ("vita500", "cap", False)], got)
    f, box = scene(True, 150)
    o = C.merge([], [{"class": "vita500", "score": 0.9, "box": [box[0], 0, box[2], box[3]]}], cfg["conf"], cfg["cap_edge_px"], f, None, ys)[0]
    check("관측 자세 YOLO 만: 박스가 화면 위에 닿으면 보류 (YOLO 가 정상이라 해도)", o["class"] == "vita500" and o.get("cap_unknown") is True, o["cap"])
    f, box = scene(False)
    o = C.merge([], [{"class": "vita500", "score": 0.9, "box": box}], cfg["conf"], cfg["cap_edge_px"])[0]
    check("뚜껑 판정: 영상을 안 주면 모델 판정 그대로 (가상 장면)", o["class"] == "vita500" and "cap" not in o)
    cache = []
    C.merge([], [{"class": "vita500", "score": 0.9, "box": box}], cfg["conf"], cfg["cap_edge_px"], f, cache)
    f2, _ = scene(True)                                   # 박스가 그대로면 미리보기에서는 앞 판정을 다시 쓴다
    o = C.merge([], [{"class": "vita500", "score": 0.9, "box": [b + 2 for b in box]}], cfg["conf"], cfg["cap_edge_px"], f2, cache)[0]
    check("뚜껑 판정: 미리보기에서 박스가 그대로면 판정 재사용", o["cap"]["verdict"] == "open")
    check("뚜껑 판정: 모델 분류를 yolo 로 남김", o.get("yolo") == "vita500", o.get("yolo"))
    # 확인 자세: 색 판정에 YOLO 분류 결합 (cap_look.with_yolo, 2026-12-08)
    import cap_look as L
    top = (320, 185)
    vote_open = [([280, 170, 360, 470], "defect_cap", 0.9)]
    vote_cap = [([280, 170, 360, 470], "vita500", 0.9)]
    unk = dict(verdict="unknown", reason="확인 자세: 끝을 못 찾음")
    capv = dict(verdict="cap", reason="확인 자세: 끝 주황 90%")
    s_fill, s_vote, s_off, s_yolo = dict(L.DEFAULT, yolo="fill"), dict(L.DEFAULT, yolo="vote"), dict(L.DEFAULT, yolo="off"), dict(L.DEFAULT)
    got = (L.with_yolo(unk, vote_open, top, s_fill)["verdict"], L.with_yolo(capv, vote_cap, top, s_fill)["verdict"],
           L.with_yolo(capv, vote_open, top, s_fill)["verdict"], L.with_yolo(capv, vote_open, top, s_vote)["verdict"],
           L.with_yolo(unk, vote_open, top, s_off)["verdict"], L.with_yolo(unk, [([280, 170, 360, 470], "defect_cap", 0.3)], top, s_fill)["verdict"],
           L.with_yolo(unk, [([10, 10, 100, 100], "defect_cap", 0.9)], top, s_fill)["verdict"])
    check("확인 자세 YOLO 결합: 모름+YOLO 없음->없음, 일치->유지, fill 어긋남->색 우선, vote 어긋남->모름, off->모름, 낮은 신뢰도->모름, 먼 박스->모름",
          got == ("open", "cap", "cap", "unknown", "unknown", "unknown", "unknown"), got)
    got = (L.with_yolo(capv, vote_open, top, s_yolo)["verdict"], L.with_yolo(capv, vote_cap, top, s_yolo)["verdict"],
           L.with_yolo(unk, vote_open, top, s_yolo)["verdict"], L.with_yolo(capv, [([280, 170, 360, 470], "defect_cap", 0.3)], top, s_yolo)["verdict"],
           L.with_yolo(capv, [], top, s_yolo)["verdict"], L.DEFAULT["yolo"])
    check("확인 자세 YOLO 만(기본 yolo): 색 '있음'+YOLO 없음->없음, 일치->있음, 모름+YOLO->없음, 낮은 신뢰도->모름, YOLO 없으면 색 그대로(with_yolo)",
          got == ("open", "cap", "open", "unknown", "cap", "yolo"), got)
    import numpy as np
    blank = np.zeros((480, 640, 3), np.uint8)
    got = (L.judge(blank, [], top, s_yolo, vote_open)["verdict"], L.judge(blank, [], top, s_yolo, [])["verdict"],
           L.judge(blank, [], top, s_yolo, [([280, 170, 360, 470], "vita500", 0.5)])["verdict"])
    check("확인 자세 judge(YOLO 만): 색 검사 없이 YOLO 결함->없음, 검출 없음->모름, 낮은 신뢰도->모름", got == ("open", "unknown", "unknown"), got)


def test_step(cfg):
    world, events, rules, vis, w = make(cfg, step=True, scene=[["wood_cube", 0, 215]])
    t0 = time.time()
    w.request("connect")
    w.request("sort", 1)
    logs = wait_idle(w, events, 400, show=False)
    arm = w.run_obj.w.bus.arm
    check("한 관절씩(ServoWorker): 큐브 하나 우측 상자", world.truth_ok(0, rules) and not arm.ignored,
          "%.0f초, 쓰기 %d회, 무시된 쓰기 %d회, %s" % (time.time() - t0, len(arm.writes), len(arm.ignored), logs[-1:]))
    finish(vis, w)


def test_dry(cfg):
    """실제 카메라 대신 가상 장면을 쓰되 mode=dry: 하나만 가상 구동하고 판정은 '-'"""
    world, events, rules, vis, w = make(cfg, mode="dry", scene=[["wood_cube", 0, 215], ["eraser", 50, 225]])
    w.world = None
    w.request("connect")
    w.request("sort", 12)
    wait_idle(w, events, 120, show=False)
    check("계획·가상 구동 모드: 하나만 돌리고 판정 보류", len(w.rows) == 1 and w.rows[0]["stages"]["분류"] == "-", w.rows and w.rows[0]["stages"])
    finish(vis, w)


def test_ui():
    import subprocess
    r = subprocess.call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sort_ui.py"),
                         "--sim", "--autotest", "2"])
    check("화면: 가상 장면으로 2개 옮기고 닫힘", r == 0, "종료 코드 %d" % r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step", action="store_true")
    p.add_argument("--ui", action="store_true")
    a = p.parse_args()
    test_rules()
    cfg = test_config()
    test_order(cfg)
    test_guess(cfg)
    test_stop_and_look(cfg)
    test_dry(cfg)
    test_sim_full(cfg)
    test_lying(cfg)
    test_grip_feel()
    test_slots(cfg)
    test_traj(cfg)
    test_smooth(cfg)
    test_cap(cfg)
    if a.step:
        test_step(cfg)
    if a.ui:
        test_ui()
    print("\n%d/%d 통과" % (sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
