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


def make(cfg, mode="sim", smooth=True, tscale=8.0, rules_text=None, scene=None, start_pose=None):
    import sim_world
    if scene is not None:
        cfg = dict(cfg, sim=dict(cfg["sim"], scene=scene))
    world = sim_world.SimWorld(cfg)
    events = queue.Queue()
    rules = C.Rules(rules_text or cfg["rule_text"])
    vis = C.VisionThread(world, lambda: sim_world.SimDetector(world), lambda: rules, cfg, events)
    vis.start()
    w = C.SortWorker(events, vis, cfg, mode=mode, world=world, smooth=smooth, tscale=tscale, start_pose=start_pose)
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
    # 세워 둔 뚜껑 없는 병은 윗부분이 화면 밖이라 뚜껑 판정을 보류하고 정상 병으로 처리한다 (cap_edge_px, 알려진 제한)
    check("가상 장면: 12개 중 11개 규칙대로, 세운 뚜껑 없는 병만 판정 보류로 우측", wrong == ["defect_cap"],
          "틀린 것 %s, %.0f초, %s" % (wrong, time.time() - t0, C.score_text(w.rows)))
    check("가상 장면: 판정 보류가 비고에 표시됨", sum(1 for r in w.rows if "뚜껑 판정 보류" in r["note"]) == 2)
    check("가상 장면: 결과 표 4단계 모두 O", len(w.rows) == 12 and all(r["stages"][s] == "O" for r in w.rows for s in C.STAGES))
    check("가상 장면: 상자 개수", w.counts["right"] == 8 and w.counts["left"] == 4, w.counts)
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
    # 라벨 경계 굴곡: 선 병은 카메라 쪽으로 불룩(음수), 카메라를 향해 누운 병은 반대쪽(양수), 옆으로 누운 병은 직선에 가깝다
    rho = {}
    for name, scene in (("stand", ["vita500", -30, 230]), ("stand_edge", ["vita500", -110, 330]), ("lie90", ["vita500", 0, 250, 90]),
                        ("lie0", ["vita500", 60, 200, 0])):
        world = sim_world.SimWorld(dict(cfg, sim=dict(cfg["sim"], scene=[scene])))
        dets, dbg = world.detect(), {}
        lying.find(world.render(), dets[0]["box"], C.load_pick()._mapper(), None, dbg)
        rho[name] = dbg.get("rho")
    check("누운 병: 라벨 경계 굴곡 (선 병 < -0.08 < 누운 병)", all(v is not None for v in rho.values()) and rho["stand"] < -0.08 and
          rho["stand_edge"] < -0.08 and rho["lie90"] > 0.08 and abs(rho["lie0"]) < 0.08, rho)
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


def test_reach():
    """reach: 1번 서보 방향은 그대로 두고 거리만 는다"""
    P = C.load_pick()
    ok, got = True, []
    for xy in ((215.0, 85.0), (215.0, -59.0), (210.0, 0.0), (150.0, 190.0)):
        s = dict(P.OBJ["pingpong_ball"], off=(0, 0), reach=8)
        s["off"] = C.reach_off(xy, s)
        g = P.grasp_point(xy[0], xy[1], s)
        d = math.hypot(g[0], g[1]) - math.hypot(*xy)
        da = math.degrees(math.atan2(g[1], g[0]) - math.atan2(xy[1], xy[0]))
        got.append((round(d, 2), round(da, 2)))
        ok = ok and abs(d - 8) < 0.01 and abs(da) < 0.01
    check("reach: 1번 서보 방향으로 8 mm 만 멀어짐", ok, got)
    check("reach: 설정 값 (탁구공 8, 찌그러진 공은 off 만)", (P.OBJ["pingpong_ball"].get("reach"), P.OBJ["defect_dent"].get("reach"),
          P.OBJ["defect_dent"].get("off")) == (8, 0, (0, 10)))


def test_stream(cfg):
    """빈 손 연속 이동: 전체 흐름, 쓰기 무시 없음, 막힘·정지·떨어뜨림 감지"""
    P = C.load_pick()
    look = list(P.arm.LOOK) + [P.GRIP_OPEN]
    world, events, rules, vis, w = make(cfg, scene=[["wood_cube", 0, 215]])
    w.streaming, w.tscale = True, 1.0
    w.request("connect")
    w.request("sort", 1)
    logs = wait_idle(w, events, 300, show=False)
    arm = w.run_obj.bus.arm if w.run_obj else None
    check("연속 이동: 큐브 하나 우측 상자", arm is not None and isinstance(w.run_obj, C.StreamRunner) and world.truth_ok(0, rules), logs[-2:])
    if arm:
        seq = [x for x in arm.writes if x[1] == 0]
        # 가속·감속을 포함해 연속 구간에서 명령이 초당 약 10번 나가고, 속도가 상한을 넘지 않는다
        speeds = [max(abs(q[2][i] - p[2][i]) for i in range(5)) / max(1e-3, q[0] - p[0]) for p, q in zip(seq, seq[1:]) if q[3] == 200 and p[3] == 200]
        check("연속 이동: 명령이 이어지고 속도 상한 근처를 넘지 않음", len(speeds) > 15 and sorted(speeds)[int(len(speeds) * 0.9)] <= w.speed + 6,
              "%d번, 90%% %.0f, 최대 %.0f deg/s" % (len(speeds), sorted(speeds)[int(len(speeds) * 0.9)] if speeds else 0, max(speeds or [0])))
    finish(vis, w)
    import threading

    def runner():
        stop = threading.Event()
        return C.StreamRunner(20, lambda t: None, stop, C.fake_arm_factory(look), 1.0, cfg.get("stream")), stop
    goal = [60, 110, 50, -20, 90, P.GRIP_OPEN]
    run, stop = runner()
    run.bus.arm.stops[1] = 80.0
    try:
        run.stream(goal)
        why = "멈추지 않음"
    except RuntimeError as e:
        why = str(e)
    check("연속 이동: 관절이 막히면 정지", "1번" in why and "정지" in why, why)
    run, stop = runner()
    threading.Timer(0.8, stop.set).start()
    t0 = time.time()
    try:
        run.stream(goal)
        got = None
    except C.Stopped as e:
        got = str(e)
    a1 = run.bus.arm.angle(1)
    time.sleep(0.6)
    check("연속 이동: 정지 요청에 바로 멈춤", got is not None and time.time() - t0 < 2.2 and abs(run.bus.arm.angle(1) - a1) <= 3 and a1 > 65,
          "%s 1번 %.0f°" % (got, a1))
    run, stop = runner()
    run.grip_ref = 100
    run.bus.arm.push(6, 110)
    run.readings = run.bus.read_all()
    try:
        run.go(look[:5] + [114], (5,), look[:5] + [114], True)
        why = None
    except C.Stopped as e:
        why = str(e)
    check("떨어뜨림: 쥔 뒤 집게가 더 닫히면 정지", why is not None and "떨어뜨림" in why, why)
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
    f, box = scene(False)
    o = C.merge([], [{"class": "vita500", "score": 0.9, "box": box}], cfg["conf"], cfg["cap_edge_px"])[0]
    check("뚜껑 판정: 영상을 안 주면 모델 판정 그대로 (가상 장면)", o["class"] == "vita500" and "cap" not in o)
    cache = []
    C.merge([], [{"class": "vita500", "score": 0.9, "box": box}], cfg["conf"], cfg["cap_edge_px"], f, cache)
    f2, _ = scene(True)                                   # 박스가 그대로면 미리보기에서는 앞 판정을 다시 쓴다
    o = C.merge([], [{"class": "vita500", "score": 0.9, "box": [b + 2 for b in box]}], cfg["conf"], cfg["cap_edge_px"], f2, cache)[0]
    check("뚜껑 판정: 미리보기에서 박스가 그대로면 판정 재사용", o["cap"]["verdict"] == "open")


def test_step(cfg):
    world, events, rules, vis, w = make(cfg, smooth=False, scene=[["wood_cube", 0, 215]])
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
                         "--sim", "--smooth", "--autotest", "2"])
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
    test_reach()
    test_stream(cfg)
    test_cap(cfg)
    if a.step:
        test_step(cfg)
    if a.ui:
        test_ui()
    print("\n%d/%d 통과" % (sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
