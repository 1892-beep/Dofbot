# -*- coding: utf-8 -*-
"""vla_agent 자체 시험 (팔·카메라 없이). python3 selftest_agent.py [--quick]
가짜 팔·가상 장면(l2_sort_v2/sim_world)과 가짜 LLM 서버(로컬 HTTP)로 6단계를 돈다."""
from __future__ import print_function
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "l2_sort_v2"))

import agent as A        # noqa: E402
import planner as PL     # noqa: E402
import validator as VL   # noqa: E402
import stereo_bridge as SB  # noqa: E402
import sort_core as C    # noqa: E402

N_OK, N_ALL = 0, 0


def check(name, ok, detail=""):
    global N_OK, N_ALL
    N_ALL += 1
    N_OK += bool(ok)
    print("%s  %s%s" % ("통과" if ok else "실패", name, ("  - %s" % (detail,)) if detail else ""), flush=True)


SCENE = {"boxes": ["left", "right"], "robot": {"gripper": "open", "holding": None}, "objects": [
    {"id": "battery_1", "class": "battery", "status": "normal", "reachable": True},
    {"id": "battery_2", "class": "battery", "status": "normal", "reachable": True},
    {"id": "vita500_1", "class": "vita500", "status": "defect", "defect": "defect_cap", "reachable": True},
    {"id": "vita500_2", "class": "vita500", "status": "normal", "reachable": True},
    {"id": "paper_cup_1", "class": "paper_cup", "status": "normal", "reachable": True},
    {"id": "pingpong_ball_1", "class": "pingpong_ball", "status": "defect", "defect": "defect_dent", "reachable": True},
    {"id": "wood_cube_1", "class": "wood_cube", "status": "normal", "reachable": True},
]}


def pairs(out):
    return VL.pairs(out) if out["status"] == "ok" else out["status"]


def test_rules():
    rp = PL.RulePlanner()
    cases = [
        ("건전지 2개를 왼쪽 상자에 넣어", [("battery_1", "left"), ("battery_2", "left")]),
        ("건전지를 왼쪽에", [("battery_1", "left"), ("battery_2", "left")]),
        ("배터리 하나만 오른쪽에 넣어", [("battery_1", "right")]),
        ("AA 건전지 1개 우측으로", [("battery_1", "right")]),
        ("종이컵을 오른쪽 상자에 옮겨", [("paper_cup_1", "right")]),
        ("컵은 오른쪽, 큐브는 왼쪽", [("paper_cup_1", "right"), ("wood_cube_1", "left")]),
        ("불량품은 전부 왼쪽에 넣어", [("vita500_1", "left"), ("pingpong_ball_1", "left")]),
        ("정상 제품은 오른쪽에 넣고 불량은 왼쪽에", "refuse"),          # 7개 = 14단계 > 상한 12 (물체 6개)
        ("정상 병은 오른쪽에 넣고 불량은 왼쪽에", [("vita500_2", "right"), ("vita500_1", "left"), ("pingpong_ball_1", "left")]),
        ("뚜껑 없는 병을 왼쪽에 버려", [("vita500_1", "left")]),
        ("찌그러진 공을 왼쪽에 치워", [("pingpong_ball_1", "left")]),
        ("병을 전부 오른쪽에", [("vita500_1", "right"), ("vita500_2", "right")]),
        ("비타500을 왼쪽으로 옮겨줘", [("vita500_1", "left"), ("vita500_2", "left")]),      # 이름 속 500 을 개수로 읽던 오류
        ("비타500 1개를 왼쪽에", [("vita500_1", "left")]),
        ("정상 병만 오른쪽에", [("vita500_2", "right")]),
        ("큐브 먼저 왼쪽에 넣고 그다음 컵을 오른쪽에", [("wood_cube_1", "left"), ("paper_cup_1", "right")]),
        ("공을 오른쪽에 넣고, 나머지 불량은 왼쪽에", [("pingpong_ball_1", "right"), ("vita500_1", "left")]),
        ("건전지 하나는 오른쪽에, 나머지 건전지는 왼쪽에", [("battery_1", "right"), ("battery_2", "left")]),
        ("지우개를 왼쪽에 넣어", "refuse"),
        ("건전지 3개를 왼쪽에", "refuse"),
        ("건전지를 치워", "clarify"),
        ("왼쪽에 넣어", "clarify"),
        ("큐브를 병 위에 쌓아", "refuse"),
        ("탁구공이 있으면 왼쪽에 넣고 지우개가 있으면 오른쪽에 넣어", [("pingpong_ball_1", "left")]),
        ("병 말고 나머지 정상품을 오른쪽에", [("battery_1", "right"), ("battery_2", "right"), ("paper_cup_1", "right"), ("wood_cube_1", "right")]),
        ("기본 자세로 돌아가", [(None, None)]),
        ("원목큐브와 종이컵을 왼쪽에 넣어", [("wood_cube_1", "left"), ("paper_cup_1", "left")]),
        # 2026-12-07 정교화: 상자 먼저, 품목별 개수, 상자 부정, 채움말, 개수만 있는 절의 대상 물려받기, 동의어
        ("왼쪽에 건전지 넣어", [("battery_1", "left"), ("battery_2", "left")]),
        ("왼쪽 상자에 건전지 하나만 넣어 줘", [("battery_1", "left")]),
        ("건전지 하나랑 큐브 하나를 왼쪽에", [("battery_1", "left"), ("wood_cube_1", "left")]),
        ("건전지 2개와 컵 1개 오른쪽에", [("battery_1", "right"), ("battery_2", "right"), ("paper_cup_1", "right")]),
        ("오른쪽 말고 왼쪽에 공 넣어", [("pingpong_ball_1", "left")]),
        ("공은 오른쪽이 아니라 왼쪽에", [("pingpong_ball_1", "left")]),
        ("건전지 하나 왼쪽에 넣고 하나는 오른쪽에", [("battery_1", "left"), ("battery_2", "right")]),
        ("지금 건전지 빨리 오른쪽에 넣어 주세요", [("battery_1", "right"), ("battery_2", "right")]),
        ("건전지 집어서 왼편 바구니에 둬", [("battery_1", "left"), ("battery_2", "left")]),
        ("컵이랑 큐브 몽땅 오른쪽 통에", [("paper_cup_1", "right"), ("wood_cube_1", "right")]),
        ("그거 왼쪽에 둬", "clarify"),
        ("지우개를 치워", "refuse"),                                   # 상자를 묻기 전에 없는 물체는 거부
        ("왼쪽에", "clarify"),
    ]
    bad = []
    for text, want in cases:
        out = rp.plan(text, SCENE)
        got = pairs(out)
        if want == "refuse" and out["status"] == "refuse":
            continue
        if want == "clarify" and out["status"] == "clarify":
            continue
        if got != want:
            bad.append((text, got, out.get("question") or out.get("reason")))
    check("규칙 파서: L3 문형 %d개" % len(cases), not bad, "; ".join("%s -> %s %s" % b for b in bad) if bad else "")
    # 명령 지목 집합
    m = PL.mentioned_ids("건전지 2개를 왼쪽에", SCENE)
    check("지목 집합: 건전지 → battery_1,2", m == {"battery_1", "battery_2"}, m)
    check("지목 집합: 전부 → 제한 없음", PL.mentioned_ids("전부 왼쪽에", SCENE) is None)
    m = PL.mentioned_ids("불량품은 왼쪽에", SCENE)
    check("지목 집합: 불량 → 뚜껑 없는 병, 찌그러진 공", m == {"vita500_1", "pingpong_ball_1"}, m)
    # 칸 이름(P1~P6)으로 지목
    cs = dict(SCENE, objects=[dict(o, cell=c) for o, c in zip(SCENE["objects"], ["P1", "P2", "P3", "P3", "P4", "P5", "P6"])])
    cases = [("P3 에 있는 거 전부 오른쪽에", [("vita500_1", "right"), ("vita500_2", "right")]),
             ("p1 건전지를 왼쪽에", [("battery_1", "left")]),
             ("3번 칸의 정상 병을 왼쪽에", [("vita500_2", "left")]),
             ("P6 왼쪽에 넣어", [("wood_cube_1", "left")]),
             ("P3 물체를 오른쪽에", "clarify"),                 # 2개라 되묻기
             ("P2 큐브를 왼쪽에", "refuse")]
    bad = [(c, pairs(rp.plan(c, cs)), want) for c, want in cases if pairs(rp.plan(c, cs)) != want]
    check("규칙 파서: 칸 이름 P1~P6 %d개" % len(cases), not bad, bad)
    out = rp.plan("건전지 2개를 왼쪽 상자에 넣어", SCENE)
    check("규칙 파서: understanding 문장", "건전지" in out.get("understanding", "") and "왼쪽" in out["understanding"], out.get("understanding"))
    check("지목 집합: 칸 → 그 칸의 물체", PL.mentioned_ids("P3 전부 오른쪽에", cs) == {"vita500_1", "vita500_2"})
    # 칸으로 옮기기 (2026-12-07): 목적지 칸, 빈 칸에만, 칸 하나에 하나, 이미 그 칸이면 거부, 절 나누기
    c2 = dict(SCENE, objects=[dict(SCENE["objects"][0], cell="P1", mat=[-66, 190]), dict(SCENE["objects"][1], cell="P2", mat=[0, 190]),
                              dict(SCENE["objects"][4], cell="P4", mat=[-66, 250])])
    cases = [("P1 건전지를 P5 로 옮겨", [("battery_1", "P5")]),
             ("건전지 하나를 3번 칸에 놓아", [("battery_1", "P3")]),
             ("P2 에 있는 거 P6 에 넣어", [("battery_2", "P6")]),
             ("P1 건전지를 P4 로", "refuse"),                                   # 종이컵이 있는 칸
             ("P1 건전지를 P1 에 놓아", "refuse"),                               # 이미 그 칸
             ("건전지를 P5 에 놓아", "clarify"),                                  # 둘 중 어느 것인지
             ("건전지 전부 P5 로", "refuse"),                                    # 칸 하나에 하나
             ("P1 에 있는 거 왼쪽에", [("battery_1", "left")]),                  # 칸이 대상일 때는 전과 같음
             ("P1 건전지는 P5 로, P2 건전지는 P6 로", [("battery_1", "P5"), ("battery_2", "P6")]),
             ("P2 건전지 P5 로 옮기고 P1 건전지는 P2 로", [("battery_2", "P5"), ("battery_1", "P2")]),   # 비워진 칸에 넣기
             ("P1 건전지 P5 에 두고 종이컵은 오른쪽에", [("battery_1", "P5"), ("paper_cup_1", "right")]),
             ("P5 로 옮겨", "clarify")]
    bad = [(c, pairs(rp.plan(c, c2)), want) for c, want in cases if pairs(rp.plan(c, c2)) != want]
    check("규칙 파서: 칸으로 옮기기 %d개" % len(cases), not bad, bad)
    check("지목 집합: 목적지 칸은 대상이 아님", PL.mentioned_ids("P1 건전지를 P5 로 옮겨", c2) == {"battery_1"})
    check("대화 합치기: 칸 답", pairs(rp.plan(PL.combine_answer("건전지를 P5 에 놓아", "P2"), c2)) == [("battery_2", "P5")],
          PL.combine_answer("건전지를 P5 에 놓아", "P2"))
    v, err = VL.validate({"status": "ok", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "cell": "P4"}]}, c2)
    check("검증기: 물체가 있는 칸에 놓기 거부", err and "P4" in err, err)
    v, err = VL.validate({"status": "ok", "steps": [{"skill": "pick", "object_id": "paper_cup_1"}, {"skill": "place", "box": "left"},
                                                    {"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "cell": "P4"}]}, c2)
    check("검증기: 비워진 칸에 놓기 통과, pairs 에 칸", err is None and VL.pairs(v) == [("paper_cup_1", "left"), ("battery_1", "P4")], err)
    v, err = VL.validate({"status": "ok", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "cell": "P9"}]}, c2)
    check("검증기: P1~P6 밖 칸 거부", err and "P1~P6" in err, err)
    # 조건 (안내문 '조건': ~가 있으면 / 없으면): 조건이 안 맞으면 info 로 아무것도 하지 않는다 (2026-12-08)
    out = rp.plan("지우개가 있으면 왼쪽에 넣어", SCENE)
    check("규칙 파서: '있으면' 대상이 없음 → info (되묻지 않음)", out["status"] == "info" and "지우개" in out["report"], out)
    out = rp.plan("큐브가 없으면 공을 오른쪽에", SCENE)
    check("규칙 파서: '없으면' 인데 있음 → info, 아무것도 안 옮김", out["status"] == "info" and "원목큐브" in out["report"], out)
    out = rp.plan("지우개가 없으면 공을 오른쪽에", SCENE)
    check("규칙 파서: '없으면' 이고 없음 → 나머지 수행", pairs(out) == [("pingpong_ball_1", "right")], out)
    out = rp.plan("건전지 왼쪽에 넣고 지우개가 있으면 오른쪽에", SCENE)
    check("규칙 파서: 안 맞은 '있으면' 절은 보고 문장에서 뺌", pairs(out) == [("battery_1", "left"), ("battery_2", "left")] and "지우개" not in out["report"], out)
    check("규칙 파서: '없으면' 을 아는 낱말로 봄 (LLM 에 안 넘김)", PL.sure("큐브가 없으면 공을 오른쪽에")[0])
    # 되묻기 답 후보 (2026-12-08): 질문 종류에 맞는 짧은 답. 답을 앞 명령과 합치면 계획이 나와야 한다
    out, _ = PL.plan("건전지를 박스에 넣어", SCENE, {"llm": {"backend": "rules"}})
    v, err = VL.validate(out, SCENE)
    check("되묻기 답 후보: 상자 질문 → 왼쪽/오른쪽 상자", v["status"] == "clarify" and v.get("options", [])[:2] == ["왼쪽 상자에", "오른쪽 상자에"], v.get("options"))
    out2 = rp.plan(PL.combine_answer("건전지를 박스에 넣어", v["options"][0]), SCENE)
    check("되묻기 답 후보: 후보로 답하면 계획이 나옴", pairs(out2) == [("battery_1", "left"), ("battery_2", "left")], pairs(out2))
    out, _ = PL.plan("왼쪽에", SCENE, {"llm": {"backend": "rules"}})
    check("되묻기 답 후보: 물체 질문 → 장면 물체 이름(같은 종류는 칸 이름 붙임)·전부", out["status"] == "clarify" and "P1 칸의 건전지" not in out["options"]
          and any("건전지" in o for o in out["options"]) and "전부" in out["options"], out.get("options"))
    out = rp.plan("작업대에 뭐가 있어?", cs)
    check("규칙 파서: 장면 질문 → info 요약", out["status"] == "info" and "건전지 2개" in out["report"] and "P1" in out["report"], out)
    v, err = VL.validate(out, cs)
    check("검증기: info 통과", err is None and v["status"] == "info")
    comb = [PL.combine_answer(*pa) for pa in (("지우개를 치워", "왼쪽"), ("P3 거 오른쪽에", "정상 병"), ("P3 물체를 오른쪽에", "전부"), ("건전지 치워", "두 개 왼쪽"))]
    got = [pairs(rp.plan(c, cs)) for c in comb]
    check("대화 합치기: 상자만·대상만·전부·개수만 답", got == ["refuse", [("vita500_2", "right")], [("vita500_1", "right"), ("vita500_2", "right")], [("battery_1", "left"), ("battery_2", "left")]], list(zip(comb, got)))


def test_validator():
    ok, err = VL.validate({"status": "ok", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "box": "left"}], "report": "r"},
                          SCENE, "건전지를 왼쪽에")
    check("검증: 정상 계획 통과", err is None and VL.pairs(ok) == [("battery_1", "left")], err)
    cases = [
        ({"status": "ok", "steps": [{"skill": "pick", "object_id": "eraser_9"}, {"skill": "place", "box": "left"}]}, "없는 물체"),
        ({"status": "ok", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "box": "center"}]}, "left/right"),
        ({"status": "ok", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "pick", "object_id": "battery_2"}, {"skill": "place", "box": "left"}]}, "place 가 없음"),
        ({"status": "ok", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "box": "left"}] * 2}, "두 번"),
        ({"status": "ok", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "box": "left"}] * 7}, "상한"),
        ({"status": "ok", "steps": [{"skill": "push", "object_id": "battery_1"}]}, "skill"),
        ({"status": "clarify", "steps": []}, "question"),
        ({"status": "maybe"}, "status"),
        ("not a dict", "JSON"),
    ]
    bad = []
    for plan, word in cases:
        _, err = VL.validate(plan, SCENE)
        if not err or word not in err:
            bad.append((word, err))
    check("검증: 형식·의미 오류 %d종" % len(cases), not bad, bad)
    _, err = VL.validate({"status": "ok", "steps": [{"skill": "pick", "object_id": "paper_cup_1"}, {"skill": "place", "box": "left"}]}, SCENE, "건전지를 왼쪽에")
    check("검증: 명령이 지목하지 않은 물체 거부", err is not None and "지목" in err, err)
    out, err = VL.validate({"status": "clarify", "question": "어디에?"}, SCENE)
    check("검증: clarify 통과", err is None and out["status"] == "clarify")
    out, err = VL.validate({"status": "ok", "understanding": " 건전지 하나 ", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "box": "left"}]}, SCENE)
    check("검증: understanding 유지", err is None and out["understanding"] == "건전지 하나")


def test_scene(cfg):
    P = C.load_pick()
    import sim_world
    world = sim_world.SimWorld(dict(cfg, sim=dict(cfg["sim"], jitter_px=0.0, scene=[["battery", -40, 200], ["battery", 60, 220], ["paper_cup", 0, 260]])))
    items = C.analyse(world.detect(), C.Rules(A.ALL_RULE), cfg, world.render())
    scene = PL.scene_from_items(items, dict(cfg, cells={"P1": [-150, 150, -50, 300], "P2": [-50, 150, 50, 300], "P3": [50, 150, 150, 300]}))
    ids = [o["id"] for o in scene["objects"]]
    check("장면 JSON: 같은 클래스 _1,_2 와 칸", ids == ["battery_1", "battery_2", "paper_cup_1"] and scene["objects"][0]["cell"] in ("P2", "P1", "P3"),
          "%s %s" % (ids, [o.get("cell") for o in scene["objects"]]))
    check("장면 JSON: 요약 문장", "건전지 2개" in scene["summary"] and "종이컵 1개" in scene["summary"], scene["summary"])
    check("장면 JSON: items 에 id 가 붙음", all(it.get("id") for it in items))


def test_walls(cfg):
    P = C.load_pick()
    import sim_world
    world = sim_world.SimWorld(dict(cfg, sim=dict(cfg["sim"], jitter_px=0.0, scene=[["battery", 0, 220]])))
    items = C.analyse(world.detect(), C.Rules(A.ALL_RULE), cfg, world.render())
    it = items[0]
    spec = dict(it["spec"], box="left")
    me = dict(it, spec=spec)
    _, safe0 = C.clearance(me, [me], cfg)
    walls = SB.wall_items(cfg, it["gp"], cfg["clearance"]["neighbor_mm"])
    why, safe1 = C.clearance(me, [me] + walls, cfg)
    g = SB.box_geom(cfg)
    check("상자 벽: clearance 가 벽을 넘는 높이로 올림", why is None and safe1 >= spec["z"] + g["wall_h"] + cfg["clearance"]["margin_mm"] and safe1 > safe0,
          "safe %.0f -> %.0f (z %.0f + 벽 %d + 여유 %d)" % (safe0, safe1, spec["z"], g["wall_h"], cfg["clearance"]["margin_mm"]))
    n = len(P.BOX_SLOTS)
    cl = [SB.slot_clearance(cfg, "left", k, 20.0) for k in range(n)]
    check("상자 자리 여유: 가운데 자리가 가장 넉넉 (안쪽 140×120, 12-08 실측)", cl[0] == max(cl) and cl[0] == 40.0, cl)
    check("놓기 높이 검사: 병(drop 160, z 112) 통과", SB.drop_check(cfg, dict(drop=160, z=112)) is None)
    check("놓기 높이 검사: 바닥에 닿는 값 거부", SB.drop_check(cfg, dict(drop=12, z=10)) is not None)
    # 벽 근처 집는 점: 이웃 검사로 미뤄지지 않음
    near = dict(it, gp=(45 + 60 - 5, 215 - 45, "중심"), xy=(45 + 60 - 5, 215 - 45), spec=spec)
    walls = SB.wall_items(cfg, near["gp"], cfg["clearance"]["neighbor_mm"])
    why, _ = C.clearance(near, [near] + walls, cfg)
    check("상자 벽: 집는 점이 벽 옆이어도 '그것부터' 로 미루지 않음", why is None, why)


def test_heights(cfg):
    import numpy as np
    import motion_stereo as ms
    h = np.full((60, 60), 0.0, np.float32)           # x -150..150, y 0..300, 5 mm
    h[44:50, 28:34] = 70.0                           # (X -10..20, Y 220..250) 컵 높이
    h[20:23, 10:12] = 40.0                           # 미검출 장애물 (X -100, Y 105) - 작업 영역 밖
    h[36:40, 50:54] = 35.0                           # 미검출 장애물 (X 100..120, Y 180..200)
    h[5, 5] = np.nan
    hm = ms.HeightMap(-150.0, 0.0, 5.0, h, np.ones_like(h, np.int32))
    scfg = dict(cfg, stereo=dict(cfg["stereo"], enabled=True))
    items = [dict(cls="paper_cup", base="paper_cup", status="normal", mat=(5.0, 235.0), xy=(235.0, -5.0), h=71.0, ok=True, gp=(1, 1, ""), spec={}, score=1,
                  box=None, guessed=False, cap_unknown=False, cap=None, dest=None, note="", cost=None),
             dict(cls="battery", base="battery", status="normal", mat=(-100.0, 250.0), xy=(250.0, 100.0), h=14.0, ok=True, gp=(1, 1, ""), spec={}, score=1,
                  box=None, guessed=False, cap_unknown=False, cap=None, dest=None, note="", cost=None)]
    added = SB.apply_heights(items, hm, scfg)
    check("높이 덮어쓰기: 컵 71 → 실측 70", abs(items[0]["h"] - 70.0) < 1 and items[0].get("h_class") == 71.0, items[0]["h"])
    check("높이 덮어쓰기: 관측 셀 0 mm 인 건전지는 상수 유지", items[1]["h"] == 14.0, items[1]["h"])
    obs = [i for i in items if i["cls"] == "obstacle"]
    check("미검출 장애물: 작업 영역 안 덩어리 1개만 추가", added == 1 and len(obs) == 1 and abs(obs[0]["mat"][0] - 110) < 10 and abs(obs[0]["h"] - 35) < 1,
          [(o["mat"], o["h"]) for o in obs])
    e, hh = SB.cell_empty(hm, (5, 235), scfg)
    e2, _ = SB.cell_empty(hm, (-100, 250), scfg)
    check("자리 비었나: 컵 자리 False, 빈 자리 True", e is False and e2 is True, (hh, e, e2))
    check("높이 맵 없음: 아무것도 바꾸지 않음", SB.apply_heights(items, None, scfg) == 0)
    # 장애물이 clearance 에 반영되는지
    P = C.load_pick()
    spec = dict(P.OBJ["battery"], box="right")
    me = dict(items[1], spec=spec, gp=(250.0, 100.0, "중심"))
    _, safe = C.clearance(me, [me] + obs, cfg)
    check("미검출 장애물 위를 지나면 이동 높이 올림", safe >= spec["z"] + 35 + cfg["clearance"]["margin_mm"], safe)


class FakeLLM(object):
    """로컬 HTTP 서버: 받은 명령에 따라 정해진 답. delay 로 시간 초과 흉내."""
    def __init__(self):
        from http.server import HTTPServer, BaseHTTPRequestHandler
        srv = self
        self.calls, self.headers = [], []
        self.answer = None
        self.delay = 0.0

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                srv.calls.append(body)
                time.sleep(srv.delay)
                ans = srv.answer(body) if callable(srv.answer) else srv.answer
                srv.headers.append({k.lower(): v for k, v in self.headers.items()})
                if "/v1/messages" in self.path:                 # Claude Messages API 꼴
                    out = json.dumps({"model": body.get("model"), "stop_reason": "end_turn", "content": [{"type": "text", "text": ans}]}).encode("utf-8")
                else:
                    out = json.dumps({"choices": [{"message": {"content": ans}}]}).encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                except (BrokenPipeError, ConnectionResetError):     # 클라이언트가 시간 초과로 끊음
                    pass

            def log_message(self, *a):
                pass
        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d/v1/chat/completions" % self.httpd.server_port
        self.t = threading.Thread(target=self.httpd.serve_forever)
        self.t.daemon = True
        self.t.start()

    def close(self):
        self.httpd.shutdown()


def test_grip(cfg):
    """집게 열림·놓기 높이 계획 (grip_plan)"""
    import grip_plan as GP
    P = C.load_pick()
    spec = dict(P.OBJ["wood_cube"], box="left", roll=0)                                   # 시험 기하는 손목 0° 기준 (실제 큐브는 90°)
    it = dict(cls="wood_cube", base="wood_cube", xy=(190.0, -73.0), h=30.0, gp=(190.0, -73.0, "중심"), spec=spec)
    far = dict(cls="pingpong_ball", base="pingpong_ball", xy=(190.0, 40.0), h=39.0)       # 집게 축(접선) 방향 110 mm 밖
    side = dict(cls="pingpong_ball", base="pingpong_ball", xy=(168.0, -112.0), h=39.0)    # 접선 방향 약 45 mm: 끝까지 열면 닿음
    low = dict(side, h=5.0)                                                               # 손가락 끝보다 낮으면 무시
    o1 = GP.choose_open(it, [far], spec, cfg)
    o2 = GP.choose_open(it, [side], spec, cfg)
    o3 = GP.choose_open(it, [low], spec, cfg)
    check("집게: 이웃이 멀면 끝까지 열기", o1[0] == P.GRIP_OPEN and o1[2] is None, o1)
    check("집게: 옆에 공이 가까우면 손목을 돌리지 않고 막힘 (WRIST_ALT 끔, 12-08)", o2[2] is not None and o2[1] is None and "손목 90°" in o2[2], o2)
    check("집게: 낮은 이웃은 무시", o3[0] == P.GRIP_OPEN, o3)
    er = dict(P.OBJ["eraser"], box="left", roll=0)
    ite = dict(it, cls="eraser", base="eraser", h=11.0, spec=er)
    touching = dict(side, xy=(181.0, -97.0))                                              # 접선 방향 26 mm: 폭이 안 나옴
    o4 = GP.choose_open(ite, [touching], er, cfg)
    check("집게: 지우개(회전 불가) 바로 옆 공 → 막힘", o4[2] is not None and "공간이 없음" in o4[2], o4)
    d0 = GP.place_height(it, spec, "left", 0, 0.0, cfg)
    d1 = GP.place_height(it, spec, "left", 0, 30.0, cfg)
    d3 = GP.place_height(it, spec, "left", 3, 0.0, cfg)
    g = SB.box_geom(cfg)
    check("놓기: 바닥 위 floor_clear 에 바닥이 오게 (drop = z + %.0f)" % g["floor_clear"], abs(d0[0] - (spec["z"] + g["floor_clear"])) < 0.1, d0)
    check("놓기: 쌓인 높이만큼 올림", abs(d1[0] - d0[0] - 30.0) < 0.1, d1)
    check("놓기: 안쪽 140×120 이라 4번째 자리도 벽 안에서 놓음 (12-08 실측 전에는 80 쪽 벽에 닿아 벽 위)", abs(d3[0] - d0[0]) < 0.1 and "벽" not in d3[2], d3)
    check("놓기: 손목 0° 로 벽 안 1번째 자리는 끝까지 열 수 있어 놓을 때 바로 끝까지 염", d0[1] == P.GRIP_OPEN, d0)
    d90 = GP.place_height(it, dict(spec, roll=90), "left", 0, 0.0, cfg)
    check("놓기: 손목 90° 도 안쪽 120 쪽에 끝까지 열림이 들어가 바로 끝까지 염 (12-08 실측)", d90[1] == P.GRIP_OPEN, d90)
    check("놓기: 벽 위에서 놓는 자리도 끝까지 염", d3[1] == P.GRIP_OPEN, d3)
    check("작은 물체 손목 270°: 큐브·건전지·지우개·탁구공 roll 180, 병 0, 컵 90", all(P.OBJ[n]["roll"] == 180 for n in ("wood_cube", "battery", "eraser", "pingpong_ball", "defect_dent", "defect_stain"))
          and P.OBJ["vita500"]["roll"] == 0 and P.OBJ["paper_cup"]["roll"] == 90, [P.OBJ[n]["roll"] for n in ("wood_cube", "battery", "eraser", "pingpong_ball")])
    sp = dict(spec, open=100, release=110, drop=d0[0])
    steps = P.plan_path(190.0, -73.0, sp, 0)
    labels = [l.split(" (")[0] for l, _ in steps]
    g6 = {l.split(" (")[0]: rows[-1][5] for l, rows in steps}
    check("plan_path: 집을 때 open, 놓을 때 release, 관측 자세까지 그 열림으로 잇고 끝에서 끝까지 열기", g6["내려가기"] == 100 and g6["놓기"] == 110
          and labels.count("그리퍼 열기") == 2 and labels[-1] == "그리퍼 열기" and g6["관측 자세"] == 110 and steps[-1][1][-1][5] == P.GRIP_OPEN, (labels, g6))
    me = dict(it, spec=spec)
    why, safe = GP.clearance(me, [me, side], cfg)
    check("clearance: 옆의 키 큰 물체로 미루지 않음", why is None, why)


def test_llm(cfg):
    f = FakeLLM()
    try:
        lcfg = dict(cfg, llm=dict(cfg["llm"], url=f.url, model="fake", timeout_s=1.0, order="llm_first"))
        # 규칙 우선(기본): 아는 낱말만 있는 명령은 LLM 을 부르지 않고, 모르는 낱말이 남으면 LLM 에 묻는다
        rcfg = dict(cfg, llm=dict(cfg["llm"], url=f.url, model="fake", timeout_s=1.0))
        f.answer = json.dumps({"status": "ok", "steps": [{"skill": "pick", "object_id": "battery_2"}, {"skill": "place", "box": "right"}], "report": "x"})
        out, info = PL.plan("건전지 하나만 왼쪽에 넣어 줘", SCENE, rcfg)
        check("규칙 우선: 아는 낱말만 → 규칙 파서, LLM 호출 없음", info["source"] == "rules" and VL.pairs(out) == [("battery_1", "left")] and len(f.calls) == 0, (info, len(f.calls)))
        out, info = PL.plan("건전지 아무거나 하나 저쪽 어딘가에 놔", SCENE, rcfg)
        check("규칙 우선: 모르는 낱말 → LLM", info["source"] == "llm" and len(f.calls) == 1 and VL.pairs(out) == [("battery_2", "right")], (info, len(f.calls)))
        out, info = PL.plan("건전지를 왼쪽에", SCENE, rcfg, feedback="검증 오류")
        check("규칙 우선: 재계획(feedback)은 LLM 에", info["source"] == "llm" and len(f.calls) == 2, (info, len(f.calls)))
        f.calls[:] = []
        f.answer = json.dumps({"status": "ok", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "box": "left"}], "report": "건전지 1개"})
        out, info = PL.plan("건전지 하나만 왼쪽에", SCENE, lcfg)
        check("LLM: 응답을 그대로 계획으로", info["source"] == "llm" and VL.pairs(out) == [("battery_1", "left")], (info, out))
        msgs = f.calls[-1]["messages"]
        n_shot = sum(2 + 2 * len(sh[0]) if len(sh) == 4 else 2 for sh in PL.FEWSHOT)
        check("LLM: 시스템 프롬프트 + few-shot %d개 + 명령" % len(PL.FEWSHOT), len(msgs) == 2 + n_shot and "battery_1" in msgs[-1]["content"])
        # 대화: 앞 turn(history)이 마지막 명령 앞에 user/assistant 로 들어가고 장면은 마지막에만
        hist = [("지우개를 치워", {"status": "clarify", "steps": [], "question": "어디에?"})]
        out, info = PL.plan("왼쪽", SCENE, lcfg, history=hist)
        msgs = f.calls[-1]["messages"]
        check("LLM 대화: history 가 명령 앞에 들어감", len(msgs) == 4 + n_shot and "지우개를 치워" in msgs[-3]["content"] and "scene" not in msgs[-3]["content"]
              and msgs[-2]["role"] == "assistant" and "scene" in msgs[-1]["content"], len(msgs))
        f.answer = "```json\n" + f.answer + "\n```"
        out, info = PL.plan("건전지 하나만 왼쪽에", SCENE, lcfg)
        check("LLM: ``` 울타리 벗김", info["source"] == "llm" and out["status"] == "ok")
        f.delay = 2.0
        t0 = time.time()
        out, info = PL.plan("건전지 하나만 왼쪽에", SCENE, lcfg)
        check("LLM: %.0f초 초과 → 규칙 파서로 전환" % 1.0, info["source"] == "rules" and info["error"] and VL.pairs(out) == [("battery_1", "left")] and time.time() - t0 < 1.8,
              "%s %.1f초" % (info, time.time() - t0))
        f.delay = 0.0
        time.sleep(1.2)                      # 가짜 서버(단일 스레드)가 늦은 응답을 끝낼 때까지. 안 기다리면 다음 요청이 시간 초과로 기록되지 않아 호출 수가 어긋난다
        f.answer = "이건 JSON 이 아님"
        out, info = PL.plan("건전지 하나만 왼쪽에", SCENE, lcfg)
        check("LLM: JSON 아님 → 규칙 파서", info["source"] == "rules")
        out, info = PL.plan("건전지 하나만 왼쪽에", SCENE, dict(lcfg, llm=dict(lcfg["llm"], backend="rules")))
        check("backend rules: LLM 을 부르지 않음", info["source"] == "rules" and len(f.calls) == 5, len(f.calls))
        su = [PL.sure(c)[0] for c in ("건전지 두 개 왼쪽 상자에 넣어 주세요", "P3 거 전부 오른쪽에", "오른쪽 말고 왼쪽에 공 넣어", "작업대에 뭐가 있어?", "그거 왼쪽에 둬")]
        check("sure(): 아는 문형 5개", all(su), su)
        su = [PL.sure(c)[0] for c in ("건전지 저쪽 어디로 보내", "탁구공 던져", "비타500 뒤에 있는 거 왼쪽에")]
        check("sure(): 모르는 낱말 3개", not any(su), su)
        # 검증 실패 → 이유를 붙여 재계획 (feedback 이 마지막 메시지에 들어감)
        f.answer = json.dumps({"status": "ok", "steps": [{"skill": "pick", "object_id": "paper_cup_1"}, {"skill": "place", "box": "left"}]})
        out, info = PL.plan("건전지를 왼쪽에", SCENE, lcfg)
        _, err = VL.validate(out, SCENE, "건전지를 왼쪽에")
        out2, _ = PL.plan("건전지를 왼쪽에", SCENE, lcfg, feedback=err)
        check("재계획: 검증 오류가 LLM 에 전달됨", err and "validation_error" in f.calls[-1]["messages"][-1]["content"], err)
        ok, dt = PL.warmup(lcfg)
        check("예열 호출", ok is True)
        # Claude Messages API 백엔드 (가짜 서버의 /v1/messages)
        acfg = dict(cfg, llm=dict(cfg["llm"], backend="anthropic", url=f.url.replace("/v1/chat/completions", "/v1/messages"), model="claude-test", timeout_s=1.0, order="llm_first"))
        os.environ["ANTHROPIC_API_KEY"] = "sk-test"
        try:
            f.answer = json.dumps({"status": "ok", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "box": "left"}], "report": "r"})
            out, info = PL.plan("건전지 하나만 왼쪽에", SCENE, acfg)
            body, hdr = f.calls[-1], f.headers[-1]
            check("anthropic 백엔드: system 분리, user/assistant 교대, x-api-key, effort",
                  info["source"] == "llm" and body.get("system") and all(m["role"] in ("user", "assistant") for m in body["messages"])
                  and body["messages"][0]["role"] == "user" and hdr.get("x-api-key") == "sk-test" and hdr.get("anthropic-version")
                  and body.get("output_config", {}).get("effort") == "low" and "temperature" not in body and VL.pairs(out) == [("battery_1", "left")],
                  (info, sorted(body.keys()), hdr.get("x-api-key")))
            f.answer = lambda b: json.dumps({"status": "refuse", "steps": [], "reason": "x"})
            os.environ.pop("ANTHROPIC_API_KEY")
            check("anthropic 백엔드: 키 없으면 미설정 → 규칙 파서", PL.backend(acfg) is None)
            os.environ["ANTHROPIC_API_KEY"] = "sk-test"
            check("cloud 기본: ANTHROPIC_API_KEY 가 있으면 anthropic", PL.backend(dict(cfg, llm=dict(cfg["llm"], backend="cloud")))["kind"] == "anthropic")
            os.environ["DOFBOT_LLM_BACKEND"] = "openai"
            check("DOFBOT_LLM_BACKEND=openai 면 openai (URL 있을 때)", PL.backend(lcfg)["kind"] == "openai")
        finally:
            os.environ.pop("ANTHROPIC_API_KEY", None)
            os.environ.pop("DOFBOT_LLM_BACKEND", None)
    finally:
        f.close()


def test_chat(ag, world):
    """대화: 되묻기 → 답 → 구동, 확인 모드 네/아니오, 거부. (test_sim_agent 의 장면을 이어 쓴다: 이 시점에 작업대에는 아무것도 없다)"""
    import chat as CH
    with world.lock:                                         # 새 물체 둘을 작업대에 올린다 (건전지 → 되묻기 뒤 왼쪽, 종이컵 → 확인 모드)
        n = len(world.objs)
        world.objs.append(dict(id=n, cls="battery", X=-55.0, Y=215.0, state="table", slot=None, lie=None))
        world.objs.append(dict(id=n + 1, cls="paper_cup", X=0.0, Y=270.0, state="table", slot=None, lie=None))
        world.version += 1
    said = []
    cs = CH.ChatSession(ag, say=lambda r, t: said.append((r, t)))
    rec = cs.handle("건전지를 치워", stereo=False)
    check("대화: 상자 없음 → 되묻기, 답 기다림", rec is not None and rec["plan"]["status"] == "clarify" and cs.state == "clarify" and not rec["result"]
          and any(r == "assistant" and "질문" in t for r, t in said), (cs.state, said[-1]))
    n = len(said)
    rec = cs.handle("왼쪽", stereo=False)
    check("대화: 답을 앞 명령과 합쳐 계획·구동 (규칙 파서: '건전지를 치워 왼쪽')", rec is not None and rec["plan"]["status"] == "ok" and rec["command"] == "왼쪽"
          and [(r["id"], r["result"]) for r in rec["result"] if not r.get("temp")] == [("battery_1", "ok")] and cs.state == "idle"
          and any("계획:" in t and "건전지" in t for _, t in said[n:]) and "옮겼습니다" in said[-1][1], (rec["plan"], said[n:]))
    rec = cs.handle("지우개를 왼쪽에", stereo=False)
    check("대화: 거부 → 이유 말하고 대화 닫음", rec["plan"]["status"] == "refuse" and "할 수 없습니다" in said[-1][1] and cs.state == "idle", said[-1])
    n = len(said)
    rec = cs.handle("아니", stereo=False)
    check("대화: 대기 중 '아니/네' 는 관측·계획 없이 안내만", rec is None and cs.state == "idle" and "진행 중인 계획이 없" in said[-1][1] and len(said) == n + 2, said[-1])
    cs.confirm = True
    rec = cs.handle("종이컵을 오른쪽에", stereo=False)
    check("대화(확인 모드): 계획 말하고 '실행할까요?' 로 기다림", rec is None and cs.state == "confirm" and "실행할까요" in said[-1][1], (cs.state, said[-1]))
    rec = cs.handle("아니", stereo=False)
    check("대화(확인 모드): '아니' → 취소, 팔 안 움직임", rec is not None and cs.state == "idle" and not rec["result"] and "취소" in rec["sentence"], rec["sentence"])
    rec = cs.handle("종이컵을 오른쪽에", stereo=False)
    rec = cs.handle("네", stereo=False)
    check("대화(확인 모드): '네' → 구동", rec is not None and [(r["id"], r["result"]) for r in rec["result"]] == [("paper_cup_1", "ok")] and "옮겼습니다" in said[-1][1],
          (rec["result"], said[-1]))
    cs.confirm = False
    check("대화: 네/아니오 판별", CH.is_yes("네, 실행해") and CH.is_yes("ok") and not CH.is_yes("아니 하지마") and CH.is_no("취소") and not CH.is_no("왼쪽"))
    log_roles = [r for r, _ in said]
    check("대화 기록: user/assistant 교대", log_roles[0] == "user" and "assistant" in log_roles and len(cs.log) == len(said))


def test_cell_move(cfg):
    """칸으로 옮기기 (가상): 건전지를 P4 로 → 작업대의 P4 자리에 놓임 → 같은 명령은 '이미 그 칸' 거부"""
    import sim_world
    scene = [["battery", -60, 190], ["eraser", 0, 190]]
    scfg = dict(cfg, sim=dict(cfg["sim"], scene=scene, jitter_px=0.0), llm=dict(cfg["llm"], backend="rules"), retries=1)
    world = sim_world.SimWorld(scfg)
    ag = A.Agent(scfg, "sim", world, lambda: sim_world.SimDetector(world), lambda t: None, speed=30.0, tscale=8.0, world=world)
    ag.start(warm=False)
    try:
        rec = ag.run_command("건전지를 P4 로 옮겨", stereo=False)
        res = rec["result"]
        cells = {k: v for k, v in cfg["cells"].items() if not k.startswith("_")}
        at = world.placed_at(res[0].get("sim_id")) if res and res[0].get("sim_id") is not None else None
        check("칸으로 옮기기(가상): 건전지 P1 → P4, 작업대 P4 자리에 놓임", rec["plan"]["status"] == "ok" and VL.pairs(rec["plan"]) == [("battery_1", "P4")]
              and res and res[0]["result"] == "ok" and at is not None and PL.cell_of(cells, at) == "P4" and "P4 칸" in rec["sentence"], (rec["plan"], res, at, rec["sentence"]))
        rec = ag.run_command("건전지를 P4 로 옮겨", stereo=False)
        check("칸으로 옮기기(가상): 이미 그 칸이면 거부", rec["plan"]["status"] == "refuse" and "이미" in rec["plan"]["reason"], rec["plan"])
        rec = ag.run_command("지우개를 P4 로 옮겨", stereo=False)
        check("칸으로 옮기기(가상): 물체가 있는 칸은 거부", rec["plan"]["status"] == "refuse" and "P4" in rec["plan"]["reason"], rec["plan"])
    finally:
        ag.close()


def test_relocate(cfg):
    """앞줄의 키 큰 물체 잠시 치우기 (가상): 건전지(뒷줄) 앞에 비타500 → 병을 빈 칸으로 치우고 건전지를 옮긴 뒤 병을 원래 자리로"""
    import sim_world
    import grip_plan as GP
    scene = [["vita500", 0, 185], ["battery", 0, 250]]
    scfg = dict(cfg, sim=dict(cfg["sim"], scene=scene, jitter_px=0.0), llm=dict(cfg["llm"], backend="rules"), retries=1)
    world = sim_world.SimWorld(scfg)
    ag = A.Agent(scfg, "sim", world, lambda: sim_world.SimDetector(world), lambda t: None, speed=30.0, tscale=8.0, world=world)
    ag.start(warm=False)
    try:
        rec = ag.run_command("건전지를 왼쪽에 넣어", stereo=False)
        st = rec["plan"]["steps"]
        temps = [s for s in st if s.get("temp")]
        res = rec["result"]
        vid = next((o["id"] for o in world.objs if o["cls"] == "vita500"), None)
        at = world.placed_at(vid) if vid is not None else None
        check("잠시 치우기(가상): 병 → 빈 칸 → 건전지 → 병 되돌림 (단계 %d개)" % len(st),
              len(temps) == 4 and st[1].get("cell") and st[-1].get("at") and [r["result"] for r in res] == ["ok", "ok", "ok"]
              and at is not None and abs(at[0] - 0) < 30 and abs(at[1] - 185) < 30 and world.in_box(next(o["id"] for o in world.objs if o["cls"] == "battery"), "left"),
              (st, [(r["id"], r["box"], r["result"], r.get("why")) for r in res], at))
        check("잠시 치우기: 보고 문장에 건전지·되돌림", "건전지" in rec["sentence"] and "되돌림" in rec["sentence"] and "P6" not in rec["sentence"], rec["sentence"])
    finally:
        ag.close()
    # 들고 가는 길: 곧장 가는 길에 키 큰 병이 있으면 우회로나 높은 이동 높이
    P = C.load_pick()
    spec = dict(P.OBJ["wood_cube"], box="left")
    it = dict(cls="wood_cube", base="wood_cube", xy=(230.0, -60.0), mat=[60, 230], h=30.0, gp=(230.0, -60.0, "중심"), spec=spec)
    bottle = dict(cls="vita500", base="vita500", xy=(180.0, 60.0), mat=[-60, 180], h=140.0)
    via, safe, note = GP.plan_carry(it, [it, bottle], cfg)
    check("들고 가는 길: 길 위의 병을 피하거나 넘음", (via and safe <= 240) or safe >= spec["z"] + 140, (via, safe, note))
    far = dict(bottle, xy=(290.0, 100.0), mat=[-100, 290])
    via2, safe2, note2 = GP.plan_carry(it, [it, far], cfg)
    check("들고 가는 길: 길에서 먼 물체는 곧장", not via2 and safe2 == spec["safe"], (via2, safe2, note2))


def test_drop_retry(cfg):
    """놓침 판정 → 관측 자세 복귀 → 재관측 → 같은 물체 재시도 (가상: 첫 집기 때 떨어뜨림 Stopped 를 일부러 낸다)"""
    import sim_world
    scene = [["battery", -60, 190]]
    scfg = dict(cfg, sim=dict(cfg["sim"], scene=scene, jitter_px=0.0), llm=dict(cfg["llm"], backend="rules"), retries=1)
    world = sim_world.SimWorld(scfg)
    logs = []
    ag = A.Agent(scfg, "sim", world, lambda: sim_world.SimDetector(world), logs.append, speed=30.0, tscale=8.0, world=world)
    ag.start(warm=False)
    real = ag.pick_place
    calls = []

    def flaky(it, spec, plan, rec):
        calls.append(rec["tries"])
        if len(calls) == 1:
            run = ag._need_run()
            now = [int(v) for v in run.angles()]
            k = [i for i, (label, _) in enumerate(plan) if label.startswith("들어올리기")][0]
            C.run_plan(plan[:k + 1], now, run)                   # 집어서 들어올린 직후에 놓침 판정이 난 상황
            run.drain()
            raise C.Stopped("떨어뜨림 의심: 집게가 쥔 직후 136° 에서 139° 로 더 닫힘")
        return real(it, spec, plan, rec)
    ag.pick_place = flaky
    try:
        rec = ag.run_command("건전지를 왼쪽에", stereo=False)
        r = rec["result"][0] if rec["result"] else {}
        check("놓침 재시도(가상): 들어올린 직후 놓침 → 그 자리에 내려놓고 관측 자세 복귀 → 재시도 성공", calls == [1, 2] and r.get("result") == "ok" and r.get("tries") == 2
              and r.get("dropped") == 1 and any("놓침 판정" in t and "내려놓고" in t for t in logs) and any("내려놓기 (놓침 판정" in t for t in logs)
              and "옮겼습니다" in rec["sentence"], (calls, r, rec["sentence"], [t for t in logs if "놓침" in t or "내려놓기" in t]))
    finally:
        ag.close()


def test_voice():
    import voice_input as VI
    v = VI.VoiceInput({"stt": "none"}, lambda t: None)
    ok, why = v.stt_ready()
    check("음성: STT 미설정이면 이유를 말함", ok is False and "미설정" in why, why)
    try:
        v.transcribe("/nonexistent.wav")
        check("음성: 미설정 transcribe 는 VoiceError", False)
    except VI.VoiceError:
        check("음성: 미설정 transcribe 는 VoiceError", True)
    v = VI.VoiceInput({"stt": "cmd", "stt_cmd": "echo 건전지를 왼쪽에 {wav}"}, lambda t: None)
    check("음성: cmd 백엔드 (표준 출력 → 글)", v.transcribe("x.wav") == "건전지를 왼쪽에 x.wav")
    devs = VI.list_devices()
    check("음성: arecord 장치 목록 파싱", isinstance(devs, list) and all("hw" in d for d in devs), devs[:2])
    try:
        v.stop()
        check("음성: 녹음 중이 아닐 때 stop 은 VoiceError", False)
    except VI.VoiceError:
        check("음성: 녹음 중이 아닐 때 stop 은 VoiceError", True)


def test_arm_corr(cfg):
    """실제 팔 높은 집기 보정(pick_yolo ARM_CORR): 가상(끔)에서는 그대로, 켜면 비타500 집는 점이 먼 줄에서 바깥·옆으로 간다"""
    P = C.load_pick()
    spec = dict(P.OBJ["vita500"])
    import math
    x, y = 225.0, 45.0                                        # 먼 줄 안쪽 (마커 18 자리 r≈282 는 보정하면 작업 영역 300 을 넘어 None 이 된다)
    P.ARM_CORR = False
    g0 = P.grasp_point(x, y, spec)
    P.ARM_CORR = True
    g1 = P.grasp_point(x, y, spec)
    P.ARM_CORR = None
    r0, r1 = math.hypot(g0[0], g0[1]), math.hypot(g1[0], g1[1])
    t0, t1 = math.degrees(math.atan2(g0[1], g0[0])), math.degrees(math.atan2(g1[1], g1[0]))
    want = P.interp_by_r(spec["dr_by_r"], r0)
    check("팔 보정: 끄면 off 만, 켜면 반경 %+.1f mm(dr_by_r)·방향각 x1.22" % want, g0 and g1 and abs((r1 - r0) - want) < 0.6 and abs(t1 / t0 - 1.22) < 0.01,
          (r0, r1, t0, t1, want))
    check("dr_by_r: 가까운 줄 -10, 먼 줄 -5, 사이 보간", P.interp_by_r(spec["dr_by_r"], 195) == -10 and P.interp_by_r(spec["dr_by_r"], 265) == -5 and abs(P.interp_by_r(spec["dr_by_r"], 230) + 7.5) < 0.01)
    cup = dict(P.OBJ["paper_cup"])
    P.ARM_CORR = True
    cz = [P.spec_for(cup, r, 0.0)["z"] for r in (195.0, 265.0)]
    P.ARM_CORR = None
    P.ARM_CORR = True
    csafe = [P.spec_for(cup, r, 0.0)["safe"] for r in (195.0, 265.0)]
    P.ARM_CORR = None
    check("종이컵 이동 높이: 집는 높이를 내린 만큼 내림 (135 → 135/125, 하한 z+75)", csafe == [135.0, 125.0], csafe)
    check("종이컵 보정: z 60/50 (되돌림), 반경 0/+15, floor_mm, 찌그러진 컵도 같음, 내려가기 수직 우선", cz == [60.0, 50.0] and P.interp_by_r(cup["dr_by_r"], 195) == 0
          and P.interp_by_r(cup["dr_by_r"], 265) == 15 and P.OBJ["defect_crush"]["z_by_r"] == cup["z_by_r"] and cup["floor_mm"] == -15.0 and cup.get("approach_vertical") is True, cz)
    steps = P.plan_path(240.0, 30.0, dict(cup, box="right"), 0)
    check("종이컵 plan_path: 내려가기 뒤 PREFER_VERTICAL 이 다시 꺼짐", P.PREFER_VERTICAL is False and any(l.startswith("내려가기") for l, _ in steps))
    cube_s = dict(P.OBJ["wood_cube"], box="left")
    P.ARM_CORR = True
    cs = P.spec_for(cube_s, 195.0, 0.0)
    tok = P.floor_push(cs)
    try:
        plan = P.with_orders(P.plan_path(195.0, 0.0, cs, 0), list(P.arm.LOOK) + [P.GRIP_OPEN])
        bad = C.check_traj(plan, list(P.arm.LOOK) + [P.GRIP_OPEN])
        low = P.Z_FLOOR
    finally:
        P.floor_pop(tok)
    P.ARM_CORR = None
    near = dict(P.OBJ["pingpong_ball"], box="left", roll=0)
    P.ARM_CORR = False
    g = P.grasp_point(155.0, 2.0, near)
    P.ARM_CORR = None
    check("가까운 한계(r 155): roll 0 안 되면 손목을 돌리지 않고 집는 점 없음 (WRIST_ALT 끔, 12-08)", g is None and near["roll"] == 0, (g, near["roll"]))
    er = dict(P.OBJ["eraser"], box="left", roll=0)
    check("지우개(비대칭)는 손목을 돌리지 않음", P.grasp_point(155.0, 2.0, er) is None and er["roll"] == 0)
    check("건전지·지우개 보정: 10 mm 아래(12-08 +10), 건전지 반경 +5/+15 (12-08 실물 +5), 지우개 -5", P.OBJ["battery"]["z_by_r"][0][1] == 14.0 and P.OBJ["eraser"]["z_by_r"][0][1] == 5.0 and P.interp_by_r(P.OBJ["eraser"]["dr_by_r"], 230) == -5
          and P.OBJ["battery"]["floor_mm"] == -15.0 and P.interp_by_r(P.OBJ["battery"]["dr_by_r"], 195) == 5 and P.interp_by_r(P.OBJ["battery"]["dr_by_r"], 265) == 15)
    check("큐브 보정: z 8(가까운 줄)·먼 줄 18·+15 mm, floor_mm 로 계획 중에만 바닥 하한 -15, 뒤에 복구", cs["z"] == 8.0 and P.interp_by_r(cube_s["z_by_r"], 265) == 18 and low == -15.0 and P.Z_FLOOR == 5.0 and P.arm.WORKSPACE["z"][0] == 5
          and not bad and P.interp_by_r(cube_s["dr_by_r"], 195) == 0 and P.interp_by_r(cube_s["dr_by_r"], 265) == 15, (cs["z"], low, bad))
    ball = dict(P.OBJ["pingpong_ball"], box="left")
    dent = dict(ball, z=15)
    P.ARM_CORR = True
    bz = (P.spec_for(ball, 195.0, 0.0)["z"], P.spec_for(dent, 265.0, 0.0)["z"], P.spec_for(ball, 265.0, 0.0)["z"])
    P.ARM_CORR = None
    check("탁구공 보정: 정상 공 가까운 줄 +5/-15·먼 줄 +15/0, 찌그러진 공 0/+15·-10 (12-08)", bz == (5.0, 15.0, 20.0) and P.interp_by_r(ball["dr_by_r"], 195) == 5
          and P.interp_by_r(ball["dr_by_r"], 265) == 15 and ball["floor_mm"] == -15.0 and P.interp_by_r(P.OBJ["defect_dent"]["dr_by_r"], 195) == 0
          and P.interp_by_r(P.OBJ["defect_dent"]["dr_by_r"], 265) == 15 and P.OBJ["defect_dent"]["dz_by_r"] == [[195.0, -10.0], [265.0, -10.0]], bz)
    P.ARM_CORR = True
    zs = [P.spec_for(spec, r, 0.0)["z"] for r in (190.0, 195.0, 230.0, 265.0, 300.0)]
    P.ARM_CORR = None
    check("팔 보정: 집는 높이 z_by_r 보간 (r 195→97, 230→104.5, 265→112, 밖은 끝값)", zs == [97.0, 97.0, 104.5, 112.0, 112.0] and P.spec_for(spec, 200.0, 0.0)["z"] == spec["z"], zs)
    check("팔 보정: 가상 장면(Arm_Lib 없음)에서는 자동으로 꺼짐", P.arm_corr_on() is False)


def test_grip_check(cfg):
    """집은 폭 검사 → 다시 잡기 (가상: 허용을 음수로 두어 첫 집기에서 반드시 다시 잡게 함) + 병 전용 놓침 판정 하한"""
    import sim_world
    import grip_plan as GP
    gcfg = dict(cfg["grip"], width_check={"classes": ["vita500"], "tol_deg": -30, "up_mm": 12, "max": 1})
    scene = [["vita500", -60, 230]]
    scfg = dict(cfg, grip=gcfg, sim=dict(cfg["sim"], scene=scene, jitter_px=0.0), llm=dict(cfg["llm"], backend="rules"), retries=1)
    world = sim_world.SimWorld(scfg)
    logs = []
    ag = A.Agent(scfg, "sim", world, lambda: sim_world.SimDetector(world), logs.append, speed=30.0, tscale=8.0, world=world)
    ag.start(warm=False)
    try:
        rec = ag.run_command("병을 오른쪽에", stereo=False)
        r = rec["result"][0] if rec["result"] else {}
        check("집은 폭 검사(가상): 낮게 잡음 → 열고 12 mm 올려 다시 잡고 완료", r.get("result") == "ok" and r.get("regrasp") == 1
              and any("다시 잡기" in t for t in logs) and any("다시 잡을 높이 124" in t for t in logs), (r, [t for t in logs if "잡" in t]))
        run = ag.run
        run.grip_ref, run.soft = 131, False
        run.drop_min = 152.0
        a = run._dropped(146, 156)
        b = run._dropped(153, 156)
        run.drop_min = None
        c = run._dropped(146, 156)
        check("놓침 판정 하한: 152° 미만은 더 닫혀도 놓침 아님, 넘으면 놓침, 하한 없으면 전처럼", a is False and b is True and c is True, (a, b, c))
        it = dict(cls="vita500", base="vita500", spec=dict(C.load_pick().OBJ["vita500"]))
        wc = GP.width_check(it, it["spec"], cfg)
        cube = dict(cls="wood_cube", base="wood_cube")
        check("폭 검사 기준: 비타500 목 25.5 mm → 약 148°, 다른 품목은 검사 안 함",
              wc and abs(wc["expect"] - 148.1) < 1 and GP.width_check(cube, C.load_pick().OBJ["wood_cube"], cfg) is None and GP.drop_min(it, it["spec"], cfg) == 152.0, wc)
    finally:
        ag.close()


def test_sim_agent(cfg, quick=False):
    import sim_world
    # 자리는 sim_world.SLOTS 와 같은 곳 (가상 검출 오차가 작고 check_traj 를 지난다). 건전지는 낮아서 일부 자리에서 '내려가기' 끝 높이가
    # 5 mm 아래로 나오는데(pick_yolo 특성) 그 자리는 피했다
    scene = [["battery", -55, 215], ["battery", 5, 210], ["paper_cup", 0, 270], ["defect_dent", -60, 275], ["wood_cube", 40, 282]]
    scfg = dict(cfg, sim=dict(cfg["sim"], scene=scene, jitter_px=0.0), llm=dict(cfg["llm"], backend="rules"), retries=1)
    world = sim_world.SimWorld(scfg)
    logs = []

    def log(t):
        logs.append(t)
        print("      " + t, flush=True)
    ag = A.Agent(scfg, "sim", world, lambda: sim_world.SimDetector(world), log, speed=30.0, tscale=8.0, world=world)
    ag.start(warm=False)
    try:
        rec = ag.run_command("건전지 2개를 왼쪽 상자에 넣고 종이컵은 오른쪽에", stereo=False)
        res = rec["result"]
        got = [(r["id"], r["result"]) for r in res]
        got = [(i, r) for i, r in got if not any(x.get("temp") for x in res if x["id"] == i and x.get("temp"))]
        check("가상 장면: 건전지 2개 왼쪽, 종이컵 오른쪽 (%.0f초)" % rec["latency_s"]["total"],
              rec["plan"]["status"] == "ok" and sorted(got) == sorted([("battery_2", "ok"), ("battery_1", "ok"), ("paper_cup_1", "ok")])
              and world.in_box(0, "left") and world.in_box(1, "left") and world.in_box(2, "right"),
              (rec["errors"], [(r["id"], r["result"], r.get("why")) for r in res]))
        check("보고 문장", "건전지 2개를 왼쪽 상자에" in rec["sentence"] and "종이컵을 오른쪽 상자에" in rec["sentence"], rec["sentence"])
        check("기록: objects·plan·latency", rec["objects"] and rec["plan"] and rec["latency_s"].get("execute"), rec["latency_s"])
        ids = [r["id"] for r in res if not r.get("temp")]
        check("step 순서대로 실행 (비용순 아님; 옆의 종이컵이 뒤 대상이면 그것부터, 12-08)", ids in (["battery_2", "battery_1", "paper_cup_1"], ["paper_cup_1", "battery_2", "battery_1"]), ids)
        bat = [r for r in res if r["id"].startswith("battery")]
        slots = [r.get("slot") for r in bat]
        check("두 번째 건전지는 다른 자리에 (앞 물체 위에 내려놓지 않음)", len(bat) == 2 and bat[0].get("slot") != bat[1].get("slot"), slots)
        rec = ag.run_command("공을 치워", stereo=False)
        check("되묻기: 팔이 움직이지 않음", rec["plan"]["status"] == "clarify" and not rec["result"] and "질문" in rec["sentence"], rec["sentence"])
        rec = ag.run_command("지우개를 왼쪽에", stereo=False)
        check("거부: 장면에 없는 물체", rec["plan"]["status"] == "refuse" and not rec["result"], rec["sentence"])
        if not quick:
            # 물리 검사 실패 단계는 건너뛰고 나머지는 실행: 큐브의 계획만 실패하게 만든다
            orig = ag.plan_pick

            def patched(it, box, log=True, **kw):
                if it.get("id") == "wood_cube_1":
                    return "시험용: 경로 검사 실패", None, None
                return orig(it, box, log, **kw)
            ag.plan_pick = patched
            rec = ag.run_command("찌그러진 공을 왼쪽에 버리고 큐브는 오른쪽에", stereo=False)
            ag.plan_pick = orig
            res = rec["result"]
            check("물리 검사 실패 단계 건너뜀: 찌그러진 공(막힐 때까지 닫기) 왼쪽 ok, 큐브 skip",
                  [(r["id"], r["result"]) for r in res] == [("pingpong_ball_1", "ok"), ("wood_cube_1", "skip")] and "실패" in rec["sentence"],
                  [(r["id"], r["result"], r.get("why")) for r in res])
            rec = ag.run_command("전부 왼쪽에", stereo=False)
            check("남은 큐브 → 왼쪽", [(r["id"], r["result"]) for r in rec["result"]] == [("wood_cube_1", "ok")] and world.in_box(4, "left"), rec["sentence"])
            rec = ag.run_command("전부 왼쪽에", stereo=False)
            check("남은 물체 없음 → 거부", rec["plan"]["status"] == "refuse" and "옮길 물체가 없" in rec["sentence"], rec["sentence"])
        test_chat(ag, world)
        # 스테레오 계획 검사 (팔 안 움직임): 가짜 팔에서는 execute=False 라 None 이지만 경로 검사는 지난다
        hm = SB.scan(ag.run, world, dict(scfg, stereo=dict(scfg["stereo"], enabled=True)), log, execute=False)
        check("스테레오 스캔 계획 검사 통과 (가짜 팔, 이동 없음)", hm is None and any("계획 검사 통과" in l for l in logs))
    finally:
        ag.close()


def main():
    quick = "--quick" in sys.argv
    cfg = A.load_config()
    C.load_pick()
    C.apply_config(cfg)
    test_rules()
    test_validator()
    test_scene(cfg)
    test_walls(cfg)
    test_heights(cfg)
    test_grip(cfg)
    test_llm(cfg)
    test_cell_move(cfg)
    test_relocate(cfg)
    test_drop_retry(cfg)
    test_grip_check(cfg)
    test_arm_corr(cfg)
    test_voice()
    test_sim_agent(cfg, quick)
    print("\n%d/%d 통과" % (N_OK, N_ALL))
    return 0 if N_OK == N_ALL else 1


if __name__ == "__main__":
    sys.exit(main())
