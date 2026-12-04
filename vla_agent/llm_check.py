# -*- coding: utf-8 -*-
"""LLM 연결 점검: 지금 설정(환경 변수·agent_config.json)으로 어느 백엔드가 잡히는지 보고, 예열 호출과 시험 명령 몇 개의 응답 시간·계획 정확도를 잰다.
  python3 llm_check.py                 # 설정된 백엔드로
  python3 llm_check.py --ollama        # 로컬 Ollama 기본값(127.0.0.1:11435, qwen2.5:3b)으로 강제
  python3 llm_check.py --model qwen2.5:1.5b --url http://127.0.0.1:11434/v1/chat/completions
팔·카메라와 통신하지 않는다."""
from __future__ import print_function
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "l2_sort_v2"))
import agent as A        # noqa: E402
import planner as PL     # noqa: E402
import validator as VL   # noqa: E402

SCENE = {"boxes": ["left", "right"], "robot": {"gripper": "open", "holding": None}, "objects": [
    {"id": "battery_1", "class": "battery", "status": "normal", "height": 14, "reachable": True},
    {"id": "battery_2", "class": "battery", "status": "normal", "height": 14, "reachable": True},
    {"id": "vita500_1", "class": "vita500", "status": "defect", "defect": "defect_cap", "defect_ko": "뚜껑 없음", "height": 141, "reachable": True},
    {"id": "paper_cup_1", "class": "paper_cup", "status": "normal", "height": 71, "reachable": True},
    {"id": "wood_cube_1", "class": "wood_cube", "status": "normal", "height": 30, "reachable": True}]}
SCENE["summary"] = PL.summary(SCENE["objects"])
CASES = [("건전지 2개를 왼쪽 상자에 넣어", [("battery_1", "left"), ("battery_2", "left")]),
         ("뚜껑 없는 병을 왼쪽에 버리고 컵은 오른쪽에", [("vita500_1", "left"), ("paper_cup_1", "right")]),
         ("큐브 먼저 오른쪽에 넣고 그다음 건전지 하나만 왼쪽에", [("wood_cube_1", "right"), ("battery_1", "left")]),
         ("지우개를 왼쪽에 넣어", "refuse"),
         ("공을 치워", "refuse"),
         ("건전지를 치워", "clarify")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ollama", action="store_true", help="127.0.0.1:11435 의 qwen2.5:3b (팀 규약: Windows Ollama 를 SSH 터널로)")
    p.add_argument("--url", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--timeout", type=float, default=None)
    p.add_argument("--rounds", type=int, default=1, help="같은 명령을 몇 번 (2 이상이면 캐시된 뒤 시간도 본다)")
    a = p.parse_args()
    cfg = A.load_config()
    l = cfg["llm"]
    if a.ollama:
        l.update(backend="openai", url=PL.OLLAMA_URL, model=PL.OLLAMA_MODEL)
    if a.url:
        l["url"], l["backend"] = a.url, "openai"
    if a.model:
        l["model"] = a.model
    if a.timeout:
        l["timeout_s"] = a.timeout
    b = PL.backend(cfg)
    if b is None:
        print("LLM 미설정: ANTHROPIC_API_KEY 또는 DOFBOT_LLM_URL(+DOFBOT_LLM_MODEL) 을 넣거나 --ollama 로 실행하세요. 지금은 규칙 파서만 씁니다.")
        return 1
    print("백엔드 %s  주소 %s  모델 %s  timeout %.0f초" % (b["kind"], b["url"], b["model"], float(b.get("timeout") or l.get("timeout_s") or 3)))
    ok, dt = PL.warmup(cfg, print)
    if not ok:
        print("예열 실패. 주소·모델·서버(ollama serve / SSH 터널)를 확인하세요.")
        return 1
    good, n = 0, 0
    for r in range(a.rounds):
        for text, want in CASES:
            out, info = PL.plan(text, SCENE, cfg)
            plan, err = VL.validate(out, SCENE, text)
            got = err or (plan["status"] if plan["status"] != "ok" else VL.pairs(plan))
            hit = (got == want)
            n += 1
            good += hit
            print("%s %4.1f초 %-6s %s -> %s" % ("O" if hit else "X", info["latency_s"], info["source"], text, got if hit else "%s (기대 %s)" % (got, want)))
            if info["error"]:
                print("    오류: %s" % info["error"])
    print("정확도 %d/%d" % (good, n))
    return 0 if good == n else 2


if __name__ == "__main__":
    sys.exit(main())
