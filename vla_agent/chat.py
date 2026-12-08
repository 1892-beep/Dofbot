# -*- coding: utf-8 -*-
"""대화형 명령 (2026-12-06). 사용자 글 하나마다 Agent.prepare 로 관측·계획·검증을 하고, 결과를 사람 말로 돌려준다.

- ok      : "이해한 내용 + 계획(단계 목록)" 을 말하고 구동(Agent.finish). confirm=True 면 "실행할까요?" 로 묻고 다음 글이 '네' 일 때 구동한다.
- clarify : 이해한 내용과 질문을 말하고 대화를 열어 둔다. 다음 글은 그 질문의 답으로 보아 앞 명령과 함께 계획한다
            (LLM 에는 앞 turn 을 history 로, 규칙 파서에는 앞 명령 + 답을 이은 글로).
- refuse  : 이유를 말하고 대화를 닫는다.
화면·CLI 와 무관하다. 말은 ChatSession.say 콜백(역할, 글)으로 나가고, Agent.emit("chat", ...) 으로도 알린다.
Python 3.6.
"""
from __future__ import print_function
import re

import planner as PL

YES_WORDS = ["네", "예", "응", "어", "그래", "좋아", "진행", "실행", "시작", "해줘", "해 줘", "해라", "하자", "고", "ok", "okay", "yes", "y", "ㅇㅇ", "ㅇ", "맞아", "맞습니다", "그렇게"]
NO_WORDS = ["아니", "취소", "하지 마", "하지마", "그만", "안 해", "안해", "말아", "no", "n", "ㄴㄴ", "ㄴ", "멈춰", "됐어", "됐다"]
MAX_TURNS = 4            # 되묻기를 이만큼 이어도 계획이 안 나오면 대화를 닫는다


def is_yes(text):
    t = text.strip().lower().rstrip("!.。~")
    if any(w in t for w in NO_WORDS):
        return False
    return any(t == w or t.startswith(w) for w in YES_WORDS)


def is_no(text):
    t = text.strip().lower().rstrip("!.。~")
    return any(t == w or t.startswith(w) for w in NO_WORDS)


def step_lines(plan, scene):
    """ok 계획의 단계를 사람 말 목록으로: '1. 건전지_1 (P2) → 왼쪽 상자'"""
    names = {o["id"]: o for o in (scene or {}).get("objects", [])}
    out, n, i = [], 0, 0
    steps = plan.get("steps") or []
    while i < len(steps):
        n += 1
        s = steps[i]
        if s["skill"] == "go_home":
            out.append("%d. 기본 자세로" % n)
            i += 1
            continue
        o = names.get(s.get("object_id"), {})
        name = PL.KO_NAME.get(o.get("class"), o.get("class") or s.get("object_id"))
        if o.get("defect"):
            name += "(%s)" % PL.DEFECT_KO.get(o["defect"], o["defect"])
        cell = (" · %s" % o["cell"]) if o.get("cell") else ""
        p = steps[i + 1] if i + 1 < len(steps) else {}
        dest = p.get("box") or p.get("cell") or (("at:%.1f,%.1f" % tuple(p["at"])) if p.get("at") else None)
        tag = ("(되돌림) " if p.get("at") else "(잠시 치움) ") if (s.get("temp") or p.get("temp")) else ""
        out.append("%d. %s%s [%s%s] → %s" % (n, tag, name, s.get("object_id"), cell, PL.dest_ko(dest)))
        i += 2
    return out


def describe(plan, scene, phys=None, confirm=False):
    """계획 → 보조자가 할 말 (여러 줄 한 덩어리)."""
    und = (plan.get("understanding") or "").strip()
    lines = []
    if plan["status"] == "clarify":
        if und:
            lines.append("이해한 내용: %s" % und)
        lines.append("질문: %s" % plan["question"])
        return "\n".join(lines)
    if plan["status"] == "refuse":
        if und:
            lines.append("이해한 내용: %s" % und)
        lines.append("할 수 없습니다: %s" % plan["reason"])
        return "\n".join(lines)
    if plan["status"] == "info":
        return plan["report"]
    lines.append("이해한 내용: %s" % (und or plan.get("report") or "명령대로 옮깁니다"))
    lines.append("계획:")
    lines.extend("  " + l for l in step_lines(plan, scene))
    skipped = [(oid, why) for oid, (spec, p, why) in (phys or {}).items() if p is None]
    names = dict((o["id"], PL.KO_NAME.get(o["class"], o["class"])) for o in (scene or {}).get("objects", []))
    for oid, why in skipped:                                 # 집을 수 없는 물체는 미리 알리고 나머지만 한다 (2026-12-08 사용자 요청)
        lines.append("  제외(집을 수 없음): %s - %s" % (names.get(oid, oid), why))
    if skipped and len(skipped) < len([s for s in plan["steps"] if s.get("skill") == "pick" and not s.get("temp")]):
        lines.append("  → 제외한 물체는 두고 나머지만 옮깁니다.")
    lines.append("실행할까요? (네 / 아니오)" if confirm else "실행합니다.")
    return "\n".join(lines)


class ChatSession(object):
    """한 대화. handle(text, stereo) 를 작업 스레드에서 부른다.
    say(role, text): role 은 "user" / "assistant" / "system". state: "idle" / "clarify"(답 기다림) / "confirm"(실행 확인 기다림)."""

    def __init__(self, agent, say=None, confirm=False):
        self.ag = agent
        self.say_cb = say or (lambda role, text: None)
        self.confirm = confirm
        self.turns = []                 # 열린 대화의 앞 turn: [(사용자 글, 응답 dict)]
        self.state = "idle"
        self.pending = None             # confirm 상태에서 기다리는 (rec, plan, phys)
        self.log = []                   # 전체 대화 기록 [(role, text)]

    def say(self, role, text, options=None):
        """options: 되묻기 답 후보 (화면은 단추로 보이고, 콘솔은 글로 붙인다)"""
        self.log.append((role, text))
        self.say_cb(role, text + (("\n답 후보: " + " / ".join(options)) if options else ""))
        try:
            self.ag.emit("chat", dict(role=role, text=text, options=list(options or [])))
        except Exception:
            pass

    def reset(self, quiet=False):
        self.turns, self.state, self.pending = [], "idle", None
        if not quiet:
            self.say("system", "대화를 새로 시작합니다.")

    def rules_command(self, text):
        """규칙 파서용: 앞 명령들과 이번 답을 한 글로 합친다 (planner.combine_answer: 상자만 답하면 뒤에 잇고, 대상·개수만 답하면 앞 명령의 칸·상자를 물려받는다)."""
        cmd = ""
        for u, _ in self.turns:
            cmd = PL.combine_answer(cmd, u) if cmd else u
        return PL.combine_answer(cmd, text) if cmd else text

    def handle(self, text, stereo=None):
        """사용자 글 하나를 처리한다. 반환: 기록 dict(명령을 처리했을 때) 또는 None."""
        text = (text or "").strip()
        if not text:
            return None
        self.say("user", text)
        if self.state == "confirm" and self.pending is not None:
            rec, plan, phys = self.pending
            if is_yes(text):
                self.pending, self.state = None, "idle"
                self.say("assistant", "실행합니다.")
                rec = self.ag.finish(rec, plan, phys)
                self.say("assistant", (rec["sentence"] or "") + took(rec))
                return rec
            if is_no(text):
                self.pending, self.state = None, "idle"
                rec = self.ag.cancel(rec, plan)
                self.say("assistant", "취소했습니다. 팔은 움직이지 않았습니다.")
                return rec
            # 네/아니오가 아니면 새 명령으로 본다
            self.ag.cancel(rec, plan, "다른 명령이 들어와 취소")
            self.pending, self.state = None, "idle"
            self.say("system", "앞 계획은 취소하고 새 명령으로 봅니다.")
        if self.state == "clarify" and is_no(text):
            self.say("assistant", "알겠습니다. 앞 명령은 취소합니다.")
            self.reset(quiet=True)
            return None
        if self.state == "idle" and len(text) <= 6 and (is_no(text) or is_yes(text)):
            self.say("assistant", "진행 중인 계획이 없습니다. 무엇을 어느 상자에 옮길지 말해 주세요.")
            return None
        history = list(self.turns) if self.state == "clarify" else []
        if PL.is_question(text):                             # "뭐가 있어?" 는 열린 대화와 무관하게 장면을 답한다
            history = []
        rules_cmd = self.rules_command(text) if history else None
        rec, plan, phys = self.ag.prepare(text, stereo, history=history or None, rules_command=rules_cmd)
        if plan is None:                                     # 관측·계획 중 정지·오류
            rec = self.ag.finish(rec, None, {})
            self.say("assistant", rec["sentence"] or "중단됐습니다.")
            self.reset(quiet=True)
            return rec
        raw = rec.get("raw_plan") or plan
        if plan["status"] == "clarify":
            self.turns.append((text, raw))
            self.say("assistant", describe(plan, self.ag.scene), options=plan.get("options"))
            rec = self.ag.finish(rec, plan, {})
            if len(self.turns) >= MAX_TURNS:
                self.say("system", "되묻기가 %d번 이어져 대화를 닫습니다. 명령을 처음부터 다시 말해 주세요." % MAX_TURNS)
                self.reset(quiet=True)
            else:
                self.state = "clarify"
            return rec
        if plan["status"] in ("refuse", "info"):            # info: 장면 질문의 답. 열린 대화는 유지한다
            self.say("assistant", describe(plan, self.ag.scene))
            rec = self.ag.finish(rec, plan, {})
            if plan["status"] == "refuse":
                self.reset(quiet=True)
            return rec
        self.say("assistant", describe(plan, self.ag.scene, phys, confirm=self.confirm))
        self.turns = []
        if self.confirm:
            self.state, self.pending = "confirm", (rec, plan, phys)
            return None
        self.state = "idle"
        rec = self.ag.finish(rec, plan, phys)
        self.say("assistant", (rec["sentence"] or "") + took(rec))
        return rec


_WS = re.compile(r"\s+")


def took(rec):
    """결과 문장 뒤에 붙일 소요 시간: 실행까지 한 명령이면 " (총 99초: 관측 2 · 계획 2 · 실행 95)", 아니면 "" (2026-12-08)."""
    lat = (rec or {}).get("latency_s") or {}
    if "execute" not in lat:
        return ""
    parts = [(k, lat[k]) for k in ("observe", "plan", "execute") if k in lat]
    total = lat.get("total") or sum(v for _, v in parts)
    ko = {"observe": "관측", "plan": "계획", "execute": "실행"}
    return " (총 %.0f초: %s)" % (total, " · ".join("%s %.0f" % (ko[k], v) for k, v in parts))


def one_line(text, limit=120):
    t = _WS.sub(" ", text or "").strip()
    return t if len(t) <= limit else t[:limit - 1] + "…"
