# -*- coding: utf-8 -*-
"""③ VALIDATE 의 1·2겹: 형식·의미 (VLA_pipeline_v2.md 4장). 물리 검사(경로·간섭·상자 자리)는 agent.py 의 pick 계획에서 한다.

validate(plan, scene, command=None) → (정리한 plan, None) 또는 (None, 오류 문장).
clarify/refuse 는 형식만 통과하면 그대로 돌려준다.
"""
import re
import planner as PL

BOXES = PL.BOXES
SKILLS = PL.SKILLS
MAX_STEPS = PL.MAX_STEPS


def _text(v, limit=300):
    return isinstance(v, str) and 0 < len(v.strip()) <= limit


def validate(plan, scene, command=None):
    if not isinstance(plan, dict):
        return None, "계획이 JSON 객체가 아님"
    status = plan.get("status")
    if status not in ("ok", "clarify", "refuse", "info"):
        return None, "status 가 ok/clarify/refuse/info 가 아님: %r" % (status,)
    und = plan.get("understanding")
    und = und.strip() if _text(und) else ""                  # 이해한 내용 (대화 칸 표시용, 없어도 됨)
    if status == "clarify":
        if not _text(plan.get("question")):
            return None, "clarify 인데 question 이 없음"
        out = {"status": "clarify", "steps": [], "question": plan["question"].strip(), "understanding": und}
        opts = [str(o).strip() for o in (plan.get("options") or []) if isinstance(o, (str, int, float)) and str(o).strip()] if isinstance(plan.get("options"), list) else []
        if opts:
            out["options"] = opts[:6]                     # 되묻기 답 후보 (planner.clarify_options)
        return out, None
    if status == "info":                                      # 장면을 묻는 말에 대한 답 (규칙 파서). 팔은 움직이지 않는다
        if not _text(plan.get("report")):
            return None, "info 인데 report 가 없음"
        return {"status": "info", "steps": [], "report": plan["report"].strip(), "understanding": und}, None
    if status == "refuse":
        if not _text(plan.get("reason")):
            return None, "refuse 인데 reason 이 없음"
        return {"status": "refuse", "steps": [], "reason": plan["reason"].strip(), "understanding": und}, None
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        return None, "ok 인데 steps 가 비어 있음"
    if len([s for s in steps if not (isinstance(s, dict) and s.get("temp"))]) > MAX_STEPS:    # 임시로 치우는 단계는 상한에 넣지 않는다
        return None, "단계가 %d개로 상한 %d 초과" % (len(steps), MAX_STEPS)
    ids = {o["id"]: o for o in scene["objects"]}
    where = {o["id"]: (o.get("cell") or "").upper() for o in scene["objects"] if o.get("cell")}   # 칸 점유 (옮기면 갱신)
    out, used = [], set()
    i = 0
    while i < len(steps):
        s = steps[i]
        if not isinstance(s, dict) or s.get("skill") not in SKILLS:
            return None, "%d번째 단계의 skill 이 pick/place/go_home 이 아님: %r" % (i + 1, s)
        if s["skill"] == "go_home":
            out.append({"skill": "go_home"})
            i += 1
            continue
        if s["skill"] == "place":
            return None, "%d번째 단계: pick 없이 place" % (i + 1)
        oid = s.get("object_id")
        if oid not in ids:
            return None, "%d번째 단계: 장면에 없는 물체 id %r" % (i + 1, oid)
        if oid in used and not s.get("temp"):
            return None, "%d번째 단계: 물체 %s 를 두 번 옮김" % (i + 1, oid)
        if i + 1 >= len(steps) or not isinstance(steps[i + 1], dict) or steps[i + 1].get("skill") != "place":
            return None, "%d번째 단계: pick 뒤에 place 가 없음" % (i + 1)
        box, cell, at = steps[i + 1].get("box"), steps[i + 1].get("cell"), steps[i + 1].get("at")
        temp = bool(s.get("temp") or steps[i + 1].get("temp"))
        if box is None and cell is None and at is not None:  # 원래 자리로 복귀 (임시로 치운 물체, agent.add_relocations)
            if not (isinstance(at, (list, tuple)) and len(at) == 2 and all(isinstance(v, (int, float)) for v in at)):
                return None, "%d번째 단계: at 이 [X, Y] 가 아님: %r" % (i + 2, at)
            used.add(oid)
            where.pop(oid, None)
            out.append({"skill": "pick", "object_id": oid, "temp": True})
            out.append({"skill": "place", "at": [float(at[0]), float(at[1])], "temp": True})
            i += 2
            continue
        if box is None and cell is not None:                 # 칸으로 옮기기 (2026-12-07)
            cell = str(cell).strip().upper()
            if not re.match(r"^P[1-6]$", cell):
                return None, "%d번째 단계: cell 이 P1~P6 이 아님: %r" % (i + 2, cell)
            if where.get(oid) == cell:
                return None, "%s 는 이미 %s 칸에 있음" % (oid, cell)
            occ = [k for k, c in where.items() if c == cell and k != oid]
            if occ:
                return None, "%s 칸에 %s 가 있어 놓을 수 없음" % (cell, ", ".join(occ))
        elif box not in BOXES:
            return None, "%d번째 단계: box 가 left/right 가 아님: %r" % (i + 2, box)
        if not ids[oid].get("reachable", True):
            return None, "%s 는 팔이 닿지 않는 자리에 있음" % oid
        used.add(oid)
        out.append(dict({"skill": "pick", "object_id": oid}, **({"temp": True} if temp else {})))
        if box is None:
            where[oid] = cell
            out.append(dict({"skill": "place", "cell": cell}, **({"temp": True} if temp else {})))
        else:
            where.pop(oid, None)
            out.append({"skill": "place", "box": box})
        i += 2
    if command:
        allowed = PL.mentioned_ids(command, scene)
        if allowed is not None:
            temps = set(s.get("object_id") for s in steps if isinstance(s, dict) and s.get("temp") and s.get("object_id"))
            extra = sorted(used - allowed - temps)
            if extra:
                return None, "명령이 지목하지 않은 물체를 옮기려 함: %s" % ", ".join(extra)
    rep = plan.get("report")
    return {"status": "ok", "steps": out, "report": rep.strip() if _text(rep) else "", "understanding": und, "ordered": bool(plan.get("ordered"))}, None


def pairs(plan):
    """ok 계획의 steps → [(object_id, box)] (go_home 은 (None, None))"""
    out, i = [], 0
    steps = plan["steps"]
    while i < len(steps):
        if steps[i]["skill"] == "go_home":
            out.append((None, None))
            i += 1
        else:
            p = steps[i + 1]
            dest = p.get("box") or p.get("cell") or (("at:%.1f,%.1f" % tuple(p["at"])) if p.get("at") else None)
            out.append((steps[i]["object_id"], dest))
            i += 2
    return out
