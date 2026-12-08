# -*- coding: utf-8 -*-
"""② PLAN: 장면 JSON + 한국어 명령 → {"status", "steps", "question", "reason", "report"} (VLA_pipeline_v2.md 3장).

LLM 은 좌표·관절각을 다루지 않고 물체 id 와 상자(left/right)만 정한다. 스킬은 pick / place / go_home 셋.
- scene_from_items(items, cfg): sort_core.analyse 의 물체 목록 → LLM 입력 장면 JSON (같은 클래스는 _1, _2 로 id).
- LLM 호출: OpenAI 호환 chat/completions (팀 규약: 환경 변수 DOFBOT_LLM_URL, DOFBOT_LLM_MODEL, DOFBOT_LLM_KEY).
  cfg["llm"] 의 url/model 이 있으면 그것이 우선. 응답이 timeout_s 를 넘거나 실패하면 규칙 기반 파서(RulePlanner)로 넘어간다.
- RulePlanner: 안내문 L3 문형(별칭·개수·순서·조건)을 규칙으로 읽는 대체 경로. LLM 없이도 동작한다.
- mentioned_ids(text, scene): 명령이 지목한 물체 집합 (validator 의 '엉뚱한 물체' 검사용).
- 대화(2026-12-06): plan(..., history=[(사용자 글, 응답 dict), ...]) 로 앞선 되묻기·답을 LLM 에 그대로 넘기고, 규칙 파서는 rules_command(앞 명령 + 답을 이은 글)로 읽는다.
  출력에 "understanding"(명령을 이해한 내용 한 문장)이 있어 화면의 대화 칸에 보인다. 칸 이름 P1~P6 (cfg["cells"]) 으로도 물체를 지목할 수 있다.
Python 3.6.
"""
from __future__ import print_function
import json
import os
import re
import time

try:
    from urllib import request as _urlreq, error as _urlerr, parse as _urlparse
except ImportError:                      # pragma: no cover
    _urlreq = None

BOXES = ("left", "right")
SKILLS = ("pick", "place", "go_home")
MAX_STEPS = 12            # pick+place 쌍 6개 (2026-12-07, 4개→6개)

KO_NAME = {"battery": "건전지", "wood_cube": "원목큐브", "eraser": "지우개", "vita500": "비타500",
           "pingpong_ball": "탁구공", "paper_cup": "종이컵"}
DEFECT_KO = {"defect_cap": "뚜껑 없음", "defect_label": "라벨 손상", "defect_dent": "찌그러진 공", "defect_stain": "얼룩 큐브",
             "defect_crush": "찌그러진 컵"}
DEFECT_BASE = {"defect_cap": "vita500", "defect_label": "vita500", "defect_dent": "pingpong_ball",
               "defect_stain": "wood_cube", "defect_crush": "paper_cup"}

# 별칭표 (안내문 공개 범위 1). 긴 낱말을 먼저 본다.
ALIAS_CLASS = [
    ("aa 건전지", "battery"), ("aa건전지", "battery"), ("건전지", "battery"), ("배터리", "battery"), ("밧데리", "battery"), ("battery", "battery"),
    ("원목 큐브", "wood_cube"), ("원목큐브", "wood_cube"), ("나무 블록", "wood_cube"), ("나무블록", "wood_cube"), ("나무 큐브", "wood_cube"),
    ("원목", "wood_cube"), ("큐브", "wood_cube"), ("블록", "wood_cube"), ("cube", "wood_cube"),
    ("비타500", "vita500"), ("비타 500", "vita500"), ("비타민 음료", "vita500"), ("비타민음료", "vita500"), ("비타민", "vita500"),
    ("음료", "vita500"), ("병", "vita500"), ("vita", "vita500"),
    ("탁구공", "pingpong_ball"), ("핑퐁공", "pingpong_ball"), ("핑퐁", "pingpong_ball"), ("공", "pingpong_ball"), ("ball", "pingpong_ball"),
    ("종이컵", "paper_cup"), ("종이 컵", "paper_cup"), ("컵", "paper_cup"), ("cup", "paper_cup"),
    ("지우개", "eraser"), ("eraser", "eraser"),
]
ALIAS_DEFECT = [("뚜껑 없는", "defect_cap"), ("뚜껑없는", "defect_cap"), ("뚜껑이 없는", "defect_cap"), ("뚜껑 열린", "defect_cap"),
                ("라벨 손상", "defect_label"), ("라벨이 손상", "defect_label"), ("라벨 찢", "defect_label"), ("라벨", "defect_label"),
                ("찌그러진 공", "defect_dent"), ("찌그러진 탁구공", "defect_dent"), ("찌그러진 컵", "defect_crush"), ("구겨진 컵", "defect_crush"),
                ("찌그러진 종이컵", "defect_crush"), ("구겨진 종이컵", "defect_crush"), ("찌그러진", None), ("구겨진", None),
                ("얼룩 묻은", "defect_stain"), ("얼룩", "defect_stain")]
STATUS_WORDS = [("정상품", "normal"), ("정상 제품", "normal"), ("정상", "normal"), ("양품", "normal"), ("멀쩡한", "normal"),
                ("불량품", "defect"), ("불량 제품", "defect"), ("불량", "defect"), ("결함품", "defect"), ("결함", "defect"), ("하자", "defect")]
BOX_WORDS = [("왼쪽", "left"), ("왼편", "left"), ("좌측", "left"), ("왼", "left"), ("left", "left"),
             ("오른쪽", "right"), ("오른편", "right"), ("우측", "right"), ("오른", "right"), ("right", "right")]
BOX_NOUNS = ["상자", "박스", "통", "바구니", "칸", "쪽", "편", "box"]
# "오른쪽 말고 왼쪽에" 처럼 상자 하나를 부정하는 말: 부정한 상자는 지운다
BOX_NEG_RE = re.compile(r"(왼쪽|왼편|좌측|오른쪽|오른편|우측)\s*(?:상자|박스|통|바구니)?\s*(?:에|으로|로|은|는|이|가)?\s*(?:말고|빼고|아니고|아니라|이\s*아니라|가\s*아니라|이\s*아닌|이\s*아니고)")
PRONOUN_WORDS = ["그거", "그것", "이거", "이것", "저거", "저것", "요거", "그 물체", "그 물건", "이 물체", "그걸", "이걸", "저걸", "얘", "걔"]
# 장면을 묻는 말 (옮기라는 말이 아님) → status "info" 로 장면 요약을 돌려준다
QUESTION_RE = re.compile(r"(뭐가\s*있|무엇이\s*있|뭐\s*있|뭐뭐|몇\s*개|보여\s*줘|보여줘|알려|목록|상태\s*(알|말|좀|보)|어떤\s*물체|무슨\s*물체|무엇무엇|뭐야|뭐니|뭐냐|있어\s*\?|있나|있니|있습니까|있나요|있어요\s*\?)")
ORDER_SPLIT = ["먼저", "그다음에", "그 다음에", "그다음", "그 다음", "다음에", "다음으로", "그리고 나서", "그런 다음", "그리고", "마지막으로", "마지막에", "마지막엔",
               "그 후에", "그후에", "이어서", ",", ".", "。", "/", ";", "줘 ", "주세요 ", "주라 "]
NUM_WORDS = {"한": 1, "하나": 1, "한개": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4, "다섯": 5, "여섯": 6}
ALL_WORDS = ["전부", "모두", "모든", "다 ", "다,", "싹", "전체", "다른 것도", "다른것도", "통째로", "몽땅", "죄다"]
REST_WORDS = ["나머지", "남은", "남아 있는", "남아있는", "그 밖의", "그밖의", "그 밖에", "그밖에", "그 외의", "그 외", "그외", "다른 것들", "다른 것은", "다른 건", "다른 거"]
# "나머지는 그대로 둬": 그 절의 대상은 옮기지 않는다 (2026-12-08, 안내문 R4 예시 4)
KEEP_RE = re.compile(r"(그대로|가만히|놔\s*둬|놔둬|놓아\s*둬|두어라|냅둬|내버려|건드리지|손대지|손\s*대지)")
ONLY_WORDS = ["하나만", "한 개만", "한개만", "1개만"]
EXCLUDE_WORDS = ["빼고", "제외하고", "제외한", "말고", "빼놓고", "제외"]
MOVE_WORDS = ["넣어", "넣고", "옮겨", "옮기", "놓아", "놓고", "놔", "치워", "치우", "정리", "버려", "버리", "모아", "모으", "분류", "담아", "담고", "보내", "이동",
              "집어", "주워", "가져", "가져다", "두고", "둬", "두어", "처리", "꺼내", "빼서", "빼내", "넣", "옮", "놓", "집"]
CONJ_WORDS = ["와", "과", "랑", "이랑", "하고", "및", "또", "그리고", "도"]
# 규칙 파서가 '안다' 고 보는 그 밖의 낱말 (뜻을 바꾸지 않는 조사·높임·채움말). sure() 가 남은 글을 셀 때 지운다
FILLER_WORDS = ["아니라", "아니고", "아닌", "아니면", "작업대", "매트", "테이블", "책상", "위에 있는", "위에", "있는", "있으면", "있다면", "보이면", "없으면", "없다면", "안 보이면", "안보이면", "거를", "거는", "것을", "것은", "것들", "것", "거", "걸", "건",
                "물체", "물건", "제품", "애들", "녀석", "놈", "개", "병", "잔", "장", "마리",
                "해 주세요", "해주세요", "해 줘", "해줘", "해 줄래", "해줄래", "해 볼래", "해볼래", "해라", "하자", "할래", "하세요", "하라", "해", "주세요", "줘", "줄래", "주라",
                "좀", "제발", "빨리", "천천히", "조심해서", "조심히", "살짝", "그냥", "일단", "우선", "지금", "이번엔", "이번에는", "이제", "다시", "또",
                "순서대로", "차례로", "차례대로", "한 번에", "한번에", "각각", "따로", "함께", "같이", "전체적으로", "모두", "다 ", "다", "그 ", "이 ", "저 ",
                "쪽으로", "쪽에", "에다가", "에다", "으로", "에는", "에서", "에게", "로", "에", "을", "를", "은", "는", "이", "가", "의", "만", "도", "까지", "부터", "처럼",
                "요", "네", "아", "어", "음", "응", "ㅇㅇ", "ok", "yes", "please"]
# 위치·비교 표현: 규칙 파서는 못 다루므로 보이면 LLM 에 묻는다
UNSURE_RE = re.compile(r"(뒤|앞|옆|아래|밑|사이|근처|가장|제일|큰\s|작은|가까|멀리|먼\s|높은|낮은|긴\s|짧은|비슷|같은 것|똑같)")
JOSA_RE = re.compile(r"(?<=[가-힣0-9a-z])(이랑|으로|에다가|에다|에서|에는|에게|까지|부터|처럼|들|을|를|은|는|이|가|의|만|도|에|로|와|과|랑|야|요)(?=\s|$|[,.!?])")
HOME_WORDS = ["기본 자세", "원위치", "홈으로", "관측 자세", "집으로"]
ABSENT_RE = re.compile(r"^\s*(.+?)(?:이|가|은|는)?\s*(?:없으면|없다면|안\s*보이면)\s*,?\s*")   # "큐브가 없으면 공을 오른쪽에" (조건 절은 앞에 온다)
CELL_RE = re.compile(r"(?<![a-z])p\s*-?\s*([1-9])(?![0-9])|([1-9])\s*번\s*(?:칸|구역|자리)")   # "P3", "p 3", "3번 칸"
# 목적지로 쓰인 칸 (2026-12-07 '칸으로 옮기기'): "P4 로", "P4 에 놓아", "3번 칸에". "P3 에 있는 거"(에 + 있/놓/둔), "P2 에서"(출발) 는 목적지가 아니다
DEST_CELL_RE = re.compile(r"((?<![a-z])p\s*-?\s*([1-9])(?![0-9])|([1-9])\s*번\s*(?:칸|구역|자리))\s*(?:칸|자리|구역)?\s*(?:으로|로|에다가|에다|에는|에)(?!서|\s*(?:있|놓여|놓인|둔|뭐|무엇|몇|보이|어떤))")


def is_cell(dest):
    return bool(dest) and str(dest)[:1] in ("P", "p") and dest not in BOXES


def dest_ko(dest):
    """목적지 이름: left → 왼쪽 상자, right → 오른쪽 상자, P4 → P4 칸, at:X,Y → 원래 자리"""
    if dest == "left":
        return "왼쪽 상자"
    if dest == "right":
        return "오른쪽 상자"
    if str(dest).startswith("at:"):
        x, y = parse_at(dest)
        return "원래 자리 (X %.0f, Y %.0f)" % (x, y)
    if dest == "PL":
        return "작업 영역 왼쪽 바깥"
    if dest == "PR":
        return "작업 영역 오른쪽 바깥"
    return "%s 칸" % dest


def parse_at(dest):
    """"at:X,Y" → (X, Y) 매트 mm. 아니면 None"""
    try:
        if str(dest).startswith("at:"):
            x, y = str(dest)[3:].split(",")
            return float(x), float(y)
    except ValueError:
        pass
    return None


def place_step(dest):
    return {"skill": "place", "cell": dest} if is_cell(dest) else {"skill": "place", "box": dest}


def josa(word, with_batchim, without):
    """받침에 따라 조사를 고른다: josa("큐브", "을", "를") -> "큐브를" """
    w = word.rstrip(")")
    ch = w[-1] if w else ""
    if "가" <= ch <= "힣":
        return word + (with_batchim if (ord(ch) - 0xAC00) % 28 else without)
    if ch.isdigit():                                          # 비타500 → 오 → 받침 없음
        return word + (with_batchim if ch in "01367" else without)
    return word + with_batchim + "(" + without + ")"


# ------------------------------------------------------------------ 장면 JSON
def scene_from_items(items, cfg=None, robot=None):
    """sort_core.analyse 결과 → LLM 입력 장면. 같은 클래스는 _1, _2 … (매트 Y 가 큰 순서, 즉 화면 위부터). items 에 it["id"] 를 붙인다."""
    cells = {k: v for k, v in ((cfg or {}).get("cells") or {}).items() if not k.startswith("_")}
    groups = {}
    objs = []
    real = [it for it in items if it.get("cls") not in ("obstacle", "box_wall") and it.get("mat") is not None]
    for it in sorted(real, key=lambda i: (i["base"] or i["cls"], -i["mat"][1], i["mat"][0])):
        base = it["base"] or it["cls"]
        groups[base] = groups.get(base, 0) + 1
        oid = "%s_%d" % (base, groups[base])
        it["id"] = oid
        o = {"id": oid, "class": base, "status": it["status"],
             "mat": [int(round(it["mat"][0])), int(round(it["mat"][1]))], "height": int(round(it.get("h") or 0)),
             "reachable": bool(it.get("ok")) or bool(it.get("gp"))}
        if it["status"] == "defect":
            o["defect"] = it["cls"]
            o["defect_ko"] = DEFECT_KO.get(it["cls"], it["cls"])
        if it.get("lying"):
            o["lying"] = True
        if it.get("cap_unknown"):
            o["uncertain"] = "뚜껑 판정 보류"
        c = cell_of(cells, it["mat"])
        if c:
            o["cell"] = c
            it["cell"] = c                               # 화면 표시용 (agent_ui 미리보기 글씨)
        objs.append(o)
    return {"boxes": list(BOXES), "robot": robot or {"gripper": "open", "holding": None}, "objects": objs, "summary": summary(objs)}


def cell_of(cells, mat):
    for name, (x0, y0, x1, y1) in sorted(cells.items()):
        if x0 <= mat[0] <= x1 and y0 <= mat[1] <= y1:
            return name
    return None


def summary(objs):
    parts = []
    by = {}
    for o in objs:
        key = (o["class"], o.get("defect"))
        by.setdefault(key, []).append(o)
    for (cls, d), lst in sorted(by.items(), key=lambda kv: kv[0][0]):
        name = KO_NAME.get(cls, cls)
        if d:
            name = "%s(%s)" % (name, DEFECT_KO.get(d, d))
        where = ", ".join(o.get("cell") or o["id"] for o in lst)
        parts.append("%s %d개(%s)" % (name, len(lst), where))
    return ", ".join(parts) if parts else "물체 없음"


# ------------------------------------------------------------------ 프롬프트
SYSTEM = """너는 DOFBOT 로봇팔 분류 작업의 계획기다. 한국어 명령과 장면(objects)을 받아 JSON 하나만 출력한다.
좌표·관절·코드는 절대 출력하지 않는다. 물체는 장면의 id 로만 지시한다.

별칭: 건전지·배터리·AA 건전지→battery, 원목큐브·큐브·나무블록→wood_cube, 비타500·비타민음료·병→vita500,
탁구공·공→pingpong_ball, 종이컵·컵→paper_cup, 지우개→eraser.
불량품·결함·하자 = status "defect". 뚜껑 없는 병=defect_cap, 라벨 손상 병=defect_label, 찌그러진 공=defect_dent,
얼룩 큐브=defect_stain, 찌그러진/구겨진 컵=defect_crush. 정상·양품 = status "normal". 종류 낱말만 있으면 정상·불량 모두 해당한다.
상자: 왼쪽·좌측→"left", 오른쪽·우측→"right". 동작: 넣어·옮겨·놓아·치워·정리해·버려·모아·담아 = 모두 pick 뒤 place.
개수: 1개·2개·하나만(1개)·전부/모두(해당 전부)·나머지(아직 계획에 없는 전부). 개수를 말하지 않으면 해당 물체 전부.
순서: 먼저·그다음·마지막에 순서를 지키고, 그 외에는 명령에 적힌 순서대로 steps 를 만든다. 같은 말에 든 여러 물체는 가까운 줄(P1~P3, mat Y 가 작은 것)부터.
조건: "~가 있으면" 은 장면에 있을 때만, "~만" 은 그것만, "~만 빼고" 는 그것을 제외한다.
칸: 물체의 cell(P1~P6)은 작업대 칸 이름이다. "P3 의 물체"·"P1 에 있는 거" 처럼 칸을 말하면 그 칸의 물체를 고른다.
칸으로 옮기기: "P4 로 옮겨"·"3번 칸에 놓아" 처럼 칸이 목적지면 place 에 box 대신 "cell":"P4". 칸 하나에는 물체 하나만, 다른 물체가 있는 칸이나
이미 그 칸에 있는 물체는 refuse. 쌓기는 아직 못 한다.
대화: 앞선 응답이 clarify 였고 사용자가 답하면(예: "왼쪽") 원래 명령과 답을 합쳐 계획한다. 답이 여전히 모자라면 다시 clarify.

출력 스키마:
{"status": "ok"|"clarify"|"refuse",
 "understanding": "<명령을 어떻게 이해했는지 한 문장 (항상)>",
 "steps": [{"skill":"pick","object_id":"<id>"},{"skill":"place","box":"left"|"right"} 또는 {"skill":"place","cell":"P1".."P6"}, ...],
 "question": "<clarify 일 때 되묻는 한 문장>", "options": ["<clarify 일 때 사용자가 고를 수 있는 짧은 답 2~5개. 예: '왼쪽 상자에', '건전지'>"], "reason": "<refuse 일 때 이유 한 문장>",
 "report": "<ok 일 때 무엇을 어디로 옮기는지 한 문장>"}
규칙: pick 뒤에는 반드시 place. 한 물체는 한 번만. 단계는 12개 이하(물체 6개). 장면에 없는 물체나 모자라는 개수, 할 수 없는 동작(쌓기·던지기·상자 밖 위치 등)은
refuse 와 이유. 대상이나 상자가 빠졌거나 어느 것을 말하는지 확실하지 않으면 clarify 와 질문.
clarify 는 물체나 상자가 정말 빠졌을 때만: 물체 이름(별칭·"동그란 공"·"음료수 병" 같은 설명 포함)이 장면의 물체에 해당하고 상자나 칸이 적혀 있으면 되묻지 말고 ok.
장면에 없는 물체 이름(드라이버·가위 등)은 refuse "작업대에 X 가 없습니다". 던지기·굴리기·튕기기·쌓기는 refuse. 물체의 불량 여부는 묻지 않는다(장면의 status 그대로).
"X 는 그대로 두고/놔두고 나머지는 …" 은 X 를 빼고 나머지 전부. "X 가 있으면 A, 없으면 B" 는 장면에 X 가 있으면 A 만, 없으면 B 만.
"기본 자세로"·"원위치" 는 {"skill":"go_home"} 하나."""

FEWSHOT = [
    ("건전지 2개를 왼쪽 상자에 넣어",
     {"objects": [{"id": "battery_1", "class": "battery", "status": "normal"}, {"id": "battery_2", "class": "battery", "status": "normal"},
                  {"id": "paper_cup_1", "class": "paper_cup", "status": "normal"}]},
     {"status": "ok", "understanding": "건전지 2개를 왼쪽 상자에 넣는다", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "box": "left"},
                                {"skill": "pick", "object_id": "battery_2"}, {"skill": "place", "box": "left"}],
      "report": "건전지 2개를 왼쪽 상자에 옮깁니다"}),
    ("불량품은 전부 왼쪽에, 정상은 오른쪽에",
     {"objects": [{"id": "vita500_1", "class": "vita500", "status": "defect", "defect": "defect_cap"},
                  {"id": "wood_cube_1", "class": "wood_cube", "status": "normal"}]},
     {"status": "ok", "understanding": "불량품(뚜껑 없는 비타500)은 왼쪽, 정상품(원목큐브)은 오른쪽 상자에 넣는다", "steps": [{"skill": "pick", "object_id": "vita500_1"}, {"skill": "place", "box": "left"},
                                {"skill": "pick", "object_id": "wood_cube_1"}, {"skill": "place", "box": "right"}],
      "report": "뚜껑 없는 비타500을 왼쪽에, 원목큐브를 오른쪽에 옮깁니다"}),
    ("컵 먼저 오른쪽에 넣고 그다음 공을 왼쪽에",
     {"objects": [{"id": "pingpong_ball_1", "class": "pingpong_ball", "status": "normal"}, {"id": "paper_cup_1", "class": "paper_cup", "status": "normal"}]},
     {"status": "ok", "understanding": "종이컵을 먼저 오른쪽 상자에, 그다음 탁구공을 왼쪽 상자에 넣는다", "steps": [{"skill": "pick", "object_id": "paper_cup_1"}, {"skill": "place", "box": "right"},
                                {"skill": "pick", "object_id": "pingpong_ball_1"}, {"skill": "place", "box": "left"}],
      "report": "종이컵을 오른쪽에, 탁구공을 왼쪽에 옮깁니다"}),
    ("지우개를 치워",
     {"objects": [{"id": "eraser_1", "class": "eraser", "status": "normal"}]},
     {"status": "clarify", "understanding": "지우개를 치우라는 요청이지만 상자가 정해지지 않았다", "steps": [], "question": "지우개를 왼쪽 상자와 오른쪽 상자 중 어디에 넣을까요?"}),
    ("탁구공을 오른쪽에 넣어",
     {"objects": [{"id": "battery_1", "class": "battery", "status": "normal"}]},
     {"status": "refuse", "understanding": "탁구공을 오른쪽 상자에 넣는다", "steps": [], "reason": "작업대에 탁구공이 없습니다"}),
    ("큐브를 병 위에 쌓아",
     {"objects": [{"id": "wood_cube_1", "class": "wood_cube", "status": "normal"}, {"id": "vita500_1", "class": "vita500", "status": "normal"}]},
     {"status": "refuse", "understanding": "큐브를 병 위에 쌓는다", "steps": [], "reason": "쌓기는 할 수 없는 동작입니다. 왼쪽·오른쪽 상자에 넣는 것만 할 수 있습니다"}),
    ("건전지 하나만 오른쪽에 넣고 나머지는 왼쪽에",
     {"objects": [{"id": "battery_1", "class": "battery", "status": "normal"}, {"id": "battery_2", "class": "battery", "status": "normal"},
                  {"id": "eraser_1", "class": "eraser", "status": "normal"}]},
     {"status": "ok", "understanding": "건전지 하나는 오른쪽, 나머지 물체(건전지 1개, 지우개)는 왼쪽 상자에 넣는다", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "box": "right"},
                                {"skill": "pick", "object_id": "battery_2"}, {"skill": "place", "box": "left"},
                                {"skill": "pick", "object_id": "eraser_1"}, {"skill": "place", "box": "left"}],
      "report": "건전지 1개를 오른쪽에, 나머지 건전지 1개와 지우개를 왼쪽에 옮깁니다"}),
    ("병 3개를 왼쪽에",
     {"objects": [{"id": "vita500_1", "class": "vita500", "status": "normal"}, {"id": "vita500_2", "class": "vita500", "status": "defect", "defect": "defect_label"}]},
     {"status": "refuse", "understanding": "병 3개를 왼쪽 상자에 넣는다", "steps": [], "reason": "병은 2개뿐이라 3개를 옮길 수 없습니다"}),
    ("P1 건전지를 P4 로 옮겨",
     {"objects": [{"id": "battery_1", "class": "battery", "status": "normal", "cell": "P1"}, {"id": "eraser_1", "class": "eraser", "status": "normal", "cell": "P2"}]},
     {"status": "ok", "understanding": "P1 칸의 건전지를 P4 칸으로 옮긴다", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "cell": "P4"}],
      "report": "건전지를 P4 칸으로 옮깁니다"}),
    ("그거 저쪽에 둬",
     {"objects": [{"id": "wood_cube_1", "class": "wood_cube", "status": "normal"}]},
     {"status": "clarify", "understanding": "무엇을 어디에 둘지 정해지지 않았다", "steps": [], "question": "어떤 물체를 왼쪽 상자와 오른쪽 상자 중 어디에 넣을까요?"}),
    # 대화 예: 되묻기 뒤의 답 (history 로 앞 turn 이 들어간다)
    ([("지우개를 치워", {"status": "clarify", "understanding": "지우개를 치우라는 요청이지만 상자가 정해지지 않았다", "steps": [], "question": "지우개를 왼쪽 상자와 오른쪽 상자 중 어디에 넣을까요?"})], "왼쪽",
     {"objects": [{"id": "eraser_1", "class": "eraser", "status": "normal", "cell": "P2"}]},
     {"status": "ok", "understanding": "지우개를 왼쪽 상자에 넣는다 (앞 질문의 답: 왼쪽)", "steps": [{"skill": "pick", "object_id": "eraser_1"}, {"skill": "place", "box": "left"}],
      "report": "지우개를 왼쪽 상자에 옮깁니다"}),
    ("P3 에 있는 거 오른쪽에 넣어",
     {"objects": [{"id": "battery_1", "class": "battery", "status": "normal", "cell": "P1"}, {"id": "wood_cube_1", "class": "wood_cube", "status": "normal", "cell": "P3"}]},
     {"status": "ok", "understanding": "P3 칸의 물체(원목큐브)를 오른쪽 상자에 넣는다", "steps": [{"skill": "pick", "object_id": "wood_cube_1"}, {"skill": "place", "box": "right"}],
      "report": "원목큐브를 오른쪽 상자에 옮깁니다"}),
    # 작은 모델(Ollama 3B)이 되묻기로 흐르던 경우 (2026-12-08): 설명으로 부른 물체, 그대로 두기, 조건, 던지기
    ("동그란 공 오른쪽 통에 담아",
     {"objects": [{"id": "pingpong_ball_1", "class": "pingpong_ball", "status": "normal", "cell": "P4"}, {"id": "eraser_1", "class": "eraser", "status": "normal", "cell": "P3"}]},
     {"status": "ok", "understanding": "동그란 공 = 탁구공을 오른쪽 상자에 넣는다", "steps": [{"skill": "pick", "object_id": "pingpong_ball_1"}, {"skill": "place", "box": "right"}],
      "report": "탁구공을 오른쪽 상자에 옮깁니다"}),
    ("탁구공은 그대로 두고 나머지는 오른쪽에",
     {"objects": [{"id": "pingpong_ball_1", "class": "pingpong_ball", "status": "normal", "cell": "P1"}, {"id": "battery_1", "class": "battery", "status": "normal", "cell": "P2"},
                  {"id": "paper_cup_1", "class": "paper_cup", "status": "defect", "defect": "defect_crush", "cell": "P5"}]},
     {"status": "ok", "understanding": "탁구공은 두고 나머지(건전지, 종이컵)를 오른쪽 상자에 넣는다", "steps": [{"skill": "pick", "object_id": "battery_1"}, {"skill": "place", "box": "right"},
                                {"skill": "pick", "object_id": "paper_cup_1"}, {"skill": "place", "box": "right"}],
      "report": "건전지와 종이컵을 오른쪽 상자에 옮깁니다"}),
    ("큐브가 있으면 왼쪽에, 없으면 건전지를 왼쪽에",
     {"objects": [{"id": "wood_cube_1", "class": "wood_cube", "status": "defect", "defect": "defect_stain", "cell": "P6"}, {"id": "battery_1", "class": "battery", "status": "normal", "cell": "P1"}]},
     {"status": "ok", "understanding": "큐브가 있으므로 큐브만 왼쪽 상자에 넣는다", "steps": [{"skill": "pick", "object_id": "wood_cube_1"}, {"skill": "place", "box": "left"}],
      "report": "원목큐브를 왼쪽 상자에 옮깁니다"}),
    ("탁구공을 던져서 상자에 넣어",
     {"objects": [{"id": "pingpong_ball_1", "class": "pingpong_ball", "status": "normal", "cell": "P4"}]},
     {"status": "refuse", "understanding": "탁구공을 던져 넣는다", "steps": [], "reason": "던지기는 할 수 없는 동작입니다. 집어서 상자에 놓는 것만 할 수 있습니다"}),
]


def _slim(scene):
    return {"boxes": scene["boxes"], "robot": scene.get("robot"), "summary": scene.get("summary"),
            "objects": [{k: v for k, v in o.items() if k in ("id", "class", "status", "defect", "defect_ko", "cell", "height", "reachable", "lying", "uncertain")}
                        for o in scene["objects"]]}


def messages(command, scene, history=None):
    """OpenAI 꼴 메시지 목록. history = [(사용자 글, 응답 dict), ...] 는 이번 대화에서 아직 끝나지 않은 앞 turn(되묻기와 답).
    앞 turn 에는 장면을 다시 넣지 않고 마지막 명령에만 넣는다."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for shot in FEWSHOT:
        if len(shot) == 4:                                   # (앞 turn 목록, 명령, 장면, 응답)
            hist, text, sc, out = shot
            for u, a in hist:
                msgs.append({"role": "user", "content": json.dumps({"command": u}, ensure_ascii=False)})
                msgs.append({"role": "assistant", "content": json.dumps(a, ensure_ascii=False)})
        else:
            text, sc, out = shot
        msgs.append({"role": "user", "content": json.dumps({"command": text, "scene": sc}, ensure_ascii=False)})
        msgs.append({"role": "assistant", "content": json.dumps(out, ensure_ascii=False)})
    for u, a in (history or []):
        msgs.append({"role": "user", "content": json.dumps({"command": u}, ensure_ascii=False)})
        msgs.append({"role": "assistant", "content": json.dumps(a, ensure_ascii=False)})
    msgs.append({"role": "user", "content": json.dumps({"command": command, "scene": _slim(scene)}, ensure_ascii=False)})
    return msgs


# ------------------------------------------------------------------ LLM 호출
OLLAMA_URL = "http://127.0.0.1:11435/v1/chat/completions"     # 팀 규약: Windows 의 Ollama(11434)를 SSH -R 로 Jetson 11435 에 묶는다 (DOFBOT_대회_v02_사용법.md)
OLLAMA_MODEL = "qwen2.5:3b"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-opus-5-5"
ANTHROPIC_VERSION = "2023-06-01"


def backend(cfg=None):
    """LLM 연결 설정 dict 또는 None.
    kind "anthropic": Claude Messages API 를 직접 호출 (Jetson Python 3.6 에는 SDK 가 없어 urllib). 키는 ANTHROPIC_API_KEY (없으면 DOFBOT_LLM_KEY).
    kind "openai":    OpenAI 호환 chat/completions (팀 규약: DOFBOT_LLM_URL / DOFBOT_LLM_MODEL / DOFBOT_LLM_KEY). 로컬 Ollama 도 이것.
    고르는 법: cfg["llm"]["backend"] 또는 환경 변수 DOFBOT_LLM_BACKEND 가 "anthropic" 이면 anthropic, "ollama" 면 DOFBOT_LLM_URL/MODEL 이 없어도
    OLLAMA_URL/OLLAMA_MODEL 로 openai. "cloud"(기본)면 ANTHROPIC_API_KEY 가 있으면 anthropic, 아니면 DOFBOT_LLM_URL 이 있으면 openai,
    둘 다 없으면 None(규칙 파서)."""
    l = (cfg or {}).get("llm") or {}
    kind = os.getenv("DOFBOT_LLM_BACKEND") or l.get("backend", "cloud")
    if kind == "rules":
        return None
    akey = os.getenv("ANTHROPIC_API_KEY") or os.getenv("DOFBOT_LLM_KEY")
    if kind == "anthropic" or (kind == "cloud" and os.getenv("ANTHROPIC_API_KEY")):
        if not akey:
            return None
        url = l.get("url") or os.getenv("DOFBOT_LLM_URL") or ANTHROPIC_URL
        model = l.get("model") or os.getenv("DOFBOT_LLM_MODEL") or ANTHROPIC_MODEL
        return {"kind": "anthropic", "url": url, "model": model, "key": akey, "effort": l.get("effort", "low")}
    url = l.get("url") or os.getenv("DOFBOT_LLM_URL", "")
    model = l.get("model") or os.getenv("DOFBOT_LLM_MODEL", "")
    key = os.getenv(l.get("key_env") or "DOFBOT_LLM_KEY")
    timeout = None
    if kind == "ollama":
        url, model = url or OLLAMA_URL, model or OLLAMA_MODEL
        timeout = float(os.getenv("DOFBOT_LLM_TIMEOUT") or l.get("timeout_ollama_s") or 20.0)   # 3B 모델은 첫 호출이 수 초~수십 초
    if not url or not model:
        return None
    u = _urlparse.urlsplit(url)
    if not (u.scheme == "https" or (u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost", "::1"))):
        raise ValueError("LLM 주소는 HTTPS 또는 로컬 HTTP 여야 합니다: %s" % url)
    return {"kind": "openai", "url": url, "model": model, "key": key, "timeout": timeout}


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _post(url, headers, payload, timeout):
    req = _urlreq.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers)
    try:
        with _urlreq.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(1048577)
    except _urlerr.HTTPError as e:
        body = ""
        try:
            body = e.read(500).decode("utf-8", "replace")
        except Exception:
            pass
        raise RuntimeError("LLM HTTP %s %s" % (e.code, body[:200]))
    if len(raw) > 1048576:
        raise RuntimeError("LLM 응답이 너무 김")
    return json.loads(raw.decode("utf-8"))


def call_llm(msgs, cfg=None, timeout=None, max_tokens=400):
    """LLM 한 번. (파싱한 dict, 모델 이름, 걸린 초). 실패하면 예외. msgs 는 OpenAI 꼴 [{"role": system|user|assistant, "content": 글}]."""
    b = backend(cfg)
    if b is None:
        raise RuntimeError("LLM 미설정 (ANTHROPIC_API_KEY 또는 DOFBOT_LLM_URL / DOFBOT_LLM_MODEL)")
    l = (cfg or {}).get("llm") or {}
    timeout = float(timeout or b.get("timeout") or l.get("timeout_s") or 3.0)
    max_tokens = int(l.get("max_tokens") or max_tokens)
    t0 = time.time()
    if b["kind"] == "anthropic":
        # Claude Messages API: system 은 따로, 나머지는 user/assistant 로. 생각 깊이는 output_config.effort (기본 low: 3초 안에 답해야 함).
        system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        turns = [{"role": m["role"], "content": m["content"]} for m in msgs if m["role"] != "system"]
        payload = {"model": b["model"], "max_tokens": max_tokens, "system": system, "messages": turns,
                   "output_config": {"effort": b.get("effort") or "low"}}
        headers = {"Content-Type": "application/json", "x-api-key": b["key"], "anthropic-version": ANTHROPIC_VERSION}
        body = _post(b["url"], headers, payload, timeout)
        if body.get("stop_reason") == "refusal":
            raise RuntimeError("LLM 이 거부함 (refusal)")
        content = "".join(blk.get("text", "") for blk in body.get("content", []) if blk.get("type") == "text")
        if not content:
            raise RuntimeError("LLM 응답에 글이 없음 (stop_reason %s)" % body.get("stop_reason"))
        return parse_json(content), body.get("model", b["model"]), time.time() - t0
    payload = {"model": b["model"], "temperature": 0, "stream": False, "messages": msgs, "max_tokens": max_tokens}
    if l.get("json_mode", True):
        payload["response_format"] = {"type": "json_object"}
    headers = {"Content-Type": "application/json"}
    if b.get("key"):
        headers["Authorization"] = "Bearer " + b["key"]
    body = _post(b["url"], headers, payload, timeout)
    content = body["choices"][0]["message"]["content"]
    return parse_json(content), b["model"], time.time() - t0


def warmup(cfg=None, log=None):
    """명령 공개 전 예열: 아주 짧은 호출 한 번. 결과 (성공 여부, 걸린 초)."""
    try:
        if backend(cfg) is None:
            if log:
                log("LLM 미설정: 규칙 파서만 씁니다")
            return False, 0.0
        _, model, dt = call_llm([{"role": "system", "content": "JSON 만 출력"}, {"role": "user", "content": '{"ping":1} 을 그대로 출력하라'}],
                                cfg, timeout=max(5.0, float(((cfg or {}).get("llm") or {}).get("timeout_s") or 3.0) * 3), max_tokens=20)
        if log:
            log("LLM 예열 %s(%s) %.1f초" % (model, backend(cfg)["kind"], dt))
        return True, dt
    except Exception as e:
        if log:
            log("LLM 예열 실패: %s" % e)
        return False, 0.0


# ------------------------------------------------------------------ 규칙 기반 파서 (대체 경로)
def _find_words(text, table):
    """(위치, 낱말, 값) 목록. 긴 낱말이 짧은 낱말을 덮는다."""
    low = text.lower()
    out, used = [], [False] * len(low)
    for w, v in sorted(table, key=lambda t: -len(t[0])):
        start = 0
        while True:
            i = low.find(w, start)
            if i < 0:
                break
            if not any(used[i:i + len(w)]):
                out.append((i, w, v))
                for k in range(i, i + len(w)):
                    used[k] = True
            start = i + len(w)
    return sorted(out)


def _count(clause):
    low = re.sub(r"비타\s*500", "비타", clause.lower())    # "비타500" 의 500 은 개수가 아님 (2026-12-08: "비타500과 공을" → 500개로 읽음)
    for w in ONLY_WORDS:
        if w in low:
            return 1, "only"
    m = re.search(r"(\d+)\s*(개|마리|병|잔|장)?", low)
    if m:
        return int(m.group(1)), "n"
    for w, n in (("하나", 1), ("둘", 2), ("셋", 3), ("넷", 4)):
        if re.search(w + r"(?![가-힣])", low) or re.search(w + r"(는|은|를|만|도|랑|이랑|와|과|하고|씩)", low):
            return n, "n"
    for w, n in (("한", 1), ("두", 2), ("세", 3), ("네", 4), ("다섯", 5), ("여섯", 6)):
        if re.search(w + r"\s*(개|병|잔|장|마리)", low):
            return n, "n"
    if any(w in low for w in REST_WORDS):
        return None, "rest"
    if any(w in low for w in ALL_WORDS):
        return None, "all"
    return None, "default"


KEEP_SPLIT = ["놔두고 ", "놔 두고 ", "둔 채 ", "둔채 ", "두고 "]   # "탁구공은 그대로 두고 나머지는 …": 여기서 절을 나누고 앞 절을 '그대로' 절로 표시 (2026-12-08 실물: 한 절로 읽혀 되묻기 루프)


def _split_clauses(text):
    """순서 낱말(먼저·그다음·쉼표…)에서 나누고, 상자 낱말(왼쪽·오른쪽…) 뒤에서도 나눈다 ("A 는 오른쪽에 넣고 B 는 왼쪽에").
    '두고'(그대로 두고·놔두고·둔 채) 뒤에서도 나누며 그 앞 절에는 '그대로' 를 붙여 KEEP 절로 만든다."""
    low = text
    parts, cur, i = [], "", 0
    boxes = sorted((w for w, _ in BOX_WORDS), key=len, reverse=True)
    while i < len(low):
        hit = None
        for w in KEEP_SPLIT:
            if low.startswith(w, i):
                hit = w
                break
        if hit:
            if cur.strip():
                parts.append(cur + " 그대로")
            cur = ""
            i += len(hit)
            continue
        for w in sorted(ORDER_SPLIT, key=len, reverse=True):
            if low.startswith(w, i):
                hit = w
                break
        if hit:
            if cur.strip():
                parts.append(cur)
            cur = ""
            i += len(hit)
            continue
        bw = None
        for w in boxes:
            if low.lower().startswith(w, i):
                bw = w
                break
        if bw:
            cur += low[i:i + len(bw)]
            parts.append(cur)
            cur = ""
            i += len(bw)
            continue
        m = DEST_CELL_RE.match(low.lower(), i)               # "P5 에"·"3번 칸으로" 뒤에서도 나눈다 ("건전지 P5 에 두고 종이컵은 오른쪽에")
        if m and (i == 0 or not low[i - 1].isalnum()):
            cur += low[i:m.end()]
            parts.append(cur)
            cur = ""
            i = m.end()
            continue
        cur += low[i]
        i += 1
    if cur.strip():
        parts.append(cur)
    return parts


class Target(object):
    """절 하나가 가리키는 대상: 품목 집합, 상태, 불량 유형, 개수, 칸(P1~P6)"""
    def __init__(self, classes, status, defects, count, mode, exclude, cells=None):
        self.classes, self.status, self.defects, self.count, self.mode, self.exclude = classes, status, defects, count, mode, exclude
        self.cells = cells or set()

    def match(self, o):
        if self.exclude and _matches(o, self.exclude):
            return False
        if self.cells and (o.get("cell") or "").upper() not in self.cells:
            return False
        if self.defects:
            return o.get("defect") in self.defects
        if self.classes and o["class"] not in self.classes:
            return False
        if self.status and o["status"] != self.status:
            return False
        return True


def _matches(o, t):
    if t.defects and o.get("defect") in t.defects:
        return True
    if t.classes and o["class"] in t.classes and (not t.status or o["status"] == t.status):
        return True
    if not t.classes and not t.defects and t.status and o["status"] == t.status:
        return True
    return False


def normalize(text):
    """규칙 파서가 읽기 전 손질: 부정한 상자("오른쪽 말고")는 지운다. 그 외는 그대로."""
    return BOX_NEG_RE.sub(" ", text or "")


def is_question(text):
    """장면을 묻는 말인가 (옮기라는 말·상자 낱말이 없고 물음 꼴)"""
    low = (text or "").lower()
    if parse_dest(low) is not None or any(w in low for w in MOVE_WORDS if len(w) >= 2):
        return False
    return bool(QUESTION_RE.search(low))


def has_pronoun(text):
    low = (text or "").lower()
    return any(w in low for w in PRONOUN_WORDS)


def parse_targets(clause):
    """절 → [Target]. "건전지 하나랑 큐브 두 개" 처럼 품목마다 개수가 붙으면 품목별로 나눈다. 아니면 parse_target 하나."""
    t = parse_target(clause)
    if len(t.classes) < 2 or t.defects:
        return [t]
    low = normalize(clause).lower()
    pos = [(i, v) for i, w, v in _find_words(low, ALIAS_CLASS)]
    if len(pos) < 2:
        return [t]
    segs = []
    for k, (i, v) in enumerate(pos):
        end = pos[k + 1][0] if k + 1 < len(pos) else len(low)
        seg = low[i:end]
        for m in sorted(CELL_RE.finditer(seg), key=lambda m: -m.start()):
            seg = seg[:m.start()] + " " + seg[m.end():]
        segs.append((v, _count(seg)))
    if not any(m in ("n", "only") for _, (c, m) in segs):
        return [t]
    out = []
    for v, (c, m) in segs:
        if v in [o.classes[0] for o in out]:
            continue
        out.append(Target([v], t.status, set(), c if m in ("n", "only") else None,
                          m if m in ("n", "only") else ("all" if t.mode == "all" else "default"), t.exclude, set(t.cells)))
    return out


def parse_target(clause):
    """절 → Target (대상 낱말이 없으면 classes/status/defects 가 모두 빔). 목적지 칸("P4 로")은 대상에서 뺀다."""
    low = DEST_CELL_RE.sub(" ", normalize(clause).lower())
    exclude = None
    for w in EXCLUDE_WORDS:
        i = low.find(w)
        if i > 0:
            head = low[:i]
            # "X 빼고" 의 X 는 직전의 대상 낱말 (마지막 품목/상태 낱말 하나)
            words = _find_words(head, ALIAS_CLASS + [(k, "S:" + v) for k, v in STATUS_WORDS] + [(k, "D:" + str(v)) for k, v in ALIAS_DEFECT])
            if words:
                _, _, val = words[-1]
                ex_cls, ex_st, ex_def = [], None, set()
                if isinstance(val, str) and val.startswith("S:"):
                    ex_st = val[2:]
                elif isinstance(val, str) and val.startswith("D:"):
                    if val[2:] != "None":
                        ex_def.add(val[2:])
                else:
                    ex_cls.append(val)
                exclude = Target(ex_cls, ex_st, ex_def, None, "all", None)
                low = low[:words[-1][0]] + low[i + len(w):]
            break
    defects = set()
    dwords = _find_words(low, ALIAS_DEFECT)
    for _, w, v in dwords:
        if v:
            defects.add(v)
    classes = []
    for _, _, v in _find_words(low, ALIAS_CLASS):
        if v not in classes:
            classes.append(v)
    # "찌그러진" 만 있고 유형이 없으면 품목으로 정한다
    if any(v is None for _, _, v in dwords):
        if "pingpong_ball" in classes:
            defects.add("defect_dent")
        if "paper_cup" in classes:
            defects.add("defect_crush")
    status = None
    sw = _find_words(low, STATUS_WORDS)
    if sw:
        status = sw[-1][2]
    if defects:
        classes = sorted(set(DEFECT_BASE[d] for d in defects))
        status = "defect"
    # 개수는 품목·불량 낱말을 지운 글에서 센다 ("비타500" 의 500 을 개수로 읽지 않게, 2026-12-04 실물 오류)
    rest = low
    for i, w, _ in sorted(_find_words(low, ALIAS_CLASS + ALIAS_DEFECT), key=lambda t: -t[0]):
        rest = rest[:i] + " " + rest[i + len(w):]
    cells = set("P%s" % (m.group(1) or m.group(2)) for m in CELL_RE.finditer(low))
    for m in sorted(CELL_RE.finditer(low), key=lambda m: -m.start()):      # 칸 이름의 숫자를 개수로 읽지 않게 지운다
        rest = rest[:m.start()] + " " + rest[m.end():]
    count, mode = _count(rest)
    return Target(classes, status, defects, count, mode, exclude, cells)


def parse_box(clause):
    w = _find_words(clause, BOX_WORDS)
    return w[-1][2] if w else None


def parse_dest(clause):
    """절의 목적지: "left" / "right" / "P4" / None. 상자 낱말이 있으면 상자, 없으면 "P4 로"·"3번 칸에" 같은 칸."""
    b = parse_box(clause)
    if b is not None:
        return b
    m = DEST_CELL_RE.search(normalize(clause).lower())
    return ("P%s" % (m.group(2) or m.group(3))) if m else None


class RulePlanner(object):
    """LLM 없이 L3 문형을 읽는 계획기. plan(command, scene) → 출력 스키마 dict (understanding 포함)."""
    name = "rules"

    def plan(self, command, scene):
        out = self._plan(command, scene)
        if "understanding" not in out:
            names = [self._name(t) for cl in _split_clauses(normalize(command)) for t in parse_targets(cl)]
            names = [n for n in names if n]
            out["understanding"] = ("대상: " + ", ".join(names)) if names else "대상을 알아듣지 못했습니다"
        return out

    def _plan(self, command, scene):
        objs = [o for o in scene["objects"]]
        text = normalize(command).strip()
        low = text.lower()
        if any(w in low for w in HOME_WORDS) and not _find_words(low, ALIAS_CLASS):
            return {"status": "ok", "steps": [{"skill": "go_home"}], "report": "기본 자세로 돌아갑니다", "understanding": "기본 자세로 돌아간다"}
        if is_question(low):
            return {"status": "info", "steps": [], "report": "작업대: " + summary(objs), "understanding": "작업대에 무엇이 있는지 묻는 말"}
        if re.search(r"쌓|위에 올|던지|던져|내던|밖에|바닥에|뒤집|세워|부숴|부수|깨뜨|깨서|밟|흔들|굴려|굴리|떨어뜨|찢|자르|잘라", low):
            return {"status": "refuse", "steps": [], "reason": "할 수 없는 동작입니다. 왼쪽·오른쪽 상자나 칸(P1~P6)에 옮기는 것만 할 수 있습니다"}
        # 모르는 물체 이름 ("드라이버를 왼쪽에"): 대상 낱말이 하나도 없는데 조사 을/를 이 붙은 낱말이 있으면 되묻지 않고 거부한다 (2026-12-08, 안내문 R6-3)
        if not _find_words(low, ALIAS_CLASS + ALIAS_DEFECT + [(k, v) for k, v in STATUS_WORDS]) and not has_pronoun(low) and not CELL_RE.search(low) \
                and not any(w in low for w in ALL_WORDS + REST_WORDS):
            ok_, rest = sure(text)
            # sure() 가 남긴 낱말이 원문에서 을/를/이/가/은/는 을 달고 있으면 물체 이름으로 쓴 것 ("빨간 거", "저기 있는 거" 는 조사가 없어 되묻기로)
            m = None if ok_ or not rest else re.search(r"(%s)(?:을|를|이|가|은|는)(?=\s|$)" % re.escape(rest.split()[0]), low)
            if m:
                return {"status": "refuse", "steps": [], "reason": "'%s' 은(는) 작업대에서 다루는 물체가 아닙니다 (건전지·원목큐브·지우개·비타500·탁구공·종이컵)" % m.group(1),
                        "understanding": "모르는 물체 %s" % m.group(1)}
        # "X 가 없으면 <나머지>" (안내문 '조건'): X 가 작업대에 있으면 아무것도 하지 않고(info), 없으면 나머지를 한다 (2026-12-08)
        m = ABSENT_RE.search(text)
        if m:
            head = m.group(1)
            m2 = re.search(r"^(.*?)(?:이|가|은|는)?\s*(?:있으면|있다면|보이면)\s*,?\s*(.*)$", head)
            if m2 and m2.group(2).strip():
                # "X 가 있으면 A, 없으면 B" (안내문 R4 예시 6): X 가 있으면 "X 를 A", 없으면 B
                cond_ts = [t for t in parse_targets(m2.group(1)) if t.classes or t.status or t.defects or t.cells]
                if cond_ts and any(t.match(o) for o in objs for t in cond_ts):
                    text = (m2.group(1) + " " + m2.group(2)).strip()          # X 가 있음: "X 를 A" 만 (없으면 절은 버림)
                else:
                    text = text[m.end():].strip()                           # X 가 없음: B 만
                low = text.lower()
                m = None
            else:
                cond_ts = [t for t in parse_targets(head) if t.classes or t.status or t.defects or t.cells]
        if m:
            if cond_ts:
                present = [t for t in cond_ts if any(t.match(o) for o in objs)]
                if present:
                    nm = self._name(present[0])
                    return {"status": "info", "steps": [], "report": "작업대에 %s 있어 아무것도 옮기지 않습니다" % josa(nm, "이", "가"),
                            "understanding": "%s 없을 때만 하는 명령" % josa(nm, "이", "가")}
                text = (text[:m.start()] + " " + text[m.end():]).strip()
                low = text.lower()
                if not text:
                    return {"status": "clarify", "steps": [], "question": "%s 없으면 무엇을 할까요?" % josa(self._name(cond_ts[0]), "이", "가")}
        clauses = _split_clauses(text)
        steps, used, report = [], set(), []
        self._cond_missing, self._missing = [], []
        self._keep = []                                  # '그대로 두고' 절의 대상: 다른 절(나머지·전부)에서 뺀다
        last_box = None
        pending = []            # 상자 낱말이 없는 절은 뒤 절의 상자를 따른다 ("A 와 B 를 왼쪽에")
        box_ahead = None        # 상자가 대상보다 먼저 나온 절 ("왼쪽에 건전지 넣어"): 다음 대상에 붙인다
        last_t = None           # 바로 앞 대상: 개수만 있는 절("하나는 오른쪽에")이 물려받는다
        for cl in clauses:
            if KEEP_RE.search(cl):                       # "나머지는 그대로 둬": 이 절의 물체는 옮기지 않는다
                keep_ts = parse_targets(cl)
                if any(t.classes or t.status or t.defects or t.cells or t.mode in ("all", "rest") for t in keep_ts):
                    self._keep += [t for t in keep_ts if t.classes or t.status or t.defects or t.cells]
                    continue
            box = parse_dest(cl)                         # "left" / "right" / "P4"(칸으로 옮기기)
            ts = parse_targets(cl)
            if len(ts) == 1 and ts[0].mode in ("n", "only") and not (ts[0].classes or ts[0].status or ts[0].defects or ts[0].cells) and last_t is not None:
                t0 = ts[0]
                ts = [Target(list(last_t.classes), last_t.status, set(last_t.defects), t0.count, t0.mode, last_t.exclude, set(last_t.cells))]
            has_target = any(t.classes or t.status or t.defects or t.cells or t.mode in ("all", "rest") for t in ts)
            if has_target:
                pending.extend((t, cl) for t in ts)
                if any(t.classes or t.status or t.defects or t.cells for t in ts):
                    last_t = ts[-1]
            if box is None:
                if pending and box_ahead is not None:
                    box = box_ahead
                else:
                    continue
            if not pending:
                box_ahead = box
                continue
            for t2, cl2 in pending:
                n_miss, n_steps = len(self._cond_missing) + len(self._missing), len(steps)
                r = self._apply(t2, box, objs, used, steps, cl2)
                if r is not None:
                    return r
                if len(self._cond_missing) + len(self._missing) == n_miss or len(steps) > n_steps:   # 조건이 안 맞거나 없는 대상은 보고 문장에서 뺀다
                    report.append(self._say(t2, box, objs, used))
            pending, box_ahead = [], None
            last_box = box
        if box_ahead is not None and not steps and not pending:
            return {"status": "clarify", "steps": [], "question": "어떤 물체를 %s에 넣을까요?" % dest_ko(box_ahead)}
        if pending:
            if last_box is None:
                has = any(t.classes or t.status or t.defects or t.cells for t, _ in pending)
                if has:                                      # 상자를 묻기 전에 대상이 작업대에 있는지 먼저 본다 ("지우개를 치워" 인데 지우개가 없으면 바로 거부)
                    missing = [t for t, _ in pending if (t.classes or t.status or t.defects or t.cells) and not any(o["id"] not in used and t.match(o) for o in objs)]
                    if missing and len(missing) == sum(1 for t, _ in pending if t.classes or t.status or t.defects or t.cells):
                        return {"status": "refuse", "steps": [], "reason": "작업대에 %s 없습니다" % josa(self._name(missing[0]), "이", "가")}
                what = self._what(pending[0][0]) if has else ("전부" if any(t.mode == "all" for t, _ in pending) else "나머지를" if any(t.mode == "rest" for t, _ in pending) else "어떤 물체를")
                return {"status": "clarify", "steps": [], "question": "%s 어느 상자(왼쪽/오른쪽)나 칸(P1~P6)에 넣을까요?" % what}
            for t2, cl2 in pending:
                n_miss, n_steps = len(self._cond_missing) + len(self._missing), len(steps)
                r = self._apply(t2, last_box, objs, used, steps, cl2)
                if r is not None:
                    return r
                if len(self._cond_missing) + len(self._missing) == n_miss or len(steps) > n_steps:
                    report.append(self._say(t2, last_box, objs, used))
        if not steps:
            if self._keep and not pending and not self._missing:   # "탁구공은 그대로 둬": 옮길 것 없음
                nm = "·".join(self._name(k) or "그 물체" for k in self._keep)
                return {"status": "info", "steps": [], "report": "%s 그대로 둡니다. 옮길 물체는 없습니다" % josa(nm, "은", "는"), "understanding": "%s 그대로 둔다" % josa(nm, "은", "는")}
            if self._missing:
                return {"status": "refuse", "steps": [], "reason": "작업대에 %s 없습니다" % josa("·".join(self._missing), "이", "가")}
            if self._cond_missing:                           # "X 가 있으면 ..." 인데 X 가 없음: 조건이 안 맞아 아무것도 하지 않는다
                nm = self._cond_missing[0]
                return {"status": "info", "steps": [], "report": "작업대에 %s 없어 아무것도 옮기지 않습니다" % josa(nm, "이", "가"),
                        "understanding": "%s 있을 때만 하는 명령" % josa(nm, "이", "가")}
            if has_pronoun(low):
                return {"status": "clarify", "steps": [], "question": "'그거' 가 어느 물체인지 모릅니다. 물체 이름이나 칸(P1~P6)으로 말해 주세요."}
            return {"status": "clarify", "steps": [], "question": "어떤 물체를 어느 상자(왼쪽/오른쪽)나 칸(P1~P6)에 넣을까요?"}
        if len(steps) > MAX_STEPS:
            return {"status": "refuse", "steps": [], "reason": "한 번에 %d개까지만 옮길 수 있습니다 (요청 %d개)" % (MAX_STEPS // 2, len(steps) // 2)}
        said = ", ".join(r for r in report if r)
        note = (" (%s 없어 건너뜀)" % josa("·".join(self._missing), "은", "는")) if self._missing else ""
        return {"status": "ok", "steps": steps, "report": said + " 옮깁니다" + note, "understanding": said + " 넣는다" + note}

    def _name(self, t):
        """대상의 이름 (조사 없이). 없으면 None"""
        cell = ("·".join(sorted(t.cells)) + " 칸의 ") if t.cells else ""
        if t.defects:
            return cell + "·".join(DEFECT_KO.get(d, d) for d in sorted(t.defects)) + " 물체"
        if t.classes:
            return cell + "·".join(KO_NAME.get(c, c) for c in sorted(t.classes)) + (("(%s)" % ("정상" if t.status == "normal" else "불량")) if t.status else "")
        if t.status:
            return cell + ("정상품" if t.status == "normal" else "불량품")
        if t.cells:
            return cell + "물체"
        return None

    def _what(self, t):
        n = self._name(t)
        return josa(n, "을", "를") if n else "어떤 물체를"

    def _apply(self, t, box, objs, used, steps, clause):
        cond = re.search(r"(있으면|있다면|보이면)", clause)
        cand = [o for o in objs if o["id"] not in used and t.match(o) and not any(k.match(o) for k in self._keep)]
        if t.mode == "rest" and not (t.classes or t.status or t.defects or t.cells):
            cand = [o for o in objs if o["id"] not in used and not any(k.match(o) for k in self._keep)]
        if not (t.classes or t.status or t.defects or t.cells) and t.mode not in ("all", "rest"):
            return {"status": "clarify", "steps": [], "question": "어떤 물체를 %s에 넣을까요?" % dest_ko(box)}
        if not cand:
            if cond:
                self._cond_missing.append(self._name(t) or "그 물체")
                return None
            if t.mode == "rest":
                return None
            if not (t.classes or t.status or t.defects or t.cells):
                return {"status": "refuse", "steps": [], "reason": "작업대에 옮길 물체가 없습니다"}
            # 없는 대상은 기록만 하고 다른 절은 계속한다 ("정상 비타500만 오른쪽에 넣고 불량은 왼쪽에" 에서 정상 병이 없어도 불량은 옮김, 2026-12-08).
            # 옮길 것이 하나도 없으면 끝에서 거부한다
            self._missing.append(self._name(t))
            return None
        if t.classes and not t.defects and len(t.classes) > 1:   # "건전지와 큐브" 중 일부만 있으면 있는 것만 옮기고 없는 것은 보고에 적는다 (2026-12-08 실물: 건전지가 이미 상자에 있어 빠졌는데 보고는 둘 다 옮긴다고 했다)
            have = [c for c in t.classes if any(o["class"] == c for o in cand)]
            gone = [c for c in t.classes if c not in have]
            if gone:
                self._missing.append("·".join(KO_NAME.get(c, c) for c in gone))
                t.classes = type(t.classes)(have)
        # 가까운 줄(매트 Y 작은 것, P1~P3)부터 집는다 (2026-12-07). 품목을 여럿 말했으면 말한 순서가 먼저
        cand.sort(key=lambda o: ((list(t.classes).index(o["class"]) if o["class"] in t.classes else 99) if t.classes else 0,
                                 (o.get("mat") or [0, 0])[1]))
        n = t.count if t.count is not None else len(cand)
        if n > len(cand):
            return {"status": "refuse", "steps": [], "reason": "%s %d개뿐이라 %d개를 옮길 수 없습니다" % (josa(self._name(t), "은", "는"), len(cand), n)}
        if t.cells and not t.classes and not t.status and not t.defects and t.count is None and len(cand) > 1 and t.mode == "default":
            return {"status": "clarify", "steps": [],
                    "question": "%s 칸에 물체가 %d개(%s) 있습니다. 전부 옮길까요, 아니면 어느 것을 옮길까요?"
                    % ("·".join(sorted(t.cells)), len(cand), ", ".join(KO_NAME.get(o["class"], o["class"]) for o in cand))}
        if is_cell(box):                                     # 칸으로 옮기기: 칸 하나에 물체 하나, 빈 칸에만, 이미 그 칸이면 거부
            if n > 1 and t.count is None and t.mode == "default":
                where = [o["cell"] for o in cand if o.get("cell")]
                return {"status": "clarify", "steps": [],
                        "question": "%s %d개 중 어느 것을 %s 칸에 놓을까요? 칸 하나에는 하나만 놓습니다%s"
                        % (self._name(t), len(cand), box, (" (칸으로 답해 주세요: %s)" % ", ".join(where)) if where else "")}
            if n > 1:
                return {"status": "refuse", "steps": [], "reason": "%s 칸에는 물체 하나만 놓을 수 있습니다 (요청 %d개)" % (box, n)}
            o = cand[0]
            if (o.get("cell") or "").upper() == box:
                return {"status": "refuse", "steps": [], "reason": "%s 이미 %s 칸에 있습니다" % (josa(KO_NAME.get(o["class"], o["class"]), "은", "는"), box)}
            occ = [p for p in objs if p["id"] not in used and p is not o and (p.get("cell") or "").upper() == box]
            if occ:
                return {"status": "refuse", "steps": [], "reason": "%s 칸에 %s 있어 놓을 수 없습니다" % (box, josa(KO_NAME.get(occ[0]["class"], occ[0]["class"]), "이", "가"))}
        for o in cand[:n]:
            steps.append({"skill": "pick", "object_id": o["id"]})
            steps.append(place_step(box))
            used.add(o["id"])
        return None

    def _say(self, t, box, objs, used):
        name = self._name(t) or ("나머지" if t.mode == "rest" else "전부" if t.mode == "all" else "물체")
        return "%s %s에" % (josa(name, "을", "를"), dest_ko(box))


def mentioned_ids(command, scene):
    """명령이 지목한 물체 id 집합. 품목·상태·불량 낱말이 하나도 없으면(전부·나머지·그거) None = 제한 없음."""
    ids, specific = set(), False
    for cl in _split_clauses(normalize(command)):
        for t in parse_targets(cl):
            if t.classes or t.status or t.defects or t.cells:
                specific = True
                for o in scene["objects"]:
                    if t.match(o):
                        ids.add(o["id"])
            elif t.mode in ("all", "rest"):
                return None
    return ids if specific else None


def sure(command):
    """규칙 파서가 명령을 다 알아들었다고 볼 수 있나: 아는 낱말(품목·상태·불량·상자·개수·순서·칸·동작·조사·채움말)을 지우고 남은 글이 없으면 True.
    남은 글이 있으면 모르는 표현이 있다는 뜻이므로 LLM 에 묻는다. 반환 (sure, 남은 글)."""
    low = normalize(command).lower()
    if is_question(low):
        return True, ""
    m = UNSURE_RE.search(low)
    if m:
        return False, m.group(1).strip()
    low = CELL_RE.sub(" ", low)
    words = []
    for tbl in (ALIAS_CLASS, ALIAS_DEFECT, STATUS_WORDS, BOX_WORDS):
        words += [w for w, _ in tbl]
    for lst in (BOX_NOUNS, ORDER_SPLIT, list(NUM_WORDS.keys()), ALL_WORDS, REST_WORDS, ONLY_WORDS, EXCLUDE_WORDS, MOVE_WORDS, HOME_WORDS,
                PRONOUN_WORDS, CONJ_WORDS, FILLER_WORDS, ["하나", "둘", "셋", "넷", "그대로", "가만히", "놔둬", "놔 둬", "냅둬", "내버려", "건드리지", "손대지", "두어라"]):
        words += list(lst)
    table = [(w, 1) for w in set(words) if len(w.strip()) >= 2]      # 한 글자 낱말은 다른 낱말 속 글자를 지울 수 있어 빼고, 조사는 JOSA_RE 로
    for i, w, _ in sorted(_find_words(low, table), key=lambda t: -t[0]):
        low = low[:i] + " " + low[i + len(w):]
    low = re.sub(r"\d+", " ", low)
    low = JOSA_RE.sub(" ", low)
    rest = re.sub(r"[\s,.!?~·…()\[\]\"'`-]+", " ", low).strip()
    rest = " ".join(w for w in rest.split() if len(w) >= 2)
    return (not rest), rest


def combine_answer(prev, answer):
    """되묻기의 답을 앞 명령과 합쳐 규칙 파서가 읽을 한 글로 만든다.
    - 답이 상자만("왼쪽", "그거 오른쪽에"): 앞 명령 + 답.
    - 답이 대상만("건전지", "전부", "두 개"): 앞 명령의 칸·상자를 붙여 답을 명령으로 (앞 명령의 대상은 답이 대신한다).
    - 답에 대상과 상자가 다 있으면 답을 명령으로 보되 앞 명령의 칸을 물려받는다."""
    prev, answer = normalize(prev).strip(), normalize(answer).strip()
    a_box = parse_dest(answer)
    a_ts = parse_targets(answer)
    a_has = any(t.classes or t.status or t.defects or t.cells or t.mode in ("all", "rest", "n", "only") for t in a_ts)
    if not a_has:
        return (prev + " " + answer).strip()
    p_cells, p_box = set(), None
    for cl in _split_clauses(prev):
        for t in parse_targets(cl):
            p_cells |= t.cells
        b = parse_dest(cl)
        if b is not None:
            p_box = b
    if not any(t.classes or t.status or t.defects or t.cells for t in a_ts):     # 개수·전부·나머지만: 앞 명령의 상자 낱말 앞에 끼운다
        bw = _find_words(prev, BOX_WORDS)
        if bw:
            i = bw[0][0]
            return (prev[:i] + answer + " " + prev[i:]).strip()
        return (prev + " " + answer).strip()
    a_cells = set()
    for t in a_ts:
        a_cells |= t.cells
    head = (" ".join(sorted(p_cells)) + " ") if (p_cells and not a_cells) else ""
    tail = (" %s에" % dest_ko(p_box)) if (a_box is None and p_box is not None) else ""
    return (head + answer + tail).strip()


# ------------------------------------------------------------------ 계획 (규칙 → LLM, 2026-12-07 순서 바꿈)
ORDER_RE = re.compile(r"(먼저|그\s*다음|다음에|다음으로|그리고 나서|그런 다음|이어서|그\s*후에|마지막)")


def is_ordered(command):
    """'먼저 … 그다음 …' 처럼 순서를 말한 명령인가 (R4). 이런 계획은 잠시 치우기 때문에 순서를 바꾸지 않는다 (2026-12-08)."""
    return bool(ORDER_RE.search(command or ""))


def clarify_options(out, scene, command=""):
    """되묻기(clarify)에 사용자가 고를 답 후보를 붙인다 (2026-12-08). 질문의 종류로 정한다: 상자를 묻는 질문 → 왼쪽/오른쪽 상자·빈 칸,
    물체를 묻는 질문 → 장면의 물체 이름(같은 종류가 여럿이면 칸 이름을 붙임), 여럿 중 어느 것 → 그 칸들·전부. 답은 규칙 파서가 읽을 수 있는 짧은 말.
    LLM 이 options 를 이미 주었으면 그대로 둔다(빈 것·문자열 아닌 것은 지운다)."""
    if isinstance(out, dict) and out.get("status") == "ok" and is_ordered(command):
        out["ordered"] = True
    if out.get("status") != "clarify":
        out.pop("options", None)
        return out
    given = [str(o).strip() for o in (out.get("options") or []) if isinstance(o, (str, int, float)) and str(o).strip()]
    if given:
        out["options"] = given[:6]
        return out
    q = out.get("question") or ""
    objs = (scene or {}).get("objects") or []
    by_cls = {}
    for o in objs:
        by_cls.setdefault(o.get("class"), []).append(o)
    names = []
    for o in objs:
        nm = KO_NAME.get(o.get("class"), o.get("class"))
        if len(by_cls.get(o.get("class"), [])) > 1 and o.get("cell"):
            nm = "%s 칸의 %s" % (o["cell"], nm)
        if nm not in names:
            names.append(nm)
    opts = []
    if "어느 것을" in q and "칸에 놓을까요" in q:                        # "건전지 2개 중 어느 것을 P4 칸에"
        m = re.findall(r"P[1-6]", q.split("칸으로 답해")[-1]) if "칸으로 답해" in q else []
        opts = ["%s 거" % c for c in m] or names
    elif "전부 옮길까요" in q:                                          # "P3 칸에 물체가 2개(…) 있습니다. 전부 옮길까요, 어느 것을"
        m = re.search(r"\((.*?)\)", q)
        opts = ["전부"] + ([w.strip() for w in m.group(1).split(",")] if m else names)
    elif "어떤 물체" in q or "그거" in q or "어느 물체" in q:             # 물체부터 (상자도 빠졌으면 다음 되묻기에서 상자를 고른다)
        opts = names + (["전부"] if len(objs) > 1 else [])
    elif "어느 상자" in q or "어디에" in q:
        opts = ["왼쪽 상자에", "오른쪽 상자에"]
        used = set(o.get("cell") for o in objs if o.get("cell"))
        opts += ["%s 칸에" % c for c in ("P1", "P2", "P3", "P4", "P5", "P6") if c not in used][:2]
    out["options"] = opts[:6]
    return out


def plan(command, scene, cfg=None, log=None, feedback=None, history=None, rules_command=None):
    """계획 한 번. 반환 (출력 dict, 정보 dict: source, model, latency_s, error).
    history: 이번 대화의 앞 turn [(사용자 글, 응답 dict)] (LLM 에 그대로). rules_command: 규칙 파서가 읽을 글(앞 명령 + 답을 이은 것, 없으면 command).
    순서(cfg llm.order 또는 DOFBOT_LLM_ORDER): "rules_first"(기본) 는 규칙 파서가 명령을 다 알아들었으면(sure) 그 결과를 쓰고, 모르는 낱말이 남을 때만
    LLM 을 부른다. "llm_first" 는 이전 방식(LLM → 실패하면 규칙). 재계획(feedback)은 규칙 결과가 검증에 걸린 경우이므로 항상 LLM 에 묻는다."""
    info = {"source": None, "model": None, "latency_s": 0.0, "error": None}
    l = (cfg or {}).get("llm") or {}
    use_llm = (l.get("backend", "cloud") != "rules")
    order = os.getenv("DOFBOT_LLM_ORDER") or l.get("order", "rules_first")
    rc = rules_command or command
    if use_llm and order == "rules_first" and not feedback:
        ok, rest = sure(rc)
        if ok:
            t0 = time.time()
            out = RulePlanner().plan(rc, scene)
            info.update(source="rules", model="rules", latency_s=time.time() - t0)
            if log:
                log("규칙 파서(확실): %s" % json.dumps(out, ensure_ascii=False)[:200])
            prev_q = (history[-1][1] or {}).get("question") if history and isinstance(history[-1][1], dict) else None
            if out.get("status") == "clarify" and prev_q and out.get("question") == prev_q:
                # 답을 받았는데 규칙 파서가 같은 질문을 되풀이한다: 답을 반영하지 못한 것이므로 LLM 에 대화째로 넘긴다 (2026-12-08 실물: 되묻기 루프)
                if log:
                    log("규칙 파서가 같은 질문을 반복 → LLM 에 대화를 넘긴다")
            else:
                return clarify_options(out, scene, command), info
        pre = RulePlanner().plan(rc, scene)
        if pre.get("status") == "refuse" and ("할 수 없는 동작" in pre.get("reason", "") or "다루는 물체가 아닙니다" in pre.get("reason", "")):
            info.update(source="rules", model="rules", latency_s=0.0)   # 안내문 R6-3: 없는 물체·할 수 없는 동작은 규칙으로 확정 거부 (2026-12-08: Ollama 3B 가 되묻기로 바꿈)
            if log:
                log("규칙 파서가 모르는 말 %r 이지만 거부로 확정: %s" % (rest, pre.get("reason")))
            return clarify_options(pre, scene, command), info
        if log:
            log("규칙 파서가 모르는 말 %r → LLM 에 묻는다" % rest)
    if use_llm and backend(cfg) is not None:
        msgs = messages(command, scene, history)
        if feedback:
            msgs.append({"role": "user", "content": json.dumps({"validation_error": feedback, "instruction": "같은 명령을 오류를 고쳐 다시 계획하라. JSON 만 출력."}, ensure_ascii=False)})
        try:
            out, model, dt = call_llm(msgs, cfg)
            info.update(source="llm", model=model, latency_s=dt)
            if log:
                log("LLM %s %.1f초: %s" % (model, dt, json.dumps(out, ensure_ascii=False)[:300]))
            return clarify_options(out, scene, command), info
        except Exception as e:
            info["error"] = str(e)
            if log:
                log("LLM 실패 (%s) → 규칙 파서로 전환" % e)
    elif use_llm and log:
        log("LLM 미설정 → 규칙 파서")
    t0 = time.time()
    out = RulePlanner().plan(rules_command or command, scene)
    info.update(source="rules", model="rules", latency_s=time.time() - t0)
    return clarify_options(out, scene, command), info
