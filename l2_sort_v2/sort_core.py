# -*- coding: utf-8 -*-
"""L2 고정 규칙 분류 v2 의 화면 없는 부분: 규칙 해석, 설정, 검출 정리, 순서 결정, 경로 계획, 구동, 작업 스레드.

v2 (2026-11-24): 경유점마다 멈추던 움직임을 없애려고 구동을 바꿨다. 경유점이 여럿인 단계를 하나의 궤적으로 이어서
움직이는 TrajRunner 가 기본이고(run_plan 의 traj 분기), 한 관절씩 움직이는 StepRunner 는 --step 으로 남겼다.
v1 의 --smooth(FlowRunner) 는 집게 단계용으로만 쓰고, --stream(StreamRunner) 은 TrajRunner 에 흡수했다. 원본은 ~/src/l2_sort.

화면은 sort_ui.py, 가상 장면은 sim_world.py 에 있다. Python 3.6 호환.

좌표·기구학·경로 검사·구동은 calib/homography/pick_yolo.py 의 것을 그대로 쓴다
(object_xy, grasp_point, plan_path, with_orders, check_path, Runner, SmoothRunner).
이 파일이 더하는 것
  - 규칙 글("정상 제품은 우측, 결함 제품은 좌측")을 읽어 물체마다 상자를 정한다
  - 순서: (1번 축에서 물체까지 거리) + (물체에서 그 물체의 상자까지 거리)가 가장 작은 것부터
  - 들고 지나가는 길 근처에 키 큰 물체가 있으면 이동 높이를 올리고, 올릴 수 없으면 그 물체를 뒤로 미룬다
  - 물체별 집기·놓기 값은 sort_config.json 의 "objects" 로 바꾼다 (코드 수정 없이)
  - 정지 요청을 경유점 사이에서 확인한다 (화면의 정지 버튼)
"""
from __future__ import print_function
import copy
import json
import math
import os
import sys
import threading
import time
import types

try:
    import queue
except ImportError:                                  # pragma: no cover
    import Queue as queue

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
for _p in (os.path.join(SRC, "final_20261119_82tlth"), os.path.join(SRC, "servo_ui"),
           os.path.join(SRC, "calib", "homography")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CONFIG_PATH = os.path.join(HERE, "sort_config.json")
NORMAL = ("battery", "wood_cube", "eraser", "vita500", "pingpong_ball", "paper_cup")
DEFECT_BASE = {"defect_cap": "vita500", "defect_label": "vita500", "defect_dent": "pingpong_ball",
               "defect_stain": "wood_cube", "defect_crush": "paper_cup"}
KO = {"battery": "건전지", "wood_cube": "원목큐브", "eraser": "지우개", "vita500": "비타500",
      "pingpong_ball": "탁구공", "paper_cup": "종이컵", "defect_cap": "병(뚜껑 없음)",
      "defect_label": "병(라벨 손상)", "defect_dent": "탁구공(찌그러짐)", "defect_stain": "원목(얼룩)",
      "defect_crush": "종이컵(찌그러짐)", "defect": "결함(품목 추정)"}
DEST_KO = {"right": "우측", "left": "좌측", "center": "중앙", "skip": "제외"}
# 영상에 그릴 때·7클래스 'defect' 의 품목 추정에 쓰는 대략의 겉모양 (바닥 반지름, 윗 반지름, 높이 mm)
DIM = {"battery": (7, 2.5, 49), "eraser": (10, 10, 11), "wood_cube": (15, 15, 30), "pingpong_ball": (19.5, 19.5, 39),
       "vita500": (21.5, 14, 140), "paper_cup": (25.5, 36, 71)}        # 실측 2026-12-04 (상자 모양은 짧은 변 반지름). 그리기·높이용, 좌표는 pick_yolo.OBJ 모델
GUESS_KINDS = ("vita500", "paper_cup", "pingpong_ball", "wood_cube")     # 불량이 있는 품목

DEFAULT_CONFIG = {
    "rule_text": "정상 제품은 우측, 결함 제품은 좌측",
    "boxes": {"right": [45, -215], "left": [45, 215], "center": None},   # 로봇 좌표 (x 정면, y 왼쪽) mm
    "conf": 0.6,
    "marker_refresh": True,      # 촬영마다 화면의 매트 마커로 카메라 자세를 다시 푼다 (calib_bridge.refresh). false 면 저장 보정만 쓴다
    "cap_edge_px": 3,            # 병 박스 윗변이 화면 위 이 픽셀 안이면 뚜껑 판정 보류(정상 병으로 봄). 0 이면 모델 판정 그대로
    "cap_look": {"enable": True, "max_bottles": 3, "settle_s": 1.0, "speed": 20.0},   # 보류된 병을 확인 자세에서 다시 보기 (cap_look.py)
    "order": {"w_near": 1.0, "w_box": 1.0},
    "retries": 1,                # 같은 물체를 놓쳤을 때 다시 시도하는 횟수
    "max_items": 12,
    "clearance": {"track_mm": 50, "margin_mm": 15, "neighbor_mm": 55},
    "objects": {},               # 물체별 집기·놓기 값 (pick_yolo.OBJ 를 덮어씀)
    "learned": None,             # 시뮬레이션 학습 정책 파일 (pick_yolo --learned 와 같음)
    "sim": {"tol_mm": 12, "jitter_px": 1.5, "on_table": 5, "scene": []},
}
OBJECT_KEYS = ("h", "z", "close", "close_max", "roll", "safe", "drop", "off", "speed", "rim_r", "r", "r_top", "soft")

PY = None


def load_pick(real_arm=False):
    """pick_yolo 를 한 번만 불러온다. 실제 팔을 쓰지 않을 때는 Arm_Lib 을 빈 모듈로 가려
    dofbot_arm 이 I2C 를 열지 않게 한다 (DRY-RUN)."""
    global PY
    if PY is None:
        if not real_arm and "Arm_Lib" not in sys.modules:
            sys.modules["Arm_Lib"] = types.ModuleType("Arm_Lib")
        import pick_yolo
        PY = pick_yolo
        keep_fine(pick_yolo)
    return PY


FINE_WP = {}            # 1° 로 반올림한 경유점 (서보 1~5 정수) -> 반올림하기 전 값. TrajRunner 가 motion.fine_path 일 때 쓴다
FINE_WP_MAX = 50000     # 이보다 많이 쌓이면 비운다 (못 찾은 경유점은 정수 값 그대로 쓰므로 비워도 동작은 같다)


def _remember(ints, floats):
    """반올림 전 값을 기억한다. 반올림하면 ints 가 되는 값(관절마다 0.5° 안)만 받는다."""
    if len(ints) == len(floats) and all(abs(float(f) - int(i)) <= 0.5 + 1e-6 for i, f in zip(ints, floats)):
        if len(FINE_WP) >= FINE_WP_MAX:
            FINE_WP.clear()
        FINE_WP[tuple(int(i) for i in ints)] = [float(f) for f in floats]


def fine_wp(s5):
    """경유점(서보 1~5 정수)의 반올림 전 값. 기억한 것이 없으면 정수 값 그대로."""
    f = FINE_WP.get(tuple(int(v) for v in s5))
    return list(f) if f else [float(v) for v in s5]


def keep_fine(P):
    """pick_yolo 가 경유점을 1° 로 반올림하기 전의 값을 FINE_WP 에 기억하게 한다. pick_yolo 의 계산과 돌려주는 값은 그대로다.
    계획의 경유점은 IK 해(ik_fixed)나 관절 보간 값(joint_path)을 정수로 반올림한 것이라, 매끈한 길 위에서 관절마다 ±0.5° 씩
    들쭉날쭉하다. 이어서 움직일 때 그 값을 그대로 따라가면 경유점마다 관절 속도가 오르내린다(그리퍼 끝으로는 2~3 mm 흔들림).
    - ik_fixed: 마지막에 부른 dofbot_kin.q_to_servo 의 결과(= 반올림 직전 값)를 기억한다
    - joint_path: 양 끝(기억한 값이 있으면 그 값)을 이은 관절 공간 직선 위의 점을 기억한다
    검출 스레드와 작업 스레드가 함께 부르므로 '마지막 결과'는 스레드마다 따로 둔다."""
    if getattr(P, "_fine_hooked", False):
        return
    q2s, ik0, jp0 = P.K.q_to_servo, P.ik_fixed, P.joint_path
    last = threading.local()

    def q_to_servo(q):
        out = q2s(q)
        last.v = out
        return out

    def ik_fixed(x, y, z, pitch, roll=0.0):
        last.v = None
        s5 = ik0(x, y, z, pitch, roll)
        got = getattr(last, "v", None)
        if s5 is not None and got is not None:
            _remember(s5, list(got)[:5])
        return s5

    def joint_path(a, b, max_step=None):
        out = jp0(a, b, max_step)
        fa, fb, n = fine_wp(a), fine_wp(b), len(out)
        for k, s5 in enumerate(out, 1):                                # 정수 값에서 0.5° 넘게 벗어나지 않게 자른다 (양 끝이 소수라 조금 다를 수 있다)
            _remember(s5, [min(i + 0.5, max(i - 0.5, p + (q - p) * k / float(n))) for i, p, q in zip(s5, fa, fb)])
        return out

    P.K.q_to_servo, P.ik_fixed, P.joint_path = q_to_servo, ik_fixed, joint_path
    P._fine_hooked = True
    seg0 = P.segment

    def segment(p0, p1, step=None, pitch0=None, roll=0.0):
        return ramp_segment(P, seg0, p0, p1, step, pitch0, roll)
    P.segment = segment


PITCH_RAMP = True       # sort_config.json 의 motion.pitch_ramp (apply_config). False 면 pick_yolo.segment 그대로
SPEED_MAX = 30.0        # 관절을 함께 움직이는 방식(FlowRunner·TrajRunner)의 속도 상한 deg/s. sort_config.json 의 motion.max_speed (apply_config)
SPEED_HARD = 60.0       # max_speed 로 올릴 수 있는 한계. 한 관절씩 방식(StepRunner)은 이동 규칙대로 30 그대로다


def ramp_segment(P, seg0, p0, p1, step=None, pitch0=None, roll=0.0):
    """pick_yolo.segment 와 같은 직선 경유점을 풀되, 그리퍼 기울기를 한 경유점에서 5° 씩 바꾸지 않고 여러 경유점에 걸쳐 서서히 바꾼다.
    pick_yolo.segment 는 기울기를 5° 단위로 고르고 지금 기울기로 못 가게 된 경유점에서 다음 기울기로 한 번에 넘어간다. 그 한 구간
    (약 8 mm)에서 2·3·4번이 14~20° 를 돌아야 해서, 관절 속도를 일정하게 따라가면 그리퍼 끝이 그 경유점에서 0.7~1초 멈춘 듯이
    보인다(2026-11-26 실물: 궤적 중간 점을 찍고 가는 것처럼 끊김). 여기서는 pick_yolo 가 고른 기울기 열에서 '넘어가는 경유점'들을
    찾아, 앞의 넘어간 점(또는 시작)부터 그 점까지 기울기를 직선으로 잇는다. 경유점의 위치(x, y, z)와 구간 끝의 기울기는 그대로다.
    한 경유점이라도 못 풀거나(IK 없음) 어느 구간의 관절 변화가 원래 방식의 최대보다 커지면 그 넘어가는 구간은 시작을 늦춰 다시
    해 보고, 그래도 안 되면 원래 방식 그대로 둔다. 돌려주는 값의 모양은 pick_yolo.segment 와 같다 (서보 목록, 마지막 기울기)."""
    sol0, last0 = seg0(p0, p1, step, pitch0, roll)
    if not PITCH_RAMP or len(sol0) < 2:
        return sol0, last0
    r0, r1 = math.hypot(p0[0], p0[1]), math.hypot(p1[0], p1[1])        # 경유점은 pick_yolo.segment 와 같은 식
    a0, a1 = math.atan2(p0[1], p0[0]), math.atan2(p1[1], p1[0])
    d = math.sqrt((r1 - r0) ** 2 + (0.5 * (r0 + r1) * (a1 - a0)) ** 2 + (p1[2] - p0[2]) ** 2)
    n = max(1, int(math.ceil(d / (step or P.SEG_STEP))))
    ks = list(range(0 if pitch0 is None else 1, n + 1))
    if len(ks) != len(sol0):
        return sol0, last0

    def point(k):
        t = k / float(n)
        r, a = r0 + (r1 - r0) * t, a0 + (a1 - a0) * t
        return r * math.cos(a), r * math.sin(a), p0[2] + (p1[2] - p0[2]) * t

    pitches, prev = [], pitch0                                         # pick_yolo 가 경유점마다 고른 기울기를 다시 구한다
    for k in ks:
        x, y, z = point(k)
        order = range(180, 89, -5) if prev is None else sorted(range(180, 89, -5), key=lambda q: (abs(q - prev), -q))
        for pitch in order:
            if P.ik_fixed(x, y, z, pitch, roll) is not None:
                break
        else:
            return sol0, last0
        pitches.append(pitch)
        prev = pitch
    if pitches[-1] != last0:
        return sol0, last0
    base = pitches[0] if pitch0 is None else pitch0
    if all(q == base for q in pitches):
        return sol0, last0                                             # 기울기가 안 바뀌는 구간
    before = None if pitch0 is None else P.ik_fixed(*(point(0) + (pitch0, roll)))

    def worst(sols):
        rows = ([before] if before is not None else []) + list(sols)
        return max([max(abs(q - p) for p, q in zip(a, b)) for a, b in zip(rows, rows[1:])] or [0.0])
    limit = worst(sol0)
    want = list(pitches)
    i0, cur = -1, base                                                 # i0: 앞의 넘어간 점의 자리 (-1 = 구간 시작 바로 앞)
    for i, q in enumerate(pitches):
        if q == cur:
            continue
        start = i0                                                     # start 다음 점부터 i 까지 cur -> q 로 직선
        while start < i - 1:
            trial = list(want)
            for m in range(start + 1, i + 1):
                trial[m] = cur + (q - cur) * (m - start) / float(i - start)
            sols = [P.ik_fixed(*(point(k) + (trial[j], roll))) for j, k in enumerate(ks[:i + 1])]
            if all(v is not None for v in sols) and worst(sols) <= limit + 1e-6:
                want = trial
                break
            start += max(1, (i - 1 - start + 1) // 2)                  # 안 되면 시작을 늦춘다
        i0, cur = i, q
    sols = [P.ik_fixed(*(point(k) + (want[j], roll))) for j, k in enumerate(ks)]
    if any(v is None for v in sols) or worst(sols) > limit + 1e-6:
        return sol0, last0
    return sols, last0


class Stopped(RuntimeError):
    pass


# ------------------------------------------------------------------ 규칙
_STATUS = [("비정상", "defect"), ("정상", "normal"), ("양품", "normal"), ("normal", "normal"),
           ("결함", "defect"), ("불량", "defect"), ("하자", "defect"), ("defect", "defect"),
           ("찌그러", "defect"), ("구겨", "defect")]
_KIND = [("건전지", "battery"), ("배터리", "battery"), ("battery", "battery"),
         ("원목", "wood_cube"), ("큐브", "wood_cube"), ("나무", "wood_cube"), ("wood", "wood_cube"), ("cube", "wood_cube"),
         ("지우개", "eraser"), ("eraser", "eraser"),
         ("비타500", "vita500"), ("비타", "vita500"), ("병", "vita500"), ("vita500", "vita500"), ("vita", "vita500"),
         ("bottle", "vita500"),
         ("탁구공", "pingpong_ball"), ("공", "pingpong_ball"), ("pingpong", "pingpong_ball"), ("ball", "pingpong_ball"),
         ("종이컵", "paper_cup"), ("컵", "paper_cup"), ("cup", "paper_cup")]
_CLASS = [("뚜껑", "defect_cap"), ("라벨", "defect_label"), ("얼룩", "defect_stain")]
_DEST = [("우측", "right"), ("오른", "right"), ("right", "right"), ("좌측", "left"), ("왼", "left"), ("left", "left"),
         ("중앙", "center"), ("가운데", "center"), ("center", "center"),
         ("제외", "skip"), ("그대로", "skip"), ("건너", "skip"), ("무시", "skip"), ("남겨", "skip"), ("skip", "skip")]
_ALL = [("모든", None), ("전부", None), ("나머지", None), ("all", None)]
_WORDS = sorted([(w, "s", v) for w, v in _STATUS] + [(w, "k", v) for w, v in _KIND] + [(w, "c", v) for w, v in _CLASS] +
                [(w, "d", v) for w, v in _DEST] + [(w, "a", v) for w, v in _ALL], key=lambda t: -len(t[0]))


class Rules(object):
    """규칙 글 -> [(상태 집합, 품목 집합, 클래스 집합, 상자)].
    글을 앞에서부터 읽으며 대상 낱말(정상·결함·품목 이름)을 모으다가 상자 낱말(우측·좌측·중앙·제외)이 나오면 규칙 하나로 묶는다.
    여러 규칙이 맞으면 더 구체적인 것(클래스 > 품목 > 상태), 같으면 뒤에 쓴 것을 따른다."""

    def __init__(self, text):
        self.text = text
        self.rules, self.errors = [], []
        low = text.lower()
        i, cur, seen = 0, None, False
        while i < len(low):
            for w, kind, val in _WORDS:
                if low.startswith(w, i):
                    if kind == "d":
                        if cur is None:
                            self.errors.append("'%s' 앞에 대상(정상·결함·품목)이 없습니다" % w)
                        else:
                            self.rules.append(dict(cur, dest=val))
                        cur = None
                    else:
                        if cur is None:
                            cur = dict(status=set(), kinds=set(), classes=set())
                        if kind != "a":
                            cur[{"s": "status", "k": "kinds", "c": "classes"}[kind]].add(val)
                        if kind == "c":
                            cur["status"].discard("defect")          # 클래스가 더 구체적
                    seen = True
                    i += len(w)
                    break
            else:
                i += 1
        if cur is not None:
            self.errors.append("마지막 대상에 상자(우측·좌측·중앙·제외)가 없습니다")
        if not seen or not self.rules:
            self.errors.append("규칙을 읽지 못했습니다. 예: 정상 제품은 우측, 결함 제품은 좌측")

    def resolve(self, status, base, cls):
        best, score = None, -1
        for r in self.rules:
            if r["status"] and status not in r["status"]:
                continue
            if r["kinds"] and base not in r["kinds"]:
                continue
            if r["classes"] and cls not in r["classes"]:
                continue
            s = 4 * bool(r["classes"]) + 2 * bool(r["kinds"]) + 1 * bool(r["status"])
            if s >= score:
                best, score = r["dest"], s
        return best

    def table(self):
        """화면 표시용: [(물체 이름, 상자)] 11종"""
        rows = []
        for c in NORMAL + tuple(sorted(DEFECT_BASE)):
            st = "normal" if c in NORMAL else "defect"
            rows.append((c, self.resolve(st, DEFECT_BASE.get(c, c), c)))
        return rows

    def summary(self):
        groups = {}
        for c, d in self.table():
            groups.setdefault(d, []).append(KO[c])
        parts = []
        for d in ("right", "left", "center", "skip", None):
            if d in groups:
                parts.append("%s: %s" % (DEST_KO.get(d, "규칙 없음(제외)"), ", ".join(groups[d])))
        return "\n".join(parts)


# ------------------------------------------------------------------ 설정
def load_config(path=None):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    path = path or CONFIG_PATH
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
            if k.startswith("_"):
                continue
            if isinstance(v, dict) and isinstance(cfg.get(k), dict) and k != "objects":
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def apply_config(cfg):
    """설정의 물체별 값·상자 좌표를 pick_yolo 에 반영한다. 정상 품목 값은 같은 품목의 불량에도 적용한다
    (불량 이름으로 따로 적으면 그 값이 우선). 바뀐 항목 목록을 돌려준다."""
    P = load_pick()
    changed = []
    if cfg.get("learned"):
        path = cfg["learned"] if os.path.isabs(cfg["learned"]) else os.path.join(SRC, "calib", "homography", cfg["learned"])
        P.apply_learned(path)
        for d, b in DEFECT_BASE.items():                          # 학습 정책은 정상 품목에만 들어 있다
            for k in ("z", "close", "speed"):
                P.OBJ[d][k] = P.OBJ[b][k]
    objs = cfg.get("objects") or {}
    for name in list(NORMAL) + sorted(DEFECT_BASE):
        for src in (DEFECT_BASE.get(name), name):
            for k, v in (objs.get(src) or {}).items():
                if k.startswith("_"):
                    continue
                if k not in OBJECT_KEYS:
                    raise ValueError("sort_config.json objects.%s: 모르는 항목 '%s' (쓸 수 있는 항목: %s)" % (src, k, ", ".join(OBJECT_KEYS)))
                v = tuple(v) if k == "off" else v
                if P.OBJ[name].get(k) != v:
                    P.OBJ[name][k] = v
                    changed.append("%s.%s=%s" % (name, k, v))
    for name, o in P.OBJ.items():
        if not 0 <= int(o["close"]) <= 180:
            raise ValueError("%s: 서보6 닫힘 %s 가 0~180 밖" % (name, o["close"]))
        if o.get("close_max") is not None and not int(o["close"]) <= int(o["close_max"]) <= 180:
            raise ValueError("%s: close_max %s 는 close(%s) 이상 180 이하여야 함" % (name, o["close_max"], o["close"]))
        if not (5 <= o["z"] <= o["safe"] and o["drop"] >= 5):
            raise ValueError("%s: 높이 값 오류 (5 <= z <= safe, drop >= 5 이어야 함): z %s, drop %s, safe %s"
                             % (name, o["z"], o["drop"], o["safe"]))
    for k, v in cfg["boxes"].items():
        P.BOX[k] = tuple(v) if v else None
    # 그리퍼 끝 높이 보정: 실물이 계획보다 높게(+) 또는 낮게(-) 오는 만큼을 반대로 넣는다 (-15 = 끝을 15 mm 더 내림).
    # 처짐 보정(dofbot_arm.CORR_Z)의 상수항에 더하고, 기구학 높이를 쓰는 검사(작업 영역 하한, 경로 검사의 tip_z)는
    # 같은 만큼 옮겨 보정 전과 같은 기준으로 판정하게 한다.
    global PITCH_RAMP, SPEED_MAX
    PITCH_RAMP = bool((cfg.get("motion") or {}).get("pitch_ramp", MOTION["pitch_ramp"]))
    # 속도 상한: src/CLAUDE.md 이동 규칙은 30°/s 이하다. 2026-11-26 사용자 요청으로 이어서 움직이는 방식에서만 설정으로 올릴 수 있게 했다.
    top = float((cfg.get("motion") or {}).get("max_speed", MOTION["max_speed"]))
    if not 5.0 <= top <= SPEED_HARD:
        raise ValueError("motion.max_speed %s 가 5 ~ %.0f 밖" % (top, SPEED_HARD))
    SPEED_MAX = top
    fix = float(cfg.get("tip_z_fix_mm") or 0.0)
    if abs(fix) > 30:
        raise ValueError("tip_z_fix_mm %s 가 -30 ~ 30 밖" % fix)
    if not hasattr(P, "_z_base"):
        P._z_base = (P.arm.CORR_Z, P.arm.WORKSPACE["z"], P.tip_z)
    (c0, c1), (lo, hi), tip0 = P._z_base
    P.arm.CORR_Z = (c0 - fix, c1)
    P.arm.WORKSPACE["z"] = (lo + fix, hi)
    P.tip_z = (lambda s6: tip0(s6) - fix) if fix else tip0
    if fix:
        changed.append("tip_z_fix_mm=%s" % fix)
    return changed


def dump_objects():
    """지금 pick_yolo 에 들어 있는 정상 6종의 값을 설정 파일 모양으로"""
    P = load_pick()
    out = {}
    for n in NORMAL:
        o = P.OBJ[n]
        out[n] = {k: (list(o[k]) if k == "off" else o[k]) for k in ("z", "close", "close_max", "roll", "safe", "drop", "off", "speed", "rim_r") if k in o}
    return out


# ------------------------------------------------------------------ 검출 정리
def yolo_setting(cfg):
    """cap_look.yolo(yolo/fill/vote/off)·yolo_conf -> (mode, conf). merge 와 cap_look 이 같은 규칙으로 YOLO 분류를 쓴다 (2026-12-08)."""
    cl = cfg.get("cap_look") or {}
    return str(cl.get("yolo", "yolo")).lower(), float(cl.get("yolo_conf", 0.6))


def yolo_cap(cap, cls, score, mode, conf):
    """색 판정 cap(dict verdict·reason)에 YOLO 분류(cls: vita500 / defect_cap, score)를 결합한다.
    yolo: 색 판정을 쓰지 않고 YOLO 만(신뢰도 conf 미만이면 모름). fill: 색 판정이 모름일 때만 YOLO. vote: 어긋나면 모름. off: 색 판정 그대로."""
    if mode == "off" or cls not in ("vita500", "defect_cap"):
        return cap
    yv = "open" if cls == "defect_cap" else "cap"
    tag = "YOLO %s %.0f%%" % (cls, score * 100)
    if mode == "yolo":                                  # YOLO 만: 색 판정은 쓰지 않는다 (사용자 결정 2026-12-08). cap 은 비워도 된다
        if score < conf:
            return dict(verdict="unknown", reason="%s 는 신뢰도 낮아 모름" % tag)
        return dict(verdict=yv, reason="%s 로 정함" % tag)
    if score < conf:
        return dict(cap, reason=cap["reason"] + " / %s 는 신뢰도 낮아 무시" % tag)
    if cap["verdict"] == yv:
        return dict(cap, reason=cap["reason"] + " / %s 일치" % tag)
    if cap["verdict"] == "unknown":
        return dict(verdict=yv, reason=cap["reason"] + " / %s 로 정함" % tag)
    if mode == "vote":
        return dict(verdict="unknown", reason=cap["reason"] + " / %s 와 어긋나 모름" % tag)
    return dict(cap, reason=cap["reason"] + " / %s 와 어긋남(색 판정 우선)" % tag)


def merge(found, objects, conf, cap_edge, frame=None, cache=None, yolo=None):
    """프레임 하나의 검출을 found 에 합친다 (같은 물체는 겹침으로 판단해 신뢰도 높은 쪽).
    frame 을 주면 병(vita500 / defect_cap)의 뚜껑 유무를 YOLO 대신 dataset_v2/cap_check.py 로 정한다 (병 끝의 주황 비율과 폭):
      cap -> vita500, open -> defect_cap, unknown(한쪽 끝이 화면 밖) -> vita500 + 판정 보류.
    frame 이 없으면 이전 규칙(박스 윗변이 화면 위 cap_edge 픽셀 안이면 판정 보류)을 쓴다 (가상 장면).
    cache(list)를 주면 박스가 거의 그대로인 병은 앞 프레임의 판정을 다시 쓴다 (화면 미리보기용. 판정 한 번에 약 50 ms).
    yolo=(mode, conf) 를 주면(yolo_setting) 모델 분류를 쓴다(yolo_cap, 2026-12-08): 기본 yolo 모드는 색 검사를 돌리지 않고
    박스가 화면 위·좌·우 가장자리에 닿으면 보류(확인 자세행), 아니면 YOLO 분류. fill/vote 는 색 판정과 결합. 없으면 색 판정만."""
    P = load_pick()
    fresh = []
    for o in objects:
        o = dict(o)
        hit = []
        if o["class"] in P.cap_check.BOTTLE_CLASSES:
            o["yolo"] = o["class"]                            # 모델이 낸 분류(vita500 / defect_cap). 뚜껑 판정이 덮어써도 남긴다 (cap_look 의 보조 표)
            hit = [c for c in (cache or []) if max(abs(a - b) for a, b in zip(c[0], o["box"])) <= LYING_CACHE_PX]
        if frame is None and hit and cap_edge and o["class"] in ("vita500", "defect_cap"):
            cap = hit[0][1]                                   # 뚜껑 확인 자세(cap_look)에서 정한 판정 (가상 장면 포함)
            fresh.append((list(o["box"]), cap))
            o["cap"] = cap
            o["cap_unknown"] = cap["verdict"] == "unknown"
            o["class"] = "defect_cap" if cap["verdict"] == "open" else ("vita500" if cap["verdict"] == "cap" else o["class"])
        elif frame is not None and o["class"] in P.cap_check.BOTTLE_CLASSES and o["score"] >= conf:
            if hit:
                cap = hit[0][1]
            elif yolo and yolo[0] == "yolo":
                # YOLO 만(2026-12-08): 병 박스가 화면 위·왼쪽·오른쪽 가장자리에 닿으면 뚜껑·병목이 화면 밖일 수 있어 보류한다
                # (모델은 '윗부분이 화면 밖인 병 = 비타500' 으로 학습돼 잘린 병은 늘 정상으로 보므로 YOLO 분류로는 가를 수 없다).
                # 아래 가장자리만 닿은 것(가까이 선 병의 바닥)은 윗부분이 보이므로 YOLO 분류를 쓴다. 보류된 병은 cap_look 이 확인 자세에서 다시 본다.
                e = max(float(cap_edge or 0), 3.0)
                W = frame.shape[1]
                if o["box"][1] <= e or o["box"][0] <= e or o["box"][2] >= W - 1 - e:
                    cap = dict(verdict="unknown", reason="병 윗부분(또는 끝)이 화면 밖 -> 확인 자세에서 YOLO 로 다시 봄")
                else:
                    cap = yolo_cap(dict(verdict="unknown", reason=""), o["class"], float(o["score"]), yolo[0], yolo[1])
            else:
                res = P.cap_check.check_cap(frame, o["box"])
                cap = dict(verdict=res["verdict"], reason=res["reason"])
                if yolo:
                    cap = yolo_cap(cap, o["class"], float(o["score"]), yolo[0], yolo[1])
            fresh.append((list(o["box"]), cap))
            o["cap"] = cap
            o["cap_unknown"] = cap["verdict"] == "unknown"
            o["class"] = "defect_cap" if cap["verdict"] == "open" else "vita500"
        elif frame is None and cap_edge and o["class"] in ("vita500", "defect_cap") and o["box"][1] <= cap_edge:
            o["cap_unknown"] = True                       # 병 윗부분이 화면 밖 -> 뚜껑 유무를 알 수 없다
            o["class"] = "vita500"
        if o["score"] < conf:
            continue
        dup = [f for f in found if P.vision.iou(f["box"], o["box"]) > (0.5 if f["class"] == o["class"] else 0.7)]
        if dup:
            if o["score"] > dup[0]["score"]:
                dup[0].clear()
                dup[0].update(o)
        else:
            found.append(o)
    if cache is not None:
        cache[:] = fresh
    return found


def guess_base(box):
    """7클래스 모델의 'defect'(품목 미상)를 박스 크기로 품목 추정. 각 품목이 그 자리에 있을 때의 예상 박스와 비교한다."""
    P = load_pick()
    from calib_bridge import base_to_mat
    w, h = box[2] - box[0], box[3] - box[1]
    cut = box[1] <= 3
    best, err = None, 1e9
    for kind in GUESS_KINDS:
        spec = dict(P.OBJ[kind], name=kind)
        try:
            if spec.get("ref") == "box":
                # 상자 모델은 네 변을 다 맞추므로 맞춘 자세로 비교하면 늘 맞아 버린다 -> 박스 중심 자리에 몇 방향으로 세운 상자 중 가장 가까운 것과 비교
                x, y = P.pix2base(None, (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, spec["h"] / 2.0)
                X, Y = base_to_mat(x, y)
                bs = [P._box_box(X, Y, yaw, spec["L"], spec["W"], spec["h"]) for yaw in (0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5)]
            else:
                x, y = P.object_xy(box, spec)
                X, Y = base_to_mat(x, y)
                bs = [P._cyl_box(X, Y, spec["r"], spec.get("r_top", spec["r"]), spec["h"], spec.get("profile"))]
        except Exception:
            continue
        for b in bs:
            ew = abs(w - (b[2] - b[0])) / max(1.0, b[2] - b[0])
            eh = 0.0 if cut and b[1] <= 3 else abs(h - (b[3] - b[1])) / max(1.0, b[3] - b[1])
            if ew + eh < err:
                best, err = kind, ew + eh
    return best


LYING_CACHE_PX = 8     # 화면 미리보기: 박스가 이 픽셀 안에서만 움직였으면 누운 병 판정·좌표 계산을 다시 하지 않는다


_POSE = {"t": 0.0, "n": None, "dx": 0.0, "dy": 0.0}


def refresh_pose(frame, cfg, log=None, min_gap=0.0):
    """촬영한 프레임의 매트 마커로 카메라 자세를 다시 푼다 (cfg marker_refresh). 반환: 자세가 1 mm 넘게 바뀌었으면 True.
    min_gap 초 안에 다시 부르면 건너뛴다(미리보기용). 결과가 바뀌면(마커 수·이동량) log 로 알린다."""
    if frame is None or not cfg.get("marker_refresh", True):
        return False
    now = time.time()
    if min_gap and now - _POSE["t"] < min_gap:
        return False
    _POSE["t"] = now
    from calib_bridge import refresh, LAST_REFRESH
    try:
        n = int(refresh(frame))
    except Exception as exc:
        if log and _POSE["n"] != -1:
            log("[주의] 마커 자세 갱신 실패: %s (저장 보정 사용)" % exc)
        _POSE["n"] = -1
        return False
    if n == 0:
        if log and (_POSE["n"] != 0 or not min_gap):          # 옮기기 직전 촬영(min_gap 0)에서는 매번 알린다
            log("[주의] 화면에 등록된 마커가 2개 미만(보임 %s): 카메라 자세를 갱신하지 못해 %s. 물체가 마커(12·13·18·19)를 가리면 생긴다" %
                (LAST_REFRESH.get("known") or "없음", "저장 보정을 씁니다" if _POSE["n"] is None else "앞서 푼 자세를 그대로 씁니다"))
        _POSE["n"] = 0
        return False
    dx, dy = LAST_REFRESH["dx"], LAST_REFRESH["dy"]
    moved = math.hypot(dx - _POSE["dx"], dy - _POSE["dy"]) > 1.0
    if log and (moved or _POSE["n"] != n or not min_gap):
        log("마커 %d개(%s)로 카메라 자세 갱신: 저장 보정 대비 화면 가운데 지면 점 (X %+.1f, Y %+.1f) mm" % (n, LAST_REFRESH.get("known"), dx, dy))
    _POSE.update(n=n, dx=dx, dy=dy)
    return moved


def bottle_mask(frame, box, base, spec, lcfg):
    """박스가 화면 좌·우 가장자리에 걸린 병이면 색 실루엣(lying._mask)을 화면 크기 bool 로 돌려준다 (object_xy 의 실루엣 맞춤용). 아니면 None."""
    if frame is None or base != "vita500" or spec.get("ref") != "fit":
        return None
    P = load_pick()
    cut = P.box_cut(box)
    if sum(1 for c in cut[:3] if not c) >= 2:
        return None
    import lying
    import numpy as np
    got = lying._mask(frame, box, lcfg["color_thr"], lcfg["dark_thr"], lcfg["dark_sat"])
    if got is None:
        return None
    mk, (x0, y0) = got
    import cv2
    # 병 위를 가로지르는 케이블 같은 가늘고 긴 가로 덩어리를 뗀다 (세로 열림: 높이 21 px 미만인 것은 사라짐. 병은 어디서나 그보다 높다)
    mk = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN, np.ones((21, 1), np.uint8)).astype(bool)
    # 잘리지 않은 쪽에서 덩어리가 박스 바깥 여백(pad 4 px)까지 닿는 행은 병이 아닌 것(테이블·케이블)이 이어진 행이다: 그 행은 뺀다
    if not cut[0] and mk.shape[1] > 2:
        mk[mk[:, 0], :] = False
    if not cut[1] and mk.shape[1] > 2:
        mk[mk[:, -1], :] = False
    full = np.zeros(frame.shape[:2], bool)
    full[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]] = mk
    return full


def analyse(dets, rules, cfg, frame=None, cache=None):
    """검출 목록 -> 물체 목록. 물체마다 판정(정상/결함), 품목, 좌표, 목적 상자, 집는 점, 비용(순서 기준)을 붙인다.
    frame 을 주면 병이 누웠는지 영상으로 판정해(lying.find) 누운 병은 몸통을 위에서 가로로 잡는 값으로 바꾼다.
    cache(list)를 주면 박스가 거의 그대로인 물체는 앞 프레임의 누운 병 판정과 좌표를 다시 쓴다
    (화면 미리보기용: 매번 다시 계산하면 화면이 끊긴다. 옮기기 직전 검출에는 주지 않아 항상 새로 계산한다)."""
    P = load_pick()
    from calib_bridge import base_to_mat, mat_to_base
    import lying
    lcfg = dict(lying.DEFAULT)
    lcfg.update({k: v for k, v in (cfg.get("lying") or {}).items() if not k.startswith("_")})
    fresh = []
    items = []
    for o in dets:
        cls = o["class"]
        status = "normal" if cls in NORMAL else "defect"
        base = cls if cls in NORMAL else DEFECT_BASE.get(cls)
        guessed = False
        if cls == "defect":
            base, guessed = guess_base(o["box"]), True
        it = dict(cls=cls, score=float(o["score"]), box=[float(v) for v in o["box"]], status=status, base=base,
                  guessed=guessed, cap_unknown=bool(o.get("cap_unknown")), cap=o.get("cap"), yolo=o.get("yolo"), xy=None, mat=None, gp=None, dest=None,
                  ok=False, note="", cost=None, spec=None, h=DIM.get(base, (0, 0, 30))[2])
        items.append(it)
        src = P.OBJ.get(cls) or P.OBJ.get(base)
        if src is None:
            it["note"] = "집기 값 없음"
            continue
        spec = dict(src, name=cls)
        it["spec"] = spec
        hit = [c for c in (cache or []) if c[0] == cls and max(abs(a - b) for a, b in zip(c[1], o["box"])) <= LYING_CACHE_PX]
        if hit:
            ly, xy = hit[0][2], hit[0][3]
        else:
            ly = lying.find(frame, o["box"], P._mapper(), lcfg) if base == "vita500" and frame is not None else None
            xy = None if ly else P.object_xy(o["box"], spec, bottle_mask(frame, o["box"], base, spec, lcfg))   # 원기둥 맞춤(병·컵)은 한 번에 수십 ms 걸린다
        fresh.append((cls, list(o["box"]), ly, xy))
        if ly:
            # 누운 병: 몸통(Ø45) 가운데를 위에서 잡는다. 손가락이 병 축에 수직으로 닫히게 손목을 돌린다
            it["xy"] = mat_to_base(*ly["center"])
            for k in ("ref", "rim_r"):
                spec.pop(k, None)
            spec.update(z=lcfg["z"], close=int(lcfg["close"]), safe=lcfg["safe"], drop=lcfg["drop"], speed=lcfg["speed"], off=(0, 0),
                        roll=int(round(lying.wrist_roll(it["xy"], ly["axis_deg"], lcfg["roll_sign"]))))
            it.update(lying=ly, h=2 * lcfg["radius_mm"])
        else:
            it["xy"] = xy
        it["mat"] = base_to_mat(*it["xy"])
        dest = rules.resolve(status, base, cls)
        it["dest"] = dest
        if dest is None:
            it["note"] = "규칙 없음"
        elif dest == "skip":
            it["note"] = "규칙: 제외"
        elif P.BOX.get(dest) is None:
            it["note"] = "%s 상자 좌표 없음" % DEST_KO.get(dest, dest)
        else:
            spec["box"] = dest
            it["gp"] = P.grasp_point(it["xy"][0], it["xy"][1], spec)
            if it["gp"] is None:
                it["note"] = "닿지 않음 (%.0f mm)" % math.hypot(*it["xy"])
            else:
                if ly:
                    it["gp"] = (it["gp"][0], it["gp"][1], "누운 병 몸통(%s)" % ly["why"])
                bx, by = P.BOX[dest]
                x, y = it["xy"]
                w = cfg["order"]
                it["cost"] = w["w_near"] * math.hypot(x, y) + w["w_box"] * math.hypot(x - bx, y - by)
                it["ok"] = True
    for n, it in enumerate(sorted([i for i in items if i["ok"]], key=lambda i: i["cost"])):
        it["rank"] = n + 1
    if cache is not None:
        cache[:] = fresh
    return items


def _track(p0, p1, n=24):
    """pick_yolo.segment 와 같은 반지름·방향각 보간으로 본 수평 이동 길"""
    r0, r1 = math.hypot(p0[0], p0[1]), math.hypot(p1[0], p1[1])
    a0, a1 = math.atan2(p0[1], p0[0]), math.atan2(p1[1], p1[0])
    return [((r0 + (r1 - r0) * k / float(n)) * math.cos(a0 + (a1 - a0) * k / float(n)),
             (r0 + (r1 - r0) * k / float(n)) * math.sin(a0 + (a1 - a0) * k / float(n))) for k in range(n + 1)]


def clearance(it, items, cfg):
    """(막힌 이유 또는 None, 필요한 이동 높이). 들고 가는 물체는 그리퍼 끝 아래로 spec z 만큼 매달린다."""
    P = load_pick()
    c, spec = cfg["clearance"], it["spec"]
    gx, gy = it["gp"][0], it["gp"][1]
    safe = float(spec["safe"])
    track = _track((gx, gy), P.BOX[spec["box"]])
    for o in items:
        if o is it or o["xy"] is None:
            continue
        ox, oy = o["xy"]
        if o["h"] > spec["z"] + 10 and math.hypot(ox - gx, oy - gy) < c["neighbor_mm"]:
            return "바로 옆에 키 큰 물체(%s) - 그것부터" % KO.get(o["cls"], o["cls"]), safe
        if min(math.hypot(ox - tx, oy - ty) for tx, ty in track) < c["track_mm"]:
            safe = max(safe, spec["z"] + o["h"] + c["margin_mm"])
    return None, safe


def same_object(a, b, tol=30.0):
    return a["base"] == b["base"] and a["xy"] is not None and b["xy"] is not None and \
        math.hypot(a["xy"][0] - b["xy"][0], a["xy"][1] - b["xy"][1]) <= tol


def plan_next(items, counts, fails, cfg, log=None, slot_uses=None, check=None):
    """다음에 옮길 물체와 경로. 비용이 작은 것부터 보되, 길이 막혔거나 경로 검사에 걸리면 다음 후보로 넘어간다.
    상자 자리는 가장 적게 쓴 것부터 보고, 닿지 않으면 다른 자리를 시도한다(slot_uses = {상자: [자리별 놓은 횟수]}).
    check: 경로 검사 함수 (기본 pick_yolo.check_path = 한 관절씩. 관절을 함께 움직이면 check_traj).
    반환: (물체, 집기 값(spec["slot"] = 상자 자리), 계획) 또는 None"""
    P = load_pick()
    look = list(P.arm.LOOK) + [P.GRIP_OPEN]
    for it in sorted([i for i in items if i["ok"]], key=lambda i: i["cost"]):
        if any(same_object(it, f) and f["n"] > cfg["retries"] for f in fails):
            it["note"] = "여러 번 놓쳐서 남김"
            continue
        why, safe = clearance(it, items, cfg)
        spec = dict(it["spec"])
        if why is None and safe > spec["safe"]:
            spec["safe"] = safe
            if P.grasp_point(it["xy"][0], it["xy"][1], spec) is None:
                why = "가는 길의 키 큰 물체를 넘을 높이(%.0f mm)에 닿지 않음" % safe
        if why is None:
            n = len(P.BOX_SLOTS)
            uses = (slot_uses or {}).get(spec["box"])
            first = counts.get(spec["box"], 0) % n
            order = sorted(range(n), key=lambda k: (uses[k], k)) if uses else [(first + k) % n for k in range(n)]
            skipped = []
            for slot in order:
                try:
                    plan = P.with_orders(P.plan_path(it["xy"][0], it["xy"][1], spec, slot), look)
                    bad = (check or P.check_path)(plan, look)
                    why = bad[0] if bad else None
                    retry = why is not None and why.startswith(("상자", "놓기", "관측"))
                except RuntimeError as e:
                    why = str(e)
                    retry = why.startswith("갈 수 없는 위치")          # 상자 자리나 들고 가는 길. 물체 자체가 닿지 않으면 다른 자리도 소용없다
                if why is None:
                    spec["slot"] = slot
                    break
                skipped.append("%d번째(%s)" % (slot + 1, why))
                if not retry:
                    break
            if why is None and skipped and log:
                log("  %s 상자 자리 건너뜀: %s -> %d번째 자리 사용" % (DEST_KO.get(spec["box"], spec["box"]), ", ".join(skipped), spec["slot"] + 1))
            elif why is not None and len(skipped) > 1:
                why = "%s 상자의 모든 자리에 놓을 수 없음: %s" % (DEST_KO.get(spec["box"], spec["box"]), ", ".join(skipped))
        if why is None:
            return it, spec, plan
        it["note"] = why
        if log:
            log("  %s 미룸: %s" % (KO.get(it["cls"], it["cls"]), why))
    return None


# ------------------------------------------------------------------ 구동
def fake_arm_factory(start):
    from selftest import FakeArm                   # servo_ui/selftest.py: 읽은 직후 같은 서보 쓰기 무시까지 흉내 내는 가짜 팔

    class FineFakeArm(FakeArm):
        """소수 각도(motion.fine)도 받는 가짜 팔. Arm_Lib 은 각도를 int(2200 * 각도 / 180 + 900) 으로 바꾸므로 소수 각도를
        그대로 받는다(시간만 int 여야 한다). servo_ui 의 FakeArm 은 int 가 아니면 거부하므로 그 검사만 바꾼다."""

        def Arm_serial_servo_write(self, j, angle, ms):
            assert isinstance(angle, (int, float)) and isinstance(ms, int), "시간이 int 가 아님"
            if isinstance(angle, int):
                return FakeArm.Arm_serial_servo_write(self, j, angle, ms)
            if self.last == ("read", j):
                self.ignored.append((j, angle))
                self.last = None
                return
            self.last = None
            self._go(j, angle, ms)
            self.writes.append((time.monotonic(), j, angle, ms))

        def Arm_serial_servo_write6(self, s1, s2, s3, s4, s5, s6, ms):
            values = (s1, s2, s3, s4, s5, s6)
            assert all(isinstance(v, (int, float)) for v in values) and isinstance(ms, int), "시간이 int 가 아님"
            if all(isinstance(v, int) for v in values):
                return FakeArm.Arm_serial_servo_write6(self, s1, s2, s3, s4, s5, s6, ms)
            if s1 > 180 or s2 > 180 or s3 > 180 or s4 > 180 or s5 > 270 or s6 > 180:
                return
            last, self.last = self.last, None
            for j, v in zip(range(1, 7), values):
                if last == ("read", j):
                    self.ignored.append((j, v))
                    continue
                self._go(j, v, ms)
            self.writes.append((time.monotonic(), 0, values, ms))

    def make():
        return FineFakeArm({j + 1: float(v) for j, v in enumerate(start)})
    return make


class StepRunner(object):
    """기본: servo_ui 의 ServoWorker 로 한 번에 한 관절 (pick_yolo.Runner 와 같은 방식 + 정지 확인)."""
    smooth = False

    def __init__(self, speed, log, stop, arm_factory=None):
        P = load_pick(real_arm=arm_factory is None)
        from servo_worker import ServoWorker
        self.log, self.stop = log, stop
        self.events = queue.Queue()
        kw = dict(arm_factory=arm_factory, lock_path=None) if arm_factory else {}
        self.w = ServoWorker(self.events, execute=True, speed=min(30.0, speed), **kw)
        self.w.start()
        self.w.request_connect()
        t0 = time.time()
        while self.w.bus is None or not self.w.readings:
            self.drain()
            if not self.w.is_alive() or time.time() - t0 > 10:
                self.w.shutdown()
                raise RuntimeError("팔 연결 실패 (servo_ui 나 다른 구동 스크립트가 켜져 있으면 닫으세요)")
            time.sleep(0.05)
        time.sleep(0.3)
        self.drain()
        self._timeout = P.MOVE_TIMEOUT
        self._tol = P.ARRIVE_TOL

    def drain(self):
        while True:
            try:
                kind, data = self.events.get_nowait()
            except queue.Empty:
                return
            if kind == "log" and "완료" not in data:
                self.log("[servo] " + data)

    def angles(self):
        return [self.w.readings[j]["angle"] if self.w.readings[j]["status"] == "ok" else None for j in range(1, 7)]

    def usable(self):
        return all(self.w.baseline[j] is not None for j in range(1, 7))

    def set_speed(self, v):
        self.w.speed = max(1.0, min(30.0, float(v)))

    def move(self, joint, angle, check=True):
        start = self.w.readings[joint]["angle"]
        if not self.w.request_target(joint, int(angle)):
            raise RuntimeError("%d번 %d° 요청 거부 (범위 밖 또는 토크 꺼짐)" % (joint, angle))
        limit = time.time() + abs(int(angle) - (start if start is not None else angle)) / self.w.speed + self._timeout
        while True:
            self.drain()
            if self.w.fault:
                raise RuntimeError(self.w.fault)
            if self.stop.is_set():
                self.w.request_stop()
                time.sleep(0.4)
                self.drain()
                raise Stopped("정지 요청: %d번 이동 중 멈춤" % joint)
            with self.w._mutex:
                pending = joint in self.w._pending
            if not pending and self.w.active is None:
                break
            if time.time() > limit:
                self.w.request_stop()
                raise RuntimeError("%d번 이동이 끝나지 않음" % joint)
            time.sleep(0.02)
        got = self.w.readings[joint]["angle"]
        if check and (got is None or abs(got - angle) > self._tol):
            raise RuntimeError("%d번 목표 %d° 인데 %s° - 정지" % (joint, angle, got))
        return got

    def go(self, s6, order, prev, carrying):
        """경유점 하나: order 순서로 한 관절씩. 집게를 닫을 때·물체를 쥐고 있을 때는 6번 도착 확인을 하지 않는다."""
        for j in order:
            closing = j == 5 and (s6[5] > prev[5] or carrying)
            self.move(j + 1, s6[j], check=not closing)
        return self.angles()

    def close(self):
        self.w.shutdown()
        self.w.join(3)
        self.drain()


GRIP_DPS = 150.0     # 집게(서보6) 이동 시간 계산용 속도 (deg/s). 실물은 0.4 초쯤에 약 120° 갔다 - 그보다 느리게 잡는다
GRIP_WAIT_N = 5      # 집게가 목표에 못 미쳤을 때 다시 읽는 횟수
GRIP_WAIT_S = 0.3    # 다시 읽기 전 기다리는 시간 (초)


class FlowRunner(object):
    """--smooth: 경유점마다 1~6번을 ServoBus.write6 으로 함께 보낸다 (pick_yolo.SmoothRunner 와 같은 방식).
    src/CLAUDE.md 이동 규칙의 예외 모드. hardware.lock, 속도 상한, 경유점마다 읽어 어긋나면 정지는 유지한다."""
    smooth = True

    def __init__(self, speed, log, stop, arm_factory=None, tscale=1.0):
        P = load_pick(real_arm=arm_factory is None)
        from arm_io import ServoBus, make_arm, JOINTS
        from servo_worker import HARDWARE_LOCK
        self.log, self.stop = log, stop
        self.speed = min(SPEED_MAX, float(speed))
        self.tscale = float(tscale) if arm_factory else 1.0          # 가짜 팔일 때만 시간 단축
        self.lock_file = None
        if arm_factory is None and os.path.isfile(HARDWARE_LOCK):
            import fcntl
            self.lock_file = open(HARDWARE_LOCK, "r")
            try:
                fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (IOError, OSError):
                self.lock_file.close()
                raise RuntimeError("다른 프로그램이 팔과 통신 중입니다(hardware.lock). servo_ui 를 닫으세요.")
        self.bus = ServoBus((arm_factory or make_arm)())
        self.joints = JOINTS
        self.readings = self.bus.read_all()
        self._tol, self._min_ms, self._settle = P.SMOOTH_TOL, P.SMOOTH_MIN_MS, P.SMOOTH_SETTLE_S

    def drain(self):
        pass

    def angles(self):
        return [self.readings[j]["angle"] if self.readings[j]["status"] == "ok" else None for j in self.joints]

    def usable(self):
        return all(v is not None for v in self.angles())

    def set_speed(self, v):
        self.speed = max(1.0, min(SPEED_MAX, float(v)))

    def go(self, s6, order, prev, carrying):
        if self.stop.is_set():
            raise Stopped("정지 요청: 경유점 사이에서 멈춤")
        cur = self.angles()
        closing = s6[5] > prev[5]
        dmax = max(abs(int(s6[i]) - cur[i]) for i in range(5))
        # 집게만 움직이는 경유점(놓기)은 1~5번 변화가 0 이라 최소 시간(250 ms)만 기다렸고, 그 사이 집게는 약 120° 밖에
        # 못 가서 "6번 목표 4° 인데 58°" 로 멈췄다(2026-11-24 실물). 집게가 가는 시간도 이동 시간에 넣는다.
        d6 = abs(int(s6[5]) - cur[5])
        t_ms = int(max(self._min_ms, dmax / self.speed * 1000, d6 / GRIP_DPS * 1000) / self.tscale)
        self.bus.write6({j: int(s6[j - 1]) for j in self.joints}, max(20, t_ms))
        time.sleep(t_ms / 1000.0 + (self._settle / self.tscale if closing else 0.0))
        self.readings = self.bus.read_all()
        now = self.angles()
        if any(v is None for v in now):
            raise RuntimeError("각도를 읽지 못한 관절이 있어 정지: %s" % now)
        for _ in range(GRIP_WAIT_N):                                 # 집게가 아직 열리는 중이면 조금 더 기다려 다시 읽는다
            if closing or carrying or abs(now[5] - int(s6[5])) <= self._tol:
                break
            time.sleep(GRIP_WAIT_S / self.tscale)
            self.readings[6] = self.bus.read(6)
            now = self.angles()
            if now[5] is None:
                raise RuntimeError("6번 각도를 읽지 못해 정지")
        for i in range(5 if (closing or carrying) else 6):
            if abs(now[i] - int(s6[i])) > self._tol:
                self.bus.write6({j: int(now[j - 1]) for j in self.joints}, 300)      # 읽은 위치에 멈춤
                raise RuntimeError("%d번 목표 %d° 인데 %d° - 명령이 무시되었거나 막힘, 정지" % (i + 1, int(s6[i]), now[i]))
        return now

    def close(self):
        try:
            self.bus.close()
        finally:
            if self.lock_file:
                self.lock_file.close()


MOTION = {"tick": 0.1, "ahead": 0.2, "tol": 15.0, "carry_speed": 15.0, "drop_deg": 4, "ramp": 0.6, "min_dur": 0.4, "settle": 0.3,
          "blend": 6.0, "blend_mm": 10.0, "scurve": True, "fine": True, "fine_path": True, "fillet": 2.0, "pitch_ramp": True, "max_speed": 30.0,
          "grip_settle": 0.4}
# grip_settle: 집기 단계 뒤 떨어뜨림 기준(grip_ref)을 읽기 전에 기다리는 시간(초). 유지 명령 직후에 읽으면 서보가 아직 가는 중이라
#   기준이 낮게 잡혀, 유지 각도까지 가는 정상 동작을 "더 닫힘"으로 보았다(실물 2026-11-28 종이컵 162 -> 167).
# sort_config.json 의 motion 으로 바꾼다. tick 명령 간격(초), ahead 몇 초 뒤의 위치를 목표로 보낼지, tol 이어서 움직이는 중 읽은 각도와
# 예상 차이 허용(deg), carry_speed 물체를 든 동안의 속도 상한(deg/s), drop_deg 쥔 뒤 6번이 이만큼 더 닫히면 떨어뜨림 의심,
# ramp 동작 시작·끝의 가속·감속 시간(초), min_dur 한 동작의 최소 이동 시간(초), settle 동작 끝에서 읽기 전 기다리는 시간(초),
# blend 이어진 단계가 꺾이는 모서리를 깎는 반지름(관절 최대 변화 deg, 0 이면 안 깎음), blend_mm 깎은 길이 그리퍼 끝이 모서리에서 벗어나도 되는 거리(mm)
# 2026-11-26 추가 (모두 끄면 2026-11-24 의 v2 와 같다. 그때는 ramp 를 0.4 로 되돌린다):
# scurve 가속·감속을 5차 다항식(최소 저크)으로 - 가속도가 계단처럼 바뀌지 않는다, fine 이어서 움직이는 명령을 1° 정수 대신 0.01° 로 보냄,
# fine_path 경유점을 1° 로 반올림하기 전의 값으로 따라감(keep_fine), fillet 경유점에서 꺾이는 방향을 둥글게 하는 창 너비(관절 deg, 0 이면 끔)
# pitch_ramp 직선 구간에서 그리퍼 기울기를 한 경유점에서 5° 씩 바꾸지 않고 여러 경유점에 걸쳐 서서히 바꿈(ramp_segment. 계획 자체가 바뀐다)
# max_speed 이어서 움직이는 방식의 속도 상한(deg/s, 5 ~ 60. 기본 30 = 이동 규칙의 상한). --speed 와 물체별 speed 배율은 이 값을 넘지 못한다


def profile(total, vmax, ramp, min_dur, scurve=False):
    """관절 공간 길이 total 을 최고 속도 vmax 로 가는 속도 프로파일. (이동 시간, 시각 -> 지난 거리 함수)
    scurve=False: 사다리꼴. ramp 초 동안 일정하게 가속해 vmax 에 이르고 같은 시간 감속한다. 짧은 이동은 vmax 에 못 미치는
    삼각형이 되고, 그래도 min_dur 보다 짧으면 min_dur 동안 3t²-2t³ 로 간다 (그때 최고 속도는 vmax 보다 낮다).
    scurve=True: 가속·감속 구간의 속도를 5차 다항식 10u³-15u⁴+6u⁵ (최소 저크 곡선, u = 구간 안의 시간 비율)로 올리고 내린다.
    구간의 시작과 끝에서 가속도가 0 이라 가속도가 계단처럼 바뀌지 않는다(사다리꼴은 가속 시작·끝에서 가속도가 갑자기 바뀐다).
    이동 시간은 사다리꼴과 같고(total / vmax + ramp), 최고 가속도는 1.875 x vmax / ramp 다. 짧은 이동은 구간 시간을 줄이고
    최고 속도를 낮추며(가속 구간 바로 뒤에 감속 구간), min_dur 보다 짧으면 동작 전체를 min_dur 동안 같은 5차 다항식으로 간다."""
    if scurve:
        return _profile_s(total, vmax, ramp, min_dur)
    a = vmax / ramp
    if total <= vmax * ramp:                                          # 삼각형
        tp = math.sqrt(total / a)
        dur = 2 * tp
        if dur < min_dur:
            dur = min_dur

            def s(t):
                u = min(1.0, max(0.0, t / dur))
                return total * u * u * (3 - 2 * u)
            return dur, s

        def s(t):
            t = min(dur, max(0.0, t))
            if t <= tp:
                return 0.5 * a * t * t
            return total - 0.5 * a * (dur - t) ** 2
        return dur, s
    dur = total / vmax + ramp                                         # 사다리꼴

    def s(t):
        t = min(dur, max(0.0, t))
        if t < ramp:
            return 0.5 * a * t * t
        if t <= dur - ramp:
            return 0.5 * a * ramp * ramp + vmax * (t - ramp)
        return total - 0.5 * a * (dur - t) ** 2
    return dur, s


def _ramp_dist(u):
    """속도가 10u³-15u⁴+6u⁵ 로 0 -> 1 이 되는 구간에서 u 까지 간 거리 (구간 시간 1, 최고 속도 1 기준. u=1 이면 0.5)"""
    return u ** 4 * (2.5 - 3.0 * u + u * u)


def _profile_s(total, vmax, ramp, min_dur):
    r, vp = float(ramp), float(vmax)
    if total < vmax * ramp:                                           # 순항 구간이 없다: 구간 시간과 최고 속도를 함께 줄인다
        r = math.sqrt(total * ramp / vmax)
        vp = total / r if r > 0 else 0.0
    dur = total / vp + r if vp > 0 else 0.0
    if dur < min_dur:                                                 # 아주 짧은 이동: 동작 전체를 5차 다항식으로
        dur = max(min_dur, 1.875 * total / vmax)

        def s(t):
            u = min(1.0, max(0.0, t / dur))
            return total * u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
        return dur, s

    def s(t):
        t = min(dur, max(0.0, t))
        if t < r:
            return vp * r * _ramp_dist(t / r)
        if t <= dur - r:
            return 0.5 * vp * r + vp * (t - r)
        return total - vp * r * _ramp_dist((dur - t) / r)
    return dur, s


def write6_fine(bus, angles, ms):
    """ServoBus.write6 과 같은 검사·순서로 1~6번을 함께 보내되 각도를 1° 정수로 자르지 않는다 (0.01° 로 반올림).
    Arm_Lib 은 각도를 int(2200 * 각도 / 180 + 900) 으로 서보 위치값으로 바꾸므로 소수 각도를 주면 위치값 1 칸(약 0.08°) 단위로
    움직인다. 1° 정수로 보내면 천천히 도는 관절이 한동안 서 있다가 1° 씩 건너뛴다. 시간(ms)은 int 로 넘긴다
    (Arm_Lib 안의 비트 연산 때문 - src/CLAUDE.md '명령 순서'). 범위 검사와 '읽은 직후 같은 서보 쓰기 방지'는 write6 과 같다."""
    from arm_io import JOINTS, LIMITS, MARGIN
    vals = {j: round(float(angles[j]), 2) for j in JOINTS}
    ms = int(ms)
    for j in JOINTS:
        lo, hi = LIMITS[j]
        if not lo - MARGIN <= vals[j] <= hi:
            raise ValueError("관절 %d 목표 %.2f° 가 범위 %d~%d° 밖" % (j, vals[j], lo - MARGIN, hi))

    def single_ok(j):
        return LIMITS[j][0] <= vals[j] <= LIMITS[j][1]

    again = bus.last_read
    if again is not None and not single_ok(again):
        again = next((j for j in JOINTS if single_ok(j)), None)
        if again is None:
            raise ValueError("모든 관절이 하한 밖이라 write6 을 안전하게 보낼 수 없음")
        bus.read(again)
    bus.arm.Arm_serial_servo_write6(*([vals[j] for j in JOINTS] + [ms]))
    bus.last_read = None
    if again is not None:
        time.sleep(0.01)
        bus.arm.Arm_serial_servo_write(again, vals[again], ms)
    return again


def path_fn(pts, cum, win=0.0):
    """꺾은선 pts (점마다 누적 거리 cum) 위의 위치 함수: 지난 거리 s -> 관절값 목록.
    win <= 0 이면 점 사이를 직선으로 잇는다(경유점에서 속도 방향이 꺾인다).
    win > 0 이면 거리 win(관절 deg) 창 안의 꺾은선 평균을 돌려준다(꺾은선의 적분을 미리 구해 정확히 계산). 직선 구간에서는 꺾은선과
    같고, 경유점에서는 꺾이는 대신 창 너비에 걸쳐 방향이 서서히 바뀐다(속도가 이어진다). 평균이라 꺾은선 바깥으로 튀지 않고
    지나는 속도도 꺾은선보다 빨라지지 않는다. 꺾은선에서 벗어나는 크기는 꺾임이 클수록 크고 win / 4 를 넘지 않는다.
    양 끝에서는 창을 줄여 시작·끝 점을 정확히 지난다."""
    import bisect
    n = len(pts) - 1
    total = cum[-1]

    def find(s):
        return min(n - 1, max(0, bisect.bisect_right(cum, s) - 1))

    def line(s):
        s = min(total, max(0.0, s))
        k = find(s)
        d = cum[k + 1] - cum[k]
        f = min(1.0, (s - cum[k]) / d) if d > 0 else 1.0
        return [p + (q - p) * f for p, q in zip(pts[k], pts[k + 1])]

    if win <= 0 or n < 1 or total <= 0:
        return line
    area = [[0.0] * len(pts[0])]                                      # area[k] = 0 ~ cum[k] 의 적분
    for k in range(n):
        d = cum[k + 1] - cum[k]
        area.append([a + 0.5 * (p + q) * d for a, p, q in zip(area[-1], pts[k], pts[k + 1])])

    def integ(s):
        s = min(total, max(0.0, s))
        k = find(s)
        d = cum[k + 1] - cum[k]
        x = s - cum[k]
        if d <= 0:
            return list(area[k])
        return [a + (p + 0.5 * (q - p) * x / d) * x for a, p, q in zip(area[k], pts[k], pts[k + 1])]

    def pos(s):
        s = min(total, max(0.0, s))
        h = min(float(win), 2.0 * s, 2.0 * (total - s))
        if h < 1e-6:
            return line(s)
        lo, hi = integ(s - 0.5 * h), integ(s + 0.5 * h)
        return [(b - a) / h for a, b in zip(lo, hi)]
    return pos


def traj_dip(pts, n=5):
    """모든 관절을 함께 움직여 꺾은선 pts 를 따라갈 때 그리퍼 끝의 최저 높이 (점 사이를 n 등분해 본다)"""
    P = load_pick()
    zmin = P.tip_z(pts[0])
    for a, b in zip(pts, pts[1:]):
        for k in range(1, n + 1):
            zmin = min(zmin, P.tip_z([p + (q - p) * k / float(n) for p, q in zip(a[:5], b[:5])]))
    return zmin


def check_traj(plan, start):
    """모든 관절을 함께 움직일 때(TrajRunner·FlowRunner) 작업대에 닿을 위험 검사. 기준은 pick_yolo.check_path 와 같다
    (경유점 사이에서 끝이 Z_FLOOR 아래로, 또는 양 끝 높이보다 Z_DIP 넘게 내려가면 안 됨). 문제 있으면 설명 목록."""
    P = load_pick()
    bad, prev = [], list(start)
    for label, rows in plan:
        for s6, _, _ in rows:
            zmin, za, zb = traj_dip([prev, s6]), P.tip_z(prev), P.tip_z(s6)
            if zmin < P.Z_FLOOR or zmin < min(za, zb) - P.Z_DIP:
                bad.append("%s: 이동 중 끝 높이 %.0f mm (시작 %.0f, 끝 %.0f)" % (label, zmin, za, zb))
            prev = s6
    return bad


class TrajRunner(FlowRunner):
    """v2 기본 모드: 경유점이 여럿인 단계(물체 위로, 내려가기, 들어올리기, 상자로, 상자에서, 관측 자세로)를 하나의 궤적으로
    이어서 움직인다 (traj). 경유점 꺾은선을 관절 공간에서 따라가되 시작·끝 ramp 초만 가감속(사다리꼴 속도, 최고 속도 = 설정 속도)하고,
    tick 간격으로 ahead 초 뒤의 위치를 write6 으로 보내 서보가 경유점마다 멈추지 않게 한다.
    집게만 움직이는 단계(그리퍼 열기·집기·놓기)는 FlowRunner.go 로 한 번에 보내고 읽어 확인한다.
    유지하는 안전 동작: hardware.lock 단독 점유, 속도 상한(물체를 든 동안 carry_speed), 읽은 직후 같은 서보 쓰기 방지(ServoBus),
    tick 마다 관절 하나씩 읽어 예상 위치와 tol 넘게 다르면 읽은 위치에 정지, 단계 끝에 1~6번을 읽어 목표와 다르면 정지, 정지 요청,
    쥔 뒤 집게가 더 닫히면 떨어뜨림 의심 정지. src/CLAUDE.md 이동 규칙의 예외 모드 (2026-11-24, 실물 미시험).
    감시는 매 간격 관절 하나씩이라 관절마다 약 0.6 초에 한 번이다.
    2026-11-26 (실물 미시험): 남은 끊김을 줄이려고 네 가지를 더했다. 모두 sort_config.json 의 motion 으로 끌 수 있다.
    scurve 가속·감속을 5차 다항식으로(profile), fine 명령 각도를 0.01° 로(write6_fine), fine_path 경유점을 1° 로 반올림하기
    전의 값으로(keep_fine·fine_wp), fillet 경유점에서 꺾이는 방향을 둥글게(path_fn). 계획·경로 검사·단계 끝 도착 확인은
    정수 경유점 그대로이고, fine_path + fillet 로 따라가는 길이 정수 경유점과 달라지는 크기는 관절마다 1° 이내다."""

    def __init__(self, speed, log, stop, arm_factory=None, tscale=1.0, opt=None):
        FlowRunner.__init__(self, speed, log, stop, arm_factory, tscale)
        self.opt = dict(MOTION)
        self.opt.update({k: v for k, v in (opt or {}).items() if not k.startswith("_")})
        self.grip_ref = None                                          # 물체를 쥔 직후 읽은 6번 각도 (쥐고 있지 않으면 None)
        self.soft = False                                             # 눌리는 물체(종이컵)를 쥐고 있음: 각도로 떨어뜨림을 보지 않음
        self.stats = {"traj": 0, "steps": 0, "ticks": 0}              # 이어서 움직인 동작 수, 그에 든 단계 수, 보낸 명령 수 (시험용)
        self.last_path, self.last_blends = [], []                     # 마지막 동작의 꺾은선과 모서리 깎기 결과 (시험용)
        self.last_fine = 0                                            # 마지막 동작에서 반올림 전 값으로 바꾼 경유점 수 (시험용)
        self.last_timing = {}                                         # 마지막 동작의 명령 간격 기록 (_timing)

    def _dropped(self, g, cmd6):
        """쥔 직후(grip_ref)보다 집게가 더 닫혔는가. 막힌 곳 + squeeze 로 쥐고 있으면 물체가 빠져도 유지 각도까지밖에
        더 닫히지 않으므로, 유지 각도에 닿은 것도 의심으로 본다.
        단 눌리는 물체(soft: 종이컵)는 쥐고 있어도 조이는 만큼 눌려 유지 각도까지 가므로(실물 2026-11-28, 162 에서 막혀 167 유지
        -> 165~167 로 읽힘) 각도로 떨어뜨림을 보지 않는다. 빠진 뒤에도 서보는 유지 각도까지만 가므로 각도만으로는 빠짐과 눌림을
        구분할 수 없다. 그 물체의 놓침은 옮긴 뒤 원래 자리가 비었는지(SortWorker 의 자동 판정)로 잡는다."""
        if self.grip_ref is None or g is None or self.soft:
            return False
        rise = g - self.grip_ref
        return rise >= self.opt["drop_deg"] or (rise >= 2 and int(cmd6) - self.grip_ref >= 3 and int(cmd6) - g <= 1)

    def set_grip_ref(self, soft=False):
        """집기 단계가 끝난 뒤 떨어뜨림 기준을 잡는다. 유지 명령이 끝나도록 grip_settle 초 기다린 뒤 6번을 읽는다.
        못 읽으면 기준을 두지 않는다(그때는 떨어뜨림 검사를 하지 않고, 이동 중 읽기 실패는 따로 정지한다)."""
        time.sleep(float(self.opt["grip_settle"]) / self.tscale)
        self.readings[6] = self.bus.read(6)
        self.grip_ref = self.angles()[5]
        self.soft = bool(soft)
        if self.soft:
            self.log("  눌리는 물체: 각도로 떨어뜨림을 보지 않음 (놓침은 옮긴 뒤 원래 자리로 판정)")

    def _confirm_drop(self, cmd6):
        """6번을 다시 읽어 떨어뜨림을 확인한다 (한 번 튄 값일 수 있다). 확인되면 Stopped."""
        time.sleep(0.1 / self.tscale)
        self.readings[6] = self.bus.read(6)
        g = self.angles()[5]
        if g is None:
            self._halt()
            raise RuntimeError("6번 각도를 읽지 못해 정지")
        if self._dropped(g, cmd6):
            self._halt()
            raise Stopped("떨어뜨림 의심: 집게가 쥔 직후 %d° 에서 %d° 로 더 닫힘" % (self.grip_ref, g))

    def go(self, s6, order, prev, carrying):
        """집게 단계·한 경유점 이동 (FlowRunner.go) + 물체를 든 동안 속도 제한과 떨어뜨림 확인"""
        speed = self.speed
        if carrying:
            self.speed = min(speed, float(self.opt["carry_speed"]))
        try:
            now = FlowRunner.go(self, s6, order, prev, carrying)
        finally:
            self.speed = speed
        if carrying and self._dropped(now[5], s6[5]):
            self._confirm_drop(s6[5])
        return now

    def _halt(self):
        """읽은 위치에 멈춘다. 못 읽은 관절이 있으면 명령을 보내지 않는다(진행 중인 명령은 ahead 초 안에 끝난다)."""
        self.readings = self.bus.read_all()
        now = self.angles()
        if all(v is not None for v in now):
            self.bus.write6({j: int(now[j - 1]) for j in self.joints}, 200)
        return now

    def _timing(self, gaps, cost_send, cost_read, tick, ahead):
        """한 동작에서 write6 을 보낸 간격을 기록 칸에 한 줄로 남긴다 (2026-11-26, 실물에서 간격마다 멈칫하는 원인 확인용).
        명령은 tick 초마다 보내고 서보는 받은 목표로 ahead 초 동안 간다. 다음 명령이 ahead 보다 늦으면 서보가 목표에 닿아
        서 있다가 다시 출발하므로 그 횟수(멈칫)를 따로 센다. '늦음'은 간격이 tick 의 1.5 배를 넘긴 것이다.
        보내기·읽기 최대는 write6(다시 보내는 단일 명령 포함) 한 번, 관절 하나 읽기 한 번에 걸린 가장 긴 시간이다.
        시간은 모두 실제 팔 기준(가짜 팔의 배속은 되돌린 값)이다. 동작에는 영향이 없다."""
        if not gaps:
            self.last_timing = {}
            return
        info = dict(n=len(gaps) + 1, mean=sum(gaps) / len(gaps), max=max(gaps), late=sum(1 for g in gaps if g > 1.5 * tick),
                    stall=sum(1 for g in gaps if g > ahead), send=cost_send, read=cost_read)
        self.last_timing = info
        self.log("  명령 간격: %d번, 평균 %.0f ms, 최대 %.0f ms | 늦음(%.0f ms 초과) %d번, 멈칫(%.0f ms 초과) %d번 | 보내기 최대 %.0f ms, 읽기 최대 %.0f ms"
                 % (info["n"], info["mean"] * 1000, info["max"] * 1000, 1.5 * tick * 1000, info["late"], ahead * 1000, info["stall"],
                    cost_send * 1000, cost_read * 1000))

    def traj(self, group, prev, carrying, on_mark=None):
        """현재 위치에서 group = [(단계 이름, rows), ...] 의 경유점을 차례로 지나 마지막 경유점까지 멈추지 않고 움직인다.
        단계가 꺾이는 모서리는 blend_path 로 깎는다. on_mark(k) 는 궤적이 k 번째 단계(k >= 1)로 넘어갈 때 부른다.
        집게(6번)는 동작 내내 rows 의 값으로 둔다. 돌려주는 값: 끝에서 읽은 각도."""
        if self.stop.is_set():
            raise Stopped("정지 요청: 단계 사이에서 멈춤")
        o, ts = self.opt, self.tscale
        cur = self.angles()
        if any(v is None for v in cur):
            raise RuntimeError("각도를 읽지 못한 관절이 있어 움직이지 않음: %s" % cur)
        last_rows = group[-1][1]
        grip = int(last_rows[-1][0][5])
        pts, corners = [[float(v) for v in cur[:5]] + [float(grip)]], []
        for _, rows in group:
            pts.extend([float(v) for v in r[0][:5]] + [float(grip)] for r in rows)
            corners.append(len(pts) - 1)                               # 각 단계의 끝점 (마지막은 동작의 끝)
        corners = corners[:-1]
        self.last_fine = 0
        if o.get("fine_path"):                                        # 경유점을 반올림 전 값으로. 처음(읽은 위치)·끝(도착 확인할 목표)은 그대로
            Pk = load_pick()
            for i in range(1, len(pts) - 1):
                f = fine_wp(pts[i][:5]) + [float(grip)]
                if f != pts[i] and Pk.tip_z(f) >= Pk.Z_FLOOR:
                    pts[i] = f
                    self.last_fine += 1
        pts, marks, self.last_blends = blend_path(pts, corners, float(o["blend"]), float(o["blend_mm"]))
        self.last_path = pts
        seg = [max(abs(q - p) for p, q in zip(a[:5], b[:5])) for a, b in zip(pts, pts[1:])]
        cum = [0.0]
        for d in seg:
            cum.append(cum[-1] + d)
        total = cum[-1]
        if total < 0.5:                                               # 관절 변화가 없는 단계는 한 번에 보낸다
            return self.go(last_rows[-1][0], last_rows[-1][1], prev, carrying)
        speed = min(self.speed, float(o["carry_speed"])) if carrying else self.speed
        dur, dist = profile(total, speed, float(o["ramp"]), float(o["min_dur"]), bool(o.get("scurve")))
        where = path_fn(pts, cum, float(o.get("fillet") or 0.0))

        def at(t):
            return where(dist(t))

        if o.get("fine"):
            def send(target):
                write6_fine(self.bus, {j: target[j - 1] for j in self.joints}, ahead_ms)
        else:
            def send(target):
                self.bus.write6({j: int(round(target[j - 1])) for j in self.joints}, ahead_ms)

        pending = [(cum[i], k) for i, k in marks]                     # (지난 거리, 단계 번호): 궤적이 여기를 지나면 on_mark(k)
        self.stats["traj"] += 1
        self.stats["steps"] += len(group)
        joint = 1
        t0 = last = time.monotonic()
        ahead_ms = max(20, int(o["ahead"] * 1000 / ts))
        gaps, sent_at, cost_send, cost_read = [], None, 0.0, 0.0       # 명령 간격 기록 (_timing)
        while True:
            if self.stop.is_set():
                self._halt()
                raise Stopped("정지 요청: 이어서 움직이는 중 멈춤")
            now_t = time.monotonic()
            if (now_t - last) * ts > 3 * o["tick"]:                     # 늦어진 만큼 시계를 늦춰 목표가 건너뛰지 않게 한다
                t0 += (now_t - last) - o["tick"] / ts
            last = now_t
            t = (now_t - t0) * ts
            if sent_at is not None:
                gaps.append((now_t - sent_at) * ts)
            sent_at = now_t
            send(at(t + o["ahead"]))
            cost_send = max(cost_send, (time.monotonic() - now_t) * ts)
            self.stats["ticks"] += 1
            s_now = dist(t)
            while pending and pending[0][0] <= s_now:
                k = pending.pop(0)[1]
                if on_mark:
                    on_mark(k)
            if t >= dur:
                break
            read_t = time.monotonic()
            r = self.bus.read(joint)                                    # 매 간격 관절 하나씩
            cost_read = max(cost_read, (time.monotonic() - read_t) * ts)
            self.readings[joint] = r
            if r["status"] != "ok":
                self._halt()
                raise RuntimeError("이어서 움직이는 중 %d번 각도를 읽지 못해 정지 (%s)" % (joint, r["status"]))
            if joint != 6:
                want = at((time.monotonic() - t0) * ts)[joint - 1]
                if abs(r["angle"] - want) > o["tol"]:
                    self._halt()
                    raise RuntimeError("이어서 움직이는 중 %d번 예상 %d° 인데 %d° - 명령이 무시되었거나 막힘, 정지" % (joint, want, r["angle"]))
            elif carrying and self._dropped(r["angle"], grip):
                self._confirm_drop(grip)
            joint = joint % 6 + 1
            time.sleep(max(0.0, o["tick"] / ts - (time.monotonic() - now_t)))
        while pending:
            k = pending.pop(0)[1]
            if on_mark:
                on_mark(k)
        self._timing(gaps, cost_send, cost_read, float(o["tick"]), float(o["ahead"]))
        goal_i = [int(v) for v in last_rows[-1][0][:5]] + [grip]
        self.bus.write6({j: goal_i[j - 1] for j in self.joints}, ahead_ms)
        for k in range(GRIP_WAIT_N + 1):
            time.sleep(max(o["ahead"], float(o["settle"])) / ts)
            self.readings = self.bus.read_all()
            now = self.angles()
            if any(v is None for v in now):
                raise RuntimeError("각도를 읽지 못한 관절이 있어 정지: %s" % now)
            bad = [i for i in range(5 if carrying else 6) if abs(now[i] - goal_i[i]) > self._tol]
            if not bad:
                if carrying and self._dropped(now[5], grip):
                    self._confirm_drop(grip)
                return now
            if self.stop.is_set():
                self._halt()
                raise Stopped("정지 요청: 동작 끝에서 멈춤")
        self._halt()
        raise RuntimeError("%d번 목표 %d° 인데 %d° - 명령이 무시되었거나 막힘, 정지" % (bad[0] + 1, goal_i[bad[0]], now[bad[0]]))


def tip_xyz(s6):
    P = load_pick()
    return P.K.fk(P.K.servo_to_q(s6[:5]))[:3]


def _seglen(a, b):
    return max(abs(q - p) for p, q in zip(a[:5], b[:5]))


def _walk(pts, c, dist, step):
    """pts[c] 에서 step(-1 또는 +1) 방향으로 꺾은선을 dist 만큼 간 점과, 그 점이 놓인 자리.
    반환 (점, i): step=-1 이면 점은 pts[i]~pts[i+1] 위, step=+1 이면 pts[i-1]~pts[i] 위. 끝에 닿으면 끝점."""
    j, left = c, dist
    while 0 <= j + step < len(pts):
        d = _seglen(pts[j], pts[j + step])
        if d >= left and d > 0:
            f = left / d
            return [p + (q - p) * f for p, q in zip(pts[j], pts[j + step])], j + step
        left -= d
        j += step
    return list(pts[j]), j


def blend_path(pts, corners, radius, max_mm):
    """단계 경계(corners = pts 의 번호)의 모서리를 2차 베지어로 깎은 꺾은선. 모서리 앞뒤 radius(관절 최대 변화 deg) 지점을 잇되,
    이웃 모서리·끝점까지 거리의 절반을 넘지 않는다. 깎은 길의 그리퍼 끝이 원래 모서리에서 max_mm 넘게 벗어나거나, 작업대에 닿을
    위험(Z_FLOOR, 앞뒤·모서리 높이보다 Z_DIP 넘게 아래)이 있으면 반지름을 절반씩 줄이고, 1° 아래면 깎지 않는다(그래도 멈추지는 않음).
    반환: (새 꺾은선, [(점 번호, 단계 번호)] = 단계가 바뀌는 자리, [(모서리 번호, 쓴 반지름, 벗어난 mm)])"""
    P = load_pick()
    pts = [list(p) for p in pts]
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + _seglen(a, b))
    bounds = [0] + list(corners) + [len(pts) - 1]
    tags = [None] * len(pts)
    info = []
    for n in range(len(corners), 0, -1):                              # 뒤에서부터 바꿔야 앞 번호가 그대로다
        c = corners[n - 1]
        r = min(radius, 0.5 * (cum[c] - cum[bounds[n - 1]]), 0.5 * (cum[bounds[n + 1]] - cum[c]))
        used, dev = 0.0, 0.0
        while r >= 1.0:
            a, ia = _walk(pts, c, r, -1)
            b, ib = _walk(pts, c, r, +1)
            m = max(4, int(round(2 * r)))
            curve = [[(1 - u) ** 2 * p + 2 * u * (1 - u) * q + u * u * w for p, q, w in zip(a, pts[c], b)]
                     for u in [k / float(m) for k in range(m + 1)]]
            xyz_c = tip_xyz(pts[c])
            dev = max(math.sqrt(sum((x - y) ** 2 for x, y in zip(tip_xyz(p), xyz_c))) for p in curve[m // 2:m // 2 + 1])
            z_ok = min(P.tip_z(a), P.tip_z(pts[c]), P.tip_z(b)) - P.Z_DIP
            zs = [P.tip_z(p) for p in curve]
            if dev <= max_mm and min(zs) >= P.Z_FLOOR and min(zs) >= z_ok:
                mid = m // 2
                new_tags = [None] * len(curve)
                new_tags[mid] = n
                pts[ia + 1:ib] = curve                                # a 는 pts[ia]~pts[ia+1] 위, b 는 pts[ib-1]~pts[ib] 위
                tags[ia + 1:ib] = new_tags
                used = r
                break
            r *= 0.5
        if not used:
            tags[c] = n
        info.append((c, used, dev))
    marks = [(i, k) for i, k in enumerate(tags) if k is not None]
    return pts, marks, info[::-1]


GRIP_FEEL = {"start_back": 15, "step": 3, "lag": 4, "squeeze": 3, "all": True, "start_back_all": 35}
# 막힐 때까지 닫기 (deg). sort_config.json 의 grip_feel 로 바꾼다. all: close_max 가 없는 물체도 close(목표값)까지 닫되 막히면 멈춘다.
# start_back_all: 그때 목표보다 이만큼 앞에서부터 조금씩 닫는다 (실물 2026-11-24: 지우개가 목표 168 에 137 에서 막힘)


def feel_for(spec, opt=None):
    """물체 값 -> run_plan 의 feel (close, 닫는 한계, 설정). 막힐 때까지 닫기를 쓰지 않으면 None."""
    o = dict(GRIP_FEEL)
    o.update({k: v for k, v in (opt or {}).items() if not k.startswith("_")})
    o["soft"] = bool(spec.get("soft"))                         # 눌리는 물체: TrajRunner 가 각도로 떨어뜨림을 보지 않음
    if spec.get("close_max"):
        return spec["close"], spec["close_max"], o
    if o["all"]:
        return spec["close"], spec["close"], dict(o, start_back=o["start_back_all"])
    return None


def close_until_blocked(run, s6, prev, close, close_max, opt=None):
    """집게를 조금씩 닫다가 더 닫히지 않으면 멈춘다. 반환: 물체를 쥔 채 유지할 서보6 각도.
    close - start_back 까지 한 번에 닫은 뒤 step 씩 닫으며 매번 6번을 읽는다. 읽은 값이 명령보다 lag 이상 뒤처지면 막힌 것으로 보고,
    읽은 값 + squeeze 를 유지 각도로 한다 (막힌 채 큰 각도를 계속 명령하면 서보가 과전류로 상한다 - 이전 6번 서보).
    close_max 까지 막히지 않으면 그 각도로 둔다 (물체가 없거나 아주 깊이 찌그러진 경우)."""
    o = dict(GRIP_FEEL)
    o.update(opt or {})
    base, cur = list(s6[:5]), list(prev)
    a = max(int(prev[5]), min(int(close_max), int(close) - int(o["start_back"])))
    settle = getattr(run, "_settle", None)
    try:
        while True:
            got = run.go(base + [a], (5,), cur, True)[5]
            cur = base + [a]
            if settle is not None:
                run._settle = 0.1                              # 첫 닫기 뒤에는 한 걸음마다 짧게만 기다린다
            if got is not None and a - got >= o["lag"]:
                hold = min(int(close_max), int(round(got)) + int(o["squeeze"]))
                run.go(base + [hold], (5,), cur, True)
                run.log("  막힐 때까지 닫기: 명령 %d° 에서 %d° 로 읽힘 -> %d° 로 유지" % (a, got, hold))
                return hold
            if a >= int(close_max):
                run.log("  막힐 때까지 닫기: 끝(%d°)까지 막히지 않음 (읽은 값 %s°) - 물체를 못 잡았을 수 있음" % (a, got))
                return a
            a = min(int(close_max), a + int(o["step"]))
    finally:
        if settle is not None:
            run._settle = settle


def run_plan(plan, start, run, on_label=None, feel=None, can_chain=None):
    """계획을 실행한다. on_label(설명, 'before'|'after') 로 단계 시작·끝을 알린다. 마지막 명령 자세를 돌려준다.
    feel = (close, close_max, 설정) 을 주면 '집기' 단계를 정한 각도 대신 막힐 때까지 닫기로 하고,
    그 뒤 물체를 쥔 단계의 서보6 은 그때 정해진 각도로 바꿔 보낸다.
    run 에 traj 가 있으면(TrajRunner) 관절이 움직이고 집게가 그대로인 단계들을 하나의 동작으로 이어서 움직인다
    (집게 단계에서만 멈춤). can_chain(설명) 이 False 를 돌려주는 단계 앞에서는 잇지 않고 멈춘다(확인 창용)."""
    prev = list(start)
    carrying, hold = False, None
    steps = list(plan)

    def eligible(label, rows):
        grip_same = rows and all(int(s6[5]) == int(rows[-1][0][5]) for s6, _, _ in rows) and \
            (not carrying or int(rows[-1][0][5]) == int(prev[5]))
        moves = any(int(s6[i]) != int(prev[i]) for s6, _, _ in rows for i in range(5))
        return hasattr(run, "traj") and grip_same and moves and not label.startswith(("집기", "놓기"))

    i = 0
    while i < len(steps):
        label, rows = steps[i]
        if on_label:
            on_label(label, "before")
        if label.startswith("집기"):
            carrying = True
        elif label.startswith("놓기"):
            carrying, hold = False, None
            if hasattr(run, "grip_ref"):
                run.grip_ref = None
        if hold is not None:
            rows = [(list(s6[:5]) + [hold], order, z) for s6, order, z in rows]
        if eligible(label, rows):
            group, j = [(label, rows)], i + 1
            while j < len(steps):
                label2, rows2 = steps[j]
                if hold is not None:
                    rows2 = [(list(s6[:5]) + [hold], order, z) for s6, order, z in rows2]
                if not (rows2 and all(int(s6[5]) == int(rows[-1][0][5]) for s6, _, _ in rows2) and
                        label2 != label and not label2.startswith(("집기", "놓기", "그리퍼")) and (can_chain is None or can_chain(label2))):
                    break
                group.append((label2, rows2))
                j += 1

            def on_mark(k, group=group):
                if on_label:
                    on_label(group[k - 1][0], "after")
                    on_label(group[k][0], "before")
            run.traj(group, prev, carrying, on_mark)
            prev = list(group[-1][1][-1][0])
            label = group[-1][0]
            i = j
        else:
            for s6, order, _ in rows:
                if feel and label.startswith("집기"):
                    hold = close_until_blocked(run, s6, prev, feel[0], feel[1], feel[2])
                    s6 = list(s6[:5]) + [hold]
                else:
                    run.go(s6, order, prev, carrying)
                prev = list(s6)
            i += 1
        if label.startswith("집기") and hasattr(run, "set_grip_ref"):
            run.set_grip_ref(bool(feel and feel[2].get("soft")))
        if on_label:
            on_label(label, "after")
    return prev


def look_plan(run, check=None):
    """현재 자세 -> 관측 자세 계획. 이미 관측 자세면 (시작, None). 위치를 모르거나 경로가 위험하면 RuntimeError.
    check: 경로 검사 함수 (기본 pick_yolo.check_path = 한 관절씩. 관절을 함께 움직이면 check_traj)."""
    P = load_pick()
    now = run.angles()
    if not run.usable() or any(v is None for v in now):
        raise RuntimeError("위치를 모르는 관절이 있어 움직이지 않습니다. servo_ui 로 확인하세요.")
    start = [int(v) for v in now]
    if at_look(start) and start[5] <= P.GRIP_OPEN + 5:
        return start, None
    plan = P.with_orders([("관측 자세로 (관절 보간)", [v + [P.GRIP_OPEN] for v in P.joint_path(start[:5], P.arm.LOOK)])], start)
    bad = (check or P.check_path)(plan, start)
    if bad:
        raise RuntimeError("관측 자세로 가는 길에 작업대에 닿을 위험: %s. servo_ui 로 먼저 팔을 올리세요." % bad[0])
    return start, plan


def at_look(angles):
    P = load_pick()
    return all(v is not None for v in angles[:5]) and \
        max(abs(a - l) for a, l in zip(angles[:5], P.arm.LOOK)) <= P.LOOK_TOL


# ------------------------------------------------------------------ 검출 스레드
class VisionThread(threading.Thread):
    """검출기를 만들고 쓰는 스레드 (TensorRT 객체는 만든 스레드에서 쓰고 지운다).
    live 가 켜져 있으면 최신 프레임을 계속 검출해 self.items 에 둔다 (화면 미리보기).
    snapshot() 은 작업 스레드가 부른다: 새 프레임 여러 장을 합쳐 물체 목록을 돌려준다."""

    def __init__(self, camera, make_detector, get_rules, cfg, events, rate=4.0):
        threading.Thread.__init__(self, name="vision")
        self.daemon = True
        self.camera, self.make_detector, self.get_rules, self.cfg, self.events = camera, make_detector, get_rules, cfg, events
        self.rate = rate
        self.live = True
        self.items, self.items_count, self.ms = [], -1, 0.0
        self._lying_cache = []
        self._cap_cache = []
        self.cap_override = []       # (관측 자세 박스, 뚜껑 판정) - cap_look 이 확인 자세에서 정한 것. snapshot 의 merge 가 먼저 쓴다
        self.refresh_off = False     # True 면 snapshot 에서 마커 자세 갱신을 하지 않는다 (확인 자세 촬영)
        self.det = None
        self.last_raw = []           # 마지막 snapshot 프레임의 검출기 원본 출력 (가상 장면의 참 클래스 확인용)
        self.ready = threading.Event()
        self.error = None
        self._req = queue.Queue()
        self._quit = threading.Event()

    def shutdown(self):
        self._quit.set()

    def snapshot(self, frames=3, timeout=20.0):
        reply = queue.Queue()
        self._req.put((frames, reply))
        try:
            out = reply.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError("검출 응답 없음 (카메라 또는 모델 확인)")
        if isinstance(out, Exception):
            raise RuntimeError("검출 실패: %s" % out)
        return out

    def _fresh(self, last, wait=3.0):
        t0 = time.time()
        while time.time() - t0 < wait and not self._quit.is_set():
            frame, count, _, _ = self.camera.latest()
            if frame is not None and count != last:
                return frame, count
            time.sleep(0.01)
        return None, last

    def run(self):
        det = None
        try:
            det = self.make_detector()
            self.det = det
            self.events.put(("log", "검출 모델 준비됨: %s" % getattr(det, "label", "")))
        except Exception as exc:
            self.error = str(exc)
            self.events.put(("log", "검출 모델을 열지 못했습니다: %s" % exc))
        self.ready.set()
        last = -1
        # 뚜껑 색 판정은 실제 카메라 영상에만 쓴다 (가상 장면의 병은 색이 실제와 달라 검출기가 cap_check = False 로 끈다)
        cap_on = bool(self.cfg.get("cap_check", True)) and getattr(det, "cap_check", True)
        try:
            while not self._quit.is_set():
                try:
                    frames, reply = self._req.get(timeout=0.05)
                except queue.Empty:
                    frames = None
                if det is None:
                    if frames:
                        reply.put(RuntimeError(self.error))
                    continue
                try:
                    if frames:
                        found, frame = [], None
                        for _ in range(frames):
                            f, last = self._fresh(last)
                            if f is None:
                                continue
                            frame = f
                            raw = det.infer(f)
                            self.last_raw = raw
                            # cap_override 는 merge 가 cache 를 그 프레임 것으로 바꿔 쓰므로(cache[:] = fresh) 사본을 준다 - 확인 자세 판정은 분류가 끝날 때까지 남긴다
                            merge(found, raw, self.cfg["conf"], self.cfg["cap_edge_px"], f if cap_on else None, list(self.cap_override) or None,
                                  yolo_setting(self.cfg))
                        if frame is None:
                            reply.put(RuntimeError("카메라 프레임 없음"))
                        else:
                            if not self.refresh_off and refresh_pose(frame, self.cfg, lambda s: self.events.put(("log", s))):
                                self._lying_cache = []                     # 자세가 바뀌면 앞 프레임 좌표를 다시 쓰지 않는다
                            items = analyse(found, self.get_rules(), self.cfg, frame)
                            self.items, self.items_count = items, last
                            reply.put((items, frame))
                    elif self.live:
                        t0 = time.time()
                        f, count, _, _ = self.camera.latest()
                        if f is not None and count != last:
                            last = count
                            found = merge([], det.infer(f), self.cfg["conf"], self.cfg["cap_edge_px"], f if cap_on else None, self._cap_cache,
                                          yolo_setting(self.cfg))
                            if refresh_pose(f, self.cfg, lambda s: self.events.put(("log", s)), min_gap=1.0):
                                self._lying_cache = []
                            self.items, self.items_count = analyse(found, self.get_rules(), self.cfg, f, self._lying_cache), count
                            self.ms = (time.time() - t0) * 1000
                        self._quit.wait(max(0.0, 1.0 / self.rate - (time.time() - t0)))
                except Exception as exc:
                    if frames:
                        reply.put(exc)
                    else:
                        self.events.put(("log", "검출 오류: %s" % exc))
                        self._quit.wait(1.0)
        finally:
            if det is not None and hasattr(det, "close"):
                det.close()
                det = None
                import gc
                gc.collect()


class YoloDetector(object):
    def __init__(self, model):
        P = load_pick()
        self.det = P.vision.Detector(model, model + ".json")
        self.classes = self.det.classes
        self.label = "%s (%s, %d클래스)" % (os.path.basename(os.path.dirname(model)), self.det.backend, len(self.classes))

    def infer(self, frame):
        return self.det.infer(frame)["objects"]

    def close(self):
        self.det.close()


def default_model():
    """가장 최근에 설치한 v2 모델(11클래스) 엔진, 없으면 초기 모델(7클래스)"""
    import glob
    v2 = sorted(glob.glob(os.path.expanduser("~/dofbot_ai/yolo_v5n_v2_*/*.engine")))
    return v2[-1] if v2 else os.path.expanduser("~/dofbot_ai/yolo_v5n_initial/last.engine")


# ------------------------------------------------------------------ 작업 스레드
STAGES = ("인식", "이동", "파지", "분류")


class SortWorker(threading.Thread):
    """팔 구동과 분류 순서를 맡는 스레드. 화면은 request() 로 요청하고 events 큐로 결과를 받는다.
      ("log", 글) ("state", {...}) ("row", {...}) ("ask", 글, 답 큐)
    mode: "execute" 실제 팔 / "dry" 실제 카메라 + 가짜 팔 (계획·가상 구동, 물체 하나만) / "sim" 가상 장면 + 가짜 팔
    step: True 면 한 관절씩(StepRunner, 이동 규칙의 기본 방식), False 면 단계마다 이어서 움직임(TrajRunner, v2 기본)"""

    def __init__(self, events, vision, cfg, mode="dry", world=None, step=False, speed=20.0, tscale=1.0, start_pose=None):
        threading.Thread.__init__(self, name="sort-worker")
        self.daemon = True
        self.events, self.vision, self.cfg, self.mode, self.world = events, vision, cfg, mode, world
        self.step, self.speed, self.tscale = step, speed, tscale
        self.pause = False
        self.start_pose = start_pose
        self.stop = threading.Event()
        self.cmds = queue.Queue()
        self.run_obj = None
        self.busy = None
        self.reset_results()
        self.stage = ""

    # ---- 화면 스레드에서 ----
    def request(self, name, *args):
        if name == "stop":
            self.stop.set()
            return
        self.cmds.put((name, args))

    def reset_results(self):
        self.slot_uses = {k: [0] * len(load_pick(self.mode == "execute").BOX_SLOTS) for k in ("right", "left", "center")}
        self.counts = {"right": 0, "left": 0, "center": 0}
        self.rows, self.fails = [], []

    # ---- 내부 ----
    def log(self, text):
        self.events.put(("log", text))

    def state(self):
        self.events.put(("state", dict(connected=self.run_obj is not None, busy=self.busy, stage=self.stage,
                                       mode=self.mode, step=self.step, counts=dict(self.counts))))

    def emit_row(self, row):
        self.events.put(("row", dict(row, stages=dict(row["stages"]))))

    def ask(self, text):
        """단계 확인: 화면의 답(True/False)을 기다린다. 정지를 누르면 Stopped."""
        reply = queue.Queue()
        self.events.put(("ask", text, reply))
        while True:
            if self.stop.is_set():
                raise Stopped("정지 요청")
            try:
                if not reply.get(timeout=0.1):
                    raise Stopped("확인 창에서 취소")
                return
            except queue.Empty:
                pass

    def run(self):
        while True:
            name, args = self.cmds.get()
            if name == "quit":
                break
            self.stop.clear()
            self.busy = name
            self.state()
            try:
                getattr(self, "do_" + name)(*args)
            except Stopped as e:
                self.log("[정지] %s. 팔은 지금 위치에 있습니다. 그리퍼에 물체가 있으면 받친 뒤 '관측 자세로'." % e)
            except RuntimeError as e:
                self.log("[정지] %s" % e)
                self.log("팔은 지금 위치에 있습니다. 확인한 뒤 '팔 연결'을 다시 눌러 각도를 새로 읽으세요.")
                self._disconnect()
            except Exception as e:                                  # 예상 못 한 오류도 팔 연결을 끊고 알린다
                import traceback
                self.log("[오류] %s\n%s" % (e, traceback.format_exc()))
                self._disconnect()
            self.busy, self.stage = None, ""
            self.vision.live = True
            self.state()
        self._disconnect()

    def _disconnect(self):
        if self.run_obj is not None:
            try:
                self.run_obj.close()
            except Exception:
                pass
            self.run_obj = None

    def do_disconnect(self):
        self._disconnect()
        self.log("팔 연결을 끊었습니다.")

    def do_connect(self):
        P = load_pick(real_arm=self.mode == "execute")
        self._disconnect()
        self.vision.cap_override = []
        factory = None
        if self.mode != "execute":
            factory = fake_arm_factory(self.start_pose or (list(P.arm.LOOK) + [P.GRIP_OPEN]))
        if self.step:
            self.run_obj = StepRunner(self.speed, self.log, self.stop, factory)
        else:
            self.run_obj = TrajRunner(self.speed, self.log, self.stop, factory, self.tscale, self.cfg.get("motion"))
        ang = self.run_obj.angles()
        self.log("팔 연결됨 (%s, %s). 1~6번 각도 %s. 이동 명령은 보내지 않았습니다."
                 % ("실제 팔" if self.mode == "execute" else "가짜 팔", "한 관절씩" if self.step else "단계마다 이어서(traj)", ang))
        if not self.run_obj.usable():
            self.log("위치를 모르는 관절이 있습니다. 움직이지 않습니다.")
        elif not at_look(ang):
            self.log("관측 자세가 아닙니다. 팔 주변을 비우고 '관측 자세로'를 누르세요.")

    def _need_run(self):
        if self.run_obj is None:
            raise Stopped("팔이 연결되지 않았습니다. '팔 연결'을 먼저 누르세요")
        return self.run_obj

    def _check(self):
        """경로 검사 함수: 한 관절씩이면 pick_yolo.check_path, 관절을 함께 움직이면 check_traj"""
        return load_pick().check_path if self.step else check_traj

    def do_look(self):
        run = self._need_run()
        self.vision.live = False
        self.vision.cap_override = []        # 사람이 물체를 바꿨을 수 있다
        start, plan = look_plan(run, self._check())
        if plan is None:
            self.log("이미 관측 자세입니다: %s" % start)
            return
        self.stage = "관측 자세로"
        self.state()
        self.log("현재 %s -> 관측 자세 (경유점 %d개)" % (start, sum(len(r) for _, r in plan)))
        run.set_speed(self.speed)
        run_plan(plan, start, run)
        time.sleep(0.5)
        run.drain()
        now = run.angles()
        if not at_look(now):
            raise RuntimeError("관측 자세에 도착하지 못함: %s" % now)
        self.log("관측 자세 도착: %s" % now)

    def _confirm_caps(self, items):
        """뚜껑 판정을 보류한 병이 있으면 확인 자세에서 다시 보고(cap_look), 판정을 얻었으면 관측 자세에서 다시 검출한다.
        얻은 판정은 vision.cap_override 에 남아 같은 자리의 병에 계속 쓰인다 (분류가 끝날 때까지)."""
        try:
            import cap_look
            self.stage = "뚜껑 확인"
            self.state()
            got = cap_look.confirm(self.run_obj, self.vision, items, self.cfg, self.log, self.mode, self.tscale, self.speed)
        except Stopped:
            raise
        except Exception as exc:
            self.log("[주의] 뚜껑 확인 실패: %s (보류 그대로 진행)" % exc)
            if not at_look(self.run_obj.angles()):
                raise
            return items
        if not got:
            return items
        self.vision.cap_override.extend(got)
        self.stage = "검출"
        self.state()
        return self._detect()

    def _detect(self):
        P = load_pick()
        self.vision.live = False
        time.sleep(P.SETTLE_S / (self.tscale if self.mode == "sim" else 1.0))        # 카메라가 흔들림 없이 찍도록
        items, frame = self.vision.snapshot(3)
        return items

    def _verify(self, row, items):
        """옮긴 물체가 원래 자리에 아직 보이는지로 파지·분류를 자동 판정 (사람이 표에서 고칠 수 있다)."""
        if row is None or row.get("judged"):
            return
        row["judged"] = True
        st = row["stages"]
        if self.mode == "dry":
            st["파지"] = st["분류"] = "-"
            row["note"] = "가상 구동 (팔 안 움직임)"
        elif self.mode == "sim":
            ok = self.world.in_box(row["sim_id"], row["dest"]) if row.get("sim_id") is not None else False
            st["파지"] = "O" if row.get("sim_id") is not None else "X"
            st["분류"] = "O" if ok else "X"
            if not ok:
                row["note"] = (row["note"] + " " if row["note"] else "") + "가상 장면: %s" % (row.get("sim_why") or "놓침")
        else:
            still = any(same_object(row["item"], it) for it in items)
            st["파지"] = st["분류"] = "X" if still else "O"
            row["note"] = (row["note"] + " " if row["note"] else "") + ("원래 자리에 남아 있음" if still else "자동 판정(자리 비었음)")
        if st["분류"] == "X":
            f = [f for f in self.fails if same_object(f, row["item"])]
            if f:
                f[0]["n"] += 1
            else:
                self.fails.append(dict(base=row["item"]["base"], xy=row["item"]["xy"], n=1))
        elif st["분류"] == "O":
            self.counts[row["dest"]] += 1
            if row.get("slot") is not None:
                self.slot_uses[row["dest"]][row["slot"]] += 1
        self.emit_row(row)

    def do_sort(self, limit):
        P = load_pick()
        run = self._need_run()
        if not run.usable() or not at_look(run.angles()):
            raise Stopped("관측 자세가 아닙니다 (%s). '관측 자세로'를 먼저 누르세요" % run.angles())
        if self.mode == "dry":
            limit = 1                          # 실제 물체는 그대로 있으므로 하나만 가상으로 돌려 본다
        last, done = None, 0                 # 확인 자세 판정(vision.cap_override)은 '한 개만'을 거듭 눌러도 남긴다. 연결·관측 자세로 때 비운다
        while True:
            self.stage = "검출"
            self.state()
            items = self._detect()
            items = self._confirm_caps(items)
            self._verify(last, items)
            last = None
            if done >= limit:
                break
            self.log("검출 %d개: %s" % (len(items), ", ".join("%s %.2f" % (KO.get(i["cls"], i["cls"]), i["score"]) for i in items) or "없음"))
            nxt = plan_next(items, self.counts, self.fails, self.cfg, self.log, self.slot_uses, self._check())
            if nxt is None:
                left = [i for i in items if i["dest"] not in (None, "skip")]
                self.log("더 옮길 물체가 없습니다." + (" 남은 물체: " + ", ".join("%s(%s)" % (KO.get(i["cls"], i["cls"]), i["note"]) for i in left) if left else ""))
                break
            it, spec, plan = nxt
            row = dict(n=len(self.rows) + 1, cls=it["cls"], name=KO.get(it["cls"], it["cls"]), status=it["status"],
                       dest=it["dest"], slot=spec.get("slot"), item=it, note="", stages={"인식": "O", "이동": "", "파지": "", "분류": ""})
            if it["guessed"]:
                row["note"] = "품목 추정: %s" % KO.get(it["base"], it["base"])
            if it["cap_unknown"]:
                row["note"] = "뚜껑 판정 보류(%s)" % ((it.get("cap") or {}).get("reason") or "윗부분 화면 밖")
            elif it.get("cap"):
                row["note"] = "뚜껑 %s: %s" % ("있음" if it["cap"]["verdict"] == "cap" else "없음", it["cap"]["reason"])
            self.rows.append(row)
            self.emit_row(row)
            gx, gy, where = it["gp"]
            self.log("[%d] %s %.2f (%s) 매트 (X %.0f, Y %.0f) -> %s 상자 | 집는 점 %s, z %.1f, 서보5 %d, 서보6 %d, 이동 높이 %.0f, 놓기 %.0f"
                     % (row["n"], row["name"], it["score"], "정상" if it["status"] == "normal" else "결함", it["mat"][0], it["mat"][1],
                        DEST_KO[it["dest"]], where, spec["z"], 90 + spec["roll"], spec["close"], spec["safe"], spec["drop"]))
            now = [int(v) for v in run.angles()]
            run.set_speed(self.speed * spec.get("speed", 1.0))

            def on_label(label, when, row=row, it=it, spec=spec):
                if when == "before":
                    self.stage = "%s: %s" % (row["name"], label.split(" (")[0])
                    self.state()
                    if self.pause and label.startswith("내려가기"):
                        self.ask("손가락 방향이 맞습니까? 계속하면 내려갑니다.")
                    if self.pause and label.startswith("들어올리기"):
                        self.ask("잡았습니까? 계속하면 들어올립니다.")
                    return
                if label.startswith("내려가기"):
                    row["stages"]["이동"] = "O"
                    self.emit_row(row)
                elif label.startswith("집기"):
                    g = run.angles()[5]
                    self.log("  집게 닫음: 서보6 목표 %d°, 읽은 값 %s°" % (spec["close"], g))
                    if self.world is not None:
                        row["sim_id"], row["sim_why"] = self.world.grasp(it)
                elif label.startswith("놓기") and self.world is not None and row.get("sim_id") is not None:
                    self.world.release(row["sim_id"], it["dest"])

            try:
                feel = feel_for(spec, self.cfg.get("grip_feel"))
                run_plan(plan, now, run, on_label, feel, lambda label: not (self.pause and label.startswith(("내려가기", "들어올리기"))))
            except Exception:
                if not row["stages"]["이동"]:
                    row["stages"]["이동"] = "X"
                row["note"] = (row["note"] + " " if row["note"] else "") + "중단됨"
                row["judged"] = True
                self.emit_row(row)
                raise
            run.drain()
            if not at_look(run.angles()):
                raise RuntimeError("관측 자세로 돌아오지 못함: %s" % run.angles())
            row["stages"]["파지"] = row["stages"]["분류"] = "?"
            self.emit_row(row)
            last, done = row, done + 1
        self.stage = ""
        self.log("끝. %s" % score_text(self.rows))


def score_text(rows):
    n = len(rows)
    if not n:
        return "처리한 물체 없음"
    return "처리 %d개 | " % n + "  ".join("%s %d/%d" % (s, sum(1 for r in rows if r["stages"][s] == "O"), n) for s in STAGES)
