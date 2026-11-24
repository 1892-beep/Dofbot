# -*- coding: utf-8 -*-
"""L2 고정 규칙 분류의 화면 없는 부분: 규칙 해석, 설정, 검출 정리, 순서 결정, 경로 계획, 구동, 작업 스레드.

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
DIM = {"battery": (20, 20, 14), "eraser": (22, 22, 12), "wood_cube": (19, 19, 30), "pingpong_ball": (20, 12, 39),
       "vita500": (22.5, 22.5, 141), "paper_cup": (25, 35, 71)}
GUESS_KINDS = ("vita500", "paper_cup", "pingpong_ball", "wood_cube")     # 불량이 있는 품목

DEFAULT_CONFIG = {
    "rule_text": "정상 제품은 우측, 결함 제품은 좌측",
    "boxes": {"right": [45, -215], "left": [45, 215], "center": None},   # 로봇 좌표 (x 정면, y 왼쪽) mm
    "conf": 0.6,
    "cap_edge_px": 3,            # 병 박스 윗변이 화면 위 이 픽셀 안이면 뚜껑 판정 보류(정상 병으로 봄). 0 이면 모델 판정 그대로
    "order": {"w_near": 1.0, "w_box": 1.0},
    "retries": 1,                # 같은 물체를 놓쳤을 때 다시 시도하는 횟수
    "max_items": 12,
    "clearance": {"track_mm": 50, "margin_mm": 15, "neighbor_mm": 55},
    "objects": {},               # 물체별 집기·놓기 값 (pick_yolo.OBJ 를 덮어씀)
    "learned": None,             # 시뮬레이션 학습 정책 파일 (pick_yolo --learned 와 같음)
    "sim": {"tol_mm": 12, "jitter_px": 1.5, "on_table": 5, "scene": []},
}
OBJECT_KEYS = ("h", "z", "close", "close_max", "roll", "safe", "drop", "off", "reach", "speed", "rim_r", "r", "r_top")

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
    return PY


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
        if abs(float(o.get("reach") or 0)) > 30:
            raise ValueError("%s: reach %s 가 -30 ~ 30 밖" % (name, o["reach"]))
        if not (5 <= o["z"] <= o["safe"] and o["drop"] >= 5):
            raise ValueError("%s: 높이 값 오류 (5 <= z <= safe, drop >= 5 이어야 함): z %s, drop %s, safe %s"
                             % (name, o["z"], o["drop"], o["safe"]))
    for k, v in cfg["boxes"].items():
        P.BOX[k] = tuple(v) if v else None
    # 그리퍼 끝 높이 보정: 실물이 계획보다 높게(+) 또는 낮게(-) 오는 만큼을 반대로 넣는다 (-15 = 끝을 15 mm 더 내림).
    # 처짐 보정(dofbot_arm.CORR_Z)의 상수항에 더하고, 기구학 높이를 쓰는 검사(작업 영역 하한, 경로 검사의 tip_z)는
    # 같은 만큼 옮겨 보정 전과 같은 기준으로 판정하게 한다.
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
        out[n] = {k: (list(o[k]) if k == "off" else o[k]) for k in ("z", "close", "close_max", "roll", "safe", "drop", "off", "reach", "speed", "rim_r") if k in o}
    return out


# ------------------------------------------------------------------ 검출 정리
def merge(found, objects, conf, cap_edge, frame=None, cache=None):
    """프레임 하나의 검출을 found 에 합친다 (같은 물체는 겹침으로 판단해 신뢰도 높은 쪽).
    frame 을 주면 병(vita500 / defect_cap)의 뚜껑 유무를 YOLO 대신 dataset_v2/cap_check.py 로 정한다 (병 끝의 주황 비율과 폭):
      cap -> vita500, open -> defect_cap, unknown(한쪽 끝이 화면 밖) -> vita500 + 판정 보류.
    frame 이 없으면 이전 규칙(박스 윗변이 화면 위 cap_edge 픽셀 안이면 판정 보류)을 쓴다 (가상 장면).
    cache(list)를 주면 박스가 거의 그대로인 병은 앞 프레임의 판정을 다시 쓴다 (화면 미리보기용. 판정 한 번에 약 50 ms)."""
    P = load_pick()
    fresh = []
    for o in objects:
        o = dict(o)
        if frame is not None and o["class"] in P.cap_check.BOTTLE_CLASSES and o["score"] >= conf:
            hit = [c for c in (cache or []) if max(abs(a - b) for a, b in zip(c[0], o["box"])) <= LYING_CACHE_PX]
            if hit:
                cap = hit[0][1]
            else:
                res = P.cap_check.check_cap(frame, o["box"])
                cap = dict(verdict=res["verdict"], reason=res["reason"])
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
            x, y = P.object_xy(box, spec)
            X, Y = base_to_mat(x, y)
            r0, r1, hh = DIM[kind]
            b = P._cyl_box(X, Y, r0, r1, hh)
        except Exception:
            continue
        ew = abs(w - (b[2] - b[0])) / max(1.0, b[2] - b[0])
        eh = 0.0 if cut and b[1] <= 3 else abs(h - (b[3] - b[1])) / max(1.0, b[3] - b[1])
        if ew + eh < err:
            best, err = kind, ew + eh
    return best


LYING_CACHE_PX = 8     # 화면 미리보기: 박스가 이 픽셀 안에서만 움직였으면 누운 병 판정·좌표 계산을 다시 하지 않는다


def reach_off(xy, spec):
    """spec 의 off(매트 [X 오른쪽, Y 정면] mm)에 reach(1번 서보가 향한 방향으로 더 뻗는 mm)를 더한 집는 점 보정"""
    ox, oy = spec.get("off") or (0, 0)
    r = float(spec.get("reach") or 0)
    d = math.hypot(xy[0], xy[1])
    if r and d:
        ox, oy = ox - r * xy[1] / d, oy + r * xy[0] / d          # 로봇 (x 정면, y 왼쪽) -> 매트 (X 오른쪽, Y 정면)
    return (ox, oy)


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
                  guessed=guessed, cap_unknown=bool(o.get("cap_unknown")), cap=o.get("cap"), xy=None, mat=None, gp=None, dest=None,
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
            xy = None if ly else P.object_xy(o["box"], spec)        # 원기둥 맞춤(병·컵)은 한 번에 수십 ms 걸린다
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
            spec["off"] = reach_off(xy, spec)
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


def plan_next(items, counts, fails, cfg, log=None, slot_uses=None):
    """다음에 옮길 물체와 경로. 비용이 작은 것부터 보되, 길이 막혔거나 경로 검사에 걸리면 다음 후보로 넘어간다.
    상자 자리는 가장 적게 쓴 것부터 보고, 닿지 않으면 다른 자리를 시도한다(slot_uses = {상자: [자리별 놓은 횟수]}).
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
                    bad = P.check_path(plan, look)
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

    def make():
        return FakeArm({j + 1: float(v) for j, v in enumerate(start)})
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
        self.speed = min(30.0, float(speed))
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
        self.speed = max(1.0, min(30.0, float(v)))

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


STREAM = {"tick": 0.1, "ahead": 0.2, "tol": 15.0, "carry_speed": 15.0, "drop_deg": 4, "z_min": 40.0}
# sort_config.json 의 stream 으로 바꾼다. tick 명령 간격(초), ahead 몇 초 뒤의 위치를 목표로 보낼지, tol 읽은 각도와 예상 차이 허용(deg),
# carry_speed 물체를 든 동안의 속도 상한(deg/s), drop_deg 쥔 뒤 6번이 이만큼 더 닫히면 떨어뜨림 의심, z_min 연속 이동을 허용할 끝 높이(mm)


class StreamRunner(FlowRunner):
    """--stream: 빈 손으로 높은 곳을 지나는 구간(물체 위로, 상자 위 -> 관측 자세)만 멈추지 않고 이어서 움직인다.
    나머지(내려가기, 집기, 들고 이동, 놓기, 상자에서 올라오기)는 FlowRunner 처럼 경유점마다 읽어 확인한다.
    src/CLAUDE.md 이동 규칙의 예외 모드. 연속 구간의 감시는 매 간격 관절 하나씩이라 관절마다 약 0.6 초에 한 번이다."""

    def __init__(self, speed, log, stop, arm_factory=None, tscale=1.0, opt=None):
        FlowRunner.__init__(self, speed, log, stop, arm_factory, tscale)
        self.opt = dict(STREAM)
        self.opt.update({k: v for k, v in (opt or {}).items() if not k.startswith("_")})
        self.grip_ref = None                                          # 물체를 쥔 직후 읽은 6번 각도 (쥐고 있지 않으면 None)

    def go(self, s6, order, prev, carrying):
        speed = self.speed
        if carrying:
            self.speed = min(speed, float(self.opt["carry_speed"]))
        try:
            now = FlowRunner.go(self, s6, order, prev, carrying)
        finally:
            self.speed = speed
        # 막힌 곳 + squeeze 로 쥐고 있으면 물체가 빠져도 유지 각도까지밖에 더 닫히지 않으므로, 유지 각도에 닿은 것도 의심으로 본다
        def dropped(g):
            rise = g - self.grip_ref
            return rise >= self.opt["drop_deg"] or (rise >= 2 and int(s6[5]) - self.grip_ref >= 3 and int(s6[5]) - g <= 1)
        if carrying and self.grip_ref is not None and dropped(now[5]):
            time.sleep(0.1 / self.tscale)                             # 한 번 튄 값일 수 있으니 다시 읽어 확인
            self.readings[6] = self.bus.read(6)
            g = self.angles()[5]
            if g is None:
                raise RuntimeError("6번 각도를 읽지 못해 정지")
            if dropped(g):
                raise Stopped("떨어뜨림 의심: 집게가 쥔 직후 %d° 에서 %d° 로 더 닫힘" % (self.grip_ref, g))
        return now

    def can_stream(self, rows, prev):
        """이 구간을 이어서 움직여도 되는가: 집게가 그대로이고, 관절 직선으로 갈 때 끝이 z_min 아래로 내려가지 않는다."""
        P = load_pick()
        goal = rows[-1][0]
        cur = self.angles()
        if any(v is None for v in cur) or any(abs(r[0][5] - prev[5]) > 0 for r in rows) or abs(cur[5] - goal[5]) > self._tol:
            return False
        pts = [[c + (g - c) * k / 40.0 for c, g in zip(cur, goal)] for k in range(41)]
        zs = [P.tip_z(p) for p in pts]
        return min(zs) >= self.opt["z_min"] and min(zs) >= min(zs[0], zs[-1]) - P.Z_DIP

    def _halt(self):
        """읽은 위치에 멈춘다. 못 읽은 관절이 있으면 명령을 보내지 않는다(진행 중인 명령은 ahead 초 안에 끝난다)."""
        self.readings = self.bus.read_all()
        now = self.angles()
        if all(v is not None for v in now):
            self.bus.write6({j: int(now[j - 1]) for j in self.joints}, 200)
        return now

    def stream(self, goal):
        """현재 위치 -> goal 을 관절 직선으로, 시작과 끝만 가감속(3t^2-2t^3, 최고 속도 = speed)해 이어서 움직인다."""
        o, ts = self.opt, self.tscale
        a = [float(v) for v in self.angles()]
        b = [float(v) for v in goal]
        b[5] = a[5] if abs(a[5] - b[5]) <= self._tol else b[5]          # 집게는 그대로 둔다
        dur = max(0.3, 1.5 * max(abs(q - p) for p, q in zip(a[:5], b[:5])) / self.speed)

        def at(t):
            u = min(1.0, max(0.0, t / dur))
            f = u * u * (3 - 2 * u)
            return [p + (q - p) * f for p, q in zip(a, b)]

        hist, joint = [], 1
        t0 = last = time.monotonic()
        ahead_ms = max(20, int(o["ahead"] * 1000 / ts))
        while True:
            if self.stop.is_set():
                self._halt()
                raise Stopped("정지 요청: 연속 이동 중 멈춤")
            now_t = time.monotonic()
            if (now_t - last) * ts > 3 * o["tick"]:                     # 늦어진 만큼 시계를 늦춰 목표가 건너뛰지 않게 한다
                t0 += (now_t - last) - o["tick"] / ts
            last = now_t
            t = (now_t - t0) * ts
            target = at(t + o["ahead"])
            self.bus.write6({j: int(round(target[j - 1])) for j in self.joints}, ahead_ms)
            if t >= dur:
                break
            r = self.bus.read(joint)                                    # 매 간격 관절 하나씩
            self.readings[joint] = r
            if r["status"] != "ok":
                self._halt()
                raise RuntimeError("연속 이동 중 %d번 각도를 읽지 못해 정지 (%s)" % (joint, r["status"]))
            want = at((time.monotonic() - t0) * ts)[joint - 1]
            if joint != 6 and abs(r["angle"] - want) > o["tol"]:
                self._halt()
                raise RuntimeError("연속 이동 중 %d번 예상 %d° 인데 %d° - 명령이 무시되었거나 막힘, 정지" % (joint, want, r["angle"]))
            joint = joint % 6 + 1
            time.sleep(max(0.0, o["tick"] / ts - (time.monotonic() - now_t)))
        goal_i = [int(v) for v in goal[:5]] + [int(round(b[5]))]
        self.bus.write6({j: goal_i[j - 1] for j in self.joints}, ahead_ms)
        for k in range(GRIP_WAIT_N + 1):
            time.sleep(max(o["ahead"], 0.3) / ts)
            self.readings = self.bus.read_all()
            now = self.angles()
            if any(v is None for v in now):
                raise RuntimeError("각도를 읽지 못한 관절이 있어 정지: %s" % now)
            bad = [i for i in range(5) if abs(now[i] - goal_i[i]) > self._tol]
            if not bad:
                return now
            if self.stop.is_set():
                self._halt()
                raise Stopped("정지 요청: 연속 이동 끝에서 멈춤")
        self._halt()
        raise RuntimeError("%d번 목표 %d° 인데 %d° - 명령이 무시되었거나 막힘, 정지" % (bad[0] + 1, goal_i[bad[0]], now[bad[0]]))


GRIP_FEEL = {"start_back": 15, "step": 3, "lag": 4, "squeeze": 3, "all": True, "start_back_all": 35}
# 막힐 때까지 닫기 (deg). sort_config.json 의 grip_feel 로 바꾼다. all: close_max 가 없는 물체도 close(목표값)까지 닫되 막히면 멈춘다.
# start_back_all: 그때 목표보다 이만큼 앞에서부터 조금씩 닫는다 (실물 2026-11-24: 지우개가 목표 168 에 137 에서 막힘)


def feel_for(spec, opt=None):
    """물체 값 -> run_plan 의 feel (close, 닫는 한계, 설정). 막힐 때까지 닫기를 쓰지 않으면 None."""
    o = dict(GRIP_FEEL)
    o.update({k: v for k, v in (opt or {}).items() if not k.startswith("_")})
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


def run_plan(plan, start, run, on_label=None, feel=None):
    """계획을 실행한다. on_label(설명, 'before'|'after') 로 단계 시작·끝을 알린다. 마지막 명령 자세를 돌려준다.
    feel = (close, close_max, 설정) 을 주면 '집기' 단계를 정한 각도 대신 막힐 때까지 닫기로 하고,
    그 뒤 물체를 쥔 단계의 서보6 은 그때 정해진 각도로 바꿔 보낸다."""
    prev = list(start)
    carrying, hold = False, None
    for label, rows in plan:
        if on_label:
            on_label(label, "before")
        if label.startswith("집기"):
            carrying = True
        elif label.startswith("놓기"):
            carrying, hold = False, None
            if hasattr(run, "grip_ref"):
                run.grip_ref = None
        if not carrying and hasattr(run, "stream") and label.startswith(("물체 위", "관측 자세 (")) and run.can_stream(rows, prev):
            run.stream(rows[-1][0])                                    # 빈 손으로 높은 곳을 지나는 구간만 이어서
            prev = list(rows[-1][0])
            rows = []
        for s6, order, _ in rows:
            if feel and label.startswith("집기"):
                hold = close_until_blocked(run, s6, prev, feel[0], feel[1], feel[2])
            if hold is not None:
                s6 = list(s6[:5]) + [hold]
            if not (feel and label.startswith("집기")):
                run.go(s6, order, prev, carrying)
            prev = list(s6)
        if label.startswith("집기") and hasattr(run, "grip_ref"):
            run.grip_ref = run.angles()[5]
        if on_label:
            on_label(label, "after")
    return prev


def look_plan(run):
    """현재 자세 -> 관측 자세 계획. 이미 관측 자세면 (시작, None). 위치를 모르거나 경로가 위험하면 RuntimeError."""
    P = load_pick()
    now = run.angles()
    if not run.usable() or any(v is None for v in now):
        raise RuntimeError("위치를 모르는 관절이 있어 움직이지 않습니다. servo_ui 로 확인하세요.")
    start = [int(v) for v in now]
    if at_look(start) and start[5] <= P.GRIP_OPEN + 5:
        return start, None
    plan = P.with_orders([("관측 자세로 (관절 보간)", [v + [P.GRIP_OPEN] for v in P.joint_path(start[:5], P.arm.LOOK)])], start)
    bad = P.check_path(plan, start)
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
                            merge(found, det.infer(f), self.cfg["conf"], self.cfg["cap_edge_px"], f if cap_on else None)
                        if frame is None:
                            reply.put(RuntimeError("카메라 프레임 없음"))
                        else:
                            items = analyse(found, self.get_rules(), self.cfg, frame)
                            self.items, self.items_count = items, last
                            reply.put((items, frame))
                    elif self.live:
                        t0 = time.time()
                        f, count, _, _ = self.camera.latest()
                        if f is not None and count != last:
                            last = count
                            found = merge([], det.infer(f), self.cfg["conf"], self.cfg["cap_edge_px"], f if cap_on else None, self._cap_cache)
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
    mode: "execute" 실제 팔 / "dry" 실제 카메라 + 가짜 팔 (계획·가상 구동, 물체 하나만) / "sim" 가상 장면 + 가짜 팔"""

    def __init__(self, events, vision, cfg, mode="dry", world=None, smooth=False, speed=20.0, tscale=1.0, start_pose=None):
        threading.Thread.__init__(self, name="sort-worker")
        self.daemon = True
        self.events, self.vision, self.cfg, self.mode, self.world = events, vision, cfg, mode, world
        self.smooth, self.speed, self.tscale = smooth, speed, tscale
        self.pause = False
        self.streaming = False                     # True 면 --stream (StreamRunner). smooth 보다 우선한다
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
                                       mode=self.mode, smooth=self.smooth, stream=self.streaming, counts=dict(self.counts))))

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
        factory = None
        if self.mode != "execute":
            factory = fake_arm_factory(self.start_pose or (list(P.arm.LOOK) + [P.GRIP_OPEN]))
        if self.streaming:
            self.run_obj = StreamRunner(self.speed, self.log, self.stop, factory, self.tscale, self.cfg.get("stream"))
        elif self.smooth:
            self.run_obj = FlowRunner(self.speed, self.log, self.stop, factory, self.tscale)
        else:
            self.run_obj = StepRunner(self.speed, self.log, self.stop, factory)
        ang = self.run_obj.angles()
        self.log("팔 연결됨 (%s, %s). 1~6번 각도 %s. 이동 명령은 보내지 않았습니다."
                 % ("실제 팔" if self.mode == "execute" else "가짜 팔", "빈 손 연속 이동(stream)" if self.streaming else ("함께 이동(write6)" if self.smooth else "한 관절씩"), ang))
        if not self.run_obj.usable():
            self.log("위치를 모르는 관절이 있습니다. 움직이지 않습니다.")
        elif not at_look(ang):
            self.log("관측 자세가 아닙니다. 팔 주변을 비우고 '관측 자세로'를 누르세요.")

    def _need_run(self):
        if self.run_obj is None:
            raise Stopped("팔이 연결되지 않았습니다. '팔 연결'을 먼저 누르세요")
        return self.run_obj

    def do_look(self):
        run = self._need_run()
        self.vision.live = False
        start, plan = look_plan(run)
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
        last, done = None, 0
        while True:
            self.stage = "검출"
            self.state()
            items = self._detect()
            self._verify(last, items)
            last = None
            if done >= limit:
                break
            self.log("검출 %d개: %s" % (len(items), ", ".join("%s %.2f" % (KO.get(i["cls"], i["cls"]), i["score"]) for i in items) or "없음"))
            nxt = plan_next(items, self.counts, self.fails, self.cfg, self.log, self.slot_uses)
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
                run_plan(plan, now, run, on_label, feel)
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
