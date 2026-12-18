# -*- coding: utf-8 -*-
"""DOFBOT MuJoCo 모델 → 실측 치수 모델과 뷰어·검사용 형상 (2026-12-17, 하드웨어 없음, 실물 미시험, 대회 이후 개인 시험 항목).
실측 치수 MJCF 는 2026-12-18 에 MuJoCo 3.17.0 으로 불러 확인했다 (61개 자세에서 끝점·몸체 자리가 이 파일의 기구학과 0.00 mm 차이). 물리 시뮬레이션은 sim/mj_play.py.

    python3 arm_model.py                                   # 기구학 검산: 원본·실측 모델의 끝점을 dofbot_kin.fk 와 비교
    python3 arm_model.py --write ../sim/dofbot_measured.xml # 실측 치수 MJCF 저장
    python3 arm_model.py --json 모델.json                   # 뷰어용 형상 저장

원본: calib/homography/dofbot_simple.xml (강의 12주차의 단순화 모델. 치수는 Yahboom URDF 기준값, 형상은 기본 도형). 읽기만 하고 고치지 않는다.
실측 모델에서 바꾸는 것 (dofbot_kin 의 실측 값과 실제 집게 폭에 맞춘다)
  어깨 축 높이   : 기준 107.5 → H 117.5. 베이스 전체를 그만큼 올리고 아래에 받침을 그린다 (받침은 그림용).
  링크 길이      : 2→3번 축, 3→4번 축 82.85 → L2·L3 83.
  끝점(TCP)      : 4번 축에서 193.85 → L4 189, 옆으로 D4 -7 (그리퍼 휨). 손가락도 D4 만큼 옮기고 끝이 TCP 에 오게 줄인다.
                   고무 패드 가운데는 끝에서 pick_yolo.GRASP_BACK(10 mm) 뒤 = 쥐는 면 가운데.
  집게 폭        : 원본은 34 mm 열림에 20 mm 씩 미끄러짐. 서보6 각도 → 폭은 CAD 링크식(grip_link.py), 최대 open_max(45.4. 대회 코드는 직선식·70).
                   패드 안쪽 면 사이가 open_max 가 되게 손가락을 벌리고, 미끄럼 범위를 서보6 180° 의 폭까지로 잡는다.
  4번 관절 범위  : -90~90 → -90~137 (servo_ui 가 4번 서보를 -47° 까지 쓴다. 관측 자세 LOOK 의 4번이 -39°).
  구동기 범위    : 원본은 1~5번 위치 구동기의 ctrlrange 를 도(-90 90)로 적었지만 MuJoCo 는 이 값을 라디안으로 읽는다 (compiler angle="degree" 는
                   관절 range 만 바꾼다. MuJoCo 3.17.0 에서 확인). 관절 범위와 같은 값을 라디안으로 적는다.
  상자·예시 물체 : 원본의 예시 물체 6개는 빼고, 상자는 설정(pick_yolo.BOX, stereo_bridge.box_geom)의 자리·크기로 바꾼다.
뷰어·검사용 형상은 이 실측 MJCF 를 다시 읽어 만든다 (뷰어가 그리는 것과 MuJoCo 가 읽을 파일이 같다).
팔·카메라를 쓰지 않는다. calib·vla_agent 는 import 만 한다.
"""
from __future__ import print_function
import argparse
import copy
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import carry_check                                   # noqa: E402  (sys.path·빈 모듈 설정 포함)
from calib_bridge import base_to_mat                 # noqa: E402
import grip_link                                     # noqa: E402

C, SB, GP = carry_check.C, carry_check.SB, carry_check.GP
ROOT = carry_check.ROOT
SRC = os.path.join(ROOT, "calib", "homography", "dofbot_simple.xml")
OUT = os.path.join(ROOT, "multiview", "sim", "dofbot_measured.xml")
SAMPLE_BODIES = ("vita500", "wood_cube", "pingpong", "battery", "eraser", "paper_cup")
S4_MIN = -47.0            # servo_ui 의 4번 서보 하한 (CLAUDE.md '4번 확장 범위')
PAD_ZONE_MM = 20.0        # 손가락 끝에서 고무 패드가 덮는 길이 (가운데가 GRASP_BACK)


def _f(s):
    return [float(v) for v in s.split()]


def _s(vals):
    return " ".join(("%.6f" % v).rstrip("0").rstrip(".") if abs(v) > 1e-12 else "0" for v in vals)


def grip_cfg(cfg=None):
    """집게 폭 ↔ 서보6 관계 (grip_plan.width_of 와 같은 식)"""
    P = C.load_pick()
    g = GP.settings(cfg or carry_check.load_cfg(), "grip", GP.GRIP)
    open_max = float(g["open_max_mm"])
    w_min = 0.0                                                        # 링크식: 서보6 173° 에서 턱이 맞닿는다
    # w0·deg0·deg_per_mm 은 물리 기록(mj_play)이 실제 틈을 서보 각도로 적을 때 쓰는 환산식일 뿐이다 (뷰어 gapOf 가 같은 식으로 되돌린다)
    return dict(open_max=open_max, w0=40.0, deg0=122.0, deg_per_mm=float(P.DEG_PER_MM), w_min=round(w_min, 2), link=grip_link.params(),
                pad=float(g["pad_mm"]), finger_w=float(g["finger_w_mm"]), grasp_back=float(P.GRASP_BACK))


def finger_slide(s6, grip):
    """서보6 각도 → 손가락 하나가 안쪽으로 미끄러진 거리 mm (0 = 끝까지 열림)"""
    return (grip["open_max"] - grip_link.width(s6, grip["open_max"])) / 2.0


# ------------------------------------------------------------ 실측 치수 MJCF
def measured_tree(cfg=None, texture_dir=None):
    """원본 MJCF 를 읽어 실측 치수로 바꾼 ElementTree 와 바꾼 내용 목록."""
    cfg = cfg or carry_check.load_cfg()
    P = C.load_pick()
    K = P.K
    grip = grip_cfg(cfg)
    tree = ET.parse(SRC)
    root = tree.getroot()
    root.set("model", "dofbot_measured")
    wb = root.find("worldbody")
    notes = []
    for b in list(wb.findall("body")):
        if b.get("name") in SAMPLE_BODIES or b.get("name") in ("box_left", "box_right"):
            wb.remove(b)
    body = dict((b.get("name"), b) for b in wb.iter("body"))
    # 어깨 축 높이
    h_ref = _f(body["link1"].get("pos"))[2] + _f(body["link2"].get("pos"))[2]
    lift = K.H / 1000.0 - h_ref
    body["base"].set("pos", _s([0, 0, lift]))
    if lift > 1e-6:
        riser = ET.Element("geom", dict(name="riser", type="box", size=_s([0.125, 0.065, lift / 2.0]), pos=_s([-0.055, 0, -lift / 2.0]), rgba="0.30 0.31 0.33 1"))
        body["base"].insert(0, riser)
    notes.append("어깨 축 높이 %.1f → %.1f mm (베이스 %.1f mm 올림)" % (h_ref * 1000, K.H, lift * 1000))
    # 링크 길이
    for name, L in (("link3", K.L2), ("link4", K.L3)):
        p = _f(body[name].get("pos"))
        notes.append("%s 자리 %.2f → %.2f mm" % (name, p[2] * 1000, L))
        body[name].set("pos", _s([p[0], p[1], L / 1000.0]))
    # 끝점
    z5 = _f(body["link5"].get("pos"))[2]
    tcp = [K.D4 / 1000.0, 0.0, K.L4 / 1000.0 - z5]
    site = body["link5"].find("site[@name='tcp']")
    notes.append("끝점 4번 축에서 %.2f → %.1f mm, 옆 %.1f mm" % ((z5 + _f(site.get("pos"))[2]) * 1000, K.L4, K.D4))
    site.set("pos", _s(tcp))
    body["tcpframe"].set("pos", _s(tcp))
    # 집게: 패드 안쪽 면 사이 = open_max (미끄럼 0), 끝 = TCP
    half_open = grip["open_max"] / 2000.0
    pad_t, pad_w = grip["pad"] / 2000.0, grip["finger_w"] / 2000.0
    bar_t = 0.003
    slide = (grip["open_max"] - grip["w_min"]) / 2000.0
    for name, sgn in (("finger_l", 1.0), ("finger_r", -1.0)):
        fb = body[name]
        z_f = _f(fb.get("pos"))[2]
        L = tcp[2] - z_f                                               # 손가락 뿌리 → 끝
        fb.set("pos", _s([tcp[0], sgn * (half_open + 2 * pad_t + bar_t), z_f]))
        fb.find("joint").set("range", _s([0, slide]))
        bar, pad = fb.findall("geom")
        bar.set("size", _s([0.008, bar_t, L / 2.0]))
        bar.set("pos", _s([0, 0, L / 2.0]))
        pad.set("size", _s([pad_w, pad_t, PAD_ZONE_MM / 2000.0]))
        pad.set("pos", _s([0, -sgn * (bar_t + pad_t), L - grip["grasp_back"] / 1000.0]))
    palm = [g for g in body["link5"].findall("geom")][1]
    palm.set("size", _s([0.010, half_open + 2 * pad_t + 2 * bar_t + 0.002, 0.004]))
    palm.set("pos", _s([tcp[0], 0, _f(palm.get("pos"))[2]]))
    notes.append("집게 열림 34 → %.0f mm (서보6 180° 에서 %.1f mm), 손가락 길이 %.1f mm, 옆 %.1f mm" % (grip["open_max"], grip["w_min"], (tcp[2] - 0.030) * 1000, K.D4))
    # 4번 관절 범위
    q4_max = 90.0 - S4_MIN
    body["link4"].find("joint").set("range", _s([-90, q4_max]))
    notes.append("4번 관절 범위 -90~90 → -90~%.0f°" % q4_max)
    hinge = dict((j.get("name"), _f(j.get("range"))) for j in wb.iter("joint") if j.get("type", "hinge") == "hinge" and j.get("range"))
    for a in root.find("actuator"):
        if a.get("joint") in hinge:                                    # 위치 구동기의 목표·범위는 라디안 (관절 range 는 도 그대로)
            a.set("ctrlrange", _s([math.radians(v) for v in hinge[a.get("joint")]]))
        if a.get("joint") == "finger_l":
            a.set("ctrlrange", _s([0, slide]))
    notes.append("1~5번 구동기 ctrlrange 를 라디안으로 (원본은 도로 적혀 있어 MuJoCo 가 범위 없음처럼 읽는다)")
    # 상자
    geom = SB.box_geom(cfg)
    ix, iy, t, wh = geom["inner"][0] / 1000.0, geom["inner"][1] / 1000.0, geom["wall_t"] / 1000.0, geom["wall_h"] / 1000.0
    for side, rgba in (("left", "0.15 0.39 0.92 1"), ("right", "0.94 0.35 0.16 1")):
        c = P.BOX.get(side)
        if c is None:
            continue
        b = ET.SubElement(wb, "body", dict(name="box_%s" % side, pos=_s([c[0] / 1000.0, c[1] / 1000.0, 0])))
        ET.SubElement(b, "geom", dict(type="box", size=_s([ix / 2 + t, iy / 2 + t, 0.001]), pos="0 0 0.001", rgba=rgba))
        for sx in (1, -1):
            ET.SubElement(b, "geom", dict(type="box", size=_s([t / 2, iy / 2 + t, wh / 2]), pos=_s([sx * (ix / 2 + t / 2), 0, wh / 2]), rgba=rgba))
        for sy in (1, -1):
            ET.SubElement(b, "geom", dict(type="box", size=_s([ix / 2 + t, t / 2, wh / 2]), pos=_s([0, sy * (iy / 2 + t / 2), wh / 2]), rgba=rgba))
        notes.append("%s 상자: 중심 (%.0f, %.0f), 안쪽 %.0f x %.0f, 벽 높이 %.0f, 두께 %.0f mm" % (side, c[0], c[1], ix * 1000, iy * 1000, wh * 1000, t * 1000))
    if texture_dir is not None:
        for tex in root.find("asset").findall("texture"):
            if tex.get("file"):
                tex.set("file", os.path.join(texture_dir, os.path.basename(tex.get("file"))).replace(os.sep, "/"))
    return tree, notes


def write_measured(path=OUT, cfg=None):
    out_dir = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    tree, notes = measured_tree(cfg, texture_dir=os.path.relpath(os.path.dirname(SRC), out_dir))
    _indent(tree.getroot())
    head = ("<!-- DOFBOT 실측 치수 모델. multiview/map/arm_model.py 가 calib/homography/dofbot_simple.xml 에서 만든 파일 (직접 고치지 말 것).\n"
            "     MuJoCo 3.17.0 에서 불러 확인 (2026-12-18: 끝점·몸체 자리가 arm_model 의 기구학과 0.00 mm 차이). 물리 재생은 multiview/sim/mj_play.py. 실물 미시험.\n"
            "     구동기 목표(ctrl)는 라디안이다 (1~5번), 집게는 손가락 하나가 미끄러진 거리 m. 바꾼 것:\n%s\n-->\n" % "\n".join("       - " + n for n in notes))
    with open(path, "wb") as f:
        f.write(head.encode("utf-8"))
        f.write(ET.tostring(tree.getroot(), encoding="utf-8"))
        f.write(b"\n")
    return notes


def _indent(e, level=0):
    pad = "\n" + "  " * level
    kids = list(e)
    if kids:
        e.text = pad + "  "
        for k in kids:
            _indent(k, level + 1)
            k.tail = pad + "  "
        kids[-1].tail = pad
    if level and not (e.tail or "").strip():
        e.tail = e.tail or pad


# ------------------------------------------------------------ MJCF → 형상 (mm, 로봇 좌표)
def _euler(deg):
    """MuJoCo 기본 eulerseq "xyz" (도는 축 기준): R = Rx Ry Rz"""
    a, b, c = [math.radians(v) for v in deg]
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rx.dot(Ry).dot(Rz)


def _rgba(g, mats):
    if g.get("rgba"):
        v = _f(g.get("rgba"))
    else:
        v = mats.get(g.get("material"), [0.6, 0.6, 0.62, 1.0])
    return [int(round(255 * c)) for c in v[:3]]


def _geom(g, mats):
    t = g.get("type", "sphere")
    if t not in ("box", "cylinder", "sphere", "capsule"):
        return None
    d = dict(t=t, s=[round(1000 * v, 3) for v in _f(g.get("size"))], p=[round(1000 * v, 3) for v in _f(g.get("pos", "0 0 0"))], c=_rgba(g, mats))
    if g.get("euler"):
        d["r"] = [round(float(v), 6) for v in _euler(_f(g.get("euler"))).reshape(-1)]
    if g.get("name"):
        d["name"] = g.get("name")
    return d


def model_from_tree(tree, cfg=None):
    """MJCF ElementTree → {"bodies": [...], "tcp": {...}, "boxes": [...]} (mm, 도). bodies 는 부모가 먼저 오는 순서."""
    root = tree.getroot()
    mats = {}
    for m in root.find("asset").findall("material"):
        if m.get("rgba"):
            mats[m.get("name")] = _f(m.get("rgba"))
    wb = root.find("worldbody")
    bodies, index = [], {}
    q_of = {"joint1": 0, "joint2": 1, "joint3": 2, "joint4": 3, "joint5": 4, "finger_l": 5, "finger_r": 5}
    tcp = None

    def walk(b, parent):
        nonlocal tcp
        j = b.find("joint")
        geoms = [x for x in (_geom(g, mats) for g in b.findall("geom")) if x]
        kids = b.findall("body")
        if not geoms and j is None and not any(k.findall("geom") or k.find("joint") is not None for k in kids):
            return
        i = len(bodies)
        index[b.get("name")] = i
        d = dict(name=b.get("name"), parent=parent, pos=[round(1000 * v, 3) for v in _f(b.get("pos", "0 0 0"))], joint=None, geoms=geoms)
        if j is not None:
            d["joint"] = dict(name=j.get("name"), type=j.get("type", "hinge"), axis=_f(j.get("axis", "0 0 1")), qi=q_of[j.get("name")],
                              range=[round(v * (1000.0 if j.get("type") == "slide" else 1.0), 3) for v in _f(j.get("range", "0 0"))])
        bodies.append(d)
        s = b.find("site[@name='tcp']")
        if s is not None:
            tcp = dict(body=i, pos=[round(1000 * v, 3) for v in _f(s.get("pos"))])
        for k in kids:
            walk(k, i)

    walk(wb.find("body[@name='base']"), -1)
    boxes = []
    for b in wb.findall("body"):
        if (b.get("name") or "").startswith("box_"):
            p = [1000 * v for v in _f(b.get("pos"))]
            for g in b.findall("geom"):
                gg = _geom(g, mats)
                gg["p"] = [round(gg["p"][k] + p[k], 3) for k in range(3)]
                gg["box"] = b.get("name")[4:]
                boxes.append(gg)
    return dict(bodies=bodies, tcp=tcp, boxes=boxes)


def rot_axis(axis, deg):
    """축(단위 벡터) 둘레 회전 행렬 (로드리게스)"""
    x, y, z = axis
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    k = 1.0 - c
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s], [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                     [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


def body_poses(model, qv):
    """qv = [q1..q5 도, 손가락 미끄럼 mm] → 몸체마다 4x4 (로봇 좌표 mm). MuJoCo 와 같은 순서: 부모 · 자리 · 관절."""
    out = []
    for b in model["bodies"]:
        T = np.eye(4)
        T[:3, 3] = b["pos"]
        j = b["joint"]
        if j is not None:
            if j["type"] == "slide":
                T[:3, 3] += np.array(j["axis"]) * qv[j["qi"]]
            else:
                T[:3, :3] = rot_axis(j["axis"], qv[j["qi"]])
        out.append(T if b["parent"] < 0 else out[b["parent"]].dot(T))
    return out


def qvec(s6, grip):
    """서보 6개 → [q1..q5, 손가락 미끄럼 mm]"""
    return [s6[0] - 90.0, 90.0 - s6[1], 90.0 - s6[2], 90.0 - s6[3], s6[4] - 90.0, finger_slide(s6[5], grip)]


def tcp_of(model, poses):
    T = poses[model["tcp"]["body"]]
    return T[:3, :3].dot(np.array(model["tcp"]["pos"])) + T[:3, 3]


def geom_points(g, step=8.0):
    """도형 표면 표본점 (도형이 붙은 몸체 좌표, mm)"""
    s = g["s"]
    pts = []
    if g["t"] == "box":
        hx, hy, hz = s
        ax = [np.linspace(-h, h, max(2, int(math.ceil(2 * h / step)) + 1)) for h in (hx, hy, hz)]
        for k in range(3):
            a, b = [i for i in range(3) if i != k]
            A, B = np.meshgrid(ax[a], ax[b])
            for sign in (-1.0, 1.0):
                p = np.zeros((A.size, 3))
                p[:, a], p[:, b], p[:, k] = A.ravel(), B.ravel(), sign * (hx, hy, hz)[k]
                pts.append(p)
    elif g["t"] in ("cylinder", "capsule"):
        r, hl = s[0], s[1]
        n = max(8, int(math.ceil(2 * math.pi * r / step)))
        th = np.arange(n) * 2 * math.pi / n
        for z in np.linspace(-hl, hl, max(2, int(math.ceil(2 * hl / step)) + 1)):
            pts.append(np.stack([r * np.cos(th), r * np.sin(th), np.full(n, z)], 1))
        pts.append(np.array([[0, 0, -hl], [0, 0, hl]], float))
    else:
        r = s[0]
        for lat in np.linspace(-math.pi / 2, math.pi / 2, 7):
            n = max(1, int(round(12 * math.cos(lat))))
            th = np.arange(n) * 2 * math.pi / n
            pts.append(np.stack([r * math.cos(lat) * np.cos(th), r * math.cos(lat) * np.sin(th), np.full(n, r * math.sin(lat))], 1))
    p = np.concatenate(pts)
    if g.get("r"):
        p = p.dot(np.array(g["r"]).reshape(3, 3).T)
    return p + np.array(g["p"])


def sample_points(model, step=8.0, skip=("base",)):
    """[(몸체 번호, 몸체 이름, (N,3) 몸체 좌표 점)] : 움직이는 몸체의 도형 표면"""
    out = []
    for i, b in enumerate(model["bodies"]):
        if b["name"] in skip or not b["geoms"]:
            continue
        out.append((i, b["name"], np.concatenate([geom_points(g, step) for g in b["geoms"]])))
    return out


_MODEL = {}


def measured_model(cfg=None):
    """실측 치수 모델 (한 번만 만든다)"""
    if "m" not in _MODEL:
        tree, notes = measured_tree(cfg)
        m = model_from_tree(tree, cfg)
        m["grip"] = grip_cfg(cfg)
        m["notes"] = notes
        o, ex, ey = base_to_mat(0.0, 0.0), base_to_mat(1.0, 0.0), base_to_mat(0.0, 1.0)
        m["mat_from_base"] = [[round(ex[0] - o[0], 6), round(ey[0] - o[0], 6), round(o[0], 3)], [round(ex[1] - o[1], 6), round(ey[1] - o[1], 6), round(o[1], 3)]]
        m["src"] = "calib/homography/dofbot_simple.xml → 실측 치수 (multiview/map/arm_model.py)"
        P = C.load_pick()
        m["look"] = [int(v) for v in P.arm.LOOK] + [int(P.GRIP_OPEN)]
        _MODEL["m"] = m
    return _MODEL["m"]


def check(model, n=300, seed=1):
    """모델 끝점과 dofbot_kin.fk 의 차이 (mm): (최대, 평균)"""
    K = C.load_pick().K
    rng = np.random.RandomState(seed)
    errs = []
    for _ in range(n):
        s = [rng.uniform(0, 180), rng.uniform(0, 180), rng.uniform(0, 180), rng.uniform(S4_MIN, 180), rng.uniform(0, 270)]
        q = K.servo_to_q(s)
        p = tcp_of(model, body_poses(model, list(q) + [0.0]))
        errs.append(float(np.linalg.norm(p - np.array(K.fk(q)[:3]))))
    return max(errs), sum(errs) / len(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", nargs="?", const=OUT, default=None, help="실측 치수 MJCF 저장 경로 (기본 multiview/sim/dofbot_measured.xml)")
    ap.add_argument("--json", default=None, help="뷰어용 형상 JSON 저장 경로")
    a = ap.parse_args()
    ref = model_from_tree(ET.parse(SRC))
    mx, av = check(ref)
    print("원본 모델 (기준 치수)   끝점 - dofbot_kin.fk: 최대 %.2f mm, 평균 %.2f mm" % (mx, av))
    m = measured_model()
    mx, av = check(m)
    print("실측 치수 모델          끝점 - dofbot_kin.fk: 최대 %.4f mm, 평균 %.4f mm" % (mx, av))
    for n in m["notes"]:
        print("  -", n)
    print("몸체 %d개, 도형 %d개, 상자 도형 %d개, 표면 표본점 %d개 (8 mm)" % (len(m["bodies"]), sum(len(b["geoms"]) for b in m["bodies"]), len(m["boxes"]),
                                                          sum(len(p) for _, _, p in sample_points(m))))
    if a.write:
        write_measured(a.write)
        re = model_from_tree(ET.parse(a.write))
        mx, av = check(re)
        print("저장 %s (다시 읽어 검산: 최대 %.4f mm)" % (a.write, mx))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(m, f, ensure_ascii=False, separators=(",", ":"))
        print("저장 %s" % a.json)


if __name__ == "__main__":
    main()
