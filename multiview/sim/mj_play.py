#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""계획한 길을 MuJoCo 물리 시뮬레이션으로 돌린다 (2026-12-18, 하드웨어 없음, 실물 미시험, 대회 이후 개인 시험 항목).

    ~/dofbot_sim_env/python/bin/python3 -I multiview/sim/mj_play.py <scene_*_map.json ...> [--only id,id] [--planners route,grid] [--worlds scene,task] [--no-save]

Python 3.10 이상 + mujoco 가 있어야 한다 (Jetson 의 시스템 Python 3.6 에서는 돌지 않는다. 2026-12-18 에 독립 Python 3.12 + mujoco 3.17.0 을
~/dofbot_sim_env 에 설치해 돌렸다: multiview/README.md). 저장소의 다른 코드는 import 하지 않고 맵 장면 JSON(map/map_scene.py 가 만든 scene_*_map.json)만 읽는다.

하는 일: 물체마다 · 계획기마다(route = 후보 길, grid = 격자 탐색) · 장면마다(scene = 그대로, task = 작업 순서대로: 먼저 옮긴 물체를 뺀 장면)
  1. sim/dofbot_measured.xml(실측 치수 DOFBOT) 에 장면의 물체(자유 몸체)와 검출에 없는 덩어리(고정 상자, 맵의 sim_static)를 넣어 모델을 만든다.
     ~/dofbot_data/yahboom_model/mj/dofbot_yahboom.xml (sim/yahboom_mesh.py 가 Yahboom CAD 형상을 입힌 모델) 이 있으면 그것을 쓴다 (--arm simple 이면 쓰지 않는다).
     그 모델은 베이스~그리퍼 몸체의 충돌이 CAD 부품별 볼록 껍질이고 (카메라·브래킷·서보가 실제 자리에 있다), 손가락·패드는 같다. 결과 meta.arm 에 어느 모델인지 적는다.
  2. 장면 JSON 의 carry[].play.<계획기>.tr (기구학 재생과 같은 궤적 [t_ms, 서보 1~6], 0.1 초 간격. 없으면 키프레임 kf)를 시간에 따라 보간해 위치 구동기 목표로 준다.
  3. 접촉(팔 ↔ 다른 물체·덩어리·상자 벽·바닥, 든 물체 ↔ 주변), 집혔는지, 옮기다 떨어뜨렸는지, 상자 안에 놓였는지, 다른 물체가 밀렸는지를 센다.
  4. 팔 관절·물체 자세를 25 Hz 로 적어 scene_<폴더>_mj.json 으로 저장한다 (뷰어의 "MuJoCo 물리" 재생이 읽는다). index.json 의 맵 항목에 "mj" 를 적는다.

가정 (실측이 아닌 값은 결과를 읽을 때 감안한다)
  - 서보: 명령 각도를 거의 그대로 따라가는 위치 구동기 (kp 400 N·m/rad, kv 6, 토크 한계 ±3 N·m). 실물의 처짐·유격·속도 한계는 넣지 않았다.
    명령 각도에는 dofbot_arm._corrected 의 처짐 보정이 들어 있어, 시뮬레이션의 끝은 실제 끝이 있을 곳보다 보정량(약 5 mm)만큼 높다 (기구학 재생과 같은 한계).
    물체는 바닥에서 집혀 명령만큼 올라가므로 든 물체 바닥의 높이는 이 차이의 영향을 거의 받지 않는다. 달라지는 것은 물체의 어디를 쥐는가(약 5 mm 위)다.
  - 집게: 닫으라는 명령이면 명령 폭까지 닫은 뒤 0.3 초에 걸쳐 더 조이고 물체에 막혀 멈춘다. 힘 한계 8 N (두 손가락이 기구로 묶여 패드 하나에 약 4 N).
    CAD 모델(yahboom_mesh.py)이면 집게는 링크 기구다: 기어 막대 관절(grip_l/r)을 위치 구동하고 턱(jaw_l/r)은 equality 로 방향을 지킨다.
    쥐는 면은 턱에 붙인 손가락 끝 상자(pad_l/r). 턱 사이 = 2 x (L sin(막대 각) - c). 서보6 ↔ 막대 각은 직결(막대 각 = A - 서보6, A 는 yahboom_mesh 가 contract 두 점에 맞춘 값)이라 턱 사이는 최대 45 mm 다.
    토크 한계는 걸음마다 8 N x L x cos(막대 각) 으로 바꿔 옆으로 미는 힘을 같게 둔다.
    실물의 폭 식(40 + (122 - 각도)/1.8)은 근사이고 고무 패드가 눌리는 것을 이렇게 대신했다. 힘 한계 8 N 과 패드 마찰 2.0 은 원본 강의 모델의 값이다 (실측 아님).
  - 접촉: 타원 마찰 원뿔, impratio 10, noslip 5 회 (쥔 물체가 마찰 한계 안에서 천천히 미끄러지는 수치 오차를 막는다), 다중 접촉점(multiccd).
  - 물체: 강체, 모양은 뷰어·기구학 재생과 같은 품목 도형. 종이컵만 속이 빈 모양(벽 조각 20개, 두께 1.5 mm)으로 만든다. 실제 종이컵은 눌리고 휘므로 컵 결과는 가장 덜 믿을 만하다.
    회전체에서 반지름이 변하는 구간(병 어깨)은 32각 원뿔대 메시로 만든다. 4 mm 원기둥을 쌓았을 때는 계단에 패드 모서리가 걸려 놓을 때 집게가 열리지 않는 일이 있었다 (04:08 비타500).
    질량: 비타500 103 g 은 pick_yolo 의 기록, 나머지는 가정. 작업대 마찰 1.0, 물체 0.8, 공·원기둥의 구름 마찰 0.3 mm.
  - 검출 자리의 물체 도형이 상자 벽·덩어리와 겹치면 시작 전에 수평으로 밀어 맞닿게 한다 (결과의 start_shift).
  - 검출에 없는 덩어리는 움직이지 않는 상자로 둔다 (실제로는 밀릴 수 있다). 상자 벽·바닥, 작업대는 강체. 팔 자신끼리의 충돌은 보지 않는다.
  - task 장면은 먼저 옮긴 물체를 장면에서 뺄 뿐, 그 물체가 상자 안에 쌓여 있는 것은 넣지 않는다.
읽을 때: 아무것도 닿지 않는 길의 결과는 설정에 거의 무관했지만, 팔이 다른 물체를 건드리는 길은 그 뒤(얼마나 밀리는지, 넘어지는지, 집기에 성공하는지)가
  마찰·접촉 설정에 따라 달라졌다 (08:31 큐브 길: 설정을 바꾸기 전에는 병을 넘어뜨리고 못 집음, 뒤에는 스치고 지나가 상자에 넣음). 닿았다는 사실과 닿은 시각만 믿는다.
"""
import argparse
import json
import math
import os
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "dofbot_measured.xml")
XML_CAD = os.path.expanduser("~/dofbot_data/yahboom_model/mj/dofbot_yahboom.xml")   # sim/yahboom_mesh.py 가 만든 파일 (Yahboom CAD 형상. 저장소 밖). 있으면 이것으로 돈다
MODEL = dict(path=XML, name="multiview/sim/dofbot_measured.xml (단순 도형)")

MASS_KG = {"vita500": 0.103, "pingpong_ball": 0.0027, "wood_cube": 0.016, "battery": 0.023, "eraser": 0.019, "paper_cup": 0.004}
MASS_SRC = "비타500 103 g 은 calib/homography/pick_yolo.py 의 기록. 나머지는 가정 (탁구공 2.7 g 은 규격, 원목 큐브 30 mm 는 밀도 0.6, AA 건전지 23 g, 지우개·종이컵은 어림)"
COLOR = {"vita500": "0.55 0.32 0.12 1", "paper_cup": "0.95 0.95 0.92 1", "wood_cube": "0.82 0.66 0.42 1", "battery": "0.2 0.2 0.22 1",
         "eraser": "0.25 0.45 0.85 1", "pingpong_ball": "0.98 0.55 0.10 1"}
ARM_KP, ARM_KV = 400.0, 6.0          # 서보 1~5: 명령을 거의 그대로 따라가게
GRIP_KP, GRIP_KV, GRIP_FORCE = 2000.0, 20.0, 8.0
SQUEEZE_MS = 300.0                   # 명령 폭까지 닫은 뒤 더 조이는 데 걸리는 시간
SQUEEZE_MM = 20.0                    # 조이기 목표: 틈 0 보다 이만큼 더 (목표가 물체 속이어야 얇은 물체에서도 힘 한계까지 민다)
# noslip: MuJoCo 의 부드러운 마찰은 한계보다 훨씬 작은 힘에도 천천히 미끄러진다 (비타500 을 11 초 드는 동안 손안에서 9° 돌았다). 그 수치 미끄러짐을 막는다 (0.6°).
OPTION = dict(cone="elliptic", impratio="10", noslip_iterations="5")
PAD_FRICTION = "2 0.01 0.0005"       # 미끄럼 2.0 (원본 모델), 비틀림 10 mm (패드 높이 20 mm 선 접촉: 마찰계수 x 길이 / 4), 구름
OBJ_FRICTION = "0.8 0.005 0.0001"
ROLL_FRICTION = "0.8 0.005 0.0003"   # 공·원기둥은 구름 마찰을 둔다 (없으면 넘어진 병이 끝없이 구른다). 구름 저항 계수 약 0.015 x 반지름 20 mm
FRUSTUM_SIDES = 32                   # 원뿔대(병 어깨)를 몇 각형으로 근사할지: 반지름 21.5 mm 에서 면이 0.10 mm 안쪽
CUP_WALL_MM, CUP_SIDES = 1.5, 20
RATE_MS = 40                         # 기록 간격 (25 Hz)
SETTLE_S, TAIL_S = 0.5, 1.5          # 시작 전 가라앉히기, 끝난 뒤 지켜보기
TOUCH_N = 0.05                       # 이 힘 이상이면 닿은 것으로 센다
ARM_BODIES = ("base", "link1", "link2", "link3", "link4", "link5", "finger_l", "finger_r", "gear_l", "gear_r", "jaw_l", "jaw_r")
LINK_KP, LINK_KV = 2.0, 0.05         # 링크 집게(CAD 모델): 기어 막대 관절의 위치 구동기 (N·m/rad). 힘 한계는 걸음마다 GRIP_FORCE x 막대 길이 x cos(막대 각)
BODY_KO = {"base": "베이스", "link1": "1번 축 몸체", "link2": "위팔", "link3": "아래팔", "link4": "손목", "link5": "그리퍼 몸체",
           "finger_l": "집게 손가락(왼쪽)", "finger_r": "집게 손가락(오른쪽)", "gear_l": "집게 막대(왼쪽)", "gear_r": "집게 막대(오른쪽)",
           "jaw_l": "집게 손가락(왼쪽)", "jaw_r": "집게 손가락(오른쪽)"}
SIDE_KO = {"left": "왼쪽", "right": "오른쪽"}
NONE, ARM, TARGET, OTHER, LUMP, WALL, BFLOOR, TABLE = range(8)


# ------------------------------------------------------------ 좌표
class Frame(object):
    """매트 좌표(mm) ↔ 로봇 좌표(mm). 장면 JSON 의 arm_model.mat_from_base 를 쓴다."""

    def __init__(self, am):
        M = np.array(am["mat_from_base"], float)
        self.A, self.b = M[:, :2], M[:, 2]
        self.yaw = math.degrees(math.atan2(self.A[0, 1], self.A[0, 0]))      # 매트 X 축의 로봇 좌표 방향각 (A 는 회전: 역 = 전치)

    def base(self, X, Y):
        p = self.A.T.dot(np.array([X, Y], float) - self.b)
        return float(p[0]), float(p[1])

    def mat(self, x, y):
        p = self.A.dot(np.array([x, y], float)) + self.b
        return float(p[0]), float(p[1])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


# ------------------------------------------------------------ 물체 도형 (몸체 좌표: 원점 = 바닥 가운데, z 위, mm)
def shape_geoms(cls, sh):
    """도형 → MuJoCo geom 목록 [dict(type, size, pos, quat, vol(mm^3))]"""
    out = []
    if sh["kind"] == "box":
        L, W, h = sh["size"]
        out.append(dict(type="box", size=(L / 2.0, W / 2.0, h / 2.0), pos=(0, 0, h / 2.0), vol=L * W * h))
    elif sh["kind"] == "sphere":
        r = sh["r"]
        out.append(dict(type="sphere", size=(r,), pos=(0, 0, r), vol=4.0 / 3.0 * math.pi * r ** 3))
    elif cls == "paper_cup":
        (z0, r0), (z1, r1) = sh["profile"][0], sh["profile"][-1]
        t, n = CUP_WALL_MM, CUP_SIDES
        bot = 2.0                                                    # 바닥 원판 두께
        out.append(dict(type="cylinder", size=(r0, bot / 2.0), pos=(0, 0, z0 + bot / 2.0), vol=math.pi * r0 ** 2 * bot))
        a = math.atan2(r1 - r0, z1 - z0)                             # 벽이 수직에서 바깥으로 기운 각
        slant = math.hypot(r1 - r0, z1 - z0)
        rm, zm = (r0 + r1) / 2.0 - t / 2.0, (z0 + z1) / 2.0
        half_w = r1 * math.tan(math.pi / n)                          # 윗테두리 둘레를 덮는 폭 (아래쪽은 겹친다)
        for k in range(n):
            th = 2.0 * math.pi * k / n
            q = quat_mul((math.cos(th / 2.0), 0, 0, math.sin(th / 2.0)), (math.cos(a / 2.0), 0, math.sin(a / 2.0), 0))     # Rz(th) · Ry(a)
            out.append(dict(type="box", size=(t / 2.0, half_w, slant / 2.0), pos=(rm * math.cos(th), rm * math.sin(th), zm), quat=q,
                            vol=t * 2 * half_w * slant))
    else:                                                            # 회전체: 반지름이 같은 구간은 원기둥, 변하는 구간은 원뿔대 (볼록 메시)
        prof = sh["profile"]                                         # 원기둥을 얇게 썰어 쌓으면 계단이 생겨 패드 모서리가 걸린다 (04:08 비타500: 놓을 때 집게가 안 열렸다)
        n = FRUSTUM_SIDES
        ring = [(math.cos(2.0 * math.pi * k / n), math.sin(2.0 * math.pi * k / n)) for k in range(n)]
        for (z0, r0), (z1, r1) in zip(prof[:-1], prof[1:]):
            if z1 - z0 < 1e-6:
                continue
            if abs(r1 - r0) < 1e-6:
                out.append(dict(type="cylinder", size=(r0, (z1 - z0) / 2.0), pos=(0, 0, (z0 + z1) / 2.0), vol=math.pi * r0 * r0 * (z1 - z0)))
                continue
            ra, rb = max(r0, 0.1), max(r1, 0.1)
            out.append(dict(type="mesh", verts=[(r * c, r * s, z) for z, r in ((z0, ra), (z1, rb)) for c, s in ring],
                            vol=n / 2.0 * math.sin(2.0 * math.pi / n) * (z1 - z0) / 3.0 * (ra * ra + ra * rb + rb * rb)))
    return out


def fmt(vals, scale=1.0):
    return " ".join("%.6g" % (float(v) * scale) for v in vals)


# ------------------------------------------------------------ 모델 만들기
def compose(S, present, fr):
    """실측 치수 모델 + 장면의 물체(present: carry 행 목록) + 고정 덩어리 → MJCF 문자열"""
    am = S["arm_model"]
    grip = am["grip"]
    root = ET.parse(MODEL["path"]).getroot()
    xml_dir = os.path.dirname(MODEL["path"])
    for tex in root.find("asset").findall("texture"):
        if tex.get("file"):
            tex.set("file", os.path.normpath(os.path.join(xml_dir, tex.get("file"))))
    comp = root.find("compiler")
    if comp.get("meshdir"):                                          # 문자열로 불러오므로 형상 파일 자리를 절대 경로로
        comp.set("meshdir", os.path.normpath(os.path.join(xml_dir, comp.get("meshdir"))))
    opt = root.find("option")
    for k, v in OPTION.items():
        opt.set(k, v)
    ET.SubElement(opt, "flag", multiccd="enable")
    wb = root.find("worldbody")
    for g in wb.findall("geom"):                                     # 작업대 (매트 그림은 충돌 없음 그대로)
        if g.get("contype") != "0":
            g.set("contype", "2")
            g.set("conaffinity", "3")
    for b in wb.findall("body"):
        arm = b.get("name") == "base"
        for g in b.iter("geom"):                                     # 팔끼리는 충돌하지 않게 (1/2), 나머지와는 충돌 (2/3)
            if g.get("contype") == "0":                              # 겉모습만인 형상 (CAD 모델의 vis_*)
                continue
            g.set("contype", "1" if arm else "2")
            g.set("conaffinity", "2" if arm else "3")
        if not arm:
            # 상자 자리는 장면 파일의 것(계획기가 쓴 설정)을 쓴다. 모델 파일의 자리는 그 파일을 만든 때의 설정이라 어긋날 수 있다
            # (2026-12-18: sort_config 의 상자 자리를 적용한 뒤에도 dofbot_measured.xml 이 기본값 (45, ±215) 로 남아 23 mm 어긋났다)
            fl = [g for g in am.get("boxes") or [] if g.get("box") == (b.get("name") or "")[4:] and g["s"][2] < 5.0]
            if fl:
                b.set("pos", "%.5f %.5f 0" % (fl[0]["p"][0] / 1000.0, fl[0]["p"][1] / 1000.0))
            for k, g in enumerate(b.findall("geom")):
                g.set("name", "%s_%s" % (b.get("name"), "floor" if float(g.get("size").split()[2]) < 0.005 else "wall%d" % k))
    half = grip["open_max"] / 2000.0                                 # 손가락이 끝까지(틈 0) 닫힐 수 있게 연다 (종이컵 벽처럼 얇은 것을 집는다)
    link = link_of(root)
    for b in wb.iter("body"):
        if b.get("name") in ("finger_l", "finger_r", "jaw_l", "jaw_r"):
            if b.get("name").startswith("finger"):
                b.find("joint").set("range", "0 %.5f" % half)
            for g in b.findall("geom"):
                if g.get("friction"):
                    g.set("friction", PAD_FRICTION)
                    g.set("condim", "4")
                    g.set("name", "pad_" + b.get("name")[-1])
    jr = dict((j.get("name"), [float(v) for v in j.get("range").split()]) for j in wb.iter("joint") if j.get("range"))
    for a in root.find("actuator").findall("position"):
        if a.get("name") == "grip" and link:
            a.set("kp", "%g" % LINK_KP)
            a.set("kv", "%g" % LINK_KV)
            a.set("forcerange", "%g %g" % (-GRIP_FORCE * link["L"] / 1000.0, GRIP_FORCE * link["L"] / 1000.0))
            a.set("ctrlrange", "%.5f %.5f" % (link_q(-SQUEEZE_MM, link), link_q(link["w_max"], link)))
        elif a.get("name") == "grip":
            a.set("kp", "%g" % GRIP_KP)
            a.set("kv", "%g" % GRIP_KV)
            a.set("forcerange", "%g %g" % (-GRIP_FORCE, GRIP_FORCE))
            a.set("ctrlrange", "0 %.5f" % (half + SQUEEZE_MM / 2000.0))
        else:
            lo, hi = jr[a.get("joint")]
            a.set("kp", "%g" % ARM_KP)
            a.set("kv", "%g" % ARM_KV)
            a.set("ctrlrange", "%.5f %.5f" % (math.radians(lo), math.radians(hi)))     # 구동기 목표는 라디안 (compiler angle 은 ctrlrange 를 바꾸지 않는다)
    for e in root.find("equality").findall("joint"):                 # 두 손가락은 기구로 묶여 있다: 기본값(0.02 s)은 물러서 한쪽만 닫힌다
        e.set("solref", "0.004 1")
        e.set("solimp", "0.95 0.99 0.001")
    masses = {}
    for r in present:
        p = r["play"]
        x, y = fr.base(*p["start"]["mat"])
        b = ET.SubElement(wb, "body", name="obj_" + r["id"], pos="%.5f %.5f 0.0003" % (x / 1000.0, y / 1000.0), euler="0 0 %.3f" % (p["start"]["yaw"] + fr.yaw))
        ET.SubElement(b, "freejoint", name="free_" + r["id"])
        geoms = shape_geoms(r["cls"], p["shape"])
        mass = MASS_KG.get(r["cls"], 0.02)
        dens = mass / (sum(g["vol"] for g in geoms) * 1e-9)
        masses[r["id"]] = mass
        for k, g in enumerate(geoms):
            roll = g["type"] in ("sphere", "cylinder", "mesh")
            e = ET.SubElement(b, "geom", type=g["type"], density="%.2f" % dens, rgba=COLOR.get(r["cls"], "0.6 0.6 0.6 1"),
                              friction=ROLL_FRICTION if roll else OBJ_FRICTION, condim="6" if roll else "3", contype="2", conaffinity="3")
            if g["type"] == "mesh":                                  # 꼭짓점만 주면 MuJoCo 가 볼록 껍질을 만든다 (몸체 좌표 그대로)
                name = "hull_%s_%d" % (r["id"], k)
                ET.SubElement(root.find("asset"), "mesh", name=name, vertex=" ".join(fmt(v, 0.001) for v in g["verts"]))
                e.set("mesh", name)
                continue
            e.set("size", fmt(g["size"], 0.001))
            e.set("pos", fmt(g["pos"], 0.001))
            if g.get("quat"):
                e.set("quat", fmt(g["quat"]))
    for i, (X, Y, z0, z1) in enumerate(S.get("sim_static") or []):
        x, y = fr.base(X, Y)
        c = S["map"]["cell"] / 2000.0
        ET.SubElement(wb, "geom", name="lump_%d" % i, type="box", size="%.5f %.5f %.5f" % (c, c, (z1 - z0) / 2000.0), pos="%.5f %.5f %.5f" % (x / 1000.0, y / 1000.0, (z0 + z1) / 2000.0),
                      euler="0 0 %.3f" % fr.yaw, rgba="0.92 0.35 0.16 1", contype="2", conaffinity="3")
    return ET.tostring(root, encoding="unicode"), masses


# ------------------------------------------------------------ 한 번 돌리기
def link_of(root):
    """CAD 모델의 링크 집게 값 (yahboom_mesh.grip_mjcf 가 적어 둔 것). 단순 모델이면 None.
    턱 사이 = 2 x (L sin(막대 각) - c), 관절 값 = 막대 각 - th0."""
    e = root.find("custom/numeric[@name='grip_link']")
    if e is None:
        return None
    v = [float(x) for x in e.get("data").split()]
    L, c, th0, ext = v[:4]
    return dict(L=L, c=c, th0=math.radians(th0), ext=ext, w_max=2.0 * (L - c), A=v[4] if len(v) > 4 else None)


def link_width(s6, link):
    """서보6 각도 → 턱 사이 mm (직결 링크식: 막대 각 = A - 서보6). 가장 벌어지는 각(막대 90°)보다 더 열라는 명령은 거기서 멈춘 것으로 본다."""
    th = math.radians(min(90.0, link["A"] - s6))
    return max(0.0, 2.0 * (link["L"] * math.sin(th) - link["c"]))


def link_q(gap, link):
    """턱 사이(mm, 음수 = 물체 속까지 조이기) → 기어 막대 관절 값 (rad)"""
    return math.asin(max(-1.0, min(1.0, (gap / 2.0 + link["c"]) / link["L"]))) - link["th0"]


def link_gap(q, link):
    return 2.0 * (link["L"] * math.sin(q + link["th0"]) - link["c"])


def grip_width(s6, grip):
    k = grip.get("link")
    if k:                                                             # CAD 링크식 (map/grip_link.py 와 같은 식. 장면 파일에 값이 적혀 있다)
        return max(0.0, min(grip["open_max"], 2.0 * (k["L"] * math.sin(math.radians(min(90.0, k["A"] - s6))) - k["c"])))
    return min(grip["open_max"], max(grip["w_min"], grip["w0"] + (grip["deg0"] - s6) / grip["deg_per_mm"]))


def tilt_deg(q):
    """몸체 z 축이 수직에서 기운 각"""
    w, x, y, z = q
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))


def settle_overlap(m, d, obj_b):
    """시작 자리에서 물체 도형이 상자 벽·덩어리·다른 물체와 겹쳐 있으면 수평으로 밀어 맞닿게 한다. 반환 {id: 옮긴 거리 mm}.
    검출 자리와 설정의 상자 자리가 몇 mm 어긋나 벽 옆 물체가 벽 도형 속에 놓이는 일이 있다 (04:08 큐브 3.7 mm). 그대로 시작하면 겹침을 푸는 힘에 물체가 튕겨 나간다."""
    body_obj = dict((b, oid) for oid, b in obj_b.items())
    adr = dict((oid, int(m.jnt_qposadr[m.body_jntadr[b]])) for oid, b in obj_b.items())
    home = dict((oid, d.qpos[a:a + 2].copy()) for oid, a in adr.items())
    for _ in range(40):
        mujoco.mj_forward(m, d)
        push = {}
        for c in range(d.ncon):
            con = d.contact[c]
            n = np.array(con.frame[:3])                                # 도형 1 → 도형 2
            h = float(np.hypot(n[0], n[1]))
            if con.dist > -1e-4 or h < 0.5:                            # 0.1 mm 넘게 겹친 것만, 위아래로 닿은 것(바닥)은 건드리지 않는다
                continue
            o1, o2 = body_obj.get(int(m.geom_bodyid[con.geom[0]])), body_obj.get(int(m.geom_bodyid[con.geom[1]]))
            if o1 is None and o2 is None:
                continue
            step = (-float(con.dist) + 2e-4) * n[:2] / h * (0.5 if (o1 and o2) else 1.0)
            for oid, sgn in ((o1, -1.0), (o2, 1.0)):
                if oid and (oid not in push or np.linalg.norm(step) > np.linalg.norm(push[oid])):
                    push[oid] = sgn * step
        if not push:
            break
        for oid, v in push.items():
            d.qpos[adr[oid]:adr[oid] + 2] += v
    mujoco.mj_forward(m, d)
    out = {}
    for oid, a in adr.items():
        mm = float(np.linalg.norm(d.qpos[a:a + 2] - home[oid])) * 1000.0
        if mm > 0.3:
            out[oid] = round(mm, 1)
    return out


def run(S, row, kind, world, fr, trace=None):
    """물체 하나 · 계획기 하나 · 장면 하나. 반환 dict (요약 + 뷰어용 기록). trace(t_ms, model, data, 패드 힘) 를 주면 기록 간격마다 부른다 (확인용)."""
    am = S["arm_model"]
    grip = am["grip"]
    p = row["play"][kind]
    gone = list((row["play"].get("order") or {}).get("gone") or []) if world == "task" else []
    present = [r for r in S["carry"] if r.get("play") and r["id"] not in gone]
    xml, masses = compose(S, present, fr)
    link = link_of(ET.fromstring(xml))
    m = mujoco.MjModel.from_xml_string(xml)
    d, d2 = mujoco.MjData(m), mujoco.MjData(m)
    dt = m.opt.timestep
    name = lambda t, i: mujoco.mj_id2name(m, t, i)                                   # noqa: E731
    B, G = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM
    # 도형 분류
    grp = np.zeros(m.ngeom, int)
    who = [""] * m.ngeom
    pad = np.zeros(m.ngeom, bool)
    for g in range(m.ngeom):
        bn, gn = name(B, m.geom_bodyid[g]) or "", name(G, g) or ""
        if bn in ARM_BODIES:
            grp[g], who[g], pad[g] = ARM, BODY_KO[bn], gn.startswith("pad_")
        elif bn.startswith("obj_"):
            oid = bn[4:]
            grp[g] = TARGET if oid == row["id"] else OTHER
            who[g] = oid
        elif bn.startswith("box_"):
            grp[g], who[g] = (BFLOOR if gn.endswith("_floor") else WALL), bn[4:]
        elif gn.startswith("lump_"):
            grp[g], who[g] = LUMP, "검출에 없는 덩어리"
        elif gn == "table":
            grp[g], who[g] = TABLE, "작업대"
    names = dict((r["id"], r["ko"]) for r in S["carry"])
    n_cls = {}
    for r in S["carry"]:
        n_cls[r["cls"]] = n_cls.get(r["cls"], 0) + 1
    seq = {}
    for r in S["carry"]:                                              # 같은 품목이 여럿이면 번호를 붙인다 (뷰어와 같은 이름)
        seq[r["cls"]] = seq.get(r["cls"], 0) + 1
        if n_cls[r["cls"]] > 1:
            names[r["id"]] = "%s %d" % (r["ko"], seq[r["cls"]])
    obj_b = dict((r["id"], mujoco.mj_name2id(m, B, "obj_" + r["id"])) for r in present)
    tgt_b = obj_b[row["id"]]
    tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    b5 = mujoco.mj_name2id(m, B, "link5")
    # 시간표
    kf = np.array(p["kf"], float)
    tr = np.array(p["tr"], float) if p.get("tr") else kf           # 궤적(play_plan.timeline: 대회 코드와 같은 가속·감속 궤적을 0.1 초마다 찍은 것)이 있으면 그것을 따라간다
    T_end = float(tr[-1, 0])
    ph = p["phases"]
    k_g = next(h for h in ph if h["kind"] == "grasp")["k0"]
    t_a, t_b = float(kf[k_g - 1, 0]), float(kf[k_g, 0])                # 닫기 시작 · 명령 폭에 닿는 때
    t_grasp, t_rel = float(p["t_grasp"]), float(p["t_release"])
    w_close = link_width(p["grip"]["close"], link) if link and link["A"] else grip_width(p["grip"]["close"], grip)

    def servo(t):
        return [float(np.interp(t, tr[:, 0], tr[:, c])) for c in range(1, 7)]

    def targets(t):
        s = servo(t)
        q = [math.radians(v) for v in (s[0] - 90.0, 90.0 - s[1], 90.0 - s[2], 90.0 - s[3], s[4] - 90.0)]
        gap = grip_width(s[5], grip)
        if link:
            gap = link_width(s[5], link) if link["A"] else min(gap, link["w_max"])     # CAD 링크식의 폭 (계획기의 직선식과 122~150° 에서는 3 mm 안, 그 밖에서는 다르다)
        if t_b < t < t_rel:
            gap = w_close - (w_close + SQUEEZE_MM) * min(1.0, (t - t_b) / SQUEEZE_MS)   # 명령 폭까지 닫은 뒤 더 조인다 (물체에 막혀 멈추고 힘 한계까지 민다)
        return q, (link_q(gap, link) if link else (grip["open_max"] - gap) / 2000.0)

    J = mujoco.mjtObj.mjOBJ_JOINT
    qa = lambda n: int(m.jnt_qposadr[mujoco.mj_name2id(m, J, n)])                    # noqa: E731
    if link:
        fa = [(qa("grip_l"), 1.0), (qa("jaw_l"), -1.0), (qa("grip_r"), 1.0), (qa("jaw_r"), -1.0)]
        a_grip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "grip")
    else:
        fa = [(qa("finger_l"), 1.0), (qa("finger_r"), 1.0)]

    def set_fingers(dd, f):
        for adr, sgn in fa:
            dd.qpos[adr] = sgn * f

    def gap_now():
        if link:
            return (link_gap(d.qpos[fa[0][0]], link) + link_gap(d.qpos[fa[2][0]], link)) / 2.0
        return grip["open_max"] - (d.qpos[fa[0][0]] + d.qpos[fa[1][0]]) * 1000.0

    q0, f0 = targets(0.0)
    d.qpos[:5] = q0
    set_fingers(d, f0)
    d.ctrl[:5] = q0
    d.ctrl[5] = f0
    shifted = settle_overlap(m, d, obj_b)
    for _ in range(int(SETTLE_S / dt)):
        mujoco.mj_step(m, d)
    start = dict((oid, (d.xpos[b].copy(), d.xquat[b].copy(), d.xipos[b].copy())) for oid, b in obj_b.items())
    # 기록
    rec_t, rec_arm, rec_obj = [], [], dict((oid, []) for oid in obj_b)
    ev = {}                                                           # (누가, 무엇에) → dict(t0, t1, n, f)
    err_q, err_tip, tip_at = 0.0, 0.0, {}
    f6 = np.zeros(6)
    n_steps = int(round((T_end / 1000.0 + TAIL_S) / dt))
    every = int(round(RATE_MS / 1000.0 / dt))
    t_up, t_drop, pad_since, held_end, t_held = None, None, None, False, -1e9   # 떠오른 때, 놓친 때, 마지막으로 패드가 쥐고 있던 때

    def thing(g, k):
        side = SIDE_KO.get(who[g], who[g])
        return {OTHER: names.get(who[g], who[g]), LUMP: who[g], WALL: "%s 상자 벽" % side, BFLOOR: "%s 상자 바닥" % side, TABLE: "작업대"}[k]
    z_max = 0.0                                                       # 든 동안 가장 높이 올라간 양 (무게중심)
    grip_n = []                                                       # 든 동안 패드가 누르는 힘 (두 패드 합)
    in_hand = []                                                      # 든 물체의 그리퍼(link5) 좌표 자세: 집은 뒤, 놓기 직전

    def rel_pose():
        R5 = d.xmat[b5].reshape(3, 3)
        return R5.T.dot(d.xipos[tgt_b] - d.xpos[b5]), R5.T.dot(d.xmat[tgt_b].reshape(3, 3))
    t0w = time.time()
    for i in range(n_steps + 1):
        t = i * dt * 1000.0
        tc = min(t, T_end)
        q, f = targets(tc)
        d.ctrl[:5] = q
        d.ctrl[5] = f
        if link:                                                      # 옆으로 미는 힘이 막대 각과 상관없이 GRIP_FORCE 가 되게 (토크 = 힘 x 막대 길이 x cos)
            lim = GRIP_FORCE * link["L"] / 1000.0 * max(0.3, math.cos(d.qpos[fa[0][0]] + link["th0"]))
            m.actuator_forcerange[a_grip] = (-lim, lim)
        if i:
            mujoco.mj_step(m, d)
        # 접촉: 먼저 패드가 대상을 쥐고 있는지 보고, 그다음 닿음을 적는다
        held = False
        fpad = 0.0
        cons = []
        for c in range(d.ncon):
            con = d.contact[c]
            g1, g2 = int(con.geom[0]), int(con.geom[1])
            a, b = grp[g1], grp[g2]
            if a == NONE or b == NONE:
                continue
            if b == ARM or (b == TARGET and a != ARM):
                g1, g2, a, b = g2, g1, b, a                           # 팔을 앞에, 그다음 대상을 앞에
            if a not in (ARM, TARGET):
                continue
            mujoco.mj_contactForce(m, d, c, f6)
            fn = float(f6[0])
            if fn < TOUCH_N:
                continue
            if a == ARM and b == TARGET and pad[g1]:
                held = True
                fpad += fn
            cons.append((g1, g2, a, b, fn))
        if held:
            t_held = t
        for g1, g2, a, b, fn in cons:
            key = None
            if a == ARM and b == TARGET:
                if t < t_a - 1.0:
                    key = ("팔 " + who[g1], "대상(집기 전)")
                elif t > t_rel + 800.0:
                    key = ("팔 " + who[g1], "대상(놓은 뒤)")
            elif a == ARM:
                key = ("팔 " + who[g1], thing(g2, b))
            elif t_up is not None and t < t_rel and t - t_held <= 60.0:   # 든 물체 ↔ 주변 (떠오른 뒤 ~ 놓기 전, 패드가 쥐고 있는 동안)
                key = ("든 물체", thing(g2, b))
            if key:
                e = ev.get(key)
                if e is None:
                    e = ev[key] = dict(t0=t, t1=t, n=0, f=0.0, last=-1)
                if e["last"] != i:
                    e["n"] += 1
                    e["last"] = i
                e["t1"] = t
                e["f"] = max(e["f"], fn)
        if t_grasp <= t < t_rel:
            grip_n.append(fpad)
            gain = float(d.xipos[tgt_b][2] - start[row["id"]][2][2]) * 1000.0
            z_max = max(z_max, gain)
            held_end = held
            if t_up is None and held and gain > 3.0:
                t_up = t
            if t_up is not None:
                if held:
                    pad_since = None
                elif pad_since is None:
                    pad_since = t
                elif t_drop is None and t - pad_since > 150.0:
                    t_drop = pad_since
        if not in_hand and t >= t_grasp:
            in_hand.append(rel_pose())
        if len(in_hand) == 1 and t + dt * 1000.0 >= t_rel:
            in_hand.append(rel_pose())
        if i % every == 0:
            qd = np.degrees(d.qpos[:5])
            gap = gap_now()
            rec_t.append(t)
            rec_arm.append([qd[0] + 90.0, 90.0 - qd[1], 90.0 - qd[2], 90.0 - qd[3], qd[4] + 90.0, grip["deg0"] + (grip["w0"] - gap) * grip["deg_per_mm"]])
            for oid, b in obj_b.items():
                rec_obj[oid].append(list(d.xpos[b] * 1000.0) + list(d.xquat[b]))
            if trace:
                trace(t, m, d, fpad)
            if t <= T_end:
                d2.qpos[:5] = q
                set_fingers(d2, f)
                mujoco.mj_kinematics(m, d2)
                e_tip = float(np.linalg.norm(d.site_xpos[tcp] - d2.site_xpos[tcp])) * 1000.0
                err_tip = max(err_tip, e_tip)
                err_q = max(err_q, float(np.abs(np.degrees(d.qpos[:5] - np.array(q))).max()))
                for tag, tt in (("grasp", t_grasp), ("release", t_rel)):
                    if tag not in tip_at and t >= tt:
                        tip_at[tag] = round(e_tip, 1)
    wall_s = time.time() - t0w
    # 결과
    side = row.get("box")
    geom_box = [g for g in S["arm_model"]["boxes"] if g.get("box") == side]
    inner = None                                                      # 목적지 상자 안쪽: 가운데 x, y, 반 크기 x, y, 벽 꼭대기 (로봇 좌표 mm)
    if geom_box:
        fl = next(g for g in geom_box if g["s"][2] < 5.0)
        wl = [g for g in geom_box if g["s"][2] >= 5.0]
        tw = min(min(g["s"][0], g["s"][1]) for g in wl) * 2.0
        inner = (fl["p"][0], fl["p"][1], fl["s"][0] - tw, fl["s"][1] - tw, max(g["p"][2] + g["s"][2] for g in wl))
    com = d.xipos[tgt_b] * 1000.0
    vel = float(np.linalg.norm(d.cvel[tgt_b][3:])) * 1000.0
    in_box = bool(inner and abs(com[0] - inner[0]) < inner[2] and abs(com[1] - inner[1]) < inner[3] and com[2] < inner[4] + 30.0)
    lifted = bool(t_up is not None and z_max >= 5.0)
    ball = row["play"]["shape"]["kind"] == "sphere"
    slip = None
    if len(in_hand) == 2:                                             # 손안에서 움직인 양 (집은 뒤 → 놓기 직전)
        (p0, R0), (p1, R1) = in_hand
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R0.T.dot(R1)) - 1.0) / 2.0))))
        slip = dict(mm=round(float(np.linalg.norm(p1 - p0)) * 1000.0, 1), deg=round(ang, 1))
    if not lifted:
        verdict = "못 집음"
    elif t_drop is not None:
        verdict = "옮기다 놓침"
    elif in_box:
        verdict = "상자 안에 놓임"
    else:
        verdict = "상자 밖에 놓임"
    moved = []
    for oid, b in obj_b.items():
        if oid == row["id"]:
            continue
        dpos = float(np.linalg.norm(d.xpos[b] - start[oid][0])) * 1000.0
        tl = tilt_deg(d.xquat[b]) - tilt_deg(start[oid][1])
        if dpos > 5.0 or abs(tl) > 10.0:
            X, Y = fr.mat(d.xpos[b][0] * 1000.0, d.xpos[b][1] * 1000.0)
            moved.append(dict(id=oid, name=names.get(oid, oid), d_mm=round(dpos, 1), tilt=round(tl, 1), fell=bool(abs(tl) > 45.0), mat=[round(X, 1), round(Y, 1)]))
    events = [dict(a=k[0], b=k[1], t0=int(e["t0"]), t1=int(e["t1"]), ms=int(e["n"] * dt * 1000.0), f=round(e["f"], 2)) for k, e in sorted(ev.items(), key=lambda kv: kv[1]["t0"])]
    Xf, Yf = fr.mat(com[0], com[1])
    res = dict(verdict=verdict, lifted=lifted, z_max=round(z_max, 1), t_up=None if t_up is None else int(t_up), t_drop=None if t_drop is None else int(t_drop),
               held_end=bool(held_end), in_box=in_box,
               final=dict(mat=[round(Xf, 1), round(Yf, 1), round(float(com[2]), 1)], tilt=None if ball else round(tilt_deg(d.xquat[tgt_b]), 1), speed=round(vel, 1)),
               grip_n=round(float(np.median(grip_n)) / 2.0, 2) if grip_n else None, slip=slip, moved=moved, events=events,
               track=dict(q_deg=round(err_q, 2), tip_mm=round(err_tip, 1), at=tip_at), gone=gone, mass_g=round(masses[row["id"]] * 1000.0, 1),
               start_shift=shifted, steps=n_steps, wall_s=round(wall_s, 1))
    # 뷰어용 기록: 팔은 서보 각도 x10, 물체는 로봇 좌표 0.1 mm · 사원수 x1e4. 움직이지 않은 물체는 첫 자세만
    bodies = {}
    for oid, rows in rec_obj.items():
        a = np.array(rows)
        still = float(np.abs(a[:, :3] - a[0, :3]).max()) < 0.3 and float(np.abs(a[:, 3:] - a[0, 3:]).max()) < 0.003
        a = a[:1] if still else a
        bodies[oid] = [int(round(v)) for v in np.concatenate([a[:, :3] * 10.0, a[:, 3:] * 10000.0], axis=1).ravel()]
    res["rec"] = dict(dt=RATE_MS, n=len(rec_t), arm=[int(round(v * 10.0)) for row_ in rec_arm for v in row_], bodies=bodies)
    res["sig"] = [len(p["kf"]), int(T_end), int(np.round(kf[:, 1:] * 100.0).sum())]     # 어느 키프레임으로 돌렸는지 (맵을 다시 만들면 달라진다)
    return res


def line(res):
    s = "%s (들어 올림 %s mm, 패드 하나 %s N" % (res["verdict"], res["z_max"], res["grip_n"])
    if res["slip"] and res["lifted"]:
        s += ", 손안에서 %.1f mm·%.1f°" % (res["slip"]["mm"], res["slip"]["deg"])
    if res["final"]["tilt"] is not None:
        s += ", 끝 기울기 %.0f°" % res["final"]["tilt"]
    s += ")"
    if res["events"]:
        s += " · 닿음: " + ", ".join("%s↔%s %.1fs %.1fN" % (e["a"], e["b"], e["t0"] / 1000.0, e["f"]) for e in res["events"][:6])
    if res["moved"]:
        s += " · 밀림: " + ", ".join("%s %.0fmm%s" % (o["name"], o["d_mm"], " 넘어짐" if o["fell"] else "") for o in res["moved"])
    if res["start_shift"]:
        s += " · 시작 자리 조정: " + ", ".join("%s %.1fmm" % kv for kv in sorted(res["start_shift"].items()))
    s += " · 추종 %.1f° 끝 %.1f mm" % (res["track"]["q_deg"], res["track"]["tip_mm"])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+", help="scene_*_map.json")
    ap.add_argument("--only", default=None, help="물체 id 목록 (쉼표)")
    ap.add_argument("--planners", default="route,grid")
    ap.add_argument("--worlds", default="scene,task")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: 장면 파일이 있는 폴더)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--arm", default="auto", choices=("auto", "cad", "simple"), help="팔 모델: cad = Yahboom CAD 형상 (yahboom_mesh.py 가 만든 파일), simple = 단순 도형, auto = cad 가 있으면 cad")
    a = ap.parse_args()
    if a.arm == "cad" and not os.path.exists(XML_CAD):
        raise SystemExit("%s 가 없다 (sim/yahboom_mesh.py 를 먼저 돌린다)" % XML_CAD)
    if a.arm != "simple" and os.path.exists(XML_CAD):
        MODEL.update(path=XML_CAD, name="Yahboom CAD 형상 + 실측 치수 (multiview/sim/yahboom_mesh.py 가 만든 dofbot_yahboom.xml: 부품별 볼록 껍질 충돌, 집게는 CAD 링크 + 손가락 끝 상자)")
    print("팔 모델: %s" % MODEL["name"])
    only = set(a.only.split(",")) if a.only else None
    for path in a.scenes:
        S = json.load(open(path, encoding="utf-8"))
        folder = S["meta"].get("folder") or os.path.basename(path)[6:-9]
        if "sim_static" not in S:
            print("%s: sim_static 이 없다 (map_scene.py 로 다시 만든 맵 장면이 필요)" % path)
            continue
        fr = Frame(S["arm_model"])
        print("== %s (MuJoCo %s, 덩어리 구간 %d)" % (folder, mujoco.__version__, len(S["sim_static"])))
        runs = {}
        for row in S["carry"]:
            if not row.get("play") or (only and row["id"] not in only):
                continue
            for kind in a.planners.split(","):
                p = row["play"].get(kind)
                if not p or not p.get("kf"):
                    continue
                for world in a.worlds.split(","):
                    if world == "task" and not (row["play"].get("order") or {}).get("gone"):
                        continue
                    res = run(S, row, kind, world, fr)
                    runs.setdefault(row["id"], {}).setdefault(kind, {})[world] = res
                    print("  %-14s %-5s %-5s %s  [%d 걸음 %.0f s]" % (row["id"], kind, world, line(res), res["steps"], res.pop("wall_s")))   # 걸린 시간은 저장하지 않는다 (같은 입력이면 같은 파일)
        if a.no_save or not runs:
            continue
        out_dir = a.out or os.path.dirname(os.path.abspath(path))
        fname = "scene_%s_mj.json" % folder
        doc = dict(meta=dict(folder=folder, made=time.strftime("%Y-%m-%d %H:%M"), mujoco=mujoco.__version__, model=MODEL["name"], arm="simple" if MODEL["path"] == XML else "cad",
                             rate_ms=RATE_MS, tail_s=TAIL_S, option=OPTION, arm_kp=ARM_KP, arm_kv=ARM_KV, grip_kp=GRIP_KP, grip_force_n=GRIP_FORCE, pad_friction=PAD_FRICTION,
                             masses_g=dict((k, round(v * 1000.0, 1)) for k, v in MASS_KG.items()), masses_src=MASS_SRC,
                             assume=["서보는 명령 각도를 거의 그대로 따라감 (kp %g, 토크 한계 3 N·m, 처짐·유격 없음. 끝은 실물보다 처짐 보정량 약 5 mm 높다)" % ARM_KP,
                                     "집게는 명령 폭까지 닫은 뒤 물체에 막힐 때까지 조임 (힘 한계 %g N, 패드 하나에 약 %g N, 패드 마찰 2.0)" % (GRIP_FORCE, GRIP_FORCE / 2.0),
                                     "집게는 CAD 링크(기어 막대 관절 + 턱)와 손가락 끝 상자(CAD 에 없는 부품: 폭 20 mm, 턱 사이 30 mm 일 때 끝이 실측 끝점). 서보6 ↔ 폭은 CAD 의 직결 링크식(턱 사이 최대 45 mm, 서보6 97° 아래로는 더 벌어지지 않는 것으로 봄. 계획기는 직선식·최대 70 mm). 끝까지 벌리면 손가락 끝이 뒤로 20 mm 물러난다. 실물 집게를 재서 맞춘 것이 아니다" if MODEL["path"] != XML else
                                     "집게는 실측 폭의 미끄럼 손가락 (단순 도형)",
                                     "물체는 강체 (종이컵 벽이 눌리는 것은 보지 못함), 질량은 비타500(103 g) 말고는 가정",
                                     "검출에 없는 덩어리는 움직이지 않는 상자, 작업 순서대로 장면은 먼저 옮긴 물체를 뺀 것",
                                     "다른 물체에 닿는 길은 그 뒤의 결과가 마찰·접촉 설정에 민감함"]), runs=runs)
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        print("  저장 %s (%d KB)" % (fname, os.path.getsize(os.path.join(out_dir, fname)) // 1024))
        idx = os.path.join(out_dir, "index.json")
        if os.path.exists(idx):
            index = json.load(open(idx, encoding="utf-8"))
            for e in index:
                if e.get("key") == "%s_map" % folder:
                    e["mj"] = fname
            with open(idx, "w", encoding="utf-8") as f:
                json.dump(index, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
