# -*- coding: utf-8 -*-
"""집는 점(grasp point) 확인·보정 도구. 물체를 화면 여기저기에 두고 검출 중심과 계획된 집는 점이 어디인지 보고,
실물과의 차이를 재어 sort_config.json 의 objects.<품목>.off(집는 점 보정, 매트 [X 오른쪽, Y 정면] mm)에 넣는다.

좌표 계산은 현재 구동 방식(vla_agent → l2_sort_v2/sort_core → calib/homography/pick_yolo)과 같은 함수를 쓴다
(VisionThread.snapshot → analyse → object_xy → grasp_point). 여기서 보이는 점이 실제 집을 때 내려가는 점이다.

  python3 grasp_tune.py                 # 실제 카메라, 팔은 가짜 (좌표만 확인)
  python3 grasp_tune.py --execute       # 실제 팔: 집는 점 위로 가서(그리퍼 열림) 실물과 비교할 수 있다
  python3 grasp_tune.py --sim           # 가상 장면 (카메라·팔 없이 화면 확인)
  python3 grasp_tune.py --once          # 화면 없이 한 번 검출해 표로 출력

화면
  - 영상: 검출 박스, 박스 중심(+), 집는 점(빨간 점 = 집는 높이 z 에서, 빈 원 = 매트 높이 0 에서), 품목·off,
    노란 외곽선 = 좌표 계산에 쓴 원기둥 모델을 그 축 위치에 세워 투영한 것. 실물 실루엣과 겹치면 축 위치가 맞다.
    (○ 는 원근 때문에 병 몸통에 가려진 자리에 찍혀 실물보다 멀고 X=0 쪽으로 보인다. 그것으로 판단하지 않는다.)
  - 표: 품목, 박스 중심(매트 X, Y), 집는 점(매트 X, Y), off, 집는 높이 z, 비고(닿지 않음 등)
  - 보정: 물체를 고르고 "물체가 그리퍼 끝에서 어느 쪽으로 얼마나 떨어져 있나"(매트 X 오른쪽 +, Y 정면 +, mm)를 넣으면
    off 에 더해져 바로 화면에 반영된다. 저장을 누르면 sort_config.json 의 objects.<품목>.off 에 쓴다.
    (불량 품목은 같은 품목의 정상 이름으로 저장된다. defect_dent 처럼 따로 적힌 것은 그 이름으로.)
  - 기록: 지금 보이는 값과 입력한 차이를 runs/grasp_tune_<날짜>.csv 에 한 줄 적고, 그 순간의 카메라 프레임·외곽선 영상·검출 표를
    runs/grasp_tune_frames/ 에 저장한다 ('화면 저장' 버튼은 기록 없이 저장만). 외곽선이 안 맞는 장면은 이렇게 저장해 두면 나중에 분석할 수 있다. 화면 여러 위치에서 기록해
    차이가 위치와 무관하게 일정하면 off 로 보정하고, 위치에 따라 달라지면 off 가 아니라 카메라 보정(extrinsics,
    calib_bridge.BASE_IN_MAT)이나 높이(h)·원기둥 맞춤 문제다.
  - 팔(--execute): 팔 연결 → 관측 자세로 → 집는 점 위로(safe 높이, 그리퍼 열림) → 내려가기(z + 여유, 기본 20 mm)
    → 관측 자세로. 내려간 상태에서 그리퍼 끝과 물체의 어긋남을 눈·자로 잰다. 팔이 움직이는 동안 검출은 멈춘다.

Esc/Space 정지, Ctrl+Q 종료. Python 3.6. 실제 팔은 --execute 가 있어야 움직이고 처음에 확인을 받는다.
"""
from __future__ import print_function
import argparse
import csv
import datetime
import json
import math
import os
import sys
import threading
import time

try:
    import queue
except ImportError:                                  # pragma: no cover
    import Queue as queue

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sort_core as C          # noqa: E402

FONT = "Noto Sans CJK KR"
BG, PANEL, TEXT, MUTED = "#121a26", "#1c293a", "#eef4ff", "#abbcd0"
GREEN, RED, AMBER, BLUE = "#63dfb0", "#ff9696", "#ffd180", "#8cc8ff"
MODE_KO = {"sim": "가상 장면 + 가짜 팔", "dry": "실제 카메라 + 가짜 팔 (팔은 움직이지 않음)", "execute": "실제 팔"}
CSV_COLS = ("time", "cls", "base", "u0", "v0", "u1", "v1", "center_X", "center_Y", "grasp_X", "grasp_Y", "where",
            "off_X", "off_Y", "z", "meas_dX", "meas_dY", "meas_dZ", "note")


def prepare_display():
    os.environ.setdefault("DISPLAY", ":1")
    if hasattr(os, "getuid"):
        auth = "/run/user/{}/gdm/Xauthority".format(os.getuid())
        if "XAUTHORITY" not in os.environ and os.path.exists(auth):
            os.environ["XAUTHORITY"] = auth


# ------------------------------------------------------------------ 좌표·표
def to_px(X, Y, z):
    """매트 좌표 (X, Y, z) -> 영상 픽셀 (보정값으로 투영)"""
    import lying
    P = C.load_pick()
    return lying._to_px(P._mapper(), X, Y, z)


def load_cells():
    """vla_agent/agent_config.json 의 칸(P1~P6) 사각형 [X0, Y0, X1, Y1] (매트 mm). 없으면 {}."""
    path = os.path.join(os.path.dirname(HERE), "vla_agent", "agent_config.json")
    try:
        with open(path, encoding="utf-8") as f:
            cells = json.load(f).get("cells") or {}
        return {k: v for k, v in cells.items() if not k.startswith("_")}
    except Exception:
        return {}


def draw_cells(vis, cells):
    """칸을 지면(z=0)에서 영상에 투영해 초록 사각형과 이름으로 그린다 (vla_agent 화면판과 같은 표시)."""
    if not cells:
        return
    import cv2
    import numpy as np
    P = C.load_pick()
    try:
        m = P._mapper()
    except Exception:
        return
    h, w = vis.shape[:2]
    for name, (x0, y0, x1, y1) in sorted(cells.items()):
        pts = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0], [(x0 + x1) / 2.0, (y0 + y1) / 2.0, 0]], float).reshape(-1, 1, 3)
        uv, _ = cv2.projectPoints(pts, m.rvec, m.tvec, m.K, m.dist)
        uv = uv.reshape(-1, 2)
        poly = uv[:4].astype(np.int32)
        cv2.polylines(vis, [poly.reshape(-1, 1, 2)], True, (120, 230, 120), 1, cv2.LINE_AA)
        cu, cv_ = int(uv[4][0]), int(uv[4][1])
        cv2.drawMarker(vis, (cu, cv_), (120, 230, 120), cv2.MARKER_CROSS, 10, 1)
        if 0 <= cu < w and 0 <= cv_ < h:
            cv2.putText(vis, name, (cu + 6, cv_ - 6), 0, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, name, (cu + 6, cv_ - 6), 0, 0.55, (120, 230, 120), 1, cv2.LINE_AA)


def item_rows(items):
    """analyse 결과 -> 표에 보이는 값. 좌표는 모두 매트 (X 오른쪽, Y 정면) mm.
    집는 점이 없는 물체(규칙상 상자가 없거나 판정 보류)도 좌표가 있으면 집는 점을 계산해 시험할 수 있게 한다 (2026-12-07)."""
    from calib_bridge import base_to_mat
    P = C.load_pick()
    rows = []
    for it in items:
        if it.get("spec") and it.get("xy") is not None:
            it["spec"] = P.spec_for(it["spec"], it["xy"][0], it["xy"][1])     # 실제 팔: 거리에 따른 집는 높이 (비타500)
        spec = it.get("spec") or {}
        if it.get("gp") is None and it.get("xy") is not None and spec.get("z") is not None and not (it.get("note") or "").startswith("닿지"):
            try:
                it["gp"] = P.grasp_point(it["xy"][0], it["xy"][1], spec)
                if it["gp"] is None:
                    it["note"] = "닿지 않음 (%.0f mm)" % math.hypot(*it["xy"])
            except Exception:
                pass
        r = dict(cls=it["cls"], base=it.get("base") or it["cls"], box=[int(v) for v in it["box"]], status=it["status"],
                 center=None, grasp=None, where="", off=tuple(spec.get("off", (0, 0))), z=spec.get("z"), note=it.get("note", ""),
                 lying=bool(it.get("lying")), item=it)
        if it.get("xy") is not None:
            r["center"] = base_to_mat(*it["xy"])
        if it.get("gp") is not None:
            r["grasp"] = base_to_mat(it["gp"][0], it["gp"][1])
            r["where"] = it["gp"][2]
        elif it.get("xy") is not None and not r["note"]:
            r["note"] = "상자 없음"
        rows.append(r)
    return rows


def fmt_xy(p):
    return "(%6.1f, %6.1f)" % (p[0], p[1]) if p else "      -       "


def print_rows(rows):
    print("%-14s %-16s %-16s %-14s %-9s %4s  %s" % ("품목", "중심 (X, Y)", "집는 점 (X, Y)", "어디", "off", "z", "비고"))
    for r in rows:
        print("%-14s %s %s %-14s %-9s %4s  %s" % (r["cls"], fmt_xy(r["center"]), fmt_xy(r["grasp"]), r["where"],
                                                 "(%g, %g)" % r["off"], r["z"] if r["z"] is not None else "-", r["note"]))


def config_key(cfg, cls, base):
    """off 를 적을 objects 의 이름: 불량 이름으로 따로 적혀 있으면 그 이름, 아니면 정상 품목 이름"""
    objs = cfg.get("objects") or {}
    if cls != base and isinstance(objs.get(cls), dict) and "off" in objs[cls]:
        return cls
    return base


def set_off(cfg, cls, base, off):
    """메모리의 설정과 pick_yolo.OBJ 에 off 를 반영한다 (apply_config 가 불량 품목에도 전파)."""
    key = config_key(cfg, cls, base)
    objs = cfg.setdefault("objects", {})
    objs.setdefault(key, {})["off"] = [round(float(off[0]), 1), round(float(off[1]), 1)]
    C.apply_config(cfg)
    return key


def save_config(cfg, path):
    """sort_config.json 의 objects.<품목>.off 만 바꿔 쓴다 (다른 항목과 _설명은 그대로)."""
    import json
    with open(path, encoding="utf-8") as f:
        user = json.load(f)
    objs = user.setdefault("objects", {})
    for name, o in (cfg.get("objects") or {}).items():
        if name.startswith("_") or "off" not in o:
            continue
        objs.setdefault(name, {})["off"] = list(o["off"])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(user, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------ 팔
class ArmWorker(threading.Thread):
    """팔 연결·관측 자세·집는 점 위로·내려가기를 화면 밖 스레드에서 차례로 한다 (vla_agent.Agent 와 같은 호출)."""

    def __init__(self, mode, speed, log, vision, stop, motion):
        threading.Thread.__init__(self, name="arm")
        self.daemon = True
        self.mode, self.speed, self.log, self.vision, self.stop, self.motion = mode, speed, log, vision, stop, motion
        self.cmds = queue.Queue()
        self.run_ = None
        self.busy = None
        self.hover = None        # 지금 집는 점 위에 있을 때 (gx, gy, zs, roll, pitch, z_now)
        self.grip = None         # 집은 상태면 유지 중인 서보6 각도, 열려 있으면 None

    def request(self, name, *args):
        self.cmds.put((name, args))

    def run(self):
        while True:
            name, args = self.cmds.get()
            if name == "quit":
                break
            self.busy = name
            if name == "hover" and len(args) >= 3:
                self.spec = args[2]                           # 이 물체의 바닥 검사 하한(floor_mm, 큐브)을 내려가기·올리기에도 적용
            P = C.load_pick()
            tok = P.floor_push(getattr(self, "spec", None) or {})
            try:
                getattr(self, "do_" + name)(*args)
            except C.Stopped as e:
                self.log("[정지] %s. 팔은 지금 위치에 있습니다." % e)
                self.hover = None
            except RuntimeError as e:
                self.log("[정지] %s. 팔은 지금 위치에 있습니다. 확인한 뒤 '팔 연결'을 다시 누르세요." % e)
                self.disconnect()
            except Exception as e:
                import traceback
                self.log("[오류] %s\n%s" % (e, traceback.format_exc()))
                self.disconnect()
            finally:
                P.floor_pop(tok)
            self.busy = None
            self.vision.live = True

    def connected(self):
        return self.run_ is not None

    def disconnect(self):
        if self.run_ is not None:
            try:
                self.run_.close()
            except Exception:
                pass
            self.run_ = None
        self.hover = None
        self.grip = None

    def grip_angle(self):
        """경유점에 넣을 서보6: 집은 상태면 유지 각도, 아니면 열림"""
        return int(self.grip) if self.grip is not None else C.load_pick().GRIP_OPEN

    def need(self):
        if self.run_ is None:
            raise C.Stopped("팔이 연결되지 않았습니다")
        if not self.run_.usable():
            raise C.Stopped("위치를 모르는 관절이 있습니다")
        return self.run_

    def do_connect(self):
        P = C.load_pick(real_arm=self.mode == "execute")
        self.disconnect()
        factory = None if self.mode == "execute" else C.fake_arm_factory(list(P.arm.LOOK) + [P.GRIP_OPEN])
        self.run_ = C.TrajRunner(self.speed, self.log, self.stop, factory, 1.0, self.motion)
        ang = self.run_.angles()
        self.log("팔 연결됨 (%s). 1~6번 각도 %s. 이동 명령은 보내지 않았습니다." % ("실제 팔" if self.mode == "execute" else "가짜 팔", ang))
        if not self.run_.usable():
            self.log("위치를 모르는 관절이 있습니다. 움직이지 않습니다.")
        elif not C.at_look(ang):
            self.log("관측 자세가 아닙니다. '관측 자세로'를 먼저 누르세요 (팔 주변을 비우세요).")

    def _go(self, steps, start):
        P = C.load_pick()
        plan = P.with_orders(steps, start)
        bad = C.check_traj(plan, start)
        if bad:
            raise RuntimeError("경로 검사: %s" % bad[0])
        run = self.need()
        run.set_speed(self.speed)
        self.vision.live = False
        C.run_plan(plan, start, run)
        time.sleep(0.3)
        run.drain()
        return [int(v) for v in run.angles()]

    def do_look(self):
        run = self.need()
        self.vision.live = False
        start, plan = C.look_plan(run, C.check_traj)
        if plan is None or (self.grip is not None and C.at_look(start)):
            self.log("이미 관측 자세입니다: %s" % start)
        else:
            if self.grip is not None:                                           # 쥔 채면 look_plan 의 '열림'을 유지 각도로 바꾼다
                plan = [(label, [(list(s6[:5]) + [int(self.grip)], order, z) for s6, order, z in rows]) for label, rows in plan]
            self.log("현재 %s -> 관측 자세 (경유점 %d개)" % (start, sum(len(r) for _, r in plan)))
            run.set_speed(self.speed)
            C.run_plan(plan, start, run)
            time.sleep(0.5)
            run.drain()
            if not C.at_look(run.angles()):
                raise RuntimeError("관측 자세에 도착하지 못함: %s" % run.angles())
            self.log("관측 자세 도착: %s" % run.angles())
        self.hover = None

    def do_hover(self, gx, gy, spec, label):
        """관측 자세 -> 집는 점 위 safe 높이 (그리퍼 열림). 실제 집기(plan_path)의 첫 단계와 같은 경유점."""
        P = C.load_pick()
        run = self.need()
        start = [int(v) for v in run.angles()]
        if not C.at_look(start):
            raise C.Stopped("관측 자세가 아닙니다 (%s). '관측 자세로'를 먼저 누르세요." % start)
        zs, roll = float(spec["safe"]), float(spec["roll"])
        g = [P.GRIP_OPEN]
        first, pitch = P.segment((gx, gy, zs), (gx, gy, zs), roll=roll)
        steps = [("그리퍼 열기", [list(P.arm.LOOK) + g]),
                 ("%s 집는 점 위 %.0f mm (관절 보간)" % (label, zs), [v + g for v in P.joint_path(P.arm.LOOK, first[0])])]
        self.log("%s: 집는 점 로봇 좌표 (%.1f, %.1f) 위 %.0f mm 로 이동" % (label, gx, gy, zs))
        now = self._go(steps, start)
        self.hover = (gx, gy, zs, roll, pitch, zs)
        self.log("집는 점 위 도착: %s" % now)

    def do_down(self, z_to):
        """집는 점 위에서 z_to 높이까지 수직으로 내려간다 (그리퍼 열린 채)."""
        P = C.load_pick()
        if self.hover is None:
            raise C.Stopped("먼저 '집는 점 위로'를 누르세요")
        gx, gy, zs, roll, pitch, z_now = self.hover
        run = self.need()
        start = [int(v) for v in run.angles()]
        sol, pitch = P.segment((gx, gy, z_now), (gx, gy, z_to), pitch0=pitch, roll=roll)
        g = self.grip_angle()
        steps = [("내려가기 %.0f -> %.0f mm" % (z_now, z_to), [s + [g] for s in sol])]
        now = self._go(steps, start)
        self.hover = (gx, gy, zs, roll, pitch, z_to)
        self.log("쥐는 면 높이 %.0f mm (그리퍼 끝 약 %.0f mm) 도착: %s. 끝과 물체의 어긋남을 재서 입력하세요."
                 % (z_to, z_to - P.GRASP_BACK, now))

    def do_grip(self, spec, opt):
        """지금 자리에서 집게를 닫는다. sort 와 같은 '막힐 때까지 닫기'(close_until_blocked): close 보다 앞에서부터 조금씩 닫고
        읽은 값이 뒤처지면 멈춰 그 각도 + squeeze 로 유지한다. 막힌 채 큰 각도를 계속 명령하지 않게 하기 위함."""
        if self.hover is None:
            raise C.Stopped("먼저 '집는 점 위로'와 '내려가기'를 하세요")
        if self.grip is not None:
            raise C.Stopped("이미 집은 상태입니다 (서보6 %d°). 먼저 '놓기'를 누르세요" % self.grip)
        run = self.need()
        start = [int(v) for v in run.angles()]
        feel = C.feel_for(spec, opt)
        close = int(spec["close"])
        run.set_speed(self.speed)
        self.vision.live = False
        if feel is None:
            self._go([("집기 (서보6 %d)" % close, [start[:5] + [close]])], start)
            hold = close
        else:
            self.log("집기: 서보6 %d° 까지 막힐 때까지 닫기 (한계 %d°)" % (feel[0], feel[1]))
            hold = C.close_until_blocked(run, start[:5] + [close], start, feel[0], feel[1], feel[2])
            time.sleep(0.3)
            run.drain()
        self.grip = int(hold)
        self.log("집음: 서보6 %d° 유지. 쥔 채 들어 보려면 '들어올리기', 놓으려면 '놓기'." % self.grip)

    def do_lift(self):
        """지금 집게 상태(쥐었든 열렸든) 그대로 safe 높이로 올린다. 쥔 채면 물체를 든 동안의 속도 상한(carry_speed)을 쓴다."""
        P = C.load_pick()
        if self.hover is None:
            raise C.Stopped("집는 점 위에 있지 않습니다")
        gx, gy, zs, roll, pitch, z_now = self.hover
        if z_now >= zs - 1:
            return self.log("이미 safe 높이(%.0f mm)입니다" % zs)
        run = self.need()
        start = [int(v) for v in run.angles()]
        sol, pitch = P.segment((gx, gy, z_now), (gx, gy, zs), pitch0=pitch, roll=roll)
        label = "들어올리기 %.0f mm%s" % (zs, " (쥔 채)" if self.grip is not None else "")
        plan = P.with_orders([(label, [s + [self.grip_angle()] for s in sol])], start)
        bad = C.check_traj(plan, start)
        if bad:
            raise RuntimeError("경로 검사: %s" % bad[0])
        speed = self.speed
        if self.grip is not None:
            speed = min(speed, float((self.motion or {}).get("carry_speed", C.MOTION["carry_speed"])))
        run.set_speed(speed)
        self.vision.live = False
        C.run_plan(plan, start, run)
        time.sleep(0.3)
        run.drain()
        self.hover = (gx, gy, zs, roll, pitch, zs)
        self.log("%s 도착: %s" % (label, [int(v) for v in run.angles()]))

    def do_release(self):
        """집게를 연다 (자리는 그대로)."""
        P = C.load_pick()
        run = self.need()
        start = [int(v) for v in run.angles()]
        if self.grip is None and int(start[5]) == int(P.GRIP_OPEN):
            return self.log("이미 열려 있습니다")
        self._go([("놓기", [start[:5] + [P.GRIP_OPEN]])], start)
        self.grip = None
        self.log("놓음: 서보6 %d°" % P.GRIP_OPEN)

    def do_back(self):
        """한 단계 뒤로: 집은 상태면 놓기 → 내려간 상태면 safe 높이로 → 집는 점 위면 관측 자세로."""
        P = C.load_pick()
        if self.grip is not None:
            self.log("한 단계 뒤로: 놓기")
            return self.do_release()
        if self.hover is not None:
            gx, gy, zs, roll, pitch, z_now = self.hover
            if z_now < zs - 1:
                self.log("한 단계 뒤로: %.0f -> safe %.0f mm 로 올리기" % (z_now, zs))
                return self.do_lift()
            self.log("한 단계 뒤로: 관측 자세로")
            return self.do_look()
        self.log("되돌릴 동작이 없습니다 (관측 자세 또는 미연결)")

    def do_up_look(self):
        """내려간 상태면 safe 높이로 올린 뒤 관측 자세로."""
        if self.hover is not None and self.hover[5] < self.hover[2] - 1:
            self.do_lift()
        if self.grip is not None:
            self.log("물체를 쥔 채 관측 자세로 갑니다 (서보6 %d° 유지)" % self.grip)
        self.do_look()


# ------------------------------------------------------------------ 화면
class TuneUI(object):
    def __init__(self, root, args, cfg, camera, vision, arm, events, mode):
        self.cells = load_cells()                                  # P1~P6 칸 표시 (vla_agent/agent_config.json)
        import tkinter as tk
        self.tk = tk
        self.root, self.args, self.cfg, self.camera, self.vision, self.arm, self.events, self.mode = \
            root, args, cfg, camera, vision, arm, events, mode
        self.cam_count, self.photo = -1, None
        self.rows, self.sel = [], None
        self._pose_cache = {}
        self.frozen = None            # "고정" 을 누르면 그 순간의 행을 유지 (팔이 움직여도 표가 바뀌지 않게)
        self.csv_path = os.path.join(HERE, "runs", "grasp_tune_%s.csv" % datetime.date.today().strftime("%Y%m%d"))
        self.log_path = os.path.join(HERE, "runs", "grasp_tune_%s_%s.log" % (datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), mode))
        self._build()
        self.log("모드: %s. 설정 %s" % (MODE_KO[mode], args.config))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda e: self.stop())
        root.bind("<space>", lambda e: self.stop())
        root.bind("<Control-q>", lambda e: self.close())
        root.after(50, self.poll_camera)
        root.after(100, self.poll_events)
        root.after(300, self.refresh_table)

    def _build(self):
        tk = self.tk
        from tkinter import ttk
        root = self.root
        root.title("집는 점 확인·보정 (grasp_tune)")
        root.configure(bg=BG)
        f = lambda size, bold=False: (FONT, size, "bold" if bold else "normal")
        left = tk.Frame(root, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(10, 6), pady=10)
        right = tk.Frame(root, bg=BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 10), pady=10)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        self.cam_label = tk.Label(left, bg="#000000", fg=MUTED, text="카메라 여는 중", width=640, height=480, font=f(12))
        self.cam_label.pack()
        self.cam_text = tk.StringVar(value="")
        tk.Label(left, textvariable=self.cam_text, bg=BG, fg=MUTED, font=f(9), anchor="w").pack(fill="x")
        tk.Label(left, text="표시: 노란 외곽선 = 좌표 계산에 쓴 원기둥 모델(실물 실루엣과 겹치면 축이 맞음), + 박스 중심, ● 집는 점(집는 높이 z), "
                            "○ 집는 점(매트 높이 0, 원근 때문에 몸통에 가려진 자리에 보임), 빨강 OUT = 닿지 않음. 좌표는 매트 mm (X 오른쪽, Y 정면)",
                 bg=BG, fg=MUTED, font=f(9), anchor="w", wraplength=640, justify="left").pack(fill="x")
        self.log_text = tk.Text(left, height=9, width=78, bg=PANEL, fg=TEXT, font=f(10), state="disabled", wrap="word", relief="flat")
        self.log_text.pack(fill="both", expand=True, pady=(6, 0))

        tk.Label(right, text="검출된 물체 (고르면 아래에서 보정)", bg=BG, fg=TEXT, font=f(12, True), anchor="w").pack(fill="x")
        cols = ("cls", "center", "grasp", "where", "off", "z", "note")
        heads = {"cls": "품목", "center": "중심 X, Y", "grasp": "집는 점 X, Y", "where": "어디", "off": "off", "z": "z", "note": "비고"}
        widths = {"cls": 110, "center": 110, "grasp": 110, "where": 110, "off": 80, "z": 40, "note": 150}
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=7, selectmode="browse")
        for c in cols:
            self.tree.heading(c, text=heads[c])
            self.tree.column(c, width=widths[c], anchor="w")
        self.tree.pack(fill="x")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(4, 0))
        self.var_freeze = tk.BooleanVar(value=False)
        kw = dict(bg=BG, fg=TEXT, selectcolor=PANEL, activebackground=BG, activeforeground=TEXT, font=f(9))
        tk.Checkbutton(row, text="표 고정 (팔이 움직이는 동안 값 유지)", variable=self.var_freeze, command=self.on_freeze, **kw).pack(side="left")

        # 보정
        box = tk.LabelFrame(right, text=" 보정 (고른 물체) ", bg=BG, fg=TEXT, font=f(11, True), padx=8, pady=6)
        box.pack(fill="x", pady=(10, 0))
        self.sel_text = tk.StringVar(value="물체를 고르세요")
        tk.Label(box, textvariable=self.sel_text, bg=BG, fg=BLUE, font=f(10), anchor="w", wraplength=560, justify="left").grid(row=0, column=0, columnspan=8, sticky="w")
        tk.Label(box, text="물체가 그리퍼 끝에서  X(오른쪽 +)", bg=BG, fg=TEXT, font=f(10)).grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.var_dx = tk.StringVar(value="0")
        self.var_dy = tk.StringVar(value="0")
        self.var_dz = tk.StringVar(value="0")
        e = dict(font=f(11), width=6, bg="#ffffff", fg="#101010", insertbackground="#101010", justify="right")
        tk.Entry(box, textvariable=self.var_dx, **e).grid(row=1, column=1, pady=(6, 0))
        tk.Label(box, text="Y(정면 +)", bg=BG, fg=TEXT, font=f(10)).grid(row=1, column=2, padx=(8, 0), pady=(6, 0))
        tk.Entry(box, textvariable=self.var_dy, **e).grid(row=1, column=3, pady=(6, 0))
        tk.Label(box, text="Z(위 +, 기록만)", bg=BG, fg=MUTED, font=f(10)).grid(row=1, column=4, padx=(8, 0), pady=(6, 0))
        tk.Entry(box, textvariable=self.var_dz, **e).grid(row=1, column=5, pady=(6, 0))
        tk.Label(box, text="mm 만큼 떨어져 있다", bg=BG, fg=TEXT, font=f(10)).grid(row=1, column=6, padx=(8, 0), pady=(6, 0))
        row = tk.Frame(box, bg=BG)
        row.grid(row=2, column=0, columnspan=8, sticky="w", pady=(6, 0))
        tk.Button(row, text="off 에 더하기", font=f(10, True), command=self.apply_off).pack(side="left")
        tk.Button(row, text="off 를 0 으로", font=f(10), command=self.zero_off).pack(side="left", padx=(4, 0))
        tk.Button(row, text="기록 (CSV)", font=f(10), command=self.record).pack(side="left", padx=(12, 0))
        tk.Button(row, text="화면 저장", font=f(10), command=self.save_frame).pack(side="left", padx=(4, 0))
        tk.Button(row, text="저장 (sort_config.json)", font=f(10, True), command=self.save).pack(side="left", padx=(12, 0))
        tk.Label(box, text="off 는 '물체가 끝에서 떨어진 방향·거리'를 그대로 더한다. 끝이 물체보다 로봇 쪽(가까이)에 멈췄으면 Y 를 +, 물체 오른쬭이면 X 를 +.".replace("쬭", "쪽"),
                 bg=BG, fg=MUTED, font=f(9), anchor="w", wraplength=560, justify="left").grid(row=3, column=0, columnspan=8, sticky="w", pady=(6, 0))

        # 팔
        box = tk.LabelFrame(right, text=" 팔 (%s) " % MODE_KO[self.mode], bg=BG, fg=TEXT, font=f(11, True), padx=8, pady=6)
        box.pack(fill="x", pady=(10, 0))
        row = tk.Frame(box, bg=BG)
        row.pack(fill="x")
        self.btn_connect = tk.Button(row, text="팔 연결", font=f(10), width=8, command=lambda: self.arm.request("connect"))
        self.btn_look = tk.Button(row, text="관측 자세로", font=f(10), width=10, command=lambda: self.arm.request("look"))
        self.btn_hover = tk.Button(row, text="집는 점 위로", font=f(10, True), width=11, command=self.hover)
        self.btn_down = tk.Button(row, text="내려가기", font=f(10, True), width=8, command=self.down)
        self.btn_up = tk.Button(row, text="올려서 관측 자세로", font=f(10), width=15, command=lambda: self.arm.request("up_look"))
        self.btn_stop = tk.Button(row, text="정지 (Esc)", font=f(10, True), width=10, bg="#b03030", fg="#ffffff", activebackground="#d04040", command=self.stop)
        for b in (self.btn_connect, self.btn_look, self.btn_hover, self.btn_down, self.btn_up, self.btn_stop):
            b.pack(side="left", padx=(0, 4))
        row = tk.Frame(box, bg=BG)
        row.pack(fill="x", pady=(6, 0))
        self.btn_grip = tk.Button(row, text="집기 (막힐 때까지)", font=f(10, True), width=15, command=self.grip)
        self.btn_lift = tk.Button(row, text="들어올리기 (safe)", font=f(10), width=14, command=lambda: self.arm.request("lift"))
        self.btn_release = tk.Button(row, text="놓기", font=f(10), width=8, command=lambda: self.arm.request("release"))
        self.btn_back = tk.Button(row, text="한 단계 뒤로", font=f(10), width=11, command=lambda: self.arm.request("back"))
        for b in (self.btn_grip, self.btn_lift, self.btn_release, self.btn_back):
            b.pack(side="left", padx=(0, 4))
        tk.Label(row, text="뒤로: 집음→놓기, 내려감→safe 높이, 집는 점 위→관측 자세", bg=BG, fg=MUTED, font=f(9)).pack(side="left", padx=(6, 0))
        row = tk.Frame(box, bg=BG)
        row.pack(fill="x", pady=(6, 0))
        tk.Label(row, text="내려가기 높이 = 집는 높이 z +", bg=BG, fg=TEXT, font=f(10)).pack(side="left")
        self.var_hover = tk.StringVar(value=str(self.args.hover_mm))
        tk.Entry(row, textvariable=self.var_hover, **e).pack(side="left", padx=(4, 0))
        tk.Label(row, text="mm (0 이면 실제 집는 높이까지. 그리퍼는 열린 채)", bg=BG, fg=MUTED, font=f(9)).pack(side="left", padx=(4, 0))
        self.state_text = tk.StringVar(value="팔: 연결 안 됨")
        tk.Label(right, textvariable=self.state_text, bg=PANEL, fg=AMBER, font=f(11, True), anchor="w", padx=8, pady=5).pack(fill="x", pady=(8, 0))
        tk.Button(right, text="종료 (Ctrl+Q)", font=f(10), width=12, command=self.close).pack(anchor="e", pady=(8, 0))

    # ------------------------------------------------------------ 기록
    def log(self, text):
        t = time.strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", "%s  %s\n" % (t, text))
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        print("%s  %s" % (t, text))
        try:                                                    # 실행 뒤 되짚어 볼 수 있게 파일에도 남긴다 (runs/grasp_tune_<시각>_<모드>.log)
            d = os.path.dirname(self.log_path)
            if not os.path.isdir(d):
                os.makedirs(d)
            with open(self.log_path, "a", encoding="utf-8") as fp:
                fp.write("%s  %s\n" % (t, text))
        except OSError:
            pass

    def log_async(self, text):
        self.events.put(("log", text))

    def poll_events(self):
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                break
            if ev[0] == "log":
                self.log(ev[1])
        busy = self.arm.busy
        if getattr(self, "auto_froze", False):
            if self.arm.hover is not None:
                self.saw_hover = True
            elif self.saw_hover and not busy:                      # 집는 점 위에 있다가 내려온 뒤(관측 자세·정지) → 표 고정 자동 해제
                self.auto_froze = False
                if self.var_freeze.get():
                    self.var_freeze.set(False)
                    self.on_freeze()
        if busy:
            self.state_text.set("팔: 동작 중 (%s)" % busy)
        elif not self.arm.connected():
            self.state_text.set("팔: 연결 안 됨")
        elif self.arm.hover is not None:
            self.state_text.set("팔: 집는 점 위, 쥐는 면 높이 %.0f mm%s" % (self.arm.hover[5], ", 집음 (서보6 %d°)" % self.arm.grip if self.arm.grip is not None else ""))
        else:
            self.state_text.set("팔: 연결됨 (%s)" % ("관측 자세" if C.at_look(self.arm.run_.angles()) else "관측 자세 아님"))
        self.root.after(100, self.poll_events)

    # ------------------------------------------------------------ 카메라·표
    def overlay(self, frame):
        import cv2
        vis = frame.copy()
        draw_cells(vis, self.cells)                                # P1~P6 칸 (실제 물체를 두는 자리)
        if not self.vision.live:
            cv2.putText(vis, "ARM MOVING - detection paused", (8, 470), 0, 0.5, (0, 200, 255), 1)
        rows = self.frozen if self.frozen is not None else self.rows
        for k, r in enumerate(rows):
            x0, y0, x1, y1 = r["box"]
            sel = self.sel is not None and k == self.sel
            if r["grasp"] is None:
                c = (0, 0, 255) if r["note"].startswith("닿지") else (150, 150, 150)
            else:
                c = (80, 220, 120) if r["status"] == "normal" else (60, 170, 255)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 255) if sel else c, 3 if sel else 2)
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            cv2.line(vis, (cx - 8, cy), (cx + 8, cy), (255, 255, 0), 1)
            cv2.line(vis, (cx, cy - 8), (cx, cy + 8), (255, 255, 0), 1)
            text = r["cls"]
            if r["center"] is not None and not r["lying"]:
                self._draw_model(vis, r)
            if r["grasp"] is not None:
                X, Y = r["grasp"]
                try:
                    u0, v0 = to_px(X, Y, 0.0)
                    uz, vz = to_px(X, Y, float(r["z"] or 0.0))
                    cv2.line(vis, (int(u0), int(v0)), (int(uz), int(vz)), (0, 0, 255), 1)
                    cv2.circle(vis, (int(u0), int(v0)), 7, (0, 0, 255), 1)
                    cv2.circle(vis, (int(uz), int(vz)), 6, (0, 0, 255), -1)
                except Exception:
                    pass
                text += " G(%.0f,%.0f) off(%g,%g)" % (X, Y, r["off"][0], r["off"][1])
                if r["lying"]:
                    text += " LYING"
            elif r["note"].startswith("닿지"):
                text += " OUT"
            else:
                text += " " + (r["note"] or "")
            ty = y0 - 5 if y0 > 16 else y1 + 14
            cv2.putText(vis, text, (x0, ty), 0, 0.45, (0, 0, 0), 3)
            cv2.putText(vis, text, (x0, ty), 0, 0.45, c, 1)
        return vis

    def _draw_model(self, vis, r):
        """좌표 계산에 쓴 원기둥 모델(병·컵은 fit 의 r·r_top·h, 나머지는 DIM)을 축 위치에 세워 투영한 외곽선(노란 선)과 축(점선 대신 가는 선).
        외곽선이 실물 실루엣과 겹치면 축 위치가 맞는 것이다. ○(바닥 중심)는 원근 때문에 몸통 아래쪽에 가려진 자리에 찍히므로 그것으로 판단하지 않는다."""
        import cv2
        import numpy as np
        P = C.load_pick()
        spec = r["item"].get("spec") or {}
        X, Y = r["center"]
        try:
            if spec.get("ref") in ("lying", "box"):                          # 방향이 있는 모델: 맞춘 yaw 로 그린다 (박스별로 한 번만 계산)
                key = (r["cls"], tuple(r["box"]))
                if key not in self._pose_cache:
                    self._pose_cache[key] = P.object_pose(r["box"], spec)
                    if len(self._pose_cache) > 32:
                        self._pose_cache = {key: self._pose_cache[key]}
                yaw = self._pose_cache[key].get("yaw") or 0.0
                if spec["ref"] == "lying":
                    uv, inside = P._lying_pts(X, Y, yaw, float(spec["r"]), float(spec["len"]))
                    h = 2 * float(spec["r"])
                else:
                    h = float(self._pose_cache[key].get("h") or spec["h"])          # 맞춤이 고른 놓임새(어느 면이 바닥인지)
                    W = float(spec["W"]) if abs(h - float(spec["h"])) < 1e-6 else float(spec["h"])
                    uv, inside = P._box_pts(X, Y, yaw, float(spec["L"]), W, h)
            else:
                if "r" in spec:
                    r0, r1, h = float(spec["r"]), float(spec.get("r_top", spec["r"])), float(spec["h"])
                else:
                    r0, r1, h = C.DIM.get(r["base"], (15, 15, 20))
                uv, inside = P._cyl_pts(X, Y, r0, r1, h)
        except Exception:
            return
        if inside.sum() >= 3:
            hull = cv2.convexHull(uv[inside].astype(np.float32)).reshape(-1, 2).astype(int)
            cv2.polylines(vis, [hull], True, (0, 255, 255), 1)
        try:
            b, t = to_px(X, Y, 0.0), to_px(X, Y, h)
            cv2.line(vis, (int(b[0]), int(b[1])), (int(t[0]), int(t[1])), (0, 255, 255), 1)
        except Exception:
            pass

    def poll_camera(self):
        t0 = time.time()
        frame, count, status, fps = self.camera.latest()
        if frame is not None and count != self.cam_count:
            self.cam_count = count
            from camera_view import frame_to_photo
            self.photo = frame_to_photo(self.root, self.overlay(frame), 640, 480)
            self.cam_label.configure(image=self.photo, text="")
            self.cam_text.set("%s  %.1f fps  검출 %.0f ms" % (status, fps, self.vision.ms))
        elif frame is None:
            self.cam_text.set(status)
        spent = int((time.time() - t0) * 1000)
        self.root.after(max(15, int(1000 / self.args.view_fps) - spent), self.poll_camera)

    def refresh_table(self):
        if self.frozen is None and self.vision.live:
            try:
                rows = item_rows(list(self.vision.items))
            except Exception as e:
                rows = []
                self.log("표 갱신 오류: %s" % e)
            if [(r["cls"], r["box"]) for r in rows] != [(r["cls"], r["box"]) for r in self.rows] or \
                    [(r["grasp"], r["off"]) for r in rows] != [(r["grasp"], r["off"]) for r in self.rows]:
                self.rows = rows
                self._fill(rows)
        self.root.after(250, self.refresh_table)

    def _fill(self, rows):
        keep = self.sel
        self.tree.delete(*self.tree.get_children())
        for k, r in enumerate(rows):
            self.tree.insert("", "end", iid=str(k), values=(r["cls"], fmt_xy(r["center"]).strip(), fmt_xy(r["grasp"]).strip(), r["where"],
                                                           "(%g, %g)" % r["off"], r["z"] if r["z"] is not None else "-", r["note"]))
        if keep is not None and keep < len(rows):
            self.tree.selection_set(str(keep))
        else:
            self.sel = None
            self.sel_text.set("물체를 고르세요")

    def on_select(self, _e=None):
        s = self.tree.selection()
        self.sel = int(s[0]) if s else None
        r = self.current()
        if r is None:
            return
        self.sel_text.set("%s (%s): 중심 %s → 집는 점 %s %s, off (%g, %g), z %s" % (
            r["cls"], C.KO.get(r["cls"], r["cls"]), fmt_xy(r["center"]).strip(), fmt_xy(r["grasp"]).strip(), r["where"], r["off"][0], r["off"][1], r["z"]))

    def on_freeze(self):
        self.frozen = [dict(r) for r in self.rows] if self.var_freeze.get() else None
        self.log("표 고정" if self.frozen is not None else "표 고정 해제 (다시 실시간)")

    def current(self):
        rows = self.frozen if self.frozen is not None else self.rows
        if self.sel is None or self.sel >= len(rows):
            return None
        return rows[self.sel]

    def _meas(self):
        try:
            return float(self.var_dx.get() or 0), float(self.var_dy.get() or 0), float(self.var_dz.get() or 0)
        except ValueError:
            self.log("숫자를 입력하세요 (mm)")
            return None

    # ------------------------------------------------------------ 보정
    def apply_off(self):
        r = self.current()
        m = self._meas()
        if r is None or m is None:
            return self.log("물체를 먼저 고르세요") if r is None else None
        if abs(m[0]) > 60 or abs(m[1]) > 60:
            return self.log("한 번에 60 mm 넘게 보정하지 않습니다. 값을 확인하세요.")
        new = (r["off"][0] + m[0], r["off"][1] + m[1])
        key = set_off(self.cfg, r["cls"], r["base"], new)
        self.log("%s off: (%g, %g) -> (%g, %g)  [objects.%s, 아직 저장 안 됨]" % (r["cls"], r["off"][0], r["off"][1], new[0], new[1], key))
        self._after_off_change(r)

    def zero_off(self):
        r = self.current()
        if r is None:
            return self.log("물체를 먼저 고르세요")
        key = set_off(self.cfg, r["cls"], r["base"], (0, 0))
        self.log("%s off -> (0, 0)  [objects.%s, 아직 저장 안 됨]" % (r["cls"], key))
        self._after_off_change(r)

    def _after_off_change(self, r):
        if self.frozen is not None:
            # 고정된 표에도 새 off 로 집는 점을 다시 계산해 보여 준다
            P = C.load_pick()
            from calib_bridge import base_to_mat
            for row in self.frozen:
                it = row["item"]
                if it.get("spec") and it.get("xy") is not None and it["spec"].get("box"):
                    spec = dict(it["spec"], off=P.OBJ[it["cls"]].get("off", (0, 0)))
                    gp = P.grasp_point(it["xy"][0], it["xy"][1], spec)
                    row["off"] = tuple(spec["off"])
                    row["grasp"] = base_to_mat(gp[0], gp[1]) if gp else None
                    row["where"] = gp[2] if gp else ""
            self._fill(self.frozen)
        self.on_select()

    def record(self):
        r = self.current()
        m = self._meas()
        if r is None or m is None:
            return self.log("물체를 먼저 고르세요") if r is None else None
        new = not os.path.exists(self.csv_path)
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(CSV_COLS)
            c, g = r["center"] or (None, None), r["grasp"] or (None, None)
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), r["cls"], r["base"]] + list(r["box"]) +
                       [_r1(c[0]), _r1(c[1]), _r1(g[0]), _r1(g[1]), r["where"], r["off"][0], r["off"][1], r["z"], m[0], m[1], m[2],
                        ("팔 끝 %.0f mm" % self.arm.hover[5]) if self.arm.hover else r["note"]])
        self.log("기록: %s 중심 %s 집는 점 %s 차이 (%g, %g, %g) -> %s" % (r["cls"], fmt_xy(r["center"]).strip(), fmt_xy(r["grasp"]).strip(), m[0], m[1], m[2],
                                                                   os.path.relpath(self.csv_path, HERE)))
        self.save_frame(r["cls"])

    def save_frame(self, tag=""):
        """지금 카메라 프레임(원본)과 외곽선을 그린 영상, 검출 표를 runs/grasp_tune_frames/ 에 저장한다 (나중에 분석용)."""
        import cv2
        import json
        frame, _, _, _ = self.camera.latest()
        if frame is None:
            return self.log("프레임 없음")
        d = os.path.join(HERE, "runs", "grasp_tune_frames")
        os.makedirs(d, exist_ok=True)
        stem = time.strftime("%Y%m%d_%H%M%S") + (("_" + tag) if tag else "")
        cv2.imwrite(os.path.join(d, stem + ".jpg"), frame)
        cv2.imwrite(os.path.join(d, stem + "_overlay.jpg"), self.overlay(frame))
        rows = self.frozen if self.frozen is not None else self.rows
        with open(os.path.join(d, stem + ".json"), "w", encoding="utf-8") as fp:
            json.dump([dict(cls=r["cls"], box=r["box"], center=r["center"], grasp=r["grasp"], where=r["where"], off=list(r["off"]), z=r["z"], note=r["note"])
                       for r in rows], fp, ensure_ascii=False, indent=1)
        self.log("화면 저장: runs/grasp_tune_frames/%s.jpg (+_overlay.jpg, .json)" % stem)
        return stem

    def save(self):
        try:
            save_config(self.cfg, self.args.config)
        except Exception as e:
            return self.log("저장 실패: %s" % e)
        offs = ", ".join("%s=%s" % (k, v["off"]) for k, v in sorted((self.cfg.get("objects") or {}).items()) if not k.startswith("_") and "off" in v)
        self.log("저장: %s  (%s). sort_ui·agent_ui 는 다시 시작해야 반영됩니다." % (self.args.config, offs))

    # ------------------------------------------------------------ 팔
    def hover(self):
        r = self.current()
        if r is None:
            return self.log("물체를 먼저 고르세요")
        if r["grasp"] is None:
            return self.log("%s: 집는 점이 없습니다 (%s)" % (r["cls"], r["note"]))
        it = r["item"]
        if not self.var_freeze.get():
            self.var_freeze.set(True)
            self.on_freeze()
            self.auto_froze, self.saw_hover = True, False       # 팔이 집는 점을 떠나 관측 자세로 돌아오면 자동으로 푼다 (2026-12-07: 표가 갱신되지 않던 문제)
        self.arm.request("hover", it["gp"][0], it["gp"][1], dict(it["spec"]), r["cls"])

    def down(self):
        r = self.current()
        if r is None or r["z"] is None:
            return self.log("물체를 먼저 고르세요")
        try:
            extra = float(self.var_hover.get() or 0)
        except ValueError:
            return self.log("내려가기 여유를 숫자로 입력하세요")
        if extra < 0:
            return self.log("여유는 0 이상이어야 합니다 (집는 높이 아래로는 내려가지 않음)")
        self.arm.request("down", float(r["z"]) + extra)

    def grip(self):
        r = self.current()
        if r is None or r["item"] is None:
            return self.log("물체를 먼저 고르세요")
        self.arm.request("grip", dict(r["item"]["spec"]), self.cfg.get("grip_feel"))

    def stop(self):
        self.arm.stop.set()
        self.log("정지 요청")
        self.root.after(1500, self.arm.stop.clear)

    def close(self):
        self.arm.request("quit")
        self.vision.shutdown()
        self.camera.shutdown()
        if hasattr(self.camera, "join") and getattr(self.camera, "is_alive", lambda: False)():
            self.camera.join(3)
        self.arm.disconnect()
        self.root.destroy()


def _r1(v):
    return None if v is None else round(v, 1)


# ------------------------------------------------------------------ main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--execute", action="store_true", help="실제 팔을 움직인다 (없으면 가짜 팔)")
    p.add_argument("--yes", action="store_true", help="--execute 의 시작 확인 질문을 건너뛴다 (팔 주변을 비운 것을 확인했을 때만)")
    p.add_argument("--sim", action="store_true", help="가상 장면 + 가짜 팔 (카메라·모델 없이)")
    p.add_argument("--once", action="store_true", help="화면 없이 한 번 검출해 표로 출력하고 끝낸다")
    p.add_argument("--speed", type=float, default=20.0)
    p.add_argument("--hover-mm", type=float, default=20.0, help="내려가기 높이 = 집는 높이 z + 이 값 (기본 20)")
    p.add_argument("--model", default=None)
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--config", default=C.CONFIG_PATH)
    p.add_argument("--scene", default=None, help="--sim 장면: 이름 또는 이름:X:Y 를 쉼표로")
    p.add_argument("--view-fps", type=float, default=12.0)
    a = p.parse_args(argv)

    cfg = C.load_config(a.config)
    mode = "execute" if a.execute else ("sim" if a.sim else "dry")
    C.load_pick(real_arm=a.execute)
    changed = C.apply_config(cfg)
    if changed:
        print("sort_config.json 으로 바꾼 값: " + ", ".join(changed))
    if a.sim:
        import sim_world
        if a.scene:
            sc = []
            for tok in a.scene.split(","):
                f = tok.split(":")
                sc.append([f[0], float(f[1]), float(f[2])] if len(f) >= 3 else f[0])
            cfg = dict(cfg, sim=dict(cfg["sim"], scene=sc))
        world = sim_world.SimWorld(cfg)
        camera, make_detector = world, (lambda: sim_world.SimDetector(world))
    else:
        from camera_view import Camera
        camera = Camera(a.camera)
        model = a.model or C.default_model()
        make_detector = lambda: C.YoloDetector(model)
        print("모델: %s" % model)
    rules = C.Rules(cfg["rule_text"])
    events = queue.Queue()
    vision = C.VisionThread(camera, make_detector, lambda: rules, cfg, events)

    if a.once:
        camera.start()
        vision.start()
        try:
            if not vision.ready.wait(300) or vision.error:
                sys.exit("검출 모델: %s" % (vision.error or "준비 시간 초과"))
            time.sleep(1.0)
            items, _ = vision.snapshot(3)
            print_rows(item_rows(items))
        finally:
            vision.shutdown()
            camera.shutdown()
        return 0

    if a.execute and not a.yes:
        ans = input("팔 아래와 매트 위를 비우고 떨어져 있습니까? '집는 점 위로'·'내려가기'를 누르면 실제로 움직입니다. (y/N) ")
        ok = "".join(ch for ch in ans if ch.isprintable()).strip().lower()
        if ok not in ("y", "yes", "ㅛ", "예", "네"):          # ㅛ: 한글 입력기 상태에서 y 키
            print("취소 (받은 입력 %r). 확인했으면 y 를 입력하거나 --yes 로 실행하세요." % ans)
            return 1
    prepare_display()
    import tkinter as tk
    root = tk.Tk()
    stop = threading.Event()
    arm = ArmWorker(mode, a.speed, lambda t: events.put(("log", t)), vision, stop, cfg.get("motion"))
    ui = TuneUI(root, a, cfg, camera, vision, arm, events, mode)
    arm.start()
    vision.start()
    camera.start()
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
