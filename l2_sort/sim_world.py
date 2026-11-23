# -*- coding: utf-8 -*-
"""가상 장면: 팔·카메라 없이 분류 흐름을 돌려 보는 용도. Python 3.6 호환.

매트 위에 물체를 두고, 실제 보정값(calib/extrinsics.yaml)으로 관측 자세 카메라 영상에 투영해 그린다.
검출은 YOLO 대신 투영한 박스를 그대로 준다 (픽셀 흔들림 추가). 그래서 이 가상 장면으로 확인할 수 있는 것은
  규칙 해석 → 좌표 변환(원기둥 맞춤 포함) → 순서 결정 → 닿는지·경로 검사 → 가짜 팔 구동 → 결과 표
까지다. 집게와 물체 사이의 힘(미끄러짐, 닫힘 각도가 맞는지)은 다루지 않는다 - 그건 MuJoCo(PC) 나 실물로 확인한다.

파지 판정은 기하만 본다: 추정한 물체 중심이 실제 중심에서 tol_mm 안이고, 집는 높이가 물체 높이 안이면 잡은 것으로 한다.
작업대에는 한 번에 on_table 개만 올리고, 하나가 치워지면 대기 중인 다음 물체를 빈 자리에 올린다 (사람이 올려 주는 상황).
"""
from __future__ import print_function
import math
import random
import threading
import time

import cv2
import numpy as np

import sort_core as C

COLOR = {"battery": (0, 200, 255), "wood_cube": (70, 150, 200), "eraser": (255, 140, 60), "vita500": (0, 140, 255),
         "pingpong_ball": (235, 235, 235), "paper_cup": (210, 120, 210)}
SHORT = {"battery": "bat", "wood_cube": "cube", "eraser": "eras", "vita500": "vita", "pingpong_ball": "ball",
         "paper_cup": "cup"}
# 작업대 자리 (매트 X 오른쪽, Y 정면 mm): 관측 자세 화면에 들어오고 팔이 닿는 곳
SLOTS = [(-55, 215), (5, 210), (-60, 275), (0, 270), (40, 282), (50, 225)]
DEFAULT_SCENE = ["wood_cube", "defect_dent", "vita500", "eraser", "defect_crush", "battery", "defect_stain",
                 "paper_cup", "defect_cap", "pingpong_ball", "defect_label", "wood_cube"]


class SimWorld(object):
    def __init__(self, cfg, seed=1):
        self.P = C.load_pick()
        sim = cfg["sim"]
        self.tol, self.jitter, self.on_table = float(sim["tol_mm"]), float(sim["jitter_px"]), int(sim["on_table"])
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.objs = []
        for n, e in enumerate(sim.get("scene") or DEFAULT_SCENE):
            if isinstance(e, (list, tuple)):                     # ["vita500", X, Y] 처럼 자리를 직접 준 물체
                self.objs.append(dict(id=n, cls=e[0], X=float(e[1]), Y=float(e[2]), state="table", slot=None))
            else:
                self.objs.append(dict(id=n, cls=e, X=None, Y=None, state="queue", slot=None))
        self.version = 0
        self._frame, self._frame_v = None, -1
        self.count0 = time.time()
        self.status, self.fps = "가상 장면", 10.0
        self.moving = False
        self._feed()

    # ---- 장면 ----
    def _dims(self, cls):
        base = C.DEFECT_BASE.get(cls, cls)
        spec = self.P.OBJ[base]
        if spec.get("ref") == "fit":
            return spec["r"], spec.get("r_top", spec["r"]), spec["h"]
        return C.DIM[base]

    def _feed(self):
        used = set(o["slot"] for o in self.objs if o["state"] == "table")
        free = [k for k in range(len(SLOTS)) if k not in used]
        n = sum(1 for o in self.objs if o["state"] == "table")
        for o in self.objs:
            if n >= self.on_table or not free:
                break
            if o["state"] == "queue":
                k = free.pop(0)
                o.update(state="table", slot=k, X=SLOTS[k][0] + self.rng.uniform(-6, 6), Y=SLOTS[k][1] + self.rng.uniform(-6, 6))
                n += 1
        self.version += 1

    def table(self):
        return [o for o in self.objs if o["state"] == "table"]

    def box_of(self, o):
        r0, r1, h = self._dims(o["cls"])
        return self.P._cyl_box(o["X"], o["Y"], r0, r1, h)

    def detect(self):
        """YOLO 출력과 같은 모양: [{"class", "score", "box"}]"""
        out = []
        with self.lock:
            for o in self.table():
                b = [float(v) + self.rng.gauss(0, self.jitter) for v in self.box_of(o)]
                b = [min(639.0, max(0.0, b[0])), min(479.0, max(0.0, b[1])), min(639.0, max(0.0, b[2])), min(479.0, max(0.0, b[3]))]
                if b[2] - b[0] < 6 or b[3] - b[1] < 6:
                    continue
                out.append({"class": o["cls"], "score": round(self.rng.uniform(0.80, 0.97), 2), "box": b})
        return out

    def grasp(self, item):
        """작업 스레드가 집게를 닫았을 때 부른다. 반환: (잡은 물체 id 또는 None, 실패 이유)"""
        from calib_bridge import mat_to_base
        with self.lock:
            best, dist = None, 1e9
            for o in self.table():
                x, y = mat_to_base(o["X"], o["Y"])
                d = math.hypot(x - item["xy"][0], y - item["xy"][1])
                if d < dist:
                    best, dist = o, d
            if best is None:
                return None, "물체 없음"
            h = self._dims(best["cls"])[2]
            if dist > self.tol:
                return None, "중심 오차 %.0f mm (허용 %.0f)" % (dist, self.tol)
            if item["spec"]["z"] > h:
                return None, "집는 높이 %.0f 가 물체 높이 %.0f 보다 높음" % (item["spec"]["z"], h)
            best["state"] = "held"
            self.version += 1
            return best["id"], "중심 오차 %.0f mm" % dist

    def release(self, oid, dest):
        with self.lock:
            o = self.objs[oid]
            o.update(state="box:" + dest, slot=None)
            self._feed()

    def in_box(self, oid, dest):
        return self.objs[oid]["state"] == "box:" + dest

    def truth_ok(self, oid, rules):
        """규칙대로 들어갔는지 (시험용)"""
        o = self.objs[oid]
        st = "normal" if o["cls"] in C.NORMAL else "defect"
        return o["state"] == "box:%s" % rules.resolve(st, C.DEFECT_BASE.get(o["cls"], o["cls"]), o["cls"])

    # ---- 영상 ----
    def _project(self, pts):
        m = self.P._mapper()
        uv, _ = cv2.projectPoints(np.array(pts, float).reshape(-1, 1, 3), m.rvec, m.tvec, m.K, m.dist)
        return uv.reshape(-1, 2)

    def render(self):
        with self.lock:
            if self._frame_v == self.version:
                return self._frame
            f = np.full((480, 640, 3), (58, 66, 60), np.uint8)
            for X in range(-200, 201, 50):                                      # 매트 눈금 (50 mm)
                p = self._project([[X, Y, 0] for Y in range(100, 401, 20)]).astype(np.int32)
                cv2.polylines(f, [p.reshape(-1, 1, 2)], False, (84, 94, 88), 1)
            for Y in range(100, 401, 50):
                p = self._project([[X, Y, 0] for X in range(-200, 201, 20)]).astype(np.int32)
                cv2.polylines(f, [p.reshape(-1, 1, 2)], False, (84, 94, 88), 1)
            th = [k * 2 * math.pi / 24 for k in range(24)]
            for o in sorted(self.table(), key=lambda o: -o["Y"]):               # 먼 것부터 그려 가까운 것이 위에
                r0, r1, h = self._dims(o["cls"])
                pts = [[o["X"] + r0 * math.cos(t), o["Y"] + r0 * math.sin(t), 0] for t in th] + \
                      [[o["X"] + r1 * math.cos(t), o["Y"] + r1 * math.sin(t), h] for t in th]
                hull = cv2.convexHull(self._project(pts).astype(np.int32))
                base = C.DEFECT_BASE.get(o["cls"], o["cls"])
                cv2.fillConvexPoly(f, hull, COLOR[base])
                cv2.polylines(f, [hull], True, (30, 30, 30), 1)
                top = self._project([[o["X"], o["Y"], h]])[0]
                u, v = int(min(620, max(4, top[0] - 14))), int(min(470, max(12, top[1])))
                if o["cls"] != base:                                             # 불량 표시: 빨간 X
                    cv2.line(f, (u + 4, v - 8), (u + 22, v + 8), (0, 0, 230), 3)
                    cv2.line(f, (u + 22, v - 8), (u + 4, v + 8), (0, 0, 230), 3)
                cv2.putText(f, SHORT[base], (u, v + 22), 0, 0.42, (20, 20, 20), 1)
            waiting = sum(1 for o in self.objs if o["state"] == "queue")
            boxes = {d: sum(1 for o in self.objs if o["state"] == "box:" + d) for d in ("left", "right", "center")}
            cv2.putText(f, "SIM  queue %d  box L %d / R %d / C %d" % (waiting, boxes["left"], boxes["right"], boxes["center"]),
                        (8, 18), 0, 0.5, (200, 230, 200), 1)
            self._frame, self._frame_v = f, self.version
            return f

    # servo_ui/camera_view.Camera 와 같은 사용법
    def latest(self):
        return self.render(), int((time.time() - self.count0) * 10), self.status, self.fps

    def start(self):
        pass

    def shutdown(self):
        pass

    def is_alive(self):
        return False


class SimDetector(object):
    def __init__(self, world):
        self.world = world
        self.label = "가상 장면 검출 (YOLO 아님)"

    def infer(self, frame):
        return self.world.detect()
