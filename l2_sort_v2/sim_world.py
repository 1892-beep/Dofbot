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
LIE_LEN, LIE_BODY, LIE_R = 140.0, 78.0, 21.5       # 누운 병: 전체 길이, 몸통 길이, 몸통 반지름 (mm, 실측 2026-12-04)
DEFAULT_SCENE = ["wood_cube", "defect_dent", "vita500", "eraser", "defect_crush", "battery", "defect_stain",
                 "paper_cup", "defect_cap", "pingpong_ball", "defect_label", "wood_cube"]


class SimWorld(object):
    def __init__(self, cfg, seed=1):
        self.P = C.load_pick()
        sim = cfg["sim"]
        self.tol, self.jitter, self.on_table = float(sim["tol_mm"]), float(sim["jitter_px"]), int(sim["on_table"])
        self.rng = random.Random(seed)
        self.rng_yaw = random.Random(seed + 1000)
        self.lock = threading.Lock()
        self.objs = []
        for n, e in enumerate(sim.get("scene") or DEFAULT_SCENE):
            if isinstance(e, (list, tuple)):                     # ["vita500", X, Y] 처럼 자리를 직접 준 물체
                # 네 번째 값이 있으면 누운 병: (X, Y) 는 병 길이의 가운데, 값은 병목이 향하는 방향(매트 X 축 기준 deg)
                self.objs.append(dict(id=n, cls=e[0], X=float(e[1]), Y=float(e[2]), state="table", slot=None,
                                      lie=float(e[3]) if len(e) > 3 else None))
            else:
                self.objs.append(dict(id=n, cls=e, X=None, Y=None, state="queue", slot=None, lie=None))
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
        if spec.get("ref") == "lying":                       # 누운 원기둥(건전지): 높이 = 지름
            return spec["r"], spec["r"], 2 * spec["r"]
        if spec.get("ref") == "box":                         # 상자(큐브·지우개): 짧은 변의 반
            return spec["W"] / 2.0, spec["W"] / 2.0, spec["h"]
        return C.DIM[base]

    def _lying_spec(self, cls):
        """방향(yaw)이 있는 모델 품목이면 ("lying", r, 길이) 또는 ("box", L, W, h), 아니면 None"""
        spec = self.P.OBJ[C.DEFECT_BASE.get(cls, cls)]
        if spec.get("ref") == "lying":
            return ("lying", spec["r"], spec["len"])
        if spec.get("ref") == "box":
            return ("box", spec["L"], spec["W"], spec["h"])
        return None

    def _yaw_pts(self, o):
        """방향이 있는 모델의 투영 점 (uv, 화면 안 마스크)"""
        ls = self._lying_spec(o["cls"])
        yaw = o["lie"] if o["lie"] is not None else 0.0
        if ls[0] == "lying":
            return self.P._lying_pts(o["X"], o["Y"], yaw, ls[1], ls[2])
        return self.P._box_pts(o["X"], o["Y"], yaw, ls[1], ls[2], ls[3])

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
                if self._lying_spec(o["cls"]) and o["lie"] is None:          # 누운 건전지: 놓인 방향 무작위 (자리 난수열은 건드리지 않게 따로)
                    o["lie"] = self.rng_yaw.uniform(0, 180)
                n += 1
        self.version += 1

    def table(self):
        return [o for o in self.objs if o["state"] == "table"]

    def _lying_pts(self, o):
        """누운 병의 겉면 점 (몸통 Ø45 x 95 mm + 병목 Ø28 x 46 mm). 반환: (몸통 점, 병목 점)"""
        a = math.radians(o["lie"])
        ux, uy = math.cos(a), math.sin(a)
        bx, by = o["X"] - ux * LIE_LEN / 2.0, o["Y"] - uy * LIE_LEN / 2.0          # 바닥 끝
        out = []
        for t0, t1, r in ((0.0, LIE_BODY, LIE_R), (LIE_BODY, LIE_LEN, 12.75)):
            pts = []
            for t in (t0, t1):
                for k in range(16):
                    f = k * 2 * math.pi / 16
                    pts.append([bx + ux * t - uy * r * math.cos(f), by + uy * t + ux * r * math.cos(f), LIE_R + r * math.sin(f)])
            out.append(pts)
        return out

    def lying_target(self, o):
        """누운 병의 바닥 끝과 축 방향 (매트 좌표)"""
        a = math.radians(o["lie"])
        return (o["X"] - math.cos(a) * LIE_LEN / 2.0, o["Y"] - math.sin(a) * LIE_LEN / 2.0), (math.cos(a), math.sin(a))

    def box_of(self, o):
        if self._lying_spec(o["cls"]):
            return self.P._pts_box(*self._yaw_pts(o))
        if o.get("lie") is not None:
            body, neck = self._lying_pts(o)
            uv = self._project(body + neck)
            uv[:, 0] = uv[:, 0].clip(0, 639)
            uv[:, 1] = uv[:, 1].clip(0, 479)
            return [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]
        r0, r1, h = self._dims(o["cls"])
        return self.P._cyl_box(o["X"], o["Y"], r0, r1, h, self._profile(o["cls"]))

    def _profile(self, cls):
        return self.P.OBJ[C.DEFECT_BASE.get(cls, cls)].get("profile")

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
        from calib_bridge import mat_to_base, base_to_mat
        import lying
        with self.lock:
            best, dist = None, 1e9
            for o in self.table():
                X, Y = o["X"], o["Y"]
                if o.get("lie") is not None and not self._lying_spec(o["cls"]):   # 누운 병은 몸통 가운데가 기준
                    (bx, by), (ux, uy) = self.lying_target(o)
                    X, Y = bx + ux * LIE_BODY / 2.0, by + uy * LIE_BODY / 2.0
                x, y = mat_to_base(X, Y)
                d = math.hypot(x - item["xy"][0], y - item["xy"][1])
                if d < dist:
                    best, dist = o, d
            if best is None:
                return None, "물체 없음"
            h = self._dims(best["cls"])[2]
            if best.get("lie") is not None and not self._lying_spec(best["cls"]):
                # 누운 병: 집는 점이 몸통 위(바닥 끝에서 15~90 mm, 축에서 tol 안)이고 손가락이 축에 수직(±20도)으로 닫혀야 한다
                (bx, by), (ux, uy) = self.lying_target(best)
                gX, gY = base_to_mat(*item["xy"])
                t = (gX - bx) * ux + (gY - by) * uy
                side = abs(-(gX - bx) * uy + (gY - by) * ux)
                if item["spec"]["z"] - self.P.GRASP_BACK > 2 * LIE_R:
                    return None, "누운 병인데 선 병으로 잡으려 함 (집는 높이 %.0f)" % item["spec"]["z"]
                if not 15 <= t <= 90 or side > self.tol:
                    return None, "몸통을 벗어남 (바닥 끝에서 %.0f mm, 축에서 %.0f mm)" % (t, side)
                want = lying.wrist_roll(item["xy"], best["lie"])
                err = abs((item["spec"]["roll"] - want + 90.0) % 180.0 - 90.0)
                if err > 20:
                    return None, "손목 방향 오차 %.0f도" % err
                best["state"] = "held"
                self.version += 1
                return best["id"], "누운 병 몸통 (바닥 끝에서 %.0f mm, 축에서 %.0f mm, 손목 오차 %.0f도)" % (t, side, err)
            if dist > self.tol:
                return None, "중심 오차 %.0f mm (허용 %.0f)" % (dist, self.tol)
            if item["spec"]["z"] - self.P.GRASP_BACK > h:                # 그리퍼 끝(쥐는 면 가운데에서 GRASP_BACK 아래)이 물체 위를 지나면 못 잡음
                return None, "집는 높이 %.0f(끝단 %.0f)가 물체 높이 %.0f 보다 높음" % (item["spec"]["z"], item["spec"]["z"] - self.P.GRASP_BACK, h)
            best["state"] = "held"
            self.version += 1
            return best["id"], "중심 오차 %.0f mm" % dist

    def release(self, oid, dest, mat=None):
        """놓기. mat=(X, Y) 를 주면 상자가 아니라 작업대의 그 자리에 다시 놓는다 (칸으로 옮기기)."""
        with self.lock:
            o = self.objs[oid]
            if mat is not None:
                o.update(state="table", slot=None, X=float(mat[0]), Y=float(mat[1]), lie=None)
                self.version += 1
            else:
                o.update(state="box:" + dest, slot=None)
            self._feed()

    def placed_at(self, oid):
        """작업대에 있으면 (X, Y), 아니면 None"""
        o = self.objs[oid]
        return (o["X"], o["Y"]) if o["state"] == "table" else None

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
                base = C.DEFECT_BASE.get(o["cls"], o["cls"])
                ls = self._lying_spec(o["cls"])
                if ls:                                                           # 누운 건전지·큐브·지우개: 방향이 있는 모델
                    uv, inside = self._yaw_pts(o)
                    uv = uv.copy()
                    uv[:, 0] = uv[:, 0].clip(0, 639)
                    uv[:, 1] = uv[:, 1].clip(0, 479)
                    hull = cv2.convexHull(uv.astype(np.int32))
                    cv2.fillConvexPoly(f, hull, COLOR[base])
                    cv2.polylines(f, [hull], True, (30, 30, 30), 1)
                elif o.get("lie") is not None:                                   # 누운 병: 몸통과 병목을 따로 그린다
                    for part in self._lying_pts(o):
                        hull = cv2.convexHull(self._project(part).astype(np.int32))
                        cv2.fillConvexPoly(f, hull, COLOR[base])
                    h = 2 * LIE_R
                elif self._profile(o["cls"]):                                    # 실측 단면이 있는 병: 단면대로 그린다
                    uv, inside = self.P._cyl_pts(o["X"], o["Y"], r0, r1, h, self._profile(o["cls"]))
                    uv = uv.copy()
                    uv[:, 0] = uv[:, 0].clip(-50, 689)
                    uv[:, 1] = uv[:, 1].clip(-50, 529)
                    prof = self._profile(o["cls"])
                    zs = sorted(set([0.0] + [float(z) for z, _ in prof]))
                    for z0, z1 in zip(zs, zs[1:]):                               # 구간별 볼록 껍질 (전체 껍질은 병목의 잘록함을 메운다)
                        sel = [[o["X"] + self.P._profile_r(prof, z) * math.cos(t), o["Y"] + self.P._profile_r(prof, z) * math.sin(t), z]
                               for z in (z0, (z0 + z1) / 2.0, z1) for t in th]
                        hull = cv2.convexHull(self._project(sel).astype(np.int32))
                        cv2.fillConvexPoly(f, hull, COLOR[base])
                    cv2.polylines(f, [cv2.convexHull(self._project([[o["X"] + r0 * math.cos(t), o["Y"] + r0 * math.sin(t), 0] for t in th] +
                                                                   [[o["X"] + r0 * math.cos(t), o["Y"] + r0 * math.sin(t), zs[1]] for t in th]).astype(np.int32))],
                                  True, (30, 30, 30), 1)
                else:
                    pts = [[o["X"] + r0 * math.cos(t), o["Y"] + r0 * math.sin(t), 0] for t in th] + \
                          [[o["X"] + r1 * math.cos(t), o["Y"] + r1 * math.sin(t), h] for t in th]
                    hull = cv2.convexHull(self._project(pts).astype(np.int32))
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
        self.cap_check = False        # 가상 병은 색이 실제와 달라 뚜껑 색 판정(cap_check)을 쓰지 않는다

    def infer(self, frame):
        return self.world.detect()
