# -*- coding: utf-8 -*-
"""DOFBOT VLA 대회 실행기 (VLA_pipeline_v2.md 의 6단계): OBSERVE → PLAN → VALIDATE → EXECUTE → CHECK → REPORT.

- 구동 라이브러리는 ~/src/l2_sort_v2/sort_core.py 를 수정 없이 import 한다 (2026-12-04 결정). SortWorker.do_sort 의 루프(규칙 글 → 비용순)는 쓰지
  않고, 그 안의 호출(VisionThread.snapshot → analyse, clearance, plan_path → with_orders → check_traj, run_plan(TrajRunner, feel_for), look_plan,
  same_object 로 자리 확인)을 LLM 계획의 step 순서대로 부른다. plan_next 는 쓰지 않는다.
- 높이 덮어쓰기·자리 비었나·상자 벽은 여기(stereo_bridge)에서 처리한다. stereo.enabled 가 false 면 높이는 sort_core.DIM 상수이고 동작은 sort_ui 와 같다.
- 팔은 --execute 가 있어야 움직인다. --sim 은 가상 장면 + 가짜 팔, 둘 다 없으면 실제 카메라 + 가짜 팔(dry).

사용:
  python3 agent.py --sim --command "건전지 2개를 왼쪽에 넣어"       # 가상 장면으로 전체 흐름
  python3 agent.py --execute                                          # 실제 팔. 대화형: 메시지를 입력하면 이해한 내용·계획을 말하고 움직이거나 되묻는다
  python3 agent.py --execute --stereo                                 # 명령 앞에 스테레오 스캔(높이 맵)도 한다
환경 변수 DOFBOT_LLM_URL / DOFBOT_LLM_MODEL / DOFBOT_LLM_KEY 가 없으면 규칙 파서만 쓴다.
Python 3.6.
"""
from __future__ import print_function
import argparse
import json
import math
import os
import signal
import sys
import threading
import time

try:
    import queue
except ImportError:                                  # pragma: no cover
    import Queue as queue

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
for _p in (os.path.join(SRC, "l2_sort_v2"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sort_core as C          # noqa: E402  ~/src/l2_sort_v2 (구동 라이브러리, 수정하지 않음)
import stereo_bridge as SB     # noqa: E402
import grip_plan as GP         # noqa: E402
import planner as PL           # noqa: E402
import validator as VL         # noqa: E402

CONFIG_PATH = os.path.join(HERE, "agent_config.json")
RUNS = os.path.join(HERE, "runs")
TIME_BUDGET_S = 180.0          # 명령당 3분 (화면의 경과 시간 표시 기준. ENFORCE_BUDGET 가 False 면 넘겨도 계속한다)
PICK_ESTIMATE_S = 30.0         # 물체 하나 옮기는 데 잡는 시간 (ENFORCE_BUDGET 일 때 남은 시간이 이보다 적으면 시작하지 않는다)
ENFORCE_BUDGET = False         # 2026-12-08: 시간은 밖에서 재므로 명령받은 작업은 모두 수행한다 (True 면 예전처럼 남은 시간 부족 시 건너뜀)
MAX_RETRIES = 2
ALL_RULE = "모든 제품은 우측"   # analyse 가 모든 물체에 집는 점을 계산하게 하는 규칙 글 (상자는 LLM 계획이 정한다)


def load_config(path=None):
    """l2_sort_v2/sort_config.json 위에 agent_config.json(stereo, box_geom, llm, cells …)을 덮어쓴다."""
    cfg = C.load_config()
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
    cfg.setdefault("stereo", {})
    cfg.setdefault("box_geom", {})
    cfg.setdefault("llm", {})
    return cfg


class Regrasp(Exception):
    """집은 폭이 기대와 달라(낮게 잡음) 열고 올려 다시 잡아야 함. args[0] = 읽은 서보6 각도"""


class SafeTrajRunner(C.TrajRunner):
    """TrajRunner + 물체별 놓침 판정 하한(drop_min): 비타500 처럼 쥔 자리에서 더 얇은 쪽으로 미끄러져도 뚜껑 턱에 걸리는 물체는
    읽은 각도가 drop_min 보다 작으면(아직 목보다 두꺼운 폭) '더 닫힘' 을 놓침으로 보지 않는다 (2026-12-07). sort_core 는 바꾸지 않는다."""
    drop_min = None

    def _dropped(self, g, cmd6):
        if self.drop_min is not None and g is not None and float(g) < float(self.drop_min):
            return False
        return C.TrajRunner._dropped(self, g, cmd6)


class Agent(object):
    """mode: "execute" 실제 팔 / "dry" 실제 카메라 + 가짜 팔 / "sim" 가상 장면 + 가짜 팔"""

    def __init__(self, cfg, mode, camera, make_detector, log=None, speed=30.0, tscale=1.0, world=None, start_pose=None):
        self.cfg, self.mode, self.camera, self.world = cfg, mode, camera, world
        self.log = log or (lambda t: print(time.strftime("%H:%M:%S  ") + t, flush=True))
        self.speed, self.tscale = min(C.SPEED_MAX, float(speed)), (tscale if mode == "sim" else 1.0)
        self.start_pose = start_pose
        self.stop = threading.Event()
        self.events = queue.Queue()
        self.rules = C.Rules(ALL_RULE)
        self.vision = C.VisionThread(camera, make_detector, lambda: self.rules, cfg, self.events)
        self.run = None
        self.hm = None
        self.items, self.scene_items = [], []
        self.scene = None
        self.slot_uses = {"left": [0] * len(C.load_pick().BOX_SLOTS), "right": [0] * len(C.load_pick().BOX_SLOTS)}
        self.slot_heights = {"left": [0.0] * len(C.load_pick().BOX_SLOTS), "right": [0.0] * len(C.load_pick().BOX_SLOTS)}   # 자리마다 쌓인 높이 (놓기 높이용)
        self.moved = {}                                      # 임시로 치운 물체 id → 둔 자리 (매트 mm). 되돌리면 지운다
        self.counts = {"left": 0, "right": 0}
        self.records = []
        self._lines = []
        self.emit = lambda kind, data: None                 # 화면용 알림 (agent_ui.py 가 바꿔 끼움): plan / row / stage / scene / done
        self.busy = None

    # ------------------------------------------------------------ 준비
    def start(self, warm=True):
        self.vision.start()
        if not self.vision.ready.wait(300):                 # TensorRT 엔진은 여는 데 1분 넘게 걸릴 수 있다
            raise RuntimeError("검출 모델 준비 시간 초과")
        self._pump()
        if self.vision.error:
            raise RuntimeError("검출 모델: %s" % self.vision.error)
        self.connect()
        if warm:
            self.warmup()

    def connect(self):
        P = C.load_pick(real_arm=self.mode == "execute")
        self.disconnect()
        factory = None
        if self.mode != "execute":
            factory = C.fake_arm_factory(self.start_pose or (list(P.arm.LOOK) + [P.GRIP_OPEN]))
        self.run = SafeTrajRunner(self.speed, self.log, self.stop, factory, self.tscale, self.cfg.get("motion"))
        ang = self.run.angles()
        self.log("팔 연결됨 (%s, 단계마다 이어서 traj). 1~6번 각도 %s. 이동 명령은 보내지 않았습니다." % ("실제 팔" if self.mode == "execute" else "가짜 팔", ang))
        if not self.run.usable():
            self.log("위치를 모르는 관절이 있습니다. 움직이지 않습니다.")
        elif not C.at_look(ang):
            self.log("관측 자세가 아닙니다. 첫 명령 때 관측 자세로 먼저 갑니다 (팔 주변을 비우세요).")

    def disconnect(self):
        if self.run is not None:
            try:
                self.run.close()
            except Exception:
                pass
            self.run = None

    def close(self):
        self.disconnect()
        self.vision.shutdown()
        self.vision.join(5)

    def warmup(self, llm=True):
        """명령 공개 전 예열: LLM 한 번(llm=True), 기구학 계획 한 번 (모델은 VisionThread 가 이미 열었다)."""
        t0 = time.time()
        if llm:
            PL.warmup(self.cfg, self.log)
        P = C.load_pick()
        try:
            spec = dict(P.OBJ["wood_cube"], box="left")
            x, y = 220.0, 0.0
            plan = P.with_orders(P.plan_path(x, y, spec, 0), list(P.arm.LOOK) + [P.GRIP_OPEN])
            C.check_traj(plan, list(P.arm.LOOK) + [P.GRIP_OPEN])
        except Exception as e:
            self.log("기구학 예열 중 오류(무시): %s" % e)
        self.log("예열 끝 %.1f초" % (time.time() - t0))

    def _pump(self):
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                return
            if ev[0] == "log":
                self.log(ev[1])

    def _need_run(self):
        if self.run is None:
            raise C.Stopped("팔이 연결되지 않았습니다")
        return self.run

    # ------------------------------------------------------------ ① OBSERVE
    def go_look(self):
        run = self._need_run()
        self.vision.live = False
        self.vision.cap_override = []                   # 관측 자세로 다시 갈 때는 물체가 바뀌었을 수 있어 확인 자세 판정을 비운다
        start, plan = C.look_plan(run, C.check_traj)
        if plan is None:
            return
        self.log("현재 %s -> 관측 자세 (경유점 %d개)" % (start, sum(len(r) for _, r in plan)))
        run.set_speed(self.speed)
        C.run_plan(plan, start, run)
        time.sleep(0.5 / self.tscale)
        run.drain()
        if not C.at_look(run.angles()):
            raise RuntimeError("관측 자세에 도착하지 못함: %s" % run.angles())
        self.log("관측 자세 도착: %s" % run.angles())

    def detect(self):
        P = C.load_pick()
        self.vision.live = False
        time.sleep(P.SETTLE_S / self.tscale)
        items, frame = self.vision.snapshot(3)
        self._pump()
        for it in items:                                   # 실제 팔 보정: 거리에 따른 집는 높이(z_by_r, 비타500). 가상·가짜 팔에서는 그대로
            if it.get("spec") and it.get("xy") is not None:
                it["spec"] = P.spec_for(it["spec"], it["xy"][0], it["xy"][1])
        return items

    def confirm_caps(self, items):
        """뚜껑 판정을 보류한 병이 있으면 확인 자세에서 다시 본다 (l2_sort_v2/cap_look). 판정을 얻으면 관측 자세에서 다시 검출."""
        import cap_look
        try:
            got = cap_look.confirm(self._need_run(), self.vision, items, self.cfg, self.log, self.mode, self.tscale, self.speed)
        except C.Stopped:
            raise
        except Exception as exc:
            self.log("[주의] 뚜껑 확인 실패: %s (보류 그대로 진행)" % exc)
            if not C.at_look(self._need_run().angles()):
                raise
            return items
        if not got:
            return items
        self.vision.cap_override.extend(got)
        return self.detect()

    def observe(self, stereo=None):
        """관측 자세 확인 → 검출 → (스테레오 스캔) → 높이 덮어쓰기 → 장면 JSON"""
        run = self._need_run()
        if not run.usable():
            raise C.Stopped("위치를 모르는 관절이 있습니다")
        if not C.at_look(run.angles()):
            self.go_look()
        t0 = time.time()
        if stereo is None:
            stereo = bool(SB.settings(self.cfg)["enabled"])
        self.hm = None
        if stereo:
            self.vision.live = False                    # 스캔·계산 중 미리보기 검출(YOLO)을 멈춰 CPU 를 비운다 (2026-12-04: 계산 15초 중 약 3초가 경합)
            self.hm = SB.scan(run, self.camera, dict(self.cfg, stereo=dict(self.cfg.get("stereo") or {}, enabled=True)), self.log,
                              execute=self.mode == "execute")
            if self.hm is None:
                self.log("높이 맵 없음 → 클래스 상수(DIM) 높이로 진행")
        items = self.detect()
        items = self.confirm_caps(items)
        SB.apply_heights(items, self.hm, self.cfg, self.log)
        self.items = items
        self.scene = PL.scene_from_items(items, self.cfg)
        self.scene_items = list(items)                      # id 가 붙은 관측 시점의 목록 (verify 가 self.items 를 새로 바꿔도 유지)
        self.emit("scene", self.scene)
        real = [i for i in items if i["cls"] not in ("obstacle",)]
        self.log("검출 %d개 (%.1f초): %s" % (len(real), time.time() - t0, self.scene["summary"]))
        for it in real:
            self.log("  %s %s %.2f 매트 (X %.0f, Y %.0f) 높이 %.0f%s" % (it.get("id"), C.KO.get(it["cls"], it["cls"]), it["score"], it["mat"][0], it["mat"][1], it["h"],
                                                                     "" if it["ok"] else " - %s" % it["note"]))
        return self.scene

    # ------------------------------------------------------------ ② PLAN  ③ VALIDATE
    def plan(self, command, feedback=None, history=None, rules_command=None):
        out, info = PL.plan(command, self.scene, self.cfg, self.log, feedback, history, rules_command)
        return out, info

    def validate(self, raw, command):
        """형식·의미(validator) + 물리(pick 계획). 반환 (계획, 오류 또는 None, 물리 계획 dict{id: (spec, plan)})"""
        plan, err = VL.validate(raw, self.scene, command)
        if err:
            return None, err, {}
        if plan["status"] != "ok":
            return plan, None, {}
        phys, infeasible = {}, []
        earlier = []                                          # 앞 단계에서 상자로 갈 물체: 뒤 물체 계획에서는 없는 셈 친다 (2026-12-08. 앞 물체가 실패하면 실행 때 다시 계획)
        for oid, box in VL.pairs(plan):
            if oid is None:
                continue
            it = self._item(oid)
            if it is None:
                return None, "장면에서 %s 를 찾지 못함" % oid, {}
            why, spec, p = self.plan_pick(it, box, ignore=earlier)
            if spec is not None and earlier:
                spec["assumed_gone"] = list(earlier)
            phys[oid] = (spec, None, why) if why else (spec, p, None)
            if box in ("left", "right"):
                earlier.append(oid)
        # 옆 물체 때문에 막힌 대상이 그 물체(계획의 뒷 대상)가 상자로 간 뒤에는 되면, 그 대상을 맨 뒤로 미룬다 (2026-12-08. 실행 때 앞 물체가 남아 있으면 다시 계획)
        targets = [o for o, b in VL.pairs(plan) if o and b in ("left", "right")]
        deferred = []
        for oid, (spec, p, why) in list(phys.items()):
            if p is not None or oid.endswith("#back") or "#" in oid or plan.get("ordered"):   # 순서 명령(먼저·그다음)은 뒤로 미루지 않는다: 막는 뒤 대상은 잠시 치운다 (add_relocations)
                continue
            others_ = [o for o in targets if o != oid]
            it = self._item(oid)
            if it is None or not others_:
                continue
            box = dict(VL.pairs(plan)).get(oid)
            why2, spec2, p2 = self.plan_pick(it, box, log=False, ignore=others_)
            if why2 is None:
                spec2["assumed_gone"] = others_
                phys[oid] = (spec2, p2, None)
                deferred.append(oid)
                self.log("[%s] 옆 물체(%s)가 옮겨진 뒤에 집을 수 있어 뒤로 미룸 (전: %s)" % (oid, ", ".join(others_), why))
        if deferred:
            keep, tail = [], []
            st = plan["steps"]
            i = 0
            while i < len(st):
                if st[i]["skill"] == "go_home":
                    keep.append(st[i]); i += 1; continue
                pair = st[i:i + 2]
                (tail if st[i].get("object_id") in deferred and not st[i].get("temp") else keep).extend(pair)
                i += 2
            plan = dict(plan, steps=keep + tail)
            for oid, (spec, p, why) in phys.items():          # 미룬 대상은 다른 대상보다 뒤에 가므로 '없는 셈 친 앞 물체' 목록에서 뺀다
                if spec is not None and spec.get("assumed_gone") and oid not in deferred:
                    spec["assumed_gone"] = [o for o in spec["assumed_gone"] if o not in deferred]
        plan, phys = self.add_relocations(plan, phys)
        infeasible = ["%s: %s" % (k, why) for k, (_, p, why) in phys.items() if p is None]
        if infeasible and not any(p for _, p, _ in phys.values()):
            return None, "; ".join(infeasible), {}
        for line in infeasible:
            self.log("물리 검사 실패(이 단계는 건너뜀): %s" % line)
        return plan, None, phys

    def _item(self, oid):
        """관측 때의 물체. 임시로 치운 물체(self.moved)는 치운 자리에서 가장 가까운 같은 품목을 최신 items 에서 찾는다."""
        if oid in self.moved:
            X, Y = self.moved[oid]
            base = oid.rsplit("_", 1)[0]
            cand = [o for o in self.items if (o.get("base") or o.get("cls")) == base and o.get("mat") is not None
                    and math.hypot(o["mat"][0] - X, o["mat"][1] - Y) < 40]
            if cand:
                it = min(cand, key=lambda o: math.hypot(o["mat"][0] - X, o["mat"][1] - Y))
                it["id"] = oid
                return it
            # 기억한 자리에 없음(사람이 옮겼거나 이미 다른 데 있음): 기억을 지우고 이번 관측의 id 로 찾는다 (2026-12-08 실물: 칸으로 옮긴 지우개를
            # 손으로 다른 칸에 옮긴 뒤 "장면에서 eraser_1 를 찾지 못함" 으로 거부됨)
            self.log("[%s] 기억한 자리 (X %.0f, Y %.0f) 근처에 없음 → 이번 관측 결과로 찾음" % (oid, X, Y))
            self.moved.pop(oid, None)
        for it in self.scene_items:
            if it.get("id") == oid:
                return it
        return None

    # ------------------------------------------------------------ 임시로 치우기 (2026-12-07)
    def blockers_for(self, it, exclude=()):
        """it 를 집으러 갈 때 팔이 넘어가야 하는 앞줄의 키 큰 물체(relocate.min_h_mm 이상, 가까운 쪽, 통로 폭 안). 관측 때 id 가 있는 것만."""
        rc = GP.settings(self.cfg, "relocate", GP.RELOCATE)
        if not rc["enabled"] or it.get("mat") is None:
            return []
        tx, ty = it["mat"]
        out = []
        for o in self.items:
            oid = o.get("id")
            if o is it or not oid or oid in exclude or o.get("mat") is None or o.get("cls") in ("obstacle", "box_wall"):
                continue
            if float(o.get("h") or 0) < float(rc["min_h_mm"]) or C.same_object(o, it):
                continue
            bx, by = o["mat"]
            if by < ty - 20 and ty - by < float(rc["row_gap_mm"]) and abs(bx - tx) < float(rc["corridor_mm"]) + SB.object_radius(o):
                out.append(o)
        # 옆에서 집게를 열 공간을 막는 물체도 치운다 (2026-12-08 실물: 뒷줄 큐브 옆 종이컵. 손목을 돌려 집지 않으므로 치워야 한다)
        if it.get("gp") is not None and it.get("spec"):
            others = [o for o in self.items if o is not it and o.get("id") and o.get("id") not in exclude and o.get("mat") is not None
                      and not C.same_object(o, it)]
            for o in GP.side_blockers(it, others, it["spec"], self.cfg):
                if o.get("id") and o not in out:
                    out.append(o)
        return out

    def parking_cells(self, b, targets, exclude_ids=(), taken_cells=()):
        """b 를 잠시 둘 빈 칸 후보를 가까운 순서로: 비어 있고, b 의 칸이 아니고, 팔이 닿고, 남은 대상(targets)의 통로·집게 열 공간을 막지 않는 칸.
        taken_cells: 이번 계획에서 이미 주차 칸으로 고른 칸 (두 물체를 한 칸에 두지 않는다. 2026-12-08 가상 장면에서 병·컵이 둘 다 P5 로 감)."""
        P = C.load_pick()
        cells = {k: v for k, v in (self.cfg.get("cells") or {}).items() if not k.startswith("_")}
        own = PL.cell_of(cells, b["mat"])
        taken = set(PL.cell_of(cells, o["mat"]) for o in self.items if o.get("mat") is not None and o is not b and o.get("id") not in exclude_ids)
        taken |= set(PL.cell_of(cells, t["mat"]) for t in targets if t.get("mat") is not None)
        taken |= set(taken_cells)
        from calib_bridge import mat_to_base
        best = []
        spots = self.park_spots()
        cands = [(name, xy, True) for name, xy in sorted(spots.items())] + \
                [(name, ((x0 + x1) / 2.0, (y0 + y1) / 2.0), False) for name, (x0, y0, x1, y1) in sorted(cells.items())]
        for name, (X, Y), is_spot in cands:
            if is_spot:
                if name in taken_cells or math.hypot(X - b["mat"][0], Y - b["mat"][1]) < 30:
                    continue
            elif name == own or name in taken:
                continue
            tx, ty = mat_to_base(X, Y)
            if not P.reachable(tx, ty, b["spec"]["z"], b["spec"]["safe"], b["spec"]["roll"]):
                continue
            r_me = SB.object_radius(b)                   # 이웃 칸의 물체와 반지름 합 + 10 mm 안이면 놓기 계획(plan_place_point)이 거절하므로 미리 거른다 (2026-12-08)
            if any(o is not b and o.get("mat") is not None and o.get("id") not in exclude_ids and not C.same_object(o, b)
                   and math.hypot(o["mat"][0] - X, o["mat"][1] - Y) < r_me + SB.object_radius(o) + self.PARK_MARGIN for o in self.items):
                continue
            ghost = dict(b, mat=[X, Y], id=None)
            if not is_spot and any(ghost in self.blockers_for(t, exclude=()) or self._would_block(ghost, t) for t in targets):
                continue                                     # 바깥 자리는 작업 영역 밖이라 대상을 막지 않는다고 본다
            best.append((0 if is_spot else 1, math.hypot(X - b["mat"][0], Y - b["mat"][1]), name))   # 바깥 자리 먼저, 그다음 가까운 칸
        return [n for _, _, n in sorted(best)]

    def parking_cell(self, b, targets, exclude_ids=(), taken_cells=()):
        c = self.parking_cells(b, targets, exclude_ids, taken_cells)
        return c[0] if c else None

    def _would_block(self, ghost, t):
        rc = GP.settings(self.cfg, "relocate", GP.RELOCATE)
        if t.get("mat") is None:
            return False
        tx, ty = t["mat"]
        bx, by = ghost["mat"]
        if by < ty - 20 and ty - by < float(rc["row_gap_mm"]) and abs(bx - tx) < float(rc["corridor_mm"]) + SB.object_radius(ghost):
            return True
        if t.get("gp") is not None and t.get("spec") and ghost.get("xy") is not None:   # 옆에서 집게 열 공간을 막는 자리도 피한다 (2026-12-08)
            from calib_bridge import mat_to_base
            g2 = dict(ghost, xy=list(mat_to_base(bx, by)))
            return bool(GP.side_blockers(t, [g2], t["spec"], self.cfg))
        return False

    def add_relocations(self, plan, phys):
        """대상 앞에 키 큰 물체(비타500·종이컵 등)가 있으면 그 물체를 빈 칸에 잠시 치우는 단계(temp)를 앞에 넣고, 끝에 원래 자리로 되돌리는 단계를 붙인다.
        치울 물체가 계획의 뒷 대상이면 그 대상을 먼저 처리하게 순서를 바꾼다. 바뀐 (plan, phys) 를 돌려준다."""
        rc = GP.settings(self.cfg, "relocate", GP.RELOCATE)
        if not rc["enabled"] or plan["status"] != "ok":
            return plan, phys
        order = [(oid, dest) for oid, dest in VL.pairs(plan)]
        steps, new_phys, restore, parked, hops = [], {}, [], set(), 0
        parked_cells, done = set(), set()                    # done: 이미 앞에 넣은 대상 (상자로 가므로 뒤 대상을 막지 않는다. 2026-12-08: 컵이 대상이자 막는 물체로 두 번 잡힘)
        parked_pos, hopn = {}, {}                            # 치워 둔 물체의 지금 칸 가운데(매트), 물체별 '다시 옮김' 횟수
        cells_cfg = {k: v for k, v in (self.cfg.get("cells") or {}).items() if not k.startswith("_")}

        spots = self.park_spots()

        def cell_xy(name):
            if name in spots:
                return spots[name]
            x0, y0, x1, y1 = cells_cfg[name]
            return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

        from calib_bridge import mat_to_base
        while order:
            oid, dest = order.pop(0)
            if oid is None:
                steps.append({"skill": "go_home"})
                continue
            it = self._item(oid)
            was_parked = oid in parked                       # 순서 명령에서 앞서 잠시 치워 둔 대상: 치운 자리에서 집는다 (실행 직전 계획)
            bl = [b for b in self.blockers_for(it, exclude=parked | done)] if it is not None and not was_parked else []
            later = [b for b in bl if any(b["id"] == o for o, _ in order)]
            remaining = [self._item(o) for o, _ in order if o] + [it]
            rem = [t for t in remaining if t is not None]
            if later and plan.get("ordered"):                # 순서 명령(먼저·그다음)은 바꾸지 않고 막는 뒤 대상을 잠시 치운다 (2026-12-08 실물: 종이컵이 큐브보다 먼저 감).
                later = [b for b in later if not (self.parking_cells(b, rem, exclude_ids=parked | done, taken_cells=parked_cells)
                                                  or self.parking_cells(b, [it], exclude_ids=parked | done, taken_cells=parked_cells))]
                if later:                                    # 치울 칸이 없을 때만 순서를 바꾸고 그 사실을 알린다 (제외하는 것보다 낫다)
                    self.log("[%s] 순서 명령이지만 앞의 %s 를 치울 빈 칸이 없어 그것부터 옮깁니다" % (oid, ", ".join(b["id"] for b in later)))
            if later and hops < 8:                           # 막는 물체가 뒤에 올 대상이면 그것부터
                hops += 1
                order.insert(0, (oid, dest))
                for b in reversed(later):
                    k = [o for o, _ in order].index(b["id"])
                    order.insert(0, order.pop(k))
                self.log("[%s] 앞의 %s 가 계획에 있어 그것부터 옮깁니다" % (oid, ", ".join(b["id"] for b in later)))
                continue
            moved_now = []
            # 이미 치워 둔 물체가 그 칸에서 이 대상을 막으면(앞줄 통로·집게 옆) 다른 빈 칸으로 한 번 더 옮긴다. 상자로 간 앞 대상의 칸은 비어 있다고 본다
            # (2026-12-08 실물: P2 컵을 P5 로 치우면 P4 탁구공을 막아 '치울 빈 칸이 없다' 고 지우개·탁구공을 포기했다. 이제 컵 → P5, 지우개, 컵 → P3, 탁구공, 컵 → P2)
            stuck = None                                     # 치워 둔 물체가 막는데 옮길 칸이 없음: 이 대상은 '없는 셈' 계획으로 가지 않고 제외한다
            for bid in sorted(parked):
                bo = self._item(bid)
                if it is None or bo is None or bid not in parked_pos:
                    continue
                X, Y = parked_pos[bid]
                if any(abs(X - sx) < 1 and abs(Y - sy) < 1 for sx, sy in spots.values()):
                    continue                                 # 작업 영역 바깥 자리는 막지 않는다 (2026-12-08 실물: PR→PL→PR 로 세 번 옮김)
                ghost = dict(bo, mat=[X, Y], xy=list(mat_to_base(X, Y)))
                if not self._would_block(ghost, it):
                    continue
                cands = self.parking_cells(ghost, rem, exclude_ids=parked | done, taken_cells=parked_cells) \
                    or self.parking_cells(ghost, [it], exclude_ids=parked | done, taken_cells=parked_cells)
                if not cands:
                    stuck = "치워 둔 %s 가 %s 칸에서 막는데 옮길 빈 칸이 없음" % (C.KO.get(bo["cls"], bo["cls"]), PL.cell_of(cells_cfg, [X, Y]) or "?")
                    self.log("[%s] %s → 이 물체는 제외" % (oid, stuck))
                    continue
                park = cands[0]
                hopn[bid] = hopn.get(bid, 0) + 1
                steps += [{"skill": "pick", "object_id": bid, "temp": True}, {"skill": "place", "cell": park, "temp": True}]
                new_phys["%s#hop%d" % (bid, hopn[bid])] = (None, "lazy", None)      # 치워 둔 자리에서 집는 계획은 실행 직전에
                for c in [c for c in parked_cells if cell_xy(c) == (X, Y)]:
                    parked_cells.discard(c)
                parked_cells.add(park)
                parked_pos[bid] = cell_xy(park)
                moved_now.append("%s → %s 칸 (다시)" % (bid, park))
                self.log("[%s] 치워 둔 %s 가 길을 막아 %s 칸으로 다시 옮깁니다" % (oid, bid, park))
            for b in bl:
                cands = self.parking_cells(b, rem, exclude_ids=parked | done, taken_cells=parked_cells)
                if not cands:
                    cands = self.parking_cells(b, [it], exclude_ids=parked | done, taken_cells=parked_cells)   # 뒤 대상을 막는 칸이라도 두고, 그때 다시 옮긴다
                if not cands:
                    self.log("[%s] 앞의 %s 를 치울 빈 칸이 없습니다" % (oid, b["id"]))
                    continue
                park, why, spec, p = None, None, None, None
                for park in cands:                           # 가까운 칸부터, 놓기 계획이 서는 칸 (2026-12-08: 첫 칸이 옆 물체와 가까우면 다음 칸)
                    why, spec, p = self.plan_pick(b, park, log=False, ignore=parked | done, margin=self.PARK_MARGIN)   # done: 앞서 상자로 간 대상의 칸은 비어 있다
                    if not why:
                        break
                    self.log("[%s] 앞의 %s 를 %s 칸으로 치우지 못함: %s" % (oid, b["id"], park, why))
                if why:
                    continue
                steps += [{"skill": "pick", "object_id": b["id"], "temp": True}, {"skill": "place", "cell": park, "temp": True}]
                new_phys[b["id"]] = (spec, p, None)
                restore.append((b["id"], [round(float(b["mat"][0]), 1), round(float(b["mat"][1]), 1)]))
                parked.add(b["id"])
                parked_cells.add(park)
                parked_pos[b["id"]] = cell_xy(park)
                moved_now.append("%s → %s 칸" % (b["id"], park))
            if was_parked:
                new_phys[oid] = (None, "lazy", None)
                restore = [(b, m) for b, m in restore if b != oid]
                parked.discard(oid)
                X, Y = parked_pos.pop(oid, (None, None))
                for c in [c for c in parked_cells if X is not None and cell_xy(c) == (X, Y)]:
                    parked_cells.discard(c)
                self.log("[%s] 잠시 치워 둔 자리에서 집어 %s 로 (순서 명령이라 되돌리지 않음)" % (oid, PL.dest_ko(dest)))
            elif stuck:
                new_phys[oid] = (None, None, stuck)
            elif moved_now:
                self.log("[%s] 앞의 키 큰 물체를 잠시 치웁니다: %s (끝나면 원래 자리로)" % (oid, ", ".join(moved_now)))
                why, spec, p = self.plan_pick(it, dest, ignore=parked)
                new_phys[oid] = (spec, None, why) if why else (spec, p, None)
            else:
                spec0, p0, why0 = phys.get(oid, (None, None, "계획 없음"))
                if p0 is None and (done or parked) and it is not None:  # 앞에 보낸·치운 물체가 없는 셈 치고 다시 계획 (2026-12-08)
                    why2, spec2, p2 = self.plan_pick(it, dest, log=False, ignore=parked | done)
                    if why2 is None:
                        spec2["assumed_gone"] = sorted(done)
                        new_phys[oid] = (spec2, p2, None)
                        self.log("[%s] 앞의 %s 가 옮겨진 뒤에 집을 수 있어 그 뒤에 집습니다 (전: %s)" % (oid, ", ".join(sorted(done)), why0))
                    else:
                        new_phys[oid] = (spec0, None, why0)
                else:
                    new_phys[oid] = (spec0, p0, why0)
            steps.append({"skill": "pick", "object_id": oid})
            steps.append(PL.place_step(dest) if not PL.parse_at(dest) else {"skill": "place", "at": list(PL.parse_at(dest))})
            done.add(oid)
        if not restore and steps == plan["steps"]:
            return plan, phys
        for bid, mat in reversed(restore):                # 나중에 치운 것부터 되돌린다: 먼저 치운 물체의 원래 자리 옆(주차 칸)에 나중 물체가 있을 수 있음 (2026-12-08 가상 장면)
            steps += [{"skill": "pick", "object_id": bid, "temp": True}, {"skill": "place", "at": mat, "temp": True}]
            new_phys[bid + "#back"] = (None, "lazy", None)                  # 치운 자리에서 집는 계획은 실행 직전에 세운다
        return dict(plan, steps=steps), new_phys

    def _carry_ids(self, items):
        """재관측한 items 에 관측 시점의 id 를 옮겨 붙인다 (같은 자리의 같은 품목 = same_object)."""
        taken = set()
        for j in items:
            for it in self.scene_items:
                if it.get("id") and it["id"] not in taken and C.same_object(it, j):
                    j["id"] = it["id"]
                    taken.add(it["id"])
                    break
        return items

    def _others(self, it, ignore=()):
        """it 를 뺀 작업대 물체 + 상자 벽. 재관측 뒤에는 items 가 새 객체라 자기 자신의 새 검출이 '이웃' 으로 보일 수 있다 → same_object 로 뺀다.
        ignore 의 id 는 없는 셈 친다(임시로 치울 물체)."""
        c = self.cfg["clearance"]
        return [o for o in self.items if o is not it and o.get("id") not in ignore
                and not (o.get("xy") is not None and it.get("xy") is not None and C.same_object(o, it))] \
            + SB.wall_items(self.cfg, it["gp"], c["neighbor_mm"])

    PARK_MARGIN = 2.0      # 잠시 치울 칸에서 이웃과 반지름 합에 더해 비워 둘 거리. 칸 간격(60·67 mm)에 컵(36)+공(19.5) 이 들어가게 놓기 기본(10)보다 작다 (2026-12-08)

    def park_spots(self):
        """잠시 치울 바깥 자리 {이름: (X, Y) 매트} (relocate.park_spots). 작업 영역 좌우 바깥이라 뒤 물체를 가리지 않는다 (2026-12-08)."""
        rc = GP.settings(self.cfg, "relocate", GP.RELOCATE)
        return dict((k, (float(v[0]), float(v[1]))) for k, v in (rc.get("park_spots") or {}).items() if not k.startswith("_"))

    def plan_place_cell(self, it, cell, log=True, ignore=(), margin=10.0):
        """물체 하나를 매트 칸(P1~P6) 가운데 또는 바깥 자리(PL·PR)에 내려놓는 계획 (2026-12-07). 자리가 비어 있어야 하고 팔이 닿아야 한다."""
        cells = {k: v for k, v in (self.cfg.get("cells") or {}).items() if not k.startswith("_")}
        rect = cells.get(cell)
        spots = self.park_spots()
        if not rect and cell in spots:
            X, Y = spots[cell]
            if it.get("mat") is not None and math.hypot(it["mat"][0] - X, it["mat"][1] - Y) < 30:
                return "이미 %s 에 있음" % cell, None, None
            return self.plan_place_point(it, X, Y, PL.dest_ko(cell), cell=cell, log=log, ignore=ignore, margin=margin)
        if not rect:
            return "%s 칸의 좌표가 설정(cells)에 없음" % cell, None, None
        if it.get("mat") is not None and PL.cell_of(cells, it["mat"]) == cell:
            return "이미 %s 칸에 있음" % cell, None, None
        X, Y = (rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0
        occ = [o for o in self.items if o is not it and o.get("mat") is not None and o.get("id") not in ignore and not C.same_object(o, it)
               and PL.cell_of(cells, o["mat"]) == cell]
        if occ:
            return "%s 칸에 %s 있음" % (cell, PL.josa(C.KO.get(occ[0]["cls"], occ[0]["cls"]), "이", "가")), None, None
        return self.plan_place_point(it, X, Y, "%s 칸" % cell, cell=cell, log=log, ignore=ignore, margin=margin)

    def plan_place_point(self, it, X, Y, label, cell=None, log=True, ignore=(), margin=10.0):
        """물체 하나를 매트 좌표 (X, Y) 에 내려놓는 계획: 칸 가운데(plan_place_cell) 또는 임시로 치운 물체의 원래 자리(at). 반환 (막힌 이유 또는 None, spec, plan).
        margin: 이웃과 반지름 합에 더해 비워 둘 거리(mm). 원래 자리로 되돌릴 때는 원래 그만큼 가까이 있었으므로 음수(-5)로 느슨하게 본다."""
        P = C.load_pick()
        if not it.get("ok") or it.get("gp") is None:
            return it.get("note") or "집을 수 없음", None, None
        r_me = SB.object_radius(it)
        for o in self.items:
            if o is it or o.get("mat") is None or o.get("id") in ignore or C.same_object(o, it):
                continue
            d = math.hypot(o["mat"][0] - X, o["mat"][1] - Y)
            if d < r_me + SB.object_radius(o) + margin:
                nm = C.KO.get(o["cls"], o["cls"])
                return "%s에 %s 있음 (%.0f mm, (X %.0f, Y %.0f))" % (label if label.endswith("자리") else label + " 자리", PL.josa(nm, "이", "가"), d, o["mat"][0], o["mat"][1]), None, None
        from calib_bridge import mat_to_base, base_to_mat
        Xp, Yp = X, Y
        pl_ = GP.settings(self.cfg, "place", GP.PLACE)
        pull = float(pl_.get("pull_mm") or 0)
        if pull and (it.get("base") or it.get("cls")) in (pl_.get("pull_classes") or []):
            # 종이컵은 놓을 때 떨어지며 로봇 반대쪽으로 더 나간다(사용자 관찰 2026-12-08) → 매트에 놓을 때(상자 제외) 목표보다 로봇 쪽으로 pull_mm 당겨 놓는다.
            # 당긴 점에 팔이 닿지 않으면(1번 축에 너무 가까움) 10 mm 씩 줄인다
            bX, bY = base_to_mat(0.0, 0.0)
            d = math.hypot(bX - X, bY - Y) or 1.0
            sp = it["spec"]
            z_put = round(float(pl_["floor_z"]) + float(SB.box_geom(self.cfg)["floor_clear"]) + float(sp["z"]), 1)
            used_pull = 0.0
            for cand in [pull - 10.0 * k for k in range(int(pull // 10) + 1)]:
                cx_, cy_ = X + (bX - X) / d * cand, Y + (bY - Y) / d * cand
                bx_, by_ = mat_to_base(cx_, cy_)
                if cand <= 0 or P.reachable(bx_, by_, z_put, float(sp["safe"]), sp["roll"]):
                    Xp, Yp, used_pull = cx_, cy_, max(cand, 0.0)
                    break
            self.log("  %s: 놓는 점을 로봇 쪽으로 %.0f mm 당김 (X %.0f, Y %.0f) → (X %.0f, Y %.0f)%s"
                     % (C.KO.get(it["cls"], it["cls"]), used_pull, X, Y, Xp, Yp, "" if used_pull >= pull else " (%.0f 은 팔이 닿지 않아 줄임)" % pull))
        tx, ty = mat_to_base(Xp, Yp)
        spec = dict(it["spec"], box=None, cell=cell, target_xy=(float(tx), float(ty)), target_mat=(float(X), float(Y)), slot=0)
        me = dict(it, spec=spec)
        others = self._others(it, ignore)
        open_deg, roll, why, how = GP.choose_open(it, others, spec, self.cfg)
        if why is not None:
            return why, spec, None
        spec["open"], spec["roll"] = open_deg, roll
        via, safe, route = GP.plan_carry(me, others + [me], self.cfg)
        spec["via"] = via
        if safe > spec["safe"]:
            spec["safe"] = safe
            if P.grasp_point(it["xy"][0], it["xy"][1], spec) is None:
                return "가는 길의 키 큰 물체를 넘을 높이(%.0f mm)에 닿지 않음" % safe, spec, None
        g = SB.box_geom(self.cfg)
        p = GP.settings(self.cfg, "place", GP.PLACE)
        spec["drop"] = round(float(p["floor_z"]) + float(g["floor_clear"]) + float(spec["z"]), 1)      # 물체 바닥이 매트 위 floor_clear 에
        near = [o for o in others if o.get("mat") is not None and o.get("cls") != "box_wall" and math.hypot(o["mat"][0] - X, o["mat"][1] - Y) < 80]
        spec["release"] = GP.release_deg(it, spec, self.cfg) if near else P.GRIP_OPEN     # 옆에 물체가 없으면 놓을 때 바로 끝까지 열어 복귀를 한 궤적으로
        if not P.reachable(tx, ty, spec["drop"], spec["safe"], spec["roll"]):
            return "%s(X %.0f, Y %.0f)은 팔이 닿지 않음" % (label, Xp, Yp), spec, None
        look = list(P.arm.LOOK) + [P.GRIP_OPEN]
        try:
            plan = P.with_orders(P.plan_path(it["xy"][0], it["xy"][1], spec, 0), look)
        except RuntimeError as e:
            return str(e), spec, None
        bad = C.check_traj(plan, look)
        if bad:
            return bad[0], spec, None
        if log:
            self.log("  %s (X %.0f, Y %.0f) 에 놓기 %.0f (놓을 때 서보6 %d)%s%s" % (label, X, Y, spec["drop"], spec["release"],
                     ("; 집게: " + how) if open_deg != P.GRIP_OPEN else "", ("; 길: " + route) if (via or "넘는" in route) else ""))
        return None, spec, plan

    def plan_pick(self, it, box, log=True, ignore=(), margin=10.0):
        """plan_pick 본체(_plan_pick)를 그 물체의 바닥 검사 하한(floor_mm, 큐브)으로 감싼다."""
        P = C.load_pick()
        tok = P.floor_push(it.get("spec") or {})
        try:
            return self._plan_pick(it, box, log, ignore, margin)
        finally:
            P.floor_pop(tok)

    def _plan_pick(self, it, box, log=True, ignore=(), margin=10.0):
        """물체 하나를 box 로 옮기는 계획 (sort_core.plan_next 의 한 후보 부분과 같은 호출: clearance → grasp_point → plan_path → with_orders → check_traj).
        상자 벽은 stereo_bridge.wall_items 로 items 에 끼워 clearance 가 보게 하고, 상자 자리는 벽 여유(box_geom.margin)로 거른다.
        box 가 칸 이름(P1~P6)이면 plan_place_cell, "at:X,Y" 면 plan_place_point(원래 자리). ignore: 없는 셈 치는 물체 id (임시로 치울 것).
        반환 (막힌 이유 또는 None, spec, plan)."""
        if PL.is_cell(box):
            return self.plan_place_cell(it, box, log, ignore, margin)
        at = PL.parse_at(box)
        if at is not None:
            return self.plan_place_point(it, at[0], at[1], "원래 자리", log=log, ignore=ignore, margin=-15.0)   # 원래 그 자리에 있었으므로 이웃과 모델 반지름이 겹쳐 보여도 되돌린다 (12-08: -5 → -15)
        P = C.load_pick()
        if not it.get("ok") or it.get("gp") is None:
            return it.get("note") or "집을 수 없음", None, None
        spec = dict(it["spec"], box=box)
        me = dict(it, spec=spec)
        others = self._others(it, ignore)
        open_deg, roll, why, how = GP.choose_open(it, others, spec, self.cfg)   # 좌우 이웃을 건드리지 않는 열림 폭·손목
        if why is not None:
            return why, spec, None
        spec["open"], spec["roll"] = open_deg, roll
        if log and open_deg != P.GRIP_OPEN:
            self.log("  집게: %s" % how)
        via, safe, route = GP.plan_carry(me, others + [me], self.cfg)      # 들고 가는 길: 부풀린 장애물, 닿지 않으면 반지름 우회 (2026-12-07)
        spec["via"] = via
        if log and (via or "넘는" in route):
            self.log("  길: %s" % route)
        if safe > spec["safe"]:
            spec["safe"] = safe
            if P.grasp_point(it["xy"][0], it["xy"][1], spec) is None:
                return "가는 길의 키 큰 물체·상자 벽을 넘을 높이(%.0f mm)에 닿지 않음" % safe, spec, None
        bad = SB.drop_check(self.cfg, spec)
        if bad:
            return bad, spec, None
        look = list(P.arm.LOOK) + [P.GRIP_OPEN]
        n = len(P.BOX_SLOTS)
        r = SB.object_radius(it)
        margin = SB.box_geom(self.cfg)["margin"]
        clear = {k: SB.slot_clearance(self.cfg, box, k, r) for k in range(n)}
        fit = [k for k in range(n) if clear[k] >= margin]
        if not fit:
            best = max(range(n), key=lambda k: clear[k])
            if clear[best] < 0:
                return "%s 상자 어느 자리에도 들어가지 않음 (반지름 %.0f, 여유 %.0f mm)" % (box, r, clear[best]), spec, None
            fit = [k for k in range(n) if clear[k] >= 0]
            if log:
                self.log("  상자 자리 여유가 %.0f mm 에 못 미침 (최대 %.0f) - 벽에 걸칠 수 있음" % (margin, clear[best]))
        uses = self.slot_uses[box]
        order = sorted(fit, key=lambda k: (uses[k], -clear[k], k))
        skipped, plan = [], None
        for slot in order:
            try:
                drop, release, how = GP.place_height(it, spec, box, slot, self.slot_heights[box][slot], self.cfg)   # 집은 높이만큼 내려 놓는다
                spec["drop"], spec["release"] = drop, release
                plan = P.with_orders(P.plan_path(it["xy"][0], it["xy"][1], spec, slot), look)
                bad = C.check_traj(plan, look)
                why = bad[0] if bad else None
                retry = why is not None and why.startswith(("상자", "놓기", "관측"))
            except RuntimeError as e:
                why, plan = str(e), None
                retry = why.startswith("갈 수 없는 위치")
            if why is None:
                spec["slot"] = slot
                break
            skipped.append("%d번째(%s)" % (slot + 1, why))
            if not retry:
                break
        if why is not None:
            return ("%s 상자의 모든 자리에 놓을 수 없음: %s" % (box, ", ".join(skipped))) if len(skipped) > 1 else why, spec, None
        if skipped and log:
            self.log("  %s 상자 자리 건너뜀: %s -> %d번째 자리" % (box, ", ".join(skipped), spec["slot"] + 1))
        if log:
            self.log("  놓기 %.0f (%s, 놓을 때 서보6 %d)" % (spec["drop"], how, spec["release"]))
        return None, spec, plan

    # ------------------------------------------------------------ ④ EXECUTE  ⑤ CHECK
    def pick_place(self, it, spec, plan, rec):
        """계획 하나 실행 (run_plan). rec 에 결과를 적는다. 실패는 예외."""
        run = self._need_run()
        P = C.load_pick()
        now = [int(v) for v in run.angles()]
        if not C.at_look(now):
            raise C.Stopped("관측 자세가 아닙니다 (%s)" % now)
        run.set_speed(self.speed * spec.get("speed", 1.0))
        feel = C.feel_for(spec, self.cfg.get("grip_feel"))
        gx, gy, where = it["gp"]
        dest = spec.get("box") or spec.get("cell")
        self.log("[%s] %s (%s) 매트 (X %.0f, Y %.0f) -> %s%s | 집는 점 %s, z %.0f, 서보5 %d, 서보6 %d, 이동 높이 %.0f, 놓기 %.0f"
                 % (it["id"], C.KO.get(it["cls"], it["cls"]), "정상" if it["status"] == "normal" else "결함", it["mat"][0], it["mat"][1], PL.dest_ko(dest),
                    (" %d번째 자리" % (spec["slot"] + 1)) if spec.get("box") else "", where, spec["z"], 90 + spec["roll"], spec["close"], spec["safe"], spec["drop"]))

        wc = GP.width_check(it, spec, self.cfg)                  # 집은 폭 검사 (비타500: 어깨를 잡았으면 올려 다시 잡기)
        run.drop_min = GP.drop_min(it, spec, self.cfg)           # 물체별 놓침 판정 하한
        tries = {"regrasp": 0}

        def on_label(label, when):
            if when == "before":
                self.log("  - %s" % label.split(" (")[0])
                self.emit("stage", "%s: %s" % (C.KO.get(it["cls"], it["cls"]), label.split(" (")[0]))
                return
            if label.startswith("집기"):
                g = run.angles()[5]
                rec["grip_deg"] = g
                self.log("  집게 닫음: 서보6 목표 %d°, 읽은 값 %s°" % (spec["close"], g))
                if wc and g is not None and tries["regrasp"] < wc["max"] and float(g) < wc["expect"] - wc["tol"]:
                    tries["regrasp"] += 1
                    raise Regrasp(g)
                if feel and g is not None and int(g) >= int(feel[1]) - 1:
                    rec["grip_doubt"] = "끝(%d°)까지 막히지 않음" % feel[1]
                if self.world is not None:
                    rec["sim_id"], rec["sim_why"] = self.world.grasp(it)
            elif label.startswith("놓기") and self.world is not None and rec.get("sim_id") is not None:
                self.world.release(rec["sim_id"], spec.get("box") or spec.get("cell"), spec.get("target_mat"))

        t0 = time.time()
        cur, start = plan, now
        while True:
            try:
                C.run_plan(cur, start, run, on_label, feel)
                break
            except Regrasp as e:
                # 읽은 각도가 기대(목 폭)보다 많이 작다 = 더 두꺼운 아래쪽(어깨)을 잡았다. 열고 up_mm 올려 다시 잡고, 남은 단계는 그 높이로 다시 계획한다
                g = e.args[0]
                z_old, z_new = float(spec["z"]), float(spec["z"]) + wc["up_mm"]
                self.log("  집은 폭 검사: 읽은 %d° 가 기대 %.0f°(폭 %.0f mm)보다 %.0f° 넘게 작음 → 낮게 잡음. 열고 %.0f mm 올려 다시 잡기 (%d/%d)"
                         % (g, wc["expect"], wc["width"], wc["tol"], wc["up_mm"], tries["regrasp"], wc["max"]))
                rec["regrasp"] = tries["regrasp"]
                if hasattr(run, "grip_ref"):
                    run.grip_ref = None
                spec["z"] = z_new
                now2 = [int(v) for v in run.angles()]
                gx2, gy2 = it["gp"][0], it["gp"][1]
                tok = P.floor_push(spec)
                try:
                    full = P.plan_path(it["xy"][0], it["xy"][1], spec, spec.get("slot", 0) or 0)
                    k = [i for i, (lab, _) in enumerate(full) if lab.startswith("집기")][0]
                    opened = int(spec.get("open", P.GRIP_OPEN))
                    sol, _ = P.segment((gx2, gy2, z_old), (gx2, gy2, z_new), roll=spec["roll"])
                    steps = [("그리퍼 열기 (다시 잡기)", [now2[:5] + [opened]]), ("다시 잡을 높이 %.0f mm" % z_new, [s + [opened] for s in sol])] + full[k:]
                    cur, start = P.with_orders(steps, now2), now2
                    bad = C.check_traj(cur, now2)
                finally:
                    P.floor_pop(tok)
                if bad:
                    raise RuntimeError("다시 잡는 길이 위험함: %s" % bad[0])
        run.drop_min = None
        run.drain()
        rec["move_s"] = round(time.time() - t0, 1)
        if not C.at_look(run.angles()):
            raise RuntimeError("관측 자세로 돌아오지 못함: %s" % run.angles())
        self._pump()

    def verify(self, it, box, rec):
        """옮긴 뒤 원래 자리가 비었는지 (sort_core.same_object) + 설정에 따라 높이 맵 셀. 새 items 를 self.items 로 둔다."""
        items = self._carry_ids(self.detect())
        self.items = items
        if self.mode == "dry":
            rec["result"] = "dry"
            return True
        if self.mode == "sim":
            if PL.is_cell(box) or PL.parse_at(box):
                cells = {k: v for k, v in (self.cfg.get("cells") or {}).items() if not k.startswith("_")}
                at = self.world.placed_at(rec["sim_id"]) if rec.get("sim_id") is not None else None
                want = PL.parse_at(box)
                if want is None and box in self.park_spots():        # 바깥 자리(PL·PR)는 칸이 아니라 좌표로 본다
                    want = self.park_spots()[box]
                ok = at is not None and ((PL.cell_of(cells, at) == box) if want is None else math.hypot(at[0] - want[0], at[1] - want[1]) < 30)
            else:
                ok = rec.get("sim_id") is not None and self.world.in_box(rec["sim_id"], box)
            rec["result"] = "ok" if ok else "fail"
            rec["why"] = None if ok else ("가상 장면: %s" % (rec.get("sim_why") or "놓침"))
            return ok
        still = any(C.same_object(it, j) for j in items)
        rec["still_there"] = still
        ok = not still
        why = "원래 자리에 남아 있음" if still else None
        s = SB.settings(self.cfg)
        if ok and s["enabled"] and s.get("verify") and self.mode == "execute":
            hm = SB.scan(self._need_run(), self.camera, self.cfg, self.log, execute=True)
            if hm is not None:
                empty, h = SB.cell_empty(hm, it["mat"], self.cfg)
                rec["cell_height"] = h
                if empty is False:
                    ok, why = False, "원래 자리 높이 %.0f mm (비지 않음)" % h
                self.hm = hm
                SB.apply_heights(self.items, hm, self.cfg)
        rec["result"] = "ok" if ok else "fail"
        rec["why"] = why
        return ok

    def recover_after_drop(self, oid, why, spec=None):
        """놓침 판정(떨어뜨림 의심 Stopped) 뒤 (2026-12-07): 오판일 수 있으므로 공중에서 열지 않는다. 지금 자리에서 물체 바닥이 바닥(상자 위면 놓기 높이)에
        닿을 높이까지 똑바로 내린 뒤 집게를 열고, 이동 높이로 올라가 관측 자세로 돌아간다. 내릴 수 없으면(IK·경로 검사) 집게를 닫은 채 RuntimeError 로 멈춘다."""
        run = self._need_run()
        P = C.load_pick()
        now = run.angles()
        if not run.usable() or any(v is None for v in now):
            raise RuntimeError("놓친 뒤 위치를 모르는 관절이 있어 움직이지 않습니다")
        start = [int(v) for v in now]
        self.log("[%s] 놓침 판정 (%s) → 그 자리에 내려놓고 관측 자세로 돌아가 다시 봅니다" % (oid, why))
        self.emit("stage", "%s: 놓침 → 내려놓기" % oid)
        run.set_speed(self.speed)
        if hasattr(run, "grip_ref"):
            run.grip_ref = None                              # 떨어뜨림 감시를 끈다 (이제부터는 놓는 동작)
        steps = []
        grip = start[5]
        if spec is not None:
            x, y, zt, pitch = P.K.fk(P.K.servo_to_q(start[:5]))[:4]      # 그리퍼 끝 위치와 기울기
            a = math.radians(pitch)
            r = math.hypot(x, y)
            k = P.GRASP_BACK * math.sin(a) / r if r > 1e-6 else 0.0
            cx, cy, cz = x / (1.0 + k), y / (1.0 + k), zt - P.GRASP_BACK * math.cos(a)   # 쥐는 면 가운데 (ik_fixed 의 역)
            g = SB.box_geom(self.cfg)
            pl = GP.settings(self.cfg, "place", GP.PLACE)
            over_box = any(P.BOX.get(k) is not None and math.hypot(cx - float(P.BOX[k][0]), cy - float(P.BOX[k][1])) < 70 for k in ("left", "right"))
            z_put = float(spec["drop"]) if over_box else float(pl["floor_z"]) + float(g["floor_clear"]) + float(spec["z"])
            if cz > z_put + 3:
                try:
                    sol, _ = P.segment((cx, cy, cz), (cx, cy, z_put), pitch0=int(round(pitch)), roll=spec.get("roll", 0))
                    steps.append(("내려놓기 (놓침 판정, %s)" % ("상자 안" if over_box else "바닥"), [s + [grip] for s in sol]))
                except RuntimeError as e:
                    raise RuntimeError("놓친 자리에서 내려놓을 수 없음 (%s). 집게를 닫은 채 멈춥니다" % e)
            last = steps[-1][1][-1] if steps else start
            steps.append(("놓기", [last[:5] + [int(spec.get("release", P.GRIP_OPEN))]]))
            last = steps[-1][1][-1]
            try:
                sol, _ = P.segment((cx, cy, z_put), (cx, cy, float(spec["safe"])), pitch0=int(round(pitch)), roll=spec.get("roll", 0))
                steps.append(("상자 위로", [s + [last[5]] for s in sol]))
            except RuntimeError:
                pass
        else:
            steps.append(("그리퍼 열기", [start[:5] + [P.GRIP_OPEN]]))
        plan = P.with_orders(steps, start)
        bad = C.check_traj(plan, start)
        if bad:
            raise RuntimeError("놓친 자리에서 내려놓는 길이 위험함 (%s). 집게를 닫은 채 멈춥니다" % bad[0])
        C.run_plan(plan, start, run, lambda label, when: self.log("  - %s" % label) if when == "before" else None)
        run.drain()
        self.go_look()

    def _find_again(self, it, used_ids):
        """재관측한 items 에서 같은 물체를 찾는다: 같은 자리(30 mm) 우선, 없으면 같은 품목 중 아직 안 옮긴 가장 가까운 것."""
        same = [j for j in self.items if C.same_object(it, j)]
        if same:
            return same[0]
        # 같은 품목(base)을 찾되 같은 분류(cls)를 우선한다. 재검출에서는 뚜껑 확인(cap_look)을 하지 않아 뚜껑 없는 병이 "비타500" 으로 보일 수 있다 (2026-12-08)
        cand = [j for j in self.items if j["base"] == it["base"] and j.get("ok") and j.get("id") not in used_ids]
        if not cand:
            return None
        return min(cand, key=lambda j: (j["cls"] != it["cls"], math.hypot(j["xy"][0] - it["xy"][0], j["xy"][1] - it["xy"][1])))

    def execute(self, plan, phys, deadline):
        """계획의 step 순서대로 pick+place. 하나 끝날 때마다 재관측(verify). 실패하면 재관측 → 재시도 (최대 MAX_RETRIES)."""
        results = []
        used = set(o for o, _ in VL.pairs(plan) if o)       # 계획에 든 물체는 다른 물체의 재시도 후보가 되지 않는다
        temp_ids = set(s.get("object_id") for s in plan["steps"] if s.get("temp") and s.get("object_id"))
        fresh = False                                        # 이번 실행에서 다시 검출했는가 (첫 물체 집기 전 한 번)
        P = C.load_pick()
        temp_flags = [bool(s.get("temp")) for s in plan["steps"] if s["skill"] in ("pick", "go_home")]
        queue_ = [(o, b, t) for (o, b), t in zip(VL.pairs(plan), temp_flags)]
        deferred = set()
        hop_seen = {}                                        # 임시 물체를 칸으로 옮긴 횟수: 두 번째부터는 phys 의 '#hopN' (add_relocations). 자기 차례(temp 아님)는 oid 키
        while queue_:
            oid, box, is_temp = queue_.pop(0)
            if oid is None:
                self.go_look()
                results.append(dict(id=None, skill="go_home", result="ok"))
                continue
            if PL.parse_at(box):
                key = oid + "#back"
            elif is_temp:
                n = hop_seen.get(oid, 0)
                hop_seen[oid] = n + 1
                key = oid if n == 0 else "%s#hop%d" % (oid, n)
            else:
                key = oid
            spec, p, why = phys.get(key) or (None, None, "계획 없음")
            blind = False                                      # 화면 밖 바깥 자리에서 기억한 좌표로 집을 때 True: 집기 전 확인(재검출)을 하지 않는다
            if p == "lazy" and oid in self.moved:              # 치워 둔 물체: 기억한 자리 근처에서 찾고, 없으면(화면 밖) 기억한 좌표 그대로 (원래 자리의 관측 항목으로 돌아가지 않는다)
                X, Y = self.moved[oid]
                if self.mode == "execute" and any(abs(X - sx) < 1 and abs(Y - sy) < 1 for sx, sy in self.park_spots().values()):
                    # 바깥 자리에 둔 물체는 되돌리기 전에 그 자리를 카메라로 보고 실제 위치를 다시 잰다 (2026-12-08 사용자: 컵이 놓을 때 앞으로 더 나간다)
                    orig = next((o for o in self.scene_items if o.get("id") == oid), None)
                    if orig is not None:
                        import spot_look as SL
                        try:
                            got = SL.locate(self._need_run(), self.vision, orig.get("base") or orig["cls"], X, Y, float(orig.get("h") or 60),
                                            self.cfg, self.log, self.mode, self.tscale, self.speed)
                        except C.Stopped:
                            raise
                        except RuntimeError as e:
                            self.log("[주의] 치운 자리 확인 실패: %s" % e)
                            if not C.at_look(self._need_run().angles()):
                                raise
                            got = None
                        if got is not None:
                            X, Y = got[0], got[1]
                            self.moved[oid] = (X, Y)
                base = oid.rsplit("_", 1)[0]
                cand = [o for o in self.items if (o.get("base") or o.get("cls")) == base and o.get("mat") is not None
                        and math.hypot(o["mat"][0] - X, o["mat"][1] - Y) < 40]
                it = dict(min(cand, key=lambda o: math.hypot(o["mat"][0] - X, o["mat"][1] - Y)), id=oid) if cand else None
            else:
                it = self._item(oid)
            if p == "lazy":                                    # 임시로 치운 물체를 원래 자리로: 지금 자리에서 계획
                if it is None and oid in self.moved:         # 바깥 자리(PL·PR)는 화면 밖일 수 있다: 우리가 놓은 자리이므로 기억한 좌표로 집는다 (2026-12-08)
                    orig = next((o for o in self.scene_items if o.get("id") == oid), None)
                    if orig is not None:
                        from calib_bridge import mat_to_base
                        X, Y = self.moved[oid]
                        x, y = mat_to_base(X, Y)
                        it = dict(orig, mat=[X, Y], xy=(float(x), float(y)), ok=True, note="")
                        it["gp"] = P.grasp_point(float(x), float(y), it["spec"])
                        if it["gp"] is None:
                            it = None
                        else:
                            blind = True
                            self.log("[%s] 치운 자리 (X %.0f, Y %.0f) 가 화면에 없어 기억한 좌표로 집습니다" % (oid, X, Y))
                if it is None:
                    results.append(dict(id=oid, cls="?", name=oid, box=box, result="skip", why="치운 자리에서 보이지 않음", tries=0, mat=None))
                    self.log("[%s] 치운 자리에서 보이지 않아 되돌리지 못함" % oid)
                    continue
                why, spec, p = self.plan_pick(it, box, margin=self.PARK_MARGIN)
            if it is None:
                results.append(dict(id=oid, cls="?", name=oid, box=box, result="skip", why="장면에 없음", tries=0, mat=None))
                continue
            rec = dict(id=oid, row=key, cls=it["cls"], name=C.KO.get(it["cls"], it["cls"]), box=box, result=None, tries=0, mat=[round(v) for v in it["mat"]],
                       temp=bool(is_temp))                     # 단계의 temp 표시 그대로 (앞서 잠시 치워진 대상의 자기 차례는 temp 가 아니다, 2026-12-08)
            results.append(rec)
            if p is None:
                if p is None and key.endswith("#back") and "자리에" in (why or "") and key not in deferred \
                        and any(PL.parse_at(b2) for o2, b2, _ in queue_ if o2):
                    deferred.add(key)                         # 다른 임시 물체를 먼저 되돌린 뒤 다시 해 본다
                    results.pop()
                    queue_.append((oid, box, is_temp))
                    self.log("[%s] 되돌리기 자리가 막혀 뒤로 미룸: %s" % (oid, why))
                    continue
                rec.update(result="skip", why=why)
                self.log("[%s] 건너뜀: %s" % (oid, why))
                self.emit("row", rec)
                continue
            while True:
                left = deadline - time.time()
                if ENFORCE_BUDGET and left < PICK_ESTIMATE_S:
                    rec.update(result="skip", why="남은 시간 %.0f초로 부족" % left)
                    self.log("[%s] 남은 시간 %.0f초 - 시작하지 않음" % (oid, left))
                    break
                if self.stop.is_set():
                    raise C.Stopped("정지 요청")
                rec["tries"] += 1
                self.emit("row", rec)
                if rec["tries"] == 1 and spec is not None and spec.get("assumed_gone"):
                    gone_ok = set(r["id"] for r in results if r.get("result") == "ok" and r.get("box") in ("left", "right"))
                    if not set(spec["assumed_gone"]) <= gone_ok:
                        why2, spec2, p2 = self.plan_pick(it, box, log=False)
                        if why2 is not None:
                            rec.update(result="skip", why="앞 물체가 남아 있어 계획 실패: %s" % why2)
                            self.log("[%s] 건너뜀: %s" % (oid, rec["why"]))
                            self.emit("row", rec)
                            break
                        spec, p = spec2, p2
                        self.log("[%s] 앞 물체가 남아 있어 계획을 다시 세움" % oid)
                if rec["tries"] == 1 and any(self.slot_uses.get(box, [])):
                    # 앞 물체가 이 상자에 들어간 뒤라 자리·쌓인 높이가 바뀌었다: 놓기 높이(grip_plan.place_height)와 자리를 다시 정한다 (2026-12-07)
                    why2, spec2, p2 = self.plan_pick(it, box, log=False)
                    if why2 is not None:
                        self.log("[%s] 자리를 다시 정하지 못해 앞 계획대로: %s" % (oid, why2))
                    if why2 is None:
                        spec, p = spec2, p2
                        self.log("[%s] 상자 자리 다시 정함: %d번째 자리, 놓기 %.0f" % (oid, spec["slot"] + 1, spec["drop"]))
                if rec["tries"] == 1 and self.mode != "dry" and p != "lazy" and not blind:
                    # 집기 전 확인 (2026-12-08, 안내문 R6-1 복구 시험): 관측 뒤 물체가 다른 칸으로 옮겨졌을 수 있다. 첫 물체 앞에서는 다시 검출하고,
                    # 그 뒤 물체는 앞 물체 확인(verify) 때 검출한 items 를 쓴다. 원래 자리에 없으면 같은 품목을 다시 찾아 그 자리로 계획을 다시 세운다.
                    # (전에는 빈 자리를 집고 "원래 자리 비었음" 으로 성공 처리될 수 있었다)
                    if not fresh:
                        self.emit("stage", "%s: 집기 전 확인" % rec["name"])
                        self.items = self._carry_ids(self.detect())
                        fresh = True
                    if not any(C.same_object(it, j) for j in self.items):
                        again = self._find_again(it, used)
                        if again is None:
                            rec.update(result="skip", why="집기 전 확인: 작업대에 보이지 않음")
                            self.log("[%s] 집기 전 확인: (X %.0f, Y %.0f) 에 없고 같은 품목도 보이지 않아 건너뜀" % (oid, it["mat"][0], it["mat"][1]))
                            self.emit("row", rec)
                            break
                        self.log("[%s] 집기 전 확인: (X %.0f, Y %.0f) 에 없음 → 같은 품목이 (X %.0f, Y %.0f) 에 보여 그 자리로 다시 계획"
                                 % (oid, it["mat"][0], it["mat"][1], again["mat"][0], again["mat"][1]))
                        it = dict(again, id=oid)
                        why2, spec2, p2 = self.plan_pick(it, box)
                        if why2:
                            rec.update(result="skip", why="집기 전 확인 뒤 계획 실패: %s" % why2)
                            self.log("[%s] 건너뜀: %s" % (oid, rec["why"]))
                            self.emit("row", rec)
                            break
                        spec, p = spec2, p2
                        rec["mat"] = [round(v) for v in it["mat"]]
                rec["slot"], rec["drop"] = spec.get("slot"), spec["drop"]
                dropped = False
                try:
                    self.pick_place(it, spec, p, rec)
                except C.Stopped as e:
                    # 놓침 판정(집게가 쥔 직후 더 닫힘)은 정지가 아니라 재시도 사유로 본다: 관측 자세로 돌아가 다시 보고 같은 물체를 다시 집는다 (2026-12-07)
                    if "떨어뜨림" not in str(e) or self.stop.is_set() or rec["tries"] > MAX_RETRIES:
                        rec.update(result="fail", why="중단됨")
                        self.emit("row", rec)
                        raise
                    try:
                        self.recover_after_drop(oid, e, spec)
                    except (C.Stopped, RuntimeError) as e2:
                        rec.update(result="fail", why="놓친 뒤 복귀 실패: %s" % e2)
                        self.emit("row", rec)
                        raise
                    rec.update(result="fail", why="놓침 판정: %s" % e)
                    rec["dropped"] = rec.get("dropped", 0) + 1
                    self.emit("stage", "%s: 놓침 → 재관측" % rec["name"])
                    self.items = self._carry_ids(self.detect())
                    self.emit("row", rec)
                    dropped = True
                except RuntimeError:
                    rec.update(result="fail", why="중단됨")
                    self.emit("row", rec)
                    raise
                if not dropped:
                    self.emit("stage", "%s: 확인(재검출)" % rec["name"])
                    ok = self.verify(it, box, rec)
                    self.emit("row", rec)
                else:
                    ok = False
                if ok:
                    if box in self.counts:
                        self.counts[box] += 1
                        self.slot_uses[box][spec["slot"]] += 1
                        self.slot_heights[box][spec["slot"]] += float(it.get("h") or 0.0)
                    elif spec.get("target_mat") is not None:
                        if PL.parse_at(box):
                            self.moved.pop(oid, None)                   # 원래 자리로 돌아옴
                        elif oid in temp_ids:
                            self.moved[oid] = tuple(spec["target_mat"])   # 잠시 치운 물체만 기억: 되돌릴 때 _item 이 그 자리에서 찾는다
                        else:
                            self.moved.pop(oid, None)                   # 명령으로 칸에 옮긴 것은 다음 관측의 id 로 찾는다 (기억하면 사람이 옮겼을 때 못 찾음)
                    self.log("[%s] 확인: 자리 비었음 → %s (%.0f초)" % (oid, PL.dest_ko(box), rec.get("move_s", 0)))
                    break
                self.log("[%s] 확인 실패: %s" % (oid, rec.get("why")))
                if rec["tries"] > MAX_RETRIES or rec["tries"] > int(self.cfg.get("retries", 1)) + 1:
                    break
                again = self._find_again(it, used)
                if again is None:
                    rec["why"] = (rec.get("why") or "") + " / 재관측에서 보이지 않음"
                    break
                if not C.same_object(it, again):
                    self.log("[%s] 재관측: 같은 품목이 다른 자리 (X %.0f, Y %.0f) 에 보여 그 자리로 재시도" % (oid, again["mat"][0], again["mat"][1]))
                it = dict(again, id=oid)
                why, spec, p = self.plan_pick(it, box)
                if why:
                    rec["why"] = "재시도 계획 실패: %s" % why
                    break
                self.log("[%s] 재시도 %d" % (oid, rec["tries"]))
        return results

    # ------------------------------------------------------------ ⑥ REPORT
    @staticmethod
    def sentence(plan, results):
        if plan["status"] == "clarify":
            return "질문: " + plan["question"]
        if plan["status"] == "refuse":
            return "거부: " + plan["reason"]
        if plan["status"] == "info":
            return plan["report"]
        done, failed, temps = {}, [], []
        for r in results:
            if r.get("skill") == "go_home":
                continue
            if r.get("temp"):
                if r["result"] not in ("ok", "dry"):
                    failed.append("%s 되돌리기(%s)" % (r["name"], r.get("why") or "실패") if PL.parse_at(r["box"]) else "%s 치우기(%s)" % (r["name"], r.get("why") or "실패"))
                elif PL.parse_at(r["box"]):
                    temps.append(r["name"])
                continue
            if r["result"] in ("ok", "dry"):
                done.setdefault((r["name"], r["box"]), 0)
                done[(r["name"], r["box"])] += 1
            else:
                failed.append("%s(%s)" % (r["name"], r.get("why") or "실패"))
        parts = ["%s %d개를 %s에" % (n, k, PL.dest_ko(b)) if k > 1 else "%s %s에" % (PL.josa(n, "을", "를"), PL.dest_ko(b))
                 for (n, b), k in sorted(done.items())]
        s = (", ".join(parts) + " 옮겼습니다.") if parts else "옮긴 물체가 없습니다."
        if temps:
            s += " (%s 잠시 치웠다가 원래 자리로 되돌림)" % "·".join(temps)
        if failed:
            s += " 실패: " + ", ".join(failed) + "."
        return s

    def run_command(self, command, stereo=None, reobserve=True, history=None, rules_command=None):
        """명령 하나의 6단계. 결과 기록(dict)을 돌려주고 JSONL 에 남긴다. (= prepare 뒤 finish)"""
        rec, plan, phys = self.prepare(command, stereo, reobserve, history, rules_command)
        return self.finish(rec, plan, phys)

    def prepare(self, command, stereo=None, reobserve=True, history=None, rules_command=None):
        """①~③: 관측 → 계획 → 검증까지. 반환 (기록 dict, 계획, 물리 계획). 구동은 finish 가 한다(대화 화면은 그 사이에 사용자 확인을 받을 수 있다).
        history / rules_command 는 planner.plan 과 같다(대화의 앞 turn)."""
        t_all = time.time()
        rec = dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), mode=self.mode, command=command, objects=None, plan=None, errors=[], latency_s={},
                   stereo=None, result=None, sentence=None)
        rec["_t0"] = t_all                                   # 밑줄 항목은 저장하지 않는다
        rec["_history"], rec["_rules_command"] = history, rules_command
        self.stop.clear()
        banner("명령: %s" % command)
        plan, phys = None, {}
        try:
            t0 = time.time()
            if reobserve or self.scene is None:
                self.observe(stereo)
            rec["objects"] = self.scene["objects"]
            rec["stereo"] = None if self.hm is None else dict(valid=round(getattr(self.hm, "valid", 0), 3), out=getattr(self.hm, "out_dir", None))
            rec["latency_s"]["observe"] = round(time.time() - t0, 1)

            t0 = time.time()
            raw, info = self.plan(command, history=history, rules_command=rules_command)
            plan, err, phys = self.validate(raw, command)
            rec["plan_source"] = info["source"]
            if err and info["source"] == "rules":
                # 규칙 파서의 계획이 물리 검증(옆에 키 큰 물체, 닿지 않음 등)에 걸린 것: LLM 에 다시 물어도 물리는 달라지지 않는다.
                # 2026-12-07 실물에서 Ollama 재계획을 60초 기다린 끝에 같은 이유로 거부됐으므로 바로 거부한다.
                self.log("검증 실패: %s → 규칙 파서 계획이라 재계획 없이 거부" % err)
            elif err:
                rec["errors"].append(err)
                self.log("검증 실패: %s → 이유를 붙여 재계획 1회" % err)
                raw, info2 = self.plan(command, feedback=err, history=history, rules_command=rules_command)
                plan, err, phys = self.validate(raw, command)
            if err:
                rec["errors"].append(err)
                plan = {"status": "refuse", "steps": [], "reason": "계획을 검증하지 못했습니다: %s" % err,
                        "understanding": (raw or {}).get("understanding", "") if isinstance(raw, dict) else ""}
            rec["plan"] = plan
            rec["raw_plan"] = raw if isinstance(raw, dict) else None
            rec["latency_s"]["plan"] = round(time.time() - t0, 1)
            self.emit("plan", dict(plan, source=info["source"], scene=self.scene))
            self.log("계획(%s, %.1f초): %s" % (info["source"], rec["latency_s"]["plan"], json.dumps(plan, ensure_ascii=False)))
            if plan["status"] != "ok":
                rec["sentence"] = self.sentence(plan, [])
        except C.Stopped as e:
            rec["errors"].append("정지: %s" % e)
            rec["sentence"] = "정지: %s. 팔은 지금 위치에 있습니다." % e
            self.log("[정지] %s" % e)
            plan = None
        except RuntimeError as e:
            rec["errors"].append(str(e))
            rec["sentence"] = "중단: %s" % e
            self.log("[정지] %s. 팔은 지금 위치에 있습니다. 확인한 뒤 다시 연결하세요." % e)
            self.disconnect()
            plan = None
        finally:
            self.vision.live = True
        return rec, plan, phys

    def finish(self, rec, plan, phys):
        """④~⑥: prepare 의 계획이 ok 면 구동·확인하고 보고 문장·기록을 만든다. 시간 예산은 관측·계획에 쓴 시간을 뺀 나머지(확인을 기다린 시간은 빼지 않는다)."""
        spent = sum(v for k, v in rec["latency_s"].items() if k in ("observe", "plan"))
        deadline = time.time() + TIME_BUDGET_S - spent
        results = []
        if plan is not None and plan["status"] == "ok" and rec["sentence"] is None:
            self.stop.clear()
            try:
                t0 = time.time()
                results = self.execute(plan, phys, deadline)
                results += self.hidden_pass(rec, plan, results, deadline)
                rec["latency_s"]["execute"] = round(time.time() - t0, 1)
                rec["sentence"] = self.sentence(plan, results)
            except C.Stopped as e:
                rec["errors"].append("정지: %s" % e)
                rec["sentence"] = "정지: %s. 팔은 지금 위치에 있습니다." % e
                self.log("[정지] %s" % e)
            except RuntimeError as e:
                rec["errors"].append(str(e))
                rec["sentence"] = "중단: %s" % e
                self.log("[정지] %s. 팔은 지금 위치에 있습니다. 확인한 뒤 다시 연결하세요." % e)
                self.disconnect()
            finally:
                self.vision.live = True
        rec["result"] = results
        rec["latency_s"]["total"] = round(time.time() - rec.pop("_t0", time.time()), 1)
        rec = dict((k, v) for k, v in rec.items() if not k.startswith("_"))
        self.emit("done", rec)
        banner(rec["sentence"])
        self._save(rec)
        self.records.append(rec)
        return rec

    HIDDEN_ROUNDS = 2

    def hidden_pass(self, rec, plan, results, deadline):
        """실행이 끝난 뒤 다시 관측해, 처음 관측 때 다른 물체(키 큰 병·컵) 뒤에 가려 보이지 않던 물체가 새로 보이면 같은 명령을 그 물체들에만 적용해 이어서 처리한다
        (2026-12-08 실물: 비타500 뒤의 찌그러진 종이컵이 검출되지 않아 작업에서 빠졌다). 새 물체 = 처음 장면의 어느 물체와도 같은 자리·같은 품목이 아닌 것.
        최대 HIDDEN_ROUNDS 번. 명령이 새 물체에 해당하지 않으면(거부·질문) 그냥 끝낸다."""
        if self.mode == "dry" or plan is None or plan["status"] != "ok" or self.stop.is_set():
            return []
        if any(r.get("result") not in ("ok", "dry") for r in results if not r.get("temp") and r.get("skill") != "go_home"):
            return []                                        # 실패한 물체가 있으면 그 물체가 '새 물체' 로 다시 잡힐 수 있어 하지 않는다
        out, seen = [], list(self.scene_items)
        command, history, rules_command = rec["command"], rec.get("_history"), rec.get("_rules_command")
        for rnd in range(self.HIDDEN_ROUNDS):
            try:
                self.observe(stereo=False)
            except RuntimeError as e:
                self.log("[숨은 물체] 다시 관측 실패: %s" % e)
                break
            new = [it for it in self.scene_items if it.get("id") and it["cls"] not in ("obstacle",)
                   and not any(C.same_object(it, o) for o in seen if o.get("xy") is not None)]
            if not new:
                if rnd == 0:
                    self.log("[숨은 물체] 다시 관측: 새로 보인 물체 없음")
                break
            self.log("[숨은 물체] 다시 관측: 새로 보인 물체 %d개 (%s) → 같은 명령을 적용" % (len(new), ", ".join("%s %s" % (it["id"], C.KO.get(it["cls"], it["cls"])) for it in new)))
            seen += list(self.scene_items)
            full = self.scene
            ids = set(it["id"] for it in new)
            self.scene = dict(full, objects=[o for o in full["objects"] if o["id"] in ids])
            self.scene["summary"] = PL.summary(self.scene["objects"]) if hasattr(PL, "summary") else full.get("summary")
            try:
                raw, info = self.plan(command, history=history, rules_command=rules_command)
                plan2, err, phys2 = self.validate(raw, command)
            finally:
                self.scene = full
            if err or plan2 is None or plan2["status"] != "ok":
                self.log("[숨은 물체] 새 물체에는 명령이 해당하지 않음: %s" % (err or (plan2 or {}).get("reason") or (plan2 or {}).get("question") or (plan2 or {}).get("status")))
                break
            self.log("[숨은 물체] 계획(%s): %s" % (info["source"], json.dumps(plan2, ensure_ascii=False)))
            self.emit("plan", dict(plan2, source=info["source"], scene=self.scene))
            res2 = self.execute(plan2, phys2, deadline)
            out += res2
            if any(r.get("result") not in ("ok", "dry") for r in res2 if not r.get("temp")):
                break
        return out

    def cancel(self, rec, plan, why="사용자가 취소"):
        """prepare 뒤 구동하지 않기로 했을 때: 기록만 남긴다."""
        rec["errors"].append(why)
        rec["sentence"] = "취소: %s" % why
        return self.finish(rec, None, {})

    def _save(self, rec):
        try:
            os.makedirs(RUNS, exist_ok=True)
            with open(os.path.join(RUNS, time.strftime("agent_%Y%m%d.jsonl")), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except Exception as e:
            self.log("기록 저장 실패: %s" % e)


def banner(text):
    line = "=" * 70
    print("\n%s\n  %s\n%s\n" % (line, text, line), flush=True)


# ------------------------------------------------------------------ CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--execute", action="store_true", help="실제 팔을 움직인다 (없으면 가짜 팔)")
    p.add_argument("--sim", action="store_true", help="가상 장면 + 가짜 팔 (카메라·모델 없이)")
    p.add_argument("--command", default=None, help="명령 한 개를 실행하고 끝낸다 (없으면 입력 반복)")
    p.add_argument("--stereo", action="store_true", help="관측 때 스테레오 스캔으로 높이 맵을 만든다 (agent_config.json stereo.enabled 보다 우선)")
    p.add_argument("--no-stereo", action="store_true")
    p.add_argument("--no-llm", action="store_true", help="LLM 을 쓰지 않고 규칙 파서만")
    p.add_argument("--speed", type=float, default=30.0)
    p.add_argument("--model", default=None)
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--config", default=CONFIG_PATH)
    p.add_argument("--scene", default=None, help="--sim 장면: 이름 또는 이름:X:Y 를 쉼표로")
    p.add_argument("--sim-fast", type=float, default=4.0)
    p.add_argument("--confirm", action="store_true", help="대화에서 계획을 말한 뒤 '네' 를 받아야 움직인다 (agent_config.json chat.confirm)")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    if a.no_llm:
        cfg["llm"]["backend"] = "rules"
    mode = "execute" if a.execute else ("sim" if a.sim else "dry")
    C.load_pick(real_arm=a.execute)
    changed = C.apply_config(cfg)
    if changed:
        print("sort_config.json 으로 바꾼 값: " + ", ".join(changed))
    world = None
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
        camera.start()
        model = a.model or C.default_model()
        make_detector = lambda: C.YoloDetector(model)
        print("모델: %s" % model)
    stereo = True if a.stereo else (False if a.no_stereo else None)
    ag = Agent(cfg, mode, camera, make_detector, speed=a.speed, tscale=a.sim_fast, world=world)

    def on_sigint(sig, frame):
        print("\n정지 요청 (Ctrl+C)")
        ag.stop.set()
    signal.signal(signal.SIGINT, on_sigint)
    try:
        ag.start()
        if a.execute:
            ans = input("팔 아래와 매트 위를 비우고 떨어져 있습니까? 실제로 움직입니다. (y/N) ")
            if ans.strip().lower() != "y":
                print("취소")
                return 1
        if a.command:
            rec = ag.run_command(a.command, stereo)
            return 0 if not rec["errors"] else 2
        import chat as CH                                    # 대화형: 되묻기 → 답, 확인 모드(--confirm)
        cs = CH.ChatSession(ag, say=lambda role, text: print("[%s] %s" % ({"user": "나", "assistant": "로봇", "system": "알림"}.get(role, role), text), flush=True),
                            confirm=bool(a.confirm or (cfg.get("chat") or {}).get("confirm")))
        while True:
            try:
                cmd = input("\n메시지 (빈 줄이면 종료): ").strip()
            except EOFError:
                break
            if not cmd:
                break
            cs.handle(cmd, stereo)
        return 0
    finally:
        ag.close()
        if hasattr(camera, "shutdown"):
            camera.shutdown()
        if hasattr(camera, "join") and getattr(camera, "is_alive", lambda: False)():
            camera.join(3)


if __name__ == "__main__":
    sys.exit(main())
