#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""가상 물체 집기·이동 궤적 반복 시연 (v2 구동 시험용, 카메라·YOLO 없음).

매트 좌표에 가상 물체를 두고 sort_ui 와 똑같은 계획(pick_yolo.plan_path: 관측 자세 -> 물체 위 -> 내려가기 -> 집기 ->
들어올리기 -> 상자 위 -> 상자 안 -> 놓기 -> 관측 자세)을 만들어 v2 TrajRunner(단계마다 이어서) 로 실행하고 반복한다.
물체가 실제로는 없으므로 집게는 빈 채로 닫혔다 열린다. 분류 로직·검출·자동 판정은 쓰지 않는다.

  python3 demo_traj.py                       # 가짜 팔로 계획·구동 흐름만 (팔 없음)
  python3 demo_traj.py --execute             # 실제 팔. 관측 자세에서 시작해야 한다 (아니면 먼저 관측 자세로 간다)
  python3 demo_traj.py --execute --cycles 0  # 멈출 때까지 반복 (Ctrl+C 로 정지: 읽은 위치에 멈춘다)
  python3 demo_traj.py --execute --objects wood_cube:0:215 paper_cup:40:200

안전: --execute 가 있어야 움직이고, 처음 움직이기 전에 확인을 받는다. hardware.lock 단독 점유, 속도 상한, 경로 검사(check_traj),
이동 중 어긋나면 정지, 정지 요청(Ctrl+C)은 TrajRunner 가 그대로 지킨다. 매트 위에 실제 물체·상자 벽이 궤적과 겹치지 않는지 사람이 본다.
"""
from __future__ import print_function
import argparse
import math
import signal
import sys
import threading
import time

import sort_core as C

DEFAULT_OBJECTS = ["wood_cube:0:215", "paper_cup:40:200", "pingpong_ball:-40:230"]


def parse_objects(items):
    """'이름:X:Y' (매트 mm) 목록 -> [(이름, X, Y)]"""
    out = []
    for s in items:
        parts = s.split(":")
        if len(parts) != 3:
            raise SystemExit("물체는 이름:X:Y 꼴로 적습니다 (예: wood_cube:0:215): %s" % s)
        out.append((parts[0], float(parts[1]), float(parts[2])))
    return out


def build_plans(objects, cfg, log):
    """가상 물체마다 (설명, spec, 계획). 닿지 않거나 경로 검사에 걸리면 뺀다. 상자 자리는 상자별로 돌아가며 쓴다."""
    P = C.load_pick()
    from calib_bridge import mat_to_base
    look = list(P.arm.LOOK) + [P.GRIP_OPEN]
    plans, used = [], {}
    for name, X, Y in objects:
        if name not in P.OBJ:
            log("[건너뜀] 모르는 물체 %s (쓸 수 있는 이름: %s)" % (name, ", ".join(sorted(P.OBJ))))
            continue
        spec = dict(P.OBJ[name])
        if P.BOX.get(spec["box"]) is None:
            log("[건너뜀] %s: %s 상자 좌표가 없음" % (name, spec["box"]))
            continue
        x, y = mat_to_base(X, Y)
        gp = P.grasp_point(x, y, spec)
        if gp is None:
            log("[건너뜀] %s 매트 (%.0f, %.0f): 팔이 닿지 않음 (반지름 %.0f mm)" % (name, X, Y, math.hypot(x, y)))
            continue
        slot = used.get(spec["box"], 0) % len(P.BOX_SLOTS)
        try:
            plan = P.with_orders(P.plan_path(x, y, spec, slot), look)
        except RuntimeError as e:
            log("[건너뜀] %s 매트 (%.0f, %.0f): %s" % (name, X, Y, e))
            continue
        bad = C.check_traj(plan, look)
        if bad:
            log("[건너뜀] %s 매트 (%.0f, %.0f): 경로 검사 실패 %s" % (name, X, Y, bad))
            continue
        used[spec["box"]] = slot + 1
        desc = "%s 매트 (X %.0f, Y %.0f) -> %s 상자 %d번째 자리 | 집는 점 %s, z %.1f, 서보5 %d, 서보6 %d, 이동 높이 %.0f, 놓기 %.0f" % (
            C.KO.get(name, name), X, Y, C.DEST_KO[spec["box"]], slot + 1, gp[2], spec["z"], 90 + spec["roll"], spec["close"],
            spec["safe"], spec["drop"])
        plans.append((desc, spec, plan))
    return plans


def main():
    p = argparse.ArgumentParser(description="가상 물체 집기·이동 궤적 반복 시연 (v2 TrajRunner)")
    p.add_argument("--execute", action="store_true", help="실제 팔을 움직인다 (없으면 가짜 팔)")
    p.add_argument("--objects", nargs="+", default=DEFAULT_OBJECTS, help="가상 물체 이름:매트X:매트Y (mm). 기본: %s" % " ".join(DEFAULT_OBJECTS))
    p.add_argument("--cycles", type=int, default=3, help="물체 목록을 반복할 횟수 (0 이면 Ctrl+C 까지)")
    p.add_argument("--speed", type=float, default=20.0, help="관절 속도 deg/s (상한 motion.max_speed)")
    p.add_argument("--step", action="store_true", help="한 관절씩(StepRunner, 이동 규칙의 기본 방식)")
    p.add_argument("--no-feel", action="store_true", help="집기를 막힐 때까지 닫기 대신 정한 각도로 한 번에 닫는다")
    p.add_argument("--rest", type=float, default=1.0, help="물체 사이에 쉬는 시간(초)")
    p.add_argument("--config", default=C.CONFIG_PATH)
    p.add_argument("--sim-fast", type=float, default=4.0, help="가짜 팔일 때 시간 단축 배율")
    a = p.parse_args()

    def log(text):
        print(time.strftime("%H:%M:%S  ") + text)
        sys.stdout.flush()

    cfg = C.load_config(a.config)
    C.load_pick(real_arm=a.execute)
    changed = C.apply_config(cfg)
    if changed:
        log("sort_config.json 으로 바꾼 값: " + ", ".join(changed))
    P = C.load_pick()
    plans = build_plans(parse_objects(a.objects), cfg, log)
    if not plans:
        sys.exit("실행할 계획이 없습니다.")
    for i, (desc, _, plan) in enumerate(plans):
        log("[%d] %s (경유점 %d개)" % (i + 1, desc, sum(len(r) for _, r in plan)))

    stop = threading.Event()
    tscale = 1.0 if a.execute else a.sim_fast
    factory = None if a.execute else C.fake_arm_factory(list(P.arm.LOOK) + [P.GRIP_OPEN])
    speed = min(C.SPEED_MAX, a.speed)
    if a.step:
        run = C.StepRunner(speed, log, stop, factory)
    else:
        run = C.TrajRunner(speed, log, stop, factory, tscale, cfg.get("motion"))
    check = P.check_path if a.step else C.check_traj

    def on_sigint(sig, frame):
        log("정지 요청 (Ctrl+C)")
        stop.set()
    signal.signal(signal.SIGINT, on_sigint)

    try:
        now = run.angles()
        log("팔 연결됨 (%s, %s). 1~6번 각도 %s" % ("실제 팔" if a.execute else "가짜 팔", "한 관절씩" if a.step else "단계마다 이어서(traj)", now))
        if not run.usable():
            sys.exit("위치를 모르는 관절이 있습니다. 움직이지 않습니다. servo_ui 로 확인하세요.")
        if a.execute:
            ans = input("팔 아래와 매트 위 궤적 범위를 비우고 떨어져 있습니까? 실제로 움직입니다. (y/N) ")
            if ans.strip().lower() != "y":
                sys.exit("취소")
        start, lplan = C.look_plan(run, check)
        if lplan is not None:
            log("현재 %s -> 관측 자세 (경유점 %d개)" % (start, sum(len(r) for _, r in lplan)))
            C.run_plan(lplan, start, run)
            time.sleep(0.5 / tscale)
            run.drain()
            if not C.at_look(run.angles()):
                raise RuntimeError("관측 자세에 도착하지 못함: %s" % run.angles())
        log("관측 자세: %s" % run.angles())

        cycle, done = 0, 0
        t_all = time.time()
        while a.cycles == 0 or cycle < a.cycles:
            cycle += 1
            log("=== %d번째 반복%s ===" % (cycle, "" if a.cycles == 0 else " / %d" % a.cycles))
            for i, (desc, spec, plan) in enumerate(plans):
                if stop.is_set():
                    raise C.Stopped("정지 요청")
                log("[%d] %s" % (i + 1, desc))
                now = [int(v) for v in run.angles()]
                if not C.at_look(now):
                    raise RuntimeError("관측 자세가 아님: %s" % now)
                run.set_speed(speed * spec.get("speed", 1.0))
                feel = None if a.no_feel else C.feel_for(spec, cfg.get("grip_feel"))
                t0 = time.time()

                def on_label(label, when):
                    if when == "before":
                        log("  - %s" % label.split(" (")[0])
                    elif label.startswith("집기"):
                        log("  집게 닫음: 서보6 목표 %d°, 읽은 값 %s°" % (spec["close"], run.angles()[5]))

                C.run_plan(plan, now, run, on_label, feel)
                run.drain()
                if not C.at_look(run.angles()):
                    raise RuntimeError("관측 자세로 돌아오지 못함: %s" % run.angles())
                done += 1
                log("  완료 %.1f초, 각도 %s" % (time.time() - t0, run.angles()))
                if a.rest > 0:
                    time.sleep(a.rest / tscale)
        log("끝. 반복 %d회, 궤적 %d개, %.0f초" % (cycle, done, time.time() - t_all))
    except C.Stopped as e:
        log("[정지] %s. 팔은 지금 위치에 있습니다: %s" % (e, run.angles()))
        sys.exit(2)
    except RuntimeError as e:
        log("[정지] %s. 팔은 지금 위치에 있습니다. 확인한 뒤 servo_ui 로 각도를 새로 읽으세요." % e)
        sys.exit(1)
    finally:
        run.close()


if __name__ == "__main__":
    main()
