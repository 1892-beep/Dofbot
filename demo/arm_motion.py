#!/usr/bin/env python3
"""단계별 자세 이동. 규칙: 1,2번 -> 3,4번 -> 5,6번 순서로 움직인다. Python 3.6 호환.

  python3 arm_motion.py home                       # 계획만 출력 (움직이지 않음)
  python3 arm_motion.py upright --execute          # 실제 이동
  python3 arm_motion.py pose 90 90 90 90 90 -      # 각도 지정 ('-' = 현재 값 유지)

여러 관절을 움직이는 코드는 동시 write6 대신 이 모듈의 move_pose()를 쓴다.
stdout에는 JSON 결과만, 진행 로그는 stderr로 나간다.
종료 코드: 0 성공 / 1 동작 실패 / 2 안전 검사로 거부 / 130 Ctrl+C
"""
import argparse
import json
import os
import sys
import time

from Arm_Lib import Arm_Device

from arm_demo import LIMITS, MARGIN, TOLERANCE, emit, log, read_joint

STAGES = ((1, 2), (3, 4), (5, 6))
ALL = (1, 2, 3, 4, 5, 6)
SPEED = 5.0          # 단계별 기본 속도(도/초)
MAX_SPEED = 30.0     # --seconds로 지정해도 넘지 않는 속도(도/초)
SHORT_SETTLE = 0.3   # --seconds 사용 시 단계 후 대기(초)
MIN_MS = 1000        # 단계별 최소 이동 시간(ms)
MAX_LAG = 20         # 예상 위치와 이만큼 다르면 멈춘다(도)
MAX_OTHER = 5        # 움직이지 않는 관절이 이만큼 바뀌면 멈춘다(도)
SKIP = 1             # 이보다 작은 변화는 움직이지 않는다(도)
SETTLE = 1.5         # 단계 후 대기(초)
POLL = 0.5           # 각도 확인 주기(초)
HOME_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "home_pose.json")


def read_all(arm):
    return {j: read_joint(arm, j) for j in ALL}


def check_goal(current, goal, skip=()):
    """위치와 목표가 안전하면 None, 아니면 거부 이유를 돌려준다. skip 관절은 검사하지 않는다.

    목표는 하한 쪽으로 MARGIN까지 허용한다. 상한을 넘는 값은 Arm_Lib의 write6이
    명령 전체를 무시하므로 허용하지 않는다.
    """
    for j in ALL:
        if j in skip:
            continue
        lo, hi = LIMITS[j]
        if not lo - MARGIN <= goal[j] <= hi:
            return "관절 {} 목표 {}°가 범위 {}~{}° 밖".format(j, goal[j], lo - MARGIN, hi)
        if current[j]["angle"] is None:
            return "관절 {} 위치를 모름 ({})".format(j, current[j]["status"])
        if current[j]["angle"] > hi:
            return "관절 {}가 상한을 넘어 write6을 보낼 수 없음".format(j)
    return None


def plan_stages(current, goal, seconds=None, skip=()):
    """단계별 이동 계획. 변화가 없는 단계와 skip 관절은 건너뛴다.

    seconds를 주면 전체 시간을 단계별 이동량에 비례해 나눈다.
    """
    angles = {j: current[j]["angle"] for j in ALL}
    plan = []
    for stage in STAGES:
        moves = {j: goal[j] for j in stage
                 if j not in skip and abs(goal[j] - angles[j]) > SKIP}
        if not moves:
            continue
        biggest = max(abs(goal[j] - angles[j]) for j in moves)
        plan.append({"joints": sorted(moves), "start": {j: angles[j] for j in moves},
                     "goal": moves, "biggest": biggest,
                     "ms": max(MIN_MS, int(biggest / SPEED * 1000)), "settle": SETTLE})
        angles.update(moves)
    if seconds is not None and plan:
        moving = seconds - SHORT_SETTLE * len(plan)
        total = sum(s["biggest"] for s in plan)
        for stage in plan:
            stage["ms"] = max(MIN_MS, int(moving * stage["biggest"] / total * 1000))
            stage["settle"] = SHORT_SETTLE
    return plan


def fastest(plan):
    """계획에서 가장 빠른 단계의 속도(도/초)."""
    return max((s["biggest"] / (s["ms"] / 1000) for s in plan), default=0.0)


def hold(arm, angles, joints, skip, ms=500):
    """지정 관절을 현재 위치에 멈춘다. skip이 있으면 단일 명령만 쓴다."""
    if skip:
        for j in joints:
            arm.Arm_serial_servo_write(j, angles[j], ms)
            time.sleep(0.01)
    else:
        arm.Arm_serial_servo_write6(*[angles[j] for j in ALL], ms)


def run_stage(arm, stage, skip=()):
    """한 단계를 실행한다. 멈춰야 하면 이유를 돌려준다.

    skip이 비어 있으면 write6으로 보낸다. skip이 있으면 skip 관절에 명령이 가지 않도록
    이 단계 관절에만 단일 명령(Arm_serial_servo_write)을 보낸다.
    """
    known = [j for j in ALL if j not in skip]
    before = read_all(arm)
    base = {j: before[j]["angle"] for j in ALL}
    if any(base[j] is None for j in known):
        return "읽지 못한 관절이 있어 명령을 보내지 않음"
    log("stage {}: {} ({}ms)".format(stage["joints"], stage["goal"], stage["ms"]))
    if skip:
        for j in stage["joints"]:
            arm.Arm_serial_servo_write(j, stage["goal"][j], stage["ms"])
            time.sleep(0.01)
    else:
        command = dict(base)
        command.update(stage["goal"])
        arm.Arm_serial_servo_write6(*[command[j] for j in ALL], stage["ms"])
    started = time.time()
    duration = stage["ms"] / 1000
    while time.time() - started < duration + stage["settle"]:
        time.sleep(POLL)
        now = read_all(arm)
        angles = {j: now[j]["angle"] for j in ALL}
        log("  {:5.1f}s {}".format(time.time() - started, [angles[j] for j in ALL]))
        frac = min(1.0, (time.time() - started) / duration)
        reason = None
        for j in known:
            if angles[j] is None:
                reason = "관절 {} 읽기 실패".format(j)
            elif j in stage["goal"]:
                want = base[j] + (stage["goal"][j] - base[j]) * frac
                if abs(angles[j] - want) > MAX_LAG:
                    reason = "관절 {}: 예상 {:.0f}°, 실제 {}°".format(j, want, angles[j])
            elif abs(angles[j] - base[j]) > MAX_OTHER:
                reason = "명령하지 않은 관절 {} 변화: {}° -> {}°".format(j, base[j], angles[j])
            if reason:
                break
        if reason:
            if all(angles[j] is not None for j in known):
                hold(arm, angles, stage["joints"], skip)
            return reason
    return None


def move_pose(arm, goal, seconds=None, skip=()):
    """goal = {관절: 각도}. 1,2 -> 3,4 -> 5,6 순서로 이동하고 결과를 돌려준다.

    skip 관절은 명령도 검사도 하지 않는다(응답하지 않는 관절을 그대로 둘 때).
    """
    skip = tuple(skip)
    goal = {j: a for j, a in goal.items() if j not in skip}
    known = [j for j in ALL if j not in skip]
    current = read_all(arm)
    result = {"start": {j: current[j]["angle"] for j in ALL}, "goal": goal,
              "skip": list(skip), "passed": False}
    refused = check_goal(current, goal, skip)
    plan = [] if refused else plan_stages(current, goal, seconds, skip)
    if not refused and fastest(plan) > MAX_SPEED:
        refused = "속도 {:.1f}°/초가 제한 {}°/초를 넘음. 시간을 늘리세요.".format(fastest(plan), MAX_SPEED)
    if refused:
        result["refused"] = refused
        return result, 2
    started = time.time()
    for stage in plan:
        stopped = run_stage(arm, stage, skip)
        if stopped:
            result.update(stopped_stage=stage["joints"], reason=stopped,
                          end={j: read_joint(arm, j)["angle"] for j in ALL})
            return result, 1
    end = read_all(arm)
    result["seconds"] = round(time.time() - started, 1)
    result["end"] = {j: end[j]["angle"] for j in ALL}
    result["passed"] = all(end[j]["status"] == "ok" and
                           abs(end[j]["angle"] - goal[j]) <= TOLERANCE for j in known)
    return result, 0 if result["passed"] else 1


def resolve_goal(args, current):
    def keep(values):
        return {j: (current[j]["angle"] if v == "-" else int(v)) for j, v in zip(ALL, values)}
    if args.target == "upright":
        return keep(["90"] * 5 + ["-"])
    if args.target == "home":
        with open(HOME_FILE) as f:
            return {int(k): v for k, v in json.load(f)["pose"].items()}
    if len(args.angles) != 6:
        raise SystemExit("pose에는 각도 6개가 필요함 ('-' = 유지)")
    return keep(args.angles)


def main():
    parser = argparse.ArgumentParser(description="단계별 자세 이동 (1,2 -> 3,4 -> 5,6)")
    parser.add_argument("target", choices=("home", "upright", "pose"))
    parser.add_argument("angles", nargs="*", help="pose일 때 각도 6개")
    parser.add_argument("--seconds", type=float, help="전체 이동 시간(초). 없으면 약 5°/초")
    parser.add_argument("--skip", type=int, nargs="+", default=[], choices=ALL, metavar="J",
                        help="명령하지 않고 그대로 둘 관절(예: --skip 6). 단일 명령으로 이동한다")
    parser.add_argument("--execute", action="store_true", help="실제로 움직인다")
    args = parser.parse_args()
    skip = tuple(args.skip)

    arm = Arm_Device()
    time.sleep(0.1)
    current = read_all(arm)
    if args.target == "pose" and skip:
        args.angles = [("-" if j in skip else v) for j, v in zip(ALL, args.angles)]
    goal = {j: a for j, a in resolve_goal(args, current).items() if j not in skip}

    if not args.execute:
        refused = check_goal(current, goal, skip)
        plan = [] if refused else plan_stages(current, goal, args.seconds, skip)
        if not refused and fastest(plan) > MAX_SPEED:
            refused = "속도 {:.1f}°/초가 제한 {}°/초를 넘음. 시간을 늘리세요.".format(fastest(plan), MAX_SPEED)
        emit({"dry_run": True, "moved": False, "start": {j: current[j]["angle"] for j in ALL},
              "goal": goal, "skip": list(skip), "refused": refused, "stages": plan},
             2 if refused else 0)
    try:
        result, code = move_pose(arm, goal, args.seconds, skip)
    except KeyboardInterrupt:
        log("중단됨. 추가 명령 없음.")
        emit({"aborted": True, "end": {j: read_joint(arm, j)["angle"] for j in ALL}}, 130)
    emit(result, code)


if __name__ == "__main__":
    main()