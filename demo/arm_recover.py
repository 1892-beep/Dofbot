#!/usr/bin/env python3
"""범위 밖에 있는 관절을 현재 위치에서 천천히 정상 범위로 되돌린다. Python 3.6 호환.

  python3 arm_recover.py --joint 3 --target 5             # 계획만 출력 (움직이지 않음)
  python3 arm_recover.py --joint 3 --target 5 --execute   # 실제 이동

stdout에는 JSON 결과만, 진행 로그는 stderr로 나간다.
종료 코드: 0 성공 / 1 동작 실패(걸림 포함) / 2 안전 검사로 거부 / 130 Ctrl+C
"""
import argparse
import sys
import time

from Arm_Lib import Arm_Device

from arm_demo import LIMITS, TOLERANCE, emit, log, near, read_joint

STEP = 2             # 한 스텝 이동량(도)
STEP_MS = 200        # 한 스텝 이동 시간(ms)
MAX_OUT = 90         # 범위 밖으로 이보다 멀면 값을 믿지 않고 거부(도)
MAX_LAG = 15         # 명령과 읽은 각도 차이가 이보다 크면 걸림으로 판단(도)
SETTLE = 0.5         # 도착 후 안정 대기(초)
GLIDE_EXTRA = 2.0    # 한 번 명령 방식에서 이동 시간 뒤 더 기다리는 시간(초)
MAX_GLIDE_SPEED = 10 # 한 번 명령 방식의 최대 속도(도/초)


def check(reading, target):
    """위치와 목표가 안전하면 None, 아니면 거부 이유를 돌려준다."""
    joint = reading["joint"]
    lo, hi = LIMITS[joint]
    if not lo <= target <= hi:
        return "목표 {}°가 범위 {}~{}° 밖".format(target, lo, hi)
    if reading["status"] in ("no_response", "i2c_error"):
        return "현재 위치를 모름 ({})".format(reading["status"])
    angle = reading["angle"]
    if angle < lo - MAX_OUT or angle > hi + MAX_OUT:
        return "읽은 값 {}°를 믿을 수 없음".format(angle)
    return None


def path(start, target):
    if start == target:
        return []
    step = STEP if target > start else -STEP
    return list(range(start + step, target, step)) + [target]


def walk(arm, joint, angles):
    """이동하며 매 스텝 각도를 확인한다. 걸리면 현재 위치를 유지시키고 멈춘다."""
    for commanded in angles:
        arm.Arm_serial_servo_write(joint, commanded, STEP_MS)
        time.sleep(STEP_MS / 1000 + 0.02)
        reading = read_joint(arm, joint)
        log("  cmd {:>4} read {}".format(commanded, reading["angle"]))
        if reading["angle"] is None:
            return {"stopped_at": commanded, "reason": "읽기 실패 ({})".format(reading["status"])}
        if abs(reading["angle"] - commanded) > MAX_LAG:
            arm.Arm_serial_servo_write(joint, reading["angle"], STEP_MS)
            return {"stopped_at": reading["angle"],
                    "reason": "걸림 의심: 명령 {}°, 실제 {}°".format(commanded, reading["angle"])}
    return None


def glide(arm, joint, target, move_ms):
    """범위 안 목표를 한 번만 보내고 도착할 때까지 각도를 기록한다.

    범위 밖 위치에서 쓰는 방식이다. 3번 관절이 범위 밖일 때 단일 명령
    (Arm_serial_servo_write)은 따르지 않았고 write6은 따랐으므로 write6을 쓴다.
    다른 관절에는 지금 읽은 각도를 그대로 보낸다.
    """
    angles = []
    for other in range(1, 7):
        current = read_joint(arm, other)
        if other != joint and current["status"] != "ok":
            return [], {"stopped_at": None,
                        "reason": "관절 {} 상태가 {}라 명령을 보내지 않음".format(other, current["status"])}
        angles.append(target if other == joint else current["angle"])
    arm.Arm_serial_servo_write6(*angles, move_ms)
    trace = []
    deadline = time.time() + move_ms / 1000 + GLIDE_EXTRA
    reading = read_joint(arm, joint)
    while time.time() < deadline:
        time.sleep(0.25)
        reading = read_joint(arm, joint)
        trace.append(reading["angle"])
        log("  read {} ({})".format(reading["angle"], reading["status"]))
    stopped = None
    if not (reading["status"] == "ok" and near(reading, target)):
        stopped = {"stopped_at": reading["angle"],
                   "reason": "시간 안에 도착하지 못함: 목표 {}°, 실제 {}°".format(target, reading["angle"])}
        if reading["status"] == "ok":
            # 힘을 계속 쓰지 않도록 현재 위치를 새 목표로 지정
            arm.Arm_serial_servo_write(joint, reading["angle"], STEP_MS)
    return trace, stopped


def main():
    parser = argparse.ArgumentParser(description="범위 밖 관절 복구")
    parser.add_argument("--joint", type=int, required=True, choices=sorted(LIMITS))
    parser.add_argument("--target", type=int, required=True, help="목표 각도(도)")
    parser.add_argument("--move-ms", type=int, default=6000, help="범위 밖에서 이동할 때 걸리는 시간(ms)")
    parser.add_argument("--execute", action="store_true", help="실제로 움직인다")
    args = parser.parse_args()

    arm = Arm_Device()
    time.sleep(0.1)

    reading = read_joint(arm, args.joint)
    result = {"command": "recover", "joint": args.joint, "target": args.target,
              "before": reading, "passed": False}
    refused = check(reading, args.target)
    if refused:
        result["refused"] = refused
        emit(result, 2)

    use_glide = reading["status"] == "out_of_range"
    angles = path(reading["angle"], args.target)
    if use_glide:
        speed = abs(args.target - reading["angle"]) / (args.move_ms / 1000)
        if speed > MAX_GLIDE_SPEED:
            result["refused"] = "속도 {:.1f}°/초가 제한 {}°/초를 넘음. --move-ms를 늘리세요.".format(
                speed, MAX_GLIDE_SPEED)
            emit(result, 2)
        result.update(mode="glide", seconds=round(args.move_ms / 1000, 1), speed=round(speed, 1))
    else:
        result.update(mode="steps", steps=len(angles),
                      seconds=round(len(angles) * (STEP_MS / 1000 + 0.02), 1))
    if not args.execute:
        result.update(dry_run=True, moved=False)
        del result["passed"]
        emit(result, 0)

    try:
        if use_glide:
            result["trace"], stopped = glide(arm, args.joint, args.target, args.move_ms)
        else:
            stopped = walk(arm, args.joint, angles)
    except KeyboardInterrupt:
        log("중단됨. 추가 명령 없음; 현재 위치에서 정지.")
        result.update(aborted=True, after=read_joint(arm, args.joint))
        emit(result, 130)
    time.sleep(SETTLE)

    after = read_joint(arm, args.joint)
    result["after"] = after
    if stopped:
        result.update(stopped)
        emit(result, 1)
    result["passed"] = after["status"] == "ok" and near(after, args.target)
    emit(result, 0 if result["passed"] else 1)


if __name__ == "__main__":
    main()