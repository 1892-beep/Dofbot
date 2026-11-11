#!/usr/bin/env python3
"""로봇팔 구동 테스트 (LLM/사람 공용 CLI). Python 3.6 호환.

  python3 arm_demo.py status                        # 각도 읽기만 (움직이지 않음)
  python3 arm_demo.py test --joint 1 --delta 20     # 계획만 출력 (움직이지 않음)
  python3 arm_demo.py test --joint 1 --execute      # 실제 이동: 왕복 후 판정
  python3 arm_demo.py test --joint all --execute    # 전 관절 순차 테스트

stdout에는 JSON 결과만, 진행 로그는 stderr로 나간다.
종료 코드: 0 성공 / 1 동작 실패 / 2 안전 검사로 거부 / 130 Ctrl+C

--execute는 사람이 팔 주변을 확인한 뒤에만 붙인다. LLM 에이전트도 같은 규칙을 따른다.
"""
import argparse
import json
import sys
import time

from Arm_Lib import Arm_Device

LIMITS = {1: (0, 180), 2: (0, 180), 3: (0, 180),
          4: (0, 180), 5: (0, 270), 6: (0, 180)}
RAW_RANGE = {5: (380, 3700)}     # 나머지 관절은 DEFAULT_RAW
DEFAULT_RAW = (900, 3100)
INVERTED = (2, 3, 4)             # Arm_Lib과 같은 각도 반전
ORDER = [6, 5, 1, 4, 3, 2]       # 팔 끝의 작은 관절부터 (휘두름이 작은 순)

MARGIN = 5         # LIMITS 밖이라도 이만큼 이내면 실제로 갈 수 있는 자세로 본다(도).
                   # 서보는 Arm_Lib 환산 끝값(raw 900/3100)보다 조금 더 간다.
                   # 예: 3·4번이 raw 3131/3126(-3°/-2°)에서 정상 자세였음
MAX_DELTA = 45     # 한 번에 허용하는 최대 이동량(도)
FAR_OUT = 10       # 범위 밖으로 이만큼 넘으면 값을 믿지 않고 거부(도)
TOLERANCE = 3      # 읽은 각도와 목표의 허용 오차(도)
STEP = 2           # 한 스텝 이동량(도)
STEP_MS = 150      # 한 스텝 이동 시간(ms)
SETTLE = 0.5       # 이동 후 안정 대기(초)
READ_RETRY = 3


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def read_joint(arm, joint):
    """raw 값을 직접 읽는다.

    Arm_serial_servo_read는 응답 없음/I2C 오류/범위 밖을 모두 None으로 돌려주므로
    같은 프로토콜로 읽되 원인을 status로 구분한다.
    """
    result = {"joint": joint, "angle": None, "raw": None, "status": "no_response"}
    for _ in range(READ_RETRY):
        try:
            arm.bus.write_byte_data(arm.addr, joint + 0x30, 0)
            time.sleep(0.003)
            word = arm.bus.read_word_data(arm.addr, joint + 0x30)
        except OSError as exc:
            result.update(status="i2c_error", error=str(exc))
            time.sleep(0.05)
            continue
        if word == 0:
            result.update(status="no_response")
            time.sleep(0.05)
            continue
        raw = (word >> 8 & 0xff) | (word << 8 & 0xff00)
        raw_lo, raw_hi = RAW_RANGE.get(joint, DEFAULT_RAW)
        lo, hi = LIMITS[joint]
        angle = hi * (raw - raw_lo) / (raw_hi - raw_lo)
        if joint in INVERTED:
            angle = hi - angle
        angle = int(round(angle))
        result = {"joint": joint, "angle": angle, "raw": raw,
                  "status": "ok" if lo - MARGIN <= angle <= hi + MARGIN else "out_of_range"}
        break
    return result


def make_plan(reading, delta):
    """현재 위치에서 왕복 계획을 만든다. 불가능하면 refused에 이유를 넣는다."""
    joint = reading["joint"]
    lo, hi = LIMITS[joint]
    plan = {"joint": joint, "reading": reading, "start": None, "target": None,
            "flipped": False, "refused": None}
    status = reading["status"]
    if status in ("no_response", "i2c_error"):
        plan["refused"] = "현재 위치를 모름 ({}). 전원/케이블 확인".format(status)
        return plan
    start = reading["angle"]
    if status == "out_of_range":
        if start < lo - FAR_OUT or start > hi + FAR_OUT:
            plan["refused"] = "읽은 값 {}°를 믿을 수 없음 (범위 {}~{}°)".format(start, lo, hi)
            return plan
        start = min(max(start, lo), hi)
    target = start + delta
    if not lo <= target <= hi:
        target = start - delta
        plan["flipped"] = True
    if not lo <= target <= hi:
        plan["refused"] = "{}°에서 ±{}° 모두 범위 {}~{}° 밖".format(start, abs(delta), lo, hi)
        return plan
    plan.update(start=start, target=target)
    return plan


def walk(arm, joint, frm, to):
    """frm에서 to까지 STEP씩 천천히 이동한다."""
    step = STEP if to > frm else -STEP
    for angle in list(range(frm + step, to, step)) + [to]:
        arm.Arm_serial_servo_write(joint, angle, STEP_MS)
        time.sleep(STEP_MS / 1000 + 0.02)
    time.sleep(SETTLE)


def near(reading, angle):
    return reading["angle"] is not None and abs(reading["angle"] - angle) <= TOLERANCE


def run_plan(arm, plan):
    """왕복하며 목표 지점과 복귀 지점의 각도를 읽어 판정한다."""
    joint, start, target = plan["joint"], plan["start"], plan["target"]
    log("joint {}: {} -> {} -> {}".format(joint, start, target, start))
    walk(arm, joint, start, target)
    at_target = read_joint(arm, joint)
    walk(arm, joint, target, start)
    at_end = read_joint(arm, joint)
    moved = near(at_target, target)
    returned = near(at_end, start)
    log("  at target: {}, after return: {}".format(at_target["angle"], at_end["angle"]))
    return {"joint": joint, "start": start, "target": target,
            "at_target": at_target["angle"], "at_end": at_end["angle"],
            "moved": moved, "returned": returned, "passed": moved and returned}


def emit(result, code):
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(code)


def cmd_status(arm):
    joints = [read_joint(arm, j) for j in range(1, 7)]
    readable = all(r["status"] == "ok" for r in joints)
    emit({"command": "status", "all_ok": readable, "joints": joints}, 0)


def cmd_test(arm, args):
    if args.joint == "all":
        joints = ORDER
    else:
        joints = [int(args.joint)]
    if joints[0] not in LIMITS:
        emit({"command": "test", "error": "joint는 1~6 또는 all"}, 2)
    if not 0 < abs(args.delta) <= MAX_DELTA:
        emit({"command": "test", "error": "delta는 1~{}도".format(MAX_DELTA)}, 2)

    if not args.execute:
        plans = [make_plan(read_joint(arm, j), args.delta) for j in joints]
        code = 2 if any(p["refused"] for p in plans) else 0
        emit({"command": "test", "dry_run": True, "moved": False, "plans": plans}, code)

    results, refused = [], []
    try:
        for joint in joints:
            # 앞 관절이 움직였을 수 있으므로 매번 다시 읽는다
            plan = make_plan(read_joint(arm, joint), args.delta)
            if plan["refused"]:
                log("joint {}: 거부 - {}".format(joint, plan["refused"]))
                refused.append(plan)
                continue
            results.append(run_plan(arm, plan))
    except KeyboardInterrupt:
        log("중단됨. 추가 명령 없음; 현재 위치에서 정지.")
        emit({"command": "test", "dry_run": False, "aborted": True,
              "results": results, "refused": refused}, 130)

    passed = all(r["passed"] for r in results)
    code = 1 if not passed else (2 if refused else 0)
    emit({"command": "test", "dry_run": False, "passed": passed and not refused,
          "results": results, "refused": refused,
          "note": "각도 값은 서보 보고값이다. 실제 움직임은 눈으로 확인할 것."}, code)


def main():
    parser = argparse.ArgumentParser(description="Dofbot 로봇팔 구동 테스트")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("status", help="각도 읽기 (움직이지 않음)")
    test = sub.add_parser("test", help="관절 왕복 테스트 (기본은 계획만 출력)")
    test.add_argument("--joint", default="1", help="1~6 또는 all (기본 1)")
    test.add_argument("--delta", type=int, default=20, help="이동량(도), 범위를 넘으면 반대 방향 (기본 20)")
    test.add_argument("--execute", action="store_true", help="실제로 움직인다")
    args = parser.parse_args()
    if args.command is None:
        parser.print_help(sys.stderr)
        sys.exit(2)
    if args.command == "test" and args.joint != "all" and not args.joint.isdigit():
        parser.error("--joint는 1~6 또는 all")

    arm = Arm_Device()
    time.sleep(0.1)
    if args.command == "status":
        cmd_status(arm)
    else:
        cmd_test(arm, args)


if __name__ == "__main__":
    main()