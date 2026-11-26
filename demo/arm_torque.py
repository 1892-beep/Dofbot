#!/usr/bin/env python3
"""토크 끄기/켜기와 현재 자세를 기본 자세로 저장. Python 3.6 호환.

  python3 arm_torque.py off                            # 읽기만 (아무것도 보내지 않음)
  python3 arm_torque.py off --execute                  # 모든 관절 힘이 풀림. 팔을 받친 뒤 실행
  python3 arm_torque.py on --skip 6 --execute          # 현재 각도를 먼저 지정한 뒤 토크를 켬
  python3 arm_torque.py save-home --skip 6             # 저장할 값만 출력
  python3 arm_torque.py save-home --skip 6 --execute   # demo/home_pose.json에 저장

토크는 관절별이 아니라 전체에 걸린다(레지스터 0x1A).
--skip 관절에는 명령을 보내지 않고, save-home에서는 이전 기본 자세 값을 유지한다.
stdout에는 JSON 결과만, 진행 로그는 stderr로 나간다.
종료 코드: 0 성공 / 1 동작 실패 / 2 안전 검사로 거부
"""
import argparse
import json
import time

from Arm_Lib import Arm_Device

from arm_demo import emit, log
from arm_motion import ALL, HOME_FILE, read_all

TORQUE_REG = 0x1A
HOLD_MS = 500      # 토크를 켜기 전 현재 위치를 지정할 때의 이동 시간(ms)
SETTLE = 1.0       # 토크를 켠 뒤 대기(초)
MAX_JUMP = 3       # 토크를 켠 뒤 이보다 많이 바뀌면 실패로 본다(도)


def set_torque(arm, on):
    """Arm_serial_set_torque는 I2C 오류를 삼키므로 직접 써서 오류를 드러낸다."""
    arm.bus.write_byte_data(arm.addr, TORQUE_REG, 1 if on else 0)


def main():
    parser = argparse.ArgumentParser(description="토크 끄기/켜기, 기본 자세 저장")
    parser.add_argument("action", choices=("off", "on", "save-home"))
    parser.add_argument("--skip", type=int, nargs="+", default=[], choices=ALL, metavar="J",
                        help="명령하지 않을 관절(예: --skip 6)")
    parser.add_argument("--execute", action="store_true", help="실제로 보내거나 저장한다")
    args = parser.parse_args()
    skip = tuple(args.skip)
    known = [j for j in ALL if j not in skip]

    arm = Arm_Device()
    time.sleep(0.1)
    current = read_all(arm)
    angles = {j: current[j]["angle"] for j in ALL}
    result = {"action": args.action, "skip": list(skip), "angles": angles,
              "status": {j: current[j]["status"] for j in ALL}}

    if args.action == "off":
        if not args.execute:
            result.update(dry_run=True, note="모든 관절의 힘이 풀린다. 팔을 받친 뒤 --execute")
            emit(result, 0)
        set_torque(arm, False)
        log("torque off")
        result["torque"] = "off"
        emit(result, 0)

    bad = {j: current[j]["status"] for j in known if current[j]["status"] != "ok"}
    if bad:
        result["refused"] = "읽지 못했거나 범위 밖인 관절: {}".format(bad)
        emit(result, 2)

    if args.action == "on":
        if not args.execute:
            result.update(dry_run=True, note="현재 각도를 지정한 뒤 토크를 켠다")
            emit(result, 0)
        if skip:
            for j in known:
                arm.Arm_serial_servo_write(j, angles[j], HOLD_MS)
                time.sleep(0.01)
        else:
            arm.Arm_serial_servo_write6(*[angles[j] for j in ALL], HOLD_MS)
        time.sleep(0.1)
        set_torque(arm, True)
        log("torque on")
        time.sleep(SETTLE)
        after = read_all(arm)
        result["after"] = {j: after[j]["angle"] for j in ALL}
        result["drift"] = {j: after[j]["angle"] - angles[j] for j in known
                           if after[j]["angle"] is not None}
        result["torque"] = "on"
        result["passed"] = (all(after[j]["status"] == "ok" for j in known) and
                            all(abs(d) <= MAX_JUMP for d in result["drift"].values()))
        emit(result, 0 if result["passed"] else 1)

    # save-home
    with open(HOME_FILE) as f:
        old = json.load(f)
    pose = {str(j): (old["pose"][str(j)] if j in skip else angles[j]) for j in ALL}
    new = {"pose": pose, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    if skip:
        new["kept_from_previous"] = list(skip)
    result.update(old=old["pose"], new=pose)
    if not args.execute:
        result["dry_run"] = True
        emit(result, 0)
    with open(HOME_FILE, "w") as f:
        json.dump(new, f, indent=2)
        f.write("\n")
    result["saved"] = HOME_FILE
    emit(result, 0)


if __name__ == "__main__":
    main()
