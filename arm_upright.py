"""로봇팔을 위로 곧게 세운다. 1~5번 90°, 6번(그리퍼)은 현재 값 유지.

이동 순서는 demo/arm_motion.py의 규칙(1,2번 -> 3,4번 -> 5,6번)을 따른다.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo"))

from Arm_Lib import Arm_Device

from arm_motion import ALL, check_goal, move_pose, plan_stages, read_all


def main():
    arm = Arm_Device()
    time.sleep(0.1)

    current = read_all(arm)
    print("current:", {j: current[j]["angle"] for j in ALL})
    gripper = current[6]["angle"]
    if gripper is None:
        sys.exit("6번 각도를 읽지 못해 움직이지 않음 ({})".format(current[6]["status"]))

    goal = {1: 90, 2: 90, 3: 90, 4: 90, 5: 90, 6: gripper}
    refused = check_goal(current, goal)
    if refused:
        sys.exit(refused)

    print("goal:   ", goal)
    for stage in plan_stages(current, goal):
        print("stage {}: {} -> {} ({}ms)".format(
            stage["joints"], stage["start"], stage["goal"], stage["ms"]))

    if input("Path checked? Type RUN to move: ") != "RUN":
        print("cancelled; no command sent.")
        return

    try:
        result, code = move_pose(arm, goal)
    except KeyboardInterrupt:
        print("\n중단됨. 추가 명령 없음.")
        sys.exit(130)

    print("final:  ", result.get("end"))
    if code != 0:
        sys.exit("이동 실패: {}".format(result.get("reason") or result.get("refused") or result.get("end")))
    print("done; 팔이 수직으로 섰는지 직접 확인하세요.")


if __name__ == "__main__":
    main()