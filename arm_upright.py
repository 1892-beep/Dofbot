import sys
import time
from Arm_Lib import Arm_Device

# 수직으로 위로 뻗은 자세: 1~5번 90°, 6번(그리퍼)은 현재 값 유지
TARGET = {1: 90, 2: 90, 3: 90, 4: 90, 5: 90}
LIMITS = {1: (0, 180), 2: (0, 180), 3: (0, 180),
          4: (0, 180), 5: (0, 270), 6: (0, 180)}
MAX_STEP = 3      # 한 스텝에서 한 관절이 움직이는 최대 각도(도)
STEP_MS = 150     # 한 스텝 이동 시간(ms)
READ_RETRY = 3
FORCE_MS = 3000   # 위치를 모르는 관절을 직접 보낼 때 이동 시간(ms)


def read_all(arm):
    angles = {}
    for s in range(1, 7):
        val = None
        for _ in range(READ_RETRY):
            val = arm.Arm_serial_servo_read(s)
            if val is not None:
                break
            time.sleep(0.05)
        angles[s] = val
    return angles


def main():
    arm = Arm_Device()
    time.sleep(0.1)

    now = read_all(arm)
    print("current:", now)
    missing = [s for s, v in now.items() if v is None]
    force = "--force" in sys.argv
    if missing and not force:
        sys.exit(f"관절 {missing} 각도를 읽지 못함. 위치를 모르는 상태로는 움직이지 않음. "
                 "서보 전원/케이블 확인 후 다시 실행. (강제: --force)")
    if any(s not in TARGET for s in missing):
        sys.exit(f"관절 {missing} 중 목표가 없는 관절이 있어 강제 실행 불가")
    if missing:
        print(f"WARNING: 관절 {missing} 위치 모름 -> {FORCE_MS}ms에 걸쳐 직접 90°로 보냄")

    goal = dict(now)
    goal.update(TARGET)
    for s in missing:
        now[s] = goal[s]  # 보간 대상에서 제외(직접 이동)
    for s, a in goal.items():
        lo, hi = LIMITS[s]
        if not lo <= a <= hi:
            sys.exit(f"관절 {s} 목표 {a}°가 범위 {lo}~{hi}° 밖")

    biggest = max(abs(goal[s] - now[s]) for s in goal)
    steps = max(1, -(-biggest // MAX_STEP))
    print("goal:   ", goal)
    print(f"plan: {steps} steps x {STEP_MS}ms (최대 변화 {biggest}°)")

    if input("Path checked? Type RUN to move: ") != "RUN":
        print("cancelled; no command sent.")
        return

    try:
        for s in missing:
            print(f"  joint {s} -> {goal[s]}° ({FORCE_MS}ms)")
            arm.Arm_serial_servo_write(s, goal[s], FORCE_MS)
            time.sleep(FORCE_MS / 1000 + 0.3)
        for i in range(1, steps + 1):
            a = [round(now[s] + (goal[s] - now[s]) * i / steps) for s in range(1, 7)]
            arm.Arm_serial_servo_write6(*a, STEP_MS)
            time.sleep(STEP_MS / 1000 + 0.02)
    except KeyboardInterrupt:
        print("\n중단됨. 추가 명령 없음; 현재 위치에서 정지.")
        return

    time.sleep(0.5)
    print("final:  ", read_all(arm))
    print("done; 팔이 수직으로 섰는지 직접 확인하세요.")


if __name__ == "__main__":
    main()