import sys
import time
from Arm_Lib import Arm_Device

# 사용법: python3 arm_pose.py a1 a2 a3 a4 a5 a6   ('-' = 현재 값 유지)
LIMITS = {1: (0, 180), 2: (0, 180), 3: (0, 180),
          4: (0, 180), 5: (0, 270), 6: (0, 180)}
MAX_STEP = 3
STEP_MS = 150


def read_all(arm):
    out = {}
    for s in range(1, 7):
        v = None
        for _ in range(3):
            v = arm.Arm_serial_servo_read(s)
            if v is not None:
                break
            time.sleep(0.05)
        out[s] = v
    return out


def main():
    args = sys.argv[1:]
    if len(args) != 6:
        sys.exit("각도 6개 필요 ('-' = 유지)")
    arm = Arm_Device()
    time.sleep(0.1)
    now = read_all(arm)
    print("current:", now)
    if None in now.values():
        sys.exit("읽지 못한 관절이 있어 중단")
    goal = {s: (now[s] if a == "-" else int(a)) for s, a in zip(range(1, 7), args)}
    for s, a in goal.items():
        lo, hi = LIMITS[s]
        if not lo <= a <= hi:
            sys.exit(f"관절 {s} 목표 {a}°가 범위 {lo}~{hi}° 밖")
    biggest = max(abs(goal[s] - now[s]) for s in goal)
    steps = max(1, -(-biggest // MAX_STEP))
    print("goal:   ", goal)
    print(f"plan: {steps} steps x {STEP_MS}ms")
    if input("Path checked? Type RUN to move: ") != "RUN":
        print("cancelled; no command sent.")
        return
    try:
        for i in range(1, steps + 1):
            a = [round(now[s] + (goal[s] - now[s]) * i / steps) for s in range(1, 7)]
            arm.Arm_serial_servo_write6(*a, STEP_MS)
            time.sleep(STEP_MS / 1000 + 0.02)
    except KeyboardInterrupt:
        print("\n중단됨; 현재 위치에서 정지.")
        return
    time.sleep(0.5)
    print("final:  ", read_all(arm))


if __name__ == "__main__":
    main()