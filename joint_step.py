import sys
import time
from Arm_Lib import Arm_Device

SERVO = 1        # 1~6 중 테스트할 관절 번호
DELTA = 10       # 총 이동량(도), 음수면 반대 방향
STEP = 2         # 한 번에 움직일 양(도)
STEP_MS = 300    # 한 스텝 이동 시간(ms)

LIMITS = {1: (0, 180), 2: (0, 180), 3: (0, 180),
          4: (0, 180), 5: (0, 270), 6: (0, 180)}


def move(arm, angle):
    arm.Arm_serial_servo_write(SERVO, angle, STEP_MS)
    time.sleep(STEP_MS / 1000 + 0.1)


def main():
    global SERVO, DELTA
    # 사용법: python3 joint_step.py [SERVO] [DELTA]
    if len(sys.argv) > 1:
        SERVO = int(sys.argv[1])
    if len(sys.argv) > 2:
        DELTA = int(sys.argv[2])
    if SERVO not in LIMITS:
        sys.exit(f"SERVO는 1~6이어야 함 (현재 {SERVO})")
    lo, hi = LIMITS[SERVO]

    arm = Arm_Device()
    time.sleep(0.1)

    start = arm.Arm_serial_servo_read(SERVO)
    print("servo", SERVO, "current angle:", start)
    if start is None:
        sys.exit("각도를 읽지 못함. 제어보드 전원/연결 확인")

    target = start + DELTA
    if not lo <= target <= hi:
        sys.exit(f"목표 {target}°가 범위 {lo}~{hi}°를 벗어남. DELTA를 줄이세요.")

    step = STEP if DELTA > 0 else -STEP
    path = list(range(start + step, target, step)) + [target]
    print(f"plan: {start} -> {target} -> {start}  ({STEP}° 단위, {len(path)}스텝씩)")

    if input("Path checked? Type RUN to move: ") != "RUN":
        print("cancelled; no command sent.")
        return

    try:
        for angle in path:
            print("  ->", angle)
            move(arm, angle)
        for angle in reversed([start] + path[:-1]):
            print("  <-", angle)
            move(arm, angle)
    except KeyboardInterrupt:
        print("\n중단됨. 추가 명령 없음; 현재 위치에서 정지.")
        return

    end = arm.Arm_serial_servo_read(SERVO)
    print(f"done; start {start}°, now {end}°. 실제 관절도 확인하세요.")


if __name__ == "__main__":
    main()