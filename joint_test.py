import time
from Arm_Lib import Arm_Device

SERVO = 1        # 1~6 중 테스트할 관절 번호
DELTA = 10       # 현재 각도에서 움직일 양(도)
MOVE_MS = 1500   # 이동에 걸리는 시간(ms), 클수록 느리고 안전

arm = Arm_Device()
time.sleep(0.1)

now = arm.Arm_serial_servo_read(SERVO)
print("servo", SERVO, "current angle:", now)
if now is None:
    raise SystemExit("각도를 읽지 못함. 제어보드 전원/연결 확인")

target = now + DELTA
print("plan:", now, "->", target, "->", now)
answer = input("Path checked? Type RUN to move: ")
if answer == "RUN":
    arm.Arm_serial_servo_write(SERVO, target, MOVE_MS)
    time.sleep(MOVE_MS / 1000 + 0.3)
    arm.Arm_serial_servo_write(SERVO, now, MOVE_MS)
    time.sleep(MOVE_MS / 1000 + 0.3)
    print("done; observe the actual joint.")
else:
    print("cancelled; no command sent.")
