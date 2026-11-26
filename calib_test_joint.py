# single-joint tracking test: start(~90) -> target -> 90, slow, sampled
# usage: python3 calib_test_joint.py <id> <target>
import sys
import time
from Arm_Lib import Arm_Device

sid = int(sys.argv[1])
target = int(sys.argv[2])
Arm = Arm_Device()
time.sleep(0.1)
j = Arm.Arm_serial_servo_read(sid)
print("J%d start:" % sid, j)
if j is None or abs(j - 90) > 5 or abs(target - 90) > 10:
    print("ABORT: joint not near 90 or target too far, nothing sent")
    sys.exit(1)

def move_and_trace(t, ms):
    Arm.Arm_serial_servo_write(sid, t, ms)
    trace = []
    t0 = time.time()
    while time.time() - t0 < ms / 1000.0 + 1.0:
        time.sleep(0.25)
        trace.append(Arm.Arm_serial_servo_read(sid))
    print("cmd", t, "trace:", trace)

move_and_trace(target, 2000)
move_and_trace(90, 2000)

out = {}
for i in range(1, 7):
    out[i] = Arm.Arm_serial_servo_read(i)
    time.sleep(0.02)
print("final:", out)
del Arm
