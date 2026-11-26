# servo 3 tracking test: 90 -> 80 -> 90, slow, sampled
import sys
import time
from Arm_Lib import Arm_Device

Arm = Arm_Device()
time.sleep(0.1)
j3 = Arm.Arm_serial_servo_read(3)
print("J3 start:", j3)
if j3 is None or abs(j3 - 90) > 5:
    print("ABORT: J3 not near 90, nothing sent")
    sys.exit(1)

def move_and_trace(target, ms):
    Arm.Arm_serial_servo_write(3, target, ms)
    trace = []
    t0 = time.time()
    while time.time() - t0 < ms / 1000.0 + 1.0:
        time.sleep(0.25)
        trace.append(Arm.Arm_serial_servo_read(3))
    print("cmd", target, "trace:", trace)

move_and_trace(80, 2000)
move_and_trace(90, 2000)

out = {}
for i in range(1, 7):
    out[i] = Arm.Arm_serial_servo_read(i)
    time.sleep(0.02)
print("final:", out)
del Arm
