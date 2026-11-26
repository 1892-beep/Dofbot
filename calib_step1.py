# calibration step 1: staged move to reference pose (1,2 -> 3,4 -> 5,6)
import time
import sys
from Arm_Lib import Arm_Device

Arm = Arm_Device()
time.sleep(0.1)

def read_all():
    out = {}
    for i in range(1, 7):
        out[i] = Arm.Arm_serial_servo_read(i)
        time.sleep(0.02)
    return out

before = read_all()
print("before:", before)
bad = [i for i, v in before.items() if v is None]
if bad:
    print("ABORT: no response from joints", bad, "- nothing was moved")
    sys.exit(1)

stages = [((1, 90), (2, 90)), ((3, 90), (4, 90)), ((5, 90), (6, 180))]
for stage in stages:
    for sid, ang in stage:
        Arm.Arm_serial_servo_write(sid, ang, 1500)
        time.sleep(0.02)
    time.sleep(2.0)
    print("stage", [s for s, _ in stage], "done:", read_all())

print("after:", read_all())
del Arm
