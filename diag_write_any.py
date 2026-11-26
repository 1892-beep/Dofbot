# diagnostic: Arm_serial_servo_write_any (reg 0x19) on J1 only: 90 -> target -> 90
import sys
import time
from Arm_Lib import Arm_Device

target = int(sys.argv[1])
Arm = Arm_Device()
time.sleep(0.1)
j1 = Arm.Arm_serial_servo_read(1)
print("J1 start:", j1)
if j1 is None or abs(j1 - 90) > 8 or abs(target - 90) > 10:
    print("ABORT: nothing sent")
    sys.exit(1)

def go(t):
    Arm.Arm_serial_servo_write_any(1, t, 2000)
    trace = []
    t0 = time.time()
    while time.time() - t0 < 3.0:
        time.sleep(0.25)
        trace.append(Arm.Arm_serial_servo_read(1))
    print("write_any J1 =", t, "trace:", trace)

go(target)
go(90)
del Arm
