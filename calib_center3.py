# torque on, then move servo 3 alone to 90 slowly; abort if J3 is far from 90
import sys
import time
from Arm_Lib import Arm_Device

Arm = Arm_Device()
time.sleep(0.1)
j3 = Arm.Arm_serial_servo_read(3)
print("J3 before:", j3)
if j3 is None or abs(j3 - 90) > 15:
    print("ABORT: J3 not near 90, nothing sent")
    sys.exit(1)

Arm.Arm_serial_set_torque(1)
time.sleep(0.2)
Arm.Arm_serial_servo_write(3, 90, 3000)
time.sleep(3.5)
out = {}
for i in range(1, 7):
    out[i] = Arm.Arm_serial_servo_read(i)
    time.sleep(0.02)
print("after:", out)
del Arm
