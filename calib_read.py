# read-only: print all joint angles (no writes)
import time
from Arm_Lib import Arm_Device

Arm = Arm_Device()
time.sleep(0.1)
out = {}
for i in range(1, 7):
    out[i] = Arm.Arm_serial_servo_read(i)
    time.sleep(0.02)
print(out)
del Arm
