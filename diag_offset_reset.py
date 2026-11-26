# diagnostic C: clear all median offsets (offset_switch(0)), read before/after
import time
from Arm_Lib import Arm_Device

Arm = Arm_Device()
time.sleep(0.1)

def read_all():
    out = {}
    for i in range(1, 7):
        v = None
        for _ in range(3):
            v = Arm.Arm_serial_servo_read(i)
            if v is not None:
                break
            time.sleep(0.05)
        out[i] = v
        time.sleep(0.02)
    return out

print("before reset:", read_all())
Arm.Arm_serial_servo_write_offset_switch(0)   # includes 0.5 s sleep
time.sleep(0.5)
print("reset state:", Arm.Arm_serial_servo_write_offset_state())
time.sleep(1.0)
print("after reset:", read_all())
del Arm
