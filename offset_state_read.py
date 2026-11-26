# read the board's last median-offset state (no offset write)
import time
from Arm_Lib import Arm_Device

Arm = Arm_Device()
time.sleep(0.1)
for _ in range(3):
    print("offset_state:", Arm.Arm_serial_servo_write_offset_state())
    time.sleep(0.1)
del Arm
