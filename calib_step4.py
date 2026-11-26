# calibration step 4: save current position as median offset for each servo id given
import sys
import time
from Arm_Lib import Arm_Device

ids = [int(a) for a in sys.argv[1:]]
Arm = Arm_Device()
time.sleep(0.1)

for sid in ids:
    pos = Arm.Arm_serial_servo_read(sid)
    time.sleep(0.02)
    Arm.Arm_serial_servo_write_offset_switch(sid)
    time.sleep(0.1)
    state = Arm.Arm_serial_servo_write_offset_state()
    print("servo", sid, "read_before_save", pos, "state", state)
    time.sleep(0.1)
del Arm
