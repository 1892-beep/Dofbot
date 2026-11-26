# diagnostic A: explicit torque on
import time
from Arm_Lib import Arm_Device

Arm = Arm_Device()
time.sleep(0.1)
Arm.Arm_serial_set_torque(1)
time.sleep(0.3)
print("torque on sent")
del Arm
