# calibration step 2: torque off (arm must be supported by hand)
import time
from Arm_Lib import Arm_Device

Arm = Arm_Device()
time.sleep(0.1)
Arm.Arm_serial_set_torque(0)
time.sleep(0.2)
print("torque off")
del Arm
