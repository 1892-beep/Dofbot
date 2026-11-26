import time
from Arm_Lib import Arm_Device

arm = Arm_Device()
time.sleep(0.1)

try:
	arm.Arm_RGB_set(32, 0, 0)
	time.sleep(2)
finally:
	arm.Arm_RGB_set(0, 0, 0)

print("LED API calls completed")