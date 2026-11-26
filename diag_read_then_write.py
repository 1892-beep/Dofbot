# hypothesis test: a write to servo N right after reading servo N is ignored
# mode A: read J1 -> write J1 ; mode B: read J1 -> read J2 -> write J1
import sys
import time
from Arm_Lib import Arm_Device

mode = sys.argv[1]
target = int(sys.argv[2])
Arm = Arm_Device()
time.sleep(0.1)
j1 = Arm.Arm_serial_servo_read(1)
print("mode", mode, "J1 start:", j1)
if j1 is None or abs(j1 - 90) > 8 or abs(target - 90) > 10:
    print("ABORT: nothing sent")
    sys.exit(1)
if mode == "B":
    time.sleep(0.005)
    print("extra read J2:", Arm.Arm_serial_servo_read(2))
time.sleep(0.005)
Arm.Arm_serial_servo_write(1, target, 1500)
time.sleep(2.0)
# read J2 first, then J1, so the final read does not itself bias the next run
time.sleep(0.005)
Arm.Arm_serial_servo_read(2)
time.sleep(0.005)
print("J1 after:", Arm.Arm_serial_servo_read(1))
del Arm
