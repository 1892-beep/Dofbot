# diagnostic B2: single write6 in a fresh process; hold J2-J6, set J1 to argv[1]
import sys
import time
from Arm_Lib import Arm_Device

j1 = int(sys.argv[1])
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

cur = read_all()
print("start:", cur)
if any(v is None for v in cur.values()) or any(abs(cur[i] - 90) > 8 for i in range(1, 6)) or abs(j1 - 90) > 10:
    print("ABORT: unreadable joint, J1-5 not near 90, or target too far; nothing sent")
    sys.exit(1)
Arm.Arm_serial_servo_write6(j1, cur[2], cur[3], cur[4], cur[5], min(cur[6], 178), 2000)
trace = []
t0 = time.time()
while time.time() - t0 < 3.0:
    time.sleep(0.25)
    trace.append(Arm.Arm_serial_servo_read(1))
print("write6 J1 =", j1, "trace:", trace)
print("final:", read_all())
del Arm
