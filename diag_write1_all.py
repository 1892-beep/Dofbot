# read IDs 1-6, send single write(1, target), trace all six joints; then write(1, 90)
import sys
import time
from Arm_Lib import Arm_Device

target = int(sys.argv[1]) if len(sys.argv) > 1 else 85
Arm = Arm_Device()
time.sleep(0.1)

def read_all():
    out = []
    for i in range(1, 7):
        out.append(Arm.Arm_serial_servo_read(i))
        time.sleep(0.005)
    return out

start = read_all()
print("IDs 1-6 start:", start)
if any(v is None for v in start) or abs(start[0] - 90) > 8 or abs(target - 90) > 10:
    print("ABORT: unreadable joint or J1 not near 90; nothing sent")
    sys.exit(1)

def go(t):
    Arm.Arm_serial_servo_write(1, int(t), 2000)
    rows = []
    t0 = time.time()
    while time.time() - t0 < 3.0:
        time.sleep(0.25)
        rows.append(read_all())
    print("write(1, %d):" % t)
    for r in rows:
        print("  ", r)
    moved = [i + 1 for i in range(6)
             if any(r[i] is not None and abs(r[i] - start[i]) >= 2 for r in rows)]
    print("  joints changed >=2 deg from start:", moved)

go(target)
go(90)
print("IDs 1-6 end:", read_all())
del Arm
