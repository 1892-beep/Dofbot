# one write6 in a fresh process. args: six values, '-' = hold current reading
# usage: python3 pose6.py 90 90 - - - -
import sys
import time
from Arm_Lib import Arm_Device

args = sys.argv[1:]
if len(args) != 6:
    print("need 6 args")
    sys.exit(2)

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
if any(v is None for v in cur.values()):
    print("ABORT: unreadable joint, nothing sent")
    sys.exit(1)

tgt = []
for i, a in enumerate(args, start=1):
    t = cur[i] if a == "-" else int(a)
    if abs(t - cur[i]) > 15:
        print("ABORT: J%d change %d -> %d exceeds 15 deg, nothing sent" % (i, cur[i], t))
        sys.exit(1)
    tgt.append(t)
tgt[5] = min(tgt[5], 180)

Arm.Arm_serial_servo_write6(tgt[0], tgt[1], tgt[2], tgt[3], tgt[4], tgt[5], 2000)
time.sleep(2.5)
print("target:", tgt)
print("final:", read_all())
del Arm
