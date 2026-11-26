# Emergency hold: read current angles, write6 them back so servos stop where they are.
import sys, time, json
sys.path.insert(0, "/home/ubuntu/src/demo")
from Arm_Lib import Arm_Device
from arm_demo import read_joint

LIM = {1: 180, 2: 180, 3: 180, 4: 180, 5: 270, 6: 180}
arm = Arm_Device()
angles = {}
for j in range(1, 7):
    r = read_joint(arm, j)
    angles[j] = r["angle"]
missing = [j for j, a in angles.items() if a is None]
if missing:
    print(json.dumps({"held": False, "reason": "read failed", "joints": missing, "angles": angles}))
    sys.exit(1)
cmd = [max(0, min(LIM[j], angles[j])) for j in range(1, 7)]
arm.Arm_serial_servo_write6(*cmd, 300)
time.sleep(0.5)
after = {j: read_joint(arm, j)["angle"] for j in range(1, 7)}
print(json.dumps({"held": True, "command": cmd, "after": after}))
