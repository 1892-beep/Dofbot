# -*- coding: utf-8 -*-
import dofbot_arm as arm
import dofbot_kin as K
BASE_Y = 10.5                       # 1번 축이 매트 원점보다 앞에 있는 거리 (calib_bridge.BASE_IN_MAT)
TARGETS = [(180, 0), (200, 80), (150, 90)]

def plan(x, y, z):
    q, p = K.ik_search(x, y, z)
    if q is None:
        print("  IK 해 없음")
        return
    print("  계획 서보:", [round(v) for v in K.q_to_servo(q + [0])], "pitch", p)

arm.move_pose(arm.LOOK)
arm.gripper(180)        # 측정 기준 = 닫은 그리퍼 끝
for x, y in TARGETS:
    print("\n목표 (%d, %d)" % (x, y))
    plan(x, y, 80)
    input("  Enter: 80 mm 위로 이동")
    if not arm.move_xyz(x, y, 80):
        continue
    plan(x, y, 20)
    input("  Enter: 20 mm 높이로 내리기")
    arm.move_xyz(x, y, 20)
    print("  매트에서 확인할 위치: X = %.1f, Y = %.1f, 높이 20 mm" % (-y, x + BASE_Y))
    input("  측정 후 Enter: 다시 올리기")
    arm.move_xyz(x, y, 80)
arm.move_pose(arm.LOOK)
arm.gripper(arm.GRIP_CLOSE)          # 측정 기준 = 닫은 그리퍼 끝

print("\n거부 확인 (움직이지 않아야 함)")
for t in [(350, 0, 20), (50, 0, 20)]:
    print(t, "->", arm.move_xyz(*t))
