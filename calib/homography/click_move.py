# -*- coding: utf-8 -*-
"""영상에서 클릭한 곳으로 그리퍼를 보낸다 (실습 C-2 터치 테스트)

왼쪽 클릭: 목표 지정 -> 로봇 좌표와 매트 좌표 출력
g: 목표 위 APPROACH mm 로 간 뒤 Z_TOUCH mm 까지 수직으로 내려가 멈춤 -> 터미널에서 Enter -> 올라가서 관측 자세로
p: 집기 (pick),   q: 종료
모터가 움직이기 전에 반드시 사람이 화면의 좌표를 확인한다.
"""
import numpy as np
import cv2
import dofbot_arm as arm
from calib_bridge import pix2base, BASE_IN_MAT   # calib_all 보정값 사용 (렌즈 왜곡 + 높이 보정 + 좌표축·원점 변환)

H = None              # calib_bridge 는 H 를 쓰지 않는다
CAM = None            # 높이 보정은 calib_bridge 가 보정된 카메라 자세로 처리
OBJ_H = 0.0           # 클릭한 점의 높이 (mm). 매트 위 표적이면 0
APPROACH = 60.0       # 먼저 갈 높이 (mm). 관측 자세에서 바로 낮게 가면 경로가 휘어 바닥에 부딪친다
Z_TOUCH = 20.0        # 터치 테스트 높이 (mm). 부딪치지 않는 것을 확인한 뒤 줄일 것
GRIP_TOUCH = 180      # 측정 기준 = 닫은 그리퍼 끝 (L4 를 잰 상태와 같은 각도)
target = [None]


def to_mat(x, y):
    """로봇 좌표 -> 매트 눈금 좌표 (X 오른쪽, Y 정면)."""
    return BASE_IN_MAT[0] - y, BASE_IN_MAT[1] + x


def on_mouse(ev, u, v, flags, param):
    if ev == cv2.EVENT_LBUTTONDOWN:
        x, y = pix2base(H, u, v, OBJ_H, CAM)
        target[0] = (u, v, x, y)
        mx, my = to_mat(x, y)
        print("pixel (%d, %d) -> 로봇 (%.0f, %.0f) mm  |  매트 눈금 (X %.0f, Y %.0f) mm" % (u, v, x, y, mx, my))


def touch(x, y):
    if not arm.move_xyz(x, y, APPROACH):
        return
    if not arm.move_xyz(x, y, Z_TOUCH):
        arm.move_xyz(x, y, APPROACH)
        return
    mx, my = to_mat(x, y)
    print("  도착: 로봇 (%.0f, %.0f, %.0f)  ->  매트 눈금 (X %.1f, Y %.1f) 위 %.0f mm 에 그리퍼 끝이 있어야 함"
          % (x, y, Z_TOUCH, mx, my, Z_TOUCH))
    try:
        input("  어긋난 거리(X, Y)와 높이를 잰 뒤 터미널에서 Enter ")
    except EOFError:
        pass
    arm.move_xyz(x, y, APPROACH)                  # 수직으로 올라간 뒤 복귀


def main():
    arm.move_pose(arm.LOOK)
    arm.gripper(GRIP_TOUCH)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cv2.namedWindow("click")
    cv2.setMouseCallback("click", on_mouse)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if target[0]:
            u, v, x, y = target[0]
            mx, my = to_mat(x, y)
            cv2.drawMarker(img, (u, v), (40, 90, 240), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(img, "robot (%.0f, %.0f)" % (x, y), (u + 10, v - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 90, 240), 1)
            cv2.putText(img, "mat X %.0f Y %.0f" % (mx, my), (u + 10, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 160, 40), 1)
        cv2.imshow("click", img)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if target[0] and key in (ord("g"), ord("p")):
            cap.release()                         # 팔이 움직이는 동안 카메라를 잠시 놓는다
            _, _, x, y = target[0]
            if key == ord("g"):
                touch(x, y)
            else:
                arm.pick(x, y, 20)
                arm.gripper(GRIP_TOUCH)
            arm.move_pose(arm.LOOK)               # 다시 관측 자세로 (같은 보정값을 쓰려면 필수)
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
