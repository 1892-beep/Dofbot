# -*- coding: utf-8 -*-
"""L2 고정 규칙 분류의 뼈대 (실습 D) - 검출 -> 좌표 변환 -> pick & place

완제품 · 포장재(비타500, 미니종이컵)는 우측 박스, 그 외 부품은 좌측 박스.
주의: 이 파일은 뼈대다. 모델 경로, CAM, OBJ_H, BOX, 그리퍼 각도는 팀 환경에 맞게 채울 것.
      Jetson + DOFBOT 실물에서의 동작은 각 팀이 확인해야 한다.
"""
import numpy as np
import jetson.inference
import jetson.utils
import dofbot_arm as arm
from calib_bridge import pix2base          # calib_all 보정값 사용

MODEL_DIR = "/home/ubuntu/dofbot_ai/week12_vision/models/dofbot7"   # 11주차에 만든 ssd-mobilenet.onnx, labels.txt 위치
H = None                                     # calib_bridge 는 H 를 쓰지 않는다
CAM = None                                   # 카메라 위치는 보정값에서 계산 (python3 calib_bridge.py 로 확인)
# 클래스 이름은 L1 labels.txt 와 같아야 한다 (pingpong -> pingpong_ball)
# vita500, paper_cup, pingpong_ball = 실측. wood_cube, battery, eraser = 강의 예시값 (실측해서 바꿀 것)
OBJ_H = {"vita500": 141, "paper_cup": 71, "pingpong_ball": 39, "wood_cube": 30, "battery": 14, "eraser": 12}
BOX = {"right": (45, -215), "left": (45, 215)}
RIGHT = ("vita500", "paper_cup")             # L2 규칙
CONF = 0.5

net = jetson.inference.detectNet(argv=[
    "--model=%s/ssd-mobilenet.onnx" % MODEL_DIR, "--labels=%s/labels.txt" % MODEL_DIR,
    "--input-blob=input_0", "--output-cvg=scores", "--output-bbox=boxes", "--threshold=%.2f" % CONF])
camera = jetson.utils.videoSource("/dev/video0", argv=["--input-width=640", "--input-height=480"])  # 보정 해상도와 같게


def grab(skip=4, tries=30):
    """유효한 프레임 하나. 시작 직후 timeout(None) 은 다시 받고,
    팔 이동 전에 쌓인 오래된 프레임(ring buffer 4장)은 skip 장 버린다."""
    got, img = 0, None
    for _ in range(tries + skip):
        f = camera.Capture()
        if f is None:
            continue
        img, got = f, got + 1
        if got > skip:
            return img
    if img is None:
        raise RuntimeError("카메라 프레임을 받지 못했다 (/dev/video0 확인)")
    return img


def one_cycle():
    """관측 -> 하나 집어 옮기기. 옮긴 것이 있으면 True."""
    arm.move_pose(arm.LOOK)
    img = grab()
    for det in net.Detect(img):
        name = net.GetClassDesc(det.ClassID)
        if name not in OBJ_H:                # defect 등은 L5 에서 처리
            continue
        u, v = det.Center
        x, y = pix2base(H, u, v, OBJ_H[name] / 2.0, CAM)
        print("%s  pixel (%.0f, %.0f) -> base (%.0f, %.0f) mm" % (name, u, v, x, y))
        if arm.pick(x, y, z_grasp=max(15.0, OBJ_H[name] / 2.0)):
            arm.place(*BOX["right" if name in RIGHT else "left"])
            return True
    return False


if __name__ == "__main__":
    while one_cycle():
        pass
    print("더 옮길 물체가 없다")
