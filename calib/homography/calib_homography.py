# -*- coding: utf-8 -*-
"""관측 자세에서 평면 호모그래피 H (픽셀 -> 베이스 mm) 를 구해 H.npy 로 저장

사용법 (Jetson):  python3 calib_homography.py            # 카메라에서 촬영
        (PC 검증): python3 calib_homography.py image.png  # 저장된 영상 사용
캘리브레이션 시트(calib_sheet_A4.pdf)를 100 % 크기로 인쇄해,
'로봇 쪽' 변이 베이스 회전축에서 정면으로 100 mm 떨어지도록 놓는다.
ArUco 를 쓸 수 없으면 --click 옵션으로 네 기준점을 마우스로 찍는다.
"""
import sys
import numpy as np
import cv2

# 마커 중심의 베이스 좌표 (mm).  시트를 다르게 놓았다면 실측해서 고칠 것
WORLD = {0: (127.0, 86.5), 1: (283.0, 86.5), 2: (283.0, -86.5), 3: (127.0, -86.5)}


def grab(argv):
    files = [a for a in argv if not a.startswith("--")]
    if files:
        return cv2.imread(files[0])
    import dofbot_arm as arm
    arm.move_pose(arm.LOOK)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    for _ in range(10):                      # 노출이 안정될 때까지 몇 장 버린다
        ok, img = cap.read()
    cap.release()
    return img


def detect_aruco(gray):
    ar = cv2.aruco
    if hasattr(ar, "ArucoDetector"):         # OpenCV 4.7 이상
        det = ar.ArucoDetector(ar.getPredefinedDictionary(ar.DICT_4X4_50))
        corners, ids, _ = det.detectMarkers(gray)
    else:                                    # OpenCV 4.4 (Jetson)
        corners, ids, _ = ar.detectMarkers(gray, ar.Dictionary_get(ar.DICT_4X4_50))
    if ids is None:
        return {}
    return {int(i): c[0].mean(axis=0) for i, c in zip(ids.flatten(), corners)}


def click_points(img):
    pts = []
    win = "click id 0, 1, 2, 3"

    def on_mouse(ev, u, v, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((u, v))
            print("id %d -> (%d, %d)" % (len(pts) - 1, u, v))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while len(pts) < 4:
        cv2.imshow(win, img)
        if cv2.waitKey(30) == 27:
            break
    cv2.destroyAllWindows()
    return {i: np.array(p, np.float32) for i, p in enumerate(pts)}


def main(argv):
    img = grab(argv)
    if "--click" in argv:
        found = click_points(img)
    else:
        found = detect_aruco(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    ids = [i for i in WORLD if i in found]
    print("찾은 기준점:", ids)
    if len(ids) < 4:
        print("기준점 4개가 모두 보여야 한다 (조명, 가림, 관측 자세 확인)")
        return
    px = np.float32([found[i] for i in ids])
    wd = np.float32([WORLD[i] for i in ids])
    H, _ = cv2.findHomography(px, wd)
    np.save("H.npy", H)
    for i in ids:                            # 되돌려 보기
        p = H @ np.array([found[i][0], found[i][1], 1.0])
        print("id %d  pixel (%.0f, %.0f) -> (%.1f, %.1f) mm" % (i, found[i][0], found[i][1], p[0] / p[2], p[1] / p[2]))
    print("H.npy 저장 완료")


def pix2base(H, u, v, h=0.0, cam=None):
    """픽셀 -> 베이스 좌표 (mm).
    h   : 픽셀이 가리키는 점의 높이 (예: bbox 중심이면 물체 높이의 절반)
    cam : 관측 자세에서 카메라 렌즈의 베이스 좌표 (cx, cy, cz) mm. 높이 보정에 필요
    """
    p = H @ np.array([u, v, 1.0])
    x, y = p[0] / p[2], p[1] / p[2]
    if h and cam is not None:
        k = (cam[2] - h) / cam[2]            # 닮은 삼각형
        x, y = cam[0] + (x - cam[0]) * k, cam[1] + (y - cam[1]) * k
    return x, y


if __name__ == "__main__":
    main(sys.argv[1:])
