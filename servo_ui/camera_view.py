#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""팔 카메라 프레임을 계속 읽는 스레드. Python 3.6 호환.

Yahboom 예제(5.AI_Visual)처럼 cv2.VideoCapture로 640x480을 읽는다.
카메라 USB가 끊기면(VIDIOC_DQBUF 오류 등) 장치를 닫고 2초마다 다시 연다.
팔과는 통신하지 않는다.
"""
import os
import threading
import time

RETRY = 2.0         # 재연결 간격(초)
MAX_FAILS = 5       # 연속 읽기 실패가 이만큼이면 장치를 닫고 다시 연다


class Camera(threading.Thread):
    def __init__(self, device="/dev/video0", width=640, height=480):
        threading.Thread.__init__(self, name="camera")
        self.daemon = True
        self.device, self.width, self.height = device, width, height
        self._lock = threading.Lock()
        self._quit = threading.Event()
        self.frame, self.count, self.fps = None, 0, 0.0
        self.status = "카메라 여는 중"

    def latest(self):
        with self._lock:
            return self.frame, self.count, self.status, self.fps

    def _set(self, status=None, frame=None):
        with self._lock:
            if status is not None:
                self.status = status
            if frame is not None:
                self.frame = frame
                self.count += 1

    def shutdown(self):
        self._quit.set()

    def run(self):
        import cv2
        cap, fails = None, 0
        window_start, window_frames = time.monotonic(), 0
        try:
            while not self._quit.is_set():
                if cap is None:
                    if isinstance(self.device, str) and not os.path.exists(self.device):
                        self._set("카메라 장치 없음 ({}): USB 연결 확인".format(self.device))
                        self._quit.wait(RETRY)
                        continue
                    cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
                    if not cap.isOpened():
                        cap.release()
                        cap = None
                        self._set("카메라를 열 수 없음 (다른 프로그램이 사용 중인지 확인)")
                        self._quit.wait(RETRY)
                        continue
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    fails = 0
                    self._set("카메라 연결됨")
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if fails >= MAX_FAILS:
                        cap.release()
                        cap = None
                        self._set("프레임 끊김: 카메라 USB 케이블(3·4번 관절 근처) 확인. 자동 재연결 중")
                        self._quit.wait(RETRY)
                    else:
                        self._quit.wait(0.05)
                    continue
                fails = 0
                self._set(frame=frame)
                window_frames += 1
                elapsed = time.monotonic() - window_start
                if elapsed >= 1.0:
                    with self._lock:
                        self.fps = window_frames / elapsed
                    window_start, window_frames = time.monotonic(), 0
        finally:
            if cap is not None:
                cap.release()


def frame_to_photo(master, frame, width, height):
    """BGR 프레임을 Tk 이미지로 바꾼다. PIL이 있으면 쓰고, 없으면 PPM으로 만든다."""
    import cv2
    if frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        from PIL import Image, ImageTk
        return ImageTk.PhotoImage(Image.fromarray(rgb), master=master)
    except ImportError:
        import tkinter as tk
        data = "P6 {} {} 255 ".format(width, height).encode("ascii") + rgb.tobytes()
        return tk.PhotoImage(master=master, data=data, format="PPM")
