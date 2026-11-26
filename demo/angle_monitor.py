#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jetson 모니터에 1~6번 모터 각도를 계속 표시한다. Python 3.6 호환.

    python3 ~/src/demo/angle_monitor.py

ESC 또는 창 닫기로 종료. 각도 조회만 하며 이동/토크 명령은 보내지 않는다.
"""
import argparse
import datetime
import fcntl
import json
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk

from Arm_Lib import Arm_Device
from arm_demo import read_joint

JOINTS = tuple(range(1, 7))
BG = "#121a26"
PANEL = "#1c293a"
TEXT = "#eef4ff"
MUTED = "#abbcd0"
GREEN = "#63dfb0"
RED = "#ff9696"
AMBER = "#ffd180"
HARDWARE_LOCK = os.path.expanduser("~/dofbot_coordination/hardware.lock")


def unavailable(joint, status, error=None):
    result = {"joint": joint, "angle": None, "raw": None, "status": status}
    if error:
        result["error"] = str(error)
    return result


def collect_angles(arm):
    readings = []
    for joint in JOINTS:
        try:
            readings.append(read_joint(arm, joint))
        except Exception as exc:
            readings.append(unavailable(joint, "read_error", exc))
    return readings


def describe_reading(reading):
    angle, status = reading.get("angle"), reading.get("status")
    if angle is not None and status in ("ok", "out_of_range"):
        detail = "정상" if status == "ok" else "범위 밖"
        return "{}°".format(angle), GREEN if status == "ok" else AMBER, detail
    reasons = {
        "no_response": "모터 응답 없음",
        "i2c_error": "통신 오류",
        "read_error": "조회 오류",
        "connect_error": "로봇팔 연결 확인 필요",
        "busy": "다른 작업이 통신 중",
        "stale": "갱신 지연",
        "pending": "각도 확인 중",
    }
    return "인식 안 됨", RED, reasons.get(status, "각도 확인 실패")


class AngleMonitor(object):
    def __init__(self, root, interval=0.5, state_file=None, arm_factory=Arm_Device):
        self.root, self.interval = root, interval
        self.state_file, self.arm_factory = state_file, arm_factory
        self.stop_event = threading.Event()
        self.samples = queue.Queue(maxsize=1)
        self.last_sample = time.monotonic()
        self.stale_shown = False
        self.values, self.details = {}, {}
        self.summary = tk.StringVar(value="1~6번 각도 확인 중")
        self.footer = tk.StringVar(value="로봇팔 연결을 확인하고 있습니다.")
        self.root.title("Dofbot Motor Angles | 실시간 모터 각도")
        self.root.configure(bg=BG)
        width = min(1480, root.winfo_screenwidth() - 80)
        height = min(1040, root.winfo_screenheight() - 100)
        self.root.geometry("{}x{}+40+40".format(width, height))
        self.root.minsize(800, 650)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda event: self.close())
        self.root.bind("<F11>", self.toggle_fullscreen)
        self.root.columnconfigure(0, weight=1)

        tk.Label(root, text="실시간 모터 각도", font=("Noto Sans CJK KR", 30, "bold"),
                 fg=TEXT, bg=BG).grid(row=0, column=0, sticky="w", padx=32, pady=(20, 0))
        tk.Label(root, text="1~6번 전체 조회  ·  각도 조회 전용",
                 font=("Noto Sans CJK KR", 14), fg=MUTED, bg=BG).grid(
                     row=1, column=0, sticky="w", padx=34, pady=(0, 14))
        for joint in JOINTS:
            panel = tk.Frame(root, bg=PANEL)
            panel.grid(row=joint + 1, column=0, sticky="nsew", padx=30, pady=5)
            root.rowconfigure(joint + 1, weight=1)
            panel.columnconfigure(1, weight=1)
            tk.Label(panel, text="{}번 모터".format(joint),
                     font=("Noto Sans CJK KR", 23, "bold"), fg=TEXT, bg=PANEL).grid(
                         row=0, column=0, padx=24, pady=8, sticky="w")
            value = tk.Label(panel, text="확인 중", font=("Noto Sans CJK KR", 35, "bold"),
                             fg=MUTED, bg=PANEL)
            value.grid(row=0, column=1, padx=24, sticky="e")
            detail = tk.Label(panel, text="각도 확인 중", width=21, anchor="w",
                              font=("Noto Sans CJK KR", 14), fg=MUTED, bg=PANEL)
            detail.grid(row=0, column=2, padx=(8, 20))
            self.values[joint], self.details[joint] = value, detail
        tk.Label(root, text="전체 각도 (1 → 6번)", font=("Noto Sans CJK KR", 14),
                 fg=MUTED, bg=BG).grid(row=8, column=0, sticky="w", padx=34, pady=(12, 0))
        tk.Label(root, textvariable=self.summary, font=("Noto Sans CJK KR", 20, "bold"),
                 fg=TEXT, bg=BG, wraplength=width - 70, anchor="w", justify="left").grid(
                     row=9, column=0, sticky="ew", padx=34, pady=(0, 6))
        tk.Label(root, textvariable=self.footer, font=("Noto Sans CJK KR", 12),
                 fg=MUTED, bg=BG, anchor="w").grid(
                     row=10, column=0, sticky="ew", padx=34, pady=(0, 18))
        self.worker = threading.Thread(target=self.read_loop, name="angle-reader", daemon=True)
        self.worker.start()
        self.root.after(50, self.poll)

    def toggle_fullscreen(self, event=None):
        self.root.attributes("-fullscreen", not self.root.attributes("-fullscreen"))

    def read_loop(self):
        arm, count = None, 0
        lock = None
        try:
            if os.path.isfile(HARDWARE_LOCK):
                lock = open(HARDWARE_LOCK, "r")
            while not self.stop_event.is_set():
                started = time.monotonic()
                acquired = False
                try:
                    if lock is not None:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        acquired = True
                    if arm is None:
                        arm = self.arm_factory()
                    readings = collect_angles(arm)
                except BlockingIOError:
                    readings = [unavailable(j, "busy") for j in JOINTS]
                except Exception as exc:
                    readings = [unavailable(j, "connect_error", exc) for j in JOINTS]
                finally:
                    if acquired:
                        fcntl.flock(lock, fcntl.LOCK_UN)
                count += 1
                sample = {
                    "sample": count,
                    "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                    "monotonic": time.monotonic(),
                    "joints": readings,
                }
                if self.state_file:
                    try:
                        with open(self.state_file + ".tmp", "w", encoding="utf-8") as stream:
                            json.dump(sample, stream, ensure_ascii=False, indent=2)
                            stream.write("\n")
                        os.replace(self.state_file + ".tmp", self.state_file)
                    except OSError as exc:
                        print("상태 파일 저장 실패: {}".format(exc), file=sys.stderr, flush=True)
                try:
                    self.samples.get_nowait()
                except queue.Empty:
                    pass
                self.samples.put_nowait(sample)
                self.stop_event.wait(max(0.05, self.interval - (time.monotonic() - started)))
        except Exception as exc:
            print("각도 조회 중단: {}".format(exc), file=sys.stderr, flush=True)
        finally:
            if arm is not None:
                arm.bus.close()
            if lock is not None:
                lock.close()

    def render(self, readings):
        parts = []
        for reading in readings:
            joint = reading["joint"]
            value, color, detail = describe_reading(reading)
            self.values[joint].configure(text=value, fg=color)
            self.details[joint].configure(text=detail)
            parts.append(value)
        self.summary.set("( " + ",  ".join(parts) + " )")

    def poll(self):
        if self.stop_event.is_set():
            return
        try:
            sample = self.samples.get_nowait()
        except queue.Empty:
            sample = None
        if sample is not None:
            self.last_sample = sample["monotonic"]
            self.stale_shown = False
            self.render(sample["joints"])
            self.footer.set("마지막 갱신 {}  ·  {}회  ·  F11 전체 화면  ·  ESC 종료".format(
                sample["updated_at"].replace("T", " "), sample["sample"]))
        elif time.monotonic() - self.last_sample > max(2.0, self.interval * 3):
            if not self.stale_shown:
                self.render([unavailable(j, "stale") for j in JOINTS])
                self.footer.set("각도 갱신이 지연되고 있습니다. 연결을 확인해 주세요.  ·  ESC 종료")
                self.stale_shown = True
        self.root.after(50, self.poll)

    def close(self):
        self.stop_event.set()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="1~6번 모터 각도 실시간 표시 (조회 전용)")
    parser.add_argument("--interval", type=float, default=0.5, help="조회 주기, 초 (기본 0.5)")
    parser.add_argument("--state-file", help="최신 조회 결과 JSON 저장 경로 (선택)")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < 0.2:
        parser.error("--interval은 0.2초 이상의 유한한 수여야 합니다.")
    root = tk.Tk()
    app = AngleMonitor(root, args.interval, args.state_file)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.close()


if __name__ == "__main__":
    main()
