#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dofbot 6개 서보를 슬라이더로 직접 조정하는 화면. 왼쪽은 카메라, 오른쪽은 서보 슬라이더. Python 3.6 호환.

    python3 ~/src/servo_ui/servo_ui.py                    # 읽기 전용 (슬라이더 잠김)
    python3 ~/src/servo_ui/servo_ui.py --execute          # 이동 가능
    python3 ~/src/servo_ui/servo_ui.py --execute --speed 15 --no-camera

사용 순서
1. 팔 주변과 팔 아래를 비운다. 재부팅 직후 첫 통신 때는 읽기만 해도 팔이 움직일 수 있다.
2. [연결]을 누르면 1~6번 각도를 읽어 슬라이더를 현재 위치에 맞춘다(이동 명령은 보내지 않음).
3. --execute로 실행했다면 [이동 허용]을 켠 뒤 슬라이더를 드래그한다.
   한 번에 한 관절씩, 최대 30°/초로 따라간다. 다른 관절 요청은 앞 관절이 끝난 뒤 실행된다.
4. Space 또는 [정지]: 움직이던 관절을 읽은 위치에 멈추고 대기 요청을 지운다.
5. 경고가 뜨면 이동 명령을 보내지 않는다. 팔을 확인하고 [다시 읽기]로 푼다.
6. [토크 끄기]: 팔을 받친 뒤 누른다. 모든 관절 힘이 풀려 손으로 자세를 잡을 수 있고, 슬라이더는
   현재 각도를 따라간다. [토크 켜기]는 현재 위치를 지정한 뒤 켜서 팔이 튀지 않게 한다.

7. [홈 복귀]: 1~5번을 (87, 94, 19, 0, 89)로 1→2→3→4→5 순서로 한 관절씩 옮긴다. 6번(그리퍼)은 그대로.
   확인 창에 관절별 현재 → 목표가 나온다. 이동 중에는 누를 수 없고, Space로 멈춘다.

창을 닫을 때 토크 상태는 바꾸지 않는다(켜져 있으면 마지막 위치 유지, 꺼져 있으면 꺼진 채로 둠).
SSH에서 실행해도 Jetson 모니터(DISPLAY=:1)에 창이 뜬다.
"""
import argparse
import datetime
import os
import queue
import sys
import time
import tkinter as tk
from tkinter import messagebox

from arm_io import JOINTS, LIMITS
from servo_worker import DEFAULT_SPEED, MAX_SPEED, ServoWorker

JOINT_NAMES = {1: "베이스 회전", 2: "어깨", 3: "팔꿈치", 4: "손목 상하", 5: "손목 회전", 6: "그리퍼"}
# 홈 자세(2026-11-19 사용자 지정). 6번(그리퍼)은 움직이지 않는다. demo/home_pose.json과는 별개다.
HOME_POSE = {1: 90, 2: 130, 3: 38, 4: -39, 5: 90}
HOME_ORDER = (1, 2, 3, 4, 5)   # 1·2 → 3·4 → 5 순서, 한 관절씩(작업 스레드가 요청 순서대로 하나씩 실행)
HOME_SKIP = 1                  # 이미 이만큼 이내인 관절은 움직이지 않는다(도)
FONT = "Noto Sans CJK KR"
BG, PANEL, TEXT, MUTED = "#121a26", "#1c293a", "#eef4ff", "#abbcd0"
GREEN, RED, AMBER, BLUE = "#63dfb0", "#ff9696", "#ffd180", "#8cc8ff"
CAM_W, CAM_H = 640, 480
LOG_LINES = 200


def prepare_display():
    """SSH에서 실행해도 Jetson 로그인 화면에 창이 뜨도록 환경을 맞춘다."""
    os.environ.setdefault("DISPLAY", ":1")
    if hasattr(os, "getuid"):
        auth = "/run/user/{}/gdm/Xauthority".format(os.getuid())
        if "XAUTHORITY" not in os.environ and os.path.exists(auth):
            os.environ["XAUTHORITY"] = auth


class ServoUI(object):
    def __init__(self, root, worker, events, camera=None, view_fps=15):
        self.root, self.worker, self.events, self.camera = root, worker, events, camera
        self.view_fps = max(1, min(30, view_fps))
        self.state = {"connected": False, "fault": None, "active": None, "target": None,
                      "waiting": [], "usable": [], "execute": worker.execute, "speed": worker.speed,
                      "torque": True}
        self.confirm = lambda title, text: messagebox.askokcancel(title, text, parent=root, icon="warning")
        self.readings = {}
        self.ui_target = {}          # 슬라이더에 마지막으로 반영한 값(동기화/요청)
        self.allow = tk.BooleanVar(value=False)
        self.banner = tk.StringVar()
        self.cam_text = tk.StringVar(value="카메라 꺼짐" if camera is None else "카메라 여는 중")
        self.photo, self.cam_count = None, -1
        self.scales, self.now_labels, self.state_labels, self.step_buttons = {}, {}, {}, {}

        root.title("Dofbot Servo Control | 서보 조정")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<space>", lambda e: self.stop())
        root.bind("<Escape>", lambda e: self.close())
        root.bind("<F11>", lambda e: root.attributes("-fullscreen", not root.attributes("-fullscreen")))
        self._build()
        self.refresh_controls()
        root.after(30, self.poll_camera)
        root.after(50, self.poll_worker)

    # ---- 화면 구성 ----
    def _build(self):
        root = self.root
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        left = tk.Frame(root, bg=BG)
        left.grid(row=0, column=0, sticky="n", padx=(20, 10), pady=20)
        holder = tk.Frame(left, bg="black", width=CAM_W, height=CAM_H)
        holder.pack()
        holder.pack_propagate(False)
        self.cam_label = tk.Label(holder, bg="black", fg=MUTED, font=(FONT, 14),
                                  text="카메라 꺼짐" if self.camera is None else "카메라 여는 중")
        self.cam_label.pack(fill="both", expand=True)
        tk.Label(left, textvariable=self.cam_text, font=(FONT, 11), fg=MUTED, bg=BG,
                 anchor="w", wraplength=CAM_W, justify="left").pack(fill="x", pady=(6, 0))

        right = tk.Frame(root, bg=BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 20), pady=20)
        right.columnconfigure(0, weight=1)
        tk.Label(right, text="서보 조정", font=(FONT, 22, "bold"), fg=TEXT, bg=BG).grid(
            row=0, column=0, sticky="w")
        self.banner_label = tk.Label(right, textvariable=self.banner, font=(FONT, 12, "bold"),
                                     fg=AMBER, bg=PANEL, anchor="w", justify="left",
                                     wraplength=560, padx=12, pady=8)
        self.banner_label.grid(row=1, column=0, sticky="ew", pady=(6, 8))

        bars = tk.Frame(right, bg=BG)
        bars.grid(row=2, column=0, sticky="w", pady=(0, 8))
        bar = tk.Frame(bars, bg=BG)
        bar.pack(anchor="w")
        bar2 = tk.Frame(bars, bg=BG)
        bar2.pack(anchor="w", pady=(6, 0))
        button = dict(font=(FONT, 12), padx=10, pady=4)
        self.connect_btn = tk.Button(bar, text="연결 (읽기 시작)", command=self.connect, **button)
        self.connect_btn.pack(side="left")
        self.allow_chk = tk.Checkbutton(bar, text="이동 허용", variable=self.allow, font=(FONT, 12),
                                        command=self.on_allow, fg=TEXT, bg=BG, selectcolor=PANEL,
                                        activebackground=BG, activeforeground=TEXT)
        self.allow_chk.pack(side="left", padx=10)
        self.stop_btn = tk.Button(bar, text="정지 (Space)", command=self.stop, fg="#b00000", **button)
        self.stop_btn.pack(side="left")
        self.reset_btn = tk.Button(bar, text="다시 읽기", command=self.reset, **button)
        self.reset_btn.pack(side="left", padx=10)
        self.home_btn = tk.Button(bar2, text="홈 복귀 {}".format([HOME_POSE[j] for j in HOME_ORDER]),
                                  command=self.go_home, **button)
        self.home_btn.pack(side="left")
        self.torque_off_btn = tk.Button(bar2, text="토크 끄기", command=self.torque_off, **button)
        self.torque_off_btn.pack(side="left", padx=(10, 0))
        self.torque_on_btn = tk.Button(bar2, text="토크 켜기", command=self.torque_on, **button)
        self.torque_on_btn.pack(side="left", padx=(6, 0))

        for j in JOINTS:
            lo, hi = LIMITS[j]
            row = tk.Frame(right, bg=PANEL)
            row.grid(row=2 + j, column=0, sticky="ew", pady=3)
            row.columnconfigure(1, weight=1)
            tk.Label(row, text="{}번 {}".format(j, JOINT_NAMES[j]), width=12, anchor="w",
                     font=(FONT, 13, "bold"), fg=TEXT, bg=PANEL).grid(row=0, column=0, rowspan=2, padx=(12, 4))
            scale = tk.Scale(row, from_=lo, to=hi, orient="horizontal", resolution=1, length=460,
                             font=(FONT, 10), fg=TEXT, bg=PANEL, troughcolor="#0d141e",
                             highlightthickness=0, activebackground=BLUE,
                             command=lambda value, j=j: self.on_slide(j, value))
            scale.grid(row=0, column=1, sticky="ew")
            buttons = tk.Frame(row, bg=PANEL)
            buttons.grid(row=0, column=2, padx=6)
            minus = tk.Button(buttons, text="−1", width=3, command=lambda j=j: self.nudge(j, -1))
            plus = tk.Button(buttons, text="+1", width=3, command=lambda j=j: self.nudge(j, +1))
            minus.pack(side="left")
            plus.pack(side="left", padx=(4, 0))
            now = tk.Label(row, text="현재 -", width=28, anchor="w", font=(FONT, 11), fg=MUTED, bg=PANEL)
            now.grid(row=1, column=1, sticky="w", padx=4)
            status = tk.Label(row, text="", width=18, anchor="w", font=(FONT, 11), fg=MUTED, bg=PANEL)
            status.grid(row=1, column=2, sticky="w", padx=6, pady=(0, 4))
            self.scales[j], self.now_labels[j], self.state_labels[j] = scale, now, status
            self.step_buttons[j] = (minus, plus)

        tk.Label(right, text="기록", font=(FONT, 11), fg=MUTED, bg=BG).grid(row=9, column=0, sticky="w", pady=(8, 0))
        self.log_text = tk.Text(right, height=8, font=(FONT, 10), fg=TEXT, bg=PANEL,
                                relief="flat", wrap="word", state="disabled")
        self.log_text.grid(row=10, column=0, sticky="nsew")
        right.rowconfigure(10, weight=1)

    # ---- 버튼/슬라이더 ----
    def connect(self):
        self.add_log("연결 요청: 1~6번 각도를 읽습니다.")
        self.connect_btn.configure(state="disabled")
        self.worker.request_connect()

    def stop(self):
        self.worker.request_stop()

    def reset(self):
        self.worker.request_reset()

    def torque_off(self):
        if not self.confirm("토크 끄기", "모든 관절의 힘이 풀려 팔이 떨어질 수 있습니다.\n"
                                         "팔을 손으로 받쳤나요?"):
            return
        self.add_log("토크 끄기 요청")
        self.worker.request_torque(False)

    def torque_on(self):
        if not self.confirm("토크 켜기", "현재 각도를 목표로 지정한 뒤 토크를 켭니다.\n"
                                         "손을 링크 사이에서 빼고 팔 주변을 비웠나요?"):
            return
        self.add_log("토크 켜기 요청: 현재 각도를 읽습니다.")
        self.worker.request_torque(True)

    def go_home(self):
        blocked = [j for j in HOME_ORDER if not self.can_move(j)]
        if blocked:
            self.add_log("홈 복귀 불가: {}번을 움직일 수 없습니다(이동 허용·토크·경고·위치 확인).".format(blocked))
            return
        if self.state["active"] is not None or self.state["waiting"]:
            self.add_log("홈 복귀 불가: 이동 중입니다. 끝나거나 [정지]한 뒤 누르세요.")
            return
        now = {j: self.readings.get(j, {}).get("angle") for j in HOME_ORDER}
        if any(now[j] is None for j in HOME_ORDER):
            self.add_log("홈 복귀 불가: 현재 각도를 모르는 관절이 있습니다.")
            return
        plan = [j for j in HOME_ORDER if abs(now[j] - HOME_POSE[j]) > HOME_SKIP]
        if not plan:
            self.add_log("이미 홈 자세입니다 {}.".format([now[j] for j in HOME_ORDER]))
            return
        lines = "\n".join("  {}번 {}: {}° → {}°".format(j, JOINT_NAMES[j], now[j], HOME_POSE[j]) for j in plan)
        if not self.confirm("홈 복귀", "아래 순서대로 한 관절씩 옮깁니다. 6번(그리퍼)은 그대로 둡니다.\n\n"
                                       "{}\n\n앞 관절이 먼저 움직일 때 팔이 다른 곳에 닿지 않는지 확인했나요?\n"
                                       "(멈추려면 Space)".format(lines)):
            return
        sent = []
        for j in plan:
            if not self.worker.request_target(j, HOME_POSE[j]):
                break
            self.set_scale(j, HOME_POSE[j])
            sent.append(j)
        if sent != plan:
            self.worker.request_stop()
            self.add_log("홈 복귀 요청 실패({}번에서). 대기 요청을 지웠습니다.".format(plan[len(sent)]))
            return
        self.add_log("홈 복귀 요청: {}번 순서로 {}".format("→".join(map(str, plan)),
                                                        [HOME_POSE[j] for j in HOME_ORDER]))

    def on_allow(self):
        if not self.allow.get():
            self.worker.request_stop()
        self.refresh_controls()

    def can_move(self, j):
        s = self.state
        return (s["execute"] and self.allow.get() and s["connected"] and not s["fault"]
                and s["torque"] and j in s["usable"])

    def on_slide(self, j, value):
        value = int(float(value))
        # 프로그램이 값을 맞출 때도 command가 불리므로, 마지막으로 반영한 값과 같으면 무시한다
        if value == self.ui_target.get(j) or not self.can_move(j):
            return
        if self.worker.request_target(j, value):
            self.ui_target[j] = value

    def nudge(self, j, delta):
        if not self.can_move(j) or j not in self.ui_target:
            return
        lo, hi = LIMITS[j]
        value = min(max(self.ui_target[j] + delta, lo), hi)
        if value != self.ui_target[j] and self.worker.request_target(j, value):
            self.ui_target[j] = value
            self.set_scale(j, value)

    def set_scale(self, j, value):
        scale = self.scales[j]
        self.ui_target[j] = int(value)
        old = scale.cget("state")
        scale.configure(state="normal")      # 비활성 Scale은 set을 무시하므로 잠시 푼다
        scale.set(int(value))
        scale.configure(state=old)

    def refresh_controls(self):
        s = self.state
        for j in JOINTS:
            on = self.can_move(j)
            self.scales[j].configure(state="normal" if on else "disabled",
                                     fg=TEXT if on else MUTED)
            for b in self.step_buttons[j]:
                b.configure(state="normal" if on else "disabled")
        moving = s["execute"] and s["connected"]
        self.allow_chk.configure(state="normal" if moving else "disabled")
        self.stop_btn.configure(state="normal" if moving else "disabled")
        self.reset_btn.configure(state="normal" if s["connected"] else "disabled")
        self.torque_off_btn.configure(state="normal" if moving else "disabled")
        self.torque_on_btn.configure(state="normal" if moving else "disabled")
        self.home_btn.configure(state="normal" if all(self.can_move(j) for j in HOME_ORDER) else "disabled")
        if not s["connected"] and self.worker.is_alive():
            self.connect_btn.configure(state="normal")

        if s["connected"] and not s["torque"]:
            text, color = ("토크 꺼짐 · 관절 힘이 풀려 있습니다. 손으로 자세를 잡을 수 있고 슬라이더는 현재 각도를 따라갑니다.\n"
                           "[토크 켜기]를 누르면 현재 위치에서 다시 켭니다."), AMBER
        elif s["fault"]:
            text, color = "경고: {}\n이동 명령을 보내지 않습니다. 팔을 확인하고 [다시 읽기]를 누르세요.".format(s["fault"]), RED
        elif not s["connected"]:
            text, color = "연결 안 됨. 팔 주변과 아래를 비운 뒤 [연결]을 누르세요.\n(재부팅 직후 첫 통신 때는 읽기만 해도 팔이 움직일 수 있습니다)", AMBER
        elif not s["execute"]:
            text, color = "읽기 전용 (--execute 없이 실행). 슬라이더는 잠겨 있습니다.", BLUE
        elif not self.allow.get():
            text, color = "연결됨 · 이동 잠김. [이동 허용]을 켜면 슬라이더로 움직입니다.", BLUE
        else:
            text, color = "이동 가능 · 한 번에 한 관절, 최대 {:.0f}°/초 · Space = 정지".format(s["speed"]), GREEN
        self.banner.set(text)
        self.banner_label.configure(fg=color)

        for j in JOINTS:
            label = self.state_labels[j]
            if s["connected"] and j not in s["usable"]:
                label.configure(text="위치 모름 · 사용 안 함", fg=RED)
            elif s["active"] == j:
                target = s["target"]
                label.configure(text="이동 중 → {}°".format(target) if target is not None else "이동 준비",
                                fg=GREEN)
            elif j in s["waiting"]:
                label.configure(text="대기 (앞 관절 이동 중)", fg=AMBER)
            else:
                label.configure(text="", fg=MUTED)

    # ---- 주기 갱신 ----
    def poll_worker(self):
        changed = False
        while True:
            try:
                kind, data = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self.add_log(data)
            elif kind == "readings":
                self.readings = data
                self.show_readings()
            elif kind == "sync":
                for j, angle in data.items():
                    lo, hi = LIMITS[j]
                    self.set_scale(j, min(max(angle, lo), hi))
            elif kind == "state":
                self.state.update(data)
                changed = True
        if changed:
            self.refresh_controls()
        if not self.worker.is_alive() and not getattr(self, "_dead_shown", False):
            self._dead_shown = True
            self.add_log("통신 스레드가 멈췄습니다. 프로그램을 다시 시작하세요.")
        self.root.after(50, self.poll_worker)

    def show_readings(self):
        for j in JOINTS:
            r = self.readings.get(j)
            if r is None:
                continue
            if r["angle"] is None:
                text, color = "현재 인식 안 됨 ({})".format(r["status"]), RED
            elif r["status"] == "ok":
                text, color = "현재 {}°  (raw {})".format(r["angle"], r["raw"]), GREEN
            else:
                text, color = "현재 {}° 범위 밖 (raw {})".format(r["angle"], r["raw"]), AMBER
            self.now_labels[j].configure(text=text, fg=color)

    def poll_camera(self):
        started = time.monotonic()
        if self.camera is not None:
            frame, count, status, fps = self.camera.latest()
            if frame is not None and count != self.cam_count:
                from camera_view import frame_to_photo
                self.cam_count = count
                self.photo = frame_to_photo(self.root, frame, CAM_W, CAM_H)
                self.cam_label.configure(image=self.photo, text="")
            self.cam_text.set("{} · {:.1f} fps".format(status, fps))
            if status != "카메라 연결됨" and self.photo is not None:
                self.cam_label.configure(image="", text=status)
                self.photo = None
        # PIL이 없으면 Tk 이미지 변환에 프레임당 약 34ms가 걸려(Jetson) 표시 fps를 제한한다
        spent = int((time.monotonic() - started) * 1000)
        self.root.after(max(10, int(1000 / self.view_fps) - spent), self.poll_camera)

    def add_log(self, message):
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        line = "{}  {}".format(stamp, message)
        print(line, file=sys.stderr, flush=True)
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n")
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > LOG_LINES:
            self.log_text.delete("1.0", "{}.0".format(lines - LOG_LINES))
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def close(self):
        # 정지 명령도 보내지 않고 통신만 끝낸다(진행 중 명령은 서보가 끝까지 수행)
        self.worker.shutdown()
        if self.camera is not None:
            self.camera.shutdown()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Dofbot 서보 슬라이더 조정 화면 (왼쪽 카메라)")
    parser.add_argument("--execute", action="store_true", help="실제 이동 허용 (없으면 읽기 전용)")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED,
                        help="관절 이동 속도 °/초 (기본 {:.0f}, 최대 {:.0f})".format(DEFAULT_SPEED, MAX_SPEED))
    parser.add_argument("--camera", default="/dev/video0", help="카메라 장치 (기본 /dev/video0)")
    parser.add_argument("--no-camera", action="store_true", help="카메라를 쓰지 않음")
    parser.add_argument("--view-fps", type=int, default=15, help="카메라 화면 갱신 fps (기본 15, 최대 30)")
    args = parser.parse_args()
    if not 1 <= args.speed <= MAX_SPEED:
        parser.error("--speed는 1~{:.0f}".format(MAX_SPEED))

    prepare_display()
    events = queue.Queue()
    worker = ServoWorker(events, execute=args.execute, speed=args.speed)
    camera = None
    if not args.no_camera:
        from camera_view import Camera
        camera = Camera(args.camera, CAM_W, CAM_H)
    root = tk.Tk()
    app = ServoUI(root, worker, events, camera, args.view_fps)
    worker.start()
    if camera is not None:
        camera.start()
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.close()


if __name__ == "__main__":
    main()
