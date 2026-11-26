#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L2 고정 규칙 분류 화면: 규칙 입력, 실시간 카메라(검출·목적 상자·순서 표시), 분류 결과 표. Python 3.6 호환.

관측 자세에서 보이는 물체를 규칙대로 하나씩 집어 상자에 놓는다 (인식 → 이동 → 파지 → 분류).
순서는 (1번 축에서 물체까지 거리 + 물체에서 목적 상자까지 거리)가 가장 작은 물체부터다.

실행 (Jetson 모니터 DISPLAY=:1 에 창이 뜬다. servo_ui 등 다른 구동 프로그램은 닫는다 - 같은 hardware.lock)
  python3 ~/src/l2_sort_v2/sort_ui.py --sim                 # 가상 장면 + 가짜 팔 (팔·카메라 통신 없음)
  python3 ~/src/l2_sort_v2/sort_ui.py                       # 실제 카메라·YOLO + 가짜 팔 (검출·좌표·계획 확인, 팔은 안 움직임)
  python3 ~/src/l2_sort_v2/sort_ui.py --execute             # 실제 팔, 단계마다 관절을 함께 이어서 움직임 (v2 기본, 이동 규칙의 예외 모드, 실물 미시험)
  python3 ~/src/l2_sort_v2/sort_ui.py --execute --step      # 실제 팔, 한 관절씩 (이동 규칙의 기본 방식, 물체 하나 약 2분)

안전
  - 시작해도 팔과 통신하지 않는다. '팔 연결'을 눌러야 1~6번을 읽고, 이동은 '관측 자세로'·'분류 시작'을 누르고 확인 창에서 허락해야 한다.
  - 정지: 정지 버튼 또는 Esc (규칙 칸 밖에서는 Space 도). 이어서 움직이는 중에는 0.1초 안에, 한 관절씩 모드는 관절 이동 사이에서 멈춘다.
  - 오류로 멈추면 팔 연결을 끊는다. 확인한 뒤 '팔 연결'을 다시 눌러 각도를 새로 읽는다.
  - 종료: 종료 버튼, Ctrl+Q, 창의 X. 팔이 동작 중이면 확인 창 뒤 정지하고 닫는다. 팔은 그 자리에 있고 토크는 유지된다.
물체별 집기·놓기 값은 sort_config.json 의 "objects" 에서 바꾼다 (README.md 참고).
"""
from __future__ import print_function
import argparse
import csv
import datetime
import io
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sort_core as C  # noqa: E402

try:
    import queue
except ImportError:
    import Queue as queue

FONT = "Noto Sans CJK KR"
BG, PANEL, TEXT, MUTED = "#121a26", "#1c293a", "#eef4ff", "#abbcd0"
GREEN, RED, AMBER, BLUE = "#63dfb0", "#ff9696", "#ffd180", "#8cc8ff"
DEST_BGR = {"right": (60, 170, 255), "left": (255, 200, 60), "center": (200, 120, 255)}
DEST_TAG = {"right": "R", "left": "L", "center": "C"}
MODE_KO = {"sim": "가상 장면 + 가짜 팔", "dry": "실제 카메라 + 가짜 팔 (팔은 움직이지 않음)", "execute": "실제 팔"}


def prepare_display():
    os.environ.setdefault("DISPLAY", ":1")
    if hasattr(os, "getuid"):
        auth = "/run/user/{}/gdm/Xauthority".format(os.getuid())
        if "XAUTHORITY" not in os.environ and os.path.exists(auth):
            os.environ["XAUTHORITY"] = auth


class SortUI(object):
    def __init__(self, root, args, cfg, camera, vision, worker, events):
        import tkinter as tk
        self.tk = tk
        self.root, self.args, self.cfg = root, args, cfg
        self.camera, self.vision, self.worker, self.events = camera, vision, worker, events
        self.rules = C.Rules(cfg["rule_text"])
        self.state = dict(connected=False, busy=None, stage="", counts={})
        self.cam_count = -1
        self.photo = None
        self.asking = False
        self.run_file = None
        self.log_file = self._open_log()
        self.auto = dict(step=0, t0=time.time()) if args.autotest else None
        self._build()
        self.apply_rules(first=True)
        self.log("모드: %s. 팔과는 아직 통신하지 않았습니다." % MODE_KO[worker.mode])
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda e: self.stop())
        root.bind("<Control-q>", lambda e: self.close())
        root.bind("<space>", self.on_space)
        root.after(50, self.poll_camera)
        root.after(100, self.poll_events)

    # ---------------------------------------------------------------- 화면 구성
    def _build(self):
        tk = self.tk
        from tkinter import ttk
        root = self.root
        root.title("DOFBOT L2 고정 규칙 분류")
        root.configure(bg=BG)
        f = lambda size, bold=False: (FONT, size, "bold" if bold else "normal")
        left = tk.Frame(root, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(10, 6), pady=10)
        right = tk.Frame(root, bg=BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 10), pady=10)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        # 왼쪽: 카메라 + 기록
        self.cam_label = tk.Label(left, bg="#000000", fg=MUTED, text="카메라 여는 중", width=640, height=480, font=f(12))
        self.cam_label.pack()
        self.cam_text = tk.StringVar(value="")
        tk.Label(left, textvariable=self.cam_text, bg=BG, fg=MUTED, font=f(9), anchor="w").pack(fill="x")
        tk.Label(left, text="표시: 상자 색 = 목적 상자 (R 우측 / L 좌측 / C 중앙), N 정상 · D 결함, #번호 = 옮길 순서, 빨강 OUT = 닿지 않음",
                 bg=BG, fg=MUTED, font=f(9), anchor="w").pack(fill="x")
        self.log_text = tk.Text(left, height=9, width=78, bg=PANEL, fg=TEXT, font=f(9), state="disabled", wrap="word",
                                relief="flat")
        self.log_text.pack(fill="both", expand=True, pady=(6, 0))

        # 오른쪽: 규칙
        tk.Label(right, text="분류 규칙", bg=BG, fg=TEXT, font=f(12, True), anchor="w").pack(fill="x")
        self.rule_text = tk.Text(right, height=3, width=46, bg="#ffffff", fg="#101010", font=f(12), wrap="word",
                                 insertbackground="#101010")
        self.rule_text.insert("1.0", self.cfg["rule_text"])
        self.rule_text.pack(fill="x", pady=(2, 4))
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x")
        self.btn_rule = tk.Button(row, text="규칙 적용", font=f(10), command=self.apply_rules)
        self.btn_rule.pack(side="left")
        tk.Label(row, text="  예: 정상 제품은 우측, 결함 제품은 좌측 / 결함 병은 중앙 / 건전지는 제외",
                 bg=BG, fg=MUTED, font=f(9)).pack(side="left")
        self.rule_info = tk.Label(right, text="", bg=PANEL, fg=GREEN, font=f(10), anchor="w", justify="left", padx=8, pady=6,
                                  wraplength=470)
        self.rule_info.pack(fill="x", pady=(4, 8))

        # 오른쪽: 조작
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x")
        self.btn_connect = tk.Button(row, text="팔 연결", font=f(10), width=9, command=self.connect)
        self.btn_look = tk.Button(row, text="관측 자세로", font=f(10), width=10, command=self.look)
        self.btn_start = tk.Button(row, text="분류 시작", font=f(10, True), width=10, command=lambda: self.start(None))
        self.btn_one = tk.Button(row, text="한 개만", font=f(10), width=8, command=lambda: self.start(1))
        self.btn_stop = tk.Button(row, text="정지 (Esc)", font=f(10, True), width=10, bg="#b03030", fg="#ffffff",
                                  activebackground="#d04040", command=self.stop)
        for b in (self.btn_connect, self.btn_look, self.btn_start, self.btn_one, self.btn_stop):
            b.pack(side="left", padx=(0, 4))
        self.btn_close = tk.Button(row, text="종료 (Ctrl+Q)", font=f(10), width=12, command=self.close)
        self.btn_close.pack(side="right")
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(4, 0))
        self.var_step = tk.BooleanVar(value=self.worker.step)
        self.var_pause = tk.BooleanVar(value=self.worker.pause)
        kw = dict(bg=BG, fg=TEXT, selectcolor=PANEL, activebackground=BG, activeforeground=TEXT, font=f(9))
        tk.Checkbutton(row, text="한 관절씩 이동 (이동 규칙 기본 방식 · 끄면 단계마다 이어서 · 다시 연결하면 적용)", variable=self.var_step,
                       command=self.on_step, **kw).pack(side="left")
        tk.Checkbutton(row, text="내려가기·들어올리기 전 확인", variable=self.var_pause, command=self.on_pause, **kw).pack(side="left")
        self.state_text = tk.StringVar(value="팔 연결 안 됨")
        tk.Label(right, textvariable=self.state_text, bg=PANEL, fg=AMBER, font=f(11, True), anchor="w", padx=8, pady=5).pack(fill="x", pady=(6, 8))

        # 오른쪽: 결과
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x")
        tk.Label(row, text="분류 결과", bg=BG, fg=TEXT, font=f(12, True), anchor="w").pack(side="left")
        self.btn_clear = tk.Button(row, text="결과 지우기 (상자 비움)", font=f(9), command=self.clear_results)
        self.btn_clear.pack(side="right")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Treeview", font=(FONT, 10), rowheight=24, background=PANEL, fieldbackground=PANEL, foreground=TEXT)
        style.configure("Treeview.Heading", font=(FONT, 10, "bold"))
        cols = ("n", "name", "status", "dest") + C.STAGES + ("note",)
        heads = ("#", "물체", "판정", "상자") + C.STAGES + ("비고",)
        widths = (30, 120, 46, 46, 40, 40, 40, 40, 190)
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=12)
        for c, h, w in zip(cols, heads, widths):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w" if c in ("name", "note") else "center", stretch=(c == "note"))
        self.tree.tag_configure("ok", foreground=GREEN)
        self.tree.tag_configure("bad", foreground=RED)
        self.tree.tag_configure("run", foreground=AMBER)
        self.tree.pack(fill="both", expand=True, pady=(2, 4))
        self.tree.bind("<Double-1>", self.on_toggle)
        self.score_text = tk.StringVar(value="처리한 물체 없음")
        tk.Label(right, textvariable=self.score_text, bg=PANEL, fg=TEXT, font=f(11, True), anchor="w", padx=8, pady=5).pack(fill="x")
        tk.Label(right, text="파지·분류는 옮긴 뒤 원래 자리가 비었는지로 자동 판정합니다. 틀리면 그 칸을 두 번 눌러 O/X 를 바꾸세요.",
                 bg=BG, fg=MUTED, font=f(9), anchor="w", wraplength=480, justify="left").pack(fill="x")

    # ---------------------------------------------------------------- 규칙
    def apply_rules(self, first=False):
        text = self.rule_text.get("1.0", "end").strip()
        r = C.Rules(text)
        if r.errors:
            self.rule_info.configure(text="규칙 오류 (이전 규칙 유지): " + " / ".join(r.errors), fg=RED)
            return False
        if self.busy():
            self.rule_info.configure(text="동작 중에는 규칙을 바꿀 수 없습니다. 끝나거나 정지한 뒤 적용하세요.", fg=RED)
            return False
        self.rules = r
        warn = [C.DEST_KO[d] for d in sorted(set(d for _, d in r.table() if d not in (None, "skip")))
                if C.load_pick().BOX.get(d) is None]
        info = r.summary() + ("\n주의: %s 상자는 좌표가 없어 그 물체는 건너뜁니다 (sort_config.json boxes)" % ", ".join(warn) if warn else "")
        self.rule_info.configure(text=info, fg=AMBER if warn else GREEN)
        if not first:
            self.log("규칙 적용: " + text.replace("\n", " / "))
        return True

    def rule_dirty(self):
        return self.rule_text.get("1.0", "end").strip() != self.rules.text.strip()

    # ---------------------------------------------------------------- 조작
    def busy(self):
        return self.state.get("busy") is not None or not self.worker.cmds.empty()

    def confirm(self, title, text):
        if self.worker.mode != "execute" or self.auto:
            return True
        from tkinter import messagebox
        return messagebox.askokcancel(title, text, parent=self.root, icon="warning")

    def connect(self):
        if self.busy():
            return
        if self.confirm("팔 연결", "1~6번 각도를 읽습니다.\n재부팅 후 첫 통신 때는 읽기만 해도 팔이 움직일 수 있습니다.\n"
                                  "팔 아래를 비우고 떨어져 있습니까?\n(servo_ui 등 다른 구동 프로그램은 닫으세요)"):
            self.worker.request("connect")

    def look(self):
        if self.busy():
            return
        if self.confirm("관측 자세로 이동", "현재 자세에서 관측 자세로 팔이 움직입니다.\n그리퍼에 물체가 없고 팔 주변이 비어 있습니까?"):
            self.worker.request("look")

    def start(self, limit):
        if self.busy():
            return
        if self.rule_dirty() and not self.apply_rules():
            return
        n = limit or int(self.cfg["max_items"])
        if self.confirm("분류 시작", "팔이 물체를 집어 상자로 옮깁니다 (%s개까지).\n\n규칙\n%s\n\n팔 주변을 확인했습니까?"
                        % (n, self.rules.summary())):
            if self.run_file is None:
                d = os.path.join(HERE, "runs")
                if not os.path.isdir(d):
                    os.makedirs(d)
                self.run_file = os.path.join(d, "sort_%s_%s.csv" % (datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), self.worker.mode))
            self.worker.request("sort", n)

    def stop(self):
        self.worker.request("stop")

    def on_space(self, event):
        if not isinstance(self.root.focus_get(), self.tk.Text):
            self.stop()

    def on_step(self):
        self.worker.step = bool(self.var_step.get())
        if self.state.get("connected"):
            self.log("이동 방식 변경은 '팔 연결'을 다시 누르면 적용됩니다.")

    def on_pause(self):
        self.worker.pause = bool(self.var_pause.get())

    def clear_results(self):
        if self.busy():
            return
        self.worker.reset_results()
        self.tree.delete(*self.tree.get_children())
        self.score_text.set("처리한 물체 없음")
        self.run_file = None
        self.log("결과를 지웠습니다. 상자 안 자리도 처음부터 다시 셉니다 (상자를 비웠을 때 누르세요).")

    # ---------------------------------------------------------------- 결과 표
    def show_row(self, row):
        iid = "r%d" % row["n"]
        st = row["stages"]
        vals = (row["n"], row["name"], "정상" if row["status"] == "normal" else "결함", C.DEST_KO.get(row["dest"], "")) + \
            tuple(st[s] for s in C.STAGES) + (row["note"],)
        tag = "bad" if "X" in st.values() else ("ok" if st["분류"] == "O" else "run")
        if self.tree.exists(iid):
            self.tree.item(iid, values=vals, tags=(tag,))
        else:
            self.tree.insert("", "end", iid=iid, values=vals, tags=(tag,))
        self.tree.see(iid)
        self.refresh_score()

    def refresh_score(self):
        rows = self.worker.rows
        self.score_text.set(C.score_text(rows))
        if self.run_file and rows:
            try:
                with open(self.run_file, "w", encoding="utf-8-sig", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["n", "class", "판정", "상자", "score", "mat_X", "mat_Y"] + list(C.STAGES) + ["비고", "규칙"])
                    for r in rows:
                        it = r["item"]
                        w.writerow([r["n"], r["cls"], r["status"], r["dest"], "%.2f" % it["score"], "%.0f" % it["mat"][0], "%.0f" % it["mat"][1]] +
                                   [r["stages"][s] for s in C.STAGES] + [r["note"], self.rules.text.replace("\n", " / ")])
            except (IOError, OSError) as exc:
                self.log("결과 파일 저장 실패: %s" % exc)

    def on_toggle(self, event):
        """파지·분류 칸을 두 번 누르면 O/X 를 바꾼다 (자동 판정이 틀렸을 때)."""
        iid, col = self.tree.identify_row(event.y), self.tree.identify_column(event.x)
        if not iid or self.busy():
            return
        cols = ("n", "name", "status", "dest") + C.STAGES + ("note",)
        name = cols[int(col[1:]) - 1]
        if name not in ("파지", "분류"):
            return
        row = [r for r in self.worker.rows if "r%d" % r["n"] == iid]
        if not row:
            return
        row = row[0]
        row["stages"][name] = "X" if row["stages"][name] == "O" else "O"
        if name == "파지" and row["stages"]["파지"] == "X":
            row["stages"]["분류"] = "X"
        if "사람이 고침" not in row["note"]:
            row["note"] = (row["note"] + " " if row["note"] else "") + "사람이 고침"
        self.show_row(row)

    # ---------------------------------------------------------------- 카메라
    def overlay(self, frame):
        import cv2
        vis = frame.copy()
        moving = self.state.get("busy") in ("sort", "look") and not self.vision.live
        if moving:
            cv2.putText(vis, "ARM MOVING - detection paused", (8, 470), 0, 0.5, (0, 200, 255), 1)
            return vis
        for it in list(self.vision.items):
            x0, y0, x1, y1 = [int(v) for v in it["box"]]
            st = "N" if it["status"] == "normal" else "D"
            if it["ok"]:
                c = DEST_BGR[it["dest"]]
                text = "#%d %s %s>%s" % (it.get("rank", 0), it["cls"], st, DEST_TAG[it["dest"]])
            elif it["dest"] in (None, "skip") or it["xy"] is None:
                c, text = (150, 150, 150), "%s %s skip" % (it["cls"], st)
            elif it["gp"] is None and it["note"].startswith("닿지"):
                c, text = (0, 0, 255), "%s %s OUT" % (it["cls"], st)
            else:
                c, text = (150, 150, 150), "%s %s no box" % (it["cls"], st)
            cv2.rectangle(vis, (x0, y0), (x1, y1), c, 2)
            if it.get("lying"):                                   # 누운 병: 축(선)과 집는 점(원), 병목 쪽 끝은 표시하지 않는다
                e0, e1, g = [(int(q[0]), int(q[1])) for q in it["lying"]["ends_px"]]
                cv2.line(vis, e0, e1, (255, 0, 255), 2)
                cv2.circle(vis, g, 6, (0, 0, 255), -1)
                text += " LYING r%d" % it["spec"]["roll"]
            ty = y0 - 5 if y0 > 16 else y1 + 14
            cv2.putText(vis, text, (x0, ty), 0, 0.45, (0, 0, 0), 3)
            cv2.putText(vis, text, (x0, ty), 0, 0.45, c, 1)
        return vis

    def poll_camera(self):
        started = time.monotonic()
        frame, count, status, fps = self.camera.latest()
        if frame is not None and count != self.cam_count:
            self.cam_count = count
            from camera_view import frame_to_photo
            self.photo = frame_to_photo(self.root, self.overlay(frame), 640, 480)
            self.cam_label.configure(image=self.photo, text="", width=640, height=480)
        n = len(self.vision.items)
        self.cam_text.set("%s · %.1f fps · 검출 %d개 (%.0f ms)%s" % (status, fps, n, self.vision.ms,
                          "" if self.vision.error is None else " · 모델 오류"))
        spent = int((time.monotonic() - started) * 1000)
        self.root.after(max(15, int(1000 / self.args.view_fps) - spent), self.poll_camera)

    # ---------------------------------------------------------------- 이벤트
    def poll_events(self):
        try:
            while True:
                ev = self.events.get_nowait()
                if ev[0] == "log":
                    self.log(ev[1])
                elif ev[0] == "state":
                    self.state = ev[1]
                    self.show_state()
                elif ev[0] == "row":
                    self.show_row(ev[1])
                elif ev[0] == "ask":
                    from tkinter import messagebox
                    ev[2].put(bool(messagebox.askokcancel("단계 확인", ev[1], parent=self.root)))
        except queue.Empty:
            pass
        if self.auto:
            self.autotest()
        self.root.after(80, self.poll_events)

    def show_state(self):
        s = self.state
        if not s["connected"]:
            text = "팔 연결 안 됨" if s["busy"] is None else "연결 중"
        elif s["busy"] is None:
            text = "대기 (팔 연결됨, %s)" % ("한 관절씩" if s.get("step") else "단계마다 이어서 이동")
        else:
            text = "동작 중: %s" % (s["stage"] or s["busy"])
        c = s.get("counts") or {}
        self.state_text.set("%s   |   상자 우측 %d · 좌측 %d · 중앙 %d" % (text, c.get("right", 0), c.get("left", 0), c.get("center", 0)))
        idle = s["busy"] is None
        for b in (self.btn_connect, self.btn_rule, self.btn_clear):
            b.configure(state="normal" if idle else "disabled")
        for b in (self.btn_look, self.btn_start, self.btn_one):
            b.configure(state="normal" if idle and s["connected"] else "disabled")

    def _open_log(self):
        """기록 칸의 내용을 runs/log_날짜_시각_모드.txt 에도 남긴다 (2026-11-26, 실행 뒤에 명령 간격 등을 확인하려고).
        runs/ 는 git 에 올라가지 않는다. 파일을 못 열면 화면과 터미널에만 남긴다."""
        try:
            d = os.path.join(HERE, "runs")
            if not os.path.isdir(d):
                os.makedirs(d)
            name = "log_%s_%s.txt" % (datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), self.worker.mode)
            return io.open(os.path.join(d, name), "a", encoding="utf-8")
        except (IOError, OSError):
            return None

    def log(self, message):
        line = "{}  {}".format(datetime.datetime.now().strftime("%H:%M:%S"), message)
        print(line, file=sys.stderr, flush=True)
        if self.log_file is not None:
            try:
                self.log_file.write(u"%s\n" % line)
                self.log_file.flush()
            except (IOError, OSError, ValueError):
                self.log_file = None
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def autotest(self):
        """--autotest N: 연결 → N개 분류 → 결과 확인 → 닫기 (selftest_sort.py --ui 용)"""
        a = self.auto
        if a["step"] == 0 and self.vision.ready.is_set():
            self.connect()
            a["step"] = 1
        elif a["step"] == 1 and self.state.get("connected") and not self.busy():
            self.start(self.args.autotest)
            a["step"], a["t1"] = 2, time.time()
        elif a["step"] == 2 and time.time() - a["t1"] > 2 and not self.busy():
            rows = self.worker.rows
            ok = len(rows) == self.args.autotest and all(r["stages"]["분류"] == "O" for r in rows) \
                and len(self.tree.get_children()) == len(rows)
            self.exit_code = 0 if ok else 1
            a["step"] = 3
            self.close()
        elif time.time() - a["t0"] > 300:
            self.exit_code = 2
            a["step"] = 3
            self.close()

    exit_code = 0
    closing = False

    def close(self):
        """종료 버튼·Ctrl+Q·창의 X. 팔이 동작 중이면 확인 뒤 정지하고, 작업 스레드·검출 스레드·카메라를 닫은 뒤 창을 닫는다."""
        if self.closing:
            return                                                   # 이미 종료 중
        if self.busy() and self.worker.mode == "execute":
            from tkinter import messagebox
            if not messagebox.askokcancel("종료", "팔이 동작 중입니다. 정지하고 종료할까요?", parent=self.root):
                return
        self.closing = True
        self.btn_close.configure(state="disabled")
        self.log("종료합니다. 팔은 지금 위치에 있습니다.")
        self.root.update_idletasks()
        self.worker.request("stop")
        self.worker.request("quit")
        self.worker.join(8)
        # 검출 스레드가 TensorRT 를 정리하는 동안 프로세스가 끝나면 abort 되므로 끝날 때까지 기다린다
        self.vision.shutdown()
        self.vision.join(10)
        self.camera.shutdown()
        if hasattr(self.camera, "join") and self.camera.is_alive():
            self.camera.join(3)
        self.auto = None
        self.root.destroy()


def main():
    p = argparse.ArgumentParser(description="DOFBOT L2 고정 규칙 분류 화면 v2 (단계마다 이어서 움직임)")
    p.add_argument("--execute", action="store_true", help="실제 팔을 움직인다 (없으면 가짜 팔)")
    p.add_argument("--sim", action="store_true", help="가상 장면 + 가짜 팔 (카메라·모델도 쓰지 않음)")
    p.add_argument("--step", action="store_true", help="한 관절씩 움직인다 (이동 규칙의 기본 방식. 없으면 단계마다 관절을 함께 이어서 움직이는 예외 모드)")
    p.add_argument("--speed", type=float, default=30.0, help="관절 속도 deg/s (기본 30. 상한은 sort_config.json 의 motion.max_speed, 한 관절씩은 30)")
    p.add_argument("--model", default=None, help="YOLO 엔진 (기본: 가장 최근 v2 모델, 없으면 초기 모델)")
    p.add_argument("--config", default=C.CONFIG_PATH)
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--view-fps", type=float, default=12.0)
    p.add_argument("--sim-fast", type=float, default=4.0, help="--sim 에서 이어서 움직일 때 시간 단축 배율")
    p.add_argument("--pause", action="store_true", help="내려가기·들어올리기 전 확인 창")
    p.add_argument("--autotest", type=int, default=0, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.execute and a.sim:
        sys.exit("--execute 와 --sim 은 함께 쓸 수 없습니다.")
    mode = "execute" if a.execute else ("sim" if a.sim else "dry")

    cfg = C.load_config(a.config)
    C.load_pick(real_arm=a.execute)
    changed = C.apply_config(cfg)
    events = queue.Queue()
    world = None
    if mode == "sim":
        import sim_world
        world = camera = sim_world.SimWorld(cfg)
        make_detector = lambda: sim_world.SimDetector(world)
    else:
        from camera_view import Camera
        camera = Camera(a.camera)
        model = a.model or C.default_model()
        make_detector = lambda: C.YoloDetector(model)

    prepare_display()
    import tkinter as tk
    root = tk.Tk()
    holder = {}
    vision = C.VisionThread(camera, make_detector, lambda: holder["ui"].rules, cfg, events)
    worker = C.SortWorker(events, vision, cfg, mode=mode, world=world, step=a.step, speed=min(C.SPEED_MAX, a.speed),
                          tscale=a.sim_fast if mode == "sim" else 1.0)
    worker.pause = a.pause
    ui = holder["ui"] = SortUI(root, a, cfg, camera, vision, worker, events)
    if changed:
        ui.log("sort_config.json 으로 바꾼 값: " + ", ".join(changed))
    if mode != "sim":
        ui.log("모델: %s" % (a.model or C.default_model()))
    camera.start()
    vision.start()
    worker.start()
    root.mainloop()
    sys.exit(ui.exit_code)


if __name__ == "__main__":
    main()
