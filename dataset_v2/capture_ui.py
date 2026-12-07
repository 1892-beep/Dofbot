#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""고정 시점 데이터셋(v2) 촬영 화면. 카메라 영상 위에 촬영 계획(칸·물체·각도·자세)을 겹쳐 보여 주고,
Space 로 저장하면 바로 자동 라벨링해서 결과를 보여 준다. Enter 로 확정하면 다음 장면으로 넘어간다.
로봇팔은 움직이지 않는다 (카메라만 쓴다). 팔은 미리 servo_ui 로 관측 자세(LOOK)에 두고 servo_ui 를 닫는다.

    cd ~/src/dataset_v2
    python3 make_plan.py                       # 처음 한 번
    python3 capture_ui.py                      # Jetson 모니터(DISPLAY=:1)에 창이 뜬다
    python3 capture_ui.py --session S22        # 그 세션부터
    python3 capture_ui.py --no-model           # 기존 YOLO 모델 없이 배경 비교만으로 자동 라벨
    python3 capture_ui.py --check-pose         # 시작할 때 서보 1~5 를 읽어 관측 자세인지 확인 (읽기만, 이동 없음)
    python3 capture_ui.py --fake               # 카메라 대신 합성 영상 (화면·흐름 시험용)

키
  Space  촬영 → 자동 라벨 → 미리보기        Enter  저장 확정 → 다음 장면       Esc(미리보기 중)  취소
  n / p  다음 / 이전 장면                     j      아직 안 찍은 다음 장면       s  장면 건너뜀 표시
  b      현재 세션 배경 사진 다시 찍기 (배경 장면으로 이동)                      g  장면 번호 입력
  F11    전체 화면                            q      종료

저장 (--root, 기본은 plan_config.yaml 의 root)
  images/{세션}/{장면}.jpg  labels/{세션}/{장면}.txt(11클래스 YOLO)  review/{세션}/{장면}.jpg  background/{세션}.jpg  captures.csv
"""
from __future__ import print_function
import argparse
import datetime
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SERVO_UI = os.path.join(os.path.dirname(HERE), "servo_ui")
for _p in (HERE, SERVO_UI):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v2_common import load_config, load_classes, Store, scenes_of, IMG_W, IMG_H  # noqa: E402
from geometry import SceneGeom  # noqa: E402
import auto_label  # noqa: E402

DEFAULT_MODEL = os.path.expanduser("~/dofbot_ai/yolo_v5n_initial/last.engine")
FONT = "Noto Sans CJK KR"
BG, PANEL, TEXT, MUTED = "#121a26", "#1c293a", "#eef4ff", "#abbcd0"
GREEN, RED, AMBER, BLUE = "#63dfb0", "#ff9696", "#ffd180", "#8cc8ff"
BLUR_WARN = 40.0           # Laplacian 분산이 이보다 낮으면 흐림 경고 (매트 무늬가 있어 보통 200 이상)
LOOK_TOL = 3               # --check-pose: 관측 자세와 이만큼 넘게 다르면 경고(도)
POSE_CODE = {"세움": "UP", "누움": "LAY", "평평": "FLAT", "뒤집음": "INV", "놓음": ""}
CELL_COLOR = (90, 90, 90)


def prepare_display():
    os.environ.setdefault("DISPLAY", ":1")
    if hasattr(os, "getuid"):
        auth = "/run/user/{}/gdm/Xauthority".format(os.getuid())
        if "XAUTHORITY" not in os.environ and os.path.exists(auth):
            os.environ["XAUTHORITY"] = auth


def blur_score(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


# ----------------------------------------------------------------- 가짜 카메라 (시험용)
class FakeCamera(object):
    """계획대로 색 타원을 배경 위에 그린 합성 영상. ui.current_items() 를 보고 그린다."""

    def __init__(self, geom):
        self.geom = geom
        rng = np.random.RandomState(3)
        self.bg = cv2.GaussianBlur(rng.randint(120, 200, (IMG_H, IMG_W, 3)).astype(np.uint8), (7, 7), 0)
        self.items_fn = lambda: []
        self.count = 0
        self.status = "가짜 카메라"
        self.fps = 15.0

    def latest(self):
        f = self.bg.copy()
        cols = [(30, 30, 200), (30, 200, 30), (200, 30, 30), (200, 200, 30), (30, 200, 200), (200, 30, 200), (20, 20, 20)]
        for n, it in enumerate(sorted(self.items_fn(), key=lambda r: -self.geom.cell_xy(r["cell"])[1])):
            x0, y0, x1, y1 = [int(v) for v in self.geom.expected_box(it["item"], it["pose"], it["cell"], it["angle"])]
            cx, cy, w, h = (x0 + x1) // 2 + 4, (y0 + y1) // 2 - 3, x1 - x0, y1 - y0
            cv2.ellipse(f, (cx, cy), (max(2, w // 2), max(2, h // 2)), 0, 0, 360, cols[n % len(cols)], -1)
        self.count += 1
        return f, self.count, self.status, self.fps

    def start(self):
        pass

    def shutdown(self):
        pass


# ----------------------------------------------------------------- 자동 라벨 스레드
class LabelWorker(threading.Thread):
    """촬영한 프레임을 받아 auto_label.label_scene 을 돌린다. YOLO 모델은 이 스레드가 만들고 소유한다."""

    def __init__(self, model, geom, classes, events):
        threading.Thread.__init__(self, name="label")
        self.daemon = True
        self.model, self.geom, self.classes, self.events = model, geom, classes, events
        self.jobs = queue.Queue()
        self.yolo = None

    def run(self):
        if self.model:
            try:
                self.yolo = auto_label.Yolo(self.model)
                self.events.put(("log", "YOLO 후보 모델 준비됨: {} ({})".format(os.path.basename(self.model), self.yolo.det.backend)))
            except Exception as exc:                                        # 모델이 없어도 배경 비교로 계속
                self.events.put(("log", "YOLO 모델을 쓰지 못함(배경 비교만 사용): {}".format(exc)))
        while True:
            job = self.jobs.get()
            if job is None:
                break
            frame, items, bg, token = job
            try:
                result = auto_label.label_scene(frame, items, self.geom, self.classes, bg=bg, yolo=self.yolo)
            except Exception as exc:
                result = dict(labels=[], matches=[], missing=list(items), leftovers=[], status="review",
                              reasons=["자동 라벨 오류: {}".format(exc)], method="error")
            self.events.put(("labeled", token, result))
        if self.yolo:
            # TensorRT 객체는 만든 스레드에서 지운다 (프로세스 종료 때 다른 스레드에서 정리되면 abort)
            self.yolo.close()
            self.yolo = None
            import gc
            gc.collect()

    def submit(self, frame, items, bg, token):
        self.jobs.put((frame, items, bg, token))

    def shutdown(self):
        self.jobs.put(None)


# ----------------------------------------------------------------- 관측 자세 확인 (읽기만)
def check_pose(log):
    """서보 1~5 를 한 번 읽어 dofbot_arm.LOOK 과 비교한다. hardware.lock 을 잠시 잡는다. 이동 명령은 없다."""
    import fcntl
    from arm_io import make_arm, ServoBus
    sys.path.insert(0, os.path.expanduser("~/src/calib/homography"))
    from dofbot_arm import LOOK
    lock_path = os.path.expanduser("~/dofbot_coordination/hardware.lock")
    lock = open(lock_path, "r") if os.path.isfile(lock_path) else None
    if lock is not None:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except IOError:
            log("다른 프로그램이 팔과 통신 중(hardware.lock). 자세 확인을 건너뜀")
            return None
    try:
        bus = ServoBus(make_arm())
        bad, read = [], []
        for j in range(1, 6):
            r = bus.read(j)
            read.append(r["angle"])
            if r["angle"] is None:
                bad.append("{}번 읽기 실패({})".format(j, r["status"]))
            elif abs(r["angle"] - LOOK[j - 1]) > LOOK_TOL:
                bad.append("{}번 {}° (관측 자세 {}°)".format(j, r["angle"], LOOK[j - 1]))
        bus.close()
    finally:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
    log("서보 1~5 읽음: {}".format(read))
    if bad:
        log("⚠ 관측 자세가 아님: " + ", ".join(bad) + " → 좌표 투영·자동 라벨이 어긋난다. servo_ui 로 관측 자세로 맞출 것")
        return False
    log("관측 자세 확인됨 (±{}°)".format(LOOK_TOL))
    return True


# ----------------------------------------------------------------- 화면
class CaptureUI(object):
    def __init__(self, root, cfg, store, geom, classes, camera, labeler, args):
        self.root, self.cfg, self.store, self.geom, self.cl = root, cfg, store, geom, classes
        self.camera, self.labeler, self.args = camera, labeler, args
        self.events = labeler.events
        self.scenes = scenes_of(store.load_plan())
        self.index = {s: i for i, (s, _) in enumerate(self.scenes)}
        self.captures = store.load_captures()
        self.idx = 0
        if args.session:
            self.idx = next((i for i, (s, info) in enumerate(self.scenes) if info["session"] == args.session), 0)
        elif args.scene and args.scene in self.index:
            self.idx = self.index[args.scene]
        else:
            self.idx = self.first_undone()
        self.preview = None            # (frame, result, token, blur) 촬영 후 확정 전
        self.token = 0
        self.waiting = False
        self.photo = None
        self.cam_count = -1
        self.bg_cache = {}
        self.pose_ok = None
        root.title("Dofbot 데이터셋 촬영 (v2, 고정 시점)")
        root.configure(bg=BG)
        root.bind("<space>", lambda e: self.capture())
        root.bind("<Return>", lambda e: self.confirm())
        root.bind("<Escape>", lambda e: self.cancel_preview())
        root.bind("<Key-n>", lambda e: self.goto(self.idx + 1))
        root.bind("<Key-p>", lambda e: self.goto(self.idx - 1))
        root.bind("<Key-j>", lambda e: self.goto(self.first_undone(self.idx + 1)))
        root.bind("<Key-s>", lambda e: self.skip())
        root.bind("<Key-b>", lambda e: self.goto_background())
        root.bind("<Key-g>", lambda e: self.ask_goto())
        root.bind("<Key-q>", lambda e: self.close())
        root.bind("<F11>", lambda e: root.attributes("-fullscreen", not root.attributes("-fullscreen")))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._build()
        self.show_scene()
        self.update_counts()
        self.poll_camera()
        self.poll_events()

    # ---------------------------------------------------------- 레이아웃
    def _build(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT, font=(FONT, 11), rowheight=24)
        style.configure("Treeview.Heading", background=BG, foreground=MUTED, font=(FONT, 10))
        left = tk.Frame(self.root, bg=BG)
        left.pack(side="left", fill="both", padx=8, pady=8)
        self.cam_label = tk.Label(left, bg="black", width=IMG_W, height=IMG_H, text="카메라 여는 중", fg=MUTED, font=(FONT, 14))
        self.cam_label.pack()
        self.cam_text = tk.StringVar(value="")
        tk.Label(left, textvariable=self.cam_text, bg=BG, fg=MUTED, font=(FONT, 10), anchor="w").pack(fill="x")
        self.status_text = tk.StringVar(value="Space = 촬영")
        tk.Label(left, textvariable=self.status_text, bg=PANEL, fg=TEXT, font=(FONT, 13, "bold"), anchor="w",
                 padx=8, pady=6, wraplength=IMG_W, justify="left").pack(fill="x", pady=(4, 0))
        self.log_text = tk.Text(left, height=7, bg=PANEL, fg=MUTED, font=(FONT, 9), state="disabled", wrap="word")
        self.log_text.pack(fill="x", pady=(4, 0))

        right = tk.Frame(self.root, bg=BG, width=520)
        right.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=8)
        self.scene_text = tk.StringVar()
        tk.Label(right, textvariable=self.scene_text, bg=BG, fg=TEXT, font=(FONT, 15, "bold"), anchor="w", justify="left").pack(fill="x")
        self.light_text = tk.StringVar()
        tk.Label(right, textvariable=self.light_text, bg=BG, fg=AMBER, font=(FONT, 12), anchor="w", justify="left",
                 wraplength=500).pack(fill="x")
        cols = ("item", "cell", "angle", "pose", "note")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=8)
        for c, w, t in zip(cols, (150, 50, 50, 60, 180), ("물체", "칸", "각도", "자세", "비고")):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="x", pady=(6, 2))
        self.tree.tag_configure("defect", foreground=RED)
        self.grid_text = tk.Label(right, bg=PANEL, fg=TEXT, font=("DejaVu Sans Mono", 10), justify="left", anchor="w", padx=8, pady=4)
        self.grid_text.pack(fill="x", pady=(2, 6))
        self.progress_text = tk.StringVar()
        tk.Label(right, textvariable=self.progress_text, bg=BG, fg=BLUE, font=(FONT, 12), anchor="w", justify="left").pack(fill="x")
        self.count_label = tk.Label(right, bg=PANEL, fg=TEXT, font=("DejaVu Sans Mono", 10), justify="left", anchor="nw", padx=8, pady=6)
        self.count_label.pack(fill="both", expand=True, pady=(4, 4))
        btns = tk.Frame(right, bg=BG)
        btns.pack(fill="x")
        for text, cmd in (("촬영 (Space)", self.capture), ("확정 (Enter)", self.confirm), ("이전 (p)", lambda: self.goto(self.idx - 1)),
                          ("다음 (n)", lambda: self.goto(self.idx + 1)), ("안 찍은 곳 (j)", lambda: self.goto(self.first_undone(self.idx + 1))),
                          ("배경 (b)", self.goto_background), ("종료 (q)", self.close)):
            tk.Button(btns, text=text, command=cmd, bg=PANEL, fg=TEXT, activebackground=BLUE, font=(FONT, 10), relief="flat",
                      padx=6, pady=3).pack(side="left", padx=2)

    # ---------------------------------------------------------- 장면 이동
    def scene(self):
        return self.scenes[self.idx]

    def current_items(self):
        return self.scene()[1]["items"]

    def first_undone(self, start=0):
        for i in range(start, len(self.scenes)):
            if self.scenes[i][0] not in self.captures:
                return i
        return min(start, len(self.scenes) - 1)

    def goto(self, i):
        if self.preview is not None:
            self.log("미리보기 중입니다. Enter 로 확정하거나 Esc 로 취소하세요")
            return
        self.idx = max(0, min(len(self.scenes) - 1, i))
        self.show_scene()

    def goto_background(self):
        sess = self.scene()[1]["session"]
        for i, (s, info) in enumerate(self.scenes):
            if info["session"] == sess and info["scene_type"] == "background":
                self.goto(i)
                return
        self.log("이 세션에는 배경 장면이 없습니다 (plan_config.yaml scene_mix background)")

    def ask_goto(self):
        if self.preview is not None:
            return
        top = tk.Toplevel(self.root)
        top.title("장면으로 이동")
        tk.Label(top, text="장면 이름 (예: S22_sc05) 또는 번호:", font=(FONT, 11)).pack(padx=10, pady=6)
        e = tk.Entry(top, font=(FONT, 12))
        e.pack(padx=10, pady=4)
        e.focus_set()

        def go(_ev=None):
            v = e.get().strip()
            top.destroy()
            if v in self.index:
                self.goto(self.index[v])
            elif v.isdigit():
                self.goto(int(v) - 1)
            else:
                self.log("없는 장면: " + v)
        e.bind("<Return>", go)
        tk.Button(top, text="이동", command=go).pack(pady=6)

    def skip(self):
        if self.preview is not None:
            return
        scene, info = self.scene()
        row = dict(scene=scene, session=info["session"], split=info["split"], light=info["light"], scene_type=info["scene_type"],
                   file="", label_file="", captured_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), blur="",
                   planned_classes11=" ".join(str(it["class11"]) for it in info["items"]), n_boxes=0,
                   label_status="skipped", label_method="", note="건너뜀")
        self.store.save_capture(row)
        self.captures[scene] = row
        self.log("{} 건너뜀으로 표시".format(scene))
        self.goto(self.idx + 1)

    def show_scene(self):
        scene, info = self.scene()
        done = self.captures.get(scene)
        state = ""
        if done:
            state = "  [찍음 {} · {}]".format(done.get("label_status", ""), done.get("captured_at", "")[5:16])
        self.scene_text.set("{}  ({}/{})  유형: {}{}".format(scene, self.idx + 1, len(self.scenes), info["scene_type"], state))
        self.light_text.set("세션 {} · 조명: {}   ← 세션이 바뀌면 조명을 바꾸고 배경부터 찍는다".format(info["session"], info["light"]))
        for i in self.tree.get_children():
            self.tree.delete(i)
        for it in info["items"]:
            tag = ("defect",) if int(it["class11"]) in self.cl.defect_of else ()
            self.tree.insert("", "end", values=(("★ " if tag else "") + it["item"], it["cell"],
                                                 "{}°".format(it["angle"]) if it["angle"] != "" else "-", it["pose"], it["note"]), tags=tag)
        if info["scene_type"] == "background":
            self.tree.insert("", "end", values=("(물체 없음) 작업 영역을 모두 비운다", "", "", "", "배경 사진"))
        self.grid_text.configure(text=self.grid_picture(info["items"]))
        bg_ok = os.path.exists(self.store.background(info["session"]))
        hint = "Space = 촬영"
        if info["scene_type"] != "background" and not bg_ok:
            hint = "⚠ 이 세션의 배경 사진이 없습니다. b 를 눌러 배경부터 찍으세요 (자동 라벨의 배경 비교용)"
        self.status_text.set(hint)
        self.update_progress()

    def grid_picture(self, items):
        from dataset_common import pad
        rows = list(self.cfg["grid"]["rows"])
        cols = list(self.cfg["grid"]["cols"])
        cells = [it["cell"] for it in items if it.get("cell")]
        if cells and not all(c[0] in rows and c[1:] in cols for c in cells):
            # 보충 설정의 다른 격자(P3 보강 등): 그 칸 이름이 있는 설정의 격자로 그린다
            from v2_common import known_grid
            gc, gr = known_grid(self.cfg)
            cols = sorted((k for k in gc if any(c[1:] == k for c in cells) or k in self.cfg["grid"]["cols"]), key=lambda k: gc[k])
            rows = sorted((k for k in gr if any(c[0] == k for c in cells) or k in self.cfg["grid"]["rows"]), key=lambda k: gr[k])
            cols = [k for k in cols if any(c[1:] == k for c in cells)] or cols
            rows = [k for k in rows if any(c[0] == k for c in cells)] or rows
        at = {}
        for it in items:
            at[it["cell"]] = ("*" if int(it["class11"]) in self.cl.defect_of else "") + it["item"][:6]
        W = 14
        lines = ["      " + "".join(pad(" 열" + c, W) for c in cols) + "  (로봇 뒤에서 본 그림, 화면에서는 위아래 반대)"]
        for r in reversed(rows):
            cells = "".join(pad(" " + at.get(r + c, "·"), W) for c in cols)
            tail = "  ← 먼 쪽(화면 위)" if r == rows[-1] else ("  ← 로봇 쪽(화면 아래)" if r == rows[0] else "")
            lines.append("  {}행 {}{}".format(r, cells, tail))
        lines.append("      " + " " * (W * len(cols) // 2 - 4) + "[ 로봇 ]")
        return "\n".join(lines)

    # ---------------------------------------------------------- 진행 상황·집계
    def update_progress(self):
        sess = self.scene()[1]["session"]
        total = len(self.scenes)
        done = sum(1 for s, _ in self.scenes if s in self.captures and self.captures[s].get("label_status") not in ("skipped",))
        s_total = sum(1 for s, i in self.scenes if i["session"] == sess)
        s_done = sum(1 for s, i in self.scenes if i["session"] == sess and s in self.captures and self.captures[s].get("label_status") != "skipped")
        review = sum(1 for s in self.captures.values() if s.get("label_status") == "review")
        self.progress_text.set("찍은 장면: 이 세션 {}/{} · 전체 {}/{} · 확인 필요(review) {}".format(s_done, s_total, done, total, review))

    def update_counts(self):
        counts, files = self.store.count_labels(len(self.cl.names11))
        planned = [0] * len(self.cl.names11)
        for _s, info in self.scenes:
            for it in info["items"]:
                planned[int(it["class11"])] += 1
        lines = ["라벨 파일 {}개 · 클래스별 박스 수 (찍음 / 계획)".format(files)]
        for cid, name in enumerate(self.cl.names11):
            bar = "#" * min(30, int(30.0 * counts[cid] / planned[cid])) if planned[cid] else ""
            lines.append("{:>2} {:<13} {:>4} / {:<4} {}".format(cid, name, counts[cid], planned[cid], bar))
        self.count_label.configure(text="\n".join(lines))
        self.update_progress()

    # ---------------------------------------------------------- 촬영·라벨·저장
    def capture(self):
        if self.waiting:
            return
        frame, count, status, _fps = self.camera.latest()
        if frame is None:
            self.log("카메라 프레임이 없습니다: " + status)
            return
        if self.preview is not None:
            self.log("다시 촬영")
        scene, info = self.scene()
        frame = frame.copy()
        blur = blur_score(frame)
        self.token += 1
        if info["scene_type"] == "background":
            result = dict(labels=[], matches=[], missing=[], leftovers=[], status="ok", reasons=[], method="background")
            self.preview = (frame, result, self.token, blur)
            self.show_preview()
            return
        bg = self.background(info["session"])
        if bg is None:
            self.log("⚠ 배경 사진 없음: 배경 비교 없이 YOLO 후보만 씀 (b 로 배경을 먼저 찍는 것이 좋음)")
        self.waiting = True
        self.preview = (frame, None, self.token, blur)
        self.status_text.set("자동 라벨링 중…")
        self.labeler.submit(frame, info["items"], bg, self.token)

    def background(self, session):
        path = self.store.background(session)
        if path not in self.bg_cache:
            self.bg_cache[path] = cv2.imread(path) if os.path.exists(path) else None
        return self.bg_cache[path]

    def on_labeled(self, token, result):
        self.waiting = False
        if self.preview is None or self.preview[2] != token:
            return
        frame, _r, tok, blur = self.preview
        self.preview = (frame, result, tok, blur)
        self.show_preview()

    def show_preview(self):
        frame, result, _tok, blur = self.preview
        vis = auto_label.draw_result(frame, result, self.cl, self.geom)
        self.set_image(vis)
        msg = "라벨 {} ({}) 박스 {}개 · 흐림 점수 {:.0f}".format(result["status"].upper(), result["method"], len(result["labels"]), blur)
        if blur < BLUR_WARN:
            msg += " ⚠ 흐림"
        if result["reasons"]:
            msg += "\n" + " / ".join(result["reasons"])
        msg += "\nEnter = 저장 확정 → 다음 장면,   Space = 다시 촬영,   Esc = 취소"
        self.status_text.set(msg)

    def cancel_preview(self):
        if self.preview is not None:
            self.preview = None
            self.waiting = False
            self.status_text.set("취소. Space = 촬영")

    def confirm(self):
        if self.preview is None or self.preview[1] is None:
            return
        frame, result, _tok, blur = self.preview
        scene, info = self.scene()
        sess = info["session"]
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        img = self.store.image(sess, scene)
        os.makedirs(os.path.dirname(img), exist_ok=True)
        cv2.imwrite(img, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        auto_label.write_label(self.store.label(sess, scene), result["labels"], frame.shape[1], frame.shape[0])
        rev = self.store.review(sess, scene)
        os.makedirs(os.path.dirname(rev), exist_ok=True)
        cv2.imwrite(rev, auto_label.draw_result(frame, result, self.cl, self.geom), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if info["scene_type"] == "background":
            bgp = self.store.background(sess)
            os.makedirs(os.path.dirname(bgp), exist_ok=True)
            cv2.imwrite(bgp, frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
            self.bg_cache[bgp] = frame
        row = dict(scene=scene, session=sess, split=info["split"], light=info["light"], scene_type=info["scene_type"],
                   file=os.path.relpath(img, self.store.root), label_file=os.path.relpath(self.store.label(sess, scene), self.store.root),
                   captured_at=now, blur="{:.1f}".format(blur), planned_classes11=" ".join(str(it["class11"]) for it in info["items"]),
                   n_boxes=len(result["labels"]), label_status=result["status"], label_method=result["method"],
                   note="; ".join(result["reasons"]))
        self.store.save_capture(row)
        self.captures[scene] = row
        self.preview = None
        self.log("{} 저장 (박스 {}, {}){}".format(scene, len(result["labels"]), result["status"],
                                             "  ← review 폴더 그림을 보고 라벨을 손봐야 함" if result["status"] == "review" else ""))
        self.update_counts()
        self.goto(self.first_undone(self.idx + 1) if self.idx + 1 < len(self.scenes) else self.idx)
        if self.idx == len(self.scenes) - 1 and scene in self.captures and all(s in self.captures for s, _ in self.scenes):
            self.status_text.set("모든 장면을 찍었습니다. review 가 있으면 review/ 폴더를 확인하고 export_dataset.py 를 실행하세요")

    # ---------------------------------------------------------- 화면 갱신
    def overlay(self, frame):
        """계획 안내 그리기: 칸 테두리, 물체 기대 박스, 이름·칸·각도 화살표"""
        vis = frame.copy()
        scene, info = self.scene()
        for cell in [r + c for r in self.cfg["grid"]["rows"] for c in self.cfg["grid"]["cols"]]:
            poly = self.geom.cell_polygon(cell).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [poly], True, CELL_COLOR, 1, cv2.LINE_AA)
            p = poly[0, 0]
            cv2.putText(vis, cell, (int(p[0]) + 3, int(p[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        for it in info["items"]:
            cid = int(it["class11"])
            color = (0, 60, 255) if cid in self.cl.defect_of else (255, 200, 60)
            x0, y0, x1, y1 = [int(round(v)) for v in self.geom.expected_box(it["item"], it["pose"], it["cell"], it["angle"])]
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
            if it["angle"] != "":
                a, b = self.geom.heading(it["cell"], it["angle"])
                cv2.arrowedLine(vis, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, 2, cv2.LINE_AA, tipLength=0.3)
            ax, ay = self.geom.anchor(it["item"], it["pose"], it["cell"])
            text = "{} {} {}".format(self.cl.names11[cid], it["cell"], POSE_CODE.get(it["pose"], it["pose"]))
            if it["angle"] != "":
                text += " {}".format(it["angle"])
            ay = min(max(int(ay), 14), IMG_H - 6)
            cv2.putText(vis, text, (max(2, int(ax) - 50), ay), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, text, (max(2, int(ax) - 50), ay), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        if info["scene_type"] == "background":
            cv2.putText(vis, "BACKGROUND: empty the work area", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        return vis

    def set_image(self, frame):
        from camera_view import frame_to_photo
        self.photo = frame_to_photo(self.root, frame, IMG_W, IMG_H)
        self.cam_label.configure(image=self.photo, text="")

    def poll_camera(self):
        started = time.monotonic()
        frame, count, status, fps = self.camera.latest()
        if self.preview is None and frame is not None and count != self.cam_count:
            self.cam_count = count
            self.set_image(self.overlay(frame))
        self.cam_text.set("{} · {:.1f} fps".format(status, fps))
        spent = int((time.monotonic() - started) * 1000)
        self.root.after(max(10, int(1000 / self.args.view_fps) - spent), self.poll_camera)

    def poll_events(self):
        try:
            while True:
                ev = self.events.get_nowait()
                if ev[0] == "log":
                    self.log(ev[1])
                elif ev[0] == "labeled":
                    self.on_labeled(ev[1], ev[2])
        except queue.Empty:
            pass
        self.root.after(100, self.poll_events)

    def log(self, message):
        line = "{}  {}".format(datetime.datetime.now().strftime("%H:%M:%S"), message)
        print(line, file=sys.stderr, flush=True)
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def close(self):
        # 라벨 스레드가 TensorRT 를 정리하는 동안 프로세스가 끝나면 abort 되므로 끝날 때까지 기다린다
        self.labeler.shutdown()
        self.camera.shutdown()
        if self.labeler.is_alive():
            self.labeler.join(10)
        if hasattr(self.camera, "join") and self.camera.is_alive():
            self.camera.join(3)
        self.root.destroy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="데이터 폴더 (기본: plan_config.yaml 의 root)")
    p.add_argument("--session", default=None, help="이 세션의 첫 장면부터")
    p.add_argument("--scene", default=None, help="이 장면부터")
    p.add_argument("--model", default=DEFAULT_MODEL, help="YOLO 후보 모델 .engine/.onnx (기본 {})".format(DEFAULT_MODEL))
    p.add_argument("--no-model", action="store_true", help="YOLO 후보를 쓰지 않음 (배경 비교만)")
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--view-fps", type=int, default=15)
    p.add_argument("--check-pose", action="store_true", help="시작할 때 서보 1~5 를 읽어 관측 자세인지 확인 (읽기만)")
    p.add_argument("--fake", action="store_true", help="카메라 대신 합성 영상 (시험용)")
    args = p.parse_args()

    cfg = load_config()
    store = Store(args.root or cfg["root"])
    classes = load_classes()
    geom = SceneGeom(cfg)
    model = None if args.no_model else os.path.expanduser(args.model)
    if model and not os.path.exists(model):
        print("YOLO 모델이 없어 배경 비교만 씀:", model, file=sys.stderr)
        model = None
    prepare_display()
    events = queue.Queue()
    labeler = LabelWorker(model, geom, classes, events)
    if args.fake:
        camera = FakeCamera(geom)
    else:
        from camera_view import Camera
        camera = Camera(args.camera, IMG_W, IMG_H)
    root = tk.Tk()
    app = CaptureUI(root, cfg, store, geom, classes, camera, labeler, args)
    if args.fake:
        camera.items_fn = app.current_items
    if args.check_pose and not args.fake:
        try:
            app.pose_ok = check_pose(app.log)
        except Exception as exc:
            app.log("자세 확인 실패: {}".format(exc))
    labeler.start()
    camera.start()
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.close()


if __name__ == "__main__":
    main()
