#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""저장된 사진의 YOLO 라벨 박스를 손으로 고치는 편집 화면.

    python3 label_editor.py                      # 모든 장면
    python3 label_editor.py --review             # label_status 가 review 인 장면만
    python3 label_editor.py --session S21        # 한 세션만
    python3 label_editor.py --scene S21_sc07     # 그 장면부터
    python3 label_editor.py --scale 2            # 화면 배율 (기본 1.5 → 960x720)

마우스
  빈 곳에서 드래그          새 박스 (현재 클래스)
  박스 안에서 드래그        이동
  박스 테두리·모서리 드래그 크기 조절
  클릭                      박스 선택 (겹치면 작은 것 우선)
키
  0~9, -        선택한 박스(또는 새 박스)의 클래스 = 0~9, 10(defect_crush)
  Delete/BackSpace  선택한 박스 삭제        z  되돌리기        Esc  선택 해제
  n / p         다음 / 이전 장면 (바뀐 것이 있으면 저장)     s  저장
  r             review 장면만 보기 켜고 끄기            e  계획의 기대 박스 표시 켜고 끄기
  + / -         배율 바꾸기                              q  종료 (저장)
저장하면 labels/ 의 라벨 파일을 다시 쓰고, captures.csv 의 label_status 를 ok, label_method 에 '+manual' 을 붙이고,
review/ 그림을 다시 그린다. 로봇팔·카메라는 쓰지 않는다.
"""
from __future__ import print_function
import argparse
import datetime
import os
import sys
import tkinter as tk

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
SERVO_UI = os.path.join(os.path.dirname(HERE), "servo_ui")
for _p in (HERE, SERVO_UI):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v2_common import load_config, load_classes, Store, scenes_of, IMG_W, IMG_H  # noqa: E402
from geometry import SceneGeom  # noqa: E402
from auto_label import write_label  # noqa: E402
from dataset_common import parse_label_file  # noqa: E402

FONT = "Noto Sans CJK KR"
BG, PANEL, TEXT, MUTED = "#121a26", "#1c293a", "#eef4ff", "#abbcd0"
GREEN, RED, AMBER, BLUE = "#63dfb0", "#ff9696", "#ffd180", "#8cc8ff"
HANDLE = 8                 # 테두리·모서리를 잡는 거리(화면 px)
MIN_SIZE = 6               # 이보다 작은 박스는 만들지 않는다(원본 px)
CLASS_KEYS = {str(i): i for i in range(10)}
CLASS_KEYS["minus"] = 10
CLASS_COLORS = ["#ffd166", "#c9a070", "#66d9a6", "#ff9a3c", "#ffffff", "#a0c4ff",
                "#ff6b6b", "#ff8fab", "#ff6b6b", "#c77dff", "#ff6b6b"]


def prepare_display():
    os.environ.setdefault("DISPLAY", ":1")
    if hasattr(os, "getuid"):
        auth = "/run/user/{}/gdm/Xauthority".format(os.getuid())
        if "XAUTHORITY" not in os.environ and os.path.exists(auth):
            os.environ["XAUTHORITY"] = auth


def read_label_boxes(path, num_classes, w=IMG_W, h=IMG_H):
    """라벨 파일 → [[cls, x0, y0, x1, y1] ...] (원본 픽셀)"""
    if not os.path.exists(path):
        return []
    boxes, _problems = parse_label_file(path, num_classes)
    out = []
    for cls, cx, cy, bw, bh, _no in boxes:
        out.append([int(cls), (cx - bw / 2.0) * w, (cy - bh / 2.0) * h, (cx + bw / 2.0) * w, (cy + bh / 2.0) * h])
    return out


def draw_review(frame, boxes, classes, tag="manual"):
    vis = frame.copy()
    for cls, x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = [int(round(v)) for v in (x0, y0, x1, y1)]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (60, 220, 60), 2)
        cv2.putText(vis, classes.names11[cls], (x0, max(12, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 220, 60), 1)
    cv2.putText(vis, "OK [{}]".format(tag), (6, IMG_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return vis


def save_scene(store, classes, scene, session, boxes, plan_info=None, method_tag="manual", note="수동 수정"):
    """라벨 파일·captures.csv·review 그림을 쓴다. boxes 는 원본 픽셀 [[cls, x0, y0, x1, y1]...]."""
    img = cv2.imread(store.image(session, scene))
    if img is None:
        raise IOError("이미지 없음: " + store.image(session, scene))
    h, w = img.shape[:2]
    clean = []
    for cls, x0, y0, x1, y1 in boxes:
        x0, x1 = sorted((max(0.0, min(w, x0)), max(0.0, min(w, x1))))
        y0, y1 = sorted((max(0.0, min(h, y0)), max(0.0, min(h, y1))))
        if x1 - x0 >= MIN_SIZE and y1 - y0 >= MIN_SIZE:
            clean.append([int(cls), x0, y0, x1, y1])
    write_label(store.label(session, scene), [(b[0], b[1:]) for b in clean], w, h)
    rows = store.load_captures()
    row = rows.get(scene)
    if row is None:
        row = dict(scene=scene, session=session, split=(plan_info or {}).get("split", ""), light=(plan_info or {}).get("light", ""),
                   scene_type=(plan_info or {}).get("scene_type", ""), file=os.path.relpath(store.image(session, scene), store.root),
                   label_file=os.path.relpath(store.label(session, scene), store.root),
                   captured_at="", blur="", planned_classes11="", label_method="", note="")
    # 건너뛴(skipped) 뒤 다시 찍은 장면은 행의 file·label_file 이 비어 내보내기에서 빠진다 (S63_sc20, 2026-12-07). 비어 있으면 채운다
    if not row.get("file"):
        row["file"] = os.path.relpath(store.image(session, scene), store.root)
    if not row.get("label_file"):
        row["label_file"] = os.path.relpath(store.label(session, scene), store.root)
    row["n_boxes"] = str(len(clean))
    row["label_status"] = "ok"
    method = row.get("label_method", "") or ""
    if "+" + method_tag not in method and method != method_tag:
        row["label_method"] = (method + "+" + method_tag) if method else method_tag
    stamp = "{} {}".format(note, datetime.datetime.now().strftime("%m-%d %H:%M"))
    row["note"] = stamp
    store.save_capture(row)
    os.makedirs(os.path.dirname(store.review(session, scene)), exist_ok=True)
    cv2.imwrite(store.review(session, scene), draw_review(img, clean, classes, method_tag), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return clean


class Editor(object):
    def __init__(self, root, store, classes, geom, scenes, captures, args):
        self.root, self.store, self.classes, self.geom = root, store, classes, geom
        self.all_scenes = scenes            # [(scene, info)]
        self.captures = captures
        self.scale = float(args.scale)
        self.review_only = bool(args.review)
        self.show_expected = True
        self.idx = 0
        self.boxes = []                     # [[cls, x0, y0, x1, y1]] 원본 픽셀
        self.undo = []
        self.selected = None
        self.cur_class = 0
        self.modified = False
        self.drag = None
        self.frame = None
        self.photo = None
        self._build()
        self.apply_filter()
        if args.scene:
            for i, (s, _info) in enumerate(self.scenes):
                if s == args.scene:
                    self.idx = i
        self.load_scene()

    # ------------------------------------------------------------ 화면
    def _build(self):
        self.root.title("dataset_v2 라벨 편집")
        self.root.configure(bg=BG)
        left = tk.Frame(self.root, bg=BG)
        left.pack(side="left", fill="both", padx=8, pady=8)
        self.canvas = tk.Canvas(left, bg="black", width=int(IMG_W * self.scale), height=int(IMG_H * self.scale),
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack()
        self.status = tk.StringVar(value="")
        tk.Label(left, textvariable=self.status, bg=PANEL, fg=TEXT, font=(FONT, 12), anchor="w", padx=8, pady=4,
                 wraplength=int(IMG_W * self.scale), justify="left").pack(fill="x", pady=(4, 0))
        self.help = tk.Label(left, text="드래그: 새 박스 / 안쪽: 이동 / 테두리: 크기   0~9,-: 클래스   Del: 삭제   z: 되돌리기   "
                                        "n/p: 다음/이전   s: 저장   r: review만   e: 기대 박스   +/-: 배율   q: 종료",
                             bg=BG, fg=MUTED, font=(FONT, 9), anchor="w", justify="left", wraplength=int(IMG_W * self.scale))
        self.help.pack(fill="x")

        right = tk.Frame(self.root, bg=BG, width=300)
        right.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=8)
        self.title = tk.StringVar()
        tk.Label(right, textvariable=self.title, bg=BG, fg=TEXT, font=(FONT, 14, "bold"), anchor="w", justify="left").pack(fill="x")
        self.plan_text = tk.Label(right, bg=PANEL, fg=AMBER, font=(FONT, 10), justify="left", anchor="nw", padx=8, pady=4, wraplength=280)
        self.plan_text.pack(fill="x", pady=(4, 4))
        tk.Label(right, text="클래스 (클릭 = 선택 박스에 적용)", bg=BG, fg=MUTED, font=(FONT, 10), anchor="w").pack(fill="x")
        self.class_list = tk.Listbox(right, bg=PANEL, fg=TEXT, font=("DejaVu Sans Mono", 10), height=11, selectbackground=BLUE,
                                     selectforeground="#000", exportselection=False, activestyle="none")
        for i, name in enumerate(self.classes.names11):
            self.class_list.insert("end", "{:>2}  {}".format(i if i < 10 else "-", name))
        self.class_list.pack(fill="x")
        self.class_list.bind("<<ListboxSelect>>", self.on_class_click)
        self.class_list.selection_set(0)
        tk.Label(right, text="장면 (클릭 = 이동)", bg=BG, fg=MUTED, font=(FONT, 10), anchor="w").pack(fill="x", pady=(6, 0))
        frame = tk.Frame(right, bg=BG)
        frame.pack(fill="both", expand=True)
        self.scene_list = tk.Listbox(frame, bg=PANEL, fg=TEXT, font=("DejaVu Sans Mono", 9), selectbackground=BLUE,
                                     selectforeground="#000", exportselection=False, activestyle="none")
        sb = tk.Scrollbar(frame, command=self.scene_list.yview)
        self.scene_list.configure(yscrollcommand=sb.set)
        self.scene_list.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.scene_list.bind("<<ListboxSelect>>", self.on_scene_click)
        btns = tk.Frame(right, bg=BG)
        btns.pack(fill="x", pady=(6, 0))
        for text, cmd in (("이전 (p)", lambda: self.goto(self.idx - 1)), ("다음 (n)", lambda: self.goto(self.idx + 1)),
                          ("저장 (s)", self.save), ("삭제 (Del)", self.delete_selected), ("종료 (q)", self.close)):
            tk.Button(btns, text=text, command=cmd, bg=PANEL, fg=TEXT, activebackground=BLUE, font=(FONT, 10), relief="flat",
                      padx=6, pady=3).pack(side="left", padx=2)

        c = self.canvas
        c.bind("<ButtonPress-1>", self.on_press)
        c.bind("<B1-Motion>", self.on_motion)
        c.bind("<ButtonRelease-1>", self.on_release)
        c.bind("<Motion>", self.on_hover)
        self.root.bind("<Key>", self.on_key)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def apply_filter(self):
        if self.review_only:
            self.scenes = [(s, i) for s, i in self.all_scenes if (self.captures.get(s) or {}).get("label_status") == "review"]
        else:
            self.scenes = list(self.all_scenes)
        if not self.scenes:
            self.scenes = list(self.all_scenes)
            self.review_only = False
        self.scene_list.delete(0, "end")
        for s, _info in self.scenes:
            row = self.captures.get(s) or {}
            mark = {"ok": " ", "review": "?", "skipped": "x"}.get(row.get("label_status", ""), "-")
            self.scene_list.insert("end", "{} {} {:>2}개 {}".format(mark, s, row.get("n_boxes", "0"), row.get("label_method", "")))
        self.idx = min(self.idx, len(self.scenes) - 1)

    # ------------------------------------------------------------ 장면
    def scene(self):
        return self.scenes[self.idx]

    def load_scene(self):
        scene, info = self.scene()
        self.frame = cv2.imread(self.store.image(info["session"], scene))
        self.boxes = read_label_boxes(self.store.label(info["session"], scene), len(self.classes.names11)) if self.frame is not None else []
        self.undo = []
        self.selected = None
        self.modified = False
        self.drag = None
        row = self.captures.get(scene) or {}
        self.title.set("{}  [{}/{}]  {}".format(scene, self.idx + 1, len(self.scenes), row.get("label_status", "미촬영")))
        lines = ["{} {}  {}".format(it["item"], it["cell"], it["pose"]) for it in info["items"]] or ["(배경 장면: 물체 없음)"]
        if row.get("note"):
            lines.append("비고: " + row["note"])
        self.plan_text.configure(text="\n".join(lines))
        self.scene_list.selection_clear(0, "end")
        self.scene_list.selection_set(self.idx)
        self.scene_list.see(self.idx)
        self.redraw()

    def goto(self, i):
        if not (0 <= i < len(self.scenes)):
            self.set_status("끝입니다")
            return
        if self.modified:
            self.save()
        self.idx = i
        self.load_scene()

    def save(self):
        scene, info = self.scene()
        if self.frame is None:
            self.set_status("이미지가 없어 저장하지 않음")
            return
        self.boxes = save_scene(self.store, self.classes, scene, info["session"], self.boxes, info)
        self.captures = self.store.load_captures()
        self.modified = False
        row = self.captures.get(scene) or {}
        self.scene_list.delete(self.idx)
        self.scene_list.insert(self.idx, "  {} {:>2}개 {}".format(scene, row.get("n_boxes", "0"), row.get("label_method", "")))
        self.scene_list.selection_set(self.idx)
        self.title.set("{}  [{}/{}]  ok".format(scene, self.idx + 1, len(self.scenes)))
        self.set_status("저장: {} 박스 {}개".format(scene, len(self.boxes)))
        self.redraw()

    # ------------------------------------------------------------ 그리기
    def to_screen(self, v):
        return v * self.scale

    def to_image(self, v):
        return v / self.scale

    def redraw(self):
        from camera_view import frame_to_photo
        c = self.canvas
        c.delete("all")
        sw, sh = int(IMG_W * self.scale), int(IMG_H * self.scale)
        c.configure(width=sw, height=sh)
        if self.frame is None:
            c.create_text(sw // 2, sh // 2, text="이미지 없음 (아직 촬영 안 함)", fill=MUTED, font=(FONT, 16))
            return
        self.photo = frame_to_photo(self.root, self.frame, sw, sh)
        c.create_image(0, 0, image=self.photo, anchor="nw")
        scene, info = self.scene()
        if self.show_expected:
            for it in info["items"]:
                x0, y0, x1, y1 = [self.to_screen(v) for v in self.geom.expected_box(it["item"], it["pose"], it["cell"], it["angle"])]
                c.create_rectangle(x0, y0, x1, y1, outline="#4a7fd0", dash=(4, 4), width=1)
                c.create_text(x0 + 3, y1 - 3, text="{} {}".format(it["item"], it["cell"]), fill="#4a7fd0", anchor="sw", font=(FONT, 8))
        for i, (cls, x0, y0, x1, y1) in enumerate(self.boxes):
            sx0, sy0, sx1, sy1 = [self.to_screen(v) for v in (x0, y0, x1, y1)]
            col = CLASS_COLORS[cls % len(CLASS_COLORS)]
            width = 3 if i == self.selected else 2
            c.create_rectangle(sx0, sy0, sx1, sy1, outline=col, width=width)
            c.create_rectangle(sx0, max(0, sy0 - 16), sx0 + 8 * len(self.classes.names11[cls]) + 8, sy0, fill=col, outline=col)
            c.create_text(sx0 + 4, max(0, sy0 - 16) + 8, text=self.classes.names11[cls], fill="#000", anchor="w", font=("DejaVu Sans Mono", 9, "bold"))
            if i == self.selected:
                for hx, hy in ((sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)):
                    c.create_rectangle(hx - 4, hy - 4, hx + 4, hy + 4, fill=col, outline="#000")
        self.set_status(self.default_status())

    def default_status(self):
        sel = "선택 없음" if self.selected is None else "선택: #{} {} {:.0f}x{:.0f}px".format(
            self.selected + 1, self.classes.names11[self.boxes[self.selected][0]],
            self.boxes[self.selected][3] - self.boxes[self.selected][1], self.boxes[self.selected][4] - self.boxes[self.selected][2])
        return "{}   새 박스 클래스: {}   박스 {}개{}{}".format(sel, self.classes.names11[self.cur_class], len(self.boxes),
                                                       "   (수정됨)" if self.modified else "",
                                                       "   [review만]" if self.review_only else "")

    def set_status(self, text):
        self.status.set(text)

    # ------------------------------------------------------------ 마우스
    def hit(self, sx, sy):
        """화면 좌표 → (박스 index, 모드) 모드: 'move' | 'l','r','t','b','tl','tr','bl','br'. 작은 박스 우선."""
        best = None
        for i, (_cls, x0, y0, x1, y1) in enumerate(self.boxes):
            sx0, sy0, sx1, sy1 = [self.to_screen(v) for v in (x0, y0, x1, y1)]
            if not (sx0 - HANDLE <= sx <= sx1 + HANDLE and sy0 - HANDLE <= sy <= sy1 + HANDLE):
                continue
            near_l, near_r = abs(sx - sx0) <= HANDLE, abs(sx - sx1) <= HANDLE
            near_t, near_b = abs(sy - sy0) <= HANDLE, abs(sy - sy1) <= HANDLE
            mode = ("t" if near_t else "b" if near_b else "") + ("l" if near_l else "r" if near_r else "")
            if not mode:
                if sx0 <= sx <= sx1 and sy0 <= sy <= sy1:
                    mode = "move"
                else:
                    continue
            area = (sx1 - sx0) * (sy1 - sy0)
            # 선택된 박스의 테두리는 우선, 그 외에는 작은 박스 우선
            prio = (0 if (i == self.selected and mode != "move") else 1, area)
            if best is None or prio < best[0]:
                best = (prio, i, mode)
        return (best[1], best[2]) if best else (None, None)

    def on_press(self, ev):
        if self.frame is None:
            return
        i, mode = self.hit(ev.x, ev.y)
        if i is None:
            self.selected = None
            self.drag = dict(mode="new", start=(self.to_image(ev.x), self.to_image(ev.y)), tmp=None)
            self.redraw()
            return
        self.selected = i
        self.push_undo()
        self.drag = dict(mode=mode, start=(self.to_image(ev.x), self.to_image(ev.y)), orig=list(self.boxes[i]))
        self.redraw()

    def on_motion(self, ev):
        if not self.drag:
            return
        x, y = self.to_image(ev.x), self.to_image(ev.y)
        x, y = max(0.0, min(IMG_W, x)), max(0.0, min(IMG_H, y))
        d = self.drag
        if d["mode"] == "new":
            x0, y0 = d["start"]
            self.canvas.delete("tmpbox")
            self.canvas.create_rectangle(self.to_screen(x0), self.to_screen(y0), self.to_screen(x), self.to_screen(y),
                                         outline=CLASS_COLORS[self.cur_class], width=2, dash=(3, 3), tags="tmpbox")
            return
        dx, dy = x - d["start"][0], y - d["start"][1]
        cls, x0, y0, x1, y1 = d["orig"]
        if d["mode"] == "move":
            w, h = x1 - x0, y1 - y0
            nx0 = max(0.0, min(IMG_W - w, x0 + dx))
            ny0 = max(0.0, min(IMG_H - h, y0 + dy))
            box = [cls, nx0, ny0, nx0 + w, ny0 + h]
        else:
            m = d["mode"]
            box = [cls, x0 + dx if "l" in m else x0, y0 + dy if "t" in m else y0, x1 + dx if "r" in m else x1, y1 + dy if "b" in m else y1]
        self.boxes[self.selected] = box
        self.modified = True
        self.redraw()

    def on_release(self, ev):
        d = self.drag
        self.drag = None
        if not d:
            return
        if d["mode"] == "new":
            self.canvas.delete("tmpbox")
            x0, y0 = d["start"]
            x1, y1 = max(0.0, min(IMG_W, self.to_image(ev.x))), max(0.0, min(IMG_H, self.to_image(ev.y)))
            if abs(x1 - x0) >= MIN_SIZE and abs(y1 - y0) >= MIN_SIZE:
                self.push_undo()
                self.boxes.append([self.cur_class, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)])
                self.selected = len(self.boxes) - 1
                self.modified = True
            self.redraw()
            return
        # 좌우·상하가 뒤집힌 크기 조절 정리
        cls, x0, y0, x1, y1 = self.boxes[self.selected]
        self.boxes[self.selected] = [cls, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        self.redraw()

    def on_hover(self, ev):
        if self.frame is None or self.drag:
            return
        _i, mode = self.hit(ev.x, ev.y)
        cursor = {None: "crosshair", "move": "fleur", "l": "sb_h_double_arrow", "r": "sb_h_double_arrow",
                  "t": "sb_v_double_arrow", "b": "sb_v_double_arrow"}.get(mode, "sizing")
        self.canvas.configure(cursor=cursor)

    # ------------------------------------------------------------ 키·버튼
    def push_undo(self):
        self.undo.append([list(b) for b in self.boxes])
        if len(self.undo) > 50:
            self.undo.pop(0)

    def on_key(self, ev):
        k = ev.keysym
        if k in CLASS_KEYS:
            self.set_class(CLASS_KEYS[k])
        elif k in ("Delete", "BackSpace"):
            self.delete_selected()
        elif k == "z":
            if self.undo:
                self.boxes = self.undo.pop()
                self.selected = None
                self.modified = True
                self.redraw()
        elif k == "Escape":
            self.selected = None
            self.redraw()
        elif k == "n":
            self.goto(self.idx + 1)
        elif k == "p":
            self.goto(self.idx - 1)
        elif k == "s":
            self.save()
        elif k == "r":
            if self.modified:
                self.save()
            cur = self.scene()[0]
            self.review_only = not self.review_only
            self.apply_filter()
            self.idx = next((i for i, (s, _x) in enumerate(self.scenes) if s >= cur), 0)
            self.load_scene()
        elif k == "e":
            self.show_expected = not self.show_expected
            self.redraw()
        elif k in ("plus", "equal", "KP_Add"):
            self.set_scale(self.scale + 0.25)
        elif k in ("underscore", "KP_Subtract") or (k == "minus" and ev.state & 0x1):
            self.set_scale(self.scale - 0.25)
        elif k == "q":
            self.close()

    def set_scale(self, s):
        self.scale = max(0.75, min(3.0, s))
        self.help.configure(wraplength=int(IMG_W * self.scale))
        self.redraw()

    def set_class(self, cls):
        self.cur_class = cls
        self.class_list.selection_clear(0, "end")
        self.class_list.selection_set(cls)
        if self.selected is not None and self.boxes[self.selected][0] != cls:
            self.push_undo()
            self.boxes[self.selected][0] = cls
            self.modified = True
        self.redraw()

    def on_class_click(self, _ev):
        sel = self.class_list.curselection()
        if sel:
            self.set_class(int(sel[0]))

    def on_scene_click(self, _ev):
        sel = self.scene_list.curselection()
        if sel and int(sel[0]) != self.idx:
            self.goto(int(sel[0]))

    def delete_selected(self):
        if self.selected is None:
            return
        self.push_undo()
        del self.boxes[self.selected]
        self.selected = None
        self.modified = True
        self.redraw()

    def close(self):
        if self.modified:
            self.save()
        self.root.destroy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--session", default=None)
    p.add_argument("--scene", default=None, help="이 장면부터 시작")
    p.add_argument("--review", action="store_true", help="review 장면만")
    p.add_argument("--scale", type=float, default=1.5)
    args = p.parse_args()
    prepare_display()
    cfg = load_config()
    store = Store(args.root or cfg["root"])
    classes = load_classes()
    geom = SceneGeom(cfg)
    captures = store.load_captures()
    scenes = [(s, i) for s, i in scenes_of(store.load_plan())
              if (not args.session or i["session"] == args.session) and os.path.exists(store.image(i["session"], s))]
    if not scenes:
        sys.exit("찍은 사진이 없습니다: " + store.root)
    root = tk.Tk()
    Editor(root, store, classes, geom, scenes, captures, args)
    root.mainloop()


if __name__ == "__main__":
    main()
