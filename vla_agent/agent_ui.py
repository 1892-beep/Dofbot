# -*- coding: utf-8 -*-
"""vla_agent 화면 (tkinter). l2_sort_v2/sort_ui.py 와 같은 구성: 왼쪽 카메라 + 기록, 오른쪽 대화·계획·결과.
촬영 규정(명령·계획·결과가 영상에 보여야 함)에 맞춰 대화 칸·결과 문장을 크게 표시한다.
명령은 대화 칸(chat.ChatSession)으로 주고받는다: 보조자가 이해한 내용·계획을 말하고, 모자라면 되묻고(다음 글이 답), 못 하면 이유를 말한다.
'계획 확인 후 실행' 을 켜면 "실행할까요?" 에 '네' 를 보내야 움직인다. 카메라 프레임에는 agent_config.json cells 의 칸(P1~P6)을 그린다.
'마이크' 단추는 voice_input.py 로 녹음·인식해 입력 칸에 넣는다 (voice.enabled 와 STT 설정이 있어야 켜진다).

  python3 agent_ui.py --sim            # 가상 장면 + 가짜 팔
  python3 agent_ui.py                  # 실제 카메라 + 가짜 팔 (dry)
  python3 agent_ui.py --execute        # 실제 팔 (시작 전 확인 창)
Esc/Space 정지, Ctrl+Q 종료. Python 3.6.
명령 칸은 내장 두벌식 한글 조합기(hangul_ime.py)를 쓴다(Jetson 에 ibus-hangul 이 없어 시스템 입력기로는 한글이 안 들어간다).
한/영 전환: 한/영 키·오른쪽 Alt·Shift+Space. 시스템 한글 입력기(ibus-hangul)는 화면의 '입력기' 목록이나 --no-ime 로 고른다.
LLM 은 시작할 때 자동으로 찾는다(Claude 키 → Ollama 11435/11434 → 규칙 파서). 화면의 'LLM' 목록과 '설정…' 에서 바꾸며 ~/.config/dofbot/llm.json 에 저장한다.
"""
from __future__ import print_function
import argparse
import datetime
import io
import os
import sys
import threading
import time

try:
    import queue
except ImportError:                                  # pragma: no cover
    import Queue as queue

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import voice_input as VI       # noqa: E402  (가벼움. vosk 용 새 libstdc++ 를 cv2 보다 먼저 올린다 - voice_input.preload_stdcxx)
VI.preload_stdcxx()
import agent as A              # noqa: E402  (sys.path 에 l2_sort_v2 도 넣는다)
import sort_core as C          # noqa: E402
import planner as PL           # noqa: E402
import hangul_ime as HI        # noqa: E402
import llm_setup as LS         # noqa: E402
import chat as CH              # noqa: E402

FONT = "Noto Sans CJK KR"
BG, PANEL, TEXT, MUTED = "#121a26", "#1c293a", "#eef4ff", "#abbcd0"
GREEN, RED, AMBER, BLUE = "#63dfb0", "#ff9696", "#ffd180", "#8cc8ff"
MODE_KO = {"sim": "가상 장면 + 가짜 팔", "dry": "실제 카메라 + 가짜 팔 (팔은 움직이지 않음)", "execute": "실제 팔"}
BOX_BGR = {"right": (60, 170, 255), "left": (255, 200, 60)}
# 대회 준비 중 시험용 예문(2026-12-17 사용자 결정으로 남겨 둠). 고르면 입력 칸에 글만 들어가고 다른 명령과 같이 규칙 파서·LLM 을 거친다.
# 시연에서는 쓰지 않는다: 공개된 명령 대신 이것을 고르면 "명령을 다른 말로 바꿔 입력하는 것"(금지)이 된다.
EXAMPLES = ["건전지를 왼쪽 상자에 넣어", "비타500을 왼쪽으로 옮겨줘", "종이컵은 오른쪽, 큐브는 왼쪽에",
            "불량품은 전부 왼쪽에 넣고 정상은 오른쪽에", "탁구공 하나만 오른쪽에 넣어", "큐브 먼저 왼쪽에 넣고 그다음 컵을 오른쪽에",
            "뚜껑 없는 병을 왼쪽에 버려", "지우개를 치워", "병 3개를 왼쪽에", "P3 에 있는 물체를 오른쪽에 넣어", "P1 과 P2 의 물체를 전부 왼쪽에"]
CELL_BGR = (120, 230, 120)
RESULT_KO = {"ok": "O", "fail": "X", "skip": "건너뜀", "dry": "-", None: "…"}


def prepare_display():
    os.environ.setdefault("DISPLAY", ":1")
    if hasattr(os, "getuid"):
        auth = "/run/user/{}/gdm/Xauthority".format(os.getuid())
        if "XAUTHORITY" not in os.environ and os.path.exists(auth):
            os.environ["XAUTHORITY"] = auth


class ChatView(object):
    """말풍선 대화 칸 (2026-12-07). LLM 대화창처럼 사용자는 오른쪽(호박색), 로봇(Jetson)은 왼쪽(패널색), 알림은 가운데 작은 글.
    tk.Canvas 에 둥근 사각형 + 글을 그린다. 폭이 바뀌면 전부 다시 그리고(relayout), 새 글은 끝으로 스크롤한다."""
    USER_BG, USER_FG = "#5a4a1e", "#ffe6b0"
    BOT_BG, BOT_FG = "#27374b", TEXT
    SYS_FG = MUTED
    RADIUS, PAD, GAP = 12, 10, 8
    MAX_FRAC = 0.78                     # 말풍선 최대 폭 (칸 폭 대비)

    def __init__(self, parent, font, font_bold, font_small, on_option=None):
        import tkinter as tk                                 # AgentUI 처럼 화면을 만들 때만 들여온다 (prepare_display 뒤)
        self.tk = tk
        self.on_option = on_option          # 되묻기 답 후보 단추를 눌렀을 때 (글을 받는다)
        self.canvas = tk.Canvas(parent, bg=PANEL, highlightthickness=0, bd=0)
        self.sb = tk.Scrollbar(parent, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.sb.set)
        self.sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.font, self.font_bold, self.font_small = font, font_bold, font_small
        self.msgs = []                  # [(role, text, 시각)]
        self.width = 0
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        self.canvas.bind("<Button-4>", lambda e: self.canvas.yview_scroll(-1, "units"))
        self.canvas.bind("<Button-5>", lambda e: self.canvas.yview_scroll(1, "units"))

    def add(self, role, text, when=None, options=None):
        """options: 로봇 말풍선 아래에 답 후보 단추를 단다 (마지막 말풍선에만 살아 있고, 다음 글이 오면 단추는 사라진다)"""
        self.msgs.append((role, text, when or datetime.datetime.now().strftime("%H:%M:%S"), list(options or [])))
        self.relayout(to_end=True)

    def clear(self):
        self.msgs = []
        self.relayout()

    def _on_resize(self, e):
        if e.width != self.width:
            self.width = e.width
            self.relayout(to_end=True)

    def _round_rect(self, x0, y0, x1, y1, r, **kw):
        r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
        pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
        return self.canvas.create_polygon(pts, smooth=True, splinesteps=12, **kw)

    def relayout(self, to_end=False):
        c = self.canvas
        for w in list(c.winfo_children()):                  # 앞서 만든 답 후보 단추를 지운다 (delete("all") 은 창만 떼고 위젯은 남긴다)
            w.destroy()
        c.delete("all")
        W = self.width or c.winfo_width() or 400
        maxw = max(120, int(W * self.MAX_FRAC))
        y = self.GAP
        last = len(self.msgs) - 1
        for k, (role, text, when, options) in enumerate(self.msgs):
            if role == "system":
                t = c.create_text(W / 2, y, text="%s  %s" % (text, when), font=self.font_small, fill=self.SYS_FG, width=W - 2 * self.PAD, anchor="n", justify="center")
                y = c.bbox(t)[3] + self.GAP
                continue
            user = (role == "user")
            bg, fg = (self.USER_BG, self.USER_FG) if user else (self.BOT_BG, self.BOT_FG)
            who = "나" if user else "Jetson"
            # 글을 먼저 그려 크기를 잰 뒤, 말풍선을 그 뒤에 깐다
            t = c.create_text(0, 0, text=text, font=self.font_bold if user else self.font, fill=fg, width=maxw - 2 * self.PAD, anchor="nw", justify="left")
            x0_, y0_, x1_, y1_ = c.bbox(t)
            tw, th = x1_ - x0_, y1_ - y0_
            bw, bh = tw + 2 * self.PAD, th + 2 * self.PAD
            x0 = (W - self.GAP - bw) if user else self.GAP
            label_y = y
            lab = c.create_text(x0 + bw if user else x0, label_y, text="%s  %s" % (who, when), font=self.font_small, fill=MUTED, anchor="ne" if user else "nw")
            y = c.bbox(lab)[3] + 2
            self._round_rect(x0, y, x0 + bw, y + bh, self.RADIUS, fill=bg, outline="")
            c.coords(t, x0 + self.PAD, y + self.PAD)
            c.tag_raise(t)
            y += bh + self.GAP
            if options and k == last and not user and self.on_option is not None:
                # 답 후보 단추: 누르면 그 글을 보낸다 (안내문 '되묻기에 대해 화면에 준비된 답 문장을 입력하는 것' 허용)
                x = x0
                row_h = 0
                for opt in options:
                    b = self.tk.Button(c, text=opt, font=self.font, bg="#3b5068", fg=TEXT, activebackground="#4d6684", activeforeground=TEXT,
                                       relief="flat", padx=8, pady=3, cursor="hand2", command=lambda o=opt: self.on_option(o))
                    w = c.create_window(x, y, window=b, anchor="nw")
                    bx0, by0, bx1, by1 = c.bbox(w)
                    if bx1 > W - self.GAP and x > x0:                  # 줄 바꿈
                        y += row_h + 4
                        x = x0
                        c.coords(w, x, y)
                        bx0, by0, bx1, by1 = c.bbox(w)
                    row_h = max(row_h, by1 - by0)
                    x = bx1 + 6
                y += row_h + self.GAP
        c.configure(scrollregion=(0, 0, W, max(y, c.winfo_height())))
        if to_end:
            c.yview_moveto(1.0)


class Worker(threading.Thread):
    """Agent 의 느린 일(모델 열기·팔 연결·관측·명령)을 화면 밖 스레드에서 차례로 한다."""

    def __init__(self, ag, events):
        threading.Thread.__init__(self, name="agent-worker")
        self.daemon = True
        self.ag, self.events = ag, events
        self.force_rules = False
        self.cmds = queue.Queue()
        self.busy = None
        self.chat = CH.ChatSession(ag, confirm=bool((ag.cfg.get("chat") or {}).get("confirm")))
        self.voice = VI.VoiceInput(VI.settings(ag.cfg), ag.log)

    def request(self, name, *args):
        self.cmds.put((name, args))

    def run(self):
        while True:
            name, args = self.cmds.get()
            if name == "quit":
                break
            self.busy = name
            self.ag.busy = name
            self.events.put(("state", None))
            try:
                getattr(self, "do_" + name)(*args)
            except C.Stopped as e:
                self.ag.log("[정지] %s. 팔은 지금 위치에 있습니다." % e)
            except RuntimeError as e:
                self.ag.log("[정지] %s. 팔은 지금 위치에 있습니다. 확인한 뒤 '팔 연결'을 다시 누르세요." % e)
                self.ag.disconnect()
            except Exception as e:
                import traceback
                self.ag.log("[오류] %s\n%s" % (e, traceback.format_exc()))
                self.ag.disconnect()
            self.busy = None
            self.ag.busy = None
            self.ag.vision.live = True
            self.events.put(("state", None))

    def do_start(self):
        self.ag.vision.start()
        if not self.ag.vision.ready.wait(300):
            raise RuntimeError("검출 모델 준비 시간 초과")
        self.ag._pump()
        if self.ag.vision.error:
            raise RuntimeError("검출 모델: %s" % self.ag.vision.error)
        self.do_llm()
        self.ag.warmup(llm=False)                            # 기구학(plan_path·check_traj) 한 번: 첫 명령의 계획 시간을 줄인다. 팔 통신 없음
        self.ag.log("준비 끝. '팔 연결'을 누르세요.")

    def do_llm(self):
        """설정 파일·환경 변수·네트워크로 LLM 을 찾아 고르고 예열한다. 결과는 llm 이벤트로 화면에."""
        s = LS.load_settings()
        if self.force_rules:
            s["backend"] = "rules"
        found = LS.probe(s, self.ag.log)
        choice = LS.choose(s, found)
        desc = LS.apply(self.ag.cfg, s, choice, found)
        self.events.put(("llm", dict(found=found, choice=choice, desc=desc, settings=s)))
        if choice != "rules":
            ok, dt = PL.warmup(self.ag.cfg, self.ag.log)
            if not ok:
                self.ag.log("LLM %s 가 응답하지 않아 규칙 파서로 둡니다. '설정…' 에서 확인하세요." % desc)
                self.ag.cfg["llm"]["backend"] = "rules"
                self.events.put(("llm", dict(found=found, choice="rules", desc="규칙 파서", settings=s)))

    def do_ime(self, system):
        """system=True: ibus 를 한글 엔진으로, False: 영문 엔진으로(내장 조합기와 겹치지 않게)."""
        engines = HI.ibus_engines()
        if not engines:
            self.ag.log("ibus 를 찾지 못했습니다(DISPLAY 없음 또는 ibus 꺼짐). 시스템 입력기는 쓸 수 없습니다.")
            self.events.put(("ime", dict(system=False, ok=False)))
            return
        if system and "hangul" not in engines:
            self.ag.log("ibus 에 한글 엔진이 없습니다. 'sudo apt install ibus-hangul' 뒤 'ibus restart'. 내장 조합기를 씁니다.")
            self.events.put(("ime", dict(system=False, ok=False)))
            return
        want = "hangul" if system else "xkb:us::eng"
        cur = HI.ibus_engine()
        if cur != want and HI.ibus_engine(want) is None:
            self.ag.log("ibus 엔진을 %s 로 바꾸지 못했습니다." % want)
            self.events.put(("ime", dict(system=False, ok=False)))
            return
        self.ag.log("입력기: %s" % ("시스템(ibus 한글 엔진). 조합 중 글자는 확정될 때 칸에 나타납니다" if system else "내장 한글 조합기 (ibus 는 영문 엔진)"))
        self.events.put(("ime", dict(system=system, ok=True)))

    def do_connect(self):
        self.ag.connect()

    def do_look(self):
        self.ag.go_look()

    def do_observe(self, stereo):
        self.ag.observe(stereo)

    def do_command(self, text, stereo):
        self.ag.stop.clear()
        self.chat.handle(text, stereo)

    def do_chat_reset(self):
        self.chat.reset()

    def do_voice(self, wav):
        """녹음 파일을 글로 바꿔 화면에 넘긴다."""
        try:
            text = self.voice.transcribe(wav)
            self.events.put(("voice", dict(text=text, error=None)))
        except VI.VoiceError as e:
            self.ag.log("음성 인식 실패: %s" % e)
            self.events.put(("voice", dict(text=None, error=str(e))))


class AgentUI(object):
    def __init__(self, root, args, ag, worker, events):
        import tkinter as tk
        self.tk = tk
        self.root, self.args, self.ag, self.worker, self.events = root, args, ag, worker, events
        self.cam_count, self.photo = -1, None
        self.t_start = None
        self.log_file = self._open_log()
        self.auto = dict(step=0, t0=time.time()) if args.autotest else None
        self.exit_code, self.closing = 0, False
        self._build()
        ag.log = self.log_async
        ag.emit = lambda kind, data: events.put((kind, data))
        self.log("모드: %s. 팔과는 아직 통신하지 않았습니다." % MODE_KO[ag.mode])
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda e: self.stop())
        root.bind("<Control-q>", lambda e: self.close())
        root.bind("<space>", self.on_space)
        worker.request("ime", bool(args.no_ime))
        root.after(50, self.poll_camera)
        root.after(100, self.poll_events)
        root.after(500, self.tick)
        root.after(1000, self.poll_inbox)

    # ---------------------------------------------------------------- 화면 구성
    def _build(self):
        tk = self.tk
        from tkinter import ttk
        root = self.root
        root.title("DOFBOT VLA 실행기")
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
        tk.Label(left, text="표시: 초록 칸 = 구역 P1~P6 (cells), 상자 색 = 계획한 상자 (L 왼쪽 / R 오른쪽), N 정상 · D 결함, id = 계획에 쓰는 이름, 빨강 OUT = 닿지 않음",
                 bg=BG, fg=MUTED, font=f(9), anchor="w").pack(fill="x")
        self.log_text = tk.Text(left, height=8, width=78, bg=PANEL, fg=TEXT, font=f(10), state="disabled", wrap="word", relief="flat")
        self.log_text.pack(fill="both", expand=True, pady=(6, 0))

        # 오른쪽: 대화
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x")
        tk.Label(row, text="대화", bg=BG, fg=TEXT, font=f(12, True), anchor="w").pack(side="left")
        self.btn_reset = tk.Button(row, text="새 대화", font=f(9), command=self.chat_reset)
        self.btn_reset.pack(side="left", padx=(8, 0))
        self.ime_label = tk.Label(row, text="", bg=BG, fg=AMBER, font=f(10, True), width=3)
        self.ime_label.pack(side="right")
        tk.Label(row, text="한/영 전환: 한/영 키 · 오른쪽 Alt · Shift+Space", bg=BG, fg=MUTED, font=f(9)).pack(side="right", padx=(0, 4))
        box = tk.Frame(right, bg=PANEL)
        box.pack(fill="both", expand=True, pady=(2, 4))
        self.chat_view = ChatView(box, f(12), f(13, True), f(9), on_option=self.pick_option)     # 말풍선: 나(오른쪽) / Jetson(왼쪽) / 알림(가운데)
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x")
        self.cmd_var = tk.StringVar(value="")
        self.cmd_entry = tk.Entry(row, textvariable=self.cmd_var, font=f(16), bg="#ffffff", fg="#101010", insertbackground="#101010")
        self.cmd_entry.pack(side="left", fill="x", expand=True, pady=(2, 4), ipady=6)
        self.cmd_entry.bind("<Return>", lambda e: self.start())
        self.ime = HI.HangulEntry(self.cmd_entry, enabled=True,
                                  on_change=lambda ko: self.ime_label.configure(text="한" if ko else "A", fg=AMBER if ko else BLUE))
        self.cmd_entry.focus_set()
        self.btn_send = tk.Button(row, text="보내기", font=f(10, True), width=7, command=self.start)
        self.btn_send.pack(side="left", padx=(4, 0))
        self.btn_mic = tk.Button(row, text="마이크", font=f(10), width=9, command=self.mic)
        self.mic_tick = 0                                    # 듣는 동안 단추 글·색을 깜빡이는 단계 (mic_blink)
        self.btn_mic.pack(side="left", padx=(4, 0))
        self.mic_on = False
        self.inbox = VI.Inbox(VI.settings(self.ag.cfg), self.ag.log)         # Windows 받아쓰기 → SSH → runs/voice_inbox.txt (voice_send.ps1)
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x")
        tk.Label(row, text="예시", bg=BG, fg=MUTED, font=f(9)).pack(side="left")
        self.example = ttk.Combobox(row, values=EXAMPLES, font=f(10), state="readonly", width=44)
        self.example.pack(side="left", padx=(4, 0))
        self.example.bind("<<ComboboxSelected>>", lambda e: self.cmd_var.set(self.example.get()))
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(4, 0))
        self.var_stereo = tk.BooleanVar(value=bool(self.args.stereo or (not self.args.no_stereo and self.ag.cfg["stereo"].get("enabled"))))
        kw = dict(bg=BG, fg=TEXT, selectcolor=PANEL, activebackground=BG, activeforeground=TEXT, font=f(9))
        tk.Checkbutton(row, text="스테레오 스캔(높이 맵, 약 30초 추가)", variable=self.var_stereo, **kw).pack(side="left")
        ch = self.ag.cfg.get("chat") or {}
        self.ask_arm = not (self.args.no_ask or ch.get("ask_arm", True) is False)   # 실제 팔 확인 창(연결·관측·보내기·실행)을 띄울지
        self.var_confirm = tk.BooleanVar(value=bool(self.args.confirm or ch.get("confirm")))
        self.worker.chat.confirm = bool(self.var_confirm.get())      # --confirm 이 체크 칸만 켜고 대화 세션에는 안 들어가던 오류(2026-12-07)
        tk.Checkbutton(row, text="계획 확인 후 실행", variable=self.var_confirm, command=self.on_confirm, **kw).pack(side="left", padx=(8, 0))
        self.var_cells = tk.BooleanVar(value=bool(ch.get("show_cells", True)))
        tk.Checkbutton(row, text="구역(P1~P6) 표시", variable=self.var_cells, **kw).pack(side="left", padx=(8, 0))
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(2, 0))
        tk.Label(row, text="LLM", bg=BG, fg=MUTED, font=f(9)).pack(side="left")
        self.llm_opts = [("rules", "찾는 중…")]
        self.llm_box = ttk.Combobox(row, values=[t for _, t in self.llm_opts], font=f(9), state="disabled", width=30)
        self.llm_box.current(0)
        self.llm_box.pack(side="left", padx=(4, 2))
        self.llm_box.bind("<<ComboboxSelected>>", lambda e: self.on_llm())
        self.btn_llm = tk.Button(row, text="설정…", font=f(9), command=self.llm_dialog)
        self.btn_llm.pack(side="left")
        tk.Label(row, text="입력기", bg=BG, fg=MUTED, font=f(9)).pack(side="left", padx=(10, 0))
        self.ime_box = ttk.Combobox(row, values=["내장 한글", "시스템(ibus)"], font=f(9), state="readonly", width=11)
        self.ime_box.current(1 if self.args.no_ime else 0)
        self.ime_box.pack(side="left", padx=(4, 0))
        self.ime_box.bind("<<ComboboxSelected>>", lambda e: self.on_ime())

        # 오른쪽: 조작
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(6, 0))
        self.btn_connect = tk.Button(row, text="팔 연결", font=f(10), width=8, command=self.connect)
        self.btn_look = tk.Button(row, text="관측 자세로", font=f(10), width=10, command=self.look)
        self.btn_observe = tk.Button(row, text="관측만", font=f(10), width=7, command=self.observe)
        self.btn_start = tk.Button(row, text="시작 (Enter)", font=f(10, True), width=11, command=self.start)
        self.btn_stop = tk.Button(row, text="정지 (Esc)", font=f(10, True), width=10, bg="#b03030", fg="#ffffff", activebackground="#d04040", command=self.stop)
        for b in (self.btn_connect, self.btn_look, self.btn_observe, self.btn_start, self.btn_stop):
            b.pack(side="left", padx=(0, 4))
        self.btn_close = tk.Button(row, text="종료 (Ctrl+Q)", font=f(10), width=12, command=self.close)
        self.btn_close.pack(side="right")
        self.state_text = tk.StringVar(value="준비 중 (모델 여는 중)")
        tk.Label(right, textvariable=self.state_text, bg=PANEL, fg=AMBER, font=f(11, True), anchor="w", padx=8, pady=5).pack(fill="x", pady=(6, 6))

        # 오른쪽: 장면·계획
        self.scene_text = tk.StringVar(value="장면: 아직 관측하지 않음")
        tk.Label(right, textvariable=self.scene_text, bg=BG, fg=BLUE, font=f(10), anchor="w", wraplength=520, justify="left").pack(fill="x")
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(6, 0))
        tk.Label(row, text="계획과 결과", bg=BG, fg=TEXT, font=f(12, True), anchor="w").pack(side="left")
        self.plan_src = tk.StringVar(value="")
        tk.Label(row, textvariable=self.plan_src, bg=BG, fg=MUTED, font=f(9)).pack(side="left", padx=(8, 0))
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Treeview", font=(FONT, 11), rowheight=26, background=PANEL, fieldbackground=PANEL, foreground=TEXT)
        style.configure("Treeview.Heading", font=(FONT, 10, "bold"))
        cols = ("n", "id", "name", "box", "result", "note")
        heads = ("#", "id", "물체", "상자", "결과", "비고")
        widths = (30, 110, 110, 60, 60, 220)
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=5)
        for c, h, w in zip(cols, heads, widths):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w" if c in ("id", "name", "note") else "center", stretch=(c == "note"))
        self.tree.tag_configure("ok", foreground=GREEN)
        self.tree.tag_configure("bad", foreground=RED)
        self.tree.tag_configure("run", foreground=AMBER)
        self.tree.pack(fill="both", expand=True, pady=(2, 4))
        self.result_text = tk.StringVar(value="")
        tk.Label(right, textvariable=self.result_text, bg=PANEL, fg=TEXT, font=f(13, True), anchor="w", padx=8, pady=6, wraplength=520,
                 justify="left").pack(fill="x")

    # ---------------------------------------------------------------- 조작
    def busy(self):
        return self.worker.busy is not None or not self.worker.cmds.empty()

    def confirm(self, title, text):
        if self.ag.mode != "execute" or self.auto:
            return True
        if not self.ask_arm:                                 # chat.ask_arm false / --no-ask: 확인 창 없이 바로 (사용자 요청 2026-12-07)
            self.log("%s: 확인 창 생략 (ask_arm 끔). %s" % (title, text.split("\n")[0]))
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

    def observe(self):
        if self.busy():
            return
        st = bool(self.var_stereo.get())
        if self.confirm("관측", "관측 자세가 아니면 관측 자세로 갑니다.%s\n팔 주변이 비어 있습니까?" % ("\n스테레오 스캔으로 1번 관절이 ±26° 돕니다." if st else "")):
            self.worker.request("observe", st)

    def pick_option(self, text):
        """되묻기 답 후보 단추: 그 글을 입력 칸에 넣고 보낸다"""
        if self.busy():
            return
        self.cmd_var.set(text)
        self.start()

    def start(self):
        if self.busy():
            return
        if self.ime:
            self.ime.commit()
        text = self.cmd_var.get().strip()
        if not text:
            self.log("메시지를 입력하세요.")
            return
        st = bool(self.var_stereo.get())
        state = self.worker.chat.state
        if state == "confirm" and CH.is_no(text):
            ask = True                                       # 취소 답은 팔이 움직이지 않는다
        elif state == "confirm":
            ask = self.confirm("실행", "답: %s\n\n계획대로 팔이 움직입니다. 팔 주변을 확인했습니까?" % text)
        else:
            ask = self.confirm("보내기", "메시지: %s\n\n관측 → 계획 → 검증%s 순서로 진행합니다.%s\n관측 자세가 아니면 팔이 관측 자세로 갑니다. 팔 주변을 확인했습니까?"
                               % (text, "" if self.var_confirm.get() else " → 구동 → 확인", "\n스테레오 스캔 포함." if st else ""))
        if ask:
            self.cmd_var.set("")
            if state != "confirm":
                self.tree.delete(*self.tree.get_children())
                self.result_text.set("")
                self.plan_src.set("")
            self.t_start = time.time()
            self.worker.request("command", text, st)

    def chat_reset(self):
        if self.busy():
            return
        self.worker.request("chat_reset")

    def on_confirm(self):
        self.worker.chat.confirm = bool(self.var_confirm.get())
        self.log("계획 확인 후 실행: %s" % ("켬 (계획을 말한 뒤 '네' 를 보내야 움직임)" if self.worker.chat.confirm else "끔 (계획을 말하고 바로 움직임)"))

    def show_chat(self, data):
        role, text = data["role"], data["text"]
        if role == "system" and "새로 시작" in text:
            self.chat_view.clear()
        self.chat_view.add(role, text, options=data.get("options"))
        if role == "assistant":
            self.result_text.set(CH.one_line(text.split("\n")[-1], 160))

    # ---------------------------------------------------------------- 음성
    def mic(self):
        """누르면 녹음 시작, 다시 누르면 끝내고 인식 → 입력 칸에 넣는다 (voice.auto_send 면 바로 보냄)."""
        v = self.worker.voice
        if v.s.get("remote"):                                # 노트북 받아쓰기를 깨운다 (voice_bridge.ps1 이 노트북에서 떠 있어야 함)
            self.mic_remote()
            return
        if not self.mic_on:
            if not v.s.get("enabled"):
                self.log("음성 입력이 꺼져 있습니다. agent_config.json voice.enabled 를 true 로, voice.stt 를 설정하세요 (voice_input.py --list 로 장치 확인).")
                return
            ok, why = v.available()
            if not ok:
                self.log("녹음 불가: %s" % why)
                return
            ready, desc = v.stt_ready()
            if not ready:
                self.log("녹음은 되지만 음성 인식이 없습니다: %s" % desc)
            try:
                v.start()
            except VI.VoiceError as e:
                self.log("녹음 시작 실패: %s" % e)
                return
            self.mic_on = True
            self.mic_blink("녹음 중")
            self.log("녹음 중 (최대 %.0f초). 단추를 다시 누르면 끝납니다." % float(v.s["max_s"]))
            self.root.after(int(float(v.s["max_s"]) * 1000) + 300, self.mic_auto_stop)
            return
        self.mic_stop()

    def mic_auto_stop(self):
        if self.mic_on and not self.worker.voice.recording():
            self.mic_stop()

    def mic_remote(self):
        """voice.remote: 누르면 노트북에 'start' 요청(받아쓰기 켜짐), 다시 누르면 'stop'. 글은 받은편지함으로 돌아와 입력 칸에 들어간다."""
        v = self.worker.voice
        if not self.mic_on:
            try:
                p = VI.send_request(v.s, "start")
            except OSError as e:
                self.log("노트북 받아쓰기 요청 실패: %s" % e)
                return
            self.mic_on = True
            self.mic_blink("듣는 중")
            self.log("노트북 받아쓰기를 켰습니다 (%s). 노트북 쪽에 말하세요. 글이 오지 않으면 노트북의 voice_bridge.ps1 이 떠 있는지 확인" % os.path.basename(p))
            self.root.after(int(float(v.s.get("remote_wait_s") or 20) * 1000), self.mic_remote_timeout)
            return
        try:
            VI.send_request(v.s, "stop")
        except OSError as e:
            self.log("노트북 받아쓰기 정지 요청 실패: %s" % e)
        self.mic_remote_reset()

    def mic_remote_timeout(self):
        if self.mic_on and self.worker.voice.s.get("remote"):
            self.log("노트북에서 글이 오지 않아 '마이크' 를 되돌립니다 (받아쓰기는 노트북에서 계속될 수 있음)")
            self.mic_remote_reset()

    def mic_remote_reset(self):
        self.mic_on = False
        self.btn_mic.configure(text="마이크", bg=self.btn_send.cget("bg"), fg=self.btn_send.cget("fg"))

    def mic_blink(self, label=None):
        """듣는 동안 단추에 '듣는 중' + 점 1~3개를 0.4초마다 돌리고 붉은색을 두 단계로 깜빡인다 (2026-12-08: 긴 글이 잘려 '…' 만 보이던 문제)."""
        if label is not None:
            self.mic_label, self.mic_tick = label, 0
        if not self.mic_on:
            return
        dots = "." * (self.mic_tick % 3 + 1)
        bg = "#c83a3a" if self.mic_tick % 2 == 0 else "#8a2424"
        self.btn_mic.configure(text="%s%s" % (self.mic_label, dots), bg=bg, fg="#ffffff")
        self.mic_tick += 1
        self.root.after(400, self.mic_blink)

    def mic_stop(self):
        self.mic_on = False
        self.btn_mic.configure(text="마이크", bg=self.btn_send.cget("bg"), fg=self.btn_send.cget("fg"))
        try:
            wav = self.worker.voice.stop()
        except VI.VoiceError as e:
            self.log("녹음 실패: %s" % e)
            return
        self.worker.request("voice", wav)

    def poll_inbox(self):
        """받은편지함(runs/voice_inbox.txt)의 새 글을 대화 칸에 넣는다. 팔이 바쁘면(명령 진행 중) 다음에 읽는다."""
        if not self.busy():
            for text in self.inbox.poll():
                self.show_voice(dict(text=text, error=None, src="받은편지함"))
        self.root.after(1000, self.poll_inbox)

    def show_voice(self, data):
        if data.get("text"):
            if self.mic_on and self.worker.voice.s.get("remote"):
                self.mic_remote_reset()
            self.cmd_var.set(data["text"])
            self.log("음성 → 글%s: %s" % ((" (%s)" % data["src"]) if data.get("src") else "", data["text"]))
            if self.worker.voice.s.get("auto_send"):
                self.start()
        elif data.get("error"):
            self.result_text.set("음성 인식 실패: %s" % data["error"])

    def stop(self):
        self.ag.stop.set()
        self.log("정지 요청")

    def on_space(self, event):
        if not isinstance(self.root.focus_get(), (self.tk.Text, self.tk.Entry)):
            self.stop()

    def on_llm(self):
        """목록에서 고른 LLM 을 설정 파일에 적고 다시 연결한다(작업 스레드)."""
        i = self.llm_box.current()
        if i < 0 or i >= len(self.llm_opts) or self.busy():
            return
        s = LS.load_settings()
        s["backend"] = self.llm_opts[i][0]
        LS.save_settings(s)
        self.worker.force_rules = False
        self.worker.request("llm")

    def show_llm(self, data):
        self.llm_opts = LS.options(data["found"])
        self.llm_box.configure(values=[t for _, t in self.llm_opts], state="readonly")
        for i, (c, _) in enumerate(self.llm_opts):
            if c == data["choice"]:
                self.llm_box.current(i)
                break
        self.plan_src.set("계획: %s" % data["desc"])

    def llm_dialog(self):
        """Claude 키·모델, Ollama 주소·모델, 사용할 것(auto/…)을 적어 ~/.config/dofbot/llm.json 에 저장하고 다시 연결한다."""
        tk = self.tk
        from tkinter import ttk
        s = LS.load_settings()
        win = tk.Toplevel(self.root)
        win.title("LLM 설정")
        win.configure(bg=BG)
        win.transient(self.root)
        fields = [("사용할 것", "backend", ["auto", "anthropic", "ollama", "rules"]),
                  ("Claude API 키 (ANTHROPIC_API_KEY)", "anthropic_key", None),
                  ("Claude 모델 (비우면 %s)" % PL.ANTHROPIC_MODEL, "anthropic_model", None),
                  ("Ollama 주소 (비우면 127.0.0.1:11435 → 11434)", "ollama_url", None),
                  ("Ollama 모델 (비우면 서버의 첫 모델, 기본 %s)" % PL.OLLAMA_MODEL, "ollama_model", None)]
        vars_ = {}
        for r, (label, key, choices) in enumerate(fields):
            tk.Label(win, text=label, bg=BG, fg=TEXT, font=f(10), anchor="w").grid(row=r, column=0, sticky="w", padx=8, pady=4)
            v = tk.StringVar(value=s.get(key, ""))
            vars_[key] = v
            if choices:
                w = ttk.Combobox(win, textvariable=v, values=choices, state="readonly", font=f(10), width=12)
            else:
                w = tk.Entry(win, textvariable=v, font=f(10), width=44, show="*" if key == "anthropic_key" else "")
            w.grid(row=r, column=1, sticky="we", padx=8, pady=4)
        note = ("auto: Claude 키 → Ollama → 규칙 파서 순서로 자동. 환경 변수 ANTHROPIC_API_KEY 가 있으면 그것을 먼저 쓴다.\n"
                "저장 위치 %s (이 파일만 읽을 수 있음, 저장소 밖). 키는 저장소에 넣지 않는다." % LS.SETTINGS_PATH)
        tk.Label(win, text=note, bg=BG, fg=MUTED, font=f(9), justify="left", anchor="w").grid(row=len(fields), column=0, columnspan=2, sticky="w", padx=8, pady=(4, 8))

        def save():
            for k, v in vars_.items():
                s[k] = v.get().strip()
            if s["anthropic_key"] and not s["anthropic_key"].startswith("sk-ant-"):
                from tkinter import messagebox
                if not messagebox.askokcancel("확인", "Claude API 키는 보통 sk-ant- 로 시작합니다. 그대로 저장할까요?", parent=win):
                    return
            try:
                LS.save_settings(s)
            except (IOError, OSError) as e:
                self.log("LLM 설정 저장 실패: %s" % e)
                return
            if s["anthropic_key"]:
                os.environ["ANTHROPIC_API_KEY"] = s["anthropic_key"]
            self.log("LLM 설정 저장: %s" % LS.SETTINGS_PATH)
            win.destroy()
            self.worker.force_rules = False
            if not self.busy():
                self.worker.request("llm")
            else:
                self.log("지금은 바쁩니다. 끝나면 LLM 목록에서 다시 고르세요.")

        btns = tk.Frame(win, bg=BG)
        btns.grid(row=len(fields) + 1, column=0, columnspan=2, pady=(0, 8))
        tk.Button(btns, text="저장하고 연결", font=f(10, True), command=save).pack(side="left", padx=4)
        tk.Button(btns, text="취소", font=f(10), command=win.destroy).pack(side="left", padx=4)
        win.grab_set()

    def on_ime(self):
        system = self.ime_box.current() == 1
        self.worker.request("ime", system)

    def show_ime(self, data):
        system = bool(data["system"])
        self.ime.active = not system
        self.ime.commit()
        self.ime_box.current(1 if system else 0)
        if system:
            self.ime_label.configure(text="OS", fg=MUTED)
        else:
            self.ime_label.configure(text="한" if self.ime.enabled else "A", fg=AMBER if self.ime.enabled else BLUE)

    # ---------------------------------------------------------------- 표
    def show_plan(self, plan):
        self.tree.delete(*self.tree.get_children())
        self.plan_src.set("계획: %s" % {"llm": "LLM", "rules": "규칙 파서"}.get(plan.get("source"), plan.get("source") or ""))
        if plan["status"] != "ok":
            self.result_text.set(("질문: " + plan["question"]) if plan["status"] == "clarify" else plan["report"] if plan["status"] == "info" else ("거부: " + plan["reason"]))
            return
        names = {o["id"]: o for o in (plan.get("scene") or {}).get("objects", [])}
        n = 0
        i = 0
        steps = plan["steps"]
        hop_seen = {}                                        # 임시(temp) 단계 횟수: agent.execute 의 키(oid, oid#hopN, oid#back)와 같게
        while i < len(steps):
            n += 1
            if steps[i]["skill"] == "go_home":
                self.tree.insert("", "end", iid="r%d" % n, values=(n, "", "기본 자세로", "", "…", ""), tags=("run",))
                i += 1
                continue
            oid = steps[i]["object_id"]
            o = names.get(oid, {})
            name = PL.KO_NAME.get(o.get("class"), o.get("class", ""))
            if o.get("defect"):
                name += "(%s)" % PL.DEFECT_KO.get(o["defect"], o["defect"])
            p = steps[i + 1]
            dest = p.get("box") or p.get("cell") or ("원래 자리" if p.get("at") else "")
            if steps[i].get("temp"):
                name = ("(되돌림) " if p.get("at") else "(잠시 치움) ") + name
            if p.get("at"):
                iid = oid + "#back"
            elif steps[i].get("temp"):
                k = hop_seen.get(oid, 0)
                hop_seen[oid] = k + 1
                iid = oid if k == 0 else "%s#hop%d" % (oid, k)
            else:
                iid = oid
            if self.tree.exists(iid):
                iid = "%s#%d" % (iid, n)
            self.tree.insert("", "end", iid=iid, values=(n, oid, name, PL.dest_ko(dest) if dest not in ("left", "right") else {"left": "왼쪽", "right": "오른쪽"}[dest], "…", ""), tags=("run",))
            i += 2

    def show_row(self, rec):
        iid = rec.get("row") or rec["id"]                     # 되돌리는 단계는 같은 id 가 두 번 나와 "id#back" 행을 쓴다
        if not iid or not self.tree.exists(iid):
            return
        vals = list(self.tree.item(iid, "values"))
        vals[4] = RESULT_KO.get(rec["result"], rec["result"]) if rec["result"] or not rec.get("tries") else "진행 중"
        note = rec.get("why") or ""
        if rec.get("grip_doubt"):
            note = (note + " " if note else "") + rec["grip_doubt"]
        if rec.get("tries", 0) > 1:
            note = "재시도 %d. " % rec["tries"] + note
        if rec.get("move_s"):
            note = (note + " " if note else "") + "%.0f초" % rec["move_s"]
        vals[5] = note
        tag = "ok" if rec["result"] in ("ok", "dry") else ("bad" if rec["result"] in ("fail", "skip") else "run")
        self.tree.item(iid, values=vals, tags=(tag,))

    # ---------------------------------------------------------------- 카메라
    _cell_px = None

    def cell_polys(self):
        """cells 의 칸 네 모서리를 지면(z=0)에서 영상으로 투영한 [(이름, 다각형 (4,2) int, 가운데 (u,v))]. 보정값(mapper)이 없으면 []."""
        cells = {k: v for k, v in (self.ag.cfg.get("cells") or {}).items() if not k.startswith("_")}
        if not cells:
            return []
        try:
            import numpy as np
            import cv2
            P = C.load_pick()
            m = P._mapper()
            out = []
            for name, (x0, y0, x1, y1) in sorted(cells.items()):
                pts = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0], [(x0 + x1) / 2.0, (y0 + y1) / 2.0, 0]], float).reshape(-1, 1, 3)
                uv, _ = cv2.projectPoints(pts, m.rvec, m.tvec, m.K, m.dist)
                uv = uv.reshape(-1, 2)
                out.append((name, uv[:4].astype(int), (int(uv[4, 0]), int(uv[4, 1]))))
            return out
        except Exception as e:
            if self._cell_px is None:
                self.log("칸 표시 불가(보정값 없음?): %s" % e)
            return []

    def draw_cells(self, vis):
        import cv2
        if self.cam_count % 12 == 0 or self._cell_px is None:          # 마커 자세 갱신(marker_refresh)을 따라가도록 가끔 다시 투영
            self._cell_px = self.cell_polys()
        h, w = vis.shape[:2]
        for name, poly, (cu, cv_) in self._cell_px:
            cv2.polylines(vis, [poly.reshape(-1, 1, 2)], True, CELL_BGR, 1, cv2.LINE_AA)
            if 0 <= cu < w and 0 <= cv_ < h:
                cv2.putText(vis, name, (cu - 10, cv_ + 5), 0, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, name, (cu - 10, cv_ + 5), 0, 0.55, CELL_BGR, 1, cv2.LINE_AA)
        return vis

    def overlay(self, frame):
        import cv2
        vis = frame.copy()
        if self.var_cells.get():
            self.draw_cells(vis)
        if self.busy() and not self.ag.vision.live:
            cv2.putText(vis, "ARM MOVING - detection paused", (8, 470), 0, 0.5, (0, 200, 255), 1)
            return vis
        planned = {}
        for r in self.tree.get_children():
            v = self.tree.item(r, "values")
            planned[v[1]] = {"왼쪽": "left", "오른쪽": "right"}.get(v[3], v[3])
        for it in list(self.ag.vision.items):
            if it.get("box") is None:
                continue
            x0, y0, x1, y1 = [int(v) for v in it["box"]]
            st = "N" if it["status"] == "normal" else "D"
            oid = ""
            for s in self.ag.scene_items:
                if s.get("id") and C.same_object(s, it):
                    oid = s["id"]
                    break
            cell = ""
            if oid:
                for s in self.ag.scene_items:
                    if s.get("id") == oid and s.get("cell"):
                        cell = " " + s["cell"]
            if oid and oid in planned:
                c = BOX_BGR.get(planned[oid], CELL_BGR)
                text = "%s%s %s>%s" % (oid, cell, st, {"left": "L", "right": "R"}.get(planned[oid], planned[oid]))
            elif it.get("gp") is None and (it.get("note") or "").startswith("닿지"):
                c, text = (0, 0, 255), "%s %s OUT" % (it["cls"], st)
            else:
                c, text = (200, 200, 200), "%s%s %s" % (oid or it["cls"], cell, st)
            cv2.rectangle(vis, (x0, y0), (x1, y1), c, 2)
            if it.get("lying"):
                e0, e1, g = [(int(q[0]), int(q[1])) for q in it["lying"]["ends_px"]]
                cv2.line(vis, e0, e1, (255, 0, 255), 2)
                cv2.circle(vis, g, 6, (0, 0, 255), -1)
                text += " LYING"
            ty = y0 - 5 if y0 > 16 else y1 + 14
            cv2.putText(vis, text, (x0, ty), 0, 0.45, (0, 0, 0), 3)
            cv2.putText(vis, text, (x0, ty), 0, 0.45, c, 1)
        return vis

    def poll_camera(self):
        started = time.monotonic()
        # 화면 끊김 진단(2026-12-07): 예약한 시각보다 얼마나 늦게 불렸는지 재서 10초마다 최대 지연이 150 ms 를 넘으면 기록에 남긴다
        due = getattr(self, "_cam_due", None)
        if due is not None:
            late = (started - due) * 1000.0
            self._cam_late = max(getattr(self, "_cam_late", 0.0), late)
            if started - getattr(self, "_cam_late_t", started) > 10.0:
                if self._cam_late > 150:
                    self.log("[진단] 화면 갱신이 최대 %.0f ms 늦음 (10초 동안). 검출 스레드·메모리 부족이 원인일 수 있음" % self._cam_late)
                self._cam_late, self._cam_late_t = 0.0, started
            elif not hasattr(self, "_cam_late_t"):
                self._cam_late_t = started
        frame, count, status, fps = self.ag.camera.latest()
        if frame is not None and count != self.cam_count:
            self.cam_count = count
            from camera_view import frame_to_photo
            self.photo = frame_to_photo(self.root, self.overlay(frame), 640, 480)
            self.cam_label.configure(image=self.photo, text="", width=640, height=480)
        v = self.ag.vision
        self.cam_text.set("%s · %.1f fps · 검출 %d개 (%.0f ms)%s" % (status, fps, len(v.items), v.ms, "" if v.error is None else " · 모델 오류"))
        spent = int((time.monotonic() - started) * 1000)
        wait = max(15, int(1000 / self.args.view_fps) - spent)
        self._cam_due = time.monotonic() + wait / 1000.0
        self.root.after(wait, self.poll_camera)

    # ---------------------------------------------------------------- 이벤트
    def poll_events(self):
        try:
            while True:
                ev = self.events.get_nowait()
                kind, data = ev[0], ev[1]
                try:
                    self.handle_event(kind, data)
                except Exception as e:                       # 표 갱신 등 화면 쪽 오류로 이벤트 루프가 죽으면 기록·계획이 모두 안 보인다 (2026-12-08 실물: 같은 id 행 두 번 → 멈춤)
                    self.log("[화면 오류] %s 이벤트: %s" % (kind, e))
        except queue.Empty:
            pass
        if self.auto:
            self.autotest()
        self.root.after(80, self.poll_events)

    def handle_event(self, kind, data):
        if True:
            if True:
                if kind == "log":
                    self.log(data, to_file=False)
                elif kind == "state":
                    self.show_state()
                elif kind == "stage":
                    self.stage = data
                    self.show_state()
                elif kind == "scene":
                    self.scene_text.set("장면: " + data["summary"])
                elif kind == "plan":
                    self.show_plan(data)
                elif kind == "row":
                    self.show_row(data)
                elif kind == "llm":
                    self.show_llm(data)
                elif kind == "ime":
                    self.show_ime(data)
                elif kind == "chat":
                    self.show_chat(data)
                elif kind == "voice":
                    self.show_voice(data)
                elif kind == "done":
                    if data.get("sentence"):
                        self.result_text.set(data["sentence"])
                    self.t_start = None
                    self.last_rec = data

    stage = ""
    last_rec = None

    def tick(self):
        if self.t_start is not None:
            self.show_state()
        self.root.after(500, self.tick)

    def show_state(self):
        b = self.worker.busy
        connected = self.ag.run is not None
        if b == "start":
            text = "준비 중 (모델 여는 중)"
        elif b is None:
            text = "대기 (팔 연결됨)" if connected else "팔 연결 안 됨"
            self.stage = ""
        elif b == "command":
            used = (time.time() - self.t_start) if self.t_start else 0
            text = "실행 중 %s   경과 %d초 (기준 %d초)" % (self.stage, used, A.TIME_BUDGET_S)
        else:
            text = "동작 중: %s %s" % ({"connect": "팔 연결", "look": "관측 자세로", "observe": "관측", "llm": "LLM 연결", "ime": "입력기 전환",
                                     "voice": "음성 인식", "chat_reset": "새 대화"}.get(b, b), self.stage)
        c = self.ag.counts
        self.state_text.set("%s   |   상자 왼쪽 %d · 오른쪽 %d" % (text, c.get("left", 0), c.get("right", 0)))
        idle = b is None
        self.btn_connect.configure(state="normal" if idle else "disabled")
        for btn in (self.btn_look, self.btn_observe, self.btn_start, self.btn_send):
            btn.configure(state="normal" if idle and connected else "disabled")
        if idle:
            st = self.worker.chat.state
            if st == "clarify":
                text += "   |   답을 기다리는 중"
            elif st == "confirm":
                text += "   |   실행 여부(네/아니오)를 기다리는 중"
            self.state_text.set("%s   |   상자 왼쪽 %d · 오른쪽 %d" % (text, c.get("left", 0), c.get("right", 0)))

    def _open_log(self):
        try:
            d = os.path.join(HERE, "runs")
            if not os.path.isdir(d):
                os.makedirs(d)
            return io.open(os.path.join(d, "ui_%s_%s.txt" % (datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), self.ag.mode)), "a", encoding="utf-8")
        except (IOError, OSError):
            return None

    def log_async(self, message):
        """작업 스레드에서 부르는 log: 화면 스레드로 넘긴다. 파일에는 여기서 바로 쓴다(화면 루프가 멈춰도 기록이 남게, 2026-12-08)"""
        if self.log_file is not None:
            try:
                self.log_file.write(u"%s  %s\n" % (datetime.datetime.now().strftime("%H:%M:%S"), message))
                self.log_file.flush()
            except (IOError, OSError, ValueError):
                self.log_file = None
        self.events.put(("log", message, True))

    def log(self, message, to_file=True):
        line = "{}  {}".format(datetime.datetime.now().strftime("%H:%M:%S"), message)
        print(line, file=sys.stderr, flush=True)
        if to_file and self.log_file is not None:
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
        """--autotest "명령": 준비 → 연결 → 명령 실행 → 결과 확인 → 닫기"""
        a = self.auto
        if a["step"] == 0 and self.ag.vision.ready.is_set() and not self.busy():
            self.connect()
            a["step"] = 1
        elif a["step"] == 1 and self.ag.run is not None and not self.busy():
            self.cmd_var.set(self.args.autotest)
            self.start()
            a["step"], a["t1"] = 2, time.time()
        elif a["step"] == 2 and time.time() - a["t1"] > 2 and not self.busy():
            rec = self.last_rec
            ok = rec is not None and rec["plan"] and rec["plan"]["status"] == "ok" and rec["result"] and \
                all(r["result"] == "ok" for r in rec["result"]) and len(self.tree.get_children()) == len(rec["result"]) and bool(self.result_text.get())
            self.exit_code = 0 if ok else 1
            a["step"] = 3
            self.close()
        elif time.time() - a["t0"] > 300:
            self.exit_code = 2
            a["step"] = 3
            self.close()

    def close(self):
        if self.closing:
            return
        if self.busy() and self.ag.mode == "execute":
            from tkinter import messagebox
            if not messagebox.askokcancel("종료", "팔이 동작 중입니다. 정지하고 종료할까요?", parent=self.root):
                return
        self.closing = True
        self.btn_close.configure(state="disabled")
        self.log("종료합니다. 팔은 지금 위치에 있습니다.")
        self.root.update_idletasks()
        self.ag.stop.set()
        self.worker.request("quit")
        self.worker.join(8)
        self.ag.close()                     # 검출 스레드(TensorRT) 정리를 기다린 뒤 닫는다
        cam = self.ag.camera
        if hasattr(cam, "shutdown"):
            cam.shutdown()
        if hasattr(cam, "join") and getattr(cam, "is_alive", lambda: False)():
            cam.join(3)
        self.auto = None
        self.root.destroy()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--execute", action="store_true", help="실제 팔을 움직인다 (없으면 가짜 팔)")
    p.add_argument("--sim", action="store_true", help="가상 장면 + 가짜 팔")
    p.add_argument("--stereo", action="store_true")
    p.add_argument("--no-stereo", action="store_true")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--speed", type=float, default=30.0)
    p.add_argument("--model", default=None)
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--no-ime", action="store_true", help="내장 한글 조합기를 끈다 (ibus-hangul 등 시스템 입력기를 쓸 때)")
    p.add_argument("--confirm", action="store_true", help="계획을 말한 뒤 대화로 '네' 를 받아야 움직인다 (agent_config.json chat.confirm 과 같음)")
    p.add_argument("--no-ask", action="store_true", help="실제 팔에서 '팔 주변을 확인했습니까?' 확인 창을 띄우지 않는다 (agent_config.json chat.ask_arm false 와 같음)")
    p.add_argument("--config", default=A.CONFIG_PATH)
    p.add_argument("--scene", default=None, help="--sim 장면: 이름 또는 이름:X:Y 를 쉼표로")
    p.add_argument("--sim-fast", type=float, default=4.0)
    p.add_argument("--view-fps", type=float, default=12.0)
    p.add_argument("--autotest", default=None, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.execute and a.sim:
        sys.exit("--execute 와 --sim 은 함께 쓸 수 없습니다.")
    cfg = A.load_config(a.config)
    if a.no_llm:
        cfg["llm"]["backend"] = "rules"           # 작업 스레드의 LLM 탐색도 규칙 파서로 못 박는다(Worker.force_rules)
    mode = "execute" if a.execute else ("sim" if a.sim else "dry")
    C.load_pick(real_arm=a.execute)
    changed = C.apply_config(cfg)
    world = None
    if a.sim:
        import sim_world
        if a.scene:
            sc = []
            for tok in a.scene.split(","):
                f = tok.split(":")
                sc.append([f[0], float(f[1]), float(f[2])] if len(f) >= 3 else f[0])
            cfg = dict(cfg, sim=dict(cfg["sim"], scene=sc))
        world = sim_world.SimWorld(cfg)
        camera, make_detector = world, (lambda: sim_world.SimDetector(world))
    else:
        from camera_view import Camera
        camera = Camera(a.camera)
        model = a.model or C.default_model()
        make_detector = lambda: C.YoloDetector(model)

    prepare_display()
    import tkinter as tk
    root = tk.Tk()
    events = queue.Queue()
    ag = A.Agent(cfg, mode, camera, make_detector, speed=a.speed, tscale=a.sim_fast, world=world)
    worker = Worker(ag, events)
    worker.force_rules = bool(a.no_llm)
    ui = AgentUI(root, a, ag, worker, events)
    if changed:
        ui.log("sort_config.json 으로 바꾼 값: " + ", ".join(changed))
    if mode != "sim":
        ui.log("모델: %s" % (a.model or C.default_model()))
    if hasattr(camera, "start"):
        camera.start()
    worker.start()
    worker.request("start")
    root.mainloop()
    sys.exit(ui.exit_code)


if __name__ == "__main__":
    main()
