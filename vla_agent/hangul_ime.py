# -*- coding: utf-8 -*-
"""tkinter Entry 용 내장 두벌식 한글 조합기. Python 3.6.

Jetson 에는 ibus-hangul 이 없어 tkinter 창에서 한글을 칠 수 없다(ibus 는 떠 있지만 엔진이 simple 만 있다).
시스템 입력기 없이 쓸 수 있게 Entry 의 키 입력을 가로채 두벌식으로 조합한다.

  ime = HangulEntry(entry, on_change=lambda ko: ...)   # ko: True=한글, False=영문
  ime.enabled                                          # 현재 한/영 상태

한/영 전환: 한/영 키(Hangul), 오른쪽 Alt, Shift+Space. Ctrl 조합키·화살표·마우스 클릭은 조합을 끝내고 그대로 넘긴다.
시스템 입력기(ibus-hangul 등)가 넣어 주는 완성 글자는 건드리지 않는다.
"""
from __future__ import print_function
import string
import subprocess

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"   # 인덱스 +1 이 종성 코드

KEYMAP = {
    "q": "ㅂ", "w": "ㅈ", "e": "ㄷ", "r": "ㄱ", "t": "ㅅ", "y": "ㅛ", "u": "ㅕ", "i": "ㅑ", "o": "ㅐ", "p": "ㅔ",
    "a": "ㅁ", "s": "ㄴ", "d": "ㅇ", "f": "ㄹ", "g": "ㅎ", "h": "ㅗ", "j": "ㅓ", "k": "ㅏ", "l": "ㅣ",
    "z": "ㅋ", "x": "ㅌ", "c": "ㅊ", "v": "ㅍ", "b": "ㅠ", "n": "ㅜ", "m": "ㅡ",
    "Q": "ㅃ", "W": "ㅉ", "E": "ㄸ", "R": "ㄲ", "T": "ㅆ", "O": "ㅒ", "P": "ㅖ",
}
for _c in "YUIASDFGHJKLZXCVBNM":
    KEYMAP[_c] = KEYMAP[_c.lower()]

VOWEL_PAIR = {("ㅗ", "ㅏ"): "ㅘ", ("ㅗ", "ㅐ"): "ㅙ", ("ㅗ", "ㅣ"): "ㅚ", ("ㅜ", "ㅓ"): "ㅝ", ("ㅜ", "ㅔ"): "ㅞ",
              ("ㅜ", "ㅣ"): "ㅟ", ("ㅡ", "ㅣ"): "ㅢ"}
JONG_PAIR = {("ㄱ", "ㅅ"): "ㄳ", ("ㄴ", "ㅈ"): "ㄵ", ("ㄴ", "ㅎ"): "ㄶ", ("ㄹ", "ㄱ"): "ㄺ", ("ㄹ", "ㅁ"): "ㄻ",
             ("ㄹ", "ㅂ"): "ㄼ", ("ㄹ", "ㅅ"): "ㄽ", ("ㄹ", "ㅌ"): "ㄾ", ("ㄹ", "ㅍ"): "ㄿ", ("ㄹ", "ㅎ"): "ㅀ",
             ("ㅂ", "ㅅ"): "ㅄ"}
JONG_SPLIT = dict((v, k) for k, v in JONG_PAIR.items())


def is_vowel(j):
    return j in JUNG


def compose(cho, jung, jong):
    """초·중·종성(문자 또는 None) → 글자. 초성만/중성만이면 낱자 그대로."""
    if cho and jung:
        return chr(0xAC00 + CHO.index(cho) * 588 + JUNG.index(jung) * 28 + (JONG.index(jong) + 1 if jong else 0))
    return cho or jung or ""


class Composer(object):
    """두벌식 자모를 한 글자씩 조합한다. feed() 는 (확정 문자열, 조합 중 문자열) 을 돌려준다."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.cho = self.jung = self.jong = None
        self.keys = []          # 조합 중인 글자를 만든 자모 (백스페이스용)

    @property
    def preedit(self):
        return compose(self.cho, self.jung, self.jong)

    def flush(self):
        s = self.preedit
        self.reset()
        return s

    def feed(self, j):
        out = ""
        if is_vowel(j):
            if self.jung is None:
                self.jung = j
            elif self.jong is not None:                     # 받침을 다음 글자 초성으로 넘긴다
                first, moved = JONG_SPLIT.get(self.jong, (None, self.jong))
                self.jong = first
                out = self.preedit
                self.cho, self.jung, self.jong, self.keys = moved, j, None, [moved]
            elif (self.jung, j) in VOWEL_PAIR and len(self.keys) and self.keys[-1] == self.jung:
                self.jung = VOWEL_PAIR[(self.jung, j)]
            else:
                out = self.flush()
                self.jung = j
        else:
            if self.cho is None and self.jung is None:
                self.cho = j
            elif self.jung is None:                         # 초성만 있는데 자음이 또 오면 앞 글자 확정
                out = self.flush()
                self.cho = j
            elif self.jong is None:
                if j in JONG:
                    self.jong = j
                else:                                       # ㄸㅃㅉ 는 받침이 없다
                    out = self.flush()
                    self.cho = j
            elif (self.jong, j) in JONG_PAIR:
                self.jong = JONG_PAIR[(self.jong, j)]
            else:
                out = self.flush()
                self.cho = j
        self.keys.append(j)
        return out, self.preedit

    def backspace(self):
        """조합 중 글자에서 자모 하나를 지운다. 조합 중이 아니면 False."""
        if not self.keys:
            return False
        keys = self.keys[:-1]
        self.reset()
        for j in keys:
            self.feed(j)
        return True


class HangulEntry(object):
    """tk.Entry 에 붙여 한글을 조합해 넣는다. 조합 중 글자는 Entry 안에 바로 쓰고 다음 키에서 바꾼다."""

    TOGGLE_KEYSYMS = ("Hangul", "Alt_R", "Hangul_Hanja")
    PASS_KEYSYMS = ("Left", "Right", "Home", "End", "Up", "Down", "Tab", "Escape", "Delete", "Insert")
    MODIFIER_KEYSYMS = ("Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L", "Caps_Lock", "Super_L", "Super_R")   # 누르는 것만으로는 조합을 끝내지 않는다 (2026-12-08: Shift 를 누르는 순간 '이' 가 확정돼 '이ㅆ')

    def __init__(self, entry, enabled=True, on_change=None):
        self.entry, self.enabled, self.on_change = entry, enabled, on_change
        self.active = True                                   # False 면 키를 전혀 가로채지 않는다(시스템 입력기 사용)
        self.comp = Composer()
        self.pre_len = 0                                     # Entry 에 들어 있는 조합 중 글자 수(0 또는 1)
        entry.bind("<KeyPress>", self.on_key)
        entry.bind("<Button>", lambda e: self.commit())
        entry.bind("<FocusOut>", lambda e: self.commit())
        if on_change:
            on_change(enabled)

    def set_enabled(self, on):
        self.commit()
        self.enabled = bool(on)
        if self.on_change:
            self.on_change(self.enabled)

    def toggle(self):
        self.set_enabled(not self.enabled)

    def commit(self):
        """조합을 끝낸다. 글자는 Entry 에 이미 있으므로 상태만 비운다."""
        self.comp.reset()
        self.pre_len = 0

    def _replace_preedit(self, text):
        e = self.entry
        pos = e.index("insert")
        if self.pre_len:
            e.delete(pos - self.pre_len, pos)
        if text:
            e.insert("insert", text)

    def on_key(self, event):
        if not self.active:
            return None
        ks = event.keysym
        if ks in self.TOGGLE_KEYSYMS or (ks == "space" and event.state & 0x1):
            self.toggle()
            return "break"
        if not self.enabled:
            return None
        if event.state & 0x4 or event.state & 0x8:           # Ctrl / Alt 조합키
            self.commit()
            return None
        if ks == "BackSpace":
            if self.pre_len and self.comp.backspace():
                pre = self.comp.preedit
                self._replace_preedit(pre)
                self.pre_len = len(pre)
                if not pre:
                    self.comp.reset()
                return "break"
            self.commit()
            return None
        if ks in self.MODIFIER_KEYSYMS:                      # Shift 등 조합키 자체: 아무것도 하지 않는다 (다음 글자 키에서 ㅆ·ㅒ 등을 처리)
            return None
        if ks in self.PASS_KEYSYMS:
            self.commit()
            return None
        ch = event.char
        if len(ch) == 1 and ch in string.ascii_letters:
            ch = ch.upper() if event.state & 0x1 else ch.lower()   # Caps Lock(0x2) 무시: 쌍자음은 Shift 로만 (2026-12-08, Caps Lock 켜진 채 '지우개' 가 '찌우꺠')
        if ch in KEYMAP:
            if self.entry.selection_present():
                self.entry.delete("sel.first", "sel.last")
                self.commit()
            out, pre = self.comp.feed(KEYMAP[ch])
            self._replace_preedit(out + pre)
            self.pre_len = len(pre)
            return "break"
        self.commit()                                        # 공백·숫자·기호·Enter 등은 그대로
        return None


# ---------------------------------------------------------------- 시스템 입력기(ibus) 도우미
def _ibus(args, timeout=4.0):
    """ibus 명령 한 번. (성공 여부, 출력). DISPLAY 가 없으면 ibus 가 데몬을 못 찾는다(agent_ui.prepare_display 가 :1 을 넣는다)."""
    try:
        out = subprocess.check_output(["ibus"] + list(args), stderr=subprocess.STDOUT, timeout=timeout)
        return True, out.decode("utf-8", "replace").strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        out = getattr(e, "output", b"") or b""
        return False, (out.decode("utf-8", "replace") if isinstance(out, bytes) else str(e)).strip()


def ibus_engines():
    """ibus 에 등록된 엔진 이름 목록(예: xkb:us::eng, hangul). ibus 가 없으면 []."""
    ok, out = _ibus(["list-engine"])
    if not ok:
        return []
    names = []
    for line in out.splitlines():
        line = line.strip()
        if " - " in line and not line.startswith("language:"):
            names.append(line.split(" - ", 1)[0].strip())
    return names


def ibus_engine(name=None):
    """현재 엔진 이름을 돌려주거나(name=None), 엔진을 바꾼다. 실패하면 None."""
    ok, out = _ibus(["engine"] + ([name] if name else []))
    if not ok:
        return None
    return out if name is None else name


def type_string(comp, keys):
    """시험용: 영문 키 문자열을 조합기에 넣어 결과 문자열을 돌려준다."""
    out = ""
    for k in keys:
        if k in KEYMAP:
            o, _ = comp.feed(KEYMAP[k])
            out += o
        else:
            out += comp.flush() + k
    return out + comp.flush()


if __name__ == "__main__":
    tests = [("dkssudgktpdy", "안녕하세요"), ("rjswjswlfmf dhlsWhr tkdwkdp sjgdj", "건전지를 왼쪽 상자에 넣어"),
             ("qlxk500dmf dhlsWhrdmfh dhfaruwnj", "비타500을 왼쪽으로 옮겨줘"), ("xkrrnrhd gkskaks dhfmsWhrdp sjgdj", "탁구공 하나만 오른쪽에 넣어"),
             ("rkqtdl", "값이"), ("ekfr", "닭"), ("ekfrl", "달기"), ("ekfrdl", "닭이"), ("Qkfrks", "빨간"), ("dhk", "와"), ("dnjs", "원"),
             ("rksek", "간다"), ("tkfkd", "사랑"), ("ekfrEk", "닭따"), ("rmfj", "그러"), ("rhkdy", "과요"), ("dhoa", "왬"), ("dnpfh", "웨로"),
             ("a1b2", "ㅁ1ㅠ2"), ("ABC", "뮻")]
    ok = True
    for keys, want in tests:
        got = type_string(Composer(), keys)
        ok &= got == want
        print("%s %-32s %s" % ("OK " if got == want else "BAD", keys, got))
    c = Composer()
    for k in "ekfr":
        c.feed(KEYMAP[k])
    seq = [c.preedit]
    while c.backspace() and c.preedit:
        seq.append(c.preedit)
    print("backspace 닭 ->", " ".join(seq), "OK" if seq == ["닭", "달", "다", "ㄷ"] else "BAD")
    ok &= seq == ["닭", "달", "다", "ㄷ"]
    print("ALL OK" if ok else "FAIL")
