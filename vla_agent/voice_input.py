# -*- coding: utf-8 -*-
"""음성 명령 입력 준비 (2026-12-06). 마이크 녹음(arecord) + 음성 인식(STT) 백엔드 자리.

현재 Jetson 에는 STT 라이브러리(vosk, whisper, speech_recognition)도 pyaudio 도 없다. 녹음은 ALSA `arecord` 로 하고,
인식은 설정(agent_config.json "voice")으로 고른다:
  stt "none"  : 미설정. 녹음만 하고 "STT 미설정" 을 알린다 (기본).
  stt "http"  : OpenAI 호환 /v1/audio/transcriptions (multipart, 필드 file·model·language). 로컬 whisper 서버(faster-whisper-server 등)나
                Windows PC 의 서버를 Ollama 처럼 SSH 터널로 묶어 쓸 수 있다. 주소 stt_url, 키 환경 변수 DOFBOT_STT_KEY(선택), 모델 stt_model.
  stt "cmd"   : 외부 명령. stt_cmd 의 {wav} 를 파일 경로로 바꿔 실행하고 표준 출력을 글로 쓴다 (whisper.cpp 등).
  stt "vosk"  : vosk 가 설치돼 있으면 로컬 모델(stt_model = 모델 폴더)로 인식한다. 지금은 설치돼 있지 않다.

    v = VoiceInput(cfg["voice"], log)
    v.devices()                 # arecord -l 의 녹음 장치 목록
    v.start()                   # 녹음 시작 (arecord 프로세스). max_s 뒤 자동 종료
    wav = v.stop()              # 녹음 끝 → WAV 경로
    text = v.transcribe(wav)    # 글. 실패하면 VoiceError

    python3 voice_input.py --list            # 장치
    python3 voice_input.py --record 3        # 3초 녹음 후 인식 시도

받은편지함(inbox, 2026-12-07): Jetson 에 STT 가 없어도 Windows 의 받아쓰기(Win + H)로 만든 글을 SSH 로 Jetson 의 파일
  runs/voice_inbox.txt 에 한 줄(UTF-8 base64)씩 붙이면 agent_ui 가 1초마다 읽어 대화 칸에 넣는다(auto_send 면 바로 보냄).
  Windows 쪽은 voice_send.ps1 / Start_VoiceSend.cmd. Jetson 에서 손으로 넣어 볼 때: python3 voice_input.py --send "지우개를 왼쪽에"
    box = Inbox(cfg["voice"])   # 시작 때 파일 끝부터 읽는다 (이전 글은 무시)
    box.poll()                  # 새 글 목록
Python 3.6.
"""
from __future__ import print_function
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "runs", "voice")
STDCXX_DIR = os.path.expanduser("~/.local/lib/stdcxx10")     # Ubuntu 20.04 의 libstdc++6(GCC 10)·libgcc-s1 을 dpkg-deb -x 로 풀어 둔 곳 (2026-12-08)


def preload_stdcxx(log=None):
    """vosk 0.3.45 의 libvosk.so 는 GCC 9 이상 libstdc++ 의 기호(basic_ostringstream 기본 생성자)를 쓰는데 JetPack 4.6(Ubuntu 18.04) 은 GCC 8 이라
    'undefined symbol' 로 로드되지 않는다. sudo 없이 쓰려고 STDCXX_DIR 의 새 libstdc++ 를 cv2·TensorRT 보다 먼저 전역(RTLD_GLOBAL)으로 올린다.
    그러면 뒤에 오는 라이브러리는 같은 soname 이 이미 로드돼 있어 이것을 쓴다(새 libstdc++ 는 옛 기호를 모두 포함). 폴더가 없으면 아무것도 안 한다.
    agent_ui 가 agent(→ cv2) 를 import 하기 전에 부른다. 반환: 올렸으면 True."""
    if not os.path.isdir(STDCXX_DIR):
        return False
    import ctypes
    try:
        for name in ("libgcc_s.so.1", "libstdc++.so.6"):
            p = os.path.join(STDCXX_DIR, name)
            if os.path.exists(p):
                ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
        return True
    except OSError as e:
        if log:
            log("[주의] 새 libstdc++ 를 올리지 못함 (%s). vosk 가 안 될 수 있음" % e)
        return False
DEFAULTS = {"enabled": False, "device": "default", "rate": 16000, "max_s": 8.0, "stt": "none", "stt_url": "", "stt_model": "whisper-1",
            "stt_cmd": "", "language": "ko", "auto_send": False, "timeout_s": 20.0, "inbox": True, "inbox_path": "",
            "remote": False, "request_path": "", "remote_wait_s": 20.0}
# remote(2026-12-08): 마이크 단추가 Jetson 에서 녹음하지 않고 노트북의 받아쓰기(Win + H)를 깨운다. runs/voice_request.txt 에 "<시각> start|stop" 한 줄을
#   붙이면 노트북의 voice_bridge.ps1 이 SSH tail -F 로 그 줄을 받아 Win + H 를 누르고, 받아쓴 글을 받은편지함(inbox)으로 보낸다. Jetson 에 마이크가 없어도 된다.
REQUEST_DEFAULT = os.path.join(HERE, "runs", "voice_request.txt")


def request_path(s):
    return os.path.expanduser(s.get("request_path") or "") or REQUEST_DEFAULT


def send_request(s, kind):
    """노트북 받아쓰기 요청 한 줄("<epoch> start|stop")을 요청 파일에 붙인다. 반환 파일 경로."""
    p = request_path(s)
    d = os.path.dirname(p)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(p, "a", encoding="utf-8") as f:
        f.write("%d %s\n" % (int(time.time()), kind))
    return p


class VoiceError(RuntimeError):
    pass


def settings(cfg):
    s = dict(DEFAULTS)
    s.update((k, v) for k, v in ((cfg or {}).get("voice") or {}).items() if not k.startswith("_"))
    return s


def list_devices():
    """arecord -l 의 녹음 장치: [{"card": 1, "device": 0, "name": "...", "hw": "plughw:1,0"}]"""
    if not shutil.which("arecord"):
        return []
    try:
        out = subprocess.check_output(["arecord", "-l"], stderr=subprocess.STDOUT, timeout=5).decode("utf-8", "replace")
    except Exception:
        return []
    devs = []
    for m in re.finditer(r"card (\d+): ([^\[]+)\[([^\]]*)\], device (\d+): ([^\[]+)\[([^\]]*)\]", out):
        c, d = int(m.group(1)), int(m.group(4))
        devs.append({"card": c, "device": d, "name": "%s / %s" % (m.group(3).strip() or m.group(2).strip(), m.group(5).strip()),
                     "hw": "plughw:%d,%d" % (c, d)})
    return devs


def has_usb_mic():
    """USB 마이크처럼 보이는 장치가 있나 (Jetson 내장 tegra 코덱은 보통 마이크가 연결돼 있지 않다)."""
    return any("tegra" not in d["name"].lower() for d in list_devices())


class VoiceInput(object):
    def __init__(self, vcfg=None, log=None):
        self.s = dict(DEFAULTS)
        self.s.update((k, v) for k, v in (vcfg or {}).items() if not k.startswith("_"))
        self.log = log or (lambda t: print(t, flush=True))
        self.proc, self.path, self.t0 = None, None, None

    # ------------------------------------------------------------ 녹음
    def available(self):
        """(녹음 가능 여부, 이유)"""
        if not shutil.which("arecord"):
            return False, "arecord(alsa-utils) 없음"
        if not list_devices():
            return False, "녹음 장치 없음 (arecord -l)"
        if self.s["device"] == "auto" and self.pick_device() is None:
            return False, "USB 마이크가 없습니다 (카메라 내장 마이크는 무음, Jetson 본체는 입력 없음). USB 마이크를 꽂고 다시 누르세요"
        return True, ""

    SKIP_DEVICE_WORDS = ("tegra", "Camera", "HDMI")

    def pick_device(self):
        """device "auto": arecord -l 의 장치 중 Jetson 본체(tegra)·USB 카메라 내장 마이크(무음, 2026-12-08 측정)·HDMI 를 뺀 첫 USB 장치. 없으면 None."""
        for d in list_devices():
            if not any(w.lower() in d["name"].lower() for w in self.SKIP_DEVICE_WORDS):
                return d["hw"]
        return None

    def device(self):
        return (self.pick_device() or "plughw:2,0") if self.s["device"] == "auto" else str(self.s["device"])

    def recording(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        ok, why = self.available()
        if not ok:
            raise VoiceError(why)
        if self.recording():
            return self.path
        if not os.path.isdir(OUT_DIR):
            os.makedirs(OUT_DIR)
        self.path = os.path.join(OUT_DIR, time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6] + ".wav")
        cmd = ["arecord", "-q", "-D", self.device(), "-f", "S16_LE", "-c", "1", "-r", str(int(self.s["rate"])),
               "-d", str(int(round(float(self.s["max_s"])))), self.path]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.t0 = time.time()
        time.sleep(0.2)
        if self.proc.poll() is not None:
            err = self.proc.stderr.read().decode("utf-8", "replace").strip()
            self.proc = None
            raise VoiceError("arecord 실패: %s" % (err or self.proc))
        return self.path

    def stop(self):
        """녹음을 끝내고 WAV 경로를 돌려준다 (파일이 비어 있으면 VoiceError)."""
        if self.proc is None:
            raise VoiceError("녹음 중이 아님")
        p, self.proc = self.proc, None
        if p.poll() is None:
            try:
                p.terminate()                           # SIGTERM: arecord 가 WAV 헤더를 닫는다
                p.wait(3)
            except Exception:
                p.kill()
        dur = time.time() - (self.t0 or time.time())
        if not self.path or not os.path.exists(self.path) or os.path.getsize(self.path) < 1000:
            raise VoiceError("녹음 파일이 비어 있음 (%.1f초)" % dur)
        self.log("녹음 %.1f초: %s" % (dur, self.path))
        return self.path

    # ------------------------------------------------------------ 인식
    def stt_ready(self):
        """(쓸 수 있나, 설명)"""
        k = self.s["stt"]
        if k == "none":
            return False, "STT 미설정 (agent_config.json voice.stt: http / cmd / vosk)"
        if k == "http":
            return (bool(self.s["stt_url"]), "http %s" % (self.s["stt_url"] or "(stt_url 없음)"))
        if k == "cmd":
            return (bool(self.s["stt_cmd"]), "cmd %s" % (self.s["stt_cmd"] or "(stt_cmd 없음)"))
        if k == "vosk":
            try:
                import vosk  # noqa: F401
                return os.path.isdir(self.s["stt_model"]), "vosk %s" % self.s["stt_model"]
            except ImportError:
                return False, "vosk 미설치"
        return False, "모르는 stt 종류 %r" % k

    def transcribe(self, wav):
        ok, desc = self.stt_ready()
        if not ok:
            raise VoiceError(desc)
        k = self.s["stt"]
        t0 = time.time()
        if k == "http":
            text = self._http(wav)
        elif k == "cmd":
            text = self._cmd(wav)
        else:
            text = self._vosk(wav)
        text = re.sub(r"\s+", " ", text or "").strip()
        self.log("음성 인식 %.1f초: %s" % (time.time() - t0, text or "(빈 결과)"))
        if not text:
            raise VoiceError("인식 결과가 비어 있음")
        return text

    def _http(self, wav):
        import urllib.request as rq
        boundary = "----dofbot" + uuid.uuid4().hex
        with open(wav, "rb") as f:
            data = f.read()
        fields = [("model", self.s["stt_model"]), ("language", self.s["language"]), ("response_format", "json")]
        body = b""
        for k, v in fields:
            body += ("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n" % (boundary, k, v)).encode("utf-8")
        body += ("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n" % boundary).encode("utf-8")
        body += data + ("\r\n--%s--\r\n" % boundary).encode("utf-8")
        headers = {"Content-Type": "multipart/form-data; boundary=%s" % boundary}
        key = os.getenv("DOFBOT_STT_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
        req = rq.Request(self.s["stt_url"], data=body, headers=headers)
        try:
            with rq.urlopen(req, timeout=float(self.s["timeout_s"])) as r:
                raw = r.read(1048576).decode("utf-8", "replace")
        except Exception as e:
            raise VoiceError("STT 요청 실패: %s" % e)
        try:
            return json.loads(raw).get("text", "")
        except ValueError:
            return raw

    def _cmd(self, wav):
        cmd = self.s["stt_cmd"].replace("{wav}", wav)
        try:
            out = subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL, timeout=float(self.s["timeout_s"]))
        except subprocess.CalledProcessError as e:
            raise VoiceError("STT 명령 실패 (%d)" % e.returncode)
        except subprocess.TimeoutExpired:
            raise VoiceError("STT 명령 시간 초과")
        return out.decode("utf-8", "replace")

    def _vosk(self, wav):
        import vosk
        import wave
        model = getattr(self, "_vosk_model", None)
        if model is None:                                    # 모델 적재는 약 7초(소형 한국어 모델) → 한 번만 올려 둔다
            try:
                vosk.SetLogLevel(-1)
            except Exception:
                pass
            model = self._vosk_model = vosk.Model(self.s["stt_model"])
        wf = wave.open(wav, "rb")
        rec = vosk.KaldiRecognizer(model, wf.getframerate())
        while True:
            chunk = wf.readframes(4000)
            if not chunk:
                break
            rec.AcceptWaveform(chunk)
        return json.loads(rec.FinalResult()).get("text", "")


# ------------------------------------------------------------------ 받은편지함 (Windows 받아쓰기 → SSH → 파일)
INBOX_DEFAULT = os.path.join(HERE, "runs", "voice_inbox.txt")


def inbox_path(s):
    return os.path.expanduser(s.get("inbox_path") or "") or INBOX_DEFAULT


def encode_line(text):
    """글 한 줄 → 파일에 붙일 한 줄 (base64, 따옴표·공백·줄바꿈 걱정 없이 ssh 로 보낼 수 있다)"""
    import base64
    return base64.b64encode(text.strip().encode("utf-8")).decode("ascii")


def decode_line(line):
    import base64
    line = line.strip()
    if not line:
        return ""
    try:
        return base64.b64decode(line.encode("ascii"), validate=True).decode("utf-8").strip()
    except Exception:
        return line                                     # 평문도 받는다


def send_to_inbox(text, path=None):
    path = path or INBOX_DEFAULT
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(path, "a", encoding="utf-8") as f:
        f.write(encode_line(text) + "\n")
    return path


class Inbox(object):
    """runs/voice_inbox.txt 의 새 줄을 읽는다. 만들 때의 파일 끝부터 읽으므로 이전에 쌓인 글은 무시한다.
    파일이 지워지거나 줄어들면(새 파일) 처음부터 읽는다. 한 줄이 글 하나이고 UTF-8 base64 또는 평문이다."""

    def __init__(self, s, log=None):
        self.s = s
        self.path = inbox_path(s)
        self.log = log or (lambda t: None)
        self.enabled = bool(s.get("inbox", True))
        self.pos = self._size()
        self.count = 0

    def _size(self):
        try:
            return os.path.getsize(self.path)
        except OSError:
            return 0

    def poll(self):
        if not self.enabled:
            return []
        size = self._size()
        if size < self.pos:
            self.pos = 0
        if size == self.pos:
            return []
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                raw = f.read(size - self.pos)
        except OSError:
            return []
        if not raw.endswith(b"\n"):                     # 아직 쓰는 중인 줄은 다음에
            raw = raw[:raw.rfind(b"\n") + 1] if b"\n" in raw else b""
        self.pos += len(raw)
        out = [t for t in (decode_line(l) for l in raw.decode("utf-8", "replace").split("\n")) if t]
        self.count += len(out)
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--list", action="store_true")
    p.add_argument("--record", type=float, default=None, help="초 단위로 녹음한 뒤 인식")
    p.add_argument("--send", default=None, help="받은편지함(runs/voice_inbox.txt)에 글 한 줄을 넣는다 (agent_ui 가 읽어 대화 칸에 넣음)")
    p.add_argument("--config", default=os.path.join(HERE, "agent_config.json"))
    a = p.parse_args()
    cfg = {}
    if os.path.exists(a.config):
        with open(a.config, encoding="utf-8") as f:
            cfg = json.load(f)
    if a.send is not None:
        print("넣음: %s -> %s" % (a.send, send_to_inbox(a.send, inbox_path(settings(cfg)))))
        return 0
    v = VoiceInput(settings(cfg))
    if a.list or a.record is None:
        for d in list_devices():
            print("%-14s %s" % (d["hw"], d["name"]))
        ok, why = v.available()
        print("녹음:", "가능" if ok else why, "| USB 마이크:", "있음" if has_usb_mic() else "없음", "| STT:", v.stt_ready())
        print("받은편지함:", inbox_path(v.s), "(켜짐)" if v.s.get("inbox", True) else "(꺼짐)")
        return 0
    v.s["max_s"] = a.record
    v.start()
    print("녹음 중 %.0f초…" % a.record)
    time.sleep(a.record + 0.3)
    wav = v.stop()
    try:
        print("인식:", v.transcribe(wav))
    except VoiceError as e:
        print("인식 못 함:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
