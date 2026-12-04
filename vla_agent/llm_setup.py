# -*- coding: utf-8 -*-
"""agent_ui 의 LLM 자동 연결과 화면 설정. Python 3.6.

시작할 때 쓸 수 있는 LLM 을 찾아 고른다(auto): Claude API 키가 있으면 Claude, 아니면 Ollama(11435 터널 → 11434 로컬)가 응답하면 Ollama,
둘 다 없으면 규칙 파서. 사용자가 화면에서 바꾼 설정은 저장소 밖 `~/.config/dofbot/llm.json`(0600) 에 둔다.
키는 환경 변수(ANTHROPIC_API_KEY)가 있으면 그것을, 없으면 설정 파일의 값을 쓴다. 키를 저장소에 넣지 않는다.

    s = load_settings()                      # dict
    found = probe(s, log)                    # {"anthropic": {...} | None, "ollama": [{"url","models"}...]}
    choice = choose(s, found)                # "anthropic" / "ollama" / "rules"
    apply(cfg, s, choice, found)             # cfg["llm"] 과 os.environ 에 반영 → planner.backend() 가 읽는다
"""
from __future__ import print_function
import json
import os
import re
import stat
import urllib.request as _urlreq

import planner as PL

SETTINGS_PATH = os.path.expanduser("~/.config/dofbot/llm.json")
OLLAMA_PORTS = (11435, 11434)      # 팀 규약 터널(Windows Ollama → SSH -R 11435) 먼저, 그다음 Jetson 로컬
DEFAULTS = {"backend": "auto", "anthropic_key": "", "anthropic_model": "", "ollama_url": "", "ollama_model": ""}
KIND_KO = {"anthropic": "Claude", "ollama": "Ollama", "rules": "규칙 파서"}


def load_settings():
    s = dict(DEFAULTS)
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            d = json.load(f)
        s.update((k, d[k]) for k in DEFAULTS if k in d)
    except (IOError, OSError, ValueError):
        pass
    return s


def save_settings(s):
    d = os.path.dirname(SETTINGS_PATH)
    if not os.path.isdir(d):
        os.makedirs(d)
    tmp = SETTINGS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict((k, s.get(k, "")) for k in DEFAULTS), f, ensure_ascii=False, indent=1)
    os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    os.rename(tmp, SETTINGS_PATH)


def _base(url):
    """chat/completions 주소 → Ollama 바탕 주소(스킴://호스트:포트)"""
    m = re.match(r"^(https?://[^/]+)", url or "")
    return m.group(1) if m else ""


def ollama_tags(base, timeout=1.5):
    """Ollama /api/tags 의 모델 이름 목록. 응답 없으면 None."""
    try:
        with _urlreq.urlopen(base + "/api/tags", timeout=timeout) as r:
            body = json.loads(r.read(1048576).decode("utf-8"))
        return [m.get("name", "") for m in body.get("models", []) if m.get("name")]
    except Exception:
        return None


def probe(s, log=None):
    """쓸 수 있는 후보를 찾는다. 네트워크를 건드리므로 작업 스레드에서 부른다."""
    found = {"anthropic": None, "ollama": []}
    key = os.getenv("ANTHROPIC_API_KEY") or s.get("anthropic_key") or ""
    if key:
        found["anthropic"] = {"model": s.get("anthropic_model") or os.getenv("DOFBOT_LLM_MODEL") or PL.ANTHROPIC_MODEL,
                              "source": "환경 변수" if os.getenv("ANTHROPIC_API_KEY") else "설정 파일"}
    bases = []
    for u in (s.get("ollama_url"), os.getenv("DOFBOT_LLM_URL")) + tuple("http://127.0.0.1:%d" % p for p in OLLAMA_PORTS):
        b = _base(u)
        if b and b not in bases:
            bases.append(b)
    for b in bases:
        models = ollama_tags(b)
        if models is not None:
            found["ollama"].append({"url": b + "/v1/chat/completions", "base": b, "models": models})
    if log:
        log("LLM 탐색: Claude 키 %s, Ollama %s" % ("있음(%s)" % found["anthropic"]["source"] if found["anthropic"] else "없음",
                                                   ", ".join("%s(%s)" % (o["base"], ", ".join(o["models"][:4]) or "모델 없음") for o in found["ollama"]) or "없음"))
    return found


def choose(s, found):
    want = s.get("backend") or "auto"
    if want == "rules":
        return "rules"
    if want == "anthropic":
        return "anthropic" if found["anthropic"] else "rules"
    if want == "ollama":
        return "ollama" if found["ollama"] else "rules"
    if found["anthropic"]:
        return "anthropic"
    if found["ollama"]:
        return "ollama"
    return "rules"


def ollama_pick(s, found):
    """Ollama 후보 중 쓸 (url, model). 설정한 모델이 있으면 그것, 없으면 그 서버의 첫 모델."""
    want = s.get("ollama_model") or os.getenv("DOFBOT_LLM_MODEL") or PL.OLLAMA_MODEL
    for o in found["ollama"]:
        if want in o["models"]:
            return o["url"], want
    for o in found["ollama"]:
        if o["models"]:
            return o["url"], o["models"][0]
    o = found["ollama"][0]
    return o["url"], want


def apply(cfg, s, choice, found):
    """cfg["llm"] 과 환경 변수에 반영한다. 반환: 화면 표시용 설명."""
    l = cfg.setdefault("llm", {})
    for k in ("url", "model", "key_env"):
        l.pop(k, None)
    if choice == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY") and s.get("anthropic_key"):
            os.environ["ANTHROPIC_API_KEY"] = s["anthropic_key"]
        l["backend"] = "anthropic"
        l["model"] = found["anthropic"]["model"]
        return "Claude %s" % l["model"]
    if choice == "ollama":
        url, model = ollama_pick(s, found)
        l["backend"], l["url"], l["model"] = "ollama", url, model
        return "Ollama %s (%s)" % (model, _base(url).replace("http://", ""))
    l["backend"] = "rules"
    return "규칙 파서"


def options(found):
    """화면 목록: [(choice, 표시 글)]"""
    out = [("rules", "규칙 파서 (LLM 없음)")]
    if found["anthropic"]:
        out.append(("anthropic", "Claude %s" % found["anthropic"]["model"]))
    for o in found["ollama"]:
        out.append(("ollama", "Ollama %s (%s)" % (", ".join(o["models"][:3]) or "모델 없음", o["base"].replace("http://", ""))))
        break
    return out
