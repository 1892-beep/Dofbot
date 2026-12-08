#!/bin/bash
# DOFBOT VLA 에이전트 실행기 (바탕화면 바로가기용, 2026-12-07).
#   launch.sh            실제 팔(--execute). 사전 점검 → 예열 → agent_ui
#   launch.sh sim        가상 장면·가짜 팔
#   launch.sh check      사전 점검만 (화면 없이)
#   launch.sh install    바탕화면에 바로가기 두 개(실제 팔 / 시뮬레이션)를 만든다
# 사전 점검: 카메라, 검출 모델 엔진, 팔 점유(hardware.lock)·다른 구동 프로그램, LLM(Claude 키 / Ollama 터널), 클록, 마이크, 네트워크(DOFBOT 접속점·PC·인터넷).
# 예열: Ollama 가 닿으면 모델을 미리 올려 둔다(keep_alive 2h). YOLO 엔진·LLM 한 번 호출·기구학은 agent_ui 가 시작하면서 한다.
# 팔은 사람이 화면에서 '팔 연결'을 누르고 확인하기 전에는 통신하지 않는다 (src/CLAUDE.md 안전 규칙).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-execute}"
LOCK="$HOME/dofbot_coordination/hardware.lock"
AP_CON="DOFBOT-AP"; AP_IF="wlan0"; AP_ADDR="10.42.0.1"    # Jetson 자체 와이파이 접속점 (PC 는 여기 붙는다, 2026-12-08)
export DISPLAY="${DISPLAY:-:1}"
[ -z "${XAUTHORITY:-}" ] && [ -e "/run/user/$(id -u)/gdm/Xauthority" ] && export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
cd "$HERE" || exit 1

say() { printf '%s\n' "$*"; }
ok()  { printf '  [확인] %s\n' "$*"; }
warn(){ printf '  [주의] %s\n' "$*"; WARN=$((WARN+1)); }
fail(){ printf '  [문제] %s\n' "$*"; FAIL=$((FAIL+1)); }
WARN=0; FAIL=0

install_shortcuts() {
    local d="${XDG_DESKTOP_DIR:-$HOME/Desktop}"
    mkdir -p "$d"
    cat > "$d/dofbot-vla-agent.desktop" <<DESK
[Desktop Entry]
Version=1.0
Type=Application
Name=DOFBOT VLA 에이전트
Comment=대화형 명령으로 물체 분류 (실제 팔). 사전 점검·예열 뒤 agent_ui 실행
Exec=/bin/bash "$HERE/launch.sh" execute
Path=$HERE
Icon=camera-video
Terminal=true
StartupNotify=false
Categories=Education;
DESK
    cat > "$d/dofbot-vla-agent-sim.desktop" <<DESK
[Desktop Entry]
Version=1.0
Type=Application
Name=DOFBOT VLA 에이전트 (시뮬레이션)
Comment=가상 장면·가짜 팔로 대화 흐름 연습. 팔·카메라 없이 실행
Exec=/bin/bash "$HERE/launch.sh" sim
Path=$HERE
Icon=camera-video
Terminal=true
StartupNotify=false
Categories=Education;
DESK
    chmod +x "$d/dofbot-vla-agent.desktop" "$d/dofbot-vla-agent-sim.desktop"
    for f in "$d/dofbot-vla-agent.desktop" "$d/dofbot-vla-agent-sim.desktop"; do
        gio set "$f" metadata::trusted true 2>/dev/null || true      # GNOME: 더블클릭 때 '신뢰' 물음 생략
    done
    say "바탕화면에 바로가기를 만들었습니다: $d/dofbot-vla-agent.desktop, dofbot-vla-agent-sim.desktop"
}

preflight() {
    say "== DOFBOT VLA 에이전트 사전 점검 ($(date '+%H:%M:%S')) =="
    # 1) 카메라
    if [ "$MODE" = "sim" ]; then
        ok "시뮬레이션: 카메라·팔을 쓰지 않습니다"
    elif [ -e /dev/video0 ]; then
        ok "카메라 /dev/video0 ($(v4l2-ctl --list-devices 2>/dev/null | head -1 | sed 's/ *(.*//'))"
    else
        fail "카메라 /dev/video0 이 없습니다 (USB 카메라 연결 확인)"
    fi
    # 2) 검출 모델
    if [ "$MODE" != "sim" ]; then
        local m
        m=$(python3 -c "import sys; sys.path.insert(0, '../l2_sort_v2'); import sort_core as C; print(C.default_model())" 2>/dev/null)
        if [ -n "$m" ] && [ -f "$m" ]; then ok "검출 모델 $m"; else fail "검출 모델 엔진이 없습니다: ${m:-?}"; fi
    fi
    # 3) 팔 점유
    if [ "$MODE" != "sim" ]; then
        local others
        others=$(pgrep -af "servo_ui.py|sort_ui.py|agent_ui.py|pick_yolo.py|contest.py|capture_ui.py" | grep -v -E "pgrep|launch.sh" || true)
        if [ -n "$others" ]; then
            fail "팔을 쓰는 다른 프로그램이 켜져 있습니다. 먼저 닫으세요:"; printf '%s\n' "$others" | sed 's/^/        /'
        elif [ -e "$LOCK" ] && ! flock -n "$LOCK" true 2>/dev/null; then
            fail "hardware.lock 을 다른 프로세스가 잡고 있습니다 ($LOCK)"
        else
            ok "팔을 쓰는 다른 프로그램 없음 (hardware.lock 비어 있음)"
        fi
        if ls /dev/i2c-* >/dev/null 2>&1; then ok "I2C 버스 $(ls /dev/i2c-* | tr '\n' ' ')"; else warn "I2C 장치가 보이지 않습니다 (팔 연결이 실패할 수 있음)"; fi
    fi
    # 4) LLM: Claude 키 / Ollama 터널 (+ 모델 미리 올리기)
    python3 - <<'PY'
import json, os, sys, urllib.request
sys.path.insert(0, ".")
import llm_setup as LS
s = LS.load_settings()
key = os.getenv("ANTHROPIC_API_KEY") or s.get("anthropic_key")
print("  [확인] Claude 키 %s, 저장된 백엔드 선택: %s" % ("있음" if key else "없음", s.get("backend", "auto")))
up = []
for port in LS.OLLAMA_PORTS:
    base = "http://127.0.0.1:%d" % port
    models = LS.ollama_tags(base)
    if models is None:
        continue
    up.append((base, models))
    want = s.get("ollama_model") or os.getenv("DOFBOT_LLM_MODEL") or "qwen2.5:3b"
    m = want if want in models else (models[0] if models else None)
    if m:
        try:
            req = urllib.request.Request(base + "/api/generate", data=json.dumps({"model": m, "keep_alive": "2h"}).encode(), headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=120).read()
            print("  [확인] Ollama %s: %s 를 미리 올렸습니다 (2시간 유지)" % (base, m))
        except Exception as e:
            print("  [주의] Ollama %s: 모델 올리기 실패 (%s)" % (base, e))
if not up:
    print("  [주의] Ollama 가 닿지 않습니다 (11435 터널 / 11434 로컬). Claude 키도 없으면 규칙 파서만 씁니다." if not key else "  [확인] Ollama 없음 → Claude 를 씁니다")
PY
    # 5) 클록: jetson_clocks 가 적용됐나 (GPU 최대 921.6 MHz). 아니면 안내만 (sudo 가 필요해 여기서 켜지 않는다)
    local gmax gcur
    gmax=$(cat /sys/devices/gpu.0/devfreq/57000000.gpu/max_freq 2>/dev/null); gcur=$(cat /sys/devices/gpu.0/devfreq/57000000.gpu/cur_freq 2>/dev/null)
    if [ -n "$gmax" ] && [ "$gcur" = "$gmax" ]; then ok "클록 최대 (GPU $((gcur/1000000)) MHz)"; else warn "GPU 클록 $((${gcur:-0}/1000000)) MHz (최대 $((${gmax:-0}/1000000))). 'sudo jetson_clocks' 또는 jetson_clocks.service 등록"; fi
    # 6) 마이크 (음성 입력은 선택)
    local mic
    mic=$(arecord -l 2>/dev/null | grep "^card" | grep -v -i "tegra\|Camera\|HDMI" | head -1 | cut -c1-60)
    if [ -n "$mic" ]; then ok "USB 마이크: $mic"; else warn "USB 마이크 없음 (카메라 내장 마이크는 무음, 본체는 입력 없음 → 마이크 단추 못 씀. USB 마이크를 꽂으면 자동 선택)"; fi
    # 7) 네트워크 (2026-12-08): Jetson 이 wlan0 에 DOFBOT 접속점(10.42.0.1)을 띄우고 PC 가 거기 붙는다. 인터넷(Claude)은 wlan1 이 휴대폰 핫스팟·집 공유기로 받는다.
    if nmcli -t -f NAME,DEVICE,STATE con show --active 2>/dev/null | grep -q "^$AP_CON:$AP_IF:activated"; then
        ok "접속점 $AP_CON 켜짐 (wlan0 $AP_ADDR)"
        local peers
        peers=$(ip -4 neigh show dev "$AP_IF" 2>/dev/null | awk '$NF=="REACHABLE"||$NF=="STALE"||$NF=="DELAY"||$NF=="PROBE"{print $1}' | tr '\n' ' ')
        if [ -n "$peers" ]; then ok "접속점에 붙은 PC: $peers"; else warn "접속점에 붙은 PC 가 없습니다 (PC 와이파이를 $AP_CON 에 연결: ssh jetson / X: 는 $AP_ADDR)"; fi
    else
        fail "접속점 $AP_CON 이 꺼져 있습니다 (sudo nmcli con up $AP_CON). PC 와 연결하려면 필요합니다"
    fi
    local up_if
    up_if=$(nmcli -t -f NAME,DEVICE,STATE con show --active 2>/dev/null | grep ":activated$" | grep -v "^$AP_CON:" | grep -E ":(wlan1|eth0):" | cut -d: -f1,2 | head -1)
    if [ -n "$up_if" ]; then ok "외부 연결 ${up_if/:/ (}) "; else warn "외부 연결(wlan1 핫스팟/공유기, eth0)이 없습니다. 휴대폰 핫스팟을 켜고 wlan1 이 붙는지 확인"; fi
    if python3 -c "import socket; socket.create_connection(('api.anthropic.com', 443), timeout=6).close()" 2>/dev/null; then ok "인터넷: api.anthropic.com 닿음"; else warn "인터넷이 안 됩니다 (Claude 못 씀 → 규칙 파서만). 핫스팟·wlan1 확인"; fi
    say "== 점검 끝: 문제 $FAIL, 주의 $WARN =="
}

case "$MODE" in
    install) install_shortcuts; exit 0 ;;
    check)   preflight; exit $FAIL ;;
    sim|execute) ;;
    *) say "사용법: launch.sh [execute|sim|check|install]"; exit 2 ;;
esac

preflight
if [ "$FAIL" -gt 0 ]; then
    say ""
    read -r -p "문제가 있습니다. 그래도 agent_ui 를 열까요? [y/N] " ans
    [ "${ans,,}" = "y" ] || exit 1
fi
say ""
if [ "$MODE" = "sim" ]; then
    say "agent_ui --sim 시작 (가짜 팔)"
    python3 agent_ui.py --sim --speed "${DOFBOT_SPEED:-45}"
else
    say "agent_ui --execute 시작 (속도 ${DOFBOT_SPEED:-45} deg/s). 모델·LLM 예열이 끝나면 '팔 연결'을 눌러 주세요. 팔 아래를 비우고 떨어져 있으세요."
    python3 agent_ui.py --execute --speed "${DOFBOT_SPEED:-45}"      # 관절 속도: sort_config motion.max_speed(45)까지. 환경 변수 DOFBOT_SPEED 로 바꿈
fi
rc=$?
if [ $rc -ne 0 ]; then
    say ""
    read -r -p "agent_ui 가 오류로 끝났습니다 (코드 $rc). 위 내용을 확인한 뒤 Enter 를 누르면 창을 닫습니다. " _
fi
exit $rc
