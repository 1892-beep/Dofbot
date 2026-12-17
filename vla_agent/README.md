# vla_agent — DOFBOT VLA 대회 실행기 (2026-12-04)

`VLA_pipeline_v2.md` 의 6단계(OBSERVE → PLAN → VALIDATE → EXECUTE → CHECK → REPORT)를 돌리는 실행기.
LLM 은 "무엇을 어디로 어떤 순서로" 만 정하고(물체 id + left/right), 기하 계산과 구동은 기존 코드가 맡는다.

## 구동 라이브러리 (결정 2026-12-04)

- **`~/src/l2_sort_v2/sort_core.py` 를 수정 없이 import 한다.** 워크스페이스 `DOFBOT_YU_VLA_v02/l2_sort_v2/sort_core.py` 는 참고만 하고 import·복사하지 않는다.
  두 파일의 구동부(TrajRunner, FlowRunner, write6_fine, close_until_blocked, _dropped, blend_path, profile, MOTION, GRIP_FEEL)는 같다(11-28 커밋 기준 diff).
  v02 에만 있는 것은 `load_pick` 의 DRY-RUN Arm_Lib 가림 제거와 `look_plan` 을 `path_to_look`/`photo_pose` 로 나눈 것뿐이다.
- `SortWorker.do_sort` 의 루프(규칙 글 → 비용순 자동 선택, `plan_next`)는 쓰지 않는다. 같은 함수들을 LLM 계획의 step 순서대로 부른다:
  `VisionThread.snapshot` → `analyse` → (`clearance` → `grasp_point` → `plan_path` → `with_orders` → `check_traj`) → `run_plan(TrajRunner, feel_for)` → `same_object` 로 자리 확인.
  `look_plan`·`at_look`·`fake_arm_factory`·`Rules`·`load_config`·`apply_config` 도 그대로 쓴다.
- sort_core 에 없는 것(높이 덮어쓰기, 자리 비었나, 상자 벽, 상자 자리 여유, LLM, 규칙 파서, 검증)은 이 폴더에 있다.

## 파일

| 파일 | 내용 |
|---|---|
| `agent.py` | `Agent` (6단계, 타이머 3분, 재시도, JSONL 기록, 보고 문장) + CLI |
| `llm_setup.py` | agent_ui 의 LLM 자동 연결·설정 저장(`probe`/`choose`/`apply`, `~/.config/dofbot/llm.json`) |
| `hangul_ime.py` | tkinter Entry 용 두벌식 한글 조합기(`Composer`, `HangulEntry`). `python3 hangul_ime.py` 로 자체 시험 |
| `agent_ui.py` | tkinter 화면: 카메라 미리보기(구역 P1~P6, 계획한 상자 색·id·칸), **대화 칸**(나/로봇 말풍선, 큰 글씨, 내장 한글 조합기)·보내기·마이크·예시, 스테레오/계획 확인/구역 표시 체크, LLM 목록, 팔 연결·관측 자세로·관측만·시작·정지, 남은 시간, 계획·결과 표, 결과 문장(큰 글씨). `sort_ui.py` 와 같은 구성 |
| `launch.sh` | 바탕화면 바로가기용 실행기: 사전 점검·Ollama 모델 미리 올리기 → `agent_ui`. `install` 로 바로가기 생성 |
| `center_check.py` | 검출 중심 좌표 점검(카메라만): 물체를 마커 중심(`--markers`)이나 칸 가운데에 두고 검출 매트 좌표와의 오차를 품목별로 표로 냄 |
| `grip_plan.py` | 집게 열림·놓기 높이 계획(2026-12-07): 옆 물체로 미루지 않는 `clearance`, 좌우 이웃을 피하는 열림 폭·손목(`choose_open`), 집은 높이만큼 내려 놓는 `place_height` |
| `chat.py` | 대화 세션(`ChatSession`): 글 하나마다 `Agent.prepare`(관측·계획·검증) → 이해한 내용·계획을 말하고 구동(`Agent.finish`), 되묻기면 다음 글을 답으로 이어 계획, 확인 모드면 '네' 를 기다림. 화면·CLI 공용 |
| `voice_input.py` | 음성 입력 준비: `arecord` 녹음 + STT 백엔드 자리(http: OpenAI 호환 `/v1/audio/transcriptions`, cmd: 외부 명령, vosk). `python3 voice_input.py --list` 로 장치·STT 상태 |
| `voice_send.ps1`, `Start_VoiceSend.cmd` | Windows: 받아쓰기(Win + H)한 글을 SSH 로 Jetson 받은편지함 `runs/voice_inbox.txt` 에 보내는 작은 창 |
| `planner.py` | 장면 JSON(`scene_from_items`, 칸 이름 `cell`), 시스템 프롬프트·few-shot(대화·칸 예 포함), OpenAI 호환/Claude LLM 호출(앞 turn `history`), 규칙 파서(`RulePlanner`, P1~P6 칸 지목), 명령 지목 집합(`mentioned_ids`). 출력에 `understanding`(이해한 내용) |
| `validator.py` | 형식·의미 검사 (enum, pick→place 짝, 중복, 12단계 상한, 명령 지목 집합 ⊆, 칸 목적지의 점유·이미 그 칸). `understanding` 은 그대로 넘김 |
| `stereo_bridge.py` | 스테레오 스캔(`scan`: 1번 회전 세 쌍 → `stereo_capture.merge_scan`), `apply_heights`, `cell_empty`, 상자 벽 `wall_items`, 자리 여유 `slot_clearance`, `drop_check` |
| `agent_config.json` | `stereo`, `box_geom`, `llm`, `cells`(P1~P6 칸, 매트 mm), `chat`(confirm, show_cells), `voice`(녹음·STT) (sort_config.json 위에 덮어씀) |
| `cell_test.py` | 칸 P1~P6 집기 정확도 시험: 칸마다 "Pn 물체를 왼쪽/오른쪽에" 를 차례로 실행해 검출 좌표·칸 중심 오차·집기 결과를 표·CSV(`runs/cell_test_*.csv`)로 남긴다. `--execute` 로 실물, `--sim --scene` 으로 가상 |
| `selftest_agent.py` | 팔·카메라 없이 가짜 팔·가상 장면·가짜 LLM 서버로 전체 흐름 시험 |
| `runs/` | 기록(JSONL, 스테레오 결과). git 에 올라가지 않음 |

## 실행

```bash
cd ~/src/vla_agent
python3 selftest_agent.py                      # 자체 시험
python3 agent.py --sim --no-llm --command "건전지 2개를 왼쪽에 넣어"   # 가상 장면 + 가짜 팔
python3 agent.py                               # 실제 카메라 + 가짜 팔 (dry): 계획까지만 실제, 구동은 가짜
python3 agent.py --execute                     # 실제 팔. 명령을 입력하면 한 번에 한 명령 (빈 줄이면 종료)
python3 agent.py --execute --stereo            # 명령 앞에 스테레오 스캔(약 25초 + 계산)도 한다
python3 agent_ui.py --sim                      # 화면. --execute / 옵션은 agent.py 와 같다. Esc 정지, Ctrl+Q 종료
# 명령 칸은 내장 두벌식 한글 조합기(hangul_ime.py)로 한글을 친다. Jetson 에 ibus-hangul 이 없어 시스템 입력기로는 한글이 안 들어가기 때문.
# 한/영 전환: 한/영 키 · 오른쪽 Alt · Shift+Space (칸 오른쪽 위에 한/A 표시). 화면의 '입력기' 목록에서 시스템(ibus-hangul)으로 바꿀 수 있다(--no-ime 는 시작값).
#   시스템 입력기는 Tk 가 XIM 으로 붙어 조합 중 글자가 확정될 때만 칸에 나타난다(한 글자 늦게 보임). 시연은 내장 조합기 권장.
# LLM 은 시작할 때 자동으로 찾는다: Claude 키(환경 변수 ANTHROPIC_API_KEY 또는 설정 파일) → Ollama(127.0.0.1:11435 터널, 11434 로컬) → 규칙 파서.
#   화면의 'LLM' 목록에서 고르고 '설정…' 에서 Claude 키·모델, Ollama 주소·모델을 적는다. ~/.config/dofbot/llm.json(0600, 저장소 밖)에 저장되고 다음 실행에도 적용된다.
#   --no-llm 이면 규칙 파서로 못 박는다. 선택한 LLM 이 예열에 실패하면 규칙 파서로 두고 기록에 알린다.
```
- 화면의 '예시' 목록(`agent_ui.EXAMPLES`, 11문장)은 대회 준비 중 시험용이다(2026-12-17). 고르면 입력 칸에 글만 들어가고 문장별로 정해 둔 동작은 없다. 시연에서는 공개된 명령을 그대로 입력하고 이 목록을 쓰지 않는다(금지: 명령을 다른 말로 바꿔 입력).
- 실제 팔은 `--execute` 가 있어야 움직이고, 처음에 확인을 받는다. 관측 자세가 아니면 첫 명령 때 관측 자세로 먼저 간다(팔 주변을 비운다).

### 비타500 집기: 집은 폭 자기 검사·놓침 판정 하한 (2026-12-07)

실물에서 병목 아래(어깨)를 잡고 들면 병이 미끄러져 내려가 집게가 얇은 목으로 올라가며 더 닫히고, 이것이 놓침으로 오판됐다(실제로는 뚜껑 턱에 걸려 안 떨어진다).
- **집은 폭 자기 검사** (`grip_plan.width_check`, 설정 `grip.width_check`): 집은 직후 서보6 각도를 쥐는 높이의 폭에서 기대되는 각도(비타500 목 25.5 mm → 약 148°)와 비교해
  `tol_deg`(10) 넘게 작으면(더 두꺼운 곳을 잡음) `Regrasp` 로 그 자리에서 열고 `up_mm`(12) 올려 다시 잡는다(최대 `max` 2회). 남은 단계(들어올리기 → 상자)는 새 높이로 다시 계획한다.
- **놓침 판정 하한** (`agent.SafeTrajRunner.drop_min`, 설정 `grip.drop_min_deg`): 비타500 은 읽은 각도가 152°(목보다 얇은 폭)에 이르기 전에는 더 닫혀도 놓침으로 보지 않는다.
  `sort_core.TrajRunner` 는 바꾸지 않고 vla_agent 가 상속으로 덮는다.
- 실물 미시험. 가상 장면은 허용을 음수로 두어 다시 잡는 경로만 확인했다.

### 바탕화면 바로가기와 사전 점검 (2026-12-07)

`launch.sh install` 이 바탕화면에 두 개를 만든다: **DOFBOT VLA 에이전트**(실제 팔, `launch.sh execute`)와 **(시뮬레이션)**(`launch.sh sim`). 둘 다 터미널 창에서 열리고
사전 점검 → 예열 → `agent_ui` 순서다. 바로가기 파일은 `~/Desktop/dofbot-vla-agent*.desktop`(저장소 밖)이고 `launch.sh` 가 다시 만들 수 있다.

- 사전 점검(`launch.sh check` 로 화면 없이도): 카메라 `/dev/video0`, 검출 모델 엔진, 팔을 쓰는 다른 프로그램(servo_ui·sort_ui·pick_yolo 등)과 `hardware.lock`, I2C, Claude 키·Ollama 터널, 녹음 장치.
  문제가 있으면 열지 말지 묻는다.
- 네트워크 점검(2026-12-08): 접속점 `DOFBOT-AP` 가 wlan0 에 켜져 있는지(없으면 [문제]), 거기 붙은 PC 가 있는지, wlan1·eth0 외부 연결, `api.anthropic.com` 443 접속. 아래 '데모 네트워크' 참고.

### 데모 네트워크: Jetson 접속점 (2026-12-08)

휴대폰 핫스팟은 켤 때마다 대역(10.173.x, 10.191.x …)이 바뀌어 Jetson IP 를 매번 찾아야 했고, mDNS 이름(`ubuntu-desktop.local`)은 통신사 DNS 가 가로채 PC 에서 풀리지 않았다.
그래서 **Jetson 이 직접 와이파이 접속점을 띄우고 PC 가 거기 붙는다.** Jetson 주소는 항상 `10.42.0.1` 이라 어느 장소든 `ssh jetson` 과 X: 드라이브가 그대로 열린다.

- wlan0(내장): NetworkManager 프로필 `DOFBOT-AP`(SSID `DOFBOT`, 2.4 GHz, `ipv4.method shared`, `10.42.0.1/24`, 자동 연결). PC 인터넷은 Jetson 을 거쳐 wlan1 로 나간다.
- wlan1(USB 동글): 휴대폰 핫스팟·집 공유기에 자동 연결. Claude API 가 이쪽으로 나간다. 핫스팟은 5 GHz 로 두면 wlan0 과 간섭이 적다.
- PC: 와이파이 `DOFBOT` 에 연결. `~/.ssh/config` 의 `jetson` 은 `HostName 10.42.0.1`, X: 는 `net use X: \\sshfs\ubuntu@10.42.0.1 /persistent:yes`.
- 한 번 설정(sudo): `sudo nmcli con add type wifi ifname wlan0 con-name DOFBOT-AP autoconnect yes ssid DOFBOT` → `sudo nmcli con modify DOFBOT-AP 802-11-wireless.mode ap 802-11-wireless.band bg ipv4.method shared ipv4.addresses 10.42.0.1/24 wifi-sec.key-mgmt wpa-psk wifi-sec.psk "<암호>" connection.autoconnect-priority 20` → `sudo nmcli con up DOFBOT-AP`.
- 접속점이 꺼졌으면 `sudo nmcli con up DOFBOT-AP`. Jetson 전원이 꺼지면 PC 인터넷도 끊긴다(데모 중에는 문제없음).
- 대안: USB 케이블(Jetson `192.168.55.1`, PC `192.168.55.100`)도 고정 주소라 같은 식으로 쓸 수 있다.
- 예열: Ollama 가 닿으면 모델을 `keep_alive` 2시간으로 미리 올린다. `agent_ui` 는 시작하면서 YOLO 엔진을 열고 LLM 을 한 번 부르고 기구학 계획을 한 번 돌린다(`Agent.warmup(llm=False)`, 팔 통신 없음).
- 팔은 사람이 '팔 연결'을 누르고 확인하기 전에는 통신하지 않는다. 바로가기로 켰다고 움직이지 않는다.
- `agent_ui` 가 오류로 끝나면 터미널을 닫지 않고 Enter 를 기다린다.
- 클록: 점검에서 GPU 클록이 최대(921.6 MHz)가 아니면 알린다. 부팅 때 자동으로 켜려면 `jetson_clocks.service` 를 등록한다(sudo 필요):
  `sudo cp ~/src/vla_agent/jetson_clocks.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now jetson_clocks.service`
- 끊김 진단: 화면 갱신이 예약보다 150 ms 넘게 늦으면 기록 칸에 `[진단] 화면 갱신이 최대 N ms 늦음` 이 10초 단위로 남는다(2026-12-07).
  2026-12-07 측정: 앱이 뜬 뒤 남은 메모리 약 100 MB·zram 스왑 사용, 앱 CPU 100~120 %(카메라 MJPEG 디코딩·미리보기 추론 4 Hz·마커 자세 갱신 1 Hz), VS Code 원격 서버+Claude 가 약 740 MB. 시연 때는 원격 세션을 끊고 `jetson_clocks` 를 켠다.

### 놓침 판정 뒤 재시도 (2026-12-07)

집게가 쥔 직후 더 닫히면(`TrajRunner` 의 "떨어뜨림 의심" `Stopped`) 전에는 명령 전체가 멈췄다. 이제 `execute` 가 이것을 재시도 사유로 본다:
`recover_after_drop` 이 오판일 수 있으므로 공중에서 열지 않고, 지금 자리에서 물체 바닥이 바닥(상자 위면 놓기 높이)에 닿는 높이까지 똑바로 내린 뒤 집게를
열고(`grip_ref` 해제) 이동 높이로 올라가 `go_look` 으로 관측 자세에 돌아간 뒤 재관측하고, 같은 물체(같은 자리 30 mm, 없으면 같은 품목 중 가장 가까운 것)를
다시 집는다. 내릴 수 없으면(IK·경로 검사) 집게를 닫은 채 멈춘다. 횟수는 기존 재시도 한도(`MAX_RETRIES` 2, 설정 `retries`)를 따르고, 복귀에 실패하거나 정지 요청이면 전처럼 멈춘다.
결과 기록에 `dropped`(놓침 횟수)가 남는다. 관측 자세로 가는 길은 `look_plan` 의 관절 보간이라 바닥 가까이에서 놓쳤으면 경로 검사에 걸려 복귀하지 못할 수 있다(그때는 정지).

### 앞줄의 키 큰 물체 잠시 치우기 · 들고 가는 길 우회 (2026-12-07)

- **잠시 치우기** (`Agent.add_relocations`, 설정 `relocate`): 대상보다 로봇에 가까운 쪽(`row_gap_mm` 120 안)에 높이 `min_h_mm`(60) 이상인 물체(비타500·종이컵)가
  통로 폭(`corridor_mm` 75 + 반지름) 안에 있으면, 그 물체를 빈 칸(비어 있고, 팔이 닿고, 남은 대상의 통로를 막지 않는 가장 가까운 칸)으로 옮기는 단계를 앞에
  넣고(`temp`), 대상을 처리한 뒤 끝에 원래 자리(`{"skill":"place","at":[X,Y]}`)로 되돌린다. 치울 물체가 계획의 뒷 대상이면 순서를 바꿔 그것부터 옮긴다.
  빈 칸이 없거나 치우는 계획이 안 되면 로그에 남기고 그대로 진행한다. 되돌리는 집기 계획은 실행 직전에 세운다(`phys` 의 `lazy`, `_item` 이 치운 자리에서 찾음).
  검증기는 `temp` 단계를 상한·중복·지목 검사에서 뺀다. 대화·표에는 "(잠시 치움)"·"(되돌림)" 으로, 보고 문장에는 "(비타500 잠시 치웠다가 원래 자리로 되돌림)" 으로 나온다.
- **들고 가는 길** (`grip_plan.plan_carry`, 설정 `carry`): 곧장 가는 길(반지름·방향각 보간)의 장애물을 들고 가는 물체 반지름 + 장애물 반지름 + 여유로 부풀려 보고,
  필요한 이동 높이(z + 장애물 높이 + 15)가 `max_safe_mm`(240)를 넘거나 닿지 않으면 반지름 `radii_mm` 중 하나로 먼저 옮겨 그 반지름에서 돈 뒤 목적지로 가는
  우회로(경유점 2개, `spec["via"]`, `plan_path` 의 "상자 위로 (우회 n)")를 고른다. 우회로도 없으면 곧장 가는 길과 높이를 쓰고 닿지 않으면 그 물체를 건너뛴다.
- 실물 미시험. 2026-12-07 실물에서 비타500 을 들고 갈 때 옆 물체를 친 것과, 뒷줄 큐브를 손목 90° 로 집다가 놓친 것이 계기.

### 칸으로 옮기기 (2026-12-07, 1단계)

목적지가 상자가 아니라 매트 칸(P1~P6)일 수 있다. "P1 건전지를 P4 로 옮겨", "건전지 하나를 3번 칸에 놓아", "P2 에 있는 거 P6 에 넣어".
- 계획: `{"skill":"place","cell":"P4"}` (상자는 전처럼 `box`). 검증기는 칸 이름(P1~P6), 이미 그 칸에 있는 물체, 다른 물체가 있는 칸을 거부하며
  앞 단계에서 비워진 칸은 쓸 수 있다. 규칙 파서는 `DEST_CELL_RE`(칸 + 으로/로/에다/에, 단 "에 있는"·"에서" 는 제외)로 목적지 칸을 읽고
  대상에서 뺀다. 칸 하나에는 물체 하나만: 후보가 여럿이면 "어느 칸의 것을 … (칸으로 답해 주세요: P1, P2)" 로 되묻는다.
- 실행: `Agent.plan_place_cell` 이 칸 가운데(매트 → 로봇 좌표)를 `spec["target_xy"]` 로 주고 `plan_path` 가 상자 대신 그 점으로 간다.
  놓기 높이는 바닥 + `floor_clear` + z(집은 높이), 놓을 때 열림은 물체 폭 + 여유. 칸이 비었는지는 검출 결과(`cell_of`)로 보고, 닿는지는 `reachable` 로 본다.
  확인은 원래 자리가 비었는지(상자와 같음)이고, 가상 장면은 `sim_world.release(mat=…)` 로 그 자리에 다시 놓아 `placed_at` 으로 확인한다.
- 아직 못 하는 것: 물체 위에 쌓기(2단계), 칸 안의 정확한 위치 지정, 칸 밖 임의 좌표. 실물 미시험(가상 장면·자체 시험만).

### 집기 순서·집게 열림·놓기 높이 (2026-12-07)

- **옆에 키 큰 물체가 있어도 미루지 않는다.** 전에는 `sort_core.clearance` 가 집는 점 55 mm 안에 더 높은 물체가 있으면 "그것부터" 로 거부했다.
  vla_agent 는 `grip_plan.clearance` 를 써서 그 규칙 없이 들고 가는 길 위의 물체·벽만 이동 높이에 반영한다(`sort_core` 는 바꾸지 않음).
- **가까운 줄부터.** 같은 말에 든 여러 물체는 규칙 파서가 매트 Y 가 작은 것(P1~P3)부터 steps 에 넣는다. LLM 프롬프트에도 같은 규칙을 적었다. "먼저·그다음" 은 그대로 우선.
- **집게 열림(`choose_open`).** 기본은 끝까지 열기(서보6 4°). 집게가 열리는 축(roll 0 = 1번 축 기준 좌우, roll 90 = 팔 방향) 위에서 손가락이 쓸고 가는 띠(`grip.finger_w_mm`)에
  윗면이 손가락 끝보다 높은 이웃이 있으면 그 앞에서 멈추는 폭으로 줄인다(폭↔각도: `pick_yolo.DEG_PER_MM`, 40 mm 122°). 물체 폭 + `min_margin_mm` 가 안 나오면
  회전 대칭인 물체(원기둥·공·정육면체)는 손목을 90° 돌려 다시 보고, 그래도 안 되면 "집게를 열 공간이 없음" 으로 건너뛴다(그 이웃을 먼저 옮기면 된다).
  `plan_path` 는 `spec["open"]` 으로 집을 때 열림을, `spec["release"]` 로 놓을 때 열림을 받는다.
- **놓기 높이(`place_height`).** 물체 바닥이 상자 바닥(`place.floor_z`) + 그 자리에 쌓인 높이 + `box_geom.floor_clear` 에 오도록 내려 놓는다
  (drop = 쌓인 높이 + 5 + 집을 때의 z). 놓을 때는 물체 폭 + `grip.release_margin_mm` 만 열고, 벽 위로 올라온 뒤 끝까지 연다.
  손가락이 벽 안에서 안쪽 벽에 닿는 자리(BOX_SLOTS 의 y ±25 자리)는 벽 위(wall_h + 15)에서 놓는다. 앞 물체가 같은 상자에 들어간 뒤에는 집기 직전에
  자리·높이를 다시 정한다(`execute` 의 "상자 자리 다시 정함"). `place.low=false` 면 물체 값 `drop` 그대로.
- 폭↔각도 관계는 contract 의 두 점(30·40 mm)을 선형 외삽한 것이고 `grip.open_max_mm`(70)로 막아 두었다. **실물에서 열림 폭을 재서 고쳐야 한다.** 실물 미시험.

### 대화형 명령 (2026-12-06)

화면의 '대화' 칸과 CLI 의 메시지 입력은 모두 `chat.ChatSession` 을 거친다. 글 하나마다 관측 → 계획 → 검증을 하고 로봇이 답한다.
화면의 대화 칸은 말풍선(`agent_ui.ChatView`, 2026-12-07)이다: 사용자는 오른쪽(호박색), Jetson 은 왼쪽(패널색), 알림은 가운데 작은 글. 폭에 맞춰 다시 그리고 새 글로 스크롤한다.

| 계획 상태 | 로봇의 말 | 그다음 |
|---|---|---|
| ok | `이해한 내용: …` + `계획: 1. 건전지 [battery_1 · P2] → 왼쪽 상자 …` (+ 건너뛰는 단계와 이유) | 바로 구동. '계획 확인 후 실행'(`--confirm`, `chat.confirm`)이 켜져 있으면 `실행할까요? (네 / 아니오)` 뒤에 '네/응/실행'이면 구동, '아니/취소'면 취소 |
| clarify | `이해한 내용: …` + `질문: …` + 답 후보 단추(화면) / `답 후보: …`(콘솔) | 다음 글을 그 질문의 답으로 본다. LLM 에는 앞 turn 이 `history` 로, 규칙 파서에는 `planner.combine_answer` 로 합친 글(상자만 답하면 앞 명령 뒤에 잇고, "전부"·"두 개"·"정상 병" 처럼 대상만 답하면 앞 명령의 칸·상자를 물려받음)로 간다. 4번 이어도 계획이 안 나오면 닫는다. '아니'면 취소. 답 후보는 `planner.clarify_options` 가 질문 종류로 만든다(상자 질문 → 왼쪽/오른쪽 상자·빈 칸, 물체 질문 → 장면의 물체 이름(같은 종류는 "P1 칸의 건전지")·전부, 여럿 중 하나 → "P1 거"). LLM 이 `options` 를 주면 그것을 쓴다. 단추를 누르면 그 글이 그대로 보내진다(안내문: 되묻기에 화면에 준비된 답 문장을 입력하는 것은 허용) |
| refuse | `할 수 없습니다: …` | 대화를 닫는다 |
| info | `작업대: 건전지 2개(P1, P2), …` | "뭐가 있어?"·"몇 개 있어" 같은 장면 질문의 답(규칙 파서). 팔은 움직이지 않고 열린 대화는 그대로 둔다 |

**규칙 우선 (2026-12-07).** 시연 영역이 닫혀 있어(품목 6종, 칸 P1~P6, 상자 둘) 규칙 파서가 명령의 낱말을 다 알면(`planner.sure`) 그 결과를 쓰고 LLM 은 부르지 않는다.
품목·상태·불량·상자·개수·순서·칸·동작 낱말과 조사·채움말("좀", "빨리", "해 줘")을 지우고 남는 글이 있을 때, 또는 위치·비교 표현("뒤에", "가장 큰")이 보일 때만 LLM 에 묻는다.
검증에 걸려 재계획할 때도 LLM 에 묻는다. `llm.order`(`rules_first` 기본 / `llm_first` 이전 방식) 또는 `DOFBOT_LLM_ORDER` 로 바꾼다.
Ollama qwen2.5:3b 는 호출당 7~55초가 걸리고 칸·history 를 잘 못 따라가서(2026-12-07 시험) 이 순서로 바꿨다.

규칙 파서가 읽는 문형(2026-12-07 보강): 상자가 먼저 오는 어순("왼쪽에 건전지 넣어"), 품목별 개수("건전지 하나랑 큐브 두 개"), 상자 부정("오른쪽 말고 왼쪽에"),
개수만 있는 절의 대상 물려받기("건전지 하나 왼쪽에 넣고 하나는 오른쪽에"), 동의어(왼편·바구니·통, 집어·둬·가져다), 대명사("그거"는 대화 안에서만 뜻이 있고 혼자 오면 되묻기),
상자를 묻기 전에 대상이 없으면 바로 거부("지우개를 치워" 인데 지우개가 없음). 사례는 `selftest_agent.py` 의 `test_rules` 에 있다.

- 실제 팔(`--execute`)에서는 메시지를 보낼 때마다 확인 창이 뜬다(관측 자세로 가는 것도 팔 이동이므로). 취소 답('아니')만 창 없이 보낸다.
- 칸 이름으로 지목할 수 있다: "P3 에 있는 거 오른쪽에", "3번 칸 물체 전부 왼쪽에", "P1 건전지를 왼쪽에". 칸은 `agent_config.json` `cells`(매트 mm 사각형)이고 장면 JSON 의 `cell` 로 LLM 에 간다.
  **현재 값은 작업 영역(X ±150, Y 150~300)을 3×2 로 나눈 추정값이다. 실제 매트의 P1~P6 자리를 재서 고친다.** 가상 장면에서 오른쪽 열(P3·P6, X 50~150)은 관측 자세 화면의 오른쪽 가장자리에 걸린다.
- 화면 카메라 프레임에는 켜져 있으면(`구역(P1~P6) 표시`) 칸을 초록 사각형과 이름으로 그린다(보정값으로 지면 z=0 을 투영. 마커 자세 갱신을 따라 약 1초마다 다시 투영). 검출 글씨에도 칸 이름이 붙는다.
- 기록(JSONL)은 글마다 한 줄이다(`command` 는 그 글, 되묻기 답도 한 줄). 화면 기록 파일에는 대화 전문이 남는다.

### 음성 입력 준비 (2026-12-06, 미시험)

- `voice_input.py`: `arecord`(ALSA) 로 16 kHz 모노 WAV 를 녹음하고, `voice.stt` 로 고른 백엔드가 글로 바꾼다. Jetson 에는 STT 라이브러리가 없어 기본은 `none`(녹음만, "STT 미설정" 알림).
  - `http`: OpenAI 호환 `/v1/audio/transcriptions`(multipart `file`·`model`·`language`). Windows PC 의 faster-whisper 서버 등을 Ollama 처럼 SSH 터널로 묶어 쓸 수 있다. 키는 환경 변수 `DOFBOT_STT_KEY`.
  - `cmd`: `stt_cmd` 의 `{wav}` 를 바꿔 실행하고 표준 출력을 쓴다(whisper.cpp 등). `vosk`: 설치돼 있으면 로컬 모델 폴더.
- 화면의 '마이크' 단추: 누르면 녹음(최대 `max_s` 초), 다시 누르면 끝내고 인식한 글을 입력 칸에 넣는다(`auto_send` 면 바로 보냄). `voice.enabled` 가 false 면 안내만 한다.
- 실제 팔의 확인 창(연결·관측·보내기 때 "팔 주변을 확인했습니까?")은 `chat.ask_arm`(기본 true) 또는 `--no-ask` 로 끈다. 2026-12-07 사용자 요청으로 `agent_config.json` 은 false 다. 끄면 로그에 "확인 창 생략" 을 남기고 바로 진행하므로 **보내기 전에 팔 주변을 사람이 확인한다.**
- **Windows 받아쓰기로 보내기 (2026-12-07, 권장)**: Jetson 에 STT 를 두지 않고 Windows 11 의 받아쓰기(Win + H)가 만든 글을 SSH 로 Jetson 의 받은편지함 `runs/voice_inbox.txt` 에 한 줄(base64)씩 붙인다. `agent_ui` 가 1초마다 읽어 대화 칸에 넣고(`voice.auto_send` 면 바로 보냄), 실제 팔은 평소처럼 확인 창을 거친다. 팀 배포본 `DOFBOT_VoicePreview_Windows`(v02 preview 용)의 "Windows 받아쓰기 → SSH" 구조만 가져온 것이다.
  1. Jetson: `python3 agent_ui.py --execute` (또는 `--sim`) 를 띄워 둔다. 받은편지함은 `voice.inbox: true` 가 기본이라 따로 켤 것이 없다.
  2. Windows: `X:\src\vla_agent\Start_VoiceSend.cmd` 더블클릭 (또는 `powershell -ExecutionPolicy Bypass -File X:\src\vla_agent\voice_send.ps1`). `ssh jetson hostname` 이 되는 상태여야 한다. 이름이 안 풀리면 `-Target ubuntu@<IP>`.
  3. 작은 창의 입력칸을 누르고 Win + H 로 말한 뒤 Enter 또는 [보내기]. Windows 받아쓰기는 인터넷·마이크 권한이 필요하고 한국어는 Win + Space 로 고른다.
  - Jetson 에서 손으로 넣어 볼 때: `python3 voice_input.py --send "지우개를 왼쪽에"`. 시험: `Inbox` 단위 시험(시작 전 글 무시, 평문·반쪽 줄·새 파일), `agent_ui --sim` 에서 받은편지함 글이 대화 칸에 들어감. **Windows 쪽 창·받아쓰기는 미시험.**
- 장치 확인: `python3 voice_input.py --list` (2026-12-06: USB 카메라의 마이크 `plughw:2,0` 이 보임. `device` 를 그 값으로 두면 된다), `python3 voice_input.py --record 3` 으로 녹음·인식 시험.
- **마이크 단추 → 노트북 받아쓰기 (2026-12-08, 기본)**: Jetson 의 USB 카메라 마이크는 최대 이득에서도 무음이라(최대 진폭 46/32767) 쓸 수 없다. `voice.remote: true`(현재 기본) 면 화면의 '마이크' 단추가 녹음 대신 `runs/voice_request.txt` 에 `<시각> start` 한 줄을 적고, 노트북의 `voice_bridge.ps1` 이 SSH `tail -F` 로 그 줄을 받아 자기 입력칸에 초점을 두고 Win + H 를 눌러 받아쓴다. 글이 1.8초(`-SilenceMs`) 동안 바뀌지 않으면 Win + H 로 닫고 받은편지함으로 보내며, agent_ui 가 입력 칸에 넣는다. 다시 누르면 `stop`(지금까지의 글을 바로 보냄). 20초(`remote_wait_s`) 안에 글이 안 오면 단추가 되돌아간다.
  1. 노트북: `X:\src\vla_agent\Start_VoiceBridge.cmd` 더블클릭 (PowerShell `-STA`). 창이 "Jetson 과 연결됨" 이면 준비된 것. 창은 맨 앞에 떠 있어야 하고(받아쓰기 초점), 다른 창에서 일하는 동안에는 닫아 둔다.
  2. Jetson 화면 '마이크' → 노트북 창에 받아쓰기 패널이 열림 → 말함 → 1.8초 뒤 자동 전송 → Jetson 입력 칸에 글 → 확인 후 Enter(`auto_send` 가 false).
  - 받아쓰기 패널이 이미 열려 있으면 Win + H 가 오히려 닫으므로, 15초(`-TimeoutS`) 동안 글이 없으면 한 번 더 누른다. Windows 설정 > 개인 정보 > 음성 의 '온라인 음성 인식' 과 한국어 음성 팩이 필요하다. **노트북 쪽 스크립트는 미시험.**
  - Jetson 에 vosk 로 직접 인식하려면 `remote: false`, `stt: vosk`, 마이크가 있는 `device`. vosk 0.3.45 는 GCC 9 이상 libstdc++ 가 필요해 `~/.local/lib/stdcxx10`(Ubuntu 20.04 libstdc++6·libgcc-s1 을 `dpkg-deb -x` 로 푼 것)을 `voice_input.preload_stdcxx` 가 cv2 보다 먼저 올린다.
- Ctrl+C 는 정지 요청: 읽은 위치에 멈춘다.
- LLM 백엔드 둘 중 하나. 기본은 규칙 우선(`llm.order: rules_first`, 위 '대화형 명령')이라 규칙 파서가 모르는 말일 때만 LLM 을 부른다. 없거나 `llm.timeout_s`(6초)를 넘기거나 JSON 이 아니면 규칙 파서로 넘어가고 기록에 `plan_source` 로 남는다. `--no-llm` 이면 처음부터 규칙 파서.
  - **Claude (Messages API 직접 호출)**: `export ANTHROPIC_API_KEY="sk-ant-..."` 만 있으면 된다. 모델 기본 `claude-opus-5-5`(`DOFBOT_LLM_MODEL` 로 바꿈), 생각 깊이 `llm.effort`(기본 low: 빨리 답해야 함).
    Jetson Python 3.6 에는 공식 SDK 가 설치되지 않아 urllib 로 직접 보낸다. `stop_reason` 이 `refusal` 이면 규칙 파서로 넘어간다.
  - **OpenAI 호환 chat/completions**(로컬 Ollama·다른 서버): `DOFBOT_LLM_URL`(전체 주소, HTTPS 또는 로컬 HTTP), `DOFBOT_LLM_MODEL`, 필요하면 `DOFBOT_LLM_KEY`.
  - 둘 다 설정돼 있으면 Claude 가 우선. `DOFBOT_LLM_BACKEND=openai|anthropic|ollama|rules` 또는 `agent_config.json` 의 `llm.backend` 로 못 박는다.
  - 점검: `python3 llm_check.py` (설정된 백엔드로 예열 + 시험 명령 6개의 응답 시간·정확도). `--ollama` 면 아래 로컬 Ollama 기본값으로.

### 로컬 LLM (Ollama)

Jetson Nano(RAM 4 GB, CPU 전용, Ollama arm64 배포판 1.7 GB)에서는 YOLO 와 함께 3B 모델을 돌릴 메모리가 없다. 그래서 **Windows PC 의 Ollama 를 SSH 역터널로 Jetson 의 11435 포트에 묶는 팀 규약**(`DOFBOT_대회_v02_사용법.md`)을 그대로 쓴다.

1. Windows: Ollama 설치 후 `ollama pull qwen2.5:3b` (한 번). Ollama 는 트레이에서 11434 로 떠 있다.
2. Windows PowerShell 에서 터널 스크립트를 띄워 둔다(창을 닫으면 끊김). Jetson 을 mDNS 이름 `ubuntu-desktop.local` 로 찾으므로 공유기·핫스팟 등 네트워크가 바뀌어도 그대로 쓰고, 끊기면 10초마다 다시 붙는다:
   ```powershell
   powershell -ExecutionPolicy Bypass -File X:\src\vla_agent\ollama_tunnel.ps1
   ```
   - 손으로 한 번만 열 때: `ssh -NT -o ExitOnForwardFailure=yes -R 127.0.0.1:11435:127.0.0.1:11434 ubuntu@ubuntu-desktop.local`
   - 2026-12-08 부터는 PC 가 Jetson 접속점(`DOFBOT`, 10.42.0.1)에 붙으므로 `-Hosts ubuntu-desktop.local,10.42.0.1` 로 띄우면 된다(위 '데모 네트워크').
   - 이름이 안 풀리는 망(일부 핫스팟의 클라이언트 격리)이면 Jetson 에서 `ip -4 addr show wlan1` 로 IP 를 보고 `-Hosts ubuntu-desktop.local,<IP>` 로 띄운다.
3. Jetson:
   ```bash
   cd ~/src/vla_agent
   python3 llm_check.py --ollama                     # 예열·응답 시간·정확도. 첫 호출은 모델 적재로 수 초~수십 초, 그 뒤는 프롬프트 앞부분이 캐시돼 빨라진다
   python3 agent_ui.py                              # 시작 때 11435 를 자동으로 찾는다. Claude 키가 있으면 Claude 가 우선이므로 화면 LLM 목록에서 Ollama 를 고른다
   DOFBOT_LLM_BACKEND=ollama python3 agent_ui.py     # 못 박을 때. 다른 모델이면 DOFBOT_LLM_MODEL=qwen2.5:7b 처럼
   ```
- 응답 제한은 `llm.timeout_ollama_s`(60초, 환경 변수 `DOFBOT_LLM_TIMEOUT`). 넘기면 규칙 파서로 넘어간다. 3분 예산 안에서 계획에 쓸 수 있는 시간을 생각해 정한다.
- 작은 모델은 few-shot 이 많으면 느리고 적으면 틀린다. `llm_check.py --rounds 2` 로 캐시된 뒤 시간과 정확도를 보고 모델(1.5b/3b/7b)을 고른다.
- Jetson 에 직접 설치하려면(권장하지 않음): `ollama-linux-arm64.tar.zst` 를 풀어 사용자 권한으로 `ollama serve` 를 띄우고 `qwen2.5:0.5b`·`1.5b` 만 가능하다. JetPack 4.6 에서는 GPU 를 쓰지 못한다.

## 단계별 동작

1. **OBSERVE** `observe()`: 관측 자세 확인(아니면 `look_plan` 으로 이동) → (`--stereo` 또는 `stereo.enabled`) `stereo_bridge.scan` → `detect()`(`snapshot(3)`) → `apply_heights` → 장면 JSON.
   같은 클래스는 `battery_1, _2`(매트 Y 큰 순). `cells` 를 설정하면 P1~P6 같은 칸 이름이 붙는다.
2. **PLAN** `plan()`: 규칙 파서(낱말을 다 알 때) → 아니면 LLM → 실패 시 규칙 파서. 출력 `{"status": ok|clarify|refuse|info, "steps": [pick/place/go_home…], "question", "reason", "report"}`.
3. **VALIDATE** `validate()`: `validator.validate`(형식·의미) → 물체마다 `plan_pick`(물리: clearance+상자 벽, 놓기 높이, 상자 자리 여유, plan_path, check_traj).
   형식·의미 오류는 이유를 붙여 LLM 에 한 번 재계획을 청하고, 그래도 안 되면 refuse.
   **물리 검사에 걸린 단계는 그 단계만 건너뛰고(이유 기록) 나머지를 실행한다.** 하나도 못 하면 refuse. (설계안은 전체 재계획이지만 부분 수행이 득점에 낫다고 보고 이렇게 했다.)
4. **EXECUTE** `execute()`: step 순서대로 `pick_place`(= `run_plan` 한 번: 물체 위 → 내려가기 → 집기(막힐 때까지 닫기) → 상자 → 놓기 → 관측 자세).
   (`ENFORCE_BUDGET` 가 True 일 때만) 남은 시간이 30초 미만이면 시작하지 않는다. 2026-12-08 부터 기본 False: 시간은 밖에서 재므로 계획한 작업을 모두 수행하고 화면에는 경과 시간만 보인다. 집기 뒤 서보6 이 `close_max` 끝까지 갔으면 `grip_doubt` 로 기록.
5. **CHECK** `verify()`: 관측 자세에서 재검출 → 원래 자리(30 mm)에 같은 품목이 없으면 성공(`same_object`). `stereo.verify` 가 true 면 재스캔해 그 자리 셀 높이 < `obstacle_mm` 도 본다.
   실패하면 재관측 결과에서 같은 자리 또는 같은 품목의 가장 가까운(계획에 없는) 물체로 재시도(`retries`+1 회, 최대 3회).
6. **REPORT**: 한 문장("건전지 2개를 왼쪽 상자에, 종이컵을 오른쪽 상자에 옮겼습니다. 실패: …") + `runs/agent_날짜.jsonl` 한 줄
   (`t, mode, command, objects, plan, plan_source, errors, latency_s{observe, plan, execute, total}, stereo, result, sentence`).

## 상자 벽·자리 (`box_geom`)

- 벽은 `wall_items` 가 상자 둘레 10 mm 간격 점으로 만들어 `clearance` 의 "들고 가는 길의 키 큰 물체" 로 넣는다 → 들고 가는 높이 `safe ≥ z + wall_h + margin_mm`.
  집는 점에서 `neighbor_mm` 안의 벽 점은 빼서 "바로 옆에 키 큰 물체 - 그것부터" 로 미루지 않게 한다.
- 자리(`BOX_SLOTS`)는 벽까지 여유(`slot_clearance`)가 `margin` 이상인 것을 적게 쓴 순으로 고른다. 모두 모자라면 여유가 가장 큰 자리를 쓰고 경고를 남긴다.
  현재 값(안쪽 120×80, 여유 15)으로는 가운데 자리만 여유 15 를 넘는다. **상자 실측값으로 고친다.**
- 놓기 높이는 "물체 바닥(drop − z)이 상자 바닥 위 `floor_clear` 이상" 으로 검사한다. 설계안의 "drop ≥ wall_h + 매달린 길이 + 여유" 는 비타500(drop 160, z 112)·종이컵(120, 60)을 막으므로 쓰지 않았다. 벽을 넘는 높이는 위 safe 가 보장한다.

## 스테레오 (`stereo`)

- 자세: 설계안의 2·3·4번 A/B 는 2026-12-03 실물에서 3번 하우징 간섭·2번 유격으로 실패해 **1번 회전 ±8°** 로 바뀌었다(`motion_stereo/stereo_capture.py`, `MODE="yaw"`).
  스캔은 2026-12-04 결정대로 중심 −18/0/18 세 쌍, `--axis-fit`. 실물 25초(촬영 10초) + 계산.
- `scan` 은 1번만 바뀌는 관절 보간 계획을 `with_orders → check_traj → run_plan`(TrajRunner) 로 보내고, 쌍마다 A/B 프레임을 `camera.latest()` 의 새 프레임으로 받아
  `runs/stereo_<시각>/scan/c±NN/{A.jpg, B.jpg, poses.json}` 에 stereo_capture 와 같은 형식으로 저장한 뒤 `merge_scan(axis_fit)` 으로 높이 맵을 만든다.
  작업 영역(`bounds`) 관측 셀 비율이 `min_valid` 미만이거나 계산이 실패하면 None → 높이는 `sort_core.DIM` 상수 (동작은 지금과 같음).
- `apply_heights`: 물체 `h` 를 반지름 18 mm 안 셀의 90 백분위로 덮어쓰고, 작업 영역 안 `obstacle_mm` 넘는 셀 중 검출 물체에서 30 mm 밖의 덩어리(4셀 이상)를 `cls="obstacle"` 항목으로 더해 `clearance` 가 넘게 한다.
- **미시험: 실제 팔로 `scan` 실행** (stereo_capture.py 의 같은 자세·같은 계산은 12-04 실물 시험을 거쳤다).

## 알려진 점

- 단계 상한 12(물체 6개, 2026-12-07 에 4개에서 늘림). 더 많으면 규칙 파서가 refuse 한다. 명령당 시간 예산 180초에 물체당 약 27~30초이므로 6개는 예산을 넘길 수 있다(2026-12-08 실물: 5개 뒤 26초 남아 6번째를 건너뜀 → 이후 예산 강제를 끔).
- LLM 이 정한 순서를 바꾸지 않는다. 바로 옆(55 mm)에 더 키 큰 물체가 있으면 그 단계는 "그것부터" 이유로 건너뛴다(sort_core 는 미루고 다른 것을 먼저 하지만 여기서는 순서를 지킨다).
- `l2_sort_v2/selftest_sort.py --step` 은 이 폴더와 무관하게 87/88 (실패 1건은 누운 병 판정 시험, 2026-12-04 기준 기존 상태).
