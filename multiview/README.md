# multiview — 2안: 태블릿 멀티뷰 점군 · 노트북 처리 · 관측 갱신 정책 (2026-12-08, 폴더만)

1안(`vla_agent`, 대회용 Jetson 단독 경로) 옆에 따로 두는 실험 경로다. 근거 문서: `태블릿_멀티뷰_점군_작업지시.md`(2026-12-07).
**아직 코드가 없다.** 폴더 구조와 규칙만 정해 두었다.

## 규칙

- `vla_agent`, `l2_sort_v2`, `motion_stereo`, `calib` 의 기존 파일은 import 만 하고 수정하지 않는다.
- 에이전트 동작을 바꿀 때는 `vla_agent.agent.Agent` 를 상속해 이 폴더에서 덮는다(`agent/`).
- 설정은 `vla_agent/agent_config.json` 에 더하지 않고 이 폴더의 설정 파일로 그 위에 덮어쓴다.
- 바탕화면 바로가기와 `vla_agent/launch.sh` 는 1안을 가리킨 채 둔다. 2안은 이 폴더의 명령으로만 켠다.
- 좌표는 매트 좌표(`calib/aruco_mat_layout.json` + `calib/aux_markers.json`, 원점 = 베이스 중심)로 통일한다.
- 1안과 만나는 곳은 한 곳: 산출물을 `motion_stereo.HeightMap` 형식으로 맞춰 `vla_agent/stereo_bridge.scan` 자리에 넣는다.
- Jetson 쪽 코드는 Python 3.6, Open3D·Flask 없이. 팔 구동은 servo_ui 방식 규칙(`~/src/CLAUDE.md`)을 따른다.

## 폴더

| 폴더 | 들어갈 것 | 실행 위치 |
|---|---|---|
| `tablet/` | IP Webcam 정지 사진 수신(`tablet_cam.py`), 태블릿 카메라 내부 파라미터 보정 스크립트 | Jetson / 노트북 |
| `laptop/` | 노트북 서버: 이미지 수신 → 깊이 → 점군 → 마커 정합 → 바닥 보정 → (선택) ICP → 결과 | 노트북 |
| `agent/` | `Agent` 상속 실행기(관측 갱신 정책, 높이 맵 제공자 선택·폴백), 2안 설정 파일 | Jetson |
| `calib/` | 태블릿 카메라 보정 결과(K, 왜곡, 해상도) | — |
| `tests/` | 확인 실험·자체 시험 | Jetson / 노트북 |
| `runs/` | 실행 기록·사진. git 에 올리지 않는다 | — |

## 먼저 할 일

1. 2안이 무엇을 개선하는지 정한다(뒤쪽 점군을 쓰는 코드가 지금은 없다).
2. 확인 실험: 태블릿을 뒤에 두고 사진 한 장으로 마커가 몇 개 검출되고 재투영 오차가 몇 px 인지 본다(`tests/`).
   마커가 2개 미만이거나 오차가 크면 태블릿 위치·마커 배치부터 바꾼다.
