# multiview — 2안: 태블릿 멀티뷰 점군 · 노트북 처리 · 관측 갱신 정책 (2026-12-08, 폴더만)

1안(`vla_agent`, 대회용 Jetson 단독 경로) 옆에 따로 두는 실험 경로다. 근거 문서: `태블릿_멀티뷰_점군_작업지시.md`(2026-12-07).
코드는 `tablet/` 의 `tablet_cam.py`(수신·자세), `focus_auto.py`(초점), `calib_tablet.py`(내부 파라미터 보정)와 `laptop/depth_probe.py`(깊이 실험)다(2026-12-08).
**최종 목표(2026-12-08 사용자 결정): 물체 뒷면 형상 확인.** 나머지는 폴더 구조와 규칙만 정해 두었다.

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

## 태블릿 연결 (2026-12-08 확인)

- 태블릿: IP Webcam 앱, `http://<IP>:8080`. `/shot.jpg`(1920×1080, 한 장 0.03~0.1초)를 쓴다. `/photo.jpg` 는 같은 해상도인데 0.8초라 쓰지 않는다.
- 설정 조회 `/status.json`, 변경 `/settings/<이름>?set=<값>`. 확정 값: 해상도 1920×1080, 가로, 초점 모드 수동(`off`), 안티 밴딩 `60hz`, JPEG 품질 80.
- 초점 값(`focus_distance`, 0~10)은 1000 / 거리(mm)와 같다. `tablet/focus_auto.py <IP> --set` 이 바닥 마커로 거리를 재서 맞춘다(사용법은 파일 머리말).
- 거치: 매트 뒤(실측 추정 X 9, Y 578, 높이 197 mm, 작업 영역 가운데까지 400 mm)에서 마커 24개가 보였다(보정 전 근사 재투영 3.8 px).
  매트에 바짝 붙이면(Y 350) 마커가 3~5개로 줄어든다.
- Jetson 에는 curl 이 없다. 확인은 Python urllib 로 한다.
- 내부 파라미터 보정: `tablet/calib_tablet.py capture <IP>` → `solve` → `calib/tablet_calib.yaml`(사용법은 파일 머리말). 초점 값이 바뀌면 다시 한다. **체커보드 촬영은 아직 하지 않았다.**
  지금 `calib/tablet_calib.yaml` 은 `calib_tablet.py mat <IP>` 로 만든 **임시 값**이다(바닥 마커 24개 한 장, f 1551 px·k1 +0.032, 주점 = 화면 중앙, 재투영 3.4 px·안 쓴 마커에서 4.2 px). 렌즈 왜곡은 작았다.
  평면 한 장이라 초점거리와 카메라 위치 오차가 섞이므로, 높이가 있는 곳에서 어긋나면 체커보드로 다시 한다.
- 수신: `tablet/tablet_cam.py`(`TabletCam.grab()`·`pose()`). 단독 실행하면 `runs/tablet_<시각>/frame.jpg` + `frame.json`(매트 → 카메라 자세, 보정, 앱 설정)을 남긴다. 태블릿이 꺼져 있으면 2초 안에 실패를 알린다.

## 노트북 깊이 실험 (2026-12-08)

- 노트북: Windows, Python 3.13, torch·Open3D·Depth Anything 없음(2026-12-08 확인). Open3D 는 쓰지 않는다(ICP 는 뺐다. 점군 파일은 직접 쓴다).
- `laptop/depth_probe.py`: `runs/tablet_*/frame.jpg + frame.json` → Depth Anything V2 → 바닥 평면으로 1/z = a*p + b 맞춤 → 매트 좌표 점군(`depth_points.ply`, `depth_views.png`, `depth_summary.json`).
  설치·실행 명령은 파일 머리말. Jetson 에서는 `--fake` 로 계산 경로만 확인했다(바닥 오차 0.0 mm).
- 첫 판정 기준: 바닥 화소의 높이 오차(중앙값·90 %)와 Y 구간별 치우침. 단안 깊이는 상대값이라 바닥에서 맞아도 물체 표면에서 맞는다는 보장이 없으므로,
  다음에 치수를 아는 물체(큐브 폭, 병 높이)로 확인한다.
- 노트북 실행 결과(2026-12-08, 사진 한 장, CPU): 바닥 높이 오차 Small 중앙값 0.5 mm·90 % 1.2 mm(추론 1.9초), Base 0.9·2.3 mm(5.4초). 비타500 높이 142·144 mm(실측 140).
  표면 굴곡은 뭉개진다: 병 몸통의 굽은 깊이 Small 0~5 mm, Base 5~6 mm(원통이면 9 mm), 앞면 위치가 높이에 따라 약 10 mm 기운다. 물체 경계의 점이 뒤로 30~50 mm 번진다(`--edge` 필터 추가, 실제 출력에는 미시험).
