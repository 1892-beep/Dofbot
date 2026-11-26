# DOFBOT YOLO 집기 작업 인수인계 (2026-11-23)

이 문서는 claude.ai 세션에서 진행한 작업을 VS Code의 Claude가 이어받기 위한 것이다.
**먼저 `~/src/CLAUDE.md`(Jetson, X:\src\CLAUDE.md)의 규칙을 읽고 따른다.** 이 문서는 그 규칙을 바꾸지 않는다.

## 0. 환경

- Jetson Nano(Python 3.6.9, OpenCV 4.1.1, TensorRT 8.2, numpy 구버전 → `np.linalg.lstsq(rcond=None)` 같은 새 API 쓰지 않기)
- Windows VS Code: X: = Jetson 홈(`/home/ubuntu`, sshfs). SSH 별칭 `jetson`(오늘 192.168.0.70 접속이 time out 난 적 있음. `net use`로 X:가 붙은 주소 확인 후 `~/.ssh/config`의 HostName 맞출 것).
- Git 저장소는 `~/src`(GitHub 1892-beep/Dofbot, main). git은 `ssh jetson "cd ~/src && git ..."`로만.
- 카메라 창은 Jetson 모니터(`DISPLAY=:1`). servo_ui와 집기 스크립트는 같은 `~/dofbot_coordination/hardware.lock`을 쓰므로 동시에 켜지 않는다.

## 1. 지금까지 만든 것 (전부 `~/src/calib/homography/` + 모델은 `~/dofbot_ai/yolo_v5n_initial/`)

| 파일 | 역할 | 상태 |
|---|---|---|
| `~/dofbot_ai/yolo_v5n_initial/last.onnx`, `last.onnx.json`, `classes.txt`, `last.engine` | YOLOv5n 초기 모델(Colab 40 epoch, 독립 검증 없음). 엔진은 Jetson에서 `vision.py build`로 생성함 | 동작 확인 |
| `yolo_check.py` | 카메라 검출 + 로봇/매트 좌표 + 집기 가능(OK/OUT) 표시. 팔 안 움직임. `s` 저장, `q` 종료 | 실물 동작 확인 |
| `pick_yolo.py` | 정상 6종을 하나씩 검출→집기→상자→관측 자세 반복(L2 분류). `--execute` 필요, 시작 때 MOVE 입력 | 실물: 관측 자세 이동·검출·비타500 접근까지 확인. 집기 성공은 아직 |
| `dofbot_arm.py` | `LOOK = [90, 130, 38, -39, 90]` (2026-11-23 새 관측 자세). IK·처짐 보정(`CORR_*`)은 그대로 | |
| `~/src/calib/home_pose.json` | 같은 관측 자세 | |
| `~/src/calib/extrinsics.yaml` | 새 관측 자세에서 재보정 완료(재투영 1.47 px, LOO 0.81/2.0 mm, verify 2점 0.39 mm 합격, 카메라 매트 (-1, 46, 244)) | 좌우 끝 검증점은 미측정 |
| `~/src/CLAUDE.md` | 이동 규칙을 servo_ui 방식으로 바꿈, 관측 자세 항목 추가, `--smooth` 예외 기재 | |
| `~/src/CHANGELOG.md` | 2026-11-23 항목에 위 내용 기록 | |

**주의: X:의 파일이 최신이 아닐 수 있다.** claude.ai 세션은 X:에 새 파일을 쓰지 못해(Windows가 거부) zip(`dofbot_yolo_jetson.zip`)으로 전달했고 사용자가 `Copy-Item`으로 복사했다. 이어받을 때 먼저 `pick_yolo.py` 안에 `fit_cylinder`, `SmoothRunner`, `off=(0, 18)`가 있는지 확인한다. 없으면 사용자에게 최신 zip 복사를 요청한다. `CHANGELOG.md`·`CLAUDE.md`도 zip 안의 것이 최신이다.

## 2. pick_yolo.py 구조 (이어서 고칠 때 알아야 할 것)

- 좌표: `calib_bridge.pix2base`(렌즈 왜곡+높이 보정). 키 큰 물체(비타500, 종이컵, `ref="fit"`)는 박스 중심 대신 **원기둥 맞춤**(`fit_cylinder`: 보정값으로 원기둥을 투영해 박스 좌·우·아랫변이 맞는 축을 가우스-뉴턴으로 찾음). 박스가 화면 좌·우·아래에 걸리면 경고 후 박스 중심으로 대체.
- 작업 가능 영역: 사각형이 아니라 IK로 집는 높이~이동 높이 전 구간이 풀리는지 검사(`reachable`, `grasp_point`). 결과는 1번 축에서 반지름 약 160~300 mm(비타500 병목은 165~290), 정면 ±75°. 종이컵은 로봇 쪽 림이 안 닿으면 먼 쪽 림을 잡는다.
- 경로: 반지름·방향각 보간 8 mm 경유점, 기울기는 이전 경유점에 가깝게. 관측 자세 출발·복귀는 8° 관절 보간. 경유점마다 바뀌는 관절을 **그리퍼 끝이 가장 덜 내려가는 순서**로 정하고(`best_order`), 그 순서의 경로를 기구학으로 검사해(`check_path`, 바닥 5 mm·처짐 5 mm) 걸리면 실행 거부.
- 구동 두 가지:
  - 기본 `Runner`: servo_ui의 `ServoWorker`를 화면 없이 사용. 한 번에 한 관절, 30°/s 이하, 이탈 시 정지. 느리고 끊김(비타500 1개 약 2분).
  - `--smooth` `SmoothRunner`: 경유점마다 1~6번을 `ServoBus.write6`으로 함께 전송. hardware.lock·속도 상한·경유점마다 읽어 8°(`SMOOTH_TOL`) 넘게 어긋나면 정지 유지. 사용자가 실물에서 쓰고 있음(약 25초). 규칙 문서에 "예외 모드"로 기재.
- 물체별 값 `OBJ` (h 높이, z 그리퍼 끝 높이, close 서보6, box, roll, safe 이동 높이, drop 놓는 높이, off 매트 좌표 보정 (X 오른쪽, Y 정면)):
  - vita500: 병목 잡기 z 112, close 156, safe 165, drop 160, `off=(0, 18)` (실측: 정면 18 mm 못 미침). 몸통 잡기는 곡면 접촉이 작아 불안정해서 버림.
  - paper_cup: 림 벽 z 60, close 180, roll 90(서보5 180, rim180), safe 135, drop 120, 로봇 쪽/먼 쪽 림 자동 선택. **off 미측정**(비타500처럼 모자랄 가능성 큼).
  - wood_cube z 18 close 139 / battery z 10 close 168 / eraser z 9 close 168 / pingpong_ball z 20 close 122, 모두 roll 0, safe 80, drop 95. 실물 미시험.
- 순서: `PRIORITY` 키 큰 물체 먼저. 같은 상자에 여러 개는 `BOX_SLOTS`로 자리 이동. `--no-pause`면 시작 MOVE 한 번만, 기본은 물체마다 Enter(계획 확인, 내려가기 전, 들어올리기 전).
- 실행 예: `python3 pick_yolo.py --execute --smooth`, `--classes paper_cup`, `--dy 15`(전체 보정).

## 3. 미해결 · 다음 할 일 (우선순위 순)

1. **비타500 집기 완주 확인.** `off=(0,18)` 적용 후 병목을 제대로 물고 상자까지 가는지. 거리에 따라 모자라는 양이 달라지면(처짐은 멀수록 큼) 거리별 보정 또는 112 mm 높이용 처짐 보정(`CORR_*`를 그 높이·기울기에서 터치 테스트로 재측정) 검토.
   - 18 mm의 추정 원인: (a) 집게가 26 mm를 쥘 때 손가락이 끝까지 닫을 때보다 덜 나가 잡는 점이 약 7 mm 손목 쪽 → 50° 기울기에서 정면 약 5 mm, (b) 112 mm 높이로 뻗고 기울인 자세의 처짐(보정값은 20 mm 높이 수직 접근에서 맞춤). 카메라 좌표는 박스가 병 바닥에 정확히 맞아 맞는 것으로 판단.
2. **종이컵** 실물 시험 후 `off` 측정·입력. 림 벽 하나를 잡으므로 몇 mm 오차에도 놓침.
3. 나머지 4종(원목·건전지·지우개·탁구공) 실물 시험. 닫힘 각도·잡는 높이 조정.
4. 관측 자세 좌우 끝(X ±150) verify 추가 측정.
5. 시험 결과를 `CHANGELOG.md` 2026-11-23 항목에 기록(통과/실패, 오차)하고 커밋·push (`~/src/CLAUDE.md` Git 규칙대로: 작업 파일만 add, 미시험은 "미시험" 표기). 모델 파일(`~/dofbot_ai/...`)은 저장소 밖이라 커밋하지 않는다.

## 4. 이어받을 때 하지 말 것

- `demo/arm_motion.py move_pose()`나 `dofbot_arm.move_xyz/pick/place`(write6 다관절 이동)로 팔을 움직이는 새 코드 작성 → 규칙상 사용 중단. servo_ui 방식(`ServoWorker`/`ServoBus`) 사용.
- 관측 자세를 바꾸는 것 → extrinsics 재보정이 따라와야 함.
- 사용자 확인 없이 `--execute` 실행. 팔 앞의 사람이 직접 실행한다.
- 6번 서보 닫힘 각도를 한 번에 5° 넘게 올리는 것(막힌 채 밀면 과전류 고장 전례).

## 5. 관련 파일 위치 요약

```
~/src/calib/homography/   pick_yolo.py  yolo_check.py  dofbot_arm.py  dofbot_kin.py  calib_bridge.py  pick_yolo_last.jpg  yolo_snaps/
~/src/calib/              calib_all.py  extrinsics.yaml  camera_calib.yaml  home_pose.json  verify_*.csv/json
~/src/servo_ui/           arm_io.py(ServoBus)  servo_worker.py(ServoWorker)  selftest.py(FakeArm, PC 시험용)
~/src/final_20261119_82tlth/  vision.py(YOLO 전처리·후처리·TensorRT)  contract.py(CLOSE 각도표)
~/dofbot_ai/yolo_v5n_initial/  last.onnx  last.onnx.json  last.engine  last.engine.json  classes.txt
```
