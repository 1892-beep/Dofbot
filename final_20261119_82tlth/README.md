# DOFBOT 한국어 분류 과제 · 김건우 · 이혜성

원목 한 점 실습, 카메라로 찾은 정상 6종 분류, 조건이 붙은 한국어 지시와 놓기 검증을 같은 프로젝트에서 실행한다. 아래 첫 명령은 저장된 사진과 모의 장치만 사용한다. 이번 제출의 물리 시험 수는 0회다.

## 처음 실행하는 팀원

GitHub에서 받은 저장소의 최상위 폴더에서 Windows PowerShell을 연다. 원목 궤적 미리보기는 바로 실행할 수 있다. 저장 장면 재생에는 팀 Jetson의 사진 3장을 한 번 받아 둔다.

~~~powershell
Set-Location -LiteralPath '.\final_20261119_82tlth'
.\team.cmd motion practice
$jetsonProject = 'jetson:/home/ubuntu/src/final_20261119_82tlth'
scp -o BatchMode=yes "$jetsonProject/fixtures/scene.jpg" "$jetsonProject/fixtures/second.jpg" "$jetsonProject/fixtures/empty.jpg" .\fixtures
.\team.cmd project replay
~~~

실제 pilot50 사진의 지우개·원목·뚜껑 없는 병 라벨을 읽는다. 새 장면에서 원목과 지우개가 가운데, 뚜껑 없는 병이 왼쪽으로 이동한 상황을 모의 장치로 검증한다. 결과의 completed가 3이고 status가 passed이면 재생 경로가 정상이다. 공식 실기 점수 칸은 비워 둔다. 원본과 후속 장면의 성격은 evidence/replay.json에 기록한다.

|순서|실행 위치와 명령|확인할 결과|
|---|---|---|
|환경|Windows에서 아래 SSH 점검|ubuntu-desktop, Python 3.6.9, 카메라 점유 PID|
|저장 영상|Jetson의 project.py movie|실제 사진 3장으로 만든 24프레임 주석 재생, 3개 하위 작업|
|원목 제자리|Windows에서 .\team.cmd motion practice|저장한 자세에서 도면상 9.66 mm, J5 90°, J6 139°|
|정상 6종|Jetson에서 simulation.py, 준비 후 project.py sort|모형 경로 6종과 불량 4종, 실기 평가는 별도 기록|
|한국어 명령|Windows의 transport plan, Jetson의 physical|동일 명령 ID의 단일 실행, 단계별 전후 근거|

~~~powershell
ssh -o BatchMode=yes jetson hostname
ssh jetson "cd /home/ubuntu/src/final_20261119_82tlth && python3 -B project.py env"
ssh jetson "cd /home/ubuntu/src/final_20261119_82tlth && python3 -B project.py movie"
ssh jetson "cd /home/ubuntu/src/final_20261119_82tlth && python3 -B simulation.py"
.\team.cmd tests --out evidence/tests_windows.json
~~~

Windows 실행기는 설치된 일반 Python 또는 기존 Arduino 패키지의 Python 3.7을 사용한다. OpenCV나 ONNX Runtime이 있는 별도 Python을 쓰려면 환경변수 DOFBOT_PYTHON에 그 실행 파일의 절대 경로를 지정한다. Jetson에서 실제로 확인한 OpenCV는 4.1.1, TensorRT는 8.2.1.8이다. L4T R32.7.1은 JetPack 4.6.1에 대응하며, nvidia-jetpack 메타패키지는 설치 목록에 없었다. [NVIDIA의 JetPack 릴리스 구성](https://developer.nvidia.com/embedded/jetpack-sdk-461)

## L1 · 원본 사진에서 모델까지

카메라의 기존 촬영 버튼과 S 키는 원본 촬영 앱에 그대로 있다. 촬영과 검출은 별도 프로그램이며 둘 다 동일한 hardware.lock을 사용한다. project.py env에서 현재 X11 세션, 카메라 접근 권한, fuser 결과와 공유 잠금을 확인한다. 기존 프로그램이 점유 중이라면 저장 사진·영상 경로를 쓴다. 현재 세션의 디스플레이 값은 팀의 config/desktop.json에서 확인할 수 있다. 기존 촬영 앱은 Jetson 모니터 단말에서 직접 연다.

~~~bash
cd /home/ubuntu/dofbot_workspaces/codex_week12_20261116_aooc4w11
python3 -B app/capture_dataset.py --mode preview
~~~

Windows의 현재 폴더가 위의 최종 프로젝트인지 확인한다. 아래 SCP는 새 이름의 폴더를 대상으로 한다. 이미 받아 둔 inputs/jetson_session은 바로 검수할 수 있다.

~~~powershell
scp -r jetson:/home/ubuntu/dofbot_data/week12/codex_20261116_aooc4w11 .\inputs\capture_from_jetson
.\team.cmd dataset --incoming .\inputs\jetson_session
.\team.cmd review
~~~

브라우저에서 http://127.0.0.1:8765 를 연다. 박스를 클릭하면 수정·삭제할 수 있고, 드래그하면 새 박스를 추가한다. 정상 비타500은 뚜껑과 온전한 라벨을 함께 본다. 네 색 원목과 정상 스티커는 wood_cube다. 불량은 물체 전체 박스 하나에 유형 하나를 기록한다. 유형은 bottle_no_cap, bottle_label_damaged, ball_dented, cup_crushed다. wood_stained는 실물 미준비다. 외부 사진은 라이선스·7종 외관·관련 물체의 박스 완전성을 확인한 뒤 승인한다. 무관한 책상 사진은 제외한다. 승인은 inputs/human_review.json에 원본 SHA-256과 함께 저장된다. 기존 AI 부분 검수의 승인 표시는 사람 검수로 집계하지 않았다.

|YOLO ID|클래스|라벨 후보 사진 수|사람 승인 사진 수|
|---:|---|---:|---:|
|0|battery|191|0|
|1|wood_cube|226|0|
|2|eraser|34|0|
|3|vita500|206|0|
|4|pingpong_ball|629|0|
|5|paper_cup|257|0|
|6|defect|429|0|

다중 물체 사진은 등장한 클래스마다 한 번씩 센다. 원본 1,401장은 pilot50 50장, add206 206장, 출처가 있는 외부 후보 1,145장이다. 원래 add206의 복사본 206개와 중복 수신한 Jetson 원본 50장을 다시 세지 않았다. 과거에 제외된 90장도 분리했다. SSD의 BACKGROUND는 ID 0, 실제 물체는 1–7이었다. YOLO는 물체만 0–6이다. 지우개는 모든 후보가 승인되어도 목표 50장에 16장이 부족하다. 전체 클래스별 박스·유효 사진·누락·미검수·이용조건은 evidence/data_audit.json에 있다.

팀의 호환성용 학습 묶음은 Windows의 최종 과제 폴더에서 `scp -o BatchMode=yes jetson:/home/ubuntu/src/final_20261119_82tlth/exchange/dataset_smoke.zip .\exchange`으로 받는다. 실전 데이터는 새 DOFBOT 세션을 Windows로 추가 수신해 --incoming을 반복 지정한다. 새 폴더에는 촬영 앱의 records.jsonl, JPEGImages, session.json이 있어야 한다. 독립 평가 촬영은 별도 세션에서 하고 해당 **복사본**의 session.json에 evaluation_split을 test로 기록한다. 개발 세션은 train 또는 val을 기록할 수 있다. 미할당 새 세션은 세션 해시로 8:1:1에 배정된다. 같은 세션 전체가 함께 움직이므로 작은 표본의 실제 비율은 달라진다. pilot의 기존 장면별 train/val과 진단용 빈 사진은 보존한다. add206의 미확인 세션과 승인된 외부 보조 자료는 train 전용이다. train/val과 겹친 test 세션이나 7종이 없는 공식 test는 정식 묶음 생성을 중단한다.

~~~powershell
.\team.cmd dataset --incoming .\inputs\jetson_session --pack smoke
# 새 시험 세션을 수신하고 박스 검수를 저장한 후
.\team.cmd dataset --incoming .\inputs\jetson_session --incoming .\inputs\independent_test --pack reviewed
~~~

**Colab**에서 colab/DOFBOT_YOLOv5n.ipynb를 열고 GPU로 연결한다. 첫 셀에서 exchange/colab_tools.zip과 exchange/dataset_smoke.zip을 선택한다. 원본 YOLOv5 v7.0의 커밋 915bbf294bb74c859f0b41f1c23bc395014ea679, YOLOv5n, 416×416, 1 epoch으로 학습·ONNX opset 12 내보내기를 먼저 검사한다. 정식 학습은 새 런타임에서 dataset_reviewed.zip을 선택한다. 기본 50 epochs이며 val로 best.pt를 선택하고 독립 test를 평가한다. 출력은 best.pt, best.onnx, 해시가 든 모델 설정, 클래스표, 클래스별 FP/FN, 평가 JSON과 학습 CSV다. 현재 PC와 Jetson에는 훈련 환경이 없으며 이번에 Colab GPU 실행 결과는 생성되지 않았다. [원본 YOLOv5 v7.0](https://github.com/ultralytics/yolov5/tree/v7.0) · [공식 내보내기 코드](https://github.com/ultralytics/yolov5/blob/v7.0/export.py)

**Windows PowerShell**에서 Colab의 results.zip을 받은 뒤 수행한다. smoke와 정식 결과는 서로 다른 새 폴더에 푼다. 아래는 정식 결과의 경로다.

~~~powershell
Expand-Archive -LiteralPath (Join-Path $env:USERPROFILE 'Downloads\results.zip') -DestinationPath '.\exchange\reviewed'
scp .\exchange\reviewed\best.onnx .\exchange\reviewed\best.onnx.json .\exchange\reviewed\classes.json jetson:/home/ubuntu/src/final_20261119_82tlth/exchange/
ssh jetson "cd /home/ubuntu/src/final_20261119_82tlth && python3 -B vision.py build exchange/best.onnx exchange/best.onnx.json exchange/best.engine"
ssh jetson "cd /home/ubuntu/src/final_20261119_82tlth && python3 -B vision.py detect exchange/best.engine exchange/best.engine.json --file fixtures/scene.jpg --out exchange/jetson_frame.json"
scp jetson:/home/ubuntu/src/final_20261119_82tlth/exchange/jetson_frame.json .\exchange\
.\team.cmd vision detect .\exchange\reviewed\best.onnx .\exchange\reviewed\best.onnx.json --file .\fixtures\scene.jpg --out .\exchange\pc_frame.json
.\team.cmd vision compare .\exchange\pc_frame.json .\exchange\jetson_frame.json
~~~

PC 사진 추론에는 OpenCV와 NumPy가 있는 Python이 필요하다. ONNX Runtime을 사용할 수 있으면 그 CPU 백엔드를 우선한다. 비교기는 같은 원본 사진·ONNX 해시, 클래스별 박스 IoU ≥ 0.90, 신뢰도 차이 ≤ 0.05를 검사한다. 이 수치는 팀이 설정한 배포 비교 기준이다. 검출 화면은 모델 준비 후 **Jetson 모니터 단말**에서 연다.

~~~bash
cd /home/ubuntu/src/final_20261119_82tlth
python3 -B vision.py detect exchange/best.engine exchange/best.engine.json --camera --display --limit 300 --out evidence/live_fps.json
~~~

표시는 물체명·박스·신뢰도·검출 FPS다. 측정 JSON에서 입력/복호화·전처리·추론·후처리·표시에 걸린 시간을 비교한다. 제출 FPS는 실카메라로 정식 모델을 30프레임 이상 실행한 경우에만 기록한다. 목표는 test mAP@0.5 ≥ 0.80, Jetson 검출 ≥ 10 FPS다. 기존 SSD 검증 90.27%, 미리보기 FPS, 수치 모델과 주석 재생은 공식 실적에서 제외한다.

## L2 · 한 점 가르치기와 무작위 분류

학교가 지정한 서보 래퍼와 단계 제어기는 팀 Jetson의 `~/src/servo_ui` 및 `~/src/demo`에서 불러온다. GitHub에 게시할 때 이 두 경로에는 팀원이 작업 중인 변경이 있었다. 실기에는 설치본과 등록된 SHA-256의 일치가 필요하다.

**원목 연습의 첫 조작**은 원목 한 개를 같은 상판의 두 턱 사이에 두고 서보 조정 창에서 열린 집게를 원목 양옆에 맞추는 것이다. 지금 저장한 J1–J6는 93, 50, 45, 2, 90, 4°다. 이 자세라면 아래의 두 번째 명령만으로 계획을 볼 수 있다. 자리를 바꿀 때는 조정 창의 현재각 6개를 순서대로 teach에 입력한다. teach는 값을 파일로 기록한다.

~~~powershell
.\team.cmd motion teach --angles 93 50 45 2 90 4
.\team.cmd motion practice
~~~

기존 2cm 연습의 사용자 목표 J6 135°와 첫 접촉 131°는 원본 프로젝트에 보존했다. **이번 과제의 목표는 J6 139°**다. 제자리 실습은 티칭 손목 J5 90°를 유지한다. 같은 테이블 좌표로 돌아와 원목이 지지된 후 집게를 4°로 연다. 등록한 자세에서의 CAD 미리보기는 9.66mm다. 실제 실행은 측정한 TCP로 1° 경유점을 다시 계산한다.

현장 설정은 config/site_template.json을 Windows에서 inputs/site_measured.json으로 복사해 채운다. 아래 항목은 측정 방법이며 템플릿에는 시뮬 좌표가 없다.

- 640×480 관측 자세의 실제 서보각을 고정한다. 손목 카메라가 움직인 뒤에는 같은 자세에서 새 사진을 얻는다. 기존 내부 보정은 /home/ubuntu/src/calib/camera_calib.yaml에 있다.
- 작업대 기준계의 XYZ(mm)와 대응하는 이미지 uv(px)를 fit에 최소 6점, 별도의 held_out에 최소 2점 적는다. 한 점은 {"xyz_mm":[X,Y,Z],"uv":[u,v]} 형태다. 작업영역 꼭짓점은 같은 방향으로 돌며 기록한다. 측정 높이, TCP, 허용 오차, 최대 속도는 현장에서 확인한다.
- 좌·중·우 함의 4개 꼭짓점과 바닥 높이를 각각 잰다. 보정기는 100mm 변과 대각선, 중복점·겹침을 검사한다. 정상 물체별로 테이블 기준 실제 파지 높이, 영상 박스 안 파지점 비율, 기준 방향·허용각을 적는다. 회전 물체는 확인한 손목 보정 계수와 검증 범위를 기록한다. 병은 병목, 컵은 앞쪽 윗테두리의 한 턱이 안·한 턱이 밖인 접촉점을 확인한다.
- `servo_ui/arm_io.py`는 팀 저장소에서 서보 조정 화면을 추가한 커밋 `8bef411`에 들어 있다. `servo_ui/__pycache__`의 세 파일은 같은 디렉터리 원본과 실행 코드가 일치했다. `arm_io.ServoBus.write`는 각도·시간을 검사하고 `servo_worker`는 최대 30°/s 및 피드백 이탈을 검사한다. 통합 경로는 이 ServoBus와 `arm_motion.move_pose`를 사용하고 중간 경로의 TCP·속도·작업영역을 검사한다.
- 수업의 「임베디드멀티모달AI 텀프로젝트 2026」 3쪽은 제공된 안전 래퍼를 요구한다. 11월 19일 현장 작업자가 Jetson의 `/home/ubuntu/src/servo_ui/arm_io.py`를 학교 지정 파일로 확인했다. 원본과 어댑터의 SHA-256이 등록값과 일치해 `school_source_confirmed`를 `true`로 설정했다. 실기 실행기는 대화형 단말과 출처를 확인하고 파일 해시를 다시 대조한다. 제자리 실습에는 집게 끝 위치(TCP)와 작업영역의 실측값이 필요하다. 평가 전용 `allow_evaluation`과 `verify_lift`는 학교가 허용한 실제 판별기와 연결한다. [래퍼 조사 기록](evidence/safety_candidates.json)

~~~powershell
scp .\inputs\site_measured.json jetson:/home/ubuntu/src/final_20261119_82tlth/exchange/site_measured.json
scp .\state\taught.json jetson:/home/ubuntu/src/final_20261119_82tlth/state/taught.json
ssh jetson "cd /home/ubuntu/src/final_20261119_82tlth && python3 -B calibration.py exchange/site_measured.json /home/ubuntu/src/calib/camera_calib.yaml exchange/calibrated.json"
~~~

카메라 없는 한 점 실습은 외부 카메라 보정 없이도 측정한 TCP·작업영역과 허용된 래퍼로 진행한다. **아래 실기 명령은 로봇 앞의 작업자가 직접** 입력한다. 서보 조정 창을 닫고 원목이 상판의 기록점에 있을 때 시작한다.

~~~powershell
ssh -t jetson "cd /home/ubuntu/src/final_20261119_82tlth && python3 -B motion.py practice --site exchange/site_measured.json --execute"
~~~

MOVE로 시작하고, 들어 올린 상태와 원위치에서 물체가 지지된 상태를 각각 YES로 확인한다. 모든 서보와 J6의 실제 피드백, 장치 단독 점유가 필요하다. 재부팅 후 첫 장치 통신도 현장 작업자가 시작한다.

|정상 물체|잡는 부위|기본 J5 / J6|공식 함|
|---|---|---:|---|
|건전지|몸통 중앙, 장축에 직각|265 / 168|왼쪽|
|원목|마주 보는 두 면|265 / 139|왼쪽|
|지우개|짧은 폭 양옆|265 / 168|왼쪽|
|비타500|병목|265 / 150|오른쪽|
|탁구공|둥근 양옆|265 / 122|왼쪽|
|종이컵|앞쪽 윗테두리, rim180|180 / 180|오른쪽|

## L3–L5 · 한국어와 실기 명령

현장 관측의 공통 인자는 실측 보정 파일과 정식 엔진이다. Windows에서 실제 모델을 연결하려면 DOFBOT_LLM_URL에 chat/completions 전체 URL, DOFBOT_LLM_MODEL에 모델 이름을 설정한다. 서버가 인증을 요구할 때 DOFBOT_LLM_KEY를 개인 환경에 설정한다. 키는 파일이나 로그에 저장하지 않는다. 로컬 Ollama/LM Studio도 호환 API를 열어 사용할 수 있다. VLM이 필요한 장면은 DOFBOT_VLM_MODEL과 site의 windows_vlm을 보정 전에 설정한다. 별도 Windows 단말에서 .\team.cmd transport vlm을 실행하고 관측 및 실행 SSH에 -R 18765:127.0.0.1:18765를 붙인다. 사진은 작업자가 구성한 모델에 전송된다.

~~~powershell
ssh -t jetson "cd /home/ubuntu/src/final_20261119_82tlth && python3 -B project.py observe --site exchange/calibrated.json --model exchange/best.engine --meta exchange/best.engine.json --execute"
.\team.cmd transport plan --text '건전지와 지우개를 가운데에 놓고, 뚜껑 없는 병만 왼쪽에 놓아줘' --out .\exchange\command01.json
~~~

목적함·수량·조건이 명확한 계획만 등록된다. 복합 명령은 관측 → 실측 좌표 → IK → 파지 → 관측 자세 복귀 → 원위치와 목적함 재관찰을 하위 작업마다 반복한다. 박스·관절각·코드는 언어 계획 필드에 넣을 수 없다. 불량의 세부 외관이 모호하면 재관찰이나 질문으로 끝낸다. 지시 등록은 모터 시작과 분리되어 있다. 출력의 command_id를 아래 ID 자리에 사용한다. 실행이 끝나면 evidence/physical 폴더에 시간·시도·전후 장면 ID와 부분 점수가 기록된다.

~~~powershell
$commandId = (Get-Content -Raw -Encoding UTF8 .\exchange\command01.json | ConvertFrom-Json).command_id
ssh -t jetson "cd /home/ubuntu/src/final_20261119_82tlth && python3 -B project.py physical --id $commandId --site exchange/calibrated.json --model exchange/best.engine --meta exchange/best.engine.json --execute --evaluation"
scp -r jetson:/home/ubuntu/src/final_20261119_82tlth/evidence/physical .\evidence\
~~~

연결이 끊긴 경우 .\team.cmd transport resend --out .\exchange\command01.json으로 같은 ID의 원본을 보낸다. 실행 중 전원이 끊겨 결과를 확정할 수 없는 명령은 재전송해도 다시 움직이지 않는다. 현장 상태부터 새로 관측한다. 실습에서 작업자가 확인·보조한 경우에는 무개입 점수를 주지 않는다.

공식 L2는 위 observe 후 Jetson에서 python3 -B project.py sort --class battery 와 같이 **한 종류씩** 등록한다. 나머지 다섯 종류도 위 표의 영문 클래스명으로 각각 등록한다. 등록된 ID를 physical에 전달한다. 가운데 함은 언어 명령에 사용할 수 있다. 평가 목록은 config/evaluation_manifest.json의 복사본에 [{"level":"L3","unseen":true,"file":"physical/명령ID.json"}] 형식으로 적고 .\team.cmd evaluation .\evidence\manifest.json을 실행한다. L3와 L4는 각각 비공개 명령 2개, L4는 3개 이상·순서·조건을 기록한다. L5 및 팀 내부 60회는 각각 level L5, team60으로 집계한다. 최초 1회와 재시도 최대 1회, 180초 제한, 재시도 성공 70% 인정이다. 파지 실패 시 원위치 유지와 관측 자세 복귀가 확인된 경우에만 파지점을 다시 계산한다.

## 증거와 제출 문서

- evidence/status.json은 레벨별 구현·저장 자료 검사·실물·대기를 구분한다. evidence/tests_jetson.json과 tests_windows.json에는 사례별 실행 이력이 있다. evidence/servo_cache.json은 캐시와 원본 코드 비교 기록이다.
- evidence/simulation.json은 이번에 기존 MuJoCo 장면의 접촉점과 URDF로 다시 푼 10개 IK 경로다. prior_mujoco_*는 이전 MuJoCo 3.3.7 물리 실행 기록이다. 학습 정책과 실물 비교 실험이 필요한 보너스 Sim2Real은 대기다.
- docs 폴더에는 12쪽 Word 보고서 초안, 개인별 1쪽 포트폴리오와 문제 해결·AI 협업 기록 양식, 12월 8일 16시 발표·시연 및 2분 영상 촬영 순서가 있다. 11월 19일 래퍼 확인을 반영한 [보고서 검토본](docs/DOFBOT_최종보고서_래퍼확인_20261119.docx)을 별도 파일로 저장했다. 현장 영상과 실물 측정값은 대기다.
