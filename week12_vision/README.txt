DOFBOT Week12 L1 — 2026-11-16 updated

단일 실행 위치: SSH jetson의 /home/ubuntu/dofbot_ai/week12_vision
Git 저장소 /home/ubuntu/src와 구분한다. 카메라 점검용 demo/camera_demo.py는 보존했다.
자세한 실제 결과/백업/미완료/초보자 실행 순서는 L1_PROGRESS.txt에 기록했다.
이번 원본 근거는 outputs/l1_20261116_GQnfDk에 있다.

최신 기준: 정상 6종 + defect, 클래스당 50장, train/val/test=80/10/10,
최종 TensorRT test mAP50>=0.8, 실제 전체 검출 루프>=10 FPS.
현재 데이터와 정확도는 미달이며, 이 폴더가 있다는 것만으로 과제 완료가 아니다.
이번 FPS 영상은 천장 장면으로 확인되어 예비 처리량만 기록했다. 실제 과제 물체 장면의 FPS와
7클래스 시연은 미시험이다. fps_summary_reviewed.json과 scene_review.json을 우선 확인한다.

Jetson Python 3.6.9에서 실행. 새 결과 이름을 사용한다:
  python3 -B dataset_check.py --data data/dofbot7 --report outputs/new_audit.json
  python3 -B split_sets.py --data data/dofbot7 --out outputs/new_split_proposal
  python3 -B run_camera.py --headless --seconds 60 --video outputs/new_demo.avi --out outputs/new_demo.json

dataset_check.py / split_sets.py: exit 0=준비/제안 성공, exit 2=데이터 기준 미달/메타데이터 부족.
미달 데이터를 학습 ZIP으로 포장하지 않는다. 원본 분할을 임의로 덮어쓰지 않는다.
capture_dataset.py --help: 촬영 후보와 세션 기록을 생성하되 자동 정답 라벨은 생성하지 않는다.
run_camera.py --camera-only의 FPS를 객체 검출 FPS로 제출하지 않는다.
run_camera.py의 녹화는 전체 루프 계측에 포함된다. AVI 재생률과 실측 처리 FPS는 다르다.
SSH에서는 --headless. 실제 Jetson 화면 세션의 DISPLAY를 임의로 대입하지 않는다.

모델 labels.txt는 BACKGROUND+7클래스(8줄), 데이터 labels.txt는 7클래스(7줄).
eval_trt.py는 --dataset-report가 필요하며 비준수 test를 공식 합격으로 처리하지 않는다.
평가 방식은 VOC2007 11-point AP@IoU0.5, 7클래스 전체 평균이다.
실측 신뢰도 getter, 모델/라벨/엔진·데이터 식별 정보와 AP CSV/JSON을 보관한다.

Colab 노트북/코드 ZIP은 별도 학습 환경 전용이다. Jetson에 Colab 패키지를 설치하지 않는다.
Colab 준비 ZIP: DOFBOT_Week12_Code_L1.zip (코드만, 학습 사진/완료 모델 없음).
데이터 검사 후 고유 실험 폴더에서 train/val로만 학습·선택하고, 새 모델 경로로 배포한다.
원본/실험/결과를 보존한다. 설치·업그레이드·커밋·push는 별도 요청 없이 실행하지 않는다.
