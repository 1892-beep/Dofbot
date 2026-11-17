## 2026-11-17 — ZIP 단독 DRAFT 시험 학습
- 사용자 요청으로 DOFBOT_Add206_Uniform_DRAFT.ipynb를 추가했다. 필수 업로드는 Uniform_Package.zip 하나이며 prepare --allow-draft가 외부 검수 JSON 없이 원본 초안과 내부 AI 부분 수정 1건을 적용한다.
- 기존 사진/XML/metadata를 보존한다. 244 train / 10 dev val / 0 test / 2 배경, uniform / seed 42 / 40 epochs 유지. 추가 1장은 assistant_reviewed, 205장은 미검수 초안이며 사용자 검수 완료로 표시하지 않는다.
- workflow.py의 클래스/박스/해시/원본 학습 소스/분할·장면 검사를 유지하고 데이터 준비·학습 기록·선택 평가·가중치 근거에 미검수 상태를 남겼다. 수정 ZIP과 두 노트북의 예상 해시를 갱신했다. 기존 검수 모드는 유지한다.
- 검사: workflow 9/9, KIT 계약 13/13, 실제 ZIP 단독 첫 두 셀 및 오류 거부 검사 7/7. Colab 업로드 UI와 /content 경로만 모의 처리하고 실제 셀 코드와 CLI를 실행했다. 실제 Colab/GPU 학습은 미실행.
- Jetson 재시작으로 ZIP 단독 검사가 1회 중단되어 코드 변경 없이 1회 재실행 후 통과했다. 기능 검사 실패 0, 구현 수정 재검사 0.
- 보존 검사에서는 원본 861개 해시가 모두 일치했으나 Git 상태 동등성 확인이 1회 실패했다. 동시 작업의 새 미추적 calib_center3.py/calib_read.py/calib_test3.py/calib_test_joint.py 4개가 원인이며, 기존 파일/상태를 변경하지 않고 추가 파일 해시까지 보호한 재확인 1회 통과.
- 백업: /home/ubuntu/dofbot_backups/add206-draft-20261117-l782av1e. 상세: DRAFT_RESULT_KR.txt, checks/draft_completion.json. 카메라/로봇팔/각도 조회/설치/업그레이드/commit/push 없음.

# Add206 uniform 준비 변경 이력

## 2026-11-17

### 추가 — Add206 v1.1 uniform Colab 준비
- `experiments/add206_uniform_20261117`: 원본 Pilot50 노트북·SSD-MobileNet v1 학습 코드와 v1.1 KIT를 보존해 `DOFBOT_Add206_Uniform.ipynb` 및 업로드 ZIP을 만들었다. 기본은 uniform/seed 42/40 epochs이며 자동 설치·실행 없이 실제 Colab DataLoader·GPU forward/loss 사전 검사를 거친다.
- 기존 38 train/10 개발 val/2 배경과 제외된 과거 90장 정책을 유지한다. 검수 JSON 2개가 있어야 새 사본에 검수를 적용·병합하며, 모델 8항목(BACKGROUND+7클래스), 입력 300, VOC2007 11점 AP/IoU>0.5를 확인했다. 원본 train_ssd.py는 변경하지 않는다.
- 선택된 최고 검증 체크포인트를 다시 평가해 해당 한 모델의 AP·GT·SHA-256·예측·오류 HTML과 validation_evidence.json을 저장한다. 실제 결과와 라벨 오류 검토 이후에만 최대 상대 가중치 1.5의 validation_focus 비교를 준비하며, 비교 도구는 데이터·설정·초기 가중치·환경 불일치를 거부한다.
- 실제 206장/213개 초안 박스의 해시·디코딩 통과. 기존 50장·제외 90장과 동일 사진 없음, pHash 후보 없음(세션 독립성 확정 아님). 정상 병 17번의 빈 책상 원목 박스 1개를 별도 부분 JSON에서 제거하고 해당 1장만 assistant 승인했다. 잘린 뚜껑 불량 2·3번은 pending, 원본 JPEG/XML은 불변.
- 검사: Python 3.6.9 준비 도구 9/9, KIT 가짜 torch 샘플링 계약 13/13, 실제 꾸러미 초기화·미검수 차단·부분 검수 적용·미설치 학습 차단 통과. 기존 323개 보호 파일 SHA-256 불변. 최초 검사 성공, 실패·수정 재검사 0회.
- 백업: `/home/ubuntu/dofbot_backups/add206-uniform-20261117-epn44i7d`. 검사 기록: 새 작업의 `checks/verification.json`.
- 미실행: 사용자의 검수 JSON 저장, 실제 Colab/PyTorch GPU 연동·학습·새 mAP·가중치 비교·독립 시험·8:1:1 확정·ONNX/TensorRT/FPS. 카메라·로봇팔·설치·업그레이드·commit·push 없음.
