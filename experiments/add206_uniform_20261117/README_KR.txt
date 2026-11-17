DOFBOT Add206 v1.1 — uniform 기본 학습 준비 (2026-11-17)

먼저 DOFBOT_Add206_Uniform.ipynb를 Colab에서 엽니다.
학습 설정은 uniform / seed 42 / 40 epochs / SSD-MobileNet v1 / 입력 300입니다.
현재는 노트북 준비 단계입니다. Colab GPU 학습과 새 mAP 측정은 아직 실행하지 않았습니다.

실행 순서
1. 기존 REVIEW_SMOKE.html에서 pilot50 train/val 48장을 검수하고 pilot50_review.json을 저장합니다.
   기존 화면과 브라우저 검수 상태를 초기화하지 않았습니다. 병 13·31·32·45번은 실물 식별 근거가 필요합니다.
2. kit_original/DOFBOT_Add206_TrainingKit/review/index.html에서 추가 사진을 검수하고
   DOFBOT_Add206_review.json을 저장합니다. 이전 JSON이 있으면 불러와 이어서 작업합니다.
   처음 검수하는 경우 DOFBOT_Add206_review_assistant_partial.json을 불러올 수 있습니다.
   AI가 실제 확대 확인한 정상 병 17번의 빈 책상 원목 박스 1개를 제거했고 이 1장만 assistant 승인했습니다.
   이미 브라우저에서 검수 중이면 먼저 현재 JSON을 저장하세요. 부분 파일을 그대로 불러와 기존 검수를 덮어쓰지 마세요.
   뚜껑 불량 2·3번은 병 입구가 잘려 있고, 가장자리 원목 7개도 확인해야 합니다.
   판단 불가 추가 사진은 제외/보류할 수 있으며 승인된 사진만 들어갑니다.
3. Colab GPU 런타임에서 노트북을 열고 첫 업로드 셀에 다음 세 파일을 함께 선택합니다.
   - DOFBOT_Add206_Uniform_Package.zip
   - pilot50_review.json
   - DOFBOT_Add206_review.json
4. 셀을 위에서 아래로 실행합니다: 원본 검사 → 검수 적용/결합 → 실제 PyTorch 호환 검사 → 40 epochs → 결과 ZIP.
   패키지 설치는 자동으로 하지 않습니다. 기존 성공 환경을 재사용하고 누락/불일치는 로그와 함께 중단합니다.
5. DOFBOT_Add206_uniform_results.zip을 받아 Codex에게 전달합니다.

보존 정책
- 기존 50장·metadata·검수 JSON·노트북·학습 소스는 읽기만 하고 새 실험 디렉터리에 사본을 만듭니다.
- 원본 KIT 206장과 213개 초안 박스는 변경하지 않았습니다. 미검수를 human/assistant 승인으로 바꾸지 않습니다.
- 과거 제외된 90장의 해시를 보존하며 해당 사진이 다시 승인되면 병합을 중단합니다.
- 실제 dev val.txt의 10개 ID와 분할을 유지합니다. 새 사진은 train에만 추가합니다.
- 같은 바이트의 중복은 다시 넣지 않습니다. 연속 장면/촬영 세션의 독립성은 별도 검토가 필요합니다.
- 한 epoch당 추출 수와 고유 사진 수를 분리해 기록합니다. uniform에는 복원 추출이 없습니다.

검증과 다음 실험
- 기존 로그 2-epoch mAP는 새 학습 성능이 아닙니다. 검수한 라벨을 기준으로 새 기본 실험부터 수행합니다.
- 실제 train_ssd.py의 평가: VOC2007 11점 AP, IoU > 0.5, 7개 foreground 클래스 평균.
  BACKGROUND는 0번으로 모델에만 포함됩니다. score > 0.01/hard NMS 0.45로 AP를 계산하고 오류 화면은 confidence 0.5입니다.
- 기본 실험에서 고른 한 체크포인트를 다시 평가하고 그 모델의 AP·GT 수·SHA-256·로그를 저장합니다.
- selected_validation/ERROR_REVIEW.html과 오검출/누락, 라벨·클래스 연결을 먼저 검토합니다.
- 데이터가 그대로이고 약한 클래스가 남았을 때만 validation_focus를 준비합니다.
  가중치 = 1 + 0.5 * max(0, (0.8 - AP) / 0.8), 사진별로 포함 클래스의 최댓값 한 번만 적용합니다.
  초기 상대 가중치 상한 1.5는 실험 정책이며 검증된 최적값이 아닙니다.
- 데이터 지문·val ID·초기 가중치·구조·seed·환경·epochs·LR을 고정해 비교합니다.
  compare_experiments.py는 조건 불일치·미완료 학습·독립 시험 근거를 거부하고, 가중치 mAP가 더 낮거나 같으면 uniform을 선택합니다.
- 최종 독립 시험과 Jetson FPS는 별도입니다. 8:1:1은 세션 단위로 새 독립 자료를 확보한 후 확정하며 현재 완료가 아닙니다.

기존 경로
Jetson: /home/ubuntu/dofbot_workspaces/codex_week12_20261116_aooc4w11/experiments/pilot50
새 작업: 같은 experiments 아래 add206_uniform_20261117
백업: /home/ubuntu/dofbot_backups/add206-uniform-20261117-epn44i7d

API 참고
https://docs.pytorch.org/docs/2.15/data.html
https://docs.pytorch.org/docs/2.15/notes/randomness.html
