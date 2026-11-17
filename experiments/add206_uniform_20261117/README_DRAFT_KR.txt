DOFBOT Add206 v1.1 — 사용자 미검수 초안 시험 학습 (2026-11-17)

사용자가 요청한 초안 학습 모드입니다. 사용자 검수 완료로 표시하지 않습니다.

1. DOFBOT_Add206_Uniform_DRAFT.ipynb를 Colab에 열고 GPU 런타임을 선택합니다.
2. 업로드 셀에는 함께 제공한 최신 DOFBOT_Add206_Uniform_Package.zip 하나만 선택합니다.
   pilot50_review.json과 DOFBOT_Add206_review.json은 필요하지 않습니다.
3. 위에서 아래로 데이터 준비 → 실제 PyTorch/GPU 호환 검사 → 학습 → 결과 저장 셀을 실행합니다.
   설치나 업그레이드는 자동으로 하지 않습니다.

데이터 준비
- 기존 Pilot50 사진과 XML 초안을 바이트 그대로 새 데이터 폴더로 복사합니다.
- KIT 206장 초안에 ZIP 내부의 DOFBOT_Add206_review_assistant_partial.json을 적용합니다.
  기존 AI 수정 1건(정상 병 사진의 빈 책상에 있던 원목 박스 제거)을 반영합니다.
  1장은 assistant_reviewed, 나머지 205장은 assistant_draft_not_human_reviewed입니다.
  잘린 병 입구 등 미확정 항목은 미확정으로 남습니다. 사용자 승인 상태를 만들지 않습니다.
- 학습 244장, 기존 개발 검증 10장, 독립 test 0장, 배경 진단 2장입니다.
- SHA-256·ZIP CRC·클래스 순서·박스 유효성·기존 분할·장면 그룹·중복/누출 검사는 유지합니다.
- 원본 사진, XML, 검수 자료, 기존 실험 결과와 다른 작업자의 파일을 덮어쓰지 않습니다.

학습/평가
- uniform / seed 42 / 40 epochs, SSD-MobileNet v1, 입력 300, batch 4 설정을 유지합니다.
- 런타임 검사 통과 후 원래 사전학습 가중치에서 학습하며, 40 epoch의 개발 검증 중 최고 모델을 선택합니다.
- 데이터 준비, 실행 기록, 선택 모델 평가, 가중치 비교 근거에 미검수 상태를 기록합니다.
- 같은 세션의 미검수 검증 라벨로 계산한 mAP는 초안 시험 결과입니다. 독립 시험 성능으로 표시하지 않습니다.
- 결과 ZIP에서 오류와 라벨을 검토한 뒤 가중치 실험을 비교합니다. 라벨이 바뀌면 uniform도 다시 학습해야 합니다.
- DOFBOT_Add206_uniform_results.zip을 내려받아 보관합니다.

기존 검수 모드
- DOFBOT_Add206_Uniform.ipynb는 검수 JSON 2개를 사용하는 별도 모드로 유지합니다.
  이 파일은 최신 ZIP에 맞춘 예상 해시만 갱신합니다. 초안 실행에는 DRAFT 파일을 사용하세요.
- 명령행 prepare의 --allow-draft가 없으면 기존 검수 필수 조건을 그대로 적용합니다.
- 초안 노트북은 추가 업로드한 JSON을 자동 병합하지 않습니다. ZIP 내부의 보존된 초안/AI 수정만 사용합니다.

검사 범위
ZIP 하나만 업로드하는 첫 두 셀은 실제 패키지로 검사합니다.
Colab GPU 학습과 실제 mAP 측정은 이 환경에서 실행하지 않습니다.
