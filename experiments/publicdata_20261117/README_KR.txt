DOFBOT 공개 자료 추가 DRAFT — 2026-11-17

Colab에 올릴 파일
1. DOFBOT_PublicData_DRAFT.ipynb — Colab에서 여는 노트북
2. DOFBOT_PublicData_Colab_Package.zip — 첫 코드 셀에서 업로드하는 파일 하나
   기존 DOFBOT_Add206_Uniform_Package.zip과 원본 공개 KIT ZIP을 그대로 포함합니다.
   사진 개별 업로드, 공개 KIT 별도 업로드, 검수 JSON은 필요하지 않습니다.

지금 실행할 셀 하나
Colab에서 노트북을 열고 런타임 → 런타임 유형 변경 → GPU를 선택한 뒤,
“1. GPU 런타임 선택 후 파일 하나 업로드” 바로 아래 첫 코드 셀의 ▶를 누르세요.
파일 선택 창에서 DOFBOT_PublicData_Colab_Package.zip 하나를 선택하세요.

이후 실행 순서
2. 직접 촬영 자료 준비와 공개 train 병합
3. 출처·클래스 비중과 유사 장면 검사 결과 확인
4. 기존 PyTorch 환경과 실제 GPU·DataLoader·forward/loss 검사
5. 직접 촬영 baseline 40 epochs 학습
6. 공개 자료 추가 실험 40 epochs 학습
7. 같은 개발 검증셋의 실제 클래스별 AP·mAP 비교
8. DOFBOT_PublicData_results.zip 다운로드

2번까지 실행한 뒤 8번을 먼저 실행하면 학습 전에 라벨 확인 자료를 받을 수 있습니다.
ZIP을 완전히 풀고 public/audit/ANNOTATION_REVIEW.html 및 NEAR_DUPLICATES.html을 여세요.
8번 출력은 덮어쓰지 않습니다. 나중에 다시 내보낼 때는 기존 Colab ZIP 이름을 바꿔 보관하세요.
실패 시 출력 로그를 보관하고 원인을 먼저 확인하세요. 검사 기준을 낮추거나 자동 설치하지 않습니다.

데이터와 모델
- 원본 공개 자료: 2,162장. KIT 선별본: 1,145장 / 1,613개 박스.
- 공개 출처: dofbot 161장, paper_cup 380장, vita500 5장, pingpong 599장.
- 직접 촬영 baseline: train 244장, 개발 val 10장, test 0장, 배경 진단 2장.
- 공개 추가 후 수량은 preparation_summary.json의 실제 중복 제거 결과를 따릅니다.
- 검증·시험 목록과 기존 모든 사진/XML은 바이트 그대로 보존합니다. 무작위 재분할하지 않습니다.
- 실제 BASE_DATASET은 새 세션 experiment/baseline/dataset입니다.
  공개 추가 출력은 experiment/public/dataset이며 baseline과 분리합니다.
- 클래스 순서: battery, wood_cube, eraser, vita500, pingpong_ball, paper_cup, defect.
  모델에는 앞에 BACKGROUND가 붙어 8개 항목입니다.
- 공개 defect는 cup_crushed입니다. plasticcup는 대상 밖 배경입니다.
  지우개·불량 병·불량 탁구공은 이 공개 KIT로 보강되지 않아 직접 촬영 자료를 유지합니다.
- SSD-MobileNet v1 / 입력 300 / uniform / seed 42 / 40 epochs / batch 4를 유지합니다.
  원래 SSD 학습 코드는 바꾸지 않습니다. is_test=True의 실제 구현은 val.txt를 읽습니다.
- 두 실험은 같은 사전학습 초기 가중치에서 시작하며, 개발 검증 최고 epoch를 선택합니다.
  공개 실험은 사진이 많아 총 optimizer 업데이트가 늘어납니다. 같은 연산량 비교는 아닙니다.
- 원래 공개 valid/test는 보조 train 출처입니다. 전체 구성을 8:1:1이나 독립 시험으로 표시하지 않습니다.

검수 상태와 결과 해석
- 공개 제공자 라벨과 기존 초안의 시험 학습입니다. 사람 검수 완료로 표시하지 않습니다.
- 기존 Pilot50/추가206 검수 JSON을 가짜로 만들지 않습니다. 기존 AI 부분 수정 1건만 유지합니다.
- 바이트와 RGB 디코딩 픽셀 중복을 제거하며, 박스·크기·7클래스·원본 COCO 라벨 변환도 검사합니다.
- 공개 KIT의 merge_public.py 사본에서 cup_crushed 세부 유형을 XML에 유지하도록 보완했습니다.
- 유사 장면은 dHash/aHash로 후보를 검색합니다. filename family와 후보 0건은 독립성 증명이 아닙니다.
- 원본 COCO에 있던 대상 박스의 변환 누락은 검사합니다. 제공자부터 누락한 배경 물체는
  전체 오버레이 HTML에서 확인해야 하며, 자동으로 검수 완료라고 선언하지 않습니다.
- AP/mAP는 두 GPU 학습과 실제 선택 모델 평가가 끝난 뒤에만 생성됩니다.
  이번 파일 준비 작업에서 GPU 학습이나 독립 시험 성능을 추정하지 않습니다.
- 실제 오류 검토 후 공개 자료량·가중치를 조절하는 후속 실험을 별도로 하세요.
- 최종 제출용 독립 시험과 8:1:1은 학습에 쓰지 않은 촬영 세션으로 따로 설계해야 합니다.

환경
- 기존 Colab의 torch, torchvision, numpy, Pillow, OpenCV, tensorboard, pandas를 확인합니다.
- 추가 설치나 업그레이드 셀은 없습니다. 이미지 검사는 기존 OpenCV/numpy를 사용하며,
  공개 병합의 픽셀 검사는 Pillow가 없으면 OpenCV RGB 디코딩으로 같은 해시를 검증합니다.
- 환경 검사 실패 시 missing_modules/error와 실제 버전을 보존합니다.
- 카메라·로봇팔·I2C·토크·Jetson 설치·재부팅·commit·push는 실행하지 않습니다.

보존과 출처
- 기존 Add206 노트북/ZIP과 직접 촬영 자료를 수정하지 않습니다. 새 폴더에서 별도 결과를 만듭니다.
- 로컬 원본 노트북/문서/수정 전 도구 백업: backups/local_originals/
- 로컬 기존 파일 전체의 변경 전 해시: backups/local_originals/workspace_sha256_before.json
- 원본 공개 KIT의 ATTRIBUTION.txt와 sources/*/README*를 보관하며 결과 ZIP에도 포함합니다.
- 실제 실행 검사와 미시험 항목은 RESULT_KR.txt 및 checks/에 기록합니다.
