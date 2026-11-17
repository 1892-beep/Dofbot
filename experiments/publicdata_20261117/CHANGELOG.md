# 공개 데이터 추가 작업 이력

## 2026-11-17

### 추가
- `DOFBOT_PublicData_DRAFT.ipynb`와 단일 업로드 ZIP을 만들었다. 기존 Add206 DRAFT를 보존하고 공개 1,145장/1,613박스를 train에만 추가해 1,389장/1,963박스 학습 자료를 준비했다. 기존 val 10장/test 0장/배경 2장 및 원본 520개 파일을 보존했다.
- `tools/public_workflow.py`: 기존 SSD-MobileNet v1, uniform/seed 42/40 epochs, 고정 개발 검증을 유지해 두 실험의 실제 AP·mAP 비교와 출처 비중·중복·유사 장면·라벨 감사 및 결과 ZIP을 제공한다. GPU 학습/새 mAP/독립 시험은 미실행이다.

### 수정(버그)
- 새 `tools/merge_public.py` 사본에 `cup_crushed` subtype XML 보존과 설치된 OpenCV를 이용한 RGB 픽셀 해시 검사를 추가했다. 원본 키트와 기존 노트북/학습 코드는 불변이다.
- 최초 로컬 검사에서 발견한 노트북 생성 문자열의 줄바꿈 오류를 수정했다. 기존 도구의 Windows 대소문자 경로 중복 문제는 원본을 바꾸지 않고 대상 Linux에서 검사했다.

### 검사
- Jetson Python 3.6.9에서 실제 ZIP과 첫 두 Colab 셀 포함 12/12 통과. 업로드 UI와 /content 경로만 모의 처리했다. 공개 대 val/test 유사 장면 후보 0쌍, 기존 직접 촬영끼리 7쌍이며 독립성 확정은 아니다.
- 수정 후 검사 사이클 2회, 성공 후 종료. 사람 검수 완료를 꾸미지 않았으며 GPU 학습/카메라/로봇팔/설치/커밋/push를 실행하지 않았다.
- 백업: `/home/ubuntu/dofbot_backups/publicdata-20261117-ooz2sbhc`, 로컬 `backups/local_originals/`. 자세한 결과는 `RESULT_KR.txt`와 `checks/`에 기록했다.
