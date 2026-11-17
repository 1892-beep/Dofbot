# DOFBOT 공개 자료 추가 Colab

직접 촬영 자료에 공개 자료를 train 전용으로 추가하는 SSD-MobileNet v1 시험 학습 노트북입니다. 기존 uniform / seed 42 / 40 epochs와 개발 검증 10장을 유지하고, 공개 자료 추가 전후의 실제 AP·mAP를 비교합니다.

[Colab에서 노트북 열기](https://colab.research.google.com/github/1892-beep/Dofbot/blob/main/experiments/publicdata_20261117/DOFBOT_PublicData_DRAFT.ipynb)

## Colab 실행

이미 제공받은 `DOFBOT_PublicData_Colab_Package.zip`이 있으면 그대로 사용하세요. GitHub에서 내려받은 파일로 같은 ZIP을 복원하려면 저장소 루트에서 실행합니다. Python 표준 라이브러리만 사용하며 설치는 필요하지 않습니다.

```bash
python3 experiments/publicdata_20261117/restore_upload.py
```

복원한 ZIP은 기존 파일과 SHA-256이 같습니다. 노트북의 첫 코드 셀에 ZIP 하나만 업로드한 뒤, 데이터 준비 → 비중 확인 → 환경 검사 → baseline 학습 → 공개 추가 학습 → AP 비교 → 결과 다운로드 순서로 실행하세요.

통합 ZIP은 약 111 MB로 [GitHub의 일반 Git 파일 제한 100 MiB](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)을 넘습니다. 저장소에는 그 안의 원본 ZIP 두 개와 도구·복원 정보를 보관합니다. 복원 과정은 원본 데이터와 기존 출력을 덮어쓰지 않습니다.

| 자료 | 사진 | 박스 |
|---|---:|---:|
| 직접 촬영 train | 244 | 350 |
| 추가 공개 train | 1,145 | 1,613 |
| 합친 train | 1,389 | 1,963 |
| 기존 개발 val | 10 | 36 |
| 독립 test | 0 | 0 |
| 별도 배경 진단 | 2 | 0 |

공개 원본 2,162장 중 1,145장을 선별했습니다. 검증·시험 목록과 직접 촬영 사진·라벨은 보존합니다. 사용자 미검수 초안이며 최종 8:1:1 또는 독립 시험 결과가 아닙니다.

## 검사와 기록

Jetson Python 3.6.9에서 실제 ZIP과 첫 두 Colab 코드 셀을 포함한 12개 검사가 통과했습니다. 업로드 UI와 `/content` 경로만 모의 처리했고 실제 준비·병합·중복 제거·보존·진단 내보내기를 실행했습니다. GPU 학습은 미실행이며 새 AP·mAP를 추정하지 않았습니다.

- [실행 안내](README_KR.txt)
- [변경·백업·실패 및 재검사 결과](RESULT_KR.txt)
- [준비 수량](checks/actual_preparation_summary.json)
- [출처·클래스별 학습 비중](checks/training_shares.json)
- [공개 데이터 출처와 라이선스](ATTRIBUTION.txt)
- [기존 Add206 DRAFT](../add206_uniform_20261117/DOFBOT_Add206_Uniform_DRAFT.ipynb)

재검사는 기존 OpenCV/numpy가 있는 환경에서 다음 순서로 실행합니다. 카메라·로봇팔·GPU 학습은 실행하지 않습니다.

```bash
python3 experiments/publicdata_20261117/restore_upload.py
python3 -m zipfile -e experiments/DOFBOT_PublicData_Kit.zip experiments/publicdata_20261117
python3 -B experiments/publicdata_20261117/checks/test_public_workflow.py
```

`build_delivery.py`는 도구를 수정한 뒤 새로운 버전의 업로드 ZIP과 그 해시에 맞는 노트북을 만드는 개발용 도구입니다. 원래 배포 ZIP을 복원할 때는 `restore_upload.py`를 사용하세요.
