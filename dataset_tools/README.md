# DOFBOT 데이터셋 수집·처리 도구

팔 끝 카메라로 작업 영역(3×3 격자, A행 = 로봇 쪽, 1열 = 로봇의 왼쪽)을 여러 자세에서 찍어
7클래스 YOLO 학습용 데이터셋을 만든다. 라벨은 11클래스로 하고 학습 전에 7클래스로 합친다.

- 코드: `~/src/dataset_tools/` (이 폴더). 클래스 정의는 `classes.yaml` 한 곳에만 있다. **순서를 바꾸지 말 것.**
- 데이터: `~/dofbot_dataset/` (schedule.csv, poses.yaml, previews/, raw/, reports/, dataset11/, dataset7/)
- 팔·카메라 도구(teach_poses, collect)는 Jetson 전용. 데이터셋 도구 4개는 Python 3.6+와 PyYAML만 있으면 PC·Colab에서도 돈다.
- 팔을 움직이는 명령은 모두 `--execute`가 있어야 움직인다. 이동은 `demo/arm_motion.py`의 `move_pose()`
  (1·2 → 3·4 → 5·6 단계, 단계당 최소 1000ms)를 쓴다.

## 순서

```bash
cd ~/src/dataset_tools
R=~/dofbot_dataset

# 1. 티칭 (시연 자세를 맨 먼저). 토크가 꺼지므로 팔을 받칠 것
python3 teach_poses.py snap                      # 카메라만 확인 → $R/previews/snap.jpg
python3 teach_poses.py teach --execute           # 6개 자세 → $R/poses.yaml, $R/previews/
python3 teach_poses.py goto demo --execute       # 각 자세를 jitter 없이 단독 시험 (6개 모두)
python3 teach_poses.py goto low --execute --home

# 2. dry-run: 팔만 순회, 저장 안 함
python3 collect.py --session S01 --execute --dry-run

# 3. 수집 (세션마다)
python3 collect.py --session S01                 # 계획·배치 지시만 출력
python3 collect.py --session S01 --execute
python3 collect.py --session S01 --execute --resume   # 중단 후 이어서

# 4. CVAT 라벨링: raw/ 이미지를 올려 11클래스(classes.yaml names11 순서)로 라벨링,
#    "Ultralytics YOLO Detection 1.0"으로 내보내 압축을 푼다 (예: $R/cvat_export/)

# 5~8. 데이터셋 처리 ($R에서 실행)
cd $R
python3 ~/src/dataset_tools/check_labels.py --labels cvat_export/labels      # → reports/label_check.csv
python3 ~/src/dataset_tools/split_by_session.py --images raw --labels cvat_export/labels   # → dataset11/
python3 ~/src/dataset_tools/merge_labels.py                                  # → dataset7/ (dataset11은 그대로)
python3 ~/src/dataset_tools/stats.py                                         # → reports/stats.md

# 9. Colab 학습: dataset7/data.yaml 사용
#    zip -r dataset7.zip dataset7   (zip은 심볼릭 링크를 따라가 실제 이미지를 넣는다)
```

도구 자체 시험(하드웨어 불필요): `python3 selftest_dataset.py`

## 수집 중 조작

- 장면마다 배치 지시(물체·칸·각도, 불량품은 ★와 "결함면 → 로봇 쪽")와 격자 그림이 나온다.
- Enter = 촬영 시작, `s` = 건너뛰기, `q` = 종료(home 복귀).
- 장면 사이에는 home(`demo/home_pose.json`)에서 기다린다(`--stay`면 마지막 자세에 머묾).
- Ctrl+C → home 복귀. 복귀 중 한 번 더 Ctrl+C → 그 자리에서 정지.
- 이동이 실패하면(각도 지연, 명령하지 않은 관절 변화) 멈추고 home 복귀 여부를 묻는다.
- 이미 기록이 있는 장면을 다시 찍으면 그 장면의 이미지와 metadata 행을 바꾼다.
- `⚠ 떨림`: 촬영 직전 raw 흔들림이 25(약 2°)를 넘음. 계속되면 팔과 서보를 확인할 것.

## 저장 형식

- 이미지: `raw/{session}_{background}_{light}/{scene}_pose{n}.jpg` (공백 → `_`), 원본만, JPEG 95, 640×480
  (카메라가 YUYV 640×480이 최대)
- `raw/metadata.csv`: 파일명, 폴더, session, split, 배경, 조명, scene, scene_type, 자세 번호·이름,
  실제 서보 각도 1~6(`servo*`), 명령 각도(`target*`), raw 흔들림, 흐림 점수·흐림 여부·촬영 횟수, 시각,
  배치된 11클래스 ID(`classes11`, 공백 구분), 모드

## 조정할 수 있는 값

| 값 | 위치 | 기본 |
|---|---|---|
| 자세별 jitter 폭(±도, 1~5번) | `poses.yaml`의 `jitter` | 시연·높게·팬 1:3 2:2 3:2 4:2 5:5, 시연 크게 1:8 2:5 3:5 4:5 5:15, 낮게 2~4번 1 |
| 자세별 허용 범위(낮은 자세 최소 높이 등) | `poses.yaml`의 `bounds` | 없음 |
| 그리퍼(6번) 각도 | 티칭 때 손으로 맞춤. 항상 5~175°로 제한, jitter 없음 | |
| 이동 속도 | `collect.py --speed` (°/초, 최대 30) | 20 |
| 단계 사이 대기 | `--stage-settle` (초) | 1.5 |
| 이동 방식 | `collect.py`·`teach_poses.py goto`의 `--simultaneous` (시험용: 1~6번 동시) | 꺼짐 = 1·2 → 3·4 → 5·6 단계 |
| 도착 후 촬영 전 정지 대기 | `--settle` (초) | 0.5 |
| 버릴 버퍼 프레임 수 | `--flush` | 6 |
| 흐림 임계값(Laplacian 분산) | `--blur` | 60 (첫 장면 점수를 보고 조정) |
| 흐릴 때 재촬영 횟수 | `--retries` | 2 |
| 세션 → split | `split_by_session.py` 맨 위 `SESSION_SPLIT` | S01~S08 train, S09 val, S10 test |
| train 클래스당 최소 이미지 수 경고 | `stats.py --min-train` | 50 (val/test는 0일 때만 경고) |

흐림 점수 참고(천장 사진, 640×480): 선명 약 250, 5px 움직임 흐림 약 64, 가벼운 가우시안 흐림 약 42.
점수는 장면의 무늬에 따라 크게 달라서(흰 테이블은 선명해도 낮을 수 있음) 첫 장면 결과를 보고 `--blur`를 정한다.

## 라벨 검수 결과 읽기 (`reports/label_check.csv`)

| 수준 | 코드 | 뜻 |
|---|---|---|
| 오류 | `UNEXPECTED_CLASS` | 배치표에 없는 클래스 박스. 정상·불량 혼동 가능성을 함께 표시 |
| 오류 | `NO_LABEL`, `BAD_LINE`, `BAD_ID`, `OUT_OF_RANGE`, `ZERO_SIZE` | 라벨 파일 없음, 형식·ID(0~10)·좌표(0~1)·크기 오류 |
| 경고 | `MISSING_CLASS` | 배치했는데 박스 없음 (그 자세에서 화면 밖이면 정상) |
| 경고 | `DUPLICATE_CLASS` | 같은 클래스 박스 2개 이상 (실물은 종류별 1개) |
| 경고 | `NO_METADATA` | metadata.csv에 없는 라벨 파일 |
