# dataset_v2 — 고정 시점 YOLO 데이터셋 촬영·자동 라벨 도구

배경과 시점(관측 자세 `LOOK`)을 고정하고 **조명만 세션마다 바꾸면서** 물체의 칸·회전·자세·조합을 바꿔 찍는다.
장면 하나 = 사진 한 장. 라벨은 11클래스(`dataset_tools/classes.yaml`)로 만들고 학습 전에 7클래스로 합친다.
로봇팔은 이 도구로 움직이지 않는다 (카메라만 쓴다).

- 코드: `~/src/dataset_v2/` (이 폴더). 클래스 정의는 `dataset_tools/classes.yaml` 을 그대로 쓴다.
- 데이터: `~/dofbot_dataset/v2/` (`plan_config.yaml` 의 `root`, 모든 스크립트 `--root` 로 바꿀 수 있음)
- Jetson Python 3.6 + OpenCV 4.1 + PyYAML. YOLO 후보 박스는 `~/dofbot_ai/yolo_v5n_initial/last.engine`(TensorRT, 선택).

## 왜 자동 라벨이 되는가

시점이 고정이고 카메라 보정(`calib/extrinsics.yaml`, 관측 자세 기준)이 있으므로, 계획의 칸·자세로 각 물체가
화면 어디쯤 어떤 크기로 보일지(기대 박스)를 투영할 수 있다. 박스 후보는 (1) 세션 배경 사진과의 차이(배경 비교),
(2) 기존 YOLO 모델(약해도 박스 위치는 쓸 만함)에서 얻고, 기대 박스와 겹침으로 짝지어 **계획의 클래스**를 붙인다.
클래스는 계획에서 오므로 YOLO 가 틀려도 라벨 클래스는 틀리지 않는다. 짝이 안 맞으면 `review` 로 표시한다.

## 순서

```bash
cd ~/src/dataset_v2
python3 selftest_v2.py                 # 도구 자체 시험 (하드웨어 불필요)
python3 make_plan.py                   # → ~/dofbot_dataset/v2/plan.csv, plan_summary.md (이미 있으면 덮어쓰지 않음)

# 팔을 servo_ui 로 관측 자세(LOOK = 90/130/38/-39/90)에 두고 servo_ui 를 닫는다 (카메라를 둘이 못 연다)
python3 capture_ui.py                  # Jetson 모니터에 창. --check-pose 를 주면 시작 때 서보 1~5 를 읽어 자세를 확인(읽기만)
#   세션이 바뀌면 조명을 바꾸고 b 로 배경(물체 없음)부터 찍는다.
#   화면 왼쪽: 카메라 + 칸 테두리 + 물체 기대 박스/이름/회전 화살표. 오른쪽: 물체 표, 격자 그림, 진행 상황, 클래스별 박스 수.
#   Space 촬영 → 자동 라벨 미리보기 (초록 = 라벨, 빨강 = 못 찾음, 노랑 = 계획에 없는 덩어리) → Enter 저장·다음 장면.

python3 auto_label.py --rerun --model ~/dofbot_ai/yolo_v5n_initial/last.engine   # 나중에 더 나은 모델로 전부 다시 라벨
python3 export_dataset.py              # → dataset7/ (학습용, 11→7 합침), dataset11/. review 장면은 기본 제외
```

`review` 장면: `review/{세션}/{장면}.jpg` 를 보고 `labels/…txt` 를 고친다(CVAT 에 올리거나 손으로). 고친 뒤
`captures.csv` 의 `label_status` 를 `ok` 로 바꾸면 export 에 들어간다 (`--include-review` 로 그냥 넣을 수도 있다).

## 계획 바꾸기 (`plan_config.yaml`)

| 항목 | 뜻 |
|---|---|
| `sessions` | 세션 = 조명 조건. `id` 는 S+숫자, `split` 은 train/val/test |
| `grid` | 칸 중심의 매트 좌표(mm). 열 1~4 = 로봇 왼쪽→오른쪽, 행 A~C = 가까운 쪽→먼 쪽. 모두 관측 자세 화면 안에 있어야 함 |
| `objects` | 자세 비율, 자세별 외형 치수(기대 박스용), 회전 주기(`angle_mod`, 0 이면 각도 없음) |
| `scene_mix` | 세션당 장면 수: background 1, single(물체 종류마다 1개씩), pair(정상+불량 쌍), mixed, defect_only, crowded |
| `seed` | 같은 seed 는 같은 계획 |

계획은 촬영을 시작하기 전에만 바꾼다. `make_plan.py --force` 는 이미 찍은 장면의 계획까지 바꾼다.

## 저장 형식

```
root/plan.csv            session, split, light, scene, scene_type, item, class11, cell, angle, pose, note
root/images/S21/S21_sc02.jpg     원본 640x480 JPEG 95
root/labels/S21/S21_sc02.txt     YOLO 11클래스 (classes.yaml names11 순서)
root/review/S21/S21_sc02.jpg     자동 라벨 결과 그림
root/background/S21.jpg          세션 배경 사진 (자동 라벨의 배경 비교용)
root/captures.csv        scene, session, split, light, scene_type, file, label_file, captured_at, blur,
                         planned_classes11, n_boxes, label_status(ok/review/skipped), label_method(bg/yolo/bg+yolo), note
```

## 조정할 수 있는 값

| 값 | 위치 | 기본 |
|---|---|---|
| 배경 비교 차이 임계값·최소 덩어리 넓이 | `auto_label.py` `bgsub_boxes(thresh)`, `MIN_AREA` | 28, 350 px² |
| 기대 박스와 최소 겹침 | `auto_label.py` `MIN_IOU` | 0.12 |
| YOLO 후보 최소 신뢰도 | `auto_label.py` `YOLO_CONF` | 0.15 |
| 흐림 경고 | `capture_ui.py` `BLUR_WARN` | 40 (매트 무늬 때문에 보통 100 이상) |
| 이웃 물체 바닥 간격 / 키 큰 물체의 A 행 회피 비율 | `make_plan.py` `GAP`, `place()` | 5 mm, 75% |

## 주의

- 관측 자세가 보정 때와 다르면 기대 박스가 어긋나 자동 라벨이 대부분 `review` 가 된다. 먼저 자세를 의심한다.
- 카메라가 가까워 키 큰 물체(비타500, 종이컵)가 A 행(가까운 행)에 서 있으면 뒤를 크게 가린다. 계획이 B·C 행을 더 쓰지만, 가려진 물체는 `review` 로 남으므로 사람이 본다.
- 세션 중간에 조명이 바뀌었으면 배경을 다시 찍는다(b). 배경 비교는 같은 조명일 때만 정확하다.
