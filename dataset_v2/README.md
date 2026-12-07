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

`review` 장면은 `label_editor.py` 로 고친다 (`--review` 면 review 장면만, `--session S21`, `--scene S21_sc07`, `--scale 2`).
빈 곳 드래그 = 새 박스, 박스 안 드래그 = 이동, 테두리·모서리 드래그 = 크기, `0~9`/`-` = 클래스, Del = 삭제, z = 되돌리기,
n/p = 다음/이전(바뀐 것은 저장), e = 계획 기대 박스 표시, q = 종료. 저장하면 라벨 파일·`review/` 그림을 다시 쓰고
`captures.csv` 의 `label_status` 를 `ok`, `label_method` 에 `+manual` 을 붙인다. 손으로 고치지 않고 넣으려면 `export_dataset.py --include-review`.

**2026-11-23 실제 촬영(175장)의 자동 라벨 결과**: 128/170 장면이 review 였다. 원인은 (1) 카메라 자동 노출·화이트밸런스가
물체에 따라 바뀌어 배경 비교가 화면 전체에서 차이를 내고, (2) 그림자가 덩어리에 붙고, (3) S21 의 마커 종이 무늬가 차이로 잡히고,
(4) 초기 YOLO 모델이 마커를 원목·지우개로 오검출해서다. 배경이 단색인 S22·S25 는 쓸 만했고 S21·S23·S24 는 대부분 틀렸다.
그래서 170장 전부를 Claude Code 가 사진을 보고 좌표를 읽어 다시 라벨했다(`label_method` = `bg+yolo+claude`, 쓸 만한 자동 박스는 그대로 둠).
다음 촬영부터는 자동 라벨을 초안으로만 보고 `label_editor.py` 로 넘기면서 확인하는 흐름을 전제로 한다.

## Colab 학습 → Jetson 설치

```bash
python3 export_dataset.py --copy --out ~/dofbot_dataset/v2/colab    # 링크가 아닌 실제 파일로 dataset7/ 생성
cd ~/dofbot_dataset/v2/colab && zip -qr dataset_v2_11cls.zip dataset11 && zip -qr dataset_v2_7cls.zip dataset7   # data.yaml 의 path 는 /content/dataset_v2/dataset11(또는 7)
```

1. `colab/DOFBOT_v2_YOLOv5n.ipynb` 를 Google Colab 에서 열고 GPU(T4) 런타임을 고른다.
2. 셀을 차례로 실행한다. 2번 셀에서 `dataset_v2_11cls.zip`(Windows `X:\dofbot_dataset\v2\colab\`)을 올린다. 1번 셀의 `NUM_CLASSES`(기본 11 = 정상 6 + 불량 5. 7 이면 불량을 `defect` 하나로)·`EPOCHS`(기본 100)·`BATCH`(16)·`YOLOV5_REV`(비우면 최신 yolov5)를 바꿀 수 있다.
   학습(T4 약 10~15분) → val 평가(클래스별 mAP, 혼동 행렬) → ONNX opset 12 내보내기(1×3×416×416 → 1×10647×(5+클래스 수) 확인, onnxruntime 추론 확인) → `dofbot_v2_results.zip` 내려받기.
3. Jetson: `python3 ~/src/dataset_v2/install_model.py ~/dofbot_v2_results.zip` → `~/dofbot_ai/yolo_v5n_v2_날짜/` 에 풀고 해시·클래스표·크기를 확인한 뒤 `vision.py build` 로 FP16 엔진을 만든다(약 9분).
   끝나면 `yolo_check.py --model .../best.engine` 으로 카메라 검출을 확인한다. `pick_yolo.py`·`capture_ui.py` 도 `--model` 로 같은 엔진을 쓴다.

- 클래스표는 `final_20261119_82tlth/contract.py` 의 `CLASSES11`(11개) 또는 `CLASSES`(7개, 둘 다 `pingpong_ball`)와 같아야 `vision.py` 가 받는다. 노트북이 `best.onnx.json` 에 그 순서로 쓴다. 11클래스를 기본으로 하는 이유: 집기 방식은 품목(병·컵·공)으로 정해지는데 7클래스의 `defect` 는 품목을 알려 주지 않는다. 11→7(또는 정상/불량)은 실행 시 `contract.base_class()` 로 바로 줄일 수 있다.
- `pick_yolo.py` 는 불량 5종을 같은 품목의 집기 값으로 집고 `DEFECT_BOX`(기본 center) 에 놓는다. 중앙 상자 좌표(`BOX["center"]`)는 아직 측정하지 않아 None 이며, 그동안 불량은 건너뛴다(`--defect-box left|right` 로 임시 지정 가능).
- v2 본편에는 `wood_cube` 박스가 거의 없다(2026-12-06 재내보내기: train 1, val 0). 원목 2차 보충(S51~S59)을 찍어 합친 뒤 다시 학습한다.
- val 은 S25(시연 조명) 35장이다. 독립 test 는 없으므로 val mAP 는 참고값이다.

## 보충 촬영 (`plan_config_supp.yaml`, S31~S33)

1차 175장으로 학습한 11클래스 모델(val mAP50 0.93)은 정상 5종·찌그러진 컵은 100%, 라벨 손상 91%, 찌그러진 공 77%였지만
**정상 병 ↔ 뚜껑 없는 병**은 서로 27~37% 뒤바뀌거나 놓쳤다. 관측 자세에서 세운 병은 윗부분이 거의 항상 화면 밖이라
뚜껑·병목이 화면 가장자리의 작은 단서로만 보인다. 1차 라벨은 보이는 근거(뚜껑 보임 / 열린 병목 보임)와 일치하는 것을 확인했다
(병 박스 100개 중 윗변이 화면에 닿는 62개와 옆이 잘린 29개를 모두 눈으로 검토).

보충 세션은 병·공·컵과 그 불량 7종만, 병은 누운 자세 70%(병목이 화면 안에 들어오게), 세운 병·컵은 B·C 행만(`tall_far_prob: 1.0`),
결함면은 카메라 쪽 90%로 세션당 19장 × 3 조명 = 57장이다. 기존 `plan.csv` 뒤에 보태져 있으므로 촬영 UI 에서 `--session S31` 로 가면 된다.

```bash
python3 make_plan.py --config plan_config_supp.yaml --append   # 이미 적용됨 (2026-11-23). 다시 돌리면 세션 중복으로 거부
python3 capture_ui.py --session S31 --check-pose               # 세션마다 배경(b) 먼저
python3 export_dataset.py --copy --out ~/dofbot_dataset/v2/colab && cd ~/dofbot_dataset/v2/colab && zip -qr dataset_v2_11cls.zip dataset11
```

라벨 규칙(병): 뚜껑이 보이면 `비타500`, 열린 병목이 보이면 `비타500_뚜껑없음`, 둘 다 화면 밖이면 `비타500`(정상으로 간주).
실행 쪽(`pick_yolo.py`)도 같은 규칙으로, 병 박스 윗변이 화면 위에 닿으면 뚜껑 판정을 보류하고 정상으로 집는다(`CAP_EDGE_PX`).
1차 촬영분(S21~S25)은 이 규칙 전에 라벨해서 잘린 병에 `defect_cap` 이 섞여 있었고, 그 모순 때문에 모델이 뚜껑 차이를 배우지 못했다(2026-11-24). `relabel_cut_bottles.py` 가 잘린 병(윗변 3픽셀 안)의 `defect_cap` 을 `vita500` 으로 바꾼다(`--apply`). 라벨을 손으로 고친 뒤에는 한 번 더 돌려 규칙을 지킨다.
그래도 안 되면 입력 크기를 416→640 으로 올리는 방법이 남아 있다(`vision.py` 의 SIZE 와 출력 행 수 10647→25200 을 함께 바꿔야 함).

## 원목 보충 촬영 (`plan_config_wood.yaml`, S41~S42)

**상태(2026-12-06):** S41 은 20장 찍었으나 17장이 review 로 남아 학습에 쓰이지 않았고(틀린 자동 박스 있음), S42 는 찍지 않았다. 2차 계획(S51~, 아래 항목)으로 대신한다. S41 을 살리려면 `label_editor.py --session S41 --review` 로 전부 검수한다.
**2026-12-07:** 내보내기는 `export_dataset.py --exclude-session S41` 로 S41 을 ok 장면까지 통째로 뺀다(사용자 결정).

v2 본편(S21~S33)에는 원목큐브(1)·원목큐브_얼룩(9)이 실물이 없어 0개였고, 아래 보조 사진(휴대폰)만으로 학습했다. 실물(한 변 30 mm)이 생겨
Jetson 카메라·관측 자세·같은 배경으로 다른 10종과 섞어 찍는다. 조명 2가지(형광등, 시연 조명), 세션당 20장 = 40장, 계획 박스 168개
(원목큐브 32, 원목큐브_얼룩 24, 둘이 함께 든 장면 18). 설정의 `focus: [원목큐브, 원목큐브_얼룩]` 로 배경이 아닌 모든 장면에 큐브가 하나 이상 들고
(`focus_both: 0.5` 확률로 둘 다), 단독 장면도 큐브만 찍는다. 세운 병·컵은 B·C 행만(`tall_far_prob: 1.0`) 두어 작은 큐브를 가리지 않게 한다.

```bash
python3 make_plan.py --config plan_config_wood.yaml --append   # 이미 적용됨 (2026-11-24). 다시 돌리면 세션 중복으로 거부
python3 capture_ui.py --session S41 --check-pose               # 세션마다 배경(b) 먼저. 큐브 기대 박스는 30 mm 치수로 그려진다
python3 export_dataset.py --copy --out ~/dofbot_dataset/v2/colab --extra ~/dofbot_dataset/v2/extra/wood_stain --extra ~/dofbot_dataset/v2/extra/wood_clean
```

큐브는 작아서(화면에서 약 30~40 px) 자동 라벨의 최소 덩어리 넓이(`MIN_AREA` 350 px²)는 넘지만 그림자가 붙으면 박스가 커지므로 `label_editor.py` 로 확인한다.
얼룩 큐브는 얼룩 면을 카메라 쪽으로 두는 메모(`결함면 카메라 쪽`)가 계획에 붙어 있다. 두 세션이 모두 train 이라 val 에는 실물 카메라 큐브가 없다.
val 로 큐브를 평가하려면 S42 의 `split` 을 val 로 바꾸거나 세션을 하나 더 찍는다.

## 원목 큐브 2차 보충 촬영 (`plan_config_wood2.yaml`, S51~S59, 2026-12-06 계획)

**왜 다시 찍나.** 설치 모델(`yolo_v5n_v2_20261124b`)의 큐브 자료는 휴대폰 보조 사진(아래 항목)뿐이라 실제 작업대에서 큐브를 못 찾거나 지우개로 본다.
S41(형광등 20장)은 찍었지만 자동 라벨 17장이 `review`(흰 탁구공을 얼룩 큐브로 잡는 등 틀린 박스 포함)로 남아 학습에 들어간 적이 없고, S42 는 찍지 않았다.
그래서 2026-12-06 에 (1) 휴대폰 사진을 `extra/` → `extra_excluded/` 로 옮겨 학습에서 빼고, (2) 그것 없이 `colab/` 을 다시 내보냈으며
(이전 내보내기는 `colab/prev_v2_phone_20261124/`), (3) 아래 계획 S51~S59 를 `plan.csv` 뒤에 보탰다.
실물: 그림 블록 큐브(한 변 30 mm) 파랑·빨강·노랑(정상 `wood_cube`) + 검은 테이프를 붙인 불량 1개(`defect_stain`).

```bash
python3 make_plan.py --config plan_config_wood2.yaml --append   # 이미 적용됨 (2026-12-06). 다시 돌리면 세션 중복으로 거부
python3 capture_ui.py --session S51 --check-pose                 # 세션마다 배경(b)부터. 배경지·조명을 바꾸면 배경을 다시 찍는다
python3 label_editor.py --session S51 --review                   # 촬영 뒤 review 장면 확인 (큐브는 그림자가 붙어 박스가 커지기 쉽다)
python3 export_dataset.py --copy --out ~/dofbot_dataset/v2/colab # --extra 없이 (휴대폰 사진 제외)
```

**세션 = 배경 × 조명** (9세션 × 19장 = 171장, 계획 박스 682개: 원목큐브 206, 테이프 큐브 76, 지우개 99).

**촬영·검수 완료(2026-12-07):** 171장 촬영, 자동 라벨 153장 review → 158장을 Claude Code 가 사진을 보고 다시 라벨(`+claude`), 171장 모두 ok, 박스 679개. `colab/dataset_v2_11cls.zip`(train 352 / val 54) 로 재학습하면 된다. 큰 물체 뒤에 완전히 가려진 물체는 라벨하지 않았고, 계획과 다른 실물이 놓인 장면은 실물대로 라벨했다.

| 세션 | 배경 | 조명 | split | 목적 |
|---|---|---|---|---|
| S51 | 마커 매트(실제 작업면) | 형광등 | train | 기준 |
| S52 | 마커 매트 | 스탠드 왼쪽 측광 | train | 큐브 한쪽 면이 어둡고 그림자가 오른쪽 |
| S53 | 마커 매트 | 스탠드 오른쪽 측광 | train | 반대 방향 그림자 |
| S54 | 마커 매트 | 스탠드 뒤(카메라 맞은편, 역광) | train | 윗면만 밝고 앞면이 어두운 큐브 |
| S55 | 흰 색지 | 스탠드 앞(카메라 뒤) + 형광등 | train | 그림자가 뒤로 숨고 흰 그림 면이 배경에 묻힘 |
| S56 | 검정(진회색) 색지 | 형광등 | train | 색 면이 두드러지고 테이프 면이 배경에 묻힘 |
| S57 | 초록 색지 | 어둡게(형광등 끄고 스탠드만) | train | 저조도 + 지우개(초록)가 배경에 묻히는 어려운 경우 |
| S58 | 파랑 색지 | 형광등 | train | 파랑 큐브 면이 배경과 같은 색인 어려운 경우 |
| S59 | 마커 매트 | 시연 조명 | **val** | 실제 시연 조건의 검증 (실물 카메라 큐브가 든 val 이 처음 생긴다) |

- 색지는 큐브 색과 겹치지 않는 흰·검정·초록을 쓰고 파랑은 한 세션만 넣는다. 빨강·노랑 색지는 쓰지 않는다(두 색 큐브가 한꺼번에 배경에 묻혀 박스 경계를 배우기 어렵다).
  초록 색지는 지우개와 같은 색이라 지우개 박스가 흐려지지만, 큐브 ↔ 지우개 혼동을 가르는 데는 오히려 도움이 된다. 색지는 매트 자리에 격자 영역(X ±110, Y 160~330 mm)이 덮이게 깐다.
- 조명: 스탠드는 매트에서 40~60 cm, 높이 30~40 cm 에서 큐브 쪽으로 기울인다. 방향을 바꾼 뒤에는 반드시 `b` 로 배경을 다시 찍는다(배경 비교가 조명에 민감하다).
- 큐브 두는 법: 장면마다 윗면·앞면을 바꾼다(그림 면이 위 / 색 면이 위, 색 면이 카메라 쪽 / 그림 면이 카메라 쪽을 섞는다). 정상 큐브는 angle 0/45 만 뜻이 있다(90° 주기).
  테이프 큐브는 계획의 `결함면 카메라 쪽` 이면 테이프 면이 화면에 보이게, `옆` 이면 비스듬히 두어 테이프가 반쯤만 보이게 둔다.
- 가림: 카메라가 가깝고 화각이 좁아 세운 비타500·종이컵이 앞에 서면 뒤 칸이 거의 다 가려진다. 계획은 세운 큰 물체를 B·C 행에만 두고(`tall_far_prob`),
  **그 바로 뒤 칸(같은 열의 먼 행, 세운 병은 양옆 열까지)에는 아무것도 두지 않는다**(`no_behind_tall`). 그래도 가려지면 가려진 물체는 라벨하지 않는다(보이는 부분이 1/3 미만이면 지운다).
- 큰 물체 자세: 실제 시험에서 병·컵은 거의 세워 두므로 병은 세움 85 %, 컵은 세움·뒤집음만 둔다(누운 컵 없음). 누운 병이 나오면 병목이 화면 안에 오게 돌린다.
- 지우개는 큐브와 가장 혼동되는 물체라 배경 아닌 장면의 60 % 에 함께 둔다(`always_prob`). 큐브 가까이(이웃 칸)에 두는 장면을 섞는다.
- 장면 구성(세션당): 배경 1, 단독 4(큐브 네 개 각각 하나만), 정상+불량 쌍 3, 혼합 6, 불량만 2, 빽빽 3. 단독을 뺀 모든 장면에 큐브가 하나 이상 들고 60 % 는 둘 이상이다(색이 다른 정상끼리, 정상+테이프).
- 라벨 뒤 확인: `label_editor.py --review` 로 review 장면을 보고, 큐브 박스가 그림자를 포함하면 줄인다. 테이프 면이 안 보이는 테이프 큐브는 `원목큐브`(1)로 바꾼다(보이는 근거로만 라벨, 병 규칙과 같음).
- 설정 항목(이번에 추가): `objects` 의 `item:`(변형 → classes.yaml 실물 이름, 한 장면에 같은 클래스 여러 개 가능), `note:`(촬영 지시에 붙는 글),
  `always_prob`(물체별 함께 둘 확률), `no_behind_tall`(키 큰 물체 뒤 칸 비우기), `focus_both` 는 나머지 focus 물체 **하나**를 더한다. `single` 장면은 그 물체 하나만 둔다.

## 보조 사진 자료 (`import_photos.py`, 휴대폰 사진 등)

**상태(2026-12-06):** 원목 휴대폰 사진(wood_clean·wood_stain)은 `extra_excluded/` 로 옮겨 학습에서 뺐다. 카메라·배경이 다르고 얼룩(펜 낙서) 정의가 지금 불량(검은 테이프)과 달라서다.

실물이 없어 Jetson 카메라로 못 찍는 물체는 다른 카메라로 찍은 "물체 하나 + 단색 바닥" 사진을 보조 자료로 넣을 수 있다.
바닥 색과 다른 가장 큰 덩어리를 박스로 잡고, 물체를 가운데 둔 4:3 영역을 640×480 으로 줄이며, 사진 위쪽 17% 에 걸친
부분(라벨 없는 다른 물건)은 흐린다. 라벨은 `--item` 한 클래스. `review.jpg` 로 전부 확인한다.

```bash
python3 import_photos.py "~/Downloads/얼룩 불량 원목.zip" --item 원목큐브_얼룩 --name wood_stain   # → extra/wood_stain (train 118 / val 30)
python3 export_dataset.py --copy --out ~/dofbot_dataset/v2/colab --extra ~/dofbot_dataset/v2/extra/wood_stain
```

사진이 적고 다른 물체가 같이 찍혔으면 손으로 친 박스 JSON(`--boxes`, `{파일: [[실물이름, x0, y0, x1, y1], ...]}`, 첫 박스가 주 물체)을 주고
`--crops 4` 로 사진마다 창을 여러 개 잘라낸다. 다른 박스가 창에 걸치면(5~95%) 그 창은 버리고 다시 뽑으므로 라벨 없는 물체가 남지 않는다.
2026-11-24 정상 원목 큐브 6장(`attachments.zip`, 휴대폰 4000×3000, 책상 위, 배경에 비타500)을 이렇게 넣어 24장(train 20 / val 4)을 만들었다.

한계: 카메라·배경·거리가 본편과 달라 보조일 뿐이다. 2026-11-23 원목 얼룩 큐브 148장이 이렇게 들어갔고(정상 큐브 사진은 없음),
실제 작업대에서 큐브가 잡히는지는 모델 설치 후 `yolo_check.py` 로 확인해야 한다. 정상 큐브(`wood_cube`)는 6장(24창)뿐이라 얼룩 유무 판정은 믿기 어렵다. 집기는 `contract.base_class()` 로 품목(wood_cube)을 얻으면 된다.

## 병 뚜껑 판정 (`cap_check.py`, YOLO 밖의 2단계)

11클래스 모델은 정상 병(vita500)과 뚜껑 없는 병(defect_cap)을 가르지 못했다(2026-11-24: 병목이 보이는 누운 병 10개 중 1개만 defect_cap).
뚜껑은 병목 끝의 작은 주황 고리이고 뚜껑 없는 병은 같은 자리가 어두운 유리라서, 모델에 맡기지 않고 병 박스 안에서 색·형태로 판정한다.

- 병 박스 안의 전경(주황 + 어두운 유리, `masks()`)에서 가장 큰 덩어리를 잡고 주축(PCA)으로 병의 길이 방향을 구한다.
- 양 끝에서 18 px 안의 주황 비율과 10 px 안의 폭(몸통 폭 대비)을 잰다. 주황 ≥ 78 % 이고 폭 ≤ 0.65 인 끝이 있으면 `cap`.
  라벨(몸통, 넓다)과 빛이 비친 호박색 병목(주황 40~76 %)은 여기서 걸러진다. 거의 세로로 선 병의 아래쪽 끝이 좁고 주황이면 원근으로 작아진 바닥 쪽 라벨로 본다.
- 양 끝이 다 화면 안인데 `cap` 끝이 없으면 `open`. 한쪽 끝이라도 화면 밖이면 `unknown`(보류).
- `apply(frame, objects)` 가 검출 목록의 병 클래스를 판정대로 덮어쓴다: cap → vita500, open → defect_cap, unknown → vita500 + `cap_unknown=True`.
  `calib/homography/pick_yolo.py detect_all` 과 `yolo_check.py` 가 이것을 쓴다. `l2_sort/sort_core.py merge()` 는 아직 이전 규칙(윗변이 화면 위에 걸리면 보류)이다.

```bash
python3 cap_check.py                 # 저장 데이터셋의 병 라벨로 채점 (정답: vita500=cap, defect_cap=open, 잘린 병=unknown)
python3 cap_check.py --save-fail DIR # 틀린 것 그림 저장
python3 cap_check.py --image a.jpg --box x0 y0 x1 y1 --out r.jpg
```

채점(2026-11-24, 라벨 박스 기준): 뚜껑 유무를 아는 병 60개 중 35개 맞음, 1개 반대(S23_sc29, 뚜껑이 어두워 주황으로 안 잡힘), 24개 보류.
보류는 거의 한쪽 끝이 화면 밖인 병이다. 양 끝이 보이는 병은 35/36. 색 기준은 S21~S33 조명에서 잰 값이므로 조명이 크게 다르면 `ORANGE_*`, `GLASS_*` 를 다시 잰다.
YOLO 박스로 돌릴 때는 박스가 라벨보다 느슨해도 `MARGIN` 안이면 같은 결과가 나오지만, 실물 카메라 확인은 아직이다(`yolo_check.py --model` 로 확인).

## P3 칸 보강 촬영 (`plan_config_p3.yaml`, S61~S63, 2026-12-07 계획)

찌그러진 탁구공이 시연 배치의 P3 칸(가까운 줄 오른쪽, 매트 X 33~100·Y 160~220)에서만 인식되지 않아 그 자리만 집중해 찍는다.
관측 자세에서 P3 는 오른쪽 1/3 이 화면 밖이라 공이 크게(약 150 px) 보이면서 오른쪽이 잘린다.

| 세션 | 배경·조명 | split | 장면 |
|---|---|---|---|
| S61 | 매트 · 시연 조명 | train | 20 |
| S62 | 매트 · 형광등 | train | 20 |
| S63 | 매트 · 시연 조명 | val | 20 |

- 격자가 다르다: P3 안의 네 자리 `n3a`(X 40, Y 170)·`n3b`(X 85)·`m3a`(Y 215)·`m3b` 와 P1·P2(`p1`·`p2` 열 × `n`·`m` 행), P4~P6(`f` 행 Y 262).
  행 이름 n·m·f 는 `plan_config.yaml` 의 A·B·C 와 좌표가 달라 따로 썼다. `v2_common.known_grid()` 가 모든 설정의 격자를 합쳐 촬영·라벨 도구가 이 칸의 좌표를 안다.
- `zone`(새 설정): 공(찌그러짐·정상)은 P3 네 자리에만, 다른 물체는 그 밖에만. 배경을 뺀 57장 모두 찌그러진 공이 P3 에 있고, 32장에는 정상 공도 P3 의 다른 자리에 있다(오른쪽 가장자리의 잘린 공을 찌그러짐으로 외우지 않게).
- `3b` 자리(X 85)의 공은 오른쪽 절반 이상이 화면 밖이다. 기대 박스가 화면 끝(x 639)에서 잘려 그려지는 것이 정상이며, 라벨도 보이는 부분만 친다.
- 찌그러진 면 방향은 angle 대로 8방향, 비고의 "옆(비스듬히)" 가 절반이다.

```bash
python3 make_plan.py --config plan_config_p3.yaml --append   # 이미 적용됨 (2026-12-07). 다시 돌리면 세션 중복으로 거부
python3 capture_ui.py --session S61 --check-pose             # 세션마다 배경(b) 먼저
```

## 계획 바꾸기 (`plan_config.yaml`)

| 항목 | 뜻 |
|---|---|
| `sessions` | 세션 = 조명 조건. `id` 는 S+숫자, `split` 은 train/val/test |
| `grid` | 칸 중심의 매트 좌표(mm). 열 1~4 = 로봇 왼쪽→오른쪽, 행 A~C = 가까운 쪽→먼 쪽. 모두 관측 자세 화면 안에 있어야 함 |
| `objects` | 자세 비율, 자세별 외형 치수(기대 박스용), 회전 주기(`angle_mod`, 0 이면 각도 없음) |
| `scene_mix` | 세션당 장면 수: background 1, single(물체 종류마다 1개씩), pair(정상+불량 쌍), mixed, defect_only, crowded |
| `focus`, `focus_both` | 배경이 아닌 모든 장면에 `focus` 목록의 물체를 하나 이상 넣는다(단독 장면도 이 목록에서만). `focus_both` 확률로 나머지 focus 물체도 넣는다. 보충 촬영용 |
| `tall_far_prob` | 키 큰 물체(60 mm 이상)를 B·C 행에 둘 확률 (기본 0.75) |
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
