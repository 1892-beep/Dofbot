# motion_stereo — DOFBOT eye-in-hand 모션 스테레오 3D 장애물 맵

팔에 달린 카메라를 두 자세로 움직여 찍은 두 장 + ArUco 자세로 테이블 좌표계 높이 맵을 만든다.
합성 장면(정답 깊이를 아는 가상 테이블)으로 기하 계산이 검증된 상태이며, 실물 테스트는 아직이다.

## 파일
| 파일 | 역할 |
|---|---|
| `JETSON_TEST_REQUEST.md` | **Jetson 쪽 Claude Code에 건넬 실물 테스트 작업 지시** |
| `motion_stereo.py` | 실물용 모듈 + CLI (`capture`, `pair`). Python 3.6 / cv2.aruco 없는 Jetson 환경 호환 |
| `synth_scene.py` | 검증용 합성 장면 렌더러 (테이블+모눈+ArUco 6개, 종이컵, 상자) |
| `test_motion_stereo.py` | 카메라 이동 방식 3가지 × 자세 소스 4가지 비교, 결과 PNG 저장 |
| `result_*.png` | 테스트 결과 그림 |

합성 테스트 실행: `python3 test_motion_stereo.py` (OpenCV ≥ 4.7 with aruco, numpy, matplotlib — PC에서)
Jetson 에서는 `motion_stereo.py` 만 필요. cv2.aruco 가 없으면 `set_marker_detector()` 로 calib_all.py 검출기를 등록.

## 합성 테스트 결과 요약 (640×480, f=500px, 베이스라인 ≈ 55~60mm, 거리 ≈ 300mm)

### 1. 카메라를 어느 방향으로 움직이느냐가 결정적
| 이동 방식 | 베이스라인–광축 각도 | 결과 |
|---|---|---|
| 테이블 기준 **수직으로** 60mm 내림 (당초 계획) | 39° | **사용 불가.** 정류 확대율 4.3x, 영상 대부분 잘림 |
| 카메라 영상 **아래 방향(광축과 수직)**으로 60mm | 90° | 높이 오차 중앙값 1.6mm, 컵 95.1mm(정답 95), 상자 60.9mm(정답 60) |
| **카메라 방향 유지 + 좌우(X) 60mm 평행이동** | 90° | 확대율 0.99x, 테이블 0.3mm, 컵 95.2 / 상자 56~60 — **실물 권장** |
| 1번 관절 ±12° 회전 (카메라가 축에서 멀 때) | 82° | 높이 오차 2.0mm — 단, 카메라가 베이스 축에서 ≥130mm 떨어져 있을 때만 |
| 1번 관절 회전 (실제 LOOK: 카메라가 축에서 48mm) | — | **사용 불가.** ±12°에 베이스라인 20mm, 각도를 키우면 회전만 커져 정류 붕괴 |

카메라가 45° 아래를 볼 때 "위아래"로 움직이면 이동량의 절반이 시선 방향이라 스테레오 기하가 무너진다.
→ **두 프레임 사이 이동은 시선과 수직이고 회전은 작아야 한다.** 실제 DOFBOT LOOK 자세에서는
카메라가 베이스 축 바로 위에 있어 1번 관절 회전이 소용없으므로, **IK로 TCP를 X ±30mm 평행이동**하는 방식을 쓴다.

수평 시점 + 수직 이동도 기하적으로는 이상적이지만(확대율 1.0x), 테이블의 마커가 거의 edge-on이 되어
10° 기울기에서는 마커가 하나도 안 잡히고, 0°에서도 멀리 2개만 잡혀 자세 오차 0.7°/6mm. 가림도 심하다.
수직 이동을 꼭 쓰려면 기울기 20° 이하 + 뒤쪽 수직 판에 마커.

### 2. 자세는 FK가 아니라 ArUco로
| 자세 소스 | 높이 오차 중앙값 | 장애물 IoU |
|---|---|---|
| 정답 자세 | 2.2mm | — |
| ArUco (마커 5~6개 보임) | 2.0mm | 0.50 |
| ArUco (마커 3개만 보임) | 4.7~10mm | 0.36 |
| FK (서보 오차 1.5° 가정) | 100mm 이상 | 0.04 |

- 서보 1.5° 오차면 스테레오가 완전히 무너진다. **FK만으로는 불가.**
- 마커 수가 핵심: 4개 → 6개로 늘리자 회전 시에도 5개가 보여 오차가 절반 이하로 줄었다.
- 호모그래피 기반 정밀화(`refine_relative_pose`)는 마커가 3개뿐일 때 4.7→2.3mm로 도움이 되지만,
  마커가 충분하면 효과가 없거나 약간 손해. **마커를 늘리는 게 우선**, 정밀화는 선택.
- Essential matrix 정밀화는 테이블 평면 장면에서 퇴화해 오히려 악화 → 사용하지 않음.

### 3. 무늬 없는 물체는 스테레오로 안 잡힘
흰 컵/단색 상자: 컵은 윤곽 덕에 잡히지만(94mm) 상자는 실패(6mm). 이 구멍을 Depth Anything 으로 메우는 게 설계대로 필요하다.
`fit_mono_to_metric` 으로 스테레오 점에 스케일 피팅 시 커버리지 61% → 89% (가짜 단안 입력 기준).

### 4. 처리 시간 (이 PC CPU 기준, Nano 는 3~5배 느릴 것으로 예상)
ArUco 5~7ms/장, SGBM 640×480 약 70~90ms, 정밀화 130ms.

## 실물에 적용할 때 (자세한 절차는 JETSON_TEST_REQUEST.md)
1. **마커**: 보정 매트 v2의 22개 마커(40mm, 여백 7mm)를 그대로 사용. 두 자세 모두에서 **4개 이상** 보여야 함.
   합성 테스트에서 마커 3개 → 4.7~10mm, 5~6개 → 2mm 였다.
2. **캘리브레이션**: `load_calib()`는 npz/json/yaml, 키 `K|camera_matrix|mtx`, `dist|dist_coeffs` 를 읽는다.
3. **마커 맵**: `load_markers()`는 네 가지 형식 지원(docstring). `aruco_mat_layout.json`의 **배율 보정된** 좌표를 쓴다.
4. **촬영**: `capture` 명령이 V4L2 버퍼를 비우고 최신 프레임을 저장. 팔 정지 후 0.5초 뒤 실행.
5. **거리 범위**: `--zmin 120 --zmax 500` (LOOK 카메라 높이 247mm 기준).

```
python3 motion_stereo.py capture --cam 0 --out A.jpg
python3 motion_stereo.py pair A.jpg B.jpg --calib <렌즈보정> --markers calib/aruco_mat_layout.json \
    --detector jetson_adapter:detect --out out/ --bounds -150 150 120 320
```
출력: `disparity.png`, `height_map.png`, `rect_ref.png`/`rect_oth.png`(정류 확인용), `points_table.npy`, `height_map.npy`.

## 스캔 합치기 (2026-12-04)
`stereo_capture.py --scan` 으로 찍은 `out_pair/scan/c*/` 를 `--merge-only out_pair` 로 다시 계산해 합친다. 옵션:
- `--axis-fit` (권장): `fit_scan_axis.py` 로 스캔의 모든 영상(10장) 마커를 한꺼번에 써서 1번 축 위치·관측 자세·영상별 회전각을 함께 맞추고, 그 자세(`scan/c*/poses_fit.json`)로 쌍을 계산한다. 쌍마다 따로 7자유도로 맞추면 마커가 적은 쪽(+ 쪽, 매트 왼쪽)에서 상대 기하가 흔들려 정류 행이 어긋나고 테이블이 두 층(0 / -30 mm)으로 갈라져 c+35 가 제외됐다. 2026-12-04 00:50 스캔: 왼쪽(X<-100) 관측 셀 11 → 43 %, 테이블 RMS 10.5 → 5.3 mm, 다섯 쌍 모두 합침. `fit_scan_axis.py DIR --free-tilt` 는 축 기울기까지 맞춘다(점 8 % 증가, RMS 6.2 mm).
- `--fill-bad`: 평탄 기준(`MERGE_MIN_FLAT`)에 걸린 쌍을 버리지 않고 테이블 층(|z|<10 mm) 점만 좋은 쌍이 못 본 셀에 보충한다. 같은 스캔에서 왼쪽 관측 셀 11 → 18 %. `--axis-fit` 이 되면 걸리는 쌍이 없어 효과가 없다.

## 아직 안 된 것
- 실물 카메라 영상으로 검증 (노출·흔들림·렌즈 왜곡 실측)
- 세 방향 스캔 병합은 `merge_height_maps` 로 가능하지만 테스트는 한 쌍만
- Depth Anything 실제 출력과의 융합 (현재는 가짜 단안 입력으로 피팅 함수만 검증)
- l2_sort_v2 와 연결한 자동 촬영 시퀀스
