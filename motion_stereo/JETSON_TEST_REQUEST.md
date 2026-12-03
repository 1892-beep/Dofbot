# 작업 요청: motion_stereo 실물 테스트 (Jetson Nano + DOFBOT)

> 이 폴더(`motion_stereo/`)는 합성 장면으로 기하 검증을 마친 모션 스테레오 모듈이다.
> 실물 카메라·마커·팔로 **정면 한 방향, 한 쌍**의 스테레오 품질을 확인하는 것이 이번 목표다.
> 보정값(`BASE_IN_MAT`, `CORR_R` 등)과 `calib/` 아래 파일은 **수정하지 말 것**. 읽기만 한다.

## 0. 전제 (보정 문서 `DOFBOT_마커_터치_보정_정리.md` 기준)

- 관측 자세 `LOOK = [90, 130, 38, -39, 90]`, 손목 카메라 640×480
- 매트 좌표계: 원점 = 베이스 중심, +X 오른쪽, +Y 로봇 정면, mm. 마커 `DICT_4X4_50`, 40mm, ID 0~21, 여백 7mm
- 마커 좌표(인쇄 배율 반영) `calib/aruco_mat_layout.json`, 렌즈 보정은 체커보드 결과, extrinsics는 `calib/extrinsics.yaml`
- LOOK에서 카메라 위치 (1, 48, 247)mm, 보이는 마커 12, 13, 18, 19 (X ±80, Y 170~280 구간)
- **Jetson OpenCV에는 `cv2.aruco`가 없다** → `calib_all.py` 내장 검출기를 쓴다
- 구버전 numpy (`rcond=None` 불가) — 모듈은 이미 `rcond=-1`로 되어 있음
- 구동은 `write6`, 45°/s 이하, `hardware.lock`, 경유점 각도 확인(8° 초과 시 정지) 규칙을 따른다

## 1. 두 자세 사이의 이동 방식 — 중요

합성 테스트에서 확인된 조건: **두 프레임 사이 카메라 이동은 시선(광축)과 수직이어야 하고, 회전은 작아야 한다.**

| 이동 방식 | 결과 | 비고 |
|---|---|---|
| 테이블 기준 수직으로 60mm | 사용 불가 | 시선이 45° 아래라 이동의 절반이 광축 방향 → 정류 붕괴 |
| 1번 관절 ±12° 회전 | **이 로봇에서는 사용 불가** | LOOK에서 카메라가 베이스 축에서 48mm뿐이라 베이스라인 20mm, 회전만 큼 |
| **카메라 방향 유지 + 좌우(X) ±30mm 평행이동** | 가장 좋음 (확대율 1.0x) | IK로 TCP를 X 방향으로 옮기되 자세(pitch/yaw) 유지 |

→ **자세 A = LOOK에서 TCP를 X −30mm, 자세 B = X +30mm**, 그리퍼 자세는 동일하게.
`dofbot_arm.py`의 IK로 (x−30, y, z, 같은 pitch) / (x+30, y, z, 같은 pitch)를 풀어 `write6`으로 보낸다.
베이스라인 60mm. 50~80mm 사이면 된다. 두 자세 모두에서 마커가 **4개 이상** 보여야 한다 (1번 관절이 조금 돌아가는 건 괜찮음).

## 2. 해야 할 일 (순서대로)

### 2-1. 검출기·파일 연결 (코드 작성, 팔 안 움직임)
1. `calib_all.py`의 내장 ArUco 검출기를 `motion_stereo.set_marker_detector(fn)` 규약에 맞게 감싼다.
   `fn(gray) -> (corners, ids)`, corners 각 원소 (4,2) **TL,TR,BR,BL 순서**, ids 정수 리스트.
   코너 순서가 cv2.aruco와 다르면 여기서 맞출 것. 래퍼는 `motion_stereo/jetson_adapter.py` 같은 새 파일에 둔다.
2. `load_markers()`가 `calib/aruco_mat_layout.json`을 읽는지 확인. 형식이 다르면 `load_markers`에 분기를 하나 추가
   (마커 코너 TL,TR,BR,BL을 매트 좌표 mm로 주면 됨. **배율 보정된 좌표**를 쓸 것).
3. `load_calib()`가 렌즈 보정 파일(K, dist)을 읽는지 확인. 형식이 다르면 분기 추가.

### 2-2. 자세 추정 단독 검증 (팔 안 움직임, LOOK 자세 사진 1장)
```bash
python3 motion_stereo.py capture --cam 0 --out look.jpg
python3 - <<'EOF'
import cv2, motion_stereo as ms, jetson_adapter   # adapter 가 set_marker_detector 호출
cam = ms.load_calib("…"); mm = ms.load_markers("calib/aruco_mat_layout.json")
pose, info = ms.estimate_pose_aruco(cv2.imread("look.jpg"), cam, mm)
print(info, pose.cam_center_in_table())
EOF
```
**기대값: 카메라 위치 ≈ (1, 48, 247)mm**, 재투영 오차 < 1px. `extrinsics.yaml`과 수 mm 안에서 맞아야 한다.
안 맞으면 코너 순서, 마커 좌표 배율, 마커 '위쪽 = +Y' 가정 중 하나가 틀린 것이다. 이게 맞기 전에는 다음 단계로 가지 말 것.

### 2-3. 한 쌍 촬영 (팔 움직임)
테이블 위에 **종이컵 1개(높이 ~95mm)와 상자 1개**를 X ±80, Y 170~280 범위 안에 둔다 (마커를 가리지 않게).
```
LOOK → A 자세(X −30mm) 이동 → 정지 0.5s → capture A.jpg
     → B 자세(X +30mm) 이동 → 정지 0.5s → capture B.jpg → LOOK 복귀
```
이동 스크립트는 `touch_test.py`의 구동 방식(write6, 속도, lock, 안전 검사)을 그대로 재사용한다. `--execute` 없이 경로만 출력하는 dry-run을 먼저.

### 2-4. 스테레오 실행
```bash
python3 motion_stereo.py pair A.jpg B.jpg --calib … --markers calib/aruco_mat_layout.json \
    --detector jetson_adapter:detect --out out_pair --bounds -150 150 120 320 --zmin 120 --zmax 500
```
`out_pair/`에 `disparity.png`, `height_map.png`, `rect_ref.png`, `rect_oth.png`, `height_map.npy`가 생긴다.

### 2-5. 보고할 것
1. 2-2의 카메라 위치와 extrinsics 비교 (mm 차이)
2. `pair` 출력: baseline, zoom, valid %, 시차 범위
3. 높이 맵에서 **종이컵 영역 높이 / 상자 영역 높이 / 빈 테이블 높이** (mm). 기대: 컵 90~100, 상자 실측±10, 테이블 ±5
4. `rect_ref.png`와 `rect_oth.png`를 나란히 놓고 같은 물체가 **같은 가로줄(수평 베이스라인)** 에 있는지 — 정류가 맞는지 눈으로 확인
5. 실행 시간 (ArUco, SGBM 각각)
6. 막힌 곳과 원인

## 3. 하지 말 것
- `calib/` 아래 보정값·레이아웃·extrinsics 수정
- `LOOK` 자세 변경 (바꾸면 extrinsics를 다시 해야 함)
- 속도 45°/s 초과, `hardware.lock` 없이 구동
- 결과가 나쁘다고 SGBM 파라미터를 먼저 만지는 것 — 먼저 2-2(자세)와 정류(2-5의 4번)부터 확인

## 4. 참고: 모듈 구조
- `estimate_pose_aruco` → `Pose`(table→cam). `cam_center_in_table()`로 카메라 위치
- `stereo_pair(imgA, imgB, cam, poseA, poseB)` → 정류·SGBM·점군(테이블 좌표). 베이스라인 방향(수평/수직)과 기준 카메라는 자동
- `build_height_map(points)` → 5mm 격자 높이 맵, `obstacle_mask(10mm)`
- `fit_mono_to_metric(mono_disp, stereo_depth)` → 단안 깊이 스케일 피팅 (이번 테스트에서는 안 씀)
- `refine_relative_pose` → 호모그래피 정밀화. 마커 4개 이상 보이면 불필요 (`--refine`은 기본 꺼짐)
