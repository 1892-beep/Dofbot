# -*- coding: utf-8 -*-
"""YOLOv5n 초기 모델 실물 확인 2단계 - 보이는 물체를 하나씩 검출해서 집고 상자에 놓는다 (L2 분류)

정상 6종을 모두 다룬다. 한 번에 하나만 집고, 상자에 놓고 관측 자세로 돌아온 뒤 다시 검출한다.
순서: 키 큰 물체(비타500, 종이컵) 먼저. 비타500·종이컵은 오른쪽 상자, 나머지는 왼쪽 상자.

기본 실행은 계획만 출력한다 (팔을 움직이지 않음). --execute 가 있어야 움직이고,
움직이기 전에 터미널에서 MOVE 를 입력해야 한다.

구동은 servo_ui 와 같은 방식이다 (servo_ui/servo_worker.ServoWorker 를 화면 없이 그대로 사용).
  - hardware.lock 으로 단독 점유, 연결 때 1~6번을 읽어 위치를 모르는 관절은 움직이지 않음
  - 한 번에 한 관절만, 속도 상한 30°/s (기본 20), 각도·시간 int, 읽은 직후 같은 서보 쓰기 방지(더미 읽기)
  - 명령하지 않은 관절이 5° 넘게 바뀌거나 움직이는 관절이 예상과 20° 넘게 다르면 경고·정지 (이후 명령 안 보냄)
이 스크립트가 더하는 것
  - 경유점: 반지름·방향각으로 보간한 짧은 구간 + 이전 경유점에 가까운 기울기로 푼 IK (관절이 튀지 않게)
  - 경유점마다 바뀌는 관절을 '어떤 순서로 하나씩 움직이면 그리퍼 끝이 가장 덜 내려가는지' 기구학으로 골라 그 순서로 보냄
  - 계획 단계에서 그 순서로 움직이는 동안 끝이 작업대에 가까워지지 않는지 검사, 실패하면 실행 거부
  - 시작 자세가 관측 자세가 아니면 거부, 관절마다 도착 확인 (그리퍼 닫기는 물체에 막히므로 제외)
  - 내려가기 직전(손목 방향 확인)과 들어올리기 직전(파지 확인)에 Enter 를 기다린다

좌표 변환은 calib_bridge(렌즈 왜곡 + 높이 보정), 기구학·처짐 보정은 이 폴더의 dofbot_arm / dofbot_kin 을 그대로 쓴다.

실행 (Jetson 모니터 단말 또는 SSH, servo_ui 는 닫는다 - 같은 hardware.lock 사용)
  --execute 면 먼저 1~6번을 읽고 관측 자세가 아니면 MOVE 입력 후 관측 자세로 간 다음 검출한다
  cd ~/src/calib/homography
  python3 pick_yolo.py                                   # 계획만 (정상 6종 중 먼저 옮길 것 하나)
  python3 pick_yolo.py --execute                         # 보이는 물체를 차례로 모두 옮김 (물체마다 Enter)
  python3 pick_yolo.py --execute --no-pause              # 시연: 시작 때 MOVE 한 번만 묻고 끝까지
  python3 pick_yolo.py --classes paper_cup wood_cube    # 대상 종류 지정
  python3 pick_yolo.py --execute --smooth               # 경유점마다 관절을 함께 보내 부드럽게 (아래 설명)
  python3 pick_yolo.py --execute --dy 15                # 모든 물체의 집는 점을 매트 정면 쪽으로 15 mm
  python3 pick_yolo.py --execute --learned learned_policy.json   # 시뮬레이션 학습 정책(z·서보6·속도 변화량) 적용
"""
from __future__ import print_function
import argparse
import itertools
import math
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.expanduser("~/src/final_20261119_82tlth"))
sys.path.insert(1, os.path.expanduser("~/src/servo_ui"))
import vision                                   # noqa: E402
from contract import DEFECT_BASE as CONTRACT_DEFECT_BASE   # noqa: E402
sys.path.insert(2, os.path.expanduser("~/src/dataset_v2"))
import cap_check                                # noqa: E402  (병 뚜껑 유무 색 판정)
import dofbot_arm as arm                        # noqa: E402
import dofbot_kin as K                          # noqa: E402
from calib_bridge import pix2base, base_to_mat, camera_base  # noqa: E402

# 물체별 값.  h = 물체 높이(mm, 좌표 높이 보정),  z = 잡는 높이(쥐는 면 가운데, mm. 끝단은 GRASP_BACK 만큼 더 아래),  close = 서보6 닫힘 각도
#   close 는 팀 contract.CLOSE (교체한 6번 서보 기준) 값.  z 는 처음엔 높게 시작해서 줄일 것
#   roll = 손목 회전(deg, 서보5 = 90 + roll),  safe = 수평 이동 높이,  drop = 놓는 높이 (모두 쥐는 면 가운데 기준 mm)
#   off  = 집는 점 보정 (매트 좌표 X 오른쪽, Y 정면, mm). 실물에서 그리퍼가 못 미치는 만큼 더한다. --dx/--dy 로 전체에 더할 수도 있음
#   safe 는 들고 있는 물체 바닥이 작업대 위 물체·상자 벽(40 mm)보다 높게: 물체가 그리퍼 끝 아래로 매달린 길이를 더한다
OBJ = {
    # 실측 치수 (2026-12-04 사용자 제공): 원목 큐브 30 (정육면체로 봄), 지우개 60 x 19.5 x 11, 탁구공 Ø39, 건전지 몸체 Ø14 x 48 + 극 1,
    #   비타500 높이 140 바닥 Ø53 몸통 높이 78 병목 높이 47 병목 최소 둘레 80(Ø25.5) 뚜껑 Ø28, 종이컵 바닥 Ø51 윗면 Ø72 높이 71.
    #   ref="box": 방향이 있는 상자 모델(L x W x h, 박스 네 변으로 가운데와 yaw 를 맞춤). ref="fit" + profile: 회전 대칭 실측 단면.
    #   wood_cube 실제 팔 보정 (2026-12-07 실측, 가까운 줄): 15 mm 더 뻗고 20 mm 더 아래(쥐는 면 가운데 z 18 → -2, 끝 -12)에서 잡아야 함.
    #   실물 끝이 모델보다 약 20 mm 높게 오는 것이라 모델 높이로는 바닥 아래가 되므로 floor_mm 로 그 물체를 계획할 때만 바닥 검사 하한을 낮춘다
    #   (floor_push). 병·컵도 같은 방향(아래)이라 본래는 dofbot_arm.CORR_Z 를 다시 맞춰야 하며, 터치 시험을 다시 하면 이 값들을 공통 보정으로 옮긴다.
    #   2차 실측: 가까운 줄(r 195)에서는 15 mm 덜 뻗어야 함 → dr_by_r=[[195,0],[265,15]] (먼 줄 +15 유지).
    #   2026-12-08 손목 270°(roll 180)로 바꾼 뒤 그리퍼가 바닥을 밀어, 뒤집어 잡는 작은 물체 네 가지(큐브·건전지·지우개·탁구공) 모두 집는 높이를 10 mm 올림(z_by_r/dz_by_r +10). 따로 보정 예정. 2차: 먼 줄(r 265)의 큐브·정상 탁구공은 10 mm 더 위(큐브 18, 공 0).
    "wood_cube":     dict(h=30, z=18, close=139, box="left", roll=0, safe=80, drop=95, ref="box", L=30.0, W=30.0,
                          dr_by_r=[[195.0, 0.0], [265.0, 15.0]], z_by_r=[[195.0, 8.0], [265.0, 18.0]], floor_mm=-15.0),
    # 건전지 (AA Ø14, 몸체 48 + 극 1): **세워 둔다** (2026-12-04 실물 영상·스테레오 높이 48). 세운 원기둥 단면으로 맞춘다.
    #   2026-12-04 한때 누운 모델(ref="lying", 아래 fit_lying)로 뒀다가 실물이 세워져 있어 되돌렸다. 눕혀 쓰려면 ref="lying", r=7, len=49 로.
    #   battery·eraser: 큐브와 같은 실제 팔 보정 (2026-12-07 사용자 지정) - 15 mm 더 뻗고 20 mm 더 아래, floor_mm -15.
    "battery":       dict(h=49, z=24, close=168, box="left", roll=0, safe=80, drop=95, ref="fit", r=7.0, r_top=2.5,
                          profile=[(0, 7.0), (48, 7.0), (48, 2.5), (49, 2.5)],
                          #   건전지 실측(2026-12-07, +15 상태에서 덜 뻗어야 한 양): P1 15, P2 14, P3 12, P4 15, P5 10, P6 13 → 순 보정 0~+5, 평균 +2
                          #   → 반경 보정 0 (왼쪽 열이 가운데·오른쪽보다 2~5 mm 더 당겨야 하는 경향은 집게가 가운데로 모아 주는 범위 안이라 두지 않음)
                          dr_by_r=[[195.0, 5.0], [265.0, 15.0]], z_by_r=[[195.0, 14.0], [265.0, 14.0]], floor_mm=-15.0),   # 12-08 실물: 두 줄 모두 5 mm 더 뻗음
    #   eraser 실측(2026-12-07): 1번 축 쪽으로 20 mm 더 가까이 → +15 → -5 (두 줄 모두).
    "eraser":        dict(h=11, z=15, close=168, box="left", roll=0, safe=80, drop=95, ref="box", L=60.0, W=19.5,
                          dr_by_r=[[195.0, -5.0], [265.0, -5.0]], z_by_r=[[195.0, 5.0], [265.0, 5.0]], floor_mm=-15.0),
    #   pingpong_ball 실제 팔 보정 (2026-12-07): 반경 +15(가까운 줄·먼 줄 모두. 가까운 줄 0 으로 두니 잡히지 않아 +15 로 되돌림), 20 mm 아래
    #   (dz_by_r = 집는 높이에 더하는 값이라 찌그러진 공의 z 15 도 같이 내려감), floor_mm -15.
    "pingpong_ball": dict(h=39, z=20, close=122, box="left", roll=0, safe=80, drop=95, ref="fit", r=19.5, r_top=19.5,
                          profile=[(z, math.sqrt(max(0.0, 19.5 ** 2 - (z - 19.5) ** 2))) for z in range(0, 40, 3)] + [(39, 0.0)],
                          #   3차 실측: 가까운 줄은 10 mm 더 로봇 쪽·5 mm 더 아래 (+5, -25). 먼 줄은 P5·P6 적절해 유지(P4 만 어긋남 = 왼쪽 열 경향).
                          dr_by_r=[[195.0, 5.0], [265.0, 15.0]], dz_by_r=[[195.0, -15.0], [265.0, 0.0]], floor_mm=-15.0),
    # 비타500 (141 mm, 103 g): 병목(Ø26, 뚜껑 턱 바로 아래)을 잡는다. 몸통(Ø45)은 고무 패드와 곡면의 접촉이 작아 불안정했음 (2026-11-23).
    #   z 112 = 그리퍼 끝 높이. 쥐는 면 가운데가 끝에서 5 mm 위라 약 117 mm, 뚜껑 턱(약 125 mm) 아래 목에 걸린다
    #   close 156 = contract 의 목 150 보다 6° 더 (약 3 mm 더 조임, 더 세게). 병이 끝 아래로 112 mm 매달리므로 이동 높이 185(미끄러짐 15 mm 여유), 놓기 160
    #   닿는 범위: 1번 축에서 165~290 mm (z 112~165 전 구간). 몸통으로 되돌리려면 z=60, close=113, safe=120, drop=110
    #   off (0, 18): 실측 2026-11-23 - 매트 (26, 215) 에 둔 병목을 잡을 때 정면으로 18 mm 못 미침 (원인 미확정, 아래 설명)
    #   profile: 실측 단면 [(높이, 반지름)] - 몸통 Ø43 (둘레 136) 을 78 까지, 어깨 78~93, 목 Ø25.5, 뚜껑 Ø28 (높이 125~140). 실측 2026-12-04.
    #   반듯한 원기둥(r 22.5 x 141)은 가까운 병에서 병목 부분이 실물보다 넓어 박스 좌우가 20~25 px 씩 어긋났다 (실제 영상).
    #   reach (2026-12-07 실물, grasp_tune 로 마커 18·19 의 병목 측정, 잠정): off 18 을 더한 자리가 먼 줄(r≈280)에서 병목보다 15~18 mm **더 뻗었다**
    #   (가까운 자리 (26,215) 에서 맞춘 off 18 이 먼 줄에서는 과함). 실제 팔일 때만(grasp_point, ARM_CORR) 반경을 r0 밖에서 k 배만큼 덜 뻗는다:
    #   첫 값 -0.33(r 280 에서 -21)은 8 mm 과하게 당겨져 -0.21(r 280 에서 -13)로 조정(2026-12-07 2차 실측).
    #   3차 실측(가까운 줄 P1~P3, r≈195): 18 mm 뒤쪽(로봇 쪽)·15 mm 아래를 잡아야 함 → off 를 0 으로, 먼 줄에서 맞던 +5 는 reach +0.08 로,
    #   집는 높이는 z_by_r 로 거리에 따라 97(r 195) ~ 112(r 265, 먼 줄 실측 자리) 보간 (실제 팔일 때만, spec_for).
    #   4차 실측: 가까운 줄에서 10 mm 더 뒤 → 반경 보정을 dr_by_r=[[195,-10],[265,+5]] 로 (거리 보간, reach 계수 대신). 1번 축 방향각은 양쪽 병 모두 병 중심보다 안쪽(회전이 모자람)으로 2~3° → 방향각을 1.22 배(11° 에서 +2.5°).
    #   큐브(낮은 집기) 측정이 모이면 dofbot_arm.CORR_R 같은 공통 보정으로 옮길 것.
    "vita500":       dict(h=140, z=112, close=156, box="right", roll=0, safe=185, drop=160, ref="fit", r=21.5, r_top=14.0,
                          off=(0, 0), dr_by_r=[[195.0, -10.0], [265.0, -5.0]], theta_gain=0.22, z_by_r=[[195.0, 97.0], [265.0, 112.0]],
                          profile=[(0, 21.5), (78, 21.5), (93, 12.75), (125, 12.75), (125, 14.0), (140, 14.0)]),
    # 종이컵 (데모): 컵 중심에서 로봇 쪽으로 rim_r 만큼 간 윗테두리 벽을 손가락 하나는 안, 하나는 밖으로 집는다
    #   (림 Ø70 은 집게 최대 간격보다 넓음).  팀 contract 의 rim180: 서보5 180 (손가락이 팔 방향으로 닫힘), 서보6 180
    #   z 60 = 그리퍼 끝이 림(71 mm)보다 11 mm 아래 -> 쥐는 면이 벽 윗부분에 걸림.  컵이 끝 아래로 약 60 mm 매달리므로 safe 135
    #   paper_cup 실제 팔 보정 (2026-12-07 실측): 먼 줄(r≈265)에서 15 mm 더 뻗고 10 mm 더 아래(z 50)에서 잡는다(dr_by_r, z_by_r, 가까운 줄은 그대로).
    #   approach_vertical: 손목을 돌려(roll 90) 집을 때 기울어진 아래쪽 손가락이 컵을 밀지 않게, 내려가기 구간은 경유점마다 가장 수직에 가까운 기울기를 고른다.
    "paper_cup":     dict(h=71, z=60, close=180, box="right", roll=90, safe=135, drop=120, rim_r=36, ref="fit", r=25.5, r_top=36,
                          #   2차 실측(2026-12-07)에서 40 mm 아래(20/10)로 내렸다가 수직 접근과 겹쳐 너무 깊이 물려 60/50 으로 되돌림(재측정 예정). floor_mm 은 둔다
                          dr_by_r=[[195.0, 0.0], [265.0, 15.0]], z_by_r=[[195.0, 60.0], [265.0, 50.0]], floor_mm=-15.0, approach_vertical=True),
}
BOX = {"right": (45, -215), "left": (45, 215), "center": None}   # 강의 좌표 (x 정면, y 왼쪽) mm. center(불량 상자) 는 아직 미측정 → None 이면 그 물체는 건너뜀
# 불량 5종 (11클래스 모델): 집기 방식은 같은 품목의 정상 값을 그대로 쓰고 상자만 DEFECT_BOX 로 보낸다.
#   뚜껑 없는 병은 뚜껑 턱이 없어 병목 나사산에 걸리고, 찌그러진 컵은 림이 일정하지 않아 집기가 불안정할 수 있다 (실물 미시험).
DEFECT_BOX = "center"
CAP_EDGE_PX = 3        # (이전 규칙) 병 박스 윗변이 화면 위에서 이 픽셀 안이면 뚜껑 판정 보류. 지금은 cap_check.EDGE_PX 가 대신한다
for _d, _b in sorted(CONTRACT_DEFECT_BASE.items()):
    OBJ[_d] = dict(OBJ[_b], box=DEFECT_BOX)
# 찌그러진 탁구공은 2026-12-07 실측에서 가까운 줄 반경 보정 0 / 먼 줄 +15 가 맞았다 (정상 공은 가까운 줄 +15). 높이 보정(-20)은 같다.
OBJ["defect_dent"]["dr_by_r"] = [[195.0, 0.0], [265.0, 15.0]]
OBJ["defect_dent"]["dz_by_r"] = [[195.0, -10.0], [265.0, -10.0]]       # 정상 공과 분리(-20 이 적절했음). 2026-12-08 손목 270° 로 바꾼 뒤 다른 작은 물체와 같이 10 mm 올림
BOX_SLOTS = [(0, 0), (30, 0), (-30, 0), (0, 25), (30, 25), (-30, 25)]   # 같은 상자에 여러 개 놓을 때 자리 (x, y 오프셋)
PRIORITY = ["vita500", "defect_cap", "defect_label", "paper_cup", "defect_crush", "pingpong_ball", "defect_dent",
            "wood_cube", "defect_stain", "eraser", "battery"]   # 키 큰 물체 먼저 (들고 지나갈 때 걸림 방지). 불량은 같은 품목 뒤
OFFSET = [0.0, 0.0]    # --dx/--dy: 모든 물체의 집는 점에 더하는 매트 좌표 보정 (mm)
for _n, _s in OBJ.items():
    _s["name"] = _n
    _s.setdefault("speed", 1.0)          # 관절 속도 배율 (학습 정책이 바꿀 수 있음)

DEG_PER_MM = 1.8       # 조임 1 mm 당 서보6 각도 (contract 폭-각도 관계: 40 mm 122도, 30 mm 139도)


def apply_learned(path):
    """시뮬레이션 학습 정책(sim_learn.py 의 learned_policy.json)을 실물 값에 반영.
    시뮬레이션 규칙값 대비 변화량만 옮긴다: z += dz,  close += 조임 변화 x 1.8도,  speed = 학습 속도 / 규칙 속도.
    (시뮬레이션과 실물의 절대값 기준이 달라 - 시뮬 z 는 패드 중심, 실물 z 는 그리퍼 끝 - 차이만 적용)"""
    import json
    with open(path, encoding="utf-8") as f:
        pol = json.load(f)
    rows = []
    for name, r in pol.items():
        if name not in OBJ or "policy" not in r:
            continue
        p, rule = r["policy"], r["rule"]
        dz = p["z"] - rule["z"]
        dclose = int(round((p["squeeze"] - rule["squeeze"]) * DEG_PER_MM))
        spd = p["speed"] / rule["speed"] if rule.get("speed") else 1.0
        o = OBJ[name]
        before = (o["z"], o["close"], o["speed"])
        o["z"] = round(o["z"] + dz, 1)
        o["close"] = int(min(180, max(0, o["close"] + dclose)))
        o["speed"] = round(min(1.5, max(0.3, spd)), 2)
        rows.append((name, before, (o["z"], o["close"], o["speed"]), r.get("rule_rate"), r.get("sim_rate")))
    print("학습 정책 적용 (%s):" % path)
    print("  %-14s %-22s %-22s %s" % ("물체", "규칙 (z, 서보6, 속도)", "학습 (z, 서보6, 속도)", "시뮬 성공률 규칙->학습"))
    for name, b, a, rr, sr in rows:
        print("  %-14s %-22s %-22s %s" % (name, "%.1f, %d, x%.2f" % b, "%.1f, %d, x%.2f" % a,
                                        "" if rr is None else "%.0f%% -> %.0f%%" % (rr * 100, sr * 100)))
    return [r[0] for r in rows]
GRIP_OPEN = 4          # 집게 열림 (demo/wood_cube_demo 의 열림 4°, 6번은 0~180 전 구간 걸림 없음 확인됨)
PREFER_VERTICAL = False  # True 인 동안 segment 가 경유점마다 가장 수직에 가까운 기울기를 고른다 (plan_path 의 내려가기, spec approach_vertical)
ARM_CORR = None        # 물체별 reach / theta_gain 보정 적용 여부. None = 실제 팔(Arm_Lib 연결)일 때만, True/False 로 강제 (가상 장면은 이상적인 팔이라 끈다)


def arm_corr_on():
    return bool(getattr(arm, "_arm", None) is not None) if ARM_CORR is None else bool(ARM_CORR)


def floor_push(spec):
    """spec 에 floor_mm 가 있고 실제 팔 보정이 켜져 있으면, 그 물체를 계획하는 동안 바닥 검사 하한(Z_FLOOR, 작업 영역 z)을 그 값으로 낮춘다.
    반환: floor_pop 에 넘길 토큰 (없으면 None). 실물 끝이 모델보다 높게 오는 물체(큐브)용."""
    global Z_FLOOR
    f = (spec or {}).get("floor_mm")
    if f is None or not arm_corr_on():
        return None
    saved = (Z_FLOOR, tuple(arm.WORKSPACE["z"]))
    Z_FLOOR = float(f)
    arm.WORKSPACE["z"] = (float(f), arm.WORKSPACE["z"][1])
    return saved


def floor_pop(saved):
    global Z_FLOOR
    if saved is None:
        return
    Z_FLOOR, z = saved
    arm.WORKSPACE["z"] = tuple(z)


def interp_by_r(tab, r):
    """[[r, v], ...] 표를 1번 축 거리 r 로 선형 보간. 범위 밖은 끝값."""
    pts = sorted((float(a), float(b)) for a, b in tab)
    if r <= pts[0][0]:
        return pts[0][1]
    if r >= pts[-1][0]:
        return pts[-1][1]
    for (r0, v0), (r1, v1) in zip(pts, pts[1:]):
        if r0 <= r <= r1:
            return v0 + (v1 - v0) * (r - r0) / (r1 - r0)
    return pts[-1][1]


def spec_for(spec, x, y):
    """실제 팔 보정이 켜져 있고 spec 에 z_by_r([[r, z], ...], 절대 높이) 또는 dz_by_r([[r, dz], ...], 집는 높이에 더함) 이 있으면
    1번 축 거리 r 에 따라 집는 높이 z 를 보간한 spec 사본을 돌려준다. 아니면 spec 그대로."""
    tab, dtab = spec.get("z_by_r"), spec.get("dz_by_r")
    if not (tab or dtab) or not arm_corr_on():
        return spec
    r = math.hypot(x, y)
    z = interp_by_r(tab, r) if tab else float(spec["z"]) + interp_by_r(dtab, r)
    out = dict(spec)
    out["z"] = round(z, 1)
    # 집는 높이를 내린 만큼 이동 높이도 내린다 (물체가 그만큼 덜 매달리므로 바닥·상자 벽 위 여유는 같다. 하한: z + 벽 60 + 여유 15).
    # 높은 이동 높이는 먼 자리에서 팔을 한계 자세로 몰아 관절이 크게 흔들리므로(종이컵 safe 135, 2026-12-07) 필요 이상 올리지 않는다. 길 위 장애물은 plan_carry 가 다시 올린다
    dz = float(spec["z"]) - z
    if dz > 0 and spec.get("safe") is not None:
        out["safe"] = round(max(float(spec["safe"]) - dz, z + 75.0), 1)
        if spec.get("drop") is not None:
            out["drop"] = round(max(float(spec["drop"]) - dz, z + 5.0), 1)
    out["z_base"] = spec["z"]
    return out
JOINT_STEP = 8.0       # 관절 보간 경유점의 최대 관절 변화 (deg)
SEG_STEP = 8.0         # 직교 구간 경유점 간격 (mm)
SPEED = 20.0           # deg/s (servo_ui 기본 20, 상한 30)
ARRIVE_TOL = 4.0       # 관절 이동 뒤 읽은 각도와 목표 차이 허용 (deg)
Z_FLOOR = 5.0          # 이동 중 그리퍼 끝 최저 높이 (mm)
Z_DIP = 5.0            # 이동 중 시작·끝 높이보다 이만큼 넘게 내려가면 위험으로 표시
MOVE_TIMEOUT = 8.0     # 관절 하나 이동을 기다리는 최대 시간 (초, 이동 시간에 더함)
SMOOTH_TOL = 8.0       # --smooth: 경유점 뒤 읽은 각도와 목표 차이 허용 (deg). 이어서 움직이므로 조금 넉넉히
SMOOTH_MIN_MS = 250    # --smooth: 경유점 하나의 최소 이동 시간 (ms)
SMOOTH_SETTLE_S = 0.5  # --smooth: 집게를 닫은 뒤 기다리는 시간 (초)
SETTLE_S = 1.0         # 관측 자세 도착 후 검출 전 대기 (초)
LOOK_TOL = 5.0         # 시작 각도가 관측 자세와 이만큼 넘게 다르면 거부


# 쥐는 면 가운데가 그리퍼 끝단에서 그리퍼 축을 따라 안쪽(손목 쪽)으로 들어간 거리 (mm). 실측 10 (2026-12-01).
# 0 이면 전과 같이 목표 (x, y, z) 에 그리퍼 끝단을 보낸다.
# 값을 주면 목표에 '쥐는 면 가운데'가 오게 끝단을 축 방향으로 그만큼 더 보낸다: 그리퍼가 수직(기울기 180)이면 끝단이 그만큼 더 내려가고,
# 기울어 있으면 바깥쪽으로 GRASP_BACK x sin, 아래로 GRASP_BACK x cos 만큼 간다. 물체별 z·safe·drop 의 뜻이 '끝단 높이'에서
# '쥐는 면 가운데 높이'로 바뀌므로, 값을 바꾸면 물체별 z 를 다시 정해야 한다. 바닥 검사(tip_z)는 그대로 끝단 높이로 한다.
# 2026-12-05: 물체별 z·safe·drop 은 이 값(10) 기준의 '쥐는 면 가운데 높이'다. 끝단은 수직일 때 z - 10 에 온다.
GRASP_BACK = 10.0


# ------------------------------------------------------------------ 계획
ELBOW_PREF = None      # segment 가 고른 팔꿈치 방향(+1/-1)을 ik_fixed 가 먼저 시도하게 하는 임시 값 (sort_core.keep_fine 의 래퍼를 거치기 위해)


def _ik_target(x, y, z, pitch):
    """쥐는 면 가운데 (x, y, z) 와 기울기 → 처짐 보정까지 넣은 그리퍼 끝 명령 위치 (작업 영역 밖이면 None)"""
    if GRASP_BACK:
        r, a = math.hypot(x, y), math.radians(pitch)
        if r > 1e-6:
            k = GRASP_BACK * math.sin(a) / r
            x, y = x * (1.0 + k), y * (1.0 + k)
        z = z + GRASP_BACK * math.cos(a)
    xc, yc, zc = arm._corrected(x, y, z)
    for k, val in zip("xyz", (xc, yc, zc)):
        lo, hi = arm.WORKSPACE[k]
        if not (lo <= val <= hi):
            return None
    return xc, yc, zc


def ik_fixed(x, y, z, pitch, roll=0.0):
    """dofbot_arm 과 같은 처짐 보정·작업영역·여유로, 기울기 pitch 하나로 푼 서보 [s1..s5]. 안 되면 None.
    팔꿈치 방향은 ELBOW_PREF 가 있으면 그것부터, 없으면 +1 부터 본다."""
    t = _ik_target(x, y, z, pitch)
    if t is None:
        return None
    global _LAST_ELBOW
    xc, yc, zc = t
    pref = ELBOW_PREF if ELBOW_PREF in (1, -1) else _LAST_ELBOW
    order = (pref, -pref) if pref in (1, -1) else (+1, -1)              # 직전 해의 팔꿈치 방향을 먼저 (pitch_ramp 등 다른 호출에서도 뒤집히지 않게)
    for elbow in order:
        q = K.ik(xc, yc, zc, pitch, elbow, roll)
        if q is not None and K.in_limits(q, arm.MARGIN):
            _LAST_ELBOW = elbow
            s5f = [float(v) for v in K.q_to_servo(q + [float(roll)])][:5]
            _LAST_SOL[:] = s5f
            return [int(round(v)) for v in s5f]
    return None


_LAST_ELBOW = None     # ik_fixed 가 마지막으로 쓴 팔꿈치 방향
_LAST_SOL = []         # ik_fixed 의 마지막 해(반올림 전). segment 가 앞 구간의 끝 자세로 쓴다


def ik_options(x, y, z, pitch, roll=0.0):
    """같은 점·기울기에서 가능한 (팔꿈치 방향, 서보 5개) 목록 (반올림 전 소수). 경유점 사이의 연속성 판단용"""
    t = _ik_target(x, y, z, pitch)
    if t is None:
        return []
    xc, yc, zc = t
    out = []
    for elbow in (+1, -1):
        q = K.ik(xc, yc, zc, pitch, elbow, roll)
        if q is not None and K.in_limits(q, arm.MARGIN):
            out.append((elbow, [float(v) for v in K.q_to_servo(q + [float(roll)])][:5]))
    return out


def segment(p0, p1, step=None, pitch0=None, roll=0.0):
    """p0 -> p1 직선을 step mm 간격으로 나누어 IK 를 푼다. 기울기는 이전 경유점과 가장 가까운 값을 골라
    경유점마다 관절이 들쭉날쭉하지 않게 한다 (dofbot_arm.move_xyz 는 매번 수직부터 다시 찾아서 튈 수 있다).
    반환: (서보 목록, 마지막 기울기)"""
    # 위에서 보면 반지름·방향각으로 보간 (1번 축 회전을 따라 호를 그림 - 직선은 베이스 가까이 지나가 닿지 않을 수 있음)
    r0, r1 = math.hypot(p0[0], p0[1]), math.hypot(p1[0], p1[1])
    a0, a1 = math.atan2(p0[1], p0[0]), math.atan2(p1[1], p1[0])
    step = step or SEG_STEP
    d = math.sqrt((r1 - r0) ** 2 + (0.5 * (r0 + r1) * (a1 - a0)) ** 2 + (p1[2] - p0[2]) ** 2)
    n = max(1, int(math.ceil(d / step)))
    pts = []
    for k in range(0 if pitch0 is None else 1, n + 1):
        t = k / float(n)
        r, a, z = r0 + (r1 - r0) * t, a0 + (a1 - a0) * t, p0[2] + (p1[2] - p0[2]) * t
        pts.append((r * math.cos(a), r * math.sin(a), z))
    # 경유점마다 (기울기, 팔꿈치 방향) 후보를 모두 보고, 앞 경유점과 관절 거리(2~4번)가 가장 가까운 것을 고른다 (2026-12-07).
    # 전에는 기울기만 앞 값에 가깝게 고르고 팔꿈치 방향은 +1 부터 잡아, 기울기가 바뀔 때마다 팔꿈치가 뒤집혀 2~4번이 10~40° 씩 왔다 갔다 했다.
    # PREFER_VERTICAL(종이컵 내려가기)은 수직에 가까운 기울기에 가산점을 주되 팔꿈치가 뒤집힐 만큼의 관절 거리는 넘지 않게 한다.
    global ELBOW_PREF
    sol, prev = [], pitch0
    prev_s5 = None
    if pitch0 is not None:
        prev_s5 = list(_LAST_SOL) if _LAST_SOL else None             # 앞 구간의 실제 끝 자세 (plan_path 는 구간을 차례로 풀므로 ik_fixed 의 마지막 해)
        if prev_s5 is None:
            opts = ik_options(p0[0], p0[1], p0[2], pitch0, roll)
            prev_s5 = opts[0][1] if opts else None
    for px, py, pz in pts:
        best = None
        for pitch in range(180, 89, -5):
            for elbow, s5f in ik_options(px, py, pz, pitch, roll):
                if prev_s5 is None:
                    cost = (180 - pitch) + (0 if elbow == 1 else 0.5)                 # 첫 점: 수직에 가까운 것부터
                else:
                    dist = sum(abs(a - b) for a, b in zip(s5f[1:4], prev_s5[1:4]))      # 2~4번 관절 거리 (deg)
                    cost = dist + (1.2 * (180 - pitch) if PREFER_VERTICAL else 1.0 * abs(pitch - (prev if prev is not None else pitch)))
                if best is None or cost < best[0]:
                    best = (cost, pitch, elbow, s5f)
        if best is None:
            raise RuntimeError("갈 수 없는 위치: (%.0f, %.0f, %.0f)" % (px, py, pz))
        _, pitch, elbow, s5f = best
        ELBOW_PREF = elbow
        try:
            s5 = ik_fixed(px, py, pz, pitch, roll)                 # 같은 해를 ik_fixed(래퍼)로 다시 풀어 반올림 전 값도 기억되게 한다
        finally:
            ELBOW_PREF = None
        if s5 is None:
            s5 = [int(round(v)) for v in s5f]
        sol.append(s5)
        prev, prev_s5 = pitch, s5f
    return sol, prev


def joint_path(a, b, max_step=None):
    """서보 a -> b 를 관절 공간에서 max_step 도 이하로 나눈 경유점 (a 제외, b 포함)"""
    max_step = max_step or JOINT_STEP
    n = max(1, int(math.ceil(max(abs(q - p) for p, q in zip(a, b)) / max_step)))
    return [[int(round(p + (q - p) * k / float(n))) for p, q in zip(a, b)] for k in range(1, n + 1)]


_TH = [k * 2.0 * math.pi / 36 for k in range(36)]
_TH12 = [k * 2.0 * math.pi / 12 for k in range(12)]


CYL_RING_MM = 5.0      # _cyl_box 가 원기둥 표면을 찍는 고리 간격 (높이 mm)
EDGE_CUT_PX = 6        # 박스 변이 화면 가장자리에서 이 픽셀 안이면 '잘린 변'으로 보고 맞춤에서 뺀다
#   (2026-12-05: 1 px 로 두니 화면 왼쪽에 걸친 병의 YOLO 박스가 x0=2 로 나와 잘린 변을 실제 변으로 맞춰 모델이 좁아지고 기울기가 틀렸다)


def box_cut(box):
    """박스 [u0, v0, u1, v1] 의 (왼, 오른, 아래, 위) 변이 화면 가장자리에 걸렸는지"""
    w, hh = _mapper().size
    u0, v0, u1, v1 = box
    return (u0 <= EDGE_CUT_PX, u1 >= w - 1 - EDGE_CUT_PX, v1 >= hh - 1 - EDGE_CUT_PX, v0 <= EDGE_CUT_PX)


def _profile_r(profile, z):
    """단면 [(z, r), ...] (z 오름차순) 에서 높이 z 의 반지름 (선형 보간). 같은 z 가 둘이면(턱) 위쪽 값."""
    if z <= profile[0][0]:
        return profile[0][1]
    for (z0, r0), (z1, r1) in zip(profile, profile[1:]):
        if z0 <= z <= z1:
            return r1 if z1 == z0 else r0 + (r1 - r0) * (z - z0) / float(z1 - z0)
    return profile[-1][1]


def _cyl_pts(X, Y, r0, r1, h, profile=None):
    """매트 좌표 (X, Y) 에 선 원기둥(바닥 r0, 위 r1, 높이 h)의 표면을 CYL_RING_MM 간격 고리로 찍어 영상에 투영한 점 (N, 2)
    과 그중 화면 안에 있는 점의 마스크. profile [(z, r), ...] 을 주면 그 실측 단면(병목·뚜껑 등)을 쓴다 (r0, r1 무시, 턱의 z 도 고리에 넣음)."""
    import numpy as np
    m = _mapper()
    n = max(1, int(math.ceil(float(h) / CYL_RING_MM)))
    zs = [h * k / float(n) for k in range(n + 1)]
    if profile:
        zs = sorted(set(zs) | set(float(z) for z, _ in profile if 0 <= z <= h))
        rz = [(z, _profile_r(profile, z)) for z in zs]
    else:
        rz = [(z, r0 + (r1 - r0) * z / float(h)) for z in zs] if h > 0 else [(0.0, r0)]
    pts = [[X + r * math.cos(t), Y + r * math.sin(t), z] for z, r in rz for t in _TH]
    uv, _ = cv2.projectPoints(np.array(pts, float).reshape(-1, 1, 3), m.rvec, m.tvec, m.K, m.dist)
    uv = uv.reshape(-1, 2)
    w, hh = m.size
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= hh - 1)
    return uv, inside


def _cyl_box(X, Y, r0, r1, h, profile=None):
    """매트 좌표 (X, Y) 에 선 원기둥(바닥 r0, 위 r1, 높이 h, 또는 단면 profile)의 영상 박스 [u0, v0, u1, v1]: 화면 안에 보이는 부분만.
    2026-12-04 전에는 바닥·윗원 두 고리만 찍고 화면 밖 점을 가장자리로 밀어 넣었다(clamp). 그러면 윗원이 화면 위로 나간 키 큰 병에서
    보이지 않는 윗원의 좌우 폭이 박스에 남아 fit_cylinder 가 자리에 따라 17~42 mm 틀렸다(이상적인 박스로 계산). 지금은 표면을
    촘촘한 고리로 찍고 화면 밖 점을 뺀다. 보이는 점이 거의 없으면(거의 다 화면 밖) 전처럼 clamp 로 돌려준다."""
    uv, inside = _cyl_pts(X, Y, r0, r1, h, profile)
    if inside.sum() >= 8:
        vis = uv[inside]
        return [vis[:, 0].min(), vis[:, 1].min(), vis[:, 0].max(), vis[:, 1].max()]
    w, hh = _mapper().size
    uv = uv.copy()
    uv[:, 0] = uv[:, 0].clip(0, w - 1)
    uv[:, 1] = uv[:, 1].clip(0, hh - 1)
    return [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]


def _mapper():
    import calib_bridge
    return calib_bridge._m()


def _lying_pts(X, Y, yaw_deg, r, L):
    """가운데 (X, Y) 에 축이 수평으로 누운 원기둥(반지름 r, 길이 L, 축 높이 r, 축 방향 yaw 는 매트 X 축 기준 deg)의 표면을
    CYL_RING_MM 간격 고리로 찍어 영상에 투영한 점 (N, 2) 과 화면 안 점의 마스크."""
    import numpy as np
    m = _mapper()
    a = math.radians(yaw_deg)
    ux, uy = math.cos(a), math.sin(a)
    n = max(1, int(math.ceil(float(L) / CYL_RING_MM)))
    pts = []
    for k in range(n + 1):
        t = -L / 2.0 + L * k / float(n)
        for th in _TH12:                                              # 가는 원기둥(r 7)이라 고리당 12점이면 충분 (현 오차 0.25 mm)
            pts.append([X + ux * t - uy * r * math.cos(th), Y + uy * t + ux * r * math.cos(th), r + r * math.sin(th)])
    uv, _ = cv2.projectPoints(np.array(pts, float).reshape(-1, 1, 3), m.rvec, m.tvec, m.K, m.dist)
    uv = uv.reshape(-1, 2)
    w, hh = m.size
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= hh - 1)
    return uv, inside


def _box_pts(X, Y, yaw_deg, L, W, H):
    """가운데 (X, Y) 에 놓인 상자(길이 L 은 yaw 방향, 너비 W, 높이 H)의 모서리·변을 CYL_RING_MM 간격으로 찍어 영상에 투영한 점과 화면 안 마스크."""
    import numpy as np
    m = _mapper()
    a = math.radians(yaw_deg)
    ux, uy = math.cos(a), math.sin(a)
    nz = max(1, int(math.ceil(float(H) / CYL_RING_MM)))
    nl, nw = max(1, int(math.ceil(float(L) / CYL_RING_MM))), max(1, int(math.ceil(float(W) / CYL_RING_MM)))
    ring = [(-L / 2.0 + L * k / float(nl), -W / 2.0) for k in range(nl)] + [(L / 2.0, -W / 2.0 + W * k / float(nw)) for k in range(nw)] + \
           [(L / 2.0 - L * k / float(nl), W / 2.0) for k in range(nl)] + [(-L / 2.0, W / 2.0 - W * k / float(nw)) for k in range(nw)]
    pts = [[X + ux * t - uy * q, Y + uy * t + ux * q, H * k / float(nz)] for k in range(nz + 1) for t, q in ring]
    uv, _ = cv2.projectPoints(np.array(pts, float).reshape(-1, 1, 3), m.rvec, m.tvec, m.K, m.dist)
    uv = uv.reshape(-1, 2)
    w, hh = m.size
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= hh - 1)
    return uv, inside


def _box_box(X, Y, yaw_deg, L, W, H):
    return _pts_box(*_box_pts(X, Y, yaw_deg, L, W, H))


def _pts_box(uv, inside):
    """투영한 점들의 영상 박스 [u0, v0, u1, v1]: 화면 안 점만. 거의 다 밖이면 clamp."""
    if inside.sum() >= 8:
        vis = uv[inside]
        return [vis[:, 0].min(), vis[:, 1].min(), vis[:, 0].max(), vis[:, 1].max()]
    w, hh = _mapper().size
    uv = uv.copy()
    uv[:, 0] = uv[:, 0].clip(0, w - 1)
    uv[:, 1] = uv[:, 1].clip(0, hh - 1)
    return [uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]


def _lying_box(X, Y, yaw_deg, r, L):
    return _pts_box(*_lying_pts(X, Y, yaw_deg, r, L))


def _fit_xy(box_fn, box, use, X, Y, iters=25):
    """박스의 변(use: 0 왼쪽, 1 오른쪽, 2 아랫변, 3 윗변)이 box_fn(X, Y) 의 것과 맞는 (X, Y) 를 (X, Y) 에서 시작해
    감쇠 가우스-뉴턴으로 푼다. 반환 (X, Y, 최대 잔차 px). 윗변(3)은 낮은 물체(누운 건전지)에서만 쓴다 (키 큰 병은 잘림)."""
    import numpy as np
    u0, v0, u1, v1 = box
    use = list(use)
    target = np.array([u0, u1, v1, v0], float)[use]

    def resid(X, Y):
        b = box_fn(X, Y)
        return np.array([b[0], b[2], b[3], b[1]])[use] - target

    r = resid(X, Y)
    for _ in range(iters):
        if np.abs(r).max() < 0.3:
            break
        d = 1.0
        J = np.c_[(resid(X + d, Y) - r) / d, (resid(X, Y + d) - r) / d]
        JtJ = J.T.dot(J) + 1e-6 * np.eye(2)                   # 정규방정식 (Jetson 의 오래된 numpy 는 lstsq rcond=None 불가)
        step = np.linalg.solve(JtJ, -J.T.dot(r))
        step = np.clip(step, -25, 25)
        # 잔차가 줄지 않으면 보폭을 반으로 (화면 가장자리에서 보이는 점이 바뀌어 잔차가 불연속일 때 진동하지 않게)
        best = None
        for _k in range(5):
            r2 = resid(X + step[0], Y + step[1])
            if np.abs(r2).max() < np.abs(r).max():
                best = (X + step[0], Y + step[1], r2)
                break
            step = step / 2.0
        if best is None:
            break
        X, Y, r = best
    return float(X), float(Y), float(np.abs(r).max())


def _fit_start(box, r0):
    """맞춤 초기값: 박스 아랫변 가운데를 바닥 높이로 푼 점을 카메라 반대쪽으로 r0 만큼 민 곳.
    박스 아랫변은 물체의 '앞' 가장자리라 그 점은 축보다 r0 만큼 카메라 쪽에 있다 (2026-12-04: 앞 가장자리에서 시작하면
    화면 아래 가장자리 근처의 물체는 모델 바닥 원이 화면 밖으로 나가 아랫변 미분이 0 이 되어 Y 가 못 움직이고 X 만 진동했다)."""
    u0, v0, u1, v1 = box
    X, Y = _mapper().to_mm((u0 + u1) / 2.0, v1, 0.0)
    cx, cy = _cam_ground_xy()
    dd = math.hypot(X - cx, Y - cy)
    if dd > 1e-6:
        X, Y = X + r0 * (X - cx) / dd, Y + r0 * (Y - cy) / dd
    return X, Y


def _fit_yaw(box, use, r_start, box_fn, period, label):
    """방향이 있는 모델의 (X, Y, yaw) 맞춤. box_fn(X, Y, yaw) 가 모델 박스를 돌려준다. yaw 를 0~period 에서 30° 간격으로 훑어
    각각 (X, Y) 를 맞추고 잔차가 가장 작은 yaw 둘레를 10°, 3°, 1° 로 좁힌다. 반환 (X, Y, yaw, 최대 잔차 px)."""
    X0, Y0 = _fit_start(box, r_start)
    best = None

    def try_yaw(yaw, X, Y, iters):
        Xf, Yf, res = _fit_xy(lambda a, b: box_fn(a, b, yaw), box, use, X, Y, iters=iters)
        return (res, yaw, Xf, Yf)

    for yaw in range(0, int(period), 30):
        c = try_yaw(float(yaw), X0, Y0, 8)
        if best is None or c[0] < best[0]:
            best = c
    for step in (10.0, 3.0, 1.0):
        res, yaw, Xb, Yb = best
        for dy in (-2, -1, 1, 2):
            c = try_yaw((yaw + dy * step) % period, Xb, Yb, 10)
            if c[0] < best[0]:
                best = c
    res, yaw, X, Y = best
    if res > 3.0:
        print("   [주의] %s 맞춤 잔차 %.0f px (박스 %s): 화면 가장자리에 걸렸거나 모양이 모델과 다름" % (label, res, [int(round(v)) for v in box]))
    return X, Y, yaw, res


def fit_lying(box, r, L, use=(0, 1, 2, 3)):
    """검출 박스에 맞는 누운 원기둥(반지름 r, 길이 L)의 가운데 (X, Y) 와 축 방향 yaw (0~180, 매트 X 축 기준).
    박스 네 변(낮은 물체라 윗변도 보인다. 세 변만 쓰면 yaw 0 과 90 이 같은 세 값을 낼 수 있어 자리에 따라 틀렸다)으로
    (X, Y, yaw) 를 푼다. yaw 와 180-yaw(거울상)는 화면 가운데에서는 박스가 같아 구분이 안 되고(가운데 위치는 같다), 가장자리에서는
    원근 때문에 조금 달라 잔차가 작은 쪽을 고른다. 반환 (X, Y, yaw, 최대 잔차 px)."""
    return _fit_yaw(box, use, r, lambda a, b, yaw: _lying_box(a, b, yaw, r, L), 180.0, "누운 원기둥")


def fit_box(box, L, W, H, use=(0, 1, 2, 3)):
    """검출 박스에 맞는 상자(L x W x H, L 이 yaw 방향)의 가운데 (X, Y) 와 yaw. 정사각형(L == W)이면 yaw 는 0~90 만 뜻이 있다."""
    period = 90.0 if abs(L - W) < 1e-6 else 180.0
    return _fit_yaw(box, use, W / 2.0, lambda a, b, yaw: _box_box(a, b, yaw, L, W, H), period, "상자")


def fit_cylinder(box, r0, r1, h, iters=25, use=(0, 1, 2), profile=None):
    """검출 박스에 맞는 원기둥 축의 매트 좌표 (X, Y). 박스의 좌·우·아랫변을 맞춘다 (윗변은 잘릴 수 있어 안 씀).
    use: 맞출 변 (0 왼쪽, 1 오른쪽, 2 아랫변). 화면에 잘린 변은 빼고 남은 두 변만으로도 풀 수 있다(미지수 2개).
    profile [(z, r), ...] 을 주면 실측 단면(병목·뚜껑)으로 맞춘다. 초기값은 _fit_start, 풀이는 _fit_xy(감쇠 가우스-뉴턴)."""
    X, Y = _fit_start(box, r0)
    X, Y, res = _fit_xy(lambda a, b: _cyl_box(a, b, r0, r1, h, profile), box, use, X, Y, iters)
    if res > 3.0:
        print("   [주의] 원기둥 맞춤 잔차 %.0f px (박스 %s): 화면 가장자리에 걸려 일부만 보이는 물체일 수 있음 - 좌표 오차 클 수 있음"
              % (res, [int(round(v)) for v in box]))
    return X, Y


def _sil_pts(X, Y, r0, r1, h, profile=None, ring_mm=2.0):
    """_cyl_pts 와 같되 실루엣 맞춤용으로 고리를 ring_mm 간격으로 촘촘히 찍는다 (36 방향)."""
    import numpy as np
    m = _mapper()
    n = max(1, int(math.ceil(float(h) / ring_mm)))
    zs = [h * k / float(n) for k in range(n + 1)]
    if profile:
        zs = sorted(set(zs) | set(float(z) for z, _ in profile if 0 <= z <= h))
        rz = [(z, _profile_r(profile, z)) for z in zs]
    else:
        rz = [(z, r0 + (r1 - r0) * z / float(h)) for z in zs] if h > 0 else [(0.0, r0)]
    pts = [[X + r * math.cos(t), Y + r * math.sin(t), z] for z, r in rz for t in _TH]
    uv, _ = cv2.projectPoints(np.array(pts, float).reshape(-1, 1, 3), m.rvec, m.tvec, m.K, m.dist)
    uv = uv.reshape(-1, 2)
    w, hh = m.size
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= hh - 1)
    return uv, inside


def fit_silhouette(mask, box, r0, r1, h, profile=None, use=(0, 1, 2, 3), iters=25, step_px=4):
    """박스가 화면 가장자리에 걸려 쓸 변이 둘 미만일 때, 박스 대신 병의 색 실루엣(mask, 화면 전체 크기 bool)으로 축 (X, Y) 를 푼다.
    잘리지 않은 쪽 변(use: 0 왼 1 오른 2 아래 3 위)에 대해, 실루엣의 행마다 그쪽 끝 x 와 모델(원기둥 단면을 투영한 점)의 같은 행 끝 x 가
    맞게 하고, 아래·위가 잘리지 않았으면 실루엣의 맨 아래·위 행도 맞춘다. 변 하나만 남아도 행이 여럿이라(병목·어깨의 폭 변화가
    거리를 정한다) 미지수 2개를 풀 수 있다. 반환 (X, Y, 잔차 RMS px) 또는 None(실루엣 없음·행 부족). 2026-12-06, 실물 영상 2장으로만 확인."""
    import numpy as np
    m = _mapper()
    w, hh = m.size
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    vmin, vmax = int(ys.min()), int(ys.max())
    targets = []
    for v in range(vmin, vmax + 1, step_px):
        if not (EDGE_CUT_PX < v < hh - 1 - EDGE_CUT_PX):
            continue
        sel = xs[ys == v]
        if len(sel) == 0:
            continue
        if 0 in use and sel.min() > EDGE_CUT_PX:
            targets.append(("l", v, float(sel.min())))
        if 1 in use and sel.max() < w - 1 - EDGE_CUT_PX:
            targets.append(("r", v, float(sel.max())))
    if 2 in use:
        targets.append(("b", None, float(vmax)))
    if 3 in use:
        targets.append(("t", None, float(vmin)))
    if len(targets) < 4:
        return None

    def resid(X, Y):
        uv, inside = _sil_pts(X, Y, r0, r1, h, profile)
        uv = uv[inside]
        if len(uv) < 10:
            return np.full(len(targets), 50.0)
        out = []
        for kind, v, val in targets:
            if kind in ("l", "r"):
                sel = uv[np.abs(uv[:, 1] - v) <= step_px]
                if len(sel) == 0:
                    out.append(float(np.abs(uv[:, 1] - v).min()))         # 그 행에 모델이 없음: 모델이 그 행까지 오도록 세로 간격을 잔차로
                else:
                    out.append((sel[:, 0].min() if kind == "l" else sel[:, 0].max()) - val)
            elif kind == "b":
                out.append(uv[:, 1].max() - val)
            else:
                out.append(uv[:, 1].min() - val)
        return np.array(out)

    # 실물 실루엣에는 병이 아닌 것(케이블·테이블·마커가 붙은 덩어리, 라벨 아래 어두운 유리가 빠진 행)이 30~40 % 섞일 수 있어
    # 반복 재가중 최소제곱(코시 가중, c = 8 px)으로 푼다: 잔차가 큰 행은 가중이 1/(1+(r/c)^2) 로 줄어 결과를 끌지 못한다.
    # 실물(2026-12-05 저장 화면 2장): 병목·어깨에서 모델과 ±15 px 물결이 남고 마커가 붙은 행이 −20 px 라 안쪽 비율이 45~55 % 다.
    c = 8.0

    def wls(X, Y, w):
        rr = resid(X, Y)
        for _ in range(iters):
            if np.sqrt(np.sum(w * rr ** 2) / np.sum(w)) < 0.5:
                break
            d = 1.0
            J = np.c_[(resid(X + d, Y) - rr) / d, (resid(X, Y + d) - rr) / d]
            Jw = J * w[:, None]
            JtJ = Jw.T.dot(J) + 1e-6 * np.eye(2)
            step = np.clip(np.linalg.solve(JtJ, -Jw.T.dot(rr)), -25, 25)
            best = None
            for _k in range(5):
                r2 = resid(X + step[0], Y + step[1])
                if np.sum(w * r2 ** 2) < np.sum(w * rr ** 2):
                    best = (X + step[0], Y + step[1], r2)
                    break
                step = step / 2.0
            if best is None:
                break
            X, Y, rr = best
        return X, Y, rr

    X, Y = _fit_start(box, r0)
    w = np.ones(len(targets))
    for _round in range(4):
        X, Y, rr = wls(X, Y, w)
        w = 1.0 / (1.0 + (rr / c) ** 2)
    inl = np.abs(rr) <= c
    if inl.sum() < max(4, 0.35 * len(targets)):                # 행의 1/3 이상은 모델과 맞아야 믿는다
        return float(X), float(Y), float(np.sqrt(np.mean(rr ** 2)))
    return float(X), float(Y), float(np.sqrt(np.mean(rr[inl] ** 2)))


def _cam_ground_xy():
    """카메라 바로 아래 점의 매트 좌표 (X, Y)"""
    import numpy as np
    m = _mapper()
    R, _ = cv2.Rodrigues(np.array(m.rvec, float))
    c = -R.T.dot(np.array(m.tvec, float).reshape(3))
    return float(c[0]), float(c[1])


def object_pose(box, spec, mask=None):
    """검출 박스 -> dict(xy=로봇 좌표 (x, y), yaw=누운 원기둥의 축 방향 |yaw| (매트 X 축 기준 deg, 없으면 None), resid=맞춤 잔차 px 또는 None).
    object_xy 와 같은 계산이고 맞춤 정보까지 돌려준다 (grasp_tune 화면용). mask 는 object_xy 와 같다."""
    from calib_bridge import mat_to_base
    if spec.get("ref") in ("lying", "box"):
        x0, y0, x1, y1 = box
        use = [k for k, cut in enumerate(box_cut(box)) if not cut]
        if len(use) < 3:
            return dict(xy=pix2base(None, (x0 + x1) / 2.0, (y0 + y1) / 2.0, spec["h"] / 2.0), yaw=None, resid=None)
        if spec["ref"] == "lying":
            X, Y, yaw, res = fit_lying(box, spec["r"], spec["len"], use=use)
            return dict(xy=mat_to_base(X, Y), yaw=yaw, resid=res)
        # 상자: 어느 면이 바닥인지 모르면(지우개 60 x 19.5 x 11 을 눕히거나 옆으로 세움) 두 놓임새를 다 맞춰 잔차가 작은 쪽을 쓴다
        cands = [(spec["L"], spec["W"], spec["h"])]
        if spec.get("stand_ok", True) and abs(spec["W"] - spec["h"]) > 1e-6:
            cands.append((spec["L"], spec["h"], spec["W"]))
        best = None
        for L, W, H in cands:
            X, Y, yaw, res = fit_box(box, L, W, H, use=use)
            if best is None or res < best[3]:
                best = (X, Y, yaw, res, H)
        X, Y, yaw, res, H = best
        return dict(xy=mat_to_base(X, Y), yaw=yaw, resid=res, h=H)
    return dict(xy=object_xy(box, spec, mask), yaw=None, resid=None)


def object_xy(box, spec, mask=None):
    """검출 박스 -> 물체 중심축의 로봇 좌표 (x, y). mask(화면 전체 크기 bool, 물체의 색 실루엣)를 주면 박스가 가장자리에 걸려
    쓸 변이 둘 미만일 때 실루엣으로 맞춘다 (fit_silhouette).
    누운 원기둥(ref="lying", 건전지): fit_lying 으로 가운데와 |yaw| 를 맞춘다.
    낮은 물체: 박스 중심을 높이 h/2 의 점으로 본다.
    키 큰 물체(ref="fit"): 원기둥 모델을 보정값으로 투영해 박스(좌·우·아랫변)가 맞는 축 위치를 찾는다. 카메라가 비스듬히 보면
    박스 중심은 축 위 h/2 점이 아니고(윗면은 멀리, 바닥 앞 가장자리는 가까이 찍힘), 윗부분이 화면 밖으로 잘리면 더 어긋난다."""
    x0, y0, x1, y1 = box
    if spec.get("ref") in ("lying", "box"):
        return object_pose(box, spec)["xy"]
    if spec.get("ref") != "fit":
        return pix2base(None, (x0 + x1) / 2.0, (y0 + y1) / 2.0, spec["h"] / 2.0)
    from calib_bridge import mat_to_base
    w, hh = _mapper().size
    # 화면에 잘린 변은 물체의 실제 가장자리가 아니므로 뺀다. 한 변만 잘렸으면 남은 두 변으로 맞춘다
    # (2026-11-24 실물: 매트 (-80, 268) 의 비타500 이 왼쪽에 잘려 박스 중심 계산으로 (-72, 237) 이 나와 31 mm 못 미쳤다).
    use = [k for k, cut in enumerate(box_cut(box)[:3]) if not cut]
    if len(use) < 2:                                           # 두 변 이상 잘리면 박스로는 맞출 근거가 없음
        if mask is not None:
            use4 = [k for k, cut in enumerate(box_cut(box)) if not cut]
            got = fit_silhouette(mask, box, spec["r"], spec.get("r_top", spec["r"]), spec["h"], spec.get("profile"), use=use4)
            if got is not None and got[2] <= 8.0:
                print("   [주의] %s 박스가 화면 가장자리 두 곳에 걸려 실루엣으로 맞춤 (안쪽 행 잔차 %.1f px, 변 %s)" % (spec.get("name", ""), got[2], use4))
                return mat_to_base(got[0], got[1])
            if got is not None:
                print("   [주의] %s 실루엣 맞춤 잔차 %.0f px 로 커서 버림" % (spec.get("name", ""), got[2]))
        print("   [주의] %s 박스가 화면 가장자리 두 곳에 걸려 원기둥 맞춤 불가 - 박스 중심으로 대신 계산 (오차 큼)" % spec.get("name", ""))
        return pix2base(None, (x0 + x1) / 2.0, (y0 + y1) / 2.0, spec["h"] / 2.0)
    X, Y = fit_cylinder(box, spec["r"], spec.get("r_top", spec["r"]), spec["h"], use=use, profile=spec.get("profile"))
    return mat_to_base(X, Y)


WRIST_ALT = False      # 손목을 90° 돌린 대체 자세 (2026-12-08 끔: 물체마다 정한 손목만 쓴다. grip_plan.WRIST_ALT 와 같이 둔다)


def reachable(x, y, z_lo, z_hi, roll=0.0):
    """(x, y) 에서 z_lo ~ z_hi 전 구간(5 mm 간격)을 한 가지 손목 회전으로 IK 가 푸는지.
    작업 가능 영역은 사각형이 아니라 1번 축 기준 반지름 약 160~300 mm, 정면 ±75도 안의 부채꼴이다
    (dofbot_arm.WORKSPACE 의 사각형 검사만으로는 가까운 쪽·옆쪽이 걸러지지 않는다)."""
    z = z_lo
    while z <= z_hi + 1e-6:
        if all(ik_fixed(x, y, z, p, roll) is None for p in range(180, 89, -5)):
            return False
        z += 5.0
    return True


def grasp_point(x, y, spec):
    """검출 중심 (x, y) -> 그리퍼를 내릴 점 (x, y, 설명).
    종이컵은 윗테두리 벽: 로봇 쪽 테두리를 먼저 보고, 팔이 닿지 않으면(가까운 컵) 반대쪽 테두리를 쓴다.
    닿는 곳이 없으면 None."""
    ox, oy = spec.get("off", (0, 0))
    ox, oy = ox + OFFSET[0], oy + OFFSET[1]
    if ox or oy:
        x, y = x + oy, y - ox                                   # 매트 (X 오른쪽, Y 정면) -> 로봇 (x 정면, y 왼쪽)
    fracs = [1.0]
    if arm_corr_on() and (spec.get("reach") or spec.get("dr_by_r") or spec.get("theta_gain")):     # 실제 팔 보정 (2026-12-07, vita500·paper_cup 참고)
        fracs = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]                              # 보정한 점이 작업 영역 밖이면 보정을 줄여 가며 닿는 점을 쓴다
    x0, y0 = x, y
    for frac in fracs:
        x, y = x0, y0
        if frac > 0 and fracs != [1.0]:
            rr, th = math.hypot(x, y), math.atan2(y, x)
            rk = spec.get("reach")
            if rk and rr > float(rk[0]):
                rr += frac * float(rk[1]) * (rr - float(rk[0]))              # k 가 음수면 덜 뻗는다 (r0 안쪽은 그대로)
            if spec.get("dr_by_r"):
                rr += frac * interp_by_r(spec["dr_by_r"], rr)                 # 거리 보간 반경 보정 (음수 = 로봇 쪽으로)
            th *= 1.0 + frac * float(spec.get("theta_gain") or 0.0)
            x, y = rr * math.cos(th), rr * math.sin(th)
        r = spec.get("rim_r")
        cands = [(x, y, "중심")]
        if r:
            d = math.hypot(x, y)
            cands = [(x - r * x / d, y - r * y / d, "로봇 쪽 윗테두리"), (x + r * x / d, y + r * y / d, "먼 쪽 윗테두리")]
        # 회전 대칭인 물체(원기둥·공·정육면체)는 손목을 90° 돌린 자세도 본다: 1번 축 가까이(r≈155~160)에서는 roll 0 으로는 IK 가 안 풀리고
        # roll 90 으로는 풀린다 (2026-12-07 실물: 매트 Y≈157 의 물체가 "갈 수 없는 위치 (155, 2, 80)"). 찾으면 spec["roll"] 을 그 값으로 바꾼다
        symmetric = WRIST_ALT and not r and not spec.get("lying") and float(spec["roll"]) < 180 and (spec.get("ref") != "box" or abs(float(spec.get("L", 0)) - float(spec.get("W", 1))) < 1e-6)
        rolls = [spec["roll"]] + ([90 if int(spec["roll"]) % 180 == 0 else 0] if symmetric else [])
        for roll in rolls:
            for gx, gy, label in cands:
                if reachable(gx, gy, spec["z"], spec["safe"], roll):
                    if frac < 1.0:
                        print("   [주의] %s 팔 보정을 %.0f%% 만 적용 (전부 적용하면 작업 영역 밖)" % (spec.get("name", ""), frac * 100))
                        label += " (보정 %.0f%%)" % (frac * 100)
                    if roll != spec["roll"]:
                        print("   [주의] %s 손목 %d° 로는 닿지 않아 %d° 로 집음" % (spec.get("name", ""), 90 + spec["roll"], 90 + roll))
                        spec["roll"] = roll
                        label += " (손목 %d°)" % (90 + roll)
                    return gx, gy, label
    return None


def plan_path(x, y, spec, slot=0):
    """경유점 목록 [(설명, [서보 6개 ...])]. 관측 자세 -> 물체 위 -> 내려가 집기 -> 올라가 상자 -> 놓기 -> 관측 자세"""
    if spec.get("target_xy"):                           # 상자가 아닌 지점(매트 칸 등, 로봇 좌표)에 놓기 (vla_agent 칸으로 옮기기, 2026-12-07)
        bx, by = spec["target_xy"]
    else:
        bx, by = BOX[spec["box"]]
        dx, dy = BOX_SLOTS[slot % len(BOX_SLOTS)]
        bx, by = bx + dx, by + dy
    gp = grasp_point(x, y, spec)
    if gp is None:
        raise RuntimeError("팔이 닿지 않는 위치 (반지름 %.0f mm, 각도 %.0f도). 작업 가능 영역: 1번 축에서 약 160~300 mm, 정면 ±75도"
                           % (math.hypot(x, y), math.degrees(math.atan2(y, x))))
    x, y = gp[0], gp[1]
    zs, zd, roll = float(spec["safe"]), float(spec["drop"]), float(spec["roll"])
    g = [int(spec.get("open", GRIP_OPEN))]            # 집을 때 열림 (vla_agent/grip_plan: 옆 물체가 있으면 덜 연다). 기본 끝까지
    gr = [int(spec.get("release", g[0]))]             # 놓을 때 열림 (상자 벽 안에서는 덜 연다). 벽 위로 올라온 뒤 끝까지 연다
    steps = []
    state = {"pitch": None}

    def move(label, p0, p1, grip):
        sol, state["pitch"] = segment(p0, p1, pitch0=state["pitch"], roll=roll)
        steps.append(("%s (기울기 %d)" % (label, state["pitch"]), [s + [grip] for s in sol]))

    steps.append(("그리퍼 열기", [list(arm.LOOK) + g]))
    first, state["pitch"] = segment((x, y, zs), (x, y, zs), roll=roll)
    steps.append(("물체 위 %.0f mm (관절 보간)" % zs, [v + g for v in joint_path(arm.LOOK, first[0])]))
    global PREFER_VERTICAL
    PREFER_VERTICAL = bool(spec.get("approach_vertical"))             # 종이컵: 기울어진 아래쪽 손가락이 컵을 밀지 않게 수직에 가깝게 내려간다
    try:
        move("내려가기", (x, y, zs), (x, y, spec["z"]), g[0])
    finally:
        PREFER_VERTICAL = False
    last = steps[-1][1][-1]
    steps.append(("집기 (서보6 %d)" % spec["close"], [last[:5] + [spec["close"]]]))
    move("들어올리기", (x, y, spec["z"]), (x, y, zs), spec["close"])
    prev = (x, y)
    for k, (vx, vy) in enumerate(spec.get("via") or [], 1):           # 우회 경유점 (vla_agent/grip_plan.plan_carry)
        move("상자 위로 (우회 %d)" % k, (prev[0], prev[1], zs), (vx, vy, zs), spec["close"])
        prev = (vx, vy)
    move("상자 위로", (prev[0], prev[1], zs), (bx, by, zs), spec["close"])
    move("상자 안으로", (bx, by, zs), (bx, by, zd), spec["close"])
    last = steps[-1][1][-1]
    steps.append(("놓기", [last[:5] + gr]))
    move("상자 위로", (bx, by, zd), (bx, by, zs), gr[0])
    last = steps[-1][1][-1]
    # 덜 열고 놓았으면(벽 안) 올라오기와 관측 자세 복귀를 그 열림 그대로 한 궤적으로 잇고, 관측 자세에 멈춘 뒤 끝까지 연다 (중간 정지 없음, 2026-12-07)
    steps.append(("관측 자세 (관절 보간)", [v + gr for v in joint_path(last[:5], arm.LOOK)]))
    if gr[0] != GRIP_OPEN:
        steps.append(("그리퍼 열기", [list(arm.LOOK) + [GRIP_OPEN]]))
    return steps


def tip_z(s6):
    q = K.servo_to_q(s6[:5])
    return K.fk(q)[2]


def seq_dip(a, b, order):
    """a -> b 를 order 순서로 한 관절씩 움직일 때 그리퍼 끝의 최저 높이"""
    cur, zmin = list(a), tip_z(a)
    for j in order:
        nxt = list(cur)
        nxt[j] = b[j]
        for k in range(1, 6):
            zmin = min(zmin, tip_z([c + (n - c) * k / 5.0 for c, n in zip(cur, nxt)]))
        cur = nxt
    return zmin


def best_order(a, b):
    """바뀌는 관절(1~5번)을 하나씩 움직일 순서 중 끝이 가장 덜 내려가는 것. 6번(그리퍼)은 마지막."""
    changed = [j for j in range(5) if a[j] != b[j]]
    if not changed:
        order, zmin = (), tip_z(a)
    else:
        zmin, order = max((seq_dip(a, b, o), o) for o in itertools.permutations(changed))
    if a[5] != b[5]:
        order = tuple(order) + (5,)
    return list(order), zmin


def with_orders(steps, start):
    """[(설명, [(목표 서보 6개, 관절 순서, 최저 높이)])]"""
    out, prev = [], list(start)
    for label, cmds in steps:
        rows = []
        for s6 in cmds:
            order, zmin = best_order(prev, s6)
            rows.append((s6, order, zmin))
            prev = s6
        out.append((label, rows))
    return out


def check_path(plan, start):
    """한 관절씩 움직이는 동안 작업대에 닿을 위험 검사. 문제 있으면 설명 목록."""
    bad, prev = [], list(start)
    for label, rows in plan:
        for s6, order, zmin in rows:
            za, zb = tip_z(prev), tip_z(s6)
            if zmin < Z_FLOOR or zmin < min(za, zb) - Z_DIP:
                bad.append("%s: 이동 중 끝 높이 %.0f mm (시작 %.0f, 끝 %.0f)" % (label, zmin, za, zb))
            prev = s6
    return bad


# ------------------------------------------------------------------ 실물 구동 (servo_ui 방식)
class Runner(object):
    """servo_ui 의 ServoWorker 를 화면 없이 쓴다. 관절 하나씩 요청하고 끝날 때까지 기다린다."""

    def __init__(self, speed):
        try:
            import queue
        except ImportError:
            import Queue as queue
        from servo_worker import ServoWorker
        self.events = queue.Queue()
        self.w = ServoWorker(self.events, execute=True, speed=speed)
        self.w.start()
        self.w.request_connect()
        t0 = time.time()
        while self.w.bus is None or not self.w.readings:
            self.drain()
            if not self.w.is_alive() or time.time() - t0 > 10:
                raise RuntimeError("팔 연결 실패 (servo_ui 가 켜져 있으면 닫으세요)")
            time.sleep(0.05)
        time.sleep(0.3)
        self.drain()

    def drain(self):
        while True:
            try:
                kind, data = self.events.get_nowait()
            except Exception:
                return
            if kind == "log":
                print("    [servo] " + data)

    def angles(self):
        return [self.w.readings[j]["angle"] if self.w.readings[j]["status"] == "ok" else None for j in range(1, 7)]

    def usable(self):
        return all(self.w.baseline[j] is not None for j in range(1, 7))

    def move(self, joint, angle, check=True):
        """joint(1~6)를 angle 로. 끝날 때까지 기다린다. 경고·미도달이면 RuntimeError."""
        start = self.w.readings[joint]["angle"]
        if not self.w.request_target(joint, int(angle)):
            raise RuntimeError("%d번 %d° 요청 거부 (범위 밖 또는 토크 꺼짐)" % (joint, angle))
        limit = time.time() + abs(int(angle) - (start or angle)) / self.w.speed + MOVE_TIMEOUT
        while True:
            self.drain()
            if self.w.fault:
                raise RuntimeError(self.w.fault)
            with self.w._mutex:
                pending = joint in self.w._pending
            if not pending and self.w.active is None:
                break
            if time.time() > limit:
                self.w.request_stop()
                raise RuntimeError("%d번 이동이 끝나지 않음" % joint)
            time.sleep(0.02)
        got = self.w.readings[joint]["angle"]
        if check and (got is None or abs(got - angle) > ARRIVE_TOL):
            raise RuntimeError("%d번 목표 %d° 인데 %s° - 정지" % (joint, angle, got))
        return got

    def close(self):
        self.w.shutdown()
        self.w.join(3)
        self.drain()


PAUSE_BEFORE = ("내려가기", "들어올리기")   # 이 단계 앞에서 Enter 를 기다린다 (손목 방향·파지를 눈으로 확인)


class SmoothRunner(object):
    """--smooth: servo_ui 의 ServoBus 를 직접 써서 경유점마다 1~6번을 write6 으로 함께 보낸다 (끊김 없이 이어짐).
    ServoWorker 의 안전 동작 중 유지하는 것: hardware.lock 단독 점유, 연결 때 1~6번 읽어 위치 모르면 거부,
    속도 상한, 읽은 직후 같은 서보 쓰기 방지(ServoBus.write6 안), 경유점마다 읽어 목표와 SMOOTH_TOL 넘게 다르면 정지.
    바뀌는 것: 한 번에 한 관절이 아니라 경유점의 모든 관절이 같은 시간 동안 함께 움직인다 (src/CLAUDE.md 이동 규칙의 예외)."""

    def __init__(self, speed):
        import fcntl
        from arm_io import ServoBus, make_arm, JOINTS
        from servo_worker import HARDWARE_LOCK
        self.speed = min(30.0, float(speed))
        self.lock_file = None
        if os.path.isfile(HARDWARE_LOCK):
            self.lock_file = open(HARDWARE_LOCK, "r")
            try:
                fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (IOError, OSError):
                raise RuntimeError("다른 프로그램이 팔과 통신 중입니다(hardware.lock). servo_ui 를 닫으세요.")
        self.bus = ServoBus(make_arm())
        self.joints = JOINTS
        self.readings = self.bus.read_all()
        print("    [servo] 연결됨 (smooth). 각도:", self.angles())

    def drain(self):
        pass

    def angles(self):
        return [self.readings[j]["angle"] if self.readings[j]["status"] == "ok" else None for j in self.joints]

    def usable(self):
        return all(v is not None for v in self.angles())

    def move_all(self, s6, check=True, closing=False):
        """경유점 s6 (서보 1~6) 으로 모든 관절을 함께. 끝나면 읽어서 확인."""
        cur = self.angles()
        dmax = max(abs(int(s6[i]) - cur[i]) for i in range(5))
        t_ms = int(max(SMOOTH_MIN_MS, dmax / self.speed * 1000))
        self.bus.write6({j: int(s6[j - 1]) for j in self.joints}, t_ms)
        time.sleep(t_ms / 1000.0 + (SMOOTH_SETTLE_S if closing else 0.0))
        self.readings = self.bus.read_all()
        now = self.angles()
        if any(v is None for v in now):
            raise RuntimeError("각도를 읽지 못한 관절이 있어 정지: %s" % now)
        if check:
            for i in range(5 if closing else 6):
                if abs(now[i] - int(s6[i])) > SMOOTH_TOL:
                    self.bus.write6({j: int(now[j - 1]) for j in self.joints}, 300)   # 읽은 위치에 멈춤
                    raise RuntimeError("%d번 목표 %d° 인데 %d° - 명령이 무시되었거나 막힘, 정지" % (i + 1, int(s6[i]), now[i]))
        return now

    def close(self):
        try:
            self.bus.close()
        finally:
            if self.lock_file:
                self.lock_file.close()


def execute(plan, start, run, pause=True):
    if isinstance(run, SmoothRunner):
        return execute_smooth(plan, start, run, pause)
    cur = list(start)
    for label, rows in plan:
        if pause and label.startswith(PAUSE_BEFORE):
            msg = ("손가락 방향이 맞는지 확인 후 Enter (중단: Ctrl+C) " if label.startswith("내려가기")
                   else "잡았는지 확인 후 Enter (중단: Ctrl+C) ")
            try:
                input("    " + msg)
            except EOFError:
                raise RuntimeError("확인 입력 없음")
        print("  > %s" % label)
        for s6, order, _ in rows:
            for j in order:
                closing = j == 5 and s6[5] > cur[5]           # 닫을 때는 물체에 막혀 목표까지 못 감 (정상)
                run.move(j + 1, s6[j], check=not closing)
                cur[j] = s6[j]
    return cur


def execute_smooth(plan, start, run, pause=True):
    cur = list(start)
    for label, rows in plan:
        if pause and label.startswith(PAUSE_BEFORE):
            msg = ("손가락 방향이 맞는지 확인 후 Enter (중단: Ctrl+C) " if label.startswith("내려가기")
                   else "잡았는지 확인 후 Enter (중단: Ctrl+C) ")
            try:
                input("    " + msg)
            except EOFError:
                raise RuntimeError("확인 입력 없음")
        print("  > %s" % label)
        for s6, _, _ in rows:
            closing = s6[5] > cur[5]
            cur = run.move_all(s6, closing=closing)
            cur = [int(v) for v in cur]
    return cur


# ------------------------------------------------------------------ 검출
def detect_all(det, conf, classes, frames=3):
    """관측 자세에서 frames 장 찍어 classes 에 드는 검출을 모두 모은다 (같은 물체 중복은 겹침으로 합침).
    반환: ([검출...], 마지막 프레임)"""
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    try:
        if not cap.isOpened():
            sys.exit("카메라를 열 수 없습니다 (다른 프로그램이 쓰는 중인지 확인).")
        for _ in range(5):
            cap.read()                                             # 버퍼에 남은 이전 프레임 버리기
        found, frame = [], None
        for _ in range(frames):
            ok, frame = cap.read()
            if not ok:
                continue
            # 병의 뚜껑 유무는 YOLO 대신 cap_check (병 끝의 주황 뚜껑 색·폭) 로 정한다. 11클래스 모델은 둘을 못 가른다(2026-11-24).
            # 끝이 화면 밖이면 판정 보류(cap_unknown) → 정상으로 간주해 집는다. 이전의 CAP_EDGE_PX 규칙은 cap_check 안에 들어 있다.
            for o in cap_check.apply(frame, det.infer(frame)["objects"]):
                if o["class"] not in classes or o["score"] < conf:
                    continue
                dup = [f for f in found if f["class"] == o["class"] and vision.iou(f["box"], o["box"]) > 0.5]
                if dup:
                    if o["score"] > dup[0]["score"]:
                        dup[0].update(o)
                else:
                    found.append(dict(o))
        return found, frame
    finally:
        cap.release()


def choose(dets):
    """옮길 물체 하나: 집기 가능한 것 중 PRIORITY 순, 같은 종류면 신뢰도 높은 것. 없으면 None"""
    cands = []
    for o in dets:
        spec = OBJ[o["class"]]
        x0, y0, x1, y1 = o["box"]
        x, y = object_xy(o["box"], spec)
        o["xy"] = (x, y)
        o["gp"] = grasp_point(x, y, spec)
        if BOX.get(spec["box"]) is None:
            print("   %s: 놓을 상자(%s) 좌표가 없어 건너뜀 (pick_yolo.py BOX 에 측정값을 넣거나 --defect-box)" % (o["class"], spec["box"]))
            continue
        if o["gp"] is not None:
            cands.append(o)
    if not cands:
        return None
    return min(cands, key=lambda o: (PRIORITY.index(o["class"]), -o["score"]))


def go_look(run):
    """현재 자세 -> 관측 자세(dofbot_arm.LOOK). 관절 보간 경유점마다 끝이 덜 내려가는 순서로 한 관절씩.
    이미 관측 자세면 아무것도 안 한다. 경로 검사에 걸리면 RuntimeError."""
    now = run.angles()
    if not run.usable() or any(v is None for v in now):
        raise RuntimeError("위치를 모르는 관절이 있어 움직이지 않습니다. servo_ui 로 확인하세요.")
    start = [int(v) for v in now]
    if max(abs(n - l) for n, l in zip(start[:5], arm.LOOK)) <= LOOK_TOL and start[5] <= GRIP_OPEN + 5:
        print("이미 관측 자세입니다:", start)
        return start
    target = list(arm.LOOK) + [GRIP_OPEN]
    plan = with_orders([("관측 자세로 (관절 보간)", [v + [GRIP_OPEN] for v in joint_path(start[:5], arm.LOOK)])], start)
    bad = check_path(plan, start)
    print("현재 각도 %s -> 관측 자세 %s (관절 이동 %d 번)" % (start, target, sum(len(o) for _, r in plan for _, o, _ in r)))
    if bad:
        raise RuntimeError("관측 자세로 가는 길에 작업대에 닿을 위험: %s. servo_ui 로 먼저 팔을 올리세요." % bad[0])
    try:
        ans = input("팔 주변을 비우고, 관측 자세로 이동하려면 MOVE 입력: ")
    except EOFError:
        ans = ""
    if ans.strip() != "MOVE":
        raise RuntimeError("취소했습니다.")
    execute(plan, start, run, pause=False)
    time.sleep(0.5)
    run.drain()
    now = [int(v) for v in run.angles()]
    if max(abs(n - l) for n, l in zip(now[:5], arm.LOOK)) > LOOK_TOL:
        raise RuntimeError("관측 자세에 도착하지 못함: %s" % now)
    time.sleep(SETTLE_S)                                   # 카메라가 흔들림 없이 찍도록
    return now


def show_plan(plan, a):
    print("\n계획 (경유점마다 [서보 1~6], 관절을 한 번에 하나씩 움직이는 순서)")
    for label, rows in plan:
        for s6, order, zmin in rows:
            print("  %-22s %s  순서 %s  끝 %.0f mm (이동 중 최저 %.0f)"
                  % (label, s6, "".join(str(j + 1) for j in order), tip_z(s6), zmin))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.expanduser("~/dofbot_ai/yolo_v5n_initial/last.engine"))
    p.add_argument("--conf", type=float, default=0.6)
    p.add_argument("--classes", nargs="+", default=["all"], choices=sorted(OBJ) + ["all"],
                   help="옮길 물체 종류 (기본 all = 정상 6종 + 불량 5종. 모델이 7클래스면 불량은 'defect' 로 나와 집지 않음)")
    p.add_argument("--defect-box", choices=sorted(BOX), default=None,
                   help="불량품을 놓을 상자 (기본 center. center 좌표가 없으면 불량은 건너뜀)")
    p.add_argument("--speed", type=float, default=SPEED, help="관절 속도 deg/s (servo_ui 상한 30)")
    p.add_argument("--max", type=int, default=12, help="최대 옮길 개수")
    p.add_argument("--execute", action="store_true", help="실제로 팔을 움직인다")
    p.add_argument("--no-pause", action="store_true", help="물체마다 멈추지 않는다 (시작 때 MOVE 한 번만). 시연용")
    p.add_argument("--smooth", action="store_true",
                   help="경유점마다 관절을 함께 보내 끊김 없이 움직인다 (write6). 기본은 servo_ui 방식으로 한 관절씩")
    p.add_argument("--dx", type=float, default=0.0, help="집는 점 보정: 매트 X(오른쪽) mm, 모든 물체")
    p.add_argument("--dy", type=float, default=0.0, help="집는 점 보정: 매트 Y(정면) mm, 모든 물체")
    p.add_argument("--learned", help="시뮬레이션 학습 정책 learned_policy.json 적용 (z, 서보6 각도, 속도)")
    a = p.parse_args()
    if a.learned:
        apply_learned(a.learned)
    OFFSET[0], OFFSET[1] = a.dx, a.dy
    if a.defect_box:
        for _d in CONTRACT_DEFECT_BASE:
            OBJ[_d]["box"] = a.defect_box
    classes = sorted(OBJ) if "all" in a.classes else a.classes

    det = vision.Detector(a.model, a.model + ".json")
    run = None
    if a.execute:
        try:
            run = SmoothRunner(a.speed) if a.smooth else Runner(min(30.0, a.speed))
            go_look(run)                                   # 시작: 관측 자세로 (사람이 MOVE 로 허락)
        except (RuntimeError, KeyboardInterrupt) as e:
            if run:
                run.close()
            sys.exit("[정지] %s" % e)
    look = list(arm.LOOK) + [GRIP_OPEN]
    count = {"right": 0, "left": 0, "center": 0}
    moved, skipped = [], []
    try:
        for n in range(a.max):
            dets, frame = detect_all(det, a.conf, classes)
            print("\n[%d] 검출 %d개: %s" % (n + 1, len(dets), ", ".join("%s %.2f%s" % (o["class"], o["score"], "(뚜껑 판정 보류)" if o.get("cap_unknown") else "") for o in dets) or "없음"))
            obj = choose(dets)
            if obj is None:
                for o in dets:
                    print("   %s: 팔이 닿지 않는 위치 (1번 축에서 %.0f mm)" % (o["class"], math.hypot(*o["xy"])))
                    skipped.append(o["class"])
                print("더 옮길 물체가 없습니다.")
                break
            spec = OBJ[obj["class"]]
            x, y = obj["xy"]
            gx, gy, where = obj["gp"]
            mx, my = base_to_mat(x, y)
            print("대상: %s %.2f  로봇 (x %.0f, y %.0f) | 매트 (X %.0f, Y %.0f)  집는 점 %s (x %.0f, y %.0f), 서보5 %d, z %.1f, 서보6 %d, 속도 x%.2f -> %s 상자"
                  % (obj["class"], obj["score"], x, y, mx, my, where, gx, gy, 90 + spec["roll"], spec["z"], spec["close"], spec["speed"], spec["box"]))
            if frame is not None:
                x0, y0, x1, y1 = obj["box"]
                cv2.rectangle(frame, (int(x0), int(y0)), (int(x1), int(y1)), (40, 200, 40), 2)
                cv2.putText(frame, "%s mat(%.0f,%.0f)" % (obj["class"], mx, my), (int(x0), max(14, int(y0) - 4)), 0, 0.5, (40, 200, 40), 1)
                cv2.line(frame, (int(x0), int(y1)), (int(x1), int(y1)), (0, 0, 255), 2)      # 빨간 선 = 계산에 쓴 바닥변
                cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pick_yolo_last.jpg"), frame)
            try:
                plan = with_orders(plan_path(x, y, spec, count[spec["box"]]), look)
            except RuntimeError as e:
                print("[거부] %s" % e)
                break
            show_plan(plan, a)
            bad = check_path(plan, look)
            if bad:
                print("[거부] 이동 중 작업대에 닿을 위험:")
                for b in bad:
                    print("  " + b)
                break
            print("경로 검사 통과: 관절 이동 %d 번" % sum(len(o) for _, rows in plan for _, o, _ in rows))
            if not a.execute:
                print("계획만 출력했습니다 (--execute 로 실행). 다음 물체는 이 물체를 옮긴 뒤 다시 검출합니다.")
                break
            run.drain()
            now = [int(v) for v in run.angles()]
            if max(abs(c - l) for c, l in zip(now[:5], arm.LOOK)) > LOOK_TOL:
                raise RuntimeError("관측 자세에서 벗어났습니다: %s" % now)
            spd = min(30.0, a.speed * spec["speed"])             # 물체별 속도 배율 (상한 30도/초)
            if isinstance(run, SmoothRunner):
                run.speed = spd
            else:
                run.w.speed = spd
            if not a.no_pause:
                input("위 계획대로 집으려면 Enter (중단: Ctrl+C) ")
            execute(plan, now, run, pause=not a.no_pause)
            count[spec["box"]] += 1
            moved.append(obj["class"])
            time.sleep(SETTLE_S)
        print("\n옮긴 물체 %d개: %s" % (len(moved), ", ".join(moved) or "-"))
        if skipped:
            print("닿지 않아 남긴 물체: %s" % ", ".join(skipped))
    except (RuntimeError, KeyboardInterrupt, EOFError) as e:
        print("\n[정지] %s\n팔은 지금 위치에 있습니다. 그리퍼에 물체가 있으면 받친 뒤 servo_ui 로 복구하세요." % e)
        sys.exit(1)
    finally:
        det.close()
        if run:
            run.close()


if __name__ == "__main__":
    main()
