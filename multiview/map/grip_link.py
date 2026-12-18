# -*- coding: utf-8 -*-
"""집게의 서보6 각도 ↔ 턱 사이 폭: Yahboom CAD(link5.STL)의 평행 링크식 (2026-12-18, 실물 미시험, 대회 이후 개인 시험 항목).

multiview(3D 맵 계획기·재생 검사·물리·뷰어)만 쓴다. 대회 코드(vla_agent, l2_sort_v2, calib)는 직선식(40 mm 122°, 1.8°/mm, 최대 70 mm) 그대로이고 고치지 않는다.
carry_check 가 이 프로세스 안에서만 grip_plan.width_of / deg_for 를 아래 식으로 바꿔 건다 (install). vla_agent 는 multiview 를 import 하지 않으므로 영향이 없다.

CAD 에서 읽은 것 (sim/yahboom_mesh.py 가 STL 에서 다시 계산해 이 값과 대조한다):
  - 서보 축 = 오른쪽 기어 막대 축 (직결 1:1), 좌우 막대는 같은 톱니(피치 반지름 10 mm)로 물려 반대로 같은 각을 돈다
  - 막대 길이 L = 30 mm, 턱 사이 = 2 x (L sin(막대 각) - C), 막대 각 = A - 서보6
  - A 는 contract 두 점(40 mm 122°, 30 mm 139°)에 맞춘 값
턱 사이는 서보6 173.2° 에서 0, 97.3° 에서 최대 45.4 mm. 그보다 작은 각도(더 열라는 명령)는 가장 벌린 채 멈춘 것으로 본다
(CAD 로는 막대가 뒤로 넘어가 턱이 손목 판에 닿는다. 기록은 4° 까지 걸림이 없었다고 해 서로 맞지 않는다: 실물이 있어야 가린다).
바깥 폭: 가장 벌렸을 때 끝 67.3, 관절부 88.0 mm (기록의 "끝 70, 관절부 90" 과 맞는다) → 끝의 턱 두께 PAD_MM, 관절부가 끝보다 넓은 양 KNUCKLE_EXTRA_MM.
"""
import math

L = 30.0
C = 7.322
A = 187.34
OPEN_MAX_MM = round(2.0 * (L - C), 1)          # 45.4
PAD_MM = 11.0                                  # 끝에서 턱 안쪽 면 → 바깥 면 ((67.3 - 45.4) / 2)
KNUCKLE_EXTRA_MM = 20.7                        # 관절부 바깥 폭 - 끝 바깥 폭 (88.0 - 67.3)


def width(deg, open_max=OPEN_MAX_MM):
    """서보6 각도 → 턱 사이 mm (0 ~ open_max)"""
    th = min(90.0, A - float(deg))
    return max(0.0, min(float(open_max), 2.0 * (L * math.sin(math.radians(th)) - C)))


def deg(width_mm, lo=0.0, hi=180.0):
    """턱 사이 mm → 서보6 각도 (실수). 최대 폭보다 넓으면 최대 폭의 각도"""
    w = max(0.0, min(float(width_mm), 2.0 * (L - C)))
    return max(lo, min(hi, A - math.degrees(math.asin((w / 2.0 + C) / L))))


def params():
    return dict(L=L, c=C, A=A)


def install(GP, pick):
    """grip_plan 모듈의 폭 ↔ 각도 함수를 이 프로세스 안에서 링크식으로 바꾼다 (파일은 고치지 않는다). 돌려주는 값: 원래 함수 (되돌리기·비교용)"""
    orig = (GP.width_of, GP.deg_for)

    def width_of(d, cfg=None):
        return width(d, GP.settings(cfg, "grip", GP.GRIP)["open_max_mm"])

    def deg_for(w, cfg=None):
        w = min(float(w), float(GP.settings(cfg, "grip", GP.GRIP)["open_max_mm"]))
        if w >= 2.0 * (L - C) - 0.05:
            return int(pick.GRIP_OPEN)                       # 끝까지: 대회 코드의 열림 명령 그대로
        return int(round(deg(w, float(pick.GRIP_OPEN), 180.0)))
    GP.width_of, GP.deg_for = width_of, deg_for
    return orig
