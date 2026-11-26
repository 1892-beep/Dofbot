# -*- coding: utf-8 -*-
"""DOFBOT 기구학 (FK / IK) - 임베디드멀티모달인공지능 12주차 실습

좌표계 (로봇 베이스 기준, 단위 mm)
    원점 : 1번 축(베이스 회전축)과 작업대 면이 만나는 점
    x    : 로봇 정면,  y : 로봇 왼쪽,  z : 위

관절각 q (deg) 와 서보 명령 s (deg)
    q1 = s1 - 90        베이스 회전 (위에서 볼 때 반시계가 +)
    q2 = 90 - s2        어깨   (정면으로 숙이면 +)
    q3 = 90 - s3        팔꿈치 (정면으로 굽히면 +)
    q4 = 90 - s4        손목   (정면으로 굽히면 +)
    q5 = s5 - 90        손목 회전
    모든 서보가 90 도이면 팔이 수직으로 선다 (q = 0).

주의: 링크 길이와 부호는 팀 키트에서 반드시 실측 · 확인할 것 (실습 A).
Python 3.6 (JetPack 4.6) 에서 동작하도록 numpy 만 사용한다.
"""
import math
import numpy as np

# ---- 링크 길이 (mm). Yahboom dofbot_info URDF / dofbot_server.cpp 값 기준, H 와 L4 는 실측으로 보정 ----
H = 117.5     # 베이스 -> 2번(어깨) 축 높이 (작업대 면 기준, 실측. 기준값 107.5)
L2 = 83.0     # 2번 축 -> 3번 축 (실측. 기준값 82.85)
L3 = 83.0     # 3번 축 -> 4번 축 (실측. 기준값 82.85)
L4 = 189.0    # 4번 축 -> 그리퍼 끝(TCP), 링크 방향 길이 (실측. 기준값 193.85)
# 그리퍼 휨: 그리퍼 끝이 링크(4번 축 -> 끝) 중심선에서 옆으로 벗어난 거리 (mm).
# 모든 서보 90도(수직 자세)에서 잰다:  끝이 로봇 정면(+x) 쪽으로 치우치면 +, 뒤쪽이면 -.
# (그리퍼를 정면 수평으로 뻗었을 때 끝이 '위로' 휘어 보이면 수직 자세에서는 뒤쪽 = - 값)
D4 = -7.0

SERVO_MIN = [0, 0, 0, 0, 0, 0]
SERVO_MAX = [180, 180, 180, 180, 270, 180]


# ------------------------------------------------------------------ 변환
def servo_to_q(s):
    """서보 각도 [s1..s5] -> 관절각 [q1..q5] (deg)"""
    return [s[0] - 90.0, 90.0 - s[1], 90.0 - s[2], 90.0 - s[3], s[4] - 90.0]


def q_to_servo(q):
    """관절각 [q1..q5] -> 서보 각도 [s1..s5] (deg)"""
    return [q[0] + 90.0, 90.0 - q[1], 90.0 - q[2], 90.0 - q[3], q[4] + 90.0]


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def rot_y(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])


def trans(x, y, z):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


# ------------------------------------------------------------------ FK
def fk_matrix(q):
    """동차 변환 행렬의 연쇄 곱. 반환: T_base_tcp (4x4)"""
    q1, q2, q3, q4, q5 = q
    T = rot_z(q1) @ trans(0, 0, H)        # 베이스 -> 어깨 축
    T = T @ rot_y(q2) @ trans(0, 0, L2)   # 어깨   -> 팔꿈치 축
    T = T @ rot_y(q3) @ trans(0, 0, L3)   # 팔꿈치 -> 손목 축
    T = T @ rot_y(q4) @ rot_z(q5)         # 손목 굽힘, 손목 회전
    T = T @ trans(D4, 0, L4)              # 그리퍼 끝 (휨 D4 포함)
    return T


def fk(q):
    """닫힌 식. 반환: (x, y, z, pitch)  pitch = 수직 위 방향에서 잰 그리퍼 각 (180 = 수직 아래)
    q 가 4개면 손목 회전 q5 = 0 으로 본다."""
    q1 = math.radians(q[0])
    a2 = math.radians(q[1])
    a3 = a2 + math.radians(q[2])
    a4 = a3 + math.radians(q[3])
    q5 = math.radians(q[4]) if len(q) > 4 else 0.0
    r = L2 * math.sin(a2) + L3 * math.sin(a3) + L4 * math.sin(a4) + D4 * math.cos(q5) * math.cos(a4)
    z = H + L2 * math.cos(a2) + L3 * math.cos(a3) + L4 * math.cos(a4) - D4 * math.cos(q5) * math.sin(a4)
    c = D4 * math.sin(q5)                         # 손목을 돌리면 휨이 팔 평면 밖(옆)으로 나간다
    return (r * math.cos(q1) - c * math.sin(q1), r * math.sin(q1) + c * math.cos(q1), z, math.degrees(a4))


# ------------------------------------------------------------------ IK
def ik(x, y, z, pitch=180.0, elbow=+1, roll=0.0):
    """기하학적 역기구학.
    (x, y, z) mm, pitch deg -> [q1, q2, q3, q4] (deg). 닿을 수 없으면 None.
    elbow=+1 : 팔꿈치를 정면으로 굽힌 해,  -1 : 반대 해
    roll : 손목 회전 q5 (deg). 그리퍼 휨(D4)이 옆으로 나가는 양을 계산하는 데 쓴다.
    """
    p = math.radians(pitch)
    q5 = math.radians(roll)
    c = D4 * math.sin(q5)                         # 팔 평면에 수직인(옆) 휨 성분
    rho = math.hypot(x, y)
    if rho < abs(c):
        return None
    r = math.sqrt(rho * rho - c * c)              # 팔 평면 안의 수평 거리
    q1 = math.atan2(y, x) - math.atan2(c, r)      # 1단계: 위에서 본 방향 (옆 휨 보정)
    dc = D4 * math.cos(q5)                        # 팔 평면 안의 휨 성분
    rw = r - L4 * math.sin(p) - dc * math.cos(p)  # 2단계: 손목(4번 축) 위치
    zw = z - H - L4 * math.cos(p) + dc * math.sin(p)
    D = (rw * rw + zw * zw - L2 * L2 - L3 * L3) / (2 * L2 * L3)
    if abs(D) > 1.0:
        return None                               # 작업 영역 밖
    q3 = elbow * math.acos(D)                     # 3단계: 코사인 법칙
    q2 = math.atan2(rw, zw) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))
    q4 = p - q2 - q3                              # 4단계: 접근 각도 맞추기
    return [math.degrees(v) for v in (q1, q2, q3, q4)]


def in_limits(q, margin=0.0):
    """서보 가동 범위 검사 (Safety 계층에서 사용)"""
    s = q_to_servo(list(q) + [0.0] * (5 - len(q)))
    return all(SERVO_MIN[i] + margin <= s[i] <= SERVO_MAX[i] - margin for i in range(len(q)))


def ik_search(x, y, z, pitches=range(180, 89, -5), roll=0.0):
    """수직 하강(180 도)부터 차례로 기울여 가며 가동 범위 안의 해를 찾는다."""
    for pitch in pitches:
        for elbow in (+1, -1):
            q = ik(x, y, z, pitch, elbow, roll)
            if q is not None and in_limits(q):
                return q, pitch
    return None, None


if __name__ == "__main__":
    np.set_printoptions(precision=1, suppress=True)
    s = [90, 53, 33, 36, 90]
    q = servo_to_q(s)
    print("servo", s, "-> q", q)
    print("FK(closed)", [round(v, 1) for v in fk(q)])
    print("FK(matrix)", fk_matrix(q)[:3, 3])
    target = (200.0, 60.0, 20.0)
    q_sol, pitch = ik_search(*target)
    print("IK", target, "->", [round(v, 1) for v in q_sol], "pitch", pitch)
    print("check FK", [round(v, 1) for v in fk(q_sol + [0])])
    print("servo cmd", [round(v) for v in q_to_servo(q_sol + [0])])
