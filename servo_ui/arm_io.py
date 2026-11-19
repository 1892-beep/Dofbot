#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dofbot 서보 읽기/쓰기. Yahboom Arm_Lib(Arm_Device) 위에서 동작한다. Python 3.6 호환.

Yahboom 예제(3.ctrl_Arm/3.ctrl_servo.ipynb, 4.read_servo.ipynb)와 같은 함수를 쓰고,
src/CLAUDE.md의 규칙을 이 파일에서 지킨다.

- 서보 N을 읽은 직후 같은 서보 N에 이동 명령을 보내면 보드가 무시한다.
  그래서 쓰기 직전 마지막 통신이 같은 서보의 읽기이면 다른 서보를 한 번 더 읽는다(더미 읽기).
- 각도와 시간은 int로 넘긴다(시간이 float이면 Arm_Lib 안에서 예외가 난다).
- 범위는 1~3·6번 0~180°, 4번 -47~180°, 5번 0~270°(raw 900~3100 / 4번 ~3674 / 380~3700).
  상한을 넘는 목표는 보내지 않는다.
- 4번 하한 -47°: 2026-11-19 joint4_range.py로 4번 단독 이동 시 raw 3679(-47°)까지 걸림 없이 도달함을 확인했다
  (탐색 끝 raw 3700 근처, 실제 기구 한계는 미측정). 다른 관절과 함께 움직일 때 서로 걸리는지는 확인하지 않았으므로
  여러 관절을 연계한 자세에서는 간섭을 먼저 확인한다(src/CLAUDE.md '각도 읽기' 항목).
- Arm_serial_servo_read는 응답 없음·I2C 오류·범위 밖을 모두 None으로 돌려주므로,
  같은 프로토콜(레지스터 0x30+id)로 raw 값을 직접 읽어 원인을 구분한다.
"""
import time

JOINTS = (1, 2, 3, 4, 5, 6)
LIMITS = {1: (0, 180), 2: (0, 180), 3: (0, 180),
          4: (-47, 180), 5: (0, 270), 6: (0, 180)}   # 4번 하한은 측정값(위 설명)
RAW_RANGE = {5: (380, 3700)}      # 나머지 관절은 DEFAULT_RAW
DEFAULT_RAW = (900, 3100)
INVERTED = (2, 3, 4)              # Arm_Lib과 같은 각도 반전
MARGIN = 5                        # 범위 밖이라도 이만큼 이내면 정상 자세로 본다(도)
READ_RETRY = 3


def make_arm():
    """Yahboom 예제와 같은 방식으로 Arm_Device를 만든다."""
    from Arm_Lib import Arm_Device   # Jetson에만 설치되어 있음
    arm = Arm_Device()
    time.sleep(0.1)
    return arm


def raw_to_angle(joint, raw):
    raw_lo, raw_hi = RAW_RANGE.get(joint, DEFAULT_RAW)
    hi = LIMITS[joint][1]
    angle = hi * (raw - raw_lo) / float(raw_hi - raw_lo)
    if joint in INVERTED:
        angle = hi - angle
    return int(round(angle))


class ServoBus(object):
    """I2C 통신은 한 스레드에서만 이 객체로 한다."""

    def __init__(self, arm):
        self.arm = arm
        self.last_read = None     # 마지막 버스 통신이 읽기였다면 그 서보 번호
        self.dummy_reads = 0

    def read(self, joint):
        """{"joint", "angle", "raw", "status"}. status: ok / out_of_range / no_response / i2c_error"""
        result = {"joint": joint, "angle": None, "raw": None, "status": "no_response"}
        for _ in range(READ_RETRY):
            try:
                self.arm.bus.write_byte_data(self.arm.addr, 0x30 + joint, 0)
                time.sleep(0.003)
                word = self.arm.bus.read_word_data(self.arm.addr, 0x30 + joint)
            except (IOError, OSError) as exc:
                result.update(status="i2c_error", error=str(exc))
                time.sleep(0.05)
                continue
            finally:
                self.last_read = joint
            if word == 0:
                result.update(status="no_response")
                time.sleep(0.05)
                continue
            raw = (word >> 8 & 0xff) | (word << 8 & 0xff00)
            angle = raw_to_angle(joint, raw)
            lo, hi = LIMITS[joint]
            ok = lo - MARGIN <= angle <= hi + MARGIN
            result = {"joint": joint, "angle": angle, "raw": raw,
                      "status": "ok" if ok else "out_of_range"}
            break
        return result

    def read_all(self):
        return {j: self.read(j) for j in JOINTS}

    def write(self, joint, angle, ms, limits=None):
        """한 서보를 angle(도)로 ms 동안 이동. Yahboom 예제의 Arm_serial_servo_write를 쓴다.

        limits는 범위 측정 스크립트처럼 LIMITS 밖을 일부러 탐색할 때만 넘긴다.
        """
        angle, ms = int(angle), int(ms)
        lo, hi = limits or LIMITS[joint]
        if not lo <= angle <= hi:
            raise ValueError("관절 {} 목표 {}°가 범위 {}~{}° 밖".format(joint, angle, lo, hi))
        if not 0 < ms <= 30000:
            raise ValueError("이동 시간 {}ms가 허용 범위 밖".format(ms))
        if self.last_read == joint:
            self.read(2 if joint != 2 else 1)    # 같은 서보 읽기 직후 쓰기는 무시되므로 더미 읽기
            self.dummy_reads += 1
        self.arm.Arm_serial_servo_write(joint, angle, ms)
        self.last_read = None

    def write6(self, angles, ms):
        """1~6번을 한 번에 지정한다(토크를 다시 켜기 전 현재 위치 지정용).

        목표는 하한 쪽 MARGIN까지 허용하고 상한은 넘지 않는다(상한을 넘으면 Arm_Lib이 명령 전체를 버림).
        직전에 읽은 서보 X의 몫은 무시될 수 있으므로, write6 뒤 X에 단일 명령을 한 번 더 보낸다.
        """
        vals = {j: int(angles[j]) for j in JOINTS}
        ms = int(ms)
        for j in JOINTS:
            lo, hi = LIMITS[j]
            if not lo - MARGIN <= vals[j] <= hi:
                raise ValueError("관절 {} 목표 {}°가 범위 {}~{}° 밖".format(j, vals[j], lo - MARGIN, hi))

        def single_ok(j):
            return LIMITS[j][0] <= vals[j] <= LIMITS[j][1]

        again = self.last_read
        if again is not None and not single_ok(again):
            # 단일 명령으로 다시 보낼 수 없는 서보가 마지막 읽기이면, 다시 보낼 수 있는 서보를 일부러 읽는다
            again = next((j for j in JOINTS if single_ok(j)), None)
            if again is None:
                raise ValueError("모든 관절이 하한 밖이라 write6을 안전하게 보낼 수 없음")
            self.read(again)
        self.arm.Arm_serial_servo_write6(*([vals[j] for j in JOINTS] + [ms]))
        self.last_read = None
        if again is not None:
            time.sleep(0.01)
            self.arm.Arm_serial_servo_write(again, vals[again], ms)
        return again

    def set_torque(self, on):
        """Yahboom 예제(12.sync_movement)와 같은 Arm_serial_set_torque. 0이면 모든 관절 힘이 풀린다."""
        self.arm.Arm_serial_set_torque(1 if on else 0)
        self.last_read = None

    def close(self):
        try:
            self.arm.bus.close()
        except Exception:
            pass
