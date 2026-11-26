#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""이어서 움직이기(write6 을 짧은 간격으로 이어 보내기)가 실물에서 끊겨 보이는 원인 찾기. Python 3.6 호환.

l2_sort_v2 의 TrajRunner 는 0.1초마다 write6 으로 1~6번 목표를 보내고, 그 사이에 관절 하나를 읽어 감시한다.
2026-11-26 실물: 12° 를 8°/s 로 움직인 첫 판에서는 읽기가 있든 없든 중간중간 끊겨 보였다. 그래서 움직임을 키우고
(기본 40°, 15°/s) 원인 후보를 하나씩 나눠 본다. 1번(바닥 회전)과 5번(손목 회전)만 함께 갔다가 돌아온다.
두 관절 모두 그리퍼 끝 높이를 바꾸지 않지만 1번은 팔 전체를 옆으로 돌리므로 팔이 지나갈 자리를 비운다.

  S  한 번에: write6 한 번(이동 시간 = 전체 시간)으로 가고, 한 번으로 돌아온다. 서보가 스스로 보간 = 이 팔에서 가장 매끄러운 기준
  A  1° 정수 목표를 간격마다 이어 보냄, 읽기 없음
  F  0.01° 목표를 간격마다 이어 보냄, 읽기 없음              (A 와 차이 = 1° 반올림)
  B  0.01° 목표를 간격마다 이어 보냄 + 매 간격 관절 하나 읽기  (F 와 차이 = 움직이는 중의 읽기)

    python3 ~/src/diag_stream_modes.py                          # 계획만 출력 (팔과 통신하지 않음)
    python3 ~/src/diag_stream_modes.py --execute                # 1~6번을 읽고, MOVE 를 입력하면 S -> A -> F -> B
    python3 ~/src/diag_stream_modes.py --execute --modes F --tick 0.1 --ahead 0.4     # 간격·이동 시간을 바꿔 보기
    python3 ~/src/diag_stream_modes.py --execute --deg 60 --speed 20

보는 법
  S 는 매끄럽고 A·F·B 는 모두 끊김  -> 이어 보내는 방식 자체가 원인 (서보가 새 목표를 받을 때마다 속도를 새로 잡음). --tick/--ahead 를 바꿔 본다
  A 만 끊기고 F 는 매끄러움         -> 1° 반올림이 원인
  F 는 매끄럽고 B 만 끊김           -> 움직이는 중의 읽기가 원인
  S 도 끊김                        -> 명령 방식이 아니라 서보·기구 쪽

src/CLAUDE.md 이동 규칙의 예외(여러 관절 write6)다. hardware.lock 단독 점유, 속도 상한 30°/s, 읽은 직후 같은 서보 쓰기 방지,
읽은 값이 예상과 15° 넘게 다르거나 못 읽으면 읽은 위치에 멈춤은 지킨다. servo_ui·sort_ui 는 닫고 실행한다.
F·B 는 각도를 소수로 넘긴다(시간은 int). Arm_Lib 은 각도를 int(2200 * 각도 / 180 + 900) 으로 바꾸므로 소수를 받는다.
"""
from __future__ import print_function
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "servo_ui"))

RAMP = 0.5           # 출발·도착의 가속·감속 시간 (초). 출발할 때의 덜컹임을 끊김으로 잘못 보지 않게 서서히 출발한다
REST = 0.7           # 가서 쉬는 시간 (초)
TOL = 15.0           # 읽은 값과 예상의 차이 허용 (deg)
NAMES = {"S": "한 번에 (write6 한 번, 서보가 스스로 보간)", "A": "1° 정수 목표를 이어 보냄, 읽기 없음",
         "F": "0.01° 목표를 이어 보냄, 읽기 없음", "B": "0.01° 목표를 이어 보냄 + 매 간격 읽기"}


def one_way(t, total, speed):
    """0 -> total 을 speed 로 가는 동안 시각 t 까지 간 거리. 속도를 RAMP 초 동안 3u²-2u³ 로 올리고 내린다"""
    dur = total / speed + RAMP
    t = min(dur, max(0.0, t))

    def ramp(u):                                                       # 가속 구간에서 u 까지 간 거리 (구간 시간 1, 최고 속도 1)
        return u ** 3 * (1.0 - 0.5 * u)
    if t < RAMP:
        return speed * RAMP * ramp(t / RAMP)
    if t <= dur - RAMP:
        return 0.5 * speed * RAMP + speed * (t - RAMP)
    return total - speed * RAMP * ramp((dur - t) / RAMP)


def write6_any(bus, vals, ms, fine):
    """ServoBus.write6 과 같은 순서로 보낸다. fine 이면 각도를 0.01° 로(정수로 자르지 않음)."""
    if not fine:
        return bus.write6({j: int(round(v)) for j, v in vals.items()}, ms)
    from arm_io import JOINTS, LIMITS
    v = {j: round(float(vals[j]), 2) for j in JOINTS}
    for j in JOINTS:
        if not LIMITS[j][0] <= v[j] <= LIMITS[j][1]:
            raise RuntimeError("관절 %d 목표 %.2f° 가 범위 밖" % (j, v[j]))
    again = bus.last_read
    bus.arm.Arm_serial_servo_write6(*([v[j] for j in JOINTS] + [int(ms)]))
    bus.last_read = None
    if again is not None:
        time.sleep(0.01)
        bus.arm.Arm_serial_servo_write(again, v[again], int(ms))
    return again


def hold_here(bus):
    from arm_io import JOINTS
    allr = bus.read_all()
    if all(x["status"] == "ok" for x in allr.values()):
        bus.write6({j: int(allr[j]["angle"]) for j in JOINTS}, 200)


def run_mode(bus, mode, start, sign, a):
    from arm_io import JOINTS
    go = a.deg / a.speed + RAMP
    dur = 2 * go + REST

    def target(t):
        d = one_way(t, a.deg, a.speed) if t <= go + REST else a.deg - one_way(t - go - REST, a.deg, a.speed)
        vals = {j: float(start[j]) for j in JOINTS}
        vals[1] += sign[1] * d
        vals[5] += sign[5] * d
        return vals

    rows, n, late = [], 0, 0
    if mode == "S":
        ms = int(a.deg / a.speed * 1000)
        bus.write6({j: int(round(v)) for j, v in target(go).items()}, ms)
        time.sleep(ms / 1000.0 + REST)
        bus.read(2)                                                    # 다음 write6 앞의 마지막 통신이 1·5번 읽기가 되지 않게
        bus.write6(dict(start), ms)
        time.sleep(ms / 1000.0)
        n = 2
    else:
        fine, reads = mode in ("F", "B"), mode == "B"
        ahead_ms, joint = int(a.ahead * 1000), 1
        t0 = time.monotonic()
        while True:
            now = time.monotonic()
            t = now - t0
            write6_any(bus, target(t + a.ahead), ahead_ms, fine)
            n += 1
            if t >= dur:
                break
            if reads:
                r = bus.read(joint)
                want = target(time.monotonic() - t0)[joint]
                if r["status"] != "ok" or abs(r["angle"] - want) > TOL:
                    hold_here(bus)
                    raise RuntimeError("%d번 예상 %.0f° 인데 %s (%s) - 읽은 위치에 멈춤" % (joint, want, r["angle"], r["status"]))
                rows.append((t, joint, want, r["angle"]))
                joint = joint % 6 + 1
            spent = time.monotonic() - now
            if spent > a.tick:
                late += 1
            time.sleep(max(0.0, a.tick - spent))
        write6_any(bus, {j: float(start[j]) for j in JOINTS}, ahead_ms, False)
    time.sleep(0.8)
    return rows, bus.read_all(), n, late


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true", help="실제로 팔을 움직인다")
    p.add_argument("--modes", nargs="+", default=["S", "A", "F", "B"], choices=sorted(NAMES))
    p.add_argument("--deg", type=float, default=40.0, help="1번·5번을 움직일 각도 (기본 40, 10~60)")
    p.add_argument("--speed", type=float, default=15.0, help="deg/s (기본 15, 상한 30)")
    p.add_argument("--tick", type=float, default=0.1, help="명령 간격 초 (기본 0.1 = TrajRunner)")
    p.add_argument("--ahead", type=float, default=0.2, help="몇 초 뒤의 위치를 목표로 보낼지 = write6 이동 시간 (기본 0.2 = TrajRunner)")
    p.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)        # 가짜 팔로 흐름만 확인
    a = p.parse_args()
    if not (10 <= a.deg <= 60 and 2 <= a.speed <= 30 and 0.03 <= a.tick <= 0.5 and 0.03 <= a.ahead <= 1.0):
        sys.exit("값 범위: --deg 10~60, --speed 2~30, --tick 0.03~0.5, --ahead 0.03~1.0")
    print("계획: 1번·5번을 함께 %.0f° 갔다가 돌아옴 (%.0f°/s, 한 번에 약 %.1f초). 명령 간격 %.2f초, 이동 시간 %d ms"
          % (a.deg, a.speed, 2 * (a.deg / a.speed + RAMP) + REST, a.tick, a.ahead * 1000))
    for m in a.modes:
        print("  %s  %s" % (m, NAMES[m]))
    if not a.execute:
        print("계획만 출력했습니다 (--execute 로 실행).")
        return
    from arm_io import ServoBus, make_arm, JOINTS, LIMITS
    lock = None
    if a.fake:
        from selftest import FakeArm

        class Fake(FakeArm):                                           # 소수 각도도 받는 가짜 팔
            def Arm_serial_servo_write(self, j, angle, ms):
                self.last = None
                self._go(j, angle, ms)

            def Arm_serial_servo_write6(self, s1, s2, s3, s4, s5, s6, ms):
                self.last = None
                for j, v in enumerate((s1, s2, s3, s4, s5, s6), 1):
                    self._go(j, v, ms)
        arm = Fake({1: 90.0, 2: 130.0, 3: 38.0, 4: -39.0, 5: 90.0, 6: 4.0})
    else:
        import fcntl
        from servo_worker import HARDWARE_LOCK
        if os.path.isfile(HARDWARE_LOCK):
            lock = open(HARDWARE_LOCK, "r")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (IOError, OSError):
                sys.exit("다른 프로그램이 팔과 통신 중입니다(hardware.lock). servo_ui·sort_ui 를 닫으세요.")
        arm = make_arm()
    bus = ServoBus(arm)
    try:
        first = bus.read_all()
        if any(r["status"] != "ok" for r in first.values()):
            sys.exit("각도를 읽지 못한 관절이 있어 움직이지 않습니다: %s" % {j: r["status"] for j, r in first.items()})
        start = {j: int(first[j]["angle"]) for j in JOINTS}
        if any(not LIMITS[j][0] <= start[j] <= LIMITS[j][1] for j in JOINTS):
            sys.exit("범위 밖에 있는 관절이 있어 움직이지 않습니다: %s" % start)
        sign = {}
        for j in (1, 5):                                              # 범위 안에 남는 방향으로
            lo, hi = LIMITS[j]
            sign[j] = 1 if start[j] + a.deg <= hi - 2 else -1
            if not lo + 2 <= start[j] + sign[j] * a.deg <= hi - 2:
                sys.exit("%d번 %d° 에서는 %.0f° 를 움직일 여유가 없습니다." % (j, start[j], a.deg))
        print("현재 각도 1~6번: %s" % [start[j] for j in JOINTS])
        print("움직일 목표: 1번 %d -> %d°, 5번 %d -> %d° (갔다가 돌아옴). 2·3·4·6번은 그대로 둡니다."
              % (start[1], start[1] + sign[1] * a.deg, start[5], start[5] + sign[5] * a.deg))
        print("1번이 %.0f° 도는 동안 팔 전체가 %s으로 돕니다. 그쪽에 상자·물체·손이 없게 비우세요."
              % (a.deg, "왼쪽" if sign[1] > 0 else "오른쪽"))
        if not a.fake:
            try:
                ans = input("팔 주변을 비우고, 움직이려면 MOVE 입력: ")
            except EOFError:
                ans = ""
            if ans.strip() != "MOVE":
                sys.exit("취소했습니다.")
        for m in a.modes:
            print("\n[%s] %s" % (m, NAMES[m]))
            rows, end, n, late = run_mode(bus, m, start, sign, a)
            for j in (1, 5):
                mine = [(t, want, got) for t, jj, want, got in rows if jj == j]
                if mine:
                    print("  %d번 (시각 초: 예상/읽음): %s" % (j, "  ".join("%.1f: %.0f/%d" % x for x in mine)))
                    print("  %d번 예상과의 차이 최대 %.1f°" % (j, max(abs(want - got) for _, want, got in mine)))
            bad = [j for j in JOINTS if end[j]["status"] != "ok" or abs(end[j]["angle"] - start[j]) > 4]
            print("  명령 %d번 (간격을 넘긴 것 %d번), 끝난 뒤 각도 %s%s"
                  % (n, late, [end[j]["angle"] for j in JOINTS], "" if not bad else "  <- 처음 자리로 못 돌아온 관절 %s" % bad))
            if bad:
                sys.exit("처음 자리로 돌아오지 못해 멈춥니다. servo_ui 로 확인하세요.")
            if not a.fake and m != a.modes[-1]:
                try:
                    input("  어떻게 움직였는지 적어 두고, 다음으로 가려면 Enter (중단: Ctrl+C) ")
                except EOFError:
                    break
        print("\n끝. 파일 맨 위의 '보는 법' 표와 비교하세요.")
    except RuntimeError as e:
        sys.exit("[정지] %s" % e)
    except KeyboardInterrupt:
        sys.exit("\n[중단] 팔은 마지막 명령 위치에 있습니다.")
    finally:
        bus.close()
        if lock:
            lock.close()


if __name__ == "__main__":
    main()
