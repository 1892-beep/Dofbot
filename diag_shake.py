#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""어느 관절이 움직일 때 팔이 떨리는지 재기. Python 3.6 호환.

2026-11-26 실물: 이어서 움직이는 방식(l2_sort_v2 TrajRunner)에서 팔이 다른 관절의 움직임에 반동으로 떨리는 것처럼 보인다.
명령 간격은 정상이고(로그: 평균 100 ms, 늦음 0번) 명령값도 매끄러워서, 눈 대신 숫자로 본다.
관절을 하나씩만 움직이면서, 그동안 **서 있는 관절들**의 위치를 약 0.02초마다 읽어 얼마나 흔들렸는지(최대-최소) 잰다.

  관절마다 두 가지로 한 번씩 갔다가 돌아온다
    한번에  write6 한 번으로 가고 한 번으로 돌아옴 (서보가 스스로 보간)
    이어서  0.1초마다 목표를 이어 보냄 (TrajRunner 와 같은 방식. --fine 이면 0.01° 단위, 없으면 1° 정수)

    python3 ~/src/diag_shake.py                       # 계획만 출력 (팔과 통신하지 않음)
    python3 ~/src/diag_shake.py --execute             # 1~6번을 읽고, MOVE 를 입력하면 1 -> 2 -> 3 -> 4번 순서로
    python3 ~/src/diag_shake.py --execute --joints 2 3 --deg 15 --speed 30

결과는 화면의 표와 ~/src/l2_sort_v2/runs/shake_날짜_시각.csv (읽은 값 전부. git 에 올라가지 않음).
표의 값은 서 있는 관절이 그 구간에서 움직인 폭(도)이다. 가만히 있을 때의 폭(읽기 잡음)과 비교해서 본다.
  어느 관절을 움직일 때 다른 관절의 폭이 커지는가   -> 그 관절의 움직임이 떨림의 원인
  '한번에' 는 작고 '이어서' 만 큰가                 -> 목표를 이어 보내는 방식이 원인 (서보가 0.1초마다 속도를 새로 잡음)
  둘 다 큰가                                      -> 그 관절이 움직이는 것 자체의 반동 (가감속, 유격)
서보의 위치 센서로 재므로 링크가 휘는 떨림은 안 잡히고, 서보 축이 실제로 밀린 만큼만 잡힌다. 눈으로 본 것과 함께 판단한다.

2026-11-26 추가: **움직이는 관절 자신**의 위치도 함께 읽어, 0.05초 구간마다의 속도가 얼마나 고른지 본다(순항 구간의 최저·평균·최고).
  '한번에' 는 고르고 '이어서' 는 들쭉날쭉  -> 0.1초마다 새 목표를 받을 때 서보가 속도를 새로 잡는 것 (명령 방식의 문제)
  둘 다 들쭉날쭉                          -> 서보 자체가 그 속도에서 고르게 못 도는 것
속도 45°/s 까지 잴 수 있다 (--speed 45 --deg 30 처럼 각도를 키워야 순항 구간이 생긴다).

2·3·4번은 그리퍼 끝 높이가 바뀐다. 끝이 올라가는 방향으로만 움직이고, 기구학으로 계산한 끝 높이가 낮아지면 그 관절은 건너뛴다.
관측 자세에서 실행한다. src/CLAUDE.md 이동 규칙: 한 번에 한 관절만 움직인다(다만 write6 으로 보내는 예외 방식). hardware.lock 단독 점유,
속도 상한 45°/s(l2_sort_v2 의 motion.max_speed 와 같게, 2026-11-26), 읽은 직후 같은 서보 쓰기 방지(ServoBus), 서 있어야 할 관절이 6° 넘게 움직이거나 읽지 못하면 읽은 위치에 멈춤.
servo_ui·sort_ui 는 닫고 실행한다.
"""
from __future__ import print_function
import argparse
import datetime
import io
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "servo_ui"))
sys.path.insert(0, os.path.join(HERE, "calib", "homography"))

TICK, AHEAD = 0.1, 0.2      # TrajRunner 와 같은 명령 간격·이동 시간 (초)
RAMP = 0.4                  # 이어서 보낼 때 출발·도착의 가속·감속 시간 (초)
REST = 0.6                  # 가서 쉬는 시간 (초)
DRIFT = 6.0                 # 서 있어야 할 관절이 이만큼 넘게 움직이면 멈춘다 (deg)
RAW_PER_DEG = 2200.0 / 180  # 서보 위치값 1도당 칸 수 (1~4번·6번)


def one_way(t, total, speed):
    dur = total / speed + RAMP
    t = min(dur, max(0.0, t))

    def ramp(u):
        return u ** 3 * (1.0 - 0.5 * u)
    if t < RAMP:
        return speed * RAMP * ramp(t / RAMP)
    if t <= dur - RAMP:
        return 0.5 * speed * RAMP + speed * (t - RAMP)
    return total - speed * RAMP * ramp((dur - t) / RAMP)


def tip_z(s5):
    import dofbot_kin as K
    return K.fk(K.servo_to_q([float(v) for v in s5]))[2]


def send(bus, vals, ms, fine):
    """ServoBus.write6 과 같은 순서. fine 이면 각도를 0.01° 로 (정수로 자르지 않음)"""
    from arm_io import JOINTS, LIMITS
    if not fine:
        return bus.write6({j: int(round(v)) for j, v in vals.items()}, ms)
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


class Sampler(object):
    """서 있는 관절들을 차례로 읽어 (시각, 관절, 위치값, 각도) 를 모은다"""

    def __init__(self, bus, watch, start, rows, tag, mover=None):
        self.bus, self.start, self.rows, self.tag, self.mover = bus, start, rows, tag, mover
        self.watch = [q for w in watch for q in (mover, w)] if mover else list(watch)   # 움직이는 관절을 한 번 걸러 한 번씩 읽는다
        self.k, self.t0 = 0, time.monotonic()

    def once(self):
        from arm_io import JOINTS
        j = self.watch[self.k % len(self.watch)]
        self.k += 1
        r = self.bus.read(j)
        if r["status"] == "ok" and j == self.mover:                    # 움직이는 관절은 위치만 기록한다
            self.rows.append((self.tag, time.monotonic() - self.t0, j, r["raw"], r["angle"]))
            return
        if r["status"] != "ok" or abs(r["angle"] - self.start[j]) > DRIFT:
            allr = self.bus.read_all()
            if all(x["status"] == "ok" for x in allr.values()):
                self.bus.write6({q: int(allr[q]["angle"]) for q in JOINTS}, 200)
            raise RuntimeError("서 있어야 할 %d번이 %s° (%s, 시작 %d°) - 읽은 위치에 멈춤" % (j, r["angle"], r["status"], self.start[j]))
        self.rows.append((self.tag, time.monotonic() - self.t0, j, r["raw"], r["angle"]))

    def until(self, deadline):
        while time.monotonic() < deadline - 0.006:
            self.once()


def spread(rows, tag, joint):
    """그 구간에서 관절이 움직인 폭 (도). 위치값의 최대-최소"""
    raws = [r[3] for r in rows if r[0] == tag and r[2] == joint]
    return (max(raws) - min(raws)) / RAW_PER_DEG if len(raws) >= 3 else None, len(raws)


def speeds(rows, tag, joint, top):
    """움직이는 관절의 0.05초 구간별 속도(도/초) 가운데 순항 구간(최고 속도의 70% 이상으로 도는 곳)의 (최저, 평균, 최고, 구간 수).
    읽은 위치값의 차이로 구한다. 위치값 한 칸이 0.08° 라 0.05초 구간의 속도는 약 ±2°/s 까지는 잡음이다."""
    pts = [(r[1], r[3]) for r in rows if r[0] == tag and r[2] == joint]
    per = RAW_PER_DEG if joint != 5 else (3700 - 380) / 270.0
    out, i = [], 0
    for k in range(1, len(pts)):
        if pts[k][0] - pts[i][0] >= 0.05:
            out.append(abs(pts[k][1] - pts[i][1]) / per / (pts[k][0] - pts[i][0]))
            i = k
    cruise = [v for v in out if v >= 0.7 * top]
    if len(cruise) < 3:
        return None
    return min(cruise), sum(cruise) / len(cruise), max(cruise), len(cruise)


def steps(rows, tag, joint):
    """움직이는 관절이 실제로 어떻게 갔는지: (같은 위치값에 머문 가장 긴 시간 ms, 한 번에 뛴 가장 큰 폭 도). 움직이는 동안만 본다.
    고르게 돌면 머문 시간이 짧고 뛴 폭이 작다. 섰다가 한꺼번에 가면(끊김) 둘 다 크다.
    읽기가 40 ms 넘게 비는 곳은 뺀다. 쓰기 직후의 첫 읽기는 응답이 없어 50 ms 뒤에 다시 읽으므로 '이어서' 에서는 명령마다
    약 90 ms 씩 읽기가 빈다. 그 사이에 간 거리를 '한 번에 뛴 것'으로 세면 고르게 돌아도 끊긴 것처럼 나온다(2026-11-26 에 이것 때문에
    잘못 읽었다)."""
    pts = [(r[1], r[3]) for r in rows if r[0] == tag and r[2] == joint]
    per = RAW_PER_DEG if joint != 5 else (3700 - 380) / 270.0
    if len(pts) < 10:
        return None
    lo, hi = min(p[1] for p in pts), max(p[1] for p in pts)
    span = hi - lo
    dwell, jump, since = 0.0, 0, None
    for (t0, r0), (t1, r1) in zip(pts, pts[1:]):
        inside = lo + 0.1 * span < r0 < hi - 0.1 * span                # 양 끝(멈춰 있는 곳)은 뺀다
        if t1 - t0 > 0.04:                                            # 읽기가 빈 곳은 세지 않는다
            since = None
            continue
        if r1 != r0:
            if inside:
                jump = max(jump, abs(r1 - r0))
                if since is not None:
                    dwell = max(dwell, t1 - since)
            since = t1
        elif not inside:
            since = None
    return dwell * 1000, jump / per


def run_joint(bus, mover, sign, start, a, rows):
    from arm_io import JOINTS
    watch = [j for j in JOINTS if j != mover and j != 6]
    base = {j: float(start[j]) for j in JOINTS}
    go = a.deg / a.speed
    out = {}
    tag = "%d번 가만히" % mover                                        # 읽기 잡음 기준
    s = Sampler(bus, watch, start, rows, tag)
    s.until(time.monotonic() + 1.2)
    out["가만히"] = tag

    tag = "%d번 한번에" % mover
    s = Sampler(bus, watch, start, rows, tag, mover)
    ms = int(go * 1000)
    for target in (start[mover] + sign * a.deg, start[mover]):
        vals = dict(base)
        vals[mover] = target
        bus.write6({j: int(round(v)) for j, v in vals.items()}, ms)
        s.until(time.monotonic() + go + REST)
    out["한번에"] = tag

    tag = "%d번 이어서" % mover
    s = Sampler(bus, watch, start, rows, tag, mover)
    one = go + RAMP
    dur = 2 * one + REST
    t0 = time.monotonic()
    while True:
        now = time.monotonic()
        t = now - t0
        ta = t + a.ahead
        d = one_way(ta, a.deg, a.speed) if ta <= one + REST else a.deg - one_way(ta - one - REST, a.deg, a.speed)
        vals = dict(base)
        vals[mover] = start[mover] + sign * d
        send(bus, vals, int(a.ahead * 1000), a.fine)
        if t >= dur:
            break
        s.until(now + a.tick)
        time.sleep(max(0.0, a.tick - (time.monotonic() - now)))
    bus.write6({j: int(start[j]) for j in JOINTS}, 300)
    s.until(time.monotonic() + REST)
    out["이어서"] = tag
    return watch, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true", help="실제로 팔을 움직인다")
    p.add_argument("--joints", nargs="+", type=int, default=[1, 2, 3, 4], choices=[1, 2, 3, 4, 5], help="움직여 볼 관절 (기본 1 2 3 4)")
    p.add_argument("--deg", type=float, default=12.0, help="움직일 각도 (기본 12, 5~40. 끝이 내려가거나 범위를 넘는 관절은 건너뜀)")
    p.add_argument("--speed", type=float, default=20.0, help="deg/s (기본 20, 5~45)")
    p.add_argument("--fine", action="store_true", help="이어서 보낼 때 0.01° 단위로 (기본은 1° 정수 = 지금 sort_config.json 의 fine false)")
    p.add_argument("--tick", type=float, default=TICK, help="이어서 보낼 때 명령 간격 초 (기본 0.1 = TrajRunner)")
    p.add_argument("--ahead", type=float, default=AHEAD, help="이어서 보낼 때 몇 초 뒤의 위치를 목표로 보낼지 = write6 이동 시간 (기본 0.2 = TrajRunner)")
    p.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if not (5 <= a.deg <= 40 and 5 <= a.speed <= 45 and 0.05 <= a.tick <= 0.5 and 0.05 <= a.ahead <= 1.5):
        sys.exit("값 범위: --deg 5~40, --speed 5~45, --tick 0.05~0.5, --ahead 0.05~1.5")
    print("계획: %s번을 하나씩 %.0f° 갔다가 돌아옴 (%.0f°/s). 관절마다 가만히 1.2초 -> 한번에 -> 이어서(%s, 간격 %.2f초, 이동 시간 %.2f초), 약 %.0f초씩"
          % (" ".join(str(j) for j in a.joints), a.deg, a.speed, "0.01°" if a.fine else "1° 정수", a.tick, a.ahead,
             1.2 + 4 * (a.deg / a.speed) + 4 * REST + 2 * RAMP))
    if not a.execute:
        print("계획만 출력했습니다 (--execute 로 실행).")
        return
    from arm_io import ServoBus, make_arm, JOINTS, LIMITS
    lock = None
    if a.fake:
        from selftest import FakeArm

        class Fake(FakeArm):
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
    rows = []
    try:
        first = bus.read_all()
        if any(r["status"] != "ok" for r in first.values()):
            sys.exit("각도를 읽지 못한 관절이 있어 움직이지 않습니다: %s" % {j: r["status"] for j, r in first.items()})
        start = {j: int(first[j]["angle"]) for j in JOINTS}
        if any(not LIMITS[j][0] <= start[j] <= LIMITS[j][1] for j in JOINTS):
            sys.exit("범위 밖에 있는 관절이 있어 움직이지 않습니다: %s" % start)
        s5 = [start[j] for j in (1, 2, 3, 4, 5)]
        z0 = tip_z(s5)
        print("현재 각도 1~6번: %s, 계산한 그리퍼 끝 높이 %.0f mm" % ([start[j] for j in JOINTS], z0))
        plan = []
        for j in a.joints:
            best = None
            for sign in (+1, -1):
                lo, hi = LIMITS[j]
                if not lo + 2 <= start[j] + sign * a.deg <= hi - 2:
                    continue
                zs = []
                for k in range(0, 11):
                    q = list(s5)
                    q[j - 1] = start[j] + sign * a.deg * k / 10.0
                    zs.append(tip_z(q))
                if min(zs) >= z0 - 3.0 and min(zs) >= 50.0 and (best is None or min(zs) > best[1]):
                    best = (sign, min(zs), max(zs))
            if best is None:
                print("  %d번: 끝이 내려가지 않는 방향이 없거나 범위 여유가 없어 건너뜁니다." % j)
                continue
            plan.append((j, best[0]))
            print("  %d번: %d -> %d° (끝 높이 %.0f ~ %.0f mm)" % (j, start[j], start[j] + best[0] * a.deg, best[1], best[2]))
        if not plan:
            sys.exit("움직일 수 있는 관절이 없습니다. 관측 자세에서 실행하세요.")
        if not a.fake:
            try:
                ans = input("팔 주변(위·옆)을 비우고, 움직이려면 MOVE 입력: ")
            except EOFError:
                ans = ""
            if ans.strip() != "MOVE":
                sys.exit("취소했습니다.")
        table, movers = [], []
        for j, sign in plan:
            print("\n[%d번을 움직이는 중]" % j)
            watch, tags = run_joint(bus, j, sign, start, a, rows)
            end = bus.read_all()
            bad = [q for q in JOINTS if end[q]["status"] != "ok" or abs(end[q]["angle"] - start[q]) > 4]
            for w in watch:
                vals = [spread(rows, tags[k], w)[0] for k in ("가만히", "한번에", "이어서")]
                table.append((j, w, vals, spread(rows, tags["이어서"], w)[1]))
                print("  서 있는 %d번이 움직인 폭: 가만히 %s, 한번에 %s, 이어서 %s (도)"
                      % ((w,) + tuple("%.2f" % v if v is not None else "-" for v in vals)))
            for k in ("한번에", "이어서"):
                sp = speeds(rows, tags[k], j, a.speed)
                movers.append((j, k, sp))
                print("  움직이는 %d번의 순항 속도 (%s): %s" % (j, k, "최저 %.0f, 평균 %.0f, 최고 %.0f 도/초 (0.05초 구간 %d개)" % sp if sp else "순항 구간이 짧아 못 구함 (--deg 를 키운다)"))
                st = steps(rows, tags[k], j)
                if st:
                    print("  움직이는 %d번이 간 모양 (%s): 같은 자리에 머문 최장 %.0f ms, 한 번에 뛴 최대 %.2f°" % ((j, k) + st))
            if bad:
                print("  처음 자리로 못 돌아온 관절 %s - 멈춥니다." % bad)
                break
        print("\n요약 (서 있는 관절이 움직인 폭, 도. 가만히 있을 때보다 0.3° 넘게 커진 것만)")
        hits = [(j, w, v) for j, w, v, _ in table if v[0] is not None and any(x is not None and x > v[0] + 0.3 for x in v[1:])]
        for j, w, v in sorted(hits, key=lambda h: -max(x for x in h[2][1:] if x is not None)):
            print("  %d번을 움직일 때 %d번: 가만히 %.2f, 한번에 %.2f, 이어서 %.2f" % (j, w, v[0], v[1] or 0, v[2] or 0))
        if not hits:
            print("  없음 - 서보 축은 밀리지 않았다. 떨림이 눈에 보였다면 링크가 휘거나 유격에서 나는 것이다.")
    except RuntimeError as e:
        print("[정지] %s" % e)
    except KeyboardInterrupt:
        print("\n[중단] 팔은 마지막 명령 위치에 있습니다.")
    finally:
        if rows and not a.fake:
            try:
                d = os.path.join(HERE, "l2_sort_v2", "runs")
                if not os.path.isdir(d):
                    os.makedirs(d)
                path = os.path.join(d, "shake_%s.csv" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
                with io.open(path, "w", encoding="utf-8") as f:
                    f.write(u"구간,시각,관절,위치값,각도\n")
                    for r in rows:
                        f.write(u"%s,%.4f,%d,%d,%d\n" % r)
                print("읽은 값 %d개 저장: %s" % (len(rows), path))
            except (IOError, OSError) as e:
                print("저장 실패: %s" % e)
        bus.close()
        if lock:
            lock.close()


if __name__ == "__main__":
    main()
