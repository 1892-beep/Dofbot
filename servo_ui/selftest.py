#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""가짜 팔로 servo_worker/arm_io/servo_ui를 시험한다. 실제 팔·카메라와 통신하지 않는다.

    python3 ~/src/servo_ui/selftest.py          # 작업 스레드 시험
    python3 ~/src/servo_ui/selftest.py --ui     # 화면도 띄웠다 닫아 본다(디스플레이 필요)

가짜 보드는 실제 보드처럼 '서보 N을 읽은 직후 같은 서보 N에 쓰기'를 무시한다.
"""
import argparse
import os
import queue
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arm_io import LIMITS, RAW_RANGE, DEFAULT_RAW, INVERTED  # noqa: E402
import servo_worker  # noqa: E402
from servo_worker import ServoWorker  # noqa: E402


def angle_to_raw(joint, angle):
    raw_lo, raw_hi = RAW_RANGE.get(joint, DEFAULT_RAW)
    hi = LIMITS[joint][1]
    if joint in INVERTED:
        angle = hi - angle
    return int((raw_hi - raw_lo) * angle / float(hi) + raw_lo)


class FakeBus(object):
    def __init__(self, arm):
        self.arm = arm

    def write_byte_data(self, addr, reg, value):
        self.arm.last = ("read", reg - 0x30)

    def read_word_data(self, addr, reg):
        raw = self.arm.raw(reg - 0x30)
        if raw is None:
            return 0
        return ((raw & 0xff) << 8) | (raw >> 8 & 0xff)

    def close(self):
        pass


class FakeArm(object):
    def __init__(self, start, dead=()):
        self.addr = 0x15
        self.bus = FakeBus(self)
        self.lock = threading.Lock()
        self.pos = dict(start)
        self.move = {}
        self.dead = set(dead)
        self.last = None
        self.writes, self.ignored = [], []
        self.torque = True
        self.torque_calls = []
        self.target = dict(start)          # 서보가 기억하는 마지막 목표
        self.stops = {}                    # 관절 -> 기구 한계 각도(그 아래로 못 감)

    def angle(self, j):
        with self.lock:
            if j in self.move:
                a, b, t0, dur = self.move[j]
                f = min(1.0, (time.monotonic() - t0) / dur)
                self.pos[j] = a + (b - a) * f
                if f >= 1.0:
                    del self.move[j]
            lo = self.stops.get(j)
            if lo is not None and self.pos[j] < lo:     # 기구 한계(아래쪽 각도)에 막힘
                self.pos[j] = lo
            return self.pos[j]

    def raw(self, j):
        if j in self.dead:
            return None
        return angle_to_raw(j, self.angle(j))

    def Arm_serial_servo_write(self, j, angle, ms):
        assert isinstance(angle, int) and isinstance(ms, int), "int가 아닌 인자"
        if self.last == ("read", j):
            self.ignored.append((j, angle))
            self.last = None
            return
        self.last = None
        self._go(j, angle, ms)
        self.writes.append((time.monotonic(), j, angle, ms))

    def _go(self, j, angle, ms):
        self.target[j] = float(angle)
        if self.torque:
            current = self.angle(j)
            with self.lock:
                self.move[j] = (current, float(angle), time.monotonic(), ms / 1000.0)

    def Arm_serial_servo_write6(self, s1, s2, s3, s4, s5, s6, ms):
        values = (s1, s2, s3, s4, s5, s6)
        assert all(isinstance(v, int) for v in values + (ms,)), "int가 아닌 인자"
        if s1 > 180 or s2 > 180 or s3 > 180 or s4 > 180 or s5 > 270 or s6 > 180:
            return                          # Arm_Lib처럼 명령 전체를 버림
        last, self.last = self.last, None
        for j, v in zip(range(1, 7), values):
            if last == ("read", j):         # 마지막으로 읽은 서보의 몫은 무시
                self.ignored.append((j, v))
                continue
            self._go(j, v, ms)
        self.writes.append((time.monotonic(), 0, values, ms))

    def Arm_serial_set_torque(self, on):
        self.last = None
        self.torque_calls.append(on)
        for j in range(1, 7):
            self.angle(j)                   # 진행 중 이동을 현재 위치로 확정
        with self.lock:
            self.move.clear()
        self.torque = bool(on)
        if self.torque:                     # 켜지면 기억한 목표로 간다
            for j in range(1, 7):
                if abs(self.target[j] - self.pos[j]) > 0.5:
                    with self.lock:
                        self.move[j] = (self.pos[j], self.target[j], time.monotonic(), 0.3)

    def push(self, j, delta):
        """외부 힘(손, 낙하)으로 관절이 바뀐 상황."""
        self.angle(j)
        with self.lock:
            self.move.pop(j, None)
            self.pos[j] += delta


START = {1: 90, 2: 90, 3: 90, 4: 90, 5: 90, 6: 90}
RESULTS = []


def with_j4(angle):
    start = dict(START)
    start[4] = angle
    return start


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print("{} {} {}".format("PASS" if ok else "FAIL", name, detail))


def make(execute=True, dead=(), speed=30):
    arm = FakeArm(START, dead)
    events = queue.Queue()
    w = ServoWorker(events, execute=execute, speed=speed, arm_factory=lambda: arm, lock_path=None)
    w.start()
    return arm, events, w


def drain(events):
    out = []
    while True:
        try:
            out.append(events.get_nowait())
        except queue.Empty:
            return out


def wait_idle(w, timeout=10):
    end = time.monotonic() + timeout
    time.sleep(0.3)
    while time.monotonic() < end:
        with w._mutex:
            busy = bool(w._pending)
        if w.active is None and not busy:
            return True
        time.sleep(0.05)
    return False


def connect(w):
    w.request_connect()
    end = time.monotonic() + 3
    while w.bus is None and time.monotonic() < end:
        time.sleep(0.02)
    time.sleep(0.3)


def test_read_only():
    arm, events, w = make(execute=False)
    connect(w)
    ok = not w.request_target(1, 100)
    time.sleep(0.5)
    w.shutdown()
    check("읽기 전용: 요청 거부, 쓰기 0", ok and not arm.writes, str(arm.writes))


def test_no_contact_before_connect():
    arm, events, w = make()
    time.sleep(0.5)
    w.shutdown()
    check("연결 전 통신 없음", arm.last is None and not arm.writes)


def test_move_joint6_after_read():
    arm, events, w = make()
    connect(w)
    w.request_target(6, 120)          # 1~6 읽기 직후 6번 쓰기 → 더미 읽기 필요
    idle = wait_idle(w)
    final = arm.angle(6)
    w.shutdown()
    check("6번 이동(읽기 직후 쓰기 회피)", idle and abs(final - 120) < 1 and not arm.ignored,
          "final={:.1f} ignored={} dummy={}".format(final, arm.ignored, w.bus and w.bus.dummy_reads))


def test_sequential():
    arm, events, w = make()
    connect(w)
    w.request_target(1, 110)
    w.request_target(2, 70)
    idle = wait_idle(w)
    w.shutdown()
    t1 = [t + ms / 1000.0 for t, j, a, ms in arm.writes if j == 1]
    t2 = [t for t, j, a, ms in arm.writes if j == 2]
    seq = bool(t1) and bool(t2) and min(t2) >= max(t1)
    check("두 관절 요청은 순서대로 하나씩", idle and seq and abs(arm.angle(1) - 110) < 1
          and abs(arm.angle(2) - 70) < 1, "writes={}".format([(j, a) for _, j, a, _ in arm.writes]))


def test_speed_limit():
    arm, events, w = make(speed=20)
    connect(w)
    w.request_target(1, 150)
    wait_idle(w)
    w.shutdown()
    _, j, a, ms = arm.writes[0]
    check("속도 제한 20°/초", ms >= 60 / 20.0 * 1000 - 50, "ms={}".format(ms))


def test_drag_stream():
    arm, events, w = make()
    connect(w)
    for a in range(91, 131, 2):       # 드래그처럼 값이 계속 바뀜
        w.request_target(1, a)
        time.sleep(0.03)
    idle = wait_idle(w)
    w.shutdown()
    check("드래그 연속 요청 → 최종 목표 도달", idle and abs(arm.angle(1) - 129) < 1 and not arm.ignored,
          "writes={} final={:.1f}".format(len(arm.writes), arm.angle(1)))


def test_drift_fault():
    arm, events, w = make()
    connect(w)
    arm.push(3, -20)                  # 3번이 예고 없이 내려감
    time.sleep(0.6)
    before = len(arm.writes)
    w.request_target(1, 120)
    time.sleep(0.8)
    fault = w.fault
    w.shutdown()
    check("명령 없는 관절 변화 → 경고, 이후 쓰기 없음", fault is not None and len(arm.writes) == before == 0,
          str(fault))


def test_stop():
    arm, events, w = make(speed=10)
    connect(w)
    w.request_target(1, 170)
    time.sleep(1.5)
    w.request_stop()
    time.sleep(0.8)
    a = arm.angle(1)
    time.sleep(1.0)
    b = arm.angle(1)
    w.shutdown()
    check("정지 → 그 자리에 멈춤", 95 < a < 140 and abs(a - b) < 1.5, "a={:.1f} b={:.1f}".format(a, b))


def test_dead_joint():
    arm, events, w = make(dead=(6,))
    connect(w)
    w.request_target(6, 100)
    w.request_target(1, 100)
    wait_idle(w)
    usable = [j for j in w.baseline if w.baseline[j] is not None]
    w.shutdown()
    check("응답 없는 관절은 사용 안 함", 6 not in usable and all(j != 6 for _, j, _, _ in arm.writes)
          and abs(arm.angle(1) - 100) < 1 and w.fault is None, "usable={}".format(usable))


def test_limits():
    arm, events, w = make()
    ok = not w.request_target(1, 181) and not w.request_target(5, -1) and w.request_target(5, 270)
    w.shutdown()
    check("범위 밖 목표 거부(5번은 270까지)", ok)


def test_joint4_extended():
    arm, events, w = make()
    connect(w)
    refused = not w.request_target(4, -48)
    w.request_target(4, -47)
    idle = wait_idle(w, timeout=20)
    sent = [a for _, j, a, _ in arm.writes if j == 4]
    w.shutdown()
    check("4번 하한 -47° 허용·-48° 거부·실제 이동", refused and idle and abs(arm.angle(4) + 47) < 1
          and min(sent) == -47 and w.fault is None,
          "end={:.1f} sent_min={} fault={}".format(arm.angle(4), min(sent) if sent else None, w.fault))


def test_ignored_detect():
    """보드가 명령을 무시하면 로그로 알린다(더미 읽기를 끈 상태를 흉내)."""
    arm, events, w = make()
    connect(w)
    real = arm.Arm_serial_servo_write
    arm.Arm_serial_servo_write = lambda j, a, ms: arm.ignored.append((j, a))
    w.request_target(4, 100)          # 10° (MAX_LAG보다 작아 경고 대신 '무시' 판정으로 가야 함)
    time.sleep(0.3 + 10 / 30.0 + servo_worker.SETTLE + 0.8)
    logs = [d for k, d in drain(events) if k == "log"]
    w.shutdown()
    arm.Arm_serial_servo_write = real
    check("무시된 명령 감지(작은 이동)", any("무시" in m for m in logs), str(logs[-1:]))


def test_torque_off_on():
    arm, events, w = make()
    connect(w)
    w.request_target(6, 120)          # 서보 6이 목표 120을 기억하게 한다
    wait_idle(w)
    w.request_torque(False)
    time.sleep(0.5)
    off_ok = arm.torque is False and w.torque is False and not w.request_target(1, 100)
    writes_before = len(arm.writes)
    arm.push(2, +20)                  # 토크가 꺼진 동안 손으로 옮김
    arm.push(6, -60)
    time.sleep(0.8)
    synced = [d for k, d in drain(events) if k == "sync"]
    hand_ok = w.fault is None and len(arm.writes) == writes_before and any(d.get(2) == 110 for d in synced)
    w.request_torque(True)
    time.sleep(2.0)
    j2, j6 = arm.angle(2), arm.angle(6)
    on_ok = arm.torque is True and w.torque is True and w.fault is None and abs(j2 - 110) < 1.5 and abs(j6 - 60) < 1.5
    w.request_target(1, 100)
    idle = wait_idle(w)
    move_ok = idle and abs(arm.angle(1) - 100) < 1
    w.shutdown()
    check("토크 끄기 → 손으로 옮김 → 켜기(튀지 않음) → 이동", off_ok and hand_ok and on_ok and move_ok,
          "off={} hand={} on={} move={} j2={:.1f} j6={:.1f} ignored={} torque={}".format(
              off_ok, hand_ok, on_ok, move_ok, j2, j6, arm.ignored, arm.torque_calls))


def test_torque_on_refused():
    arm, events, w = make()
    connect(w)
    w.request_torque(False)
    time.sleep(0.4)
    arm.push(1, +100)                 # 190°: 상한 밖
    time.sleep(0.4)
    w.request_torque(True)
    time.sleep(0.8)
    logs = [d for k, d in drain(events) if k == "log"]
    w.shutdown()
    check("범위 밖 관절이 있으면 토크 켜기 거부", arm.torque is False and arm.torque_calls == [0]
          and any("거부" in m for m in logs), str(logs[-1:]))


def test_torque_read_only():
    arm, events, w = make(execute=False)
    connect(w)
    ok = not w.request_torque(False)
    time.sleep(0.4)
    w.shutdown()
    check("읽기 전용: 토크 명령 없음", ok and not arm.torque_calls)


def run_range(arm, argv):
    """joint4_range.main()을 가짜 팔로 실행하고 (종료 코드, JSON)을 돌려준다."""
    import io
    import json
    import joint4_range
    joint4_range.make_arm = lambda: arm
    joint4_range.HARDWARE_LOCK = "/nonexistent"
    old_argv, old_out, old_err = sys.argv, sys.stdout, sys.stderr
    sys.argv, sys.stdout, sys.stderr = ["joint4_range.py"] + argv, io.StringIO(), io.StringIO()
    try:
        joint4_range.main()
        code = 0
    except SystemExit as exc:
        code = exc.code
    finally:
        out = sys.stdout.getvalue()
        sys.argv, sys.stdout, sys.stderr = old_argv, old_out, old_err
    return code, json.loads(out)


def test_range_dry_run():
    arm = FakeArm(with_j4(5))
    code, res = run_range(arm, [])
    check("4번 범위 측정: 실행 옵션 없으면 쓰기 없음", code == 0 and res["dry_run"] and not arm.writes, str(code))


def test_range_stop():
    arm = FakeArm(with_j4(5))
    arm.stops[4] = -18
    code, res = run_range(arm, ["--execute"])
    p = res.get("probe", {})
    end4 = arm.angle(4)
    check("4번 범위 측정: 기구 한계 -18° 찾고 시작 위치 복귀",
          code == 0 and p.get("blocked") and abs(p["limit_deg"] + 18) <= 1 and abs(end4 - 5) < 1.5
          and res["recommended_min_deg"] == p["limit_deg"] + 5 and not arm.ignored,
          "code={} probe={} end4={:.1f} ignored={}".format(code, p, end4, arm.ignored))


def test_range_torque_off():
    arm = FakeArm(with_j4(5))
    arm.torque = False
    code, res = run_range(arm, ["--execute"])
    check("4번 범위 측정: 안 움직이면 한계로 판정 안 함", code == 1 and "움직이지 않음" in res.get("error", ""),
          str(res.get("error")))


def test_range_other_joint():
    class Sagging(FakeArm):
        def angle(self, j):
            a = FakeArm.angle(self, j)
            if j == 4 and a < -8 and not getattr(self, "sagged", False):
                self.sagged = True
                self.push(3, -20)
            return a
    arm = Sagging(with_j4(5))
    code, res = run_range(arm, ["--execute"])
    stopped = res.get("stopped_at")
    later = arm.angle(4)
    time.sleep(0.5)
    check("4번 범위 측정: 다른 관절 변화 시 그 자리에서 멈춤",
          code == 1 and "3번" in res.get("error", "") and stopped is not None and abs(arm.angle(4) - later) < 1,
          "error={} stopped={}".format(res.get("error"), stopped))


def test_ui():
    import tkinter as tk
    import servo_ui
    arm = FakeArm(START)
    events = queue.Queue()
    w = ServoWorker(events, execute=True, speed=30, arm_factory=lambda: arm, lock_path=None)
    root = tk.Tk()
    app = servo_ui.ServoUI(root, w, events, camera=None)
    w.start()

    def pump(sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            root.update()
            time.sleep(0.02)

    pump(0.3)
    no_write_before = not arm.writes
    app.connect()
    pump(0.8)
    synced = app.ui_target.get(1) == 90 and app.scales[1].get() == 90
    no_write_after_sync = not arm.writes        # 동기화(set)로 명령이 나가면 안 됨
    locked = str(app.scales[1].cget("state")) == "disabled"
    app.allow.set(True)
    app.on_allow()
    pump(0.2)
    app.scales[1].set(100)                       # 사용자가 드래그한 것처럼
    app.ui_target.pop(1, None)
    app.on_slide(1, "100")
    pump(1.5)
    moved = abs(arm.angle(1) - 100) < 1
    app.confirm = lambda title, text: False      # 확인 창에서 취소
    app.torque_off()
    pump(0.4)
    cancel_ok = arm.torque is True
    app.confirm = lambda title, text: True
    app.torque_off()
    pump(0.6)
    off_locked = arm.torque is False and str(app.scales[1].cget("state")) == "disabled" \
        and "토크 꺼짐" in app.banner.get()
    arm.push(3, +15)
    pump(0.8)
    follows = app.scales[3].get() == 105
    app.torque_on()
    pump(1.8)
    on_ok = arm.torque is True and str(app.scales[1].cget("state")) == "normal" and abs(arm.angle(3) - 105) < 1.5
    app.close()
    check("화면: 연결·동기화 중 쓰기 없음, 잠금, 슬라이더 이동",
          no_write_before and synced and no_write_after_sync and locked and moved,
          "synced={} locked={} moved={} writes={}".format(synced, locked, moved, arm.writes[:1]))
    check("화면: 토크 끄기 취소·끄기 잠금·슬라이더 추종·켜기", cancel_ok and off_locked and follows and on_ok,
          "cancel={} off={} follows={} on={}".format(cancel_ok, off_locked, follows, on_ok))


def test_ui_home():
    import tkinter as tk
    import servo_ui
    start = {1: 60, 2: 120, 3: 40, 4: 30, 5: 89, 6: 70}      # 5번은 이미 홈(89) → 건너뜀
    arm = FakeArm(start)
    events = queue.Queue()
    w = ServoWorker(events, execute=True, speed=30, arm_factory=lambda: arm, lock_path=None)
    root = tk.Tk()
    app = servo_ui.ServoUI(root, w, events, camera=None)
    w.start()

    def pump(sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            root.update()
            time.sleep(0.02)

    app.connect()
    pump(0.8)
    app.go_home()                                  # 이동 허용 전: 거부
    pump(0.3)
    refused_locked = not arm.writes
    app.allow.set(True)
    app.on_allow()
    pump(0.3)
    app.confirm = lambda title, text: False
    app.go_home()
    pump(0.5)
    cancel_ok = not arm.writes
    prompts = []
    app.confirm = lambda title, text: prompts.append(text) or True
    app.go_home()
    pump(0.4)
    app.go_home()                                  # 이동 중 다시 누름: 거부(요청 중복 없음)
    pump(8.0)
    order = []
    for _, j, _, _ in arm.writes:
        if not order or order[-1] != j:
            order.append(j)
    end = {j: round(arm.angle(j)) for j in range(1, 7)}
    app.close()
    ok = (refused_locked and cancel_ok and order == [1, 2, 3, 4] and end == {1: 87, 2: 94, 3: 19, 4: 0, 5: 89, 6: 70}
          and len(prompts) == 1 and "5번" not in prompts[0] and w.fault is None)
    check("화면: 홈 복귀(잠금·취소·1→4 순서·5번 건너뜀·6번 유지·중복 거부)", ok,
          "order={} end={} fault={}".format(order, end, w.fault))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ui", action="store_true")
    args = parser.parse_args()
    tests = [test_no_contact_before_connect, test_read_only, test_limits, test_joint4_extended,
             test_move_joint6_after_read,
             test_sequential, test_speed_limit, test_drag_stream, test_drift_fault, test_stop,
             test_dead_joint, test_ignored_detect, test_torque_read_only, test_torque_off_on,
             test_torque_on_refused, test_range_dry_run, test_range_stop, test_range_torque_off,
             test_range_other_joint]
    if args.ui:
        tests.append(test_ui)
        tests.append(test_ui_home)
    for t in tests:
        t()
    print("{}/{} 통과".format(sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
