#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""서보 통신 전용 스레드. 팔과의 I2C 통신은 모두 이 스레드 하나에서만 한다. Python 3.6 호환.

화면(servo_ui.py)은 request_*()로 요청만 넣고, 결과는 events 큐로 받는다.
  ("log", 문자열) / ("readings", {관절: 읽기}) / ("state", {...}) / ("sync", {관절: 각도})

안전 동작 (src/CLAUDE.md 기준)
- execute=False이면 이동 명령을 하나도 보내지 않는다.
- 연결 요청 전에는 팔과 통신하지 않는다(재부팅 직후 첫 통신 때 읽기만 해도 팔이 움직일 수 있음).
- 연결 시점에 위치를 못 읽었거나 범위 밖인 관절은 움직이지 않는다.
- 한 번에 한 관절만 움직인다. 다른 관절 요청은 앞 관절이 끝날 때까지 기다린다.
- 속도는 speed(°/초, 최대 30)로 제한한다.
- 명령하지 않은 관절이 MAX_OTHER° 넘게 바뀌거나, 움직이는 관절이 예상 위치와 MAX_LAG° 넘게
  다르거나, 읽기에 실패하면 경고를 걸고 움직이던 관절을 읽은 위치에 멈춘다.
  경고가 걸리면 사용자가 '다시 읽기'로 풀 때까지 이동 명령을 보내지 않는다.
- 토크 끄기: 진행 중 이동과 대기 요청을 지우고 Arm_serial_set_torque(0). 꺼져 있는 동안은 이동 명령을
  보내지 않고, 손으로 옮기는 변화는 경고 대신 슬라이더에 그대로 반영한다.
- 토크 켜기: 1~6번을 모두 읽어 현재 위치를 write6으로 지정한 뒤 켠다(켜질 때 튀지 않게).
  읽지 못한 관절이나 범위 밖 관절이 있으면 켜지 않는다. 켠 뒤 MAX_OTHER° 넘게 움직인 관절이 있으면 경고.
"""
import os
import threading
import time

from arm_io import JOINTS, LIMITS, MARGIN, ServoBus, make_arm

HARDWARE_LOCK = os.path.expanduser("~/dofbot_coordination/hardware.lock")
LOOP = 0.02            # 작업 주기(초)
READ_INTERVAL = 0.2    # 1~6번 읽기 주기(초)
SEND_INTERVAL = 0.15   # 드래그 중 명령 갱신 최소 간격(초)
MIN_MS = 300           # 명령 하나의 최소 이동 시간(ms)
DEFAULT_SPEED = 20.0   # 기본 속도(°/초)
MAX_SPEED = 30.0       # 속도 상한(°/초)
TOLERANCE = 3          # 목표 도달 판정 오차(도)
SETTLE = 1.5           # 이동 시간이 지난 뒤 도달을 기다리는 시간(초)
MAX_LAG = 20           # 움직이는 관절이 예상 위치와 이만큼 다르면 경고(도)
MAX_OTHER = 5          # 명령하지 않은 관절이 이만큼 바뀌면 경고(도)
HOLD_MS = 300          # 정지 명령 이동 시간(ms)
TORQUE_SET_MS = 500    # 토크 켜기 전 현재 위치 지정 시간(ms)
TORQUE_CHECK = 0.6     # 토크를 켠 뒤 움직임을 확인하기까지 기다리는 시간(초)


class ServoWorker(threading.Thread):
    def __init__(self, events, execute=False, speed=DEFAULT_SPEED,
                 arm_factory=make_arm, lock_path=HARDWARE_LOCK):
        threading.Thread.__init__(self, name="servo-worker")
        self.daemon = True
        self.events = events
        self.execute = bool(execute)
        self.speed = max(1.0, min(float(speed), MAX_SPEED))
        self.arm_factory = arm_factory
        self.lock_path = lock_path
        self._mutex = threading.Lock()
        self._pending = {}           # 관절 -> 가장 최근 요청 각도
        self._order = []             # 요청이 들어온 관절 순서
        self._want_connect = False
        self._want_stop = False
        self._want_reset = False
        self._want_torque = None     # True/False = 켜기/끄기 요청
        self._quit = threading.Event()
        self.torque = True           # 보드가 토크 상태를 알려 주지 않으므로 켜져 있다고 가정
        self.bus = None
        self.lock_file = None
        self.readings = {}
        self.baseline = {j: None for j in JOINTS}   # None = 위치를 몰라 쓰지 않는 관절
        self.fault = None
        self.active = None
        self.cmd = None
        self.last_read_at = 0.0
        self.last_send_at = 0.0

    # ---- 화면 스레드에서 부르는 함수 ----
    def request_connect(self):
        with self._mutex:
            self._want_connect = True

    def request_torque(self, on):
        if not self.execute:
            return False
        with self._mutex:
            self._want_torque = bool(on)
        return True

    def request_target(self, joint, angle):
        if not self.execute or not self.torque or joint not in LIMITS:
            return False
        angle = int(angle)
        lo, hi = LIMITS[joint]
        if not lo <= angle <= hi:
            return False
        with self._mutex:
            self._pending[joint] = angle
            if joint not in self._order:
                self._order.append(joint)
        return True

    def request_stop(self):
        with self._mutex:
            self._want_stop = True

    def request_reset(self):
        with self._mutex:
            self._want_reset = True

    def shutdown(self):
        self._quit.set()

    # ---- 내부 ----
    def emit(self, kind, data):
        self.events.put((kind, data))

    def log(self, message):
        self.emit("log", message)

    def publish_state(self):
        with self._mutex:
            waiting = [j for j in self._order if j in self._pending and j != self.active]
        self.emit("state", {
            "connected": self.bus is not None, "execute": self.execute,
            "speed": self.speed, "fault": self.fault, "active": self.active, "torque": self.torque,
            "target": self.cmd["to"] if self.cmd else None, "waiting": waiting,
            "usable": [j for j in JOINTS if self.baseline[j] is not None]})

    def _clear_pending(self):
        with self._mutex:
            self._pending.clear()
            del self._order[:]

    def run(self):
        try:
            while not self._quit.is_set():
                if self.bus is None:
                    with self._mutex:
                        go, self._want_connect = self._want_connect, False
                    if go:
                        self._connect()
                    else:
                        self._quit.wait(0.1)
                    continue
                self.step()
                self._quit.wait(LOOP)
        except Exception as exc:
            self.fault = "통신 스레드 오류: {}".format(exc)
            self.log(self.fault + " (프로그램을 다시 시작하세요)")
        finally:
            self._close()
            self.publish_state()

    def _connect(self):
        try:
            if self.lock_path and os.path.isfile(self.lock_path):
                import fcntl
                lock = open(self.lock_path, "r")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except (IOError, OSError):
                    lock.close()
                    self.log("다른 프로그램이 팔과 통신 중입니다(hardware.lock). 그 프로그램을 끈 뒤 다시 연결하세요.")
                    self.publish_state()
                    return
                self.lock_file = lock
            self.bus = ServoBus(self.arm_factory())
        except Exception as exc:
            self.log("팔 연결 실패: {}".format(exc))
            self._close()
            self.publish_state()
            return
        self.log("연결됨. 1~6번 각도를 읽습니다. 이동 명령은 보내지 않았습니다.")
        self._resync()

    def _close(self):
        if self.bus is not None:
            self.bus.close()
            self.bus = None
        if self.lock_file is not None:
            self.lock_file.close()
            self.lock_file = None

    def _read_all(self):
        self.readings = self.bus.read_all()
        self.last_read_at = time.monotonic()
        self.emit("readings", dict(self.readings))

    def _resync(self):
        """모두 다시 읽고 기준 위치를 새로 잡는다. 경고·대기 요청을 지운다."""
        self._clear_pending()
        self.active, self.cmd, self.fault = None, None, None
        self._read_all()
        self.baseline = {j: (r["angle"] if r["status"] == "ok" else None)
                         for j, r in self.readings.items()}
        bad = ["{}번({})".format(j, self.readings[j]["status"])
               for j in JOINTS if self.baseline[j] is None]
        if bad:
            self.log("위치를 몰라 움직이지 않을 관절: " + ", ".join(bad))
        self.emit("sync", {j: a for j, a in self.baseline.items() if a is not None})
        self.publish_state()

    def step(self):
        now = time.monotonic()
        with self._mutex:
            stop, reset, torque = self._want_stop, self._want_reset, self._want_torque
            self._want_stop = self._want_reset = False
            self._want_torque = None
        if torque is False:
            self._torque_off()
            return
        if torque is True:
            self._torque_on()
            return
        if not self.torque:
            # 토크가 꺼져 있으면 명령은 보내지 않고, 손으로 옮긴 자세를 슬라이더에 반영만 한다
            if reset or stop:
                self._clear_pending()
            if now - self.last_read_at >= READ_INTERVAL:
                self._read_all()
                self.emit("sync", {j: r["angle"] for j, r in self.readings.items()
                                   if r["angle"] is not None and r["status"] == "ok"})
            return
        if reset:
            self.log("다시 읽기: 기준 위치를 새로 잡았습니다.")
            self._resync()
            return
        if stop:
            self._halt("정지 요청")
        if self.active is None and self.fault is None:
            self._pick_next()
        if self.active is not None and self.fault is None:
            self._maybe_send(now)
        if now - self.last_read_at >= READ_INTERVAL:
            self._read_all()
            self._check(time.monotonic())
        if self.active is not None and self.fault is None:
            self._maybe_finish(time.monotonic())

    def _torque_off(self):
        self._clear_pending()
        self.active, self.cmd = None, None
        self.bus.set_torque(False)
        self.torque = False
        self.log("토크 끔: 모든 관절의 힘이 풀렸습니다. 손으로 자세를 잡을 수 있고, 이동 명령은 보내지 않습니다.")
        self.publish_state()

    def _torque_on(self):
        self._read_all()
        bad = []
        for j in JOINTS:
            r = self.readings[j]
            lo, hi = LIMITS[j]
            if r["angle"] is None:
                bad.append("{}번 읽기 실패({})".format(j, r["status"]))
            elif not lo - MARGIN <= r["angle"] <= hi:
                bad.append("{}번 {}° 범위 밖".format(j, r["angle"]))
        if bad:
            self.log("토크 켜기 거부: {}. 팔을 받친 채 손으로 범위 안에 옮기거나 연결을 확인한 뒤 다시 누르세요."
                     .format(", ".join(bad)))
            self.publish_state()
            return
        before = {j: self.readings[j]["angle"] for j in JOINTS}
        again = self.bus.write6(before, TORQUE_SET_MS)   # 현재 위치를 목표로 지정
        time.sleep(0.1)
        self.bus.set_torque(True)
        self.torque = True
        time.sleep(TORQUE_CHECK)
        self.log("토크 켬: 현재 위치 {}를 지정한 뒤 켰습니다(write6 뒤 {}번 재전송)."
                 .format([before[j] for j in JOINTS], again))
        self._resync()
        moved = ["{}번 {}° → {}°".format(j, before[j], self.readings[j]["angle"]) for j in JOINTS
                 if self.readings[j]["angle"] is None or abs(self.readings[j]["angle"] - before[j]) > MAX_OTHER]
        if moved:
            self._raise_fault("토크를 켤 때 관절이 움직임: " + ", ".join(moved))

    def _hold(self, joint):
        """joint를 마지막으로 읽은 위치에 멈춘다."""
        angle = self.readings.get(joint, {}).get("angle")
        if not self.execute or angle is None:
            return None
        lo, hi = LIMITS[joint]
        angle = min(max(angle, lo), hi)
        self.bus.write(joint, angle, HOLD_MS)
        return angle

    def _halt(self, reason):
        joint = self.active
        if joint is not None and self.cmd is not None:
            self.readings[joint] = self.bus.read(joint)
            held = self._hold(joint)
            self.log("{}: {}번을 {}°에 멈춤".format(reason, joint, held))
        elif self._pending:
            self.log("{}: 대기 중인 요청을 지움".format(reason))
        self._clear_pending()
        self.active, self.cmd = None, None
        self.emit("sync", {j: r["angle"] for j, r in self.readings.items()
                           if r["angle"] is not None and self.baseline[j] is not None})
        self.publish_state()

    def _raise_fault(self, message):
        self.fault = message
        joint = self.active
        held = self._hold(joint) if joint is not None and self.cmd is not None else None
        extra = " {}번을 {}°에 멈춤.".format(joint, held) if held is not None else ""
        self.log("경고: {}.{} 확인 후 '다시 읽기'를 누르세요.".format(message, extra))
        self._clear_pending()
        self.active, self.cmd = None, None
        self.emit("sync", {j: r["angle"] for j, r in self.readings.items()
                           if r["angle"] is not None and self.baseline[j] is not None})
        self.publish_state()

    def _pick_next(self):
        with self._mutex:
            while self._order and self._order[0] not in self._pending:
                self._order.pop(0)
            joint = self._order[0] if self._order else None
            if joint is not None and self.baseline[joint] is None:
                self._pending.pop(joint, None)
                self._order.pop(0)
                unknown, joint = joint, None
            else:
                unknown = None
        if unknown is not None:
            self.log("{}번은 위치를 몰라 움직이지 않습니다.".format(unknown))
        if joint is not None:
            self.active, self.cmd = joint, None
            self.publish_state()

    def _maybe_send(self, now):
        joint = self.active
        with self._mutex:
            target = self._pending.get(joint)
        if target is None:
            return
        if self.cmd is not None and target == self.cmd["to"]:
            with self._mutex:
                if self._pending.get(joint) == target:
                    del self._pending[joint]
            return
        if now - self.last_send_at < SEND_INTERVAL:
            return
        current = self.readings[joint]["angle"]
        if current is None:
            return
        with self._mutex:
            if self._pending.get(joint) == target:
                del self._pending[joint]
        ms = max(MIN_MS, int(abs(target - current) / self.speed * 1000))
        self.bus.write(joint, target, ms)
        first = self.cmd["first"] if self.cmd else current
        self.cmd = {"to": target, "from": current, "first": first, "t0": now, "ms": ms}
        self.last_send_at = now
        self.publish_state()

    def _check(self, now):
        problems = []
        for j in JOINTS:
            base = self.baseline[j]
            if base is None:
                continue
            angle = self.readings[j]["angle"]
            if angle is None:
                problems.append("{}번 읽기 실패({})".format(j, self.readings[j]["status"]))
            elif j == self.active and self.cmd is not None:
                c = self.cmd
                frac = min(1.0, (now - c["t0"]) / (c["ms"] / 1000.0))
                want = c["from"] + (c["to"] - c["from"]) * frac
                if abs(angle - want) > MAX_LAG:
                    problems.append("{}번 예상 {:.0f}°, 실제 {}°".format(j, want, angle))
            elif abs(angle - base) > MAX_OTHER:
                problems.append("명령하지 않은 {}번이 {}° → {}°로 바뀜".format(j, base, angle))
        if problems:
            self._raise_fault(", ".join(problems))

    def _maybe_finish(self, now):
        c, joint = self.cmd, self.active
        if c is None:
            return
        with self._mutex:
            if joint in self._pending:
                return
        deadline = c["t0"] + c["ms"] / 1000.0
        if self.last_read_at < deadline:
            return
        angle = self.readings[joint]["angle"]
        if angle is None:
            return
        if abs(angle - c["to"]) <= TOLERANCE:
            self.log("{}번 → {}° 완료 (읽은 값 {}°)".format(joint, c["to"], angle))
        elif now >= deadline + SETTLE:
            if abs(c["to"] - c["first"]) > TOLERANCE and abs(angle - c["first"]) <= 1:
                self.log("{}번이 움직이지 않았습니다. 명령이 무시된 것 같습니다 (읽은 값 {}°).".format(joint, angle))
            else:
                self.log("{}번 목표 {}° 미도달 (읽은 값 {}°)".format(joint, c["to"], angle))
            self.emit("sync", {joint: angle})
        else:
            return
        for j in JOINTS:
            if self.baseline[j] is not None and self.readings[j]["angle"] is not None:
                self.baseline[j] = self.readings[j]["angle"]
        self.active, self.cmd = None, None
        self.publish_state()
