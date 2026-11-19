#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4번 서보를 raw 3100(0°) 밖으로 조금씩 움직여 실제 기구 한계를 잰다. Python 3.6 호환.

    python3 ~/src/servo_ui/joint4_range.py              # 현재 각도와 계획만 출력 (움직이지 않음)
    python3 ~/src/servo_ui/joint4_range.py --execute    # 실제 측정

방식(demo/gripper_range.py와 같은 판정):
- 1°(raw 약 12)씩 0° 아래로 내리고 매번 다시 읽는다.
- 읽은 값이 명령보다 raw LAG_RAW 넘게 뒤처지면(다시 읽어도 그대로면) 걸린 것으로 본다.
  바로 읽은 위치로 명령해 미는 힘을 끊고, BACKOFF_DEG만큼 안쪽으로 물러난다.
  이전 6번 서보가 한계에서 계속 밀다 과전류로 고장 났으므로, 걸린 채 명령을 유지하는 시간을 짧게 한다.
- 다른 관절이 MAX_OTHER° 넘게 바뀌면(충돌·처짐) 4번을 읽은 위치에 멈추고 끝낸다.
- 걸림으로 보였는데 시작점에서 거의 움직이지 않았으면 토크 꺼짐 등으로 보고 한계로 판정하지 않는다.
- 탐색은 --max-raw(기본 3700, 약 -49°)까지만 한다.
- 끝나면 시작 각도로 천천히 돌아간다.

팔을 움직이는 스크립트이므로 사람이 지켜볼 때만 --execute로 실행한다.
servo_ui.py 등 팔과 통신하는 다른 프로그램은 먼저 끈다.
stdout에는 JSON 결과만, 진행 로그는 stderr. 종료 코드: 0 성공 / 1 측정 실패 / 2 안전 검사로 거부 / 130 Ctrl+C
"""
import argparse
import json
import os
import sys
import time

from arm_io import JOINTS, LIMITS, MARGIN, ServoBus, make_arm

JOINT = 4
RAW_PER_DEG = (3100 - 900) / 180.0
STEP_DEG = 1              # 한 스텝(도), raw 약 12
STEP_MS = 150             # 한 스텝 이동 시간(ms)
WAIT = 0.25               # 스텝 후 읽기 전 대기(초)
RECHECK = 0.15            # 지연이 보이면 한 번 더 기다렸다 읽는다(초)
LAG_RAW = 40              # 명령과 읽은 값 차이가 이보다 크면 걸림(약 3.3°)
BACKOFF_DEG = 5           # 걸린 지점에서 안쪽으로 물러나는 양(도)
SAFE_MARGIN_DEG = 5       # 권장 하한 = 측정 한계에서 이만큼 안쪽
MAX_OTHER = 5             # 다른 관절이 이만큼 바뀌면 멈춤(도)
NO_MOVE_RAW = 12          # 걸림 판정 때 시작점에서 이만큼도 못 갔으면 토크 꺼짐 등으로 보고 중단(약 1°)
DEFAULT_MAX_RAW = 3700
HARD_MAX_RAW = 4000
RETURN_STEP_DEG = 2
HARDWARE_LOCK = os.path.expanduser("~/dofbot_coordination/hardware.lock")


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def emit(result, code):
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(code)


def angle_to_raw(angle):
    """4번(반전 관절) 각도 → raw. Arm_Lib과 같은 환산."""
    return int((180 - angle) * RAW_PER_DEG + 900)


class Probe(object):
    def __init__(self, bus, max_raw):
        self.bus = bus
        self.min_angle = -int((max_raw - 3100) / RAW_PER_DEG)   # 탐색할 가장 낮은 각도
        self.limits = (self.min_angle, LIMITS[JOINT][1])
        self.base = None

    def read4(self):
        r = self.bus.read(JOINT)
        if r["raw"] is None:
            raise RuntimeError("4번 읽기 실패 ({})".format(r["status"]))
        return r

    def check_others(self):
        """다른 관절이 기준에서 MAX_OTHER° 넘게 바뀌었으면 이유를 돌려준다."""
        for j in JOINTS:
            if j == JOINT or self.base[j] is None:
                continue
            r = self.bus.read(j)
            if r["angle"] is None:
                return "{}번 읽기 실패({})".format(j, r["status"])
            if abs(r["angle"] - self.base[j]) > MAX_OTHER:
                return "{}번이 {}° → {}°로 바뀜(충돌 또는 처짐 의심)".format(j, self.base[j], r["angle"])
        return None

    def hold_here(self):
        """읽은 위치로 명령해 미는 힘을 끊는다."""
        r = self.read4()
        angle = max(self.limits[0], min(self.limits[1], r["angle"]))
        self.bus.write(JOINT, angle, 100, self.limits)   # 읽은 직후 쓰기는 ServoBus가 더미 읽기로 처리
        return r

    def walk(self, start, goal, step, detect_stall):
        """start에서 goal까지 step°씩 이동. 걸리면 ("stall", 읽기, 명령), 다른 관절 이상이면 ("other", 이유)."""
        direction = 1 if goal > start else -1
        cmd, first_raw, steps = start, None, 0
        while cmd != goal:
            cmd += direction * step
            if (goal - cmd) * direction < 0:
                cmd = goal
            self.bus.write(JOINT, cmd, STEP_MS, self.limits)
            time.sleep(WAIT)
            r = self.read4()
            steps += 1
            if first_raw is None:
                first_raw = r["raw"]
            reason = self.check_others()
            if reason:
                return ("other", reason)
            if not detect_stall:
                continue
            want = angle_to_raw(cmd)
            if abs(r["raw"] - want) > LAG_RAW:
                time.sleep(RECHECK)
                r = self.read4()
                if abs(r["raw"] - want) > LAG_RAW:
                    return ("stall", r, cmd, steps)
        return None


def main():
    parser = argparse.ArgumentParser(description="4번 서보 0° 아래쪽(raw 3100 밖) 기구 한계 측정")
    parser.add_argument("--max-raw", type=int, default=DEFAULT_MAX_RAW,
                        help="탐색할 최대 raw (기본 {}, 최대 {})".format(DEFAULT_MAX_RAW, HARD_MAX_RAW))
    parser.add_argument("--execute", action="store_true", help="실제로 움직인다")
    args = parser.parse_args()
    if not 3150 <= args.max_raw <= HARD_MAX_RAW:
        parser.error("--max-raw는 3150~{}".format(HARD_MAX_RAW))

    lock = None
    if os.path.isfile(HARDWARE_LOCK):
        import fcntl
        lock = open(HARDWARE_LOCK, "r")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (IOError, OSError):
            emit({"refused": "다른 프로그램이 팔과 통신 중(hardware.lock). servo_ui 등을 끄고 다시 실행"}, 2)

    bus = ServoBus(make_arm())
    probe = Probe(bus, args.max_raw)
    readings = bus.read_all()
    start = readings[JOINT]
    plan = {"joint": JOINT, "start": {j: readings[j]["angle"] for j in JOINTS},
            "start_raw4": start["raw"], "search_deg": [start["angle"], probe.min_angle],
            "search_raw": [start["raw"], args.max_raw], "step_deg": STEP_DEG,
            "lag_raw": LAG_RAW, "backoff_deg": BACKOFF_DEG}
    bad = [j for j in JOINTS if readings[j]["status"] != "ok"]
    if bad:
        emit(dict(plan, refused="읽지 못했거나 범위 밖인 관절: {}".format(
            {j: readings[j]["status"] for j in bad})), 2)
    if start["angle"] > 30:
        emit(dict(plan, refused="4번이 {}°에 있음. 0° 근처(30° 이하)에서 시작하세요".format(start["angle"])), 2)
    if not args.execute:
        emit(dict(plan, dry_run=True, moved=False,
                  note="4번을 최대로 내려도 다른 부분에 걸리지 않는 자세인지 확인하고 --execute로 실행"), 0)

    probe.base = {j: readings[j]["angle"] for j in JOINTS}
    result = dict(plan, dry_run=False)
    begin = start["angle"]
    try:
        log("4번 {}°(raw {}) → {}°(raw {}) 쪽으로 탐색".format(begin, start["raw"], probe.min_angle, args.max_raw))
        found = probe.walk(begin, probe.min_angle, STEP_DEG, detect_stall=True)
        if found is None:
            end = probe.read4()
            log("  탐색 끝까지 걸리지 않음: raw {} ({}°)".format(end["raw"], end["angle"]))
            result["probe"] = {"blocked": False, "limit_raw": end["raw"], "limit_deg": end["angle"]}
        elif found[0] == "other":
            held = probe.hold_here()
            log("  중단: {}. 4번을 {}°에 멈춤".format(found[1], held["angle"]))
            emit(dict(result, error=found[1], stopped_at=held["angle"],
                      note="팔을 확인하세요. 4번을 원래 위치로 되돌리지 않았습니다."), 1)
        else:
            _, got, cmd, steps = found
            if abs(got["raw"] - start["raw"]) <= NO_MOVE_RAW:
                probe.hold_here()
                emit(dict(result, error="4번이 시작 위치에서 거의 움직이지 않음(토크 꺼짐, 명령 무시, 또는 시작점이 "
                                        "이미 한계). 한계로 판정하지 않음", read_raw=got["raw"], steps=steps), 1)
            held = probe.hold_here()
            back = min(probe.limits[1], held["angle"] + BACKOFF_DEG)
            bus.write(JOINT, back, 300, probe.limits)
            time.sleep(0.5)
            log("  걸림: 명령 {}°(raw {}) / 실제 {}°(raw {}) → {}°로 물러남".format(
                cmd, angle_to_raw(cmd), got["angle"], got["raw"], back))
            result["probe"] = {"blocked": True, "limit_raw": got["raw"], "limit_deg": got["angle"],
                               "command_at_stall_deg": cmd, "backed_off_to": probe.read4()["angle"]}
        # 시작 각도로 천천히 복귀
        now = probe.read4()["angle"]
        again = probe.walk(now, begin, RETURN_STEP_DEG, detect_stall=False)
        if again is not None:
            held = probe.hold_here()
            emit(dict(result, error="복귀 중 중단: {}".format(again[1]), stopped_at=held["angle"]), 1)
        time.sleep(0.5)
    except KeyboardInterrupt:
        try:
            probe.hold_here()
        except Exception:
            pass
        log("중단됨. 현재 위치로 명령해 미는 힘을 끊음.")
        emit(dict(result, aborted=True), 130)
    except RuntimeError as exc:
        emit(dict(result, error=str(exc)), 1)
    finally:
        if lock is not None:
            lock.close()

    end = bus.read_all()
    p = result["probe"]
    result.update(end={j: end[j]["angle"] for j in JOINTS},
                  recommended_min_deg=p["limit_deg"] + SAFE_MARGIN_DEG if p["blocked"] else None,
                  note="recommended_min_deg는 측정 한계에서 {}° 안쪽. 막히지 않았으면 --max-raw를 늘려 다시 재거나 "
                       "탐색 끝을 상한으로 쓸지 정한다. 소프트웨어 리밋 변경은 사람이 확인한 뒤 한다."
                       .format(SAFE_MARGIN_DEG))
    emit(result, 0)


if __name__ == "__main__":
    main()
