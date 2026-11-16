#!/usr/bin/env python3
"""6번 서보(그리퍼)의 양쪽 기구 한계와 중간값을 측정한다. Python 3.6 호환.

  python3 gripper_range.py              # 현재 raw 값과 측정 계획만 출력 (움직이지 않음)
  python3 gripper_range.py --execute    # 실제 측정

방식: raw 값으로 STEP_RAW씩 움직이고 매 스텝 위치를 다시 읽는다.
읽은 값이 명령을 LAG_RAW 넘게 못 따라오면(두 번 연속) 기구에 걸린 것으로 보고,
바로 읽은 위치로 명령을 바꿔 미는 힘을 끊은 뒤 BACKOFF_RAW만큼 안쪽으로 물러난다.
이전에 한계에서 계속 밀다가 과전류로 서보가 고장 났기 때문에, 걸린 상태로
명령을 유지하는 시간이 약 0.5초를 넘지 않게 한다.

탐색 범위는 Arm_Lib 환산 범위(raw 900~3100, 0~180°)로 제한한다. 그 안에서
걸리지 않으면 그 끝을 "막히지 않음"(blocked: false)으로 보고한다.
측정 전 그리퍼 사이에 물체가 없어야 한다. stdout은 JSON, 진행 로그는 stderr.
종료 코드: 0 성공 / 1 측정 실패 / 2 안전 검사로 거부 / 130 Ctrl+C
"""
import argparse
import time

from Arm_Lib import Arm_Device

from arm_demo import emit, log, read_joint

JOINT = 6
REG = 0x10 + JOINT       # Arm_serial_servo_write와 같은 레지스터 (6번은 반전 없음)
RAW_LO, RAW_HI = 900, 3100   # Arm_Lib 0~180° 환산 범위
RAW_PER_DEG = (RAW_HI - RAW_LO) / 180.0
STEP_RAW = 24            # 한 스텝 (약 2°)
STEP_MS = 150            # 한 스텝 이동 시간
WAIT = 0.25              # 스텝 후 읽기 전 대기(초)
RECHECK = 0.15           # 지연이 보이면 한 번 더 기다렸다 읽는다(초)
LAG_RAW = 40             # 명령과 읽은 값 차이가 이보다 크면 걸린 것으로 본다 (약 3.3°)
BACKOFF_RAW = 60         # 걸린 지점에서 안쪽으로 물러나는 양 (약 5°)
SAFE_MARGIN_DEG = 5      # 권장 소프트웨어 리밋 = 측정 한계에서 이만큼 안쪽


def to_deg(raw):
    return round((raw - RAW_LO) / RAW_PER_DEG, 1)


def write_raw(arm, raw, ms):
    raw = int(max(RAW_LO, min(RAW_HI, raw)))
    arm.bus.write_i2c_block_data(arm.addr, REG, [(raw >> 8) & 0xFF, raw & 0xFF,
                                                 (ms >> 8) & 0xFF, ms & 0xFF])
    return raw


def read_raw(arm):
    r = read_joint(arm, JOINT)
    if r["raw"] is None:
        raise RuntimeError("6번 읽기 실패 ({})".format(r["status"]))
    return r["raw"]


def release(arm, at, direction):
    """걸린 위치에서 미는 힘을 끊고 안쪽으로 물러난다. 물러난 명령값을 돌려준다."""
    write_raw(arm, at, 100)              # 읽은 위치로 명령 = 더 밀지 않음
    time.sleep(0.15)
    back = write_raw(arm, at - direction * BACKOFF_RAW, 300)
    time.sleep(0.5)
    return back


def walk(arm, start, goal):
    """start에서 goal까지 STEP_RAW씩 이동. 중간에 걸리면 (읽은 위치, 명령값)을 돌려준다."""
    direction = 1 if goal > start else -1
    cmd = start
    while cmd != goal:
        cmd += direction * STEP_RAW
        if (goal - cmd) * direction < 0:
            cmd = goal
        write_raw(arm, cmd, STEP_MS)
        time.sleep(WAIT)
        got = read_raw(arm)
        if abs(got - cmd) > LAG_RAW:
            time.sleep(RECHECK)
            got = read_raw(arm)
            if abs(got - cmd) > LAG_RAW:
                return got, cmd
    return None


def probe(arm, center, direction):
    """center에서 direction(-1: raw 감소, +1: raw 증가) 쪽 한계를 찾고 center로 돌아온다."""
    edge = RAW_LO if direction < 0 else RAW_HI
    log("probe {}: {} -> {}".format("low" if direction < 0 else "high", center, edge))
    stalled = walk(arm, center, edge)
    if stalled is None:
        end = read_raw(arm)
        log("  막히지 않음, 끝 raw {}".format(end))
        result = {"blocked": False, "limit_raw": end, "limit_deg": to_deg(end)}
        back = end
    else:
        got, cmd = stalled
        back = release(arm, got, direction)
        log("  걸림: 명령 {} / 실제 {} -> {}로 물러남".format(cmd, got, back))
        result = {"blocked": True, "limit_raw": got, "limit_deg": to_deg(got),
                  "command_at_stall": cmd, "backed_off_to": read_raw(arm)}
    again = walk(arm, back, center)
    if again is not None:
        got, _ = again
        release(arm, got, -direction)
        raise RuntimeError("중앙으로 돌아오다 걸림 (raw {})".format(got))
    return result


def main():
    parser = argparse.ArgumentParser(description="6번 서보(그리퍼) 가동 범위 측정")
    parser.add_argument("--execute", action="store_true", help="실제로 움직인다")
    args = parser.parse_args()

    arm = Arm_Device()
    time.sleep(0.1)
    first = read_joint(arm, JOINT)
    plan = {"joint": JOINT, "current": first, "search_raw": [RAW_LO, RAW_HI],
            "step_raw": STEP_RAW, "lag_raw": LAG_RAW, "backoff_raw": BACKOFF_RAW}
    if first["raw"] is None:
        emit(dict(plan, refused="6번 응답 없음 ({}). 케이블/서보 확인".format(first["status"])), 2)
    if not RAW_LO - LAG_RAW <= first["raw"] <= RAW_HI + LAG_RAW:
        emit(dict(plan, refused="현재 raw {}가 탐색 범위 밖".format(first["raw"])), 2)
    if not args.execute:
        emit(dict(plan, dry_run=True, moved=False,
                  note="그리퍼 사이를 비우고 --execute로 실행"), 0)

    center = (RAW_LO + RAW_HI) // 2
    result = dict(plan, dry_run=False)
    try:
        start = max(RAW_LO, min(RAW_HI, first["raw"]))
        log("start raw {} -> center {}".format(start, center))
        stalled = walk(arm, start, center)
        if stalled is not None:
            got, _ = stalled
            release(arm, got, 1 if center > start else -1)
            emit(dict(result, error="중앙(raw {})으로 가다 raw {}에서 걸림".format(center, got)), 1)
        low = probe(arm, center, -1)
        high = probe(arm, center, +1)
    except KeyboardInterrupt:
        try:
            write_raw(arm, read_raw(arm), 100)
        except Exception:
            pass
        log("중단됨. 현재 위치로 명령해 미는 힘을 끊음.")
        emit(dict(result, aborted=True), 130)
    except RuntimeError as exc:
        emit(dict(result, error=str(exc)), 1)

    mid_raw = (low["limit_raw"] + high["limit_raw"]) // 2
    write_raw(arm, mid_raw, 1000)
    time.sleep(1.2)
    result.update(low=low, high=high, mid_raw=mid_raw, mid_deg=to_deg(mid_raw),
                  end_raw=read_raw(arm),
                  recommended_deg=[int(round(low["limit_deg"])) + SAFE_MARGIN_DEG,
                                   int(round(high["limit_deg"])) - SAFE_MARGIN_DEG],
                  note="recommended_deg는 측정 한계에서 {}° 안쪽. 열림/닫힘 방향은 눈으로 확인할 것"
                  .format(SAFE_MARGIN_DEG))
    emit(result, 0)


if __name__ == "__main__":
    main()
