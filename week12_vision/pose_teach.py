#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DOFBOT 직접 교시(teach) / 재생(go) 도구. Python 3.6 호환.

  python3 pose_teach.py teach [--camera 0]          # 토크 OFF 후 손으로 자세를 잡고 저장
  python3 pose_teach.py list                        # 저장된 자세 출력 (하드웨어 사용 안 함)
  python3 pose_teach.py go P3                       # 이동 계획만 출력 (움직이지 않음)
  python3 pose_teach.py go P3 --execute [--snap]    # SAFE를 거쳐 P3로 실제 이동
  python3 pose_teach.py go P3 --skip 6 --execute    # 응답 없는 6번 관절은 명령하지 않음

==================== 안전 주의사항 ====================
1. 토크 OFF 전에 반드시 팔을 손으로 받친다. 토크는 관절별이 아니라 전체(레지스터 0x1A)에
   걸리므로 OFF 순간 모든 관절의 힘이 풀려 팔이 떨어질 수 있다.
2. go는 항상 SAFE 자세를 거친다 (현재 -> SAFE -> 목표). SAFE가 저장되어 있지 않으면 실행을
   거부한다. SAFE는 작업대·물체와 부딪히지 않는 높은 자세로 저장한다.
3. 이동은 1·2번 -> 3·4번 -> 5·6번 순서로 단계별로 한다 (~/src/demo/arm_motion.py 재사용).
   6축을 동시에 크게 움직이지 않는다.
4. go는 --execute가 있어야 움직이고, 이동 전에 "작업대에서 손을 빼세요" 확인 Enter를 받는다.
   팔 아래나 링크 사이에 손을 넣지 않는다 (3번 관절은 예고 없이 내려갈 수 있음).
5. 토크를 다시 켤 때는 "현재 각도 읽기 -> 그 각도를 목표로 쓰기 -> 토크 ON" 순서를 지킨다.
   그래야 켜지는 순간 팔이 튀지 않는다. Ctrl+C로 중단해도 이 순서로 토크를 켜고 끝낸다.
6. 각도를 읽지 못한 관절은 움직이지 않는다. 저장된 각도가 없는(None) 관절이 있으면
   --skip으로 명시해야 go가 실행된다.
7. 재부팅 후 첫 통신은 읽기만 해도 팔이 움직일 수 있다고 보고, 팔 주변을 비운 뒤 실행한다.
=======================================================

사용하는 Arm_Lib(V0.0.5, ~/Downloads/Dofbot/0.py_install/Arm_Lib/Arm_Lib.py에서 확인) 함수:
  Arm_serial_set_torque(onoff)                    1=ON, 0=OFF (I2C 오류는 내부에서 출력만 함)
  Arm_serial_servo_read(id)                       id 1~6, 각도 반환, 실패/범위 밖이면 None
  Arm_serial_servo_write6(s1..s6, time)           1~4·6번 0~180, 5번 0~270, time(ms)
  Arm_serial_servo_write(id, angle, time)         단일 관절 (읽지 못한 관절이 있을 때만 사용)

종료 코드: 0 성공 / 1 동작 실패 / 2 안전 검사로 거부 / 130 Ctrl+C
"""
import argparse
import json
import math
import os
import re
import signal
import statistics
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
POSES_FILE = os.path.join(BASE, "poses.json")
IMAGE_DIR = os.path.join(BASE, "outputs", "poses")
DEFAULT_MOTION_DIR = os.path.expanduser("~/src/demo")

ALL = (1, 2, 3, 4, 5, 6)
LIMITS = {1: (0, 180), 2: (0, 180), 3: (0, 180), 4: (0, 180), 5: (0, 270), 6: (0, 180)}
SAFE_NAME = "SAFE"
SAMPLES = 5          # 자세 저장 시 관절별 읽기 횟수 (중앙값 사용)
TORQUE_SAMPLES = 3   # 토크 ON 직전 읽기 횟수
MAX_FAILS = 3        # 이만큼 연속으로 None이면 경고하고 그 관절을 포기
SAMPLE_WAIT = 0.03   # 읽기 간격(초)
RETRY_WAIT = 0.05    # 실패 후 재시도 간격(초)
HOLD_MS = 500        # 토크 ON 전 현재 위치를 목표로 쓸 때의 시간(ms)
CAMERA_WARMUP = 5    # 사진 저장 전 버릴 프레임 수
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def say(*args):
    print(*args, flush=True)


def warn(*args):
    print("[경고]", *args, file=sys.stderr, flush=True)


def ask(prompt):
    """input() 래퍼. EOF(파이프 종료 등)는 Ctrl+C와 같이 취급한다."""
    try:
        return input(prompt)
    except EOFError:
        raise KeyboardInterrupt


def yes(prompt):
    return ask(prompt + " (y/N): ").strip().lower() in ("y", "yes")


def fmt(angles):
    return "[" + ", ".join("-" if a is None else "{:>3}".format(a) for a in angles) + "]"


# ---------------------------------------------------------------- 파일 / 카메라

def load_poses():
    if not os.path.exists(POSES_FILE):
        return {}
    with open(POSES_FILE, encoding="utf-8") as f:
        return json.load(f)


def save_poses(poses):
    tmp = POSES_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(poses, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, POSES_FILE)


def snap(camera, path):
    """사진을 저장하고 BASE 기준 상대 경로를 돌려준다. 실패하면 경고 후 None."""
    try:
        import cv2
    except ImportError:
        warn("cv2를 불러올 수 없어 사진을 건너뜁니다.")
        return None
    source = int(camera) if str(camera).isdigit() else camera
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            warn("카메라 {}를 열 수 없습니다 (다른 프로그램이 사용 중일 수 있음). 사진을 건너뜁니다."
                 .format(camera))
            return None
        frame = None
        for _ in range(CAMERA_WARMUP + 1):
            ok, img = cap.read()
            if ok:
                frame = img
        if frame is None:
            warn("카메라 {}에서 프레임을 읽지 못했습니다 (사용 중일 수 있음). 사진을 건너뜁니다."
                 .format(camera))
            return None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not cv2.imwrite(path, frame):
            warn("사진 저장 실패: {}".format(path))
            return None
    finally:
        cap.release()
    rel = os.path.relpath(path, BASE)
    say("사진 저장: {}".format(rel))
    return rel


# ---------------------------------------------------------------- 하드웨어

def load_motion(motion_dir, required):
    """~/src/demo의 arm_demo / arm_motion 모듈을 불러온다 (단계 이동, raw 진단 읽기)."""
    if motion_dir not in sys.path:
        sys.path.insert(0, motion_dir)
    try:
        import arm_demo
        import arm_motion
    except ImportError as exc:
        if required:
            raise SystemExit("[거부] {}에서 arm_motion.py/arm_demo.py를 불러오지 못함: {}"
                             .format(motion_dir, exc))
        warn("arm_demo를 불러오지 못해 읽기 실패 원인 진단을 생략합니다: {}".format(exc))
        return None, None
    return arm_demo, arm_motion


def open_arm():
    from Arm_Lib import Arm_Device
    arm = Arm_Device()
    time.sleep(0.1)
    return arm


def read_angle(arm, joint, samples):
    """Arm_serial_servo_read로 samples회 읽어 중앙값. MAX_FAILS회 연속 None이면 None."""
    values, fails = [], 0
    while len(values) < samples:
        value = arm.Arm_serial_servo_read(joint)
        if value is None:
            fails += 1
            if fails >= MAX_FAILS:
                return None
            time.sleep(RETRY_WAIT)
            continue
        fails = 0
        values.append(value)
        time.sleep(SAMPLE_WAIT)
    return int(round(statistics.median(values)))


def read_pose(arm, demo, samples):
    """6개 관절 각도 리스트. 읽지 못한 관절은 경고를 출력하고 None.

    Arm_serial_servo_read는 범위 밖(예: 3번 -2°)도 None으로 돌려주므로, 실패 시
    arm_demo.read_joint로 원인을 진단하고 허용 여유(MARGIN) 이내면 그 값을 쓴다.
    """
    angles = []
    for j in ALL:
        angle = read_angle(arm, j, samples)
        if angle is None:
            detail = ""
            if demo is not None:
                diag = demo.read_joint(arm, j)
                detail = " (진단: status={}, raw={}, angle={})".format(
                    diag["status"], diag["raw"], diag["angle"])
                if diag["status"] == "ok":
                    angle = diag["angle"]
                    detail += " -> 허용 여유 이내라 {}° 사용".format(angle)
            warn("관절 {}: {}회 연속 읽기 실패{}".format(j, MAX_FAILS, detail))
        angles.append(angle)
    return angles


def safe_torque_on(arm, demo):
    """현재 각도 읽기 -> 그 각도를 목표로 쓰기 -> 토크 ON. 이 동안 Ctrl+C는 무시한다."""
    old = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        say("토크 ON 준비: 현재 각도 읽는 중...")
        angles = read_pose(arm, demo, TORQUE_SAMPLES)
        say("현재 각도 {}".format(fmt(angles)))
        known = {j: a for j, a in zip(ALL, angles)
                 if a is not None and a <= LIMITS[j][1]}
        if len(known) == len(ALL):
            arm.Arm_serial_servo_write6(*angles, HOLD_MS)
        else:
            # write6는 값 하나라도 없거나 상한을 넘으면 쓸 수 없으므로 읽은 관절만 단일 명령
            missing = [j for j in ALL if j not in known]
            warn("관절 {}의 현재 위치를 쓸 수 없어 명령하지 않습니다. 토크 ON 시 그 관절이 "
                 "움직일 수 있으니 팔을 계속 받치세요.".format(missing))
            for j, a in sorted(known.items()):
                arm.Arm_serial_servo_write(j, a, HOLD_MS)
                time.sleep(0.01)
        time.sleep(0.1)
        arm.Arm_serial_set_torque(1)
        time.sleep(0.5)
        say("토크 ON 완료.")
    finally:
        signal.signal(signal.SIGINT, old)


def on_sigterm(signum, frame):
    raise KeyboardInterrupt


# ---------------------------------------------------------------- teach

def cmd_teach(args):
    demo, _ = load_motion(args.motion_dir, required=False)
    poses = load_poses()
    arm = open_arm()
    say("현재 각도 {}".format(fmt(read_pose(arm, demo, TORQUE_SAMPLES))))
    say("")
    say("!!! 토크를 끄면 모든 관절의 힘이 풀려 팔이 떨어질 수 있습니다.")
    try:
        ask("팔을 손으로 받치세요. 받쳤으면 Enter (취소: Ctrl+C) ")
    except KeyboardInterrupt:
        say("\n취소. 토크는 바꾸지 않았습니다.")
        return 130

    code = 0
    try:
        arm.Arm_serial_set_torque(0)
        say("토크 OFF. 손으로 팔을 움직여 자세를 만드세요.")
        while True:
            say("")
            name = ask("자세 이름 입력 후 Enter -> 즉시 저장 (P1~P4, SAFE 등 / 종료: 빈 줄 또는 q): ")
            name = name.strip().upper()
            if name in ("", "Q", "QUIT", "EXIT"):
                break
            if not NAME_RE.match(name) or name.endswith("_REPLAY"):
                warn("이름은 영문/숫자/_/- 1~32자 ('_REPLAY'로 끝나면 안 됨).")
                continue
            if name in poses:
                say("기존 {}: {} ({})".format(name, fmt(poses[name]["angles"]), poses[name]["time"]))
                if not yes("덮어쓸까요?"):
                    say("건너뜀.")
                    continue
            say("관절별 {}회 읽는 중... 팔을 움직이지 마세요.".format(SAMPLES))
            angles = read_pose(arm, demo, SAMPLES)
            say("{} = {}".format(name, fmt(angles)))
            if any(a is None for a in angles):
                missing = [j for j, a in zip(ALL, angles) if a is None]
                warn("관절 {}의 각도가 없습니다. go 때 --skip {}가 필요합니다."
                     .format(missing, " ".join(map(str, missing))))
                if not yes("그래도 저장할까요?"):
                    say("저장하지 않음.")
                    continue
            image = snap(args.camera, os.path.join(IMAGE_DIR, name + ".jpg"))
            poses[name] = {"angles": angles, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "image": image}
            save_poses(poses)
            say("저장 완료: {} -> {}".format(name, os.path.relpath(POSES_FILE, BASE)))
        say("")
        try:
            ask("교시 종료. 팔을 받친 채 Enter -> 현재 위치로 토크 ON ")
        except KeyboardInterrupt:
            pass
    except KeyboardInterrupt:
        say("\n중단됨 (Ctrl+C). 팔을 받치세요. 현재 위치로 토크를 켭니다.")
        code = 130
    finally:
        safe_torque_on(arm, demo)
    return code


# ---------------------------------------------------------------- list

def cmd_list(args):
    poses = load_poses()
    if not poses:
        say("저장된 자세가 없습니다 ({}).".format(POSES_FILE))
        return 0
    say("{:<12} {:<30} {:<20} {}".format("이름", "각도 [1..6]", "저장 시각", "사진"))
    for name in sorted(poses, key=lambda n: (n != SAFE_NAME, n)):
        p = poses[name]
        say("{:<12} {:<30} {:<20} {}".format(name, fmt(p["angles"]), p.get("time", "-"),
                                              p.get("image") or "-"))
    if SAFE_NAME not in poses:
        warn("SAFE 자세가 없습니다. go를 쓰려면 teach로 SAFE를 먼저 저장하세요.")
    return 0


# ---------------------------------------------------------------- go

def stage_plan(motion, current, goal, skip, move_ms):
    """arm_motion.plan_stages로 1,2 -> 3,4 -> 5,6 단계를 만들고 단계별 시간을 정한다.

    단계별 시간은 --move-ms이며, 속도 제한(MAX_SPEED °/초)을 넘으면 자동으로 늘린다.
    """
    plan = motion.plan_stages(current, goal, None, skip)
    for stage in plan:
        need = int(math.ceil(stage["biggest"] / motion.MAX_SPEED * 1000))
        stage["ms"] = max(move_ms, motion.MIN_MS, need)
        stage["stretched"] = stage["ms"] > move_ms
    return plan


def show_plan(label, plan):
    if not plan:
        say("  {}: 이미 도착해 있음 (이동 없음)".format(label))
        return
    say("  {}:".format(label))
    for stage in plan:
        goals = ", ".join("{}:{}->{}".format(j, stage["start"][j], stage["goal"][j])
                          for j in stage["joints"])
        note = " (속도 제한으로 늘림)" if stage["stretched"] else ""
        say("    관절 {} | {} | {}ms{}".format(stage["joints"], goals, stage["ms"], note))


def move_leg(arm, demo, motion, goal, skip, move_ms):
    """현재 위치에서 goal까지 단계별 이동. (성공 여부, 메시지)."""
    current = motion.read_all(arm)
    refused = motion.check_goal(current, goal, skip)
    if refused:
        return False, "거부: " + refused
    plan = stage_plan(motion, current, goal, skip, move_ms)
    for stage in plan:
        stopped = motion.run_stage(arm, stage, skip)
        if stopped:
            return False, "관절 {} 단계에서 멈춤: {}".format(stage["joints"], stopped)
    end = motion.read_all(arm)
    off = {j: (None if end[j]["angle"] is None else end[j]["angle"] - goal[j]) for j in goal}
    bad = {j: d for j, d in off.items() if d is None or abs(d) > demo.TOLERANCE}
    say("  도착 각도 {} / 오차 {}".format(fmt([end[j]["angle"] for j in ALL]), off))
    if bad:
        return False, "허용 오차 {}° 초과 관절: {}".format(demo.TOLERANCE, bad)
    return True, "도착"


def cmd_go(args):
    name = args.name.strip().upper()
    skip = tuple(sorted(set(args.skip)))
    poses = load_poses()
    if SAFE_NAME not in poses:
        warn("SAFE 자세가 없어 실행을 거부합니다. 먼저 teach로 SAFE를 저장하세요.")
        return 2
    if name not in poses:
        warn("자세 {}가 없습니다. 저장된 자세: {}".format(name, ", ".join(sorted(poses))))
        return 2
    route = [SAFE_NAME] if name == SAFE_NAME else [SAFE_NAME, name]
    goals = []
    for leg in route:
        angles = poses[leg]["angles"]
        missing = [j for j, a in zip(ALL, angles) if a is None and j not in skip]
        if missing:
            warn("{}의 관절 {} 각도가 저장되지 않았습니다. --skip {}로 명시해야 실행합니다."
                 .format(leg, missing, " ".join(map(str, missing))))
            return 2
        goals.append({j: a for j, a in zip(ALL, angles) if j not in skip})

    demo, motion = load_motion(args.motion_dir, required=True)
    arm = open_arm()
    current = motion.read_all(arm)
    say("현재 각도 {}".format(fmt([current[j]["angle"] for j in ALL])))
    say("경로: 현재 -> {}   (단계: 1,2 -> 3,4 -> 5,6 / skip={})"
        .format(" -> ".join(route), list(skip) or "없음"))

    # 계획 출력: 첫 구간은 실제 현재 위치, 다음 구간은 앞 구간 목표에서 시작한다고 가정
    start = current
    for leg, goal in zip(route, goals):
        refused = motion.check_goal(start, goal, skip)
        if refused:
            warn("{} 구간 거부: {}".format(leg, refused))
            return 2
        show_plan("-> " + leg, stage_plan(motion, start, goal, skip, args.move_ms))
        start = {j: ({"angle": goal[j], "status": "ok"} if j in goal else current[j]) for j in ALL}

    if not args.execute:
        say("")
        say("계획만 출력했습니다 (움직이지 않음). 실제 이동은 --execute를 붙이세요.")
        return 0

    say("")
    try:
        ask("작업대에서 손을 빼고 팔 주변을 비우세요. 준비되면 Enter (취소: Ctrl+C) ")
    except KeyboardInterrupt:
        say("\n취소. 아무 명령도 보내지 않았습니다.")
        return 130

    try:
        safe_torque_on(arm, demo)   # 이전 teach가 비정상 종료돼 토크가 꺼져 있을 경우 대비
        for leg, goal in zip(route, goals):
            say("-> {} 이동".format(leg))
            ok, msg = move_leg(arm, demo, motion, goal, skip, args.move_ms)
            say("  {}".format(msg))
            if not ok:
                warn("{}에서 중단합니다. 다음 구간으로 가지 않습니다.".format(leg))
                return 1
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        say("\n중단됨 (Ctrl+C). 현재 위치에서 멈추고 토크를 유지합니다.")
        now = motion.read_all(arm)
        angles = {j: now[j]["angle"] for j in ALL}
        known = [j for j in ALL if j not in skip]
        if all(angles[j] is not None for j in known):
            motion.hold(arm, angles, known, skip)
        else:
            warn("읽지 못한 관절이 있어 정지 명령을 보내지 못했습니다.")
        arm.Arm_serial_set_torque(1)
        say("현재 각도 {}".format(fmt([angles[j] for j in ALL])))
        return 130

    if args.snap:
        snap(args.camera, os.path.join(IMAGE_DIR, name + "_replay.jpg"))
    say("완료: {}".format(name))
    return 0


# ---------------------------------------------------------------- main

def move_ms_type(text):
    value = int(text)
    if not 500 <= value <= 20000:
        raise argparse.ArgumentTypeError("500~20000 ms")
    return value


def build_parser():
    parser = argparse.ArgumentParser(
        description="DOFBOT 직접 교시/재생. 토크 OFF 전 팔 받치기, go는 항상 SAFE 경유.")
    parser.add_argument("--motion-dir", default=DEFAULT_MOTION_DIR,
                        help="arm_motion.py/arm_demo.py 위치 (기본 ~/src/demo)")
    sub = parser.add_subparsers(dest="mode")

    teach = sub.add_parser("teach", help="토크 OFF 후 손으로 자세를 만들어 저장")
    teach.add_argument("--camera", default="0", help="카메라 번호 또는 경로 (기본 0)")

    go = sub.add_parser("go", help="SAFE를 거쳐 저장된 자세로 이동 (--execute 필요)")
    go.add_argument("name", help="자세 이름 (예: P3, SAFE)")
    go.add_argument("--move-ms", type=move_ms_type, default=2000,
                    help="단계(1,2 / 3,4 / 5,6)별 이동 시간 ms (기본 2000, 속도 제한 시 자동 연장)")
    go.add_argument("--snap", action="store_true",
                    help="도착 후 outputs/poses/<이름>_replay.jpg 저장")
    go.add_argument("--camera", default="0", help="카메라 번호 또는 경로 (기본 0)")
    go.add_argument("--skip", type=int, nargs="+", default=[], choices=ALL, metavar="J",
                    help="명령하지 않을 관절 (예: 응답 없는 6번 -> --skip 6)")
    go.add_argument("--execute", action="store_true", help="실제로 움직인다 (없으면 계획만 출력)")

    sub.add_parser("list", help="저장된 자세와 각도 출력")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.mode is None:
        parser.print_help()
        return 2
    signal.signal(signal.SIGTERM, on_sigterm)
    if args.mode == "teach":
        return cmd_teach(args)
    if args.mode == "go":
        return cmd_go(args)
    return cmd_list(args)


if __name__ == "__main__":
    sys.exit(main())
