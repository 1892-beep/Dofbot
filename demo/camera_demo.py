#!/usr/bin/env python3
"""카메라 구동 테스트 (LLM/사람 공용 CLI). Python 3.6 호환.

  python3 camera_demo.py                     # 프레임 캡처, 점검, 스냅샷 저장
  python3 camera_demo.py --show 10           # 추가로 Jetson 화면에 10초 표시 (q로 종료)
  python3 camera_demo.py --out /tmp/a.jpg    # 스냅샷 경로 지정

stdout에는 JSON 결과만, 진행 로그는 stderr로 나간다.
종료 코드: 0 성공 / 1 실패 / 3 다른 프로그램이 카메라 사용 중
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

import cv2

WARMUP_FRAMES = 5      # 자동 노출이 안정될 때까지 버리는 프레임
READ_TIMEOUT = 20      # 캡처 전체 제한 시간(초)
DARK_MEAN = 10         # 평균 밝기가 이보다 낮으면 렌즈 가림/암전 의심
BRIGHT_MEAN = 245      # 평균 밝기가 이보다 높으면 과노출 의심
FLAT_STD = 5           # 밝기 편차가 이보다 낮으면 단색 화면 의심
FROZEN_DIFF = 0.05     # 첫/끝 프레임 차이가 이보다 낮으면 멈춘 영상 의심


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def emit(result, code):
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(code)


def other_users(device):
    """장치를 쓰는 다른 프로세스의 PID 목록. fuser가 없으면 빈 목록."""
    try:
        proc = subprocess.run(["fuser", device], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, universal_newlines=True)
    except OSError:
        return []
    return [int(p) for p in proc.stdout.split() if int(p) != os.getpid()]


def prepare_display():
    """SSH에서 실행해도 Jetson 로그인 화면에 창이 뜨도록 환경을 맞춘다."""
    os.environ.setdefault("DISPLAY", ":1")
    auth = "/run/user/{}/gdm/Xauthority".format(os.getuid())
    if "XAUTHORITY" not in os.environ and os.path.exists(auth):
        os.environ["XAUTHORITY"] = auth


def on_timeout(_signum, _frame):
    raise TimeoutError()


def capture(cap, count):
    """프레임을 읽어 첫/마지막 프레임과 FPS를 돌려준다."""
    for _ in range(WARMUP_FRAMES):
        cap.read()
    first = last = None
    got = 0
    started = time.time()
    for _ in range(count):
        ok, frame = cap.read()
        if not ok:
            break
        if first is None:
            first = frame
        last = frame
        got += 1
    elapsed = time.time() - started
    fps = (got - 1) / elapsed if got > 1 and elapsed > 0 else 0.0
    return first, last, got, fps


def inspect(first, last):
    gray = cv2.cvtColor(last, cv2.COLOR_BGR2GRAY)
    mean, std = cv2.meanStdDev(gray)
    mean, std = float(mean[0][0]), float(std[0][0])
    diff = float(cv2.absdiff(first, last).mean())
    warnings = []
    if mean < DARK_MEAN:
        warnings.append("너무 어두움: 렌즈 가림 또는 조명 부족 의심")
    if mean > BRIGHT_MEAN:
        warnings.append("너무 밝음: 과노출 의심")
    if std < FLAT_STD:
        warnings.append("거의 단색 화면")
    if diff < FROZEN_DIFF:
        warnings.append("첫/끝 프레임이 동일: 영상이 멈췄을 수 있음")
    return {"brightness_mean": round(mean, 1), "brightness_std": round(std, 1),
            "frame_diff": round(diff, 3)}, warnings


def show(cap, device, seconds):
    prepare_display()
    title = "Camera Demo ({})".format(device)
    shown = 0
    end = time.time() + seconds
    log("{}초 동안 화면에 표시합니다. 창에서 q를 누르면 종료합니다.".format(seconds))
    while time.time() < end:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(title, frame)
        shown += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
    return shown


def main():
    parser = argparse.ArgumentParser(description="카메라 구동 테스트")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--frames", type=int, default=60, help="점검할 프레임 수 (기본 60)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--out", default="/tmp/camera_demo.jpg", help="스냅샷 경로")
    parser.add_argument("--show", type=int, default=0, metavar="SEC", help="화면 표시 시간(초)")
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames는 2 이상")

    result = {"device": args.device, "passed": False}

    if not os.path.exists(args.device):
        result["error"] = "장치 없음: USB 연결 확인"
        emit(result, 1)
    users = other_users(args.device)
    if users:
        result.update(error="다른 프로그램이 카메라 사용 중", pids=users)
        emit(result, 3)

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        result["error"] = "카메라를 열 수 없음"
        emit(result, 1)
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

        signal.signal(signal.SIGALRM, on_timeout)
        signal.alarm(READ_TIMEOUT)
        try:
            first, last, got, fps = capture(cap, args.frames)
        except TimeoutError:
            result["error"] = "프레임 읽기 시간 초과 ({}초)".format(READ_TIMEOUT)
            emit(result, 1)
        finally:
            signal.alarm(0)

        result.update(frames_requested=args.frames, frames_read=got, fps=round(fps, 1))
        if got < args.frames:
            result["error"] = "프레임을 다 읽지 못함"
            emit(result, 1)

        height, width = last.shape[:2]
        stats, warnings = inspect(first, last)
        result.update(width=width, height=height, warnings=warnings, **stats)

        if not cv2.imwrite(args.out, last):
            result["error"] = "스냅샷 저장 실패: {}".format(args.out)
            emit(result, 1)
        result["snapshot"] = args.out

        if args.show > 0:
            result["frames_shown"] = show(cap, args.device, args.show)
    finally:
        cap.release()

    result["passed"] = True
    emit(result, 0)


if __name__ == "__main__":
    main()