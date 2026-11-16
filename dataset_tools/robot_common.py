# -*- coding: utf-8 -*-
"""teach_poses.py와 collect.py 공용: 카메라, 자세 파일, 팔 이동(demo/arm_motion.move_pose 사용).

팔 관련 함수는 Arm_Lib이 필요하므로 Jetson에서만 쓴다. 이동 규칙은 ~/src/CLAUDE.md를 따른다:
1·2 → 3·4 → 5·6 단계 이동(move_pose), 최소 1000ms, 범위 밖 목표 금지.
"""
import json
import os
import random
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(os.path.dirname(HERE), "demo")
if DEMO not in sys.path:
    sys.path.insert(0, DEMO)

DEFAULT_ROOT = os.path.expanduser("~/dofbot_dataset")
JOINTS = (1, 2, 3, 4, 5, 6)
LIMITS = {1: (0, 180), 2: (0, 180), 3: (0, 180), 4: (0, 180), 5: (0, 270), 6: (0, 180)}
GRIPPER_RANGE = (5, 175)   # 6번은 끝값에서 5° 이상 떨어뜨린다(이전 서보가 한계에서 과전류로 고장)
SPREAD_WARN_RAW = 25       # 촬영 직전 raw 흔들림이 이보다 크면(약 2°) 떨림 경고

# 기본 6개 자세: (이름, 설명, 기본 jitter ±도(1~5번), 각도를 복사해 올 자세)
DEFAULT_POSES = [
    ("demo", "시연 자세", {1: 3, 2: 2, 3: 2, 4: 2, 5: 5}, None),
    ("demo_wide", "시연 자세 (jitter 크게)", {1: 8, 2: 5, 3: 5, 4: 5, 5: 15}, "demo"),
    ("high", "높게", {1: 3, 2: 2, 3: 2, 4: 2, 5: 5}, None),
    ("low", "낮게 (테이블 충돌 주의, jitter 작게)", {1: 3, 2: 1, 3: 1, 4: 1, 5: 5}, None),
    ("pan_left", "왼쪽 팬 (로봇 기준 왼쪽)", {1: 3, 2: 2, 3: 2, 4: 2, 5: 5}, None),
    ("pan_right", "오른쪽 팬 (로봇 기준 오른쪽)", {1: 3, 2: 2, 3: 2, 4: 2, 5: 5}, None),
]


def say(*args):
    print(*args, flush=True)


# ---------------------------------------------------------------- 카메라

class Camera(object):
    """V4L2 카메라. 촬영 전에 버퍼에 쌓인 프레임을 버려서 이동 중 프레임이 찍히지 않게 한다."""

    def __init__(self, device="/dev/video0", width=640, height=480):
        self.device, self.width, self.height = device, width, height
        self.cap = None

    def open(self):
        try:
            from camera_demo import other_users
            users = other_users(self.device)
        except Exception:
            users = []
        if users:
            raise RuntimeError("다른 프로그램이 카메라 사용 중: PID {}".format(users))
        self.cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError("카메라를 열 수 없음: {}".format(self.device))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        frame = self.read(warmup=10)
        h, w = frame.shape[:2]
        if (w, h) != (self.width, self.height):
            raise RuntimeError("해상도가 {}x{}가 아니라 {}x{}".format(self.width, self.height, w, h))

    def read(self, warmup=0):
        for _ in range(warmup):
            self.cap.grab()
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("프레임 읽기 실패 (USB 연결 확인)")
        return frame

    def fresh(self, flush):
        """버퍼의 오래된 프레임을 flush장 버리고 새 프레임 하나를 돌려준다. 실패하면 한 번 다시 연다."""
        try:
            return self.read(warmup=flush)
        except RuntimeError:
            say("  카메라 다시 여는 중...")
            self.close()
            time.sleep(1.0)
            self.open()
            return self.read(warmup=flush)

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def blur_score(frame):
    """Laplacian 분산. 낮을수록 흐림."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def save_jpeg(path, frame, quality=95):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]):
        raise RuntimeError("이미지 저장 실패: {}".format(path))


# ---------------------------------------------------------------- 자세 파일

def load_poses(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    poses = data.get("poses") or []
    for p in poses:
        p["angles"] = {int(k): int(v) for k, v in p["angles"].items()}
        p["jitter"] = {int(k): float(v) for k, v in (p.get("jitter") or {}).items()}
        p["bounds"] = {int(k): [int(v[0]), int(v[1])] for k, v in (p.get("bounds") or {}).items()}
    return poses


def _flow(d):
    return "{" + ", ".join("{}: {}".format(k, _num(v)) for k, v in sorted(d.items())) + "}"


def _num(v):
    if isinstance(v, list):
        return "[" + ", ".join(_num(x) for x in v) + "]"
    return str(int(v)) if float(v) == int(v) else str(v)


def save_poses(path, poses):
    """사람이 읽고 고치기 쉬운 순서로 직접 쓴다(PyYAML 3.12는 키 순서를 못 지킴)."""
    lines = [
        "# teach_poses.py가 만든 자세 목록. 순서 = 촬영 순서(pose1, pose2, ...).",
        "# angles: 서보 각도 1~6 (6 = 그리퍼, {}~{}°로 제한).".format(*GRIPPER_RANGE),
        "# jitter: 촬영할 때마다 각도에 더할 무작위 폭 ±도 (1~5번. 6번은 항상 고정).",
        "# bounds: jitter를 더한 뒤 이 자세에서 허용하는 [최소, 최대] (선택).",
        "#         낮은 자세가 테이블 쪽으로 더 내려가지 않게 할 때 쓴다. 예: {2: [60, 75]}",
        "# jitter와 bounds는 손으로 고쳐도 된다. angles를 바꾸면 goto로 먼저 단독 시험할 것.",
        "poses:",
    ]
    for p in poses:
        lines += [
            "  - name: {}".format(p["name"]),
            "    label: {}".format(json.dumps(p.get("label", ""), ensure_ascii=False)),
            "    angles: {}".format(_flow(p["angles"])),
            "    jitter: {}".format(_flow(p.get("jitter") or {})),
            "    bounds: {}".format(_flow(p.get("bounds") or {})),
            "    preview: {}".format(json.dumps(p.get("preview", ""), ensure_ascii=False)),
            "    taught_at: {}".format(json.dumps(p.get("taught_at", ""), ensure_ascii=False)),
        ]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)


def clamp_goal(angles, bounds=None):
    """관절 범위와 자세별 bounds로 자르고 정수로. 6번은 GRIPPER_RANGE."""
    out = {}
    for j in JOINTS:
        lo, hi = GRIPPER_RANGE if j == 6 else LIMITS[j]
        a = angles[j]
        if bounds and j in bounds:
            a = min(max(a, bounds[j][0]), bounds[j][1])
        out[j] = int(round(min(max(a, lo), hi)))
    return out


def jittered(pose, rng, use_jitter=True):
    angles = dict(pose["angles"])
    if use_jitter:
        for j, w in pose["jitter"].items():
            if j in (1, 2, 3, 4, 5) and w > 0:
                angles[j] = angles[j] + rng.uniform(-w, w)
    return clamp_goal(angles, pose.get("bounds"))


# ---------------------------------------------------------------- 팔

def connect_arm(speed, stage_settle, verbose=False, simultaneous=False):
    """Arm_Device를 만들고 arm_motion 속도 설정을 바꾼다. Arm_Lib은 여기서만 import한다.

    simultaneous=True면 1~6번을 한 단계로 묶어 동시에 움직인다(시험용 옵션).
    기본 규칙은 1·2 → 3·4 → 5·6 단계 이동이다. 동시 이동은 모터 부하가 커지는 것이 관찰되어
    규칙에서 제외했던 방식이므로 지켜보면서만 쓴다. 이동 중 각도 감시·범위 검사는 그대로 적용된다.
    """
    from Arm_Lib import Arm_Device
    import arm_motion
    if not 0 < speed <= arm_motion.MAX_SPEED:
        raise SystemExit("--speed는 0~{}°/초".format(arm_motion.MAX_SPEED))
    if simultaneous:
        arm_motion.STAGES = (JOINTS,)
        say("⚠ 동시 이동 모드: 1~6번을 한 번에 움직입니다 (저장소 기본 규칙과 다름, 시험용).")
    arm_motion.SPEED = float(speed)          # 단계별 이동 속도(도/초). 최소 1000ms는 그대로
    arm_motion.SETTLE = float(stage_settle)  # 단계 사이 대기(초)
    if not verbose:
        arm_motion.log = lambda *a: None     # 0.5초마다 찍는 각도 로그 끔
    arm = Arm_Device()
    time.sleep(0.1)
    return arm


def read_status(arm, samples=1):
    """1~6번을 samples번 읽는다. (평균 각도, raw 최대 흔들림, 문제 있는 관절 {j: status})."""
    from arm_demo import read_joint
    angles, raws, bad = {j: [] for j in JOINTS}, {j: [] for j in JOINTS}, {}
    for _ in range(samples):
        for j in JOINTS:
            r = read_joint(arm, j)
            if r["status"] != "ok":
                bad[j] = r["status"]
            if r["angle"] is not None:
                angles[j].append(r["angle"])
                raws[j].append(r["raw"])
        if samples > 1:
            time.sleep(0.03)
    mean = {j: (int(round(sum(v) / len(v))) if v else None) for j, v in angles.items()}
    spread = max((max(v) - min(v) for v in raws.values() if v), default=0)
    return mean, spread, bad


def explain(arm, joints):
    """문제 관절의 각도·raw·상태를 사람이 읽을 문장으로. 예: '4번 -9° (raw 3170, out_of_range)'."""
    from arm_demo import read_joint
    parts = []
    for j in sorted(joints):
        r = read_joint(arm, j)
        parts.append("{}번 {}° (raw {}, {})".format(j, r["angle"], r["raw"], r["status"]))
    return ", ".join(parts)


def go(arm, goal):
    """move_pose로 단계 이동. (성공 여부, 결과 dict)."""
    from arm_motion import move_pose
    result, code = move_pose(arm, dict(goal))
    return code == 0, result


def describe_failure(result):
    if result.get("refused"):
        return "거부: " + result["refused"]
    if result.get("reason"):
        return "단계 {}에서 멈춤: {}".format(result.get("stopped_stage"), result["reason"])
    return "목표 오차 큼: 목표 {} / 도착 {}".format(result.get("goal"), result.get("end"))


def hold_here(arm):
    """지금 읽은 각도를 그대로 지정해 멈춘다(write6). 못 읽는 관절이 있으면 아무것도 보내지 않는다."""
    mean, _s, bad = read_status(arm)
    if bad or any(v is None for v in mean.values()):
        say("  현재 각도를 다 읽지 못해 정지 명령을 보내지 않음: {}".format(bad))
        return
    goal = {j: min(mean[j], LIMITS[j][1]) for j in JOINTS}
    arm.Arm_serial_servo_write6(*[goal[j] for j in JOINTS], 500)


def load_home():
    from arm_motion import HOME_FILE
    with open(HOME_FILE) as f:
        return {int(k): int(v) for k, v in json.load(f)["pose"].items()}


def go_home(arm, why=""):
    """안전 자세로 복귀. 도중에 Ctrl+C를 한 번 더 누르면 그 자리에서 멈춘다."""
    say("\n안전 자세(home)로 복귀합니다{}. 멈추려면 Ctrl+C를 한 번 더.".format(" (" + why + ")" if why else ""))
    try:
        ok, result = go(arm, load_home())
        say("  home 도착" if ok else "  home 복귀 실패 - " + describe_failure(result))
        return ok
    except KeyboardInterrupt:
        say("\n  복귀 중단: 현재 위치에서 정지합니다.")
        hold_here(arm)
        return False


def torque_on_here(arm):
    """현재 각도를 write6으로 먼저 지정한 뒤 토크를 켠다(저장소 규칙). 성공 여부."""
    from arm_torque import set_torque
    mean, _s, bad = read_status(arm)
    if bad:
        say("  읽지 못했거나 범위 밖인 관절이 있어 토크를 켜지 않음: {}".format(explain(arm, bad)))
        say("  그 관절을 손으로 범위 안(1~4·6번 0~180°, 5번 0~270°)으로 옮긴 뒤 다시 시도하세요.")
        return False
    # 하한 쪽 MARGIN 이내 값은 읽은 그대로 보낸다(arm_torque.py와 같음). 상한을 넘으면 write6이
    # 명령 전체를 무시하므로 상한으로 자른다.
    goal = {j: min(mean[j], LIMITS[j][1]) for j in JOINTS}
    arm.Arm_serial_servo_write6(*[goal[j] for j in JOINTS], 500)
    time.sleep(0.1)
    set_torque(arm, True)
    time.sleep(1.0)
    after, _s, bad = read_status(arm)
    drift = {j: after[j] - goal[j] for j in JOINTS if after[j] is not None}
    say("  토크 켬. 각도 {} (변화 {})".format([after[j] for j in JOINTS], drift))
    return not bad and all(abs(d) <= 3 for d in drift.values())


def fmt_angles(angles):
    return "(" + ", ".join("{}".format(angles[j]) for j in JOINTS) + ")"


def new_rng(seed=None):
    return random.Random(seed)
