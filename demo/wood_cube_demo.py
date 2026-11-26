#!/usr/bin/env python3
"""원목 하나를 티칭한 자리에서 약 20mm 들고 다시 놓는다. Python 3.6 이상.

    python3 -B wood_cube_demo.py             # 계획 조회
    python3 -B wood_cube_demo.py --execute   # Jetson 단말에서 직접 시작
"""
import argparse
from collections import namedtuple
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
import time


DEFAULT_PLAN = Path(__file__).with_name("wood_cube_lift20_cad_preview.json")
HARDWARE_LOCK = Path.home() / "dofbot_coordination/hardware.lock"
STAGES = ("aligned_open", "grip", "test_lift", "lift_to_requested_height",
          "return_to_pick", "release_at_teaching_pose")
Route = namedtuple("Route", "samples trial opened contact closed trial_mm top_mm")


def load_route(filename):
    data = json.loads(Path(filename).read_text(encoding="utf-8"))
    try:
        p, teaching = data["plan"], data["teaching"]
        grip, phases = p["j6"], p["phases"]
        rows = p["joint_samples_outward"]
        samples = [tuple(row["j1_to_j5_deg"]) for row in rows]
        opened, contact, closed = (grip["observed_open_deg"], grip["measured_contact_deg"],
                                   grip["configured_wood_cube_close_deg"])
        if (teaching["object"] != "wood_cube" or p["clearance_mm"] != 20
                or p["pick_base_xyz_mm_cad"] != p["drop_base_xyz_mm_cad"]
                or not samples or list(samples[0]) + [opened] != teaching["j1_to_j6_deg"]):
            raise ValueError("원목 티칭 자세와 20mm 원위치 복귀 조건을 확인하세요.")
        if (any(type(a) is not int for a in (opened, contact, closed))
                or not 0 <= opened < contact <= closed or closed != 135):
            raise ValueError("원목의 개방·접촉·파지각을 확인하세요. 파지 목표는 135°입니다.")
        for i, sample in enumerate(samples):
            if (len(sample) != 5 or any(type(a) is not int or not 0 <= a <= limit
                                        for a, limit in zip(sample, (180, 180, 180, 180, 270)))
                    or rows[i]["index"] != i or sample[0] != samples[0][0]
                    or sample[4] != p["j5_fixed_deg"]):
                raise ValueError("경유점 {}의 관절각이 잘못되었습니다.".format(i))
            if i and sum(abs(a-b) for a, b in zip(sample, samples[i-1])) != 1:
                raise ValueError("경유점 {}은 한 관절의 1° 이동이어야 합니다.".format(i))
        if tuple(s["stage"] for s in phases) != STAGES:
            raise ValueError("시연 단계 순서를 확인하세요.")
        trial = len(phases[2]["pass_indices"])
        last = len(samples) - 1
        if (not 0 < trial < last or phases[2]["pass_indices"] != list(range(1, trial+1))
                or phases[3]["pass_indices"] != list(range(trial+1, last+1))
                or phases[4]["pass_indices"] != list(range(last-1, -1, -1))
                or any(phases[i]["index"] != 0 for i in (0, 1, 5))
                or [s["j6_target_deg"] for s in phases] != [opened, closed, closed, closed, closed, opened]):
            raise ValueError("집기·시험 들기·역순 복귀·놓기 경로가 일치하지 않습니다.")
        trial_mm, top_mm = (rows[i]["delta_xyz_mm"][2] for i in (trial, last))
        if not (math.isfinite(trial_mm) and math.isfinite(top_mm) and 0 < trial_mm < top_mm
                and abs(top_mm - p["clearance_mm"]) <= 1):
            raise ValueError("계획의 시험 높이 또는 최고점이 잘못되었습니다.")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("원목 계획 파일의 형식이 잘못되었습니다. {}".format(exc))
    return Route(samples, trial, opened, contact, closed, trial_mm, top_mm)


def summary(route):
    return {"object": "wood_cube", "start_j1_to_j5": route.samples[0], "open_deg": route.opened,
            "first_contact_deg": route.contact, "grip_deg": route.closed,
            "outward_steps": len(route.samples)-1, "return_steps": len(route.samples)-1,
            "cad_test_lift_mm": route.trial_mm, "cad_top_mm": route.top_mm}


def ask(message, word):
    print("{}  [{}]".format(message, word), file=sys.stderr, flush=True)
    return input().strip() == word


@contextmanager
def exclusive_arm(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("다른 프로그램이 팔을 사용 중입니다. 연결된 서보 조정 창을 닫고 다시 시작하세요.")
        yield


def run_demo(arm, route, confirm=ask):
    from arm_motion import ALL, TOLERANCE, move_pose, read_all, tracked_error

    readings = read_all(arm)
    initial_grip = readings[6]["angle"]
    previous = dict(zip(ALL, route.samples[0] + (initial_grip,)))
    reason = tracked_error(readings, previous)
    if reason:
        raise RuntimeError("시작 자세 확인 중단. " + reason)
    if initial_grip > route.closed + TOLERANCE:
        raise RuntimeError("J6 현재 {}°가 파지 목표 {}°를 초과합니다. 시작 자세를 확인하세요."
                           .format(initial_grip, route.closed))

    def move(stage, index, gripper):
        nonlocal previous
        goal = dict(zip(ALL, route.samples[index] + (gripper,)))
        # 1° 경유점에는 제어기의 최소 이동 시간과 짧은 안정 대기를 쓴다.
        # 열기와 닫기는 기본 속도로 이동한다.
        seconds = 1.5 if goal[6] == previous[6] else None
        result, code = move_pose(arm, goal, seconds=seconds, previous_goal=previous,
                                 grip_feedback=(route.contact, route.closed))
        if code or not result["passed"]:
            detail = result.get("reason") or result.get("refused") or result.get("end")
            raise RuntimeError("{} 경유점 {}에서 중단. {}".format(stage, index, detail))
        previous = goal
        return result

    grip = move("파지", 0, route.closed)
    if grip["end"][6] <= initial_grip:
        if not confirm("집게가 이미 접촉각에 있습니다. 상판에서 원목이 두 턱에 물려 있으면 계속하세요.", "YES"):
            raise RuntimeError("상판에서 파지 확인을 중단했습니다.")
    last = len(route.samples)-1
    for i in range(1, last+1):
        move("들기", i, route.closed)
        if i == route.trial:
            if not confirm("원목이 집게와 함께 들려 안정적으로 유지되면 계속하세요.", "YES"):
                raise RuntimeError("시험 들기에서 중단했습니다. 현재 파지 목표를 유지합니다.")
    print("최고점 도달. 같은 경유점을 역순으로 돌아갑니다.", file=sys.stderr, flush=True)
    for i in range(last-1, -1, -1):
        move("복귀", i, route.closed)
    if not confirm("원목이 원래 자리의 상판에 닿았고 집게를 열어도 되면 입력하세요.", "YES"):
        raise RuntimeError("원위치에서 집게 열기 전에 중단했습니다.")
    move("놓기", 0, route.opened)


def execute(route):
    if not sys.stdin.isatty():
        raise ValueError("직접 실행은 대화형 Jetson 단말에서 시작하세요. Windows SSH에는 -t를 붙이세요.")
    with exclusive_arm(HARDWARE_LOCK):
        print("시작 J1~J5 {}°, J6 파지 {}°. 원목을 상판에 놓고 두 턱 사이에 맞추세요."
              .format(list(route.samples[0]), route.closed), file=sys.stderr)
        print("도면상 시험 들기 {:.1f}mm, 최고점 {:.1f}mm입니다.".format(route.trial_mm, route.top_mm),
              file=sys.stderr)
        if not ask("팔 주변과 아래를 비우세요. 첫 장치 통신부터 실제 팔에 접근합니다. 시작하려면 입력하세요.", "MOVE"):
            raise RuntimeError("사용자가 시작 전에 취소했습니다.")
        from arm_motion import Arm_Device
        arm = Arm_Device()
        try:
            time.sleep(0.1)
            run_demo(arm, route)
        finally:
            arm.bus.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN, help="원목 티칭 시연 계획 JSON")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="장치 접근 없이 계획 확인 (기본)")
    mode.add_argument("--execute", action="store_true", help="사람이 단말에서 시작하는 실기 시연")
    args = parser.parse_args(argv)
    try:
        route = load_route(args.plan.expanduser())
        result = summary(route)
        if args.execute:
            execute(route)
        result.update(mode="execute" if args.execute else "dry_run", ok=True)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except KeyboardInterrupt:
        print("중단했습니다. 이후 경유점과 놓기 동작은 취소되었습니다.", file=sys.stderr)
        return 130
    except (ValueError, OSError, ImportError, EOFError, RuntimeError) as exc:
        print("원목 시연 중단. {}".format(exc), file=sys.stderr)
        return 1 if isinstance(exc, (RuntimeError, EOFError)) else 2


if __name__ == "__main__":
    sys.exit(main())
