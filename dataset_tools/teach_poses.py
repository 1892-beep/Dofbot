#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""카메라 순회 자세 티칭. Python 3.6 호환. SSH에서 쓰므로 창을 띄우지 않고 스냅샷을 파일로 저장한다.

  python3 teach_poses.py snap                     # 카메라만: 지금 화면을 previews/snap.jpg로 (팔 통신 없음)
  python3 teach_poses.py show                     # poses.yaml 내용 출력
  python3 teach_poses.py teach                    # 티칭 계획만 출력 (팔 통신 없음)
  python3 teach_poses.py teach --execute          # 토크를 끄고 손으로 자세를 잡아 저장
  python3 teach_poses.py teach --only low --execute   # 특정 자세만 다시 티칭
  python3 teach_poses.py goto demo                # 이동 계획만 출력
  python3 teach_poses.py goto demo --execute      # jitter 없이 그 자세로 단독 이동 + 미리보기

결과: <root>/poses.yaml, 미리보기: <root>/previews/  (root 기본 ~/dofbot_dataset)
새 자세는 collect.py에 쓰기 전에 goto로 jitter 없이 단독 시험한다.
"""
import argparse
import os
import sys
import time

import robot_common as rc
from robot_common import say


def ask(prompt):
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


def paths(root):
    return os.path.join(root, "poses.yaml"), os.path.join(root, "previews")


def load_or_empty(path):
    return rc.load_poses(path) if os.path.exists(path) else []


def print_poses(poses):
    if not poses:
        say("(저장된 자세 없음)")
    for i, p in enumerate(poses, 1):
        say("pose{} {:10} {}  angles {}  jitter {}  bounds {}".format(
            i, p["name"], p.get("label", ""), rc.fmt_angles(p["angles"]),
            {j: rc._num(w) for j, w in sorted(p["jitter"].items())}, p["bounds"] or "-"))


def merge_pose(poses, name, angles, preview):
    """기본 순서를 지키며 자세를 넣거나 바꾼다. 이미 있던 jitter·bounds는 유지한다."""
    defaults = {n: (label, jit) for n, label, jit, _c in rc.DEFAULT_POSES}
    old = {p["name"]: p for p in poses}
    entry = old.get(name) or {"name": name, "label": defaults.get(name, ("", {}))[0],
                              "jitter": dict(defaults.get(name, ("", {}))[1]), "bounds": {}}
    entry.update(angles=dict(angles), preview=preview, taught_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    old[name] = entry
    order = [n for n, _l, _j, _c in rc.DEFAULT_POSES] + [p["name"] for p in poses]
    seen, out = set(), []
    for n in order:
        if n in old and n not in seen:
            out.append(old[n])
            seen.add(n)
    return out


def cmd_snap(args):
    _yaml, prev = paths(args.root)
    cam = rc.Camera(args.device)
    cam.open()
    try:
        frame = cam.fresh(args.flush)
    finally:
        cam.close()
    out = os.path.join(prev, "snap.jpg")
    rc.save_jpeg(out, frame)
    say("저장: {}  (흐림 점수 {:.0f}, 밝기 {:.0f})".format(out, rc.blur_score(frame), frame.mean()))


def capture_preview(cam, prev, idx, name, flush):
    frame = cam.fresh(flush)
    out = os.path.join(prev, "pose{}_{}.jpg".format(idx, name))
    rc.save_jpeg(out, frame)
    return out, rc.blur_score(frame)


def open_camera_or_none(args):
    """카메라를 연다. --no-camera이거나 열지 못하면 None (팔 동작은 카메라와 상관없이 진행)."""
    if args.no_camera:
        say("카메라 사용 안 함(--no-camera): 미리보기 없이 진행")
        return None
    cam = rc.Camera(args.device)
    try:
        cam.open()
        return cam
    except RuntimeError as exc:
        cam.close()
        say("⚠ 카메라를 열지 못함({}) - 미리보기 없이 진행".format(exc))
        return None


def torque_on_loop(arm):
    """토크가 켜질 때까지 묻는다. 토크가 꺼진 채 끝나지 않게 하기 위해서다."""
    while True:
        try:
            a = ask("팔을 원하는 위치에 받친 채 Enter (Ctrl+C도 같음, q=토크 끈 채 종료): ")
        except KeyboardInterrupt:
            a = ""
            say("")
        if a == "q":
            say("⚠ 토크가 꺼진 채 종료합니다. 팔을 받친 채 'python3 ~/src/demo/arm_torque.py on --execute'로 켜세요.")
            return False
        if rc.torque_on_here(arm):
            return True
        say("  토크를 켜지 못했습니다. 위 안내대로 고친 뒤 다시 Enter.")


def cmd_teach(args):
    yaml_path, prev = paths(args.root)
    names = [n for n, _l, _j, _c in rc.DEFAULT_POSES]
    todo = args.only or names
    unknown = [n for n in todo if n not in names]
    if unknown:
        sys.exit("모르는 자세: {} (가능: {})".format(unknown, names))
    poses = load_or_empty(yaml_path)

    say("티칭할 자세: " + ", ".join(todo))
    say("저장 위치: {}".format(yaml_path))
    if not args.execute:
        say("\n계획만 출력했습니다. 실제로 하려면 --execute (토크를 끄므로 팔을 받칠 준비를 할 것).")
        print_poses(poses)
        return

    arm = rc.connect_arm(speed=5, stage_settle=1.5)
    mean, _s, bad = rc.read_status(arm)
    if bad:
        sys.exit("읽지 못했거나 범위 밖인 관절이 있어 시작하지 않음: {}".format(rc.explain(arm, bad)))
    say("현재 각도 {}".format(rc.fmt_angles(mean)))
    cam = open_camera_or_none(args)

    say("\n토크를 끄면 1~6번 모든 관절의 힘이 풀립니다. 3번 관절이 떨어질 수 있습니다.")
    if ask("팔을 손으로 받친 뒤 Enter (q=취소): ") == "q":
        if cam:
            cam.close()
        return
    from arm_torque import set_torque
    set_torque(arm, False)
    say("토크 꺼짐. 팔을 손으로 움직일 수 있습니다.")
    try:
        for name in todo:
            idx = names.index(name) + 1
            label, _jit, copy_from = [(l, j, c) for n, l, j, c in rc.DEFAULT_POSES if n == name][0]
            say("\n=== pose{} {} : {} ===".format(idx, name, label))
            saved = {p["name"]: p for p in poses}
            if copy_from and copy_from in saved:
                a = ask("Enter={} 각도 그대로 사용(jitter만 크게), t=따로 티칭, s=건너뛰기: ".format(copy_from))
                if a == "s":
                    continue
                if a != "t":
                    src = saved[copy_from]
                    poses = merge_pose(poses, name, src["angles"], src.get("preview", ""))
                    rc.save_poses(yaml_path, poses)
                    say("  {} 각도 복사해 저장: {}".format(copy_from, rc.fmt_angles(src["angles"])))
                    continue
            while True:
                a = ask("팔을 '{}' 자세로 옮기고 그리퍼도 맞춘 뒤 Enter (s=건너뛰기, q=끝내기): ".format(label))
                if a in ("s", "q"):
                    break
                mean, spread, bad = rc.read_status(arm, samples=3)
                if bad:
                    say("  읽기 문제: {} - 그 관절을 범위 안으로 조금 옮겨 다시 시도".format(rc.explain(arm, bad)))
                    continue
                angles = rc.clamp_goal(mean)
                say("  읽은 각도 {}".format(rc.fmt_angles(mean)))
                if angles != mean:
                    say("  ⚠ 범위 제한 적용 → {} (그리퍼 {}~{}°)".format(rc.fmt_angles(angles), *rc.GRIPPER_RANGE))
                preview = ""
                if cam is not None:
                    try:
                        out, blur = capture_preview(cam, prev, idx, name, args.flush)
                        preview = os.path.relpath(out, args.root)
                        say("  미리보기 {} (흐림 점수 {:.0f}) - VS Code의 X: 드라이브에서 열어 확인".format(out, blur))
                    except RuntimeError as exc:
                        say("  ⚠ 카메라 오류({}) - 이후 미리보기 없이 진행".format(exc))
                        cam.close()
                        cam = None
                b = ask("  Enter=저장, r=다시 잡기: ")
                if b == "r":
                    continue
                poses = merge_pose(poses, name, angles, preview)
                rc.save_poses(yaml_path, poses)
                say("  저장함")
                break
            if a == "q":
                break
    except KeyboardInterrupt:
        say("\n티칭 중단.")
    finally:
        if cam is not None:
            cam.close()
        say("\n토크를 다시 켭니다. 현재 위치를 그대로 유지합니다(팔이 움직이지 않음).")
        torque_on_loop(arm)
    say("")
    print_poses(poses)
    say("\n다음: 각 자세를 'goto <이름> --execute'로 jitter 없이 하나씩 시험하세요.")


def cmd_goto(args):
    yaml_path, prev = paths(args.root)
    poses = load_or_empty(yaml_path)
    found = [(i, p) for i, p in enumerate(poses, 1) if p["name"] == args.name]
    if not found:
        sys.exit("poses.yaml에 '{}' 없음".format(args.name))
    idx, pose = found[0]
    rng = rc.new_rng()
    goal = rc.jittered(pose, rng, use_jitter=args.jitter)
    say("pose{} {} 목표 {}{}  속도 {}°/초  이동 {}".format(
        idx, pose["name"], rc.fmt_angles(goal), " (jitter 적용)" if args.jitter else " (jitter 없음)",
        args.speed, "1~6 동시(시험용)" if args.simultaneous else "1·2 → 3·4 → 5·6 단계"))
    if not args.execute:
        say("계획만 출력했습니다. 팔 주변을 확인한 뒤 --execute")
        return
    arm = rc.connect_arm(args.speed, args.stage_settle, args.verbose, args.simultaneous)
    mean, _s, bad = rc.read_status(arm)
    if bad:
        sys.exit("읽지 못했거나 범위 밖인 관절이 있어 움직이지 않음: {}".format(rc.explain(arm, bad)))
    cam = open_camera_or_none(args)
    try:
        ok, result = rc.go(arm, goal)
        if not ok:
            say("이동 실패 - " + rc.describe_failure(result))
            return
        time.sleep(args.settle)
        mean, spread, bad = rc.read_status(arm, samples=5)
        say("도착 {}  목표와 차이 {}  raw 흔들림 {}{}".format(
            rc.fmt_angles(mean), {j: mean[j] - goal[j] for j in rc.JOINTS if mean[j] is not None and mean[j] != goal[j]},
            spread, "  ⚠ 떨림" if spread > rc.SPREAD_WARN_RAW else ""))
        if cam is not None:
            try:
                frame = cam.fresh(args.flush)
                out = os.path.join(prev, "goto_{}.jpg".format(pose["name"]))
                rc.save_jpeg(out, frame)
                say("미리보기 {} (흐림 점수 {:.0f})".format(out, rc.blur_score(frame)))
            except RuntimeError as exc:
                say("⚠ 카메라 오류({}) - 미리보기 없음".format(exc))
        if args.home:
            rc.go_home(arm)
    except KeyboardInterrupt:
        rc.go_home(arm, "Ctrl+C")
    finally:
        if cam is not None:
            cam.close()


def main():
    ap = argparse.ArgumentParser(description="카메라 순회 자세 티칭")
    ap.add_argument("--root", default=rc.DEFAULT_ROOT, help="데이터 폴더 (기본 ~/dofbot_dataset)")
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--flush", type=int, default=6, help="촬영 전에 버릴 프레임 수")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("snap", help="카메라만: 현재 화면 저장")
    sub.add_parser("show", help="poses.yaml 출력")
    t = sub.add_parser("teach", help="토크를 끄고 손으로 자세 티칭")
    t.add_argument("--only", nargs="+", metavar="NAME", help="이 자세만 (기본: 6개 모두)")
    t.add_argument("--no-camera", action="store_true", help="카메라 없이 (각도만 저장)")
    t.add_argument("--execute", action="store_true")
    g = sub.add_parser("goto", help="저장된 자세로 단독 이동 + 미리보기")
    g.add_argument("name")
    g.add_argument("--jitter", action="store_true", help="jitter를 적용 (기본: 없음)")
    g.add_argument("--home", action="store_true", help="미리보기 후 home으로 복귀")
    g.add_argument("--speed", type=float, default=20, help="이동 속도 °/초 (기본 20, 최대 30)")
    g.add_argument("--stage-settle", type=float, default=1.5, help="단계 사이 대기(초)")
    g.add_argument("--simultaneous", action="store_true",
                   help="시험용: 1~6번을 한 번에 이동 (기본은 1·2 → 3·4 → 5·6 단계 이동)")
    g.add_argument("--settle", type=float, default=0.5, help="도착 후 촬영 전 대기(초)")
    g.add_argument("--verbose", action="store_true", help="이동 중 각도 로그 출력")
    g.add_argument("--no-camera", action="store_true", help="카메라 없이 (이동만)")
    g.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if args.cmd is None:
        ap.print_help()
        sys.exit(2)
    os.makedirs(args.root, exist_ok=True)
    if args.cmd == "snap":
        cmd_snap(args)
    elif args.cmd == "show":
        print_poses(load_or_empty(paths(args.root)[0]))
    elif args.cmd == "teach":
        cmd_teach(args)
    else:
        cmd_goto(args)


if __name__ == "__main__":
    main()
