#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""장면별 카메라 순회 촬영. Python 3.6 호환.

  python3 collect.py --session S01                       # 계획만 출력 (하드웨어 사용 안 함)
  python3 collect.py --session S01 --execute             # 실제 수집 (팔 이동 + 저장)
  python3 collect.py --session S01 --execute --resume    # 이미 다 찍은 장면은 건너뜀
  python3 collect.py --session S01 --execute --dry-run   # 팔만 움직이고 저장 안 함
  python3 collect.py --session S01 --camera-only --root /tmp/cam_test   # 팔 없이 카메라만 시험

장면마다: 배치 지시 출력 → Enter(시작) / s(건너뛰기) / q(종료) → poses.yaml 자세를 순서대로
jitter를 더해 이동 → 정지 대기 → 버퍼 프레임 버림 → 촬영 → 흐림 검사(최대 2번 재촬영).
장면 사이에는 home(안전 자세)에서 기다린다. Ctrl+C → home 복귀(한 번 더 누르면 그 자리 정지).

저장: <root>/raw/{session}_{background}_{light}/{scene}_pose{n}.jpg (원본만, JPEG 95, 640x480)
      <root>/raw/metadata.csv 에 한 장당 한 행.
"""
import argparse
import csv
import os
import sys
import time
from collections import OrderedDict

import robot_common as rc
from robot_common import say
from dataset_common import METADATA_FIELDS, display_width, load_classes, pad, read_csv

CELL_W = 22


def ask(prompt):
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


# ---------------------------------------------------------------- 배치표

def load_schedule(path, cl, session):
    scenes = OrderedDict()
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["session"] != session:
                continue
            if r["item"] not in cl.items:
                sys.exit("schedule.csv: 모르는 물체 '{}' ({})".format(r["item"], r["scene"]))
            sc = scenes.setdefault(r["scene"], {"meta": r, "items": []})
            sc["items"].append(r)
    for sc in scenes.values():
        sc["classes11"] = sorted({cl.items[r["item"]] for r in sc["items"]})
    return scenes


def folder_name(meta):
    name = "{}_{}_{}".format(meta["session"], meta["background"], meta["light"])
    return "_".join(name.replace("/", "_").split())


def print_instructions(scene, sc, cl):
    m = sc["meta"]
    say("\n" + "=" * 70)
    say("[{}]  유형 {} · {} / {} · 물체 {}개".format(scene, m["scene_type"], m["background"],
                                                m["light"], len(sc["items"])))
    width = max(display_width(r["item"]) for r in sc["items"])
    for r in sorted(sc["items"], key=lambda r: r["cell"]):
        star = "★" if cl.items[r["item"]] in cl.defect_of else " "
        line = " {} {}  {}  {:>3}°".format(star, pad(r["item"], width), r["cell"], r["angle"])
        if r["note"].strip():
            line += "  " + r["note"].strip()
        say(line)
    # 격자: 로봇 뒤에서 본 그림 (아래가 로봇, A행 = 로봇 쪽, 1열 = 로봇의 왼쪽)
    grid = {r["cell"]: ("★" if cl.items[r["item"]] in cl.defect_of else "") + r["item"]
            for r in sc["items"]}
    say("")
    say("     " + "".join(pad(" {}열{}".format(c, " (로봇 왼쪽)" if c == "1" else
                                             " (로봇 오른쪽)" if c == "3" else ""), CELL_W) for c in "123"))
    for row in "CBA":
        cells = []
        for c in "123":
            text = grid.get(row + c, "·")
            if display_width(text) > CELL_W - 2:
                text = text[:8]
            cells.append(pad(" " + text, CELL_W))
        say("  {}  ".format(row) + "".join(cells))
    say("     " + pad("", CELL_W) + "[ 로봇 ]   (로봇 뒤에서 본 그림)")


# ---------------------------------------------------------------- metadata.csv

def append_row(path, row):
    new = not os.path.exists(path)
    if new:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            csv.DictWriter(f, fieldnames=METADATA_FIELDS).writeheader()
    with open(path, "a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=METADATA_FIELDS).writerow(row)
        f.flush()
        os.fsync(f.fileno())


def drop_scene_rows(path, scene):
    """다시 찍는 장면의 기존 행을 지운다(임시 파일에 쓴 뒤 바꿔치기)."""
    rows = [r for r in read_csv(path) if r["scene"] != scene]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METADATA_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def scene_state(meta_rows, raw_dir, scene, n_poses):
    """'done'(모든 자세 기록·파일 있음) / 'partial' / 'none'."""
    rows = [r for r in meta_rows if r["scene"] == scene]
    if not rows:
        return "none"
    got = {int(r["pose_idx"]) for r in rows
           if os.path.exists(os.path.join(raw_dir, r["folder"], r["file"]))}
    return "done" if got >= set(range(1, n_poses + 1)) else "partial"


# ---------------------------------------------------------------- 촬영

def capture(cam, args):
    """흐림 검사 포함 촬영. (프레임, 점수, 시도 횟수). 흐리면 최대 args.retries번 다시 찍고 가장 선명한 것."""
    best, best_score = None, -1.0
    attempts = 0
    for attempts in range(1, args.retries + 2):
        frame = cam.fresh(args.flush)
        score = rc.blur_score(frame)
        if score > best_score:
            best, best_score = frame, score
        if score >= args.blur:
            break
        time.sleep(0.3)
    return best, best_score, attempts


def shoot_pose(cam, args, sc, scene, folder, idx, pose, goal, actual, spread, meta_path, raw_dir, mode):
    frame, score, attempts = capture(cam, args)
    name = "{}_pose{}.jpg".format(scene, idx)
    rc.save_jpeg(os.path.join(raw_dir, folder, name), frame, 95)
    m = sc["meta"]
    row = {k: "" for k in METADATA_FIELDS}
    row.update(file=name, folder=folder, session=m["session"], split=m["split"],
               background=m["background"], light=m["light"], scene=scene,
               scene_type=m["scene_type"], pose_idx=idx, pose_name=pose["name"],
               joint_spread_raw=spread if actual else "", blur="{:.1f}".format(score),
               blurry=int(score < args.blur), attempts=attempts,
               captured_at=time.strftime("%Y-%m-%d %H:%M:%S"),
               classes11=" ".join(str(c) for c in sc["classes11"]), mode=mode)
    for j in rc.JOINTS:
        row["servo{}".format(j)] = actual[j] if actual else ""
        row["target{}".format(j)] = goal[j] if goal else ""
    append_row(meta_path, row)
    flag = "✓" if score >= args.blur else "⚠ 흐림 ({}번 촬영, 가장 선명한 것 저장)".format(attempts)
    return "흐림 {:6.0f} {}".format(score, flag)


class Stop(Exception):
    pass


# ---------------------------------------------------------------- 메인

def main():
    ap = argparse.ArgumentParser(description="장면별 카메라 순회 촬영")
    ap.add_argument("--session", required=True, help="예: S01")
    ap.add_argument("--root", help="데이터 폴더 (기본 ~/dofbot_dataset)")
    ap.add_argument("--schedule", help="배치표 (기본 <root>/schedule.csv)")
    ap.add_argument("--poses", help="자세 파일 (기본 <root>/poses.yaml)")
    ap.add_argument("--classes", help="classes.yaml (기본: 스크립트 옆)")
    ap.add_argument("--execute", action="store_true", help="실제로 팔을 움직인다")
    ap.add_argument("--dry-run", action="store_true", help="팔만 움직이고 저장 안 함 (--execute와 함께)")
    ap.add_argument("--camera-only", action="store_true", help="팔 없이 카메라만 (--root 필수)")
    ap.add_argument("--resume", action="store_true", help="다 찍은 장면 건너뜀")
    ap.add_argument("--start", help="이 장면부터 시작 (예: S01_sc05)")
    ap.add_argument("--stay", action="store_true", help="장면 사이에 home으로 가지 않음")
    ap.add_argument("--speed", type=float, default=20, help="이동 속도 °/초 (기본 20, 최대 30)")
    ap.add_argument("--stage-settle", type=float, default=1.5, help="단계(1·2/3·4/5·6) 사이 대기 초")
    ap.add_argument("--simultaneous", action="store_true",
                    help="시험용: 1~6번을 한 번에 이동 (기본은 1·2 → 3·4 → 5·6 단계 이동)")
    ap.add_argument("--settle", type=float, default=0.5, help="도착 후 촬영 전 대기 초")
    ap.add_argument("--flush", type=int, default=6, help="촬영 전에 버릴 프레임 수")
    ap.add_argument("--blur", type=float, default=60, help="흐림 임계값 (Laplacian 분산)")
    ap.add_argument("--retries", type=int, default=2, help="흐릴 때 다시 찍는 횟수")
    ap.add_argument("--seed", type=int, help="jitter 난수 시드 (기본: 매번 다름)")
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--verbose", action="store_true", help="이동 중 각도 로그 출력")
    args = ap.parse_args()

    if args.camera_only and not args.root:
        sys.exit("--camera-only는 실제 데이터와 섞이지 않게 --root(시험용 폴더)를 지정해야 함")
    if args.camera_only and (args.execute or args.dry_run):
        sys.exit("--camera-only는 --execute/--dry-run과 함께 쓸 수 없음")
    if args.dry_run and not args.execute:
        sys.exit("--dry-run은 팔을 움직이므로 --execute도 붙여야 함 (계획만 보려면 둘 다 빼기)")
    root = args.root or rc.DEFAULT_ROOT
    schedule = args.schedule or os.path.join(root, "schedule.csv")
    if args.camera_only and not args.schedule and not os.path.exists(schedule):
        schedule = os.path.join(rc.DEFAULT_ROOT, "schedule.csv")
    poses_path = args.poses or os.path.join(root, "poses.yaml")
    if args.camera_only and not args.poses and not os.path.exists(poses_path):
        poses_path = os.path.join(rc.DEFAULT_ROOT, "poses.yaml")
    raw_dir = os.path.join(root, "raw")
    meta_path = os.path.join(raw_dir, "metadata.csv")

    cl = load_classes(args.classes)
    scenes = load_schedule(schedule, cl, args.session)
    if not scenes:
        sys.exit("{}에 세션 {} 장면이 없음".format(schedule, args.session))
    if os.path.exists(poses_path):
        poses = rc.load_poses(poses_path)
    elif args.camera_only or not args.execute:
        say("({} 없음: 기본 자세 이름만 사용)".format(poses_path))
        poses = [{"name": n, "angles": {}, "jitter": {}, "bounds": {}} for n, _l, _j, _c in rc.DEFAULT_POSES]
    else:
        sys.exit("{}가 없음. teach_poses.py로 먼저 티칭하세요.".format(poses_path))
    if not poses:
        sys.exit("poses.yaml에 자세가 없음")
    names = list(scenes)
    if args.start:
        if args.start not in scenes:
            sys.exit("--start {}가 세션에 없음".format(args.start))
        names = names[names.index(args.start):]

    rng = rc.new_rng(args.seed)
    meta_rows = read_csv(meta_path) if os.path.exists(meta_path) else []
    n_poses = len(poses)
    mode = "camera_only" if args.camera_only else ("dry_run" if args.dry_run else
                                                   ("collect" if args.execute else "plan"))
    say("세션 {} · 장면 {}개 · 자세 {}개 · 모드 {} · 속도 {}°/초 · 이동 {}".format(
        args.session, len(scenes), n_poses, mode, args.speed,
        "1~6 동시(시험용)" if args.simultaneous else "1·2 → 3·4 → 5·6 단계"))
    say("자세: " + ", ".join("pose{} {}".format(i, p["name"]) for i, p in enumerate(poses, 1)))
    say("저장: {}".format(os.path.join(raw_dir, folder_name(next(iter(scenes.values()))["meta"]))))

    if mode == "plan":
        for scene in names:
            print_instructions(scene, scenes[scene], cl)
            say("  상태: {}".format(scene_state(meta_rows, raw_dir, scene, n_poses)))
        first = poses[0]
        if first["angles"]:
            say("\n예: {} 목표(jitter 적용) {}".format(first["name"], rc.fmt_angles(rc.jittered(first, rng))))
        say("\n계획만 출력했습니다. 실제 수집은 --execute (팔 주변 확인 후).")
        return

    arm = None
    cam = None
    at_home = False
    shot_scenes = skipped = 0
    try:
        if mode != "camera_only":
            arm = rc.connect_arm(args.speed, args.stage_settle, args.verbose, args.simultaneous)
            mean, _s, bad = rc.read_status(arm)
            if bad:
                sys.exit("읽지 못했거나 범위 밖인 관절이 있어 시작하지 않음: {}".format(bad))
            say("현재 각도 {}".format(rc.fmt_angles(mean)))
        if mode != "dry_run":
            cam = rc.Camera(args.device)
            cam.open()
        if arm is not None:
            if ask("\n팔 주변을 확인한 뒤 Enter → home(대기 자세)로 이동 (q=종료): ") == "q":
                return
            if not rc.go_home(arm):
                raise Stop()
            at_home = True

        for scene in names:
            sc = scenes[scene]
            state = scene_state(meta_rows, raw_dir, scene, n_poses)
            if args.resume and state == "done":
                say("[{}] 이미 촬영됨 - 건너뜀".format(scene))
                continue
            print_instructions(scene, sc, cl)
            if state != "none" and mode != "dry_run":
                say("  ※ 이 장면은 이미 기록이 있음({}). 시작하면 기존 이미지와 행을 바꿉니다.".format(state))
            a = ask("\n배치 후 Enter=촬영 시작, s=건너뛰기, q=종료: ")
            if a == "q":
                break
            if a == "s":
                skipped += 1
                continue
            folder = folder_name(sc["meta"])
            if state != "none" and mode != "dry_run":
                drop_scene_rows(meta_path, scene)
            for idx, pose in enumerate(poses, 1):
                goal = actual = None
                spread = 0
                if arm is not None:
                    goal = rc.jittered(pose, rng)
                    at_home = False
                    ok, result = rc.go(arm, goal)
                    if not ok:
                        say("  pose{} 이동 실패 - {}".format(idx, rc.describe_failure(result)))
                        b = ask("  Enter=home 복귀 후 종료, n=그 자리에서 종료: ")
                        if b != "n":
                            rc.go_home(arm, "이동 실패")
                            at_home = True
                        raise Stop()
                    time.sleep(args.settle)
                    actual, spread, bad = rc.read_status(arm, samples=5)
                    if bad:
                        say("  ⚠ 읽기 문제 {}".format(bad))
                    if spread > rc.SPREAD_WARN_RAW:
                        say("  ⚠ 떨림: raw 흔들림 {} (약 {:.1f}°). 계속되면 팔을 확인하세요.".format(
                            spread, spread / 12.2))
                else:
                    time.sleep(args.settle)
                line = "  pose{} {:10}".format(idx, pose["name"])
                if goal:
                    line += " 목표 {} 실제 {}".format(rc.fmt_angles(goal), rc.fmt_angles(actual))
                if mode == "dry_run":
                    say(line + "  (저장 안 함)")
                    continue
                say(line + "  " + shoot_pose(cam, args, sc, scene, folder, idx, pose, goal, actual,
                                              spread, meta_path, raw_dir, mode))
            shot_scenes += 1
            if arm is not None and not args.stay:
                at_home = rc.go_home(arm, "다음 장면 배치")
            meta_rows = read_csv(meta_path) if os.path.exists(meta_path) else []
            done = sum(scene_state(meta_rows, raw_dir, s, n_poses) == "done" for s in scenes)
            say("진행: 세션 {} 완료 {} / {} 장면 (이번 실행 촬영 {}, 건너뜀 {})".format(
                args.session, done, len(scenes), shot_scenes, skipped))
    except KeyboardInterrupt:
        say("\nCtrl+C")
        if arm is not None:
            at_home = rc.go_home(arm, "Ctrl+C")
        sys.exit(130)
    except Stop:
        sys.exit(1)
    finally:
        if cam is not None:
            cam.close()
    if arm is not None and not at_home:
        rc.go_home(arm, "종료")
    say("끝. 이번 실행 촬영 {}장면, 건너뜀 {}장면.".format(shot_scenes, skipped))


if __name__ == "__main__":
    main()
