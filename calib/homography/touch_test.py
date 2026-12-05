# -*- coding: utf-8 -*-
"""보정 매트 v2 터치 시험 - 그리퍼에 이쑤시개를 물리고 매트의 터치점(F1~F9, V1~V4)을 찍어 팔 쪽 오차를 잰다

기본 실행은 계획만 출력한다 (팔을 움직이지 않음). --execute 가 있어야 움직이고, 움직이기 전에 MOVE 를 입력해야 한다.
구동 (2026-12-01 사용자 지정): 경유점마다 1~5번을 함께 움직이고 속도는 45도/초 이하 (--speed, 기본 45).
  src/CLAUDE.md 이동 규칙의 "한 번에 한 관절, 30도/초 이하"와 다르다 - 이 스크립트에서만 쓰는 예외다.
  유지하는 것: hardware.lock 단독 점유, 연결 때 1~6번을 읽어 위치를 모르면 거부, 읽은 직후 같은 서보 쓰기 방지(ServoBus.write),
  경유점마다 1~6번을 읽어 목표와 8도 넘게 다르면 정지, 실행 전 경로 검사(경유점 사이에서 끝이 5 mm 아래로 또는 양 끝보다 5 mm 넘게 내려가면 거부).
  --step 을 주면 규칙대로 한 번에 한 관절(pick_yolo.Runner, 30도/초 이하)로 움직인다.
통신은 pick_yolo --smooth 와 같은 ServoBus.write6 이다. 6번(그리퍼)에는 연결 때 읽은 각도를 그대로 다시 보낸다
  (이쑤시개가 헐거워지면 servo_ui 에서 물릴 때 준 각도를 --grip 으로 지정). --step 에서는 6번에 명령을 보내지 않는다.
이쑤시개는 실행 전에 servo_ui 로 물려 두고, 팔은 관측 자세에 둔다.

좌표는 매트 좌표 (X 오른쪽, Y 정면, mm). 터치점의 실제 좌표는 ~/src/calib/touch_points.csv (인쇄 배율 반영) 에서 읽는다.
경로: 관측 자세 -> 점 위 --safe mm (관절 보간) -> 수직으로 --z mm 까지 내려감 -> [사람이 어긋남을 읽어 입력] -> 올라감 -> 다음 점 -> 관측 자세
  --tool L : 이쑤시개가 그리퍼 끝보다 나온 길이 mm. 주면 이쑤시개 끝을 기준으로 풀고 --z / --safe 도 이쑤시개 끝 높이다.
             (안 주면 그리퍼 끝 기준이라, 그리퍼가 기울어진 점에서는 이쑤시개 끝이 L x sin(기울어진 각) 만큼 바깥에 찍힌다)
  --z 는 처음엔 높게(예: 10) 시작하고, 멈춘 자리에서 d2 / d1 / u1 로 종이에 닿기 직전까지 조절한다.

멈춘 자리에서 입력
  3 -2      이쑤시개 끝이 목표보다 오른쪽(+X) 3 mm, 로봇 쪽(-Y) 2 mm 에 있음  (매트 좌표, 목표 기준. 1 mm 모눈·원 2 / 5 mm 로 읽는다)
  d2 / u2   2 mm 더 내려감 / 올라감 (한 번에 5 mm 까지. 다음 점은 다시 --z 높이에서 시작한다)
            --tool 을 주면 명령 높이 -25 mm 까지 내릴 수 있다 (실제 끝이 명령보다 높게 오는 만큼 내려서 닿게 한다)
  s         기록하지 않고 다음 점
  q         올라간 뒤 관측 자세로 돌아가 끝냄

실행
  cd ~/src/calib/homography
  python3 touch_test.py all --tool 22 --z 10                    # 계획만 (F1~F9)
  python3 touch_test.py all --tool 22 --z 10 --execute          # 보정용 점
  python3 touch_test.py val --tool 22 --z 10 --execute          # 검증용 점 (V1~V4)
  python3 touch_test.py F8 F9 --tool 22 --z 10 --execute        # 고른 점만
  python3 touch_test.py --xy 0 220 --tool 22 --z 10 --execute   # 임의의 매트 좌표
  python3 touch_test.py full --tool 22 --z 15 --execute          # F + V + E 모든 점 (높이·반지름 기울기까지 맞출 때)
  python3 touch_test.py fit                           # 기록(~/src/calib/touch_log.csv)으로 보정값 계산 (파일은 바꾸지 않음)
  python3 touch_test.py fit --all --slope             # 모든 점으로 위치 + 반지름 기울기 + 높이(CORR_Z) 계산
"""
from __future__ import print_function
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

CALIB_DIR = os.environ.get("DOFBOT_CALIB_DIR", os.path.expanduser("~/src/calib"))
POINTS_CSV = os.path.join(CALIB_DIR, "touch_points.csv")
LOG_CSV = os.path.join(CALIB_DIR, "touch_log.csv")
LOG_HEAD = ["time", "name", "X", "Y", "z", "base_x", "base_y", "s1", "s2", "s3", "s4", "s5",
            "quant_X", "quant_Y", "dX", "dY", "cfg"]
Z_LOW = -25.0           # --tool 일 때 d 로 내려갈 수 있는 가장 낮은 명령 높이 (실제 끝은 명령보다 높게 올 수 있다)
D_MAX = 5.0             # d / u 한 번에 움직이는 최대 거리 mm


def cfg_text(bridge, arm):
    """기록할 때의 보정값. 보정값을 바꾸기 전·후 기록이 fit 에서 섞이지 않게 한다."""
    return "B(%.1f %.1f) yaw%.2f R(%.2f %.3f) Z(%.2f %.3f)%s" % (bridge.BASE_IN_MAT[0], bridge.BASE_IN_MAT[1], float(getattr(bridge, "BASE_YAW_DEG", 0.0)),
                                                              arm.CORR_R[0], arm.CORR_R[1], arm.CORR_Z[0], arm.CORR_Z[1], "" if arm.CORR_ENABLE else " off")


def row_cfg(r):
    return r.get("cfg") or ((r.get(None) or [""])[0])


EXTRA = {"E1": (0, 190), "E2": (0, 260), "E3": (-100, 190), "E4": (100, 190)}   # 매트 표기 좌표


def load_points():
    if not os.path.exists(POINTS_CSV):
        sys.exit("%s 가 없습니다. 매트 배율 보정(1번 단계)을 먼저 실행하세요." % POINTS_CSV)
    pts, sx, sy = {}, 1.0, 1.0
    with open(POINTS_CSV) as f:
        for row in csv.DictReader(f):
            pts[row["name"]] = (float(row["real_x"]), float(row["real_y"]))
            if float(row["label_x"]) and float(row["label_y"]):
                sx, sy = float(row["real_x"]) / float(row["label_x"]), float(row["real_y"]) / float(row["label_y"])
    # 추가 점 E1~E4: 매트에 원 표시는 없지만 10 mm 모눈 교차점이다 (표기 좌표에 같은 인쇄 배율을 곱한다).
    # 팔이 못 닿는 F2·F5·V1·V2 대신 가까운 쪽(반지름 약 190~210)과 정면 먼 쪽을 채워 반지름 범위를 넓힌다.
    for name, (lx, ly) in EXTRA.items():
        pts.setdefault(name, (round(lx * sx, 2), round(ly * sy, 2)))
    return pts


def pick_targets(a):
    if a.xy:
        return [("P(%g,%g)" % (a.xy[0], a.xy[1]), (a.xy[0], a.xy[1]))]
    pts = load_points()
    names = []
    for n in a.points:
        if n == "all":
            names += sorted((k for k in pts if k.startswith("F")), key=lambda k: int(k[1:]))
        elif n == "val":
            names += sorted((k for k in pts if k.startswith("V")), key=lambda k: int(k[1:]))
        elif n == "ext":
            names += sorted(EXTRA)
        elif n == "full":
            names += sorted(pts, key=lambda k: ("FVE".index(k[0]), int(k[1:])))
        elif n in pts:
            names.append(n)
        else:
            sys.exit("모르는 점 이름: %s (가능: all, val, ext, full, %s)" % (n, ", ".join(sorted(pts))))
    if not names:
        sys.exit("찍을 점을 지정하세요 (예: full, all, val, ext, F5, --xy 0 220). 보정값 계산은 fit.")
    return [(n, pts[n]) for n in names]


# ------------------------------------------------------------------ 계획
def quant_error(P, x, y, z, s5):
    """정수 각도로 반올림해서 생기는 끝 위치 차이 (매트 좌표 dX, dY mm). 기구학 모델로 계산한 값."""
    xc, yc, _ = P.arm._corrected(x, y, z)
    fx, fy = P.K.fk(P.K.servo_to_q(s5))[:2]
    return -(fy - yc), fx - xc


def descend(P, x, y, z0, z1, pitch, grip):
    sol, pitch = P.segment((x, y, z0), (x, y, z1), pitch0=pitch)
    return [s + [grip] for s in sol], pitch


def plan_point(P, cur, x, y, zs, z, grip):
    """현재 서보 cur(6개) -> 점 위 zs -> z. 반환: (단계 목록, 내려간 뒤 기울기)"""
    first, pitch = P.segment((x, y, zs), (x, y, zs))
    steps = [("점 위 %.0f mm (관절 보간)" % zs, [v + [grip] for v in P.joint_path(cur[:5], first[0])])]
    down, pitch = descend(P, x, y, zs, z, pitch, grip)
    steps.append(("내려가기 %.0f mm" % z, down))
    return steps, pitch


STEP = [False]          # --step: 한 번에 한 관절 (pick_yolo.Runner)
FREE_SPEED_MAX = 45.0   # 함께 움직일 때 속도 상한 (deg/s)


def check_free(P, steps, cur):
    """1~5번을 함께 움직일 때: 경유점 사이를 5등분해 끝 높이를 본다."""
    prev = list(cur)
    for label, cmds in steps:
        for s6 in cmds:
            za, zb = P.tip_z(prev), P.tip_z(s6)
            zmin = min(P.tip_z([a + (b - a) * k / 5.0 for a, b in zip(prev[:5], s6[:5])]) for k in range(6))
            if zmin < P.Z_FLOOR or zmin < min(za, zb) - P.Z_DIP:
                raise RuntimeError("이동 중 작업대에 닿을 위험: %s: 끝 높이 %.0f mm (시작 %.0f, 끝 %.0f)" % (label, zmin, za, zb))
            prev = s6


def checked(P, steps, cur):
    if not STEP[0]:
        check_free(P, steps, cur)
        return steps
    plan = P.with_orders(steps, cur)
    bad = P.check_path(plan, cur)
    if bad:
        raise RuntimeError("이동 중 작업대에 닿을 위험: %s" % bad[0])
    return plan


def make_free_runner(P, speed):
    class FreeRunner(P.SmoothRunner):
        """경유점마다 1~6번을 ServoBus.write6 으로 함께 보낸다 (pick_yolo --smooth 와 같은 통신, 실물에서 쓰던 방식).
        2026-12-01 실물: 1~5번에 단일 명령을 쉬지 않고 이어 보냈더니 4번이 명령을 무시했다. 그래서 write6 으로 바꿨다.
        6번에는 이쑤시개를 물린 값(grip)을 그대로 다시 보내고, 도착 확인은 1~5번만 한다."""

        def move5(self, s6):
            tgt = [int(v) for v in s6]
            now = self.move_all(tgt, check=False)
            for i in range(5):
                if abs(now[i] - tgt[i]) > P.SMOOTH_TOL:
                    raise RuntimeError("%d번 목표 %d° 인데 %d° - 명령이 무시되었거나 막힘, 정지" % (i + 1, tgt[i], now[i]))
            return now

    run = FreeRunner(speed)
    # SmoothRunner 는 30 으로 자르므로 다시 정한다. move_all 이 이동 시간을 ms 로 내림하므로 0.5 % 낮춰 상한을 넘지 않게 한다
    run.speed = max(5.0, min(FREE_SPEED_MAX, float(speed))) * 0.995
    return run


def run_steps(P, run, steps, cur):
    plan = checked(P, steps, cur)
    if STEP[0]:
        if run is None:
            P.show_plan(plan, None)
            return list(plan[-1][1][-1][0])
        return [int(v) for v in P.execute(plan, cur, run, pause=False)]
    if run is None:
        prev = list(cur)
        for label, cmds in steps:
            for s6 in cmds:
                print("  %-24s %s  끝 %.0f mm  (관절 변화 최대 %d도)" % (label, s6, P.tip_z(s6), max(abs(a - b) for a, b in zip(prev[:5], s6[:5]))))
                prev = s6
        return list(steps[-1][1][-1])
    out = list(cur)
    for label, cmds in steps:
        print("  > %s" % label)
        for s6 in cmds:
            now = run.move5(s6)
            out = list(s6[:5]) + [int(now[5])]
    time.sleep(0.4)                                              # 멈춘 뒤 흔들림이 가라앉게
    return out


def log_row(row):
    new = not os.path.exists(LOG_CSV)
    with open(LOG_CSV, "a") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_HEAD)
        w.writerow(row)


def ask(prompt):
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def cmd_touch(a):
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import pick_yolo as P                      # 계획·검사·구동을 그대로 쓴다 (팔과 통신하지 않는 import)
    import calib_bridge
    from calib_bridge import mat_to_base, BASE_IN_MAT
    cfg = cfg_text(calib_bridge, P.arm)
    P.GRASP_BACK = 0.0                         # 터치 시험은 항상 끝단(또는 이쑤시개 끝)을 목표에 보낸다

    targets = pick_targets(a)
    STEP[0] = bool(a.step)
    if a.tool:
        # 이쑤시개 끝을 그리퍼 끝(TCP)으로 본다: 4번 축 -> 끝 길이를 이 실행에서만 늘린다 (dofbot_kin.py 파일은 그대로).
        # 그리퍼가 기울어진 자세에서도 이쑤시개 끝이 목표에 오게 되고, --z / --safe 도 이쑤시개 끝 높이가 된다.
        P.K.L4 = P.K.L4 + float(a.tool)
        print("이쑤시개 %.0f mm 반영: 끝 길이 L4 = %.0f mm, --z / --safe 는 이쑤시개 끝 높이" % (a.tool, P.K.L4))
        # 실물(2026-12-01): 명령 높이 0 에서 이쑤시개 끝이 3~14 mm 떠 있었다(멀수록 큼). 닿을 때까지 내릴 수 있게
        # 이 실행에서만 높이 하한을 푼다. 내려가는 것은 사람이 d 로 한 번에 5 mm 이하씩 지켜보며 한다.
        P.arm.WORKSPACE["z"] = (Z_LOW - 20.0, P.arm.WORKSPACE["z"][1])
        P.Z_FLOOR = Z_LOW - 20.0
    zmin = Z_LOW if a.tool else 5.0
    zs, z0 = float(a.safe), float(a.z)
    if z0 >= zs:
        sys.exit("--z 는 --safe 보다 낮아야 합니다.")
    if z0 < (0.0 if a.tool else 5.0):
        sys.exit("--z 는 %d 이상으로 시작하세요. 더 내려가는 것은 멈춘 자리에서 d 로 합니다." % (0 if a.tool else 5))
    z = z0
    look = list(P.arm.LOOK)
    print("1번 축 위치 BASE_IN_MAT = (%.1f, %.1f), 처짐 보정 %s CORR_R = %s"
          % (BASE_IN_MAT[0], BASE_IN_MAT[1], "켜짐" if P.arm.CORR_ENABLE else "꺼짐", (P.arm.CORR_R,)))

    run, grip = None, int(170 if a.grip is None else a.grip)
    if a.execute:
        try:
            run = P.Runner(min(30.0, a.speed)) if STEP[0] else make_free_runner(P, a.speed)
            print("구동: %s, 속도 %.0f도/초" % (("한 번에 한 관절", min(30.0, a.speed)) if STEP[0] else ("1~5번 함께", run.speed)))
        except RuntimeError as e:
            sys.exit("[정지] %s" % e)
        now = run.angles()
        if not run.usable() or any(v is None for v in now):
            run.close()
            sys.exit("[정지] 위치를 모르는 관절이 있습니다. servo_ui 로 확인하세요.")
        cur = [int(v) for v in now]
        if max(abs(c - l) for c, l in zip(cur[:5], look)) > P.LOOK_TOL:
            run.close()
            sys.exit("[정지] 관측 자세 %s 가 아닙니다 (지금 %s). servo_ui 나 sort_ui 의 '관측 자세로' 로 옮긴 뒤 다시 실행하세요." % (look, cur[:5]))
        grip = cur[5] if a.grip is None else int(a.grip)
        if abs(grip - cur[5]) > 10:
            run.close()
            sys.exit("[정지] --grip %d 이 지금 6번 각도 %d 와 10도 넘게 다릅니다." % (grip, cur[5]))
        cur[5] = grip
    else:
        cur = look + [grip]

    # 먼저 모든 점이 풀리는지 본다 (도중에 닿지 않는 점에서 멈추지 않게)
    usable = []
    for name, (X, Y) in targets:
        x, y = mat_to_base(X, Y)
        try:
            steps, _ = plan_point(P, look + [grip], x, y, zs, z, grip)
            checked(P, steps, look + [grip])
            s5 = steps[-1][1][-1][:5]
            qX, qY = quant_error(P, x, y, z, s5)
            print("  %-10s 매트 (%7.1f, %6.1f) -> 로봇 (x %6.1f, y %7.1f) 반지름 %5.1f  서보 %s  반올림 차이 (%+.1f, %+.1f) mm"
                  % (name, X, Y, x, y, math.hypot(x, y), s5, qX, qY))
            usable.append((name, (X, Y)))
        except RuntimeError as e:
            print("  %-10s 매트 (%7.1f, %6.1f) 건너뜀: %s" % (name, X, Y, e))
    if not usable:
        if run:
            run.close()
        sys.exit("찍을 수 있는 점이 없습니다.")
    if run is None:
        print("\n계획만 출력했습니다 (--execute 로 실행). 첫 점의 경로:")
        name, (X, Y) = usable[0]
        x, y = mat_to_base(X, Y)
        run_steps(P, None, plan_point(P, cur, x, y, zs, z, grip)[0], cur)
        return

    print("\n그리퍼(6번)는 %s. 이쑤시개가 단단히 물려 있는지, 매트 위에 물체가 없는지 확인하세요."
          % ("명령을 보내지 않습니다" if STEP[0] else "%d도를 유지하도록 보냅니다" % grip))
    if ask("팔 주변을 비우고, %d점을 찍으려면 MOVE 입력: " % len(usable)) != "MOVE":
        run.close()
        sys.exit("취소했습니다.")

    done = 0
    try:
        for name, (X, Y) in usable:
            x, y = mat_to_base(X, Y)
            z = z0                                               # 점마다 처음 높이에서 다시 시작 (닿는 높이가 점마다 다르다)
            print("\n[%s] 매트 (%.1f, %.1f)" % (name, X, Y))
            steps, pitch = plan_point(P, cur, x, y, zs, z, grip)
            cur = run_steps(P, run, steps, cur)
            quit_all = False
            while True:
                ans = ask("  %s z %.0f mm | 닿기 직전까지 d2·d1 (올리기 u1) 로 맞춘 뒤 어긋남 'dX dY' (mm, 오른쪽 + / 정면 +), s 건너뜀, q 끝: " % (name, z))
                if ans in ("s", "q"):
                    quit_all = ans == "q"
                    break
                if ans[:1] in ("d", "u") and ans[1:].replace(".", "", 1).isdigit():
                    if float(ans[1:]) > D_MAX:
                        print("    한 번에 %.0f mm 까지만 움직입니다 (끝을 보면서 나눠서 내리세요)." % D_MAX)
                        continue
                    z2 = z + (-1 if ans[0] == "d" else 1) * float(ans[1:])
                    if not (zmin <= z2 < zs):
                        print("    높이는 %.0f mm 이상, --safe 미만이어야 합니다." % zmin)
                        continue
                    try:
                        rows, pitch = descend(P, x, y, z, z2, pitch, grip)
                        cur = run_steps(P, run, [("높이 %.0f -> %.0f mm" % (z, z2), rows)], cur)
                        z = z2
                    except RuntimeError as e:
                        print("    못 감: %s" % e)
                    continue
                try:
                    dX, dY = [float(v) for v in ans.replace(",", " ").split()]
                except ValueError:
                    print("    숫자 두 개를 입력하세요 (예: 3 -2).")
                    continue
                qX, qY = quant_error(P, x, y, z, cur[:5])
                log_row([time.strftime("%Y-%m-%d %H:%M:%S"), name, "%.2f" % X, "%.2f" % Y, "%.1f" % z, "%.1f" % x, "%.1f" % y]
                        + cur[:5] + ["%.2f" % qX, "%.2f" % qY, "%.1f" % dX, "%.1f" % dY, cfg])
                done += 1
                break
            up, pitch = descend(P, x, y, z, zs, pitch, grip)
            cur = run_steps(P, run, [("올라가기 %.0f mm" % zs, up)], cur)
            if quit_all:
                break
        back = [("관측 자세 (관절 보간)", [v + [grip] for v in P.joint_path(cur[:5], look)])]
        cur = run_steps(P, run, back, cur)
        print("\n기록 %d점 -> %s   (보정값 계산: python3 touch_test.py fit)" % (done, LOG_CSV))
    except (RuntimeError, KeyboardInterrupt) as e:
        print("\n[정지] %s\n팔은 지금 위치에 있습니다. servo_ui 로 확인한 뒤 올려 주세요. (기록 %d점은 저장됨)" % (e, done))
        sys.exit(1)
    finally:
        run.close()


# ------------------------------------------------------------------ 보정값 계산
def cmd_fit(a):
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import calib_bridge
    from calib_bridge import BASE_IN_MAT
    yaw0 = float(getattr(calib_bridge, "BASE_YAW_DEG", 0.0))
    if not os.path.exists(LOG_CSV):
        sys.exit("%s 가 없습니다. 먼저 터치 시험을 하세요." % LOG_CSV)
    rows = [r for r in csv.DictReader(open(LOG_CSV)) if (a.all or r["name"].startswith("F"))]
    if a.since:
        rows = [r for r in rows if r["time"] >= a.since]
    if a.drop:
        rows = [r for r in rows if r["name"] not in a.drop]
    import dofbot_arm as arm
    now_cfg = cfg_text(calib_bridge, arm)
    same = [q for q in rows if row_cfg(q) == now_cfg]
    if same and len(same) != len(rows):
        print("지금 보정값(%s)에서 찍은 기록 %d점만 씁니다 (다른 보정값·표시 없는 기록 %d점 제외)." % (now_cfg, len(same), len(rows) - len(same)))
        rows = same
    elif not same and not a.since:
        print("주의: 기록에 보정값 표시가 없습니다. 보정값을 바꾸기 전 기록이 섞이지 않게 --since '날짜 시각' 을 주세요.")
    if a.last:                                                   # 점마다 가장 나중 기록만 (다시 찍은 값이 앞의 값을 대신한다)
        latest = {}
        for q in rows:
            latest[q["name"]] = q
        rows = [q for q in rows if latest[q["name"]] is q]
    if len(rows) < 4:
        sys.exit("기록이 %d점뿐입니다 (4점 이상 필요)." % len(rows))
    X = np.array([float(r["X"]) for r in rows]); Y = np.array([float(r["Y"]) for r in rows])
    e = np.array([[float(r["dX"]) - float(r["quant_X"]), float(r["dY"]) - float(r["quant_Y"])] for r in rows])
    raw = np.array([[float(r["dX"]), float(r["dY"])] for r in rows])
    vx, vy = X - BASE_IN_MAT[0], Y - BASE_IN_MAT[1]              # 1번 축에서 목표까지 (매트 좌표)
    r = np.hypot(vx, vy)
    ur = np.c_[vx / r, vy / r]                                   # 반지름 방향
    ut = np.c_[-ur[:, 1], ur[:, 0]]                              # 위에서 볼 때 반시계 방향
    print("기록 %d점 (%s)   측정 어긋남: 평균 %.1f / 최대 %.1f mm" % (len(rows), ", ".join(sorted(set(q["name"] for q in rows))),
                                                          np.hypot(*raw.T).mean(), np.hypot(*raw.T).max()))
    print("  정수 각도 반올림 몫을 뺀 어긋남: 평균 %.1f / 최대 %.1f mm" % (np.hypot(*e.T).mean(), np.hypot(*e.T).max()))
    print("  반지름 방향 평균 %+.1f mm (+ = 더 멀리), 회전 방향 평균 %+.1f mm" % ((e * ur).sum(1).mean(), (e * ut).sum(1).mean()))
    # e = t + (A + B (r - 200)) ur + w r ut
    cols = [np.r_[np.ones(len(r)), np.zeros(len(r))], np.r_[np.zeros(len(r)), np.ones(len(r))],
            np.r_[ur[:, 0], ur[:, 1]], np.r_[(r - 200) * ur[:, 0], (r - 200) * ur[:, 1]], np.r_[r * ut[:, 0], r * ut[:, 1]]]
    names = ["tX", "tY", "A", "B", "w"]
    # 기울기 B 는 반지름 범위가 넓을 때만(--slope) 맞춘다. 범위가 좁으면 A 와 구분되지 않아 값이 크게 흔들린다.
    if len(rows) < 6:
        use = [0, 1, 4]
    elif a.slope and (r.max() - r.min()) >= 60:
        use = [0, 1, 2, 3, 4]
    else:
        use = [0, 1, 2, 4]
    Amat = np.stack([cols[k] for k in use], 1)
    b = np.r_[e[:, 0], e[:, 1]]
    sol = np.linalg.lstsq(Amat, b, rcond=-1)[0]
    p = dict(zip(names, [0.0] * 5))
    p.update({names[k]: v for k, v in zip(use, sol)})
    res = (b - Amat @ sol).reshape(2, -1).T
    print("\n맞춘 값 (%s, 반지름 %.0f~%.0f mm)" % ({3: "점이 적어 원점·방향만", 4: "원점·반지름 상수·방향", 5: "원점·반지름 상수와 기울기·방향"}[len(use)], r.min(), r.max()))
    print("  원점 어긋남 t = (%+.1f, %+.1f) mm,  반지름 오차 %+.2f %+.3f (r - 200) mm,  1번 방향 %+.2f 도"
          % (p["tX"], p["tY"], p["A"], p["B"], math.degrees(p["w"])))
    print("  맞춘 뒤 남는 어긋남: 평균 %.1f / 최대 %.1f mm  <- 이 값이 반복 오차(유격)보다 크면 모델이 안 맞는 것" % (np.hypot(*res.T).mean(), np.hypot(*res.T).max()))
    try:
        cr = arm.CORR_R if arm.CORR_ENABLE else (0.0, 0.0)
    except Exception:
        cr = (0.0, 0.0)
    print("\n제안 (파일은 바꾸지 않았습니다. 고친 뒤 val 점으로 다시 찍어 확인하세요)")
    print("  calib_bridge.py   BASE_IN_MAT = (%.1f, %.1f)     (지금 (%.1f, %.1f))"
          % (BASE_IN_MAT[0] + p["tX"], BASE_IN_MAT[1] + p["tY"], BASE_IN_MAT[0], BASE_IN_MAT[1]))
    if len(use) >= 4:
        print("  dofbot_arm.py     CORR_R = (%.2f, %.3f)          (지금 (%.2f, %.3f))%s" % (cr[0] + p["A"], cr[1] + p["B"], cr[0], cr[1],
              "" if len(use) == 5 else "   기울기까지 맞추려면 --slope"))
    print("  calib_bridge.py   BASE_YAW_DEG = %.2f              (지금 %.2f)   1번 방향 %+.2f 도 = 반지름 250 mm 에서 %.1f mm"
          % (yaw0 - math.degrees(p["w"]), yaw0, math.degrees(p["w"]), abs(p["w"]) * 250))
    print("\n점별 (측정 dX dY -> 맞춘 뒤 남는 양 mm | 반지름, 닿은 명령 높이 z)")
    for q, m, rr, rad in zip(rows, raw, res, r):
        print("  %-4s %s  (%+5.1f, %+5.1f) -> (%+5.1f, %+5.1f)  %4.1f | r %3.0f  z %+5.1f"
              % (q["name"], q["time"][11:], m[0], m[1], rr[0], rr[1], math.hypot(rr[0], rr[1]), rad, float(q["z"])))
    # 높이: 닿은 명령 높이 z_t 에서 실제 끝이 0 이므로, 끝은 명령보다 -z_t 만큼 높게 온다. dofbot_arm 과 같은 반지름(보정한 명령 반지름, 범위 고정)으로 맞춘다.
    zt = np.array([float(q["z"]) for q in rows])
    rc = []
    for q in rows:
        xc, yc, _ = arm._corrected(float(q["base_x"]), float(q["base_y"]), float(q["z"]))
        rc.append(min(max(math.hypot(xc, yc), arm.CORR_RANGE[0]), arm.CORR_RANGE[1]))
    rc = np.array(rc)
    if len(rows) >= 5 and (rc.max() - rc.min()) >= 40:
        D, C = np.polyfit(rc - 200, -zt, 1)
        zres = -zt - (C + D * (rc - 200))
        cz = arm.CORR_Z if arm.CORR_ENABLE else (0.0, 0.0)
        print("\n높이 (닿은 명령 높이 z 로 계산, 명령 반지름 %.0f~%.0f mm)" % (rc.min(), rc.max()))
        print("  끝이 명령보다 %+.1f %+.3f (r - 200) mm 높게 옴.  맞춘 뒤 남는 양: 평균 %.1f / 최대 %.1f mm" % (C, D, np.abs(zres).mean(), np.abs(zres).max()))
        print("  dofbot_arm.py     CORR_Z = (%.2f, %.3f)          (지금 (%.2f, %.3f))" % (cz[0] + C, cz[1] + D, cz[0], cz[1]))
        print("  이 값을 넣으면 l2_sort_v2/sort_config.json 의 tip_z_fix_mm 는 0 으로 하고, 물체별 z 는 실제 높이로 다시 확인한다.")
        print("  (모든 점을 닿기 직전까지 내린 뒤 기록했을 때만 맞는 값이다. 떠 있는 채 기록한 점이 있으면 --drop 으로 뺀다.)")
    else:
        print("\n높이: 반지름 범위가 좁아(명령 반지름 %.0f~%.0f mm) CORR_Z 를 제안하지 않습니다. full 로 가까운 점까지 찍으세요." % (rc.min(), rc.max()))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        p = argparse.ArgumentParser(prog="touch_test.py fit")
        p.add_argument("--all", action="store_true", help="V·E 점 기록도 함께 쓴다 (기본은 F 점만). 높이·기울기를 맞출 때 쓴다")
        p.add_argument("--last", action="store_true", help="점마다 가장 나중 기록만 쓴다 (다시 찍은 점이 앞의 기록을 대신)")
        p.add_argument("--drop", nargs="+", default=[], help="빼고 맞출 점 이름 (예: --drop F3)")
        p.add_argument("--slope", action="store_true", help="반지름 오차의 기울기도 맞춘다 (반지름 범위 60 mm 이상일 때만)")
        p.add_argument("--since", help="이 시각 이후 기록만 (예: '2026-12-01 18:00')")
        return cmd_fit(p.parse_args(sys.argv[2:]))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("points", nargs="*", help="all (F1~F9), val (V1~V4), 또는 점 이름")
    p.add_argument("--xy", nargs=2, type=float, metavar=("X", "Y"), help="임의의 매트 좌표 mm")
    p.add_argument("--tool", type=float, default=0.0, help="이쑤시개가 그리퍼 끝보다 나온 길이 mm. 주면 --z / --safe 가 이쑤시개 끝 높이가 된다")
    p.add_argument("--z", type=float, default=30.0, help="내려갈 끝 높이 mm (--tool 을 주면 이쑤시개 끝, 아니면 그리퍼 끝)")
    p.add_argument("--safe", type=float, default=70.0, help="점 사이를 옮겨 다니는 높이 mm")
    p.add_argument("--speed", type=float, default=45.0, help="관절 속도 deg/s (함께 움직일 때 상한 45, --step 은 상한 30)")
    p.add_argument("--step", action="store_true", help="한 번에 한 관절씩 움직인다 (src/CLAUDE.md 이동 규칙의 기본 방식, 느림)")
    p.add_argument("--grip", type=int, default=None, help="이동 중 6번에 유지시킬 각도 (기본: 연결 때 읽은 값). 이쑤시개가 헐거워지면 물릴 때 준 각도를 지정")
    p.add_argument("--execute", action="store_true", help="실제로 팔을 움직인다")
    cmd_touch(p.parse_args())


if __name__ == "__main__":
    main()
