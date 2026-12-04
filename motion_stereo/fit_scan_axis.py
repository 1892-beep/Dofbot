#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""스캔(DIR/scan/c*/A.jpg, B.jpg)의 모든 영상 마커로 1번 축(위치·기울기)과 관측 자세, 영상마다 회전각을 함께 맞춘다. Python 3.6.

왜(2026-12-04): 쌍마다 7자유도로 따로 맞추면 마커가 적은 쪽(+ 쪽, 왼쪽 매트)에서 상대 기하가 흔들려 정류 행이 어긋나고
테이블 깊이가 두 층으로 갈라졌다. 축은 모든 쌍에 공통이므로 10장을 한꺼번에 쓰면 더 안정적이다.

모델: 관측 자세 L(6) 을 축(점 (ax, ay, 0), 방향 = Z 를 tx·ty 만큼 기울인 벡터) 둘레로 θ_i 돌린 것이 영상 i 의 자세.
미지수: L 6 + 축 4 + θ_i (영상 수). 식: 마커 코너마다 2.

  python3 fit_scan_axis.py DIR            # DIR/scan.json 의 중심만, 결과를 DIR/axis_fit.json 과 DIR/scan/c*/poses_fit.json 에 저장
  python3 fit_scan_axis.py DIR --dry      # 저장 없이 출력만
  python3 fit_scan_axis.py DIR --free-tilt  # 축 기울기까지 맞춤 (기본은 수직 축, 위치만)
stereo_capture.py 의 run_pair 는 쌍 폴더에 poses_fit.json 이 있으면 그 자세를 쓴다 (--merge-only DIR --axis-fit 이 이 스크립트를 먼저 돌린다).
"""
from __future__ import print_function
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser("~/src/calib/homography"))


def axis_dir(tx, ty):
    """Z 축을 X 둘레로 tx, Y 둘레로 ty(도) 기울인 단위 벡터."""
    import cv2
    Rx = cv2.Rodrigues(np.array([np.radians(tx), 0.0, 0.0]))[0]
    Ry = cv2.Rodrigues(np.array([0.0, np.radians(ty), 0.0]))[0]
    return Ry @ Rx @ np.array([0.0, 0.0, 1.0])


def rotate_pose(look, theta_deg, p0, n, ms):
    """look 자세를 점 p0, 방향 n 인 축 둘레로 theta 돌린 자세 (stereo_capture.yaw_pose 의 일반형)."""
    import cv2
    Rw = cv2.Rodrigues(n * np.radians(theta_deg))[0]
    Cn = Rw @ (look.cam_center_in_table() - p0) + p0
    Rn = look.R @ Rw.T
    return ms.Pose(Rn, -Rn @ Cn)


def fit(images, look0, axis0, cam, ms, fix_tilt=False):
    """images: [(obj Nx3, pix Nx2, theta0)]. 반환 dict(look, ax, ay, tx, ty, thetas, rms, rms_per_image)."""
    import cv2
    from scipy.optimize import least_squares
    rv0, _ = cv2.Rodrigues(look0.R)
    x0 = np.r_[rv0.ravel(), look0.t, axis0[0], axis0[1], 0.0, 0.0, [im[2] for im in images]]

    def poses(x):
        R, _ = cv2.Rodrigues(x[:3])
        look = ms.Pose(R, x[3:6])
        p0 = np.array([x[6], x[7], 0.0])
        n = axis_dir(0.0 if fix_tilt else x[8], 0.0 if fix_tilt else x[9])
        return [rotate_pose(look, th, p0, n, ms) for th in x[10:]]

    def resid_parts(x):
        out = []
        for pose, (obj, pix, _) in zip(poses(x), images):
            if len(obj) == 0:
                continue
            rv, _ = cv2.Rodrigues(pose.R)
            r, _ = cv2.projectPoints(obj, rv, pose.t, cam.K, cam.dist)
            out.append((r.reshape(-1, 2) - pix).ravel())
        return out

    def resid(x):
        return np.concatenate(resid_parts(x))

    lo = -np.inf * np.ones(len(x0)); hi = np.inf * np.ones(len(x0))
    lo[6:8], hi[6:8] = x0[6:8] - 30.0, x0[6:8] + 30.0      # 축 위치 ±30 mm
    lo[8:10], hi[8:10] = -5.0, 5.0                          # 축 기울기 ±5°
    lo[10:], hi[10:] = x0[10:] - 6.0, x0[10:] + 6.0         # 회전각 ±6°
    sol = least_squares(resid, x0, bounds=(lo, hi), loss="huber", f_scale=2.0, max_nfev=400)
    parts = resid_parts(sol.x)
    rms_each = [float(np.sqrt(np.mean(p ** 2))) for p in parts]
    x = sol.x
    R, _ = cv2.Rodrigues(x[:3])
    return dict(look=ms.Pose(R, x[3:6]), ax=float(x[6]), ay=float(x[7]), tx=float(0.0 if fix_tilt else x[8]), ty=float(0.0 if fix_tilt else x[9]),
                thetas=[float(v) for v in x[10:]], rms=float(np.sqrt(np.mean(resid(x) ** 2))), rms_each=rms_each, poses=poses(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--free-tilt", action="store_true", help="축 기울기(tx, ty)도 맞춘다. 기본은 수직 축으로 두고 위치만 맞춘다 (2026-12-04 비교: 기울기를 풀면 점은 8 % 늘지만 테이블 RMS 5.3 → 6.2 mm)")
    a = ap.parse_args()
    return run(a.dir, dry=a.dry, free_tilt=a.free_tilt)


def run(scan_dir, dry=False, free_tilt=False):
    """스캔 폴더의 축 맞춤. 같은 프로세스에서 부를 수 있게 main 에서 분리(2026-12-04, stereo_capture.merge_scan 이 subprocess 대신 이걸 쓴다).
    실패는 SystemExit 로 알린다(main 과 같음)."""
    import argparse as _ap
    a = _ap.Namespace(dir=scan_dir, dry=dry, free_tilt=free_tilt)
    import cv2
    import jetson_adapter as JA
    import motion_stereo as ms
    import stereo_capture as SC
    import calib_bridge
    cam, mm = JA.load_defaults()
    subs = sorted(glob.glob(os.path.join(a.dir, "scan", "c*")))
    sj = os.path.join(a.dir, "scan.json")
    if os.path.exists(sj):
        want = set("c%+03d" % int(v) for v in json.load(open(sj))["centers"])
        subs = [s for s in subs if os.path.basename(s) in want]
    if not subs:
        sys.exit("%s/scan/ 에 쌍 폴더가 없습니다." % a.dir)
    images, where = [], []
    for sub in subs:
        rec = json.load(open(os.path.join(sub, "poses.json")))["poses"]
        for k, lab in enumerate(("A", "B")):
            img = cv2.imread(os.path.join(sub, lab + ".jpg"))
            obj, pix, ids = SC.marker_points(img, mm, ms)
            th0 = float(rec[k]["tries"][-1]["servo_cmd"][0]) - SC.LOOK[0]
            images.append((obj, pix, th0))
            where.append((sub, lab, ids, th0))
            print("%s/%s 마커 %s 명령 회전 %+.0f°" % (os.path.basename(sub), lab, ids, th0))
    look0 = JA.extrinsics_pose(ms)
    r = fit(images, look0, calib_bridge.BASE_IN_MAT, cam, ms, fix_tilt=not a.free_tilt)
    print("\n전체 맞춤: 재투영 RMS %.2f px (영상 %d, 코너 %d)" % (r["rms"], len(images), sum(len(im[1]) for im in images)))
    print("1번 축 위치 (%.1f, %.1f) mm (보정값 %s), 기울기 X %.2f° Y %.2f°" % (r["ax"], r["ay"], calib_bridge.BASE_IN_MAT, r["tx"], r["ty"]))
    C0 = look0.cam_center_in_table(); C1 = r["look"].cam_center_in_table()
    print("관측 자세 카메라 %s → %s" % (C0.round(1), C1.round(1)))
    j = 0
    out = dict(rms=r["rms"], ax=r["ax"], ay=r["ay"], tx=r["tx"], ty=r["ty"], look_R=r["look"].R.tolist(), look_t=r["look"].t.tolist(), pairs={})
    for i, (sub, lab, ids, th0) in enumerate(where):
        rms_i = r["rms_each"][j] if len(ids) else float("nan")
        if len(ids):
            j += 1
        print("  %s/%s θ %+7.2f° (명령 %+.0f°, 차이 %+.2f°)  재투영 %.2f px" % (os.path.basename(sub), lab, r["thetas"][i], th0, r["thetas"][i] - th0, rms_i))
        out["pairs"].setdefault(os.path.basename(sub), {})[lab] = dict(R=r["poses"][i].R.tolist(), t=r["poses"][i].t.tolist(), theta=r["thetas"][i], markers=ids, rms=rms_i)
    for name, d in out["pairs"].items():
        print("  %s 회전각 %.2f°" % (name, d["B"]["theta"] - d["A"]["theta"]))
    if a.dry:
        return 0
    with open(os.path.join(a.dir, "axis_fit.json"), "w") as f:
        json.dump(out, f, indent=1)
    for sub in subs:
        d = out["pairs"][os.path.basename(sub)]
        with open(os.path.join(sub, "poses_fit.json"), "w") as f:
            json.dump(dict(A=d["A"], B=d["B"], ax=out["ax"], ay=out["ay"], tx=out["tx"], ty=out["ty"], source="fit_scan_axis.py"), f, indent=1)
    print("저장: %s/axis_fit.json, scan/c*/poses_fit.json" % a.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
