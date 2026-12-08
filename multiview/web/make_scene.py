#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""태블릿 점군(depth_probe.py 결과)을 웹 뷰어(web/index.html)용 데이터 묶음으로 만든다. Python 3.6, Jetson 에서 실행.

  python3 make_scene.py ../runs/pair_20261208_042726 --label "물체 5개 (작업 칸)"
  python3 make_scene.py ../runs/tablet_A ../runs/pair_B --label "A" --label "B" --tag base
  python3 make_scene.py --list                 # 점군이 있는 폴더 목록

읽는 것 (폴더마다): depth_points_<꼬리표>.ply, depth_summary_<꼬리표>.json, frame.json, frame.jpg, (있으면) detections.json, arm.jpg
만드는 것 (--out, 기본 web/data): index.json [{key, label, time, file, note}], scene_<key>.json
  scene: meta(시각·모델·바닥 오차·태블릿 위치), cloud(xyz int16 0.5 mm 단위·rgb, base64), objects(depth_summary 그대로),
         detections(팔 카메라 검출), markers(매트 마커 네 귀), cam(태블릿 위치와 시야 네 귀), photos(줄인 사진)
index.json 의 note 는 사람이 적는 설명이며 같은 key 면 유지한다. 게시(아티팩트)는 자동으로 하지 않는다.
"""
from __future__ import print_function
import argparse
import base64
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "runs")
SRC = os.path.dirname(os.path.dirname(HERE))


def read_ply(path):
    b = open(path, "rb").read()
    i = b.index(b"end_header\n") + 11
    return np.frombuffer(b[i:], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])


def photo(path, width):
    if not os.path.exists(path):
        return None
    img = cv2.imread(path)
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, int(round(h * width / float(w)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def marker_corners():
    """매트 위(z = 0) 마커의 네 귀 {id: [[x, y] * 4]}. 대회용 코드는 읽기만 한다."""
    try:
        sys.path.insert(0, os.path.join(SRC, "motion_stereo"))
        import jetson_adapter
        _, mm = jetson_adapter.load_defaults()
    except Exception as e:  # 마커 없이도 뷰어는 동작한다
        print("마커 배치를 읽지 못함 (%s) → 마커 없이 만듦" % e)
        return {}
    out = {}
    for k, c in mm.items():
        c = np.asarray(c, float)
        if np.abs(c[:, 2]).max() < 1.0:
            out[str(int(k))] = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in c]
    return out


ARM_SMOOTH = False      # --arm-smooth: 폴더의 arm_smooth.npz(agent/arm_smooth.py)를 팔 점군으로 쓴다


def arm_cloud(folder, n_max=140000):
    """폴더의 stereo.json(scan_pair.py)이 가리키는 팔 카메라 스캔의 합친 점군 → (cloud dict, meta dict). 없으면 (None, None)."""
    sp = os.path.join(folder, "stereo.json")
    if not os.path.exists(sp):
        return None, None
    st = json.load(open(sp, encoding="utf-8"))
    smooth = ARM_SMOOTH and os.path.exists(os.path.join(folder, "arm_smooth.npz"))
    if smooth:
        az = np.load(os.path.join(folder, "arm_smooth.npz"))
        p, rgb = az["pts"].astype(np.float64), az["rgb"]
    else:
        p = np.load(os.path.join(st["folder"], "points_table.npy"))
        rgb = np.load(os.path.join(st["folder"], "points_rgb.npy"))
    keep = np.isfinite(p).all(1) & (p[:, 0] > -260) & (p[:, 0] < 260) & (p[:, 1] > 60) & (p[:, 1] < 440) & (p[:, 2] > -25) & (p[:, 2] < 200)
    try:                                                           # 화면 아래 그리퍼 손가락의 가짜 점 (대회용 코드는 읽기만)
        sys.path.insert(0, os.path.join(SRC, "motion_stereo"))
        import stereo_capture as SC
        keep &= ~((p[:, 1] < SC.FINGER_ZONE[0]) & (p[:, 2] > SC.FINGER_ZONE[1]))
    except Exception as e:
        print("손가락 영역을 읽지 못함 (%s) → 거르지 않음" % e)
    p, rgb = p[keep], rgb[keep]
    n_all = len(p)
    if len(p) > n_max:
        idx = np.sort(np.random.RandomState(0).choice(len(p), n_max, replace=False))
        p, rgb = p[idx], rgb[idx]
    xyz = np.clip(np.round(p * 2.0), -32000, 32000).astype("<i2")
    cloud = {"n": int(len(p)), "scale": 0.5, "xyz": base64.b64encode(xyz.tobytes()).decode("ascii"),
             "rgb": base64.b64encode(rgb.astype(np.uint8).tobytes()).decode("ascii")}
    return cloud, {"time": st.get("time"), "folder": os.path.basename(st["folder"]), "centers": st.get("centers"), "yaw": st.get("yaw"),
                   "points": n_all, "shown": int(len(p)), "above_10mm": int((p[:, 2] > 10).sum()), "smooth": bool(smooth)}


def build_arm_only(folder, markers):
    """태블릿 점군이 아직 없는 스캔 묶음: 팔 쪽 점군만."""
    cloud, am = arm_cloud(folder)
    if cloud is None:
        return None
    dets = []
    dpath = os.path.join(folder, "detections.json")
    if os.path.exists(dpath):
        d = json.load(open(dpath, encoding="utf-8"))
        dets = d.get("objects", d) if isinstance(d, dict) else d
    return {"meta": {"time": am["time"], "folder": os.path.basename(os.path.normpath(folder)), "tag": "arm", "arm_detections": len(dets)},
            "cloud": None, "cloud_arm": cloud, "arm": am, "objects": [],
            "detections": [{"id": d.get("id"), "cls": d.get("cls"), "mat": d.get("mat"), "h": d.get("h")} for d in dets],
            "markers": {k: {"c": v, "seen": False} for k, v in markers.items()}, "cam": None, "photos": {}}


def _visible_colors(P, img, K, dist, R, t, cell_mm=1.5, tol=5.0):
    """점 P(매트 mm)를 이 카메라 사진에 투영해 (보이는 점 mask, 색 RGB). 같은 화면 칸에 더 가까운 점이 있으면 가려진 것으로 본다(점 z-버퍼)."""
    Xc = P.dot(R.T) + t
    zc = Xc[:, 2]
    px, _ = cv2.projectPoints(P.reshape(-1, 1, 3).astype(np.float64), cv2.Rodrigues(R)[0], t, K, dist)
    px = px.reshape(-1, 2)
    h, w = img.shape[:2]
    inside = (zc > 30) & (px[:, 0] >= 0) & (px[:, 0] < w - 1) & (px[:, 1] >= 0) & (px[:, 1] < h - 1)
    if inside.sum() == 0:
        return inside, np.zeros((len(P), 3), np.uint8)
    cell = max(2.0, cell_mm * float(K[0, 0]) / float(np.median(zc[inside])))        # 화면에서 점 간격 한 칸
    gw, gh = int(w / cell) + 2, int(h / cell) + 2
    gi = (px[inside, 1] / cell).astype(int) * gw + (px[inside, 0] / cell).astype(int)
    zb = np.full(gw * gh, np.inf)
    np.minimum.at(zb, gi, zc[inside])
    zb = cv2.erode(zb.reshape(gh, gw).astype(np.float32), np.ones((3, 3), np.uint8)).reshape(-1)   # 이웃 칸의 더 가까운 점도 가림으로
    vis = inside.copy()
    vis[inside] = zc[inside] <= zb[gi] + tol
    col = np.zeros((len(P), 3), np.uint8)
    u, v = np.round(px[vis, 0]).astype(int), np.round(px[vis, 1]).astype(int)
    col[vis] = img[v, u][:, ::-1]
    return vis, col


def skin_models(folder, models, fr, step=1.5):
    """맞춘 품목 모델의 표면에 사진을 입힌다: 표면 점마다 태블릿 사진, 안 보이면 팔 스캔 사진(가운데·좌·우)에서 색을 가져온다. 어디서도 안 보이는 점은 회색.
    (점 (N,3), 색 (N,3) RGB, 기록) 또는 None."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "laptop"))
    import model_fit as MF
    surfs = []
    for m in models or []:
        if not m.get("fitted"):
            continue
        shape = [s for s in MF.SHAPES.get(m["cls"], []) if s[0] == m["variant"]]
        if shape:
            surfs.append(MF.place(MF.surface_of(shape[0][1], shape[0][2], step), m["center_xy"][0], m["center_xy"][1], m.get("yaw_deg") or 0.0))
    if not surfs:
        return None
    P = np.concatenate(surfs)
    col = np.full((len(P), 3), 150, np.uint8)
    done = np.zeros(len(P), bool)
    used = {}
    views = [("tablet", cv2.imread(os.path.join(folder, "frame.jpg")), np.asarray(fr["calib"]["K"], float), np.asarray(fr["calib"]["dist"], float),
              np.asarray(fr["pose"]["R"], float), np.asarray(fr["pose"]["t"], float))]
    sp = os.path.join(folder, "stereo.json")
    if os.path.exists(sp):
        try:
            sys.path.insert(0, os.path.join(SRC, "motion_stereo"))
            import jetson_adapter
            cam, _ = jetson_adapter.load_defaults()
            st = json.load(open(sp, encoding="utf-8"))["folder"]
            for c in ("c+00", "c-18", "c+18"):
                d = os.path.join(st, "scan", c)
                if os.path.exists(os.path.join(d, "A.jpg")):
                    pf = json.load(open(os.path.join(d, "poses_fit.json")))["A"]
                    views.append(("arm " + c, cv2.imread(os.path.join(d, "A.jpg")), np.asarray(cam.K, float), np.asarray(cam.dist, float).ravel(), np.asarray(pf["R"], float), np.asarray(pf["t"], float)))
        except Exception as e:
            print("팔 스캔 사진을 읽지 못함 (%s) → 태블릿 사진만 입힘" % e)
    for name, img, K, dist, R, t in views:
        vis, c = _visible_colors(P, img, K, dist, R, t)
        take = vis & ~done
        col[take] = c[take]
        done |= take
        used[name] = int(take.sum())
    return P, col, {"points": int(len(P)), "from": used, "unseen": int((~done).sum())}


def build(folder, tag, markers):
    ply = os.path.join(folder, "depth_points_%s.ply" % tag)
    if not os.path.exists(ply):
        return build_arm_only(folder, markers) if tag == "arm" else None
    a = read_ply(ply)
    summ = json.load(open(os.path.join(folder, "depth_summary_%s.json" % tag), encoding="utf-8"))
    cloud_arm, arm_meta = arm_cloud(folder)
    cloud_model = None
    mp = os.path.join(folder, "depth_models_%s.npz" % tag)
    if os.path.exists(mp) and summ.get("models"):                    # 품목 모델 맞춤(depth_probe.py --fit)의 표면 점
        mz = np.load(mp)
        mxyz = np.clip(np.round(mz["pts"] * 2.0), -32000, 32000).astype("<i2")
        cloud_model = {"n": int(len(mxyz)), "scale": 0.5, "xyz": base64.b64encode(mxyz.tobytes()).decode("ascii")}
    fr = json.load(open(os.path.join(folder, "frame.json"), encoding="utf-8"))
    skin_info = None
    if cloud_model is not None:
        sk = skin_models(folder, summ.get("models"), fr)
        if sk is not None:
            mxyz = np.clip(np.round(sk[0] * 2.0), -32000, 32000).astype("<i2")
            cloud_model = {"n": int(len(mxyz)), "scale": 0.5, "xyz": base64.b64encode(mxyz.tobytes()).decode("ascii"), "rgb": base64.b64encode(sk[1].tobytes()).decode("ascii")}
            skin_info = sk[2]
            print("  모델에 사진 입힘: 점 %d개, %s, 안 보이는 점 %d개" % (sk[2]["points"], ", ".join("%s %d" % kv for kv in sk[2]["from"].items()), sk[2]["unseen"]))
    xyz = np.clip(np.round(np.c_[a["x"], a["y"], a["z"]] * 2.0), -32000, 32000).astype("<i2")
    rgb = np.c_[a["r"], a["g"], a["b"]].astype(np.uint8)
    K = np.asarray(fr["calib"]["K"], float)
    R = np.asarray(fr["pose"]["R"], float)
    C = np.asarray(fr["pose"]["center"], float)
    w, h = fr["size"]
    corners = []
    for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
        d = R.T.dot(np.linalg.inv(K).dot([u, v, 1.0]))
        corners.append([round(float(x), 1) for x in C + d * 70.0])
    dets = []
    dpath = os.path.join(folder, "detections.json")
    if os.path.exists(dpath):
        d = json.load(open(dpath, encoding="utf-8"))
        dets = d.get("objects", d) if isinstance(d, dict) else d
    seen = set(fr["pose"].get("markers", []))
    fl = summ["floor"]
    return {
        "meta": {"time": fr.get("time", ""), "folder": os.path.basename(os.path.normpath(folder)), "tag": tag,
                 "points": int(len(a)), "above_10mm": int((a["z"] > 10).sum()),
                 "floor_median_mm": fl["inlier_abs_median_mm"], "floor_p90_mm": fl["inlier_abs_p90_mm"],
                 "tablet_markers": len(seen), "reproj_px": round(fr["pose"]["reproj_px"], 2),
                 "arm_detections": len(dets), "edge": summ.get("edge", {}).get("thr")},
        "cloud": {"n": int(len(a)), "scale": 0.5, "xyz": base64.b64encode(xyz.tobytes()).decode("ascii"),
                  "rgb": base64.b64encode(rgb.tobytes()).decode("ascii")},
        "objects": summ.get("objects", []),
        "upright": summ.get("upright"), "cloud_arm": cloud_arm, "arm": arm_meta, "cloud_model": cloud_model, "models": summ.get("models"), "skin": skin_info,
        "detections": [{"id": d.get("id"), "cls": d.get("cls"), "mat": d.get("mat"), "h": d.get("h")} for d in dets],
        "markers": {k: {"c": v, "seen": int(k) in seen} for k, v in markers.items()},
        "cam": {"center": [round(float(x), 1) for x in C], "corners": corners},
        "photos": {"tablet": photo(os.path.join(folder, "frame.jpg"), 480), "arm": photo(os.path.join(folder, "arm.jpg"), 480)},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tag", default="base", help="depth_points_<꼬리표>.ply 의 꼬리표. arm 이면 태블릿 점군 없이 팔 쪽 스캔만(scan_pair.py 폴더)")
    ap.add_argument("--label", action="append", default=[], help="폴더 순서대로 라벨")
    ap.add_argument("--arm-smooth", action="store_true", help="팔 점군으로 arm_smooth.npz(깊이 모델 + 스테레오 눈금)를 씀. 장면 key 뒤에 _as")
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    a = ap.parse_args()
    global ARM_SMOOTH
    ARM_SMOOTH = bool(a.arm_smooth)
    if a.list:
        for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
            tags = sorted(os.path.basename(p)[len("depth_points_"):-4] for p in glob.glob(os.path.join(d, "depth_points_*.ply")))
            if tags:
                print("%-28s %s" % (os.path.basename(d), " ".join(tags)))
        return 0
    if not a.folders:
        sys.exit("폴더를 지정하세요 (--list 로 확인).")
    os.makedirs(a.out, exist_ok=True)
    idx_path = os.path.join(a.out, "index.json")
    old = []
    if os.path.exists(idx_path):
        old = json.load(open(idx_path, encoding="utf-8"))
    by_key = {e["key"]: e for e in old}
    markers = marker_corners()
    for i, d in enumerate(a.folders):
        sc = build(d, a.tag, markers)
        if sc is None:
            print("건너뜀 (depth_points_%s.ply 또는 stereo.json 없음, 노트북에서 depth_probe.py 를 먼저 실행):" % a.tag, d)
            continue
        key = re.sub(r"[^A-Za-z0-9_-]", "_", sc["meta"]["folder"] + "_" + a.tag) + ("_as" if a.arm_smooth else "")
        fname = "scene_%s.json" % key
        with open(os.path.join(a.out, fname), "w", encoding="utf-8") as f:
            json.dump(sc, f, ensure_ascii=False, separators=(",", ":"))
        e = by_key.get(key, {})
        entry = dict(key=key, label=a.label[i] if i < len(a.label) else e.get("label", sc["meta"]["folder"]),
                     time=sc["meta"]["time"], file=fname, note=e.get("note", ""))
        if key in by_key:
            old[[x["key"] for x in old].index(key)] = entry
        else:
            old.append(entry)
        by_key[key] = entry
        print("%-30s -> %s (%d KB, 태블릿 점 %d개, 팔 점 %d개)" % (sc["meta"]["folder"], fname, os.path.getsize(os.path.join(a.out, fname)) // 1024,
                                                     (sc.get("cloud") or {}).get("n", 0), (sc.get("cloud_arm") or {}).get("n", 0)))
    old.sort(key=lambda e: e["time"], reverse=True)
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=1)
    print("index.json: %d 장면 -> %s" % (len(old), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
