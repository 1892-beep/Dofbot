# -*- coding: utf-8 -*-
"""검출 중심 좌표 점검 (2026-12-07). 물체를 칸(P1~P6) 가운데(또는 --truth 로 준 좌표)에 두고, 에이전트와 같은 계산
(VisionThread.snapshot → analyse → object_xy)으로 얻은 매트 좌표가 실제와 얼마나 어긋나는지 잰다. 팔은 쓰지 않는다(카메라만).

    python3 center_check.py                       # 한 번 찍어 물체마다 가장 가까운 칸 가운데와의 오차 표
    python3 center_check.py --frames 5 --n 3      # 3번 반복(사이에 Enter), 프레임 5장 평균
    python3 center_check.py --truth vita500=-66.7,190 wood_cube=0,250   # 실제 둔 좌표를 품목별로 지정
    python3 center_check.py --save                # 프레임·표를 runs/center_check/ 에 저장

오차 = 검출 매트 좌표 - 실제 좌표 (X 오른쪽 +, Y 정면 +, mm). 품목별 평균과 전체 평균을 낸다.
- 전체 평균이 0 에서 멀고 품목·자리와 무관하게 비슷하면: 카메라 자세(extrinsics)·BASE_IN_MAT 쪽 → calib_all.py extrinsics / verify.
- 품목에 따라 다르면: 그 품목의 높이·반지름 모델(pick_yolo.OBJ, 원기둥 맞춤) 또는 sort_config objects.<품목>.off.
- 자리(가까운/먼 줄)에 따라 다르면: 높이 모델이나 카메라 기울기 → 그 자리의 마커로 refresh 가 되는지 확인.
Python 3.6.
"""
from __future__ import print_function
import argparse
import datetime
import json
import math
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agent as A          # noqa: E402  (sys.path 에 l2_sort_v2·servo_ui·calib 를 넣는다)
import sort_core as C      # noqa: E402
import planner as PL       # noqa: E402

try:
    import queue
except ImportError:
    import Queue as queue


def cell_centers(cfg):
    cells = {k: v for k, v in (cfg.get("cells") or {}).items() if not k.startswith("_")}
    return {k: ((v[0] + v[2]) / 2.0, (v[1] + v[3]) / 2.0) for k, v in cells.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--model", default=None)
    p.add_argument("--config", default=A.CONFIG_PATH)
    p.add_argument("--frames", type=int, default=3, help="한 번에 합칠 프레임 수")
    p.add_argument("--n", type=int, default=1, help="반복 횟수 (사이에 Enter 를 기다린다)")
    p.add_argument("--truth", nargs="*", default=[], help="품목=X,Y (매트 mm). 없으면 가장 가까운 칸 가운데를 실제 좌표로 본다")
    p.add_argument("--markers", action="store_true", help="물체를 매트 마커 가운데에 두었을 때: 가장 가까운 마커 중심(aruco_mat_layout.json)을 실제 좌표로 본다")
    p.add_argument("--save", action="store_true")
    a = p.parse_args(argv)
    if a.markers:                                        # 마커 중심 = 정확히 아는 좌표 (칸 가운데보다 믿을 만함)
        lay = os.path.join(os.path.dirname(HERE), "calib", "aruco_mat_layout.json")
        with open(lay, encoding="utf-8") as f:
            L = json.load(f)
        marker_centers = {"m%d" % m["id"]: (float(m["center"][0]), float(m["center"][1])) for m in L["markers"]}
    cfg = A.load_config(a.config)
    C.load_pick()
    C.apply_config(cfg)
    truth = {}
    for t in a.truth:
        k, v = t.split("=")
        x, y = v.split(",")
        truth[k] = (float(x), float(y))
    centers = marker_centers if a.markers else cell_centers(cfg)

    from camera_view import Camera
    camera = Camera(a.camera)
    camera.start()
    model = a.model or C.default_model()
    events = queue.Queue()
    rules = C.Rules(A.ALL_RULE)                       # 에이전트와 같이: 모든 물체에 집는 점을 계산하게 하는 규칙
    vision = C.VisionThread(camera, lambda: C.YoloDetector(model), lambda: rules, cfg, events)
    vision.live = False
    vision.start()
    if not vision.ready.wait(300) or vision.error:
        print("검출 모델 준비 실패: %s" % vision.error)
        return 2
    print("모델: %s" % model)
    out_dir = os.path.join(HERE, "runs", "center_check")
    rows_all = []
    try:
        for k in range(a.n):
            if k:
                try:
                    input("물체를 옮기고 Enter (q 끝): ")
                except EOFError:
                    break
            items, frame = vision.snapshot(a.frames)
            while True:                                  # 로그 비우기
                try:
                    kind, data = events.get_nowait()
                    if kind == "log" and "주의" not in data:
                        print("  " + data)
                except queue.Empty:
                    break
            real = [it for it in items if it.get("mat") is not None and it.get("cls") not in ("obstacle", "box_wall")]
            print("\n[%d] 검출 %d개" % (k + 1, len(real)))
            print("  %-14s %-9s %-9s %-7s %-9s %-9s %-7s %-7s %s" % ("품목", "검출 X", "검출 Y", "칸", "실제 X", "실제 Y", "dX", "dY", "높이/비고"))
            for it in sorted(real, key=lambda i: (i["mat"][1], i["mat"][0])):
                X, Y = it["mat"]
                base = it.get("base") or it["cls"]
                if base in truth:
                    tx, ty, where = truth[base][0], truth[base][1], "truth"
                else:
                    where, (tx, ty) = min(centers.items(), key=lambda kv: math.hypot(kv[1][0] - X, kv[1][1] - Y))
                dx, dy = X - tx, Y - ty
                rows_all.append(dict(run=k + 1, cls=it["cls"], base=base, X=round(X, 1), Y=round(Y, 1), cell=where, tx=tx, ty=ty, dx=round(dx, 1), dy=round(dy, 1),
                                     h=it.get("h"), note=it.get("note") or ""))
                print("  %-14s %9.1f %9.1f %-7s %9.1f %9.1f %+7.1f %+7.1f %s" % (it["cls"], X, Y, where, tx, ty, dx, dy, "%s %s" % (it.get("h"), it.get("note") or "")))
            if a.save:
                import cv2
                if not os.path.isdir(out_dir):
                    os.makedirs(out_dir)
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(os.path.join(out_dir, "%s_%d.jpg" % (stamp, k + 1)), frame)
        if rows_all:
            print("\n품목별 평균 오차 (검출 - 실제, mm):")
            by = {}
            for r in rows_all:
                by.setdefault(r["base"], []).append(r)
            for base, rs in sorted(by.items()):
                mx = sum(r["dx"] for r in rs) / len(rs)
                my = sum(r["dy"] for r in rs) / len(rs)
                print("  %-14s n=%d  dX %+6.1f  dY %+6.1f   (자리별: %s)" % (base, len(rs), mx, my, ", ".join("%s %+.0f/%+.0f" % (r["cell"], r["dx"], r["dy"]) for r in rs)))
            mx = sum(r["dx"] for r in rows_all) / len(rows_all)
            my = sum(r["dy"] for r in rows_all) / len(rows_all)
            print("  전체           n=%d  dX %+6.1f  dY %+6.1f" % (len(rows_all), mx, my))
            if a.save:
                with open(os.path.join(out_dir, "center_check.jsonl"), "a", encoding="utf-8") as f:
                    for r in rows_all:
                        f.write(json.dumps(dict(r, at=datetime.datetime.now().isoformat()), ensure_ascii=False) + "\n")
                print("저장: %s" % out_dir)
    finally:
        if hasattr(camera, "shutdown"):
            camera.shutdown()                            # 카메라 스레드를 먼저 멈추고 엔진을 닫는다 (반대 순서면 종료 때 core dump 가 났다)
        vision.shutdown()
        vision.join(5)
    sys.stdout.flush()
    os._exit(0)                                          # TensorRT·CUDA 소멸 순서 문제로 정상 종료 때 abort 하는 것을 피한다 (결과는 이미 출력·저장됨)


if __name__ == "__main__":
    sys.exit(main())
