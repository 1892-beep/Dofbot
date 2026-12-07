#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""팔 카메라 검출 + 태블릿 사진을 한 묶음으로 저장한다 (노트북 depth_probe.py 의 입력). **팔은 쓰지 않는다(카메라만, 팔 통신 없음).**

팔 카메라의 검출 좌표는 팔이 관측 자세일 때만 맞는다. 이 스크립트는 팔 각도를 읽지 않으므로, 팔 카메라 사진에 매트·보조 마커가
min_markers 개 이상 보이는지로 관측 자세인지 대신 확인하고, 모자라면 검출 목록을 저장하지 않는다(--force 로 무시).
팔을 관측 자세로 보내는 것은 사람이 agent_ui 의 '관측 자세로' 등으로 따로 한다. agent_ui 가 켜져 있으면 카메라를 같이 쓸 수 없으니 끄고 실행한다.

    python3 capture_pair.py 192.168.219.103
결과: multiview/runs/pair_<시각>/ 에 frame.jpg·frame.json(태블릿, tablet_cam.py 와 같은 형식), arm.jpg(팔 카메라),
      detections.json({"objects": [{"id", "cls", "mat": [X, Y], "score", "h", "status"}]}: vla_agent 와 같은 검출·id)
Python 3.6.
"""
from __future__ import print_function
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tablet"))
sys.path.insert(0, os.path.join(SRC, "vla_agent"))
import agent as A                    # noqa: E402  (sys.path 에 l2_sort_v2·servo_ui·calib 를 넣는다. 수정하지 않고 import 만)
import sort_core as C                # noqa: E402
import planner as PL                 # noqa: E402
from tablet_cam import TabletCam, JA, ms     # noqa: E402

try:
    import queue
except ImportError:
    import Queue as queue


def main(argv=None):
    import cv2
    import numpy as np
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("ip", help="태블릿 IP")
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--min-markers", type=int, default=2, help="팔 카메라에 보여야 하는 마커 수 (관측 자세 확인. vla_agent 의 marker_refresh 와 같은 2개: 물체가 마커를 가리면 줄어든다)")
    p.add_argument("--force", action="store_true", help="마커가 모자라도 검출 목록을 저장 (좌표를 믿을 수 없음)")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    tab = TabletCam(a.ip)
    if not tab.is_alive():
        print("태블릿에 닿지 않습니다: %s" % tab.base)
        return 1
    cfg = A.load_config(A.CONFIG_PATH)
    C.load_pick()
    C.apply_config(cfg)
    from camera_view import Camera
    camera = Camera(a.camera)
    camera.start()
    events = queue.Queue()
    rules = C.Rules(A.ALL_RULE)
    vision = C.VisionThread(camera, lambda: C.YoloDetector(C.default_model()), lambda: rules, cfg, events)
    vision.live = False
    vision.start()
    code = 0
    try:
        if not vision.ready.wait(300) or vision.error:
            print("검출 모델 준비 실패: %s" % vision.error)
            return 2
        items, frame = vision.snapshot(a.frames)
        t_arm = time.time()
        img = tab.grab()                                           # 팔 카메라 검출 직후의 태블릿 사진 (같은 장면)
        dt = time.time() - t_arm
        while True:
            try:
                kind, data = events.get_nowait()
                if kind == "log":
                    print("  " + data)
            except queue.Empty:
                break
        # 관측 자세 확인: 팔 카메라에 보이는 아는 마커 수
        mm = JA.load_defaults()[1]
        _, ids = ms.detect_markers(frame)
        seen = sorted(int(i) for i in np.asarray(ids).ravel() if int(i) in mm)
        print("팔 카메라에 보이는 마커 %d개 %s" % (len(seen), seen))
        out = a.out or os.path.join(ROOT, "runs", time.strftime("pair_%Y%m%d_%H%M%S"))
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(os.path.join(out, "arm.jpg"), frame)
        cv2.imwrite(os.path.join(out, "frame.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        pose, info = tab.pose(img)
        st = tab.settings()
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": tab.base, "size": [img.shape[1], img.shape[0]],
               "settings": {k: st.get(k) for k in ("video_size", "focusmode", "focus_distance", "quality", "antibanding", "orientation")},
               "calib": {"file": os.path.relpath(tab.calib_path, ROOT), "K": tab.cam.K.tolist(), "dist": tab.cam.dist.tolist()}, "pose": None,
               "arm_markers": seen, "arm_to_tablet_s": round(dt, 2)}
        if pose is None:
            print("태블릿: 마커 %d개 - 자세를 풀 수 없음" % len(info["markers_used"]))
            code = 1
        else:
            Cc = -pose.R.T.dot(pose.t)
            rec["pose"] = {"frame": "mat mm (p_cam = R p_mat + t)", "R": pose.R.tolist(), "t": pose.t.tolist(), "center": Cc.tolist(),
                           "markers": sorted(info["markers_used"]), "reproj_px": info["reproj_err_px"]}
            print("태블릿: 마커 %d개, 재투영 %.2f px, 위치 매트 X %.0f, Y %.0f, 높이 %.0f mm (팔 카메라 검출 뒤 %.2f초)"
                  % (len(info["markers_used"]), info["reproj_err_px"], Cc[0], Cc[1], Cc[2], dt))
        json.dump(rec, open(os.path.join(out, "frame.json"), "w"), ensure_ascii=False, indent=1)
        if len(seen) < a.min_markers and not a.force:
            print("팔 카메라에 마커가 %d개 미만입니다 → 관측 자세가 아닌 것으로 보고 검출 목록을 저장하지 않습니다. (사진만 저장: %s)" % (a.min_markers, out))
            code = 3
        else:
            PL.scene_from_items(items, cfg)                        # vla_agent 와 같은 id (battery_1 …)
            real = [it for it in items if it.get("mat") is not None and it.get("cls") not in ("obstacle", "box_wall")]
            objs = [{"id": it.get("id"), "cls": it.get("base") or it["cls"], "label": it["cls"], "mat": [round(float(it["mat"][0]), 1), round(float(it["mat"][1]), 1)],
                     "score": round(float(it["score"]), 3), "h": it.get("h"), "status": it.get("status")} for it in real]
            json.dump({"time": rec["time"], "source": "arm camera (vla_agent VisionThread)", "objects": objs},
                      open(os.path.join(out, "detections.json"), "w"), ensure_ascii=False, indent=1)
            print("검출 %d개 → %s" % (len(objs), out))
            for o in objs:
                print("  %-14s %-12s 매트 (X %6.1f, Y %6.1f) 점수 %.2f" % (o["id"], o["label"], o["mat"][0], o["mat"][1], o["score"]))
    finally:
        if hasattr(camera, "shutdown"):
            camera.shutdown()
        vision.shutdown()
        vision.join(5)
    sys.stdout.flush()
    os._exit(code)                                                  # TensorRT·CUDA 소멸 순서 문제 회피 (center_check.py 와 같음)


if __name__ == "__main__":
    sys.exit(main())
