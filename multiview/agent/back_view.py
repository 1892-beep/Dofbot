#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jetson 쪽 클라이언트: 태블릿 사진 + 자세 + 팔 카메라 검출 목록을 노트북 서버(laptop/server.py)에 보내 물체별 뒷면 측정을 받는다.
Python 3.6, 표준 라이브러리 + OpenCV. 팔은 쓰지 않는다.

노트북이 꺼져 있거나 늦으면 예외를 내지 않고 {"source": "jetson", "fallback": True, "reason": …, "objects": []} 를 돌려준다
(쓰는 쪽은 뒷면 정보 없이 기존 동작대로 가면 된다).

    from back_view import BackView
    bv = BackView("192.168.219.103")                       # 서버 기본 http://127.0.0.1:11436 (SSH 역터널)
    res = bv.measure(detections)                           # detections = [{"id", "cls", "mat": [X, Y]}, …]
    for o in res["objects"]: …

    python3 back_view.py --health                          # 서버 상태
    python3 back_view.py --pair ../runs/pair_20261208_042726            # 저장된 묶음을 보내 본다 (--with-pred: 저장된 모델 출력도 보내 모델 없는 서버 시험)
    python3 back_view.py 192.168.219.103 --detections det.json          # 지금 태블릿 사진 + 주어진 검출 목록
"""
from __future__ import print_function
import argparse
import base64
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tablet"))

SERVER = os.environ.get("DOFBOT_BACKVIEW_URL", "http://127.0.0.1:11436")


def health(server=SERVER, timeout=2.0):
    try:
        return json.loads(urllib.request.urlopen(server + "/health", timeout=timeout).read().decode("utf-8"))
    except Exception as e:
        return {"ok": False, "error": str(e)}


def post(server, body, timeout):
    """(결과 dict, 걸린 초). 실패하면 fallback 결과."""
    t0 = time.time()
    try:
        req = urllib.request.Request(server + "/measure", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        out = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8"))
    except Exception as e:
        why = str(e)
        if hasattr(e, "read"):                                   # 서버가 오류 본문을 보낸 경우
            try:
                why = json.loads(e.read().decode("utf-8")).get("error", why)
            except Exception:
                pass
        out = {"source": "jetson", "fallback": True, "reason": why, "objects": []}
    out["round_trip_ms"] = int((time.time() - t0) * 1000)
    return out


def send_folder(folder, server=SERVER, timeout=15.0, with_pred=False, tag="base", save_pred=False):
    """tablet_cam.py / capture_pair.py 가 남긴 폴더(frame.jpg, frame.json, detections.json)를 보낸다."""
    rec = json.load(open(os.path.join(folder, "frame.json"), encoding="utf-8"))
    body = {"image_jpg_b64": base64.b64encode(open(os.path.join(folder, "frame.jpg"), "rb").read()).decode("ascii"),
            "calib": {"K": rec["calib"]["K"], "dist": rec["calib"]["dist"]}, "pose": {"R": rec["pose"]["R"], "t": rec["pose"]["t"]}, "detections": []}
    dp = os.path.join(folder, "detections.json")
    if os.path.exists(dp):
        d = json.load(open(dp, encoding="utf-8"))
        body["detections"] = d.get("objects", d) if isinstance(d, dict) else d
    if with_pred:
        body["pred_npy_b64"] = base64.b64encode(open(os.path.join(folder, "depth_pred_%s.npy" % tag), "rb").read()).decode("ascii")
    if save_pred:
        body["options"] = {"return_pred": True}
    res = post(server, body, timeout)
    if save_pred and not res.get("fallback"):
        b = res.pop("pred_npy_b64", None)
        if b is None:
            res["pred_saved"] = None                               # 서버가 예전 판(다시 띄워야 함)
        else:
            import io
            import numpy as np
            path = os.path.join(folder, "depth_pred_%s.npy" % tag)
            np.save(path, np.load(io.BytesIO(base64.b64decode(b))).astype(np.float32))
            res["pred_saved"] = path
    return res


class BackView(object):
    """태블릿은 고정이라 자세는 한 번 풀어 두고 쓴다(Jetson 의 마커 검출이 1080p 에서 약 1.4초). refresh_pose() 로 다시 푼다."""

    def __init__(self, tablet_ip, server=SERVER, timeout=10.0, jpeg_quality=90):
        from tablet_cam import TabletCam
        self.tab = TabletCam(tablet_ip)
        self.server, self.timeout, self.q = server, float(timeout), int(jpeg_quality)
        self.pose = None
        self.pose_info = None

    def refresh_pose(self, img=None):
        img = self.tab.grab() if img is None else img
        pose, info = self.tab.pose(img)
        if pose is not None:
            self.pose, self.pose_info = pose, info
        return pose is not None

    def measure(self, detections):
        import cv2
        t0 = time.time()
        try:
            img = self.tab.grab()
            if self.pose is None and not self.refresh_pose(img):
                raise RuntimeError("태블릿에서 마커가 모자라 자세를 풀 수 없음")
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.q])
        except Exception as e:
            return {"source": "jetson", "fallback": True, "reason": "태블릿: %s" % e, "objects": [], "round_trip_ms": int((time.time() - t0) * 1000)}
        body = {"image_jpg_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
                "calib": {"K": self.tab.cam.K.tolist(), "dist": self.tab.cam.dist.tolist()},
                "pose": {"R": self.pose.R.tolist(), "t": self.pose.t.tolist()},
                "detections": [{"id": d.get("id"), "cls": d.get("cls"), "mat": [float(d["mat"][0]), float(d["mat"][1])]} for d in detections]}
        out = post(self.server, body, self.timeout)
        out["capture_ms"] = int((time.time() - t0) * 1000) - out["round_trip_ms"]
        return out


def show(res):
    if res.get("fallback"):
        print("폴백 (%d ms): %s" % (res.get("round_trip_ms", 0), res.get("reason")))
        return
    print("노트북 결과: 모델 %s | 바닥 오차 중앙값 %.1f mm | 깊이 %d ms, 서버 전체 %d ms, 왕복 %d ms"
          % (res.get("model"), res["floor"]["inlier_abs_median_mm"], res["timing_ms"]["depth"], res["timing_ms"]["total"], res["round_trip_ms"]))
    f1 = lambda x: "  -  " if x is None else "%5.1f" % x
    for o in res["objects"]:
        if "base_xy" not in o:
            print("  %-13s %s" % (o["id"], "; ".join(o.get("flags") or [])))
            continue
        print("  %-13s 밑점 (X %4.0f, Y %3.0f) | 높이 %s / %s | 폭 %s %s %s | 보임 %s%s"
              % (o["id"], o["base_xy"][0], o["base_xy"][1], f1(o["height_depth_mm"]), f1(o["height_outline_mm"]),
                 f1(o["width_mm"]["low"]), f1(o["width_mm"]["mid"]), f1(o["width_mm"]["top"]), o.get("visible_ratio", "-"),
                 (" | " + "; ".join(o["flags"])) if o.get("flags") else ""))
        u = o.get("upright")
        if u and u.get("mode") == "anchor":
            print("  %-13s   자리 맞춤: 점군을 팔 카메라 자리로 %+.1f mm | 깊이 점 높이 %s → %s"
                  % ("", u["anchor_shift_mm"], f1(u.get("height_before_mm")).strip(), f1(u.get("height_after_mm")).strip()))
        elif u and u.get("mode") != "none":
            print("  %-13s   세움 보정(%s): 꼭대기 밀림 %+.1f mm (%+.0f°) → 남음 %s | 깊이 점 높이 %s → %s"
                  % ("", u["mode"], u["lean_before_mm"], u["tilt_before_deg"], f1(u.get("lean_after_mm")).strip(), f1(u.get("height_before_mm")).strip(), f1(u.get("height_after_mm")).strip())
                  + ((" | 곡선: 휨 %+.1f → %s mm" % (u["bend_before_mm"], f1(u.get("bend_after_mm")).strip())) if u.get("curve") else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ip", nargs="?", default=None, help="태블릿 IP (지금 사진을 받아 보낼 때)")
    ap.add_argument("--server", default=SERVER)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--health", action="store_true")
    ap.add_argument("--pair", default=None, help="저장된 묶음 폴더를 보냄")
    ap.add_argument("--with-pred", action="store_true", help="--pair 폴더의 depth_pred_base.npy 도 보냄 (모델 없는 서버 시험)")
    ap.add_argument("--save-pred", action="store_true", help="--pair 폴더에 서버의 모델 출력을 depth_pred_base.npy 로 받아 둠 (점군은 depth_probe.py --pred 로)")
    ap.add_argument("--detections", default=None, help="검출 목록 JSON (ip 와 함께)")
    args = ap.parse_args()
    if args.health:
        print(json.dumps(health(args.server), ensure_ascii=False))
        return 0
    if args.pair:
        res = send_folder(args.pair, args.server, args.timeout, args.with_pred, save_pred=args.save_pred)
        if args.save_pred:
            print("모델 출력 저장: %s" % (res.get("pred_saved") or "받지 못함 (서버를 새 판으로 다시 띄워야 함)"))
    elif args.ip:
        dets = []
        if args.detections:
            d = json.load(open(args.detections, encoding="utf-8"))
            dets = d.get("objects", d) if isinstance(d, dict) else d
        res = BackView(args.ip, args.server, args.timeout).measure(dets)
    else:
        ap.print_help()
        return 2
    show(res)
    return 0 if not res.get("fallback") else 1


if __name__ == "__main__":
    sys.exit(main())
