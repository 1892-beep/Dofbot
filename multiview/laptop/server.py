#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""노트북 서버: 태블릿 사진 + 자세 + 팔 카메라 검출 목록을 받아 물체별 뒷면 측정을 돌려준다. 모델(Depth Anything V2)을 올려 둔 채 기다린다.

표준 라이브러리 http.server 만 쓴다(Flask 불필요). 계산은 depth_geom.py, 모델은 depth_probe.py 와 같다.

실행 (노트북 PowerShell):
    python X:\\src\\multiview\\laptop\\server.py                      # 127.0.0.1:8765, Base 모델
    python X:\\src\\multiview\\laptop\\server.py --model depth-anything/Depth-Anything-V2-Small-hf
  Jetson 에서 닿게 하려면 둘 중 하나:
    (권장) SSH 역터널: powershell -ExecutionPolicy Bypass -File X:\\src\\multiview\\laptop\\backview_tunnel.ps1   → Jetson 의 127.0.0.1:11436
    (직접) --host 0.0.0.0 으로 띄우고 Windows 방화벽에서 Python 을 허용 → Jetson 에서 http://<노트북 IP>:8765

주소:
    GET  /health   → {"ok": true, "model", "device", "loaded", "served"}
    POST /measure  ← {"image_jpg_b64", "calib": {"K", "dist"}, "pose": {"R", "t"}, "detections": [{"id", "cls", "mat": [X, Y]}], "options": {"size", "width", "edge", "floor", "objects", "upright", "return_pred"}}
                   → {"source": "laptop", "fallback": false, "model", "floor": {…}, "objects": [… depth_geom.measure 의 항목 …], "timing_ms": {"decode", "depth", "measure", "total"}}
                     options.upright = "vertical"(기본) | "arm" | "off": 물체 면 세움 보정(depth_geom.upright). 물체 항목에 "upright": {mode, lean_before_mm, tilt_before_deg,
                     shift_top_mm, lean_after_mm, height_before_mm, height_after_mm, note} 를 붙인다. 기존 측정값(높이·폭)은 바꾸지 않는다.
                   오류면 HTTP 400/500 과 {"error": "…"}
    요청에 "pred_npy_b64"(저장된 모델 출력 .npy)를 넣으면 모델을 건너뛴다(--no-model 로 띄운 시험용 서버에서도 동작. Jetson 에서 통신 경로 시험).
Python 3.6 에서도 --no-model 로 돈다.
"""
from __future__ import print_function
import argparse
import base64
import io
import json
import os
import sys
import threading
import time

import cv2
import numpy as np

try:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn
except ImportError:                                   # pragma: no cover
    raise

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import depth_geom as G      # noqa: E402

STATE = {"model": None, "device": None, "proc": None, "net": None, "served": 0, "save": None, "size": 406}
LOCK = threading.Lock()                               # 추론은 한 번에 하나


def log(msg):
    print(time.strftime("%H:%M:%S  ") + msg, flush=True)


def load_model(name):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    t0 = time.time()
    STATE["proc"] = AutoImageProcessor.from_pretrained(name)
    net = AutoModelForDepthEstimation.from_pretrained(name).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    STATE["net"], STATE["device"], STATE["model"] = net.to(dev), dev, name
    log("모델 %s (%s) 적재 %.1f초" % (name, dev, time.time() - t0))


def predict(img, size=None):
    """size = 모델 입력의 짧은 변(화소, 14 의 배수로 맞춤). 계산량은 화소 수에 비례한다."""
    import torch
    from PIL import Image
    S = int(round(float(size or STATE["size"]) / 14.0)) * 14
    inp = STATE["proc"](images=Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), return_tensors="pt", size={"height": S, "width": S}).to(STATE["device"])
    with torch.no_grad():
        out = STATE["net"](**inp).predicted_depth
    return out.squeeze().float().cpu().numpy()


def measure(req):
    t_all = time.time()
    tm = {}
    t0 = time.time()
    img = cv2.imdecode(np.frombuffer(base64.b64decode(req["image_jpg_b64"]), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("image_jpg_b64 를 사진으로 읽지 못함")
    h, w = img.shape[:2]
    K, dist = np.array(req["calib"]["K"], float), np.array(req["calib"]["dist"], float)
    R, t = np.array(req["pose"]["R"], float), np.array(req["pose"]["t"], float)
    if K.shape != (3, 3) or R.shape != (3, 3) or t.shape != (3,):
        raise ValueError("calib.K / pose.R / pose.t 의 모양이 맞지 않음")
    opt = req.get("options") or {}
    tm["decode"] = int((time.time() - t0) * 1000)
    t0 = time.time()
    if req.get("pred_npy_b64"):
        pred = np.load(io.BytesIO(base64.b64decode(req["pred_npy_b64"]))).astype(np.float32)
        model = "저장된 모델 출력"
    elif STATE["net"] is None:
        raise ValueError("모델 없이 띄운 서버입니다 (pred_npy_b64 가 필요)")
    else:
        pred = predict(img, opt.get("size"))
        model = STATE["model"]
    tm["depth"] = int((time.time() - t0) * 1000)
    t0 = time.time()
    rec = G.reconstruct((w, h), K, dist, R, t, pred, int(opt.get("width", 960)), tuple(opt.get("floor", (-230, 230, 120, 400))))
    objs, owner, _ = G.measure(rec, bounds=tuple(opt.get("objects", (-235, 235, 90, 430))), edge=float(opt.get("edge", 0.02)), detections=req.get("detections") or None)
    up_mode = opt.get("upright", "vertical")
    if up_mode in ("vertical", "arm"):
        _, ups = G.upright(rec, objs, owner, mode=up_mode, edge=float(opt.get("edge", 0.02)))
        by = dict((u["id"], u) for u in ups)
        for o in objs:
            if o.get("id") in by:
                o["upright"] = dict((k, v) for k, v in by[o["id"]].items() if k != "id")
    else:
        up_mode = "off"
    tm["measure"] = int((time.time() - t0) * 1000)
    if STATE["save"]:
        try:
            d = os.path.join(STATE["save"], time.strftime("req_%Y%m%d_%H%M%S"))
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, "frame.jpg"), img)
            cv2.imwrite(os.path.join(d, "objects.png"), G.draw_objects(img, rec, objs, owner))
            json.dump({"objects": objs, "floor": rec["floor"]}, open(os.path.join(d, "result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        except Exception as e:
            log("저장 실패(무시): %s" % e)
    tm["total"] = int((time.time() - t_all) * 1000)
    out = {"source": "laptop", "fallback": False, "model": model, "floor": rec["floor"], "upright": up_mode, "objects": objs, "timing_ms": tm}
    if opt.get("return_pred"):                                     # 모델 출력도 돌려줌(float16 npy): Jetson 이 depth_probe.py --pred 로 점군을 만든다
        buf = io.BytesIO()
        np.save(buf, pred.astype(np.float16))
        out["pred_npy_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):                # 기본 접속 로그는 끈다 (아래에서 직접 남김)
        pass

    def do_GET(self):
        if self.path.split("?")[0] == "/health":
            self._send(200, {"ok": True, "model": STATE["model"], "device": STATE["device"], "size": STATE["size"], "loaded": STATE["net"] is not None, "served": STATE["served"]})
        else:
            self._send(404, {"error": "없는 주소"})

    def do_POST(self):
        if self.path.split("?")[0] != "/measure":
            return self._send(404, {"error": "없는 주소"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 40 * 1024 * 1024:
                return self._send(400, {"error": "본문 크기 %d" % n})
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            with LOCK:
                out = measure(req)
                STATE["served"] += 1
            seen = [o for o in out["objects"] if "base_xy" in o]
            log("요청 %d: 물체 %d개(잰 것 %d) | 바닥 오차 %.1f mm | 깊이 %d ms, 전체 %d ms"
                % (STATE["served"], len(out["objects"]), len(seen), out["floor"]["inlier_abs_median_mm"], out["timing_ms"]["depth"], out["timing_ms"]["total"]))
            self._send(200, out)
        except (KeyError, ValueError) as e:
            log("잘못된 요청: %r" % e)
            self._send(400, {"error": "잘못된 요청: %s" % e})
        except Exception as e:
            log("오류: %r" % e)
            self._send(500, {"error": "%s: %s" % (type(e).__name__, e)})


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1", help="기본은 이 PC 안에서만(SSH 역터널용). 같은 망에서 직접 받으려면 0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="depth-anything/Depth-Anything-V2-Base-hf")
    ap.add_argument("--size", type=int, default=406, help="모델 입력의 짧은 변 화소 (기본 406: 2026-12-08 노트북 측정에서 518 과 치수가 같고 추론 4.8 → 2.5초. 322 부터는 가는 물체가 틀림)")
    ap.add_argument("--no-model", action="store_true", help="모델 없이 띄움 (pred_npy_b64 가 든 요청만 처리. 통신 경로 시험용)")
    ap.add_argument("--save", default=None, help="요청마다 사진·윤곽 그림·결과를 이 폴더에 남김")
    args = ap.parse_args()
    STATE["save"], STATE["size"] = args.save, args.size
    if not args.no_model:
        load_model(args.model)
        predict(np.zeros((270, 480, 3), np.uint8))    # 첫 추론은 느리다: 미리 한 번
        log("예열 끝 (모델 입력 짧은 변 %d)" % args.size)
    srv = Server((args.host, args.port), Handler)
    log("기다리는 중: http://%s:%d  (/health, /measure)  Ctrl+C 로 끝" % (args.host, args.port))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    srv.server_close()


if __name__ == "__main__":
    main()
