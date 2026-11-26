# -*- coding: utf-8 -*-
"""YOLOv5n 초기 모델 실물 확인 1단계 - 카메라 검출 + 로봇 좌표 표시 (로봇팔은 움직이지 않는다)

관측 자세에서 카메라 영상에 검출 박스를 그리고, 각 물체의 로봇 좌표(강의 좌표 x 정면 / y 왼쪽, mm)와
매트 눈금 좌표(X 오른쪽 / Y 정면)를 함께 표시한다. 자(또는 매트 눈금)로 실제 위치와 비교해
검출과 좌표 변환이 맞는지 확인한 뒤에 2단계(pick_yolo.py)로 넘어간다.

준비
  1) 팔을 관측 자세로 둔다 (servo_ui 등으로). 좌표 보정(extrinsics)을 한 자세와 같아야 한다.
  2) 카메라를 쓰는 다른 프로그램(servo_ui, 촬영 앱)을 닫는다.

실행 (Jetson 모니터 단말)
  cd ~/src/calib/homography
  python3 yolo_check.py --model ~/dofbot_ai/yolo_v5n_initial/last.engine
  python3 yolo_check.py --model ~/dofbot_ai/yolo_v5n_initial/last.onnx      # 엔진이 없을 때 (느림)
  python3 yolo_check.py --file 사진.jpg --model ...                          # 저장 사진으로 확인

키: s = 현재 화면과 검출 결과 저장 (yolo_snaps/),  q / ESC = 종료
표시: OK = 집기 가능 (집는 점과 이동 높이까지 팔이 닿음),  OUT(빨강) = 닿지 않음 (반지름 약 160~300 mm, 정면 ±75도 밖)
"""
from __future__ import print_function
import argparse
import json
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.expanduser("~/src/final_20261119_82tlth")       # 팀 최종 프로젝트 (YOLO 전처리·후처리·TensorRT 실행기)
sys.path.insert(0, FINAL)
import vision                                                   # noqa: E402  (preprocess / decode / TensorRT / Detector)
sys.path.insert(0, os.path.expanduser("~/src/dataset_v2"))
import cap_check                                                # noqa: E402  (병 뚜껑 유무 색 판정)
from calib_bridge import pix2base, base_to_mat                  # noqa: E402  (렌즈 왜곡 + 높이 보정 포함 좌표 변환)
import pick_yolo as PY                                          # noqa: E402  (작업 가능 영역 검사: 집는 점 + 이동 높이가 IK 로 닿는지)

# 물체 높이 (mm). 박스 중심 = 물체 높이의 절반에 있는 점으로 보고 높이 보정한다 (pick_place_l2.py 와 같은 값)
OBJ_H = {"vita500": 141, "paper_cup": 71, "pingpong_ball": 39, "wood_cube": 30, "battery": 14, "eraser": 12, "defect": 30}
OBJ_H.update({"defect_cap": 125, "defect_label": 141, "defect_dent": 36, "defect_stain": 30, "defect_crush": 71})   # 11클래스 모델의 불량
COLOR = {"battery": (0, 200, 255), "wood_cube": (40, 200, 40), "eraser": (255, 120, 0), "vita500": (0, 140, 255),
         "pingpong_ball": (230, 230, 230), "paper_cup": (200, 80, 200), "defect": (0, 0, 255)}
for _d in ("defect_cap", "defect_label", "defect_dent", "defect_stain", "defect_crush"):
    COLOR[_d] = (0, 0, 255)


def model_paths(model):
    meta = model + ".json"
    if not os.path.exists(meta):
        sys.exit("모델 설정 파일이 없습니다: %s" % meta)
    return model, meta


def annotate(frame, objects, conf):
    rows = []
    cap_check.apply(frame, objects)            # 병 뚜껑 유무를 색으로 판정해 vita500/defect_cap 을 바꾼다 (그리기 전에)
    for o in objects:
        if o["score"] < conf:
            continue
        x0, y0, x1, y1 = o["box"]
        u, v = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        h = OBJ_H.get(o["class"], 0) / 2.0
        spec = PY.OBJ.get(o["class"])
        x, y = PY.object_xy(o["box"], spec) if spec else pix2base(None, u, v, h)
        mx, my = base_to_mat(x, y)
        ok = None if spec is None else (PY.grasp_point(x, y, spec) is not None)
        rows.append(dict(cls=o["class"], score=o["score"], box=o["box"], center_px=[u, v],
                         base_xy=[round(x, 1), round(y, 1)], mat_xy=[round(mx, 1), round(my, 1)], z_mm=h,
                         pickable=ok))
        c = COLOR.get(o["class"], (30, 230, 90))
        if ok is False:
            c = (0, 0, 255)                                            # 빨강: 팔이 닿지 않음
        cv2.rectangle(frame, (int(x0), int(y0)), (int(x1), int(y1)), c, 2)
        cv2.drawMarker(frame, (int(u), int(v)), c, cv2.MARKER_CROSS, 12, 2)
        cap = o.get("cap")
        if cap:
            if cap.get("tip"):
                cv2.circle(frame, (int(cap["tip"][0]), int(cap["tip"][1])), 7, c, 2)
            ends = " ".join("%s%.0f%%/%.2f" % ("" if vis else "x", 100 * og, ra) for og, ra, vis in cap.get("ends", []))   # 끝마다 주황%/폭비 (x: 화면 밖)
            cv2.putText(frame, "cap: %s %s" % (cap["verdict"], ends), (int(x0), min(frame.shape[0] - 6, int(y1) + 14)), 0, 0.42, c, 1)
        cv2.putText(frame, "%s %.2f" % (o["class"], o["score"]), (int(x0), max(14, int(y0) - 18)), 0, 0.5, c, 1)
        tag = "" if ok is None else (" OK" if ok else " OUT")
        cv2.putText(frame, "base(%.0f,%.0f) mat(%.0f,%.0f)%s" % (x, y, mx, my, tag), (int(x0), max(28, int(y0) - 4)), 0, 0.42, c, 1)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.expanduser("~/dofbot_ai/yolo_v5n_initial/last.engine"))
    p.add_argument("--conf", type=float, default=0.5, help="표시할 최소 신뢰도")
    p.add_argument("--file", help="카메라 대신 저장 사진")
    p.add_argument("--flush", type=int, default=5, help="시작할 때 버릴 프레임 수")
    a = p.parse_args()

    det = vision.Detector(*model_paths(a.model))
    print("모델: %s (%s, mode=%s)" % (a.model, det.backend, det.info.get("mode")))
    out_dir = os.path.join(HERE, "yolo_snaps")

    if a.file:
        frame = cv2.imread(a.file)
        if frame is None:
            sys.exit("사진을 열 수 없습니다: " + a.file)
        rows = annotate(frame, det.infer(frame)["objects"], a.conf)
        for r in rows:
            print(json.dumps(r, ensure_ascii=False))
        cv2.imshow("yolo_check", frame)
        cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit("카메라(/dev/video0)를 열 수 없습니다. 카메라를 쓰는 다른 프로그램을 닫으세요.")
    for _ in range(a.flush):
        cap.read()
    t0, n, last_print = time.time(), 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("프레임을 받지 못했습니다")
                break
            if frame.shape[:2] != (480, 640):
                sys.exit("해상도가 640x480 이 아닙니다 (보정 해상도와 달라 좌표가 틀림): %s" % (frame.shape[:2],))
            scene = det.infer(frame)
            n += 1
            rows = annotate(frame, scene["objects"], a.conf)
            fps = n / max(1e-6, time.time() - t0)
            cv2.putText(frame, "%.1f FPS  infer %.0f ms" % (fps, scene["timing_ms"]["inference"]), (8, 22), 0, 0.6, (255, 255, 255), 2)
            cv2.imshow("yolo_check", frame)
            if time.time() - last_print > 2.0:                     # 2초마다 터미널에 좌표 출력
                last_print = time.time()
                print("--- %.1f FPS" % fps)
                for r in rows:
                    print("  %-13s %.2f  pixel (%3.0f,%3.0f) -> base x %.0f y %.0f  | mat X %.0f Y %.0f  (z %.0f)  %s"
                          % (r["cls"], r["score"], r["center_px"][0], r["center_px"][1],
                             r["base_xy"][0], r["base_xy"][1], r["mat_xy"][0], r["mat_xy"][1], r["z_mm"],
                             {None: "", True: "집기 가능", False: "닿지 않음"}[r["pickable"]]))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s"):
                if not os.path.isdir(out_dir):
                    os.makedirs(out_dir)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(os.path.join(out_dir, stamp + ".jpg"), frame)
                with open(os.path.join(out_dir, stamp + ".json"), "w") as f:
                    json.dump(dict(model=a.model, fps=fps, objects=rows), f, ensure_ascii=False, indent=2)
                print("저장:", os.path.join(out_dir, stamp + ".jpg"))
    finally:
        cap.release()
        cv2.destroyAllWindows()
        det.close()


if __name__ == "__main__":
    main()
