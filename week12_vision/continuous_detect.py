#!/usr/bin/env python3
# continuous_detect.py : q 또는 ESC를 누를 때까지 실시간 검출을 계속 실행 (데모용)
import argparse, os, sys, time
import cv2
import numpy as np
from jetson_inference import detectNet
from jetson_utils import cudaFromNumpy, cudaDeviceSynchronize

p = argparse.ArgumentParser()
p.add_argument('--camera', type=int, default=0)
p.add_argument('--model-dir', default='models/dofbot7')
p.add_argument('--threshold', type=float, default=0.5)
p.add_argument('--width', type=int, default=640)
p.add_argument('--height', type=int, default=480)
p.add_argument('--headless', action='store_true', help='화면 없이 콘솔에 1초마다 결과 출력')
a = p.parse_args()

onnx = os.path.join(a.model_dir, 'ssd-mobilenet.onnx')
labels = os.path.join(a.model_dir, 'labels.txt')
for f in (onnx, labels):
    if not os.path.exists(f):
        sys.exit('파일 없음: ' + f)
if not a.headless and not os.environ.get('DISPLAY'):
    sys.exit('DISPLAY 없음: export DISPLAY=:1; export XAUTHORITY=/run/user/1000/gdm/Xauthority 후 실행하거나 --headless 사용')

names = [l.strip() for l in open(labels) if l.strip()]
net = detectNet('ssd-mobilenet-v2', ['--model=' + onnx, '--labels=' + labels,
                '--input-blob=input_0', '--output-cvg=scores', '--output-bbox=boxes'],
                a.threshold)

cap = cv2.VideoCapture(a.camera)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
if not cap.isOpened():
    sys.exit('카메라 열기 실패: camera-capture 등 다른 프로그램이 사용 중인지 확인')

fps, last, t_print = 0.0, time.time(), 0.0
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print('프레임 읽기 실패'); break
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        dets = net.Detect(cudaFromNumpy(rgb), overlay='none')
        cudaDeviceSynchronize()

        now = time.time(); dt = max(now - last, 1e-6); last = now
        fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 / dt

        found = []
        for d in dets:
            name = names[d.ClassID] if d.ClassID < len(names) else str(d.ClassID)
            color = (0, 0, 255) if name == 'defect' else (0, 200, 0)
            x1, y1, x2, y2 = int(d.Left), int(d.Top), int(d.Right), int(d.Bottom)
            text = '%s %.2f' % (name, d.Confidence)
            found.append(text)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, text, (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        if a.headless:
            if now - t_print > 1.0:
                print('FPS %.1f | %s' % (fps, ', '.join(found) or '-')); t_print = now
        else:
            cv2.putText(frame, 'FPS %.1f' % fps, (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow('DOFBOT detect  (q / ESC: quit)', frame)
            if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                break
except KeyboardInterrupt:
    pass
finally:
    cap.release()
    cv2.destroyAllWindows()
    print('종료')
