#!/usr/bin/env python3
"""Real-time OK/NG judgment from 7-class TensorRT detection. Python 3.6; no motor imports.

States: EMPTY (no object) -> DETECTING (candidate verdict not yet stable) -> JUDGED.
Verdict per frame: any 'defect' -> NG, only normal classes -> OK, nothing -> no candidate.
A verdict is confirmed only after --stable-frames consecutive frames agree.
The display returns to EMPTY after --empty-frames consecutive frames with no detection.
"""
import argparse
import os
import time
from pathlib import Path
import numpy as np
import cv2
from common import CLASSES

DEFECT = 'defect'
STATE_EMPTY, STATE_DETECTING, STATE_JUDGED = 'EMPTY', 'DETECTING', 'JUDGED'

# BGR colours. Normal classes: green shades; defect: red.
CLASS_COLORS = {
    'battery': (80, 220, 80),
    'wood_cube': (0, 255, 0),
    'eraser': (60, 170, 60),
    'vita500': (120, 255, 160),
    'pingpong_ball': (0, 200, 120),
    'paper_cup': (150, 230, 100),
    DEFECT: (0, 0, 255),
}
OK_BG, NG_BG = (0, 160, 0), (0, 0, 200)
STATE_COLORS = {STATE_EMPTY: (200, 200, 200), STATE_DETECTING: (0, 200, 255),
                STATE_JUDGED: (255, 255, 255)}


def verdict_of(names):
    """None when nothing detected, 'NG' if any defect, else 'OK'."""
    if not names:
        return None
    return 'NG' if DEFECT in names else 'OK'


def summarize(names):
    """['battery', 'battery', 'eraser'] -> 'battery x2, eraser' (sorted by class order)."""
    parts = []
    for c in CLASSES:
        n = names.count(c)
        if n == 1:
            parts.append(c)
        elif n > 1:
            parts.append('{} x{}'.format(c, n))
    return ', '.join(parts)


class Judge(object):
    """Debounced EMPTY/DETECTING/JUDGED state machine."""

    def __init__(self, stable_frames, empty_frames):
        self.stable_frames = stable_frames
        self.empty_frames = empty_frames
        self.state = STATE_EMPTY
        self.verdict = None        # confirmed verdict ('OK'/'NG') while JUDGED
        self.verdict_names = []    # classes on the latest frame that agreed with verdict
        self.candidate = None      # verdict currently being counted
        self.streak = 0            # consecutive frames with self.candidate
        self.empty_count = 0       # consecutive frames with no detection

    def update(self, names):
        """Feed one frame's class names (already threshold-filtered).
        Returns a transition message, or None if nothing changed."""
        before = (self.state, self.verdict)
        v = verdict_of(names)
        if v is None:
            self.empty_count += 1
            self.candidate, self.streak = None, 0
            if self.state != STATE_EMPTY and self.empty_count >= self.empty_frames:
                self.state, self.verdict, self.verdict_names = STATE_EMPTY, None, []
        else:
            self.empty_count = 0
            if v == self.candidate:
                self.streak += 1
            else:
                self.candidate, self.streak = v, 1
            if self.streak >= self.stable_frames:
                self.state, self.verdict = STATE_JUDGED, v
            elif self.state == STATE_EMPTY:
                self.state = STATE_DETECTING
            # While JUDGED, a different candidate leaves the old verdict on screen
            # until the new one is itself stable for stable_frames frames.
            if self.state == STATE_JUDGED and v == self.verdict:
                self.verdict_names = list(names)
        if (self.state, self.verdict) != before:
            if self.state == STATE_JUDGED:
                return 'JUDGED {} [{}]'.format(self.verdict, summarize(self.verdict_names))
            return self.state
        return None

    def status_text(self):
        if self.state == STATE_DETECTING:
            return 'DETECTING {} {}/{}'.format(self.candidate or '-', self.streak,
                                              self.stable_frames)
        if self.state == STATE_JUDGED:
            return 'JUDGED ' + self.verdict
        return STATE_EMPTY


def draw_detections(frame, dets):
    for name, conf, (x1, y1, x2, y2) in dets:
        color = CLASS_COLORS.get(name, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if name == DEFECT else 2)
        label = '{} {:.2f}'.format(name, conf)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        lx, ty = max(x1, 0), max(y1 - 6, th + 4)
        cv2.rectangle(frame, (lx, ty - th - 4), (lx + tw + 4, ty + base), color, -1)
        cv2.putText(frame, label, (lx + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1)


def draw_hud(frame, fps_text, judge):
    cv2.rectangle(frame, (0, 0), (300, 62), (0, 0, 0), -1)
    cv2.putText(frame, fps_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.putText(frame, judge.status_text(), (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                STATE_COLORS[judge.state], 2)
    if judge.state != STATE_JUDGED:
        return
    h, w = frame.shape[:2]
    top = h - 90
    cv2.rectangle(frame, (0, top), (w, h), OK_BG if judge.verdict == 'OK' else NG_BG, -1)
    cv2.putText(frame, judge.verdict, (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 2.6,
                (255, 255, 255), 6)
    cv2.putText(frame, 'Detected:', (150, top + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)
    cv2.putText(frame, summarize(judge.verdict_names) or '-', (150, top + 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--camera', default='0')
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--seconds', type=float, default=0,
                   help='stop after N measured seconds; 0 = run until q/ESC/Ctrl+C')
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--stable-frames', type=int, default=5)
    p.add_argument('--empty-frames', type=int, default=10)
    p.add_argument('--model', default='models/dofbot7/ssd-mobilenet.onnx')
    p.add_argument('--labels', default='models/dofbot7/labels.txt')
    p.add_argument('--headless', action='store_true')
    args = p.parse_args()
    if args.seconds < 0 or args.warmup < 0:
        p.error('seconds and warmup must be non-negative')
    if args.stable_frames < 1 or args.empty_frames < 1:
        p.error('stable-frames and empty-frames must be at least 1')
    if not 0.0 < args.threshold <= 1.0:
        p.error('threshold must be in (0, 1]')
    if not args.headless and not os.environ.get('DISPLAY'):
        print('No DISPLAY set (plain SSH session?) -> running --headless. '
              'To show the window on the Jetson monitor: DISPLAY=:0 python3 realtime_judge.py')
        args.headless = True

    from jetson_inference import detectNet
    from jetson_utils import cudaFromNumpy, cudaDeviceSynchronize
    names = Path(args.labels).read_text().splitlines()
    if names != ['BACKGROUND'] + CLASSES:
        raise ValueError('Use the TRAINED model labels.txt with BACKGROUND + seven classes.')
    net = detectNet(argv=['--model=' + str(Path(args.model).resolve()),
                         '--labels=' + str(Path(args.labels).resolve()),
                         '--input-blob=input_0', '--output-cvg=scores',
                         '--output-bbox=boxes', '--precision=fp16'], threshold=args.threshold)

    cap = cv2.VideoCapture(int(args.camera) if args.camera.isdigit() else args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError('Cannot open camera; check device number and ownership.')

    judge = Judge(args.stable_frames, args.empty_frames)
    count, measured, measured_start, elapsed = 0, 0, None, 0.0
    try:
        while True:
            frame_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                print('Camera read failed; stopping.')
                break
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            gpu = cudaFromNumpy(rgb)
            detections = net.Detect(gpu, overlay='none')
            cudaDeviceSynchronize()

            dets = []
            for d in detections:
                if d.Confidence < args.threshold:
                    continue
                name = net.GetClassDesc(d.ClassID)
                if name not in CLASS_COLORS:   # e.g. BACKGROUND
                    continue
                box = tuple(int(v) for v in [d.Left, d.Top, d.Right, d.Bottom])
                dets.append((name, float(d.Confidence), box))

            msg = judge.update([n for n, _, _ in dets])
            if msg:
                print('[frame {}] {}'.format(count + 1, msg))

            count += 1
            fps_text = 'WARMUP' if count <= args.warmup else 'FPS {:.1f}'.format(
                measured / elapsed if elapsed > 0 else 0)
            quit_now = False
            if not args.headless:
                draw_detections(frame, dets)
                draw_hud(frame, fps_text, judge)
                cv2.imshow('DOFBOT week12 OK/NG - q to stop', frame)
                quit_now = (cv2.waitKey(1) & 255) in (ord('q'), 27)
            end = time.perf_counter()
            if count > args.warmup:
                if measured_start is None:
                    measured_start = frame_start
                measured += 1
                elapsed = end - measured_start
            if quit_now or (args.seconds > 0 and elapsed >= args.seconds):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
    if measured and elapsed > 0:
        print('Average FPS after warmup: {:.2f} over {} frames'.format(
            measured / elapsed, measured))


if __name__ == '__main__':
    main()
