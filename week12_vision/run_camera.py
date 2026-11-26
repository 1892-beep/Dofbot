#!/usr/bin/env python3
"""Camera check / TensorRT full-loop FPS / annotated MJPG video. Python 3.6."""
import argparse
import collections
import datetime
import signal
import time
from pathlib import Path
import cv2
import numpy as np
from common import CLASSES, dump_json
from vision_runtime import load_detector, require_free_camera, require_new_paths, validate_display


def interrupt(_signum, _frame):
    raise KeyboardInterrupt()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera', default='0')
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--seconds', type=float, default=60)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--conf', type=float, default=0.5)
    p.add_argument('--model', default='models/dofbot7/ssd-mobilenet.onnx')
    p.add_argument('--labels', default='models/dofbot7/labels.txt')
    p.add_argument('--camera-only', action='store_true')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--video', help='New .avi output; MJPG encoding/write are timed.')
    p.add_argument('--video-fps', type=float, default=30.0, help='Playback rate, NOT processing FPS')
    p.add_argument('--out')
    a = p.parse_args()
    if a.seconds <= 0 or a.warmup < 0 or a.video_fps <= 0:
        p.error('seconds/video-fps must be positive; warmup must be nonnegative')
    if a.width <= 0 or a.height <= 0 or not 0 < a.conf <= 1:
        p.error('invalid dimensions or confidence')
    stamp = datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%S%fZ')
    a.out = a.out or 'outputs/fps_' + stamp + '.json'
    preview = str(Path(a.out).with_suffix('.jpg'))
    require_new_paths(a.out, preview, a.video)
    validate_display(a.headless)
    device = require_free_camera(a.camera)
    metadata, net = {}, None
    if not a.camera_only:
        from jetson_utils import cudaFromNumpy, cudaDeviceSynchronize
        net, metadata = load_detector(a.model, a.labels, a.conf)
        print('VERIFIED confidence:', metadata['confidence_actual'], flush=True)
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    writer, final = None, None
    durations, classes = [], collections.Counter()
    start, elapsed, count, video_frames = None, 0.0, 0, 0
    failure, interrupted = None, False
    signal.signal(signal.SIGTERM, interrupt)
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open ' + device)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        if a.video:
            ok, setup = cap.read()
            if not ok:
                raise RuntimeError('Cannot read camera setup frame')
            Path(a.video).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*'MJPG'),
                                     a.video_fps, (setup.shape[1], setup.shape[0]))
            if not writer.isOpened():
                raise RuntimeError('Cannot open MJPG video writer')
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera read failed')
            detections = []
            if net is not None:
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                gpu = cudaFromNumpy(rgb)
                detections = net.Detect(gpu, overlay='none')
                cudaDeviceSynchronize()
                for d in detections:
                    i = int(d.ClassID)
                    if not 1 <= i <= len(CLASSES):
                        raise RuntimeError('Unexpected class ID ' + str(i))
                    name = CLASSES[i - 1]
                    x1, y1, x2, y2 = [int(v) for v in (d.Left, d.Top, d.Right, d.Bottom)]
                    color = (0, 0, 255) if name == 'defect' else (80, 220, 80)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, '{} {:.2f}'.format(name, d.Confidence),
                                (max(x1, 0), max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            count += 1
            measured = count > a.warmup
            text = 'WARMUP' if not measured else '{} FPS {:.1f}'.format(
                'CAMERA ONLY' if a.camera_only else 'DETECTION',
                len(durations) / elapsed if elapsed else 0.0)
            cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
            if measured and writer is not None:
                writer.write(frame)
                video_frames += 1
            quit_now = False
            if not a.headless:
                cv2.imshow('DOFBOT L1 - q to stop', frame)
                quit_now = (cv2.waitKey(1) & 255) in (ord('q'), 27)
            t1 = time.perf_counter()
            if measured:
                if start is None:
                    start = t0
                durations.append(t1 - t0)
                elapsed = t1 - start
                classes.update(CLASSES[int(d.ClassID) - 1] for d in detections)
            final = frame
            if quit_now:
                interrupted = True
                break
            if elapsed >= a.seconds:
                break
    except KeyboardInterrupt:
        interrupted = True
    except Exception as exc:
        failure = '{}: {}'.format(type(exc).__name__, exc)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not a.headless:
            cv2.destroyAllWindows()
    fps = len(durations) / elapsed if elapsed else 0.0
    complete = failure is None and not interrupted and elapsed >= a.seconds and bool(durations)
    report = {
        'utc': datetime.datetime.utcnow().isoformat() + 'Z',
        'mode': 'camera_only' if a.camera_only else 'TensorRT_detection',
        'runtime': metadata, 'camera': device,
        'actual_width': int(final.shape[1]) if final is not None else None,
        'actual_height': int(final.shape[0]) if final is not None else None,
        'display': not a.headless, 'recording': bool(a.video), 'video': a.video,
        'video_codec': 'MJPG' if a.video else None,
        'video_playback_fps': a.video_fps if a.video else None, 'video_frames': video_frames,
        'video_timing_note': 'Playback rate differs from measured FPS; elapsed_s records real processing time.',
        'threshold': a.conf, 'warmup_frames': a.warmup, 'requested_seconds': a.seconds,
        'frames': len(durations), 'elapsed_s': elapsed, 'fps_end_to_end': fps,
        'latency_ms_p50': float(np.percentile(durations, 50) * 1000) if durations else None,
        'latency_ms_p95': float(np.percentile(durations, 95) * 1000) if durations else None,
        'measurement_complete': complete, 'error': failure, 'interrupted': interrupted,
        'numeric_fps_10_reached': bool(complete and not a.camera_only and fps >= 10),
        'official_fps_demonstration_verified': False,
        'detections_per_class': {c: classes[c] for c in CLASSES},
        'all_seven_classes_observed': all(classes[c] for c in CLASSES),
        'includes': 'capture + preprocessing + GPU copy + inference + GPU sync + postprocessing + boxes/class/confidence/FPS + display if enabled + video encode/write if enabled',
        'excludes': 'model/engine loading, writer setup, warmup, final release/flush, evidence JPEG/JSON writing; sensor-to-screen latency not measured',
        'scope': 'Numeric throughput only. Review the recorded camera view and target scene before claiming an assignment FPS result; this program cannot certify a seven-class demo.',
    }
    dump_json(a.out, report)
    if final is not None and not cv2.imwrite(preview, final):
        raise RuntimeError('Cannot save evidence JPEG')
    print('RESULT complete={} FPS={:.2f} frames={} seconds={:.3f}'.format(
        complete, fps, len(durations), elapsed), flush=True)
    print('SAVED', a.out, flush=True)
    if not complete:
        raise RuntimeError(failure or 'Incomplete measurement')


if __name__ == '__main__':
    main()
