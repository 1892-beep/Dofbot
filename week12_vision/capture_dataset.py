#!/usr/bin/env python3
"""Save new candidate photos and session metadata; never create automatic truth labels."""
import argparse
import datetime
import signal
import time
import uuid
from pathlib import Path
import cv2
from common import CLASSES, DEFECT_TYPES, dump_json, sha256
from vision_runtime import require_free_camera


def interrupt(_signum, _frame):
    raise KeyboardInterrupt()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/dofbot7')
    p.add_argument('--camera', default='0')
    p.add_argument('--class', dest='class_name', required=True, choices=CLASSES)
    p.add_argument('--defect-type', choices=DEFECT_TYPES)
    p.add_argument('--session', required=True, help='Same physical session must keep the same ID across calls')
    p.add_argument('--scene-group', help='Keep the same ID for visually related scenes/augmentations')
    p.add_argument('--background', required=True)
    p.add_argument('--lighting', required=True)
    p.add_argument('--angle', required=True)
    p.add_argument('--count', type=int, default=1)
    p.add_argument('--interval', type=float, default=3)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    a = p.parse_args()
    if a.class_name == 'defect' and not a.defect_type:
        p.error('--class defect requires the visible --defect-type')
    if a.class_name != 'defect' and a.defect_type:
        p.error('A defective object is labeled only defect, never its normal class too')
    if a.count < 1 or a.interval < 2 or a.width <= 0 or a.height <= 0:
        p.error('count/dimensions must be positive; interval must be at least 2 seconds')
    root = Path(a.data)
    if root.joinpath('labels.txt').read_text().splitlines() != CLASSES:
        p.error('Use the existing dataset with the correct seven labels')
    device = require_free_camera(a.camera)
    token = datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]
    report = {'schema_version': 1, 'status': 'unlabeled_candidates', 'camera': device,
              'background': a.background, 'lighting': a.lighting, 'angle': a.angle, 'images': {}}
    manifest = root / 'Sessions' / (token + '.json')
    manifest.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open camera')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        for _ in range(10):
            if not cap.read()[0]:
                raise RuntimeError('Camera warmup failed')
        for index in range(a.count):
            if index:
                print('Change the object view now; next photo in {} seconds.'.format(a.interval), flush=True)
                time.sleep(a.interval)
                # Drain buffered older frames before recording the changed scene.
                for _ in range(5):
                    if not cap.read()[0]:
                        raise RuntimeError('Camera read failed')
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera read failed')
            image_id = token + '_%03d' % (index + 1)
            image = root / 'JPEGImages' / (image_id + '.jpg')
            if image.exists() or not cv2.imwrite(str(image), frame):
                raise RuntimeError('Cannot safely save new photo ' + str(image))
            report['images'][image_id] = {
                'session_id': a.session, 'scene_group': a.scene_group or a.session,
                'source_image_id': image_id, 'expected_class_not_ground_truth': a.class_name,
                'defect_types': [a.defect_type] if a.defect_type else [],
                'labels_reviewed': False, 'reviewer': '', 'sha256': sha256(image),
                'capture_utc': datetime.datetime.utcnow().isoformat() + 'Z',
            }
            print('CANDIDATE', image, flush=True)
    finally:
        cap.release()
        dump_json(manifest, report)
    print('Saved session metadata:', manifest)
    print('Not ground truth: draw VOC boxes, confirm visible defects, and review labels before counting as ready.')


if __name__ == '__main__':
    main()
