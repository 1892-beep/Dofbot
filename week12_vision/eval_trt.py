#!/usr/bin/env python3
"""Evaluate actual Jetson TensorRT detections on untouched VOC test split."""
import argparse
import hashlib
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from common import CLASSES, read_ids, read_voc, image_path, evaluate_ap, dump_json, sha256
from vision_runtime import load_detector, require_new_paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/dofbot7')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--model', default='models/dofbot7/ssd-mobilenet.onnx')
    p.add_argument('--labels', default='models/dofbot7/labels.txt')
    p.add_argument('--conf', type=float, default=0.01)
    p.add_argument('--out', default='outputs/map_test.json')
    p.add_argument('--dataset-report', required=True, help='Actual output of the strict dataset checker')
    p.add_argument('--legacy-diagnostic', action='store_true', help='Report the existing noncompliant split, never as official success')
    args = p.parse_args()
    from jetson_utils import cudaFromNumpy, cudaDeviceSynchronize
    status = json.loads(Path(args.dataset_report).read_text())
    if Path(status['dataset']).resolve() != Path(args.data).resolve():
        p.error('Dataset report refers to a different dataset')
    ready = status.get('assignment_ready') is True
    if args.split == 'test' and not ready and not args.legacy_diagnostic:
        p.error('Dataset is not compliant. Use val for development; --legacy-diagnostic is only for documenting the unchanged old test.')
    out = Path(args.out)
    predictions_out = str(out.with_name(out.stem + '_predictions.json'))
    require_new_paths(args.out, str(out.with_suffix('.csv')), predictions_out)
    if Path(args.labels).read_text().splitlines() != ['BACKGROUND'] + CLASSES:
        raise ValueError('Model label order does not match the seven dataset classes.')
    ids = read_ids(args.data, args.split)
    gt, predictions = {}, []
    net, runtime = load_detector(args.model, args.labels, args.conf)
    fingerprint = hashlib.sha256()
    for index, image_id in enumerate(ids):
        w, h, gt[image_id] = read_voc(args.data, image_id)
        fingerprint.update((image_id + ':' + sha256(image_path(args.data, image_id)) + ':' +
                            sha256(Path(args.data)/'Annotations'/(image_id+'.xml')) + '\n').encode('utf-8'))
        frame = cv2.imread(str(image_path(args.data, image_id)))
        if frame is None or frame.shape[:2] != (h, w):
            raise ValueError('Image/XML dimensions differ: ' + image_id)
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        gpu = cudaFromNumpy(rgb)
        detections = net.Detect(gpu, overlay='none')
        cudaDeviceSynchronize()
        for d in detections:
            if not (1 <= int(d.ClassID) <= 7):
                raise ValueError('Unexpected class ID: ' + str(d.ClassID))
            predictions.append({'image_id': image_id, 'name': CLASSES[int(d.ClassID) - 1],
                                'score': float(d.Confidence),
                                'box': [float(d.Left), float(d.Top), float(d.Right), float(d.Bottom)]})
        print('{}/{} {}'.format(index + 1, len(ids), image_id))
    report = evaluate_ap(gt, predictions)
    report.update({'split': args.split, 'images': len(ids), 'backend': 'Jetson TensorRT',
                   'model_sha256': sha256(args.model), 'confidence_floor': args.conf,
                   'runtime': runtime, 'data_sha256': fingerprint.hexdigest(),
                   'split_list_sha256': sha256(Path(args.data)/'ImageSets/Main'/(args.split+'.txt')),
                   'dataset_requirements_met': ready, 'legacy_diagnostic': args.legacy_diagnostic,
                   'program_completed': True, 'map_goal_on_this_split_met': report['mAP50'] >= 0.8,
                   'official_map_goal_met': bool(ready and args.split == 'test' and report['mAP50'] >= 0.8),
                   'clustering_threshold': float(net.GetClusteringThreshold()),
                   'postprocessing': 'jetson-inference detectNet default clustering/NMS',
                   'note': 'VOC2007 11-point AP50, not COCO mAP50-95. No classes excluded.'})
    dump_json(args.out, report)
    out = Path(args.out)
    dump_json(predictions_out, predictions)
    with open(str(out.with_suffix('.csv')), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['class', 'ground_truth', 'predictions', 'AP50'])
        writer.writeheader()
        writer.writerows(report['classes'])
        writer.writerow({'class': 'ALL_7_MEAN', 'ground_truth': sum(r['ground_truth'] for r in report['classes']),
                         'predictions': len(predictions), 'AP50': report['mAP50']})
    print('mAP@0.5 = {:.4f}'.format(report['mAP50']))
    print('ACTUAL confidence floor:', runtime['confidence_actual'])
    print('OFFICIAL_MAP_GOAL_MET:', report['official_map_goal_met'])
    if args.split == 'test' and not report['official_map_goal_met']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
