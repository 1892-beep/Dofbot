#!/usr/bin/env python3
"""VOC audit: exit 0 ready, 2 requirements unmet, 1 unexpected program failure.

Read-only for source images/labels/splits. Outputs must use new paths.
Session/review metadata are human claims, never inferred as verified truth.
"""
import argparse
import collections
import json
import zipfile
from pathlib import Path
import cv2
from common import CLASSES, DEFECT_TYPES, read_ids, read_voc, image_path, sha256, dump_json, iou

SPLITS = ['train', 'val', 'test']


def target_counts(n):
    weights = [8, 1, 1]
    counts = [n * w // 10 for w in weights]
    order = sorted(range(3), key=lambda k: (-(n * weights[k] % 10), k))
    for k in order[:n - sum(counts)]:
        counts[k] += 1
    return dict(zip(SPLITS, counts))


def load_sessions(root, manifest=None):
    paths = [Path(manifest)] if manifest else sorted((Path(root) / 'Sessions').glob('*.json'))
    if not manifest and (Path(root) / 'sessions.json').is_file():
        paths.append(Path(root) / 'sessions.json')
    records, reviews = {}, {}
    for path in paths:
        data = json.loads(path.read_text())
        for image_id, record in data.get('images', {}).items():
            if image_id in records and records[image_id] != record:
                raise ValueError('Conflicting metadata for ' + image_id + '; provide one reviewed --manifest')
            records[image_id] = record
        for item in data.get('near_duplicate_reviews', []):
            if len(item.get('ids', [])) == 2 and item.get('reviewer') and item.get('note'):
                reviews[tuple(sorted(item['ids']))] = item
    return records, reviews


def dhash(frame):
    gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (9, 8))
    value = 0
    for bit in (gray[:, 1:] > gray[:, :-1]).flat:
        value = (value << 1) | int(bit)
    return value


def check(root, manifest=None):
    root = Path(root)
    report = {'dataset': str(root.resolve()), 'sets': {}, 'errors': [], 'warnings': [],
              'program_completed': True, 'assignment_ready': False,
              'required_minimum_images_per_class': 50, 'required_ratio': [8, 1, 1]}
    errors = report['errors']
    try:
        if root.joinpath('labels.txt').read_text().splitlines() != CLASSES:
            errors.append('Dataset labels must be exactly the seven kit classes, without BACKGROUND.')
    except Exception as exc:
        errors.append('Cannot read labels: ' + str(exc))
    sets = {}
    for split in SPLITS:
        try:
            sets[split] = read_ids(root, split)
        except Exception as exc:
            errors.append(str(exc))
            sets[split] = []
    membership = collections.defaultdict(list)
    for split, ids in sets.items():
        for image_id in ids:
            membership[image_id].append(split)
    leaking = {k: v for k, v in membership.items() if len(v) > 1}
    if leaking:
        errors.append('Image-ID leakage: ' + repr(leaking))
    report['total_images'] = len(membership)
    report['split_counts'] = {s: len(sets[s]) for s in SPLITS}
    report['expected_split_counts'] = target_counts(len(membership))
    report['ratio_80_10_10_met'] = report['split_counts'] == report['expected_split_counts']
    report['actual_split_ratios'] = {s: len(sets[s]) / float(len(membership)) if membership else 0 for s in SPLITS}
    report['ratio_rounding'] = 'Largest remainder rounding of 80/10/10, tie order train/val/test.'
    if not report['ratio_80_10_10_met']:
        errors.append('Split ratio is not 80/10/10: actual {}, required {}.'.format(
            report['split_counts'], report['expected_split_counts']))
    try:
        records, reviews = load_sessions(root, manifest)
    except Exception as exc:
        errors.append('Invalid session/review metadata: ' + str(exc))
        records, reviews = {}, {}
    total = collections.Counter()
    hashes, visual, groups = {}, [], collections.defaultdict(set)
    missing_meta, unreviewed, subtype_missing = [], [], []
    subtype_counts = {s: collections.Counter() for s in SPLITS}
    parsed = {}
    for split in SPLITS:
        images, boxes = collections.Counter(), collections.Counter()
        for image_id in sets[split]:
            try:
                path = image_path(root, image_id)
                w, h, objects = read_voc(root, image_id)
                frame = cv2.imread(str(path))
                if frame is None or frame.shape[:2] != (h, w):
                    raise ValueError('Image/XML dimensions differ or image cannot be decoded')
                valid = [o for o in objects if not o['difficult']]
                if not valid:
                    raise ValueError('No usable positive object')
                for a in valid:
                    if a['name'] == 'defect' and any(b['name'] != 'defect' and iou(a['box'], b['box']) >= 0.9 for b in valid):
                        raise ValueError('Possible double normal/defect label on the same object')
                names = set(o['name'] for o in valid)
                images.update(names)
                boxes.update(o['name'] for o in valid)
                digest = sha256(path)
                if digest in hashes:
                    errors.append('Identical-image duplicate/leakage: {} / {}'.format(hashes[digest], (split, image_id)))
                hashes[digest] = (split, image_id)
                visual.append((split, image_id, dhash(frame)))
                parsed[image_id] = (path, valid)
                record = records.get(image_id, {})
                session = record.get('session_id')
                if not session or not record.get('scene_group'):
                    missing_meta.append(image_id)
                else:
                    for key in [('session', session), ('scene', record['scene_group']),
                                ('source', record.get('source_image_id') or image_id)]:
                        groups[key].add(split)
                if record.get('labels_reviewed') is not True or not record.get('reviewer'):
                    unreviewed.append(image_id)
                if 'defect' in names:
                    types = record.get('defect_types', [])
                    if not types or any(t not in DEFECT_TYPES for t in types):
                        subtype_missing.append(image_id)
                    else:
                        subtype_counts[split].update(set(types))
            except Exception as exc:
                errors.append('{}:{}: {}'.format(split, image_id, exc))
        total.update(images)
        report['sets'][split] = {'images': len(sets[split]), 'images_per_class': {c: images[c] for c in CLASSES},
                                 'boxes_per_class': {c: boxes[c] for c in CLASSES}}
        for name in CLASSES:
            if images[name] == 0:
                errors.append(split + ' has no usable images for ' + name)
    report['total_images_per_class'] = {c: total[c] for c in CLASSES}
    report['additional_images_lower_bound'] = {c: max(0, 50 - total[c]) for c in CLASSES}
    report['minimum_50_each_met'] = all(total[c] >= 50 for c in CLASSES)
    if not report['minimum_50_each_met']:
        errors.append('Fewer than 50 distinct labeled photos for one or more classes; boxes are not photos.')
    report['missing_session_metadata_count'] = len(missing_meta)
    report['labels_not_human_verified_count'] = len(unreviewed)
    report['defect_subtype_unverified_count'] = len(subtype_missing)
    report['cross_split_groups'] = [{'kind': k[0], 'id': k[1], 'splits': sorted(v)} for k, v in groups.items() if len(v) > 1]
    if missing_meta:
        errors.append('Session/scene metadata missing for {} images; capture independence is not verified.'.format(len(missing_meta)))
    if unreviewed:
        errors.append('Human label review with reviewer missing for {} images.'.format(len(unreviewed)))
    if subtype_missing:
        errors.append('Visible defect type not human-verified for {} defect images.'.format(len(subtype_missing)))
    if report['cross_split_groups']:
        errors.append('A capture session/scene/original-augmentation group crosses splits.')
    report['defect_types_per_split'] = {s: {t: subtype_counts[s][t] for t in DEFECT_TYPES} for s in SPLITS}
    if any(sum(subtype_counts[s][t] for s in SPLITS) == 0 for t in DEFECT_TYPES):
        errors.append('All five defect types are not yet verified in the dataset.')
    if any(subtype_counts[s][t] == 0 for s in SPLITS for t in DEFECT_TYPES):
        report['warnings'].append('Some splits lack verified defect types; distribute all five types as evenly as practical.')
    suspected, unverified = [], 0
    for i, (s, image_id, fingerprint) in enumerate(visual):
        for other, other_id, other_hash in visual[:i]:
            if s != other and bin(fingerprint ^ other_hash).count('1') <= 4:
                reviewed = reviews.get(tuple(sorted((image_id, other_id))), {}).get('decision') == 'distinct_scenes'
                unverified += not reviewed
                suspected.append({'ids': [other_id, image_id], 'splits': [other, s], 'human_verified_distinct': reviewed})
    report['suspected_cross_split_near_duplicates'] = suspected
    report['unreviewed_near_duplicate_pairs'] = unverified
    if unverified:
        errors.append('{} cross-split dHash candidates need human review/grouping; dHash is only a screening heuristic.'.format(unverified))
    actual_ids = {p.stem for p in (root / 'JPEGImages').iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')} if (root/'JPEGImages').exists() else set()
    unassigned = sorted(actual_ids - set(membership))
    report['unassigned_image_ids'] = unassigned
    if unassigned:
        errors.append('{} source photos have no split/verified label yet.'.format(len(unassigned)))
    dates = collections.defaultdict(set)
    for image_id, split in membership.items():
        dates[image_id.split('-')[0]].update(split)
    report['legacy_date_groups_provisional_only'] = {k: sorted(v) for k, v in dates.items()}
    report['session_note'] = 'Legacy filename dates are hints only, not verified capture sessions. Do not randomly repartition an already evaluated test set.'
    report['assignment_ready'] = not errors
    return report, sets


def previews(root, sets, destination, count):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    ids = sorted(set(i for values in sets.values() for i in values))
    chosen = ids if count == 0 else ids[:count]
    import numpy as np
    for offset in range(0, len(chosen), 12):
        canvas = np.zeros((3 * 270, 4 * 320, 3), dtype=np.uint8)
        for k, image_id in enumerate(chosen[offset:offset+12]):
            frame = cv2.imread(str(image_path(root, image_id)))
            _, _, objects = read_voc(root, image_id)
            for obj in objects:
                box = [int(v) for v in obj['box']]
                color = (0, 0, 255) if obj['name'] == 'defect' else (0, 220, 0)
                cv2.rectangle(frame, tuple(box[:2]), tuple(box[2:]), color, 2)
                cv2.putText(frame, obj['name'], (max(0, box[0]), max(15, box[1]-4)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
            tile = cv2.resize(frame, (320, 240))
            y, x = (k // 4) * 270, (k % 4) * 320
            canvas[y:y+240, x:x+320] = tile
            cv2.putText(canvas, image_id, (x+3, y+260), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1)
        if not cv2.imwrite(str(destination / ('labels_%02d.jpg' % (offset // 12 + 1))), canvas):
            raise RuntimeError('Cannot save label review preview')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/dofbot7')
    p.add_argument('--manifest')
    p.add_argument('--pack')
    p.add_argument('--report', required=True)
    p.add_argument('--preview-dir')
    p.add_argument('--preview-count', type=int, default=24, help='0 = all, previews do not mark labels reviewed')
    p.add_argument('--manifest-template')
    a = p.parse_args()
    for value in (a.report, a.pack, a.preview_dir, a.manifest_template):
        if value and Path(value).exists():
            p.error('Refusing to overwrite existing output: ' + value)
    report, sets = check(a.data, a.manifest)
    dump_json(a.report, report)
    if a.manifest_template:
        ids = sorted(set(i for values in sets.values() for i in values))
        dump_json(a.manifest_template, {'schema_version': 1, 'near_duplicate_reviews': [], 'images': {
            i: {'session_id': '', 'scene_group': '', 'source_image_id': i, 'labels_reviewed': False,
                'reviewer': '', 'defect_types': [], 'provisional_filename_date': i.split('-')[0]} for i in ids}})
    if a.preview_dir:
        previews(a.data, sets, a.preview_dir, a.preview_count)
    if a.pack and report['assignment_ready']:
        root = Path(a.data)
        Path(a.pack).parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(a.pack, 'x', zipfile.ZIP_DEFLATED) as archive:
            paths = [root/'labels.txt'] + [root/'ImageSets/Main'/(s+'.txt') for s in SPLITS]
            for image_id in sorted(set(i for ids in sets.values() for i in ids)):
                paths.extend([image_path(root, image_id), root/'Annotations'/(image_id+'.xml')])
            for path in paths:
                archive.write(str(path), 'dofbot7/' + path.relative_to(root).as_posix())
            records, reviews = load_sessions(root, a.manifest)
            archive.writestr('dofbot7/sessions.json', json.dumps({'images': records, 'near_duplicate_reviews': list(reviews.values())}))
    print(json.dumps(report, indent=2))
    print('PROGRAM_COMPLETED; ASSIGNMENT_READY={}; exit={}'.format(report['assignment_ready'], 0 if report['assignment_ready'] else 2))
    raise SystemExit(0 if report['assignment_ready'] else 2)


if __name__ == '__main__':
    main()
