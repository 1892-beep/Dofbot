"""Python 3.6-compatible VOC parsing and VOC2007 AP@0.5.

Original helper code for the DOFBOT week 12 guide. No motor commands.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

CLASSES = ['battery', 'wood_cube', 'eraser', 'vita500',
           'pingpong_ball', 'paper_cup', 'defect']

DEFECT_TYPES = ['vita500_no_cap', 'vita500_damaged_label',
                'pingpong_dented', 'wood_stained', 'paper_cup_dented']


def sha256(path):
    h = hashlib.sha256()
    with open(str(path), 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_ids(root, split):
    p = Path(root) / 'ImageSets' / 'Main' / (split + '.txt')
    ids = [s.strip().split()[0] for s in p.read_text().splitlines() if s.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Empty or duplicate image IDs: ' + str(p))
    return ids


def image_path(root, image_id):
    found = []
    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
        p = Path(root) / 'JPEGImages' / (image_id + ext)
        if p.is_file():
            found.append(p)
    if len(found) != 1:
        raise ValueError('Expected one image for ID ' + image_id)
    return found[0]


def read_voc(root, image_id):
    xml = ET.parse(str(Path(root) / 'Annotations' / (image_id + '.xml'))).getroot()
    w, h = int(xml.findtext('size/width')), int(xml.findtext('size/height'))
    objects = []
    for obj in xml.findall('object'):
        name = (obj.findtext('name') or '').strip()
        if name not in CLASSES:
            raise ValueError('Unknown class: ' + name + ' in ' + image_id)
        coords = [float(obj.findtext('bndbox/' + k))
                  for k in ['xmin', 'ymin', 'xmax', 'ymax']]
        x1, y1, x2, y2 = coords
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError('Invalid box in ' + image_id + ': ' + repr(coords))
        # Match dusty-nv/pytorch-ssd's VOC loader: subtract one from all coords.
        objects.append({'name': name, 'box': [x - 1.0 for x in coords],
                        'difficult': int(obj.findtext('difficult') or 0) != 0})
    return w, h, objects


def iou(a, b):
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = x * y
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_ap(ground_truth, predictions, iou_threshold=0.5):
    """VOC2007 11-point interpolated AP; class-aware, one-to-one matches.

    ground_truth maps image IDs to [{name, box, difficult}].
    predictions is [{image_id, name, score, box}].
    Requires every class to have at least one non-difficult ground truth.
    Difficult matches are ignored; duplicate detections are false positives.
    """
    rows = []
    for name in CLASSES:
        gt = {i: [x for x in objs if x['name'] == name]
              for i, objs in ground_truth.items()}
        count = sum(not x['difficult'] for objs in gt.values() for x in objs)
        if count == 0:
            raise ValueError('No evaluable ground truth for class ' + name)
        preds = sorted((x for x in predictions if x['name'] == name),
                       key=lambda x: -x['score'])
        matched, precision, recall = set(), [], []
        tp, fp = 0, 0
        for p in preds:
            candidates = gt.get(p['image_id'], [])
            overlaps = [iou(p['box'], x['box']) for x in candidates]
            best = max(range(len(overlaps)), key=overlaps.__getitem__) if overlaps else None
            if best is not None and overlaps[best] >= iou_threshold:
                if candidates[best]['difficult']:
                    continue
                key = (p['image_id'], best)
                if key not in matched:
                    matched.add(key)
                    tp += 1
                else:
                    fp += 1
            else:
                fp += 1
            precision.append(tp / float(tp + fp))
            recall.append(tp / float(count))
        ap = sum(max([p for p, r in zip(precision, recall) if r >= t / 10.0] or [0.0])
                 for t in range(11)) / 11.0
        rows.append({'class': name, 'ground_truth': count, 'predictions': len(preds),
                     'AP50': ap})
    return {'method': 'VOC2007_11point', 'IoU': iou_threshold,
            'mAP50': sum(x['AP50'] for x in rows) / len(CLASSES), 'classes': rows}


def dump_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
