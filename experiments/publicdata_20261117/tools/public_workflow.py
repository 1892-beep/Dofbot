#!/usr/bin/env python3
"""Separate fixed-validation public-data experiment. Python 3.6+, no hardware."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import html
import importlib.util
import json
import math
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET

CLASSES = ['battery', 'wood_cube', 'eraser', 'vita500', 'pingpong_ball', 'paper_cup', 'defect']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def snapshot(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def extract(archive, destination):
    destination = Path(destination).resolve()
    require(not destination.exists(), 'Use a new extraction directory: ' + str(destination))
    with zipfile.ZipFile(str(archive)) as z:
        seen = set()
        require(sum(i.file_size for i in z.infolist()) < 1024 ** 3, 'Archive exceeds 1 GiB')
        for item in z.infolist():
            name = item.filename.replace('\\', '/')
            target = (destination / name).resolve()
            require(not Path(name).is_absolute() and destination in target.parents and ':' not in name,
                    'Unsafe ZIP path: ' + name)
            require(not stat.S_ISLNK(item.external_attr >> 16), 'ZIP symlink')
            require(str(target).lower() not in seen, 'Duplicate ZIP path')
            seen.add(str(target).lower())
        require(z.testzip() is None, 'ZIP CRC error')
        z.extractall(str(destination))


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command(args, log):
    with Path(log).open('x', encoding='utf-8') as f:
        result = subprocess.run([sys.executable, '-B'] + [str(x) for x in args],
                                stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        print(Path(log).read_text(encoding='utf-8', errors='replace'))
        raise RuntimeError('Command failed; log preserved: ' + str(log))


def ids(dataset, split):
    return (Path(dataset) / 'ImageSets/Main' / (split + '.txt')).read_text(encoding='utf-8-sig').split()


def loader_contract(source):
    path = Path(source) / 'vision/datasets/voc_dataset.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    branches = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                and isinstance(node.test, ast.Name) and node.test.id == 'is_test']
    require(len(branches) == 1, 'Cannot identify the actual is_test loader branch')
    def strings(nodes):
        return [v.s for n in nodes for v in ast.walk(n) if isinstance(v, ast.Str)]
    require('ImageSets/Main/val.txt' in strings(branches[0].body), 'is_test must read development val.txt')
    require('ImageSets/Main/train.txt' in strings(branches[0].orelse), 'Training must read train.txt')
    return {'file': str(path), 'sha256': sha(path), 'is_test_true_reads': 'val.txt',
            'is_test_false_reads': 'train.txt', 'independent_test_used': False}


def check_preserved(base, merged):
    base, merged = Path(base), Path(merged)
    before = snapshot(base)
    # Only the training lists may differ in the derived dataset.
    for name, digest in before.items():
        if name not in ('ImageSets/Main/train.txt', 'ImageSets/Main/trainval.txt'):
            require((merged / name).is_file() and sha(merged / name) == digest, 'Original changed: ' + name)
    require(ids(merged, 'train')[:len(ids(base, 'train'))] == ids(base, 'train'), 'Original training IDs changed')
    return {'original_files_checked': len(before), 'preserved_except_training_lists': True,
            'validation_list_sha256': sha(base / 'ImageSets/Main/val.txt'),
            'test_list_sha256': sha(base / 'ImageSets/Main/test.txt')}


def source_coverage(kit):
    """Check conversion did not drop provider target boxes; unlabelled objects need visual review."""
    kit = Path(kit)
    maps = {
        'dofbot': {'AAbattery': 'battery', 'woodblock': 'wood_cube', 'vita500': 'vita500', 'papercup': 'paper_cup'},
        'paper_cup': {'normal': 'paper_cup', 'abnormal': 'defect'},
        'pingpong': {'ping-pong-ball': 'pingpong_ball'},
        'vita500': {'vita500': 'vita500'},
    }
    original = {}
    for folder in (kit / 'sources').iterdir():
        if not folder.is_dir():
            continue
        for p in folder.glob('*_original.coco.json'):
            data = read(p)
            categories = {c['id']: c['name'] for c in data['categories']}
            boxes = defaultdict(list)
            for box in data['annotations']:
                boxes[box['image_id']].append(categories[box['category_id']])
            split = p.name.split('_original.')[0]
            for image in data['images']:
                original[(folder.name, split, image['file_name'])] = boxes[image['id']]
    ignored = Counter()
    records = read(kit / 'inventory.json')['images']
    for rec in records:
        key = (rec['source'], rec['source_original_split'], Path(rec['source_names'][0]).name)
        require(key in original, 'Original COCO image missing: ' + rec['id'])
        names = original[key]
        target = Counter(maps[rec['source']][c] for c in names if c in maps[rec['source']])
        converted = Counter(o['class_name'] for o in rec['objects'])
        require(target == converted, 'Provider target boxes omitted/misclassified: ' + rec['id'])
        for c in names:
            if c not in maps[rec['source']]:
                require(rec['source'] == 'dofbot' and c == 'plasticcup', 'Unresolved out-of-scope source label: ' + c)
                ignored[c] += 1
    return {'images_checked': len(records), 'provider_target_class_counts_preserved': True,
            'intentionally_ignored_out_of_scope_objects': dict(ignored),
            'provider_unlabelled_background_objects': 'not_established; inspect ANNOTATION_REVIEW.html',
            'human_review_completed': False}


def signatures(image):
    # Heuristic screening, never a proof of independent capture sessions.
    import cv2
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    d = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).ravel().tolist()
    a = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA).ravel().tolist()
    average = sum(a) / 64.0
    dh = sum(int(d[y * 9 + x] > d[y * 9 + x + 1]) << (y * 8 + x) for y in range(8) for x in range(8))
    ah = sum(int(value > average) << i for i, value in enumerate(a))
    return dh, ah


def hamming(a, b):
    return bin(a ^ b).count('1')


def panel(dataset, ident, caption):
    xml = ET.parse(str(dataset / 'Annotations' / (ident + '.xml'))).getroot()
    w, h = int(xml.findtext('size/width')), int(xml.findtext('size/height'))
    overlays = []
    for obj in xml.findall('object'):
        x1, y1, x2, y2 = [int(obj.findtext('bndbox/' + k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
        name = obj.findtext('name') + ('/' + obj.findtext('subtype') if obj.findtext('subtype') else '')
        overlays.append('<rect x="{}" y="{}" width="{}" height="{}" fill="none" stroke="#00ff80" stroke-width="2"/>'
                        '<text x="{}" y="{}" fill="#ffdf00" stroke="#111" stroke-width="0.3" font-size="14">{}</text>'.format(
                            x1 - 1, y1 - 1, x2 - x1 + 1, y2 - y1 + 1, x1, max(14, y1 - 3), html.escape(name)))
    return '<figure><figcaption>{}</figcaption><svg viewBox="0 0 {} {}"><image href="../dataset/JPEGImages/{}.jpg" width="{}" height="{}"/>{}</svg></figure>'.format(
        html.escape(caption), w, h, html.escape(ident), w, h, ''.join(overlays))


def write_gallery(path, title, panels):
    Path(path).write_text('<!doctype html><meta charset="utf-8"><title>' + html.escape(title) + '</title>'
        '<style>body{font:16px sans-serif;background:#17212b;color:white}figure{display:inline-block;width:43%;vertical-align:top}svg{width:100%}figcaption{overflow-wrap:anywhere}</style>'
        '<h1>' + html.escape(title) + '</h1><p>초안 표본 확인용. 검수 승인이나 촬영 세션 독립성의 증거가 아닙니다. 누락된 대상 물체와 박스 경계를 확인하세요.</p>' +
        ''.join(panels), encoding='utf-8')


def audit_dataset(base, work, kit):
    import cv2
    import numpy as np
    base, work, kit = Path(base), Path(work), Path(kit)
    dataset = work / 'dataset'
    audit = work / 'audit'
    audit.mkdir()
    report = read(dataset / 'public_import_report.json')
    public = {r['id']: r for r in report['added_records']}
    own_added = {r['id'] for r in read(dataset / 'addition_import_report.json')['added_records']}
    split_ids = {s: ids(dataset, s) for s in ('train', 'val', 'test', 'background_diagnostic')}
    require(not set(split_ids['train']) & set(split_ids['val'] + split_ids['test']), 'Training/held-out ID overlap')
    require(not set(split_ids['val']) & set(split_ids['test']), 'Validation/test ID overlap')
    signatures_by_id, pixel_by_id, classes_by_id = {}, {}, {}
    counts, images_per_class, objects_per_class = {}, {}, {}
    source_counts, source_classes = Counter(), defaultdict(Counter)
    for split, names in split_ids.items():
        require(len(names) == len(set(names)), 'Duplicate split IDs')
        counts[split] = len(names)
        image_counts, object_counts = Counter(), Counter()
        for ident in names:
            jpg = dataset / 'JPEGImages' / (ident + '.jpg')
            tree = ET.parse(str(dataset / 'Annotations' / (ident + '.xml'))).getroot()
            flags = cv2.IMREAD_COLOR | getattr(cv2, 'IMREAD_IGNORE_ORIENTATION', 128)
            im = cv2.imdecode(np.frombuffer(jpg.read_bytes(), dtype=np.uint8), flags)
            require(im is not None, 'Cannot decode image: ' + ident)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            h, w = im.shape[:2]
            require(tree.findtext('filename') == jpg.name and
                    (int(tree.findtext('size/width')), int(tree.findtext('size/height'))) == (w, h), 'Image/XML size or filename mismatch')
            pixel_by_id[ident] = hashlib.sha256(str((w, h)).encode() + im.tobytes()).hexdigest()
            signatures_by_id[ident] = signatures(im)
            objects = Counter()
            for obj in tree.findall('object'):
                name = obj.findtext('name')
                require(name in CLASSES, 'Unknown class: ' + str(name))
                coords = [int(obj.findtext('bndbox/' + k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
                require(1 <= coords[0] < coords[2] <= w and 1 <= coords[1] < coords[3] <= h, 'Invalid/degenerate SSD box: ' + ident)
                require(obj.findtext('difficult', '0') == '0', 'Unexpected difficult annotation')
                objects[name] += 1
            require(bool(objects) == (split != 'background_diagnostic'), 'Missing positive/background labels: ' + ident)
            if ident in public:
                expected_subtypes = [o.get('subtype', '') for o in public[ident]['objects']]
                require([o.findtext('subtype', '') for o in tree.findall('object')] == expected_subtypes, 'Lost public subtype')
            classes_by_id[ident] = objects
            object_counts.update(objects)
            image_counts.update(objects.keys())
            if split == 'train':
                source = 'public_' + public[ident]['source'] if ident in public else ('own_add206' if ident in own_added else 'own_pilot50')
                source_counts[source] += 1
                source_classes[source].update(objects)
        images_per_class[split] = {c: image_counts[c] for c in CLASSES}
        objects_per_class[split] = {c: object_counts[c] for c in CLASSES}
    for split in ('train', 'val'):
        require(all(objects_per_class[split].values()), 'All seven classes must be present in ' + split)
    train_pixels = [pixel_by_id[i] for i in split_ids['train']]
    require(len(train_pixels) == len(set(train_pixels)), 'Pixel-identical training photos; preserve originals and resolve duplicates')
    require(not set(train_pixels) & {pixel_by_id[i] for i in split_ids['val'] + split_ids['test']}, 'Decoded pixels leak into held-out data')
    candidates, nearest = [], []
    for ident in split_ids['train']:
        distances = []
        for held in split_ids['val'] + split_ids['test']:
            left, right = signatures_by_id[ident], signatures_by_id[held]
            row = {'train_id': ident, 'heldout_id': held, 'public': ident in public,
                   'dhash_distance': hamming(left[0], right[0]), 'ahash_distance': hamming(left[1], right[1])}
            distances.append(row)
            if row['dhash_distance'] <= 8 or row['ahash_distance'] <= 6:
                candidates.append(row)
        if ident in public and distances:
            nearest.append(min(distances, key=lambda r: (r['dhash_distance'], r['ahash_distance'])))
    nearest.sort(key=lambda r: (r['dhash_distance'], r['ahash_distance']))
    near = {'method': 'OpenCV INTER_AREA grayscale; 64-bit dHash <= 8 OR aHash <= 6; all train vs val/test',
            'candidate_count': len(candidates), 'candidates': candidates, 'nearest_public_pairs': nearest[:12],
            'scene_independence_established': False, 'filename_family_is_scene_proof': False,
            'note': 'Candidate retrieval only. No candidates does not establish capture-session independence.'}
    dump(audit / 'near_duplicate_audit.json', near)
    pairs = (candidates + nearest[:12])[:60]
    write_gallery(audit / 'NEAR_DUPLICATES.html', '학습 사진과 개발 검증·시험 사진 유사 장면 후보',
                  [panel(dataset, row[key], '{} | dHash={} aHash={}'.format(row[key], row['dhash_distance'], row['ahash_distance']))
                   for row in pairs for key in ('train_id', 'heldout_id')])
    # Full indexed overlay gallery, without inventing annotation review approvals.
    write_gallery(audit / 'ANNOTATION_REVIEW.html', '공개 자료 전체 라벨·배경 누락 확인',
                  [panel(dataset, ident, public[ident]['source'] + ' / ' + ident) for ident in public])
    shares = {'sampling': 'uniform_without_replacement', 'unique_train_images': counts['train'],
              'source_images': dict(source_counts), 'source_fraction_per_epoch': {s: n / counts['train'] for s, n in source_counts.items()},
              'source_class_boxes': {s: dict(v) for s, v in source_classes.items()},
              'class_image_counts': images_per_class, 'class_object_counts': objects_per_class,
              'class_presence_per_draw': {c: images_per_class['train'][c] / counts['train'] for c in CLASSES},
              'note': 'Multi-object class presence overlaps. One copy and one uniform draw per image per epoch.'}
    dump(audit / 'training_shares.json', shares)
    coverage = source_coverage(kit)
    dump(audit / 'source_annotation_coverage.json', coverage)
    return {'counts': counts, 'class_image_counts': images_per_class, 'class_object_counts': objects_per_class,
            'source_shares': shares, 'near_duplicate_candidates': len(candidates),
            'byte_and_pixel_duplicates_removed': report['skipped_exact_duplicates'],
            'source_annotation_coverage': coverage, 'all_images_decoded': True,
            'human_review_completed': False, 'scene_independence_established': False}


def prepare(package, work):
    package, work = Path(package).resolve(), Path(work).resolve()
    require(not work.exists(), 'Preserve previous experiment; use a new work path')
    for relative, digest in read(package / 'manifest.json')['files'].items():
        require(sha(package / relative) == digest, 'Package file changed: ' + relative)
    # Reuse the existing Colab/Jetson OpenCV environment, without installing Pillow.
    import cv2
    import numpy
    work.mkdir(parents=True)
    baseline_package = work / 'baseline_package'
    extract(package / 'DOFBOT_Add206_Uniform_Package.zip', baseline_package)
    baseline, public = work / 'baseline', work / 'public'
    workflow = baseline_package / 'tools/workflow.py'
    command([workflow, 'init', '--package', baseline_package, '--work', baseline], work / 'baseline_init.log')
    command([workflow, 'prepare', '--work', baseline, '--allow-draft'], work / 'baseline_prepare.log')
    base_dataset = baseline / 'dataset'
    before = snapshot(base_dataset)
    original = read(baseline / 'context.json')
    contract = loader_contract(Path(original['original_bundle']) / 'pytorch-ssd')
    extract(package / 'DOFBOT_PublicData_Kit.zip', work / 'public_source')
    kits = [p.parent for p in (work / 'public_source').rglob('inventory.json')]
    require(len(kits) == 1, 'Expected one public inventory')
    kit = kits[0]
    source_before = snapshot(kit)
    public.mkdir()
    merger = module_at('public_merger', Path(__file__).parent / 'merge_public.py')
    imported = merger.build(argparse.Namespace(kit=str(kit), base=str(base_dataset), out=str(public / 'dataset'),
                                               allow_draft=True, review=None))
    preserved = check_preserved(base_dataset, public / 'dataset')
    # The original sampling code knows Add206 only. Extend a NEW tools copy so
    # its addition share also counts public images; baseline source is unchanged.
    sampling_kit = public / 'sampling_kit'
    shutil.copytree(str(Path(original['kit']) / 'tools'), str(sampling_kit / 'tools'),
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    sampling_path = sampling_kit / 'tools/prepare_sampling.py'
    sampling_source = sampling_path.read_text(encoding='utf-8')
    anchor = '    records = {}\n'
    require(sampling_source.count(anchor) == 1, 'Sampling integration anchor changed')
    sampling_source = sampling_source.replace(anchor,
        "    public_report = root/'public_import_report.json'\n"
        "    if public_report.exists():\n"
        "        added.update(r['id'] for r in json.loads(public_report.read_text(encoding='utf-8'))['added_records'])\n" + anchor)
    sampling_path.write_text(sampling_source, encoding='utf-8')
    context = dict(original, kit=str(sampling_kit), public_kit=str(kit), baseline_work=str(baseline),
                   experiment_role='own_plus_public_draft', training_executed=False)
    dump(public / 'context.json', context)
    # Load only the public sampler in this process; baseline prepared in subprocess.
    sys.path.insert(0, str(baseline_package / 'tools'))
    import workflow as original_workflow
    _, _, _, sampling = original_workflow.load_kit(public)
    plan = sampling.make_plan(public / 'dataset', mode='uniform', seed=42)
    (public / 'sampling').mkdir()
    dump(public / 'sampling/sampling_plan.json', plan)
    label_review = dict(read(baseline / 'data_preparation.json')['label_review'])
    label_review.update(human_review_completed=False, human_review_completed_for_public=False,
                        public_label_source='publisher_labels_adapted_not_human_reviewed')
    evidence = sampling.evidence_template(plan)
    evidence['label_review'] = label_review
    dump(public / 'sampling/validation_evidence_TEMPLATE.json', evidence)
    audit = audit_dataset(base_dataset, public, kit)
    preparation = {'training_executed': False, 'human_review_completed': False, 'label_review': label_review,
                   'public_import': imported, 'class_image_counts': plan['class_image_counts'],
                   'class_object_counts': plan['class_object_counts'], 'dataset_fingerprint': plan['dataset_fingerprint'],
                   'preservation': preserved, 'loader_contract': contract, 'audit': audit,
                   'independent_test_performed': False, 'formal_8_1_1_complete': False,
                   'config': original_workflow.CONFIG, 'sampling_mode': 'uniform', 'seed': 42}
    dump(public / 'data_preparation.json', preparation)
    require(before == snapshot(base_dataset), 'Baseline changed concurrently')
    require(source_before == snapshot(kit), 'Public source kit changed')
    dump(work / 'preparation_summary.json', {'status': 'prepared_not_trained', 'baseline_train_images': len(ids(base_dataset, 'train')),
         'public_train_images': len(ids(public / 'dataset', 'train')), 'public_added_images': imported['added_training_images'],
         'public_added_boxes': sum(imported['added_class_object_counts'].values()), 'counts': audit['counts'],
         'near_duplicate_candidates': audit['near_duplicate_candidates'], 'preservation': preserved,
         'human_review_completed': False, 'gpu_training_executed': False, 'mAP50': None})
    print((work / 'preparation_summary.json').read_text(encoding='utf-8'))
    print(json.dumps(audit['source_shares'], ensure_ascii=False, indent=2))


def validation_digest(dataset):
    dataset = Path(dataset)
    return {'val_list': sha(dataset / 'ImageSets/Main/val.txt'),
            'files': {ident: [sha(dataset / 'JPEGImages' / (ident + '.jpg')), sha(dataset / 'Annotations' / (ident + '.xml'))]
                      for ident in ids(dataset, 'val')}}


def compare(work):
    work = Path(work)
    base, public = work / 'baseline', work / 'public'
    check_preserved(base / 'dataset', public / 'dataset')
    added_ids = [r['id'] for r in read(public / 'dataset/public_import_report.json')['added_records']]
    require(ids(public / 'dataset', 'train') == ids(base / 'dataset', 'train') + added_ids,
            'Public experiment must add exactly the recorded public training IDs')
    require(validation_digest(base / 'dataset') == validation_digest(public / 'dataset'), 'Validation image/label bytes differ')
    manifests = [read(p / 'uniform_run/run_manifest.json') for p in (base, public)]
    left, right = manifests
    for key in ('config', 'source_sha256', 'pretrained_checkpoint_sha256', 'ap_method'):
        require(left[key] == right[key], 'Comparison condition differs: ' + key)
    require(left['config']['seed'] == 42 and left['config']['epochs'] == 40, 'Unexpected baseline config')
    for key in ('versions', 'python', 'torch_cuda', 'gpu'):
        require(left['runtime'][key] == right['runtime'][key], 'Environment differs: ' + key)
    evaluations = []
    for folder, manifest in zip((base, public), manifests):
        run = folder / 'uniform_run'
        result = read(run / 'training_result.json')
        ev = read(run / 'selected_validation/evaluation.json')
        require(manifest['sampling_mode'] == 'uniform' and result['training_completed'] and result['epochs_completed'] == 40,
                'Two completed uniform 40-epoch runs are required')
        require(ev['split_role'] == 'development_validation' and ev['independent_test_performed'] is False, 'Cannot tune on independent test')
        require(ev['checkpoint'] == result['best_checkpoint'] and ev['epoch'] == result['best_epoch'], 'Selected epoch/checkpoint mismatch')
        require(sha(run / ev['checkpoint']) == ev['checkpoint_sha256'] == result['best_checkpoint_sha256'], 'Checkpoint mismatch')
        require(ev['dataset_fingerprint'] == manifest['dataset_fingerprint'] == read(folder / 'sampling/sampling_plan.json')['dataset_fingerprint'],
                'Training/evaluation data fingerprints differ')
        kit_tools = Path(read(folder / 'context.json')['kit']) / 'tools'
        sys.path.insert(0, str(kit_tools))
        sampler = module_at('comparison_sampler', kit_tools / 'prepare_sampling.py')
        current = sampler.make_plan(folder / 'dataset', mode='uniform', seed=42)
        require(current['dataset_fingerprint'] == manifest['dataset_fingerprint'], 'Data changed after training')
        require(ev['validation_ids'] == ids(folder / 'dataset', 'val') and ev['ap_method'] == manifest['ap_method'], 'Evaluation protocol differs')
        require(set(ev['per_class_ap']) == set(CLASSES) and set(ev['per_class_gt_count']) == set(CLASSES), 'Missing AP/GT classes')
        require(all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in ev['per_class_ap'].values()), 'Invalid measured AP')
        require(all(type(v) is int and v > 0 for v in ev['per_class_gt_count'].values()), 'Missing validation GT')
        require(type(ev['mAP50']) in (int, float) and math.isfinite(ev['mAP50']) and
                abs(sum(ev['per_class_ap'].values()) / 7 - ev['mAP50']) < 1e-6, 'mAP is not the seven-class mean')
        evaluations.append(ev)
    a, b = evaluations
    require(a['validation_ids'] == b['validation_ids'] and a['per_class_gt_count'] == b['per_class_gt_count'], 'Validation evidence differs')
    report = {'baseline_mAP50': a['mAP50'], 'public_mAP50': b['mAP50'], 'mAP50_delta': b['mAP50'] - a['mAP50'],
              'per_class': [{'class': c, 'GT': a['per_class_gt_count'][c], 'baseline_AP': a['per_class_ap'][c],
                             'public_AP': b['per_class_ap'][c], 'delta': b['per_class_ap'][c] - a['per_class_ap'][c]} for c in CLASSES],
              'validation_bytes': validation_digest(base / 'dataset'), 'human_review_completed': False,
              'independent_test_performed': False, 'formal_assignment_result': False,
              'train_images': {'baseline': len(ids(base / 'dataset', 'train')), 'public': len(ids(public / 'dataset', 'train'))},
              'note': 'Same initialization/seed/40 epochs/config/environment/validation. More public images means more optimizer steps; this is not a fixed-compute comparison.'}
    destination = work / 'public_comparison.json'
    require(not destination.exists(), 'Comparison exists; preserve it')
    dump(destination, report)
    return report


def export(work):
    work = Path(work).resolve()
    destination = work / 'DOFBOT_PublicData_results.zip'
    require(not destination.exists(), 'Result ZIP exists; preserve it')
    workflow = work / 'baseline_package/tools/workflow.py'
    for role in ('baseline', 'public'):
        folder = work / role
        if (folder / 'uniform_run').exists() and not (folder / 'DOFBOT_Add206_uniform_results.zip').exists():
            command([workflow, 'export', '--work', folder], work / (role + '_export.log'))
    with zipfile.ZipFile(str(destination), 'x', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(work.glob('*')):
            if p.is_file() and p != destination:
                z.write(str(p), p.name)
        for role in ('baseline', 'public'):
            folder = work / role
            for p in sorted(folder.glob('*.json')) + sorted(folder.glob('*.zip')):
                z.write(str(p), role + '/' + p.name)
            for sub in ('audit', 'sampling', 'sampling_kit'):
                if (folder / sub).exists():
                    for p in sorted((folder / sub).rglob('*')):
                        if p.is_file() and '__pycache__' not in p.parts:
                            z.write(str(p), role + '/' + p.relative_to(folder).as_posix())
            # Galleries remain viewable even if GPU training has not started.
            for sub in ('JPEGImages', 'Annotations', 'ImageSets'):
                if (folder / 'dataset' / sub).exists():
                    for p in sorted((folder / 'dataset' / sub).rglob('*')):
                        if p.is_file():
                            z.write(str(p), role + '/dataset/' + p.relative_to(folder / 'dataset').as_posix())
        for p in sorted((work / 'public_source').rglob('*.txt')):
            if p.name.startswith('README') or p.name == 'ATTRIBUTION.txt':
                z.write(str(p), 'public_credits/' + p.relative_to(work / 'public_source').as_posix())
        for p in sorted(Path(__file__).parent.glob('*.py')):
            z.write(str(p), 'integration_source/' + p.name)
    return str(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'compare', 'export'))
    p.add_argument('--package')
    p.add_argument('--work', required=True)
    args = p.parse_args()
    if args.action == 'prepare':
        prepare(args.package, args.work)
    elif args.action == 'compare':
        print(json.dumps(compare(args.work), ensure_ascii=False, indent=2))
    else:
        print(export(args.work))


if __name__ == '__main__':
    main()
