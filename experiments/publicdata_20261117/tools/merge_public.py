#!/usr/bin/env python3
"""Create a NEW VOC dataset, preserving the source dataset and held-out lists.

Python 3.6+ standard library only. Coordinates in the review JSON use zero-based
half-open xyxy. VOC XML output is one-based inclusive.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

def pixel_digest(path):
    try:
        from PIL import Image
    except ImportError:
        import cv2
        import numpy as np
        flags = cv2.IMREAD_COLOR | getattr(cv2, 'IMREAD_IGNORE_ORIENTATION', 128)
        picture = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), flags)
        if picture is None:
            raise ValueError('Cannot decode image: ' + str(path))
        picture = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
        size = (picture.shape[1], picture.shape[0])
        return hashlib.sha256(str(size).encode() + picture.tobytes()).hexdigest()
    with Image.open(str(path)) as picture:
        picture=picture.convert('RGB')
        return hashlib.sha256(str(picture.size).encode()+picture.tobytes()).hexdigest()

CLASSES = ['battery', 'wood_cube', 'eraser', 'vita500', 'pingpong_ball', 'paper_cup', 'defect']
SUBTYPES = {'', 'bottle_no_cap', 'bottle_label_damaged', 'ball_dented', 'cup_crushed'}

def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError('Unsupported image ID: {!r}'.format(value))
    return value

def read_ids(path):
    if not path.exists():
        return []
    lines = [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    for value in lines:
        safe_id(value)
    if len(lines) != len(set(lines)):
        raise ValueError('Duplicate IDs in {}'.format(path))
    return lines

def image_for(base, image_id):
    found = [p for ext in ('.jpg','.jpeg','.png','.JPG','.JPEG','.PNG')
             for p in [base/'JPEGImages'/(image_id+ext)] if p.is_file()]
    if len(found) != 1:
        raise ValueError('Expected one image for {} in {}'.format(image_id, base))
    return found[0]

def objects_valid(objects, rec):
    if not isinstance(objects, list) or not objects:
        raise ValueError('Approved photo needs at least one object: '+rec['id'])
    for obj in objects:
        if obj.get('class_name') not in CLASSES:
            raise ValueError('Unknown class: '+str(obj))
        subtype = obj.get('subtype', '')
        if subtype not in SUBTYPES or (obj['class_name'] != 'defect' and subtype):
            raise ValueError('Invalid subtype: '+str(obj))
        b = obj.get('bbox')
        if not isinstance(b, list) or len(b) != 4 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in b):
            raise ValueError('Invalid bbox: '+rec['id'])
        if not (0 <= b[0] < b[2] <= rec['width'] and 0 <= b[1] < b[3] <= rec['height']):
            raise ValueError('BBox outside source image: '+rec['id'])

def write_xml(target, rec, objects, status):
    root = ET.Element('annotation')
    ET.SubElement(root, 'folder').text = 'JPEGImages'
    ET.SubElement(root, 'filename').text = rec['id']+'.jpg'
    src = ET.SubElement(root, 'source')
    ET.SubElement(src, 'database').text = 'DOFBOT_PublicData'
    ET.SubElement(src, 'annotation_status').text = status
    size = ET.SubElement(root, 'size')
    for key, value in [('width',rec['width']),('height',rec['height']),('depth',3)]:
        ET.SubElement(size, key).text = str(value)
    ET.SubElement(root, 'segmented').text = '0'
    for obj in objects:
        item = ET.SubElement(root, 'object')
        ET.SubElement(item, 'name').text = obj['class_name']
        if obj.get('subtype'):
            ET.SubElement(item, 'subtype').text = obj['subtype']
        ET.SubElement(item, 'pose').text = 'Unspecified'
        b = obj['bbox']
        ET.SubElement(item, 'truncated').text = str(int(b[0]<=0 or b[1]<=0 or b[2]>=rec['width'] or b[3]>=rec['height']))
        ET.SubElement(item, 'difficult').text = '0'
        box = ET.SubElement(item, 'bndbox')
        vals = [math.floor(b[0])+1, math.floor(b[1])+1, math.ceil(b[2]), math.ceil(b[3])]
        for key,value in zip(('xmin','ymin','xmax','ymax'),vals):
            ET.SubElement(box,key).text = str(value)
    ET.ElementTree(root).write(str(target),encoding='utf-8',xml_declaration=True)

def inspect_base(base):
    main = base/'ImageSets'/'Main'
    splits = {name:read_ids(main/(name+'.txt')) for name in ('train','val','test')}
    if not splits['train'] and (main/'trainval.txt').exists():
        splits['train'] = read_ids(main/'trainval.txt')
    if not splits['train']:
        raise ValueError('Base dataset has no training images.')
    train, val, test = (set(splits[k]) for k in ('train','val','test'))
    if train & (val|test):
        raise ValueError('Base training split overlaps validation/test. Resolve this before merging.')
    label_path = base/'labels.txt'
    if label_path.exists():
        labels=[v.strip() for v in label_path.read_text(encoding='utf-8-sig').splitlines() if v.strip()]
        if labels and labels[0]=='BACKGROUND':
            labels=labels[1:]
        if labels != CLASSES:
            raise ValueError('Base labels/order do not match this 7-class package.')
    photos={image_id:image_for(base,image_id) for image_id in train|val|test}
    digests={image_id:sha256(path) for image_id,path in photos.items()}
    training_hashes={digests[i] for i in train}
    heldout_hashes={digests[i] for i in val|test}
    if training_hashes & heldout_hashes:
        raise ValueError('Identical image bytes exist in both base training and held-out splits.')
    for image_id in photos:
        xml = base/'Annotations'/(image_id+'.xml')
        if not xml.is_file():
            raise ValueError('Missing annotation: '+str(xml))
        tree=ET.parse(str(xml)).getroot()
        for obj in tree.findall('object'):
            if obj.findtext('name') not in CLASSES:
                raise ValueError('Unexpected class in '+str(xml))
    all_hashes={sha256(p) for p in (base/'JPEGImages').iterdir() if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png')}
    original_lists={p.name:sha256(p) for p in main.glob('*.txt') if p.is_file()}
    return splits, training_hashes, heldout_hashes, all_hashes, original_lists, bool(val & test)

def build(args):
    kit=Path(args.kit).resolve()
    output=Path(args.out).resolve()
    base=Path(args.base).resolve() if args.base else None
    if output.exists():
        raise ValueError('Output already exists. Choose a NEW directory; nothing was overwritten.')
    if kit == output or kit in output.parents:
        raise ValueError('Output must be outside the source package.')
    if base and (base==output or base in output.parents or output in base.parents):
        raise ValueError('Source and output datasets must not contain one another.')
    manifest=load_json(kit/'inventory.json')
    if manifest.get('classes') != CLASSES or manifest.get('bbox_format') != 'xyxy_0based_halfopen':
        raise ValueError('Unsupported class map or coordinate format.')
    rows=manifest['images']
    ids=[safe_id(r['id']) for r in rows]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate package IDs.')
    review_map={}
    if args.review:
        review=load_json(args.review)
        if review.get('package_id')!=manifest['package_id'] or review.get('bbox_format')!=manifest['bbox_format']:
            raise ValueError('Review JSON belongs to another package or coordinate convention.')
        for r in review.get('images',[]):
            rid=r.get('id')
            if rid not in ids or rid in review_map:
                raise ValueError('Unknown/duplicate review ID.')
            if r.get('status') not in ('pending','approved','excluded'):
                raise ValueError('Invalid review status.')
            review_map[rid]=r
    elif not args.allow_draft:
        raise ValueError('Review JSON is required. --allow-draft is only for explicitly labeled exploratory training.')
    splits={'train':[],'val':[],'test':[]}
    base_snapshot={}
    train_hashes=set(); heldout_hashes=set(); base_hashes=set(); source_lists={}; val_test_overlap=False
    if base:
        if not base.is_dir():
            raise ValueError('Base dataset not found: '+str(base))
        if any(p.is_symlink() for p in base.rglob('*')):
            raise ValueError('Base dataset contains symlinks. Resolve source scope before copying.')
        splits, train_hashes, heldout_hashes, base_hashes, source_lists, val_test_overlap = inspect_base(base)
        base_snapshot={str(p.relative_to(base)):sha256(p) for p in base.rglob('*') if p.is_file()}
    # Hash decoded pixels too, so identical images with different JPEG metadata
    # cannot leak into the held-out set. Near duplicates still require review.
    base_pixels=set()
    if base:
        base_pixels={pixel_digest(p) for p in (base/'JPEGImages').iterdir()
                     if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png')}
    chosen=[]; skipped=[]; statuses=Counter(); selected_pixels=set(); selected_groups=set()
    for rec in rows:
        src=kit/rec['image']
        if src.resolve().parent != (kit/'JPEGImages').resolve() or not src.is_file():
            raise ValueError('Invalid/missing source image: '+rec['id'])
        if sha256(src)!=rec['sha256']:
            raise ValueError('Source image changed: '+rec['id'])
        rev=review_map.get(rec['id'])
        if rev and rev.get('source_sha256')!=rec['sha256']:
            raise ValueError('Stale review record: '+rec['id'])
        status=rev['status'] if rev else 'pending'
        statuses[status]+=1
        if status=='excluded':
            continue
        if status=='approved':
            if rev.get('reviewed_by') not in ('human','assistant'):
                raise ValueError('Approved review must identify reviewed_by as human or assistant.')
            objects=rev['objects']; annotation_status=rev['reviewed_by']+'_reviewed'
        elif args.allow_draft:
            objects=rev.get('objects',rec['objects']) if rev else rec['objects']
            annotation_status='publisher_labels_adapted_not_human_reviewed'
        else:
            continue
        objects_valid(objects,rec)
        digest=pixel_digest(src)
        if digest != rec.get('pixel_sha256'):
            raise ValueError('Decoded image hash differs: '+rec['id'])
        if digest in base_pixels:
            skipped.append({'id':rec['id'],'reason':'decoded_pixel_duplicate_of_base'})
            continue
        if digest in selected_pixels or rec['group_id'] in selected_groups:
            skipped.append({'id':rec['id'],'reason':'duplicate_pixel_or_filename_family_within_package'})
            continue
        if rec['sha256'] in heldout_hashes:
            skipped.append({'id':rec['id'],'reason':'identical_to_base_heldout_image'})
            continue
        if rec['sha256'] in base_hashes:
            skipped.append({'id':rec['id'],'reason':'identical_to_existing_base_image_review_labels_separately'})
            continue
        if rec['id'] in set(sum(splits.values(),[])):
            raise ValueError('Image ID conflict: '+rec['id'])
        selected_pixels.add(digest);selected_groups.add(rec['group_id'])
        chosen.append((rec,objects,annotation_status))
    if not chosen:
        raise ValueError('No eligible new images. Approve images in review/index.html, then export its JSON.')
    output.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='dofbot_public_',dir=str(output.parent)))
    dest=staging/'dataset'
    try:
        if base:
            shutil.copytree(str(base),str(dest))
            for relative,digest in base_snapshot.items():
                if sha256(dest/relative)!=digest or sha256(base/relative)!=digest:
                    raise ValueError('Base dataset changed during copying: '+relative)
        else:
            dest.mkdir()
        for folder in ('JPEGImages','Annotations','ImageSets/Main'):
            (dest/folder).mkdir(parents=True,exist_ok=True)
        counts=Counter(); object_counts=Counter(); added_records=[]
        for rec,objects,status in chosen:
            jpg=dest/'JPEGImages'/(rec['id']+'.jpg')
            xml=dest/'Annotations'/(rec['id']+'.xml')
            if jpg.exists() or xml.exists():
                raise ValueError('Output filename conflict: '+rec['id'])
            shutil.copyfile(str(kit/rec['image']),str(jpg))
            write_xml(xml,rec,objects,status)
            counts.update({o['class_name'] for o in objects})
            object_counts.update(o['class_name'] for o in objects)
            added_records.append({'id':rec['id'],'sha256':rec['sha256'],'group_id':rec['group_id'],
                                  'source':rec.get('source'),'original_split':rec.get('source_original_split'),
                                  'annotation_status':status,'objects':objects})
        train=splits['train']+[r['id'] for r,_,_ in chosen]
        main=dest/'ImageSets'/'Main'
        (main/'train.txt').write_text('\n'.join(train)+'\n',encoding='utf-8')
        # Safe compatibility alias: never put validation images into the training alias.
        (main/'trainval.txt').write_text('\n'.join(train)+'\n',encoding='utf-8')
        for name in ('val','test'):
            if not (main/(name+'.txt')).exists():
                (main/(name+'.txt')).write_text('',encoding='utf-8')
            if read_ids(main/(name+'.txt'))!=splits[name]:
                raise ValueError('Held-out split unexpectedly changed.')
        if not (dest/'labels.txt').exists():
            (dest/'labels.txt').write_text('\n'.join(CLASSES)+'\n',encoding='utf-8')
        report={
            'package_id':manifest['package_id'],'base_dataset':str(base) if base else None,
            'output_dataset':str(output),'base_split_list_hashes':source_lists,
            'base_image_counts':{k:len(v) for k,v in splits.items()},
            'added_training_images':len(chosen),'added_class_image_counts':dict(counts),
            'added_class_object_counts':dict(object_counts),
            'merged_training_images':len(train),'skipped_exact_duplicates':skipped,
            'review_states':dict(statuses),'draft_mode_requested':bool(args.allow_draft),
            'contains_unreviewed_addition_labels':any(s=='publisher_labels_adapted_not_human_reviewed' for _,_,s in chosen),
            'human_review_completed_for_additions':all(s=='human_reviewed' for _,_,s in chosen),
            'annotation_review_actor_counts':dict(Counter(s for _,_,s in chosen)),
            'validation_test_overlap_in_base':val_test_overlap,
            'independent_test_validity':'not_established',
            'near_duplicate_session_audit':'must_check_against_existing_validation_test_before_formal_evaluation',
            'formal_8_1_1_split':False,'formal_assignment_result':False,
            'split_policy':'additions go to train only; existing val/test files preserved; trainval is train-only alias',
            'added_records':added_records
        }
        (dest/'public_import_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        for source_name in ('ATTRIBUTION.txt','SOURCES.json'):
            source_path=kit/source_name
            if source_path.is_file():
                target=dest/('PUBLIC_'+source_name)
                if target.exists() and target.read_bytes()!=source_path.read_bytes():
                    raise ValueError('Existing attribution conflicts; choose a clean base.')
                shutil.copyfile(str(source_path),str(target))
        dest.rename(output)
    finally:
        shutil.rmtree(str(staging),ignore_errors=True)
    if base:
        for relative,digest in base_snapshot.items():
            if sha256(base/relative)!=digest:
                raise RuntimeError('Source dataset changed concurrently. Output exists; re-audit before using it.')
    return report

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit',default=str(Path(__file__).resolve().parents[1]))
    p.add_argument('--base',help='Existing Pascal VOC dataset; never modified')
    p.add_argument('--review',help='JSON exported by review/index.html')
    p.add_argument('--out',required=True,help='New output directory')
    p.add_argument('--allow-draft',action='store_true',help='Exploratory training only; retains unreviewed-label status')
    return p

def main():
    try:
        report=build(parser().parse_args())
        print(json.dumps({k:v for k,v in report.items() if k!='added_records'},ensure_ascii=False,indent=2))
        return 0
    except (ValueError,OSError,KeyError,ET.ParseError) as e:
        print('IMPORT FAILED: '+str(e),file=sys.stderr)
        return 1

if __name__=='__main__':
    sys.exit(main())
