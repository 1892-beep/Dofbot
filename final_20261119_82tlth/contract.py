"""김건우·이혜성 DOFBOT 공통 계약. 장치와 네트워크는 열지 않는다."""
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KIT = Path.home() / 'dofbot_workspaces/pickkit_krUJ6SMH/DOFBOT_PickKit'
DEMO = Path.home() / 'src/demo'
CLASSES = ('battery', 'wood_cube', 'eraser', 'vita500', 'pingpong_ball', 'paper_cup', 'defect')
# 11클래스 모델 (dataset_v2, 불량 5종을 따로 둠). 0~5 는 CLASSES 와 같고 6~10 이 불량. dataset_tools/classes.yaml 의 names11 과 같은 순서
CLASSES11 = ('battery', 'wood_cube', 'eraser', 'vita500', 'pingpong_ball', 'paper_cup',
             'defect_cap', 'defect_label', 'defect_dent', 'defect_stain', 'defect_crush')
DEFECT_BASE = {'defect_cap':'vita500', 'defect_label':'vita500', 'defect_dent':'pingpong_ball',
               'defect_stain':'wood_cube', 'defect_crush':'paper_cup'}      # 불량 → 같은 품목의 정상 클래스 (집기 방식 공유)
MODEL_CLASS_SETS = (CLASSES, CLASSES11)                                     # vision.py 가 받는 모델 클래스표

def base_class(name):
    """7/11클래스 이름 → 집기 방식을 정하는 정상 품목 이름 ('defect' 는 품목을 모르므로 그대로)"""
    return DEFECT_BASE.get(name, name)
SUBTYPES = {'bottle_no_cap':'vita500', 'bottle_label_damaged':'vita500',
            'ball_dented':'pingpong_ball', 'cup_crushed':'paper_cup'}
CLOSE = dict(zip(CLASSES[:6], (168,139,168,150,122,180)))
BINS = ('left','center','right')
DEFAULT_BIN = {c: ('right' if c in ('vita500','paper_cup') else 'left') for c in CLOSE}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=str(path.parent), suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, str(path))
    finally:
        if os.path.exists(name):
            os.unlink(name)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False,
                                     separators=(',',':')).encode()).hexdigest()

def filehash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1048576), b''):
            h.update(part)
    return h.hexdigest()

def finite_vector(a, n):
    return isinstance(a, (list,tuple)) and len(a)==n and all(type(x) in (int,float) and math.isfinite(x) for x in a)

def validate_boxes(objects, size, reviewed=False):
    w,h=size
    require(type(objects) is list and w>0 and h>0,'사진 크기 또는 박스 목록 오류')
    seen=set()
    for o in objects:
        label,sub,box=o['class'],o.get('subtype') or '',o['box']
        require(label in CLASSES and finite_vector(box,4),'클래스 또는 박스 오류')
        require(0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h,'이미지 경계 밖 박스')
        require(tuple(box) not in seen,'동일한 물체에 중복 박스')
        seen.add(tuple(box))
        require((label=='defect' and (sub in SUBTYPES or (not reviewed and not sub))) or
                (label!='defect' and not sub),'불량 세부 유형을 확인하세요')
    return objects

def family(label, subtype):
    if label=='defect':
        require(subtype in SUBTYPES,'불량 외관을 재관찰해 병·공·컵 유형을 확인하세요.')
        return SUBTYPES[subtype]
    require(label in CLOSE and not subtype,'정상 물체 클래스 오류')
    return label
