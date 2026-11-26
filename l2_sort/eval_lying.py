# -*- coding: utf-8 -*-
"""보관 사진으로 누운 병 판정 채점: plan.csv 의 pose(세움/누움)를 정답으로, 라벨 박스(클래스 3·6·7)마다 lying.find 를 돌린다.
한 장면에 선 병과 누운 병이 섞이면 건너뛴다. 쓰기: python3 eval_lying.py [장면 이름 일부] [-v]
plan.csv 의 자세가 사진과 다른 장면이 있다(S21_sc03·sc10·sc15·sc19, S22_sc24, S23_sc13 은 눈으로 확인한 결과 반대) -> 어긋난 것은 사진으로 확인한다."""
from __future__ import print_function
import csv, os, sys, collections
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sort_core as C
import lying

ROOT = os.path.expanduser('~/dofbot_dataset/v2')
BOT = ('3', '6', '7')
P = C.load_pick()
cfg = C.load_config()
C.apply_config(cfg)
lcfg = dict(lying.DEFAULT)
lcfg.update({k: v for k, v in (cfg.get('lying') or {}).items() if not k.startswith('_')})
mapper = P._mapper()

plan = list(csv.DictReader(open(os.path.join(ROOT, 'plan.csv'), encoding='utf-8-sig')))
pose = collections.defaultdict(set)
for r in plan:
    if r['class11'] in BOT:
        pose[r['scene']].add(r['pose'])
caps = list(csv.DictReader(open(os.path.join(ROOT, 'captures.csv'), encoding='utf-8-sig')))
only = ([a for a in sys.argv[1:] if not a.startswith('-')] or [None])[0]
stat = collections.Counter()
rows = []
for r in caps:
    sc = r['scene']
    if only and only not in sc:
        continue
    ps = pose.get(sc)
    if not ps or len(ps) != 1 or not os.path.exists(os.path.join(ROOT, r['label_file'])):
        continue
    truth = list(ps)[0]
    img = cv2.imread(os.path.join(ROOT, r['file']))
    for L in open(os.path.join(ROOT, r['label_file'])):
        c, x, y, w, h = L.split()
        if c not in BOT:
            continue
        x, y, w, h = [float(v) for v in (x, y, w, h)]
        box = [(x - w / 2) * 640, (y - h / 2) * 480, (x + w / 2) * 640, (y + h / 2) * 480]
        dbg = {}
        got = lying.find(img, box, mapper, lcfg, dbg)
        judged = '누움' if got else '세움'
        stat[(truth, judged)] += 1
        rows.append((sc, c, truth, judged, dbg))
for k in sorted(stat):
    print('정답 %s -> 판정 %s: %d' % (k[0], k[1], stat[k]))
print('선 병을 누움으로 (위험):', [(s, c, d.get('length'), d.get('width'), d.get('rho')) for s, c, t, j, d in rows if t == '세움' and j == '누움'])
if '-v' in sys.argv:
    for s, c, t, j, d in rows:
        print(s, c, t, j, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()})
