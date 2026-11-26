#!/usr/bin/env python3
"""Plan 80/10/10 by reviewed session/scene/source groups, without changing originals.

Existing test IDs stay held out. A proposal is never a new model's training proof.
Missing session metadata is a blocker, not permission to shuffle photographs.
"""
import argparse
import collections
import json
import random
from pathlib import Path
from common import CLASSES, DEFECT_TYPES, read_voc, dump_json
from dataset_check import load_sessions, target_counts, SPLITS


def plan(root, manifest=None, seed=2026, trials=2000):
    root = Path(root)
    ids = sorted(p.stem for p in (root/'JPEGImages').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    report = {'status': 'blocked', 'source': str(root.resolve()), 'seed': seed,
              'required_ratio': [8,1,1], 'targets': target_counts(len(ids)),
              'images': len(ids), 'errors': [], 'originals_modified': False,
              'policy': 'Keep existing test IDs held out; never split a session, related scene or augmentation source.'}
    records, _ = load_sessions(root, manifest)
    parents = {i:i for i in ids}
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen, classes, missing, totals = {}, {}, [], collections.Counter()
    for image_id in ids:
        record = records.get(image_id, {})
        if not all(record.get(k) for k in ('session_id','scene_group','reviewer')) or record.get('labels_reviewed') is not True:
            missing.append(image_id)
            continue
        _, _, objects = read_voc(root, image_id)
        classes[image_id] = set(o['name'] for o in objects if not o['difficult'])
        if not classes[image_id]:
            report['errors'].append('No usable positive label: ' + image_id)
        totals.update(classes[image_id])
        if 'defect' in classes[image_id] and (not record.get('defect_types') or any(t not in DEFECT_TYPES for t in record['defect_types'])):
            report['errors'].append('Defect types not reviewed: ' + image_id)
        for key in [('session', record['session_id']), ('scene', record['scene_group']),
                    ('source', record.get('source_image_id') or image_id)]:
            if key in seen:
                parents[find(image_id)] = find(seen[key])
            seen[key] = image_id
    if missing:
        report['errors'].append('Missing reviewed capture metadata for {} images.'.format(len(missing)))
    if report['errors']:
        report['next_action'] = 'Verify old session/scene identities and visible defect types, or collect new independently grouped sessions. No new split lists were written.'
        return report, None
    groups = collections.defaultdict(list)
    for image_id in ids:
        groups[find(image_id)].append(image_id)
    report['independent_groups'] = len(groups)
    report['additional_photos_lower_bound'] = {c:max(0,50-totals[c]) for c in CLASSES}
    if any(totals[c] < 50 for c in CLASSES):
        report['errors'].append('Fewer than 50 photos/class; capture more before freezing an official split.')
    if len(groups) < 3:
        report['errors'].append('At least three independent capture groups are required.')
    test_path = root/'ImageSets/Main/test.txt'
    frozen = set(test_path.read_text().split()) if test_path.exists() else set()
    locked = [g for g in groups.values() if frozen.intersection(g)]
    locked_count = sum(map(len, locked))
    report['existing_test_ids_preserved'] = len(frozen)
    report['locked_test_group_images'] = locked_count
    if locked_count > report['targets']['test']:
        report['errors'].append('Existing test groups exceed the 10% test budget. Do not move them into training.')
        possible_total = len(ids)
        while target_counts(possible_total)['test'] < locked_count:
            possible_total += 1
        report['additional_photos_for_locked_test_lower_bound'] = possible_total-len(ids)
        report['exact_80_10_10_total_with_current_test_count'] = locked_count*10
    if report['errors']:
        return report, None
    pending = [g for g in groups.values() if not frozen.intersection(g)]
    rng, best, best_score = random.Random(seed), None, float('inf')
    for _ in range(trials):
        order = list(pending)
        rng.shuffle(order)
        sets = {'train': [], 'val': [], 'test': [i for g in locked for i in g]}
        for group in order:
            choice = max(SPLITS, key=lambda s: report['targets'][s] - len(sets[s]))
            sets[choice].extend(group)
        counts = {s:collections.Counter(c for i in sets[s] for c in classes[i]) for s in SPLITS}
        score = sum(abs(len(sets[s])-report['targets'][s]) for s in SPLITS)
        score += 10000 * sum(counts[s][c] == 0 for s in SPLITS for c in CLASSES)
        if score < best_score:
            best, best_score = sets, score
        if score == 0:
            break
    if best_score != 0:
        report['errors'].append('No exact grouped 80/10/10 proposal found; collect whole independent sessions to fill the deficits.')
        report['best_counts'] = {s:len(best[s]) for s in SPLITS} if best else None
        return report, None
    report['status'] = 'proposal_only'
    report['actual_counts'] = {s:len(best[s]) for s in SPLITS}
    report['warning'] = 'Review this proposal and freeze data before a NEW training run. Run the full dataset audit on a separate prepared copy; current source split lists were not changed.'
    return report, {s:sorted(best[s]) for s in SPLITS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/dofbot7')
    p.add_argument('--manifest')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--trials', type=int, default=2000)
    p.add_argument('--out', required=True, help='New proposal folder; source ImageSets are never overwritten')
    a = p.parse_args()
    destination = Path(a.out)
    if destination.exists() or a.trials < 1:
        p.error('Use a new output folder and positive trials')
    report, sets = plan(a.data, a.manifest, a.seed, a.trials)
    destination.mkdir(parents=True)
    dump_json(destination/'split_plan.json', report)
    if sets:
        for split, ids in sets.items():
            (destination/(split+'.txt')).write_text('\n'.join(ids)+'\n')
        (destination/'trainval.txt').write_text('\n'.join(sorted(sets['train']+sets['val']))+'\n')
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if sets else 2)


if __name__ == '__main__':
    main()
