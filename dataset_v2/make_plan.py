#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""고정 시점 데이터셋(v2) 촬영 계획 생성.

plan_config.yaml 의 세션(조명)·격자·물체·장면 비율대로 장면을 만들어 root/plan.csv 와 root/plan_summary.md 에 쓴다.
배경·시점은 고정이므로 장면 하나가 사진 한 장이다. 물체의 칸·회전·자세·조합만 바꾼다.

    python3 make_plan.py                # plan.csv 가 이미 있으면 덮어쓰지 않는다
    python3 make_plan.py --force        # 다시 만든다 (이미 찍은 장면의 계획이 바뀔 수 있으니 촬영 전에만)
    python3 make_plan.py --config plan_config_supp.yaml --append   # 보충 세션(S31~)을 기존 계획 뒤에 보탠다
    python3 make_plan.py --config plan_config_wood.yaml --append   # 원목 보충 세션(S41~). 설정의 focus 물체가 매 장면에 든다
    python3 make_plan.py --root 폴더    # 설정의 root 대신
"""
from __future__ import print_function
import argparse
import math
import os
import random
import sys
from collections import Counter, OrderedDict

GAP = 5.0    # 이웃 물체 바닥 외형 사이 최소 간격 mm

from v2_common import load_config, load_classes, write_csv, PLAN_FIELDS, Store, scenes_of


def weighted(rng, table):
    names = list(table)
    weights = [float(table[n]) for n in names]
    x = rng.random() * sum(weights)
    for n, w in zip(names, weights):
        x -= w
        if x <= 0:
            return n
    return names[-1]


class Planner(object):
    def __init__(self, cfg, classes, rng):
        self.cfg, self.cl, self.rng = cfg, classes, rng
        self.objects = cfg["objects"]
        # 변형(variant): 같은 클래스의 실물이 여럿일 때(파랑·빨강·노랑 큐브) 물체 이름을 따로 두고 `item:` 으로 classes.yaml 의
        # 실물 이름을 가리킨다. 계획의 item 에는 변형 이름이 적히고 class11 은 가리킨 실물의 번호가 된다.
        self.item_of = dict((n, str(spec.get("item", n))) for n, spec in self.objects.items())
        missing = [n for n in self.objects if self.item_of[n] not in classes.items]
        if missing:
            sys.exit("plan_config.yaml 의 물체가 classes.yaml items 에 없음: {}".format(missing))
        self.cls_of = dict((n, classes.items[self.item_of[n]]) for n in self.objects)
        self.normal = [n for n in self.objects if self.cls_of[n] not in classes.defect_of]
        self.defect = [n for n in self.objects if self.cls_of[n] in classes.defect_of]
        # base: 불량 → 같은 품목의 정상 물체 목록(변형이 여럿이면 여럿), 정상 → 자기 자신과 같은 클래스의 변형 목록
        self.base = {}
        for d in self.defect:
            self.base[d] = [n for n in self.normal if self.cls_of[n] == classes.defect_of[self.cls_of[d]]]
            if not self.base[d]:
                sys.exit("불량 {} 의 정상 품목이 objects 에 없음".format(d))
        for n in self.normal:
            self.base[n] = [m for m in self.normal if self.cls_of[m] == self.cls_of[n]]
        # always_prob: 배경이 아닌 장면에 그 물체가 없으면 이 확률로 더한다 (혼동되는 물체를 자주 함께 찍을 때. 예: 지우개)
        self.always = dict((str(k), float(v)) for k, v in (cfg.get("always_prob") or {}).items())
        bad = [k for k in self.always if k not in self.objects]
        if bad:
            sys.exit("always_prob 의 물체가 objects 에 없음: {}".format(bad))
        # no_behind_tall: 키 큰 물체(60 mm 이상)의 바로 뒤 칸(같은 열의 먼 행)에 다른 물체를 두지 않는다.
        # 100 mm 이상(세운 비타500)이면 양옆 열의 먼 행도 비운다. 화각이 좁고 카메라가 가까워 뒤가 거의 다 가려지기 때문.
        self.no_behind_tall = bool(cfg.get("no_behind_tall", False))
        self.cells = [r + c for r in cfg["grid"]["rows"] for c in cfg["grid"]["cols"]]
        # zone: {cells: [...], items: [...]} 지정 물체는 지정 칸에만 두고 다른 물체는 그 칸을 쓰지 않는다 (P3 보강처럼 한 자리를 집중 촬영)
        zone = cfg.get("zone") or {}
        self.zone_cells = set(str(c) for c in zone.get("cells", []))
        self.zone_items = set(str(i) for i in zone.get("items", []))
        bad = [c for c in self.zone_cells if c not in self.cells] + [i for i in self.zone_items if i not in self.objects]
        if bad:
            sys.exit("zone 의 칸·물체가 grid·objects 에 없음: {}".format(bad))
        self.angles = list(cfg["angles"])
        # focus: 배경이 아닌 모든 장면에 이 목록의 물체를 하나 이상 넣는다 (보충 촬영에서 특정 품목을 매 장면에 넣을 때)
        self.focus = [f for f in cfg.get("focus", []) or []]
        bad = [f for f in self.focus if f not in self.objects]
        if bad:
            sys.exit("focus 의 물체가 objects 에 없음: {}".format(bad))

    def with_focus(self, items):
        """focus 물체가 하나도 없으면 하나를 더한다. focus_both 확률로 나머지 focus 물체 중 하나를 더 더한다
        (정상·불량 큐브가 함께 든 장면). always_prob 의 물체는 없으면 그 확률로 더한다."""
        if not items:
            return items
        # 앞에 넣는다: place() 가 자리를 못 찾으면 목록 끝에서부터 물체를 줄이므로 focus 물체는 남는다
        if self.focus:
            if not any(it in self.focus for it in items):
                items = [self.rng.choice(self.focus)] + items
            rest = [f for f in self.focus if f not in items]
            if rest and self.rng.random() < float(self.cfg.get("focus_both", 0.0)):
                items = [self.rng.choice(rest)] + items
        for name, prob in self.always.items():
            if name not in items and self.rng.random() < prob:
                items = items[:1] + [name] + items[1:]
        return items

    def same_class(self, a, b):
        return self.cls_of[a] == self.cls_of[b]

    def extras(self, used, k):
        used_cls = set(self.cls_of[u] for u in used) | set(self.cls_of[b] for u in used for b in self.base[u])
        pool = [x for x in self.objects if x not in used and self.cls_of[x] not in used_cls]
        return self.rng.sample(pool, min(k, len(pool)))

    def items_for(self, kind, arg=None):
        if kind == "single":
            return self._items_for(kind, arg)       # 단독 장면은 그 물체 하나만 (focus_both·always_prob 를 적용하지 않음)
        return self.with_focus(self._items_for(kind, arg))

    def _items_for(self, kind, arg=None):
        rng = self.rng
        if kind == "background":
            return []
        if kind == "single":
            return [arg]
        if kind == "pair":
            d = arg
            items = [rng.choice(self.base[d]), d]
            return items + self.extras(items, rng.choice([1, 2]))
        if kind == "mixed":
            defects = rng.sample(self.defect, rng.choice([1, 2]))
            bases = set(b for d in defects for b in self.base[d])
            pool = [n for n in self.normal if n not in bases]
            normals = rng.sample(pool, min(rng.choice([2, 3]), len(pool)))   # 물체 종류가 적은 보충 설정에서도 동작
            return defects + normals
        if kind == "defect_only":
            return rng.sample(self.defect, min(rng.choice([2, 3]), len(self.defect)))
        if kind == "crowded":
            k = rng.choice([5, 6])
            items = rng.sample(self.normal, min(k, len(self.normal)))
            # 같은 품목의 불량은 하나까지 더 (정상·불량이 함께 있는 장면)
            extra = [d for d in self.defect if rng.random() < 0.5]
            return (items + extra)[:k]
        raise ValueError(kind)

    @staticmethod
    def cells_behind(cell, row_names, col_names, wide=False):
        """키 큰 물체가 있는 칸의 뒤(카메라에서 더 먼 행)에 가려지는 칸들. wide 면 양옆 열까지."""
        r, c = row_names.index(cell[0]), col_names.index(cell[1:])
        cols = [c] + ([c - 1, c + 1] if wide else [])
        return set(row_names[rr] + col_names[cc] for rr in range(r + 1, len(row_names))
                   for cc in cols if 0 <= cc < len(col_names))

    def footprint(self, it, pose, cell, angle):
        """바닥에 닿는 외형 사각형 (X0, Y0, X1, Y1) mm. 회전은 축 정렬 외접 사각형으로 근사"""
        lx, ly, _lz = self.objects[it]["dims"][pose]
        a = math.radians(float(angle or 0))
        hx = (abs(lx * math.cos(a)) + abs(ly * math.sin(a))) / 2.0
        hy = (abs(lx * math.sin(a)) + abs(ly * math.cos(a))) / 2.0
        X = self.cfg["grid"]["cols"][cell[1:]]
        Y = self.cfg["grid"]["rows"][cell[0]]
        return X - hx, Y - hy, X + hx, Y + hy

    def place(self, items):
        """칸·자세·각도를 뽑는다. 바닥 외형이 겹치는 배치(누운 비타500이 옆 칸을 덮는 등)는 다시 뽑는다.
        키 큰 물체(60 mm 이상)는 가까운 A 행에서 뒤를 크게 가리므로 B·C 행을 더 자주 쓴다."""
        rng = self.rng
        near_row = list(self.cfg["grid"]["rows"])[0]           # 첫 행 = 로봇 쪽(가까운) 행
        rows_far = [c for c in self.cells if c[0] != near_row]
        row_names = list(self.cfg["grid"]["rows"])            # 가까운 행 → 먼 행
        col_names = list(self.cfg["grid"]["cols"])
        for attempt in range(600):
            if attempt and attempt % 200 == 0 and len(items) > 2:
                items = items[:-1]              # 자리가 안 나오면 물체를 하나 줄인다
            rows, taken, boxes, ok = [], set(), [], True
            shadow = set()                      # 키 큰 물체 뒤에 가려지는 칸 (no_behind_tall)
            for it in items:
                spec = self.objects[it]
                pose = weighted(rng, spec["poses"])
                mod = int(spec.get("angle_mod", {}).get(pose, 360))
                angle = "" if mod == 0 else rng.choice([a for a in self.angles if a < mod] or [0])
                tall = spec["dims"][pose][2] >= 60
                far_prob = float(self.cfg.get("tall_far_prob", 0.75))      # 키 큰 물체를 B·C 행에 둘 확률 (1.0 이면 항상)
                pool = [c for c in (rows_far if tall and rng.random() < far_prob else self.cells) if c not in taken and c not in shadow]
                if self.zone_cells:
                    # zone: 지정 물체는 지정 칸에만, 나머지 물체는 그 밖에만 (한 자리의 인식 보강)
                    pool = [c for c in pool if (c in self.zone_cells) == (it in self.zone_items)]
                if not pool:
                    ok = False
                    break
                cell = rng.choice(pool)
                fp = self.footprint(it, pose, cell, angle)
                if any(fp[0] < b[2] + GAP and b[0] < fp[2] + GAP and fp[1] < b[3] + GAP and b[1] < fp[3] + GAP for b in boxes):
                    ok = False
                    break
                if self.no_behind_tall and tall:
                    behind = self.cells_behind(cell, row_names, col_names, wide=spec["dims"][pose][2] >= 100)
                    if any(c in taken for c in behind):
                        ok = False              # 이미 놓인 물체가 이 키 큰 물체 뒤에 가려진다
                        break
                    shadow |= behind
                taken.add(cell)
                boxes.append(fp)
                notes = []
                if it in self.defect:
                    notes.append("결함면 " + weighted(rng, self.cfg["defect_face"]))
                if spec.get("note"):
                    notes.append(str(spec["note"]))
                rows.append(dict(item=it, class11=self.cls_of[it], cell=cell, angle=angle, pose=pose, note="; ".join(notes)))
            if ok:
                return rows
        sys.exit("배치를 찾지 못함: {} (격자가 좁거나 물체가 너무 많음)".format(items))

    def session(self, sess):
        mix = self.cfg["scene_mix"]
        scenes = []
        for _ in range(int(mix.get("background", 0))):
            scenes.append(("background", []))
        body = []
        singles = list(self.focus) if self.focus else list(self.objects)   # focus 가 있으면 단독 장면도 그 물체만
        self.rng.shuffle(singles)
        for it in singles[:int(mix.get("single", 0))]:
            body.append(("single", self.items_for("single", it)))
        pairs = list(self.defect)
        self.rng.shuffle(pairs)
        for d in (pairs * 3)[:int(mix.get("pair", 0))]:
            body.append(("pair", self.items_for("pair", d)))
        for kind in ("mixed", "defect_only", "crowded"):
            for _ in range(int(mix.get(kind, 0))):
                body.append((kind, self.items_for(kind)))
        self.rng.shuffle(body)
        scenes += body
        rows = []
        for i, (kind, items) in enumerate(scenes, 1):
            scene = "{}_sc{:02d}".format(sess["id"], i)
            placed = self.place(items) or [dict(item="", class11="", cell="", angle="", pose="", note="물체 없음(배경)")]
            for p in placed:
                r = dict(session=sess["id"], split=sess["split"], light=sess["light"], scene=scene, scene_type=kind)
                r.update(p)
                rows.append(r)
        return rows


def summary(rows, classes):
    out = ["# 촬영 계획 요약", ""]
    per_sess = OrderedDict()
    total = Counter()
    for r in rows:
        s = per_sess.setdefault(r["session"], dict(light=r["light"], split=r["split"], scenes=set(), boxes=Counter(), types=Counter()))
        s["scenes"].add(r["scene"])
        if r["item"]:
            s["boxes"][r["item"]] += 1
            total[int(r["class11"])] += 1          # 변형(파랑·빨강 큐브 등)은 같은 클래스로 합산
    out.append("| 세션 | 조명 | split | 장면(사진) 수 | 박스 수 |")
    out.append("|---|---|---|---|---|")
    for sid, s in per_sess.items():
        out.append("| {} | {} | {} | {} | {} |".format(sid, s["light"], s["split"], len(s["scenes"]), sum(s["boxes"].values())))
    out += ["", "## 클래스별 계획 박스 수 (전체)", "", "| ID | 클래스 | 실물 | 박스 수 |", "|---|---|---|---|"]
    for name, cid in sorted(classes.items.items(), key=lambda kv: kv[1]):
        out.append("| {} | {} | {} | {} |".format(cid, classes.names11[cid], name, total[cid]))
    scenes = {r["scene"] for r in rows}
    out += ["", "장면(사진) 합계: {}장, 박스 합계: {}개".format(len(scenes), sum(total.values()))]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--root", default=None)
    p.add_argument("--force", action="store_true", help="이미 있는 plan.csv 를 덮어쓴다")
    p.add_argument("--append", action="store_true", help="이미 있는 plan.csv 뒤에 이 설정의 세션을 보탠다 (보충 촬영용, 세션 id 가 겹치면 안 됨)")
    args = p.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    store = Store(args.root or cfg["root"])
    if os.path.exists(store.plan_path) and not (args.force or args.append):
        sys.exit("이미 있음: {}\n다시 만들려면 --force, 세션을 보태려면 --append (촬영을 시작한 뒤에는 기존 계획을 바꾸지 말 것)".format(store.plan_path))
    classes = load_classes()
    rng = random.Random(int(cfg.get("seed", 0)))
    planner = Planner(cfg, classes, rng)
    rows = []
    if args.append and os.path.exists(store.plan_path):
        rows = store.load_plan()
        have = {r["session"] for r in rows}
        dup = [s["id"] for s in cfg["sessions"] if s["id"] in have]
        if dup:
            sys.exit("이미 계획에 있는 세션: {} (보충 설정의 세션 id 를 바꾸세요)".format(dup))
        for r in rows:
            r["class11"] = "" if r["class11"] is None else r["class11"]
    for sess in cfg["sessions"]:
        rows += planner.session(sess)
    os.makedirs(store.root, exist_ok=True)
    write_csv(store.plan_path, PLAN_FIELDS, rows)
    text = summary(rows, classes)
    with open(os.path.join(store.root, "plan_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("저장:", store.plan_path)


if __name__ == "__main__":
    main()
