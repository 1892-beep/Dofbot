# -*- coding: utf-8 -*-
"""dataset_v2 공용: 설정·계획 읽기, 저장 폴더 구조, 촬영 기록(captures.csv). Python 3.6 호환."""
import csv
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.path.dirname(HERE), "dataset_tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
from dataset_common import load_classes, read_csv, write_csv, parse_label_file  # noqa: E402

CONFIG = os.path.join(HERE, "plan_config.yaml")
PLAN_FIELDS = ["session", "split", "light", "scene", "scene_type", "item", "class11", "cell", "angle", "pose", "note"]
# captures.csv: 장면마다 한 줄. 다시 찍으면 그 줄을 바꾼다.
CAPTURE_FIELDS = ["scene", "session", "split", "light", "scene_type", "file", "label_file", "captured_at",
                  "blur", "planned_classes11", "n_boxes", "label_status", "label_method", "note"]
IMG_W, IMG_H = 640, 480


def load_config(path=CONFIG):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["root"] = os.path.expanduser(cfg.get("root", "~/dofbot_dataset/v2"))
    return cfg


def known_objects():
    """이 폴더의 모든 plan_config*.yaml 에 적힌 objects 를 합친다 (기대 박스 치수용. 같은 이름이면 plan_config.yaml 이 우선).
    보충 촬영 설정에만 있는 물체(원목큐브 변형 등)의 치수를 촬영·라벨 도구가 알 수 있게 한다. 계획 생성에는 쓰지 않는다."""
    import glob
    merged = {}
    paths = sorted(glob.glob(os.path.join(HERE, "plan_config*.yaml")), key=lambda q: (q != CONFIG, q))
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                objs = (yaml.safe_load(f) or {}).get("objects") or {}
        except Exception:
            continue
        for name, spec in objs.items():
            merged.setdefault(name, spec)
    return merged


def known_grid(cfg=None):
    """모든 plan_config*.yaml 의 grid(cols·rows)를 합친다 (plan_config.yaml 이 먼저). 보충 설정이 다른 이름의 칸
    (P3 보강의 n3a 등)을 쓰면 촬영·라벨 도구가 그 칸의 좌표도 알게 한다. 같은 이름에 다른 좌표가 있으면 오류."""
    import glob
    cols, rows = {}, {}
    paths = sorted(glob.glob(os.path.join(HERE, "plan_config*.yaml")), key=lambda q: (q != CONFIG, q))
    grids = []
    if cfg is not None:
        grids.append(cfg.get("grid") or {})
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                grids.append((yaml.safe_load(f) or {}).get("grid") or {})
        except Exception:
            continue
    for g in grids:
        for dst, key in ((cols, "cols"), (rows, "rows")):
            for k, v in (g.get(key) or {}).items():
                k = str(k)
                if k in dst and abs(dst[k] - float(v)) > 1e-6:
                    raise ValueError("격자 이름 {} 의 좌표가 설정마다 다름: {} vs {}".format(k, dst[k], v))
                dst.setdefault(k, float(v))
    return cols, rows


class Store(object):
    """데이터 폴더 구조.
      root/plan.csv                 촬영 계획 (make_plan.py)
      root/images/{session}/{scene}.jpg      원본 640x480 JPEG 95
      root/labels/{session}/{scene}.txt      YOLO 라벨 (11클래스, classes.yaml names11 순서)
      root/review/{session}/{scene}.jpg      자동 라벨 결과를 그린 확인용 그림
      root/background/{session}.jpg          세션 배경(물체 없음) 사진. 자동 라벨의 배경 비교용
      root/captures.csv             촬영 기록
    """

    def __init__(self, root):
        self.root = os.path.expanduser(root)
        self.plan_path = os.path.join(self.root, "plan.csv")
        self.captures_path = os.path.join(self.root, "captures.csv")

    def image(self, session, scene):
        return os.path.join(self.root, "images", session, scene + ".jpg")

    def label(self, session, scene):
        return os.path.join(self.root, "labels", session, scene + ".txt")

    def review(self, session, scene):
        return os.path.join(self.root, "review", session, scene + ".jpg")

    def background(self, session):
        return os.path.join(self.root, "background", session + ".jpg")

    def load_plan(self):
        if not os.path.exists(self.plan_path):
            sys.exit("계획 파일이 없습니다: {}\n먼저 make_plan.py 를 실행하세요.".format(self.plan_path))
        rows = read_csv(self.plan_path)
        for r in rows:
            r["class11"] = int(r["class11"]) if r["class11"] not in ("", None) else None
        return rows

    def load_captures(self):
        if not os.path.exists(self.captures_path):
            return {}
        return dict((r["scene"], r) for r in read_csv(self.captures_path))

    def save_capture(self, row):
        rows = self.load_captures()
        rows[row["scene"]] = dict((k, row.get(k, "")) for k in CAPTURE_FIELDS)
        ordered = [rows[k] for k in sorted(rows)]
        write_csv(self.captures_path, CAPTURE_FIELDS, ordered)

    def count_labels(self, num_classes=11):
        """labels/ 아래 모든 라벨 파일의 클래스별 박스 수와 라벨 파일 수."""
        counts = [0] * num_classes
        files = 0
        base = os.path.join(self.root, "labels")
        for dirpath, _d, names in os.walk(base):
            for n in sorted(names):
                if not n.endswith(".txt"):
                    continue
                files += 1
                boxes, _p = parse_label_file(os.path.join(dirpath, n), num_classes)
                for b in boxes:
                    counts[b[0]] += 1
        return counts, files


def scenes_of(plan):
    """plan 행 → [(scene, {session, split, light, scene_type, items: [행...]})] 계획 순서대로."""
    order, by = [], {}
    for r in plan:
        s = r["scene"]
        if s not in by:
            by[s] = dict(scene=s, session=r["session"], split=r["split"], light=r["light"],
                         scene_type=r["scene_type"], items=[])
            order.append(s)
        if r["item"]:
            by[s]["items"].append(r)
    return [(s, by[s]) for s in order]
