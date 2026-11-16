# -*- coding: utf-8 -*-
"""데이터셋 도구 공용 함수. 순수 Python + PyYAML만 쓴다(Jetson Python 3.6, PC, Colab 공용)."""
import csv
import os
import re
import shutil
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CLASSES = os.path.join(HERE, "classes.yaml")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
SPLITS = ("train", "val", "test")
SESSION_RE = re.compile(r"^(S\d+)_")

# raw/metadata.csv 열 (collect.py가 쓰고 check_labels.py가 읽는다)
#   servo1~6: 촬영 직전 읽은 실제 서보 각도, target1~6: 명령한 각도(jitter 포함)
#   joint_spread_raw: 촬영 직전 여러 번 읽은 raw 값의 최대 흔들림 폭(떨림 감시)
#   classes11: 그 장면에 배치된 11클래스 ID (공백으로 구분)
METADATA_FIELDS = (["file", "folder", "session", "split", "background", "light", "scene",
                    "scene_type", "pose_idx", "pose_name"]
                   + ["servo{}".format(j) for j in range(1, 7)]
                   + ["target{}".format(j) for j in range(1, 7)]
                   + ["joint_spread_raw", "blur", "blurry", "attempts", "captured_at",
                      "classes11", "mode"])


class Classes(object):
    """classes.yaml 내용. 읽을 때 앞뒤가 맞는지 검사한다."""

    def __init__(self, data, path):
        self.path = path
        self.names11 = list(data["names11"])
        self.names7 = list(data["names7"])
        self.items = {str(k): int(v) for k, v in data["items"].items()}
        self.map11to7 = [int(v) for v in data["map11to7"]]
        self.defect_of = {int(k): int(v) for k, v in (data.get("defect_of") or {}).items()}
        problems = []
        if len(self.names11) != 11:
            problems.append("names11은 11개여야 함 ({}개)".format(len(self.names11)))
        if len(self.map11to7) != len(self.names11):
            problems.append("map11to7 길이가 names11과 다름")
        if any(not 0 <= v < len(self.names7) for v in self.map11to7):
            problems.append("map11to7에 names7 범위 밖 ID가 있음")
        if sorted(self.items.values()) != list(range(len(self.names11))):
            problems.append("items가 11클래스 ID를 하나씩 모두 덮지 않음")
        for d, n in self.defect_of.items():
            if not (0 <= d < len(self.names11) and 0 <= n < len(self.names11)):
                problems.append("defect_of에 범위 밖 ID: {}: {}".format(d, n))
        if problems:
            raise ValueError("{} 오류: {}".format(path, "; ".join(problems)))

    def name11(self, cid):
        return self.names11[cid] if 0 <= cid < len(self.names11) else "?{}".format(cid)


def load_classes(path=None):
    path = path or DEFAULT_CLASSES
    with open(path, encoding="utf-8") as f:
        return Classes(yaml.safe_load(f), path)


def session_of(filename):
    """파일명 맨 앞의 세션 ID(S01 등). 없으면 None."""
    m = SESSION_RE.match(os.path.basename(filename))
    return m.group(1) if m else None


def parse_label_file(path, num_classes):
    """YOLO 라벨 파일을 읽는다.

    돌려주는 값: (boxes, problems)
      boxes    = [(cls, cx, cy, w, h, 줄번호)]  올바른 줄만
      problems = [(줄번호, 코드, 설명)]          잘못된 줄
    """
    boxes, problems = [], []
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    for no, line in enumerate(lines, 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            problems.append((no, "BAD_LINE", "값이 5개가 아님: {!r}".format(line)))
            continue
        try:
            cls = int(parts[0])
            vals = [float(p) for p in parts[1:]]
        except ValueError:
            problems.append((no, "BAD_LINE", "숫자가 아님: {!r}".format(line)))
            continue
        if not 0 <= cls < num_classes:
            problems.append((no, "BAD_ID", "클래스 ID {}가 0~{} 밖".format(cls, num_classes - 1)))
            continue
        if any(not 0.0 <= v <= 1.0 for v in vals):
            problems.append((no, "OUT_OF_RANGE", "좌표가 0~1 밖: {!r}".format(line)))
            continue
        if vals[2] <= 0 or vals[3] <= 0:
            problems.append((no, "ZERO_SIZE", "폭이나 높이가 0: {!r}".format(line)))
            continue
        boxes.append((cls, vals[0], vals[1], vals[2], vals[3], no))
    return boxes, problems


def index_files(root, exts):
    """root 아래(하위 폴더 포함)의 파일을 확장자 없는 이름으로 찾는다.

    돌려주는 값: ({이름: 경로}, {이름: [겹치는 경로들]})
    """
    found, dups = {}, {}
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in exts:
                continue
            path = os.path.join(dirpath, name)
            if stem in found:
                dups.setdefault(stem, [found[stem]]).append(path)
            else:
                found[stem] = path
    return found, dups


_link_warned = [False]


def place_file(src, dst, link):
    """src를 dst에 복사하거나 상대 경로 심볼릭 링크로 둔다. 실제로 쓴 방식을 돌려준다.

    링크를 만들 수 없으면(Windows 권한 등) 복사로 대신하고 한 번 알린다.
    """
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if link:
        target = os.path.relpath(os.path.abspath(src), os.path.dirname(os.path.abspath(dst)))
        try:
            os.symlink(target, dst)
            return "link"
        except (OSError, NotImplementedError) as exc:
            if not _link_warned[0]:
                print("알림: 심볼릭 링크를 만들 수 없어 복사로 대신함 ({})".format(exc), file=sys.stderr)
                _link_warned[0] = True
    shutil.copy2(src, dst)
    return "copy"


def require_empty_dir(path):
    """출력 폴더가 비어 있어야 한다. 기존 결과를 덮어쓰지 않기 위해서다."""
    if os.path.exists(path) and os.listdir(path):
        sys.exit("출력 폴더가 비어 있지 않음: {}\n기존 결과를 지우거나 다른 --out을 지정하세요.".format(path))
    os.makedirs(path, exist_ok=True)


def write_data_yaml(path, names, comment):
    """Ultralytics data.yaml. path 키는 두지 않는다: 이 파일이 있는 폴더를 기준으로 경로를 찾는다."""
    lines = ["# " + c for c in comment.splitlines()]
    lines += ["# Colab 등에서 경로를 못 찾으면 맨 위에 'path: <이 폴더의 절대 경로>'를 추가하세요.",
              "train: images/train", "val: images/val", "test: images/test",
              "nc: {}".format(len(names)), "names:"]
    lines += ["  {}: {}".format(i, n) for i, n in enumerate(names)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def read_data_yaml_names(path):
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return list(names or [])


def write_csv(path, fieldnames, rows):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    # utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않게
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def display_width(text):
    """터미널 표시 폭(한글 등 전각 문자는 2칸)."""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def pad(text, width):
    return text + " " * max(0, width - display_width(text))
