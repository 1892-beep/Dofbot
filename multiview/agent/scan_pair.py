#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""실행기(agent_ui.py)의 스테레오 스캔 결과와 태블릿 사진을 한 묶음으로 만든다. Python 3.6, Jetson. 팔 통신·팔 카메라는 쓰지 않는다.

실행기가 켜져 있어도 된다(태블릿은 네트워크로만 읽는다). 스캔 뒤 물체를 건드리기 전에 실행한다.
  python3 scan_pair.py <태블릿 IP>                    # 가장 최근 스캔 + 가장 최근 실행기 기록의 검출 + 지금 태블릿 사진
  python3 scan_pair.py <태블릿 IP> --stereo <폴더> --ui-log <기록>
  python3 scan_pair.py --no-tablet                    # 검출 목록과 스캔 위치만 (태블릿은 나중에 같은 폴더로: tablet_cam.py <IP> --out <폴더>)

만드는 것: multiview/runs/scan_<스캔 시각>/{stereo.json(스캔 폴더 경로), detections.json(실행기 기록의 검출), frame.jpg, frame.json}
이어서: back_view.py --pair <폴더> --save-pred → laptop/depth_probe.py <폴더> --pred depth_pred_base.npy --upright vertical → web/make_scene.py <폴더> --tag base_up
"""
from __future__ import print_function
import argparse
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VLA_RUNS = os.path.join(os.path.dirname(ROOT), "vla_agent", "runs")
LINE = re.compile(r"^\S+\s+([a-z0-9_]+?)_(\d+) .*? ([0-9.]+) 매트 \(X\s*(-?[0-9.]+), Y\s*(-?[0-9.]+)\) 높이\s*([0-9.]+)")


def detections_from_log(path):
    """실행기 기록에서 마지막 '검출 N개' 뒤의 물체 줄 → [{id, cls, mat, score, h}]. 좌표는 기록에 적힌 1 mm 단위."""
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    last = max([i for i, s in enumerate(lines) if re.search(r"검출 \d+개", s)] or [-1])
    if last < 0:
        return [], None
    out = []
    for s in lines[last + 1:]:
        m = LINE.match(s.strip())
        if not m:
            if out:
                break
            continue
        out.append({"id": "%s_%s" % (m.group(1), m.group(2)), "cls": m.group(1), "mat": [float(m.group(4)), float(m.group(5))],
                    "score": float(m.group(3)), "h": float(m.group(6))})
    return out, lines[last].split()[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ip", nargs="?", default=None)
    ap.add_argument("--stereo", default=None, help="스캔 폴더 (기본: vla_agent/runs 의 가장 최근 stereo_*)")
    ap.add_argument("--ui-log", default=None, help="실행기 기록 (기본: 가장 최근 ui_*.txt)")
    ap.add_argument("--no-tablet", action="store_true")
    a = ap.parse_args()
    st = a.stereo or (sorted(glob.glob(os.path.join(VLA_RUNS, "stereo_*"))) or [None])[-1]
    if st is None or not os.path.exists(os.path.join(st, "points_table.npy")):
        sys.exit("합친 점군(points_table.npy)이 있는 스캔 폴더가 없습니다: %s" % st)
    log = a.ui_log or (sorted(glob.glob(os.path.join(VLA_RUNS, "ui_*.txt"))) or [None])[-1]
    out = os.path.join(ROOT, "runs", "scan_" + os.path.basename(os.path.normpath(st))[len("stereo_"):])
    os.makedirs(out, exist_ok=True)
    scan = json.load(open(os.path.join(st, "scan.json")))
    json.dump({"folder": os.path.abspath(st), "time": scan.get("time"), "centers": scan.get("centers"), "yaw": scan.get("yaw")},
              open(os.path.join(out, "stereo.json"), "w"), ensure_ascii=False, indent=1)
    dets, when = detections_from_log(log) if log else ([], None)
    json.dump({"time": scan.get("time"), "source": "agent_ui 기록 %s (%s)" % (os.path.basename(log or "-"), when), "objects": dets},
              open(os.path.join(out, "detections.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("스캔 %s (%s) | 검출 %d개 (%s %s)" % (os.path.basename(st), scan.get("time"), len(dets), os.path.basename(log or "-"), when))
    for d in dets:
        print("  %-16s 매트 (X %4.0f, Y %3.0f) 높이 %.0f" % (d["id"], d["mat"][0], d["mat"][1], d["h"]))
    print("→", out)
    if a.no_tablet or not a.ip:
        print("태블릿 사진은 받지 않았습니다.")
        return 0
    return subprocess.call([sys.executable, os.path.join(ROOT, "tablet", "tablet_cam.py"), a.ip, "--out", out])


if __name__ == "__main__":
    sys.exit(main())
