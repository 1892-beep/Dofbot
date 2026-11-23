#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""윗부분이 화면 위에 잘린 병 라벨을 모두 vita500 으로 바꾼다 (라벨 규칙: 보이는 근거로만 라벨).

병 박스의 윗변이 화면 위 CUT_PX 픽셀 안이면 뚜껑·병목이 보이지 않으므로 사진으로는 뚜껑 유무를 알 수 없다.
그런 박스에 defect_cap 이 붙어 있으면 같은 모양의 vita500 라벨과 모순되어, 모델이 뚜껑 차이를 잡음으로 배운다
(2026-11-24 확인: 병목이 보이는 누운 병 10개 중 1개만 defect_cap 으로 검출). 실행 쪽 `pick_yolo.py` 의
CAP_EDGE_PX 규칙(윗변이 화면 위에 걸린 병은 판정 보류 → 정상 취급)과 같은 기준이다.

    python3 relabel_cut_bottles.py            # 바꿀 박스 목록만 출력
    python3 relabel_cut_bottles.py --apply    # 라벨·captures.csv·review 그림 갱신 (label_editor.save_scene)
"""
from __future__ import print_function
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from v2_common import load_config, load_classes, Store, scenes_of  # noqa: E402
from label_editor import read_label_boxes, save_scene  # noqa: E402

CUT_PX = 3  # pick_yolo.CAP_EDGE_PX 와 같은 값


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--apply", action="store_true")
    p.add_argument("--cut-px", type=int, default=CUT_PX)
    args = p.parse_args()
    cfg = load_config()
    store = Store(args.root or cfg["root"])
    cl = load_classes()
    names = list(cl.names11)
    ok_cls, cap_cls = names.index("vita500"), names.index("defect_cap")
    caps = store.load_captures()
    changed, kept_cap, kept_cut_ok = [], 0, 0
    for scene, info in scenes_of(store.load_plan()):
        c = caps.get(scene)
        if not c or c.get("label_status") != "ok":
            continue
        boxes = read_label_boxes(store.label(info["session"], scene), len(names))
        hit = []
        for b in boxes:
            if b[0] == cap_cls and b[2] <= args.cut_px:
                hit.append(b)
                b[0] = ok_cls
            elif b[0] == cap_cls:
                kept_cap += 1
            elif b[0] == ok_cls and b[2] <= args.cut_px:
                kept_cut_ok += 1
        if hit:
            changed.append((scene, info, boxes, hit))
    for scene, info, boxes, hit in changed:
        print("{:<10} {}  defect_cap→vita500 {}개 (윗변 y={})".format(
            scene, info["split"], len(hit), ", ".join("%.0f" % h[2] for h in hit)))
    n = sum(len(h) for _, _, _, h in changed)
    print("바꿀 박스 {}개 / 장면 {}개. 남는 defect_cap(병목 보임) {}개, 이미 vita500 인 잘린 병 {}개".format(
        n, len(changed), kept_cap, kept_cut_ok))
    if not args.apply:
        print("(--apply 로 적용)")
        return
    for scene, info, boxes, hit in changed:
        save_scene(store, cl, scene, info["session"], boxes, info, method_tag="cutrule", note="잘린 병→vita500")
    print("적용 완료: 장면 {}개".format(len(changed)))


if __name__ == "__main__":
    main()
