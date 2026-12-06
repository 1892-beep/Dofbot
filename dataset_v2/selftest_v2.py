#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dataset_v2 자체 시험 (하드웨어 불필요). 계획 생성, 합성 장면 자동 라벨, 저장·집계·내보내기.
    python3 selftest_v2.py
"""
from __future__ import print_function
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from v2_common import load_config, load_classes, Store, scenes_of  # noqa: E402
from geometry import SceneGeom  # noqa: E402
import auto_label  # noqa: E402

PASS = []


def check(name, ok, detail=""):
    PASS.append(bool(ok))
    print("{} {}{}".format("통과" if ok else "실패", name, "  " + detail if detail else ""))


def main():
    tmp = tempfile.mkdtemp(prefix="v2test_")
    try:
        cfg = load_config()
        cl = load_classes()
        r = subprocess.run([sys.executable, os.path.join(HERE, "make_plan.py"), "--root", tmp], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        check("make_plan 실행", r.returncode == 0, r.stdout.decode("utf-8", "replace")[-200:] if r.returncode else "")
        store = Store(tmp)
        plan = store.load_plan()
        scenes = scenes_of(plan)
        n_sess = len(cfg["sessions"])
        per = sum(int(v) for v in cfg["scene_mix"].values())
        check("장면 수 = 세션 x scene_mix 합", len(scenes) == n_sess * per, "{} vs {}".format(len(scenes), n_sess * per))
        cells_ok = all(len({it["cell"] for it in info["items"]}) == len(info["items"]) for _s, info in scenes)
        check("한 장면에 같은 칸 중복 없음", cells_ok)
        bgs = [s for s, i in scenes if i["scene_type"] == "background"]
        check("세션마다 배경 장면", len(bgs) == n_sess * int(cfg["scene_mix"].get("background", 0)))
        singles = [i["items"][0]["item"] for _s, i in scenes if i["scene_type"] == "single" and i["session"] == cfg["sessions"][0]["id"]]
        check("single 장면이 11종을 한 번씩", sorted(singles) == sorted(cfg["objects"]), str(len(singles)))
        r2 = subprocess.run([sys.executable, os.path.join(HERE, "make_plan.py"), "--root", tmp], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        check("--force 없이 덮어쓰지 않음", r2.returncode != 0)
        # 같은 seed 면 같은 계획
        tmp2 = tempfile.mkdtemp(prefix="v2test_")
        subprocess.run([sys.executable, os.path.join(HERE, "make_plan.py"), "--root", tmp2], stdout=subprocess.PIPE)
        same = open(os.path.join(tmp, "plan.csv"), "rb").read() == open(os.path.join(tmp2, "plan.csv"), "rb").read()
        shutil.rmtree(tmp2)
        check("같은 seed 는 같은 계획", same)

        # 원목 2차 보충 설정: 변형 물체(item:), focus, always_prob, no_behind_tall
        tmp3 = tempfile.mkdtemp(prefix="v2test_")
        r5 = subprocess.run([sys.executable, os.path.join(HERE, "make_plan.py"), "--config", os.path.join(HERE, "plan_config_wood2.yaml"),
                             "--root", tmp3], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        check("make_plan wood2 실행", r5.returncode == 0, r5.stdout.decode("utf-8", "replace")[-200:] if r5.returncode else "")
        wcfg = load_config(os.path.join(HERE, "plan_config_wood2.yaml"))
        wobj = wcfg["objects"]
        rows_n, cols_n = list(wcfg["grid"]["rows"]), list(wcfg["grid"]["cols"])
        wscenes = [(s, i) for s, i in scenes_of(Store(tmp3).load_plan()) if i["scene_type"] != "background"]
        focus = set(wcfg["focus"])
        check("wood2: 배경 아닌 장면마다 focus 물체", all(any(it["item"] in focus for it in i["items"]) for _s, i in wscenes), str(len(wscenes)))
        check("wood2: 변형 물체의 class11 은 가리킨 실물 번호",
              all(int(it["class11"]) == cl.items[wobj[it["item"]].get("item", it["item"])] for _s, i in wscenes for it in i["items"]))
        singles = [i for _s, i in wscenes if i["scene_type"] == "single"]
        check("wood2: 단독 장면은 물체 하나", all(len(i["items"]) == 1 for i in singles), str(len(singles)))
        bad = []
        for s, i in wscenes:
            for it in i["items"]:
                h = wobj[it["item"]]["dims"][it["pose"]][2]
                if h < 60:
                    continue
                r, c = rows_n.index(it["cell"][0]), cols_n.index(it["cell"][1:])
                cols = [c] + ([c - 1, c + 1] if h >= 100 else [])
                shadow = set(rows_n[rr] + cols_n[cc] for rr in range(r + 1, len(rows_n)) for cc in cols if 0 <= cc < len(cols_n))
                bad += [(s, o["item"]) for o in i["items"] if o is not it and o["cell"] in shadow]
        check("wood2: 키 큰 물체 뒤 칸에 물체 없음(no_behind_tall)", not bad, str(bad[:3]))
        shutil.rmtree(tmp3)

        geom = SceneGeom(cfg)
        inside = all(0 <= u < 640 and 0 <= v < 480 for cell in [r + c for r in cfg["grid"]["rows"] for c in cfg["grid"]["cols"]]
                     for u, v in [geom.project([(geom.cell_xy(cell)[0], geom.cell_xy(cell)[1], 0.0)])[0]])
        check("격자 칸 중심이 모두 화면 안", inside)

        # 합성 장면: 배경 + 기대 박스 자리의 색 타원 (앞 물체가 뒤를 가리는 순서로)
        rng = np.random.RandomState(1)
        bg = cv2.GaussianBlur(rng.randint(120, 200, (480, 640, 3)).astype(np.uint8), (7, 7), 0)
        cols = [(30, 30, 200), (30, 200, 30), (200, 30, 30), (200, 200, 30), (30, 200, 200), (200, 30, 200), (20, 20, 20)]
        tot = ok = nb = 0
        iou_sum = 0.0
        wrong_cls = 0
        first_sess = cfg["sessions"][0]["id"]
        for scene, info in scenes:
            if info["session"] != first_sess:
                break
            f = bg.copy()
            truth = {}
            for n, it in enumerate(sorted(info["items"], key=lambda r: -geom.cell_xy(r["cell"])[1])):
                x0, y0, x1, y1 = [int(v) for v in geom.expected_box(it["item"], it["pose"], it["cell"], it["angle"])]
                dx, dy = rng.randint(-10, 11), rng.randint(-10, 11)
                cx, cy, w, h = (x0 + x1) // 2 + dx, (y0 + y1) // 2 + dy, x1 - x0, y1 - y0
                cv2.ellipse(f, (cx, cy), (max(2, w // 2), max(2, h // 2)), 0, 0, 360, cols[n % len(cols)], -1)
                truth[it["cell"]] = (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2)
            if info["scene_type"] == "background":
                cv2.imwrite(store.background(info["session"]) if os.makedirs(os.path.dirname(store.background(info["session"])), exist_ok=True) is None else "", bg)
            res = auto_label.label_scene(f, info["items"], geom, cl, bg=bg)
            if info["items"]:
                tot += 1
                ok += res["status"] == "ok"
                for m in res["matches"]:
                    nb += 1
                    iou_sum += auto_label.iou(m["box"], truth[m["item"]["cell"]])
                    if int(m["item"]["class11"]) != cl.items[m["item"]["item"]]:
                        wrong_cls += 1
            os.makedirs(os.path.dirname(store.image(info["session"], scene)), exist_ok=True)
            cv2.imwrite(store.image(info["session"], scene), f)
        check("합성 장면 자동 라벨 ok 비율 ≥ 60% (나머지는 앞 물체가 가려 review)", ok >= 0.6 * tot, "{}/{}".format(ok, tot))
        check("짝지은 박스 평균 IoU ≥ 0.8", nb and iou_sum / nb >= 0.8, "{:.2f}".format(iou_sum / max(1, nb)))
        check("라벨 클래스는 계획과 같음", wrong_cls == 0)

        # 저장된 이미지 일괄 라벨 (CLI) → captures.csv, labels/, review/
        r3 = subprocess.run([sys.executable, os.path.join(HERE, "auto_label.py"), "--root", tmp, "--session", first_sess],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out3 = r3.stdout.decode("utf-8", "replace")
        check("auto_label.py 일괄 실행", r3.returncode == 0 and "완료" in out3, out3[-120:].strip() if r3.returncode else out3.strip().splitlines()[-1])
        caps = store.load_captures()
        counts, files = store.count_labels()
        n_first = sum(1 for _s, i in scenes if i["session"] == first_sess)
        check("captures.csv 와 라벨 파일 수", len(caps) == n_first and files == n_first, "{} / {}".format(len(caps), files))
        check("클래스별 박스 집계가 0 이 아님", sum(counts) > 0, str(counts))
        empty_bg = open(store.label(first_sess, bgs[0]), encoding="utf-8").read().strip() == ""
        check("배경 장면 라벨은 비어 있음", empty_bg)
        ok_scene = next((s for s, c in caps.items() if c["label_status"] == "ok" and int(c["n_boxes"]) > 0), None)
        check("review 그림 저장", ok_scene is not None and os.path.exists(store.review(first_sess, ok_scene)))

        r4 = subprocess.run([sys.executable, os.path.join(HERE, "export_dataset.py"), "--root", tmp, "--copy"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out4 = r4.stdout.decode("utf-8", "replace")
        d7 = os.path.join(tmp, "dataset7")
        n_img = len(os.listdir(os.path.join(d7, "images", "train"))) if os.path.isdir(os.path.join(d7, "images", "train")) else 0
        n_ok = sum(1 for c in caps.values() if c["label_status"] == "ok")
        check("export_dataset: ok 장면만 train 에", r4.returncode == 0 and n_img == n_ok, "{} vs ok {}  {}".format(n_img, n_ok, out4[-100:].strip()))
        lbl7 = [l.split()[0] for l in open(os.path.join(d7, "labels", "train", ok_scene + ".txt")).read().splitlines()]
        check("dataset7 라벨은 0~6", all(0 <= int(x) <= 6 for x in lbl7), str(lbl7))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("결과: {}/{} 통과".format(sum(PASS), len(PASS)))
    sys.exit(0 if all(PASS) else 1)


if __name__ == "__main__":
    main()
