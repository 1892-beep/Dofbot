# -*- coding: utf-8 -*-
"""칸 P1~P6 집기 정확도 시험 - 칸마다 물체 하나를 두고 "Pn 물체를 왼쪽/오른쪽에" 를 차례로 실행해 검출 좌표·칸 중심 오차·집기 결과를 표로 남긴다

agent.py 의 Agent 를 그대로 쓴다(관측 → 규칙 파서 계획 → 검증 → 구동 → 확인). LLM 은 부르지 않는다.
기본 실행은 가짜 팔(카메라·모델은 실제)이라 검출 좌표와 오차만 나온다. --execute 가 있어야 실제로 집고, 시작할 때 y 를 입력해야 한다.
상자는 P1 부터 왼쪽·오른쪽을 번갈아 쓴다(--box left|right 로 한쪽만). 칸에 물체가 없으면 그 칸은 건너뛴다.

실행
  cd ~/src/vla_agent
  python3 cell_test.py                       # 검출만 (가짜 팔)
  python3 cell_test.py --execute             # 실제 팔
  python3 cell_test.py --cells P1,P4         # 고른 칸만
  python3 cell_test.py --sim --scene battery:-67:190,eraser:0:190,wood_cube:67:190,pingpong_ball:-67:250,vita500:0:250,paper_cup:67:250
결과: runs/cell_test_<시각>_<mode>.csv (칸, 칸 중심, id, 검출 좌표, 오차 dX dY, 결과, 집게 각도, 확인, 이유)
"""
from __future__ import print_function
import argparse
import csv
import os
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "l2_sort_v2"))
sys.path.insert(0, os.path.join(HERE, "..", "calib", "homography"))

import agent as A
import sort_core as C

RUNS = os.path.join(HERE, "runs")


def cell_center(cfg, name):
    x0, y0, x1, y1 = cfg["cells"][name]
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def run_cells(ag, cfg, cells, boxes, stereo):
    rows = []
    for k, name in enumerate(cells):
        box = boxes[k % len(boxes)]
        cx, cy = cell_center(cfg, name)
        cmd = "%s 물체를 %s에" % (name, "왼쪽" if box == "left" else "오른쪽")
        rec = ag.run_command(cmd, stereo)
        objs = [o for o in (rec.get("objects") or []) if (o.get("cell") or "").upper() == name]
        res = [r for r in (rec.get("result") or []) if r.get("id")]
        row = dict(cell=name, cx=cx, cy=cy, id="-", cls="-", X="", Y="", dX="", dY="", result="없음" if not objs else "계획 없음",
                   grip="", still="", why="; ".join(rec.get("errors") or []) or (rec.get("sentence") or ""))
        if objs:
            o = objs[0]
            row.update(id=o["id"], cls=o["class"], X=o["mat"][0], Y=o["mat"][1], dX=round(o["mat"][0] - cx, 1), dY=round(o["mat"][1] - cy, 1))
            if len(objs) > 1:
                row["why"] = "칸에 %d개: %s" % (len(objs), ", ".join(x["id"] for x in objs))
        if res:
            r = res[0]
            row.update(result=r.get("result"), grip=r.get("grip_deg", ""), still="남아 있음" if r.get("still_there") else ("비었음" if "still_there" in r else ""),
                       why=r.get("why") or row["why"])
            if r.get("mat"):
                row.update(X=r["mat"][0], Y=r["mat"][1], dX=round(r["mat"][0] - cx, 1), dY=round(r["mat"][1] - cy, 1))
        rows.append(row)
        print_rows([row])
        if ag.stop.is_set() or any("정지" in e or "중단" in e for e in rec.get("errors") or []):
            print("정지·중단으로 시험을 끝냅니다")
            break
    return rows


def print_rows(rows):
    print("%-4s %-12s %-14s %-12s %-14s %-12s %-6s %-5s %-8s %s" % ("칸", "칸 중심", "id", "품목", "검출 (X, Y)", "오차 (dX, dY)", "결과", "집게", "확인", "비고"))
    for r in rows:
        xy = "(%s, %s)" % (r["X"], r["Y"]) if r["X"] != "" else "-"
        d = "(%s, %s)" % (r["dX"], r["dY"]) if r["dX"] != "" else "-"
        print("%-4s (%4.0f, %4.0f)   %-14s %-12s %-14s %-12s %-6s %-5s %-8s %s" % (r["cell"], r["cx"], r["cy"], r["id"], r["cls"], xy, d, r["result"], r["grip"], r["still"], r["why"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--execute", action="store_true", help="실제 팔을 움직인다 (없으면 가짜 팔)")
    p.add_argument("--sim", action="store_true", help="가상 장면 + 가짜 팔")
    p.add_argument("--cells", default=None, help="시험할 칸 (쉼표). 기본 P1~P6 전부")
    p.add_argument("--box", default=None, choices=["left", "right"], help="상자를 한쪽만 쓴다 (기본 번갈아)")
    p.add_argument("--stereo", action="store_true")
    p.add_argument("--speed", type=float, default=30.0)
    p.add_argument("--model", default=None)
    p.add_argument("--camera", default="/dev/video0")
    p.add_argument("--config", default=A.CONFIG_PATH)
    p.add_argument("--scene", default=None, help="--sim 장면: 이름:X:Y 를 쉼표로")
    p.add_argument("--sim-fast", type=float, default=4.0)
    a = p.parse_args(argv)

    cfg = A.load_config(a.config)
    cfg["llm"]["backend"] = "rules"
    known = sorted(k for k, v in cfg["cells"].items() if isinstance(v, (list, tuple)) and len(v) == 4)
    cells = [c.strip().upper() for c in a.cells.split(",")] if a.cells else known
    cells = [c for c in cells if c in known]
    boxes = [a.box] if a.box else ["left", "right"]
    mode = "execute" if a.execute else ("sim" if a.sim else "dry")
    C.load_pick(real_arm=a.execute)
    C.apply_config(cfg)
    world = None
    if a.sim:
        import sim_world
        if a.scene:
            sc = []
            for tok in a.scene.split(","):
                f = tok.split(":")
                sc.append([f[0], float(f[1]), float(f[2])] if len(f) >= 3 else f[0])
            cfg = dict(cfg, sim=dict(cfg["sim"], scene=sc))
        world = sim_world.SimWorld(cfg)
        camera, make_detector = world, (lambda: sim_world.SimDetector(world))
    else:
        from camera_view import Camera
        camera = Camera(a.camera)
        camera.start()
        model = a.model or C.default_model()
        make_detector = lambda: C.YoloDetector(model)
        print("모델: %s" % model)
    ag = A.Agent(cfg, mode, camera, make_detector, speed=a.speed, tscale=a.sim_fast, world=world)
    signal.signal(signal.SIGINT, lambda s, f: (print("\n정지 요청 (Ctrl+C)"), ag.stop.set()))
    rows = []
    try:
        ag.start()
        if a.execute:
            ans = input("칸 %s 에 물체를 두고 팔 아래를 비웠습니까? 실제로 움직입니다. (y/N) " % ",".join(cells))
            if ans.strip().lower() != "y":
                print("취소")
                return 1
        rows = run_cells(ag, cfg, cells, boxes, True if a.stereo else False)
    finally:
        ag.close()
        if hasattr(camera, "shutdown"):
            camera.shutdown()
        if rows:
            os.makedirs(RUNS, exist_ok=True)
            path = os.path.join(RUNS, time.strftime("cell_test_%Y%m%d_%H%M%S_") + mode + ".csv")
            with open(path, "w", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["cell", "cx", "cy", "id", "cls", "X", "Y", "dX", "dY", "result", "grip", "still", "why"])
                w.writeheader()
                w.writerows(rows)
            print("\n== 결과 ==")
            print_rows(rows)
            print("저장: %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
