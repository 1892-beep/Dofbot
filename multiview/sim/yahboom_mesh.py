# -*- coding: utf-8 -*-
"""Yahboom DOFBOT CAD 형상(dofbot_info 의 URDF·STL)을 실측 치수 모델에 입힌다 (2026-12-18, 하드웨어 없음, 실물 미시험, 대회 이후 개인 시험 항목).

    python3 multiview/sim/yahboom_mesh.py [--src ~/dofbot_data/yahboom_model/dofbot_info] [--out ~/dofbot_data/yahboom_model/mj] [--web ~/dofbot_data/web]

원본: Yahboom 이 나눠 주는 Jetson-dofbot-Code.zip 의 dofbot_ws/src/dofbot_info (urdf/dofbot.urdf, meshes/*.STL).
  저장소에는 넣지 않는다 (라이선스 표기가 없는 제조사 파일). 이 스크립트가 만드는 파일도 저장소 밖(--out, --web)에 둔다.
  파일 해시는 SHA256 과 대조한다 (URDF·link5 는 demo/wood_cube_lift20_cad_preview.json 에 적힌 값과 같다).

하는 일
  1. STL(링크마다 1.9만~9.4만 삼각형)을 읽어 꼭짓점을 잇고, 떨어진 부품(연결 성분)으로 나눈다.
  2. URDF 링크 좌표 → 실측 모델(sim/dofbot_measured.xml) 몸체 좌표. 두 모델 모두 몸체 원점이 관절 축에 있어 회전만 맞춘다.
     URDF 관절의 rpy 는 90° 배수로 반올림한다 (CAD 조립 오차로 보이는 0.62°·0.48° 를 버린다). 링크 길이·어깨 높이·끝점은 실측 모델 값 그대로다
     (형상은 관절 축에 붙어 따라간다: 위팔·아래팔 82.85 → 83.0 mm 차이 0.15 mm 는 그대로 둔다).
  3. 그리퍼(link5): CAD 는 집게 턱·평행 막대·기어 막대가 열린 자세로 한 덩어리다. 그 자세의 열림은 턱 사이 41 mm, 끝은 4번 축에서 161 mm 로
     실측(열림 최대 70 mm, 끝 189 mm)과 맞지 않아 턱·막대 8개 부품은 쓰지 않는다. 손목 판·서보·혼만 쓰고 손가락·패드는 실측 모델의 도형 그대로 둔다.
  4. 겉모습: 격자(--cell mm)로 꼭짓점을 묶어 삼각형을 줄인다 → MuJoCo 용 STL(몸체 좌표, m) 과 뷰어용 arm_mesh.json(0.01 mm 정수, base64).
  5. 충돌: 부품마다 볼록 껍질 (대각선 --min-part mm 미만인 나사 따위는 뺀다). 오목한 ㄷ자 브래킷은 속이 채워진다.
  6. dofbot_measured.xml 의 베이스~그리퍼 몸체 도형(상자·원기둥)을 위 형상으로 바꾼 dofbot_yahboom.xml 을 쓴다. 관절·구동기·손가락·패드·상자는 그대로.
     sim/mj_play.py 는 이 파일이 있으면 이것으로 돈다.
  7. 단순 도형 모델과 CAD 형상의 차이를 잰다 (CAD 꼭짓점이 도형 밖으로 얼마나 나가는지). 기구학 검사(map/play_plan.py)는 여전히 단순 도형을 쓴다.
팔·카메라를 쓰지 않는다.
"""
from __future__ import print_function
import argparse
import base64
import hashlib
import json
import math
import os
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
MEASURED = os.path.join(HERE, "dofbot_measured.xml")
DATA = os.path.expanduser("~/dofbot_data")
SHA256 = {"urdf/dofbot.urdf": "884d1786d46f88f78d03c9604a95377ce99c1882b1b1404552f7e274aec2cf3c",
          "meshes/link5.STL": "4804c51a316ca25f2e4ac79a9e89ea80b67e615107afe087e83fd651bcb3c258"}
LINKS = (("base", "base_link"), ("link1", "link1"), ("link2", "link2"), ("link3", "link3"), ("link4", "link4"), ("link5", "link5"))
W_BASE = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # URDF 베이스 → 로봇 좌표: URDF +y 가 정면(+x), 판은 -y 로 길다
HAND_X_MAX = 25.0        # link5: 부품이 가로로 이보다 멀리 나가면 턱·막대로 본다 (손목 판은 ±23.5 mm)
KEEP = {"base": ("riser",), "link5": 1}   # 단순 도형 가운데 남길 것: 베이스 받침(실측 10 mm 올림), 그리퍼 몸체의 둘째 도형(손가락이 미끄러지는 가로대)


def load_stl(path):
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    if len(b) != 84 + 50 * n:
        raise SystemExit("이진 STL 이 아니다: %s" % path)
    a = np.frombuffer(b[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].astype(float) * 1000.0                                   # mm


def weld(tri, tol=0.01):
    p = tri.reshape(-1, 3)
    u, inv = np.unique(np.round(p / tol).astype(np.int64), axis=0, return_inverse=True)
    V = np.zeros((len(u), 3))
    np.add.at(V, inv, p)
    return V / np.bincount(inv)[:, None], inv.reshape(-1, 3)


def components(F, nv):
    par = list(range(nv))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for a, b, c in F.tolist():
        ra, rb, rc = find(a), find(b), find(c)
        m = min(ra, rb, rc)
        par[ra] = par[rb] = par[rc] = m
    root = np.array([find(i) for i in range(nv)])
    return np.unique(root, return_inverse=True)[1]


def cluster(V, F, cell):
    """격자로 꼭짓점을 묶어 삼각형 줄이기. 한 칸에 든 꼭짓점은 평균 자리 하나가 된다."""
    key, inv = np.unique(np.floor(V / cell).astype(np.int64), axis=0, return_inverse=True)
    P = np.zeros((len(key), 3))
    np.add.at(P, inv, V)
    P /= np.bincount(inv)[:, None]
    G = inv[F]
    G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])]
    G = G[np.unique(np.sort(G, axis=1), axis=0, return_index=True)[1]]
    used, back = np.unique(G, return_inverse=True)
    return P[used], back.reshape(-1, 3)


def snap90(rpy):
    return [round(v / (math.pi / 2.0)) * (math.pi / 2.0) for v in rpy]


def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz.dot(Ry).dot(Rx)


def urdf_frames(path):
    """링크 이름 → (URDF 베이스 기준 회전 3x3, 버린 rpy 오차 도, 색). 관절 각 0 (팔을 세운 자세)."""
    root = ET.parse(path).getroot()
    color = {}
    for l in root.findall("link"):
        c = l.find("visual/material/color")
        color[l.get("name")] = [int(round(255 * float(v))) for v in c.get("rgba").split()[:3]]
    R = {"base_link": np.eye(3)}
    drop = {}
    for j in root.findall("joint"):
        rpy = [float(v) for v in j.find("origin").get("rpy").split()]
        s = snap90(rpy)
        drop[j.find("child").get("link")] = max(abs(math.degrees(a - b)) for a, b in zip(rpy, s))
        R[j.find("child").get("link")] = R[j.find("parent").get("link")].dot(rpy_mat(*s))
    return R, drop, color


def sdf_prims(P, geoms):
    """점(몸체 좌표 mm)에서 단순 도형 묶음까지의 부호 거리 (밖 +). geoms: MJCF geom 요소 목록"""
    best = np.full(len(P), 1e9)
    for g in geoms:
        s = [1000.0 * float(v) for v in g.get("size").split()]
        q = P - np.array([1000.0 * float(v) for v in g.get("pos", "0 0 0").split()])
        t = g.get("type", "sphere")
        if g.get("euler"):
            e = [float(v) for v in g.get("euler").split()]
            if [round(v) for v in e] != [90, 0, 0]:
                raise SystemExit("모르는 euler: %s" % g.get("euler"))
            q = np.stack([q[:, 0], q[:, 2], -q[:, 1]], 1)                    # Rx(90) 의 역: 도형 z 축이 몸체 -y
        if t == "box":
            d = np.abs(q) - np.array(s)
            v = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
        elif t == "cylinder":
            d = np.stack([np.hypot(q[:, 0], q[:, 1]) - s[0], np.abs(q[:, 2]) - s[1]], 1)
            v = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0)
        else:
            continue
        best = np.minimum(best, v)
    return best


def holes(Vb, Fk):
    """납작한 부품(두께 방향 = 몸체 x)의 둥근 구멍들 [(y, z, r)]: 옆벽 삼각형을 이어진 묶음으로 나눠 원에 맞는 것만 고른다."""
    T = Vb[Fk]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    wall = Fk[np.abs(n[:, 0]) < 0.2]
    idx, W = np.unique(wall, return_inverse=True)
    g = components(W.reshape(-1, 3), len(idx))
    out = []
    for j in range(g.max() + 1):
        Q = Vb[idx[g == j]][:, 1:]
        c = (Q.max(0) + Q.min(0)) / 2.0
        r = np.hypot(*(Q - c).T)
        if len(Q) >= 12 and r.std() < 0.15:
            out.append((float(c[0]), float(c[1]), float(r.mean())))
    return out


def grip_parts(Vb, F, lab, far, cell, unit, color):
    """link5.STL 의 집게 부품(턱 2, 기어 막대 2, 평행 막대 4)을 따로 꺼내 평행 링크로 움직일 수 있게 한다 (뷰어용).
    CAD 의 구조: 기어 막대는 손목 판의 축(y ±10)에서 돌고 서로 기어로 물려 반대로 돈다. 평행 막대는 판의 다른 축(y ±5)에서 같은 각으로 돈다.
    턱은 두 막대 끝에 걸려 방향을 바꾸지 않고 원호를 따라 움직인다 (벌어지면 뒤로, 닫히면 앞으로).
    반환 dict(L 막대 길이, th0 CAD 자세의 막대 각(도, 앞 +z 에서 바깥 +y 쪽), c: 턱 사이 절반 = L sin(th) - c, parts=[dict(kind, side, pivot[y, z], 형상)])"""
    fl = lab[F[:, 0]]
    parts, left = [], {}
    for k in far.tolist():
        P = Vb[lab == k]
        side = 1 if P[:, 1].mean() > 0 else -1
        kind = "jaw" if P[:, 2].max() > 80.0 else ("gear" if P[:, 2].min() < 30.0 else "bar")
        hs = [h for h in holes(Vb, F[fl == k]) if abs(h[2] - 1.5) < 0.1]
        parts.append((k, kind, side, hs, P))
        if side > 0:
            left.setdefault(kind, []).append((hs, P))
    hs_gear, hs_bar, (hs_jaw, P_jaw) = left["gear"][0][0], left["bar"][0][0], left["jaw"][0]
    piv_gear = min(hs_gear, key=lambda h: abs(h[0]))                     # 판에 꽂히는 축 (안쪽 구멍)
    end_gear = max(hs_gear, key=lambda h: abs(h[0]))                     # 턱에 꽂히는 축
    piv_bar = min(hs_bar, key=lambda h: abs(h[0]))
    L = math.hypot(end_gear[0] - piv_gear[0], end_gear[1] - piv_gear[1])
    th0 = math.atan2(end_gear[0] - piv_gear[0], end_gear[1] - piv_gear[1])
    end_bar = max(hs_bar, key=lambda h: abs(h[0]))
    Lb = math.hypot(end_bar[0] - piv_bar[0], end_bar[1] - piv_bar[1])
    if abs(Lb - L) > 0.2 or abs(math.atan2(end_bar[0] - piv_bar[0], end_bar[1] - piv_bar[1]) - th0) > 0.03:   # CAD 자세에서 두 막대의 각은 0.6° 다르다 (같은 만큼 돌린다)
        raise SystemExit("집게 막대가 평행 링크가 아니다 (길이 %.2f / %.2f)" % (L, Lb))
    c = L * math.sin(th0) - (float(P_jaw[:, 1].min()) - piv_gear[0]) - piv_gear[0]   # 턱 안쪽 면 y(= 턱 사이 절반) = L sin(th) - c
    out = dict(L=round(L, 3), th0=round(math.degrees(th0), 3), c=round(c, 3), tip_z=round(float(P_jaw[:, 2].max()), 2), parts=[])
    for k, kind, side, hs, P in parts:
        Pk, Gk = cluster(Vb, F[fl == k], cell)
        piv = piv_gear if kind == "gear" else piv_bar
        q = np.round(Pk / unit).astype("<i2")
        out["parts"].append(dict(kind=kind, side=side, pivot=[round(side * piv[0], 3), round(piv[1], 3)], c=color, nv=len(Pk), nf=len(Gk),
                                 p=b64(q), f=b64(Gk.astype("<u2")), f_bytes=2))
    return out


def write_stl(path, V, F):
    tri = (V[F] / 1000.0).astype("<f4")
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
    rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(b"dofbot body-frame mesh (m)".ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        f.write(rec.tobytes())


def b64(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def indent(e, level=0):
    pad = "\n" + "  " * level
    kids = list(e)
    if kids:
        e.text = pad + "  "
        for k in kids:
            indent(k, level + 1)
            k.tail = pad + "  "
        kids[-1].tail = pad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(DATA, "yahboom_model", "dofbot_info"))
    ap.add_argument("--out", default=os.path.join(DATA, "yahboom_model", "mj"))
    ap.add_argument("--web", default=os.path.join(DATA, "web"))
    ap.add_argument("--cell", type=float, default=1.2, help="겉모습 삼각형을 줄이는 격자 mm")
    ap.add_argument("--min-part", type=float, default=10.0, help="충돌 껍질에서 빼는 작은 부품의 대각선 mm")
    a = ap.parse_args()
    for rel, want in SHA256.items():
        got = hashlib.sha256(open(os.path.join(a.src, rel), "rb").read()).hexdigest()
        print("SHA256 %s: %s" % (rel, "기록과 같음" if got == want else "다름 (%s)" % got[:16]))
        if got != want:
            raise SystemExit("원본이 기록과 다르다")
    R_link, drop, color = urdf_frames(os.path.join(a.src, "urdf", "dofbot.urdf"))
    print("버린 URDF rpy 오차(도): " + ", ".join("%s %.2f" % (k, v) for k, v in sorted(drop.items())))
    tree = ET.parse(MEASURED)
    root = tree.getroot()
    body = dict((b.get("name"), b) for b in root.iter("body"))
    mesh_dir = os.path.join(a.out, "meshes")
    if not os.path.isdir(mesh_dir):
        os.makedirs(mesh_dir)
    asset = root.find("asset")
    web = dict(src="Yahboom dofbot_info (URDF·STL) → multiview/sim/yahboom_mesh.py", unit_mm=0.01, cell_mm=a.cell, bodies={}, finger_keep=[1])   # finger_keep: 손가락 몸체에서 그릴 도형 (패드)
    report = []
    for bname, lname in LINKS:
        V, F = weld(load_stl(os.path.join(a.src, "meshes", lname + ".STL")))
        n_src = len(F)
        lab = components(F, len(V))
        fl = lab[F[:, 0]]
        if bname == "link5":                                              # 턱·막대는 쓰지 않는다 (실측 열림·길이와 다르다)
            far = np.array([np.abs(V[lab == k][:, 0]).max() > HAND_X_MAX for k in range(lab.max() + 1)])
            jaw = V[far[lab]]
            print("link5: 부품 %d개 가운데 턱·막대 %d개 제외 (CAD 자세: 턱 사이 %.1f mm, 끝 높이 %.1f mm)" % (
                len(far), int(far.sum()), 2 * np.abs(jaw[jaw[:, 2] > 70][:, 0]).min(), jaw[:, 2].max()))
            web["grip"] = grip_parts(V.dot((W_BASE.dot(R_link[lname])).T), F, lab, np.nonzero(far)[0], a.cell, web["unit_mm"], color[lname])
            g = web["grip"]
            print("link5 집게 링크: 막대 길이 %.2f mm, CAD 자세 %.1f° (0 = 앞으로 곧게), 턱 사이 = 2 x (%.2f x sin - %.2f) → 최대 %.1f mm, 닫으면 끝이 %.1f mm 앞으로 나온다 (부품 %d개)" % (
                g["L"], g["th0"], g["L"], g["c"], 2 * (g["L"] - g["c"]), g["L"] * (math.cos(math.asin(g["c"] / g["L"])) - math.cos(math.radians(g["th0"]))), len(g["parts"])))
            F = F[~far[fl]]
            fl = lab[F[:, 0]]
        Vb = V.dot((W_BASE.dot(R_link[lname])).T)                         # 몸체 좌표 mm
        # 겉모습
        P, G = cluster(Vb, F, a.cell)
        write_stl(os.path.join(mesh_dir, "vis_%s.stl" % bname), P, G)
        q = np.round(P / web["unit_mm"]).astype("<i2")
        web["bodies"][bname] = dict(c=color[lname], nv=len(P), nf=len(G), p=b64(q), f=b64(G.astype("<u2" if len(P) < 65536 else "<u4")), f_bytes=2 if len(P) < 65536 else 4)
        # 충돌: 부품별 볼록 껍질
        hulls, skipped = [], 0
        for k in np.unique(fl):
            pts = Vb[np.unique(F[fl == k])]
            if np.linalg.norm(pts.max(0) - pts.min(0)) < a.min_part:
                skipped += 1
                continue
            pts = np.unique(np.round(pts / 0.25), axis=0) * 0.25
            try:
                hulls.append(pts[ConvexHull(pts).vertices])
            except Exception:                                             # 납작한 부품(판): 조금 부풀려 껍질을 만든다
                c = pts.mean(0)
                fat = np.concatenate([pts + d for d in (np.eye(3) * 0.2).tolist() + (-np.eye(3) * 0.2).tolist()])
                hulls.append(fat[ConvexHull(fat).vertices])
        # 단순 도형과의 차이
        b = body[bname]
        prims = b.findall("geom")
        d = sdf_prims(P, prims)
        far_i = int(np.argmax(d))
        report.append((bname, n_src, len(G), len(hulls), skipped, float(d.max()), float(np.percentile(d, 95)), P[far_i]))
        # MJCF: 도형을 형상으로 바꾼다
        keep = KEEP.get(bname, ())
        kept = []
        for i, g in enumerate(prims):
            if g.get("name") in keep if isinstance(keep, tuple) else i == keep:
                kept.append(i)
                continue
            b.remove(g)
        web["bodies"][bname]["keep"] = [] if bname == "link5" else kept   # 뷰어가 함께 그릴 단순 도형 (장면 JSON 의 arm_model 도형 번호와 같다). 그리퍼 가로대는 CAD 집게를 그리므로 뺀다
        ET.SubElement(asset, "mesh", dict(name="vis_" + bname, file="vis_%s.stl" % bname))
        at = 0
        for g in (ET.Element("geom", dict(type="mesh", mesh="vis_" + bname, contype="0", conaffinity="0", group="1", mass="0",
                                          rgba="%.3f %.3f %.3f 1" % tuple(c / 255.0 for c in color[lname]))),):
            b.insert(at, g)
            at += 1
        for i, h in enumerate(hulls):
            name = "col_%s_%d" % (bname, i)
            ET.SubElement(asset, "mesh", dict(name=name, vertex=" ".join("%.5f" % (v / 1000.0) for v in h.reshape(-1))))
            b.insert(at, ET.Element("geom", dict(type="mesh", mesh=name, group="3", rgba="0.9 0.3 0.3 0.25")))
            at += 1
    comp = root.find("compiler")
    comp.set("meshdir", "meshes")
    for tex in asset.findall("texture"):
        if tex.get("file"):
            tex.set("file", os.path.relpath(os.path.normpath(os.path.join(HERE, tex.get("file"))), a.out).replace(os.sep, "/"))
    root.set("model", "dofbot_yahboom")
    indent(root)
    xml_path = os.path.join(a.out, "dofbot_yahboom.xml")
    head = ("<!-- DOFBOT 실측 치수 모델 + Yahboom CAD 형상. multiview/sim/yahboom_mesh.py 가 multiview/sim/dofbot_measured.xml 과 Yahboom dofbot_info 의 STL 로 만든 파일 (직접 고치지 말 것).\n"
            "     베이스~그리퍼 몸체: 겉모습 vis_*.stl (group 1, 충돌 없음, 질량 0) + 부품별 볼록 껍질 col_* (group 3). 손가락·패드·가로대·받침·관절·구동기는 실측 모델 그대로.\n"
            "     질량·관성은 볼록 껍질에 MuJoCo 기본 밀도(1000 kg/m3)를 준 값이다 (실제 무게가 아니다). 실물 미시험. -->\n")
    with open(xml_path, "wb") as f:
        f.write(head.encode("utf-8"))
        f.write(ET.tostring(root, encoding="utf-8"))
        f.write(b"\n")
    web_path = os.path.join(a.web, "arm_mesh.json")
    with open(web_path, "w") as f:
        json.dump(web, f, separators=(",", ":"))
    print("%-6s %8s %8s %5s %5s   %s" % ("몸체", "원본 △", "줄인 △", "껍질", "제외", "CAD 가 단순 도형 밖으로 나간 거리 mm: 최대 (자리) · 95%"))
    for bname, n0, n1, nh, sk, dmax, d95, at in report:
        print("%-6s %8d %8d %5d %5d   %.1f (%.0f, %.0f, %.0f) · %.1f" % (bname, n0, n1, nh, sk, dmax, at[0], at[1], at[2], d95))
    print("삼각형 %d → %d" % (sum(r[1] for r in report), sum(r[2] for r in report)))
    print("쓴 파일: %s (%d kB), %s, %s (%d kB)" % (xml_path, os.path.getsize(xml_path) // 1000, mesh_dir, web_path, os.path.getsize(web_path) // 1000))


if __name__ == "__main__":
    main()
