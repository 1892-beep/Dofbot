# -*- coding: utf-8 -*-
"""점유 복셀 맵 (3D) 과 거기서 뽑은 높이 맵 (2026-12-16).

팔 이동용 3D 맵이다. 태블릿 점군(뒷면)·팔 스캔 점군(윗면)·품목 모델(뒷면까지 채운 형상)·팔 카메라 검출(가려진 물체의 사전 정보)을
같은 매트 좌표 격자에 넣고, 셀마다 다음 중 하나로 판정한다.

  UNKNOWN  어느 카메라도 보지 못한 곳 (물체 그림자, 시야 밖). 경로 계획에서는 "있을 수 있음" 으로 본다.
  FREE     카메라 시선이 지나간 곳 (점이 떨어진 자리보다 앞). 비어 있다.
  OCC      점이 떨어진 곳. 실측 장애물.
  PRIOR    품목 모델이나 검출 위치로 채운 곳. 실측은 아니지만 품목 모양을 아는 것으로 뒷면·가려진 물체를 메운 것.
  FLOOR    바닥 점이 떨어진 곳 (높이 floor_z 아래).

출력은 두 가지다. (1) 복셀 상태 배열 그대로 (경로 쓸기 검사용), (2) motion_stereo.HeightMap 과 같은 꼴의 높이 맵
(vla_agent/stereo_bridge.apply_heights · grip_plan.plan_carry 가 그대로 읽는다). 높이 맵에는 실측 높이(height) 와
미관측을 장애물로 치는 보수적 높이(height_cons) 를 둘 다 둔다.

Python 3.6, numpy 만. Jetson 에서 장면 하나 몇 초.
"""
from __future__ import print_function
import math

import numpy as np

UNKNOWN, FREE, OCC, PRIOR, FLOOR = 0, 1, 2, 3, 4
STATE_KO = {UNKNOWN: "미관측", FREE: "빈 곳", OCC: "실측 장애물", PRIOR: "모델로 채움", FLOOR: "바닥"}


class VoxelMap(object):
    def __init__(self, bounds=((-200.0, 200.0), (0.0, 350.0), (-10.0, 220.0)), cell=5.0, floor_z=6.0):
        (x0, x1), (y0, y1), (z0, z1) = bounds
        self.x0, self.y0, self.z0 = float(x0), float(y0), float(z0)
        self.cell = float(cell)
        self.nx = int(math.ceil((x1 - x0) / cell))
        self.ny = int(math.ceil((y1 - y0) / cell))
        self.nz = int(math.ceil((z1 - z0) / cell))
        self.x1 = self.x0 + self.nx * self.cell
        self.y1 = self.y0 + self.ny * self.cell
        self.z1 = self.z0 + self.nz * self.cell
        self.floor_z = float(floor_z)
        shape = (self.nz, self.ny, self.nx)
        self.free = np.zeros(shape, np.int32)       # 지나간 시선 수
        self.occ = np.zeros(shape, np.int32)        # 떨어진 점 수 (바닥 위)
        self.occ_weak = np.zeros(shape, np.int32)   # 약한 출처(팔 스캔 스테레오)의 점 수: 태블릿이 빈 곳으로 본 셀에서는 안 센다
        self.free_view = np.zeros(shape, np.int32)  # 태블릿 시야(깊이 버퍼)가 빈 곳으로 본 횟수
        self.floor = np.zeros(shape, np.int32)      # 떨어진 바닥 점 수
        self.prior = np.zeros(shape, np.uint8)      # 모델·검출로 채움
        self.state = None
        self.weak_mask = np.zeros(shape, bool)
        self.weak_cells = self.weak_dropped = 0
        self.log = []                               # 만든 과정 기록 (사람이 읽는 문장)
        self.sources = []

    # ------------------------------------------------------------ 격자
    def shape(self):
        return (self.nz, self.ny, self.nx)

    def index(self, pts):
        """점 (N,3) → (iz, iy, ix) 와 격자 안 여부"""
        p = np.asarray(pts, np.float64)
        ix = np.floor((p[:, 0] - self.x0) / self.cell).astype(np.int64)
        iy = np.floor((p[:, 1] - self.y0) / self.cell).astype(np.int64)
        iz = np.floor((p[:, 2] - self.z0) / self.cell).astype(np.int64)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny) & (iz >= 0) & (iz < self.nz)
        return iz, iy, ix, ok

    def flat(self, iz, iy, ix):
        return (iz * self.ny + iy) * self.nx + ix

    def centers_xy(self):
        xs = self.x0 + (np.arange(self.nx) + 0.5) * self.cell
        ys = self.y0 + (np.arange(self.ny) + 0.5) * self.cell
        return xs, ys

    def z_top(self):
        """각 층의 윗면 높이"""
        return self.z0 + (np.arange(self.nz) + 1) * self.cell

    # ------------------------------------------------------------ 입력
    def add_points(self, pts, name="tablet", weak=False):
        """점군을 점유로 넣는다. floor_z 아래 점은 바닥. weak: 잡점이 많은 출처(팔 스캔 스테레오 원본은 바닥 점의 8 % 가 10 mm 위에 뜬다).
        약한 점은 태블릿 시야가 빈 곳으로 본 셀에서는 점유로 치지 않는다(finalize)."""
        if pts is None or len(pts) == 0:
            return 0
        iz, iy, ix, ok = self.index(pts)
        z = np.asarray(pts, np.float64)[:, 2]
        fl = ok & (z <= self.floor_z)
        ob = ok & (z > self.floor_z)
        n = self.nz * self.ny * self.nx
        if fl.any():
            self.floor += np.bincount(self.flat(iz[fl], iy[fl], ix[fl]), minlength=n).reshape(self.shape()).astype(np.int32)
        if ob.any():
            tgt = self.occ_weak if weak else self.occ
            tgt += np.bincount(self.flat(iz[ob], iy[ob], ix[ob]), minlength=n).reshape(self.shape()).astype(np.int32)
        self.sources.append(name)
        self.log.append("%s 점 %d개 중 격자 안 %d (바닥 %d, 물체 %d)%s" % (name, len(pts), int(ok.sum()), int(fl.sum()), int(ob.sum()),
                                                            " — 약한 출처: 태블릿이 빈 곳으로 본 셀은 뺀다" if weak else ""))
        return int(ok.sum())

    def carve(self, pts, cam, stride=2, stop_before=1.0, chunk=8000, name="tablet"):
        """카메라 cam 에서 각 점까지의 시선이 지나는 셀을 FREE 로 센다. 점이 떨어진 셀 바로 앞(stop_before 셀)에서 멈춘다.
        시선은 격자 상자에 들어오는 구간만 표본(간격 cell/2)으로 찍는다. stride: 점을 건너뛰어 계산량을 줄인다."""
        if pts is None or len(pts) == 0:
            return 0
        cam = np.asarray(cam, np.float64)
        P = np.asarray(pts, np.float64)[::max(1, int(stride))]
        d = P - cam
        L = np.linalg.norm(d, axis=1)
        keep = L > 1e-6
        P, d, L = P[keep], d[keep], L[keep]
        u = d / L[:, None]
        lo = np.array([self.x0, self.y0, self.z0])
        hi = np.array([self.x1, self.y1, self.z1]) - 1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - cam) / u
            t2 = (hi - cam) / u
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)
        t_a = np.maximum(tmin, 0.0)
        t_b = np.minimum(tmax, L - stop_before * self.cell)
        valid = t_b > t_a
        step = self.cell * 0.5
        n_all = self.nz * self.ny * self.nx
        total = 0
        idx_all = np.flatnonzero(valid)
        for s in range(0, len(idx_all), chunk):
            sel = idx_all[s:s + chunk]
            ta, tb, uu = t_a[sel], t_b[sel], u[sel]
            cnt = np.floor((tb - ta) / step).astype(np.int64) + 1
            rep = np.repeat(np.arange(len(sel)), cnt)
            offs = np.repeat(np.cumsum(cnt) - cnt, cnt)
            k = np.arange(len(rep)) - offs
            t = ta[rep] + k * step
            S = cam[None, :] + uu[rep] * t[:, None]
            iz, iy, ix, ok = self.index(S)
            f = self.flat(iz[ok], iy[ok], ix[ok])
            r = rep[ok]
            # 같은 시선이 같은 셀을 연이어 찍은 것은 한 번만
            dup = np.r_[False, (f[1:] == f[:-1]) & (r[1:] == r[:-1])]
            f = f[~dup]
            self.free += np.bincount(f, minlength=n_all).reshape(self.shape()).astype(np.int32)
            total += len(f)
        self.log.append("%s 시선 지우기: 점 %d개(stride %d) → 빈 셀 표본 %d" % (name, len(P), stride, total))
        return total

    def carve_view(self, pts, cam, corners, bins=(240, 135), eps=0.03, name="태블릿"):
        """시야(깊이 버퍼) 방식 지우기. cam: 렌즈 위치, corners: 장면 파일의 cam.corners (영상 네 귀퉁이 방향, 순서 (0,0),(w,0),(w,h),(0,h)).
        점군을 영상 칸(bins)에 투영해 칸마다 가장 가까운 깊이를 두고, 시야 안의 셀 중 그보다 앞에 있는 셀을 FREE 로 센다.
        점이 없는 칸(매트 밖 배경, 경계 필터로 빠진 화소)은 끝까지 비어 있다고 본다. 시선 하나씩 찍는 carve 보다 빠르고,
        점군이 매트 둘레에서 잘려 있어도 그 위 공간을 빈 곳으로 본다."""
        cam = np.asarray(cam, np.float64)
        n = [np.asarray(k, np.float64) - cam for k in corners]
        n = [v / np.linalg.norm(v) for v in n]
        # 네 방향이 하나의 영상 평면(직사각형)을 이루는 배율: s0 n0 + s2 n2 = s1 n1 + s3 n3, s0 = 1
        M = np.stack([n[1], n[3], -n[2]], 1)
        s1, s3, s2 = np.linalg.solve(M, n[0])
        A, B, D = n[0], s1 * n[1], s3 * n[3]
        e1, e2 = B - A, D - A
        N = np.cross(e1, e2)
        if np.dot(N, A) < 0:
            N = -N
        l1, l2 = float(np.dot(e1, e1)), float(np.dot(e2, e2))
        AN = float(np.dot(A, N))

        def project(P):
            d = np.asarray(P, np.float64) - cam
            dn = d.dot(N)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = AN / dn                              # 영상 평면까지의 배율: 깊이에 비례
            Q = d * t[:, None] - A
            u = Q.dot(e1) / l1
            v = Q.dot(e2) / l2
            depth = np.where(dn > 1e-9, dn, np.nan)      # 광축 방향 거리 (비교용)
            ok = (dn > 1e-9) & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
            bu = np.clip((u * bins[0]).astype(np.int64), 0, bins[0] - 1)
            bv = np.clip((v * bins[1]).astype(np.int64), 0, bins[1] - 1)
            return ok, bu, bv, depth

        ok, bu, bv, dep = project(pts)
        zbuf = np.full(bins[1] * bins[0], np.inf)
        key = bv[ok] * bins[0] + bu[ok]
        np.minimum.at(zbuf, key, dep[ok])
        zbuf = zbuf.reshape(bins[1], bins[0])
        # 빈 칸은 이웃(3x3)의 가장 가까운 깊이로 메우고, 그래도 없으면 무한대(끝까지 빈 곳)
        pad = np.pad(zbuf, 1, mode="constant", constant_values=np.inf)
        nb = np.min(np.stack([pad[i:i + bins[1], j:j + bins[0]] for i in range(3) for j in range(3)]), axis=0)
        zb = np.where(np.isfinite(zbuf), zbuf, nb)
        covered = int(np.isfinite(zbuf).sum())
        xs, ys = self.centers_xy()
        zs = self.z0 + (np.arange(self.nz) + 0.5) * self.cell
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        C = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        ok, bu, bv, dep = project(C)
        zc = zb[bv, bu]
        free = ok & (dep < zc * (1.0 - eps) - self.cell * 0.5)
        self.free += free.reshape(self.shape()).astype(np.int32)
        self.free_view += free.reshape(self.shape()).astype(np.int32)
        self.log.append("%s 시야 지우기: 영상 칸 %dx%d 중 점 있는 칸 %d, 시야 안 셀 %d, 그중 빈 곳 %d" % (name, bins[0], bins[1], covered, int(ok.sum()), int(free.sum())))
        return int(free.sum())

    def carve_vertical(self, pts, stride=2, name="arm", top=None):
        """카메라 위치를 모르는 위에서 본 점군(팔 스캔)용: 점 바로 위의 열을 격자 꼭대기(top)까지 FREE 로 센다. 근사다."""
        if pts is None or len(pts) == 0:
            return 0
        P = np.asarray(pts, np.float64)[::max(1, int(stride))]
        iz, iy, ix, ok = self.index(P)
        iz, iy, ix = iz[ok], iy[ok], ix[ok]
        ztop = self.nz if top is None else min(self.nz, int(math.ceil((top - self.z0) / self.cell)))
        n_all = self.nz * self.ny * self.nx
        total = 0
        for z in range(ztop):
            m = iz < z
            if not m.any():
                continue
            f = np.unique(self.flat(np.full(int(m.sum()), z, np.int64), iy[m], ix[m]))
            self.free += np.bincount(f, minlength=n_all).reshape(self.shape()).astype(np.int32)
            total += len(f)
        self.log.append("%s 수직 지우기: 점 %d개 → 빈 셀 %d" % (name, len(P), total))
        return total

    def fill_prior(self, kind, dim, x, y, yaw_deg=0.0, extra=0.0, tag=""):
        """품목 도형(model_fit.SHAPES 의 kind, dim)을 (x, y) 에 yaw 로 놓고 속을 PRIOR 로 채운다. extra: 부풀림 mm."""
        if kind == "box":
            lx, ly, lz = [float(v) for v in dim]
            R, H = math.hypot(lx, ly) / 2.0, lz
        elif kind == "rev":
            prof = [(float(a), float(b)) for a, b in dim]
            R, H = max(r for _, r in prof), max(z for z, _ in prof)
        elif kind == "sphere":
            R, H = float(dim), 2.0 * float(dim)
        else:
            raise ValueError(kind)
        ix0 = max(0, int(math.floor((x - R - extra - self.x0) / self.cell)))
        ix1 = min(self.nx, int(math.ceil((x + R + extra - self.x0) / self.cell)) + 1)
        iy0 = max(0, int(math.floor((y - R - extra - self.y0) / self.cell)))
        iy1 = min(self.ny, int(math.ceil((y + R + extra - self.y0) / self.cell)) + 1)
        iz1 = min(self.nz, int(math.ceil((H + extra - self.z0) / self.cell)) + 1)
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= 0:
            return 0
        xs = self.x0 + (np.arange(ix0, ix1) + 0.5) * self.cell - x
        ys = self.y0 + (np.arange(iy0, iy1) + 0.5) * self.cell - y
        zs = self.z0 + (np.arange(0, iz1) + 0.5) * self.cell
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        lx_, ly_ = c * X + s * Y, -s * X + c * Y          # 물체 좌표로 (yaw 만큼 되돌림)
        if kind == "box":
            inside = (np.abs(lx_) <= lx / 2.0 + extra) & (np.abs(ly_) <= ly / 2.0 + extra) & (Z >= -extra) & (Z <= lz + extra)
        elif kind == "rev":
            zs_p = np.array([z for z, _ in prof])
            rs_p = np.array([r for _, r in prof])
            rz = np.interp(Z, zs_p, rs_p, left=-1e9, right=-1e9)
            inside = np.hypot(lx_, ly_) <= rz + extra
            inside &= (Z >= -extra) & (Z <= H + extra)
        else:
            inside = np.sqrt(lx_ ** 2 + ly_ ** 2 + (Z - R) ** 2) <= R + extra
        n = int(inside.sum())
        if n:
            sub = self.prior[0:iz1, iy0:iy1, ix0:ix1]
            sub[inside] = 1
        self.log.append("모델 채움 %s: %s %s at (%.0f, %.0f) %.0f° → 셀 %d" % (tag, kind, dim if kind != "rev" else "profile", x, y, yaw_deg, n))
        return n

    # ------------------------------------------------------------ 판정
    def finalize(self, occ_min=2, occ_ratio=0.1):
        """셀 상태를 정한다. 점이 occ_min 개 이상 떨어졌고 지나간 시선의 occ_ratio 배 이상이면 OCC (잡점은 시선에 지워진다)."""
        st = np.zeros(self.shape(), np.uint8)
        st[self.free > 0] = FREE
        st[self.floor > 0] = FLOOR
        occ = (self.occ >= occ_min) & (self.occ >= occ_ratio * self.free)
        weak = (self.occ_weak >= occ_min) & (self.occ_weak >= occ_ratio * self.free) & ~occ
        dropped = int((weak & (self.free_view > 0)).sum())
        weak &= self.free_view == 0
        occ |= weak
        st[occ] = OCC
        self.weak_mask = weak                      # 약한 출처(팔 스캔)만 찍어서 장애물이 된 셀
        self.weak_cells, self.weak_dropped = int(weak.sum()), dropped
        conflict = int(((self.prior > 0) & (st == FREE)).sum())
        pr = (self.prior > 0) & (st != OCC)
        st[pr] = PRIOR
        self.state = st
        cnt = {k: int((st == k).sum()) for k in (UNKNOWN, FREE, OCC, PRIOR, FLOOR)}
        self.log.append("판정: " + ", ".join("%s %d" % (STATE_KO[k], cnt[k]) for k in (OCC, PRIOR, FREE, FLOOR, UNKNOWN)) +
                        (" (모델이 빈 곳으로 본 셀과 겹침 %d)" % conflict if conflict else ""))
        if self.occ_weak.any():
            self.log.append("약한 출처(팔 스캔)만 찍은 셀: 장애물로 %d, 태블릿이 빈 곳으로 봐서 뺀 셀 %d" % (self.weak_cells, dropped))
        self.conflict = conflict
        return cnt

    # ------------------------------------------------------------ 높이 맵
    def shadow_mask(self):
        """(shadow(nz,ny,nx), first_free(ny,nx), iz_f). shadow: 바닥 바로 위 층부터 올라가며 FREE 를 만나기 전까지 구간의 미관측 셀
        (물체·바닥에 붙은 그림자). 그 위의 미관측(카메라 시야 위쪽 하늘)은 빈 곳 위에 있어 물체가 있을 수 없으므로 뺀다.
        first_free: 바닥 위 첫 FREE 층의 층 번호(iz_f 기준, 없으면 층 수)."""
        if self.state is None:
            self.finalize()
        st = self.state
        iz_f = int(math.ceil((self.floor_z - self.z0) / self.cell))
        layers = st[iz_f:]
        is_free = (layers == FREE) | (layers == FLOOR)
        first_free = np.where(is_free.any(axis=0), is_free.argmax(axis=0), layers.shape[0])
        k = np.arange(layers.shape[0])[:, None, None]
        shadow = np.zeros(self.shape(), bool)
        shadow[iz_f:] = (layers == UNKNOWN) & (k < first_free[None, :, :])
        return shadow, first_free, iz_f

    def height_maps(self):
        """(height, height_cons, unknown_top, observed) 모두 (ny, nx).
        height: 실측(OCC)·모델(PRIOR) 셀의 윗면 최대, 장애물 없이 관측된 열은 0, 전혀 못 본 열은 nan.
        height_cons: 미관측 셀도 장애물로 친 윗면 최대 (보수적). unknown_top: 미관측 셀의 윗면 최대 (없으면 nan)."""
        if self.state is None:
            self.finalize()
        st = self.state
        zt = self.z_top()[:, None, None]
        solid = (st == OCC) | (st == PRIOR)
        top = np.where(solid, zt, -np.inf).max(axis=0)
        observed = (st != UNKNOWN).any(axis=0)
        height = np.where(np.isfinite(top), top, np.where(observed, 0.0, np.nan)).astype(np.float32)
        # 미관측 가운데 바닥·장애물에 붙은 것(그림자)만 장애물로 친다: 바닥 바로 위 층부터 올라가며 FREE 를 만나기 전까지의 구간.
        # 시야 위쪽(카메라가 보지 않은 하늘)의 미관측은 빈 곳 위에 있으므로 세지 않는다.
        shadow, first_free, iz_f = self.shadow_mask()
        run_top = self.z0 + (iz_f + first_free) * self.cell                                     # 바닥 위 첫 FREE 층 바로 아래의 윗면
        has_unknown_in_run = shadow.any(axis=0)
        unknown_top = np.where(has_unknown_in_run, run_top, np.nan).astype(np.float32)
        cons = np.maximum(np.where(np.isnan(height), -np.inf, height), np.where(first_free > 0, run_top, -np.inf))
        height_cons = np.where(np.isfinite(cons), cons, np.nan).astype(np.float32)
        return height, height_cons, unknown_top, observed

    def to_height_map(self, conservative=False):
        """motion_stereo.HeightMap 과 같은 객체 (import 가 되면 그 클래스, 아니면 같은 속성의 대체 객체)."""
        height, height_cons, _, _ = self.height_maps()
        h = height_cons if conservative else height
        count = self.occ.sum(axis=0).astype(np.int32)
        try:
            from motion_stereo import HeightMap
            return HeightMap(self.x0, self.y0, self.cell, h, count)
        except Exception:
            return _HeightMapLike(self.x0, self.y0, self.cell, h, count)

    # ------------------------------------------------------------ 경로 쓸기
    def footprint(self, track_xy, radius, exclude=None, exclude_mask=None):
        """수평 경로(점 목록) 둘레 radius 안의 열 마스크 (ny, nx). exclude=((X, Y), r) 또는 그 목록: 그 둘레는 뺀다 (든 물체 자신의 자리).
        exclude_mask: (ny, nx) 불 마스크로 뺄 열 (self_blob 의 결과)."""
        xs, ys = self.centers_xy()
        X, Y = np.meshgrid(xs, ys)
        m = np.zeros((self.ny, self.nx), bool)
        for tx, ty in track_xy:
            m |= (X - tx) ** 2 + (Y - ty) ** 2 <= radius ** 2
        if exclude is not None:
            zones = exclude if isinstance(exclude, list) else [exclude]
            for (ex, ey), er in zones:
                m &= (X - ex) ** 2 + (Y - ey) ** 2 > er ** 2
        if exclude_mask is not None:
            m &= ~exclude_mask
        return m

    def self_blob(self, seeds_xy, seed_r, max_r=70.0, min_h=10.0):
        """든 물체 자신의 열: seeds_xy(검출 중심·밑점·집는 점) 둘레 seed_r 안의 장애물 열에서 8-이웃으로 이어진 장애물 열(높이 > min_h)을
        가장 가까운 씨앗에서 max_r 까지 모은다. 태블릿 단안 깊이는 물체 윗부분을 로봇 쪽으로 밀어 놓을 수 있어(04:08 병: 중심에서 50 mm 앞에
        높이 130 열) 둘레 반지름만으로는 자기 자신을 다 빼지 못한다. 반환 (ny, nx) 마스크."""
        height, _, _, _ = self.height_maps()
        solid = np.nan_to_num(height) > min_h
        xs, ys = self.centers_xy()
        X, Y = np.meshgrid(xs, ys)
        near = np.zeros_like(solid)
        far = np.ones_like(solid)
        for sx, sy in seeds_xy:
            d2 = (X - sx) ** 2 + (Y - sy) ** 2
            near |= d2 <= seed_r ** 2
            far &= d2 > max_r ** 2
        blob = solid & near
        allowed = solid & ~far
        while True:
            grown = blob.copy()
            grown[1:, :] |= blob[:-1, :]
            grown[:-1, :] |= blob[1:, :]
            grown[:, 1:] |= blob[:, :-1]
            grown[:, :-1] |= blob[:, 1:]
            grown[1:, 1:] |= blob[:-1, :-1]
            grown[:-1, :-1] |= blob[1:, 1:]
            grown[1:, :-1] |= blob[:-1, 1:]
            grown[:-1, 1:] |= blob[1:, :-1]
            grown &= allowed
            if (grown == blob).all():
                return blob
            blob = grown

    # ------------------------------------------------------------ 물체 옮기기 (작업 계획기)
    def copy(self):
        """상태 배열을 복사한 맵. 작업 계획기(task_plan)가 물체를 옮겨 가며 고치므로 원본은 그대로 둔다."""
        vm = VoxelMap.__new__(VoxelMap)
        vm.__dict__.update(self.__dict__)
        for k in ("free", "occ", "occ_weak", "free_view", "floor", "prior", "state", "weak_mask"):
            v = getattr(self, k)
            if v is not None:
                setattr(vm, k, v.copy())
        vm.log = list(self.log)
        vm.sources = list(self.sources)
        return vm

    def remove_columns(self, mask, tag=""):
        """mask(ny, nx) 열의 바닥 위 셀을 빈 곳으로 만든다 (그 자리의 물체를 들어 옮긴 뒤). 반환: 지운 장애물·모델·미관측 셀 수.
        다른 열의 그림자(그 물체 뒤를 못 본 곳)는 그대로 둔다 - 물체를 치워도 거기를 본 것은 아니다."""
        if self.state is None:
            self.finalize()
        view = self.state                               # 바닥층까지 전부 (모델 채움은 z 0 부터 들어 있다)
        sel = view[:, mask]
        n = int(((sel == OCC) | (sel == PRIOR) | (sel == UNKNOWN)).sum())
        sel[sel != FLOOR] = FREE
        view[:, mask] = sel
        self.weak_mask[:, mask] = False
        self.prior[:, mask] = 0
        self.log.append("물체 비움 %s: 열 %d, 셀 %d → 빈 곳" % (tag, int(mask.sum()), n))
        return n

    def add_cylinder(self, X, Y, r, h, tag=""):
        """매트 (X, Y) 에 반지름 r, 높이 h 의 원기둥을 모델 셀(PRIOR)로 넣는다 (잠시 치운 물체의 새 자리). 실측 셀은 그대로 둔다.
        반환: 그 열 마스크 (ny, nx) - 나중에 remove_columns 로 다시 비우거나 자기 자리 제외(exclude_mask)로 쓴다."""
        if self.state is None:
            self.finalize()
        xs, ys = self.centers_xy()
        Xg, Yg = np.meshgrid(xs, ys)
        m = (Xg - X) ** 2 + (Yg - Y) ** 2 <= r ** 2
        iz0 = max(0, int(math.floor((0.0 - self.z0) / self.cell)))
        iz1 = min(self.nz, int(math.ceil((h - self.z0) / self.cell)))
        if iz1 > iz0 and m.any():
            view = self.state[iz0:iz1]
            sel = view[:, m]
            sel[(sel != OCC) & (sel != FLOOR)] = PRIOR
            view[:, m] = sel
            pv = self.prior[iz0:iz1]
            pv[:, m] = 1
        self.log.append("물체 채움 %s: 원기둥 r %.0f h %.0f at (%.0f, %.0f) → 열 %d" % (tag, r, h, X, Y, int(m.sum())))
        return m

    def sweep(self, track_xy, radius, z_lo, z_hi, exclude=None, exclude_mask=None):
        """경로를 따라 반지름 radius, 높이 z_lo~z_hi 의 원기둥이 쓸고 지나는 셀의 상태 수와 그 안 장애물·미관측의 윗면 최대.
        exclude·exclude_mask: footprint 와 같다 (든 물체 자신의 자리를 뺀다)."""
        if self.state is None:
            self.finalize()
        m = self.footprint(track_xy, radius, exclude, exclude_mask)
        iz0 = max(0, int(math.floor((z_lo - self.z0) / self.cell)))
        iz1 = min(self.nz, int(math.ceil((z_hi - self.z0) / self.cell)))
        out = {"cells": 0, "occ": 0, "weak": 0, "prior": 0, "unknown": 0, "sky": 0, "free": 0, "top_solid": None, "top_unknown": None, "hits": [], "z_range": (z_lo, z_hi)}
        if iz1 <= iz0 or not m.any():
            return out
        sub = self.state[iz0:iz1][:, m]                     # (nz', ncols)
        shadow, _, _ = self.shadow_mask()
        sh = shadow[iz0:iz1][:, m]
        out["cells"] = int(sub.size)
        wk = self.weak_mask[iz0:iz1][:, m]
        out["occ"] = int(((sub == OCC) & ~wk).sum())
        out["weak"] = int(((sub == OCC) & wk).sum())                       # 팔 스캔만 찍은 장애물 셀 (태블릿 그림자 안)
        out["prior"] = int((sub == PRIOR).sum())
        out["unknown"] = int(sh.sum())                                    # 그림자(바닥에 붙은 미관측)
        out["sky"] = int(((sub == UNKNOWN) & ~sh).sum())                  # 시야 위쪽 미관측 (빈 곳 위라 물체가 있을 수 없음)
        out["free"] = int(((sub == FREE) | (sub == FLOOR)).sum())
        height, height_cons, unknown_top, _ = self.height_maps()
        hs = height[m]
        hs = hs[np.isfinite(hs)]
        out["top_solid"] = float(hs.max()) if hs.size else 0.0
        # 걸린 자리: 높이 z_lo 이상인 장애물 열 (뷰어·보고용, 최대 12개)
        xs, ys = self.centers_xy()
        hit = m & (np.nan_to_num(height) > z_lo)
        iy, ix = np.nonzero(hit)
        order = np.argsort(-height[iy, ix])[:12]
        out["hits"] = [[round(float(xs[ix[k]]), 1), round(float(ys[iy[k]]), 1), round(float(height[iy[k], ix[k]]), 1)] for k in order]
        us = unknown_top[m]
        us = us[np.isfinite(us)]
        out["top_unknown"] = float(us.max()) if us.size else None
        return out

    def summary(self):
        cnt = {k: int((self.state == k).sum()) for k in (UNKNOWN, FREE, OCC, PRIOR, FLOOR)} if self.state is not None else {}
        return {"bounds": [[self.x0, self.x1], [self.y0, self.y1], [self.z0, self.z1]], "cell": self.cell, "shape": list(self.shape()),
                "counts": {STATE_KO[k]: v for k, v in cnt.items()}, "sources": self.sources, "log": self.log,
                "weak": {"cells": self.weak_cells, "dropped": self.weak_dropped}}

    # ------------------------------------------------------------ 저장
    def save_npz(self, path):
        height, height_cons, unknown_top, observed = self.height_maps()
        np.savez_compressed(path, state=self.state, occ=self.occ, occ_weak=self.occ_weak, free=self.free, free_view=self.free_view, prior=self.prior, floor=self.floor,
                            height=height, height_cons=height_cons, unknown_top=unknown_top,
                            origin=np.array([self.x0, self.y0, self.z0]), cell=self.cell)

    def cells_cloud(self, states=(OCC, PRIOR, UNKNOWN), z_max=None, unknown_stride=1):
        """뷰어용: 상태별 셀 중심 점군과 색. 미관측은 많아서 unknown_stride 로 솎는다. 바닥 바로 위의 미관측(그림자)만 남기려면 z_max."""
        if self.state is None:
            self.finalize()
        xs, ys = self.centers_xy()
        zs = self.z0 + (np.arange(self.nz) + 0.5) * self.cell
        pts, cols = [], []
        color = {OCC: (235, 90, 40), PRIOR: (190, 70, 210), UNKNOWN: (120, 132, 145), FREE: (60, 160, 90), FLOOR: (150, 150, 150)}
        for s in states:
            iz, iy, ix = np.nonzero(self.state == s)
            if z_max is not None:
                keep = zs[iz] <= z_max
                iz, iy, ix = iz[keep], iy[keep], ix[keep]
            if s == UNKNOWN and unknown_stride > 1:
                iz, iy, ix = iz[::unknown_stride], iy[::unknown_stride], ix[::unknown_stride]
            if len(iz) == 0:
                continue
            pts.append(np.stack([xs[ix], ys[iy], zs[iz]], 1))
            cols.append(np.tile(np.array(color[s], np.uint8), (len(iz), 1)))
        if not pts:
            return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        return np.concatenate(pts), np.concatenate(cols)


class _HeightMapLike(object):
    def __init__(self, x0, y0, cell, height, count):
        self.x0, self.y0, self.cell, self.height, self.count = x0, y0, cell, height, count

    def obstacle_mask(self, thresh_mm=10.0):
        return np.where(np.isfinite(self.height), self.height, 0.0) > thresh_mm

    def cell_center(self, iy, ix):
        return self.x0 + (ix + 0.5) * self.cell, self.y0 + (iy + 0.5) * self.cell
