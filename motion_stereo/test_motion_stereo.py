"""
test_motion_stereo.py — 합성 장면으로 motion_stereo 파이프라인 검증

검증 항목
  1. ArUco 자세 추정 정확도 (정답 대비 각도/위치 오차)
  2. 스테레오 깊이 정확도: 자세를 (a) 정답 (b) ArUco (c) FK(서보 오차 1.5°) 로 줬을 때 비교
  3. 높이 맵: 컵/상자/테이블 셀 높이, 장애물 마스크 IoU
  4. 단안 상대 깊이 → 스테레오 점으로 metric 피팅
  5. 무늬 없는 물체(흰 컵, 단색 상자)에서 커버리지 저하 확인
"""
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import synth_scene as S
from motion_stereo import (Pose, build_height_map, estimate_pose_aruco, fit_mono_to_metric,
                           make_marker_map, refine_relative_pose, stereo_pair)

rng = np.random.default_rng(42)
cam = S.default_camera()
marker_map = make_marker_map(S.MARKERS, S.MARKER_SIZE)


def pose_err(est: Pose, gt: Pose):
    dR = est.R @ gt.R.T
    ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    pos = np.linalg.norm(est.cam_center_in_table() - gt.cam_center_in_table())
    return ang, pos


def height_errors(pts):
    gt = np.array([S.gt_height_map_truth(x, y) for x, y in pts[:, :2]])
    e = pts[:, 2] - gt
    return e, gt


def evaluate(pts, label):
    e, gt = height_errors(pts)
    ae = np.abs(e)
    on_obj = gt > 0
    print(f"  [{label}] 점 {len(pts):>7d} | 높이오차 중앙값 {np.median(ae):5.1f}mm | "
          f"<5mm {np.mean(ae < 5)*100:4.1f}% | <10mm {np.mean(ae < 10)*100:4.1f}% | "
          f"물체 위 점 {on_obj.sum():6d} (중앙값오차 {np.median(ae[on_obj]) if on_obj.any() else float('nan'):.1f}mm)")
    return np.median(ae), np.mean(ae < 10)


def hm_report(hm, label):
    ny, nx = hm.height.shape
    truth = np.zeros_like(hm.height)
    for iy in range(ny):
        for ix in range(nx):
            truth[iy, ix] = S.gt_height_map_truth(*hm.cell_center(iy, ix))
    obs = np.isfinite(hm.height)
    est_mask = hm.obstacle_mask(10.0); tru_mask = truth > 10
    iou = (est_mask & tru_mask).sum() / max((est_mask | tru_mask).sum(), 1)
    cup = (truth == S.CUP["h"]) & obs; box = (truth == S.BOX["size"][2]) & obs; tab = (truth == 0) & obs
    print(f"  [{label}] 관측 셀 {obs.mean()*100:4.1f}% | 장애물 IoU {iou:.2f} | "
          f"컵 {np.nanmedian(hm.height[cup]) if cup.any() else float('nan'):5.1f}mm(정답 {S.CUP['h']:.0f}) | "
          f"상자 {np.nanmedian(hm.height[box]) if box.any() else float('nan'):5.1f}mm(정답 {S.BOX['size'][2]:.0f}) | "
          f"테이블 {np.nanmedian(hm.height[tab]):5.1f}mm(정답 0)")
    return truth, iou


BASE = np.array([0.0, -250.0, 0.0])          # 로봇 베이스(1번 관절 축) 위치, 테이블 좌표
CAM_A = np.array([0.0, -120.0, 330.0])       # 자세 A 카메라 위치
TARGET = np.array([0.0, 150.0, 0.0])


def make_pair(mode: str):
    """자세 A/B 생성. mode:
       table_vertical : 테이블 기준 수직으로 60mm 내림 (당초 계획)
       cam_perp       : 카메라 영상 '아래' 방향(광축과 수직)으로 60mm 이동
       joint1_rotate  : 1번 관절을 ±12° 돌려 좌우 두 장 (카메라가 베이스 축을 중심으로 호를 그림)
    """
    poseA = S.look_at(CAM_A, TARGET)
    if mode == "table_vertical":
        poseB = S.look_at(CAM_A + np.array([0, 0, -60.0]), TARGET + np.array([0, -10.0, 0]), roll_deg=1.0)
    elif mode == "cam_perp":
        ydir = poseA.R[1]                                      # cam y축(영상 아래)의 테이블 좌표 방향
        poseB = S.look_at(CAM_A + 60.0 * ydir, TARGET + np.array([0, -10.0, 0]), roll_deg=1.0)
    elif mode == "joint1_rotate":
        def rotz(p, deg):
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            return BASE + Rz @ (p - BASE)
        poseA = S.look_at(rotz(CAM_A, -12), rotz(TARGET, -12))
        poseB = S.look_at(rotz(CAM_A, +12), rotz(TARGET, +12), roll_deg=1.0)
    else:
        raise ValueError(mode)
    return poseA, poseB


def run_case(mode="cam_perp", textured=True, show=True):
    P, C = S.sample_scene(rng, step=0.5, textured_objects=textured)
    poseA, poseB = make_pair(mode)
    imgA, gtA = S.render(P, C, cam, poseA, rng=rng)
    imgB, gtB = S.render(P, C, cam, poseB, rng=rng)
    B_true = np.linalg.norm(poseA.cam_center_in_table() - poseB.cam_center_in_table())
    tc = poseA.R @ (poseB.cam_center_in_table() - poseA.cam_center_in_table())
    ang_axis = np.degrees(np.arccos(abs(tc[2]) / np.linalg.norm(tc)))
    print(f"\n=== 이동방식 {mode} | {'무늬 있는 물체' if textured else '무늬 없는 물체(흰 컵/단색 상자)'} | "
          f"베이스라인 {B_true:.1f}mm, 광축과의 각도 {ang_axis:.0f}° (90°가 이상적) ===")

    # 1. ArUco 자세
    t0 = time.time()
    eA, iA = estimate_pose_aruco(imgA, cam, marker_map)
    eB, iB = estimate_pose_aruco(imgB, cam, marker_map)
    t_aruco = (time.time() - t0) / 2
    for nm, est, gt, info in [("A", eA, poseA, iA), ("B", eB, poseB, iB)]:
        ang, pos = pose_err(est, gt)
        print(f"  ArUco {nm}: 마커 {info['markers_used']} 재투영 {info['reproj_err_px']:.2f}px | "
              f"각도오차 {ang:.3f}° 위치오차 {pos:.2f}mm  ({t_aruco*1000:.0f}ms/장)")
    # FK 흉내: 서보 오차
    fkA = S.perturb_pose(poseA, 1.5, 3.0, rng); fkB = S.perturb_pose(poseB, 1.5, 3.0, rng)
    print(f"  FK(서보오차) A: 각도오차 {pose_err(fkA, poseA)[0]:.2f}° / B: {pose_err(fkB, poseB)[0]:.2f}°")

    # 2. 스테레오 — 자세 소스별 비교
    t0 = time.time()
    eB_ref, rinfo = refine_relative_pose(imgA, imgB, cam, eA, eB)
    print(f"  특징점 정밀화: 매칭 {rinfo['matches']} 인라이어 {rinfo['inliers']} 회전변화 {rinfo['angle_change_deg']:.2f}° "
          f"적용={rinfo['refined']} ({(time.time()-t0)*1000:.0f}ms) → B 각도오차 {pose_err(eB_ref, poseB)[0]:.3f}° 위치오차 {pose_err(eB_ref, poseB)[1]:.2f}mm")
    results = {}
    for label, pa, pb in [("정답 자세", poseA, poseB), ("ArUco 자세", eA, eB), ("ArUco+정밀화", eA, eB_ref), ("FK 자세", fkA, fkB)]:
        t0 = time.time()
        res = stereo_pair(imgA, imgB, cam, pa, pb)
        dt = time.time() - t0
        valid = np.isfinite(res.disparity).mean() * 100
        print(f"  스테레오({label}): axis={res.axis} B={res.baseline_mm:.1f}mm 기준=cam{res.ref_index+1} "
              f"유효시차 {valid:.1f}% ({dt*1000:.0f}ms, {res.rect['min_disp']}..{res.rect['min_disp']+res.rect['num_disp']}px)")
        if len(res.points_table):
            evaluate(res.points_table, label)
        results[label] = res
    if results["ArUco 자세"].rect["zoom"] > 2.0 or np.isfinite(results["ArUco 자세"].disparity).mean() < 0.05:
        print(f"  → 이 이동 방식은 사용 불가: 정류 확대율 {results['ArUco 자세'].rect['zoom']:.1f}x "
              f"(베이스라인이 광축과 너무 가까워 영상 대부분이 잘림, 결과는 잡음)")
        return

    # 3. 높이 맵 (ArUco 자세 결과)
    res = results["ArUco+정밀화"]
    hm = build_height_map(res.points_table, cell_mm=5.0)
    truth, iou = hm_report(hm, "높이맵 ArUco+정밀화")
    hm_report(build_height_map(results["ArUco 자세"].points_table, cell_mm=5.0), "높이맵 ArUco만")
    hm_fk = build_height_map(results["FK 자세"].points_table, cell_mm=5.0)
    hm_report(hm_fk, "높이맵 FK")

    # 4. 단안 깊이 피팅 (가짜 단안 출력: 정답 역깊이의 affine + 노이즈)
    #    기준 카메라의 정답 깊이를 정류 좌표로 옮겨야 하므로, 간단히 '정류 전 기준 이미지'의 GT 를 remap
    Rr, Pr = res.rect["R_ref"], res.rect["P_ref"]
    gt_ref = gtA if res.ref_index == 0 else gtB
    mx, my = cv2.initUndistortRectifyMap(cam.K, cam.dist, Rr, Pr, cam.size, cv2.CV_32FC1)
    gt_rect = cv2.remap(np.nan_to_num(gt_ref, nan=0), mx, my, cv2.INTER_NEAREST)
    gt_rect[gt_rect <= 0] = np.nan
    # 정류 회전으로 Z 가 바뀌므로 정류계 Z 로 변환
    v, u = np.mgrid[0:cam.size[1], 0:cam.size[0]].astype(np.float32)
    # (근사) 정류 회전이 작으므로 원래 Z 를 그대로 사용 — 피팅 검증 목적엔 충분
    mono = 0.8 * (1.0 / gt_rect) + 0.0007 + rng.normal(0, 0.00008, gt_rect.shape)   # 상대 역깊이
    mono[~np.isfinite(gt_rect)] = np.nan
    s, t, metric_full = fit_mono_to_metric(mono, res.depth_ref)
    e = np.abs(metric_full - gt_rect); m = np.isfinite(e)
    stereo_cov = np.isfinite(res.depth_ref).mean() * 100; fused_cov = np.isfinite(metric_full).mean() * 100
    print(f"  단안 피팅: s={s:.4f} t={t:.5f} | 깊이오차 중앙값 {np.nanmedian(e):.1f}mm, 95% {np.nanpercentile(e, 95):.1f}mm | "
          f"커버리지 스테레오 {stereo_cov:.0f}% → 융합 {fused_cov:.0f}%")

    if show:
        fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
        ax[0, 0].imshow(cv2.cvtColor(imgA, cv2.COLOR_BGR2RGB)); ax[0, 0].set_title("frame A")
        ax[0, 1].imshow(cv2.cvtColor(imgB, cv2.COLOR_BGR2RGB)); ax[0, 1].set_title("frame B")
        im = ax[0, 2].imshow(res.disparity, cmap="turbo"); ax[0, 2].set_title(f"disparity ({res.axis}, ArUco+refined pose)")
        plt.colorbar(im, ax=ax[0, 2], fraction=0.04)
        ext = [hm.x0, hm.x0 + hm.height.shape[1] * hm.cell, hm.y0, hm.y0 + hm.height.shape[0] * hm.cell]
        im = ax[1, 0].imshow(hm.height, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=100)
        ax[1, 0].set_title("height map (ArUco + feature-refined pose)"); plt.colorbar(im, ax=ax[1, 0], fraction=0.04)
        im = ax[1, 1].imshow(hm_fk.height, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=100)
        ax[1, 1].set_title("height map (FK pose, 1.5° servo err)"); plt.colorbar(im, ax=ax[1, 1], fraction=0.04)
        ax[1, 2].imshow(truth, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=100)
        ax[1, 2].set_title(f"ground truth  (obstacle IoU={iou:.2f})")
        for a in ax[1]: a.set_xlabel("X (mm)"); a.set_ylabel("Y (mm)")
        plt.tight_layout()
        out = f"result_{mode}_{'textured' if textured else 'plain'}.png"
        plt.savefig(out, dpi=110); print(f"  → {out} 저장")
        cv2.imwrite(f"frameA_{mode}.png", imgA)


if __name__ == "__main__":
    for mode in ["table_vertical", "cam_perp", "joint1_rotate"]:
        run_case(mode, textured=True, show=(mode != "table_vertical"))
    run_case("joint1_rotate", textured=False)
