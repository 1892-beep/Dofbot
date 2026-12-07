#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""가속도를 바꿔 가며 팔을 움직여 보고, 떨림이 없는 가장 큰 가속도를 찾는다. Python 3.6 호환.

2026-11-26: 2번 서보와 브래킷에 유격이 있어, 출발·정지할 때 힘의 방향이 바뀌면서 팔이 떨린다(서보 축과 명령은 정상 -
diag_shake.py 측정). 유격은 못 없애므로 떨림이 안 보이는 가속도를 눈으로 찾아 sort_config.json 의 motion.ramp 로 옮긴다.

움직임은 l2_sort_v2 의 TrajRunner 와 같다: sort_core.profile 의 S커브(5차 다항식 가감속), 0.1초마다 0.01° 목표(write6_fine).
정한 관절들을 함께 --deg 만큼 갔다가 0.5초 쉬고 돌아오는 것이 한 번이다. 한 번 움직일 때마다 떨림을 평가하고 가속도를 바꾼다.

    python3 ~/src/tune_accel.py                                  # 계획만 출력 (팔과 통신하지 않음)
    python3 ~/src/tune_accel.py --execute                        # 2번을 25° , 30°/s, 가속도 60°/s² 부터
    python3 ~/src/tune_accel.py --execute --joints 2 3 4 --deg 20 --speed 45 --accel 100

한 번 움직인 뒤 입력 (평가와 명령을 한 줄에. 예: "3 -" = 심했다, 가속도를 낮춰 다시):
    평가   1 떨림 없음   2 조금   3 심함            (안 적어도 된다)
    명령   Enter 같은 값으로 다시   + 가속도 1.25배   - 가속도 1/1.25배   a 80 가속도를 80 으로
           s 30 속도를 30 으로     d 20 각도를 20 으로   q 끝
끝내면 평가한 값을 표로 보여 주고, '떨림 없음'으로 평가한 가장 큰 가속도에 해당하는 ramp 를 알려 준다.
기록은 ~/src/l2_sort_v2/runs/accel_날짜_시각.csv 에도 남는다 (git 에 올라가지 않음).

카메라로 재기 (2026-11-26 추가. 눈 대신 손목 카메라 영상이 흔들리는 크기로 본다 - 유격의 떨림은 서보 위치값에는 안 잡힌다)
    python3 ~/src/tune_accel.py --execute --measure                       # 가속도 30·60·120·200 을 두 번씩 움직이며 흔들림만 잰다
    python3 ~/src/tune_accel.py --execute --measure --levels 30 60 120 --speed 45
    python3 ~/src/tune_accel.py --execute --auto --limit 0.8 --accel 300  # 흔들림이 0.8 px 이하인 가장 큰 가속도를 스스로 찾는다
  흔들림 = 연속한 영상 사이의 화면 이동을 쌓은 궤적에서, 0.3초 창의 매끈한 곡선(3차)을 빼고 남은 떨림의 크기(640x480 화면 px, RMS).
  '멈춘 뒤' 는 가서 멈춘 직후와 돌아와 멈춘 직후(명령은 가만히 있는 구간), '움직이는 중' 은 이동 구간이다.
  '가만히' 는 움직이기 전 1초 동안의 값으로, 카메라 잡음의 크기다. 이 값보다 뚜렷이 커야 떨림이다.
  화면에 무늬가 있어야 한다(관측 자세에서 매트가 보이게). '무늬' 값이 0.1 아래면 믿기 어렵다. 초당 30장이라 15 Hz 넘는 떨림은 못 본다.
  --auto 의 --limit 는 먼저 --measure 로 재서, 눈에 거슬리지 않던 가속도의 '멈춘 뒤' 값보다 조금 크게 준다.
  기록: runs/accelcam_날짜_시각.csv (시도별 값), runs/accelcam_날짜_시각_frames.csv (영상마다의 화면 이동과 떨림)

명령 간격 바꿔 보기 (2026-11-26 첫 측정: 움직이는 중의 떨림은 명령 간격과 같은 10 Hz 에 몰려 있고 가속도보다 훨씬 컸다.
멈춘 뒤의 떨림은 약 12 Hz 로, 팔 자체가 흔들리기 쉬운 빠르기로 보인다. 둘이 가까워서 명령을 보내는 박자가 팔을 흔드는지 확인한다)
    python3 ~/src/tune_accel.py --execute --measure --levels 60 --tick 0.15                 # 0.15초마다 (이동 시간은 간격의 2배)
    python3 ~/src/tune_accel.py --execute --measure --levels 60 --tick 0.2
    python3 ~/src/tune_accel.py --execute --measure --levels 60 --tick 0.05 --noread        # 0.05초마다. 읽기를 끼우면 간격을 못 지켜 감시 없이
  출력의 '명령 박자 성분' 은 움직이는 중의 떨림 가운데 명령 간격과 같은 빠르기(1 / 간격 Hz)의 진폭이다.
  --noread 는 움직이는 중의 감시(예상과 15° 차이면 정지)를 끄고 끝에서만 확인한다. 측정할 때만, 지켜보면서 쓴다.

가속도와 ramp: 최고 가속도 = 1.875 x 속도 / ramp (S커브). sort_config.json 에는 ramp(초)를 적는다.
ramp 는 속도와 상관없이 같은 시간이므로, 쓰려는 가장 빠른 속도(--speed)에서 찾은 값을 적으면 더 느린 구간은 그보다 완만하다.

2·3·4번은 그리퍼 끝이 올라가는 방향으로만 움직이고, 기구학으로 계산한 끝 높이가 낮아지면 실행하지 않는다. 관측 자세에서 실행한다.
src/CLAUDE.md 이동 규칙의 예외(여러 관절 write6, 속도 상한은 l2_sort_v2 의 motion.max_speed 와 같은 45°/s). hardware.lock 단독 점유,
읽은 직후 같은 서보 쓰기 방지, 움직이는 중 읽은 값이 예상과 15° 넘게 다르거나 못 읽으면 읽은 위치에 멈춤은 지킨다.
servo_ui·sort_ui 는 닫고 실행한다.
"""
from __future__ import print_function
import argparse
import datetime
import io
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("servo_ui", os.path.join("calib", "homography"), "l2_sort_v2"):
    sys.path.insert(0, os.path.join(HERE, sub))

REST = 0.5                    # 가서 쉬는 시간 (초). 카메라로 잴 때는 --rest (기본 0.9) 를 쓴다
TOL = 15.0                    # 움직이는 중 읽은 값과 예상의 차이 허용 (deg)
SPEED_TOP = 45.0              # 속도 상한 (deg/s)
ACCEL_RANGE = (10.0, 400.0)   # 최고 가속도 범위 (deg/s²)
STEP = 1.25                   # + / - 한 번에 바꾸는 비율
RATING = {1: "떨림 없음", 2: "조금", 3: "심함"}


def ramp_of(speed, accel):
    """S커브에서 최고 가속도가 accel 이 되는 가감속 시간 (초)"""
    return 1.875 * speed / accel


def tip_z(s5):
    import dofbot_kin as K
    return K.fk(K.servo_to_q([float(v) for v in s5]))[2]


def pick_signs(start, joints, deg, limits):
    """관절마다 움직일 방향. 2·3·4번은 끝이 올라가는 쪽, 그 밖은 범위 여유가 있는 쪽. 함께 움직였을 때 끝이 내려가면 None"""
    s5 = [start[j] for j in (1, 2, 3, 4, 5)]
    z0 = tip_z(s5)
    signs = {}
    for j in joints:
        ok = [s for s in (+1, -1) if limits[j][0] + 2 <= start[j] + s * deg <= limits[j][1] - 2]
        if not ok:
            return None, "%d번 %d° 에서는 %.0f° 를 움직일 여유가 없습니다" % (j, start[j], deg)
        if j in (2, 3, 4):
            def low(s, j=j):
                q = list(s5)
                q[j - 1] = start[j] + s * deg
                return tip_z(q)
            ok.sort(key=lambda s: -low(s))
        signs[j] = ok[0]
    zs = []
    for k in range(0, 11):
        q = list(s5)
        for j in joints:
            q[j - 1] = start[j] + signs[j] * deg * k / 10.0
        zs.append(tip_z(q))
    if min(zs) < z0 - 3.0 or min(zs) < 50.0:
        return None, "그리퍼 끝이 %.0f mm 까지 내려갑니다 (지금 %.0f mm). 관절이나 각도를 바꾸세요" % (min(zs), z0)
    return signs, "끝 높이 %.0f ~ %.0f mm" % (min(zs), max(zs))


class CamRec(threading.Thread):
    """손목 카메라(/dev/video0, 640x480)를 계속 읽다가, 켜져 있는 동안의 영상을 320x240 흑백으로 시각과 함께 모은다"""
    scale = 2.0                                                        # 모은 영상의 1 px = 화면 2 px

    def __init__(self, dev=0):
        threading.Thread.__init__(self)
        self.daemon = True
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(dev)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            raise RuntimeError("카메라를 열 수 없습니다 (sort_ui 등 다른 프로그램이 쓰는 중인지 확인)")
        for _ in range(5):
            self.cap.read()                                            # 버퍼에 남은 이전 영상 버리기
        self.frames, self.on, self.quit = [], False, False

    def grab(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        gray = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY)
        return self.cv2.resize(gray, (320, 240), interpolation=self.cv2.INTER_AREA)

    def run(self):
        while not self.quit:
            g = self.grab()
            t = time.monotonic()
            if g is None:
                time.sleep(0.02)
            elif self.on:
                self.frames.append((t, g))

    def begin(self):
        self.frames, self.on = [], True

    def end(self):
        self.on = False
        time.sleep(0.05)
        return list(self.frames)

    def plan(self, stops, accel):
        pass

    def shutdown(self):
        self.quit = True
        self.join(2)
        self.cap.release()


class FakeCam(CamRec):
    """가짜 팔용 카메라: 무늬 그림을 관절 각도만큼 옮겨 보여 주고, 멈춘 직후에는 가속도에 비례한 7 Hz 떨림을 더한다 (흐름 확인용)"""

    def __init__(self, arm, start):
        threading.Thread.__init__(self)
        self.daemon = True
        import cv2
        import numpy as np
        self.cv2, self.np, self.arm, self.home = cv2, np, arm, start
        rnd = np.random.RandomState(1)
        self.tex = cv2.GaussianBlur((rnd.rand(700, 900) * 255).astype(np.float32), (0, 0), 2.0)
        self.frames, self.on, self.quit = [], False, False
        self.stops, self.amp = [], 0.0

    def plan(self, stops, accel):
        self.stops, self.amp = list(stops), accel / 150.0            # 모은 영상 px (화면 px 는 2배)

    def grab(self):
        import math
        np, cv2 = self.np, self.cv2
        time.sleep(1 / 30.0)
        t = time.monotonic()
        dx = sum(3.0 * (self.arm.angle(j) - self.home[j]) for j in (1, 5))
        dy = sum(3.0 * (self.arm.angle(j) - self.home[j]) for j in (2, 3, 4))
        for ts in self.stops:
            if t >= ts:
                dy += self.amp * math.exp(-(t - ts) / 0.25) * math.sin(2 * math.pi * 7.0 * (t - ts))
        m = np.float32([[1, 0, -(290 + dx)], [0, 1, -(230 + dy)]])
        out = cv2.warpAffine(self.tex, m, (320, 240), flags=cv2.INTER_LINEAR)
        return np.clip(out + np.random.randn(240, 320) * 1.0, 0, 255).astype(np.uint8)

    def shutdown(self):
        self.quit = True
        self.join(2)


def track(frames, scale):
    """영상들의 (시각, 쌓은 화면 이동 px (N, 2), 무늬 값 중앙). 연속한 두 영상의 이동은 위상 상관(phaseCorrelate)으로 구한다"""
    import cv2
    import numpy as np
    win = cv2.createHanningWindow((320, 240), cv2.CV_32F)
    t = np.array([f[0] for f in frames])
    pos, resp, cur = [(0.0, 0.0)], [], np.float32(frames[0][1])
    for _, g in frames[1:]:
        nxt = np.float32(g)
        (dx, dy), r = cv2.phaseCorrelate(cur, nxt, win)
        pos.append((pos[-1][0] + scale * dx, pos[-1][1] + scale * dy))
        resp.append(r)
        cur = nxt
    return t, np.array(pos), float(np.median(resp)) if resp else 0.0


def wobble(t, pos, width=9, order=3):
    """궤적에서 매끈한 움직임을 뺀 떨림 (N, 2). 영상 width 장(약 0.3초) 창마다 order 차 곡선으로 맞춘 값을 뺀다.
    계획한 움직임과 멈출 때의 느린 자리 잡기는 곡선이 따라가고, 그보다 빠른 흔들림(약 4 Hz 이상)이 남는다."""
    import numpy as np
    n, half = len(t), width // 2
    out = np.zeros_like(pos)
    if n < width:
        return out
    for i in range(n):
        a = min(max(0, i - half), n - width)
        tt = t[a:a + width] - t[i]
        for k in (0, 1):
            out[i, k] = pos[i, k] - np.polyval(np.polyfit(tt, pos[a:a + width, k], order), 0.0)
    return out


def tone(t, res, spans, freq, width=1.0):
    """spans 안의 떨림에서 freq Hz 근처(± width) 성분의 진폭 px 과, 가장 큰 성분의 (Hz, 진폭). 구간마다 구해 평균한다"""
    import numpy as np
    at, top = [], []
    for a, b in spans:
        sel = (t >= a) & (t <= b)
        n = int(sel.sum())
        if n < 20:
            continue
        fs = (n - 1) / (t[sel][-1] - t[sel][0])
        w = np.hanning(n)
        f = np.fft.rfftfreq(n, 1.0 / fs)
        amp = np.zeros(len(f))
        for k in (0, 1):
            e = res[sel, k] - res[sel, k].mean()
            amp = np.maximum(amp, np.abs(np.fft.rfft(e * w)) / (w.sum() / 2.0))
        near = (f >= freq - width) & (f <= freq + width)
        at.append(float(amp[near].max()) if near.any() else 0.0)     # 영상이 초당 30장이면 15 Hz 위는 볼 수 없다
        i = int(np.argmax(amp[1:])) + 1
        top.append((float(f[i]), float(amp[i])))
    if not at:
        return None, (None, None)
    best = max(top, key=lambda x: x[1])
    return sum(at) / len(at), best


def rms_in(t, res, spans):
    """spans [(시작, 끝)] 안에서 떨림 크기의 (RMS, 최대-최소) px"""
    import numpy as np
    sel = np.zeros(len(t), bool)
    for a, b in spans:
        sel |= (t >= a) & (t <= b)
    if sel.sum() < 4:
        return None, None
    mag = np.hypot(res[sel, 0], res[sel, 1])
    return float(np.sqrt((mag ** 2).mean())), float(max(res[sel, 0].max() - res[sel, 0].min(), res[sel, 1].max() - res[sel, 1].min()))


def cam_trial(bus, C, cam, start, signs, deg, speed, accel, opt, rest, frames_out, label):
    """카메라를 켠 채 한 번 갔다가 돌아오고, 흔들림 값을 돌려준다"""
    cam.begin()
    ev = {}
    dur, worst, late = run_once(bus, C, start, signs, deg, speed, accel, opt, rest=rest, events=ev, cam=cam)
    frames = cam.end()
    if len(frames) < 20:
        raise RuntimeError("영상이 %d장뿐입니다 - 카메라를 확인하세요" % len(frames))
    t, pos, resp = track(frames, cam.scale)
    res = wobble(t, pos)
    after, after_pp = rms_in(t, res, [(ev["far"], ev["far"] + rest), (ev["back"], ev["back"] + rest)])
    moving = [(ev["t0"], ev["far"]), (ev["far"] + rest, ev["back"])]
    move, _ = rms_in(t, res, moving)
    beat, (move_hz, move_amp) = tone(t, res, moving, 1.0 / float(opt["tick"]))
    _, (rest_hz, rest_amp) = tone(t, res, [(ev["far"], ev["far"] + rest), (ev["back"], ev["back"] + rest)], 12.0)
    for i in range(len(t)):
        phase = "멈춘 뒤" if (ev["far"] <= t[i] <= ev["far"] + rest or ev["back"] <= t[i] <= ev["back"] + rest) else "움직이는 중"
        frames_out.append((label, t[i] - ev["t0"], phase, pos[i, 0], pos[i, 1], res[i, 0], res[i, 1]))
    fps = (len(t) - 1) / (t[-1] - t[0])
    return dict(after=after, after_pp=after_pp, move=move, resp=resp, fps=fps, worst=worst, late=late, dur=dur,
                beat=beat, move_hz=move_hz, move_amp=move_amp, rest_hz=rest_hz, rest_amp=rest_amp)


def still_noise(cam, seconds=1.0):
    """가만히 있을 때의 흔들림 값 (카메라 잡음) px RMS, 무늬 값"""
    cam.begin()
    time.sleep(seconds)
    frames = cam.end()
    if len(frames) < 12:
        raise RuntimeError("영상이 %d장뿐입니다 - 카메라를 확인하세요" % len(frames))
    t, pos, resp = track(frames, cam.scale)
    rms, _ = rms_in(t, wobble(t, pos), [(t[0], t[-1])])
    return rms, resp


def run_once(bus, C, start, signs, deg, speed, accel, opt, rest=REST, events=None, cam=None):
    """갔다가 돌아오기 한 번. (걸린 시간, 예상과의 차이 최대, 늦은 명령 수)
    events 를 주면 시작·가서 멈춘·돌아와 멈춘 시각(time.monotonic)을 적는다. 돌아온 뒤에도 rest 만큼 기다린다."""
    from arm_io import JOINTS
    tick, ahead, min_dur = float(opt["tick"]), float(opt["ahead"]), float(opt["min_dur"])
    ramp = ramp_of(speed, accel)
    one, dist = C.profile(deg, speed, ramp, min_dur, True)
    dur = 2 * one + rest
    ahead_ms = int(ahead * 1000)

    def where(t):
        d = dist(t) if t <= one + rest else deg - dist(t - one - rest)
        vals = {j: float(start[j]) for j in JOINTS}
        for j, s in signs.items():
            vals[j] += s * d
        return vals

    joint, worst, late = 1, 0.0, 0
    t0 = time.monotonic()
    if events is not None:
        events.update(t0=t0, far=t0 + one, back=t0 + dur)
    if cam is not None:
        cam.plan([t0 + one, t0 + dur], accel)
    while True:
        now = time.monotonic()
        t = now - t0
        C.write6_fine(bus, where(t + ahead), ahead_ms)
        if t >= dur:
            break
        if not opt.get("noread"):
            r = bus.read(joint)                                       # TrajRunner 처럼 매 간격 관절 하나씩 감시
            want = where(time.monotonic() - t0)[joint]
            if r["status"] != "ok" or (joint != 6 and abs(r["angle"] - want) > TOL):
                allr = bus.read_all()
                if all(x["status"] == "ok" for x in allr.values()):
                    bus.write6({q: int(allr[q]["angle"]) for q in JOINTS}, 200)
                raise RuntimeError("%d번 예상 %.0f° 인데 %s° (%s) - 읽은 위치에 멈춤" % (joint, want, r["angle"], r["status"]))
            if joint != 6:
                worst = max(worst, abs(r["angle"] - want))
            joint = joint % 6 + 1
        spent = time.monotonic() - now
        if spent > 1.5 * tick:
            late += 1
        time.sleep(max(0.0, tick - spent))
    bus.write6({j: int(start[j]) for j in JOINTS}, 300)
    time.sleep(max(0.6, rest + 0.1))
    end = bus.read_all()
    bad = [j for j in JOINTS if end[j]["status"] != "ok" or abs(end[j]["angle"] - start[j]) > 4]
    if bad:
        raise RuntimeError("처음 자리로 못 돌아온 관절 %s - servo_ui 로 확인하세요" % bad)
    return dur, worst, late


def cam_mode(a, bus, C, cam, start, signs, joints, opt):
    """--measure / --auto: 카메라로 흔들림을 재며 가속도를 바꾼다"""
    deg, speed = a.deg, a.speed
    time.sleep(0.5)
    noise, resp = still_noise(cam)
    print("\n가만히 있을 때: 흔들림 %.2f px (카메라 잡음), 무늬 %.2f%s" % (noise, resp, "" if resp >= 0.1 else "  <- 무늬가 약합니다. 매트가 보이게 하세요"))
    rows, frames_out = [], []

    def level(accel):
        vals = []
        for k in range(a.repeat):
            m = cam_trial(bus, C, cam, start, signs, deg, speed, accel, opt, a.rest, frames_out, "%.0f-%d" % (accel, k + 1))
            rows.append(dict(m, accel=accel, ramp=ramp_of(speed, accel), n=k + 1))
            vals.append(m["after"])
            print("  가속도 %4.0f°/s² (ramp %.2f초) %d번째: 멈춘 뒤 %.2f px (최대-최소 %.1f, 가장 큰 성분 %s), 움직이는 중 %.2f px (명령 박자 %.0f Hz 성분 %s, 가장 큰 성분 %s)"
                  " | 무늬 %.2f, 초당 %.0f장, 늦은 명령 %d번, 예상과의 차이 최대 %.0f°"
                  % (accel, ramp_of(speed, accel), k + 1, m["after"], m["after_pp"],
                     "%.0f Hz %.2f px" % (m["rest_hz"], m["rest_amp"]) if m["rest_hz"] else "-", m["move"] or 0, 1.0 / float(opt["tick"]),
                     ("%.2f px" % m["beat"] if m["beat"] is not None else "-") if 1.0 / float(opt["tick"]) <= 14 else "영상으로는 못 봄(15 Hz 위)",
                     "%.0f Hz %.2f px" % (m["move_hz"], m["move_amp"]) if m["move_hz"] else "-",
                     m["resp"], m["fps"], m["late"], m["worst"]))
        return max(vals)

    found = None
    try:
        if a.measure:
            for accel in a.levels:
                level(accel)
        else:
            accel = a.accel
            while accel >= ACCEL_RANGE[0]:
                worst = level(accel)
                if worst <= a.limit:
                    found = accel
                    break
                accel = accel / STEP
    finally:
        save_cam(a, joints, speed, deg, noise, rows, frames_out)
    print("\n요약 (속도 %.0f°/s, %s번 %.0f°, 명령 간격 %.2f초·이동 시간 %.2f초%s. 가만히 있을 때 %.2f px)"
          % (speed, " ".join(str(j) for j in joints), deg, float(opt["tick"]), float(opt["ahead"]), ", 감시 없음" if opt.get("noread") else "", noise))
    for accel in sorted(set(r["accel"] for r in rows)):
        mine = [r for r in rows if r["accel"] == accel]
        print("  가속도 %4.0f°/s² (ramp %.2f초): 멈춘 뒤 %s px, 움직이는 중 %s px (명령 박자 성분 %s px)"
              % (accel, mine[0]["ramp"], " / ".join("%.2f" % r["after"] for r in mine), " / ".join("%.2f" % (r["move"] or 0) for r in mine),
                 " / ".join("%.2f" % (r["beat"] or 0) for r in mine)))
    if a.auto:
        if found is None:
            print("가속도 %.0f°/s² 까지 내려도 %.2f px 를 넘습니다. --limit 를 키우거나 속도를 낮추세요." % (ACCEL_RANGE[0], a.limit))
        else:
            print("흔들림 %.2f px 이하인 가장 큰 가속도(시도한 것 중): %.0f°/s²  ->  sort_config.json 의 motion 에  \"ramp\": %.2f  (--speed %.0f 이하)"
                  % (a.limit, found, round(ramp_of(speed, found) + 0.005, 2), speed))


def save_cam(a, joints, speed, deg, noise, rows, frames_out):
    if a.fake or not rows:
        return
    try:
        d = os.path.join(HERE, "l2_sort_v2", "runs")
        if not os.path.isdir(d):
            os.makedirs(d)
        base = os.path.join(d, "accelcam_%s" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        with io.open(base + ".csv", "w", encoding="utf-8") as f:
            f.write(u"관절,각도,속도,가속도,ramp,순번,멈춘 뒤 px,멈춘 뒤 최대-최소,움직이는 중 px,무늬,초당 장수,가만히 px,예상과의 차이 최대,"
                    u"명령 간격,이동 시간,감시,명령 박자 성분 px,움직이는 중 가장 큰 Hz,그 진폭,멈춘 뒤 가장 큰 Hz,그 진폭,늦은 명령\n")
            for r in rows:
                f.write(u"%s,%.0f,%.0f,%.1f,%.3f,%d,%.3f,%.2f,%.3f,%.3f,%.1f,%.3f,%.0f,%.3f,%.3f,%s,%.3f,%.1f,%.3f,%.1f,%.3f,%d\n"
                        % (" ".join(str(j) for j in joints), deg, speed, r["accel"], r["ramp"], r["n"], r["after"], r["after_pp"], r["move"] or 0,
                           r["resp"], r["fps"], noise, r["worst"], a.tick_used, a.ahead_used, "없음" if a.noread else "있음", r["beat"] or 0,
                           r["move_hz"] or 0, r["move_amp"] or 0, r["rest_hz"] or 0, r["rest_amp"] or 0, r["late"]))
        with io.open(base + "_frames.csv", "w", encoding="utf-8") as f:
            f.write(u"시도,시각,구간,화면 x,화면 y,떨림 x,떨림 y\n")
            for row in frames_out:
                f.write(u"%s,%.4f,%s,%.2f,%.2f,%.3f,%.3f\n" % row)
        print("기록 저장: %s.csv, %s_frames.csv" % (base, os.path.basename(base)))
    except (IOError, OSError) as e:
        print("저장 실패: %s" % e)


def ask(prompt):
    try:
        return input(prompt)
    except EOFError:
        return "q"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true", help="실제로 팔을 움직인다")
    p.add_argument("--joints", nargs="+", type=int, default=[2], choices=[1, 2, 3, 4, 5], help="함께 움직일 관절 (기본 2)")
    p.add_argument("--deg", type=float, default=25.0, help="움직일 각도 (기본 25, 5~40)")
    p.add_argument("--speed", type=float, default=30.0, help="deg/s (기본 30, 5~45)")
    p.add_argument("--accel", type=float, default=60.0, help="처음 최고 가속도 deg/s² (기본 60 = 30°/s 에서 ramp 0.94초)")
    p.add_argument("--measure", action="store_true", help="카메라로 흔들림만 잰다 (--levels 의 가속도를 --repeat 번씩)")
    p.add_argument("--auto", action="store_true", help="카메라로 재면서 흔들림이 --limit 이하인 가장 큰 가속도를 찾는다 (--accel 에서 내려감)")
    p.add_argument("--levels", nargs="+", type=float, default=[30.0, 60.0, 120.0, 200.0], help="--measure 에서 잴 가속도들 deg/s²")
    p.add_argument("--repeat", type=int, default=2, help="가속도마다 되풀이 횟수 (기본 2, 1~5)")
    p.add_argument("--limit", type=float, default=None, help="--auto 에서 허용할 '멈춘 뒤' 흔들림 px RMS")
    p.add_argument("--rest", type=float, default=0.9, help="카메라로 잴 때 멈춰서 기다리는 시간 초 (기본 0.9)")
    p.add_argument("--cam", type=int, default=0, help="카메라 번호 (기본 0 = /dev/video0)")
    p.add_argument("--tick", type=float, default=None, help="명령 간격 초 (기본은 sort_config.json 의 값 0.1). 0.03~0.5")
    p.add_argument("--ahead", type=float, default=None, help="몇 초 뒤의 위치를 목표로 보낼지 = 이동 시간 (기본: --tick 을 주면 그 2배, 아니면 sort_config.json 의 값)")
    p.add_argument("--noread", action="store_true", help="움직이는 중의 감시 읽기를 끈다 (0.1초보다 짧은 간격을 잴 때만. 끝에서만 확인)")
    p.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.measure and a.auto:
        sys.exit("--measure 와 --auto 는 하나만 고릅니다.")
    if a.auto and (a.limit is None or a.limit <= 0):
        sys.exit("--auto 에는 --limit (허용할 '멈춘 뒤' 흔들림 px) 가 필요합니다. 먼저 --measure 로 재 보세요.")
    if not (1 <= a.repeat <= 5 and 0.5 <= a.rest <= 2.0 and all(ACCEL_RANGE[0] <= v <= ACCEL_RANGE[1] for v in a.levels)):
        sys.exit("값 범위: --repeat 1~5, --rest 0.5~2.0, --levels %.0f~%.0f" % ACCEL_RANGE)
    if not (5 <= a.deg <= 40 and 5 <= a.speed <= SPEED_TOP and ACCEL_RANGE[0] <= a.accel <= ACCEL_RANGE[1]):
        sys.exit("값 범위: --deg 5~40, --speed 5~%.0f, --accel %.0f~%.0f" % (SPEED_TOP, ACCEL_RANGE[0], ACCEL_RANGE[1]))
    joints = sorted(set(a.joints))
    print("계획: %s번을 함께 %.0f° 갔다가 돌아옴. 속도 %.0f°/s, 처음 가속도 %.0f°/s² (ramp %.2f초)"
          % (" ".join(str(j) for j in joints), a.deg, a.speed, a.accel, ramp_of(a.speed, a.accel)))
    if a.measure:
        print("카메라로 재기: 가속도 %s 를 %d번씩, 멈춰서 %.1f초씩 기다림" % (" ".join("%.0f" % v for v in a.levels), a.repeat, a.rest))
    if a.auto:
        print("카메라로 찾기: 가속도 %.0f 에서 내려가며 '멈춘 뒤' 흔들림이 %.2f px 이하인 값을 찾음 (값마다 %d번)" % (a.accel, a.limit, a.repeat))
    if not a.execute:
        print("계획만 출력했습니다 (--execute 로 실행).")
        return
    import sort_core as C
    from arm_io import ServoBus, make_arm, JOINTS, LIMITS
    opt = dict(C.MOTION)
    opt.update((C.load_config().get("motion") or {}))
    if a.tick is not None:
        opt["tick"], opt["ahead"] = a.tick, 2 * a.tick
    if a.ahead is not None:
        opt["ahead"] = a.ahead
    if not (0.03 <= float(opt["tick"]) <= 0.5 and 0.03 <= float(opt["ahead"]) <= 1.5):
        sys.exit("값 범위: --tick 0.03~0.5, --ahead 0.03~1.5")
    if float(opt["tick"]) < 0.09 and not a.noread:
        sys.exit("명령 간격이 0.09초보다 짧으면 감시 읽기(한 번에 최대 약 60 ms)를 끼울 수 없습니다. --noread 를 함께 주세요 (감시 없이 끝에서만 확인).")
    opt["noread"] = bool(a.noread)
    a.tick_used, a.ahead_used = float(opt["tick"]), float(opt["ahead"])
    print("sort_config.json: ramp %.2f초 (%.0f°/s 에서 최고 가속도 %.0f°/s²), 명령 간격 %.2f초, 이동 시간 %.2f초"
          % (float(opt["ramp"]), a.speed, 1.875 * a.speed / float(opt["ramp"]), float(opt["tick"]), float(opt["ahead"])))
    lock = None
    if a.fake:
        arm = C.fake_arm_factory([90, 130, 38, -39, 90, 4])()
    else:
        import fcntl
        from servo_worker import HARDWARE_LOCK
        if os.path.isfile(HARDWARE_LOCK):
            lock = open(HARDWARE_LOCK, "r")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (IOError, OSError):
                sys.exit("다른 프로그램이 팔과 통신 중입니다(hardware.lock). servo_ui·sort_ui 를 닫으세요.")
        arm = make_arm()
    bus = ServoBus(arm)
    trials = []
    deg, speed, accel = a.deg, a.speed, a.accel
    try:
        first = bus.read_all()
        if any(r["status"] != "ok" for r in first.values()):
            sys.exit("각도를 읽지 못한 관절이 있어 움직이지 않습니다: %s" % {j: r["status"] for j, r in first.items()})
        start = {j: int(first[j]["angle"]) for j in JOINTS}
        if any(not LIMITS[j][0] <= start[j] <= LIMITS[j][1] for j in JOINTS):
            sys.exit("범위 밖에 있는 관절이 있어 움직이지 않습니다: %s" % start)
        signs, note = pick_signs(start, joints, deg, LIMITS)
        if signs is None:
            sys.exit("움직이지 않습니다: %s" % note)
        print("현재 각도 1~6번: %s" % [start[j] for j in JOINTS])
        print("움직일 목표: %s (%s)" % (", ".join("%d번 %d -> %d°" % (j, start[j], start[j] + signs[j] * deg) for j in joints), note))
        if not a.fake and ask("팔 주변(위·옆)을 비우고, 움직이려면 MOVE 입력: ").strip() != "MOVE":
            sys.exit("취소했습니다.")
        if a.measure or a.auto:
            cam = FakeCam(arm, start) if a.fake else CamRec(a.cam)
            cam.start()
            try:
                cam_mode(a, bus, C, cam, start, signs, joints, opt)
            finally:
                cam.shutdown()
            return
        while True:
            ramp = ramp_of(speed, accel)
            print("\n[%d] 속도 %.0f°/s, 최고 가속도 %.0f°/s² (ramp %.2f초), %.0f°" % (len(trials) + 1, speed, accel, ramp, deg))
            dur, worst, late = run_once(bus, C, start, signs, deg, speed, accel, opt)
            print("    %.1f초 걸림, 예상과의 차이 최대 %.0f°, 늦은 명령 %d번" % (dur, worst, late))
            trial = dict(speed=speed, accel=accel, ramp=ramp, deg=deg, rate=None, worst=worst)
            trials.append(trial)
            words = ask("    평가(1 없음 2 조금 3 심함)와 명령(Enter 다시, + , - , a 값, s 값, d 값, q): ").split()
            if words and words[0] in ("1", "2", "3"):
                trial["rate"] = int(words.pop(0))
            if not words:
                continue
            cmd = words[0].lower()
            try:
                if cmd == "q":
                    break
                elif cmd == "+":
                    accel = accel * STEP
                elif cmd == "-":
                    accel = accel / STEP
                elif cmd == "a":
                    accel = float(words[1])
                elif cmd == "s":
                    speed = float(words[1])
                elif cmd == "d":
                    new = float(words[1])
                    s2, note = pick_signs(start, joints, new, LIMITS)
                    if s2 is None or not 5 <= new <= 40:
                        print("    각도 %.0f° 는 쓸 수 없습니다: %s" % (new, note if s2 is None else "5~40 밖"))
                    else:
                        deg, signs = new, s2
                else:
                    print("    모르는 명령 '%s' - 같은 값으로 다시 합니다." % cmd)
            except (IndexError, ValueError):
                print("    값을 읽지 못했습니다 - 같은 값으로 다시 합니다.")
            speed = min(SPEED_TOP, max(5.0, speed))
            accel = min(ACCEL_RANGE[1], max(ACCEL_RANGE[0], accel))
    except RuntimeError as e:
        print("[정지] %s" % e)
    except KeyboardInterrupt:
        print("\n[중단] 팔은 마지막 명령 위치에 있습니다.")
    finally:
        bus.close()
        if lock:
            lock.close()
    if not trials or a.measure or a.auto:
        return
    print("\n시도한 값")
    for k, t in enumerate(trials, 1):
        print("  [%d] 속도 %.0f°/s, 가속도 %4.0f°/s², ramp %.2f초, %.0f° : %s" % (k, t["speed"], t["accel"], t["ramp"], t["deg"], RATING.get(t["rate"], "평가 없음")))
    good = [t for t in trials if t["rate"] == 1]
    if good:
        top_speed = max(t["speed"] for t in good)
        best = max((t for t in good if t["speed"] == top_speed), key=lambda t: t["accel"])
        worse = [t["accel"] for t in trials if t["rate"] in (2, 3) and t["speed"] == top_speed and t["accel"] > best["accel"]]
        print("\n'떨림 없음' 가운데 가장 큰 가속도: %.0f°/s² (속도 %.0f°/s)%s" % (
            best["accel"], best["speed"], ", 그 위로는 %.0f°/s² 부터 떨림" % min(worse) if worse else ""))
        print("sort_config.json 의 motion 에  \"ramp\": %.2f  를 적고 sort_ui.py 를 --speed %.0f 이하로 실행하세요." % (round(best["ramp"] + 0.005, 2), best["speed"]))
        print("(같은 ramp 에서 더 느린 속도는 가속도가 그만큼 작습니다. 여러 번 되풀이해 같은 평가가 나오는지 확인한 값을 쓰세요.)")
    else:
        print("\n'떨림 없음'(1)으로 평가한 시도가 없습니다. 가속도를 더 낮추거나(-) 속도를 낮춰(s 값) 다시 해 보세요.")
    if not a.fake:
        try:
            d = os.path.join(HERE, "l2_sort_v2", "runs")
            if not os.path.isdir(d):
                os.makedirs(d)
            path = os.path.join(d, "accel_%s.csv" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
            with io.open(path, "w", encoding="utf-8") as f:
                f.write(u"순번,관절,각도,속도,가속도,ramp,평가,예상과의 차이 최대\n")
                for k, t in enumerate(trials, 1):
                    f.write(u"%d,%s,%.0f,%.0f,%.1f,%.3f,%s,%.0f\n" % (k, " ".join(str(j) for j in joints), t["deg"], t["speed"], t["accel"], t["ramp"],
                                                                 t["rate"] if t["rate"] else "", t["worst"]))
            print("기록 저장: %s" % path)
        except (IOError, OSError) as e:
            print("저장 실패: %s" % e)


if __name__ == "__main__":
    main()
