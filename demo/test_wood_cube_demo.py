"""원목 시연의 실제 제어 코드와 읽은 직후 같은 서보의 쓰기를 무시하는 가짜 보드를 함께 시험한다."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import wood_cube_demo as demo

sdk = types.ModuleType("Arm_Lib")


def no_hardware():
    raise AssertionError("시험 중 실제 장치 접근")


sdk.Arm_Device = no_hardware
with patch.dict(sys.modules, {"Arm_Lib": sdk}):
    import arm_demo
    import arm_motion


class Clock:
    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, seconds):
        self.now += seconds


class Board:
    def __init__(self, clock, grip=131):
        self.clock = clock
        self.bus, self.addr = self, 21
        self.angles = dict(enumerate([93, 50, 45, 2, 90, grip], 1))
        self.trajectory = {}
        self.writes = []
        self.ignored = []
        self.stuck = None
        self.bad_read = None
        self.last_read = None
        self.closed = False
        self.loaded_grip = 133

    def close(self):
        self.closed = True

    def angle(self, j):
        if j not in self.trajectory:
            return self.angles[j]
        start, goal, t0, duration = self.trajectory[j]
        fraction = min(1.0, (self.clock.time() - t0) / duration)
        return start + fraction * (goal - start)

    def write_byte_data(self, addr, register, value):
        if addr != self.addr or not 0x31 <= register <= 0x36 or value != 0:
            raise AssertionError("unexpected register write")

    def read_word_data(self, addr, register):
        j = register - 0x30
        self.last_read = j
        if j == self.bad_read:
            return 0
        lo, hi = arm_demo.RAW_RANGE.get(j, arm_demo.DEFAULT_RAW)
        upper = arm_demo.LIMITS[j][1]
        angle = self.angle(j)
        ratio = (upper-angle if j in arm_demo.INVERTED else angle) / upper
        raw = round(lo + ratio*(hi-lo))
        return (raw & 255) << 8 | (raw >> 8)

    def Arm_serial_servo_write(self, j, target, ms):
        assert type(target) is int and type(ms) is int
        self.writes.append((j, target))
        if self.last_read == j or self.stuck == j:
            self.ignored.append(j)
        else:
            # 원목을 누르면 135°를 명령해도 실제 각도는 133°에 머물 수 있다.
            achieved = self.loaded_grip if (j, target) == (6, 135) else target
            self.trajectory[j] = (self.angle(j), achieved, self.clock.time(), ms/1000.0)
        self.last_read = None

    def Arm_serial_servo_write6(self, *args):
        raise AssertionError("시연 중 움직이지 않는 축의 명령을 덮어씀")


class WoodCubeTest(unittest.TestCase):
    def setUp(self):
        modules = patch.dict(sys.modules, {"Arm_Lib": sdk, "arm_demo": arm_demo, "arm_motion": arm_motion})
        modules.start()
        self.addCleanup(modules.stop)
        self.clock = Clock()
        self.arm = Board(self.clock)
        self.route = demo.load_route(demo.DEFAULT_PLAN)
        for module in (arm_demo, arm_motion):
            clock_patch = patch.object(module, "time", self.clock)
            clock_patch.start()
            self.addCleanup(clock_patch.stop)
        quiet = contextlib.redirect_stderr(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def run_arm(self, decisions=(True, True)):
        replies = iter(decisions)
        demo.run_demo(self.arm, self.route, lambda _text, _word: next(replies))

    def test_complete_loaded_grip_and_reverse_every_sample(self):
        self.run_arm()
        self.assertEqual(self.arm.ignored, [])
        self.assertEqual([x for x in self.arm.writes if x[0] == 6], [(6, 135), (6, 4)])
        path = self.route.samples + self.route.samples[-2::-1]
        expected = []
        for a, b in zip(path, path[1:]):
            expected.extend((j, y) for j, (x, y) in enumerate(zip(a, b), 1) if x != y)
        self.assertEqual(self.arm.writes[1:-1], expected)
        self.assertEqual([round(self.arm.angle(j)) for j in arm_motion.ALL], [93, 50, 45, 2, 90, 4])

    def test_open_start_goes_directly_to_135(self):
        self.arm.angles[6] = 4
        self.run_arm()
        self.assertEqual(self.arm.writes[0], (6, 135))

    def test_loaded_grip_can_settle_at_measured_first_contact(self):
        self.arm.angles[6], self.arm.loaded_grip = 4, 131
        self.run_arm()
        self.assertEqual([x for x in self.arm.writes if x[0] == 6], [(6, 135), (6, 4)])

    def test_grip_confirmation_at_rest_and_contact_lower_limit(self):
        for start, loaded in ((131, 131), (135, 135), (4, 130)):
            with self.subTest(start=start, loaded=loaded):
                self.arm = Board(self.clock, start)
                self.arm.loaded_grip = loaded
                reason = "상판에서 파지 확인" if loaded >= 131 else "J6"
                with self.assertRaisesRegex(RuntimeError, reason):
                    self.run_arm((False,))
                self.assertEqual(self.arm.writes, [(6, 135)])

    def test_wrong_start_and_missing_feedback_never_write(self):
        self.arm.angles[2] = 60
        with self.assertRaises(RuntimeError):
            self.run_arm()
        self.arm.angles[2], self.arm.bad_read = 50, 3
        with self.assertRaises(RuntimeError):
            self.run_arm()
        self.assertEqual(self.arm.writes, [])

    def test_ignored_one_degree_stops_before_next_sample(self):
        self.arm.stuck = 2
        with self.assertRaisesRegex(RuntimeError, "경유점 1"):
            self.run_arm()
        self.assertEqual(self.arm.writes, [(6, 135), (2, 51)])

    def test_slip_stops_at_trial_without_releasing(self):
        with self.assertRaisesRegex(RuntimeError, "시험 들기"):
            self.run_arm((False,))
        self.assertEqual(len(self.arm.writes), 1+self.route.trial)
        self.assertEqual([x for x in self.arm.writes if x[0] == 6], [(6, 135)])

    def test_placement_must_be_supported_before_release(self):
        with self.assertRaisesRegex(RuntimeError, "집게 열기 전"):
            self.run_arm((True, False))
        self.assertEqual([round(self.arm.angle(j)) for j in range(1, 6)], list(self.route.samples[0]))
        self.assertNotIn((6, 4), self.arm.writes)

    def test_feedback_change_during_observation_blocks_restarting(self):
        def moved(_text, _word):
            self.arm.angles[1] += 12
            return True
        with self.assertRaisesRegex(RuntimeError, "J1"):
            demo.run_demo(self.arm, self.route, moved)
        self.assertEqual(len(self.arm.writes), 1+self.route.trial)

    def test_interrupt_holds_only_the_active_joint(self):
        original = self.clock.sleep
        fired = []

        def interrupt(seconds):
            original(seconds)
            if not fired and self.arm.writes[-1:] == [(2, 51)] and seconds == arm_motion.POLL:
                fired.append(True)
                raise KeyboardInterrupt()
        with patch.object(self.clock, "sleep", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_arm()
        self.assertEqual([j for j, _ in self.arm.writes], [6, 2, 2])

    def test_legacy_deadband_is_preserved(self):
        current = arm_motion.read_all(self.arm)
        goal = {j: r["angle"] for j, r in current.items()}
        goal[2] += 1
        self.assertEqual(arm_motion.plan_stages(current, goal), [])
        self.assertEqual(arm_motion.plan_stages(current, goal, selected=[2])[0]["joints"], [2])

    def test_legacy_multi_joint_controller_still_uses_three_stages(self):
        groups = []

        def write6(*args):
            values, ms = args[:-1], args[-1]
            changed = [j for j in arm_motion.ALL if values[j-1] != round(self.arm.angle(j))]
            groups.append(changed)
            for j in changed:
                self.arm.trajectory[j] = (self.arm.angle(j), values[j-1], self.clock.time(), ms/1000.0)
            self.arm.last_read = None
        target = dict(self.arm.angles)
        target.update({1: 95, 3: 47, 5: 93})
        with patch.object(self.arm, "Arm_serial_servo_write6", write6):
            result, code = arm_motion.move_pose(self.arm, target)
        self.assertEqual((code, result["passed"], groups), (0, True, [[1], [3], [5]]))

    def test_invalid_plans_are_rejected(self):
        original = json.loads(demo.DEFAULT_PLAN.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"plan.json"
            for what in ("jump", "return", "release", "close"):
                data = copy.deepcopy(original)
                p = data["plan"]
                if what == "jump":
                    p["joint_samples_outward"][1]["j1_to_j5_deg"][1] += 10
                elif what == "return":
                    p["phases"][4]["pass_indices"].pop()
                elif what == "release":
                    p["phases"][4]["j6_target_deg"] = 4
                else:
                    p["j6"]["configured_wood_cube_close_deg"] = 139
                file.write_text(json.dumps(data), encoding="utf-8")
                with self.subTest(what=what), self.assertRaises(ValueError):
                    demo.load_route(file)

    def test_cli_preview_and_unattended_execute_need_no_sdk(self):
        cmd = [sys.executable, "-B", "-S", str(Path(demo.__file__).resolve())]
        preview = subprocess.check_output(cmd, universal_newlines=True)
        self.assertEqual(json.loads(preview)["grip_deg"], 135)
        p = subprocess.run(cmd+["--execute"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("대화형", p.stderr)

    def test_live_lock_and_cancel_before_device_construction(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp)/"hardware.lock"
            with patch.object(demo, "HARDWARE_LOCK", lock), patch.object(sys.stdin, "isatty", return_value=True):
                with demo.exclusive_arm(lock), self.assertRaisesRegex(RuntimeError, "다른 프로그램"):
                    demo.execute(self.route)
                with patch.object(demo, "ask", return_value=False), self.assertRaisesRegex(RuntimeError, "취소"):
                    demo.execute(self.route)
                with demo.exclusive_arm(lock):
                    pass

    def test_operator_cli_with_simulated_sdk_releases_bus_and_lock(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp)/"hardware.lock"
            with patch.object(demo, "HARDWARE_LOCK", lock), patch.object(sys.stdin, "isatty", return_value=True), \
                    patch.object(arm_motion, "Arm_Device", return_value=self.arm), \
                    patch("builtins.input", side_effect=["MOVE", "YES", "YES"]), \
                    contextlib.redirect_stdout(output):
                self.assertEqual(demo.main(["--execute"]), 0)
            with demo.exclusive_arm(lock):
                self.assertTrue(self.arm.closed)
        self.assertEqual(json.loads(output.getvalue())["mode"], "execute")
        self.assertEqual(len(self.arm.writes), 64)


if __name__ == "__main__":
    unittest.main()
