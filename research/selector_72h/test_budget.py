"""Run from this directory with python3 -B -m unittest test_budget."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

import budget


class BudgetTests(unittest.TestCase):
    origin = "2026-01-02T03:04:05Z"

    def test_no_time_borrowed_before_open(self):
        for mode, size, window, opened, cutoff in [
            ("selector", 4, 12, "2026-01-02T15:04:05Z", "2026-01-03T03:04:05Z"),
            ("joint", 2, 16, "2026-01-03T15:04:05Z", "2026-01-04T07:04:05Z"),
        ]:
            for now, phase in [(self.origin, "before"), (opened, "open")]:
                r = budget.plan(mode, [10] * size, start_utc=self.origin, now_utc=now,
                                remaining_hours=72)
                self.assertEqual(r["available_seconds"], window * 3600)
                self.assertEqual(r["clock"]["phase"], phase)
                self.assertEqual(r["clock"]["open_utc"], opened)
                self.assertEqual(r["clock"]["cutoff_utc"], cutoff)
            for now in [cutoff, "2026-01-05T03:04:05Z"]:
                r = budget.plan(mode, [1] * size, start_utc=self.origin, now_utc=now)
                self.assertEqual(r["available_seconds"], 0)
                self.assertEqual(r["clock"]["phase"], "expired")
                self.assertEqual(r["status"], "no_feasible_tier")
                self.assertIsNone(r["target_steps"])

    def test_restart_consumes_outage_and_takes_smaller_limit(self):
        args = dict(start_utc=self.origin, now_utc="2026-01-04T02:04:05Z",
                    cap=750, completed=[750, 250])
        for manual, seconds, target in [(None, 18000, 750), (12, 18000, 750), (4, 14400, None)]:
            r = budget.plan("joint", [12, 13], remaining_hours=manual, **args)
            self.assertEqual(r["available_seconds"], seconds)
            self.assertEqual(r["clock"]["wall_seconds"], 18000)
            self.assertEqual(r["target_steps"], target)
        r = budget.plan("selector", [15] * 4, start_utc=self.origin,
                        now_utc="2026-01-02T15:04:05.000001Z")
        self.assertEqual(r["available_seconds"], 43199)
        self.assertEqual(r["target_steps"], 500)

    def test_default_clock_is_system_utc(self):
        current = budget.utc("2026-01-03T02:04:05+00:00")
        with patch.object(budget, "datetime", wraps=budget.datetime) as dt:
            dt.now.return_value = current
            r = budget.plan("selector", [1] * 4, start_utc=self.origin)
            dt.now.assert_called_once_with(budget.timezone.utc)
        self.assertEqual(r["clock"]["source"], "system")
        self.assertEqual(r["available_seconds"], 3600)
        self.assertEqual(r["status"], "no_feasible_tier")

    def test_invalid_timestamps_and_rollback(self):
        with self.assertRaises(ValueError):
            budget.plan("joint", [1, 1], now_utc=self.origin)
        for stamp in ["2026-01-02T03:04:04Z", "2026-01-02T03:04:05",
                      "2026-01-02T06:04:05+03:00", "2026-02-30T12:00:00Z", "", "NaN"]:
            with self.assertRaises(ValueError):
                budget.plan("joint", [1, 1], start_utc=self.origin, now_utc=stamp)
        with self.assertRaises(ValueError):
            budget.plan("joint", [1, 1], start_utc=self.origin, now_utc=self.origin,
                        completed=[0, 0])

    def test_expired_cli(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            status = budget.main(["selector", "--seconds-per-update", "1", "1", "1", "1",
                                  "--start-utc", self.origin, "--now-utc", "2026-01-03T03:04:05Z"])
        self.assertEqual(status, 1)
        result = json.loads(output.getvalue())
        self.assertEqual(result["clock"]["source"], "offline")
        self.assertEqual(result["status"], "no_feasible_tier")

    def test_gpu_assignment_and_barrier(self):
        r = budget.plan("selector", [20, 21, 18, 19])
        self.assertEqual(r["waves"], (("S1", "S3"), ("S2", "S4")))
        self.assertEqual(r["target_steps"], 500)
        self.assertEqual(r["candidates"][1]["wave_seconds"], [12000, 12600])
        self.assertEqual(r["candidates"][1]["slack_seconds"], 11400)
        # The slowest device changes at the barrier. Max of per-device sums
        # would incorrectly admit 1,000 steps instead of 500.
        self.assertEqual(budget.plan("selector", [20, 1, 1, 20])["target_steps"], 500)

    def test_tiers_and_fixed_cutoffs(self):
        for mode, size, cutoff, cases in [
            ("selector", 4, 24, [(15, 1000), (20, 500), (40, 250), (80, 100), (151, None)]),
            ("joint", 2, 52, [(12, 1125), (20, 750), (30, 500), (50, 250), (85, None)]),
        ]:
            for rate, target in cases:
                with self.subTest(mode=mode, rate=rate):
                    r = budget.plan(mode, [rate] * size)
                    self.assertEqual(r["target_steps"], target)
                    self.assertEqual(r["cutoff_hour"], cutoff)
                    self.assertEqual(r["reserve_seconds"], 7200)

    def test_exact_boundary_and_rounding(self):
        result = budget.plan("selector", [15] * 4)
        self.assertEqual(result["candidates"][0]["slack_seconds"], 0)
        over = budget.plan("selector", ["15.00001", 15, 15, 15])
        self.assertEqual(over["candidates"][0]["slack_seconds"], -1)
        self.assertEqual(over["target_steps"], 500)
        self.assertEqual(budget.plan("joint", [1, 1], remaining_hours=2)["target_steps"], None)

    def test_restart_uses_only_remaining_steps(self):
        r = budget.plan("joint", [12, 13], remaining_hours=5, cap=750, completed=[750, 250])
        self.assertEqual(r["target_steps"], 750)
        self.assertEqual(r["candidates"][1]["wave_seconds"], [0, 7800])
        self.assertEqual(r["candidates"][0]["reason"], "above_cap")
        self.assertEqual(r["candidates"][2]["reason"], "below_completed")
        r = budget.plan("selector", [20] * 4, remaining_hours=4, cap=500,
                        completed=[200, 0, 150, 0])
        self.assertIsNone(r["target_steps"])
        r = budget.plan("selector", [20] * 4, remaining_hours=5, cap=500,
                        completed=[200, 0, 150, 0])
        self.assertEqual(r["target_steps"], 250)
        self.assertEqual(r["candidates"][2]["wave_seconds"], [2400, 6000])

    def test_invalid_inputs(self):
        for bad in [0, -1, float("inf"), float("-inf"), float("nan"), "NaN", "foo"]:
            with self.assertRaises(ValueError):
                budget.plan("joint", [1, bad])
            for key in ["margin", "reserve_hours", "remaining_hours"]:
                with self.assertRaises(ValueError):
                    budget.plan("joint", [1, 1], **{key: bad})
        for args in [dict(remaining_hours=17), dict(cap=1000), dict(completed=[1, 2]),
                     dict(cap=750, completed=[0, 1]), dict(remaining_hours=1, completed=[0, 0])]:
            with self.assertRaises(ValueError):
                budget.plan("joint", [1, 2], **args)
        for completed in [[0], [-1, 1], [251, 1], [1.5, 0]]:
            with self.assertRaises(ValueError):
                budget.plan("joint", [1, 2], remaining_hours=2, cap=250, completed=completed)

    def test_cli(self):
        for seconds, code, steps in [("12", 0, 1125), ("100", 1, None)]:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                status = budget.main(["joint", "--seconds-per-update", seconds, seconds])
            self.assertEqual(status, code)
            self.assertEqual(json.loads(output.getvalue())["target_steps"], steps)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
            budget.main(["selector", "--seconds-per-update", "12"])
        self.assertEqual(err.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
