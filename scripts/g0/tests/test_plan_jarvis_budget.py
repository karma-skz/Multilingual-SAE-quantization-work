"""Tests of scripts/g0/plan_jarvis_budget.py: the time and money plan of the Gemma-2-9B GPTQ-only recovery run and the budget guard (stdlib only)."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import plan_jarvis_budget as pb   # noqa: E402


class Estimate(unittest.TestCase):
    def test_the_mid_plan_for_one_state_is_the_hand_computed_sum(self):
        e = pb.estimate("gptq-recovery", ("4",), False, pb.MID)
        self.assertEqual(list(e), ["setup", "tokenizer_pool", "smoke", "gate9b", "unit_g_gptq_4", "package"])
        self.assertEqual(e["gate9b"], 180 + 2 * 900 + 90)                               # model load + two builds (build and determinism rebuild) + gate checks
        self.assertEqual(e["unit_g_gptq_4"], 180 + 900 + 1768)                          # model load + one build + the measured tier-1 pass of 1,768 s
        self.assertEqual(sum(e.values()), 1800 + 120 + 300 + 2070 + 2848 + 120)
        self.assertAlmostEqual(sum(e.values()) / 3600, 2.02, places=2)

    def test_low_mid_high_are_ordered_and_only_the_pass_is_measured(self):
        t = {s: sum(pb.estimate("gptq-recovery", ("4",), False, s).values()) for s in pb.SCENARIOS}
        self.assertLess(t[pb.LOW], t[pb.MID]); self.assertLess(t[pb.MID], t[pb.HIGH])
        self.assertAlmostEqual(t[pb.LOW] / 3600, 1.28, places=2); self.assertAlmostEqual(t[pb.HIGH] / 3600, 3.76, places=1)
        self.assertEqual(pb.MEASURED_UNIT_SECONDS, 1768.0)

    def test_each_extra_state_adds_one_unit_and_the_gptq_smoke_adds_one_more_build(self):
        one = pb.estimate("gptq-recovery", ("4",), False); two = pb.estimate("gptq-recovery", ("4", "6"), False); sm = pb.estimate("gptq-recovery", ("4",), True)
        self.assertEqual(sum(two.values()) - sum(one.values()), 180 + 900 + 1768); self.assertIn("unit_g_gptq_6", two)
        self.assertEqual(sm["smoke_gptq"], 180 + 900 + 300)

    def test_a_measured_build_replaces_the_assumed_one_in_every_step_that_builds(self):
        e = pb.estimate("gptq-recovery", ("4",), False, pb.MID, build=600)
        self.assertEqual(e["gate9b"], 180 + 1200 + 90); self.assertEqual(e["unit_g_gptq_4"], 180 + 600 + 1768); self.assertEqual(e["setup"], 1800)

    def test_unknown_profiles_and_states_are_refused(self):
        with self.assertRaises(ValueError):
            pb.plan_steps("full-three-arm")
        for bad in (("3",), ("fp",), ()):
            with self.assertRaises(ValueError):
                pb.plan_steps("gptq-recovery", bad)


class Guard(unittest.TestCase):
    def test_the_build_is_read_back_from_the_gate_duration(self):
        self.assertEqual(pb.build_from_gate(180 + 2 * 700 + 90), 700.0)
        self.assertEqual(pb.build_from_gate(10), 60.0)                                  # never below a minute

    def test_the_durations_file_round_trips_and_a_repeated_step_keeps_the_last_value(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "durations.tsv"
            self.assertEqual(pb.read_durations(f), {})
            pb.record(f, "setup", 1500); pb.record(f, "gate9b", 2000); pb.record(f, "gate9b", 2100.5)
            self.assertEqual(pb.read_durations(f), {"setup": 1500.0, "gate9b": 2100.5})

    def test_the_drivers_finer_steps_are_summed_into_the_planner_steps(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "durations.tsv"
            for name, sec in (("env", 300), ("flores", 20), ("access_and_download", 700), ("checks", 80), ("tokenizer", 40), ("pool", 10), ("smoke", 250)):
                pb.record(f, name, sec)
            self.assertEqual(pb.read_durations(f), {"setup": 1100.0, "tokenizer_pool": 50.0, "smoke": 250.0})
            pb.record(f, "env", 100)                                                    # a resumed step: the last value of that step replaces the earlier one
            self.assertEqual(pb.read_durations(f)["setup"], 900.0)

    def test_a_step_with_a_record_is_spent_and_never_counted_again_as_remaining(self):
        d = {"setup": 1800.0, "tokenizer_pool": 120.0, "smoke": 300.0, "gate9b": 2070.0}
        p = pb.projection("gptq-recovery", ("4",), False, d, next_step="gate9b")           # a resumed run asks again before gate9b, which is already done
        self.assertEqual(p["todo"], ["unit_g_gptq_4", "package"]); self.assertEqual(p["spent"], 4290.0)

    def test_before_anything_ran_the_mid_plan_fits_three_hours_and_the_high_plan_does_not(self):
        ok, msg = pb.check("gptq-recovery", ("4",), False, {}, 3.0, scenario=pb.MID)
        self.assertTrue(ok); self.assertIn("assumed GPTQ build 900 s", msg)
        ok, _ = pb.check("gptq-recovery", ("4",), False, {}, 3.0, scenario=pb.HIGH); self.assertFalse(ok)

    def test_after_the_gate_the_guard_projects_with_the_measured_build(self):
        slow = {"setup": 1500.0, "tokenizer_pool": 100.0, "smoke": 280.0, "gate9b": 180 + 2 * 2400 + 90}               # a build of 2,400 s
        ok, msg = pb.check("gptq-recovery", ("4",), False, slow, 3.0, next_step="unit_g_gptq_4")
        self.assertFalse(ok); self.assertIn("measured GPTQ build 2400 s", msg)                                       # 1500+100+280+5070 = 6,950 s spent, + 4,348 s unit + 120 s: over 3 h
        fast = {"setup": 1500.0, "tokenizer_pool": 100.0, "smoke": 280.0, "gate9b": 180 + 2 * 500 + 90}
        ok, msg = pb.check("gptq-recovery", ("4",), False, fast, 3.0, next_step="unit_g_gptq_4")
        self.assertTrue(ok); self.assertIn("measured GPTQ build 500 s", msg)

    def test_the_projection_counts_the_spent_steps_and_only_the_remaining_ones(self):
        d = {"setup": 1000.0, "tokenizer_pool": 100.0}
        p = pb.projection("gptq-recovery", ("4",), False, d)
        self.assertEqual(p["spent"], 1100.0); self.assertEqual(p["todo"], ["smoke", "gate9b", "unit_g_gptq_4", "package"])
        self.assertEqual(p["remaining"], 300 + 2070 + 2848 + 120); self.assertFalse(p["build_measured"])
        with self.assertRaises(ValueError):
            pb.projection("gptq-recovery", ("4",), False, d, next_step="nonsense")

    def test_a_second_state_fits_three_hours_at_the_mid_estimate_but_not_a_budget_of_two_and_a_half(self):
        d = {"setup": 1800.0, "tokenizer_pool": 120.0, "smoke": 300.0, "gate9b": 2070.0, "unit_g_gptq_4": 2848.0}                 # 1.98 h spent after the first unit
        self.assertTrue(pb.check("gptq-recovery", ("4",), False, d, 3.0, next_step="package")[0])
        ok, msg = pb.check("gptq-recovery", ("4", "6"), False, d, 3.0, next_step="unit_g_gptq_6"); self.assertTrue(ok); self.assertIn("projected total 2.81 h", msg)       # 7,138 + 2,848 + 120 s
        self.assertFalse(pb.check("gptq-recovery", ("4", "6"), False, d, 2.5, next_step="unit_g_gptq_6")[0])


class Cli(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = pb.main(list(argv))
        return rc, out.getvalue()

    def test_plan_prints_the_table_the_verdicts_and_the_money(self):
        rc, text = self.run_cli("plan", "--states", "4", "--budget-hours", "3")
        self.assertEqual(rc, 0)
        for s in ("gate9b", "unit_g_gptq_4", "TOTAL (hours)", "630 INR", "low: fits", "mid: fits", "high: EXCEEDS", "assumption"):
            self.assertIn(s, text)

    def test_check_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "dur.tsv"
            self.assertEqual(self.run_cli("check", "--durations", str(f), "--budget-hours", "3")[0], 0)
            self.assertEqual(self.run_cli("record", "--durations", str(f), "--step", "setup", "--seconds", "20000")[0], 0)
            rc, text = self.run_cli("check", "--durations", str(f), "--budget-hours", "3", "--next", "smoke")
            self.assertEqual(rc, 3); self.assertIn("BUDGET EXCEEDED", text)

    def test_record_needs_its_arguments(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pb.main(["record", "--step", "x"])


if __name__ == "__main__":
    unittest.main()
