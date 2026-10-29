"""Tests of phase1_gemma9b_gptq_report.py: the partial-evidence report of the GPTQ recovery run (amendment A2). Synthetic worlds with planted harms (the helpers of the compare tests): the INT4 over FP ratio of a
language equals the factor planted for that state, so every statistic has a hand-computable value. The pinned A1 module is used as the control: on the same arms its Q1 statistic equals R1."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1_gain_run as gr
import phase1_gemma9b_compare as gc
import phase1_gemma9b_gptq_report as gp
from test_phase1_gain_analysis import DOWN, FINE, UP, ratios_json, save_state
from test_phase1_gemma9b_compare import LANGS, arm

N_BOOT = dict(n_boot=30, n_boot_languages=400, seed=0)


def two(legacy=1.9, gptq=1.1, int6=1.0, with_int6=True):
    g = {"FP": 1.0, "INT4": gptq}
    if with_int6:
        g["INT6"] = int6
    return {"legacy": arm({"FP": 1.0, "INT8": 1.0, "INT6": 1.0, "INT4": legacy}), "gptq": arm(g)}


def evaluate(arms):
    return gp.evaluate_gptq_recovery(arms, LANGS, **N_BOOT)


class Statistics(unittest.TestCase):
    def test_a_world_with_amplified_legacy_and_flatter_gptq_reads_consistent_but_gives_no_a1_verdict(self):
        r = evaluate(two())
        self.assertTrue(r["R0"]["met"]); self.assertTrue(r["R1"]["evaluable"]); self.assertTrue(r["R1"]["met"]); self.assertTrue(r["R2"]["met"])
        self.assertAlmostEqual(r["R1"]["r"]["legacy"], 1.9, places=6); self.assertAlmostEqual(r["R1"]["r"]["gptq"], 1.1, places=6)
        self.assertEqual(r["R1"]["count_lower"], 27); self.assertEqual(r["R1"]["required"], 20)
        self.assertEqual(r["reading"], "consistent"); self.assertEqual(r["a1_verdict"], "not given"); self.assertNotIn("verdict_tier1", r)

    def test_r1_fails_when_gptq_is_not_lower_than_legacy_by_0_3(self):
        r = evaluate(two(legacy=1.9, gptq=1.7))
        self.assertTrue(r["R1"]["evaluable"]); self.assertFalse(r["R1"]["met"]); self.assertEqual(r["reading"], "partly consistent")

    def test_r1_is_not_evaluable_when_legacy_shows_no_amplification(self):
        r = evaluate(two(legacy=1.0, gptq=1.0))
        self.assertFalse(r["R1"]["evaluable"]); self.assertFalse(r["R1"]["met"]); self.assertTrue(r["R0"]["met"]); self.assertEqual(r["reading"], "partly consistent")

    def test_a_drop_of_0_35_passes_and_a_drop_of_0_25_fails(self):                      # the threshold is 0.3 (float equality at exactly 0.3 is the pinned module's behaviour and is not tested)
        self.assertTrue(evaluate(two(legacy=1.9, gptq=1.55))["R1"]["met"])
        self.assertFalse(evaluate(two(legacy=1.9, gptq=1.65))["R1"]["met"])

    def test_r1_needs_the_legacy_arm_to_show_an_amplification_even_if_the_numbers_would_pass(self):
        r = evaluate(two(legacy=1.25, gptq=0.9))                                           # drop 0.35 in every language, but legacy meets no P3b (ratio below 1.3)
        self.assertFalse(r["R1"]["evaluable"]); self.assertFalse(r["R1"]["met"]); self.assertEqual(r["R1"]["count_lower"], 27)

    def test_r1_needs_enough_languages_not_only_a_low_median(self):
        a = {"legacy": arm({"FP": 1.0, "INT8": 1.0, "INT6": 1.0, "INT4": 1.9}), "gptq": arm({"FP": 1.0, "INT6": 1.0, "INT4": lambda i: 1.1 if i < 14 else 3.0})}
        r = evaluate(a)
        self.assertLessEqual(r["R1"]["r"]["gptq"], r["R1"]["r"]["legacy"] - 0.3)           # the median passes ...
        self.assertEqual(r["R1"]["count_lower"], 14); self.assertFalse(r["R1"]["met"])      # ... but 14 of 27 languages are below legacy, 20 are required

    def test_r0_needs_both_the_fp_effect_and_the_dose_rule_at_int4(self):
        inverted = lambda state, i, a: (1.0 / abs(np.log2(a)) ** 2) if (state == "INT4" and 0 < a < 1) else 1.0           # at INT4 the harm falls as the ratio falls
        a = {"legacy": arm({"FP": 1.0, "INT8": 1.0, "INT6": 1.0, "INT4": 1.9}), "gptq": arm({"FP": 1.0, "INT6": 1.0, "INT4": 1.1}, shape=inverted)}
        r = evaluate(a)
        self.assertTrue(r["R0"]["P1_gptq"]); self.assertFalse(r["R0"]["P3a_INT4_gptq"]); self.assertFalse(r["R0"]["met"]); self.assertEqual(r["reading"], "different")

    def test_r2_is_only_judged_when_an_int6_run_exists(self):
        r = evaluate(two(with_int6=False))
        self.assertFalse(r["R2"]["run"]); self.assertIsNone(r["R2"]["met"]); self.assertEqual(r["reading"], "consistent")
        r = evaluate(two(int6=1.3))
        self.assertTrue(r["R2"]["run"]); self.assertFalse(r["R2"]["met"]); self.assertAlmostEqual(r["R2"]["retention_int6"], 1.3, places=6); self.assertEqual(r["reading"], "different")

    def test_r3_reports_the_difference_with_its_interval_and_the_count(self):
        r = evaluate(two(legacy=1.9, gptq=1.1))
        self.assertAlmostEqual(r["R3"]["median_difference"], -0.8, places=6); self.assertAlmostEqual(r["R3"]["ci95"][0], -0.8, places=6); self.assertAlmostEqual(r["R3"]["ci95"][1], -0.8, places=6)
        self.assertEqual(r["R3"]["count_gptq_lower"], 27); self.assertEqual(r["R3"]["n_languages"], 27)
        self.assertEqual(set(r["R3"]["differences"]), set(LANGS))
        r = evaluate(two(legacy=1.9, gptq=1.9))
        self.assertAlmostEqual(r["R3"]["median_difference"], 0.0, places=6); self.assertEqual(r["R3"]["count_gptq_lower"], 0)            # equal ratios are not "lower"

    def test_r1_equals_the_q1_statistic_of_the_pinned_a1_module_on_the_same_arms(self):
        arms = two(legacy=2.2, gptq=1.3); three = {**arms, "rtn-matched": arm({"FP": 1.0, "INT6": 1.0, "INT4": 1.8})}
        r, full = evaluate(arms), gc.evaluate_arms(three, LANGS, n_boot=30, n_boot_languages=400, seed=0)
        self.assertEqual(r["R1"]["r"]["legacy"], full["Q1"]["r"]["legacy"]); self.assertEqual(r["R1"]["r"]["gptq"], full["Q1"]["r"]["gptq"])
        self.assertEqual(r["R1"]["count_lower"], full["Q1"]["count_lower"]); self.assertEqual(r["R0"]["met"], full["Q0"]["per_arm"]["gptq"]["P1"] and full["Q0"]["per_arm"]["gptq"]["P3a_INT4"])
        self.assertEqual(r["Q3_gptq"]["best_factor_above_one"], full["Q3"]["gptq"]["best_factor_above_one"])

    def test_missing_arms_states_and_languages_are_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "gptq"):
            gp.evaluate_gptq_recovery({"legacy": two()["legacy"]}, LANGS, **N_BOOT)
        a = two(); a["gptq"] = arm({"FP": 1.0, "INT6": 1.0})
        with self.assertRaisesRegex(ValueError, "INT4"):
            gp.evaluate_gptq_recovery(a, LANGS, **N_BOOT)
        with self.assertRaisesRegex(ValueError, "not in its runs"):
            gp.evaluate_gptq_recovery(two(), LANGS + ["l99"], **N_BOOT)

    def test_different_sentence_ids_in_the_two_full_precision_runs_are_refused(self):
        a = two(); ids = a["gptq"].runs["FP"].ids; a["gptq"].runs["FP"].ids = {c: list(reversed(v)) for c, v in ids.items()}
        with self.assertRaisesRegex(ValueError, "sentence ids"):
            gp.evaluate_gptq_recovery(a, LANGS, **N_BOOT)

    def test_the_not_evaluated_list_names_the_matched_arm_and_tier_two(self):
        r = evaluate(two()); text = " ".join(r["not_evaluated"])
        for s in ("matched-RTN", "tier 2", "A1 verdict"):
            self.assertIn(s, text)


class Report(unittest.TestCase):
    def test_the_text_states_what_it_is_not_and_shows_every_difference_with_its_interval(self):
        text = gp.report_text(evaluate(two()))
        for s in ("NOT the A1 verdict", "Not evaluated", "matched-RTN", "tier 2", "R0", "R1", "R2", "R3", "95 % interval", "does not show that the quantization damage sits in language features", "GPTQ-only reading: consistent"):
            self.assertIn(s, text)
        self.assertIn("not evaluable", gp.report_text(evaluate(two(legacy=1.0, gptq=1.0))))
        self.assertIn("no INT6 run", gp.report_text(evaluate(two(with_int6=False))))


class Cli(unittest.TestCase):
    def dirs(self, d, **kw):
        preset = gr.preset_name(DOWN + UP + FINE, 3, "K64"); arms = two(**kw); out = {"legacy": [], "gptq": []}
        for name, g in arms.items():
            for s in g.states:
                if s == "FP" and name != "legacy":
                    continue
                dd = d / f"job-{name}-{s}"; save_state(dd, g.runs[s], preset); out[name].append(str(dd))
        (d / "man.json").write_text(json.dumps({"languages": LANGS, "groups": {l: {"all": list(range(64))} for l in LANGS}}))
        return out, ratios_json(d)

    def run_cli(self, argv):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            gp.main(argv)
        return out.getvalue()

    def test_the_cli_writes_the_json_and_the_report_from_saved_job_directories(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); g, ratios = self.dirs(d)
            text = self.run_cli(["--legacy-g", *g["legacy"], "--gptq-g", *g["gptq"], "--manifest", str(d / "man.json"), "--ratios-json", str(ratios), "--out", str(d / "out"), "--n-boot", "30", "--n-boot-languages", "200"])
            js = json.loads((d / "out/analysis.json").read_text())
            self.assertEqual(js["reading"], "consistent"); self.assertEqual(js["a1_verdict"], "not given"); self.assertIn("meta", js)
            self.assertIn("not given", text); self.assertIn("NOT the A1 verdict", (d / "out/report.md").read_text())

    def test_the_cli_refuses_a_manifest_for_other_languages_and_a_missing_fp_directory(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); g, ratios = self.dirs(d)
            (d / "man.json").write_text(json.dumps({"languages": LANGS[:5], "groups": {l: {"all": list(range(64))} for l in LANGS[:5]}}))
            with self.assertRaises(ValueError):
                self.run_cli(["--legacy-g", *g["legacy"], "--gptq-g", *g["gptq"], "--manifest", str(d / "man.json"), "--ratios-json", str(ratios), "--out", str(d / "out")])
            (d / "man.json").write_text(json.dumps({"languages": LANGS, "groups": {l: {"all": list(range(64))} for l in LANGS}}))
            no_fp = [x for x in g["legacy"] if not x.endswith("-FP")]
            with self.assertRaisesRegex(ValueError, "func_lm_eval_FP.pt"):
                self.run_cli(["--legacy-g", *no_fp, "--gptq-g", *g["gptq"], "--manifest", str(d / "man.json"), "--ratios-json", str(ratios), "--out", str(d / "out")])


if __name__ == "__main__":
    unittest.main()
