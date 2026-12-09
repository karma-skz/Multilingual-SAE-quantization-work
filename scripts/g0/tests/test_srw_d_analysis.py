"""Experiment D (spec 9.4), Task 4: rules S and N, the FP gate, the item-file kind check and the descriptives."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from srw import d_analysis  # noqa: E402

LANGS = [f"l{i:02d}_Xxxx" for i in range(26)] + ["yor_Latn"]


def agg(point, lo, hi):
    return pd.DataFrame([{"statistic": "median_dE", "point": point, "lang_lo": lo, "lang_hi": hi},
                         {"statistic": "mean_dE", "point": 9.0, "lang_lo": 9.0, "lang_hi": 9.0}])


def tab(dE, gap=None, holm=None, seed=0):
    dE = np.asarray(dE, dtype=float)
    return pd.DataFrame({"language": LANGS, "dE": dE, "E_fp": np.linspace(0.1, 1.0, 27),
                         "gap": gap if gap is not None else np.full(27, 0.1),
                         "holm_dE": holm if holm is not None else np.zeros(27, dtype=bool)})


def jitter(center, sd, seed):
    return center + sd * np.random.default_rng(seed).standard_normal(27)


def write_state(sd, table, aggregates, noise):
    """A state directory as run_e1_amplification leaves it, with summary.json pointing to an item file whose directory holds noise_manifest.json iff `noise`."""
    sd.mkdir(); table.to_csv(sd / "language_level.csv", index=False); aggregates.to_csv(sd / "aggregates.csv", index=False)
    items = sd / "items"; items.mkdir(); (items / "func_lm_eval_INT4.pt").write_bytes(b"x")
    if noise:
        (items / "noise_manifest.json").write_text("{}")
    (sd / "summary.json").write_text(json.dumps({"q": str(items / "func_lm_eval_INT4.pt")}))


class TestRuleS(unittest.TestCase):
    def test_seed_pass(self):
        self.assertTrue(d_analysis.seed_pass(agg(0.02, 0.005, 0.05)))
        self.assertFalse(d_analysis.seed_pass(agg(0.02, -0.001, 0.05)))
        self.assertFalse(d_analysis.seed_pass(agg(-0.01, -0.03, -0.002)))

    def test_rule_s_both_pass(self):
        r = d_analysis.rule_s({"GPTQ-s2": agg(0.02, 0.005, 0.05), "GPTQ-s3": agg(0.02, 0.005, 0.05)})
        self.assertEqual(r["verdict"], "direction replicates")
        self.assertEqual(r["per_seed"], {"GPTQ-s2": True, "GPTQ-s3": True})

    def test_rule_s_one_fails(self):
        r = d_analysis.rule_s({"GPTQ-s2": agg(0.02, 0.005, 0.05), "GPTQ-s3": agg(0.02, -0.001, 0.05)})
        self.assertEqual(r["verdict"], "no stable direction")
        self.assertEqual(r["per_seed"], {"GPTQ-s2": True, "GPTQ-s3": False})

    def test_rule_s_needs_both_seeds(self):
        with self.assertRaises(ValueError):
            d_analysis.rule_s({"GPTQ-s2": agg(0.02, 0.005, 0.05)})


class TestRuleN(unittest.TestCase):
    def test_rule_n_gptq_specific(self):
        g = {"GPTQ-v1": tab(jitter(0.03, 0.005, 1))}
        r = d_analysis.rule_n(g, tab(jitter(0.0, 0.005, 2)), n_boot=2000)
        self.assertEqual(r["verdict"], "GPTQ-specific")
        self.assertGreater(r["delta_ci"][0], 0)

    def test_rule_n_generic(self):
        g = {"GPTQ-v1": tab(jitter(0.03, 0.005, 1))}
        r = d_analysis.rule_n(g, tab(jitter(0.03, 0.005, 2)), n_boot=2000)
        self.assertEqual(r["verdict"], "generic perturbation")

    def test_rule_n_noise_larger_is_generic(self):
        g = {"GPTQ-v1": tab(jitter(0.03, 0.005, 1))}
        r = d_analysis.rule_n(g, tab(jitter(0.08, 0.005, 2)), n_boot=2000)
        self.assertLess(r["delta_ci"][1], 0); self.assertGreater(r["noise_ci"][0], 0)
        self.assertEqual(r["verdict"], "generic perturbation")

    def test_rule_n_inconclusive(self):
        g = {"GPTQ-v1": tab(jitter(0.0, 0.05, 1))}
        r = d_analysis.rule_n(g, tab(jitter(0.0, 0.05, 2)), n_boot=2000)
        self.assertEqual(r["verdict"], "inconclusive")

    def test_rule_n_uses_mean_of_available_gptq_states(self):
        n = tab(np.zeros(27))
        g = {"GPTQ-v1": tab(np.zeros(27)), "GPTQ-s2": tab(np.full(27, 0.03)), "GPTQ-s3": tab(np.full(27, 0.06))}
        r = d_analysis.rule_n(g, n, n_boot=200)
        self.assertAlmostEqual(r["median_delta"], 0.03)
        self.assertEqual(r["gptq_states"], ["GPTQ-s2", "GPTQ-s3", "GPTQ-v1"])

    def test_rule_n_refuses_different_languages(self):
        n = tab(np.zeros(27)).iloc[:-1]
        with self.assertRaises(ValueError):
            d_analysis.rule_n({"GPTQ-v1": tab(np.zeros(27))}, n, n_boot=10)

    def test_rule_n_is_seeded(self):
        g = {"GPTQ-v1": tab(jitter(0.01, 0.03, 1))}; n = tab(jitter(0.0, 0.03, 2))
        self.assertEqual(d_analysis.rule_n(g, n, n_boot=500), d_analysis.rule_n(g, n, n_boot=500))


class TestFpGate(unittest.TestCase):
    def test_fp_gate_exact_and_missing(self):
        e1 = tab(np.zeros(27))
        r = d_analysis.fp_gate(e1.copy(), e1)
        self.assertEqual(r, {"passed": True, "max_abs_diff": 0.0, "missing": []})
        r = d_analysis.fp_gate(e1[e1.language != "yor_Latn"], e1)
        self.assertFalse(r["passed"]); self.assertEqual(r["missing"], ["yor_Latn"])

    def test_fp_gate_tolerance(self):
        e1 = tab(np.zeros(27)); new = e1.copy(); new.loc[3, "E_fp"] += 2e-6
        r = d_analysis.fp_gate(new, e1)
        self.assertFalse(r["passed"]); self.assertAlmostEqual(r["max_abs_diff"], 2e-6, places=9)


class TestLoadState(unittest.TestCase):
    def test_load_state_kind_checks(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "func_lm_eval_INT4.pt"; torch.save({"items": [1, 2]}, p)
            self.assertEqual(d_analysis.load_state(p, "gptq"), {"items": [1, 2]})
            with self.assertRaises(ValueError):
                d_analysis.load_state(p, "noise")
            (Path(d) / "noise_manifest.json").write_text(json.dumps({"seed": 0}))
            self.assertEqual(d_analysis.load_state(p, "noise"), {"items": [1, 2]})
            with self.assertRaises(ValueError):
                d_analysis.load_state(p, "gptq")
            with self.assertRaises(ValueError):
                d_analysis.load_state(p, "rtn")


class TestDescriptivesAndTables(unittest.TestCase):
    def test_descriptives(self):
        a = jitter(0.02, 0.01, 1); holm = np.zeros(27, dtype=bool); holm[0] = True
        a[0] = -0.05
        g = {"GPTQ-v1": tab(a, holm=holm), "GPTQ-s2": tab(a + 0.001), "GPTQ-s3": tab(-a)}
        noise = {"NOISE4-n0": tab(np.full(27, 0.01), gap=np.full(27, 0.4))}
        d = d_analysis.descriptives(g, noise)
        self.assertAlmostEqual(d["spearman"]["GPTQ-s2|GPTQ-v1"], 1.0)
        self.assertAlmostEqual(d["spearman"]["GPTQ-s3|GPTQ-v1"], -1.0)
        self.assertEqual(d["same_sign_all_gptq"], 0)
        self.assertEqual(d["holm_negative"]["GPTQ-v1"], ["l00_Xxxx"])
        self.assertAlmostEqual(d["median_gap"]["NOISE4-n0"], 0.4)
        self.assertAlmostEqual(d["median_gap"]["GPTQ-v1"], 0.1)

    def test_write_report_tables(self):
        g = {"GPTQ-v1": tab(np.zeros(27)), "GPTQ-s2": tab(np.full(27, 0.03))}
        res = {"rule_s": {"verdict": "x"}, "rule_n": {"NOISE4-n0": {"verdict": "y"}}, "descriptives": {"z": 1},
               "states": {**g, "NOISE4-n0": tab(np.full(27, 0.01))}}
        with tempfile.TemporaryDirectory() as d:
            d_analysis.write_report_tables(res, Path(d))
            self.assertEqual(json.loads((Path(d) / "rule_s.json").read_text()), {"verdict": "x"})
            self.assertEqual(json.loads((Path(d) / "rule_n.json").read_text()), {"NOISE4-n0": {"verdict": "y"}})
            s = pd.read_csv(Path(d) / "states_dE.csv")
            self.assertEqual(list(s.columns), ["language", "GPTQ-v1", "GPTQ-s2", "NOISE4-n0"])
            self.assertEqual(len(s), 27)

class TestMain(unittest.TestCase):
    def test_main_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); e1 = tab(np.zeros(27)); e1.to_csv(d / "e1.csv", index=False)
            spec = {"GPTQ-v1": (0.03, (0.01, 0.05)), "GPTQ-s2": (0.02, (0.005, 0.04)), "GPTQ-s3": (0.025, (0.004, 0.05)),
                    "NOISE4-n0": (0.0, (-0.01, 0.01)), "NOISE4-n1": (0.0, (-0.01, 0.01))}
            args = []
            for i, (name, (c, ci)) in enumerate(spec.items()):
                sd = d / name; write_state(sd, tab(jitter(c, 0.004, i)), agg(c, *ci), name.startswith("NOISE4")); args += ["--state", f"{name}={sd}"]
            d_analysis.main(args + ["--e1-language-level", str(d / "e1.csv"), "--out", str(d / "out"), "--n-boot", "500"])
            rs = json.loads((d / "out" / "rule_s.json").read_text()); rn = json.loads((d / "out" / "rule_n.json").read_text())
            self.assertEqual(rs["verdict"], "direction replicates")
            self.assertEqual(rn["NOISE4-n0"]["verdict"], "GPTQ-specific"); self.assertIn("NOISE4-n1", rn)
            self.assertTrue(json.loads((d / "out" / "fp_gate.json").read_text())["passed"])

    def test_main_stops_on_fp_gate_failure(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); e1 = tab(np.zeros(27)); e1.to_csv(d / "e1.csv", index=False)
            bad = tab(np.zeros(27)); bad.loc[0, "E_fp"] += 0.01
            args = []
            for name in ("GPTQ-v1", "GPTQ-s2", "GPTQ-s3", "NOISE4-n0"):
                sd = d / name; write_state(sd, bad if name == "GPTQ-s2" else e1, agg(0.02, 0.005, 0.05), name.startswith("NOISE4")); args += ["--state", f"{name}={sd}"]
            with self.assertRaises(SystemExit):
                d_analysis.main(args + ["--e1-language-level", str(d / "e1.csv"), "--out", str(d / "out"), "--n-boot", "50"])
            self.assertFalse((d / "out" / "rule_s.json").exists())
            self.assertFalse(json.loads((d / "out" / "fp_gate.json").read_text())["passed"])

    def test_main_refuses_a_mislabelled_state(self):
        for mislabel in ("NOISE4-n0", "GPTQ-s3"):
            with tempfile.TemporaryDirectory() as d:
                d = Path(d); e1 = tab(np.zeros(27)); e1.to_csv(d / "e1.csv", index=False); args = []
                for name in ("GPTQ-v1", "GPTQ-s2", "GPTQ-s3", "NOISE4-n0"):
                    noise = name.startswith("NOISE4") != (name == mislabel)            # flip the kind of one state's item directory
                    sd = d / name; write_state(sd, e1, agg(0.02, 0.005, 0.05), noise); args += ["--state", f"{name}={sd}"]
                with self.assertRaises(SystemExit):
                    d_analysis.main(args + ["--e1-language-level", str(d / "e1.csv"), "--out", str(d / "out"), "--n-boot", "50"])


if __name__ == "__main__":
    unittest.main()
