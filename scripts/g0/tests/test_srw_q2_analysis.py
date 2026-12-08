"""SRW WP6: Q2 analysis. The decision rules of spec 4.1 as a function (all outcome rows), the contrasts with planted recoveries, the tables written, principal-angle overlaps, held-out R^2, the loading of the group files
of a (toy) job, and the guard that no verdict prose is produced."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
import phase1_func_analysis as fa  # noqa: E402
from srw import q2_analysis as qa  # noqa: E402

LANGS = ["aaa", "bbb", "ccc", "ddd"]
N = 120
GAP = 0.5
BASE = {"rescue_all": 0.10, "rescue_error": -0.04, "rescue_full": 0.40, "mean_global": 0.03, "mean_lang": 0.04, "ridge_global": 0.12, "ridge_lang": 0.16,
        "rrr_global_k1": 0.06, "rrr_lang_k1": 0.09, "rrr_global_k2": 0.10, "rrr_lang_k2": 0.18, "rrr_global_k8": 0.14, "rrr_lang_k8": 0.22, "rrr_global_k64": 0.15, "rrr_lang_k64": 0.20,
        "oracle_global_k1": 0.12, "oracle_lang_k1": 0.16, "oracle_global_k2": 0.18, "oracle_lang_k2": 0.24, "oracle_global_k8": 0.28, "oracle_lang_k8": 0.34, "oracle_global_k64": 0.37, "oracle_lang_k64": 0.38,
        "k64span": 0.01, "ctrlspan0": 0.012, "ctrlspan1": 0.008, "ctrlspan2": 0.01, "randsub_k2": 0.005, "randsub_k8": 0.01, "randsub_k64": 0.02}


def make_runs(rec, seed=0, gap=GAP):
    rng = np.random.default_rng(seed)
    fp_items, q_items, stats = {}, {}, {}
    for j, c in enumerate(LANGS):
        nt = rng.integers(5, 30, N)
        base = nt * (2.0 + 0.3 * j) + rng.normal(0, 1, N)
        qn = base + nt * gap + rng.normal(0, 1, N)
        fp_items[f"{c}|none"] = {"nll": base, "ntok": nt}
        q_items[f"{c}|none"] = {"nll": qn, "ntok": nt}
        for name, v in rec.items():
            key = f"rescue_K64@{c}" if name == "rescue_K64" else name
            q_items[f"{c}|{key}"] = {"nll": qn - nt * v + rng.normal(0, 0.4, N), "ntok": nt}
            stats[f"{c}|{key}"] = {"sum_dx2": 100.0, "sum_resid2": 100.0 * (1 - min(max(v / 0.4, 0), 1)), "sum_delta2": 50.0}
    q_items.update({f"{c}|rescue_K64@{c}": {"nll": q_items[f"{c}|none"]["nll"] - 0.02 * q_items[f"{c}|none"]["ntok"], "ntok": q_items[f"{c}|none"]["ntok"]} for c in LANGS})
    ids = {c: list(range(N)) for c in LANGS}
    return fa.Run("FP", fp_items, {}, {}, LANGS, ids), fa.Run("INT4", q_items, stats, {}, LANGS, ids)


def state(d=12, k64=4):
    eye = np.eye(d)
    spans = {"k64span": {c: eye[:, :k64].astype(np.float32) for c in LANGS}, "ctrlspan0": {c: eye[:, d - k64:].astype(np.float32) for c in LANGS}}
    V = {c: eye[:, :8].copy() for c in LANGS}
    models = {c: {"models": {"rrr_k2": {"U": eye[:, :2]}, "rrr_k8": {"U": eye[:, 2:10]}}} for c in LANGS}
    cv = [{"model": "global", "c": 0.1, "cv_mse": 0.5, "cv_energy": 1.0, "chosen": True}, {"model": "aaa", "c": 1.0, "cv_mse": 0.4, "cv_energy": 1.0, "chosen": False}]
    return {"languages": LANGS, "oracle": {"lang": V, "global": eye[:, :8]}, "lang": models, "span_basis_float32": spans, "cv_table": cv, "ranks": [1, 2, 8, 64]}


def pt(point, lo, hi, reject=True):
    return {"point": point, "lo": lo, "hi": hi, "reject": reject}


class DecisionRules(unittest.TestCase):
    def test_holm_is_part_of_supported_and_aligned_not_of_not_aligned(self):
        """D-3 (decided 2026-12-08): CI excludes 0 but Holm does not reject -> never 'supported' / 'aligned'; 'not_aligned' and 'inconclusive' stay CI-based."""
        ok = qa.decide_q2(pt(0.08, 0.05, 0.11), pt(0.10, 0.04, 0.16), pt(0.001, -0.01, 0.01))
        self.assertEqual((ok["c21"], ok["c22"]), ("supported", "supported"))
        r1 = qa.decide_q2(pt(0.08, 0.05, 0.11, False), pt(0.10, 0.04, 0.16), pt(0.001, -0.01, 0.01))
        self.assertEqual(r1["c21"], "not_supported")
        self.assertIn("no_language_conditional_structure", r1["wording"])
        self.assertNotIn("language_specific_lowrank_not_in_features", r1["wording"])
        r2 = qa.decide_q2(pt(0.08, 0.05, 0.11), pt(0.10, 0.04, 0.16, False), pt(0.001, -0.01, 0.01))
        self.assertEqual(r2["c22"], "not_supported")
        self.assertIn("high_dimensional_token_specific", r2["wording"])
        r3 = qa.decide_q2(pt(0.08, 0.05, 0.11), pt(0.10, 0.04, 0.16), pt(0.10, 0.06, 0.14, False))
        self.assertEqual(r3["c23"], "inconclusive")
        self.assertFalse(r3["title_flag"])
        self.assertEqual(qa.decide_q2(pt(0.08, 0.05, 0.11), pt(0.10, 0.04, 0.16), pt(0.001, -0.01, 0.01, False))["c23"], "not_aligned")
        self.assertEqual(qa.decide_q2(pt(0.08, 0.05, 0.11), pt(0.10, 0.04, 0.16), pt(0.02, -0.01, 0.05, False))["c23"], "inconclusive")

    def test_decision_rules_q2(self):
        sharp = qa.decide_q2(pt(0.08, 0.05, 0.11), pt(0.10, 0.04, 0.16), pt(0.001, -0.01, 0.01))
        self.assertEqual((sharp["c21"], sharp["c22"], sharp["c23"]), ("supported", "supported", "not_aligned"))
        self.assertEqual(sharp["wording"], ["language_specific_lowrank_not_in_features"]); self.assertFalse(sharp["title_flag"])
        no_lang = qa.decide_q2(pt(0.01, -0.01, 0.03), pt(0.10, 0.04, 0.16), pt(0.0, -0.01, 0.01))
        self.assertEqual(no_lang["c21"], "not_supported"); self.assertEqual(no_lang["wording"], ["no_language_conditional_structure"])
        highdim = qa.decide_q2(pt(0.08, 0.05, 0.11), pt(-0.10, -0.15, -0.05), pt(0.0, -0.01, 0.01))
        self.assertEqual(highdim["c22"], "not_supported"); self.assertEqual(highdim["wording"], ["high_dimensional_token_specific"])
        aligned = qa.decide_q2(pt(0.08, 0.05, 0.11), pt(0.10, 0.04, 0.16), pt(0.10, 0.06, 0.14))
        self.assertEqual(aligned["c23"], "aligned"); self.assertTrue(aligned["title_flag"])
        self.assertEqual(aligned["wording"], ["aligned_with_language_features"])
        incon = qa.decide_q2(pt(0.08, 0.05, 0.11), pt(0.10, 0.04, 0.16), pt(0.02, -0.01, 0.05))
        self.assertEqual(incon["c23"], "inconclusive"); self.assertEqual(incon["wording"], ["c21_c22_supported_alignment_inconclusive"])

    def test_thresholds_are_exactly_the_pre_registered_ones(self):
        self.assertEqual(qa.decide_q2(pt(0.03, 0.001, 0.06), pt(0.1, 0.01, 0.2), pt(0, -0.01, 0.029))["c21"], "supported")            # d1 = 0.03 exactly, CI above 0
        self.assertEqual(qa.decide_q2(pt(0.0299, 0.001, 0.06), pt(0.1, 0.01, 0.2), pt(0, -0.01, 0.029))["c21"], "not_supported")
        self.assertEqual(qa.decide_q2(pt(0.05, 0.0, 0.06), pt(0.1, 0.01, 0.2), pt(0, -0.01, 0.029))["c21"], "not_supported")            # lower bound must be > 0
        self.assertEqual(qa.decide_q2(pt(0.05, 0.01, 0.06), pt(0.1, 0.0, 0.2), pt(0, -0.01, 0.029))["c22"], "not_supported")
        self.assertEqual(qa.decide_q2(pt(0.05, 0.01, 0.06), pt(0.1, 0.01, 0.2), pt(0.05, 0.001, 0.09))["c23"], "aligned")
        self.assertEqual(qa.decide_q2(pt(0.05, 0.01, 0.06), pt(0.1, 0.01, 0.2), pt(0, -0.01, 0.03))["c23"], "inconclusive")                # hi must be < 0.03

    def test_several_outcomes_can_hold_and_undefined_is_refused(self):
        both = qa.decide_q2(pt(0.0, -0.02, 0.02), pt(-0.1, -0.2, -0.01), pt(0.0, -0.01, 0.01))
        self.assertEqual(both["wording"], ["no_language_conditional_structure", "high_dimensional_token_specific"])
        with self.assertRaises(ValueError):
            qa.decide_q2(pt(float("nan"), 0, 1), pt(0, 0, 1), pt(0, 0, 1))


class Planted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = dict(BASE); cls.rec["rescue_K64"] = 0.02
        cls.fp, cls.q = make_runs(cls.rec)
        cls.tmp = tempfile.TemporaryDirectory(); cls.out = Path(cls.tmp.name) / "o"
        cls.res = qa.analyse(cls.fp, cls.q, state(), cls.out, n_boot=400)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_macro_shares_recover_the_planted_values(self):
        m = self.res["macro"].set_index("config")
        for name in ("rescue_full", "rrr_lang_k2", "oracle_lang_k8", "k64span", "mean_global"):
            self.assertAlmostEqual(m.loc[name, "macro_share"], self.rec[name] / GAP, delta=0.05, msg=name)
        self.assertEqual(m.loc["rescue_full", "kind"], "reference"); self.assertEqual(m.loc["rrr_lang_k2", "kind"], "predictive"); self.assertEqual(m.loc["oracle_lang_k8", "kind"], "oracle")
        self.assertIn("ctrlspan_mean", m.index)
        self.assertTrue((m["lang_cluster_lo"] <= m["macro_share"] + 1e-9).all())

    def test_primary_contrasts_and_decision(self):
        c = self.res["contrasts"]
        prim = c[c.family == "H-Q2"].set_index("contrast")
        self.assertAlmostEqual(prim.loc["C2.1", "point"], (0.18 - 0.10) / GAP, delta=0.05)
        self.assertAlmostEqual(prim.loc["C2.2", "point"], (0.34 - 0.5 * 0.40) / GAP, delta=0.04)
        self.assertAlmostEqual(prim.loc["C2.3", "point"], (0.01 - 0.01) / GAP, delta=0.03)
        self.assertTrue((prim["p_holm"] >= prim["p"] - 1e-12).all())
        self.assertEqual(self.res["decision"]["wording"], ["language_specific_lowrank_not_in_features"])

    def test_every_decision_scenario_from_runs(self):
        for name, change, expect in (("no_lang", {"rrr_lang_k2": 0.10}, "no_language_conditional_structure"), ("highdim", {"oracle_lang_k8": 0.05}, "high_dimensional_token_specific"),
                                     ("aligned", {"k64span": 0.14}, "aligned_with_language_features")):
            rec = {**self.rec, **change}
            fp, q = make_runs(rec, seed=1)
            r = qa.analyse(fp, q, state(), Path(self.tmp.name) / name, n_boot=300)
            self.assertIn(expect, r["decision"]["wording"], name)

    def test_files_written_and_columns(self):
        for f in ("restoration_macro.csv", "restoration_by_language.csv", "contrasts.csv", "decision.json", "predictions.csv", "principal_angles.csv", "fit_cv.csv", "heldout_r2.csv"):
            self.assertTrue((self.out / f).exists(), f)
        self.assertEqual(json.loads((self.out / "decision.json").read_text())["c22"], "supported")
        bl = pd.read_csv(self.out / "restoration_by_language.csv")
        self.assertEqual(set(bl.language), set(LANGS)); self.assertTrue(bl.share_defined.all())

    def test_predictions_are_mechanical_and_in_range_for_the_planted_values(self):
        p = self.res["predictions"]
        self.assertEqual(list(p.columns), ["prediction", "observed", "range_lo", "range_hi", "within"])
        row = p[p.prediction.str.startswith("share(rrr_lang_k8)")].iloc[0]
        self.assertTrue(row["within"] == (0.15 <= row["observed"] <= 0.30))

    def test_heldout_r2_rows(self):
        r = self.res["r2"]
        full = r[(r.config == "rescue_full") & (r.language == "aaa")].iloc[0]
        self.assertAlmostEqual(full.r2, 1.0, places=9)                                            # planted: the whole-residual patch leaves resid2 = 0
        mg = r[(r.config == "mean_global") & (r.language == "POOLED")].iloc[0]
        self.assertAlmostEqual(mg.r2, 0.03 / 0.4, places=9)                                       # 1 - sum_resid2 / sum_dx2
        self.assertIn("MACRO_MEAN", set(r.language))

    def test_no_verdict_prose_in_outputs(self):
        for f in self.out.iterdir():
            txt = f.read_text().lower()
            self.assertNotIn("we conclude", txt); self.assertNotIn("verdict", txt)
        self.assertFalse((self.out / "report.md").exists())


class PrincipalAngles(unittest.TestCase):
    def test_principal_angle_overlap_rows(self):
        rows = qa.principal_angle_rows(state(), ks=(2, 8))
        v8 = rows[(rows.subspace == "oracle_V") & (rows.k == 8) & (rows.language == "aaa")].iloc[0]
        self.assertAlmostEqual(v8.overlap_k64span, 1.0)                                           # span (4 columns) inside V_8
        self.assertAlmostEqual(v8.overlap_ctrlspan0, 0.0)                                         # control = last 4 columns, orthogonal to the first 8
        self.assertAlmostEqual(v8.random_expectation, max(8, 4) / 12)
        u8 = rows[(rows.subspace == "rrr_U") & (rows.k == 8)].iloc[0]
        self.assertAlmostEqual(u8.overlap_k64span, 2 / 4)                                        # columns 2 and 3 are shared with the 4-column span
        self.assertTrue(np.isfinite(rows.overlap_ctrl_mean).all())


class LoadAndMerge(unittest.TestCase):
    def test_load_runs_merges_group_files_and_refuses_inconsistent_baselines(self):
        import torch
        fp, q = make_runs(dict(BASE, rescue_K64=0.02))
        tmp = tempfile.TemporaryDirectory(); d = Path(tmp.name)

        def file_for(run, label, keep):
            items = {}
            for (text, name), (nll, nt) in run._items.items():
                if name == "none" or keep(name):
                    items[f"{text}|{name}"] = {"nll": torch.tensor(nll), "ntok": torch.tensor(nt)}
            return {"precision": label, "split": "devtest", "ids": run.ids, "languages": run.languages, "items": items, "stats": {k: v for k, v in run.stats.items() if k.split("|", 1)[1] in {n for (_, n) in run._items}},
                    "fidelity": {}}
        torch.save(file_for(fp, "FP", lambda n: False), d / "restore_FP_none.pt")
        prefixes = {"bounds": ("rescue_",), "mean": ("mean_",), "ridge": ("ridge_",), "rrr": ("rrr_",), "oracle": ("oracle_",), "spans": ("k64span", "ctrlspan", "randsub")}
        for g, pre in prefixes.items():
            torch.save(file_for(q, "INT4", lambda n, pre=pre: n.startswith(pre)), d / f"restore_INT4_q2_{g}.pt")
        rfp, rq = qa.load_runs(d)
        self.assertEqual(set(rq.configs_on("aaa")), set(q.configs_on("aaa")))
        # a group file with another `none` baseline is refused
        bad = torch.load(d / "restore_INT4_q2_mean.pt", weights_only=False)
        bad["items"]["aaa|none"]["nll"] = bad["items"]["aaa|none"]["nll"] + 1e-6
        torch.save(bad, d / "restore_INT4_q2_mean.pt")
        with self.assertRaises(ValueError):
            qa.load_runs(d)
        tmp.cleanup()


class ToyJobEndToEnd(unittest.TestCase):
    def test_analysis_runs_on_the_files_of_a_toy_job(self):
        import os
        from unittest import mock
        from test_srw_q2_run import make_inputs, make_stack, args
        tmp = tempfile.TemporaryDirectory(); d = Path(tmp.name)
        with mock.patch.dict(os.environ, {"G0_WANDB": "0"}):
            from srw import q2_run as qr
            stack = make_stack(); stack.quantize = lambda bits: stack.model.quantize(scale=0.4)
            qr.run_q2(args(d / "job"), stack, make_inputs())
        fp, q = qa.load_runs(d / "job")
        self.assertEqual(fp.languages, q.languages)
        self.assertIn("oracle_lang_k4", q.configs_on(q.languages[0]))
        import torch
        st = torch.load(d / "job/q2_fits.pt", weights_only=False)
        ang = qa.principal_angle_rows(st, ks=(1, 2, 4))
        self.assertTrue(((ang.overlap_k64span >= -1e-9) & (ang.overlap_k64span <= 1 + 1e-9)).all())
        self.assertEqual(len(qa.fit_cv_rows(st)), len(st["cv_table"]))
        r2 = qa.heldout_r2_rows(q)
        self.assertIn("POOLED", set(r2.language))
        prov = qa.provenance(d / "job", d / "job")                                              # hashes every input
        self.assertIn("q2_fits.pt", prov["inputs"])
        tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
