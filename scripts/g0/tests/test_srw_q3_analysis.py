"""SRW WP7 Q3 analysis: switch / excess / confusion measures, the pre-stated decision rules of spec 5.1 on synthetic outcomes, and the guarantee that the rule is applied exactly as pre-stated."""
import csv
import dataclasses
import hashlib
import inspect
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
from srw import common as cm  # noqa: E402
from srw import q3_analysis as an  # noqa: E402
from srw import q3_lid as lid  # noqa: E402

PREREG = HERE.parents[0] / "srw" / "prereg"
SETS = json.loads((PREREG / "q3_sets.json").read_text())
LANGS = SETS["D3"] + SETS["U18"] + SETS["flat"]
D3, U18 = SETS["D3"], SETS["U18"]
CTRL = ["ctrl0", "ctrl1", "ctrl2"]
N_PROMPTS = 100


def dE_default():
    rng = np.random.default_rng(5)
    d = {l: float(rng.uniform(0.02, 0.15)) for l in LANGS}
    d.update({"eng_Latn": -0.019, "por_Latn": -0.03, "sun_Latn": -0.025})
    return d


def make_records(rate, seed=0, n=N_PROMPTS, siblings=None):
    """rate(state, lang, cond) -> P(non-target). Non-target generations are 'sibling' for languages with siblings (half of them), else 'other_script'."""
    rng = np.random.default_rng(seed)
    out = []
    for s in ("FP", "INT4"):
        for l in LANGS:
            for c in ["none", "zero_K64"] + CTRL:
                p = rate(s, l, c)
                for i in range(n):
                    nt = rng.random() < p
                    cat = ("sibling" if rng.random() < 0.5 else "other_script") if nt else "target"
                    out.append({"state": s, "lang": l, "cond": c, "prompt_id": 100 + i, "category": cat})
    return out


BASE = 0.05


def scenario(kind, dE):
    """returns rate function; x = ablation-induced switch, dB = INT4 confusion increase."""
    def rate(s, l, c):
        r = BASE
        if kind == "null":
            return r
        d3 = l in D3
        if kind in ("supported", "supported_not_eng", "only_p31", "p32_p33_not_p31"):
            switch = {"supported": 0.45 if d3 else 0.03, "supported_not_eng": (0.0 if l == "eng_Latn" else 0.5) if d3 else 0.03,
                      "only_p31": 0.5 if d3 else 0.03, "p32_p33_not_p31": 0.05}[kind]
            if c == "zero_K64":
                r += switch
        if kind in ("supported", "supported_not_eng", "p32_p33_not_p31") and s == "INT4" and c in ("none", "zero_K64") + tuple(CTRL):
            if not (kind == "supported_not_eng" and l == "eng_Latn"):
                r += float(np.clip(0.18 - 0.9 * dE[l], 0.0, 0.5)) - 0.05
        if kind == "only_p32" and s == "INT4" and c in ("none", "zero_K64") + tuple(CTRL) and d3:
            r += 0.3
        return float(np.clip(r, 0.0, 0.99))
    return rate


def run(kind, dE=None, seed=1, **kw):
    dE = dE or dE_default()
    if kind == "only_p32":                                      # dE unrelated to who is confused (no Spearman signal)
        rng = np.random.default_rng(11)
        dE = {l: float(rng.normal()) for l in LANGS}
    recs = make_records(scenario(kind, dE), seed=seed)
    e1 = {l: {"dE": dE[l], "E_fp": 0.2 + 0.01 * i} for i, l in enumerate(LANGS)}
    return an.analyse(recs, SETS, e1, **kw)


class TestMeasures(unittest.TestCase):
    def test_switch_rate_and_excess(self):
        # hand-made: language L, FP: none 1/4 non-target, zero 3/4, controls 1/4, 1/4, 2/4 ; INT4: none 2/4
        langs = ["L1"]
        ids = [1, 2, 3, 4]

        def recs(state, cond, nt):
            return [{"state": state, "lang": "L1", "cond": cond, "prompt_id": i, "category": "other_script" if k else "target"} for i, k in zip(ids, nt)]
        r = (recs("FP", "none", [1, 0, 0, 0]) + recs("FP", "zero_K64", [1, 1, 1, 0]) + recs("FP", "ctrl0", [1, 0, 0, 0]) + recs("FP", "ctrl1", [0, 1, 0, 0]) + recs("FP", "ctrl2", [1, 1, 0, 0])
             + recs("INT4", "none", [1, 1, 0, 0]) + recs("INT4", "zero_K64", [1, 1, 1, 1]) + recs("INT4", "ctrl0", [0, 0, 0, 0]) + recs("INT4", "ctrl1", [0, 0, 0, 0]) + recs("INT4", "ctrl2", [0, 0, 0, 0]))
        a = an.arrays(r, langs, ["FP", "INT4"], "primary")
        X = an.excess(a, "FP")
        self.assertAlmostEqual(X.mean(), 0.75 - (0.25 + 0.25 + 0.5) / 3)
        dB = an.baseline_change(a, "INT4")
        self.assertAlmostEqual(dB.mean(), 0.5 - 0.25)

    def test_nontarget_definitions(self):
        r = [{"state": s, "lang": "L1", "cond": c, "prompt_id": i, "category": cat}
             for s in ("FP",) for c in ["none", "zero_K64"] + CTRL for i, cat in enumerate(["target", "low_confidence", "degenerate", "other_script", "sibling", "too_short"])]
        prim = an.arrays(r, ["L1"], ["FP"], "primary")["FP"][0, 0]
        conf = an.arrays(r, ["L1"], ["FP"], "confident")["FP"][0, 0]
        nodeg = an.arrays(r, ["L1"], ["FP"], "no_degenerate")["FP"][0, 0]
        self.assertEqual(prim.tolist(), [0, 1, 1, 1, 1, 1])                       # is_nontarget
        self.assertEqual(conf.tolist(), [0, 0, 0, 1, 1, 0])                       # is_confident_nontarget
        self.assertEqual(nodeg.tolist(), [0, 1, 0, 1, 1, 1])                      # degenerate not counted
        sib = an.arrays(r, ["L1"], ["FP"], "sibling")["FP"][0, 0]
        self.assertEqual(sib.tolist(), [0, 0, 0, 0, 1, 0])

    def test_incomplete_or_mismatched_ids_raise(self):
        r = make_records(lambda s, l, c: 0.1, n=5)
        with self.assertRaises(ValueError):
            an.arrays(r[:-1], LANGS, ["FP", "INT4"], "primary")                  # one generation missing
        r2 = [dict(x) for x in r]
        r2[0]["prompt_id"] = 999
        with self.assertRaises(ValueError):
            an.arrays(r2, LANGS, ["FP", "INT4"], "primary")                      # prompt ids differ between cells

    def test_prompt_cluster_bootstrap_pairs_across_languages_and_states(self):
        # contrast samples must come from ONE draw of prompt ids shared by every language and state: if language A's X equals language B's X prompt by prompt, a contrast of identical groups is exactly 0 in every draw
        rng = np.random.default_rng(0)
        a = {"FP": rng.random((4, 5, 30)), "INT4": rng.random((4, 5, 30))}
        D = an.prompt_draws(30, 50, 3)
        self.assertEqual(D.shape, (50, 30))
        self.assertTrue(np.array_equal(D, an.prompt_draws(30, 50, 3)))
        X = np.tile(rng.random(30), (4, 1))                                      # identical rows for 4 languages
        s = an.group_contrast_samples(X, [0, 1], [2, 3], D)
        self.assertTrue(np.allclose(s, 0))
        # and the same draw index set is used for every language: mean over draws equals gathering the same indices
        one = X[0][D].mean(1)
        self.assertTrue(np.allclose(an.group_means(X, D)[2], one))


class TestDecisionRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = {k: run(k) for k in ("null", "supported", "supported_not_eng", "only_p31", "only_p32", "p32_p33_not_p31")}

    def test_supported(self):
        r = self.R["supported"]
        self.assertTrue(r["holds"]["P3.1"] and r["holds"]["P3.2"] and r["holds"]["P3.3"], r["contrasts"])
        self.assertEqual(an.decide(r)["outcome"], "fallback_supported")

    def test_supported_not_eng(self):
        r = self.R["supported_not_eng"]
        self.assertTrue(r["holds"]["P3.1"] and r["holds"]["P3.2"])
        self.assertTrue(r["shows"]["por_Latn"] and r["shows"]["sun_Latn"] and not r["shows"]["eng_Latn"])
        self.assertEqual(an.decide(r)["outcome"], "fallback_supported_not_eng")

    def test_null_is_not_supported(self):
        r = self.R["null"]
        self.assertFalse(any(r["holds"].values()))
        d = an.decide(r)
        self.assertEqual(d["outcome"], "not_supported")

    def test_p31_alone_is_not_supported(self):
        r = self.R["only_p31"]
        self.assertTrue(r["holds"]["P3.1"] and not r["holds"]["P3.2"])
        self.assertEqual(an.decide(r)["outcome"], "not_supported")

    def test_p32_alone_is_not_supported(self):
        r = self.R["only_p32"]
        self.assertTrue(r["holds"]["P3.2"], r["contrasts"])
        self.assertFalse(r["holds"]["P3.1"] or r["holds"]["P3.3"], r["contrasts"])
        self.assertEqual(an.decide(r)["outcome"], "not_supported")

    def test_p32_with_p33_without_p31_is_supported(self):
        r = self.R["p32_p33_not_p31"]
        self.assertTrue(r["holds"]["P3.2"] and r["holds"]["P3.3"] and not r["holds"]["P3.1"], r["contrasts"])
        self.assertEqual(an.decide(r)["outcome"], "fallback_supported")

    def test_decide_is_a_pure_function_of_the_three_holds_and_the_eng_exception(self):
        mk = lambda h, shows=None: {"holds": dict(zip(("P3.1", "P3.2", "P3.3"), h)), "shows": shows or {"eng_Latn": True, "por_Latn": True, "sun_Latn": True}, "rules_sha256": an.rules_sha256()}
        table = {(0, 0, 0): "not_supported", (1, 0, 0): "not_supported", (0, 0, 1): "not_supported", (1, 0, 1): "not_supported",
                 (0, 1, 0): "not_supported", (1, 1, 0): "fallback_supported", (0, 1, 1): "fallback_supported", (1, 1, 1): "fallback_supported"}
        for h, want in table.items():
            self.assertEqual(an.decide(mk(h))["outcome"], want, h)
        self.assertEqual(an.decide(mk((1, 1, 1), {"eng_Latn": False, "por_Latn": True, "sun_Latn": True}))["outcome"], "fallback_supported_not_eng")
        self.assertEqual(an.decide(mk((1, 1, 1), {"eng_Latn": False, "por_Latn": True, "sun_Latn": False}))["outcome"], "fallback_supported")   # the exception needs BOTH por and sun
        self.assertEqual(an.decide(mk((0, 0, 0), {"eng_Latn": False, "por_Latn": True, "sun_Latn": True}))["outcome"], "not_supported")        # never rescued without the aggregate rule

    def test_pol_is_descriptive_only(self):
        r = self.R["supported"]
        self.assertIn("D4", r["descriptive"])
        flipped = dict(r, descriptive={})                                          # decision does not read the descriptive block
        self.assertEqual(an.decide(flipped)["outcome"], an.decide(r)["outcome"])


class TestPreStatedRule(unittest.TestCase):
    def test_rules_match_spec_text(self):
        spec = cm.SPEC_PATH.read_text()
        sec = spec[spec.index("## 5. Question 3"):spec.index("## 6. Jobs overview")]
        R = an.RULES
        self.assertIn("<= -0.4", sec)
        self.assertEqual(R.rho_max, -0.4)
        self.assertIn("B = 2000, seed 3", sec)
        self.assertEqual((R.n_boot, R.seed), (2000, 3))
        self.assertIn("X_l^FP > 0.2", sec)
        self.assertEqual(R.flag_x, 0.2)
        self.assertIn(">= 20/27", sec)
        self.assertEqual(R.min_positive_languages, 20)
        self.assertIn("accuracy < 0.9", sec)
        self.assertEqual(R.gold_min_accuracy, 0.9)
        self.assertEqual(R.alpha, 0.05)
        self.assertEqual(R.group_cond, "zero_K64")
        self.assertEqual(R.control_conds, ("ctrl0", "ctrl1", "ctrl2"))

    def test_rules_are_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            an.RULES.alpha = 0.5

    def test_other_thresholds_are_refused(self):
        recs = make_records(lambda s, l, c: 0.1, n=5)
        e1 = {l: {"dE": 0.0, "E_fp": 0.1} for l in LANGS}
        with self.assertRaises(ValueError):
            an.analyse(recs, SETS, e1, rules=dataclasses.replace(an.RULES, alpha=0.2))
        with self.assertRaises(ValueError):
            an.decide({"holds": {}, "shows": {}, "rules_sha256": "x"}, rules=dataclasses.replace(an.RULES, rho_max=-0.1))
        with self.assertRaises(ValueError):
            an.decide({"holds": {"P3.1": True, "P3.2": True, "P3.3": True}, "shows": {}, "rules_sha256": "not the pre-stated hash"})

    def test_signatures_expose_no_threshold_parameters(self):
        allowed = {"analyse": {"records", "sets", "e1", "rules", "kind", "exclude_langs", "siblings", "gold_accuracy"}, "decide": {"results", "rules"}}
        for fn, ok in allowed.items():
            names = set(inspect.signature(getattr(an, fn)).parameters)
            self.assertTrue(names <= ok, (fn, names - ok))

    def test_results_record_the_rule_hash_and_do_not_depend_on_results_for_thresholds(self):
        r = run("supported")
        self.assertEqual(r["rules_sha256"], an.rules_sha256())
        self.assertEqual(r["rules_sha256"], hashlib.sha256(json.dumps(dataclasses.asdict(an.RULES), sort_keys=True).encode()).hexdigest())
        # same rule on a clearly different data set: only the data change the outcome, the thresholds stay
        self.assertEqual(run("null")["rules_sha256"], r["rules_sha256"])
        # the decision source never derives a cut-off from data (no quantile/percentile/median of results in decide)
        src = inspect.getsource(an.decide)
        self.assertFalse(re.search(r"percentile|quantile|median|np\.mean|argsort", src))

    def test_decision_is_deterministic(self):
        a, b = run("supported", seed=2), run("supported", seed=2)
        self.assertEqual(json.dumps(a["contrasts"], sort_keys=True, default=float), json.dumps(b["contrasts"], sort_keys=True, default=float))


class TestValiditySensitivityAndTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = run("supported")

    def test_validity_counts_and_flags(self):
        v = self.res["validity"]
        self.assertEqual(v["n_languages"], 27)
        self.assertTrue(0 <= v["n_positive_holm"] <= 27)
        self.assertIn("eng_Latn", v["flagged_x_gt_0_2"])                           # X = 0.45 > 0.2
        self.assertEqual(v["behavioural_effect"], v["n_positive_holm"] >= 20)
        self.assertIn("spearman_x_fp_vs_E_fp", v)

    def test_sensitivity_variants_and_gold_filter(self):
        recs = make_records(scenario("supported", dE_default()), seed=1)
        e1 = {l: {"dE": dE_default()[l], "E_fp": 0.2} for l in LANGS}
        acc = {l: {"accuracy": 1.0} for l in LANGS}
        acc["eng_Latn"]["accuracy"] = 0.5
        sens = an.sensitivity(recs, SETS, e1, gold_accuracy=acc)
        self.assertEqual(set(sens), {"primary", "confident", "no_degenerate", "gold_filtered"})
        self.assertEqual(sens["gold_filtered"]["excluded"], ["eng_Latn"])
        self.assertIn(sens["primary"]["outcome"], ("fallback_supported", "fallback_supported_not_eng"))

    def test_write_tables(self):
        recs = make_records(scenario("supported", dE_default()), seed=1)
        e1 = {l: {"dE": dE_default()[l], "E_fp": 0.2} for l in LANGS}
        sib = {"eng_Latn": ["sco_Latn"], "por_Latn": ["spa_Latn"]}
        with tempfile.TemporaryDirectory() as d:
            out = an.write_tables(recs, SETS, e1, d, siblings=sib, gold_accuracy={l: {"accuracy": 1.0} for l in LANGS})
            names = {p.name for p in Path(d).iterdir()}
            for n in ("switch_by_language.csv", "contrasts.csv", "validity.csv", "sensitivity.csv", "decision.json"):
                self.assertIn(n, names)
            rows = list(csv.DictReader(open(Path(d) / "switch_by_language.csv")))
            self.assertEqual(len(rows), 27 * 2)
            self.assertIn("X", rows[0]) and self.assertIn("dB", rows[0])
            dec = json.loads((Path(d) / "decision.json").read_text())
            self.assertIn(dec["outcome"], ("fallback_supported", "fallback_supported_not_eng", "not_supported"))
            self.assertEqual(dec["rules_sha256"], an.rules_sha256())
            self.assertFalse(any(p.suffix == ".md" for p in Path(d).iterdir()))     # no verdict prose


if __name__ == "__main__":
    unittest.main()
