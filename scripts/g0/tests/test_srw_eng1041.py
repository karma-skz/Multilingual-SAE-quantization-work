"""SRW J5 (spec 9.3): configuration list, the pre-registered decision rule, the analysis on synthetic items with known answers, the gate, and the runner wiring with a stubbed frozen run."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
import phase1_func_run as fr  # noqa: E402
from srw import eng1041_analysis as an  # noqa: E402
from srw import eng1041_run as run  # noqa: E402

LANGS = ["eng_Latn", "deu_Latn", "jpn_Jpan"]


def fake_manifest():
    ranked = {"eng_Latn": [1041] + list(range(100, 200)), "deu_Latn": list(range(300, 400)), "jpn_Jpan": list(range(500, 600))}
    ctrls = {c: {"K64": [list(range(1000 + 70 * r, 1064 + 70 * r)) for r in range(5)]} for c in LANGS}
    return {"languages": LANGS, "groups": {c: {"all": v} for c, v in ranked.items()}, "sizes": {c: {"K16": 16, "K64": 64, "all": 101} for c in LANGS}, "controls": ctrls}


def synth_items(n=40, tok=10, group=33.0, minus=32.0, repl=32.2, ctrl=31.0, none=30.0, single=None, noise=0.0, seed=0):
    """Per-sentence NLL sums with known per-token values; same tokens in every config."""
    rng = np.random.default_rng(seed)
    nm = an.names()
    z = lambda v: torch.tensor(v + noise * rng.standard_normal(n), dtype=torch.float64)
    items = {}
    for lang in LANGS:
        items[f"{lang}|none"] = {"nll": z(none), "ntok": torch.full((n,), tok, dtype=torch.long)}
        items[f"{lang}|{nm['single']}"] = {"nll": z(none + (single or {}).get(lang, 1.0)), "ntok": torch.full((n,), tok, dtype=torch.long)}
    e = "eng_Latn"
    items[f"{e}|{nm['group']}"] = {"nll": z(group)}
    items[f"{e}|{nm['minus']}"] = {"nll": z(minus)}
    items[f"{e}|{nm['repl']}"] = {"nll": z(repl)}
    for c in nm["ctrls"]:
        items[f"{e}|{c}"] = {"nll": z(ctrl)}
    return items


class TestConfigs(unittest.TestCase):
    def test_variants(self):
        cfgs = {c["name"]: c for c in run.j5_configs(fake_manifest(), LANGS)}
        g, m, r = cfgs["zero_K64@eng_Latn"], cfgs["zero_K64m1041@eng_Latn"], cfgs["zero_K64r1041@eng_Latn"]
        self.assertEqual(g["idx"].numel(), 64); self.assertIn(1041, g["idx"].tolist())
        self.assertEqual(m["idx"].numel(), 63); self.assertNotIn(1041, m["idx"].tolist())
        self.assertEqual(set(m["idx"].tolist()), set(g["idx"].tolist()) - {1041})
        self.assertEqual(r["idx"].numel(), 64); self.assertNotIn(1041, r["idx"].tolist()); self.assertIn(163, r["idx"].tolist())   # rank 65 of the fake list
        self.assertEqual(cfgs["zero_f1041"]["idx"].tolist(), [1041]); self.assertEqual(cfgs["zero_f1041"]["langs"], {0, 1, 2})
        self.assertEqual(sorted(n for n in cfgs if n.startswith("ctrl")), [f"ctrl{i}_K64@eng_Latn" for i in range(5)])
        self.assertTrue(all(c["langs"] == {0} for n, c in cfgs.items() if n != "zero_f1041"))
        fr.validate_configs(list(cfgs.values()))

    def test_feature_must_be_in_group(self):
        with self.assertRaises(ValueError):
            run.j5_configs(fake_manifest(), LANGS, feature=999999)
        with self.assertRaises(ValueError):
            run.j5_configs(fake_manifest(), ["deu_Latn"])

    def test_real_manifest_positions(self):
        man = json.loads((HERE.parents[2] / "reports/functional_validation/groups_manifest.json").read_text())
        cfgs = {c["name"]: c for c in run.j5_configs(man, man["languages"])}
        self.assertEqual(cfgs["zero_K64@eng_Latn"]["idx"].tolist(), man["groups"]["eng_Latn"]["all"][:64])
        self.assertIn(6490, cfgs["zero_K64r1041@eng_Latn"]["idx"].tolist())
        self.assertEqual(len(cfgs["zero_f1041"]["langs"]), 27)


class TestRule(unittest.TestCase):
    def test_all_branches(self):
        B, C, A = (-0.03, -0.01), (-0.01, 0.01), (0.01, 0.03)
        self.assertEqual(an.classify(B, C), "not carried by 1041")
        self.assertEqual(an.classify(B, B), "shared")
        self.assertEqual(an.classify(B, A), "not carried; 1041 opposes the drop")
        self.assertEqual(an.classify(C, B), "carried by 1041")
        self.assertEqual(an.classify(A, B), "carried by 1041")
        self.assertEqual(an.classify(C, C), "inconclusive")
        self.assertEqual(an.classify(A, A), "inconclusive")
        self.assertEqual(an.classify((-0.02, 0.0), B), "carried by 1041")   # an upper bound of exactly 0 covers 0


class TestAnalysis(unittest.TestCase):
    def test_known_values_carried(self):
        fp = synth_items(group=33.0, minus=32.0, repl=32.2)
        q = synth_items(group=32.5, minus=32.0, repl=32.2)      # dE_K64 = -0.05 per token; without 1041 no change
        a = an.analyse(fp, q, LANGS, n_boot=200)
        v = a["variants"]["clean"]
        self.assertAlmostEqual(v["group"]["E_fp"]["point"], 0.2); self.assertAlmostEqual(v["group"]["E_q"]["point"], 0.15)
        self.assertAlmostEqual(v["group"]["dE"]["point"], -0.05); self.assertAlmostEqual(v["minus"]["dE"]["point"], 0.0)
        self.assertAlmostEqual(v["minus"]["delta"]["point"], -0.05)
        self.assertEqual(v["minus"]["verdict"], "carried by 1041"); self.assertEqual(v["repl"]["verdict"], "carried by 1041")
        self.assertFalse(a["gate_repro"]["passed"]); self.assertTrue(a["primary"]["verdict"].startswith("no verdict"))

    def test_gate_and_not_carried_with_noise(self):
        fp = synth_items(group=33.0, minus=32.9, repl=32.9, noise=0.05, seed=1)
        q = synth_items(group=32.5, minus=32.4, repl=32.4, noise=0.05, seed=2)
        ref = {"E_fp": 0.2, "E_q": 0.15, "dE": -0.05, "L_fp": 3.0, "L_q": 3.0}
        a = an.analyse(fp, q, LANGS, n_boot=500, ref=ref)
        self.assertTrue(a["gate_repro"]["passed"], a["gate_repro"])
        self.assertEqual(a["primary"]["verdict"], "not carried by 1041")
        d = a["variants"]["clean"]["minus"]["delta"]; self.assertLess(d["lo"], 0); self.assertGreater(d["hi"], 0)

    def test_control_sets_use_their_draws(self):
        fp, q = synth_items(), synth_items(group=32.5)
        for r, val in ((1, 35.0), (2, 35.0)):                    # contaminated draws 1 and 2 only enter the e1 and all sets
            fp[f"eng_Latn|ctrl{r}_K64@eng_Latn"]["nll"] = torch.full((40,), val, dtype=torch.float64)
        a = an.analyse(fp, q, LANGS, n_boot=100)
        self.assertAlmostEqual(a["variants"]["clean"]["group"]["E_fp"]["point"], 0.2)
        self.assertAlmostEqual(a["variants"]["e1"]["group"]["E_fp"]["point"], (33.0 - (31 + 35 + 35) / 3) / 10)

    def test_token_mismatch_raises(self):
        fp, q = synth_items(), synth_items()
        q["eng_Latn|none"]["ntok"] = q["eng_Latn|none"]["ntok"] + 1
        with self.assertRaises(ValueError):
            an.analyse(fp, q, LANGS, n_boot=10)

    def test_single_feature_table(self):
        fp = synth_items(single={"eng_Latn": 2.0, "deu_Latn": 1.5, "jpn_Jpan": 0.5})
        q = synth_items(single={"eng_Latn": 1.0, "deu_Latn": 1.5, "jpn_Jpan": 0.5})
        t = an.single_feature_table(fp, q, LANGS, "zero_f1041")
        rows = {r["language"]: r for r in t["rows"]}
        self.assertAlmostEqual(rows["eng_Latn"]["S_fp"], 0.2); self.assertAlmostEqual(rows["eng_Latn"]["dS"], -0.1)
        self.assertEqual(t["summary"], {"eng_rank_S_fp": 1, "n_languages": 3, "n_ge_half_eng": 1})

    def test_write_tables(self):
        a = an.analyse(synth_items(), synth_items(group=32.5), LANGS, n_boot=50)
        with tempfile.TemporaryDirectory() as d:
            dec = an.write_tables(a, d)
            self.assertEqual(dec["secondary"]["clean/minus"], "carried by 1041")
            lines = (Path(d) / "variants.csv").read_text().strip().splitlines()
            self.assertEqual(len(lines), 1 + 3 * 3)
            self.assertEqual(len((Path(d) / "single_feature.csv").read_text().strip().splitlines()), 1 + len(LANGS))
            self.assertIn("passed", json.loads((Path(d) / "gate_repro.json").read_text()))


class TestRunner(unittest.TestCase):
    def _stub(self, fp, q):
        def stub(argv):
            out = Path(argv[argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
            self.assertEqual(argv[-2:], ["--preset", "none"])
            fr.build_configs(fake_manifest(), LANGS, LANGS, [], {}, "K64")          # the frozen main calls the module attribute
            for key, it in (("FP", fp), ("INT4", q)):
                torch.save({"precision": key, "languages": LANGS, "items": it}, out / f"func_lm_eval_{key}.pt")
        return stub

    def test_main_writes_meta(self):
        orig = fr.build_configs
        try:
            with tempfile.TemporaryDirectory() as d:
                meta = run.main(["--out", d, "--split", "eval", "--precisions", "FP", "4", "--no-wandb", "--n-boot", "50"], run=self._stub(synth_items(), synth_items(group=32.5)))
                self.assertEqual(len(meta["configs"]), 9)
                self.assertEqual(set(meta["item_files_sha256"]), {"func_lm_eval_FP.pt", "func_lm_eval_INT4.pt"})
                on_disk = json.loads((Path(d) / "meta_eng1041.json").read_text())
                self.assertEqual(on_disk["analysis"]["variants"]["clean"]["minus"]["verdict"], "carried by 1041")
        finally:
            fr.build_configs = orig

    def test_wandb_path(self):
        logged = {}

        class Run:
            id = "abc123"; summary = {}
            def finish(self): logged["finished"] = True

        class Lg:
            active = True; run = Run()
            def log(self, d): logged.update(d)

        orig = fr.build_configs
        try:
            with tempfile.TemporaryDirectory() as d:
                run.main(["--out", d, "--split", "eval", "--precisions", "FP", "4", "--n-boot", "20"], run=self._stub(synth_items(), synth_items(group=32.5)),
                         wandb_start=lambda **kw: Lg())
                self.assertEqual((Path(d) / "wandb_run_id.txt").read_text().strip(), "abc123")
                self.assertTrue(logged["finished"]); self.assertIn("verdict", Run.summary)
        finally:
            fr.build_configs = orig

    def test_refuses_preset(self):
        with self.assertRaises(SystemExit):
            run.main(["--out", "x", "--precisions", "FP", "--preset", "eval", "--no-wandb"], run=lambda a: None)
        with self.assertRaises(SystemExit):
            run.main(["--out", "x", "--no-wandb"], run=lambda a: None)


if __name__ == "__main__":
    unittest.main()
