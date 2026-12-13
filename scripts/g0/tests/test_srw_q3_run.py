"""SRW WP7 Q3 runner: state handling, per-language conditions, gates, resume, provenance, wandb, the separate LID stage and the whole chain on the toy model with a mocked LID."""
import csv
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
from srw import common as cm  # noqa: E402
from srw import q3_analysis as an  # noqa: E402
from srw import q3_generate as g  # noqa: E402
from srw import q3_lid as lid  # noqa: E402
from srw import q3_run as run  # noqa: E402
import srw_toy as toy  # noqa: E402

PREREG = HERE.parents[0] / "srw" / "prereg"
BOS, EOS, PAD = toy.BOS, 0, 0
LANGS = ["eng_Latn", "por_Latn", "sun_Latn", "spa_Latn", "rus_Cyrl"]
SETS = {"D3": LANGS[:3], "D4": LANGS[:3], "U18": LANGS[3:], "flat": []}
PL, GL, NP = 5, 8, 6
LABELS = ["__label__" + x for x in LANGS + ["sco_Latn", "glg_Latn"]]


class FakeTok:
    bos_token_id, eos_token_id, pad_token_id = BOS, EOS, PAD

    def decode(self, ids, skip_special_tokens=True):
        sp = {BOS: "<bos>"} if not skip_special_tokens else {}
        return " ".join(sp.get(i, f"w{i}") for i in ids if not (skip_special_tokens and i in (BOS, EOS)))


class FakeStack:
    """Duck-typed stand-in for common.Stack on the toy model; counts restore/quantize calls and records the order."""
    def __init__(self, scale4=0.6):
        self.m = toy.ToyModel()
        self.sae = toy.ToySAE(F=128)
        self.model = self.m
        self.W_dec, self.encode, self.bos, self.tok, self.device = self.sae.W_dec, self.sae.encode, BOS, FakeTok(), None
        self.original_state_cpu = self.m.state_dict()
        self.calls, self.scale4 = [], scale4

    def lower_at(self, L):
        return self.m.lower_at(L)

    def upper_at(self, L):
        return self.m.upper_at(L)

    def restore(self):
        self.calls.append("restore")
        self.m.restore()

    def quantize(self, bits):
        self.calls.append(f"quantize{bits}")
        self.m.quantize(scale=self.scale4 if bits == 4 else 0.1)


def make_doc(seed=0):
    gen = torch.Generator().manual_seed(seed)
    prompts = {}
    for l in LANGS:
        prompts[l] = [{"id": 10 + i, "prompt_token_ids": [BOS] + torch.randint(2, toy.V, (PL,), generator=gen).tolist(),
                       "gold_token_ids": torch.randint(2, toy.V, (GL,), generator=gen).tolist(), "n_chars": 40} for i in range(NP)]
    return {"schema": "q3_prompts_v1", "split": "devtest", "bos_id": BOS, "prompt_len": PL, "gold_len": GL, "min_tokens": PL + GL, "n_qualifying": NP,
            "languages": LANGS, "ids": [10 + i for i in range(NP)], "prompts": prompts}


def make_manifest(k=64, F=128):
    gen = torch.Generator().manual_seed(1)
    groups, controls = {}, {}
    for l in LANGS:
        perm = torch.randperm(F, generator=gen).tolist()
        grp, rest = perm[:k], perm[k:]
        groups[l] = {"all": grp}
        controls[l] = {f"K{k}": [torch.tensor(rest)[torch.randperm(len(rest), generator=gen)].tolist() for _ in range(3)]}
    return {"languages": LANGS, "groups": groups, "controls": controls}


class Gen(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "job"
        self.doc, self.man = make_doc(), make_manifest()
        self.stack = FakeStack()

    def tearDown(self):
        self.tmp.cleanup()

    def go(self, stack=None, states=("FP", "INT4"), **kw):
        gates = cm.GateRecorder(self.out / "gates.json")
        kw.setdefault("n_new", 4)
        kw.setdefault("batch", 4)
        return run.run_generation(stack or self.stack, self.doc, self.man, list(states), self.out, gates, **kw), gates

    def rows(self, state):
        return [json.loads(l) for l in (self.out / f"gen_{state}.jsonl").read_text().splitlines()]


class TestGeneration(Gen):
    def test_files_rows_and_states(self):
        self.go()
        for s in ("FP", "INT4"):
            r = self.rows(s)
            self.assertEqual(len(r), len(LANGS) * 5 * NP)
            self.assertEqual({x["state"] for x in r}, {s})
            self.assertEqual({x["cond"] for x in r}, {"none", "zero_K64", "ctrl0", "ctrl1", "ctrl2"})
            self.assertEqual([x["lang"] for x in r][::5 * NP], LANGS)                      # language order of the roster
        self.assertIn("quantize4", self.stack.calls)

    def test_enter_state_called_before_each_state_and_state_gate_recorded(self):
        _, gates = self.go()
        self.assertEqual(self.stack.calls, ["restore", "restore", "quantize4", "restore"])  # FP: restore; INT4: restore + quantize; end: restore
        for s in ("FP", "INT4"):
            self.assertTrue(gates.gates[f"G-STATE-{s}"]["ok"])
        self.assertEqual(gates.gates["G-STATE-FP"]["detail"]["expect"], "equal")
        self.assertEqual(gates.gates["G-STATE-INT4"]["detail"]["expect"], "differs")
        self.assertTrue((self.out / "gates.json").exists())

    def test_int4_generation_uses_quantized_weights_and_fp_does_not(self):
        self.go()
        st = FakeStack()
        lo, up = st.lower_at(12), st.upper_at(12)
        l = LANGS[0]
        p = torch.tensor([x["prompt_token_ids"] for x in self.doc["prompts"][l]])
        fp = g.greedy_generate(lo, up, st.encode, st.W_dec, p, 4, None, BOS).tolist()
        st.m.quantize(scale=0.6)
        q = g.greedy_generate(st.lower_at(12), st.upper_at(12), st.encode, st.W_dec, p, 4, None, BOS).tolist()
        none = lambda s: [x["gen_token_ids"] for x in self.rows(s) if x["lang"] == l and x["cond"] == "none"]
        self.assertEqual(none("FP"), fp)
        self.assertEqual(none("INT4"), q)
        self.assertNotEqual(fp, q)

    def test_conditions_use_the_languages_own_group_and_controls(self):
        self.go(states=("FP",))
        for l in LANGS[:2]:
            conds = {c.name: c for c in g.make_conditions(l, self.man)}
            st = FakeStack()
            p = torch.tensor([x["prompt_token_ids"] for x in self.doc["prompts"][l]])
            for name in ("zero_K64", "ctrl1"):
                ref = g.greedy_generate(st.lower_at(12), st.upper_at(12), st.encode, st.W_dec, p, 4, conds[name], BOS).tolist()
                got = [x["gen_token_ids"] for x in self.rows("FP") if x["lang"] == l and x["cond"] == name]
                self.assertEqual(got, ref, (l, name))
        a = [x["gen_token_ids"] for x in self.rows("FP") if x["lang"] == LANGS[0] and x["cond"] == "zero_K64"]
        b = [x["gen_token_ids"] for x in self.rows("FP") if x["lang"] == LANGS[0] and x["cond"] == "none"]
        self.assertNotEqual(a, b)                                                           # the ablation does something

    def test_sham_rerun_and_state_difference_gates(self):
        _, gates = self.go()
        for s in ("FP", "INT4"):
            self.assertTrue(gates.gates[f"G-SHAM-{s}"]["ok"])
            self.assertTrue(gates.gates[f"G-RERUN-{s}"]["ok"])
            self.assertFalse(gates.gates[f"G-RERUN-{s}"]["abort"])                          # warn gate
            self.assertTrue(gates.gates[f"G-SHAM-{s}"]["abort"])
        self.assertTrue(gates.gates["G-STATES-DIFFER"]["ok"])

    def test_identical_states_abort(self):
        class Same(FakeStack):
            def quantize(self, bits):
                self.calls.append("q")
                self.m.quantize(scale=0.0)
        with self.assertRaises(cm.GateError):
            self.go(stack=Same())
        self.assertFalse(json.loads((self.out / "gates.json").read_text())["G-STATE-INT4"]["ok"])   # recorded BEFORE the raise

    def test_edit_failure_gate_is_recorded_before_raising(self):
        bad = FakeStack()
        orig = g.gate_sham_equals_none
        g.gate_sham_equals_none = lambda *a, **k: (_ for _ in ()).throw(cm.GateError("boom"))
        try:
            with self.assertRaises(cm.GateError):
                self.go(stack=bad)
        finally:
            g.gate_sham_equals_none = orig
        self.assertFalse(json.loads((self.out / "gates.json").read_text())["G-SHAM-FP"]["ok"])

    def test_resume_skips_finished_pairs(self):
        self.go()
        before = {p: p.stat().st_mtime_ns for p in (self.out / "gen_parts").rglob("*.jsonl")}
        merged = (self.out / "gen_INT4.jsonl").read_text()
        (self.out / "gen_parts" / "INT4" / f"{LANGS[2]}.jsonl").unlink()
        (self.out / "gen_INT4.jsonl").unlink()
        st = FakeStack()
        self.go(stack=st)
        self.assertEqual(st.calls, ["restore", "quantize4", "restore"])                    # FP complete: not entered again; INT4 entered once
        after = {p: p.stat().st_mtime_ns for p in (self.out / "gen_parts").rglob("*.jsonl")}
        for p, t in before.items():
            if p.name != f"{LANGS[2]}.jsonl" or p.parent.name != "INT4":
                self.assertEqual(after[p], t, p)
        self.assertEqual((self.out / "gen_INT4.jsonl").read_text(), merged)                # same result after resuming
        gates = json.loads((self.out / "gates.json").read_text())
        self.assertIn("G-STATE-FP", gates)                                                 # earlier gates survive the restart

    def test_fully_finished_run_does_not_touch_the_model(self):
        self.go()
        st = FakeStack()
        self.go(stack=st)
        self.assertEqual(st.calls, [])

    def test_changed_arguments_cannot_resume_into_old_outputs(self):
        self.go()
        with self.assertRaises(cm.FingerprintError):
            self.go(n_new=5)

    def test_meta_has_provenance_and_output_hashes(self):
        self.go(logger=None)
        m = json.loads((self.out / "meta_q3.json").read_text())
        for k in ("spec_sha256", "code_sha256", "prompts_sha256", "manifest_sha256", "states", "seconds_per_state", "n_generations", "outputs_sha256", "args", "prereg_sha256", "fingerprint"):
            self.assertIn(k, m)
        self.assertEqual(m["spec_sha256"], cm.spec_sha256())
        self.assertEqual(m["outputs_sha256"]["gen_FP.jsonl"], hashlib.sha256((self.out / "gen_FP.jsonl").read_bytes()).hexdigest())
        self.assertEqual(m["n_generations"], {"FP": len(LANGS) * 5 * NP, "INT4": len(LANGS) * 5 * NP})
        self.assertTrue((self.out / "prompts_q3.json").exists())
        self.assertEqual(set(m["prereg_sha256"]), {"q3_siblings.json", "q3_sets.json", "q3_glotlid_labels.json"})

    def test_logger_receives_gates_and_counts_and_is_finished(self):
        class L:
            def __init__(self):
                self.logs, self.summary, self.done = [], {}, False

            def log(self, d):
                self.logs.append(d)

            def set_run_summary(self, d):
                self.summary.update(d)

            def close(self):
                self.done = True
        lg = L()
        self.go(logger=lg)
        keys = {k for d in lg.logs for k in d}
        self.assertTrue({"seconds/FP", "seconds/INT4", "n_generations/FP", "n_generations/INT4"} <= keys)
        self.assertEqual(lg.summary["gates_ok"], True)
        self.assertEqual(lg.summary["outputs_sha256/gen_FP.jsonl"], hashlib.sha256((self.out / "gen_FP.jsonl").read_bytes()).hexdigest())
        self.assertTrue(lg.done)

    def test_wrong_bos_or_missing_language_raises(self):
        bad = make_doc()
        bad["bos_id"] = 7
        gates = cm.GateRecorder(self.out / "gates.json")
        with self.assertRaises(ValueError):
            run.run_generation(self.stack, bad, self.man, ["FP"], self.out, gates, n_new=2, batch=4)
        man = make_manifest()
        del man["groups"][LANGS[0]]
        with self.assertRaises(ValueError):
            run.run_generation(FakeStack(), make_doc(), man, ["FP"], Path(self.tmp.name) / "other", cm.GateRecorder(Path(self.tmp.name) / "other" / "gates.json"), n_new=2, batch=4)

    def test_max_prompts_and_languages_for_smoke(self):
        self.go(states=("FP",), languages=LANGS[:2], max_prompts=3)
        r = self.rows("FP")
        self.assertEqual({x["lang"] for x in r}, set(LANGS[:2]))
        self.assertEqual(len(r), 2 * 5 * 3)


class TestArgs(unittest.TestCase):
    def test_precisions_to_states(self):
        self.assertEqual(run.states_from_precisions(["FP", "4"]), ["FP", "INT4"])
        self.assertEqual(run.states_from_precisions(["FP", "4", "6"]), ["FP", "INT4", "INT6"])
        with self.assertRaises(ValueError):
            run.states_from_precisions(["FP", "5"])
        with self.assertRaises(ValueError):
            run.states_from_precisions(["4"])                                                # FP is the baseline of dB and of X^FP

    def test_wandb_defaults_to_offline(self):
        old = os.environ.pop("WANDB_MODE", None)
        try:
            run.wandb_env()
            self.assertEqual(os.environ["WANDB_MODE"], "offline")
            os.environ["WANDB_MODE"] = "online"
            run.wandb_env()
            self.assertEqual(os.environ["WANDB_MODE"], "online")                            # an explicit choice is kept
        finally:
            os.environ.pop("WANDB_MODE", None)
            if old is not None:
                os.environ["WANDB_MODE"] = old

    def test_parser_accepts_job_command_line(self):
        a = run.build_parser().parse_args(["--out", "o", "--flores-root", "f", "--manifest", "m", "--prompts", "p", "--commit", "c", "--precisions", "FP", "4", "--n-new", "32", "--batch", "25"])
        self.assertEqual((a.n_new, a.batch, a.stages), (32, 25, ["generate"]))


class StubFt:
    """fastText stand-in: label by a marker word in the text; probability fixed."""
    def __init__(self):
        self.seen = []

    def get_labels(self):
        return LABELS

    def predict(self, text, k=1):
        self.seen.append(text)
        lab = "por_Latn" if "w3" in text else "eng_Latn"
        return tuple(["__label__" + lab] + ["__label__eng_Latn"] * (k - 1)), tuple([0.9] + [0.05] * (k - 1))


def label_overrides():
    return {l: l for l in LANGS}


class TestLidStage(Gen):
    def lid_args(self, **kw):
        d = dict(model=StubFt(), decode=FakeTok().decode, eos_id=EOS, special_ids={BOS, EOS, PAD}, label_doc=json.loads((PREREG / "q3_glotlid_labels.json").read_text()),
                 siblings_doc={"siblings": {"eng_Latn": ["sco_Latn"], "por_Latn": ["glg_Latn"]}, "comparators": {}}, overrides=label_overrides())
        d.update(kw)
        return d

    def test_unverified_label_map_fails_clearly(self):
        self.go()
        with self.assertRaises(run.LabelMapUnverified) as cm_:
            run.run_lid(self.out, self.doc, **self.lid_args(overrides=None))
        self.assertIn("unverified", str(cm_.exception).lower())
        self.assertIn("get_labels", str(cm_.exception))
        with self.assertRaises(run.LabelMapUnverified):                                      # an override map that leaves a language out is not a verification either
            run.run_lid(self.out, self.doc, **self.lid_args(overrides={"eng_Latn": "eng_Latn"}))
        self.assertFalse((self.out / "lid_labels.jsonl").exists())

    def test_verified_doc_is_accepted(self):
        self.go()
        doc = {"verified": True, "map": {l: {"label": l} for l in LANGS}}
        run.run_lid(self.out, self.doc, **self.lid_args(label_doc=doc, overrides=None))
        self.assertTrue((self.out / "lid_labels.jsonl").exists())

    def test_lid_labels_gold_and_meta(self):
        self.go()
        stub = StubFt()
        run.run_lid(self.out, self.doc, **self.lid_args(model=stub))
        recs = [json.loads(l) for l in (self.out / "lid_labels.jsonl").read_text().splitlines()]
        self.assertEqual(len(recs), 2 * len(LANGS) * 5 * NP)
        self.assertTrue({r["category"] for r in recs} <= set(lid.CATEGORIES))
        self.assertTrue(all("gen_token_ids" not in r and "prompt_token_ids" not in r for r in recs))
        rows = list(csv.DictReader(open(self.out / "gold_calibration.csv")))
        self.assertEqual({r["lang"] for r in rows}, set(LANGS))
        meta = json.loads((self.out / "meta_lid.json").read_text())
        self.assertEqual(meta["label_overrides"], label_overrides())                         # overrides are logged
        self.assertIn("lid_labels.jsonl", meta["outputs_sha256"])
        self.assertIn("flagged_low_gold", meta)
        # the prompt itself is never classified: no text handed to the LID starts with a prompt word sequence
        prompt_text = {" ".join(f"w{i}" for i in p["prompt_token_ids"][1:]) for l in LANGS for p in self.doc["prompts"][l]}
        self.assertFalse(any(t.startswith(pt) for t in stub.seen for pt in prompt_text))

    def test_generation_needs_no_fasttext(self):
        self.assertNotIn("fasttext", sys.modules)
        src = Path(run.__file__).read_text()
        self.assertNotRegex(src.split("def run_lid")[0], r"(?m)^\s*import fasttext")


class TestWholeChain(Gen):
    def test_generate_lid_analysis_end_to_end(self):
        self.go()
        run.run_lid(self.out, self.doc, **TestLidStage.lid_args(self))
        e1 = {l: {"dE": -0.02 if i < 3 else 0.1 + 0.01 * i, "E_fp": 0.2} for i, l in enumerate(LANGS)}
        dec = run.run_analysis(self.out, self.doc, SETS, e1, siblings={"eng_Latn": ["sco_Latn"]})
        d = self.out / "analysis"
        for n in ("switch_by_language.csv", "contrasts.csv", "validity.csv", "sensitivity.csv", "decision.json", "gold_calibration.csv"):
            self.assertTrue((d / n).exists(), n)
        self.assertIn(dec["outcome"], ("fallback_supported", "fallback_supported_not_eng", "not_supported"))
        self.assertEqual(json.loads((d / "decision.json").read_text())["rules_sha256"], an.rules_sha256())
        self.assertEqual(len(list(csv.DictReader(open(d / "switch_by_language.csv")))), len(LANGS) * 2)

    def test_analysis_refuses_when_a_state_is_missing(self):
        self.go(states=("FP",))
        run.run_lid(self.out, self.doc, **TestLidStage.lid_args(self))
        e1 = {l: {"dE": 0.0, "E_fp": 0.2} for l in LANGS}
        with self.assertRaises((ValueError, KeyError)):
            run.run_analysis(self.out, self.doc, SETS, e1)



class TestWeightsManifestGate(unittest.TestCase):
    """Review 2026-12-07: outside `run_gptq.sbatch wrap --weights gptq` the quantizer in env is Duan's RTN, so INT4 would silently be RTN (GPTQ-only rule); the job must refuse."""
    def setUp(self):
        self._t = tempfile.TemporaryDirectory(); self.dir = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def write(self, art, method="gptq"):
        (self.dir / "weights_manifest.json").write_text(json.dumps({"method": method, "artifact_sha256": art}))

    def test_fp_only_needs_no_manifest(self):
        self.assertTrue(run.check_weights_manifest(self.dir, ["FP"])["ok"])

    def test_missing_manifest_aborts_a_quantized_state(self):
        with self.assertRaises(cm.GateError):
            run.check_weights_manifest(self.dir, ["FP", "INT4"])

    def test_wrong_method_or_int4_hash_aborts(self):
        self.write({"4": run.INT4_FROZEN}, method="rtn-matched")
        with self.assertRaises(cm.GateError):
            run.check_weights_manifest(self.dir, ["FP", "INT4"])
        self.write({"4": "0" * 64})
        with self.assertRaises(cm.GateError):
            run.check_weights_manifest(self.dir, ["FP", "INT4"])

    def test_frozen_int4_passes_and_int6_is_only_reported(self):
        self.write({"4": run.INT4_FROZEN, "6": "f" * 64})
        r = run.check_weights_manifest(self.dir, ["FP", "INT4", "INT6"])
        self.assertTrue(r["ok"]); self.assertEqual(r["sha256"]["4"], run.INT4_FROZEN)

    def test_int4_hash_is_the_spec_value(self):
        self.assertEqual(run.INT4_FROZEN, "e595f8af1cb47de7f01b42c1b646bdc5f3b076f52d34ec1ed64430e9045b3ae5")

    def test_main_generate_calls_the_gate_after_loading_the_stack(self):
        import inspect
        src = inspect.getsource(run._main_generate)
        self.assertIn("check_weights_manifest", src)
        self.assertLess(src.index("load_stack"), src.index("check_weights_manifest"))
        self.assertLess(src.index("check_weights_manifest"), src.index("run_generation("))


if __name__ == "__main__":
    unittest.main()
