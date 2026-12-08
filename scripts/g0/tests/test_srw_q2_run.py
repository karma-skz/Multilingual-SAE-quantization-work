"""SRW WP6: the Q2 runner on the toy model (CPU): stages, gates, resume, fingerprint, the entry through the patched `build_namespace`, group partition, fit-state round trip.
The toy has d = 8 and F = 32, so ranks 1/2/4 and a K64 group of 8 features stand in for the real 1/2/8/64 and 64."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
import phase1_func_analysis as fa  # noqa: E402
from srw import common as cm  # noqa: E402
from srw import q2_fit as qf  # noqa: E402
from srw import q2_run as qr  # noqa: E402
import srw_toy as toy  # noqa: E402
from test_srw_common import _fake_their_code  # noqa: E402

CODES = ["aaa_Latn", "bbb_Latn"]
RANKS = [1, 2, 4]


class ToyStack(cm.Stack):
    def lower_at(self, L):
        return self.model.lower_at(L)

    def upper_at(self, L):
        return self.model.upper_at(L)


def make_stack(dtype=torch.bfloat16):
    m, sae = toy.ToyModel(dtype=dtype), toy.ToySAE()
    return ToyStack(model=m, model_name="toy", sae=sae, tok=None, bos=toy.BOS, pad=0, device="cpu", env={}, original_state_cpu=m.state_dict(), W_dec=sae.W_dec, n_features=toy.F,
                    full=m.full, encode=sae.encode, decode=sae.decode, restore=m.restore, quantize=lambda bits: m.quantize())


def make_split(seed, n, batch_size, tag, split):
    data, batches, n_sent = toy.make_batches_toy(seed=seed, sizes=(n, n), batch_size=batch_size)
    return {"codes": CODES, "ids": list(range(n)), "data": data, "batches": batches, "n_sent": n_sent, "lines": {c: [f"{tag} {c} sentence {i}" for i in range(n)] for c in CODES}, "split": split}


def make_manifest():
    return {"languages": CODES, "source": {"sha256": "toy"}, "groups": {c: {"all": list(range(toy.F))} for c in CODES},
            "sizes": {c: {"K16": 4, "K64": 8, "all": toy.F} for c in CODES},
            "controls": {c: {"K64": [list(range(8 + 3 * r, 16 + 3 * r)) for r in range(3)]} for c in CODES}}


def make_inputs(**kw):
    inp = {"codes": CODES, "roster_codes": CODES, "man": make_manifest(), "fit": make_split(1, 40, 8, "dev", "dev"), "ev": make_split(2, 6, 3, "devtest", "devtest"), "complete": False, "selectivity_sha256": "toy",
           "allow_no_weights_manifest": True}                                         # toy runs have no weight wrapper; the real load_inputs never sets this
    inp.update(kw)
    return inp


def args(out, *extra):
    return qr.parse_args(["--out", str(out), "--flores-root", "x", "--selectivity", "y", "--ranks", *map(str, RANKS), "--randsub-ranks", "2", "4", "--thresholds-csv", "", *extra])


class Base(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory(); self.dir = Path(self._t.name)
        self._env = mock.patch.dict(os.environ, {"G0_WANDB": "0"}); self._env.start()

    def tearDown(self):
        self._env.stop(); self._t.cleanup()

    def run_job(self, out=None, stack=None, inputs=None, extra=()):
        out = out or self.dir / "out"
        return qr.run_q2(args(out, *extra), stack or make_stack(), inputs or make_inputs())


class ToyEndToEnd(Base):
    def test_toy_end_to_end_q2(self):
        meta = self.run_job()
        out = self.dir / "out"
        self.assertTrue(meta["design"].startswith("global covariance"))
        gates = json.loads((out / "gates.json").read_text())
        for g in ("G-MANIFEST", "G-DISJ", "G-SPLIT", "G-STATE-fit", "G-STATE-fit-restore", "G-STATE-eval", "G-STATE-eval-restore", "G-DONOR"):
            self.assertTrue(gates[g]["ok"], g)
        for f in ("q2_fits.pt", "q2_ridge_full.pt", "fit_diagnostics.json", "restore_FP_none.pt", "meta_q2.json", "stages.json") + tuple(f"restore_INT4_q2_{g}.pt" for g in qr.GROUPS):
            self.assertTrue((out / f).exists(), f)
        self.assertTrue(meta["complete"])                                  # every stage and group ran (this says nothing about the data being the full 27 x 300)
        self.assertFalse(meta["full_data"])
        self.assertIn("max_rss_gb", meta); self.assertIn("streaming_peak_gb", meta["memory_estimate_gb"])

    def test_files_load_as_runs_and_contain_the_pre_registered_configurations(self):
        self.run_job()
        out = self.dir / "out"
        fp = fa.Run.from_file(out / "restore_FP_none.pt")
        self.assertEqual(fp.precision if hasattr(fp, "precision") else fp.label, "FP")
        names = {}
        for g in qr.GROUPS:
            run = fa.Run.from_file(out / f"restore_INT4_q2_{g}.pt")
            names[g] = {n for n in run.configs_on(CODES[0])}
            nll, nt = run.base(CODES[0])
            np.testing.assert_array_equal(nll, fa.Run.from_file(out / "restore_INT4_q2_bounds.pt").base(CODES[0])[0])       # `none` is the same in every group file
        self.assertEqual(names["mean"], {"mean_global", "mean_lang"})
        self.assertEqual(names["ridge"], {"ridge_global", "ridge_lang"})
        self.assertEqual(names["rrr"], {f"rrr_{s}_k{k}" for s in ("global", "lang") for k in RANKS})
        self.assertEqual(names["oracle"], {f"oracle_{s}_k{k}" for s in ("global", "lang") for k in RANKS})
        self.assertEqual(names["spans"], {"k64span", "ctrlspan0", "ctrlspan1", "ctrlspan2", "randsub_k2", "randsub_k4"})
        self.assertEqual(names["bounds"], {"rescue_all", "rescue_error", "rescue_full", f"rescue_K64@{CODES[0]}"})

    def test_whole_residual_patch_closes_the_loss_in_activation_space_and_predictive_deltas_help_a_bit(self):
        self.run_job()
        out = self.dir / "out"
        b = torch.load(out / "restore_INT4_q2_bounds.pt", weights_only=False)["stats"]
        r = torch.load(out / "restore_INT4_q2_ridge.pt", weights_only=False)["stats"]
        o = torch.load(out / "restore_INT4_q2_oracle.pt", weights_only=False)["stats"]
        for c in CODES:
            self.assertLess(b[f"{c}|rescue_full"]["sum_resid2"], 1e-3 * b[f"{c}|rescue_full"]["sum_dx2"])             # the FP donor patch restores the rows
            self.assertGreater(b[f"{c}|rescue_error"]["sum_resid2"], 0)
            self.assertLess(r[f"{c}|ridge_lang"]["sum_resid2"], r[f"{c}|ridge_lang"]["sum_dx2"])                       # held-out R^2 > 0 on the toy
            self.assertLessEqual(o[f"{c}|oracle_lang_k4"]["sum_resid2"], o[f"{c}|oracle_lang_k1"]["sum_resid2"] + 1e-6)  # more oracle rank, less residual

    def test_fit_stage_state_roundtrip_gives_the_same_deltas(self):
        self.run_job()
        store = cm.StageStore(self.dir / "out", json.loads((self.dir / "out/stages.json").read_text())["fingerprint"])
        fit, oracle = qr.load_fit(store)
        state, ridge = qr.fit_to_state(fit, oracle)
        fit2, oracle2 = qr.fit_from_state(state, ridge)
        z = np.random.default_rng(0).standard_normal((9, toy.D))
        for name in fit["global"].models:
            np.testing.assert_array_equal(fit["global"].models[name].apply(z), fit2["global"].models[name].apply(z))
        for c in CODES:
            np.testing.assert_array_equal(oracle["lang"][c], oracle2["lang"][c])
        st = store.load("q2_fits.pt")
        self.assertIn("global_covariance", st); self.assertEqual(sorted(st["span_basis_float32"]), ["ctrlspan0", "ctrlspan1", "ctrlspan2", "k64span"])
        self.assertEqual(st["span_basis_float32"]["k64span"][CODES[0]].dtype, np.float32)

    def test_group_partition(self):
        stack, inputs = make_stack(), make_inputs()
        fit_res = qr.load_fit  # noqa: F841
        self.run_job(stack=stack, inputs=inputs)
        store = cm.StageStore(self.dir / "out", json.loads((self.dir / "out/stages.json").read_text())["fingerprint"])
        fit, oracle = qr.load_fit(store)
        groups = qr.build_group_configs(args(self.dir / "out"), stack, inputs, fit, oracle)
        self.assertEqual({g: len(c) for g, c in groups.items()}, {"bounds": 3 + len(CODES), "mean": 2, "ridge": 2, "rrr": 6, "oracle": 6, "spans": 6})
        with self.assertRaises(ValueError):
            qr.group_of("unknown_cfg")

    def test_sent_ids_follow_the_valid_rows(self):
        b = {"sent": torch.tensor([2, 0]), "valid": torch.tensor([[False, True, True], [False, True, False]])}
        np.testing.assert_array_equal(qr.sent_ids_of(b, [10, 11, 12]), [12, 12, 10])


class Resume(Base):
    def test_resume_skips_finished_stages_and_leaves_files_untouched(self):
        self.run_job()
        out = self.dir / "out"
        before = {p.name: p.read_bytes() for p in out.glob("restore_*.pt")}
        before_fit = (out / "q2_fits.pt").read_bytes()
        with mock.patch.object(qr, "fit_stage", side_effect=AssertionError("fit must be reused")), mock.patch.object(qr, "fp_none_stage", side_effect=AssertionError("fp_none must be reused")):
            with mock.patch.object(qr.re_, "evaluate_deltas", side_effect=AssertionError("no evaluation expected")):
                self.run_job()
        self.assertEqual(before_fit, (out / "q2_fits.pt").read_bytes())
        self.assertEqual(before, {p.name: p.read_bytes() for p in out.glob("restore_*.pt")})

    def test_a_missing_group_is_recomputed_only(self):
        self.run_job()
        out = self.dir / "out"
        (out / "restore_INT4_q2_rrr.pt").unlink()
        calls = []
        real = qr.re_.evaluate_deltas
        with mock.patch.object(qr.re_, "evaluate_deltas", side_effect=lambda *a_, **k: (calls.append([c["name"] for c in a_[6]]), real(*a_, **k))[1]):
            self.run_job()
        calls = [c for c in calls if c != ["full", "all"]]                       # G-DONOR's own two probe configurations
        self.assertEqual(len(calls), 1); self.assertTrue(all(n.startswith("rrr_") for n in calls[0]))
        self.assertTrue((out / "restore_INT4_q2_rrr.pt").exists())

    def test_another_fingerprint_is_refused(self):
        self.run_job()
        with self.assertRaises(cm.FingerprintError):
            qr.run_q2(args(self.dir / "out", "--n-controls", "2"), make_stack(), make_inputs())


class Gates(Base):
    def test_dev_devtest_overlap_aborts_before_any_fit(self):
        inputs = make_inputs()
        inputs["ev"]["lines"][CODES[0]][0] = inputs["fit"]["lines"][CODES[0]][3]
        with self.assertRaises(cm.GateError):
            self.run_job(inputs=inputs)
        g = json.loads((self.dir / "out/gates.json").read_text())
        self.assertFalse(g["G-DISJ"]["ok"]); self.assertFalse((self.dir / "out/q2_fits.pt").exists())

    def test_wrong_int4_artifact_hash_aborts(self):
        inputs = make_inputs(weights_manifest={"artifact_sha256": {"4": "0" * 64}})
        with self.assertRaises(cm.GateError):
            self.run_job(inputs=inputs)
        self.assertFalse(json.loads((self.dir / "out/gates.json").read_text())["G-ART"]["ok"])

    def test_missing_weights_manifest_aborts_outside_the_toy(self):
        # review 2026-12-07: without run_gptq.sbatch wrap --weights gptq, env["quantize_rtn_per_output_channel_tl"] is Duan's RTN and quantize(4) would silently give RTN results
        inputs = make_inputs(allow_no_weights_manifest=False)
        with self.assertRaises(cm.GateError):
            self.run_job(inputs=inputs)
        g = json.loads((self.dir / "out/gates.json").read_text())["G-ART"]
        self.assertIs(g["ok"], False)
        self.assertFalse((self.dir / "out/q2_fits.pt").exists())                     # aborted before any fit

    def test_load_inputs_never_allows_a_missing_weights_manifest(self):
        import inspect
        self.assertNotIn("allow_no_weights_manifest", inspect.getsource(qr.load_inputs))

    def test_manifest_built_from_another_selectivity_file_aborts(self):
        with self.assertRaises(cm.GateError):
            self.run_job(inputs=make_inputs(selectivity_sha256="other"))

    def test_fp_state_leak_is_caught_when_quantize_does_nothing(self):
        stack = make_stack(); stack.quantize = lambda bits: None
        with self.assertRaises(cm.GateError):
            self.run_job(stack=stack)

    def test_stage_selection_only_gates(self):
        qr.run_q2(args(self.dir / "o", "--stages", "gates"), make_stack(), make_inputs())
        self.assertTrue((self.dir / "o/gates.json").exists()); self.assertFalse((self.dir / "o/q2_fits.pt").exists())


class Entry(Base):
    def test_entry_uses_patched_build_namespace(self):
        calls = []
        tc, pr, model, sae = _fake_their_code(calls)
        original = tc.build_namespace

        def patched(ex, env):
            calls.append("PATCHED")
            env = original(ex, env)
            env["wrapper_marker"] = True
            return env
        tc.build_namespace = patched
        seen = {}
        with mock.patch.object(qr, "load_inputs", return_value="INPUTS"), mock.patch.object(qr, "run_q2", side_effect=lambda a_, st, inp: seen.update(stack=st, inputs=inp) or "META"):
            res = qr.main(["--out", str(self.dir / "o"), "--flores-root", "x", "--selectivity", "y", "--precisions", "FP", "4"], tc=tc, pr=pr, device="cpu")
        self.assertEqual(res, "META")
        self.assertIn("PATCHED", calls)
        self.assertTrue(seen["stack"].env["wrapper_marker"])                          # the stack was built from the wrapper-patched namespace
        self.assertEqual(seen["inputs"], "INPUTS")
        self.assertEqual(calls.index("PATCHED") < calls.index("clone"), True)       # clone (artifact prebuild) comes after the patched namespace exists

    def test_wandb_is_offline_by_default(self):
        tc, pr, _, _ = _fake_their_code([])
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WANDB_MODE", None)
            with mock.patch.object(qr, "load_inputs", return_value=None), mock.patch.object(qr, "run_q2", return_value=None):
                qr.main(["--out", str(self.dir / "o"), "--flores-root", "x", "--selectivity", "y"], tc=tc, pr=pr, device="cpu")
            self.assertEqual(os.environ["WANDB_MODE"], "offline")

    def test_precisions_are_visible_to_the_weight_wrapper_and_int6_is_refused(self):
        from gptq_ext import run_with_weights as rww
        self.assertEqual(rww.bits_hint(["--out", "o", "--precisions", "FP", "4"]), [4])
        with self.assertRaises(SystemExit):
            qr.parse_args(["--out", "o", "--flores-root", "x", "--selectivity", "y", "--precisions", "FP", "4", "6"])


class SubsetGates(Base):
    """Review 2026-12-07: G-FVU and the per-sentence G-BRIDGE depend only on a language's own 300 sentences (batches are single-language), so a LANGUAGE subset with all sentences must run them;
    only a SENTENCE subset (--max-sentences) cannot reproduce the 300-sentence references. The macro part of G-BRIDGE (0.108 / -0.044 / 0.414) needs all languages."""
    def _reference_run(self):
        ref = self.dir / "ref"
        self.run_job(out=ref)
        fvu = json.loads((ref / "fvu_FP.json").read_text())
        csv = self.dir / "fidelity.csv"
        csv.write_text("precision,language,fvu,l0,rms_norm,rows\n" + "".join(f"FP,{c},{v!r},1,1,1\n" for c, v in fvu.items()))
        return ref, csv, fvu

    def test_g_fvu_runs_on_a_language_subset_with_all_sentences(self):
        ref, csv, _ = self._reference_run()
        out = self.dir / "sub"
        self.run_job(out=out, inputs=make_inputs(complete=False, eval_complete=True, all_languages=False), extra=("--fidelity-csv", str(csv), "--bridge-fp", str(self.dir / "none"), "--bridge-int4", str(self.dir / "none")))
        g = json.loads((out / "gates.json").read_text())["G-FVU"]
        self.assertIs(g["ok"], True, g)

    def test_g_fvu_still_aborts_on_a_language_subset_when_the_reference_differs(self):
        _, _, fvu = self._reference_run()
        bad = self.dir / "bad.csv"
        bad.write_text("precision,language,fvu,l0,rms_norm,rows\n" + "".join(f"FP,{c},{v * 1.01!r},1,1,1\n" for c, v in fvu.items()))
        with self.assertRaises(cm.GateError):
            self.run_job(out=self.dir / "sub", inputs=make_inputs(complete=False, eval_complete=True, all_languages=False), extra=("--fidelity-csv", str(bad)))

    def test_g_fvu_is_skipped_on_a_sentence_subset(self):
        _, csv, _ = self._reference_run()
        out = self.dir / "sub"
        self.run_job(out=out, inputs=make_inputs(complete=False, eval_complete=False, all_languages=True), extra=("--fidelity-csv", str(csv)))
        self.assertIsNone(json.loads((out / "gates.json").read_text())["G-FVU"]["ok"])

    def test_g_bridge_is_bitwise_per_sentence_on_a_language_subset_and_skips_only_the_macro(self):
        ref, csv, _ = self._reference_run()
        out = self.dir / "sub"
        self.run_job(out=out, inputs=make_inputs(complete=False, eval_complete=True, all_languages=False),
                     extra=("--fidelity-csv", str(csv), "--bridge-fp", str(ref / "restore_FP_none.pt"), "--bridge-int4", str(ref / "restore_INT4_q2_bounds.pt")))
        g = json.loads((out / "gates.json").read_text())["G-BRIDGE"]
        self.assertIs(g["ok"], True, g)
        self.assertTrue(g["detail"]["bitwise"]); self.assertIn("macro_skipped", g["detail"])
        out2 = self.dir / "sub2"                                                      # an old file that differs must flag the bridge (soft)
        self.run_job(out=out2, inputs=make_inputs(complete=False, eval_complete=True, all_languages=False),
                     extra=("--fidelity-csv", str(csv), "--bridge-fp", str(ref / "restore_INT4_q2_bounds.pt"), "--bridge-int4", str(ref / "restore_INT4_q2_bounds.pt")))
        g2 = json.loads((out2 / "gates.json").read_text())["G-BRIDGE"]
        self.assertIs(g2["ok"], False); self.assertFalse(g2["detail"]["bitwise"])


class Helpers(unittest.TestCase):
    def test_peak_memory_estimate_is_recorded_and_below_budget(self):
        from srw import q2_stream as qs
        est = qs.peak_memory_gb(2304, 27)
        self.assertLess(est["streaming_peak_gb"] + 4 + 5.2 + 1.9, 15.0)             # statistics + artifact + original state + FP dev rows (the fit-stage host budget)


if __name__ == "__main__":
    unittest.main()
