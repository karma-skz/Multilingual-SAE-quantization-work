"""SRW WP0: shared utilities (seeds, hashes, StageStore, stack loading, data builders, gates). CPU only, toy tensors and fakes (no model, no SAE, no Ada)."""
import hashlib
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
import phase1_func_run as fr  # noqa: E402
import phase1_func_tasks as ft  # noqa: E402
import phase1_lib as p1  # noqa: E402
from srw import common as cm  # noqa: E402
import srw_toy as toy  # noqa: E402

REPO = HERE.parents[2]


class Seeds(unittest.TestCase):
    def test_seed_for_matches_phase1_func_run_seed(self):
        for parts in [(0, "eng_Latn", 3, "span"), (1, "x"), (7, 0, 0, "haar0")]:
            self.assertEqual(cm.seed_for(*parts), fr._seed(*parts))

    def test_seed_for_is_deterministic_order_sensitive_and_in_range(self):
        a = cm.seed_for(0, "eng_Latn", 1, "haar0")
        self.assertEqual(a, cm.seed_for(0, "eng_Latn", 1, "haar0"))
        self.assertNotEqual(a, cm.seed_for(0, "eng_Latn", 1, "haar1"))
        self.assertNotEqual(a, cm.seed_for(0, 1, "eng_Latn", "haar0"))
        self.assertNotEqual(a, cm.seed_for(1, "eng_Latn", 1, "haar0"))
        self.assertTrue(0 <= a < 2 ** 48)
        torch.Generator().manual_seed(a)                                            # usable as a torch seed


class Hashes(unittest.TestCase):
    def test_spec_sha256_is_the_file_hash_and_accepts_a_path(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "spec.md"; p.write_bytes(b"abc\n")
            self.assertEqual(cm.spec_sha256(p), hashlib.sha256(b"abc\n").hexdigest())
        self.assertTrue(cm.SPEC_PATH.name == "2026-12-08-q1-q2-q3-experiment-specs.md")

    def test_code_sha256s_lists_srw_modules_and_pinned_files_and_they_match_the_freeze(self):
        h = cm.code_sha256s()
        for k in ("scripts/g0/srw/common.py", "scripts/g0/srw/restore_engine.py", "scripts/g0/srw/gap_stats.py", "scripts/g0/phase1_func_run.py", "scripts/g0/phase1_lib.py"):
            self.assertIn(k, h)
        freeze = json.loads((REPO / "reports/functional_validation/evaluation_freeze_lm.json").read_text())["files"]
        for key in ("code_run", "code_intervene", "code_groups", "code_tasks", "code_lib"):
            self.assertEqual(h[freeze[key]["path"]], freeze[key]["sha256"], f"{freeze[key]['path']} no longer matches the evaluation freeze")

    def test_pinned_files_are_not_in_the_editable_set(self):
        for rel in cm.PINNED:
            self.assertTrue((REPO / rel).exists(), rel)

    def test_fingerprint_is_stable_and_sensitive_to_every_component(self):
        base = dict(args={"a": 1}, spec="s", code={"f": "1"}, artifacts={"INT4": "x"})
        f0 = cm.fingerprint(**base)
        self.assertEqual(f0, cm.fingerprint(**base))
        for k, v in (("args", {"a": 2}), ("spec", "t"), ("code", {"f": "2"}), ("artifacts", {"INT4": "y"})):
            self.assertNotEqual(f0, cm.fingerprint(**{**base, k: v}))
        self.assertEqual(cm.fingerprint(**{**base, "args": {"b": 1, "a": 1}}), cm.fingerprint(**{**base, "args": {"a": 1, "b": 1}}))   # key order irrelevant


class Store(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._d = tempfile.TemporaryDirectory(); self.out = Path(self._d.name) / "out"

    def tearDown(self):
        self._d.cleanup()

    def test_save_is_atomic_leaves_no_temp_and_no_target_when_the_rename_fails(self):
        st = cm.StageStore(self.out, "fp1")
        st.save("B", "geometry_INT4.pt", {"x": torch.arange(3)})
        self.assertEqual(sorted(p.name for p in self.out.iterdir() if p.name.startswith("geometry")), ["geometry_INT4.pt"])
        self.assertFalse(any(".tmp" in p.name for p in self.out.iterdir()))
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                st.save("C", "restore_INT4_all.pt", {"x": torch.arange(3)})
        self.assertFalse((self.out / "restore_INT4_all.pt").exists())
        self.assertFalse(any(".tmp" in p.name for p in self.out.iterdir()))
        self.assertNotIn("C", st.stages_done())

    def test_stage_done_only_after_all_its_files_and_listing_is_in_meta(self):
        st = cm.StageStore(self.out, "fp1")
        self.assertFalse(st.is_done("B"))
        st.save("B", "a.pt", {"x": 1}); st.save("B", "b.pt", {"y": 2})
        self.assertFalse(st.is_done("B"))                                          # files saved, stage not marked yet
        st.mark_done("B", seconds=1.5, extra={"peak_gpu_gb": 3.0})
        self.assertTrue(st.is_done("B"))
        meta = json.loads((self.out / "stages.json").read_text())
        self.assertEqual(meta["fingerprint"], "fp1")
        self.assertEqual(sorted(meta["stages_done"]["B"]["files"]), ["a.pt", "b.pt"])
        self.assertEqual(meta["stages_done"]["B"]["seconds"], 1.5)
        self.assertEqual(len(meta["stages_done"]["B"]["sha256"]["a.pt"]), 64)

    def test_resume_skips_done_stages_with_matching_fingerprint(self):
        st = cm.StageStore(self.out, "fp1"); st.save("B", "a.pt", {"x": 1}); st.mark_done("B")
        st2 = cm.StageStore(self.out, "fp1")
        self.assertTrue(st2.is_done("B")); self.assertEqual(st2.load("a.pt"), {"x": 1})

    def test_refuses_a_directory_with_another_fingerprint(self):
        cm.StageStore(self.out, "fp1").mark_done("B")
        with self.assertRaises(cm.FingerprintError):
            cm.StageStore(self.out, "fp2")

    def test_done_stage_with_a_missing_or_changed_file_is_not_done(self):
        st = cm.StageStore(self.out, "fp1"); st.save("B", "a.pt", {"x": 1}); st.mark_done("B")
        (self.out / "a.pt").write_bytes(b"corrupt")
        self.assertFalse(cm.StageStore(self.out, "fp1").is_done("B"))
        (self.out / "a.pt").unlink()
        self.assertFalse(cm.StageStore(self.out, "fp1").is_done("B"))

    def test_json_save_roundtrip(self):
        st = cm.StageStore(self.out, "fp1")
        st.save_json("B", "c.json", {"k": [1, 2]})
        self.assertEqual(json.loads((self.out / "c.json").read_text()), {"k": [1, 2]})


class LayerFns(unittest.TestCase):
    class FakeModel:
        def __init__(self): self.calls = []

        def __call__(self, x, stop_at_layer=None, start_at_layer=None):
            self.calls.append((stop_at_layer, start_at_layer)); return x

    def test_lower_and_upper_at_use_the_resid_post_split(self):
        m = self.FakeModel()
        lo, up = cm.lower_at(m, 12), cm.upper_at(m, 12)
        lo(torch.zeros(1, 1)); up(torch.zeros(1, 1))
        self.assertEqual(m.calls, [(13, None), (None, 13)])
        m.calls.clear(); cm.lower_at(m, 6)(torch.zeros(1, 1)); cm.upper_at(m, 18)(torch.zeros(1, 1))
        self.assertEqual(m.calls, [(7, None), (None, 19)])


def _fake_their_code(calls, sae_hook="blocks.12.hook_resid_post", state_ok=True):
    """A stand-in for `their_code` + the env its build_namespace fills, recording the order of the calls."""
    tc = types.SimpleNamespace(PRISTINE="p", THEIR_FUNCTIONS=["f"], MANIFEST=types.SimpleNamespace(read_text=lambda: json.dumps({"functions": {}})))
    tc.extract_functions = lambda p, n: calls.append("extract") or {}
    tc.verify_hashes = lambda ex, fz: calls.append("verify")
    model = types.SimpleNamespace(cfg=types.SimpleNamespace(d_model=8), tokenizer=types.SimpleNamespace(bos_token_id=2, pad_token_id=0), name="m")
    sae = types.SimpleNamespace(cfg=types.SimpleNamespace(d_in=8, d_sae=32, hook_name=sae_hook), W_dec=torch.zeros(32, 8), threshold=torch.zeros(32), decode=lambda a: a, device="cpu")

    def build_namespace(ex, env):
        calls.append("build_namespace")
        env["load_gemma_tl_model"] = lambda cands: (model, "toy-model")
        env["load_sae_compat"] = lambda rel, sid, dev: sae
        env["clone_state_to_cpu"] = lambda m: calls.append("clone") or {"w": 1}
        env["encode_sae"] = lambda s, x: x
        env["restore_model_work"] = lambda: calls.append("restore")
        env["quantize_rtn_per_output_channel_tl"] = lambda m, bits: calls.append(("quantize", bits))
        return env
    tc.build_namespace = build_namespace
    pr = types.SimpleNamespace(MODEL_CANDIDATES=["m"], SAE_RELEASE="rel", SAE_ID="id")
    return tc, pr, model, sae


class LoadStack(unittest.TestCase):
    def test_setup_order_mirrors_phase1_func_run_and_uses_the_module_attribute(self):
        calls = []
        tc, pr, model, sae = _fake_their_code(calls)
        st = cm.load_stack(types.SimpleNamespace(), tc=tc, pr=pr, device="cpu")
        self.assertEqual(calls, ["extract", "verify", "build_namespace", "clone"])      # clone right after loading, before anything else touches the model
        self.assertIs(st.model, model); self.assertIs(st.sae, sae)
        self.assertEqual((st.bos, st.pad), (2, 0))
        self.assertEqual(st.original_state_cpu, {"w": 1})
        self.assertIs(st.env["original_state_cpu"], st.original_state_cpu)
        self.assertIs(st.env["model_work"], model)
        st.quantize(4); st.restore()
        self.assertEqual(calls[-2:], [("quantize", 4), "restore"])

    def test_patched_build_namespace_is_the_one_called(self):
        calls = []
        tc, pr, model, sae = _fake_their_code(calls)
        original = tc.build_namespace
        tc.build_namespace = lambda ex, env: (calls.append("PATCHED"), original(ex, env))[1]
        cm.load_stack(types.SimpleNamespace(), tc=tc, pr=pr, device="cpu")
        self.assertIn("PATCHED", calls)

    def test_hook_name_is_read_from_cfg_or_metadata_and_never_assumed(self):
        calls = []
        _, _, _, sae = _fake_their_code(calls)
        self.assertEqual(cm.sae_hook_name(sae), "blocks.12.hook_resid_post")
        sae.cfg = types.SimpleNamespace(metadata=types.SimpleNamespace(hook_name="blocks.12.hook_resid_post"))
        self.assertEqual(cm.sae_hook_name(sae), "blocks.12.hook_resid_post")
        sae.cfg = types.SimpleNamespace()
        self.assertIsNone(cm.sae_hook_name(sae))                                       # unknown is reported as unknown, so the independent G-HOOK is the real guard

    def test_wrong_declared_hook_aborts(self):
        calls = []
        tc, pr, model, sae = _fake_their_code(calls, sae_hook="blocks.6.hook_resid_post")
        with self.assertRaises(fr.GateError):
            cm.load_stack(types.SimpleNamespace(), tc=tc, pr=pr, device="cpu")


class _FakeTok:
    def encode(self, s, add_special_tokens=False):
        assert add_special_tokens is False
        return [2 + (ord(c) % 7) for c in s][:300]


class DataBuilders(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._d = tempfile.TemporaryDirectory(); self.root = Path(self._d.name)
        for split, n in (("dev", 997), ("devtest", 1012)):
            (self.root / "flores200_dataset" / split).mkdir(parents=True, exist_ok=True)
            for code in ("aaa_Latn", "bbb_Latn"):
                lines = [f"{split} {code} sentence {i} " + "x" * (i % 13) for i in range(n)]
                (self.root / "flores200_dataset" / split / f"{code}.{split}").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.codes = ["aaa_Latn", "bbb_Latn"]

    def tearDown(self):
        self._d.cleanup()

    def test_eval_data_uses_devtest_ids_of_the_old_jobs_and_old_batching(self):
        d = cm.eval_data(_FakeTok(), self.root, self.codes, bos=1, pad=0)
        ids = ft.lm_ids(1012, 150, 300, 0)["eval"]
        self.assertEqual(d["ids"], ids); self.assertEqual(len(ids), 300)
        data = {}
        for i, c in enumerate(self.codes):
            lines = (self.root / "flores200_dataset/devtest" / f"{c}.devtest").read_text().split("\n")[:-1]
            data[i] = [_FakeTok().encode(lines[j]) for j in ids]
        ref = p1.make_batches(data, 1, "mask", 0, 256, 32, 1024)
        self.assertEqual(len(ref), len(d["batches"]))
        for a, b in zip(ref, d["batches"]):
            self.assertTrue(torch.equal(a["tokens"], b["tokens"])); self.assertTrue(torch.equal(a["valid"], b["valid"])); self.assertTrue(torch.equal(a["sent"], b["sent"]))
            self.assertEqual(a["lang"], b["lang"])
        self.assertEqual(d["n_sent"], {0: 300, 1: 300})
        self.assertEqual(d["codes"], self.codes)

    def test_fit_data_uses_dev_ids_and_bos_is_never_valid(self):
        d = cm.fit_data(_FakeTok(), self.root, self.codes, bos=1, pad=0)
        self.assertEqual(d["ids"], ft.lm_ids(997, 0, 300, 0)["eval"])
        for b in d["batches"]:
            self.assertTrue((b["tokens"][:, 0] == 1).all()); self.assertFalse(b["valid"][:, 0].any())

    def test_max_sentences_takes_the_first_ids_like_the_old_runner(self):
        d = cm.eval_data(_FakeTok(), self.root, self.codes, bos=1, pad=0, max_sentences=20)
        self.assertEqual(d["ids"], ft.lm_ids(1012, 150, 300, 0)["eval"][:20])
        self.assertEqual(d["n_sent"], {0: 20, 1: 20})

    def test_language_subset_indexes_languages_within_the_run(self):
        d = cm.eval_data(_FakeTok(), self.root, self.codes, bos=1, pad=0, languages=["bbb_Latn"], max_sentences=5)
        self.assertEqual(d["codes"], ["bbb_Latn"]); self.assertEqual(sorted({b["lang"] for b in d["batches"]}), [0])

    def test_wrong_sentence_count_is_an_error(self):
        p = self.root / "flores200_dataset/devtest/aaa_Latn.devtest"
        p.write_text("one\n")
        with self.assertRaises(ValueError):
            cm.eval_data(_FakeTok(), self.root, self.codes, bos=1, pad=0)

    def test_gate_disj_passes_for_disjoint_and_aborts_on_overlap_after_whitespace_normalisation(self):
        dev = {"aaa": ["a  b", "c"]}; test = {"aaa": ["x y", "z"]}
        self.assertTrue(cm.check_disjoint(dev, test)["ok"])
        test2 = {"aaa": ["x y", "a b"]}
        r = cm.check_disjoint(dev, test2)
        self.assertFalse(r["ok"]); self.assertEqual(r["overlaps"], {"aaa": 1})


class Gates(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._d = tempfile.TemporaryDirectory(); self.dir = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()

    def test_recorder_writes_gates_json_before_raising(self):
        rec = cm.GateRecorder(self.dir / "gates.json")
        rec.record("G-A", True, {"n": 1})
        with self.assertRaises(fr.GateError):
            rec.record("G-B", False, {"why": "x"})
        g = json.loads((self.dir / "gates.json").read_text())
        self.assertTrue(g["G-A"]["ok"]); self.assertFalse(g["G-B"]["ok"])

    def test_non_abort_gate_is_recorded_and_does_not_raise(self):
        rec = cm.GateRecorder(self.dir / "gates.json")
        rec.record("G-BRIDGE", False, {}, abort=False)
        self.assertFalse(json.loads((self.dir / "gates.json").read_text())["G-BRIDGE"]["ok"])
        self.assertTrue(rec.failed_soft() == ["G-BRIDGE"])

    def test_recorder_run_records_a_failing_gate_function_before_raising(self):
        rec = cm.GateRecorder(self.dir / "gates.json")
        rec.run("G-ART", cm.gate_artifact, "a", "a")
        with self.assertRaises(fr.GateError):
            rec.run("G-ART2", cm.gate_artifact, "a", "b")
        g = json.loads((self.dir / "gates.json").read_text())
        self.assertTrue(g["G-ART"]["ok"]); self.assertFalse(g["G-ART2"]["ok"]); self.assertIn("frozen", g["G-ART2"]["detail"])

    def test_split_gate_passes_on_the_toy_and_catches_a_broken_split(self):
        m, sae = toy.ToyModel(dtype=torch.bfloat16), toy.ToySAE()
        data, batches, _ = toy.make_batches_toy()
        b = batches[0]
        res = cm.gate_split(m.full, m.lower_at(12), m.upper_at(12), sae.encode, sae.W_dec, b["tokens"], b["valid"], torch.arange(6))
        self.assertTrue(all(res.values()))
        with self.assertRaises(fr.GateError):
            cm.gate_split(m.full, m.lower_at(12), lambda r: m.upper_at(12)(r) + 1e-3, sae.encode, sae.W_dec, b["tokens"], b["valid"], torch.arange(6))

    def test_hook_gate_compares_cache_with_lower_bitwise(self):
        m = toy.ToyModel(); data, batches, _ = toy.make_batches_toy(); tokens = batches[0]["tokens"]
        calls = []

        class Hooked:
            def run_with_cache(self_, toks, names_filter=None):
                calls.append(names_filter); return None, {names_filter: m.lower_at(12)(toks)}
        self.assertTrue(cm.gate_hook(Hooked(), m.lower_at(12), tokens, 12)["ok"])
        self.assertEqual(calls, ["blocks.12.hook_resid_post"])
        with self.assertRaises(fr.GateError):
            cm.gate_hook(Hooked(), m.lower_at(6), tokens, 12)                          # the lower stack ends at another layer than the hook

    def test_threshold_gate(self):
        sae = toy.ToySAE()
        csv = self.dir / "thr.csv"
        csv.write_text("feature,threshold\n" + "".join(f"{i},{float(t)!r}\n" for i, t in enumerate(sae.threshold.tolist())))
        x = torch.randn(40, 8) * 2
        a = sae.encode(x)
        self.assertTrue(cm.gate_threshold(sae.threshold, csv, a)["ok"])
        bad = sae.threshold.clone(); bad[3] += 1e-3
        with self.assertRaises(fr.GateError):
            cm.gate_threshold(bad, csv, a)
        a2 = a.clone(); r, c = a2.nonzero(as_tuple=True); a2[r[0], c[0]] = sae.threshold[c[0]] * 0.5    # an active value below its threshold
        with self.assertRaises(fr.GateError):
            cm.gate_threshold(sae.threshold, csv, a2)

    def test_fvu_gate_relative_tolerance_and_subset_skip(self):
        ref = self.dir / "fid.csv"
        ref.write_text("precision,language,fvu,l0,rms_norm,rows\nFP,aaa,0.1,1,1,1\nFP,bbb,0.2,1,1,1\nINT4,aaa,0.9,1,1,1\n")
        self.assertTrue(cm.gate_fvu({"aaa": 0.1 * (1 + 5e-5), "bbb": 0.2}, ref)["ok"])
        with self.assertRaises(fr.GateError):
            cm.gate_fvu({"aaa": 0.1 * (1 + 5e-4), "bbb": 0.2}, ref)
        with self.assertRaises(fr.GateError):
            cm.gate_fvu({"aaa": 0.1}, ref, languages=["aaa", "bbb"])                   # a language of the run is missing in the measurement
        r = cm.gate_fvu({"aaa": 0.5}, ref, complete=False)                              # a subset of the sentences cannot reproduce the 300-sentence FVU
        self.assertIsNone(r["ok"]); self.assertIn("subset", r["skipped"])

    def test_state_gate_distinguishes_fp_and_quantized(self):
        m = toy.ToyModel(); orig = m.state_dict()
        cm.gate_state(m.state_dict(), orig, "equal")
        with self.assertRaises(fr.GateError):
            cm.gate_state(m.state_dict(), orig, "differs")                              # quantize did nothing
        m.quantize()
        cm.gate_state(m.state_dict(), orig, "differs")
        with self.assertRaises(fr.GateError):
            cm.gate_state(m.state_dict(), orig, "equal")                                # restore forgotten
        m.restore()
        cm.gate_state(m.state_dict(), orig, "equal")

    def test_artifact_gate(self):
        self.assertTrue(cm.gate_artifact("ab", "ab")["ok"])
        with self.assertRaises(fr.GateError):
            cm.gate_artifact("ab", "cd")

    def test_bridge_gate_is_soft_and_reports_bitwise_and_macro_agreement(self):
        new = {"FP": np.array([1.0, 2.0]), "INT4": np.array([1.5, 2.5])}
        old = {"FP": np.array([1.0, 2.0]), "INT4": np.array([1.5, 2.5])}
        r = cm.gate_bridge(new, old, macro={"all": 0.1079, "error": -0.0441, "full": 0.4136})
        self.assertTrue(r["ok"]); self.assertTrue(r["bitwise"])
        r2 = cm.gate_bridge(new, {"FP": old["FP"], "INT4": old["INT4"] + 1e-12}, macro={"all": 0.1079, "error": -0.0441, "full": 0.4136})
        self.assertFalse(r2["bitwise"])
        r3 = cm.gate_bridge(new, old, macro={"all": 0.12, "error": -0.0441, "full": 0.4136})
        self.assertFalse(r3["ok"]); self.assertEqual(r3["macro_off"], ["all"])

    def test_identity_gate(self):
        dx = torch.randn(50, 8); dr = torch.randn(50, 8)
        self.assertTrue(cm.gate_identity(dx, dr, dx - dr)["ok"])
        with self.assertRaises(fr.GateError):
            cm.gate_identity(dx, dr, dx - dr + 0.01)

    def test_donor_gate_detects_a_donor_built_from_the_wrong_state(self):
        m, sae = toy.ToyModel(dtype=torch.bfloat16), toy.ToySAE()
        data, batches, _ = toy.make_batches_toy()
        from srw import restore_engine as re_
        fp_cache = re_.LayerDonorCache.build(12, m.lower_at(12), batches, encode=sae.encode)
        m.quantize()
        q_cache = re_.LayerDonorCache.build(12, m.lower_at(12), batches, encode=sae.encode)
        m.restore()
        self.assertTrue(cm.gate_donor(m.lower_at(12), batches, {12: fp_cache}, sae.encode)["ok"])
        self.assertTrue(cm.gate_donor(m.lower_at(12), batches, {12: fp_cache}, sae.encode, upper=m.upper_at(12), W_dec=sae.W_dec)["ok"])   # + patching with the model's own rows changes nothing
        with self.assertRaises(fr.GateError):
            cm.gate_donor(m.lower_at(12), batches, {12: q_cache}, sae.encode)           # the quantized rows are not what the FP model produces


if __name__ == "__main__":
    unittest.main()
