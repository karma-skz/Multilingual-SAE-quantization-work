"""SRW WP4: the Q1 runner (job J1, spec sections 3.7 to 3.9). CPU only: the toy model end to end through `q1_run.run_q1` with an injected `Setup` (the real setup, `build_setup`, needs Ada).

Failure modes guarded: FP/quantized weight states mixed up or `quantize`/`restore` doing nothing (G-STATE), the dev statistic fed with the wrong codes or with BOS/padding rows, the geometry with FP and quantized
swapped (F+ and F- exchanged), the controls file written after the control restorations, a resume that recomputes or silently mixes runs, languages with fewer than 64 selective features, `full` that
fails to recover, a runner that does not go through the patched `their_code.build_namespace`, and outputs that are not on disk when a gate fails."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
import phase1_func_analysis as fa  # noqa: E402
import phase1_func_groups as fg  # noqa: E402
import phase1_func_run as fr  # noqa: E402
import phase1_lib as p1  # noqa: E402
from srw import common as cm  # noqa: E402
from srw import q1_controls as qc  # noqa: E402
from srw import q1_run as qr  # noqa: E402
from srw import restore_engine as re_  # noqa: E402
import srw_toy as toy  # noqa: E402

CODES = ["aaa_X", "bbb_X", "ccc_X"]
NF = 400
GROUPS = {0: list(range(0, 80)), 1: list(range(80, 144)), 2: list(range(144, 184))}      # 80, exactly 64, and 40 (< 64: skipped) selective features
SCALE = {4: 0.08, 6: 0.02}


def make_sel(seed=0):
    g = torch.Generator().manual_seed(seed)
    selective = torch.zeros(NF, dtype=torch.bool)
    peak = torch.full((NF,), -1, dtype=torch.long)
    for l, ids in GROUPS.items():
        selective[ids] = True
        peak[ids] = l
    rates = torch.rand(3, NF, generator=g) * 0.2 + 0.01
    return {"rates": rates, "mean_activation": torch.rand(3, NF, generator=g) * 5 + 0.1, "peak": peak, "selective": selective,
            "supported": torch.ones(NF, dtype=torch.bool), "languages": list(CODES)}


class World:
    """The toy stand-in for the loaded stack: one ToyModel/ToySAE (F = 400), three languages, eval and fit sets, selectivity + manifest, injected gates."""
    def __init__(self, tmp, quant_keys=("E", "MA", "MB"), sizes=(5, 5, 5), noop_quantize=False, noop_restore=False, overlap=False, layers=(6,)):
        tmp = Path(tmp)
        self.m, self.sae = toy.ToyModel(seed=1, dtype=torch.bfloat16), toy.ToySAE(d=8, F=NF, seed=2)
        self.keys, self.calls = quant_keys, {"hook": [], "quantize": [], "restore": 0}
        sel = make_sel()
        torch.save(sel, tmp / "selectivity.pt")
        self.sel_path = tmp / "selectivity.pt"
        self.man = fg.build_manifest(self.sel_path)
        self.sel = torch.load(self.sel_path, weights_only=False)
        thr = tmp / "thr.csv"
        thr.write_text("feature,threshold\n" + "".join(f"{i},{float(t)!r}\n" for i, t in enumerate(self.sae.threshold.tolist())))

        def mk(seed, split):
            data = toy.toy_corpus(seed, sizes)
            batches = p1.make_batches(data, toy.BOS, "mask", 0, 256, batch_size=3, max_tokens=None)
            lines = {c: [f"{split} {c} {i}" for i in range(n)] for c, n in zip(CODES, sizes)}
            return {"codes": list(CODES), "ids": list(range(sizes[0])), "data": data, "batches": batches, "n_sent": {l: len(v) for l, v in data.items()}, "lines": lines, "split": split}
        self.eval_d, self.fit_d = mk(0, "devtest"), mk(11, "dev")
        if overlap:
            self.fit_d["lines"]["aaa_X"][0] = self.eval_d["lines"]["aaa_X"][0]
        m = self.m
        self.orig = m.state_dict()

        def quantize(bits):
            self.calls["quantize"].append(bits)
            if not noop_quantize:
                m.quantize(scale=SCALE[bits], seed=100 + bits, keys=self.keys)

        def restore():
            self.calls["restore"] += 1
            if not noop_restore:
                m.restore()

        def thr_gate(a):
            return cm.gate_threshold(self.sae.threshold, thr, a)
        self.S = qr.Setup(
            run_codes=list(CODES), roster_codes=list(CODES), eval_d=self.eval_d, fit_d=self.fit_d, bos=toy.BOS, pad=0, device="cpu",
            lower_at=m.lower_at, upper_at=m.upper_at, full=m.full, encode=self.sae.encode, decode=self.sae.decode, W_dec=self.sae.W_dec, n_features=NF,
            restore=restore, quantize=quantize, state_now=m.state_dict, state_orig=self.orig, sel=self.sel, man=self.man, layers=tuple(layers),
            probe_idx=torch.tensor(GROUPS[0][:8]),
            gate_fns={"hook": lambda L, tokens: self.calls["hook"].append(L), "threshold": thr_gate, "manifest": lambda: fg.verify_manifest(self.man, self.sel_path)},
            artifacts={"4": "h4", "6": "h6"}, expected_artifacts={"4": "h4", "6": "h6"}, fvu_ref=None, bridge_ref=None,
            inputs={"selectivity": cm._sha_file(self.sel_path)}, versions={"toy": "1"}, bridge_check_macro=False)


def args_for(out, **kw):
    argv = ["--out", str(out), "--flores-root", "unused", "--selectivity", "unused", "--commit", "toycommit", "--precisions", "FP", "4", "6", "--stages", "B", "E", "C"]
    a = qr.parse_args(argv)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def tensors_equal(a, b):
    if torch.is_tensor(a):
        if not (torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype):
            return False
        a, b = a.cpu(), b.cpu()
        return bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all()) if a.is_floating_point() else torch.equal(a, b)      # NaN (undefined angle) equals NaN
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(tensors_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(tensors_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=True)
    if isinstance(a, float) and a != a:
        return b != b
    return a == b


class FakeRun:
    def __init__(self, kw):
        self.init_kw, self.logged, self.finished = kw, [], False
        self.config = types.SimpleNamespace(update=lambda d, **k: self.cfg.update(d))
        self.cfg = dict(kw.get("config", {}))
        self.summary = types.SimpleNamespace(update=lambda d: self.summ.update(d))
        self.summ = {}

    def define_metric(self, *a, **k):
        pass

    def log(self, d, **k):
        self.logged.append(d)

    def finish(self, *a, **k):
        self.finished = True


class FakeWandb:
    def __init__(self):
        self.runs = []

    def init(self, **kw):
        r = FakeRun(kw)
        self.runs.append(r)
        return r


class RunnerCase(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.tmp = Path(self._d.name)
        (self.tmp / "w").mkdir()

    def tearDown(self):
        self._d.cleanup()

    def world(self, **kw):
        return World(self.tmp / "w", **kw)

    def run_q1(self, out, world=None, wandb=None, **kw):
        world = world or self.world()
        a = args_for(self.tmp / out, **kw)
        meta = qr.run_q1(a, world.S, log=lambda *m: None, wandb_module=wandb)
        return meta, world, self.tmp / out


# ---------------------------------------------------------------------------------------------------------------- argument handling
class Arguments(unittest.TestCase):
    def test_precisions_are_parsed_and_fp_is_required(self):
        self.assertEqual(qr.parse_precisions(["FP", "4", "6"]), ["FP", 4, 6])
        self.assertEqual(qr.parse_precisions(["fp", "INT4"]), ["FP", 4])
        with self.assertRaises(ValueError):
            qr.parse_precisions(["4", "6"])                                    # no FP donor/baseline
        with self.assertRaises(ValueError):
            qr.parse_precisions(["FP", "5"])                                   # only 4 and 6 are specified

    def test_stages_and_optional_int6_are_validated_against_precisions(self):
        a = qr.parse_args(["--out", "o", "--flores-root", "f", "--selectivity", "s", "--precisions", "FP", "4", "--stages", "B"])
        qr.check_args(a)
        a.optional_int6_restore = True
        with self.assertRaises(ValueError):
            qr.check_args(a)                                                   # INT6 restoration without the INT6 state
        a = qr.parse_args(["--out", "o", "--flores-root", "f", "--selectivity", "s", "--precisions", "FP", "6", "--stages", "C"])
        with self.assertRaises(ValueError):
            qr.check_args(a)                                                   # restoration needs INT4
        with self.assertRaises(SystemExit):
            qr.parse_args(["--out", "o", "--flores-root", "f", "--selectivity", "s", "--stages", "X"])

    def test_defaults_match_the_spec_command(self):
        a = qr.parse_args(["--out", "o", "--flores-root", "f", "--selectivity", "s"])
        self.assertEqual(a.precisions, ["FP", "4", "6"]); self.assertEqual(a.stages, ["B", "E", "C"]); self.assertFalse(a.optional_int6_restore)
        self.assertIsNone(a.languages); self.assertIsNone(a.max_sentences)

    def test_wandb_mode_defaults_to_offline_and_never_overrides(self):
        env = {}
        qr.default_wandb_mode(env)
        self.assertEqual(env["WANDB_MODE"], "offline")
        env = {"WANDB_MODE": "online"}
        qr.default_wandb_mode(env)
        self.assertEqual(env["WANDB_MODE"], "online")

    def test_entry_uses_patched_build_namespace(self):
        """`their_code.build_namespace` is looked up through the module at call time: the weight wrapper's patch must be what the runner's setup calls."""
        import their_code as tc

        class Sentinel(Exception):
            pass

        def boom(ex, env):
            raise Sentinel()
        fakes = {n: types.ModuleType(n) for n in ("transformer_lens", "sae_lens", "tqdm", "tqdm.auto")}
        fakes["transformer_lens"].HookedTransformer = object; fakes["sae_lens"].SAE = object; fakes["tqdm.auto"].tqdm = lambda x=None, **k: x; fakes["tqdm"].auto = fakes["tqdm.auto"]
        a = qr.parse_args(["--out", "o", "--flores-root", "f", "--selectivity", "s"])
        with mock.patch.dict(sys.modules, fakes), mock.patch.object(tc, "build_namespace", boom), mock.patch.object(tc, "extract_functions", lambda *a, **k: {}), \
                mock.patch.object(tc, "verify_hashes", lambda *a, **k: None):
            with self.assertRaises(Sentinel):
                qr.build_setup(a, log=lambda *m: None)


# ---------------------------------------------------------------------------------------------------------------- end to end
class EndToEnd(RunnerCase):
    def test_toy_end_to_end_writes_every_file_and_a_clean_gates_json(self):
        wb = FakeWandb()
        meta, w, out = self.run_q1("run", wandb=wb, optional_int6_restore=True)
        files = {p.name for p in out.iterdir()}
        expected = ({f"geometry_{s}.pt" for s in ("INT4", "INT6", "FLOOR", "ISO4", "ISO6")} | {f"fidelity_sent_{s}.pt" for s in ("FP", "INT4", "INT6")}
                    | {"controls_q1.json", "controls_q1_policy.json", "restore_FP_none.pt", "gates.json", "meta_q1.json", "provenance.json", "stages.json"}
                    | {f"restore_INT4_{f}.pt" for f in ("bounds", "codes", "span", "random", "floor", "bos", "layers", "controls")}
                    | {f"restore_INT6_{f}.pt" for f in ("bounds", "codes", "span")})
        self.assertTrue(expected <= files, sorted(expected - files))
        self.assertFalse([f for f in files if f.startswith(".") and f.endswith(("tmp", ".tmp"))])
        gates = json.loads((out / "gates.json").read_text())
        self.assertFalse([k for k, v in gates.items() if v["ok"] is False], gates)
        for g in ("G-SPLIT", "G-HOOK:12", "G-HOOK:6", "G-THR", "G-ART:INT4", "G-DISJ", "G-MANIFEST", "G-ID", "G-FULL", "G-DONOR", "G-STATE:restore"):
            self.assertIn(g, gates)
        self.assertEqual(sorted(set(w.calls["hook"])), [6, 12])
        meta = json.loads((out / "meta_q1.json").read_text())
        self.assertTrue(meta["complete"])
        self.assertEqual(set(meta["stages_done"]) >= {"FP", "B", "Esel", "C_bounds", "C_codes", "C_span", "C_random", "C_floor", "C_bos", "C_layers", "E", "C6_bounds"}, True)
        self.assertEqual(w.calls["restore"] > 0 and w.m.state_dict().keys() == w.orig.keys(), True)
        self.assertTrue(all(torch.equal(w.m.state_dict()[k], w.orig[k]) for k in w.orig), "the model must end in full precision")

    def test_restoration_files_load_with_the_old_analysis_and_hold_the_expected_configurations(self):
        meta, w, out = self.run_q1("run", optional_int6_restore=True)
        fp = fa.Run.from_file(out / "restore_FP_none.pt")
        names = {}
        for fam in ("bounds", "codes", "span", "random", "floor", "bos", "layers", "controls"):
            d = torch.load(out / f"restore_INT4_{fam}.pt", weights_only=False)
            self.assertEqual(d["precision"], "INT4"); self.assertEqual(d["languages"], CODES); self.assertEqual(sorted(d["ids"]), CODES)
            run = fa.Run.from_file(out / f"restore_INT4_{fam}.pt")
            for c in CODES:
                names.setdefault(fam, set()).update(run.configs_on(c))
                nll_none, nt = run.base(c)
                self.assertTrue(np.array_equal(nt, fp.base(c)[1]), "token counts of the quantized baseline must pair with the FP baseline")
        self.assertEqual(names["bounds"], {"all", "error", "full"})
        self.assertEqual(names["codes"], {"amp", "flip", "flip_on", "flip_off"})
        self.assertEqual(names["span"], {"span", "cospan"})
        self.assertEqual(names["random"], {"haar0", "haar1", "rdict"})
        self.assertEqual(names["floor"], {"ulp_jitter"}); self.assertEqual(names["bos"], {"bos_only", "full_bos"}); self.assertEqual(names["layers"], {"full_L6"})
        self.assertIn("rescue_K64@aaa_X", names["controls"]); self.assertIn("rescuectrl2_K64@bbb_X", names["controls"])
        self.assertIn("rand64_0@aaa_X", names["controls"]); self.assertIn("nm64_2@bbb_X", names["controls"])
        i6 = fa.Run.from_file(out / "restore_INT6_span.pt")
        self.assertEqual(i6.label, "INT6"); self.assertEqual(set(i6.configs_on("aaa_X")), {"span", "haar0"})

    def test_full_with_the_bos_row_equals_the_fp_loss_when_only_the_lower_stack_is_quantized(self):
        """`full_bos` (content rows and the BOS row from the FP donor) restores the FP loss exactly when the perturbation sits below the split; `full` (content only) cannot: the quantized BOS row stays."""
        meta, w, out = self.run_q1("run", world=self.world(quant_keys=("E", "MA", "MB")))
        fp = torch.load(out / "restore_FP_none.pt", weights_only=False)
        q = torch.load(out / "restore_INT4_bos.pt", weights_only=False)
        qb = torch.load(out / "restore_INT4_bounds.pt", weights_only=False)
        for c in CODES:
            self.assertTrue(torch.equal(q["items"][f"{c}|full_bos"]["nll"], fp["items"][f"{c}|none"]["nll"]), "donor rows incl. BOS on a lower-only perturbation must restore the FP loss exactly")
            self.assertFalse(torch.equal(q["items"][f"{c}|none"]["nll"], fp["items"][f"{c}|none"]["nll"]), "the quantized baseline must differ from FP")
            self.assertFalse(torch.equal(qb["items"][f"{c}|full"]["nll"], fp["items"][f"{c}|none"]["nll"]), "content-only full leaves the quantized BOS row (spec 2.3)")

    def test_geometry_has_the_right_signs_rows_and_keys(self):
        """Independent per-token brute force: F+ (active in FP, off in the quantized state) must not be exchanged with F-, BOS never appears, every content token appears once."""
        meta, w, out = self.run_q1("run")
        geo = torch.load(out / "geometry_INT4.pt", weights_only=False)
        m, sae = w.m, w.sae
        low = m.lower_at(12)
        ref = {}
        tokens_by = {}
        for b in w.eval_d["batches"]:
            for r in range(b["tokens"].shape[0]):
                tokens_by[(b["lang"], int(b["sent"][r]))] = b["tokens"][r:r + 1]
        x_fp = {k: low(t) for k, t in tokens_by.items()}
        m.quantize(scale=SCALE[4], seed=104, keys=w.keys)
        x_q = {k: low(t) for k, t in tokens_by.items()}
        m.restore()
        for k, t in tokens_by.items():
            n = 1 + len(w.eval_d["data"][k[0]][k[1]])                            # BOS + content tokens; the right padding is never a token
            for pos in range(1, n):
                af, aq = sae.encode(x_fp[k][0, pos].float()), sae.encode(x_q[k][0, pos].float())
                ref[(k[0], k[1], pos)] = (int(((af > 0) & ~(aq > 0)).sum()), int((~(af > 0) & (aq > 0)).sum()), float((x_fp[k][0, pos].float() - x_q[k][0, pos].float()).norm()))
        n = len(geo["lang"])
        self.assertEqual(n, len(ref)); self.assertEqual(len({(int(a), int(b), int(c)) for a, b, c in zip(geo["lang"], geo["sent"], geo["pos"])}), n)
        self.assertGreaterEqual(int(geo["pos"].min()), 1)
        swapped = False
        for i in range(n):
            off, on, ndx = ref[(int(geo["lang"][i]), int(geo["sent"][i]), int(geo["pos"][i]))]
            self.assertEqual(int(geo["cnt_off"][i]), off); self.assertEqual(int(geo["cnt_on"][i]), on)
            self.assertAlmostEqual(float(geo["n_dx"][i]), ndx, places=3)
            swapped |= off != on
        self.assertTrue(swapped, "the toy must have F+ != F- somewhere, otherwise this test cannot see an exchange")
        fc = geo["flip_counts"]
        self.assertEqual(tuple(fc.shape), (3, 2, NF)); self.assertEqual(fc.dtype, torch.int32)
        self.assertEqual(int(fc[:, 0].sum()), int(geo["cnt_off"].sum())); self.assertEqual(int(fc[:, 1].sum()), int(geo["cnt_on"].sum()))

    def test_geometry_states_floor_iso_and_fidelity(self):
        meta, w, out = self.run_q1("run")
        g4, g6, fl = (torch.load(out / f"geometry_{s}.pt", weights_only=False) for s in ("INT4", "INT6", "FLOOR"))
        i4 = torch.load(out / "geometry_ISO4.pt", weights_only=False)
        self.assertEqual(len(g4["lang"]), len(g6["lang"])); self.assertEqual(len(i4["lang"]), len(g4["lang"]))
        self.assertLess(float(fl["n_dx"].max()), 1e-6, "FLOOR (FP again, other batching) must give a numerically zero perturbation on the toy")
        self.assertGreater(float(g4["n_dx"].mean()), float(g6["n_dx"].mean()), "INT4 (scale 0.08) perturbs more than INT6 (scale 0.02) on the toy")
        key = lambda g: {(int(a), int(b), int(c)): float(d) for a, b, c, d in zip(g["lang"], g["sent"], g["pos"], g["n_dx"])}
        k4, ki = key(g4), key(i4)
        for k, v in k4.items():
            self.assertAlmostEqual(ki[k], v, delta=0.02 * max(v, 1e-3) + 0.03, msg="ISO perturbation norm must match the INT4 one up to bf16 rounding")
        f = torch.load(out / "fidelity_sent_INT4.pt", weights_only=False)
        for k in ("sum_err2", "sum_x2", "l0_sum", "n", "sum_xnorm"):
            self.assertEqual(tuple(f[k].shape), (3, 5))
        self.assertEqual(int(f["n"].sum()), len(g4["lang"]))

    def test_rows_in_statistics_equal_content_tokens(self):
        meta, w, out = self.run_q1("run")
        n_content = sum(len(s) for l in w.eval_d["data"] for s in w.eval_d["data"][l])
        self.assertEqual(len(torch.load(out / "geometry_INT4.pt", weights_only=False)["lang"]), n_content)
        q = torch.load(out / "restore_INT4_bounds.pt", weights_only=False)
        self.assertEqual(int(sum(v["rows"] for k, v in q["stats"].items() if k.endswith("|all"))), n_content)

    def test_output_hashes_provenance_and_meta_record_what_the_spec_demands(self):
        meta, w, out = self.run_q1("run")
        prov = json.loads((out / "provenance.json").read_text())
        for k in ("commit", "snapshot", "spec_sha256", "code_sha256", "args", "artifact_sha256", "input_sha256", "seeds", "versions", "gates", "output_sha256", "layout", "argv"):
            self.assertIn(k, prov)
        self.assertEqual(prov["commit"], "toycommit"); self.assertEqual(prov["spec_sha256"], cm.spec_sha256())
        for name, sha in prov["output_sha256"].items():
            self.assertEqual(cm._sha_file(out / name), sha, name)
        self.assertIn("geometry_INT4.pt", prov["output_sha256"]); self.assertIn("restore_INT4_bounds.pt", prov["output_sha256"])
        self.assertEqual(prov["layout"]["geometry"], "out/srw/q1_geometry"); self.assertEqual(prov["layout"]["restoration"], "out/srw/q1_restoration")
        m = json.loads((out / "meta_q1.json").read_text())
        for k in ("args", "spec_sha256", "code_sha256", "gates", "artifact_sha256", "stages_done", "complete", "seeds", "e_policy"):
            self.assertIn(k, m)
        self.assertEqual(m["artifact_sha256"], {"4": "h4", "6": "h6"})
        for s, rec in m["stages_done"].items():
            self.assertIn("seconds", rec)

    def test_wandb_run_has_config_gates_headlines_and_output_hashes(self):
        wb = FakeWandb()
        meta, w, out = self.run_q1("run", wandb=wb)
        self.assertEqual(len(wb.runs), 1)
        r = wb.runs[0]
        self.assertEqual(r.init_kw["project"], "anlp-project"); self.assertEqual(r.init_kw["name"], "srw-q1-local")
        cfg = json.dumps(r.cfg, default=str)
        for needle in ("toycommit", cm.spec_sha256(), "h4", "bootstrap", "snapshot"):
            self.assertIn(needle, cfg)
        s = r.summ
        self.assertTrue(r.finished)
        self.assertEqual(s["gates/G-SPLIT"], True)
        self.assertIn("headline/median_cos_r_e/INT4", s); self.assertIn("headline/median_cos_r_e/INT6", s); self.assertIn("headline/median_cos_r_e/ISO4", s)
        self.assertIn("headline/rec_full_nats_per_token/INT4", s)
        self.assertEqual(s["sha256/geometry_INT4.pt"], cm._sha_file(out / "geometry_INT4.pt"))
        self.assertEqual(s["complete"], True)
        self.assertTrue(any("seconds" in k for k in s))

    def test_wandb_failure_never_stops_the_run(self):
        class Broken:
            def init(self, **kw):
                raise RuntimeError("no network")
        meta, w, out = self.run_q1("run", wandb=Broken())
        self.assertTrue(json.loads((out / "meta_q1.json").read_text())["complete"])


# ---------------------------------------------------------------------------------------------------------------- stage selection, controls, policy
class Stages(RunnerCase):
    def test_stage_b_only_makes_no_restoration_files_and_c_only_no_geometry(self):
        _, _, out = self.run_q1("b", stages=["B"])
        names = {p.name for p in out.iterdir()}
        self.assertIn("geometry_INT4.pt", names); self.assertFalse([n for n in names if n.startswith("restore_INT4")]); self.assertNotIn("controls_q1.json", names)
        _, _, out = self.run_q1("c", stages=["C"])
        names = {p.name for p in out.iterdir()}
        self.assertIn("restore_INT4_bounds.pt", names); self.assertFalse([n for n in names if n.startswith("geometry_")]); self.assertNotIn("restore_INT4_controls.pt", names)

    def test_controls_json_is_written_before_the_control_restorations(self):
        meta, w, out = self.run_q1("run")
        order = list(json.loads((out / "stages.json").read_text())["stages_done"])
        self.assertLess(order.index("Esel"), order.index("E"))
        self.assertLess(order.index("B"), order.index("Esel"))
        j = json.loads((out / "controls_q1.json").read_text())
        sha = j.pop("sha256")
        self.assertEqual(sha, qc.payload_sha256(j))
        self.assertEqual(json.loads((out / "meta_q1.json").read_text())["controls_sha256"], sha)
        orig = re_.evaluate_deltas
        names_seen = []

        def spy(*a, **k):
            names_seen.append([c["name"] for c in a[6]]); return orig(*a, **k)
        with mock.patch.object(re_, "evaluate_deltas", spy):
            self.run_q1("run2", stages=["E"])
        e_calls = [n for n in names_seen if any(x.startswith("rand64") for x in n)]
        self.assertTrue(e_calls)
        self.assertTrue((self.tmp / "run2" / "controls_q1.json").exists())

    def test_e_stage_refuses_to_run_without_a_finished_controls_stage(self):
        w = self.world()
        a = args_for(self.tmp / "x")
        ctx = qr.make_context(a, w.S, log=lambda *m: None)
        with self.assertRaises(RuntimeError):
            qr.stage_E(ctx)

    def test_language_with_fewer_than_64_selective_features_is_skipped_by_an_explicit_policy(self):
        meta, w, out = self.run_q1("run")
        j = json.loads((out / "controls_q1.json").read_text())
        self.assertEqual(sorted(j["languages"]), ["aaa_X", "bbb_X"])
        pol = json.loads((out / "controls_q1_policy.json").read_text())
        self.assertEqual(pol["min_group"], 64); self.assertEqual(pol["skipped"], {"ccc_X": 40}); self.assertEqual(sorted(pol["included"]), ["aaa_X", "bbb_X"])
        self.assertIn("skip", pol["policy"].lower())
        self.assertEqual(json.loads((out / "meta_q1.json").read_text())["e_policy"]["skipped"], {"ccc_X": 40})
        d = torch.load(out / "restore_INT4_controls.pt", weights_only=False)
        self.assertFalse([k for k in d["items"] if k.startswith("ccc_X|") and k != "ccc_X|none"], "no group or control configuration may exist for a skipped language")
        self.assertIn("aaa_X|rescue_K64@aaa_X", d["items"])
        self.assertEqual(len(j["languages"]["bbb_X"]["group"]), 64)

    def test_group_is_the_first_64_of_the_manifest_and_matches_the_old_rescue_group(self):
        meta, w, out = self.run_q1("run")
        j = json.loads((out / "controls_q1.json").read_text())
        self.assertEqual(j["languages"]["aaa_X"]["group"], w.man["groups"]["aaa_X"]["all"][:64])
        self.assertEqual(j["languages"]["aaa_X"]["language_index"], 0)

    def test_dev_statistic_gets_fp_codes_as_a_fp_and_quantized_codes_as_a_q_on_content_rows_only(self):
        w = self.world()
        seen = []
        orig = qc.DevStatAccumulator.add

        def spy(self_, code, a_fp, a_q, valid=None):
            seen.append((code, a_fp.clone(), a_q.clone(), None if valid is None else valid.clone())); return orig(self_, code, a_fp, a_q, valid)
        with mock.patch.object(qc.DevStatAccumulator, "add", spy):
            self.run_q1("run", world=w, stages=["E"])
        self.assertTrue(seen)
        m, sae = w.m, w.sae
        low = m.lower_at(12)
        exp_fp, exp_q = [], []
        for b in w.fit_d["batches"]:
            v = b["valid"]
            exp_fp.append((CODES[b["lang"]], sae.encode(low(b["tokens"])[v].float())))
        m.quantize(scale=SCALE[4], seed=104, keys=w.keys)
        for b in w.fit_d["batches"]:
            exp_q.append(sae.encode(low(b["tokens"])[b["valid"]].float()))
        m.restore()
        self.assertEqual(len(seen), len(exp_fp))
        any_diff = False
        for (code, a_fp, a_q, valid), (ec, efp), eq in zip(seen, exp_fp, exp_q):
            self.assertEqual(code, ec)
            self.assertTrue(torch.equal(a_fp, efp), "a_fp must be the FP model's codes")
            self.assertTrue(torch.equal(a_q, eq), "a_q must be the INT4 model's codes")
            any_diff |= not torch.equal(a_fp, a_q)
        self.assertTrue(any_diff)
        # content rows only: the number of rows equals the number of content tokens of the dev batches
        self.assertEqual(sum(s[1].shape[0] for s in seen), sum(int(b["valid"].sum()) for b in w.fit_d["batches"]))

    def test_dev_statistic_is_not_swapped_with_eval_data_and_all_zero_means_mixed_up_states(self):
        w = self.world()
        S = w.S
        resid = [S.lower_at(12)(b["tokens"]) for b in S.fit_d["batches"]]
        with self.assertRaises(cm.GateError):
            qr.dev_statistic(S, resid, resid)                                   # FP rows given twice: identical states, the statistic is zero
        S2 = types.SimpleNamespace(**vars(S))
        S2.fit_d = dict(S.fit_d); S2.fit_d["split"] = "devtest"
        with self.assertRaises(ValueError):
            qr.dev_statistic(S2, resid, resid)                                  # eval data refused (leakage)

    def test_dev_statistic_ignores_bos_and_padding_rows(self):
        w = self.world()
        S = w.S
        fp = [S.lower_at(12)(b["tokens"]) for b in S.fit_d["batches"]]
        w.m.quantize(scale=SCALE[4], seed=104, keys=w.keys)
        q = [S.lower_at(12)(b["tokens"]) for b in S.fit_d["batches"]]
        w.m.restore()
        st1 = qr.dev_statistic(S, fp, q)
        fp2 = [r.clone() for r in fp]; q2 = [r.clone() for r in q]
        for b, r1, r2 in zip(S.fit_d["batches"], fp2, q2):
            r1[:, 0] = 1e4; r2[:, 0] = -1e4                                   # BOS rows
            r1[~b["valid"]] = 1e4; r2[~b["valid"]] = 1e4                      # BOS and padding
        st2 = qr.dev_statistic(S, fp2, q2)
        for c in CODES:
            self.assertTrue(torch.equal(st1.m[c], st2.m[c]))


# ---------------------------------------------------------------------------------------------------------------- gates and mistakes
class Mistakes(RunnerCase):
    def _gates(self, out):
        return json.loads((Path(self.tmp / out) / "gates.json").read_text())

    def test_quantize_that_changes_nothing_aborts_and_the_gate_is_on_disk(self):
        w = self.world(noop_quantize=True)
        with self.assertRaises(cm.GateError):
            self.run_q1("bad", world=w)
        g = self._gates("bad")
        self.assertTrue(any(v["ok"] is False and k.startswith("G-STATE") for k, v in g.items()), g)
        self.assertFalse((self.tmp / "bad" / "geometry_INT4.pt").exists())
        self.assertFalse(json.loads((self.tmp / "bad" / "meta_q1.json").read_text())["complete"])

    def test_restore_that_leaves_the_model_quantized_aborts(self):
        w = self.world(noop_restore=True)
        with self.assertRaises(cm.GateError):
            self.run_q1("bad", world=w)
        self.assertTrue(any(v["ok"] is False and k.startswith("G-STATE") for k, v in self._gates("bad").items()))

    def test_dev_and_devtest_overlap_aborts_before_any_pass(self):
        w = self.world(overlap=True)
        with self.assertRaises(cm.GateError):
            self.run_q1("bad", world=w)
        self.assertFalse(self._gates("bad")["G-DISJ"]["ok"])
        self.assertEqual(w.calls["quantize"], [])

    def test_wrong_hook_aborts(self):
        w = self.world()
        w.S.gate_fns["hook"] = lambda L, tokens: (_ for _ in ()).throw(cm.GateError("hook mismatch"))
        with self.assertRaises(cm.GateError):
            self.run_q1("bad", world=w)
        self.assertFalse(self._gates("bad")["G-HOOK:12"]["ok"])

    def test_artifact_hash_mismatch_aborts_int4_but_only_flags_int6(self):
        w = self.world()
        w.S.artifacts = {"4": "other", "6": "h6"}
        with self.assertRaises(cm.GateError):
            self.run_q1("bad", world=w)
        self.assertFalse(self._gates("bad")["G-ART:INT4"]["ok"])
        w = self.world()
        w.S.artifacts = {"4": "h4", "6": "other6"}
        self.run_q1("soft", world=w)
        g = self._gates("soft")
        self.assertFalse(g["G-ART:INT6"]["ok"]); self.assertFalse(g["G-ART:INT6"]["abort"])
        self.assertTrue(json.loads((self.tmp / "soft" / "meta_q1.json").read_text())["complete"])

    def test_missing_weights_manifest_is_refused(self):
        w = self.world()
        w.S.artifacts = {}
        with self.assertRaises(cm.GateError):
            self.run_q1("bad", world=w)

    def test_full_must_recover_at_int4(self):
        good = {"items": {(0, "none"): {"nll": torch.tensor([3.0, 4.0], dtype=torch.float64)}, (0, "full"): {"nll": torch.tensor([2.0, 3.0], dtype=torch.float64)}}}
        self.assertTrue(qr.gate_full_recovers(good)["ok"])
        bad = {"items": {(0, "none"): {"nll": torch.tensor([3.0, 4.0], dtype=torch.float64)}, (0, "full"): {"nll": torch.tensor([3.5, 4.5], dtype=torch.float64)}}}
        with self.assertRaises(cm.GateError):
            qr.gate_full_recovers(bad)

    def test_bridge_is_soft_and_compares_bitwise_with_the_old_files(self):
        w = self.world()
        # old files = this very run's FP and INT4 baselines: bitwise equal, macro skipped for the toy subset
        meta, _, out = self.run_q1("first", world=w)
        fp = torch.load(out / "restore_FP_none.pt", weights_only=False); q = torch.load(out / "restore_INT4_bounds.pt", weights_only=False)
        ref = self.tmp / "ref"; ref.mkdir()
        torch.save({"items": {k: v for k, v in fp["items"].items()}, "ids": fp["ids"]}, ref / "func_lm_eval_FP.pt")
        torch.save({"items": {k: v for k, v in q["items"].items()}, "ids": q["ids"]}, ref / "func_lm_eval_INT4.pt")
        w2 = self.world(); w2.S.bridge_ref = {"FP": ref / "func_lm_eval_FP.pt", "INT4": ref / "func_lm_eval_INT4.pt"}
        self.run_q1("second", world=w2)
        g = self._gates("second")["G-BRIDGE"]
        self.assertTrue(g["ok"]); self.assertTrue(g["detail"]["bitwise"]); self.assertFalse(g["abort"])
        tampered = {"items": {k: dict(v) for k, v in q["items"].items()}, "ids": q["ids"]}
        tampered["items"]["aaa_X|none"]["nll"] = tampered["items"]["aaa_X|none"]["nll"] + 1e-9
        torch.save(tampered, ref / "func_lm_eval_INT4.pt")
        w3 = self.world(); w3.S.bridge_ref = {"FP": ref / "func_lm_eval_FP.pt", "INT4": ref / "func_lm_eval_INT4.pt"}
        self.run_q1("third", world=w3)                                          # soft: the run goes on
        g = self._gates("third")["G-BRIDGE"]
        self.assertFalse(g["ok"]); self.assertFalse(json.loads((self.tmp / "third" / "meta_q1.json").read_text())["bridge_ok"])


# ---------------------------------------------------------------------------------------------------------------- resume
class Resume(RunnerCase):
    def _files(self, out):
        return {p.name: torch.load(p, weights_only=False) if p.suffix == ".pt" else p.read_text() for p in Path(out).iterdir()
                if p.name.startswith(("geometry_", "fidelity_sent", "restore_")) or p.name in ("controls_q1.json", "controls_q1_policy.json")}

    def test_resume_after_an_interrupted_stage_gives_identical_output(self):
        orig = re_.evaluate_deltas
        count = {"n": 0, "limit": None}

        def counting(*a, **k):
            count["n"] += 1
            if count["limit"] is not None and count["n"] == count["limit"]:
                raise RuntimeError("interrupted")
            return orig(*a, **k)
        with mock.patch.object(re_, "evaluate_deltas", counting):
            self.run_q1("clean", optional_int6_restore=True)
            total = count["n"]
            count.update(n=0, limit=total * 2 // 3)
            with self.assertRaises(RuntimeError):
                self.run_q1("resumed", optional_int6_restore=True)
            done_before = set(json.loads((self.tmp / "resumed" / "stages.json").read_text())["stages_done"])
            self.assertTrue(done_before and not {"E", "C6_span"} <= done_before, "the interruption must land before the end")
            self.assertFalse(json.loads((self.tmp / "resumed" / "meta_q1.json").read_text())["complete"])
            count.update(n=0, limit=None)
            self.run_q1("resumed", optional_int6_restore=True)
            self.assertLess(count["n"], total, "finished stages must not be recomputed")
        a, b = self._files(self.tmp / "clean"), self._files(self.tmp / "resumed")
        self.assertEqual(a.keys(), b.keys())
        for k in a:
            self.assertTrue(tensors_equal(a[k], b[k]), k)
        self.assertTrue(json.loads((self.tmp / "resumed" / "meta_q1.json").read_text())["complete"])
        self.assertEqual(json.loads((self.tmp / "resumed" / "controls_q1.json").read_text()), json.loads((self.tmp / "clean" / "controls_q1.json").read_text()))

    def test_second_invocation_on_a_finished_directory_does_no_work(self):
        self.run_q1("run")
        orig = re_.evaluate_deltas
        calls = []
        with mock.patch.object(re_, "evaluate_deltas", lambda *a, **k: calls.append(1) or orig(*a, **k)):
            self.run_q1("run")
        self.assertEqual(calls, [])

    def test_changed_arguments_or_artifacts_are_refused_for_an_existing_directory(self):
        self.run_q1("run", stages=["B"])
        with self.assertRaises(cm.FingerprintError):
            self.run_q1("run", stages=["B"], max_sentences=3)
        w = self.world(); w.S.artifacts = {"4": "h4", "6": "h6"}
        w.S.expected_artifacts = {"4": "h4x", "6": "h6"}
        with self.assertRaises(cm.GateError):
            self.run_q1("other", world=w)                                       # expected differs: gate, not fingerprint

    def test_adding_a_stage_to_an_existing_directory_is_allowed(self):
        self.run_q1("run", stages=["B"])
        _, _, out = self.run_q1("run", stages=["B", "C"])
        self.assertTrue((out / "restore_INT4_bounds.pt").exists())

    def test_a_modified_result_file_is_recomputed(self):
        _, _, out = self.run_q1("run")
        good = torch.load(out / "geometry_INT4.pt", weights_only=False)
        (out / "geometry_INT4.pt").write_bytes(b"corrupt")
        self.run_q1("run")
        self.assertTrue(tensors_equal(good, torch.load(out / "geometry_INT4.pt", weights_only=False)))

    def test_gates_from_an_earlier_invocation_are_kept(self):
        _, _, out = self.run_q1("run", stages=["B"])
        self.assertIn("G-ID", json.loads((out / "gates.json").read_text()))
        self.run_q1("run", stages=["B", "C"])
        g = json.loads((out / "gates.json").read_text())
        self.assertIn("G-ID", g); self.assertIn("G-FULL", g)


# ---------------------------------------------------------------------------------------------------------------- independent review (reports/srw_code_review_q1q2q3_part2_q1_run.md)
class ReviewRegressions(RunnerCase):
    """Regression tests of the review fixes (each failed before its fix) and coverage tests that kill mutants the suite above let survive."""

    def test_iso_rows_run_in_bounded_chunks_and_equal_the_unchunked_draw(self):
        """Host RAM: iso_rows works in float64 with ~4 [n, 2304] temporaries (~33 GB for the 442k eval tokens at once, job limit 40 GB). The runner must call it on bounded chunks, bitwise equal to one call."""
        qg = qr.qg
        orig = qg.iso_rows
        sizes = []

        def spy(x_fp, *a, **k):
            sizes.append(len(x_fp)); return orig(x_fp, *a, **k)
        with mock.patch.object(qr, "ISO_CHUNK", 7, create=True), mock.patch.object(qg, "iso_rows", spy):
            _, _, out = self.run_q1("chunked", stages=["B"])
        self.assertTrue(sizes)
        self.assertLessEqual(max(sizes), 7, "iso_rows must never see more rows than ISO_CHUNK")
        with mock.patch.object(qr, "ISO_CHUNK", 10 ** 9, create=True):
            _, _, ref = self.run_q1("whole", stages=["B"])
        for st in ("ISO4", "ISO6"):
            self.assertTrue(tensors_equal(torch.load(out / f"geometry_{st}.pt", weights_only=False), torch.load(ref / f"geometry_{st}.pt", weights_only=False)), st)

    def test_g_donor_runs_on_a_resume_whose_restorations_finished_earlier(self):
        """An invocation that ends after the restoration stages but before G-DONOR (time limit, crash) must not let the next invocation write complete without G-DONOR."""
        w = self.world()
        with mock.patch.object(cm, "gate_donor", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("killed before G-DONOR"))):
            with self.assertRaises(RuntimeError):
                self.run_q1("run", world=w)
        out = self.tmp / "run"
        self.assertIn("E", json.loads((out / "stages.json").read_text())["stages_done"])
        self.assertNotIn("G-DONOR", json.loads((out / "gates.json").read_text()))
        self.run_q1("run", world=w)
        g = json.loads((out / "gates.json").read_text())
        self.assertIn("G-DONOR", g); self.assertTrue(g["G-DONOR"]["ok"])
        self.assertTrue(json.loads((out / "meta_q1.json").read_text())["complete"])

    def test_complete_is_never_written_over_a_failed_aborting_gate(self):
        _, _, out = self.run_q1("run", stages=["B"])
        g = json.loads((out / "gates.json").read_text())
        g["G-STALE"] = {"ok": False, "abort": True, "detail": "an aborting gate of an earlier invocation"}
        (out / "gates.json").write_text(json.dumps(g))
        with self.assertRaises(cm.GateError):
            self.run_q1("run", stages=["B"])
        self.assertFalse(json.loads((out / "meta_q1.json").read_text())["complete"])

    def test_none_baseline_of_every_family_is_checked_against_the_bounds_file(self):
        meta, w, out = self.run_q1("run", optional_int6_restore=True)
        g = json.loads((out / "gates.json").read_text())
        for fam in ("codes", "span", "random", "floor", "bos", "layers", "controls"):
            self.assertTrue(g[f"G-NONE:INT4_{fam}"]["ok"], fam)
        self.assertTrue(g["G-NONE:INT6_codes"]["ok"])
        orig = re_.evaluate_deltas

        def drift(*a, **k):
            res = orig(*a, **k)
            if any(c["name"] == "amp" for c in a[6]):                         # the codes family: its none drifts by one part in 1e9
                res["items"][(0, "none")]["nll"] = res["items"][(0, "none")]["nll"] + 1e-9
            return res
        with mock.patch.object(re_, "evaluate_deltas", drift):
            self.run_q1("drift")
        g = json.loads((self.tmp / "drift" / "gates.json").read_text())
        self.assertIs(g["G-NONE:INT4_codes"]["ok"], False); self.assertFalse(g["G-NONE:INT4_codes"]["abort"])
        self.assertEqual(g["G-NONE:INT4_codes"]["detail"]["languages_differing"], ["aaa_X"])
        self.assertTrue(g["G-NONE:INT4_span"]["ok"])

    def test_e_recipient_is_the_int4_model(self):
        """Mutant killed: the control restorations run on the FP model (every edit then equals none)."""
        meta, w, out = self.run_q1("run")
        e = torch.load(out / "restore_INT4_controls.pt", weights_only=False)
        b = torch.load(out / "restore_INT4_bounds.pt", weights_only=False)
        fp = torch.load(out / "restore_FP_none.pt", weights_only=False)
        for c in CODES:
            self.assertTrue(torch.equal(e["items"][f"{c}|none"]["nll"], b["items"][f"{c}|none"]["nll"]))
            self.assertFalse(torch.equal(e["items"][f"{c}|none"]["nll"], fp["items"][f"{c}|none"]["nll"]))

    def test_split_at_an_extra_layer_is_gated(self):
        """full_L6/full_L18 run through another split than the layer-12 `none`: a split that does not reproduce the full forward must abort, not be read as restoration."""
        w = self.world()
        good = w.S.upper_at
        w.S.upper_at = lambda L: (lambda r: good(L)(r) + 1e-3) if L == 6 else good(L)
        with self.assertRaises(cm.GateError):
            self.run_q1("bad", world=w)
        self.assertIs(json.loads((self.tmp / "bad" / "gates.json").read_text())["G-SPLIT:6"]["ok"], False)
        _, _, out = self.run_q1("good")
        self.assertTrue(json.loads((out / "gates.json").read_text())["G-SPLIT:6"]["ok"])

    def _fvu_csv(self, out, name, factor=1.0):
        fp = torch.load(out / "restore_FP_none.pt", weights_only=False)
        p = self.tmp / name
        p.write_text("language,precision,fvu\n" + "".join(f"{c},FP,{factor * f['sum_err2'] / f['sum_x2']!r}\n" for c, f in fp["fidelity"].items()))
        return p

    def test_fvu_gate_runs_for_a_language_subset_with_every_sentence(self):
        """G-FVU is per language: a language subset with all sentences (the recommended smoke job) must be checked, a sentence subset skipped."""
        _, _, out = self.run_q1("first", stages=["B"])
        good, bad = self._fvu_csv(out, "good.csv"), self._fvu_csv(out, "bad.csv", 1.01)
        w = self.world(); w.S.fvu_ref = str(good)
        self.run_q1("subset", world=w, stages=["B"], languages=list(CODES))
        self.assertIs(json.loads((self.tmp / "subset" / "gates.json").read_text())["G-FVU"]["ok"], True)
        w = self.world(); w.S.fvu_ref = str(bad)
        with self.assertRaises(cm.GateError):
            self.run_q1("subset_bad", world=w, stages=["B"], languages=list(CODES))
        w = self.world(); w.S.fvu_ref = str(bad)
        self.run_q1("fewer_sentences", world=w, stages=["B"], max_sentences=3)
        self.assertIsNone(json.loads((self.tmp / "fewer_sentences" / "gates.json").read_text())["G-FVU"]["ok"])

    def test_missing_bridge_references_are_a_visible_soft_failure_in_the_real_job(self):
        """On Ada the q1_ref files were deployed under other names (progress.md 2026-12-07 17:2x): the bridge must then read ok false (soft), not a silent None."""
        _, _, first = self.run_q1("first", stages=["B"])
        w = self.world(); w.S.require_refs = True; w.S.fvu_ref = str(self._fvu_csv(first, "good.csv")); w.S.bridge_ref = None
        _, _, out = self.run_q1("run", world=w, stages=["C"])
        g = json.loads((out / "gates.json").read_text())["G-BRIDGE"]
        self.assertIs(g["ok"], False); self.assertFalse(g["abort"])
        m = json.loads((out / "meta_q1.json").read_text())
        self.assertTrue(m["complete"]); self.assertIs(m["bridge_ok"], False)

    def test_language_subset_uses_run_indices_for_configs_and_roster_indices_for_selectivity(self):
        """Mutants killed: E configurations indexed by roster position (they would run on another language's text) and controls drawn with the run index into the roster-indexed selectivity."""
        w = self.world()
        sub = ["bbb_X", "ccc_X"]
        for d in (w.eval_d, w.fit_d):
            data = {0: d["data"][1], 1: d["data"][2]}
            d.update(codes=list(sub), data=data, batches=p1.make_batches(data, toy.BOS, "mask", 0, 256, batch_size=3, max_tokens=None), n_sent={l: len(v) for l, v in data.items()},
                     lines={c: d["lines"][c] for c in sub})
        w.S.run_codes = list(sub)
        meta, _, out = self.run_q1("subset", world=w, languages=list(sub))
        j = json.loads((out / "controls_q1.json").read_text())
        self.assertEqual(sorted(j["languages"]), ["bbb_X"]); self.assertEqual(j["languages"]["bbb_X"]["language_index"], 1)
        e = torch.load(out / "restore_INT4_controls.pt", weights_only=False)
        self.assertEqual(e["languages"], sub)
        self.assertIn("bbb_X|rescue_K64@bbb_X", e["items"]); self.assertIn("bbb_X|nm64_0@bbb_X", e["items"])
        self.assertFalse([k for k in e["items"] if k.startswith("ccc_X|") and k != "ccc_X|none"])
        geo = torch.load(out / "geometry_INT4.pt", weights_only=False)
        self.assertEqual(geo["languages"], sub); self.assertEqual(sorted(set(geo["lang"].tolist())), [0, 1])

    def test_e_configurations_restore_exactly_the_feature_sets_of_controls_json(self):
        cfg_seen = {}
        orig = re_.evaluate_deltas

        def spy(*a, **k):
            for c in a[6]:
                if "idx" in c:
                    cfg_seen[c["name"]] = sorted(int(i) for i in c["idx"].tolist())
            return orig(*a, **k)
        with mock.patch.object(re_, "evaluate_deltas", spy):
            meta, w, out = self.run_q1("run")
        j = json.loads((out / "controls_q1.json").read_text())
        for code, rec in j["languages"].items():
            self.assertEqual(cfg_seen[f"rescue_K64@{code}"], sorted(rec["group"]))
            for r in range(qr.N_DRAWS):
                self.assertEqual(cfg_seen[f"rand64_{r}@{code}"], rec["rand64"][r]); self.assertEqual(cfg_seen[f"nm64_{r}@{code}"], rec["nm64"][r])
                self.assertEqual(cfg_seen[f"rescuectrl{r}_K64@{code}"], sorted(w.man["controls"][code]["K64"][r]))

    def test_sentence_fidelity_agrees_with_the_restoration_files_of_the_same_state(self):
        """Mutants killed: INT4 sentence fidelity computed from the FP rows, and the bounds file without the INT4 fidelity sums."""
        meta, w, out = self.run_q1("run")
        for st, f in (("FP", "restore_FP_none.pt"), ("INT4", "restore_INT4_bounds.pt")):
            fs = torch.load(out / f"fidelity_sent_{st}.pt", weights_only=False)
            self.assertEqual(fs["languages"], CODES); self.assertEqual(fs["state"], st)
            ref = torch.load(out / f, weights_only=False)["fidelity"]
            for l, c in enumerate(CODES):
                for k in ("sum_err2", "sum_x2"):
                    self.assertAlmostEqual(float(fs[k][l].sum()), ref[c][k], delta=1e-6 * abs(ref[c][k]), msg=f"{st} {c} {k}")
                self.assertEqual(int(fs["n"][l].sum()), int(ref[c]["rows"])); self.assertEqual(float(fs["l0_sum"][l].sum()), ref[c]["sum_l0"])

    def test_g_id_fails_for_a_decoder_that_is_not_a_w_dec_plus_b_dec(self):
        """WP4-1 (part-1 review): with de = dx - dr from delta_vectors the gate was true by construction. A decoder with a hidden scale must abort stage B."""
        w = self.world()
        dec = w.S.decode
        w.S.decode = lambda a: 1.1 * dec(a)
        with self.assertRaises(cm.GateError):
            self.run_q1("bad", world=w, stages=["B"])
        g = json.loads((self.tmp / "bad" / "gates.json").read_text())
        self.assertTrue(any(k.startswith("G-ID") and v["ok"] is False for k, v in g.items()), g)
        _, _, out = self.run_q1("good", stages=["B"])
        g = json.loads((out / "gates.json").read_text())
        self.assertTrue(g["G-ID"]["ok"]); self.assertLess(g["G-ID"]["detail"]["max_relative_to_x"], 1e-5)

    def test_dev_statistic_and_span_rank_sample_are_saved(self):
        """Spec 3.7 ('the dev statistic used') and 3.6 #10 (distribution of k_t, share of dropped rows) need data that exist only inside the job."""
        meta, w, out = self.run_q1("run")
        ds = torch.load(out / "dev_statistic_q1.pt", weights_only=False)
        self.assertEqual(ds["split"], "dev"); self.assertEqual(sorted(ds["m"]), sorted(CODES))
        j = json.loads((out / "controls_q1.json").read_text())
        for code, rec in j["languages"].items():
            self.assertAlmostEqual(float(ds["m"][code].double()[rec["group"]].sum()), rec["match"]["group_sum_m"], places=9)
        import srw.q1_deltas as qd
        for bits in (4, 6):
            sr = torch.load(out / f"span_rank_INT{bits}.pt", weights_only=False)
            geo = torch.load(out / f"geometry_INT{bits}.pt", weights_only=False)
            n = len(geo["lang"])
            self.assertEqual(len(sr["idx"]), min(qr.SPAN_RANK_SAMPLE, n))
            self.assertTrue(torch.equal(sr["n_union"].float(), geo["cnt_union"][sr["idx"]].float()))
            self.assertTrue(bool((sr["k"] <= sr["n_union"]).all()) and bool((sr["k"] >= 1).any()))
            for i in range(0, len(sr["idx"]), 37):
                t = int(sr["idx"][i])
                self.assertEqual((int(sr["lang"][i]), int(sr["sent"][i]), int(sr["pos"][i])), (int(geo["lang"][t]), int(geo["sent"][t]), int(geo["pos"][t])))

    def test_controls_are_selected_before_any_int4_restoration_and_stages_record_their_node(self):
        meta, w, out = self.run_q1("run")
        st = json.loads((out / "stages.json").read_text())["stages_done"]
        order = list(st)
        self.assertLess(order.index("Esel"), min(order.index(s) for s in order if s.startswith("C_") or s == "E"))
        self.assertLess(max(order.index(f"C_{f}") for f in ("bounds", "codes", "floor", "bos", "layers")), order.index("E"))     # time-limit order: cheap families, E, then the SVD families
        self.assertLess(order.index("E"), min(order.index("C_span"), order.index("C_random")))
        for name, rec in st.items():
            self.assertIn("host", rec, name); self.assertIn("gpu", rec, name)


if __name__ == "__main__":
    unittest.main()


class ManifestGate(unittest.TestCase):
    """G-MANIFEST (diagnosed on Ada job 119753): a fresh rebuild on another torch/CPU build can differ from the frozen manifest in the last ulps of the float `gap` diagnostics only."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p = Path(self.tmp.name) / "selectivity.pt"
        torch.save(make_sel(), self.p)
        self.man = json.loads(json.dumps(fg.build_manifest(self.p)))

    def test_identical_rebuild_passes_and_subset_args_are_irrelevant(self):
        self.assertTrue(qr.verify_manifest_like_for_like(self.man, self.p))      # the check takes no language subset: it always rebuilds the whole roster

    def test_ulp_level_gap_noise_passes_but_the_frozen_check_fails(self):
        noisy = json.loads(json.dumps(self.man))
        for lang in noisy["controls"].values():
            lang["gap"]["K16"] = [x * (1 + 1e-13) + 1e-15 for x in lang["gap"]["K16"]]
        with self.assertRaises(ValueError):
            fg.verify_manifest(noisy, self.p)                                  # exact JSON equality: the pre-fix behaviour
        self.assertTrue(qr.verify_manifest_like_for_like(noisy, self.p))

    def test_real_differences_still_fail(self):
        def altered(f):
            m = json.loads(json.dumps(self.man)); f(m); return m
        cases = {
            "control id": lambda m: m["controls"]["aaa_X"]["K16"][0].__setitem__(0, (m["controls"]["aaa_X"]["K16"][0][0] + 1) % NF),
            "group member": lambda m: m["groups"]["bbb_X"]["all"].reverse(),
            "size": lambda m: m["sizes"]["aaa_X"].__setitem__("K16", 15),
            "seed": lambda m: m.__setitem__("seed", 1),
            "gap large": lambda m: m["controls"]["aaa_X"]["gap"]["K16"].__setitem__(0, m["controls"]["aaa_X"]["gap"]["K16"][0] + 0.01),
            "missing language": lambda m: m["controls"].pop("ccc_X"),
        }
        for name, f in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "fresh rebuild"):
                qr.verify_manifest_like_for_like(altered(f), self.p)

    def test_altered_selectivity_fails_on_the_source_hash(self):
        sel = make_sel(); sel["rates"][0, 0] += 1.0
        q = Path(self.tmp.name) / "other.pt"; torch.save(sel, q)
        with self.assertRaisesRegex(ValueError, "selectivity file differs"):
            qr.verify_manifest_like_for_like(self.man, q)
