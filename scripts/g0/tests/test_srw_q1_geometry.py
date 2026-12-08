"""SRW WP1 (Q1-B): per-token geometry of the quantization perturbation at the layer-12 residual (spec 2.5, 3.2, 3.8). CPU only, tiny synthetic tensors and the toy model.

Sign convention everywhere: FP minus quantized. Guarded failure modes: BOS/padding rows leaking in, misaligned FP/quantized tokens, angle at zero norm, sign errors,
averaged-norm vs per-token ratios, flip/amplitude split not summing, JumpReLU activity (a > 0 exactly, never a comparison with theta)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
from srw import q1_geometry as g  # noqa: E402
import srw_toy as toy  # noqa: E402


def _toy_rows(batch_size=3, max_tokens=None, seed=0, quant=0.08):
    """FP and quantized layer-12 rows of the toy model, batched; returns (batches, resid_fp, resid_q, sae)."""
    data, batches, _ = toy.make_batches_toy(seed=seed, batch_size=batch_size, max_tokens=max_tokens)
    m, sae = toy.ToyModel(seed=1), toy.ToySAE(seed=2)
    low = m.lower_at(12)
    fp = [low(b["tokens"]) for b in batches]
    m.quantize(scale=quant, keys=("E", "MA", "MB"))
    q = [low(b["tokens"]) for b in batches]
    m.restore()
    return batches, fp, q, sae


def _flat(batches, fp, q):
    a = g.collect_rows(batches, fp); b = g.collect_rows(batches, q)
    return g.align(a, b)


def brute(x_fp, x_q, sae):
    """Per-token float64 loop with explicit sets from the codes."""
    out = []
    W = sae.W_dec.double()
    for xf, xq in zip(x_fp.double(), x_q.double()):
        af = sae.encode(xf.float()[None])[0].double(); aq = sae.encode(xq.float()[None])[0].double()
        dx = xf - xq; dr = (af - aq) @ W; de = dx - dr
        A = (af > 0) & (aq > 0); off = (af > 0) & ~(aq > 0); on = ~(af > 0) & (aq > 0)
        amp = ((af - aq) * A) @ W; flip = ((af - aq) * (on | off)) @ W
        out.append(dict(dx=dx, dr=dr, de=de, amp=amp, flip=flip, on=((af - aq) * on) @ W, off=((af - aq) * off) @ W,
                        nA=int(A.sum()), non=int(on.sum()), noff=int(off.sum())))
    return out


def lin_sae(d=3):
    """Identity 'SAE': code = relu-like copy of x (JumpReLU with theta 0), decoder = identity: dr = d(code)."""
    class S:
        W_dec = torch.eye(d); b_dec = torch.zeros(d)
        @staticmethod
        def encode(x):
            return torch.where(x > 0, x, torch.zeros_like(x))
    return S


class Deltas(unittest.TestCase):
    def setUp(self):
        b, fp, q, self.sae = _toy_rows()
        self.rows = _flat(b, fp, q)
        self.xf, self.xq = self.rows[0]["x"], self.rows[1]["x"]

    def test_identity_dx_equals_dr_plus_de(self):
        v = g.delta_vectors(self.xf, self.xq, self.sae.encode, self.sae.W_dec)
        e_fp = self.xf - self.sae.decode(self.sae.encode(self.xf)); e_q = self.xq - self.sae.decode(self.sae.encode(self.xq))
        self.assertLess((v["dx"] - v["dr"] - v["de"]).abs().max().item(), 1e-5)
        self.assertLess((v["de"] - (e_fp - e_q)).abs().max().item(), 1e-4)       # b_dec cancels

    def test_sign_fp_minus_quantized(self):
        S = lin_sae()
        v = g.delta_vectors(torch.tensor([[3.0, 0, 0]]), torch.tensor([[1.0, 0, 0]]), S.encode, S.W_dec)
        self.assertTrue(torch.allclose(v["dx"], torch.tensor([[2.0, 0, 0]])))
        self.assertTrue(torch.allclose(v["dr"], torch.tensor([[2.0, 0, 0]])))     # amplitude change, positive
        v = g.delta_vectors(torch.tensor([[0.0, 0, 0]]), torch.tensor([[1.0, 0, 0]]), S.encode, S.W_dec)
        self.assertTrue(torch.allclose(v["dr_on"], torch.tensor([[-1.0, 0, 0]])))  # switched ON by quantization: FP - q = -1
        self.assertTrue(torch.allclose(v["dr_off"], torch.zeros(1, 3)))
        v = g.delta_vectors(torch.tensor([[2.0, 0, 0]]), torch.tensor([[0.0, 0, 0]]), S.encode, S.W_dec)
        self.assertTrue(torch.allclose(v["dr_off"], torch.tensor([[2.0, 0, 0]])))  # switched OFF

    def test_amp_plus_flip_equals_dr_and_on_plus_off_equals_flip(self):
        v = g.delta_vectors(self.xf, self.xq, self.sae.encode, self.sae.W_dec)
        self.assertLess((v["dr_amp"] + v["dr_flip"] - v["dr"]).abs().max().item(), 1e-5)
        self.assertLess((v["dr_on"] + v["dr_off"] - v["dr_flip"]).abs().max().item(), 1e-6)
        self.assertGreater(v["dr_flip"].abs().sum().item(), 0)                    # the toy really has flips
        self.assertGreater(v["dr_amp"].abs().sum().item(), 0)

    def test_flip_sets_use_exact_zero(self):
        # codes are trusted as given: a > 0 is active, even a code far below any threshold; 0 is inactive; a value exactly at theta is active.
        theta = 0.5
        enc = lambda x: torch.where(x >= 0, x, torch.zeros_like(x))             # 'code' = the value itself when >= 0
        W = torch.eye(3)
        xf = torch.tensor([[theta, 1e-30, 0.0]]); xq = torch.tensor([[0.0, 0.0, 1e-30]])
        v = g.delta_vectors(xf, xq, enc, W)
        # feature 0: fp active at exactly theta, q inactive -> off flip; feature 1: tiny positive code active in fp -> off flip; feature 2: on flip
        self.assertTrue(torch.allclose(v["dr_off"], torch.tensor([[theta, 1e-30, 0.0]])))
        self.assertEqual(v["cnt_off"].item(), 2); self.assertEqual(v["cnt_on"].item(), 1)
        # with the actual toy JumpReLU: sets equal the sets from (pre > theta) and from (code > 0)
        sae = self.sae
        af, aq = sae.encode(self.xf), sae.encode(self.xq)
        self.assertTrue(torch.equal(af > 0, sae.pre(self.xf) > sae.threshold))
        geo = g.token_geometry(self.xf, self.xq, sae.encode, sae.W_dec)
        self.assertTrue(torch.equal(geo["cnt_off"].long(), ((af > 0) & ~(aq > 0)).sum(-1)))
        self.assertTrue(torch.equal(geo["cnt_on"].long(), (~(af > 0) & (aq > 0)).sum(-1)))
        self.assertTrue(torch.equal(geo["cnt_A"].long(), ((af > 0) & (aq > 0)).sum(-1)))
        self.assertTrue(torch.equal(geo["l0_fp"].long(), (af > 0).sum(-1)))

    def test_cos_and_shares_match_bruteforce(self):
        geo = g.token_geometry(self.xf, self.xq, self.sae.encode, self.sae.W_dec)
        br = brute(self.xf, self.xq, self.sae)
        cos = lambda a, b: (a @ b / (a.norm() * b.norm())).item()
        for i, r in enumerate(br):
            self.assertAlmostEqual(geo["n_dx"][i].item(), r["dx"].norm().item(), delta=1e-5 * (1 + r["dx"].norm().item()))
            self.assertAlmostEqual(geo["n_dr"][i].item(), r["dr"].norm().item(), delta=1e-4)
            self.assertAlmostEqual(geo["n_de"][i].item(), r["de"].norm().item(), delta=1e-4)
            for key, a, b in (("cos_r_e", "dr", "de"), ("cos_r_x", "dr", "dx"), ("cos_e_x", "de", "dx"), ("cos_flip_e", "flip", "de"), ("cos_amp_e", "amp", "de")):
                if r[a].norm() > 1e-6 and r[b].norm() > 1e-6:
                    self.assertAlmostEqual(geo[key][i].item(), cos(r[a], r[b]), delta=1e-4, msg=key)
            self.assertEqual(int(geo["cnt_A"][i]), r["nA"]); self.assertEqual(int(geo["cnt_on"][i]), r["non"]); self.assertEqual(int(geo["cnt_off"][i]), r["noff"])
            if r["dr"].norm() > 1e-6:
                self.assertAlmostEqual((geo["phi_flip"][i] + geo["phi_amp"][i] + geo["phi_cross"][i]).item(), 1.0, delta=1e-4)
                self.assertAlmostEqual(geo["phi_flip"][i].item(), (r["flip"].norm() ** 2 / r["dr"].norm() ** 2).item(), delta=1e-4)
            self.assertAlmostEqual((geo["s_r"][i] + geo["s_e"][i] + geo["s_x"][i]).item(), 1.0, delta=1e-4)

    def test_flip_amp_split_sums_to_total_change(self):
        geo = g.token_geometry(self.xf, self.xq, self.sae.encode, self.sae.W_dec)
        tot = geo["n_dr"] ** 2
        parts = geo["n_amp"] ** 2 + geo["n_flip"] ** 2 + 2 * geo["dot_af"]
        self.assertLess(((tot - parts).abs() / tot.clamp_min(1e-9)).max().item(), 1e-4)
        self.assertLess((geo["cnt_on"] + geo["cnt_off"] + geo["cnt_A"] - geo["cnt_union"]).abs().max().item(), 1e-6)

    def test_ratio_is_per_token_not_ratio_of_means(self):
        S = lin_sae()
        # token 1: dr = 10, dx = 10 (rho 1); token 2: dx = 0.1 with dr = 0.3 impossible with identity SAE -> use a coded and an uncoded coordinate
        xf = torch.tensor([[10.0, 0, 0], [1.0, -0.9, 0]]); xq = torch.tensor([[0.0, 0, 0], [0.5, 0.0, 0]])
        geo = g.token_geometry(xf, xq, S.encode, S.W_dec)
        per_tok = geo["n_dr"] / geo["n_dx"]
        self.assertTrue(torch.allclose(geo["rho_r"], per_tok, atol=1e-6))
        ratio_of_means = geo["n_dr"].mean() / geo["n_dx"].mean()
        self.assertGreater(abs(per_tok.median().item() - ratio_of_means.item()) + abs(per_tok.mean().item() - ratio_of_means.item()), 1e-3)
        self.assertAlmostEqual(geo["rho_r"][0].item(), 1.0, places=5)
        self.assertLess(geo["rho_r"][1].item(), 1.0)                                # the -0.9 coordinate is not coded: lives in the error term

    def test_angle_undefined_at_zero_norm(self):
        S = lin_sae()
        xf = torch.tensor([[1.0, 0, 0], [1.0, 0, 0], [0.0, 0, -2.0]]); xq = torch.tensor([[1.0, 0, 0], [1.0, 0, -5.0], [0.0, 0, -1.0]])
        geo = g.token_geometry(xf, xq, S.encode, S.W_dec)
        # token 0: dx = 0; token 1: dx != 0 but dr = 0 (uncoded coordinate); token 2: dr = 0 (negative coordinates never coded)
        self.assertTrue(torch.isnan(geo["cos_r_e"]).all()); self.assertTrue(torch.isnan(geo["cos_r_x"]).all())
        self.assertTrue(torch.isnan(geo["rho_r"][0])); self.assertFalse(torch.isnan(geo["rho_r"][1]))
        self.assertTrue(torch.isnan(geo["cos_e_x"][0])); self.assertAlmostEqual(geo["cos_e_x"][1].item(), 1.0, places=5)
        self.assertTrue(torch.isnan(geo["cos_flip_e"]).all())                        # |flip| = 0 too
        agg = g.aggregate(_with_keys(geo), "cos_r_e", B=20, seed=0)
        self.assertTrue(np.isnan(agg["macro"]))
        self.assertEqual(sum(agg["n_excluded"].values()), 3)                         # counted, not silently dropped

    def test_geometry_ignores_bos_and_padding(self):
        batches, fp, q, sae = _toy_rows()
        ref = g.token_geometry_over_batches(batches, fp, batches, q, sae.encode, sae.W_dec)
        fp2 = [x.clone() for x in fp]; q2 = [x.clone() for x in q]
        for b, f, qq in zip(batches, fp2, q2):
            for t in (f, qq):
                t[~b["valid"]] = float("nan")
            f[:, 0] = 1e6; qq[:, 0] = -1e6                                            # BOS column
        out = g.token_geometry_over_batches(batches, fp2, batches, q2, sae.encode, sae.W_dec)
        for k in ref:
            self.assertTrue(torch.equal(torch.as_tensor(ref[k]), torch.as_tensor(out[k])) or
                            torch.allclose(torch.as_tensor(ref[k], dtype=torch.float32), torch.as_tensor(out[k], dtype=torch.float32), equal_nan=True), k)
        self.assertEqual(len(ref["n_dx"]), sum(int(b["valid"].sum()) for b in batches))
        self.assertTrue(torch.isfinite(out["n_dx"]).all())
        self.assertLess(out["n_x"].max().item(), 1e3)                                 # no 1e6 row got in
        self.assertGreaterEqual(int(out["pos"].min()), 1)                             # BOS is column 0

    def test_bos_in_valid_mask_raises(self):
        batches, fp, q, _ = _toy_rows()
        bad = [dict(b) for b in batches]
        bad[0]["valid"] = bad[0]["valid"].clone(); bad[0]["valid"][:, 0] = True
        with self.assertRaises(ValueError):
            g.collect_rows(bad, fp)


def _with_keys(geo):
    n = len(geo["n_dx"])
    out = dict(geo); out["lang"] = np.zeros(n, dtype=np.int16); out["sent"] = np.arange(n, dtype=np.int16); out["pos"] = np.ones(n, dtype=np.int16)
    return out


class Alignment(unittest.TestCase):
    def test_alignment_by_sentence_and_position(self):
        b1, fp1, q1, sae = _toy_rows(batch_size=3)
        b2, fp2, q2, _ = _toy_rows(batch_size=7, max_tokens=None)                   # another batching: other order and padding
        a = g.collect_rows(b1, q1); b = g.collect_rows(b2[::-1], q2[::-1])             # batch list in the opposite order
        self.assertFalse(np.array_equal(a["sent"], b["sent"]) and np.array_equal(a["pos"], b["pos"]))   # genuinely different order
        a, b = g.align(a, b)
        for k in ("lang", "sent", "pos"):
            self.assertTrue(np.array_equal(a[k], b[k]))
        self.assertLess((a["x"] - b["x"]).abs().max().item(), 1e-5)                 # same rows once keyed

    def test_misaligned_rows_are_detected_and_change_the_numbers(self):
        batches, fp, q, sae = _toy_rows()
        a = g.collect_rows(batches, fp); b = g.collect_rows(batches, q)
        perm = torch.randperm(len(b["x"]), generator=torch.Generator().manual_seed(0)).numpy()
        shuffled = {k: (v[torch.as_tensor(perm)] if torch.is_tensor(v) else v[perm]) for k, v in b.items()}
        a2, b2 = g.align(a, shuffled)
        ok = g.token_geometry(a["x"], b["x"], sae.encode, sae.W_dec)
        a0, b0 = g.align(a, b)
        ok_sorted = g.token_geometry(a0["x"], b0["x"], sae.encode, sae.W_dec)
        wrong = g.token_geometry(a["x"], shuffled["x"], sae.encode, sae.W_dec)         # what pairing by position in the list would give
        got = g.token_geometry(a2["x"], b2["x"], sae.encode, sae.W_dec)
        self.assertFalse(torch.allclose(ok["n_dx"], wrong["n_dx"]))
        self.assertTrue(torch.allclose(ok_sorted["n_dx"], got["n_dx"], atol=1e-6))
        with self.assertRaises(g.KeyMismatch):
            g.align(a, {k: v[1:] for k, v in b.items()})                              # a missing quantized token
        dup = {k: torch.cat([v[:1], v]) if torch.is_tensor(v) else np.concatenate([v[:1], v]) for k, v in b.items()}
        with self.assertRaises(g.KeyMismatch):
            g.align(a, dup)

    def test_floor_batching_gives_near_zero_dx(self):
        b1, fp1, _, sae = _toy_rows(batch_size=3)
        b2, fp2, _, _ = _toy_rows(batch_size=7)
        geo = g.token_geometry_over_batches(b1, fp1, b2, fp2, sae.encode, sae.W_dec)
        self.assertLess(geo["n_dx"].max().item(), 1e-4)


class Iso(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(500, 8) * 3
        self.n = torch.rand(500) + 0.1
        self.lang = np.zeros(500, dtype=np.int16); self.sent = (np.arange(500) // 10).astype(np.int16); self.pos = (np.arange(500) % 10 + 1).astype(np.int16)

    def test_iso_perturbation_norm_matched_and_seeded(self):
        y = g.iso_rows(self.x, self.n, self.lang, self.sent, self.pos, base_seed=7, dtype=torch.float32)
        self.assertLess(((y - self.x).norm(dim=-1) - self.n).abs().max().item(), 1e-5)
        y2 = g.iso_rows(self.x, self.n, self.lang, self.sent, self.pos, base_seed=7, dtype=torch.float32)
        self.assertTrue(torch.equal(y, y2))
        y3 = g.iso_rows(self.x, self.n, self.lang, self.sent, self.pos, base_seed=8, dtype=torch.float32)
        self.assertFalse(torch.allclose(y, y3))
        u = (y - self.x) / self.n[:, None]
        self.assertLess(u.mean(0).abs().max().item(), 0.15)                          # no preferred direction
        yb = g.iso_rows(self.x, self.n, self.lang, self.sent, self.pos, base_seed=7)   # default bf16 rows
        self.assertTrue(torch.equal(yb, yb.float().bfloat16()))

    def test_iso_independent_of_row_order(self):
        y = g.iso_rows(self.x, self.n, self.lang, self.sent, self.pos, 7, dtype=torch.float32)
        p = np.random.default_rng(0).permutation(500)
        yp = g.iso_rows(self.x[p], self.n[p], self.lang[p], self.sent[p], self.pos[p], 7, dtype=torch.float32)
        self.assertTrue(torch.equal(y[p], yp))

    def test_iso_geometry_has_matched_norm_and_little_structure(self):
        batches, fp, q, sae = _toy_rows()
        a = g.collect_rows(batches, fp); b = g.collect_rows(batches, q)
        a, b = g.align(a, b)
        dxn = (a["x"] - b["x"]).norm(dim=-1)
        iso = g.iso_rows(a["x"], dxn, a["lang"], a["sent"], a["pos"], 3, dtype=torch.float32)
        geo = g.token_geometry(a["x"], iso, sae.encode, sae.W_dec)
        self.assertLess((geo["n_dx"] - dxn).abs().max().item(), 1e-4)


class Aggregation(unittest.TestCase):
    def test_weighted_median_matches_expanded_median(self):
        rng = np.random.default_rng(0)
        for n in (1, 2, 7, 20):
            v = np.sort(rng.normal(size=n)); w = rng.integers(0, 4, n)
            if w.sum() == 0:
                continue
            self.assertAlmostEqual(g._wmedian(v, w), float(np.median(np.repeat(v, w))), places=12)

    def _geo(self, n_lang=4, n_sent=12, per=6, seed=0):
        rng = np.random.default_rng(seed)
        lang = np.repeat(np.arange(n_lang), n_sent * per).astype(np.int16)
        sent = np.tile(np.repeat(np.arange(n_sent), per), n_lang).astype(np.int16)
        N = len(lang)
        base = rng.normal(size=n_lang)[lang]
        cos = np.clip(base * 0.2 - 0.4 + rng.normal(0, 0.1, N), -1, 1)
        da = rng.normal(size=N) + 1; db = rng.normal(size=N) + 1
        return dict(lang=lang, sent=sent, pos=np.ones(N, dtype=np.int16), cos_r_e=torch.tensor(cos, dtype=torch.float32),
                    dot_re=torch.tensor(-0.5 * da * db, dtype=torch.float32), n_dr=torch.tensor(np.abs(da), dtype=torch.float32), n_de=torch.tensor(np.abs(db), dtype=torch.float32)), cos

    def test_pooled_cos_vs_median(self):
        # two tokens: a small token with cos -1 and a huge token with cos +1: median over tokens != pooled
        geo = dict(lang=np.zeros(3, dtype=np.int16), sent=np.arange(3, dtype=np.int16), pos=np.ones(3, dtype=np.int16),
                   cos_r_e=torch.tensor([-1.0, -1.0, 1.0]), dot_re=torch.tensor([-1.0, -1.0, 100.0]),
                   n_dr=torch.tensor([1.0, 1.0, 10.0]), n_de=torch.tensor([1.0, 1.0, 10.0]))
        med = g.aggregate(geo, "cos_r_e", B=10, seed=0); pool = g.aggregate(geo, "cos_r_e_pool", B=10, seed=0)
        self.assertAlmostEqual(med["macro"], -1.0); self.assertGreater(pool["macro"], 0.9)

    def test_two_stage_bootstrap_deterministic_and_covers(self):
        geo, cos = self._geo()
        a = g.aggregate(geo, "cos_r_e", B=300, seed=2); b = g.aggregate(geo, "cos_r_e", B=300, seed=2); c = g.aggregate(geo, "cos_r_e", B=300, seed=3)
        self.assertEqual(a["ci"], b["ci"]); self.assertNotEqual(a["ci"], c["ci"])
        per = [np.median(cos[geo["lang"] == l]) for l in range(4)]
        self.assertAlmostEqual(a["macro"], float(np.median(per)), places=5)
        for l in range(4):
            self.assertAlmostEqual(a["per_language"][l], per[l], places=5)
        self.assertLessEqual(a["ci"][0], a["macro"]); self.assertGreaterEqual(a["ci"][1], a["macro"])
        self.assertGreater(a["ci"][1] - a["ci"][0], 0)                                # languages differ, so resampling them gives width

    def test_pooled_ratio_phi(self):
        geo = dict(lang=np.zeros(2, dtype=np.int16), sent=np.arange(2, dtype=np.int16), pos=np.ones(2, dtype=np.int16),
                   n_flip=torch.tensor([3.0, 0.0]), n_dr=torch.tensor([5.0, 5.0]))
        agg = g.aggregate(geo, "phi_flip_pool", B=5, seed=0)
        self.assertAlmostEqual(agg["macro"], 9.0 / 50.0, places=6)

    def test_decile_table(self):
        ref = np.arange(100.0); val = -ref
        t = g.by_decile(val, ref, n=10)
        self.assertEqual(len(t), 10); self.assertAlmostEqual(t[0]["median"], -4.5); self.assertEqual(t[0]["n"], 10)


if __name__ == "__main__":
    unittest.main()
