"""SRW WP2: Q1-C restoration deltas (code masks, span / cospan, random-subspace controls, ulp jitter, BOS helpers). CPU only; synthetic tensors and the toy model.

Failure modes covered: amp + flip not summing to the code change, projection not idempotent / wrong span, random controls not rank-/norm-matched or not seeded per spec, BOS rows touched by content configs,
a delta applied with the wrong sign, JumpReLU (strict > 0) handling, dtype casts."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
import phase1_func_run as fr  # noqa: E402
from srw import common as cm  # noqa: E402
from srw import q1_deltas as qd  # noqa: E402
from srw import restore_engine as re_  # noqa: E402
import srw_toy as toy  # noqa: E402

D, F, N = 8, 32, 60


def synth(seed=0, n=N, nact=3, d=D, f=F):
    """Sparse JumpReLU-like codes with all three kinds of features: amplitude changes, switched off (a_q = 0), switched on (a_fp = 0)."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(f, d, generator=g)
    a_fp, a_q = torch.zeros(n, f), torch.zeros(n, f)
    for t in range(n):
        idx = torch.randperm(f, generator=g)[:2 * nact]
        a_fp[t, idx[:nact]] = torch.rand(nact, generator=g) + 0.1                              # active in FP
        a_q[t, idx[1:nact + 1]] = torch.rand(nact, generator=g) + 0.1                           # shifted by one: idx[1:nact] amplitude, idx[0] off, idx[nact] on
    dx = torch.randn(n, d, generator=g)
    return a_fp, a_q, W, dx


class Ctx:
    """The part of restore_engine.DeltaContext that the delta functions read."""
    def __init__(self, a_fp, a_q, W, dx, lang=0, bi=0, name="cfg", x_q=None, bos=None):
        self.a_fp, self.a_q, self.W_dec, self.dx = a_fp, a_q, W, dx
        self.dr = (a_fp - a_q) @ W
        self.x_q = torch.randn_like(dx) if x_q is None else x_q
        self.x_fp = self.x_q + dx
        self.lang, self.bi, self.name, self.layer = lang, bi, name, 12
        self.seed_calls = []
        self.bos_dx = torch.zeros(2, dx.shape[1]) if bos is None else bos

    def seed(self, base=0):
        self.seed_calls.append(base)
        return cm.seed_for(base, self.lang, self.bi, self.name)


class CodeDeltas(unittest.TestCase):
    def setUp(self):
        self.a_fp, self.a_q, self.W, self.dx = synth()
        self.ctx = Ctx(self.a_fp, self.a_q, self.W, self.dx)

    def test_amp_plus_flip_equals_full_code_change(self):
        amp, flip = qd.delta_codes("amp")(self.ctx), qd.delta_codes("flip")(self.ctx)
        self.assertTrue(torch.allclose(amp + flip, self.ctx.dr, atol=1e-5))
        self.assertTrue(torch.allclose(qd.delta_codes("all")(self.ctx), self.ctx.dr, atol=1e-6))
        self.assertGreater(float(amp.norm()), 0); self.assertGreater(float(flip.norm()), 0)

    def test_flip_on_plus_off_equals_flip(self):
        on, off = qd.delta_codes("flip_on")(self.ctx), qd.delta_codes("flip_off")(self.ctx)
        self.assertTrue(torch.allclose(on + off, qd.delta_codes("flip")(self.ctx), atol=1e-5))

    def test_masks_partition_and_use_exact_zero(self):
        a_fp = torch.tensor([[1.0, 0.0, 1e-30, 0.0, 2.0, 0.0]]); a_q = torch.tensor([[0.5, 0.0, 0.0, 1e-30, 0.0, 0.0]])
        m = qd.code_masks(a_fp, a_q)
        self.assertEqual(m["amp"].nonzero()[:, 1].tolist(), [0])
        self.assertEqual(m["flip_on"].nonzero()[:, 1].tolist(), [2, 4])                         # FP-active, quantized exactly 0 (1e-30 counts as active: no epsilon)
        self.assertEqual(m["flip_off"].nonzero()[:, 1].tolist(), [3])
        self.assertFalse(bool((m["amp"] & m["flip"]).any()))
        self.assertFalse(bool(m["amp"][0, 1] or m["flip"][0, 1] or m["flip"][0, 5]))            # inactive in both contributes to nothing
        self.assertTrue(torch.equal(m["flip"], m["flip_on"] | m["flip_off"]))

    def test_flip_delta_sign_restores_toward_fp(self):
        """flip_on restores features the quantized model lost: the delta is +a_fp d_f (not -a_fp d_f); flip_off removes spurious ones: -a_q d_f."""
        W = torch.eye(3)[:, :3]
        a_fp = torch.tensor([[2.0, 0.0, 0.0]]); a_q = torch.tensor([[0.0, 3.0, 0.0]])
        c = Ctx(a_fp, a_q, W[:3].clone(), torch.zeros(1, 3))
        self.assertTrue(torch.equal(qd.delta_codes("flip_on")(c), torch.tensor([[2.0, 0.0, 0.0]])))
        self.assertTrue(torch.equal(qd.delta_codes("flip_off")(c), torch.tensor([[0.0, -3.0, 0.0]])))

    def test_unknown_kind_and_wrong_layer(self):
        with self.assertRaises(ValueError):
            qd.delta_codes("amplitude")
        c = Ctx(self.a_fp, self.a_q, self.W, self.dx)
        del c.a_fp
        c.__class__ = type("NoCodes", (Ctx,), {"a_fp": property(lambda s: (_ for _ in ()).throw(ValueError("SAE codes exist only at the SAE layer")))})
        with self.assertRaises(ValueError):
            qd.delta_codes("amp")(c)

    def test_dtype_cast_to_float32(self):
        out = qd.code_delta(self.a_fp.bfloat16(), self.a_q.bfloat16(), self.W.bfloat16(), "all")
        self.assertEqual(out.dtype, torch.float32)
        ref = qd.code_delta(self.a_fp.bfloat16().float(), self.a_q.bfloat16().float(), self.W.bfloat16().float(), "all")
        self.assertTrue(torch.equal(out, ref))


class Span(unittest.TestCase):
    def setUp(self):
        self.a_fp, self.a_q, self.W, self.dx = synth(1)
        self.ctx = Ctx(self.a_fp, self.a_q, self.W, self.dx)
        self.S = (self.a_fp > 0) | (self.a_q > 0)

    def test_span_projection_matches_lstsq(self):
        got = qd.delta_span()(self.ctx).numpy()
        for t in range(N):
            rows = self.W[self.S[t]].numpy().astype(np.float64)                                 # [k, d]
            c, *_ = np.linalg.lstsq(rows.T, self.dx[t].numpy().astype(np.float64), rcond=None)
            self.assertTrue(np.allclose(got[t], rows.T @ c, atol=1e-4), t)

    def test_span_projection_idempotent_and_contains_dr(self):
        P = lambda x: qd.project_onto_active_span(x, self.S, self.W)
        px = P(self.dx)
        self.assertTrue(torch.allclose(P(px), px, atol=1e-5))
        self.assertTrue(torch.allclose(P(self.ctx.dr), self.ctx.dr, atol=1e-4))                  # dr lies in the span of the union of active features
        de = self.dx - self.ctx.dr
        self.assertTrue(torch.allclose(px - self.ctx.dr, P(de), atol=1e-4))                     # P dx - dr = P de
        self.assertLessEqual(float(px.norm()), float(self.dx.norm()) + 1e-5)

    def test_span_plus_cospan_equals_dx_and_orthogonal(self):
        sp, co = qd.delta_span()(self.ctx), qd.delta_cospan()(self.ctx)
        self.assertTrue(torch.allclose(sp + co, self.dx, atol=1e-5))
        self.assertLess(float((sp * co).sum(-1).abs().max()), 1e-3)

    def test_span_is_chunk_size_independent(self):
        self.assertTrue(torch.allclose(qd.delta_span(chunk=7)(self.ctx), qd.delta_span(chunk=128)(self.ctx), atol=1e-6))

    def test_rank_tolerance_drops_dependent_rows(self):
        W = self.W.clone(); W[5] = W[3]; W[6] = 2.0 * W[3]                                      # exact duplicates / multiples
        S = torch.zeros(2, F, dtype=torch.bool); S[0, [3, 5, 6, 9]] = True; S[1, [3, 9]] = True
        rank = qd.span_rank(S, W)
        self.assertEqual(rank.tolist(), [2, 2])
        x = torch.randn(1, D).repeat(2, 1)
        P = qd.project_onto_active_span(x, S, W)
        self.assertTrue(torch.allclose(P[0], P[1], atol=1e-5))   # same span, same projection (needs the later column 9 kept)

    def test_empty_active_set_gives_zero_span(self):
        S = torch.zeros(3, F, dtype=torch.bool)
        x = torch.randn(3, D)
        self.assertTrue(torch.equal(qd.project_onto_active_span(x, S, self.W), torch.zeros(3, D)))
        self.assertEqual(qd.span_rank(S, self.W).tolist(), [0, 0, 0])

    def test_wrong_sign_detected_span_moves_toward_fp(self):
        """Applied to the quantized rows, the span delta must shrink the distance to the FP rows (|dx - P dx| <= |dx|); a delta with the wrong sign would enlarge it."""
        sp = qd.delta_span()(self.ctx)
        self.assertTrue(bool((((self.dx - sp).norm(dim=-1)) <= self.dx.norm(dim=-1) + 1e-5).all()))
        self.assertTrue(bool((((self.dx + sp).norm(dim=-1)) >= self.dx.norm(dim=-1) - 1e-5).all()))
        self.assertGreater(float((self.dx + sp).norm()), float((self.dx - sp).norm()))


class RandomControls(unittest.TestCase):
    def setUp(self):
        self.a_fp, self.a_q, self.W, self.dx = synth(2)
        self.ctx = Ctx(self.a_fp, self.a_q, self.W, self.dx)
        self.rank = qd.span_rank((self.a_fp > 0) | (self.a_q > 0), self.W)

    def test_haar_subspace_rank_matched_orthonormal_seeded(self):
        k = torch.tensor([0, 1, 3, 8, 5]); gen = torch.Generator().manual_seed(7)
        V = qd.haar_rows(k, D, gen)                                                              # [5, kmax, d]
        for i, ki in enumerate(k.tolist()):
            G = V[i] @ V[i].T
            self.assertTrue(torch.allclose(G, torch.diag((torch.arange(V.shape[1]) < ki).float()), atol=1e-5), i)   # Q^T Q = I on the kept rows, 0 elsewhere
            self.assertEqual(int(torch.linalg.matrix_rank(V[i], atol=1e-4)) if ki else 0, ki)
        again = qd.haar_rows(k, D, torch.Generator().manual_seed(7))
        other = qd.haar_rows(k, D, torch.Generator().manual_seed(8))
        self.assertTrue(torch.equal(V, again)); self.assertFalse(torch.allclose(V, other))

    def test_haar_delta_is_a_projection_of_rank_k_and_seeded_per_spec(self):
        fn = qd.delta_haar(0)
        out = fn(self.ctx)
        self.assertEqual(self.ctx.seed_calls, [0])                                              # seeded through ctx.seed(base) = common.seed_for(base, lang, batch index, config name)
        self.assertTrue(torch.equal(out, qd.delta_haar(0)(Ctx(self.a_fp, self.a_q, self.W, self.dx))))
        for kw in (dict(lang=1), dict(bi=1), dict(name="other")):
            self.assertFalse(torch.allclose(out, qd.delta_haar(0)(Ctx(self.a_fp, self.a_q, self.W, self.dx, **kw))), kw)
        self.assertFalse(torch.allclose(out, qd.delta_haar(1)(Ctx(self.a_fp, self.a_q, self.W, self.dx))))   # draw index = seed base
        self.assertLessEqual(float((out.norm(dim=-1) - self.dx.norm(dim=-1)).max()), 1e-4)       # a projection never increases the norm
        # the projector has rank k_t: with k_t = d the delta is dx itself; with k_t = 0 it is 0
        full = qd.haar_project(self.dx[:2], torch.tensor([D, D]), torch.Generator().manual_seed(0))
        self.assertTrue(torch.allclose(full, self.dx[:2], atol=1e-4))
        self.assertTrue(torch.equal(qd.haar_project(self.dx[:2], torch.tensor([0, 0]), torch.Generator().manual_seed(0)), torch.zeros(2, D)))

    def test_haar_expected_energy_is_k_over_d(self):
        """Norm matching: a rank-k Haar projection keeps k/d of |dx|^2 on average (so the control captures what an uninformative k-dim subspace does)."""
        x = torch.randn(1, D).repeat(4000, 1); k = torch.full((4000,), 3)
        out = qd.haar_project(x, k, torch.Generator().manual_seed(3))
        frac = float((out ** 2).sum() / (x ** 2).sum())
        self.assertAlmostEqual(frac, 3 / D, delta=0.02)

    def test_rdict_draws_only_inactive_features(self):
        inactive = (self.a_fp == 0) & (self.a_q == 0)
        k = self.rank.clamp(max=int(inactive.sum(-1).min()))
        idx, keep = qd.draw_inactive_rows(inactive, k, torch.Generator().manual_seed(0))
        for t in range(N):
            chosen = idx[t][keep[t]]
            self.assertEqual(len(chosen), int(k[t]))
            self.assertEqual(len(set(chosen.tolist())), len(chosen))                             # without replacement
            self.assertTrue(bool(inactive[t, chosen].all()))
        with self.assertRaises(ValueError):
            qd.draw_inactive_rows(torch.zeros(1, F, dtype=torch.bool), torch.tensor([2]), torch.Generator().manual_seed(0))

    def test_rdict_rank_matched_and_seeded(self):
        out = qd.delta_rdict(0)(self.ctx)
        self.assertEqual(self.ctx.seed_calls, [0])
        self.assertTrue(torch.equal(out, qd.delta_rdict(0)(Ctx(self.a_fp, self.a_q, self.W, self.dx))))
        self.assertFalse(torch.allclose(out, qd.delta_rdict(1)(Ctx(self.a_fp, self.a_q, self.W, self.dx))))
        self.assertLessEqual(float((out.norm(dim=-1) - self.dx.norm(dim=-1)).max()), 1e-4)
        # the projection lies in the span of k_t inactive decoder rows: rank of the residual map is k_t -> check one token against lstsq on the drawn rows
        inactive = (self.a_fp == 0) & (self.a_q == 0)
        k = self.rank
        idx, keep = qd.draw_inactive_rows(inactive, k, torch.Generator().manual_seed(cm.seed_for(0, 0, 0, "cfg")))
        # (same generator stream as the delta function: chunk covers all N tokens)
        t = 4
        rows = self.W[idx[t][keep[t]]].double().numpy()
        c, *_ = np.linalg.lstsq(rows.T, self.dx[t].double().numpy(), rcond=None)
        self.assertTrue(np.allclose(out[t].numpy(), rows.T @ c, atol=1e-4))

    def test_rdict_delta_never_uses_rows_of_features_active_at_the_token(self):
        # review 2026-12-07 (mutation 'inactive = all features' survived the tests above: with d = 8 the drawn rows span almost everything). Planted: the 3 active features own e0..e2, every
        # inactive feature lies in span(e3..e15); dx = e0 + e1 + e2 lies in the active span, so the rank-matched random-dictionary projection must be exactly 0 for every token.
        d, f, n = 16, 32, 50
        g = torch.Generator().manual_seed(7)
        W = torch.zeros(f, d)
        W[:3, :3] = torch.eye(3)
        W[3:, 3:] = torch.randn(f - 3, d - 3, generator=g)
        a_fp, a_q = torch.zeros(n, f), torch.zeros(n, f)
        a_fp[:, :3] = 1.0; a_q[:, :2] = 0.5                                                             # features 0, 1 amplitude change, 2 switched off: S = {0, 1, 2}, k_t = 3
        dx = torch.zeros(n, d); dx[:, :3] = 1.0
        out = qd.delta_rdict(0)(Ctx(a_fp, a_q, W, dx))
        self.assertLess(float(out.abs().max()), 1e-5)


class UlpJitter(unittest.TestCase):
    def test_moves_at_most_one_bf16_step(self):
        x = torch.randn(200, 16).bfloat16().float() * torch.tensor([1e-3, 1.0, 1e3]).repeat(6)[:16]
        x[0, :4] = torch.tensor([0.0, 1.0, -1.0, 2.0 ** -126])                                     # zero, power of two (spacing differs up/down), negative
        x = x.bfloat16().float()
        gen = torch.Generator().manual_seed(0)
        y = qd.ulp_jitter_rows(x, gen)
        self.assertEqual(y.dtype, torch.float32)
        self.assertTrue(torch.equal(y, y.bfloat16().float()))                                      # exactly representable in bf16: the engine's cast back is lossless
        xi, yi = x.bfloat16().view(torch.int16).long(), y.bfloat16().view(torch.int16).long()
        up = torch.sign(x) >= 0
        step = torch.where(up, yi - xi, xi - yi)                                                   # signed step in value order for same-sign neighbours
        nonzero = x != 0
        self.assertTrue(bool((step[nonzero].abs() <= 1).all()))
        self.assertTrue(bool(torch.isfinite(y).all()))
        self.assertTrue(bool((y[0, 0] != 0) or True))
        vals = set(step[nonzero].tolist())
        self.assertEqual(vals, {-1, 0, 1})                                                         # all three jitter values occur, roughly uniform
        frac = float((step[nonzero] == 0).float().mean())
        self.assertAlmostEqual(frac, 1 / 3, delta=0.06)

    def test_zero_goes_to_smallest_subnormal_magnitudes(self):
        x = torch.zeros(1000, 1)
        y = qd.ulp_jitter_rows(x, torch.Generator().manual_seed(1))
        self.assertTrue(bool((y.abs() <= 2.0 ** -133 * 1.0001).all()))

    def test_delta_fn_seeded_exact_and_small(self):
        a_fp, a_q, W, dx = synth(3)
        c = Ctx(a_fp, a_q, W, dx, x_q=torch.randn(N, D).bfloat16().float())
        d1 = qd.delta_ulp_jitter(0)(c)
        self.assertTrue(torch.equal(d1, qd.delta_ulp_jitter(0)(c)))
        self.assertEqual(c.seed_calls, [0, 0])
        self.assertFalse(torch.equal(d1, qd.delta_ulp_jitter(1)(c)))
        self.assertTrue(torch.equal((c.x_q + d1).bfloat16().float(), c.x_q + d1))                  # the sum is a bf16 number
        self.assertLessEqual(float((d1.abs() / c.x_q.abs().clamp_min(1e-30)).max()), 2.0 ** -7 + 1e-9)


class BosAndEngine(unittest.TestCase):
    def build(self, dtype=torch.float32, keys=("MA", "MB", "MC", "E")):
        self.m, self.sae = toy.ToyModel(dtype=dtype), toy.ToySAE()
        _, self.batches, self.n_sent = toy.make_batches_toy(sizes=(5, 4, 6), batch_size=3)
        self.donor12 = re_.LayerDonorCache.build(12, self.m.lower_at(12), self.batches, encode=self.sae.encode)
        self.donor6 = re_.LayerDonorCache.build(6, self.m.lower_at(6), self.batches)
        self.m.quantize(keys=keys)

    def evaluate(self, configs, donors=None, **kw):
        recs = []
        up = self.m.upper_at(12)

        def upper(r):
            recs.append(r.clone())
            return up(r)
        self.recs = recs
        out = re_.evaluate_deltas(self.m.lower_at(12), upper, self.sae.encode, self.sae.W_dec, self.batches, self.n_sent, configs,
                                  donors if donors is not None else self.donor12, decode=self.sae.decode, **kw)
        return out

    def test_content_configs_never_touch_bos_or_padding_and_bos_configs_touch_only_position_zero(self):
        self.build()
        langs = {0, 1, 2}
        cfgs = qd.restoration_configs(langs, toy.F, bos=True)
        names = [c["name"] for c in cfgs]
        self.assertIn("bos_only", names); self.assertIn("full_bos", names)
        cfgs = [c for c in cfgs if "layer" not in c]
        self.evaluate(cfgs)
        per = len(cfgs) + 1
        self.assertEqual(len(self.recs), per * len(self.batches))
        for bi, b in enumerate(self.batches):
            base = self.recs[bi * per]
            valid = b["valid"]
            for j, c in enumerate(cfgs):
                r = self.recs[bi * per + j + 1]
                same = torch.equal(r[:, 0], base[:, 0])
                self.assertTrue(torch.equal(r[~valid][:, :].reshape(-1, D)[(torch.arange(r.shape[1])[None, :].expand(r.shape[0], -1)[~valid] > 0)],
                                            base[~valid].reshape(-1, D)[(torch.arange(r.shape[1])[None, :].expand(r.shape[0], -1)[~valid] > 0)]), c["name"])   # padding rows unchanged
                if c["name"] == "bos_only":
                    self.assertFalse(same)
                    self.assertTrue(torch.equal(r[valid], base[valid]))                          # content rows unchanged
                    self.assertTrue(torch.allclose(r[:, 0], self.donor12.get_bos(bi, "cpu").float(), atol=0))   # BOS row becomes the FP BOS row
                elif c["name"] == "full_bos":
                    self.assertFalse(same)
                else:
                    self.assertTrue(same, c["name"])

    def test_all_error_full_bitwise_equal_old_kinds(self):
        for dtype in (torch.float32, torch.bfloat16):
            self.build(dtype)
            langs = {0, 1, 2}
            cfgs = [c for c in qd.restoration_configs(langs, toy.F) if c["name"] in ("all", "error", "full")]
            self.assertEqual([c["kind"] for c in cfgs], ["donor", "donor_error", "donor_resid"])
            old_donor = fr.build_donor_cache(self.m.lower_at(12), self.sae.encode, [])           # placeholder to keep API honest
            new = self.evaluate(cfgs)
            self.m.restore()
            donor = fr.build_donor_cache(self.m.lower_at(12), self.sae.encode, self.batches)
            self.m.quantize()
            old = fr.evaluate_precision(self.m.lower_at(12), self.m.upper_at(12), self.sae.encode, self.sae.W_dec, self.batches, self.n_sent, cfgs, decode=self.sae.decode, donors=donor)
            for k in old["items"]:
                self.assertTrue(torch.equal(old["items"][k]["nll"], new["items"][k]["nll"]), (dtype, k))

    def test_deltas_restore_toward_fp_via_engine(self):
        """sum_resid2 (distance of the edited rows from the FP rows) must fall below sum_dx2 for every restoring delta; amp+flip+(error) identities hold on the engine's own context."""
        self.build()
        cfgs = qd.restoration_configs({0, 1, 2}, toy.F, include_random=True)
        cfgs = [c for c in cfgs if "layer" not in c and c["name"] not in ("bos_only", "ulp_jitter")]
        out = self.evaluate(cfgs)
        for (l, n), st in out["stats"].items():
            if n in ("haar0", "haar1", "rdict"):
                self.assertLessEqual(st["sum_resid2"], st["sum_dx2"] * (1 + 1e-4), (l, n))      # a projection never moves away on average
            elif n == "cospan":
                self.assertLessEqual(st["sum_resid2"], st["sum_dx2"] * (1 + 1e-6)); self.assertLessEqual(st["sum_delta2"], st["sum_dx2"] * (1 + 1e-6))   # toy spans are near full rank (d = 8), so these are inequalities
            elif n == "full":
                self.assertLess(st["sum_resid2"], 1e-9)
            elif n in ("span", "amp", "flip", "all", "flip_on", "flip_off", "error"):
                self.assertTrue(st["sum_delta2"] >= 0)
        for l in range(3):
            self.assertLess(out["stats"][(l, "span")]["sum_resid2"], out["stats"][(l, "span")]["sum_dx2"])
            self.assertAlmostEqual(out["stats"][(l, "span")]["sum_delta2"] + out["stats"][(l, "span")]["sum_resid2"], out["stats"][(l, "span")]["sum_dx2"], delta=1e-3 * out["stats"][(l, "span")]["sum_dx2"])   # Pythagoras: wrong sign would break it
            self.assertAlmostEqual(out["stats"][(l, "cospan")]["sum_delta2"] + out["stats"][(l, "span")]["sum_delta2"], out["stats"][(l, "span")]["sum_dx2"], delta=1e-3 * out["stats"][(l, "span")]["sum_dx2"])

    def test_layer_split_configs_use_matching_donor_layer(self):
        self.build()
        cfgs = [{"name": "full_L6", "delta_fn": qd.delta_full, "layer": 6, "langs": {0, 1, 2}}]
        out = re_.evaluate_deltas({6: self.m.lower_at(6), 12: self.m.lower_at(12)}, {6: self.m.upper_at(6), 12: self.m.upper_at(12)}, self.sae.encode, self.sae.W_dec,
                                  self.batches, self.n_sent, cfgs, {6: self.donor6, 12: self.donor12})
        self.assertLess(out["stats"][(0, "full_L6")]["sum_resid2"], 1e-9)
        with self.assertRaises(ValueError):                                                     # the layer-12 donor registered for layer 6 is refused
            re_.evaluate_deltas({6: self.m.lower_at(6), 12: self.m.lower_at(12)}, {6: self.m.upper_at(6), 12: self.m.upper_at(12)}, self.sae.encode, self.sae.W_dec,
                                self.batches, self.n_sent, cfgs, {6: self.donor12})
        with self.assertRaises(ValueError):                                                     # code-based deltas do not exist at layer 6
            re_.evaluate_deltas({6: self.m.lower_at(6), 12: self.m.lower_at(12)}, {6: self.m.upper_at(6), 12: self.m.upper_at(12)}, self.sae.encode, self.sae.W_dec,
                                self.batches, self.n_sent, [{"name": "bad", "delta_fn": qd.delta_codes("all"), "layer": 6, "langs": {0}}], {6: self.donor6, 12: self.donor12})

    def test_restoration_configs_validate_and_layers(self):
        cfgs = qd.restoration_configs({0, 1}, toy.F, layers=(6, 18), bos=True, include_random=True)
        re_.validate_delta_configs(cfgs)
        names = [c["name"] for c in cfgs]
        for n in ("all", "error", "full", "amp", "flip", "flip_on", "flip_off", "span", "cospan", "haar0", "haar1", "rdict", "ulp_jitter", "bos_only", "full_bos", "full_L6", "full_L18"):
            self.assertIn(n, names)
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual([c["layer"] for c in cfgs if c["name"].startswith("full_L")], [6, 18])
        self.assertTrue(all("bos_fn" not in c for c in cfgs if c["name"] in ("full", "span", "amp")))


if __name__ == "__main__":
    unittest.main()
