"""SRW WP6 (Q2 fit part): delta functions for the restoration engine. Predictive deltas must use x_q only; oracle projections must be exact projections; per-language dispatch must never use another language's fit;
through the engine: valid rows only (BOS/padding untouched), bf16 round trip, and the sign (a fitted mean shift must move the quantized rows TOWARD the FP rows)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
from srw import q2_deltas as qd  # noqa: E402
from srw import q2_fit as qf  # noqa: E402
from srw import restore_engine as re_  # noqa: E402
import srw_toy as toy  # noqa: E402

D = toy.D


class Ctx:
    """Minimal DeltaContext stand-in. Accessing an attribute not provided raises (a predictive delta must not touch FP quantities)."""
    def __init__(self, x_q=None, dx=None, lang=0, device="cpu"):
        self.lang, self.device = lang, device
        self._d = {"x_q": x_q, "dx": dx}

    def __getattr__(self, k):
        if k.startswith("_") or self._d.get(k) is None:
            raise AssertionError(f"delta touched ctx.{k}")
        return self._d[k]


def affine(seed=0, k=2):
    g = np.random.default_rng(seed)
    U = np.linalg.qr(g.standard_normal((D, k)))[0]
    return qf.Affine(m=g.standard_normal(D), mu=g.standard_normal(D), U=U, W=g.standard_normal((k, D)))


class AffineDelta(unittest.TestCase):
    def test_matches_numpy_and_uses_only_x_q(self):
        a = affine()
        x = torch.randn(9, D)
        out = qd.affine_delta_fn(a)(Ctx(x_q=x))
        self.assertEqual(out.dtype, torch.float32)
        np.testing.assert_allclose(out.numpy(), a.apply(x.double().numpy()), atol=1e-5)

    def test_dense_and_mean_variants(self):
        g = np.random.default_rng(0)
        x = torch.randn(5, D)
        A = qf.Affine(m=g.standard_normal(D), mu=g.standard_normal(D), A=g.standard_normal((D, D)))
        np.testing.assert_allclose(qd.affine_delta_fn(A)(Ctx(x_q=x)).numpy(), A.apply(x.double().numpy()), atol=1e-4)
        M = qf.Affine(m=g.standard_normal(D), mu=g.standard_normal(D))
        out = qd.affine_delta_fn(M)(Ctx(x_q=x)).numpy()
        np.testing.assert_allclose(out, np.tile(M.mu, (5, 1)), atol=1e-6)


class ProjectionDelta(unittest.TestCase):
    def test_fixed_subspace_delta_is_projection(self):
        g = np.random.default_rng(0)
        Q = g.standard_normal((D, 3)) * np.array([1.0, 10.0, 0.1])                       # NOT orthonormal on purpose
        f = qd.projection_delta_fn(Q)
        dx = torch.randn(11, D)
        p = f(Ctx(dx=dx))
        p2 = f(Ctx(dx=p))
        torch.testing.assert_close(p2, p, atol=1e-5, rtol=1e-5)                          # idempotent
        Qo = np.linalg.qr(Q)[0]
        np.testing.assert_allclose(p.numpy(), dx.numpy() @ Qo @ Qo.T, atol=1e-5)
        resid = (dx - p).numpy()
        np.testing.assert_allclose(resid @ Qo, 0, atol=1e-5)                              # residual orthogonal to the subspace
        self.assertLessEqual(float((p ** 2).sum()), float((dx ** 2).sum()) + 1e-4)

    def test_full_basis_gives_dx(self):
        dx = torch.randn(4, D)
        torch.testing.assert_close(qd.projection_delta_fn(np.eye(D))(Ctx(dx=dx)), dx, atol=1e-5, rtol=1e-5)


class PerLanguage(unittest.TestCase):
    def test_uses_own_fit_and_refuses_unknown(self):
        f0, f1 = qd.affine_delta_fn(affine(0)), qd.affine_delta_fn(affine(1))
        f = qd.per_language_delta_fn({0: f0, 1: f1})
        x = torch.randn(3, D)
        torch.testing.assert_close(f(Ctx(x_q=x, lang=1)), f1(Ctx(x_q=x)))
        self.assertGreater(float((f(Ctx(x_q=x, lang=0)) - f(Ctx(x_q=x, lang=1))).abs().max()), 0.1)
        with self.assertRaises(KeyError):
            f(Ctx(x_q=x, lang=2))


class ThroughEngine(unittest.TestCase):
    def _setup(self, dtype):
        m, sae = toy.ToyModel(dtype=dtype), toy.ToySAE()
        data, batches, n_sent = toy.make_batches_toy(sizes=(8, 7, 9), batch_size=3)
        lower, upper = m.lower_at(12), m.upper_at(12)
        donor = re_.LayerDonorCache.build(12, lower, batches, encode=sae.encode)
        m.quantize()
        return m, sae, batches, n_sent, donor, m.lower_at(12), m.upper_at(12)

    def _rows(self, batches, donor, lower):
        out = {}
        for bi, b in enumerate(batches):
            xq = lower(b["tokens"])[b["valid"]].float().numpy()
            xf = donor.get_x(bi, "cpu").float().numpy()
            sent = b["sent"][:, None].expand_as(b["valid"])[b["valid"]].numpy()
            bos = (b["tokens"][b["valid"]] == toy.BOS).numpy()
            out.setdefault(b["lang"], []).append((sent, xq, xf, bos))
        return out

    def _run(self, dtype):
        m, sae, batches, n_sent, donor, lower, upper = self._setup(dtype)
        rows = self._rows(batches, donor, lower)
        s = qf.Stats(D, [0, 1, 2])
        for lang, parts in rows.items():
            for sent, xq, xf, bos in parts:
                s.add_rows(lang, "dev", sent, xq, xf, bos)                                  # in-sample fit on the toy rows (this test checks mechanics and sign, not generalisation)
        fit = qf.fit_all(s, ranks=(1, 2))
        cfgs = qd.build_configs(fit, qf.oracle_subspaces(s, 2), {0: 0, 1: 1, 2: 2}, ranks=(1, 2), randsub_seeds={2: 0}, d=D)
        res = re_.evaluate_deltas(lower, upper, sae.encode, sae.W_dec, batches, n_sent, cfgs, donor, decode=sae.decode)
        return res, cfgs

    def test_valid_rows_only_and_sign_float32(self):
        res, cfgs = self._run(torch.float32)
        self.assertEqual({c["name"] for c in cfgs}, {"mean_global", "mean_lang", "ridge_global", "ridge_lang", "rrr_global_k1", "rrr_lang_k1", "oracle_global_k1", "oracle_lang_k1", "rrr_global_k2", "rrr_lang_k2", "oracle_global_k2", "oracle_lang_k2", "randsub_k2"})
        for l in range(3):
            st, base = res["stats"][(l, "mean_lang")], res["stats"][(l, "mean_lang")]["sum_dx2"]
            self.assertEqual(st["bos_rows"], 0)
            self.assertEqual(st["sum_bos_delta2"], 0.0)                                      # BOS never edited
            self.assertLess(st["sum_resid2"], base)                                          # in-sample mean shift moves rows TOWARD the FP rows (wrong sign would increase it)
            self.assertLess(res["stats"][(l, "oracle_lang_k2")]["sum_resid2"], res["stats"][(l, "oracle_lang_k1")]["sum_resid2"] + 1e-9)
            self.assertLess(res["stats"][(l, "oracle_lang_k1")]["sum_resid2"], base)
            for nm in ("rrr_lang_k2", "ridge_lang"):
                self.assertLess(res["stats"][(l, nm)]["sum_resid2"], base)
            self.assertTrue(np.isfinite(res["items"][(l, "ridge_lang")]["nll"].numpy()).all())

    def test_bf16_round_trip_runs_and_bos_untouched(self):
        res, _ = self._run(torch.bfloat16)
        for l in range(3):
            st = res["stats"][(l, "rrr_lang_k2")]
            self.assertEqual(st["bos_rows"], 0)
            self.assertEqual(st["sum_bos_delta2"], 0.0)
            self.assertGreater(st["sum_delta2"], 0.0)


if __name__ == "__main__":
    unittest.main()
