"""SRW WP6 (Q2 fit part): statistics, CV, ridge, reduced-rank regression, oracle subspaces, spans, principal angles. Synthetic data only (numpy, float64).

Each test targets one way the fit could silently be wrong: leakage of devtest, BOS rows, a flipped sign of the target, CV that peeks, a rank-k map that is not rank k, per-language fits that read other languages, centring/intercept errors, float32 accumulation, planted structure not recovered, structure invented from noise."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from srw import q2_fit as qf  # noqa: E402

D = 12


def make_rows(rng, n_sent, rows_per=6, B=None, b=None, noise=0.1, z_offset=0.0, id0=0, scale_z=1.0):
    """x_q rows z, x_fp = z + y with y = B (z - z_off) + b + noise. Returns (ids per row, z, x_fp)."""
    ids = np.repeat(np.arange(id0, id0 + n_sent), rows_per)
    z = z_offset + scale_z * rng.standard_normal((len(ids), D))
    y = noise * rng.standard_normal((len(ids), D))
    if B is not None:
        y = y + (z - z_offset) @ B.T
    if b is not None:
        y = y + b
    return ids, z, z + y


def add(stats, lang, ids, z, xfp, split="dev"):
    stats.add_rows(lang, split, ids, z, xfp, np.zeros(len(ids), dtype=bool))


def planted(rank, seed=0, gain=1.5):
    g = np.random.default_rng(seed)
    U = np.linalg.qr(g.standard_normal((D, rank)))[0]
    V = np.linalg.qr(g.standard_normal((D, rank)))[0]
    return gain * U @ V.T, U


def eval_mse(aff, z, y):
    return float(np.mean(np.sum((y - aff.apply(z)) ** 2, axis=1)))


class Folds(unittest.TestCase):
    def test_folds_by_sentence_id_shared_across_languages(self):
        rng = np.random.default_rng(0)
        s = qf.Stats(D, ["aaa", "bbb"])
        for lang in ("aaa", "bbb"):
            add(s, lang, *make_rows(rng, 60))
        for f in range(5):                                    # every language has rows in the same sentence folds, with the same per-fold sentence counts
            self.assertEqual(s.n("aaa", f), s.n("bbb", f))
        ids = np.arange(2000)
        counts = np.bincount([qf.fold_of(i) for i in ids], minlength=5)
        self.assertTrue((counts > 300).all(), counts)         # roughly uniform
        self.assertEqual(qf.fold_of(17), qf.fold_of(np.int64(17)))

    def test_all_rows_of_a_sentence_land_in_one_fold(self):
        s = qf.Stats(D, ["aaa"])
        rng = np.random.default_rng(1)
        ids, z, xf = make_rows(rng, 40, rows_per=7)
        add(s, "aaa", ids, z, xf)
        for f in range(5):
            self.assertEqual(s.n("aaa", f) % 7, 0)


class Guards(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.s = qf.Stats(D, ["aaa", "bbb"])
        self.rows = make_rows(self.rng, 5)

    def test_fit_refuses_eval_split(self):
        ids, z, xf = self.rows
        with self.assertRaises(qf.FitLeakageError):
            add(self.s, "aaa", ids, z, xf, split="devtest")

    def test_fit_refuses_bos_rows(self):
        ids, z, xf = self.rows
        bos = np.zeros(len(ids), dtype=bool); bos[0] = True
        with self.assertRaises(ValueError):
            self.s.add_rows("aaa", "dev", ids, z, xf, bos)
        with self.assertRaises(ValueError):                    # not stating is_bos is also refused
            self.s.add_rows("aaa", "dev", ids, z, xf, None)

    def test_disjointness_gate_raises_on_shared_sentence(self):
        qf.check_fit_eval_disjoint({"aaa": ["x y", "z"]}, {"aaa": ["q", "w"]})
        with self.assertRaises(qf.FitLeakageError):
            qf.check_fit_eval_disjoint({"aaa": ["x  y", "z"]}, {"aaa": ["q", "x y"]})        # whitespace-normalised equality

    def test_shape_and_finite_checks(self):
        ids, z, xf = self.rows
        with self.assertRaises(ValueError):
            add(self.s, "aaa", ids, z[:, :5], xf[:, :5])
        bad = xf.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            add(self.s, "aaa", ids, z, bad)


class Target(unittest.TestCase):
    def test_target_is_fp_minus_quantized(self):
        rng = np.random.default_rng(0)
        b = np.arange(D, dtype=float) / 3.0 + 1.0
        s = qf.Stats(D, ["aaa"])
        ids, z, xf = make_rows(rng, 60, b=b, noise=0.01)
        add(s, "aaa", ids, z, xf)
        mu = qf.fit_language(s, "aaa").models["mean"].mu
        np.testing.assert_allclose(mu, (xf - z).mean(0), atol=1e-12)
        self.assertGreater(float(mu @ b), 0)                   # positive sign: adding mu moves x_q toward x_fp
        self.assertLess(np.mean(np.sum((xf - (z + mu)) ** 2, 1)), np.mean(np.sum((xf - z) ** 2, 1)) * 0.01)


class Accumulation(unittest.TestCase):
    def _ref(self, z, xf):
        y = xf - z
        n = len(z)
        return dict(n=n, mz=z.mean(0), my=y.mean(0), czz=np.cov(z.T, bias=True), cyz=((y - y.mean(0)).T @ (z - z.mean(0))) / n)

    def _check(self, z, xf, ids, rtol):
        s = qf.Stats(D, ["aaa"])
        # two chunks: accumulation must not depend on the chunking
        h = len(ids) // 2
        add(s, "aaa", ids[:h], z[:h], xf[:h]); add(s, "aaa", ids[h:], z[h:], xf[h:])
        m = s.lang_moments("aaa")
        zz, xx = qf.to64(z), qf.to64(xf)
        r = self._ref(zz, xx)
        self.assertEqual(int(m.n), r["n"])
        np.testing.assert_allclose(m.mean_z(), r["mz"], rtol=rtol, atol=1e-12 * np.abs(r["mz"]).max())
        np.testing.assert_allclose(m.mean_y(), r["my"], rtol=rtol, atol=1e-9)
        np.testing.assert_allclose(m.czz(), r["czz"], rtol=rtol, atol=1e-9)
        np.testing.assert_allclose(m.cyz(), r["cyz"], rtol=rtol, atol=1e-9)

    def test_float32_input_large_offset_accumulates_in_float64(self):
        rng = np.random.default_rng(0)
        ids = np.repeat(np.arange(4000), 20)
        z = (1e4 + 0.5 * rng.standard_normal((len(ids), D))).astype(np.float32)           # float32 sum of squares would lose everything here
        xf = (z + 0.1 * rng.standard_normal(z.shape)).astype(np.float32)
        self._check(z, xf, ids, 1e-8)

    def test_bf16_torch_input(self):
        rng = np.random.default_rng(1)
        ids = np.repeat(np.arange(300), 10)
        z = torch.tensor(300 + rng.standard_normal((len(ids), D)), dtype=torch.bfloat16)
        xf = torch.tensor(300 + rng.standard_normal((len(ids), D)), dtype=torch.bfloat16)
        self._check(z, xf, ids, 1e-9)

    def test_uncentred_S_in_original_coordinates(self):
        rng = np.random.default_rng(2)
        ids, z, xf = make_rows(rng, 50, b=np.full(D, 7.0), z_offset=100.0)
        s = qf.Stats(D, ["aaa"])
        add(s, "aaa", ids, z, xf)
        y = xf - z
        np.testing.assert_allclose(s.lang_S("aaa"), y.T @ y / len(y), rtol=1e-10)


class Intercept(unittest.TestCase):
    def test_intercept_not_penalised_and_centring(self):
        rng = np.random.default_rng(0)
        B, _ = planted(2)
        b = 5.0 * np.ones(D)
        ids, z, xf = make_rows(rng, 80, B=B, b=b, z_offset=40.0, noise=0.05)
        s = qf.Stats(D, ["aaa"])
        add(s, "aaa", ids, z, xf)
        ms = qf.fit_language(s, "aaa")
        np.testing.assert_allclose(ms.models["ridge"].apply(z).mean(0), (xf - z).mean(0), atol=1e-9)      # fitted values have the right mean at any ridge strength
        # forcing a huge ridge must shrink the slope to 0 but leave the intercept (mean shift) intact
        m = s.lang_moments("aaa")
        A = qf.RidgeSolver(m.czz(), m.cyz()).B(1e12)
        self.assertLess(np.abs(A).max(), 1e-8)
        aff = qf.Affine(m=m.mean_z(), mu=m.mean_y(), A=A)
        np.testing.assert_allclose(aff.apply(z).mean(0), (xf - z).mean(0), atol=1e-8)
        # prediction at the training mean z is the mean target
        np.testing.assert_allclose(ms.models["ridge"].apply(m.mean_z()[None])[0], m.mean_y(), atol=1e-9)


class Balance(unittest.TestCase):
    def test_global_is_language_balanced_not_token_weighted(self):
        rng = np.random.default_rng(0)
        small = make_rows(rng, 20, b=np.full(D, 1.0), z_offset=0.0)
        big = make_rows(rng, 200, b=np.full(D, 9.0), z_offset=3.0)
        s = qf.Stats(D, ["aaa", "bbb"])
        add(s, "aaa", *small); add(s, "bbb", *big)
        g = qf.fit_global(s).models["mean"]
        np.testing.assert_allclose(g.mu, 0.5 * (s.lang_moments("aaa").mean_y() + s.lang_moments("bbb").mean_y()), atol=1e-12)
        np.testing.assert_allclose(g.m, 0.5 * (s.lang_moments("aaa").mean_z() + s.lang_moments("bbb").mean_z()), atol=1e-12)
        pooled_mu = np.concatenate([small[2] - small[1], big[2] - big[1]]).mean(0)
        self.assertGreater(np.abs(g.mu - pooled_mu).max(), 1.0)          # a token-weighted mean would be near 9, the balanced one near 5

    def test_mixture_covariance_equals_pooling_after_equalising_sizes(self):
        rng = np.random.default_rng(1)
        a = make_rows(rng, 30, b=np.full(D, 1.0), z_offset=0.0)
        bb = make_rows(rng, 90, b=np.full(D, 4.0), z_offset=2.0, scale_z=2.0)
        s = qf.Stats(D, ["aaa", "bbb"])
        add(s, "aaa", *a); add(s, "bbb", *bb)
        mixm = qf._balanced_train([s.lang_moments("aaa"), s.lang_moments("bbb")])
        # pooled single-language population: a repeated 3x (equal token counts)
        p = qf.Stats(D, ["p"])
        for r in range(3):
            add(p, "p", a[0] + 10000 * r, a[1], a[2])
        add(p, "p", *bb)
        pm = p.lang_moments("p")
        np.testing.assert_allclose(mixm.czz(), pm.czz(), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(mixm.cyz(), pm.cyz(), rtol=1e-9, atol=1e-9)


class RankAndRecovery(unittest.TestCase):
    def _fit(self, B, n=300, noise=0.2, seed=0, **kw):
        rng = np.random.default_rng(seed)
        s = qf.Stats(D, ["aaa"])
        add(s, "aaa", *make_rows(rng, n, B=B, noise=noise, **kw))
        return qf.fit_language(s, "aaa", ranks=(1, 2, 3, 8))

    def test_rrr_recovers_planted_rank2_map(self):
        B, U = planted(2)
        ms = self._fit(B)
        te = make_rows(np.random.default_rng(99), 200, B=B, noise=0.2, id0=10_000)
        y = te[2] - te[1]
        e = {k: eval_mse(ms.models[k], te[1], y) for k in ("mean", "rrr_k1", "rrr_k2", "rrr_k8", "ridge")}
        self.assertLess(e["rrr_k2"], 0.6 * e["rrr_k1"])                       # rank 1 does not capture a rank-2 map
        self.assertLess(e["rrr_k2"], 0.2 * e["mean"])
        self.assertLessEqual(e["rrr_k8"], e["rrr_k2"] * 1.01 + 1e-3)           # ... and rank 8 adds nothing on held-out data (it may only add noise)
        self.assertGreater(e["rrr_k8"], e["rrr_k2"] * 0.97)
        self.assertGreater(qf.subspace_overlap(ms.models["rrr_k2"].U, U), 0.98)
        np.testing.assert_allclose(ms.models["rrr_k2"].matrix(), B, atol=0.1)

    def test_rank_k_is_exactly_rank_k(self):
        g = np.random.default_rng(3)
        B = g.standard_normal((D, D))                                            # full-rank truth: every rank k is a genuine truncation
        ms = self._fit(B, n=400, noise=0.1)
        for k in (1, 2, 3, 8):
            a = ms.models[f"rrr_k{k}"]
            self.assertEqual(np.linalg.matrix_rank(a.matrix(), tol=1e-8), k)
            self.assertEqual(a.U.shape, (D, k)); self.assertEqual(a.W.shape, (k, D))
            np.testing.assert_allclose(a.U.T @ a.U, np.eye(k), atol=1e-10)
        self.assertGreater(np.linalg.matrix_rank(ms.models["ridge"].matrix(), tol=1e-8), 8)

    def test_near_singular_czz_is_finite(self):
        rng = np.random.default_rng(0)
        basis = np.linalg.qr(rng.standard_normal((D, 3)))[0]
        ids = np.repeat(np.arange(100), 6)
        z = rng.standard_normal((len(ids), 3)) @ basis.T                          # z lives in a 3-dim subspace: C_zz has 9 zero eigenvalues
        xf = z + z @ rng.standard_normal((D, D)) * 0.1 + 0.01 * rng.standard_normal(z.shape)
        s = qf.Stats(D, ["aaa"])
        add(s, "aaa", ids, z, xf)
        ms = qf.fit_language(s, "aaa", ranks=(1, 2, 8))
        for a in ms.models.values():
            self.assertTrue(np.isfinite(a.matrix()).all() and np.isfinite(a.mu).all())


class CrossValidation(unittest.TestCase):
    def _stats(self, noise, n=40, seed=0, B=None):
        rng = np.random.default_rng(seed)
        s = qf.Stats(D, ["aaa"])
        rows = make_rows(rng, n, B=B, noise=noise, rows_per=3)
        add(s, "aaa", *rows)
        return s, rows

    def test_cv_error_is_held_out_error_by_brute_force(self):
        B, _ = planted(3)
        s, (ids, z, xf) = self._stats(0.5, B=B)
        ms = qf.fit_language(s, "aaa")
        y = xf - z
        folds = np.array([qf.fold_of(i) for i in ids])
        for row in ms.cv:
            tot = 0.0
            for f in range(5):
                tr, te = folds != f, folds == f
                if not te.any():
                    continue
                mz, my = z[tr].mean(0), y[tr].mean(0)
                Czz = np.cov(z[tr].T, bias=True); Cyz = ((y[tr] - my).T @ (z[tr] - mz)) / tr.sum()
                lam = row["c"] * np.trace(Czz) / D
                Bf = Cyz @ np.linalg.inv(Czz + lam * np.eye(D))
                err = np.sum((y[te] - my - (z[te] - mz) @ Bf.T) ** 2, axis=1).sum()
                tot += err / len(z)
            self.assertAlmostEqual(row["cv_mse"], tot, delta=1e-8 * max(1, abs(tot)), msg=row["c"])
        self.assertEqual(ms.c, min(ms.cv, key=lambda r: r["cv_mse"])["c"])

    def test_lambda_chosen_on_fit_folds_only_and_independent_of_eval_data(self):
        B, _ = planted(2)
        s, _ = self._stats(0.3, B=B)
        c1 = qf.fit_language(s, "aaa").c
        # evaluation data never enters: fitting again after generating arbitrary devtest-like rows elsewhere changes nothing
        _ = make_rows(np.random.default_rng(5), 500, B=-B, noise=0.0, id0=50_000)
        self.assertEqual(qf.fit_language(s, "aaa").c, c1)
        # a noisy small-n problem needs a stronger ridge than a clean one
        noisy, _ = self._stats(3.0, n=15, seed=1)
        clean, _ = self._stats(0.01, n=400, seed=1, B=B)
        self.assertGreater(qf.fit_language(noisy, "aaa").c, qf.fit_language(clean, "aaa").c)


class GlobalCV(unittest.TestCase):
    def test_global_cv_is_language_balanced_brute_force(self):
        rng = np.random.default_rng(0)
        B1, _ = planted(2, seed=1); B2, _ = planted(3, seed=2)
        data = {"aaa": make_rows(rng, 30, B=B1, noise=0.5, rows_per=3, z_offset=1.0), "bbb": make_rows(rng, 120, B=B2, noise=0.5, rows_per=3, b=np.full(D, 2.0))}
        s = qf.Stats(D, list(data))
        for l, r in data.items():
            add(s, l, *r)
        ms = qf.fit_global(s)
        for row in ms.cv:
            tot = 0.0
            for f in range(5):
                mzs, mys, Czzs, Cyzs, tests = [], [], [], [], []
                for l, (ids, z, xf) in data.items():
                    y = xf - z
                    fo = np.array([qf.fold_of(i) for i in ids]); tr, te = fo != f, fo == f
                    mzs.append(z[tr].mean(0)); mys.append(y[tr].mean(0))
                    Czzs.append(np.cov(z[tr].T, bias=True)); Cyzs.append(((y[tr] - mys[-1]).T @ (z[tr] - mzs[-1])) / tr.sum())
                    tests.append((z[te], y[te], len(z)))
                mz, my = np.mean(mzs, 0), np.mean(mys, 0)
                Czz = np.mean([C + np.outer(m - mz, m - mz) for C, m in zip(Czzs, mzs)], 0)
                Cyz = np.mean([C + np.outer(a - my, m - mz) for C, a, m in zip(Cyzs, mys, mzs)], 0)
                Bf = Cyz @ np.linalg.inv(Czz + row["c"] * np.trace(Czz) / D * np.eye(D))
                for zt, yt, n in tests:
                    tot += 0.5 * np.sum((yt - my - (zt - mz) @ Bf.T) ** 2) / n
            self.assertAlmostEqual(row["cv_mse"], tot, delta=1e-8 * max(1, tot))


class Isolation(unittest.TestCase):
    def test_per_language_fit_ignores_other_languages(self):
        rng = np.random.default_rng(0)
        B, _ = planted(2)
        a = make_rows(rng, 60, B=B)
        b1 = make_rows(rng, 60, B=-B, b=np.full(D, 2.0))
        b2 = make_rows(rng, 60, B=3 * B, b=np.full(D, -9.0), id0=0)
        out = []
        for b in (b1, b2):
            s = qf.Stats(D, ["aaa", "bbb"])
            add(s, "aaa", *a); add(s, "bbb", *b)
            out.append(qf.fit_language(s, "aaa"))
        self.assertEqual(out[0].c, out[1].c)
        for k in out[0].models:
            np.testing.assert_array_equal(out[0].models[k].matrix(), out[1].models[k].matrix())
            np.testing.assert_array_equal(out[0].models[k].mu, out[1].models[k].mu)

    def test_global_changes_with_other_languages(self):
        rng = np.random.default_rng(0)
        a = make_rows(rng, 60); b = make_rows(rng, 60, b=np.full(D, 2.0))
        s = qf.Stats(D, ["aaa", "bbb"]); add(s, "aaa", *a); add(s, "bbb", *b)
        self.assertGreater(np.abs(qf.fit_global(s).models["mean"].mu - qf.fit_language(s, "aaa").models["mean"].mu).max(), 0.5)


class Null(unittest.TestCase):
    def test_no_structure_gives_no_gain_beyond_cv_noise(self):
        rng = np.random.default_rng(0)
        s = qf.Stats(D, ["aaa"])
        b = np.full(D, 0.5)
        add(s, "aaa", *make_rows(rng, 60, B=None, b=b, noise=1.0, rows_per=3))
        ms = qf.fit_language(s, "aaa", ranks=(1, 2, 8))
        best = min(r["cv_mse"] for r in ms.cv)
        self.assertLess((ms.cv_mean_mse - best) / ms.cv_mean_mse, 0.03)                  # CV sees no gain over the mean shift
        te = make_rows(np.random.default_rng(7), 300, b=b, noise=1.0, id0=9000)
        y = te[2] - te[1]
        e_mean = eval_mse(ms.models["mean"], te[1], y)
        for k in ("rrr_k1", "rrr_k2", "rrr_k8", "ridge"):
            self.assertGreater(eval_mse(ms.models[k], te[1], y), 0.99 * e_mean, k)     # nothing beats the mean shift on held-out data by more than 1 %


class Oracle(unittest.TestCase):
    def test_oracle_subspace_top_eigvecs_planted_direction(self):
        rng = np.random.default_rng(0)
        v = np.linalg.qr(rng.standard_normal((D, 1)))[0][:, 0]
        ids = np.repeat(np.arange(100), 6)
        z = rng.standard_normal((len(ids), D))
        y = 5.0 * rng.standard_normal((len(ids), 1)) * v + 0.1 * rng.standard_normal(z.shape)
        s = qf.Stats(D, ["aaa", "bbb"])
        add(s, "aaa", ids, z, z + y); add(s, "bbb", ids, z, z + y)
        o = qf.oracle_subspaces(s, kmax=3)
        for V in (o["global"], o["lang"]["aaa"]):
            self.assertAlmostEqual(abs(float(V[:, 0] @ v)), 1.0, places=2)
            np.testing.assert_allclose(V.T @ V, np.eye(3), atol=1e-10)

    def test_oracle_uses_uncentred_second_moment(self):
        rng = np.random.default_rng(1)
        u = np.zeros(D); u[0] = 1.0
        ids = np.repeat(np.arange(100), 6)
        z = rng.standard_normal((len(ids), D))
        y = 0.3 * rng.standard_normal(z.shape) + 4.0 * u                              # big constant shift: the uncentred top direction is the mean
        s = qf.Stats(D, ["aaa"]); add(s, "aaa", ids, z, z + y)
        self.assertAlmostEqual(abs(float(qf.oracle_subspaces(s, 1)["lang"]["aaa"][0, 0])), 1.0, places=2)


class Subspaces(unittest.TestCase):
    def test_overlap_bounds(self):
        g = np.random.default_rng(0)
        d = 400
        Q = np.linalg.qr(g.standard_normal((d, 60)))[0]
        A, Bsp, C = Q[:, :8], Q[:, 8:48], Q[:, :40]
        self.assertAlmostEqual(qf.subspace_overlap(A, A), 1.0)
        self.assertAlmostEqual(qf.subspace_overlap(A, Bsp), 0.0, places=12)
        self.assertAlmostEqual(qf.subspace_overlap(A, C), 1.0)                       # nested (min(kA,kB) = 8)
        self.assertAlmostEqual(qf.subspace_overlap(A * 3.0, A @ np.linalg.qr(g.standard_normal((8, 8)))[0]), 1.0)   # basis and scale do not matter
        ov = [qf.subspace_overlap(qf.haar_subspace(d, 8, s), qf.haar_subspace(d, 40, 1000 + s)) for s in range(30)]
        self.assertAlmostEqual(float(np.mean(ov)), 40 / d, delta=0.02)               # random: max(k)/d

    def test_overlap_with_unnormalised_spans(self):
        g = np.random.default_rng(1)
        rows = g.standard_normal((64, 300)) * g.uniform(0.1, 10, (64, 1))
        Q = qf.orthonormal_basis(rows)
        np.testing.assert_allclose(Q.T @ Q, np.eye(64), atol=1e-10)
        self.assertAlmostEqual(qf.subspace_overlap(Q[:, :8], Q), 1.0)
        dep = np.vstack([rows[:5], rows[0] + 2 * rows[1]])
        self.assertEqual(qf.orthonormal_basis(dep).shape[1], 5)

    def test_principal_angles_known(self):
        d = 10
        E = np.eye(d)
        theta = np.array([0.3, 0.9])
        A = E[:, [0, 1]]
        Bm = np.stack([np.cos(theta[0]) * E[:, 0] + np.sin(theta[0]) * E[:, 4], np.cos(theta[1]) * E[:, 1] + np.sin(theta[1]) * E[:, 5]], 1)
        np.testing.assert_allclose(np.sort(qf.principal_angles(A, Bm)), theta, atol=1e-12)
        np.testing.assert_allclose(qf.principal_cosines(A, Bm), np.sort(np.cos(theta))[::-1], atol=1e-12)
        self.assertAlmostEqual(qf.subspace_overlap(A, Bm), (np.cos(theta) ** 2).sum() / 2, places=12)

    def test_haar_subspace_deterministic_and_orthonormal(self):
        Q = qf.haar_subspace(50, 7, 3)
        np.testing.assert_array_equal(Q, qf.haar_subspace(50, 7, 3))
        self.assertFalse(np.array_equal(Q, qf.haar_subspace(50, 7, 4)))
        np.testing.assert_allclose(Q.T @ Q, np.eye(7), atol=1e-12)


class ToyFitAll(unittest.TestCase):
    def test_fit_all_structure(self):
        rng = np.random.default_rng(0)
        B, _ = planted(2)
        s = qf.Stats(D, ["aaa", "bbb"])
        add(s, "aaa", *make_rows(rng, 80, B=B)); add(s, "bbb", *make_rows(rng, 80, B=B))
        f = qf.fit_all(s, ranks=(1, 2, 8))
        self.assertEqual(set(f["lang"]), {"aaa", "bbb"})
        self.assertEqual(set(f["global"].models), {"mean", "ridge", "rrr_k1", "rrr_k2", "rrr_k8"})
        self.assertTrue(any(r["model"] == "global" and r["chosen"] for r in f["cv_table"]))
        self.assertGreater(f["global"].heldout_r2(), 0.8)


if __name__ == "__main__":
    unittest.main()
