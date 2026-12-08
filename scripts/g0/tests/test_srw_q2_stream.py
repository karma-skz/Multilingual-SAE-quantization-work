"""SRW WP6 (Q2 low-memory fit): the streaming fitter (one language's statistics alive at a time, only global fold sums kept) must give the SAME fit as `q2_fit.Stats` + `fit_all` + `oracle_subspaces`.
Synthetic data with unequal language sizes, different language means and several folds; float64 comparisons at 1e-9 relative (summation order differs only)."""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from srw import q2_fit as qf  # noqa: E402
from srw import q2_stream as qs  # noqa: E402

D = 10
LANGS = ["aaa", "bbb", "ccc"]
RANKS = (1, 2, 4)


def make_lang_rows(rng, n_sent, rows_per, mean_shift, B, id0=0):
    ids = np.repeat(np.arange(id0, id0 + n_sent), rows_per)
    z = 3.0 + mean_shift + rng.standard_normal((len(ids), D)) * (1.0 + 0.2 * np.arange(D))
    y = (z - 3.0) @ B.T + 0.3 * rng.standard_normal((len(ids), D)) + 0.5 * mean_shift
    return ids, z, z + y


def make_all(seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for j, (lang, n_sent) in enumerate(zip(LANGS, (70, 40, 55))):
        B = np.linalg.qr(rng.standard_normal((D, D)))[0][:, :D] * (0.2 + 0.2 * j)
        out[lang] = make_lang_rows(rng, n_sent, 5, rng.standard_normal(D) * (1 + j), B)
    return out


def in_chunks(ids, z, xfp, size=37):
    for s in range(0, len(ids), size):
        yield ids[s:s + size], z[s:s + size], xfp[s:s + size]


def reference(rows):
    st = qf.Stats(D, LANGS)
    for lang in LANGS:
        for ids, z, xfp in in_chunks(*rows[lang]):
            st.add_rows(lang, "dev", ids, z, xfp, np.zeros(len(ids), bool))
    return qf.fit_all(st, ranks=RANKS), qf.oracle_subspaces(st, kmax=max(RANKS))


def streamed(rows, compact=False, chunk=37):
    sf = qs.StreamingFitter(D, LANGS, ranks=RANKS, compact_ridge=compact)
    for lang in LANGS:
        for ids, z, xfp in in_chunks(*rows[lang], size=chunk):
            sf.add_rows(lang, "dev", ids, z, xfp, np.zeros(len(ids), bool))
        sf.finish_language(lang)
    return sf.finalize()


def close(a, b, rtol=1e-9, atol=1e-11):
    np.testing.assert_allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), rtol=rtol, atol=atol)


class LowMemoryEqualsExistingPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = make_all()
        cls.ref_fit, cls.ref_or = reference(cls.rows)
        cls.fit, cls.orc = streamed(cls.rows)

    def test_chosen_lambda_and_cv_table_equal(self):
        self.assertEqual(self.fit["global"].c, self.ref_fit["global"].c)
        for l in LANGS:
            self.assertEqual(self.fit["lang"][l].c, self.ref_fit["lang"][l].c)
        a, b = self.fit["cv_table"], self.ref_fit["cv_table"]
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertEqual((x["model"], x["c"], x["chosen"]), (y["model"], y["c"], y["chosen"]))
            close(x["cv_mse"], y["cv_mse"]); close(x["cv_energy"], y["cv_energy"])

    def test_every_affine_model_equal(self):
        pairs = [(self.fit["global"], self.ref_fit["global"])] + [(self.fit["lang"][l], self.ref_fit["lang"][l]) for l in LANGS]
        z = np.random.default_rng(1).standard_normal((20, D)) + 3.0
        for new, ref in pairs:
            self.assertEqual(sorted(new.models), sorted(ref.models))
            for name in ref.models:
                close(new.models[name].apply(z), ref.models[name].apply(z), rtol=1e-8, atol=1e-9)             # the delta actually applied; subspaces are gauge-free
                close(new.models[name].m, ref.models[name].m); close(new.models[name].mu, ref.models[name].mu)
            close(new.cv_mean_mse, ref.cv_mean_mse); close(new.heldout_r2(), ref.heldout_r2())

    def test_oracle_subspaces_equal_as_projectors(self):
        for k in RANKS:
            a, b = self.orc["global"][:, :k], self.ref_or["global"][:, :k]
            close(a @ a.T, b @ b.T, rtol=1e-8, atol=1e-9)
            for l in LANGS:
                a, b = self.orc["lang"][l][:, :k], self.ref_or["lang"][l][:, :k]
                close(a @ a.T, b @ b.T, rtol=1e-8, atol=1e-9)

    def test_chunking_does_not_matter(self):
        fit, orc = streamed(self.rows, chunk=11)
        z = np.random.default_rng(2).standard_normal((15, D)) + 3.0
        close(fit["global"].models["rrr_k2"].apply(z), self.fit["global"].models["rrr_k2"].apply(z), rtol=1e-9, atol=1e-10)

    def test_compact_ridge_is_float32_rounding_of_the_float64_ridge_and_changes_nothing_else(self):
        fit, _ = streamed(self.rows, compact=True)
        for l in LANGS:
            A32 = fit["lang"][l].models["ridge"].A
            self.assertEqual(A32.dtype, np.float32)
            np.testing.assert_array_equal(A32, self.ref_fit["lang"][l].models["ridge"].A.astype(np.float32))      # exactly what the delta engine casts to anyway
            close(fit["lang"][l].models["rrr_k2"].matrix(), self.ref_fit["lang"][l].models["rrr_k2"].matrix(), rtol=1e-8, atol=1e-9)
        self.assertEqual(fit["global"].models["ridge"].A.dtype, np.float64)                                      # the single global ridge stays float64


class StreamingContract(unittest.TestCase):
    def test_memory_does_not_grow_with_languages_only_one_stats_object_alive(self):
        rows = make_all()
        sf = qs.StreamingFitter(D, LANGS, ranks=RANKS)
        ids, z, xfp = rows["aaa"]
        sf.add_rows("aaa", "dev", ids, z, xfp, np.zeros(len(ids), bool))
        self.assertEqual(sf.live_languages(), ["aaa"])
        sf.finish_language("aaa")
        self.assertEqual(sf.live_languages(), [])
        ids, z, xfp = rows["bbb"]
        sf.add_rows("bbb", "dev", ids, z, xfp, np.zeros(len(ids), bool))
        self.assertEqual(sf.live_languages(), ["bbb"])

    def test_rows_for_a_finished_language_are_refused(self):
        rows = make_all()
        sf = qs.StreamingFitter(D, LANGS, ranks=RANKS)
        ids, z, xfp = rows["aaa"]
        sf.add_rows("aaa", "dev", ids, z, xfp, np.zeros(len(ids), bool)); sf.finish_language("aaa")
        with self.assertRaises(ValueError):
            sf.add_rows("aaa", "dev", ids, z, xfp, np.zeros(len(ids), bool))

    def test_switching_language_finishes_the_previous_one(self):
        rows = make_all()
        sf = qs.StreamingFitter(D, LANGS, ranks=RANKS)
        for lang in LANGS:
            ids, z, xfp = rows[lang]
            sf.add_rows(lang, "dev", ids, z, xfp, np.zeros(len(ids), bool))
        sf.finish_language("ccc")
        fit, _ = sf.finalize()
        self.assertEqual(sorted(fit["lang"]), sorted(LANGS))

    def test_finalize_needs_every_language(self):
        rows = make_all()
        sf = qs.StreamingFitter(D, LANGS, ranks=RANKS)
        ids, z, xfp = rows["aaa"]
        sf.add_rows("aaa", "dev", ids, z, xfp, np.zeros(len(ids), bool)); sf.finish_language("aaa")
        with self.assertRaises(ValueError):
            sf.finalize()

    def test_guards_of_q2_fit_still_apply(self):
        rows = make_all()
        sf = qs.StreamingFitter(D, LANGS, ranks=RANKS)
        ids, z, xfp = rows["aaa"]
        with self.assertRaises(qf.FitLeakageError):
            sf.add_rows("aaa", "devtest", ids, z, xfp, np.zeros(len(ids), bool))
        with self.assertRaises(ValueError):
            sf.add_rows("aaa", "dev", ids, z, xfp, np.ones(len(ids), bool))

    def test_peak_memory_estimate_formula(self):
        est = qs.peak_memory_gb(d=2304, n_languages=27, n_folds=5)
        self.assertLess(est["streaming_peak_gb"], 4.0)
        self.assertGreater(est["full_stats_gb"], 11.0)                                    # the old scheme: the reason for this module


if __name__ == "__main__":
    unittest.main()
