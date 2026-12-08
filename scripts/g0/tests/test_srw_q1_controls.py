"""SRW WP3 (Q1-E): random-64 and norm-matched-64 control sets for the K64 language-group restoration.

Failure modes covered: control overlapping the group, duplicates inside a set, wrong set size, matching on the wrong statistic (|d_f| instead of |d_f|^2, one state only, rows
averaged over the wrong count), selection that touches eval data or non-dev selectivity fields (leakage), non-deterministic draws (global RNG, seed ignoring language/draw), and
controls drawn from features that never fire on the language."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import q1_controls as qc  # noqa: E402

NF, NL, K = 400, 3, 64
GROUP0 = list(range(0, 64))          # language 0 selective features
GROUP1 = list(range(64, 134))        # language 1 (70 members)
DEAD0 = list(range(200, 240))        # pool features that never fire on language 0
POOL = list(range(134, NF))


class DevOnly(dict):
    """A selectivity dict that explodes if anything but the dev fields is read."""
    def __getitem__(self, k):
        if k not in ("rates", "mean_activation", "peak", "selective", "supported", "languages"):
            raise AssertionError(f"non-dev field read: {k}")
        return super().__getitem__(k)


def make_sel(seed=0, cls=dict):
    g = torch.Generator().manual_seed(seed)
    selective = torch.zeros(NF, dtype=torch.bool)
    selective[:134] = True
    supported = torch.ones(NF, dtype=torch.bool)
    peak = torch.full((NF,), -1, dtype=torch.long)
    peak[GROUP0] = 0
    peak[GROUP1] = 1
    rates = torch.rand(NL, NF, generator=g) * 0.2 + 0.01
    rates[0, DEAD0] = 0.0
    mean_act = torch.rand(NL, NF, generator=g) * 5 + 0.1
    return cls(rates=rates, mean_activation=mean_act, peak=peak, selective=selective, supported=supported, languages=["aaa_X", "bbb_X", "ccc_X"])


class Random64(unittest.TestCase):
    def setUp(self):
        self.sel = make_sel()

    def test_rand64_from_pool_disjoint_from_group_seeded(self):
        out = qc.random64(self.sel, 0, GROUP0, R=3, code="aaa_X")
        self.assertEqual(len(out), 3)
        for s in out:
            self.assertEqual(len(s), 64)
            self.assertEqual(len(set(s)), 64)                       # distinct inside a set
            self.assertFalse(set(s) & set(GROUP0))                  # disjoint from the group
            self.assertTrue(set(s) <= set(POOL))                    # inside the supported non-selective pool
            self.assertEqual(s, sorted(s))
        self.assertEqual(len({tuple(s) for s in out}), 3)           # draws differ from each other
        self.assertEqual(out, qc.random64(self.sel, 0, GROUP0, R=3, code="aaa_X"))

    def test_rand64_excludes_group_even_if_group_is_not_from_selective(self):
        grp = POOL[:64]                                             # a "group" taken from the pool: controls must still avoid it
        for s in qc.random64(self.sel, 0, grp, R=10, code="aaa_X"):
            self.assertFalse(set(s) & set(grp))

    def test_wrong_group_size_or_duplicates_raise(self):
        with self.assertRaises(ValueError):
            qc.random64(self.sel, 0, GROUP0[:63], R=1, code="aaa_X")
        with self.assertRaises(ValueError):
            qc.random64(self.sel, 0, GROUP0[:63] + [GROUP0[0]], R=1, code="aaa_X")
        with self.assertRaises(ValueError):
            qc.random64(self.sel, 0, [], R=1, code="aaa_X", k=None)
        # k=None follows the group size
        out = qc.random64(self.sel, 0, GROUP0[:10], R=2, code="aaa_X", k=None)
        self.assertTrue(all(len(s) == 10 for s in out))

    def test_pool_too_small_raises(self):
        sel = make_sel()
        sel["supported"][POOL[5:]] = False
        with self.assertRaises(ValueError):
            qc.random64(sel, 0, GROUP0, R=1, code="aaa_X")

    def test_determinism_independent_of_global_rng_and_sensitive_to_code_and_draw(self):
        torch.manual_seed(1)
        a = qc.random64(self.sel, 0, GROUP0, R=3, code="aaa_X")
        torch.manual_seed(999); torch.rand(100)
        b = qc.random64(self.sel, 0, GROUP0, R=3, code="aaa_X")
        self.assertEqual(a, b)
        c = qc.random64(self.sel, 0, GROUP0, R=3, code="zzz_X")
        self.assertNotEqual(a, c)
        self.assertEqual(a[:2], qc.random64(self.sel, 0, GROUP0, R=2, code="aaa_X"))   # draw r does not depend on R

    def test_never_draws_features_dead_on_the_language(self):
        for s in qc.random64(self.sel, 0, GROUP0, R=40, code="aaa_X"):
            self.assertFalse(set(s) & set(DEAD0))
        # on language 1 those features fire, so they are allowed there
        seen = set().union(*map(set, qc.random64(self.sel, 1, GROUP1[:64], R=40, code="bbb_X")))
        self.assertTrue(seen & set(DEAD0))

    def test_reads_only_dev_fields(self):
        qc.random64(make_sel(cls=DevOnly), 0, GROUP0, R=1, code="aaa_X")


def planted_stat(sel, m_by_feature, code="aaa_X", split="dev"):
    return qc.DevStat(split=split, m={code: torch.as_tensor(m_by_feature, dtype=torch.float64)})


class DevStatistic(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(3)
        self.W = torch.randn(NF, 6, generator=g)
        self.afp = torch.rand(50, NF, generator=g) * (torch.rand(50, NF, generator=g) > 0.7)
        self.aq = torch.rand(50, NF, generator=g) * (torch.rand(50, NF, generator=g) > 0.7)

    def test_value_is_mean_squared_code_change_times_squared_decoder_norm(self):
        acc = qc.DevStatAccumulator(self.W)
        acc.add("aaa_X", self.afp, self.aq)
        m = acc.finalize().m["aaa_X"]
        want = ((self.afp.double() - self.aq.double()) ** 2).mean(0) * (self.W.double() ** 2).sum(1)
        self.assertTrue(torch.allclose(m, want, rtol=1e-12))
        # not the wrong statistics
        self.assertFalse(torch.allclose(m, (self.afp.double() ** 2).mean(0) * (self.W.double() ** 2).sum(1)))      # FP-only state
        self.assertFalse(torch.allclose(m, (self.aq.double() ** 2).mean(0) * (self.W.double() ** 2).sum(1)))       # quantized-only state
        self.assertFalse(torch.allclose(m, ((self.afp - self.aq).double() ** 2).mean(0) * (self.W.double() ** 2).sum(1).sqrt()))  # |d| instead of |d|^2
        self.assertFalse(torch.allclose(m, ((self.afp - self.aq).double() ** 2).sum(0) * (self.W.double() ** 2).sum(1)))          # sum instead of mean
        self.assertEqual(m.dtype, torch.float64)

    def test_chunking_and_valid_mask(self):
        a = qc.DevStatAccumulator(self.W); a.add("x", self.afp, self.aq)
        b = qc.DevStatAccumulator(self.W)
        b.add("x", self.afp[:20], self.aq[:20]); b.add("x", self.afp[20:], self.aq[20:])
        self.assertTrue(torch.allclose(a.finalize().m["x"], b.finalize().m["x"], rtol=1e-12))
        # BOS / padding rows (valid False) with garbage must not count
        c = qc.DevStatAccumulator(self.W)
        junk_fp = torch.cat([self.afp, torch.full((3, NF), 1e6)]); junk_q = torch.cat([self.aq, torch.zeros(3, NF)])
        valid = torch.cat([torch.ones(50, dtype=torch.bool), torch.zeros(3, dtype=torch.bool)])
        c.add("x", junk_fp, junk_q, valid=valid)
        self.assertTrue(torch.allclose(a.finalize().m["x"], c.finalize().m["x"], rtol=1e-12))
        # 3-D batches (batch, pos, F) with a mask are flattened
        d = qc.DevStatAccumulator(self.W)
        d.add("x", junk_fp.reshape(1, 53, NF), junk_q.reshape(1, 53, NF), valid=valid.reshape(1, 53))
        self.assertTrue(torch.allclose(a.finalize().m["x"], d.finalize().m["x"], rtol=1e-12))

    def test_shape_mismatch_and_empty_raise(self):
        acc = qc.DevStatAccumulator(self.W)
        with self.assertRaises(ValueError):
            acc.add("x", self.afp, self.aq[:10])
        with self.assertRaises(ValueError):
            acc.add("x", self.afp[:, :10], self.aq[:, :10])
        with self.assertRaises(ValueError):
            acc.finalize()                                          # no rows at all
        acc.add("y", self.afp[:0], self.aq[:0])
        with self.assertRaises(ValueError):
            acc.finalize()                                          # a language with zero valid rows

    def test_accumulator_refuses_eval_split(self):
        for split in ("devtest", "test", "eval"):
            with self.assertRaises(ValueError):
                qc.DevStatAccumulator(self.W, split=split)
        qc.DevStatAccumulator(self.W, split="dev")


class NormMatched64(unittest.TestCase):
    def setUp(self):
        self.sel = make_sel()
        g = torch.Generator().manual_seed(5)
        # planted m: group members have log-uniform m; pool features likewise, so a good match exists
        self.m = torch.exp(torch.rand(NF, generator=g, dtype=torch.float64) * 8 - 4)
        self.stat = planted_stat(self.sel, self.m)

    def _logerr(self, grp, ctrl):
        gm = torch.sort(torch.log(self.m[grp])).values
        cm = torch.sort(torch.log(self.m[ctrl])).values
        return float((gm - cm).abs().mean())

    def test_normmatched_greedy_matching_and_size(self):
        out = qc.normmatched64(self.sel, 0, "aaa_X", GROUP0, self.stat, R=3)
        self.assertEqual(len(out), 3)
        rnd = qc.random64(self.sel, 0, GROUP0, R=3, code="aaa_X")
        for s in out:
            self.assertEqual(len(s), 64)
            self.assertEqual(len(set(s)), 64)
            self.assertFalse(set(s) & set(GROUP0))
            self.assertTrue(set(s) <= set(POOL))
            self.assertFalse(set(s) & set(DEAD0))
        e_nm = sum(self._logerr(GROUP0, s) for s in out) / 3
        e_rd = sum(self._logerr(GROUP0, s) for s in rnd) / 3
        self.assertLess(e_nm, 0.25 * e_rd)
        self.assertLess(e_nm, 0.2)
        self.assertEqual(len({tuple(s) for s in out}), 3)

    def test_matches_on_the_statistic_not_on_activity(self):
        # same planted m but activity statistics scrambled: the result must not change
        sel2 = make_sel(seed=77)
        sel2["peak"] = self.sel["peak"]
        a = qc.normmatched64(self.sel, 0, "aaa_X", GROUP0, self.stat, R=2)
        sel3 = make_sel(seed=0); sel3["mean_activation"] = sel3["mean_activation"].flip(1)
        b = qc.normmatched64(sel3, 0, "aaa_X", GROUP0, self.stat, R=2)
        self.assertEqual(a, b)

    def test_determinism(self):
        torch.manual_seed(0)
        a = qc.normmatched64(self.sel, 0, "aaa_X", GROUP0, self.stat, R=3)
        torch.manual_seed(5); torch.rand(10)
        self.assertEqual(a, qc.normmatched64(self.sel, 0, "aaa_X", GROUP0, self.stat, R=3))
        self.assertNotEqual(a, qc.normmatched64(self.sel, 0, "other", GROUP0, self.stat, R=3)) if "other" in self.stat.m else None

    def test_wrong_size_raises(self):
        with self.assertRaises(ValueError):
            qc.normmatched64(self.sel, 0, "aaa_X", GROUP0[:60], self.stat, R=1)

    def test_selection_uses_only_fit_ids(self):
        with self.assertRaises(ValueError):
            qc.normmatched64(self.sel, 0, "aaa_X", GROUP0, planted_stat(self.sel, self.m, split="devtest"), R=1)
        with self.assertRaises(ValueError):
            qc.normmatched64(self.sel, 0, "aaa_X", GROUP0, planted_stat(self.sel, self.m, split="eval"), R=1)
        qc.normmatched64(make_sel(cls=DevOnly), 0, "aaa_X", GROUP0, self.stat, R=1)         # reads only dev fields of sel
        with self.assertRaises(KeyError):
            qc.normmatched64(self.sel, 0, "missing", GROUP0, self.stat, R=1)                # no statistic for this language

    def test_zero_statistic_members_get_zero_statistic_controls(self):
        m = self.m.clone()
        m[GROUP0[:5]] = 0.0
        zero_pool = [f for f in POOL if f not in DEAD0][:30]
        m[zero_pool] = 0.0
        m[DEAD0] = 0.0                                              # dead features also have m = 0 but must stay excluded
        out = qc.normmatched64(self.sel, 0, "aaa_X", GROUP0, planted_stat(self.sel, m), R=5)
        for s in out:
            self.assertEqual(sum(1 for f in s if m[f] == 0), 5)
            self.assertFalse(set(s) & set(DEAD0))

    def test_zero_group_features_even_when_zero_pool_too_small_still_fills(self):
        m = self.m.clone(); m[GROUP0[:5]] = 0.0; m[POOL] = m[POOL].clamp_min(1e-3)
        out = qc.normmatched64(self.sel, 0, "aaa_X", GROUP0, planted_stat(self.sel, m), R=1)
        self.assertEqual(len(set(out[0])), 64)


class WriteJson(unittest.TestCase):
    def test_write_controls_json_roundtrip_hash_match_report(self):
        sel = make_sel()
        g = torch.Generator().manual_seed(5)
        m = torch.exp(torch.rand(NF, generator=g, dtype=torch.float64) * 8 - 4)
        stat = qc.DevStat(split="dev", m={"aaa_X": m, "bbb_X": m})
        groups = {"aaa_X": (0, GROUP0), "bbb_X": (1, GROUP1[:64])}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "controls_q1.json"
            sha = qc.write_controls_json(p, sel, groups, stat, R=3)
            data = json.loads(p.read_text())
            self.assertEqual(data["sha256"], sha)
            self.assertEqual(set(data["languages"]), {"aaa_X", "bbb_X"})
            ent = data["languages"]["aaa_X"]
            self.assertEqual(ent["group"], GROUP0)
            self.assertEqual(len(ent["rand64"]), 3); self.assertEqual(len(ent["nm64"]), 3)
            self.assertEqual(ent["rand64"], qc.random64(sel, 0, GROUP0, 3, "aaa_X"))
            self.assertEqual(ent["nm64"], qc.normmatched64(sel, 0, "aaa_X", GROUP0, stat, 3))
            self.assertAlmostEqual(ent["match"]["group_sum_m"], float(m[GROUP0].sum()), places=6)
            self.assertEqual(len(ent["match"]["nm64_sum_m"]), 3)
            self.assertEqual(len(ent["match"]["rand64_sum_m"]), 3)
            self.assertIn("dev", data["statistic"]["split"])
            self.assertIn("(a_fp - a_q)", data["statistic"]["definition"])
            # hash covers the content and is stable
            self.assertEqual(sha, qc.payload_sha256({k: v for k, v in data.items() if k != "sha256"}))
            b1 = p.read_bytes()
            self.assertEqual(sha, qc.write_controls_json(p, sel, groups, stat, R=3))
            self.assertEqual(b1, p.read_bytes())
            self.assertEqual([x.name for x in Path(td).iterdir()], ["controls_q1.json"])           # no temp file left

    def test_write_refuses_eval_statistic(self):
        sel = make_sel()
        stat = qc.DevStat(split="devtest", m={"aaa_X": torch.ones(NF, dtype=torch.float64)})
        with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError):
            qc.write_controls_json(Path(td) / "c.json", sel, {"aaa_X": (0, GROUP0)}, stat, R=1)


if __name__ == "__main__":
    unittest.main()
