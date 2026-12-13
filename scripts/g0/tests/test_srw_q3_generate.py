"""SRW WP7 Q3 generation: greedy decoding against a brute-force reference, edit at every step and never on BOS, the right state, the right group and hook. Toy model, CPU."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
from srw import common as cm  # noqa: E402
from srw import q3_generate as g  # noqa: E402
import srw_toy as toy  # noqa: E402

BOS = toy.BOS
GROUP = list(range(0, 12))
OTHER = list(range(12, 24))


def prompts(B=4, P=5, seed=0):
    gen = torch.Generator().manual_seed(seed)
    t = torch.randint(2, toy.V, (B, P), generator=gen)
    t[:, 0] = BOS
    return t


def brute(lower, upper, sae, toks, n_new, idx=None):
    """independent reference: token by token, ablate `idx` at all non-BOS rows, argmax with the lowest index on ties."""
    toks = toks.clone()
    for _ in range(n_new):
        r = lower(toks).clone()
        if idx is not None:
            x = r[:, 1:].reshape(-1, r.shape[-1])
            a = sae.encode(x)
            x2 = x.float() - a[:, idx] @ sae.W_dec[idx]
            r[:, 1:] = x2.reshape(r[:, 1:].shape).to(r.dtype)
        lg = upper(r)[:, -1].float()
        nxt = torch.stack([torch.nonzero(row == row.max())[0, 0] for row in lg])
        toks = torch.cat([toks, nxt[:, None]], 1)
    return toks[:, prompts().shape[1]:]


class Env(unittest.TestCase):
    def setUp(self):
        self.m, self.sae = toy.ToyModel(), toy.ToySAE()
        self.lo, self.up = self.m.lower_at(12), self.m.upper_at(12)
        self.p = prompts()

    def gen(self, cond=None, lo=None, up=None, n_new=6, p=None):
        return g.greedy_generate(lo or self.lo, up or self.up, self.sae.encode, self.sae.W_dec, self.p if p is None else p, n_new, cond, BOS)


class TestGreedy(Env):
    def test_matches_bruteforce_without_edit(self):
        self.assertTrue(torch.equal(self.gen(), brute(self.lo, self.up, self.sae, self.p, 6)))

    def test_matches_bruteforce_with_edit(self):
        c = g.Condition("zero_K64", "ablate", torch.tensor(GROUP))
        self.assertTrue(torch.equal(self.gen(c), brute(self.lo, self.up, self.sae, self.p, 6, GROUP)))

    def test_edit_changes_output_and_group_matters(self):
        none = self.gen()
        a = self.gen(g.Condition("a", "ablate", torch.tensor(list(range(32)))))
        self.assertFalse(torch.equal(none, a))
        wrong = self.gen(g.Condition("o", "ablate", torch.tensor(OTHER)))
        ref_other = brute(self.lo, self.up, self.sae, self.p, 6, OTHER)
        self.assertTrue(torch.equal(wrong, ref_other))
        right = self.gen(g.Condition("g", "ablate", torch.tensor(GROUP)))
        self.assertTrue(torch.equal(right, brute(self.lo, self.up, self.sae, self.p, 6, GROUP)))

    def test_wrong_hook_layer_gives_other_result(self):
        c = g.Condition("a", "ablate", torch.tensor(list(range(32))))
        at12 = self.gen(c)
        at6 = self.gen(c, lo=self.m.lower_at(6), up=self.m.upper_at(6))
        self.assertFalse(torch.equal(at12, at6))
        self.assertTrue(torch.equal(self.gen(), self.gen(lo=self.m.lower_at(6), up=self.m.upper_at(6))))   # no edit: any split gives the same model

    def test_deterministic(self):
        c = g.Condition("a", "ablate", torch.tensor(GROUP))
        self.assertTrue(torch.equal(self.gen(c), self.gen(c)))

    def test_tie_break_lowest_index(self):
        up = lambda r: torch.zeros(r.shape[0], r.shape[1], toy.V)
        out = self.gen(up=up)
        self.assertTrue((out == 0).all())

    def test_argmax_in_float32(self):
        seen = {}

        def up(r):
            lg = self.up(r).to(torch.bfloat16)
            seen["dt"] = lg.dtype
            return lg
        out = self.gen(up=up)                                                   # must not crash and must use the float() of the last position
        self.assertEqual(out.shape, (4, 6))

    def test_batch_size_does_not_change_tokens(self):
        c = g.Condition("a", "ablate", torch.tensor(GROUP))
        whole = self.gen(c)
        parts = torch.cat([self.gen(c, p=self.p[i:i + 1]) for i in range(4)])
        self.assertTrue(torch.equal(whole, parts))

    def test_wrong_width_decoder_raises(self):
        with self.assertRaises(ValueError):
            g.greedy_generate(self.lo, self.up, self.sae.encode, self.sae.W_dec[:, :4], self.p, 2, g.Condition("a", "ablate", torch.tensor(GROUP)), BOS)

    def test_prompt_must_start_with_bos(self):
        bad = self.p.clone()
        bad[1, 0] = 5
        with self.assertRaises(ValueError):
            self.gen(p=bad)

    def test_prompts_to_tensor_rejects_unequal_length(self):
        with self.assertRaises(ValueError):
            g.prompts_to_tensor([[BOS, 3, 4], [BOS, 3]], BOS)
        self.assertEqual(tuple(g.prompts_to_tensor([[BOS, 3], [BOS, 4]], BOS).shape), (2, 2))


class TestEditPlacement(Env):
    def test_edit_applied_every_step_never_bos(self):
        rows = []
        enc = lambda x: (rows.append(x.shape[0]), self.sae.encode(x))[1]
        bos_seen = []

        def up(r):
            bos_seen.append(r[:, 0].clone())
            return self.up(r)
        c = g.Condition("a", "ablate", torch.tensor(GROUP))
        g.greedy_generate(self.lo, up, enc, self.sae.W_dec, self.p, 4, c, BOS)
        B, P = self.p.shape
        self.assertEqual(rows, [B * (P - 1 + s) for s in range(4)])             # prompt and generated rows, every step, excluding position 0
        for s, r in enumerate(bos_seen):
            self.assertEqual(r.shape[0], B)
        full = self.lo(self.p)
        self.assertTrue(torch.equal(bos_seen[0], full[:, 0]))                   # BOS row passed to the upper stack is the unedited lower output

    def test_no_edit_does_not_call_encoder(self):
        calls = []
        g.greedy_generate(self.lo, self.up, lambda x: calls.append(1), self.sae.W_dec, self.p, 2, None, BOS)
        self.assertEqual(calls, [])

    def test_sham_identical_to_none(self):
        self.assertTrue(torch.equal(self.gen(g.Condition("sham", "sham", torch.tensor(GROUP))), self.gen()))

    def test_gate_sham_equals_none(self):
        res = g.gate_sham_equals_none(self.lo, self.up, self.sae.encode, self.sae.W_dec, self.p, 4, torch.tensor(GROUP), BOS)
        self.assertTrue(res["ok"])

    def test_gate_rerun_reproduces(self):
        c = g.Condition("a", "ablate", torch.tensor(GROUP))
        first = self.gen(c, n_new=4)
        self.assertTrue(g.gate_rerun(self.lo, self.up, self.sae.encode, self.sae.W_dec, self.p, 4, c, first, BOS)["ok"])
        bad = first.clone()
        bad[0, 0] = (bad[0, 0] + 1) % toy.V
        with self.assertRaises(cm.GateError):
            g.gate_rerun(self.lo, self.up, self.sae.encode, self.sae.W_dec, self.p, 4, c, bad, BOS)


class TestState(Env):
    def ops(self, quantize_noop=False, restore_noop=False):
        m = self.m
        self.orig = m.state_dict()
        return dict(restore=(lambda: None) if restore_noop else m.restore,
                    quantize=(lambda bits: None) if quantize_noop else (lambda bits: m.quantize(scale=0.4)),
                    get_state=m.state_dict, original_state=self.orig)

    def test_fp_int4_fp_roundtrip_and_difference(self):
        ops = self.ops()
        g.enter_state("FP", **ops)
        fp1 = self.gen()
        g.enter_state("INT4", **ops)
        q = self.gen()
        g.enter_state("FP", **ops)
        fp2 = self.gen()
        self.assertTrue(torch.equal(fp1, fp2))
        self.assertFalse(torch.equal(fp1, q))

    def test_int4_noop_quantize_detected(self):
        with self.assertRaises(cm.GateError):
            g.enter_state("INT4", **self.ops(quantize_noop=True))

    def test_fp_after_quantized_with_broken_restore_detected(self):
        ops = self.ops()
        g.enter_state("INT4", **ops)
        ops2 = dict(ops, restore=lambda: None)
        with self.assertRaises(cm.GateError):
            g.enter_state("FP", **ops2)

    def test_unknown_state(self):
        with self.assertRaises(ValueError):
            g.enter_state("INT5", **self.ops())

    def test_bits(self):
        self.assertEqual(g.state_bits("INT4"), 4)
        self.assertEqual(g.state_bits("INT6"), 6)
        self.assertIsNone(g.state_bits("FP"))

    def test_generate_language_rows_tagged_with_state(self):
        ops = self.ops()
        g.enter_state("INT4", **ops)
        conds = [g.Condition("none", None, None), g.Condition("zero_K64", "ablate", torch.tensor(GROUP))]
        pr = [{"id": 10 + i, "prompt_token_ids": self.p[i].tolist()} for i in range(4)]
        rows = g.generate_language("INT4", "eng_Latn", pr, conds, self.lo, self.up, self.sae.encode, self.sae.W_dec, n_new=3, batch=3, bos=BOS)
        self.assertEqual(len(rows), 8)
        self.assertEqual({r["state"] for r in rows}, {"INT4"})
        self.assertEqual([r["cond"] for r in rows[:4]], ["none"] * 4)
        self.assertEqual([r["prompt_id"] for r in rows[:4]], [10, 11, 12, 13])
        self.assertTrue(all(len(r["gen_token_ids"]) == 3 for r in rows))
        ref = self.gen(conds[1], n_new=3)
        self.assertEqual([r["gen_token_ids"] for r in rows[4:]], ref.tolist())


def manifest(k=64, n_ctrl=3):
    def grp(off):
        return list(range(off, off + 200))
    langs = ["eng_Latn", "por_Latn"]
    gr = {l: {"all": grp(1000 * i)} for i, l in enumerate(langs)}
    ct = {l: {"K64": [list(range(1000 * i + 500 + 100 * r, 1000 * i + 500 + 100 * r + k)) for r in range(5)]} for i, l in enumerate(langs)}
    return {"groups": gr, "controls": ct}


class TestConditions(unittest.TestCase):
    def test_group_and_controls_come_from_the_language(self):
        m = manifest()
        c = g.make_conditions("por_Latn", m)
        self.assertEqual([x.name for x in c], ["none", "zero_K64", "ctrl0", "ctrl1", "ctrl2"])
        self.assertEqual(c[1].idx.tolist(), m["groups"]["por_Latn"]["all"][:64])
        self.assertEqual(c[2].idx.tolist(), m["controls"]["por_Latn"]["K64"][0])
        self.assertIsNone(c[0].kind)
        self.assertTrue(all(x.kind == "ablate" for x in c[1:]))
        self.assertNotEqual(c[1].idx.tolist(), g.make_conditions("eng_Latn", m)[1].idx.tolist())

    def test_controls_matched_in_size_and_disjoint(self):
        m = manifest()
        m["controls"]["eng_Latn"]["K64"][1] = m["controls"]["eng_Latn"]["K64"][1][:60]
        with self.assertRaises(ValueError):
            g.make_conditions("eng_Latn", m)
        m = manifest()
        m["controls"]["eng_Latn"]["K64"][0][0] = m["groups"]["eng_Latn"]["all"][3]
        with self.assertRaises(ValueError):
            g.make_conditions("eng_Latn", m)

    def test_too_few_controls_or_missing_language(self):
        m = manifest()
        m["controls"]["eng_Latn"]["K64"] = m["controls"]["eng_Latn"]["K64"][:2]
        with self.assertRaises(ValueError):
            g.make_conditions("eng_Latn", m)
        with self.assertRaises(ValueError):
            g.make_conditions("xxx_Latn", manifest())

    def test_all_languages_get_same_condition_names_and_sizes(self):
        m = manifest()
        shapes = {l: [(x.name, None if x.idx is None else len(x.idx)) for x in g.make_conditions(l, m)] for l in m["groups"]}
        self.assertEqual(shapes["eng_Latn"], shapes["por_Latn"])

    def test_real_manifest_if_present(self):
        p = cm.REPO / "reports" / "functional_validation" / "groups_manifest.json"
        if not p.exists():
            self.skipTest("manifest not present")
        m = json.loads(p.read_text())
        for l in ("eng_Latn", "sun_Latn"):
            c = g.make_conditions(l, m)
            self.assertEqual({len(x.idx) for x in c[1:]}, {64})


class TestPairFiles(unittest.TestCase):
    def test_atomic_write_resume_and_merge(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(g.pair_done(d, "FP", "eng_Latn"))
            g.write_pair(d, "FP", "eng_Latn", [{"a": 1}, {"a": 2}])
            g.write_pair(d, "FP", "por_Latn", [{"a": 3}])
            self.assertTrue(g.pair_done(d, "FP", "eng_Latn"))
            self.assertFalse(g.pair_done(d, "INT4", "eng_Latn"))
            self.assertEqual([p.name for p in Path(d).rglob("*.tmp*")], [])
            out = g.merge_parts(d, "FP", ["eng_Latn", "por_Latn"])
            self.assertEqual([json.loads(l)["a"] for l in out.read_text().splitlines()], [1, 2, 3])
            with self.assertRaises(FileNotFoundError):
                g.merge_parts(d, "FP", ["eng_Latn", "xxx_Latn"])


if __name__ == "__main__":
    unittest.main()
