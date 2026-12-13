"""SRW WP7 Q3 prompts: selection rule, prefix/continuation split, language and split provenance. Fake tokenizer, no network."""
import copy
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
from srw import q3_prompts as qp  # noqa: E402

BOS = 2


class FakeTok:
    bos_token_id = BOS

    def encode(self, s, add_special_tokens=False):
        assert add_special_tokens is False
        return [10 + (hash_w(w) % 500) for w in s.split()]


def hash_w(w):
    return sum((i + 1) * ord(c) for i, c in enumerate(w))


def lines_for(lang, n=12, lens=None):
    lens = lens or [60] * n
    return [" ".join(f"{lang}{i}w{j}" for j in range(lens[i])) for i in range(n)]


class Base(unittest.TestCase):
    langs = ["aaa_Latn", "bbb_Latn"]
    ids = list(range(0, 12))

    def lines(self, short=None, dev=False):
        out = {}
        for l in self.langs:
            lens = [60] * 12
            for i, n in (short or {}).get(l, {}).items():
                lens[i] = n
            out[l] = lines_for(("dev" if dev else "") + l, 12, lens)
        return out


class TestSelection(Base):
    def lens(self, lines):
        t = FakeTok()
        return {l: [len(t.encode(lines[l][i])) for i in self.ids] for l in lines}

    def test_ascending_first_n_all_languages_long_enough(self):
        lines = self.lines(short={"aaa_Latn": {0: 27, 3: 10}, "bbb_Latn": {1: 20}})
        sel = qp.select_prompt_ids(self.lens(lines), self.ids, n_prompts=5)
        self.assertEqual(sel["ids"], [2, 4, 5, 6, 7])
        self.assertEqual(sel["min_tokens"], 28)
        self.assertEqual(sel["gold_len"], 12)
        self.assertNotIn("fallback_used", sel)

    def test_exactly_28_qualifies_27_does_not(self):
        lines = self.lines(short={"aaa_Latn": {0: 28, 1: 27}})
        sel = qp.select_prompt_ids(self.lens(lines), self.ids, n_prompts=3)
        self.assertEqual(sel["ids"][:2], [0, 2])

    def test_defaults_are_decision_2026_12_08(self):
        self.assertEqual((qp.PROMPT_LEN, qp.GOLD_LEN, qp.MIN_TOKENS, qp.N_PROMPTS), (16, 12, 28, 100))
        self.assertFalse(hasattr(qp, "FALLBACK_MIN"))

    def test_no_fallback_when_too_few(self):
        lines = self.lines(short={"aaa_Latn": {i: 27 for i in range(1, 12, 2)}})   # only the 6 even ids reach 28
        self.assertEqual(qp.select_prompt_ids(self.lens(lines), self.ids, n_prompts=6)["ids"], [0, 2, 4, 6, 8, 10])
        with self.assertRaises(ValueError):
            qp.select_prompt_ids(self.lens(lines), self.ids, n_prompts=7)

    def test_too_few_raises(self):
        lines = self.lines(short={"aaa_Latn": {i: 20 for i in range(12)}})
        with self.assertRaises(ValueError):
            qp.select_prompt_ids(self.lens(lines), self.ids, n_prompts=3)

    def test_misaligned_lens_raises(self):
        with self.assertRaises(ValueError):
            qp.select_prompt_ids({"aaa_Latn": [60, 60]}, [0, 1, 2], n_prompts=1)

    def test_unsorted_ids_raise(self):
        with self.assertRaises(ValueError):
            qp.select_prompt_ids({"a": [60, 60]}, [1, 0], n_prompts=1)


class TestBuild(Base):
    def build(self, lines=None, **kw):
        return qp.build_prompts(FakeTok(), lines or self.lines(), self.ids, n_prompts=4, split="devtest", **kw)

    def test_equal_length_bos_first_same_ids(self):
        doc = self.build()
        lens = {len(p["prompt_token_ids"]) for l in doc["prompts"] for p in doc["prompts"][l]}
        self.assertEqual(lens, {17})
        for l in self.langs:
            self.assertTrue(all(p["prompt_token_ids"][0] == BOS for p in doc["prompts"][l]))
            self.assertTrue(all(BOS not in p["prompt_token_ids"][1:] for p in doc["prompts"][l]))
        self.assertEqual([p["id"] for p in doc["prompts"]["aaa_Latn"]], [p["id"] for p in doc["prompts"]["bbb_Latn"]])
        qp.verify_prompts(doc, tok=FakeTok(), lines_by_lang=self.lines())

    def test_prefix_and_continuation_are_adjacent_and_disjoint(self):
        doc = self.build()
        t = FakeTok()
        for l in self.langs:
            for p in doc["prompts"][l]:
                full = t.encode(self.lines()[l][p["id"]])
                self.assertEqual(p["prompt_token_ids"][1:], full[:16])
                self.assertEqual(p["gold_token_ids"], full[16:28])
                self.assertEqual(len(p["gold_token_ids"]), doc["gold_len"])

    def test_overlap_detected(self):
        doc = self.build()
        bad = copy.deepcopy(doc)
        p = bad["prompts"]["aaa_Latn"][0]
        p["gold_token_ids"] = p["prompt_token_ids"][-3:] + p["gold_token_ids"][3:]
        with self.assertRaises(ValueError):
            qp.verify_prompts(bad, tok=FakeTok(), lines_by_lang=self.lines())
        bad2 = copy.deepcopy(doc)
        bad2["prompts"]["aaa_Latn"][1]["gold_token_ids"] = bad2["prompts"]["aaa_Latn"][1]["gold_token_ids"][1:]
        with self.assertRaises(ValueError):
            qp.verify_prompts(bad2, tok=FakeTok(), lines_by_lang=self.lines())

    def test_wrong_language_detected(self):
        doc = self.build()
        swapped = self.lines()
        swapped["aaa_Latn"], swapped["bbb_Latn"] = swapped["bbb_Latn"], swapped["aaa_Latn"]
        with self.assertRaises(ValueError):
            qp.verify_prompts(doc, tok=FakeTok(), lines_by_lang=swapped)

    def test_wrong_split_detected(self):
        with self.assertRaises(ValueError):
            qp.build_prompts(FakeTok(), self.lines(dev=True), self.ids, n_prompts=4, split="dev")
        doc = self.build()
        with self.assertRaises(ValueError):
            qp.verify_prompts(doc, tok=FakeTok(), lines_by_lang=self.lines(dev=True))
        bad = copy.deepcopy(doc)
        bad["split"] = "dev"
        with self.assertRaises(ValueError):
            qp.verify_prompts(bad)

    def test_different_ids_across_languages_detected(self):
        doc = self.build()
        doc["prompts"]["bbb_Latn"][0]["id"] += 1
        with self.assertRaises(ValueError):
            qp.verify_prompts(doc)

    def test_unequal_length_detected(self):
        doc = self.build()
        doc["prompts"]["bbb_Latn"][2]["prompt_token_ids"].pop()
        with self.assertRaises(ValueError):
            qp.verify_prompts(doc)

    def test_sha_deterministic_and_content_sensitive(self):
        a, b = self.build(), self.build()
        self.assertEqual(qp.prompts_sha256(a), qp.prompts_sha256(b))
        b["prompts"]["aaa_Latn"][0]["prompt_token_ids"][3] += 1
        self.assertNotEqual(qp.prompts_sha256(a), qp.prompts_sha256(b))

    def test_missing_language_lines_raises(self):
        l = self.lines()
        with self.assertRaises(ValueError):
            qp.build_prompts(FakeTok(), l, self.ids, n_prompts=4, split="devtest", codes=["aaa_Latn", "zzz_Latn"])

    def test_default_ids_are_the_eval_ids(self):
        from srw import common as cm
        import phase1_func_tasks as ft
        self.assertEqual(qp.eval_ids(), ft.lm_ids(cm.EVAL["n_total"], cm.EVAL["n_pilot"], cm.EVAL["n_eval"], cm.EVAL["seed"])["eval"])
        self.assertEqual(len(qp.eval_ids()), 300)


if __name__ == "__main__":
    unittest.main()
