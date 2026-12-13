"""SRW WP7 Q3 language ID: label mapping, special tokens, categories, short/degenerate texts, prompt contamination, pre-registered sets. Stub fastText model, no network."""
import csv
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
from srw import common as cm  # noqa: E402
from srw import q3_lid as lid  # noqa: E402

PREREG = HERE.parents[0] / "srw" / "prereg"
EOS, BOS, PAD = 1, 2, 0
SPECIAL = {EOS, BOS, PAD}
LABELS = ["__label__" + x for x in ["eng_Latn", "por_Latn", "spa_Latn", "glg_Latn", "cat_Latn", "ast_Latn", "sun_Latn", "ind_Latn", "jav_Latn", "zsm_Latn", "min_Latn", "bjn_Latn",
                                   "rus_Cyrl", "ukr_Cyrl", "bel_Cyrl", "cmn_Hani", "jpn_Jpan", "deu_Latn", "nld_Latn", "sco_Latn", "fry_Latn"]]


def decode(ids, skip_special_tokens=True):
    """toy decoder: id -> word; special ids are printed as <bos>/<eos>/<pad> unless skipped."""
    names = {EOS: "<eos>", BOS: "<bos>", PAD: "<pad>"}
    return " ".join(names[i] if i in names else f"w{i}" for i in ids if not (skip_special_tokens and i in names))


class StubModel:
    """predict(text, k) -> ((labels), (probs)); the label is chosen by a marker word in the text; records every text it sees."""
    def __init__(self, table=None):
        self.table = table or {}
        self.seen = []

    def get_labels(self):
        return LABELS

    def predict(self, text, k=1):
        self.seen.append(text)
        assert "\n" not in text
        for marker, (lab, p) in self.table.items():
            if marker in text:
                rest = [("__label__eng_Latn", 0.2), ("__label__deu_Latn", 0.1)]
                return tuple([lab] + [r[0] for r in rest][:k - 1]), tuple([p] + [r[1] for r in rest][:k - 1])
        return ("__label__eng_Latn",), (0.99,)


def mapping_doc(**over):
    m = {c: {"label": c} for c in ["eng_Latn", "por_Latn", "sun_Latn", "zho_Hans", "rus_Cyrl", "spa_Latn"]}
    m["zho_Hans"] = {"label": "cmn_Hani"}
    m.update(over)
    return {"map": m, "label_prefix": "__label__"}


class TestLabelMap(unittest.TestCase):
    def test_resolves_and_strips_prefix(self):
        r = lid.resolve_label_map(["eng_Latn", "zho_Hans"], mapping_doc(), LABELS)
        self.assertEqual(r, {"eng_Latn": "eng_Latn", "zho_Hans": "cmn_Hani"})

    def test_label_missing_from_model_raises(self):
        with self.assertRaises(ValueError) as e:
            lid.resolve_label_map(["eng_Latn", "zho_Hans"], mapping_doc(zho_Hans={"label": "zho_Hans"}), LABELS)
        self.assertIn("zho_Hans", str(e.exception))

    def test_null_label_raises_not_falls_back(self):
        with self.assertRaises(ValueError):
            lid.resolve_label_map(["zho_Hans"], mapping_doc(zho_Hans={"label": None}), LABELS)

    def test_code_without_mapping_raises_not_identity(self):
        with self.assertRaises(ValueError):
            lid.resolve_label_map(["eng_Latn", "xxx_Latn"], mapping_doc(), LABELS)

    def test_two_codes_one_label_raises(self):
        with self.assertRaises(ValueError):
            lid.resolve_label_map(["eng_Latn", "por_Latn"], mapping_doc(por_Latn={"label": "eng_Latn"}), LABELS)

    def test_override_wins_and_is_returned_for_logging(self):
        r = lid.resolve_label_map(["zho_Hans"], mapping_doc(zho_Hans={"label": None}), LABELS, overrides={"zho_Hans": "cmn_Hani"})
        self.assertEqual(r["zho_Hans"], "cmn_Hani")

    def test_override_must_exist_in_model(self):
        with self.assertRaises(ValueError):
            lid.resolve_label_map(["zho_Hans"], mapping_doc(), LABELS, overrides={"zho_Hans": "nope_Latn"})

    def test_roster_covered_by_stub_real_file_fails_until_verified(self):
        """the shipped mapping is UNVERIFIED and zho_Hans is null: resolving it against a label list lacking the right strings must raise, never fall back."""
        doc = json.loads((PREREG / "q3_glotlid_labels.json").read_text())
        self.assertFalse(doc["verified"])
        codes = [r["code"] for r in json.loads((cm.REPO / "reports/g0/phase1_languages.json").read_text())["languages"]]
        self.assertEqual(set(doc["map"]), set(codes))
        with self.assertRaises(ValueError):
            lid.resolve_label_map(codes, doc, LABELS)

    def test_siblings_must_exist_and_exclude_self(self):
        doc = {"siblings": {"eng_Latn": ["sco_Latn", "nld_Latn"]}, "comparators": {"ukr_Cyrl": ["rus_Cyrl", "bel_Cyrl"]}}
        out = lid.resolve_siblings(doc, LABELS)
        self.assertEqual(out["eng_Latn"], ["sco_Latn", "nld_Latn"])
        self.assertEqual(out["ukr_Cyrl"], ["rus_Cyrl", "bel_Cyrl"])
        with self.assertRaises(ValueError):
            lid.resolve_siblings({"siblings": {"eng_Latn": ["sco_Latn", "xxx_Latn"]}, "comparators": {}}, LABELS)
        with self.assertRaises(ValueError):
            lid.resolve_siblings({"siblings": {"eng_Latn": ["eng_Latn"]}, "comparators": {}}, LABELS)

    def test_siblings_keyed_by_flores_code_mapped_through_label_map(self):
        # zho siblings and keys are in label space: key zho_Hans is a FLORES code and must map to the label of the language
        doc = {"siblings": {}, "comparators": {"zho_Hans": ["jpn_Jpan"]}}
        out = lid.resolve_siblings(doc, LABELS, label_map={"zho_Hans": "cmn_Hani"})
        self.assertEqual(out["zho_Hans"], ["jpn_Jpan"])
        with self.assertRaises(ValueError):
            lid.resolve_siblings({"siblings": {}, "comparators": {"zho_Hans": ["cmn_Hani"]}}, LABELS, label_map={"zho_Hans": "cmn_Hani"})

    def test_real_sibling_file_shape(self):
        doc = json.loads((PREREG / "q3_siblings.json").read_text())
        self.assertEqual(doc["siblings"]["eng_Latn"], ["sco_Latn", "nld_Latn", "deu_Latn", "fry_Latn"])
        self.assertEqual(doc["siblings"]["sun_Latn"], ["ind_Latn", "jav_Latn", "zsm_Latn", "min_Latn", "bjn_Latn"])
        self.assertEqual(set(doc["siblings"]), {"eng_Latn", "por_Latn", "sun_Latn", "pol_Latn"})
        self.assertIn("UNVERIFIED", doc["label_status"])


class TestText(unittest.TestCase):
    def test_special_tokens_never_reach_lid(self):
        ids = [BOS, 10, 11, PAD, 12, 13]
        t = lid.continuation_text(ids, decode, EOS, SPECIAL)
        self.assertNotIn("<", t)
        self.assertEqual(t, "w10 w11 w12 w13")

    def test_cut_at_first_eos(self):
        t = lid.continuation_text([10, 11, EOS, 12, 13], decode, EOS, SPECIAL)
        self.assertEqual(t, "w10 w11")

    def test_decoder_that_prints_specials_is_still_clean(self):
        dec = lambda ids, skip_special_tokens=True: decode(ids, skip_special_tokens=False)
        t = lid.continuation_text([BOS, 10, PAD, 11], dec, EOS, SPECIAL)
        self.assertEqual(t, "w10 w11")

    def test_newlines_flattened_by_wrapper(self):
        m = StubModel()
        lid.Lid(m).predict("a\nb\n", k=3)
        self.assertEqual(m.seen, ["a b "])

    def test_strip_label_prefix_in_predictions(self):
        m = StubModel({"zzz": ("__label__por_Latn", 0.8)})
        self.assertEqual(lid.Lid(m).predict("zzz", 3)[0], ("por_Latn", 0.8))

    def test_numpy2_copy_failure_falls_back(self):
        class M:
            class f:
                @staticmethod
                def predict(text, k, thr, on):
                    return [(0.9, "__label__eng_Latn"), (0.05, "__label__deu_Latn")]

            def predict(self, text, k=1):
                raise ValueError("Unable to avoid copy while creating a numpy array")
        self.assertEqual(lid.Lid(M()).predict("x", 2), [("eng_Latn", 0.9), ("deu_Latn", 0.05)])


CTX = dict(label_map={"eng_Latn": "eng_Latn", "por_Latn": "por_Latn", "rus_Cyrl": "rus_Cyrl", "zho_Hans": "cmn_Hani"},
           siblings={"por_Latn": ["spa_Latn", "glg_Latn"], "eng_Latn": ["sco_Latn", "nld_Latn"]})


def ids_of(n, distinct=None):
    return [10 + (i % (distinct or n)) for i in range(n)]


class TestCategories(unittest.TestCase):
    def cat(self, lang, model, ids=None, **kw):
        ids = ids if ids is not None else ids_of(20)
        return lid.classify_generation(Lid=lid.Lid(model), lang=lang, gen_ids=ids, decode=decode, eos_id=EOS, special_ids=SPECIAL, **CTX, **kw)

    def test_target(self):
        r = self.cat("por_Latn", StubModel({"w1": ("__label__por_Latn", 0.9)}))
        self.assertEqual(r["category"], "target")

    def test_sibling(self):
        self.assertEqual(self.cat("por_Latn", StubModel({"w1": ("__label__spa_Latn", 0.9)}))["category"], "sibling")

    def test_other_same_script_and_other_script(self):
        self.assertEqual(self.cat("por_Latn", StubModel({"w1": ("__label__deu_Latn", 0.9)}))["category"], "other_same_script")
        self.assertEqual(self.cat("por_Latn", StubModel({"w1": ("__label__rus_Cyrl", 0.9)}))["category"], "other_script")

    def test_sibling_label_only_for_languages_with_a_list(self):
        self.assertEqual(self.cat("rus_Cyrl", StubModel({"w1": ("__label__ukr_Cyrl", 0.9)}))["category"], "other_same_script")

    def test_zho_target_uses_mapped_label(self):
        self.assertEqual(self.cat("zho_Hans", StubModel({"w1": ("__label__cmn_Hani", 0.9)}))["category"], "target")
        self.assertEqual(self.cat("zho_Hans", StubModel({"w1": ("__label__jpn_Jpan", 0.9)}))["category"], "other_script")

    def test_low_confidence_boundary(self):
        self.assertEqual(self.cat("por_Latn", StubModel({"w1": ("__label__por_Latn", 0.49)}))["category"], "low_confidence")
        self.assertEqual(self.cat("por_Latn", StubModel({"w1": ("__label__por_Latn", 0.5)}))["category"], "target")

    def test_too_short_is_not_scored_even_if_confident(self):
        m = StubModel({"w": ("__label__por_Latn", 0.99)})
        r = self.cat("por_Latn", m, ids=[10, 11, EOS, 12, 13])                  # "w10 w11" = 6 non-space chars
        self.assertEqual(r["category"], "too_short")
        self.assertEqual(m.seen, [])                                              # LID not even consulted
        self.assertTrue(lid.is_nontarget(r["category"]))

    def test_too_short_boundary_10_non_space_chars(self):
        m = StubModel({"w": ("__label__por_Latn", 0.99)})
        # "w10 w11 w12" = 9 non-space characters -> too short; "w10 w11 w12 w13" = 12 -> scored
        self.assertEqual(self.cat("por_Latn", m, ids=[10, 11, 12])["category"], "too_short")
        self.assertEqual(self.cat("por_Latn", m, ids=[10, 11, 12, 13])["category"], "target")

    def test_empty_generation(self):
        self.assertEqual(self.cat("por_Latn", StubModel(), ids=[EOS] + ids_of(20))["category"], "too_short")

    def test_degenerate_beats_confident_language(self):
        m = StubModel({"w": ("__label__por_Latn", 0.99)})
        r = self.cat("por_Latn", m, ids=ids_of(32, distinct=7))                   # 7/32 < 0.25
        self.assertEqual(r["category"], "degenerate")
        self.assertEqual(self.cat("por_Latn", m, ids=ids_of(32, distinct=8))["category"], "target")   # 8/32 = 0.25 is not < 0.25

    def test_nontarget_and_confident_nontarget(self):
        self.assertFalse(lid.is_nontarget("target"))
        for c in ("sibling", "other_same_script", "other_script", "low_confidence", "too_short", "degenerate"):
            self.assertTrue(lid.is_nontarget(c))
        self.assertTrue(lid.is_confident_nontarget("sibling"))
        for c in ("target", "low_confidence", "too_short", "degenerate"):
            self.assertFalse(lid.is_confident_nontarget(c))

    def test_unknown_target_language_raises(self):
        with self.assertRaises(KeyError):
            self.cat("xxx_Latn", StubModel())

    def test_returns_top3_and_text_chars(self):
        r = self.cat("por_Latn", StubModel({"w1": ("__label__por_Latn", 0.9)}))
        self.assertEqual(r["top3"][0], ["por_Latn", 0.9])
        self.assertGreater(r["n_chars"], 10)


class TestContamination(unittest.TestCase):
    def test_prompt_text_never_in_lid_input(self):
        m = StubModel()
        row = {"lang": "por_Latn", "prompt_token_ids": [BOS, 500, 501, 502], "gen_token_ids": ids_of(20)}
        lid.score_row(row, lid.Lid(m), decode=decode, eos_id=EOS, special_ids=SPECIAL, **CTX)
        self.assertEqual(len(m.seen), 1)
        for w in ("w500", "w501", "w502"):
            self.assertNotIn(w, m.seen[0])

    def test_generation_containing_the_prompt_raises(self):
        row = {"lang": "por_Latn", "prompt_token_ids": [BOS, 500, 501, 502], "gen_token_ids": [BOS, 500, 501, 502] + ids_of(20)}
        with self.assertRaises(ValueError):
            lid.score_row(row, lid.Lid(StubModel()), decode=decode, eos_id=EOS, special_ids=SPECIAL, **CTX)

    def test_prompt_language_does_not_leak_into_score(self):
        """same continuation, different prompt language: identical category and LID input."""
        m1, m2 = StubModel({"w1": ("__label__por_Latn", 0.9)}), StubModel({"w1": ("__label__por_Latn", 0.9)})
        a = {"lang": "por_Latn", "prompt_token_ids": [BOS, 500, 501], "gen_token_ids": ids_of(20)}
        b = {"lang": "por_Latn", "prompt_token_ids": [BOS, 900, 901], "gen_token_ids": ids_of(20)}
        ra = lid.score_row(a, lid.Lid(m1), decode=decode, eos_id=EOS, special_ids=SPECIAL, **CTX)
        rb = lid.score_row(b, lid.Lid(m2), decode=decode, eos_id=EOS, special_ids=SPECIAL, **CTX)
        self.assertEqual(ra["category"], rb["category"])
        self.assertEqual(m1.seen, m2.seen)

    def test_row_fields_carried_through(self):
        row = {"state": "INT4", "lang": "por_Latn", "cond": "zero_K64", "prompt_id": 7, "prompt_token_ids": [BOS, 5], "gen_token_ids": ids_of(20)}
        r = lid.score_row(row, lid.Lid(StubModel()), decode=decode, eos_id=EOS, special_ids=SPECIAL, **CTX)
        self.assertEqual((r["state"], r["lang"], r["cond"], r["prompt_id"]), ("INT4", "por_Latn", "zero_K64", 7))
        self.assertNotIn("prompt_token_ids", r)


class TestGold(unittest.TestCase):
    def test_gold_accuracy_and_flagging(self):
        m = StubModel({"w1": ("__label__por_Latn", 0.9)})
        L = lid.Lid(m)
        gold = {"por_Latn": [{"id": i, "gold_token_ids": ids_of(32)} for i in range(10)],
                "eng_Latn": [{"id": i, "gold_token_ids": ids_of(32)} for i in range(10)]}
        acc = lid.gold_calibration(gold, L, decode=decode, eos_id=EOS, special_ids=SPECIAL, **CTX)
        self.assertEqual(acc["por_Latn"]["accuracy"], 1.0)
        self.assertEqual(acc["eng_Latn"]["accuracy"], 0.0)            # stub says por for every text
        self.assertEqual(lid.flag_low_gold(acc, 0.9), ["eng_Latn"])

    def test_gold_uses_gold_tokens_only(self):
        m = StubModel()
        lid.gold_calibration({"por_Latn": [{"id": 0, "prompt_token_ids": [BOS, 777], "gold_token_ids": ids_of(20)}]}, lid.Lid(m), decode=decode, eos_id=EOS, special_ids=SPECIAL, **CTX)
        self.assertNotIn("w777", m.seen[0])


class TestSets(unittest.TestCase):
    def doc(self):
        return json.loads((PREREG / "q3_sets.json").read_text())

    def codes(self):
        return [r["code"] for r in json.loads((cm.REPO / "reports/g0/phase1_languages.json").read_text())["languages"]]

    def test_prereg_sets_valid_and_partition_roster(self):
        d = lid.validate_sets(self.doc(), self.codes())
        self.assertEqual((len(d["D3"]), len(d["D4"]), len(d["U18"]), len(d["flat"])), (3, 4, 18, 6))

    def test_overlap_or_missing_language_rejected(self):
        d = self.doc()
        d["U18"] = d["U18"][:-1] + ["eng_Latn"]
        with self.assertRaises(ValueError):
            lid.validate_sets(d, self.codes())
        d = self.doc()
        d["flat"] = d["flat"][:-1]
        with self.assertRaises(ValueError):
            lid.validate_sets(d, self.codes())
        d = self.doc()
        d["D4"] = d["D3"]
        with self.assertRaises(ValueError):
            lid.validate_sets(d, self.codes())

    def test_sets_match_e1_language_level_csv(self):
        p = cm.REPO / "out/srw/e1_amplification/gptq_int4/language_level.csv"
        if not p.exists():
            self.skipTest("E1 csv not present")
        rows = list(csv.DictReader(p.open()))
        d3 = {r["language"] for r in rows if r["holm_dE_tot"] == "True" and float(r["dE"]) < 0}
        u = {r["language"] for r in rows if r["holm_dE_tot"] == "True" and float(r["dE"]) > 0}
        flat = {r["language"] for r in rows if r["holm_dE_tot"] != "True"}
        d = self.doc()
        self.assertEqual((set(d["D3"]), set(d["U18"]), set(d["flat"])), (d3, u, flat))


if __name__ == "__main__":
    unittest.main()
