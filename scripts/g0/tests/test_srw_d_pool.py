"""Experiment D (spec 9.4), Task 1: seed calibration pools via a salt wrapper around the frozen pool builder; Task 2: the seed freezes bind their pools."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from gptq_ext import calibration  # noqa: E402
from srw import d_pool  # noqa: E402

V1 = "gptq-calibration-v1"
REPORTS = HERE.parents[2] / "reports" / "gptq_extension"


class TestSaltWrapper(unittest.TestCase):
    def test_main_sets_salt_and_restores_it(self):
        seen, args = [], []

        def stub(rest):
            seen.append(calibration.SALT); args.append(rest)
        d_pool.main(["--salt", "gptq-calibration-v1-seed2", "--freeze-out", "x.json"], _main=stub)
        self.assertEqual(seen, ["gptq-calibration-v1-seed2"])
        self.assertEqual(args, [["--freeze-out", "x.json"]])
        self.assertEqual(calibration.SALT, V1)

    def test_salt_restored_after_exception(self):
        def boom(rest):
            raise RuntimeError("download failed")
        with self.assertRaises(RuntimeError):
            d_pool.main(["--salt", "gptq-calibration-v1-seed3"], _main=boom)
        self.assertEqual(calibration.SALT, V1)

    def test_refuses_v1_salt_and_missing_salt(self):
        for argv in (["--salt", V1], ["--freeze-out", "x.json"]):
            with self.assertRaises(SystemExit):
                d_pool.main(argv, _main=lambda rest: None)
        self.assertEqual(calibration.SALT, V1)


class TestOverlap(unittest.TestCase):
    def test_passage_overlap(self):
        a = {"languages": {"eng_Latn": {"passages": [{"article_id": "1"}, {"article_id": "2"}]}}}
        b = {"languages": {"eng_Latn": {"passages": [{"article_id": "2"}, {"article_id": "3"}]}}}
        self.assertEqual(d_pool.passage_overlap(a, b), {"eng_Latn": 1 / 3})

    def test_passage_overlap_only_shared_languages(self):
        a = {"languages": {"eng_Latn": {"passages": [{"article_id": "1"}]}, "yor_Latn": {"passages": [{"article_id": "9"}]}}}
        b = {"languages": {"eng_Latn": {"passages": [{"article_id": "1"}]}}}
        self.assertEqual(d_pool.passage_overlap(a, b), {"eng_Latn": 1.0})


class TestSeedFreezes(unittest.TestCase):
    def test_seed_freezes_bind_their_pool(self):
        for k in (2, 3):
            cal = REPORTS / f"calibration_freeze_s{k}.json"; art = REPORTS / f"artifact_hashes_s{k}.json"
            a = json.loads(art.read_text(encoding="utf-8")); c = json.loads(cal.read_text(encoding="utf-8"))
            lf = cal.read_bytes().replace(bytes([13, 10]), bytes([10]))     # the git blob / Ada bytes (the Windows working copy is CRLF)
            self.assertEqual(a["calibration"]["freeze_file_sha256"], hashlib.sha256(lf).hexdigest())
            self.assertEqual(a["calibration"]["pool_sha256"], c["pool_sha256"])
            self.assertEqual(c["parameters"]["salt"], f"gptq-calibration-v1-seed{k}")
            v1 = json.loads((REPORTS / "calibration_freeze.json").read_text(encoding="utf-8"))
            self.assertNotEqual(c["pool_sha256"], v1["pool_sha256"])


if __name__ == "__main__":
    unittest.main()
