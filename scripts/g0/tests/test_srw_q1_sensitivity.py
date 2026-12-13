"""SRW Q1 pre-declared sensitivity analysis B (spec section 9.1): group-minus-nm64 restoration excluding nm64 control draws that contain a flagged dense feature."""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
import phase1_func_analysis as fa  # noqa: E402
from srw import q1_sensitivity as sens  # noqa: E402

FLAGGED = (1041, 6810, 4667, 1178)
CONTROLS = {"languages": {
    "aaa": {"group": [1, 2], "nm64": [[10, 4667], [11, 12], [13, 14]], "rand64": [[20], [21], [22]]},
    "bbb": {"group": [1041, 3], "nm64": [[1178], [6810, 5], [4667]], "rand64": [[20], [21], [22]]},
    "ccc": {"group": [1, 2], "nm64": [[10], [11], [12]], "rand64": [[1178], [21], [22]]}}}


def make_runs(n=40, seed=0):
    rng = np.random.default_rng(seed)
    fp_items, q_items = {}, {}
    for j, c in enumerate(("aaa", "bbb", "ccc")):
        ntok = rng.integers(5, 30, n)
        base = ntok * 2.0 + rng.normal(0, 1, n)
        q_none = base + ntok * 0.3 + rng.normal(0, 1, n)
        fp_items[f"{c}|none"] = {"nll": base, "ntok": ntok}
        q_items[f"{c}|none"] = {"nll": q_none, "ntok": ntok}
        q_items[f"{c}|rescue_K64@{c}"] = {"nll": q_none - ntok * 0.03 + rng.normal(0, 0.3, n), "ntok": ntok}
        for r in range(3):
            q_items[f"{c}|nm64_{r}@{c}"] = {"nll": q_none - ntok * (0.01 * (r + 1)) + rng.normal(0, 0.3, n), "ntok": ntok}
    ids = {c: list(range(n)) for c in ("aaa", "bbb", "ccc")}
    langs = ["aaa", "bbb", "ccc"]
    return fa.Run("INT4", q_items, {}, {}, langs, ids), fa.Run("FP", fp_items, {}, {}, langs, ids)


class Selection(unittest.TestCase):
    def test_clean_draws_and_report(self):
        rep = sens.draw_report(CONTROLS, FLAGGED, "nm64")
        self.assertEqual(rep["aaa"]["clean"], [1, 2]); self.assertEqual(rep["aaa"]["n_excluded"], 1)
        self.assertEqual(rep["bbb"]["clean"], []); self.assertEqual(rep["bbb"]["n_excluded"], 3)
        self.assertEqual(rep["ccc"]["clean"], [0, 1, 2])
        self.assertEqual(rep["bbb"]["flagged"], [[1178], [6810], [4667]])
        # group contamination is reported separately
        self.assertEqual(sens.group_flagged(CONTROLS, FLAGGED), {"aaa": [], "bbb": [1041], "ccc": []})


class Contrast(unittest.TestCase):
    def test_exclusion_drops_fully_excluded_language_and_pairs_the_rest(self):
        q, fp = make_runs()
        D = fa.draws(40, 300, 0)
        out = sens.group_minus_nm64(q, fp, CONTROLS, FLAGGED, D)
        self.assertEqual(out["all_draws"]["languages"], ["aaa", "bbb", "ccc"])
        self.assertEqual(out["clean_only"]["languages"], ["aaa", "ccc"])
        self.assertEqual(out["clean_only"]["dropped_languages"], ["bbb"])
        # with all draws on the restricted language set == mean-of-three on those languages
        self.assertEqual(out["restricted_all_draws"]["languages"], ["aaa", "ccc"])
        # clean_only for aaa uses draws 1,2 only: equals a direct table
        from srw import gap_stats as gs
        t = gs.share_table(q, fp, ["nm64_1@aaa", "nm64_2@aaa"], languages=["aaa"], D=D)["languages"]["aaa"]["share"]["point"]
        self.assertAlmostEqual(out["per_language"]["aaa"]["nm64_clean"], t, places=12)
        for k in ("point", "lo", "hi", "p"):
            self.assertIn(k, out["clean_only"])


if __name__ == "__main__":
    unittest.main()
