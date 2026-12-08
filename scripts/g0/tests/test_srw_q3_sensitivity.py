"""Tests of the Q3 section-9.2 sensitivity helpers (synthetic data only)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import q3_analysis as an  # noqa: E402
from srw import q3_sensitivity as sens  # noqa: E402


def _manifest():
    grp = [1041] + list(range(100, 163))
    return {"groups": {"a": {"all": grp}, "b": {"all": list(range(200, 264))}},
            "controls": {"a": {"K64": [list(range(300, 364)), [1178, 6810] + list(range(400, 462)), [6810] + list(range(500, 563))]},
                         "b": {"K64": [list(range(300, 364)), list(range(400, 464)), list(range(500, 564))]}}}


def test_flagged_and_clean_draws():
    m = _manifest()
    g, c = sens.flagged_draws(m, "a")
    assert g == [1041] and c == [[], [1178, 6810], [6810]]
    assert sens.clean_draws(m, "a") == [0]
    assert sens.clean_draws(m, "b") == [0, 1, 2]


def test_excess_with_selects_control_columns():
    a = {"FP": np.zeros((1, 5, 2))}
    a["FP"][0, 1] = 1.0                       # zero_K64
    a["FP"][0, 2] = 0.0                       # ctrl0
    a["FP"][0, 3] = 1.0                       # ctrl1
    a["FP"][0, 4] = 0.5                       # ctrl2
    assert np.allclose(sens.excess_with(a, "FP", [0]), 1.0)
    assert np.allclose(sens.excess_with(a, "FP", [0, 1, 2]), 1.0 - 0.5)
    assert np.allclose(sens.excess_with(a, "FP", [1]), 0.0)


def test_spearman_boot_perfect_negative():
    x = np.arange(10.0)
    r = sens.spearman_boot(x, -x, 200, 3)
    assert abs(r["rho"] + 1.0) < 1e-12 and r["hi"] <= -0.99 and r["n"] == 10


def test_q3_draws_table_runs_and_uses_rules():
    sets = {"D3": ["x"], "D4": ["x", "pol_Latn"], "U18": ["u1", "u2"], "flat": ["pol_Latn"]}
    recs = []
    for l in ("x", "u1", "u2", "pol_Latn"):
        for s in ("FP", "INT4"):
            for c in an.COND_ORDER:
                for pid in range(6):
                    recs.append({"state": s, "lang": l, "cond": c, "prompt_id": pid, "category": "other_script" if (c == "zero_K64" and l == "x") else "target"})
    r = sens.q3_draws_table(recs, sets, [0])
    assert abs(r["per_language"]["x"]["FP"]["X"] - 1.0) < 1e-12 and abs(r["per_language"]["u1"]["FP"]["X"]) < 1e-12
    assert r["P3.1_FP"]["point"] == 1.0
