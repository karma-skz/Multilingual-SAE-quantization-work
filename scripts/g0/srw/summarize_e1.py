"""Collect the headline E1 statistics of every arm (out/srw/e1_amplification/<tag>/) into out/srw/e1_amplification/arms_summary.csv.
Columns: arm, statistic, point, lo, hi, ci (which interval lo/hi are). Pure pandas; run after run_e1_amplification.py for each tag."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3] / "out" / "srw" / "e1_amplification"
ARMS = ("gptq_int4", "gptq_int6", "rtnm_int4", "legacy_int4")


def collect(root=ROOT, arms=ARMS):
    rows = []
    for arm in arms:
        d = root / arm
        if not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        for _, r in pd.read_csv(d / "aggregates.csv").iterrows():
            rows.append({"arm": arm, "statistic": r.statistic, "point": r.point, "lo": r.lang_lo, "hi": r.lang_hi, "ci": "language-cluster bootstrap 95%"})
            rows.append({"arm": arm, "statistic": r.statistic, "point": r.point, "lo": r.sent_lo, "hi": r.sent_hi, "ci": "sentence bootstrap 95% (languages fixed)"})
        for _, r in pd.read_csv(d / "ratio_robustness.csv").iterrows():
            ci = "leave-one-language-out min/max" if "leave_one" in r.statistic else "language-cluster bootstrap 95%"
            rows.append({"arm": arm, "statistic": r.statistic, "point": r.point, "lo": r.lang_lo, "hi": r.lang_hi, "ci": ci})
        for _, r in pd.read_csv(d / "shape_tests.csv").iterrows():
            rows.append({"arm": arm, "statistic": "shape_" + r.statistic, "point": r.point, "lo": r.two_stage_lo, "hi": r.two_stage_hi, "ci": "two-stage bootstrap 95%"})
        for _, r in pd.read_csv(d / "corr_nulls.csv").iterrows():
            rows.append({"arm": arm, "statistic": f"null_{r.model}_{r.statistic}", "point": r.observed, "lo": r.null_lo, "hi": r.null_hi,
                         "ci": f"null 95% range (null median {r.null_median:.3f}; p_le={r.p_le_obs:.4f}, p_ge={r.p_ge_obs:.4f})"})
        for _, r in pd.read_csv(d / "split_half.csv").iterrows():
            rows.append({"arm": arm, "statistic": "split_" + r.statistic, "point": r["median"], "lo": r["p2.5"], "hi": r["p97.5"], "ci": "2.5-97.5% over split halves"})
        for k, v in s["counts"].items():
            rows.append({"arm": arm, "statistic": "count_" + k, "point": v, "lo": None, "hi": None, "ci": ""})
        for k, v in s["sentence"].items():
            if isinstance(v, list):
                rows.append({"arm": arm, "statistic": "sent_" + k, "point": None, "lo": v[0], "hi": v[1], "ci": "permutation null 95%"})
            else:
                rows.append({"arm": arm, "statistic": "sent_" + k, "point": v, "lo": None, "hi": None, "ci": ""})
        for dr, vals in s.get("control_draws", {}).items():
            for k, v in vals.items():
                rows.append({"arm": arm, "statistic": f"ctrl_{dr}_{k}", "point": v, "lo": None, "hi": None, "ci": "single control draw"})
    out = pd.DataFrame(rows)
    out.to_csv(root / "arms_summary.csv", index=False)
    return out


if __name__ == "__main__":
    o = collect(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
    print(f"{len(o)} rows -> {ROOT / 'arms_summary.csv'}")
