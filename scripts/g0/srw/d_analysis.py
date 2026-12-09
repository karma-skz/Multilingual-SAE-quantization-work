"""Experiment D (spec section 9.4): cross-state analysis. Each state (GPTQ-v1, GPTQ-s2, GPTQ-s3, NOISE4-n0, NOISE4-n1) is first analysed against the shared FP file by the unchanged
`srw/run_e1_amplification.run` (-> <dir>/language_level.csv and <dir>/aggregates.csv); this module applies gate G-FP, rule S (seeds) and rule N (noise), computes the descriptives and writes the tables.

  python -m srw.d_analysis --state GPTQ-v1=<dir> --state GPTQ-s2=<dir> --state GPTQ-s3=<dir> --state NOISE4-n0=<dir> --state NOISE4-n1=<dir> \
      --e1-language-level out/srw/e1_amplification/gptq_int4/language_level.csv --out out/srw/d_seeds_noise"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw.e1_amplification import pct_ci  # noqa: E402

SEEDS = ("GPTQ-s2", "GPTQ-s3")
HOLM_WATCH = ("eng_Latn", "por_Latn", "sun_Latn")


def load_state(path, kind):
    """torch.load of an item file; a noise item file must sit next to noise_manifest.json and a GPTQ one must not (Review Focus 1)."""
    import torch
    path = Path(path)
    if kind not in ("gptq", "noise"):
        raise ValueError(f"kind must be 'gptq' or 'noise', not {kind!r}")
    has = (path.parent / "noise_manifest.json").exists()
    if kind == "noise" and not has:
        raise ValueError(f"{path}: a noise item file needs noise_manifest.json beside it (otherwise it is a GPTQ output)")
    if kind == "gptq" and has:
        raise ValueError(f"{path}: noise_manifest.json beside it, so this is a NOISE4 output, not GPTQ")
    return torch.load(path, map_location="cpu", weights_only=False)


def fp_gate(new, e1, tol=1e-6):
    """Gate G-FP: every language's E_fp equals E1's within tol."""
    a = new.set_index("language")["E_fp"]; b = e1.set_index("language")["E_fp"]
    missing = sorted(set(a.index) ^ set(b.index))
    common = sorted(set(a.index) & set(b.index))
    diff = float(np.max(np.abs(a.loc[common].values - b.loc[common].values))) if common else float("nan")
    return {"passed": not missing and bool(diff <= tol), "max_abs_diff": diff, "missing": missing}


def _median_row(agg):
    r = agg[agg["statistic"] == "median_dE"]
    if len(r) != 1:
        raise ValueError("aggregates table without exactly one median_dE row")
    return r.iloc[0]


def seed_pass(agg):
    r = _median_row(agg)
    return bool(r["point"] > 0 and r["lang_lo"] > 0)


def rule_s(aggs):
    missing = [s for s in SEEDS if s not in aggs]
    if missing:
        raise ValueError(f"rule S needs both seeds; missing {missing}")
    per = {s: seed_pass(aggs[s]) for s in SEEDS}
    out = {"per_seed": per, "verdict": "direction replicates" if all(per.values()) else "no stable direction"}
    out["median_dE"] = {s: {k: float(_median_row(aggs[s])[k]) for k in ("point", "lang_lo", "lang_hi")} for s in SEEDS}
    return out


def _dE(t):
    return t.set_index("language")["dE"]


def rule_n(gptq_tabs, noise_tab, n_boot=10000, seed=0):
    """Rule N: Delta_l = mean over the GPTQ states of dE_l minus the noise state's dE_l; language-cluster bootstrap of median Delta and of median dE_noise; checked in the pre-registered order."""
    names = sorted(gptq_tabs)
    langs = sorted(_dE(noise_tab).index)
    for n in names:
        if sorted(_dE(gptq_tabs[n]).index) != langs:
            raise ValueError(f"{n} and the noise state cover different languages")
    g = np.mean([_dE(gptq_tabs[n]).loc[langs].values for n in names], axis=0)
    z = _dE(noise_tab).loc[langs].values
    delta = g - z
    idx = np.random.default_rng(seed + 1).integers(0, len(langs), size=(n_boot, len(langs)))
    delta_ci = pct_ci(np.median(delta[idx], axis=1)); noise_ci = pct_ci(np.median(z[idx], axis=1))
    if delta_ci[0] > 0:
        verdict = "GPTQ-specific"
    elif noise_ci[0] > 0:
        verdict = "generic perturbation"
    else:
        verdict = "inconclusive"
    return {"gptq_states": names, "n_languages": len(langs), "n_boot": n_boot, "seed": seed,
            "median_delta": float(np.median(delta)), "delta_ci": list(delta_ci),
            "median_dE_noise": float(np.median(z)), "noise_ci": list(noise_ci),
            "median_dE_gptq_mean": float(np.median(g)), "verdict": verdict}


def descriptives(gptq_tabs, noise_tabs):
    names = sorted(gptq_tabs)
    langs = sorted(_dE(gptq_tabs[names[0]]).index)
    sp = {f"{a}|{b}": float(spearmanr(_dE(gptq_tabs[a]).loc[langs], _dE(gptq_tabs[b]).loc[langs])[0]) for a, b in combinations(names, 2)}
    signs = np.sign(np.stack([_dE(gptq_tabs[n]).loc[langs].values for n in names]))
    same = int(np.sum(np.all(signs == signs[0], axis=0) & (signs[0] != 0)))
    states = {**gptq_tabs, **noise_tabs}
    holm_neg = {n: sorted(t.loc[t["holm_dE"].astype(bool) & (t["dE"] < 0), "language"]) for n, t in states.items()}
    watch = {n: {c: c in holm_neg[n] for c in HOLM_WATCH} for n in states}
    gap = {n: float(np.median(t["gap"])) for n, t in states.items()}
    return {"spearman": sp, "same_sign_all_gptq": same, "n_languages": len(langs), "holm_negative": holm_neg, "holm_negative_watch": watch, "median_gap": gap}


def write_report_tables(result, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for k in ("rule_s", "rule_n", "descriptives"):
        (out / f"{k}.json").write_text(json.dumps(result[k], indent=1, default=float), encoding="utf-8", newline="\n")
    states = result["states"]
    langs = sorted(_dE(next(iter(states.values()))).index)
    df = pd.DataFrame({"language": langs, **{n: _dE(t).loc[langs].values for n, t in states.items()}})
    df.to_csv(out / "states_dE.csv", index=False, lineterminator="\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--state", action="append", required=True, help="NAME=DIR (DIR holds run_e1_amplification's language_level.csv and aggregates.csv)")
    ap.add_argument("--e1-language-level", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    dirs = dict(s.split("=", 1) for s in a.state)
    for n, d in dirs.items():                                       # Review Focus 1 on the analysis path: the item file each state was analysed from must be of its labelled kind
        summ = Path(d) / "summary.json"
        if not summ.exists():
            raise SystemExit(f"{n}: no summary.json in {d} (run_e1_amplification output expected)")
        q = Path(json.loads(summ.read_text(encoding="utf-8"))["q"])
        if (q.parent / "noise_manifest.json").exists() != n.startswith("NOISE4-"):
            raise SystemExit(f"{n}: its item file {q} is not of the labelled kind (noise_manifest.json {'missing' if n.startswith('NOISE4-') else 'present'})")
    tabs = {n: pd.read_csv(Path(d) / "language_level.csv") for n, d in dirs.items()}
    aggs = {n: pd.read_csv(Path(d) / "aggregates.csv") for n, d in dirs.items()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    e1 = pd.read_csv(a.e1_language_level)
    gates = {n: fp_gate(t, e1) for n, t in tabs.items()}
    gate = {"passed": all(g["passed"] for g in gates.values()), "per_state": gates}
    (out / "fp_gate.json").write_text(json.dumps(gate, indent=1, default=float), encoding="utf-8", newline="\n")
    if not gate["passed"]:
        raise SystemExit(f"gate G-FP failed: {[n for n, g in gates.items() if not g['passed']]}; no verdict")
    gptq = {n: t for n, t in tabs.items() if n.startswith("GPTQ-")}
    noise = {n: t for n, t in tabs.items() if n.startswith("NOISE4-")}
    res = {"rule_s": rule_s(aggs), "rule_n": {n: rule_n(gptq, t, a.n_boot, a.seed) for n, t in sorted(noise.items())},
           "descriptives": descriptives(gptq, noise), "states": tabs}
    write_report_tables(res, out)
    print(json.dumps({"rule_s": res["rule_s"]["verdict"], "rule_n": {n: r["verdict"] for n, r in res["rule_n"].items()}}, indent=1))
    return res


if __name__ == "__main__":
    main()
