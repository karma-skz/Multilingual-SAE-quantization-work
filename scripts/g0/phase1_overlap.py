"""Overlap of the non-survived feature sets of two conditions (labelled: new analysis code; proposed, DECISIONS.md M-3).

Duan et al. (2026, section 3.6) compare RTN INT6 with matched-perplexity pruning by the Jaccard overlap J of the features with r <= 0.9 under each, and by the
Spearman correlation of the damage scores 1 - r. J grows mechanically with the sizes of the two sets, so this module also reports J0, the Jaccard
expected for independent sets of the same sizes, and a one-sided hypergeometric test of excess overlap. Survived means r > 0.9, as in survival_summary.
Works on any two conditions saved in phase1_run's survival.pt format (two rungs of one run, or a quantization run and a pruning run once one exists, Q8).

  python3 scripts/g0/phase1_overlap.py RUN_A/survival.pt BITS_A RUN_B/survival.pt BITS_B [--threshold 0.001] [--ts 0.9]
The FP-active set (pooled firing rate > threshold) is taken from run A; both runs must cover the same features."""
import math

import torch
from scipy import stats


def nonsurvived_overlap(corr_a, corr_b, active, ts=0.9):
    corr_a, corr_b, active = torch.as_tensor(corr_a).double(), torch.as_tensor(corr_b).double(), torch.as_tensor(active).bool()
    if not (corr_a.shape == corr_b.shape == active.shape):
        raise ValueError(f"shape mismatch: {tuple(corr_a.shape)}, {tuple(corr_b.shape)}, {tuple(active.shape)}")
    ok = active & ~torch.isnan(corr_a) & ~torch.isnan(corr_b)
    ra, rb = corr_a[ok], corr_b[ok]
    n = int(ok.sum())
    A, B = ra <= ts, rb <= ts
    na, nb, inter, union = int(A.sum()), int(B.sum()), int((A & B).sum()), int((A | B).sum())
    e_inter = na * nb / n if n else math.nan
    e_union = na + nb - e_inter
    return {"n_features": n, "n_nonsurvived_a": na, "n_nonsurvived_b": nb, "intersection": inter,
            "jaccard": inter / union if union else math.nan,
            "jaccard_null": e_inter / e_union if n and e_union > 0 else math.nan,
            "hypergeom_p": float(stats.hypergeom.sf(inter - 1, n, na, nb)) if n else math.nan,
            "spearman_damage": float(stats.spearmanr((1 - ra).numpy(), (1 - rb).numpy()).statistic) if n > 2 else math.nan}


def _bits(key):
    return int(key) if str(key).lstrip("-").isdigit() else key


def main(argv=None):
    import argparse, json
    ap = argparse.ArgumentParser(description="Overlap of non-survived feature sets between two saved conditions (pooled over languages).")
    ap.add_argument("run_a"); ap.add_argument("bits_a"); ap.add_argument("run_b"); ap.add_argument("bits_b")
    ap.add_argument("--threshold", type=float, default=0.001); ap.add_argument("--ts", type=float, default=0.9)
    a = ap.parse_args(argv)
    sa, sb = torch.load(a.run_a), torch.load(a.run_b)
    active = sa["pooled_firing_rate"] > a.threshold
    out = nonsurvived_overlap(sa["pooled_corr"][_bits(a.bits_a)], sb["pooled_corr"][_bits(a.bits_b)], active, a.ts)
    print(json.dumps({**out, "a": [a.run_a, a.bits_a], "b": [a.run_b, a.bits_b], "threshold": a.threshold, "ts": a.ts}, indent=1))
    return out


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
