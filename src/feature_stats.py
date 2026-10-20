"""Streaming per-feature survival statistics.

The dense functions in `src/survival.py` need the full [n_tokens, d_sae]
activation matrices for both conditions in memory. At Duan (2026)'s 500k-token
budget that is 500k x 16,384 x 4 B = 33 GB per condition, so the formal runs
accumulate per-feature sufficient statistics batch by batch instead (Duan
(2026) Appendix I does the same).

Every metric we report is a function of eight per-feature sums:
    n_a, n_b, n_ab           firing counts (a > 0, b > 0, both)
    Sa, Sb, Saa, Sbb, Sab    activation sums / sums of squares / cross-sum
plus the FP peak activation. Because a and b are exactly 0 off their own
support, sums over the union-of-firing tokens equal sums over all tokens, so
all-token Pearson (denominator N) and active-conditioned Pearson
(denominator n_union = n_a + n_b - n_ab) come from the same accumulators.
"""

from __future__ import annotations

import numpy as np
import torch

from src.survival import _pearson_from_sums

_FIELDS = ("n_a", "n_b", "n_ab", "Sa", "Sb", "Saa", "Sbb", "Sab")


class SurvivalAccumulator:
    """Accumulates FP-vs-compressed statistics for one SAE read-out.

    Sums are kept in float64 on the accumulation device: at 500k tokens the
    float32 `Saa - Sa^2/N` cancellation is visibly lossy for dense features.
    """

    def __init__(self, d_sae: int, device: str | torch.device = "cpu"):
        self.d_sae = d_sae
        self.device = torch.device(device)
        self.n_tokens = 0
        self.sums = {k: torch.zeros(d_sae, dtype=torch.float64, device=self.device) for k in _FIELDS}
        self.peak_a = torch.zeros(d_sae, dtype=torch.float64, device=self.device)

    @torch.no_grad()
    def update(self, a: torch.Tensor, b: torch.Tensor) -> None:
        """a: FP features, b: compressed features, both [n_tokens, d_sae],
        aligned on identical token positions."""
        if a.shape != b.shape:
            raise ValueError(f"shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
        a = a.to(self.device, torch.float64)
        b = b.to(self.device, torch.float64)
        fa, fb = a > 0, b > 0
        s = self.sums
        s["n_a"] += fa.sum(0)
        s["n_b"] += fb.sum(0)
        s["n_ab"] += (fa & fb).sum(0)
        s["Sa"] += a.sum(0)
        s["Sb"] += b.sum(0)
        s["Saa"] += (a * a).sum(0)
        s["Sbb"] += (b * b).sum(0)
        s["Sab"] += (a * b).sum(0)
        self.peak_a = torch.maximum(self.peak_a, a.max(0).values)
        self.n_tokens += a.shape[0]

    def state(self) -> dict[str, np.ndarray]:
        out = {k: v.cpu().numpy() for k, v in self.sums.items()}
        out["peak_a"] = self.peak_a.cpu().numpy()
        out["n_tokens"] = np.array(self.n_tokens)
        return out

    def finalize(self, active_rate: float = 0.001, min_active_tokens: int = 10) -> dict[str, np.ndarray]:
        return metrics_from_state(self.state(), active_rate, min_active_tokens)


def metrics_from_state(
    st: dict[str, np.ndarray], active_rate: float = 0.001, min_active_tokens: int = 10
) -> dict[str, np.ndarray]:
    """Per-feature metric arrays from accumulated sums.

    Returns arrays of length d_sae:
      active            FP firing rate > active_rate (Duan 2026 Eq. 4)
      firing_rate_fp    n_a / N
      mean_act_fp       Sa / N           (Duan's mu_j, a fragility predictor)
      peak_act_fp       max_t a_t        (Duan's strongest marginal predictor)
      pearson_all       all-token Pearson (Duan's c_j)
      pearson_active    Pearson over tokens where a > 0 or b > 0
      jaccard           |a>0 & b>0| / |a>0 | b>0|
      rel_l0_change     (n_b - n_a) / n_a  (sign shows over- vs under-firing)
    """
    N = float(st["n_tokens"])
    n_a, n_b, n_ab = st["n_a"], st["n_b"], st["n_ab"]
    sums = (st["Sa"], st["Sb"], st["Saa"], st["Sbb"], st["Sab"])
    n_union = n_a + n_b - n_ab
    with np.errstate(invalid="ignore", divide="ignore"):
        jacc = np.where(n_union > 0, n_ab / n_union, np.nan)
        rel_l0 = np.where(n_a > 0, (n_b - n_a) / n_a, np.nan)
    rate = n_a / N if N else np.zeros_like(n_a)
    return {
        "active": rate > active_rate,
        "firing_rate_fp": rate,
        "mean_act_fp": st["Sa"] / N if N else np.zeros_like(n_a),
        "peak_act_fp": st["peak_a"],
        "pearson_all": _pearson_from_sums(np.full_like(n_a, N), *sums, min_n=2),
        "pearson_active": _pearson_from_sums(n_union, *sums, min_n=min_active_tokens),
        "jaccard": jacc,
        "rel_l0_change": rel_l0,
    }
