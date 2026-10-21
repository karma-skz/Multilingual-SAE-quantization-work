"""Unit tests for the final-submission metric, compression and data code.

Run: python -m pytest tests/ -q   (CPU only, no model downloads)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
import torch

from src.data_utils import make_windows
from src.feature_stats import SurvivalAccumulator
from src.pruning import magnitude_prune_weight, pruned_model, wanda_prune_weight
from src.rtn_quant import quantized_model, rtn_fake_quantize
from src.survival import (
    active_conditioned_pearson,
    jaccard_firing_overlap,
    nonsurvived_set_overlap,
    pearson_corr_per_feature,
    survival_summary,
)


def sparse_pair(n_tokens=4000, n_feat=64, rate=0.02, misfire=0.2, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    a = np.where(rng.random((n_tokens, n_feat)) < rate, rng.uniform(1, 4, (n_tokens, n_feat)), 0.0)
    b = a * (1 + noise * rng.standard_normal(a.shape))
    b[(a > 0) & (rng.random(a.shape) < misfire)] = 0.0  # threshold drop-outs
    spur = (a == 0) & (rng.random(a.shape) < rate * misfire)  # spurious firings
    b[spur] = rng.uniform(1, 2, spur.sum())
    return a, np.clip(b, 0, None)


def test_active_conditioned_matches_bruteforce():
    a, b = sparse_pair()
    r = active_conditioned_pearson(a, b)
    for f in range(a.shape[1]):
        u = (a[:, f] > 0) | (b[:, f] > 0)
        if u.sum() < 10:
            assert np.isnan(r[f])
        else:
            assert r[f] == pytest.approx(np.corrcoef(a[u, f], b[u, f])[0, 1], abs=1e-10)


def test_active_conditioned_nan_below_min_tokens():
    a = np.zeros((100, 2))
    b = np.zeros((100, 2))
    a[:5, 0] = b[:5, 0] = [1, 2, 3, 4, 5]
    a[:20, 1] = b[:20, 1] = np.arange(1, 21)
    r = active_conditioned_pearson(a, b)
    assert np.isnan(r[0]) and r[1] == pytest.approx(1.0)


def test_jaccard_bruteforce_and_never_firing():
    a, b = sparse_pair()
    a[:, 0] = b[:, 0] = 0
    j = jaccard_firing_overlap(a, b)
    assert np.isnan(j[0])
    for f in range(1, a.shape[1]):
        fa, fb = a[:, f] > 0, b[:, f] > 0
        assert j[f] == pytest.approx((fa & fb).sum() / (fa | fb).sum())


def test_streaming_accumulator_matches_dense():
    a, b = sparse_pair(n_tokens=3000)
    acc = SurvivalAccumulator(a.shape[1])
    for s in range(0, len(a), 700):  # uneven batches
        acc.update(torch.from_numpy(a[s:s + 700]), torch.from_numpy(b[s:s + 700]))
    m = acc.finalize()
    np.testing.assert_allclose(m["pearson_all"], pearson_corr_per_feature(a, b), atol=1e-9)
    np.testing.assert_allclose(m["pearson_active"], active_conditioned_pearson(a, b), atol=1e-9)
    np.testing.assert_allclose(m["jaccard"], jaccard_firing_overlap(a, b), atol=1e-12)
    np.testing.assert_allclose(m["peak_act_fp"], a.max(0))


def test_all_token_pearson_does_not_depend_on_token_budget():
    """Documents the audit correction: at a fixed firing rate and misfire
    rate, all-token Pearson is ~constant in N (it tends to the uncentered
    cosine over firing tokens). More tokens cannot by themselves move
    survival from ~98% to Duan's ~81%; Duan's own Table B.2 agrees."""
    rs = []
    for n in (2_000, 50_000, 500_000):
        a, b = sparse_pair(n_tokens=n, n_feat=4, rate=0.01, misfire=0.2, seed=1)
        rs.append(np.nanmean(pearson_corr_per_feature(a, b)))
    assert max(rs) - min(rs) < 0.03


def test_nonsurvived_overlap_null_and_identity():
    rng = np.random.default_rng(0)
    r1 = rng.uniform(0.5, 1.0, 5000)
    same = nonsurvived_set_overlap(r1, r1)
    assert same["jaccard"] == 1.0 and same["hypergeom_p"] < 1e-10
    indep = nonsurvived_set_overlap(r1, rng.uniform(0.5, 1.0, 5000))
    assert abs(indep["jaccard"] - indep["jaccard_null"]) < 0.03
    assert indep["hypergeom_p"] > 0.01


def test_survival_summary_bands():
    s = survival_summary(np.array([0.95, 0.9, 0.7, 0.4, np.nan]))
    assert (s["n"], s["survived_pct"], s["degraded_pct"], s["damaged_pct"]) == (4, 25.0, 50.0, 25.0)


# --------------------------------------------------------------- compression

def _old_rtn(weight, bits):  # the mid-submission implementation, verbatim
    qmax = 2 ** (bits - 1) - 1
    max_abs = weight.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / qmax
    return torch.clamp(torch.round(weight / scale), -qmax - 1, qmax) * scale


@pytest.mark.parametrize("bits", [8, 6, 4])
def test_rtn_default_matches_mid_submission_in_fp32(bits):
    w = torch.randn(64, 128)
    torch.testing.assert_close(rtn_fake_quantize(w, bits), _old_rtn(w, bits))


@pytest.mark.parametrize("gran", ["per_output_channel", "per_input_channel", "per_tensor", "per_group"])
def test_rtn_granularities_hit_grid(gran):
    w = torch.randn(32, 256)
    q = rtn_fake_quantize(w, 4, gran, group_size=128)
    assert q.shape == w.shape
    # per-output-channel error must be no larger than per-tensor error
    if gran == "per_tensor":
        assert (q - w).abs().mean() >= (rtn_fake_quantize(w, 4) - w).abs().mean()
    # each scale group holds at most 2^bits distinct levels
    if gran == "per_output_channel":
        assert max(len(torch.unique(row)) for row in q) <= 16


class TinyBlocks(torch.nn.Module):
    """Mimics HF layout: model.model.layers[i].{self_attn.q_proj, mlp.up_proj}."""

    def __init__(self, d=16, n_layers=3):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(50, d)
        self.model.layers = torch.nn.ModuleList()
        for _ in range(n_layers):
            blk = torch.nn.Module()
            blk.self_attn = torch.nn.Module()
            blk.self_attn.q_proj = torch.nn.Linear(d, d, bias=False)
            blk.mlp = torch.nn.Module()
            blk.mlp.up_proj = torch.nn.Linear(d, 2 * d, bias=False)
            blk.mlp.down_proj = torch.nn.Linear(2 * d, d, bias=False)
            blk.forward = (lambda b: (lambda x: x + b.mlp.down_proj(torch.relu(b.mlp.up_proj(b.self_attn.q_proj(x))))))(blk)
            self.model.layers.append(blk)
        self.lm_head = torch.nn.Linear(d, 50, bias=False)

    def forward(self, input_ids):
        x = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            x = blk(x)
        return self.lm_head(x)


def _snapshot(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


def test_quantized_model_restores_exactly():
    torch.manual_seed(0)
    m = TinyBlocks()
    before = _snapshot(m)
    with quantized_model(m, 4, "per_input_channel") as names:
        assert len(names) == 9  # 3 blocks x (q, up, down); lm_head/embeddings excluded
        assert not torch.equal(m.model.layers[0].mlp.up_proj.weight, before["model.layers.0.mlp.up_proj.weight"])
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_magnitude_and_wanda_sparsity():
    w = torch.randn(40, 100)
    assert (magnitude_prune_weight(w, 0.5) == 0).float().mean() == pytest.approx(0.5, abs=0.01)
    norms = torch.rand(100) + 0.1
    pw = wanda_prune_weight(w, norms, 0.4)
    assert ((pw == 0).sum(1) == 40).all()  # exactly 40% per output row
    # Wanda keeps weights on high-norm inputs that magnitude alone would drop
    norms2 = torch.ones(100)
    norms2[0] = 1e6
    w2 = torch.ones(4, 100)
    w2[:, 0] = 1e-3
    assert (wanda_prune_weight(w2, norms2, 0.5)[:, 0] != 0).all()


@pytest.mark.parametrize("sequential", [True, False])
def test_pruned_model_wanda_restores(sequential):
    torch.manual_seed(0)
    m = TinyBlocks()
    before = _snapshot(m)
    calib = [torch.randint(0, 50, (2, 12)) for _ in range(3)]
    with pruned_model(m, 0.5, "wanda", calib, sequential=sequential) as info:
        assert info["realized_sparsity"] == pytest.approx(0.5, abs=0.01)
        m(torch.randint(0, 50, (1, 5)))
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k]), k


# ---------------------------------------------------------------------- data

@pytest.mark.parametrize("n", [5000, 2048, 2049, 100])
def test_sliding_windows_score_each_token_once(n):
    ids = list(range(n))
    wins = make_windows(ids, "sliding", 2048, 512)
    scored = [t for w in wins for t in w.input_ids[w.score_start:]]
    assert scored == ids
    assert all(len(w.input_ids) <= 2048 for w in wins)
    assert all(w.score_start >= 1536 for w in wins[1:] if len(ids) > 2048)


def test_chunked_windows():
    wins = make_windows(list(range(1000)), "chunked", 256)
    assert [len(w.input_ids) for w in wins] == [256, 256, 256, 232]
    assert all(w.score_start == 0 for w in wins)


def test_panel_has_27_canonical_languages_despite_alias():
    from src.data_utils import PANEL_27, PANEL_LANGS, canonical_languages

    assert len(PANEL_LANGS) == 27 and len(set(PANEL_LANGS)) == 27
    assert "cmn_Hans" in PANEL_27 and "cmn_Hans" not in PANEL_LANGS
    assert canonical_languages(["eng_Latn", "zho_Hans", "cmn_Hans"]) == ["eng_Latn", "zho_Hans"]
    assert canonical_languages(list(PANEL_27)) == PANEL_LANGS
