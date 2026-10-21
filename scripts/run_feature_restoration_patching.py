"""Causal test: do the SAE features that RTN quantization damages matter for
language modelling? (Restoration form of idea 4 in reports/final_audit.md §2.)

Duan (2026) measures *which* features fail to survive quantization but leaves
causal validation as future work; Deng et al. (2025) ablate language features
in the FP model, which is a different perturbation from quantization. Here we
go the other way: run the INT6 model, and at Gemma Scope layer 12 splice the
FP value of a chosen feature set S back in,

    resid_q  ->  resid_q + (f_FP[S] - f_q[S]) @ W_dec[S]

at every non-BOS position. Only S's decoded contribution changes; the INT6
SAE error term and every other feature are kept. The outcome is the fraction
of the INT6 cross-entropy increase that the restoration recovers,

    recovery(S) = (CE_q - CE_patched) / (CE_q - CE_FP),

per language and pooled, with bootstrap CIs over sequences (paired across
conditions, stratified by language when pooling).

Feature sets S:
  nonsurvived          active features with c_j <= 0.9 under INT6 (Duan's
                       all-token Pearson; NaN, i.e. never fires under INT6,
                       counts as non-survived). Read from the per-feature npz
                       written by run_phase0_formal_replication.py, or
                       recomputed on a disjoint WikiText-2 slice.
  random_matched_s<k>  equal-size sets drawn from the *survived* active
                       features, matched to the non-survived set on
                       (log firing rate, log peak activation) bins; several
                       seeds. Weak by construction: survived features barely
                       change under INT6, so restoring them recovers ~0.
  damage_matched_s<k>  equal-size sets drawn from *all* active features
                       (the non-survived ones included), matched on (log
                       damage energy, log firing rate), where damage energy
                       = sum_t ||(f_FP - f_q)_tj W_dec_j||^2 on the WikiText-2
                       selection slice. Asks whether non-survival (low c_j)
                       matters beyond the sheer size of the change.
  all_features         every SAE feature: the most any feature-level patch
                       can do.
  full_resid           resid_q -> resid_FP at every position incl. BOS, i.e.
                       all features *plus* the error term: the ceiling for
                       any layer-12 intervention.
  selective            (FLORES only) the language's own selective features
                       (Deng S(f) >= shuffled-null threshold, peak language
                       = this language; tagged on FLORES *dev*, evaluated on
                       *devtest*), with rate/peak-matched random controls
                       drawn from the language's non-selective features.

Why all_features is not 100% in the default run: INT6 also perturbs layers
13-25, which no layer-12 patch can undo, and the INT6 SAE error term differs
from the FP one. `full_resid` measures the first effect, the gap between
`full_resid` and `all_features` the second; recoveries are also reported as a
fraction of the `full_resid` ceiling. With `--quant_scope upto_layer` only
layers 0..12 are quantized, so every bit of damage is mediated by the layer-12
residual and `full_resid` recovers exactly 100% (a built-in check on the hook,
the caching and the position alignment).

Scoring: BOS is prepended to every sequence. Neither the BOS position's SAE
features (outside Gemma Scope's training distribution) nor the prediction
made *at* BOS are scored, and feature patches never touch BOS, so every
scored prediction comes from a position the patch can reach.

Example (gnode004):
  python scripts/run_feature_restoration_patching.py --tag gemma-2-2b_int6
  python scripts/run_feature_restoration_patching.py --tag gemma-2-2b_int6_upto12 --quant_scope upto_layer

Outputs:
  reports/restoration_patching_<tag>.json            summary + bootstrap CIs
  reports/per_feature/restoration_<tag>.npz          per-sequence NLL sums per
                                                     condition, the feature sets and
                                                     the per-feature damage energy
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

# Prevent CUDA allocator fragmentation on constrained GPUs (e.g. 11GB RTX 2080 Ti)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src.data_utils import PANEL_27, load_sentences, load_wikitext_token_stream, make_windows
from src.feature_stats import SurvivalAccumulator, metrics_from_state
from src.pipeline import ModelConfig, load_model_and_tokenizer
from src.rtn_quant import quantized_model, rtn_fake_quantize, staged_weights
from src.sae_models import JumpReLUSAE
from src.survival import compute_shuffled_null_threshold, filter_supported_features, selectivity_score

LANGS = [k for k, v in PANEL_27.items() if k == v.code]  # drop the cmn_Hans alias
WIKI = "wikitext2"


def parse_list(s: str, typ=str) -> list:
    return [typ(x) for x in s.split(",") if x.strip()] if s else []


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def flores_windows(tokenizer, lang: str, split: str, n_tokens: int, seq_len: int):
    """First `n_tokens` (rounded down to whole sequences) of the language's
    FLORES split, sentences joined by newlines, as fixed-length sequences."""
    ids = tokenizer("\n".join(load_sentences(lang, split)), add_special_tokens=False)["input_ids"]
    if len(ids) < n_tokens:
        print(f"  [warn] {lang} {split}: only {len(ids)} tokens < {n_tokens}")
    ids = ids[:n_tokens]
    return make_windows(ids[:len(ids) - len(ids) % seq_len], "chunked", seq_len)


# ---------------------------------------------------------------------------
# Hook
# ---------------------------------------------------------------------------

class Patcher:
    """Forward hook on `model.model.layers[layer]` (Gemma Scope resid_post).

    mode None:        capture only (`self.captured` = resid_post).
    mode "features":  resid[1:] += (f_FP[:, S] - f_q[:, S]) @ W_dec[S], with
                      f_q encoded from the live (compressed) residual and
                      f_FP from the cache; BOS (position 0) untouched. S
                      empty is an exact no-op.
    mode "full":      resid -> cached FP resid at every position.
    """

    def __init__(self, model, layer: int, sae, sae_dtype):
        self.block = model.model.layers[layer]
        self.sae, self.sae_dtype = sae, sae_dtype
        self.mode = None
        self.S = None  # LongTensor of feature ids, on the SAE's device
        self.f_fp = None  # [T-1, d_sae] FP features at non-BOS positions
        self.resid_fp = None  # [T, d_model]
        self.captured = None

    def _hook(self, module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        self.captured = h.detach()
        if self.mode is None:
            return None
        if self.mode == "full":
            if self.resid_fp.shape != h.shape[1:]:
                raise RuntimeError(f"cached FP resid {tuple(self.resid_fp.shape)} vs live {tuple(h.shape)}")
            new = self.resid_fp.to(h.device, h.dtype).unsqueeze(0)
        elif self.mode == "features":
            r = h[0, 1:]
            f_q = self.sae.encode(r.to(self.sae_dtype)).index_select(1, self.S)
            delta = (self.f_fp.index_select(1, self.S) - f_q) @ self.sae.W_dec.index_select(0, self.S)
            new = h.clone()
            new[0, 1:] = (r.to(delta.dtype) + delta).to(h.dtype)
        else:
            raise ValueError(f"unknown patch mode {self.mode!r}")
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    @contextmanager
    def attached(self):
        handle = self.block.register_forward_hook(self._hook)
        try:
            yield self
        finally:
            handle.remove()
            self.mode = None


@torch.no_grad()
def forward(model, ids: list[int], bos_id: int, device, with_loss: bool) -> float:
    """One sequence, BOS prepended. Returns the summed NLL of the predictions
    made at positions 1..T-2 (targets 2..T-1), i.e. excluding the prediction
    made at BOS."""
    x = torch.tensor([[bos_id] + list(ids)], device=device)
    T = x.shape[1]
    if not with_loss:
        model(input_ids=x, logits_to_keep=1, use_cache=False)
        return 0.0
    logits = model(input_ids=x, logits_to_keep=T - 1, use_cache=False).logits[0, :-1]
    nll = float(torch.nn.functional.cross_entropy(logits, x[0, 2:], reduction="sum"))
    del logits
    return nll


def _layer_of(name: str) -> int | None:
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


@contextmanager
def int_model(model, bits: int, granularity: str, scope: str, layer: int):
    """RTN via src/rtn_quant (CPU-staged, restored on exit). scope "all" is
    exactly `quantized_model`; "upto_layer" quantizes blocks 0..layer only."""
    if scope == "all":
        with quantized_model(model, bits, granularity) as names:
            yield names
        return
    if scope != "upto_layer":
        raise ValueError(f"unknown quant scope {scope!r}")

    def tf(name, w):
        li = _layer_of(name)
        return rtn_fake_quantize(w, bits, granularity) if li is not None and li <= layer else w

    with staged_weights(model, tf) as names:
        yield [n for n in names if (_layer_of(n) is not None and _layer_of(n) <= layer)]


# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------

def _matched_draw(target, pool, x, y, rng, n_bins: int):
    """Equal-size random draw from `pool`, matched to `target` feature by
    feature on two per-feature covariates `x`, `y` (arrays over all
    features, already on the matching scale).

    Each target feature draws, without replacement, a random pool feature
    from its own 2-D quantile bin (edges from target + pool); when that bin
    is exhausted it takes the nearest remaining pool feature in standardized
    (x, y) space. `pool` may overlap `target`. Returns (sorted ids,
    n_fallback, per-target |dx|, per-target |dy|).
    """
    ref = np.concatenate([target, pool])
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    bx = np.digitize(x, np.quantile(x[ref], qs))
    by = np.digitize(y, np.quantile(y[ref], qs))
    zx = (x - x[ref].mean()) / (x[ref].std() + 1e-12)
    zy = (y - y[ref].mean()) / (y[ref].std() + 1e-12)
    bins: dict[tuple[int, int], list[int]] = {}
    for f in rng.permutation(pool):
        bins.setdefault((bx[f], by[f]), []).append(int(f))
    avail = np.zeros(len(x), dtype=bool)
    avail[pool] = True
    chosen, n_fallback, dx, dy = [], 0, [], []
    for t in rng.permutation(target):
        pick = None
        lst = bins.get((bx[t], by[t]), [])
        while lst:
            c = lst.pop()
            if avail[c]:
                pick = c
                break
        if pick is None:
            cand = np.flatnonzero(avail)
            pick = int(cand[np.argmin((zx[cand] - zx[t]) ** 2 + (zy[cand] - zy[t]) ** 2)])
            n_fallback += 1
        avail[pick] = False
        chosen.append(pick)
        dx.append(abs(x[pick] - x[t]))
        dy.append(abs(y[pick] - y[t]))
    return np.sort(np.array(chosen, dtype=np.int64)), n_fallback, dx, dy


def _check_sizes(target, pool):
    target, pool = np.asarray(target, dtype=np.int64), np.asarray(pool, dtype=np.int64)
    if len(target) and len(pool) < len(target):
        raise ValueError(f"pool of {len(pool)} features cannot match a set of {len(target)}")
    return target, pool


def matched_random_set(target, pool, rate, peak, rng, n_bins: int = 10):
    """Equal-size random set from `pool`, matched to `target` feature by
    feature on (log firing rate, log peak activation); see `_matched_draw`.
    Returns (sorted ids, matching-quality dict)."""
    target, pool = _check_sizes(target, pool)
    if len(target) == 0:
        return target, {"n": 0}
    lr, lp = np.log10(rate + 1e-9), np.log10(peak + 1e-9)
    ids, n_fallback, d_lr, d_lp = _matched_draw(target, pool, lr, lp, rng, n_bins)
    return ids, {
        "n": len(ids), "n_fallback_nearest": n_fallback,
        "median_abs_dlog10_rate": round(float(np.median(d_lr)), 4),
        "median_abs_dlog10_peak": round(float(np.median(d_lp)), 4),
    }


def damage_matched_random_set(target, pool, energy, rate, rng, n_bins: int = 10):
    """Equal-size random set from `pool`, matched to `target` feature by
    feature on (log damage energy, log firing rate); see `_matched_draw`.

    `energy[j]` = sum over positions of ||(f_FP - f_q)_j W_dec_j||^2, the
    energy of feature j's term in the restoration patch. A control that
    changes as much as the target is the fair comparison for "do the
    *non-survived* features matter", since restoring a feature that barely
    changed recovers nothing whatever its role. Features with zero energy
    are floored at 1e-12 x the largest energy in target + pool before
    taking logs. Returns (sorted ids, matching-quality dict)."""
    target, pool = _check_sizes(target, pool)
    if len(target) == 0:
        return target, {"n": 0}
    energy = np.asarray(energy, dtype=np.float64)
    floor = 1e-12 * max(float(energy[np.concatenate([target, pool])].max()), 1e-300)
    le, lr = np.log10(np.maximum(energy, floor)), np.log10(rate + 1e-9)
    ids, n_fallback, d_le, d_lr = _matched_draw(target, pool, le, lr, rng, n_bins)
    return ids, {
        "n": len(ids), "n_fallback_nearest": n_fallback,
        "median_abs_dlog10_energy": round(float(np.median(d_le)), 4),
        "median_abs_dlog10_rate": round(float(np.median(d_lr)), 4),
        "energy_ratio_control_to_target": round(float(energy[ids].sum() / max(energy[target].sum(), 1e-300)), 4),
    }


@torch.no_grad()
def encode_windows(model, patcher, windows, bos_id, device):
    """FP features at non-BOS positions, one dense [T-1, d_sae] per window."""
    for w in windows:
        forward(model, w.input_ids, bos_id, device, with_loss=False)
        yield patcher.sae.encode(patcher.captured[0, 1:].to(patcher.sae_dtype)).float()


def recompute_damage(model, patcher, windows, bos_id, device, args) -> dict:
    """Duan's c_j on WikiText-2 windows disjoint from the evaluation slice
    (same protocol as the phase-0 runner's chunked mode), plus each
    feature's damage energy sum_t ||(f_FP - f_q)_tj W_dec_j||^2 on the same
    windows, i.e. the energy of its term in the restoration patch."""
    W_dec = patcher.sae.W_dec
    acc = SurvivalAccumulator(W_dec.shape[0], device)
    sq_diff = torch.zeros(W_dec.shape[0], dtype=torch.float64, device=device)
    fp = [f.to_sparse().cpu() for f in encode_windows(model, patcher, windows, bos_id, device)]
    with int_model(model, args.bits, args.granularity, args.quant_scope, args.layer):
        for wi, f in enumerate(encode_windows(model, patcher, windows, bos_id, device)):
            a = fp[wi].to(device).to_dense()
            acc.update(a, f)
            sq_diff += ((a.double() - f.double()) ** 2).sum(0)
    m = metrics_from_state(acc.state(), args.active_rate)
    energy = (sq_diff * (W_dec.detach().double() ** 2).sum(1).to(device)).cpu().numpy()
    return {k: m[k] for k in ("active", "firing_rate_fp", "peak_act_fp", "pearson_all")} | {"damage_energy": energy}


def load_damage(path: Path, key: str) -> dict:
    z = np.load(path)
    if key not in z.files:
        raise KeyError(f"{path} has no {key}; rerun phase 0 with these bits/granularity")
    return {"active": z["active"].astype(bool), "firing_rate_fp": z["firing_rate_fp"],
            "peak_act_fp": z["peak_act_fp"], "pearson_all": z[key].astype(np.float64)}


def tag_selective(model, patcher, tokenizer, langs, bos_id, device, args) -> tuple[dict, dict]:
    """Per-language selective features on FLORES dev, following
    run_phase1_selectivity_pipeline.py (Deng S(f), support filter, shuffled
    null on the first 6 languages' first 500 tokens), except that BOS is
    prepended and its position excluded. Also returns per-language firing
    rate and peak (for matching the selective-set controls)."""
    rates, pos, peaks, null_sample = [], [], [], []
    for lang in langs:
        wins = flores_windows(tokenizer, lang, "dev", args.tag_tokens, args.tag_chunk_len)
        feats = torch.cat(list(encode_windows(model, patcher, wins, bos_id, device))).cpu().numpy()
        rates.append((feats > 0).mean(0))
        pos.append((feats > 0).sum(0))
        peaks.append(feats.max(0))
        if len(null_sample) < 6:
            null_sample.append(feats[:500])
    rate, pos = np.stack(rates), np.stack(pos)
    s, peak_idx = selectivity_score(rate)
    supported = filter_supported_features(rate, pos, 0.001, min(50, max(3, int(args.tag_tokens * 0.01))))
    thr = args.selectivity_threshold
    if thr is None:
        thr = compute_shuffled_null_threshold(null_sample, n_permutations=20, percentile=95.0)
    sel = supported & (s >= thr)
    sets = {lang: np.flatnonzero(sel & (peak_idx == i)) for i, lang in enumerate(langs)}
    stats = {lang: {"rate": rates[i], "peak": peaks[i]} for i, lang in enumerate(langs)}
    print(f"  selectivity threshold {thr:.3f}; selective per language: "
          + ", ".join(f"{k}={len(v)}" for k, v in sets.items()))
    return sets, stats | {"_threshold": float(thr)}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def boot_indices(strata: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """[n_boot, n_seq] resampling indices, resampling within each stratum."""
    out = np.empty((n_boot, len(strata)), dtype=np.int64)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        out[:, idx] = rng.choice(idx, size=(n_boot, len(idx)))
    return out


def _rec(fp, q, p):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (q - p) / (q - fp)


def recovery(fp, q, p, idx, ceiling=None) -> dict:
    """fp, q: per-sequence NLL sums [n]; p: [n] or [n_sets, n] (averaged
    over sets per sequence). Point estimate on the full sample, percentile
    95% CI from the paired bootstrap `idx`."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim == 2:
        p = p.mean(0)
    pt = float(_rec(fp.sum(), q.sum(), p.sum()))
    bs = _rec(fp[idx].sum(1), q[idx].sum(1), p[idx].sum(1))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    out = {"recovery": round(pt, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}
    if ceiling is not None:
        out["recovery_of_l12_ceiling"] = round(float(_rec(ceiling.sum(), q.sum(), p.sum())), 5)
    return out


def difference(fp, q, p_a, p_b, idx) -> dict:
    """recovery(a) - recovery(b) with paired bootstrap CI and the one-sided
    bootstrap p-value for a <= b."""
    p_a, p_b = (np.asarray(x, dtype=np.float64) for x in (p_a, p_b))
    p_a = p_a.mean(0) if p_a.ndim == 2 else p_a
    p_b = p_b.mean(0) if p_b.ndim == 2 else p_b
    pt = _rec(fp.sum(), q.sum(), p_a.sum()) - _rec(fp.sum(), q.sum(), p_b.sum())
    bs = _rec(fp[idx].sum(1), q[idx].sum(1), p_a[idx].sum(1)) - _rec(fp[idx].sum(1), q[idx].sum(1), p_b[idx].sum(1))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return {"diff": round(float(pt), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "p_one_sided": round(float(np.mean(bs <= 0)), 4)}


def summarize_group(nll: dict, datasets: list[str], n_tok: dict, n_boot: int, rng) -> dict:
    """Pools `datasets` (each one a stratum) and reports every condition run
    on all of them."""
    cat = lambda c: np.concatenate([nll[d][c] for d in datasets], axis=-1)  # noqa: E731
    strata = np.concatenate([np.full(len(nll[d]["fp"]), i) for i, d in enumerate(datasets)])
    idx = boot_indices(strata, n_boot, rng)
    fp, q = cat("fp"), cat("int")
    ntok = sum(n_tok[d] for d in datasets)
    common = set.intersection(*(set(nll[d]) for d in datasets))
    ceiling = cat("full_resid") if "full_resid" in common else None
    out = {"datasets": datasets, "n_seqs": int(len(fp)), "n_tokens": int(ntok),
           "ce_fp": round(float(fp.sum() / ntok), 5), "ce_int": round(float(q.sum() / ntok), 5),
           "delta_ce": round(float((q.sum() - fp.sum()) / ntok), 5), "conditions": {}}
    for c in ("full_resid", "all_features", "nonsurvived", "selective"):
        if c in common:
            out["conditions"][c] = recovery(fp, q, cat(c), idx, ceiling)
    for base, rand in (("nonsurvived", "random_matched"), ("nonsurvived", "damage_matched"),
                       ("selective", "selective_random")):
        seeds = sorted(c for c in common if c.startswith(rand + "_s"))
        if not seeds:
            continue
        stack = np.stack([cat(c) for c in seeds])
        out["conditions"][rand] = recovery(fp, q, stack, idx, ceiling) | {
            "per_seed": [round(float(_rec(fp.sum(), q.sum(), s.sum())), 5) for s in stack]}
        if base in common:
            out[f"{base}_minus_{rand}"] = difference(fp, q, cat(base), stack, idx)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_id", default="unsloth/gemma-2-2b")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--sae_l0", default="average_l0_82")
    ap.add_argument("--bits", type=int, default=6)
    ap.add_argument("--granularity", default="per_output_channel")
    ap.add_argument("--quant_scope", choices=["all", "upto_layer"], default="all",
                    help="'upto_layer' quantizes blocks 0..layer only, so full_resid recovers exactly 100%%")
    ap.add_argument("--languages", type=parse_list, default=LANGS)
    ap.add_argument("--tokens_per_lang", type=int, default=8192, help="FLORES devtest tokens per language")
    ap.add_argument("--wikitext_tokens", type=int, default=32768)
    ap.add_argument("--wikitext_offset", type=int, default=50_000,
                    help="skip the WikiText-2 test prefix the phase-0 c_j were measured on")
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--damage_source", choices=["auto", "npz", "recompute"], default="auto")
    ap.add_argument("--damage_npz", default="reports/per_feature/phase0_gemma-2-2b_chunked_L12_jumprelu.npz")
    ap.add_argument("--recompute_tokens", type=int, default=50_000,
                    help="WikiText-2 test prefix used to recompute c_j (chunked, L=256)")
    ap.add_argument("--survival_threshold", type=float, default=0.9)
    ap.add_argument("--active_rate", type=float, default=0.001)
    ap.add_argument("--n_random_seeds", type=int, default=5)
    ap.add_argument("--match_bins", type=int, default=10)
    ap.add_argument("--no_selective", action="store_true")
    ap.add_argument("--tag_tokens", type=int, default=1500, help="FLORES dev tokens per language for tagging")
    ap.add_argument("--tag_chunk_len", type=int, default=128)
    ap.add_argument("--selectivity_threshold", type=float, default=None,
                    help="fixed S(f) cutoff; default: shuffled-null 95th percentile")
    ap.add_argument("--no_full_resid", action="store_true", help="skip the full-resid ceiling (saves FP resid cache)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model_dtype", default="bfloat16")
    ap.add_argument("--sae_dtype", default="float32")
    ap.add_argument("--attn_impl", default="eager", help="Gemma-2 soft-caps attention logits only under eager")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import transformers
    from packaging.version import Version
    if Version(transformers.__version__) < Version("4.50"):
        raise RuntimeError(f"transformers {transformers.__version__} lacks `logits_to_keep`; need >=4.50")
    tag = args.tag or f"gemma-2-2b_int{args.bits}" + ("" if args.quant_scope == "all" else f"_upto{args.layer}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    sae_dtype = getattr(torch, args.sae_dtype)
    unknown = [l for l in args.languages if l not in PANEL_27]
    if unknown:
        raise ValueError(f"unknown languages {unknown}")
    t_start = time.time()
    log = {"stage": "feature_restoration_patching", "tag": tag, "config": vars(args) | {"device": device},
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    print(f"[setup] {args.model_id} on {device}, RTN INT{args.bits} {args.granularity}, scope={args.quant_scope}")
    cfg = ModelConfig(model_id=args.model_id, layer=args.layer, dtype=getattr(torch, args.model_dtype),
                      device=device, attn_implementation=args.attn_impl)
    model, tokenizer = load_model_and_tokenizer(cfg)
    sae = JumpReLUSAE.from_gemma_scope(layer=args.layer, l0=args.sae_l0, cache_dir="data/hf_cache")
    sae = sae.to(device, sae_dtype)
    d_sae = sae.W_dec.shape[0]
    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        raise ValueError("tokenizer has no BOS token")
    patcher = Patcher(model, args.layer, sae, sae_dtype)
    n_hooks_before = len(patcher.block._forward_hooks)

    with patcher.attached():
        # 1. Damage: which features did not survive?
        npz = REPO_ROOT / args.damage_npz
        suffix = "" if args.granularity == "per_output_channel" else f"_{args.granularity}"
        use_npz = args.damage_source == "npz" or (args.damage_source == "auto" and npz.exists())
        if use_npz and args.quant_scope != "all":
            print("  [note] phase-0 c_j were measured with every layer quantized; recomputing for this scope")
            use_npz = False
        # The damage energy (for the damage-matched controls) needs f_q, which
        # the phase-0 npz does not store, so the WikiText-2 selection slice is
        # always run; with the npz it only supplies the energy.
        if args.wikitext_offset < args.recompute_tokens:
            raise ValueError("--wikitext_offset must be >= --recompute_tokens (disjoint selection/eval text)")
        stream = load_wikitext_token_stream(tokenizer, "test", args.recompute_tokens)
        recomputed = recompute_damage(model, patcher, make_windows(stream, "chunked", 256), bos_id, device, args)
        log["damage_energy_source"] = f"wikitext-2 test[:{args.recompute_tokens}]"
        if use_npz:
            dmg = load_damage(npz, f"RTN_INT{args.bits}{suffix}__pearson_all")
            dmg["damage_energy"] = recomputed["damage_energy"]
            log["damage_source"] = str(npz.relative_to(REPO_ROOT))
        else:
            dmg = recomputed
            log["damage_source"] = f"recomputed on wikitext-2 test[:{args.recompute_tokens}]"
        if len(dmg["active"]) != d_sae:
            raise ValueError(f"damage arrays have {len(dmg['active'])} features, SAE has {d_sae}")
        c = dmg["pearson_all"]
        act = dmg["active"]
        survived = act & (c > args.survival_threshold)  # NaN compares False
        nonsurv = np.flatnonzero(act & ~survived)
        pool = np.flatnonzero(survived)
        pool_name = "survived"
        if len(pool) < len(nonsurv):
            print(f"  [warn] {len(pool)} survived < {len(nonsurv)} non-survived; drawing controls from all active")
            pool, pool_name = np.flatnonzero(act), "all_active"
        sets = {"all_features": np.arange(d_sae), "nonsurvived": nonsurv}
        set_info = {"n_active": int(act.sum()), "n_nonsurvived": int(len(nonsurv)),
                    "nonsurvived_pct_of_active": round(100 * len(nonsurv) / max(int(act.sum()), 1), 3),
                    "control_pool": pool_name, "random_matched": {}}
        for k in range(args.n_random_seeds):
            ids, q = matched_random_set(nonsurv, pool, dmg["firing_rate_fp"], dmg["peak_act_fp"],
                                        np.random.default_rng([args.seed, k]), args.match_bins)
            sets[f"random_matched_s{k}"] = ids
            set_info["random_matched"][f"s{k}"] = q | {
                "overlap_with_nonsurvived": int(np.intersect1d(ids, nonsurv).size)}
        # Stronger control: equal-size sets that change as much as the
        # non-survived set (damage energy x rate), drawn from *all* active
        # features, so the target's own features may be drawn (overlap logged).
        energy = dmg["damage_energy"]
        act_ids = np.flatnonzero(act)
        set_info["damage_energy"] = {
            "nonsurvived_share_of_active": round(float(energy[nonsurv].sum() / max(energy[act_ids].sum(), 1e-300)), 4),
            "median_log10_nonsurvived": round(float(np.median(np.log10(energy[nonsurv] + 1e-30))), 4)
            if len(nonsurv) else None,
            "median_log10_survived": round(float(np.median(np.log10(energy[survived] + 1e-30))), 4)
            if survived.any() else None,
        }
        set_info["damage_matched"] = {"control_pool": "all_active"}
        for k in range(args.n_random_seeds):
            ids, q = damage_matched_random_set(nonsurv, act_ids, energy, dmg["firing_rate_fp"],
                                               np.random.default_rng([args.seed, 2000, k]), args.match_bins)
            sets[f"damage_matched_s{k}"] = ids
            set_info["damage_matched"][f"s{k}"] = q | {
                "overlap_with_nonsurvived": int(np.intersect1d(ids, nonsurv).size)}
        print(f"  {len(nonsurv)} / {int(act.sum())} active features non-survived ({log['damage_source']})")

        # 2. Language-selective sets (FLORES dev), own-language controls.
        lang_sets = {}
        if not args.no_selective and args.languages:
            print("[tagging] FLORES dev selectivity")
            sel, stats = tag_selective(model, patcher, tokenizer, args.languages, bos_id, device, args)
            set_info["selectivity_threshold"] = stats.pop("_threshold")
            set_info["selective"] = {}
            for i, lang in enumerate(args.languages):
                s_l = sel[lang]
                pool_l = np.setdiff1d(np.flatnonzero(stats[lang]["rate"] > 0), s_l)
                lang_sets[lang] = {"selective": s_l}
                info = {"n": int(len(s_l)), "n_nonsurvived": int(np.intersect1d(s_l, nonsurv).size)}
                for k in range(args.n_random_seeds):
                    ids, q = matched_random_set(s_l, pool_l, stats[lang]["rate"], stats[lang]["peak"],
                                                np.random.default_rng([args.seed, 1000 + i, k]), args.match_bins)
                    lang_sets[lang][f"selective_random_s{k}"] = ids
                    info[f"random_s{k}"] = q
                set_info["selective"][lang] = info
        log["feature_sets"] = set_info

        # 3. Evaluation data and the FP pass (loss + feature / resid cache).
        data = {}
        for lang in args.languages:
            data[lang] = flores_windows(tokenizer, lang, "devtest", args.tokens_per_lang, args.seq_len)
        if args.wikitext_tokens:
            wt = load_wikitext_token_stream(tokenizer, "test", args.wikitext_offset + args.wikitext_tokens)
            wt = wt[args.wikitext_offset:]
            data[WIKI] = make_windows(wt[:len(wt) - len(wt) % args.seq_len], "chunked", args.seq_len)
        data = {d: w for d, w in data.items() if w}
        n_tok = {d: sum(len(w.input_ids) - 1 for w in wins) for d, wins in data.items()}  # scored targets

        nll = {d: {} for d in data}
        fp_feats = {d: [] for d in data}
        fp_resid = {d: [] for d in data}
        t0 = time.time()
        for d, wins in data.items():
            out = []
            for w in wins:
                out.append(forward(model, w.input_ids, bos_id, device, with_loss=True))
                resid = patcher.captured[0]
                fp_feats[d].append(sae.encode(resid[1:].to(sae_dtype)).float().to_sparse().cpu())
                if not args.no_full_resid:
                    fp_resid[d].append(resid.to("cpu", copy=True))
            nll[d]["fp"] = np.array(out)
        print(f"[FP] {sum(len(w) for w in data.values())} sequences, {sum(n_tok.values())} scored tokens "
              f"({time.time() - t0:.0f}s)")

        # 4. Compressed model: baseline + every restoration.
        def conditions_for(d):
            yield "int", None
            if not args.no_full_resid:
                yield "full_resid", "full"
            yield from sets.items()
            yield from lang_sets.get(d, {}).items()

        with int_model(model, args.bits, args.granularity, args.quant_scope, args.layer) as qnames:
            log["n_quantized_modules"] = len(qnames)
            for d, wins in data.items():
                t0 = time.time()
                for cname, S in conditions_for(d):
                    if S is None:
                        patcher.mode = None
                    elif isinstance(S, str):
                        patcher.mode = S
                    else:
                        patcher.mode = "features"
                        patcher.S = torch.as_tensor(S, dtype=torch.long, device=device)
                    out = []
                    for wi, w in enumerate(wins):
                        if patcher.mode == "features":
                            patcher.f_fp = fp_feats[d][wi].to(device).to_dense().to(sae_dtype)
                        elif patcher.mode == "full":
                            patcher.resid_fp = fp_resid[d][wi]
                        out.append(forward(model, w.input_ids, bos_id, device, with_loss=True))
                    nll[d][cname] = np.array(out)
                    patcher.mode = None
                fp_, q_ = nll[d]["fp"].sum(), nll[d]["int"].sum()
                msg = " ".join(f"{c}={_rec(fp_, q_, nll[d][c].sum()):.3f}"
                               for c in ("full_resid", "all_features", "nonsurvived", "random_matched_s0",
                                         "damage_matched_s0", "selective")
                               if c in nll[d])
                print(f"  {d:<10} dCE={(q_ - fp_) / n_tok[d]:+.4f}  recovery: {msg}  [{time.time() - t0:.0f}s]")
    if len(patcher.block._forward_hooks) != n_hooks_before:
        raise RuntimeError("restoration hook was not removed")

    # 5. Statistics: per dataset, pooled FLORES, per tier.
    res = {}
    for d in data:
        res[d] = summarize_group(nll, [d], n_tok, args.n_boot, rng)
    flores = [d for d in data if d != WIKI]
    if len(flores) > 1:
        res["flores_pooled"] = summarize_group(nll, flores, n_tok, args.n_boot, rng)
    for tier in ("high", "mid", "low"):
        ds = [d for d in flores if PANEL_27[d].tier == tier]
        if ds:
            res[f"tier_{tier}"] = summarize_group(nll, ds, n_tok, args.n_boot, rng)
    log["results"] = res
    log["languages"] = {d: {"name": PANEL_27[d].name, "tier": PANEL_27[d].tier, "script": PANEL_27[d].script}
                        for d in flores}
    if "full_resid" in nll[next(iter(nll))]:
        ceil = {d: res[d]["conditions"]["full_resid"]["recovery"] for d in data}
        log["full_resid_ceiling_min"] = min(ceil.values())
        if args.quant_scope == "upto_layer" and abs(log["full_resid_ceiling_min"] - 1) > 0.02:
            print("  [CHECK] full_resid should recover ~100% under --quant_scope upto_layer")

    out_dir = REPO_ROOT / "reports" / "per_feature"
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {f"nll__{d}__{c}": v for d, conds in nll.items() for c, v in conds.items()}
    arrays |= {f"set__{k}": v for k, v in sets.items() if k != "all_features"}
    arrays |= {f"set__{k}__{lang}": v for lang, ls in lang_sets.items() for k, v in ls.items()}
    arrays |= {f"ntok__{d}": np.array(v) for d, v in n_tok.items()}
    arrays["damage_energy"] = dmg["damage_energy"]
    np.savez_compressed(out_dir / f"restoration_{tag}.npz", **arrays)
    log["seconds"] = round(time.time() - t_start, 1)
    log["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out_path = REPO_ROOT / "reports" / f"restoration_patching_{tag}.json"
    out_path.write_text(json.dumps(log, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
