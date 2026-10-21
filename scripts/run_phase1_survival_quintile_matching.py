"""Phase 1 Core Quantization Survival: selective vs matched universal features (RQ1 - RQ2).

Formal implementation of Section 4.3 (Phase 1: Compression-Survival by Selectivity and Resource Level):
- Evaluates on held-out FLORES-200 `devtest` tokens (strict train/test separation from `dev` tagging).
- Applies RTN fake quantization across bit-widths (focusing on INT7 and INT6).
- Scores every selective feature (all of them, not the top-5 per language) on its peak language's
  devtest tokens, with all three src/survival.py metrics (all-token Pearson c_j, active-conditioned
  Pearson, Jaccard firing overlap) accumulated in a streaming fashion (src/feature_stats.py).
- Critical Control: each selective unit is matched, without replacement, to a universal feature
  scored on the SAME peak-language tokens, matched on log firing rate AND log peak activation
  (nearest neighbour by default; Duan, 2026: peak activation is the strongest survival predictor;
  Borobia et al., 2026: rarity confound). The old firing-rate-quintile design is `--matching quintile`.
- Robustness: logistic regression of survival on is_selective + log rate + log peak + log mean.
- Aggregates survival across Resource Tiers (High, Mid, Low) and runs the pre-registered
  confirmatory family (H1/H2 selectivity contrast at INT7/INT6, H3 language-level tier test)
  with Holm-Bonferroni correction (src/matched_survival.py).

Requires a selectivity report with full per-language `selective_feature_ids` (written by
scripts/run_phase1_selectivity_pipeline.py since the final-submission rework).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src.data_utils import PANEL_27, build_equalized_token_chunks, canonical_languages, load_sentences
from src.feature_stats import SurvivalAccumulator
from src.matched_survival import METRICS, analyze_matched_units, log_covariates, match_selective_units
from src.pipeline import ModelConfig, ResidualCapture, encode_texts, load_model_and_tokenizer, load_sae
from src.rtn_quant import quantized_model

MATCH_COVARIATES = ("rate", "peak", "mean")


def load_selective_features(sel_data: dict, allow_top5_fallback: bool = False) -> dict[int, str]:
    """feature id -> peak language, from the selectivity report.

    Old reports only stored `top5_selective_feature_ids` (135 of 1,996
    features); using them silently is what made RQ1 underpowered, so it needs
    an explicit opt-in.
    """
    peak: dict[int, str] = {}
    for lang, info in sel_data["languages"].items():
        ids = info.get("selective_feature_ids")
        if ids is None:
            if not allow_top5_fallback:
                raise KeyError(
                    f"{lang}: selectivity report has no full `selective_feature_ids` list. Re-run "
                    "scripts/run_phase1_selectivity_pipeline.py (or pass --allow_top5_fallback "
                    "to reproduce the underpowered mid-submission design)."
                )
            ids = info.get("top5_selective_feature_ids", [])
            print(f"  WARNING: {lang}: using top-5 selective features only")
        elif len(ids) != info.get("n_selective_features", len(ids)):
            raise ValueError(f"{lang}: {len(ids)} ids but n_selective_features={info['n_selective_features']}")
        for fid in ids:
            if int(fid) in peak:
                raise ValueError(f"feature {fid} listed under both {peak[int(fid)]} and {lang}")
            peak[int(fid)] = lang
    return peak


@torch.no_grad()
def accumulate_survival_stats(
    model, tokenizer, sae, capture, languages, bitwidths, tokens_per_lang, chunk_len,
    device, acc_device, drop_bos=True,
):
    """Streams FP and RTN-quantized SAE features over each language's devtest
    tokens into one SurvivalAccumulator per (bitwidth, language).

    FP features are kept between passes as CPU sparse COO tensors (JumpReLU
    outputs exact zeros, so this is lossless): ~L0 x tokens values rather than
    a dense tokens x d_sae matrix per language. The model is quantized once
    per bitwidth.
    """
    d_sae = sae.W_enc.shape[1]
    bos = getattr(tokenizer, "bos_token_id", None)
    chunks, fp_store, n_tokens = {}, {}, {}

    def encode(text):
        feats = encode_texts([text], model, tokenizer, sae, capture, device)
        if drop_bos and bos is not None and tokenizer(text)["input_ids"][0] == bos:
            feats = feats[1:]
        return feats

    for lang in languages:
        sentences = load_sentences(lang, split="devtest")
        chunks[lang] = build_equalized_token_chunks(sentences, tokenizer, target_tokens=tokens_per_lang,
                                                    chunk_len=chunk_len)
        fp_store[lang] = [encode(c).to_sparse() for c in chunks[lang]]
        n_tokens[lang] = int(sum(x.shape[0] for x in fp_store[lang]))
        short = " (short of budget: devtest exhausted)" if n_tokens[lang] < 0.95 * tokens_per_lang else ""
        print(f"  - {lang}: {n_tokens[lang]} FP tokens{short}")

    accs = {}
    for b in bitwidths:
        t0 = time.time()
        accs[b] = {lang: SurvivalAccumulator(d_sae, device=acc_device) for lang in languages}
        with quantized_model(model, bits=b):
            for lang in languages:
                for text, fp in zip(chunks[lang], fp_store[lang]):
                    accs[b][lang].update(fp.to_dense(), encode(text))
        print(f"  INT{b}: accumulated in {time.time() - t0:.1f}s")
    return accs, n_tokens


def build_units(
    selective: dict[int, str],
    languages: list[str],
    fp_metrics: dict[str, dict],
    d_sae: int,
    active_rate: float = 0.001,
    universal_max_s: float | None = None,
    selectivity_s: np.ndarray | None = None,
    matching: str = "nn",
    match_on: tuple[str, ...] = ("rate", "peak"),
    n_bins: int = 5,
    caliper: float | None = None,
    reuse: str = "none",
    seed: int = 0,
) -> dict:
    """Covariates, eligibility and the selective -> universal matching.

    A selective unit is kept only if the feature is active (FP rate >
    active_rate) on its peak language's held-out tokens. Universal candidates
    in language l: not selective, active on l's tokens, and (optionally)
    S(f) <= universal_max_s on the dev split.
    """
    lang_idx = {l: i for i, l in enumerate(languages)}
    cov = {c: np.stack([fp_metrics[l][k] for l in languages]) for c, k in
           (("rate", "firing_rate_fp"), ("peak", "peak_act_fp"), ("mean", "mean_act_fp"))}
    active = cov["rate"] > active_rate
    is_sel = np.zeros(d_sae, dtype=bool)
    is_sel[list(selective)] = True
    eligible = active & ~is_sel[None, :]
    if universal_max_s is not None:
        if selectivity_s is None:
            raise ValueError("--universal_max_s needs the selectivity feature table (selectivity_S)")
        eligible &= (np.nan_to_num(selectivity_s, nan=0.0) <= universal_max_s)[None, :]

    units = sorted((f, lang_idx[l]) for f, l in selective.items() if l in lang_idx)
    kept = [(f, l) for f, l in units if active[l, f]]
    sel_fid = np.array([f for f, _ in kept], dtype=np.int64)
    sel_lang = np.array([l for _, l in kept], dtype=np.int64)

    logcov = log_covariates(cov["rate"], cov["peak"], cov["mean"])
    if matching == "quintile":
        method, cols = "strata", ("rate",)
    elif matching == "strata2d":
        method, cols = "strata", ("rate", "peak")
    else:
        method, cols = "nn", tuple(match_on)
    X = np.stack([logcov[c] for c in cols], axis=-1)
    partner, dist = match_selective_units(sel_fid, sel_lang, X, eligible, method=method, n_bins=n_bins,
                                          caliper=caliper, reuse=reuse, seed=seed)
    return {
        "cov": cov, "eligible": eligible, "is_selective": is_sel,
        "sel_fid": sel_fid, "sel_lang": sel_lang, "partner": partner, "distance": dist,
        "n_selective_listed": len(units), "n_selective_inactive_on_devtest": len(units) - len(kept),
        "match_covariates": list(cols), "match_method": method,
    }


def save_units(path: Path, languages, units, metrics_by_bw, n_tokens):
    """Everything statistical_analysis.py needs to redo the analysis offline."""
    arrays = {
        "languages": np.array(languages),
        "tiers": np.array([PANEL_27[l].tier for l in languages]),
        "scripts": np.array([PANEL_27[l].script for l in languages]),
        "bitwidths": np.array(sorted(metrics_by_bw, reverse=True)),
        "tokens_per_lang": np.array([n_tokens[l] for l in languages]),
        "pair_sel_fid": units["sel_fid"], "pair_lang_idx": units["sel_lang"],
        "pair_univ_fid": units["partner"], "pair_distance": units["distance"],
        "is_selective": units["is_selective"], "eligible_univ": units["eligible"],
        **{f"cov_{c}": v.astype(np.float32) for c, v in units["cov"].items()},
    }
    for b, per_lang in metrics_by_bw.items():
        for m in METRICS:
            arrays[f"INT{b}__{m}"] = np.stack([per_lang[l][m] for l in languages]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return {k: v for k, v in np.load(path).items()}


def run_survival_pipeline(
    selectivity_report_path: str = "reports/selectivity_results.json",
    bitwidths: list[int] | None = None,
    tokens_per_lang: int = 10_000,
    chunk_len: int = 128,
    device: str | None = None,
    output_file: str = "reports/phase1_survival_results.json",
    languages: list[str] | None = None,
    matching: str = "nn",
    match_on: tuple[str, ...] = ("rate", "peak"),
    n_bins: int = 5,
    caliper: float | None = None,
    reuse: str = "none",
    universal_max_s: float | None = None,
    active_rate: float = 0.001,
    min_active_tokens: int = 10,
    drop_bos: bool = True,
    allow_top5_fallback: bool = False,
    confirmatory_bitwidths: tuple[int, ...] = (7, 6),
    h3_bitwidth: int = 6,
    n_perm: int = 10_000,
    min_pairs_per_lang: int = 5,
    seed: int = 0,
):
    start_time = time.strftime("%Y-%m-%d %H:%M:%S")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if bitwidths is None:
        bitwidths = [7, 6]  # Pre-registered inferential bitwidths

    sel_path = REPO_ROOT / selectivity_report_path
    if not sel_path.exists():
        raise FileNotFoundError(
            f"Selectivity report not found at {sel_path}. Run scripts/run_phase1_selectivity_pipeline.py first."
        )
    sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
    if languages is None:
        languages = list(sel_data["languages"].keys())
    if len(canonical_languages(sel_data["languages"])) != len(sel_data["languages"]):
        # A report listing both zho_Hans and its cmn_Hans alias was built over
        # 28 "languages" with Mandarin counted twice; its selectivity scores and
        # null threshold are not the 27-language ones the paper describes.
        raise ValueError(f"{sel_path} lists a language twice under an alias; regenerate it with "
                         "scripts/run_phase1_selectivity_pipeline.py (fixed to use PANEL_LANGS)")
    languages = canonical_languages(languages)
    selective = load_selective_features(sel_data, allow_top5_fallback)
    selectivity_s = None
    if sel_data.get("feature_table_npz") and (REPO_ROOT / sel_data["feature_table_npz"]).exists():
        selectivity_s = np.load(REPO_ROOT / sel_data["feature_table_npz"])["selectivity_S"]

    print(f"=== Running Phase 1 Survival with matched controls ({matching}) ===")
    print(f"Device: {device} | Languages: {len(languages)} | Bitwidths: {bitwidths} | "
          f"Tokens/lang: {tokens_per_lang} | Selective features listed: {len(selective)} | Held-out: devtest")

    cfg = ModelConfig(device=device, dtype=torch.bfloat16)
    print("\n[1/4] Loading model, tokenizer, and Gemma Scope SAE...")
    model, tokenizer = load_model_and_tokenizer(cfg)
    sae = load_sae(cfg)
    capture = ResidualCapture(model, cfg.layer)
    d_sae = sae.W_enc.shape[1]

    print("\n[2/4] Streaming FP and RTN-quantized features on held-out FLORES devtest...")
    accs, n_tokens = accumulate_survival_stats(
        model, tokenizer, sae, capture, languages, bitwidths, tokens_per_lang, chunk_len,
        device, acc_device=device, drop_bos=drop_bos,
    )
    capture.remove()
    metrics_by_bw = {b: {l: accs[b][l].finalize(active_rate, min_active_tokens) for l in languages}
                     for b in bitwidths}
    fp_metrics = metrics_by_bw[bitwidths[0]]  # FP covariates are identical across bitwidths

    print("\n[3/4] Matching selective units to universal features on the same tokens...")
    units = build_units(selective, languages, fp_metrics, d_sae, active_rate, universal_max_s, selectivity_s,
                        matching, match_on, n_bins, caliper, reuse, seed)
    print(f"  Selective units: {len(units['sel_fid'])} active on devtest "
          f"({units['n_selective_inactive_on_devtest']} inactive dropped) | "
          f"matched: {(units['partner'] >= 0).sum()}")

    out_path = REPO_ROOT / output_file
    units_path = out_path.with_name(out_path.stem + "_units.npz")
    data = save_units(units_path, languages, units, metrics_by_bw, n_tokens)

    print("\n[4/4] Paired contrasts, regression, and confirmatory tests...")
    analysis = analyze_matched_units(
        data, confirmatory_bitwidths=confirmatory_bitwidths, h3_bitwidth=h3_bitwidth,
        n_perm=n_perm, min_pairs_per_lang=min_pairs_per_lang, seed=seed,
    )
    for bw, res in analysis["results_by_bitwidth"].items():
        print(f"{bw}:")
        for m, c in res["by_metric"].items():
            s, u = c["selective"], c["matched_universal"]
            if s.get("n"):
                print(f"  {m:15s} n={c['n_pairs']:5d} | selective surv={s['survived_pct']}% med={s['median']} | "
                      f"universal surv={u['survived_pct']}% med={u['median']} | "
                      f"McNemar p={c['mcnemar_survival']['p_value']:.3g}")
    for t in analysis["confirmatory"]["tests"]:
        print(f"  {t['name']}: p={t['p_value']:.4g} | Holm significant={t['holm']['significant']}")

    report = {
        "stage": "Phase1_Survival_Matched",
        "design": "matched_pairs_v2",
        "started_at": start_time,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": device,
        "n_languages": len(languages),
        "held_out_split": "devtest",
        "config": {
            "selectivity_report": selectivity_report_path, "bitwidths": bitwidths,
            "tokens_per_lang_target": tokens_per_lang, "chunk_len": chunk_len, "drop_bos": drop_bos,
            "matching": matching, "match_covariates": units["match_covariates"], "n_bins": n_bins,
            "caliper": caliper, "reuse": reuse, "universal_max_s": universal_max_s,
            "active_rate": active_rate, "min_active_tokens": min_active_tokens,
            "confirmatory_bitwidths": list(confirmatory_bitwidths), "h3_bitwidth": h3_bitwidth,
            "n_perm": n_perm, "min_pairs_per_lang": min_pairs_per_lang, "seed": seed,
            "allow_top5_fallback": allow_top5_fallback,
        },
        "tokens_per_lang": n_tokens,
        "n_selective_listed": units["n_selective_listed"],
        "n_selective_inactive_on_devtest": units["n_selective_inactive_on_devtest"],
        "units_npz": str(units_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        **analysis,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nWritten Phase 1 Survival Results to {out_path}")
    return report


def _ints(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description="Phase 1 Survival Evaluation")
    parser.add_argument("--report", type=str, default="reports/selectivity_results.json")
    parser.add_argument("--bitwidths", type=str, default="7,6")
    parser.add_argument("--tokens", type=int, default=10_000, help="devtest token budget per language")
    parser.add_argument("--output", type=str, default="reports/phase1_survival_results.json")
    parser.add_argument("--chunk_len", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--languages", type=str, default="", help="comma-separated subset (default: all in report)")
    parser.add_argument("--matching", choices=["nn", "strata2d", "quintile"], default="nn",
                        help="nn: nearest neighbour on --match_on; strata2d: rate x peak quantile cells; "
                             "quintile: old firing-rate-only design (same-token scoring)")
    parser.add_argument("--match_on", type=str, default="rate,peak", help=f"subset of {MATCH_COVARIATES} (nn only)")
    parser.add_argument("--n_bins", type=int, default=5, help="quantile bins per covariate for strata matching")
    parser.add_argument("--caliper", type=float, default=None, help="max standardized match distance")
    parser.add_argument("--reuse", choices=["none", "across_languages"], default="none",
                        help="none: a universal feature is matched at most once overall")
    parser.add_argument("--universal_max_s", type=float, default=None,
                        help="also require dev-split S(f) <= this for universal candidates")
    parser.add_argument("--active_rate", type=float, default=0.001)
    parser.add_argument("--min_active_tokens", type=int, default=10)
    parser.add_argument("--keep_bos", action="store_true", help="score the BOS position too (dropped by default)")
    parser.add_argument("--allow_top5_fallback", action="store_true",
                        help="accept old reports that only list top-5 selective features per language")
    parser.add_argument("--confirmatory_bitwidths", type=str, default="7,6")
    parser.add_argument("--h3_bitwidth", type=int, default=6)
    parser.add_argument("--n_perm", type=int, default=10_000)
    parser.add_argument("--min_pairs_per_lang", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    match_on = tuple(c.strip() for c in args.match_on.split(",") if c.strip())
    if not set(match_on) <= set(MATCH_COVARIATES):
        parser.error(f"--match_on must be a subset of {MATCH_COVARIATES}")
    run_survival_pipeline(
        selectivity_report_path=args.report,
        bitwidths=_ints(args.bitwidths),
        tokens_per_lang=args.tokens,
        chunk_len=args.chunk_len,
        device=args.device,
        output_file=args.output,
        languages=[l.strip() for l in args.languages.split(",") if l.strip()] or None,
        matching=args.matching,
        match_on=match_on,
        n_bins=args.n_bins,
        caliper=args.caliper,
        reuse=args.reuse,
        universal_max_s=args.universal_max_s,
        active_rate=args.active_rate,
        min_active_tokens=args.min_active_tokens,
        drop_bos=not args.keep_bos,
        allow_top5_fallback=args.allow_top5_fallback,
        confirmatory_bitwidths=tuple(_ints(args.confirmatory_bitwidths)),
        h3_bitwidth=args.h3_bitwidth,
        n_perm=args.n_perm,
        min_pairs_per_lang=args.min_pairs_per_lang,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
