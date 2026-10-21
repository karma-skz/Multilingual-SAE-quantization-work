"""Master Results Aggregator for Mid-Submission 1.

Implements STEP 7 of the Mid-Submission priority plan:
- Automatically reads completed experiment outputs from `reports/`:
    - W0 & multilang sanity checks
    - Quantization sweep demo (`reports/quantization_survival_demo_result.json`)
    - Selectivity extraction (`reports/selectivity_results.json`)
    - Phase 1 survival evaluation (`reports/phase1_survival_results.json`)
    - Behavioral loss link (`reports/behavioral_loss_link_results.json`)
- Combines metadata, model/SAE specifications, primary RQ1/RQ2 contrasts,
  confirmatory statistical tests, and Holm-Bonferroni corrections into a
  single unified master file: `reports/mid_submission_results.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"


def generate_master_results(output_file: str = "reports/mid_submission_results.json"):
    master = {
        "project_title": "Does Compression Forget Language? Language-Specific Feature Survival Under Quantization and Pruning in Multilingual LLMs",
        "institution": "IIIT Hyderabad",
        "submission_stage": "Mid-Submission 1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware_and_environment": {
            "primary_model": "Gemma-2-2B (unsloth/gemma-2-2b bf16 mirror)",
            "sae_suite": "Gemma Scope (google/gemma-scope-2b-pt-res)",
            "target_layer": 12,
            "sae_width": "16k (16,384 features)",
            "sae_config": "average_l0_82",
            "gating_type": "JumpReLU",
            "compression_method": "Per-channel symmetric RTN fake quantization",
            "quantized_modules": "Attention (q, k, v, o_proj) and MLP (gate, up, down_proj) - 182 Linear modules total",
            "excluded_modules": "Embedding layers, RMSNorms, lm_head",
        },
        "dataset_metadata": {
            "source": "FLORES-200 (Meta NLLB ungated release)",
            "panel_size": 27,
            "resource_tiers": "9 High, 9 Mid, 9 Low (Joshi et al., 2020 taxonomy)",
            "script_families": "Latin, Devanagari, Dravidian, Cyrillic, CJK, Hangul, Ethiopic, Khmer, Lao",
            "split_tagging": "FLORES dev (content-matched parallel text)",
            "split_evaluation": "FLORES devtest (strictly held out)",
            "control_mechanism": "Exact token-budget equalization across languages to eliminate subword fertility bias",
        },
        "experiments": {},
    }

    # 1. Ingest W0 Sanity Check
    w0_path = REPORTS_DIR / "w0_sanity_check_result.json"
    if w0_path.exists():
        master["experiments"]["w0_sanity_check"] = json.loads(w0_path.read_text(encoding="utf-8"))

    # 2. Ingest Multilingual Sanity Check
    multi_path = REPORTS_DIR / "multilang_sanity_check_result.json"
    if multi_path.exists():
        master["experiments"]["multilang_sanity_check"] = json.loads(multi_path.read_text(encoding="utf-8"))

    # 3. Ingest Quantization Survival Demo
    quant_demo_path = REPORTS_DIR / "quantization_survival_demo_result.json"
    if quant_demo_path.exists():
        master["experiments"]["quantization_survival_demo"] = json.loads(quant_demo_path.read_text(encoding="utf-8"))

    # 4. Ingest Phase 1 Selectivity Results
    sel_path = REPORTS_DIR / "selectivity_results.json"
    if sel_path.exists():
        master["experiments"]["phase1_selectivity"] = json.loads(sel_path.read_text(encoding="utf-8"))

    # 5. Ingest Phase 1 Survival Results (RQ1 & RQ2)
    surv_path = REPORTS_DIR / "phase1_survival_results.json"
    if surv_path.exists():
        master["experiments"]["phase1_survival_quintile_matching"] = json.loads(surv_path.read_text(encoding="utf-8"))

    # 6. Ingest Behavioral Loss Link
    behavior_path = REPORTS_DIR / "behavioral_loss_link_results.json"
    if behavior_path.exists():
        master["experiments"]["behavioral_loss_link"] = json.loads(behavior_path.read_text(encoding="utf-8"))

    # 7. Pre-registered Confirmatory Hypotheses Registry
    master["confirmatory_hypothesis_framework"] = {
        "correction_method": "Step-down Holm-Bonferroni across 3 confirmatory tests (alpha = 0.05)",
        "family": [
            {
                "id": "H1",
                "statement": "Language-selective features survive INT7 RTN quantization at a significantly different rate than quintile-matched universal features.",
                "dependent_variable": "Pearson correlation r(f) >= 0.90 (survived)",
                "control": "Baseline firing-rate quintile matching",
            },
            {
                "id": "H2",
                "statement": "Language-selective features survive INT6 RTN quantization at a significantly different rate than quintile-matched universal features.",
                "dependent_variable": "Pearson correlation r(f) >= 0.90 (survived)",
                "control": "Baseline firing-rate quintile matching",
            },
            {
                "id": "H3",
                "statement": "Language-selective features tied to Low-resource languages exhibit lower median survival than High-resource languages.",
                "dependent_variable": "Per-language median Pearson correlation r(f)",
                "test": "One-sided permutation test across the 27-language panel, controlling for script family",
            },
        ],
    }

    out_file = REPO_ROOT / output_file
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(master, indent=2))
    print(f"Master Mid-Submission results generated and saved to: {out_file}")
    return master


# ---------------------------------------------------------------------------
# Final submission: Phase-0 replication, cross-model, pruning, LaTeX tables
# ---------------------------------------------------------------------------

PAPER_TABLES_DIR = REPO_ROOT / "paper" / "tables"
DUAN_GEMMA_SURVIVED = {8: 99.090, 7: 81.257, 6: 51.302, 5: 27.716, 4: 12.402}
BITS = [8, 7, 6, 5, 4]
MAIN_RO = "L12_jumprelu"
# All tables read the chunked (L=256) pass. In the first cluster run the
# sliding-window pass (W=2048, scored positions 1536-2047) put the layer-12/20
# Gemma Scope SAEs off-distribution (they were trained at context 1024): FP
# reconstruction FVU 1.34 / 2.95 vs 0.23 chunked. `fp_sae_reconstruction` in
# each run JSON records this; sliding numbers are reported only in the JSON.
MODE = "chunked"


def _load_phase0_runs() -> dict[str, dict]:
    """tag -> parsed reports/phase0_formal_replication_<tag>.json"""
    runs = {}
    for path in sorted(REPORTS_DIR.glob("phase0_formal_replication_*.json")):
        runs[path.stem.removeprefix("phase0_formal_replication_")] = json.loads(path.read_text(encoding="utf-8"))
    return runs


def _get(d, *keys):
    for k in keys:
        if d is None:
            return None
        d = d.get(k)
    return d


def _cond(run, mode, cond):
    return _get(run, "results", mode, "conditions", cond)


def _ro(run, mode, cond, readout):
    return _get(_cond(run, mode, cond), "readouts", readout)


def _pct(x) -> str:
    return "--" if x is None else f"{x:.1f}"


def _num(x, nd=3) -> str:
    return "--" if x is None else f"{x:.{nd}f}"


def _table(caption, label, colspec, header, rows, wide=False) -> str:
    env = "table*" if wide else "table"
    return "\n".join([
        "% Auto-generated by scripts/generate_master_results.py -- do not edit by hand.",
        # adjustbox only ever shrinks: tables that fit keep their natural size,
        # wider ones are scaled to the column/text width instead of overflowing
        # the margin (ACL's format check rejects margin overflows).
        rf"\begin{{{env}}}[t]", r"\centering", r"\small", r"\begin{adjustbox}{max width=\linewidth}",
        rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
        " & ".join(header) + r" \\", r"\midrule",
        *[" & ".join(r) + r" \\" for r in rows],
        r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\end{{{env}}}", "",
    ])


def _replication_table(run) -> str:
    """Gemma L12 RTN sweep vs Duan (2026): Duan's metric plus the two new ones."""
    rows = []
    for b in BITS:
        c = f"RTN_INT{b}"
        rows.append([
            f"INT{b}", _pct(DUAN_GEMMA_SURVIVED[b]),
            _pct(_get(_ro(run, MODE, c, MAIN_RO), "pearson_all", "survived_pct")),
            _num(_get(_ro(run, MODE, c, MAIN_RO), "pearson_all", "median")),
            _pct(_get(_ro(run, MODE, c, MAIN_RO), "pearson_active", "survived_pct")),
            _num(_get(_ro(run, MODE, c, MAIN_RO), "jaccard", "median")),
            _pct(_get(_cond(run, MODE, c), "delta_ppl_pct")),
        ])
    ntok = _get(_ro(run, MODE, "RTN_INT8", MAIN_RO), "n_tokens")
    cap = (rf"\textbf{{Phase-0 replication}} on Gemma-2-2B layer 12 (Gemma Scope 16k), WikiText-2, {ntok or 0:,} tokens. "
           r"Survived = \% of FP-active features with $c_j>0.9$. ``Duan'' is \citet{duan2026perplexity} Table~1 "
           r"(chunked, $L{=}256$, 500k tokens); ours is chunked $L{=}256$ with BOS. Act.-cond.\ restricts Pearson to tokens where the feature fires in "
           r"either model; $\mathcal{J}$ is the per-feature firing-set Jaccard. Only the all-token columns are comparable to Duan.")
    return _table(cap, "tab:phase0_replication", "lcccccc",
                  ["Bits", "Duan", "Survived", r"Med.\ $c_j$", "Act.-cond.", r"Med.\ $\mathcal{J}$", r"$\Delta$PPL\%"], rows)


def _reconciliation_table(runs) -> str | None:
    """One row per bit-width, one column per protocol variant: which change,
    if any, moves our survival onto Duan's numbers? Variants come from the
    granularity conditions of the main run plus the ablation runs launched by
    scripts/slurm/phase0_final.sbatch (tags gemma-2-2b_nobos, gemma-2-2b_500k)."""
    gem = runs.get("gemma-2-2b")
    if not gem:
        return None
    cols = [("Ours (default)", gem, "")]
    conds = _get(gem, "results", "chunked", "conditions") or {}
    for g in ("per_input_channel", "per_tensor", "per_group"):
        if f"RTN_INT6_{g}" in conds:
            cols.append((g.replace("_", "-"), gem, f"_{g}"))
    for tag, name in (("gemma-2-2b_nobos", "no BOS"), ("gemma-2-2b_500k", "500k tok.")):
        if tag in runs:
            cols.append((name, runs[tag], ""))
    if len(cols) < 2:
        return None
    rows = [[f"INT{b}", _pct(DUAN_GEMMA_SURVIVED[b])] +
            [_pct(_get(_ro(run, "chunked", f"RTN_INT{b}{suf}", MAIN_RO), "pearson_all", "survived_pct"))
             for _, run, suf in cols] for b in BITS]
    return _table(r"\textbf{Reconciling with \citet{duan2026perplexity}.} Survived \% (all-token $c_j>0.9$, Gemma-2-2B "
                  r"L12, chunked $L{=}256$) under one protocol change at a time. Default: per-output-channel RTN "
                  r"(Duan's Eq.~2), BOS prepended, bf16 HF model, 50k tokens.",
                  "tab:reconciliation", "l" + "c" * (1 + len(cols)), ["Bits", "Duan"] + [c[0] for c in cols], rows,
                  wide=len(cols) > 4)


def _cross_model_table(runs) -> str | None:
    gem, lla = runs.get("gemma-2-2b"), runs.get("llama-3.2-1b")
    cols = []
    if gem:
        cols.append(("Gemma JumpReLU", gem, MAIN_RO))
        cols += [("Gemma TopK-gate", gem, r) for r in gem.get("readouts", {}) if "_gate" in r][:1]
    if lla:
        cols.append(("Llama TopK", lla, "L12_topk48"))
    if len(cols) < 2:
        return None
    rows = []
    for b in BITS:
        row = [f"INT{b}"]
        for _, run, ro in cols:
            r = _ro(run, MODE, f"RTN_INT{b}", ro)
            row += [_pct(_get(r, "pearson_all", "survived_pct")), _num(_get(r, "jaccard", "median"))]
        rows.append(row)
    header = ["Bits"] + [h for name, *_ in cols for h in (f"{name} surv.", r"$\mathcal{J}$")]
    return _table(r"\textbf{Cross-model / cross-gate survival} under per-output-channel RTN (chunked; Gemma $L{=}256$, Llama $L{=}512$, the SAE's training context). "
                  r"Surv.: \% of FP-active features with $c_j>0.9$; $\mathcal{J}$: median per-feature firing-set Jaccard. Gemma vs.\ Llama differ "
                  r"in model, SAE training data, depth (read-out after 13 of 26 vs.\ 12 of 16 blocks) and gate; the Gemma TopK-gate "
                  r"column changes \emph{only} the gate.",
                  "tab:cross_model", "l" + "cc" * len(cols), header, rows, wide=True)


def _pruning_table(run, ro=MAIN_RO, mode=MODE) -> str | None:
    overlaps = _get(run, "results", mode, "rtn_vs_pruning_overlap", ro)
    if not overlaps:
        return None
    int6 = _cond(run, mode, "RTN_INT6")
    rows = [["RTN INT6", _pct(_get(int6, "delta_ppl_pct")),
             _pct(_get(_ro(run, mode, "RTN_INT6", ro), "pearson_all", "survived_pct")), "--", "--", "--", "--"]]
    for key, o in overlaps.items():
        a, b = key.split("__vs__")
        if a != "RTN_INT6":
            continue
        p = o["hypergeom_p"]
        rows.append([b.replace("_", " ") + r"\%", _pct(_get(_cond(run, mode, b), "delta_ppl_pct")),
                     _pct(_get(_ro(run, mode, b, ro), "pearson_all", "survived_pct")),
                     _num(o["jaccard"]), _num(o["jaccard_null"]),
                     "$<$0.001" if p is not None and p < 1e-3 else _num(p), _num(o["spearman_damage"])])
    if len(rows) == 1:
        return None
    return _table(r"\textbf{Quantization vs.\ pruning} (Gemma-2-2B L12, chunked). $\Delta$PPL: perplexity change relative to FP; "
                  r"Surv.: \% of FP-active features with $c_j>0.9$. $J$: Jaccard overlap of the non-survived ($c_j\le0.9$) feature sets of "
                  r"RTN INT6 and each pruning condition; $J_0$: expected Jaccard for independent sets of the same "
                  r"sizes; $p$: hypergeometric test of excess overlap; $\rho$: Spearman of damage scores $1-c_j$. "
                  r"Raw $J$ is only meaningful relative to $J_0$ and at matched $\Delta$PPL \citep{duan2026perplexity}.",
                  "tab:pruning_overlap", "lcccccc",
                  ["Condition", r"$\Delta$PPL\%", "Surv.", "$J$", "$J_0$", "$p$", r"$\rho$"], rows)


def _token_budget_table(run) -> str | None:
    mode = MODE
    rows = []
    for b in (7, 6):
        r = _ro(run, mode, f"RTN_INT{b}", MAIN_RO)
        if not r:
            continue
        sweep = dict(r.get("token_budget_sweep", {}))
        sweep[str(r["n_tokens"])] = r["pearson_all"] | {"n_active_features": r["n_active_features"]}
        for n, v in sorted(sweep.items(), key=lambda kv: int(kv[0])):
            rows.append([f"INT{b}", f"{int(n):,}", str(v.get("n_active_features", "--")),
                         _pct(v.get("survived_pct")), _num(v.get("median"), 4)])
    if not rows:
        return None
    return _table(rf"\textbf{{Token-budget sensitivity}} (Gemma-2-2B L12, {mode}): nested prefixes of one run. "
                  r"Tests whether the mid-submission 2,048-token budget explains the gap to Duan.",
                  "tab:token_budget", "lcccc", ["Bits", "Tokens", "Active", "Survived", r"Med.\ $c_j$"], rows)


def _layer_table(run) -> str | None:
    layers = sorted((r for r in run.get("readouts", {}) if r.endswith("_jumprelu")),
                    key=lambda r: int(r[1:].split("_")[0]))
    if len(layers) < 2:
        return None
    rows = [[f"INT{b}"] + [_pct(_get(_ro(run, MODE, f"RTN_INT{b}", ro), "pearson_all", "survived_pct"))
                           for ro in layers] for b in BITS]
    return _table(r"\textbf{Survival across depth} (Gemma Scope 16k residual SAEs, per-output-channel RTN, chunked). Error "
                  r"accumulates with depth, so compare selective-vs-universal contrasts within a layer, not raw rates.",
                  "tab:layers", "l" + "c" * len(layers),
                  ["Bits"] + [f"Layer {ro[1:].split('_')[0]}" for ro in layers], rows)


def _load_restoration_runs() -> dict[str, dict]:
    """tag -> parsed reports/restoration_patching_<tag>.json"""
    return {p.stem.removeprefix("restoration_patching_"): json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(REPORTS_DIR.glob("restoration_patching_*.json"))}


RESTORE_COLS = [("full_resid", "Full resid."), ("all_features", "All feat."), ("nonsurvived", "Non-surv."),
                ("random_matched", "Matched rand."), ("damage_matched", "Dmg.-matched"),
                ("selective", "Selective"), ("selective_random", "Sel.\\ rand.")]


def _rec_cell(r, cond) -> str:
    c = _get(r, "conditions", cond)
    if not c:
        return "--"
    lo, hi = c["ci95"]
    return rf"{100 * c['recovery']:.1f} {{\scriptsize[{100 * lo:.0f}, {100 * hi:.0f}]}}"


def _restoration_rows(run, keys):
    res = run.get("results", {})
    rows = []
    for key, name in keys:
        r = res.get(key)
        if r:
            rows.append([name, _num(r.get("delta_ce"), 4)] + [_rec_cell(r, c) for c, _ in RESTORE_COLS])
    return rows


def _restoration_caption(run, what) -> str:
    cfg, fs = run.get("config", {}), run.get("feature_sets", {})
    scope = ("blocks 0--12 quantized" if cfg.get("quant_scope") == "upto_layer" else "all blocks quantized")
    return (rf"\textbf{{Restoring quantization-damaged features{what}}} (Gemma-2-2B, RTN INT{cfg.get('bits', 6)}, "
            rf"{scope}). Cells: \% of the INT{cfg.get('bits', 6)} cross-entropy increase $\Delta$CE (nats/token) "
            r"recovered by splicing the FP value of a layer-12 SAE feature set back in, "
            r"$(\mathrm{CE}_q-\mathrm{CE}_{\mathrm{patch}})/(\mathrm{CE}_q-\mathrm{CE}_{\mathrm{FP}})$, with 95\% "
            r"bootstrap CIs over sequences. Full resid.: whole residual restored (ceiling for any layer-12 patch). "
            rf"Non-surv.: the {fs.get('n_nonsurvived', '?')} active features with $c_j\le0.9$. Matched rand.: "
            r"equal-size sets of survived features matched on firing rate and peak activation (mean over seeds). "
            r"Dmg.-matched: equal-size sets of active features (non-survived ones included) matched on firing rate "
            r"and damage energy $\sum_t\lVert(f^{\mathrm{FP}}_{tj}-f^{q}_{tj})\,W^{\mathrm{dec}}_j\rVert^2$ "
            r"(mean over seeds). Selective: the "
            r"language's own selective features (tagged on FLORES dev, evaluated on devtest).")


def _restoration_tables(tag, run) -> dict[str, str | None]:
    res = run.get("results", {})
    header = ["Text", r"$\Delta$CE"] + [h for _, h in RESTORE_COLS]
    colspec = "lc" + "c" * len(RESTORE_COLS)
    summary_keys = [("wikitext2", "WikiText-2"), ("flores_pooled", "FLORES (all)"),
                    ("tier_high", "High-res."), ("tier_mid", "Mid-res."), ("tier_low", "Low-res.")]
    rows = _restoration_rows(run, summary_keys)
    out = {}
    if rows:
        cap = _restoration_caption(run, "")
        for ctrl, label in (("random_matched", "matched rand."), ("damage_matched", "dmg.-matched")):
            diff = _get(res, "flores_pooled", f"nonsurvived_minus_{ctrl}")
            if diff:
                cap += (rf" Non-surv.\ $-$ {label}\ on FLORES: {100 * diff['diff']:.1f} pp "
                        rf"[{100 * diff['ci95'][0]:.1f}, {100 * diff['ci95'][1]:.1f}], "
                        rf"one-sided $p={diff['p_one_sided']}$.")
        out[f"tab_restoration_{tag}.tex"] = _table(cap, f"tab:restoration_{tag}", colspec, header, rows, wide=True)
    langs = run.get("languages", {})
    order = {"high": 0, "mid": 1, "low": 2}
    lang_keys = [(code, f"{info['name']} ({info['tier']})")
                 for code, info in sorted(langs.items(), key=lambda kv: (order.get(kv[1]["tier"], 3), kv[0]))]
    lrows = _restoration_rows(run, lang_keys)
    if lrows:
        out[f"tab_restoration_{tag}_languages.tex"] = _table(
            _restoration_caption(run, ", per language"), f"tab:restoration_{tag}_languages",
            colspec, header, lrows, wide=True)
    return out


def _fmt_p(p) -> str:
    if p is None:
        return "--"
    if p < 1e-3:
        exp = int(f"{p:.0e}".split("e")[1])
        return rf"$<\!10^{{{exp + 1}}}$"
    return f"{p:.3f}"


def _matched_table(m) -> str | None:
    """RQ1: selective vs. rate-and-peak-matched universal features, paired on
    identical tokens (reports/phase1_survival_results_27lang_matched.json)."""
    R = m.get("results_by_bitwidth", {})
    rows = []
    for b in BITS:
        r = R.get(f"INT{b}")
        if not r or b == 8:
            continue
        pa, ja = r["by_metric"]["pearson_all"], r["by_metric"]["jaccard"]
        lr = _get(r, "logistic_regression", "pearson_all", "matched_pairs", "coefficients", "is_selective")
        rows.append([
            f"INT{b}",
            _pct(pa["selective"]["survived_pct"]), _pct(pa["matched_universal"]["survived_pct"]),
            f'{pa["mcnemar_survival"]["sel_only"]}/{pa["mcnemar_survival"]["univ_only"]}',
            _fmt_p(pa["mcnemar_survival"]["p_value"]),
            _pct(ja["selective"]["survived_pct"]), _pct(ja["matched_universal"]["survived_pct"]),
            "--" if lr is None else f'{lr["odds_ratio"]:.2f} ({_fmt_p(lr["p_value"])})',
        ])
    if not rows:
        return None
    n = m.get("n_matched_pairs")
    smd = _get(m, "balance_smd", "after_matching") or {}
    return _table(
        rf"\textbf{{Selective vs.\ matched universal survival}} ({n:,} pairs, Gemma-2-2B L12, FLORES \texttt{{devtest}}, "
        r"each pair scored on the selective feature's peak-language tokens). Surv.: \% with score $>0.9$ for all-token "
        r"$c_j$ and firing-set Jaccard $\mathcal{J}$. Disc.: discordant pairs (only selective survives / only universal survives), "
        r"exact McNemar $p$. OR: odds ratio for selectivity in a logistic regression on the matched pairs with log "
        r"rate, peak and mean activation as covariates (near-separation at high bit-widths; read as approximate). "
        rf"Standardized mean differences after matching: log rate {smd.get('log_rate', float('nan')):.2f}, "
        rf"log peak {smd.get('log_peak', float('nan')):.2f}.",
        "tab:matched_survival", "lccccccc",
        ["Bits", r"Sel.\ $c_j$", r"Univ.\ $c_j$", "Disc.", "$p$", r"Sel.\ $\mathcal{J}$", r"Univ.\ $\mathcal{J}$", "OR ($p$)"], rows,
        wide=True)


def generate_final_results(output_file: str = "reports/final_submission_results.json") -> dict:
    master = generate_master_results()  # mid-submission file, unchanged
    master["submission_stage"] = "Final Submission"
    master["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    runs = _load_phase0_runs()
    master["experiments"]["phase0_formal_replication"] = runs
    master["metric_definitions"] = {
        "pearson_all": "Duan (2026) c_j: Pearson over all evaluated tokens. Only metric comparable to Duan's bands.",
        "pearson_active": "Pearson over tokens where the feature fires in FP or compressed model (NaN if < 10).",
        "jaccard": "|fires in both| / |fires in either|, per feature: on/off (threshold-crossing) fidelity.",
        "bands": "survived > 0.9; degraded 0.5..0.9; damaged < 0.5 (Duan 2026 Eq. 5), applied to each score.",
    }

    gem = runs.get("gemma-2-2b")
    tables = {"tab_cross_model.tex": _cross_model_table(runs), "tab_reconciliation.tex": _reconciliation_table(runs)}
    if gem:
        tables |= {
            "tab_phase0_replication.tex": _replication_table(gem),
            "tab_pruning_overlap.tex": _pruning_table(gem),
            "tab_token_budget.tex": _token_budget_table(gem),
            "tab_layers.tex": _layer_table(gem),
        }
    restoration = _load_restoration_runs()
    master["experiments"]["feature_restoration_patching"] = restoration
    for tag, run in restoration.items():
        tables |= _restoration_tables(tag, run)
    matched_path = REPORTS_DIR / "phase1_survival_results_27lang_matched.json"
    if matched_path.exists():
        matched = json.loads(matched_path.read_text(encoding="utf-8"))
        master["experiments"]["phase1_matched_survival"] = matched
        tables["tab_matched_survival.tex"] = _matched_table(matched)
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for name, tex in tables.items():
        if tex:
            (PAPER_TABLES_DIR / name).write_text(tex, encoding="utf-8")
            written.append(f"paper/tables/{name}")
    master["latex_tables"] = written

    out_file = REPO_ROOT / output_file
    out_file.write_text(json.dumps(master, indent=2))
    print(f"Final results -> {out_file}")
    if written:
        print("LaTeX tables (use \\input{tables/<name>} in paper/main.tex):", *written, sep="\n  ")
    else:
        print("No phase0_formal_replication_*.json in reports/ yet; no tables written.")
    return master


if __name__ == "__main__":
    generate_final_results()
