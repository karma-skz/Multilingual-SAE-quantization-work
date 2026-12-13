"""SRW WP7 Q3: statistics and the PRE-STATED decision rule of spec section 5.1 for the output-language check. CPU only; reads the scored generations (`q3_lid.score_row` records) and writes tables. No verdict prose: the
reading of the numbers is written afterwards by the analyst.

Measures per language l, state s, condition c (100 prompts, paired by prompt id): N = indicator "continuation is not in the target language" (`q3_lid.is_nontarget`; sensitivity variants below);
X^s_l = N(zero_K64) - mean_r N(ctrl_r); B^s_l = N(none); dB_l = B^INT4_l - B^FP_l.
Predictions (Holm family H-Q3, alpha 0.05): P3.1 mean_{D3} X^FP - mean_{U18} X^FP > 0; P3.2 mean_{D3} dB - mean_{U18} dB > 0; P3.3 Spearman(dE_l, dB_l) <= -0.4 over the languages.
P3.1/P3.2: prompt-id cluster bootstrap (B = 2000, seed 3; one draw of prompt ids shared by all languages and states), two-sided bootstrap p-value against 0, "holds" = Holm rejection AND the stated sign.
P3.3: language bootstrap (B = 2000, seed 3), one-sided bootstrap p-value for H0 "rho > -0.4", "holds" = Holm rejection AND point estimate <= -0.4.
Decision: fallback supported if P3.2 holds AND (P3.1 or P3.3 holds); relabelled "fallback_supported_not_eng" if, in addition, por and sun each show an effect and eng shows none
("shows" = lower 2.5 % bound of X^FP_l or of dB_l above 0 by the prompt bootstrap); otherwise not supported. pol (D4) is descriptive only.

All thresholds live in the frozen `RULES`; `analyse` and `decide` refuse any other values, so a rule cannot be adjusted after looking at data (the rule hash is written into every result)."""
import csv
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_analysis as fa  # noqa: E402
from srw import e1_amplification as e1m  # noqa: E402
from srw import gap_stats as gs  # noqa: E402
from srw import q3_lid as lid  # noqa: E402

COND_ORDER = ("none", "zero_K64", "ctrl0", "ctrl1", "ctrl2")
KINDS = ("primary", "confident", "no_degenerate", "sibling")


@dataclasses.dataclass(frozen=True)
class Rules:
    """Pre-stated in docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md section 5.1 (written before any Q3 data existed)."""
    alpha: float = 0.05
    n_boot: int = 2000
    seed: int = 3
    rho_max: float = -0.4
    flag_x: float = 0.2
    min_positive_languages: int = 20
    gold_min_accuracy: float = 0.9
    group_cond: str = "zero_K64"
    control_conds: tuple = ("ctrl0", "ctrl1", "ctrl2")
    baseline_state: str = "FP"
    quant_state: str = "INT4"


RULES = Rules()


def rules_sha256(rules=None):
    return hashlib.sha256(json.dumps(dataclasses.asdict(rules or RULES), sort_keys=True).encode()).hexdigest()


def _check_rules(rules):
    if rules != RULES:
        raise ValueError("the rules differ from the pre-stated ones (spec 5.1); thresholds cannot be changed in the analysis")


# ------------------------------------------------------------------------------------------------ indicators
def _indicator(kind):
    if kind == "primary":
        return lambda c: float(lid.is_nontarget(c))
    if kind == "confident":
        return lambda c: float(lid.is_confident_nontarget(c))
    if kind == "no_degenerate":
        return lambda c: float(lid.is_nontarget(c) and c != "degenerate")
    if kind == "sibling":
        return lambda c: float(c == "sibling")
    raise ValueError(f"unknown indicator kind {kind!r}; choose from {KINDS}")


def arrays(records, langs, states, kind="primary"):
    """{state: float array [L, 5, n]} (conditions in COND_ORDER, prompts in ascending id). Every (state, language, condition) cell must hold exactly the same prompt ids, once each; otherwise ValueError."""
    f = _indicator(kind)
    cell = {}
    for r in records:
        if r["state"] in states and r["lang"] in langs and r["cond"] in COND_ORDER:
            k = (r["state"], r["lang"], r["cond"])
            if r["prompt_id"] in cell.setdefault(k, {}):
                raise ValueError(f"duplicate generation for {k} prompt {r['prompt_id']}")
            cell[k][r["prompt_id"]] = f(r["category"])
    ids = None
    out = {}
    for s in states:
        arr = []
        for l in langs:
            row = []
            for c in COND_ORDER:
                d = cell.get((s, l, c))
                if d is None:
                    raise ValueError(f"no generations for state {s}, language {l}, condition {c}")
                if ids is None:
                    ids = sorted(d)
                if sorted(d) != ids:
                    raise ValueError(f"prompt ids of ({s}, {l}, {c}) differ from the reference cell")
                row.append([d[i] for i in ids])
            arr.append(row)
        out[s] = np.asarray(arr, dtype=np.float64)
    return out


def excess(a, state, rules=RULES):
    """X [L, n]: ablation-induced switch = N(zero_K64) - mean over the control draws."""
    return a[state][:, 1] - a[state][:, 2:].mean(1)


def baseline_change(a, state, rules=RULES):
    """dB [L, n] = B^state - B^FP (paired by prompt id)."""
    return a[state][:, 0] - a[rules.baseline_state][:, 0]


# ------------------------------------------------------------------------------------------------ bootstrap helpers
def prompt_draws(n, B, seed):
    """One set of prompt-id draws for everything (languages, states): [B, n] indices."""
    return fa.draws(n, B, seed)


def group_means(X, D):
    """X [L, n] -> [L, B]: per-language mean over each draw of prompt ids."""
    return X[:, D].mean(-1)


def group_contrast_samples(X, g1, g2, D):
    m = group_means(X, D)
    return m[list(g1)].mean(0) - m[list(g2)].mean(0)


def _spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(sps.rankdata(x), sps.rankdata(y))[0, 1])


def _ci(s):
    return e1m.pct_ci(s)


# ------------------------------------------------------------------------------------------------ analysis
def analyse(records, sets, e1, rules=RULES, kind="primary", exclude_langs=()):
    """Statistics of spec 5.1. `sets`: prereg/q3_sets.json content; `e1`: {lang: {"dE": ..., "E_fp": ...}} from the E1 language-level table. -> results dict (see keys below); `decide(results)` applies the rule."""
    _check_rules(rules)
    ex = set(exclude_langs)
    D3, D4, U18 = ([l for l in sets[k] if l not in ex] for k in ("D3", "D4", "U18"))
    langs = [l for l in list(sets["D3"]) + list(sets["U18"]) + list(sets["flat"]) if l not in ex]
    if not D3 or not U18:
        raise ValueError("D3 or U18 is empty after excluding languages: the contrast is not defined")
    missing = [l for l in langs if l not in e1]
    if missing:
        raise ValueError(f"no E1 values for {missing}")
    states = [rules.baseline_state, rules.quant_state]
    a = arrays(records, langs, states, kind)
    n = a[states[0]].shape[-1]
    ix = {l: i for i, l in enumerate(langs)}
    gi = lambda g: [ix[l] for l in g]
    D = prompt_draws(n, rules.n_boot, rules.seed)
    X, dB = excess(a, rules.baseline_state, rules), baseline_change(a, rules.quant_state, rules)

    def contrast(M, g1, g2):
        s = group_contrast_samples(M, gi(g1), gi(g2), D)
        pt = float(M[gi(g1)].mean() - M[gi(g2)].mean())
        lo, hi = _ci(s)
        return {"point": pt, "lo": lo, "hi": hi, "p": e1m.boot_p_two_sided(s, 0.0)}

    c31, c32 = contrast(X, D3, U18), contrast(dB, D3, U18)
    dE = np.array([e1[l]["dE"] for l in langs])
    dBbar = dB.mean(1)
    rho = _spearman(dE, dBbar)
    rng = np.random.default_rng(rules.seed)
    rb = []
    for _ in range(rules.n_boot):
        k = rng.integers(0, len(langs), len(langs))
        rb.append(_spearman(dE[k], dBbar[k]))
    rb = np.array(rb)
    rb = rb[np.isfinite(rb)]
    p33 = float((1 + np.sum(rb >= rules.rho_max)) / (rb.size + 1)) if rb.size else 1.0
    lo33, hi33 = _ci(rb)
    c33 = {"point": rho, "lo": lo33, "hi": hi33, "p": p33, "n_boot_valid": int(rb.size)}
    fam = gs.holm_family({"P3.1": c31, "P3.2": c32, "P3.3": c33}, rules.alpha)
    sign_ok = {"P3.1": c31["point"] > 0, "P3.2": c32["point"] > 0, "P3.3": bool(np.isfinite(rho) and rho <= rules.rho_max)}
    holds = {k: bool(fam[k]["reject"] and sign_ok[k]) for k in fam}

    # per language: X^FP and dB with prompt-bootstrap intervals, "shows an effect"
    Xb, dBb = group_means(X, D), group_means(dB, D)
    per, pX = {}, []
    for l in langs:
        i = ix[l]
        xlo, xhi = _ci(Xb[i])
        blo, bhi = _ci(dBb[i])
        px = e1m.boot_p_two_sided(Xb[i], 0.0)
        pX.append(px)
        per[l] = {"X_fp": float(X[i].mean()), "X_lo": xlo, "X_hi": xhi, "p_X": px, "dB": float(dB[i].mean()), "dB_lo": blo, "dB_hi": bhi, "shows": bool(xlo > 0 or blo > 0)}
    adj = gs.holm_adjust(pX)
    rej = e1m.holm(pX, rules.alpha)
    for l, pa, r in zip(langs, adj, rej):
        per[l]["p_X_holm"] = float(pa)
        per[l]["x_positive_holm"] = bool(r and per[l]["X_fp"] > 0)
    n_pos = sum(per[l]["x_positive_holm"] for l in langs)
    efp = np.array([e1[l]["E_fp"] for l in langs])
    validity = {"n_languages": len(langs), "n_positive_holm": int(n_pos), "behavioural_effect": bool(n_pos >= rules.min_positive_languages),
                "flagged_x_gt_0_2": [l for l in langs if per[l]["X_fp"] > rules.flag_x], "spearman_x_fp_vs_E_fp": _spearman([per[l]["X_fp"] for l in langs], efp)}
    desc = {}
    if all(l in ix for l in D4):
        desc["D4"] = {"P3.1": contrast(X, D4, U18), "P3.2": contrast(dB, D4, U18)}
    return {"kind": kind, "excluded": sorted(ex), "languages": langs, "n_prompts": n, "contrasts": fam, "holds": holds, "sign_ok": sign_ok, "per_language": per,
            "shows": {l: per[l]["shows"] for l in langs}, "validity": validity, "descriptive": desc, "rules_sha256": rules_sha256(rules), "rules": dataclasses.asdict(rules)}


def decide(results, rules=RULES):
    """The pre-stated decision of spec 5.1 as a pure function of the three Holm-tested predictions and the per-language `shows` flags (nothing else is read)."""
    _check_rules(rules)
    if results.get("rules_sha256") != rules_sha256(rules):
        raise ValueError("these results were not produced under the pre-stated rules")
    h = results["holds"]
    if h.get("P3.2") and (h.get("P3.1") or h.get("P3.3")):
        sh = results.get("shows", {})
        if sh.get("por_Latn") and sh.get("sun_Latn") and not sh.get("eng_Latn"):
            return {"outcome": "fallback_supported_not_eng", "holds": dict(h), "rules_sha256": results["rules_sha256"]}
        return {"outcome": "fallback_supported", "holds": dict(h), "rules_sha256": results["rules_sha256"]}
    return {"outcome": "not_supported", "holds": dict(h), "rules_sha256": results["rules_sha256"]}


def sensitivity(records, sets, e1, gold_accuracy=None, rules=RULES):
    """The same rule on variants of the data (confound checklist 5.3 #1, #3): confident non-targets only, degenerate texts not counted, languages with gold accuracy < 0.9 dropped. The decision of the primary
    analysis is the one reported; this shows whether it changes. -> {variant: {outcome, holds, excluded}}"""
    out = {}
    variants = [("primary", "primary", ()), ("confident", "confident", ()), ("no_degenerate", "no_degenerate", ())]
    if gold_accuracy is not None:
        variants.append(("gold_filtered", "primary", tuple(lid.flag_low_gold(gold_accuracy, rules.gold_min_accuracy))))
    for name, kind, ex in variants:
        try:
            r = analyse(records, sets, e1, rules, kind, ex)
            d = decide(r, rules)
            out[name] = {"outcome": d["outcome"], "holds": d["holds"], "excluded": list(ex), "contrasts": {k: {x: v[x] for x in ("point", "lo", "hi", "p", "p_holm")} for k, v in r["contrasts"].items()}}
        except ValueError as e:
            out[name] = {"outcome": "not_evaluable", "holds": {}, "excluded": list(ex), "reason": str(e)}
    return out


# ------------------------------------------------------------------------------------------------ inputs and tables
def read_e1(path):
    """E1 language-level table (out/srw/e1_amplification/gptq_int4/language_level.csv) -> {language: {dE, E_fp}}."""
    with open(path, newline="") as f:
        return {r["language"]: {"dE": float(r["dE"]), "E_fp": float(r["E_fp"])} for r in csv.DictReader(f)}


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def _w(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_tables(records, sets, e1, out_dir, siblings=None, gold_accuracy=None, prompt_stats=None, rules=RULES):
    """Writes switch_by_language.csv, contrasts.csv, validity.csv, sensitivity.csv, decision.json (+ sibling_shares.csv, prompt_stats.csv when inputs are given) into out_dir. -> decision dict."""
    _check_rules(rules)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = analyse(records, sets, e1, rules)
    dec = decide(res, rules)
    langs = res["languages"]
    states = sorted({r["state"] for r in records}, key=lambda s: (s != "FP", s))
    a = arrays(records, langs, states, "primary")
    conf = arrays(records, langs, states, "confident")
    n = res["n_prompts"]
    D = prompt_draws(n, rules.n_boot, rules.seed)
    rows = []
    for s in states:
        Xs = excess(a, s, rules)
        Xb = group_means(Xs, D)
        dBs = baseline_change(a, s, rules) if s != rules.baseline_state else np.zeros_like(Xs)
        for i, l in enumerate(langs):
            lo, hi = _ci(Xb[i])
            rows.append([s, l, n, a[s][i, 0].mean(), a[s][i, 1].mean(), a[s][i, 2:].mean(), Xs[i].mean(), lo, hi, e1m.boot_p_two_sided(Xb[i], 0.0), a[s][i, 0].mean(), dBs[i].mean() if s != rules.baseline_state else "",
                         conf[s][i, 0].mean(), conf[s][i, 1].mean(), conf[s][i, 2:].mean()])
    _w(out / "switch_by_language.csv", ["state", "lang", "n_prompts", "N_none", "N_zero", "N_ctrl_mean", "X", "X_lo", "X_hi", "p_X", "B", "dB", "Nconf_none", "Nconf_zero", "Nconf_ctrl_mean"], rows)
    _w(out / "contrasts.csv", ["prediction", "point", "lo", "hi", "p", "p_holm", "reject_holm", "holds"],
       [[k, v["point"], v["lo"], v["hi"], v["p"], v["p_holm"], v["reject"], res["holds"][k]] for k, v in res["contrasts"].items()]
       + [[f"D4_{k}", v["point"], v["lo"], v["hi"], v["p"], "", "", ""] for k, v in res["descriptive"].get("D4", {}).items()])
    _w(out / "validity.csv", ["lang", "X_fp", "X_lo", "X_hi", "p_X", "p_X_holm", "x_positive_holm", "x_gt_0_2", "dB", "dB_lo", "dB_hi", "shows"],
       [[l, p["X_fp"], p["X_lo"], p["X_hi"], p["p_X"], p["p_X_holm"], p["x_positive_holm"], p["X_fp"] > rules.flag_x, p["dB"], p["dB_lo"], p["dB_hi"], p["shows"]] for l, p in res["per_language"].items()])
    sens = sensitivity(records, sets, e1, gold_accuracy, rules)
    _w(out / "sensitivity.csv", ["variant", "outcome", "P3.1", "P3.2", "P3.3", "excluded"], [[k, v["outcome"], *[v["holds"].get(p, "") for p in ("P3.1", "P3.2", "P3.3")], " ".join(v["excluded"])] for k, v in sens.items()])
    if siblings:
        sib = arrays(records, [l for l in langs if l in siblings], states, "sibling")
        sl = [l for l in langs if l in siblings]
        _w(out / "sibling_shares.csv", ["state", "lang", "siblings", "Sib_none", "Sib_zero", "Sib_ctrl_mean", "Sib_X"],
           [[s, l, " ".join(siblings[l]), sib[s][i, 0].mean(), sib[s][i, 1].mean(), sib[s][i, 2:].mean(), excess(sib, s)[i].mean()] for s in states for i, l in enumerate(sl)])
    if prompt_stats:
        _w(out / "prompt_stats.csv", ["lang", "mean_chars", "mean_chars_per_token"], [[l, v["mean_chars"], v["mean_chars_per_token"]] for l, v in prompt_stats.items()])
    decision = {**dec, "contrasts": {k: {x: v[x] for x in ("point", "lo", "hi", "p", "p_holm")} for k, v in res["contrasts"].items()}, "validity": res["validity"], "shows": res["shows"],
                "sensitivity_outcomes": {k: v["outcome"] for k, v in sens.items()}, "rules": res["rules"], "n_prompts": n, "languages": langs}
    (out / "decision.json").write_text(json.dumps(decision, indent=1, default=float) + "\n")
    return decision
