"""SRW J5 analysis (spec section 9.3, pre-registered): does English's 4-bit harm drop come from its rank-1 feature 1041?

Inputs are the two item files of `srw.eng1041_run` (`func_lm_<split>_FP.pt`, `func_lm_<split>_INT4.pt`; format of `phase1_func_run.main`: items["<lang>|<config>"] = {"nll": per-sentence NLL sums,
"ntok": scored tokens}). Ratios of sums (nats per token) as in E1 (`srw.e1_amplification.pooled`); paired sentence bootstrap with the same resampled sentences in both states. Pure numpy; no model."""
import numpy as np

from srw import e1_amplification as e1

TARGET, FEATURE = "eng_Latn", 1041
CONTROL_SETS = {"clean": (0, 3), "e1": (0, 1, 2), "all": (0, 1, 2, 3, 4)}
# English row of out/srw/e1_amplification/gptq_int4/language_level.csv (control draws 0-2); gate G-REPRO, tolerance in nats per token
E1_ENG = {"E_fp": 0.17281323378506522, "E_q": 0.15413276227773698, "dE": -0.01868047150732824, "L_fp": 3.45072418551863, "L_q": 3.516747579226225}
REPRO_TOL = 0.003


def names(target=TARGET, feature=FEATURE, n_ctrl=5):
    return {"group": f"zero_K64@{target}", "minus": f"zero_K64m{feature}@{target}", "repl": f"zero_K64r{feature}@{target}",
            "ctrls": [f"ctrl{r}_K64@{target}" for r in range(n_ctrl)], "single": f"zero_f{feature}"}


def _arr(items, lang, name, key="nll"):
    k = f"{lang}|{name}"
    if k not in items:
        raise KeyError(f"item {k!r} is missing from the run")
    v = items[k][key]
    return np.asarray(v.numpy() if hasattr(v, "numpy") else v, dtype=np.float64)


def classify(ci_de, ci_delta):
    """The pre-registered rule of spec 9.3: CI of dE without 1041 and CI of Delta_1041 = dE_K64 - dE_without."""
    side = lambda ci: "below" if ci[1] < 0 else ("above" if ci[0] > 0 else "covers")
    d, x = side(ci_de), side(ci_delta)
    if d == "below":
        return {"covers": "not carried by 1041", "below": "shared", "above": "not carried; 1041 opposes the drop"}[x]
    return "carried by 1041" if x == "below" else "inconclusive"


def gate_repro(vals, ref=E1_ENG, tol=REPRO_TOL):
    """G-REPRO: every reference quantity reproduced within tol (nats per token)."""
    diffs = {k: float(vals[k] - ref[k]) for k in ref}
    return {"passed": all(abs(v) <= tol for v in diffs.values()), "tol": tol, "diffs": diffs, "values": {k: float(vals[k]) for k in ref}}


def _ci(stat, samples):
    lo, hi = e1.pct_ci(samples)
    return {"point": float(stat), "lo": lo, "hi": hi}


def analyse(fp_items, q_items, languages, target=TARGET, feature=FEATURE, n_boot=10000, seed=0, ref=None):
    """All quantities of spec 9.3 from the FP and INT4 item dicts. languages: the run's language codes (for the single-feature table)."""
    nm = names(target, feature)
    nt = _arr(fp_items, target, "none", "ntok")
    if not np.array_equal(nt, _arr(q_items, target, "none", "ntok")):
        raise ValueError("FP and INT4 scored different tokens")
    n = nt.size
    idx = e1.draws(n, n_boot, seed)
    get = lambda items, name: _arr(items, target, name)
    P = {s: {k: get(it, nm[k]) for k in ("group", "minus", "repl")} for s, it in (("fp", fp_items), ("q", q_items))}
    for s, it in (("fp", fp_items), ("q", q_items)):
        P[s]["none"] = get(it, "none")
        P[s]["ctrls"] = np.stack([get(it, c) for c in nm["ctrls"]])
    pool = lambda x: (e1.pooled(x, nt), e1.pooled(x, nt, idx))

    out = {"n_sentences": int(n), "n_tokens": int(nt.sum()), "n_boot": n_boot, "seed": seed, "target": target, "feature": feature, "variants": {}}
    L = {s: pool(P[s]["none"]) for s in ("fp", "q")}
    out["L"] = {s: _ci(*L[s]) for s in L}
    for cs, draw_ids in CONTROL_SETS.items():
        ctrl = {s: P[s]["ctrls"][list(draw_ids)].mean(0) for s in ("fp", "q")}
        res = {}
        for v in ("group", "minus", "repl"):
            E = {s: pool(P[s][v] - ctrl[s]) for s in ("fp", "q")}
            dE = (E["q"][0] - E["fp"][0], E["q"][1] - E["fp"][1])
            res[v] = {"E_fp": _ci(*E["fp"]), "E_q": _ci(*E["q"]), "dE": _ci(*dE)}
        for v in ("minus", "repl"):                                                    # Delta = dE_K64 - dE_variant; the controls cancel
            dd = pool((P["q"]["group"] - P["q"][v]) - (P["fp"]["group"] - P["fp"][v]))
            res[v]["delta"] = _ci(*dd)
            res[v]["verdict"] = classify((res[v]["dE"]["lo"], res[v]["dE"]["hi"]), (res[v]["delta"]["lo"], res[v]["delta"]["hi"]))
        out["variants"][cs] = res
    g = out["variants"]["e1"]["group"]
    out["gate_repro"] = gate_repro({"E_fp": g["E_fp"]["point"], "E_q": g["E_q"]["point"], "dE": g["dE"]["point"], "L_fp": out["L"]["fp"]["point"], "L_q": out["L"]["q"]["point"]}, E1_ENG if ref is None else ref)
    out["primary"] = {"variant": "minus", "controls": "clean", "verdict": out["variants"]["clean"]["minus"]["verdict"] if out["gate_repro"]["passed"] else "no verdict: G-REPRO failed"}
    out["single_feature"] = single_feature_table(fp_items, q_items, languages, nm["single"])
    return out


def single_feature_table(fp_items, q_items, languages, name):
    """S = (sum NLL(zero the single feature) - sum NLL(none)) / sum tokens per language and state, dS = S_INT4 - S_FP; no CIs (descriptive)."""
    rows = []
    for lang in languages:
        nt = _arr(fp_items, lang, "none", "ntok")
        S = {s: e1.pooled(_arr(it, lang, name) - _arr(it, lang, "none"), nt) for s, it in (("fp", fp_items), ("q", q_items))}
        rows.append({"language": lang, "S_fp": S["fp"], "S_q": S["q"], "dS": S["q"] - S["fp"]})
    ranked = sorted(rows, key=lambda r: -r["S_fp"])
    for k, r in enumerate(ranked, 1):
        r["rank_S_fp"] = k
    eng = next((r for r in rows if r["language"] == TARGET), None)
    summary = {}
    if eng is not None:
        summary = {"eng_rank_S_fp": eng["rank_S_fp"], "n_languages": len(rows), "n_ge_half_eng": int(sum(r["S_fp"] >= 0.5 * eng["S_fp"] for r in rows if r["language"] != TARGET))}
    return {"rows": rows, "summary": summary}


def write_tables(analysis, out_dir):
    """variants.csv (control set x variant: E_fp, E_q, dE, delta with CIs, verdict), single_feature.csv, gate_repro.json, decision.json (the rule applied mechanically; no prose)."""
    import csv
    import json
    from pathlib import Path
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cols = ["controls", "variant"] + [f"{q}{s}" for q in ("E_fp", "E_q", "dE", "delta") for s in ("", "_lo", "_hi")] + ["verdict"]
    with open(out / "variants.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for cs, res in analysis["variants"].items():
            for var, r in res.items():
                row = {"controls": cs, "variant": var, "verdict": r.get("verdict", "")}
                for q in ("E_fp", "E_q", "dE", "delta"):
                    if q in r:
                        row.update({q: r[q]["point"], f"{q}_lo": r[q]["lo"], f"{q}_hi": r[q]["hi"]})
                w.writerow(row)
    rows = analysis["single_feature"]["rows"]
    with open(out / "single_feature.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "gate_repro.json").write_text(json.dumps(analysis["gate_repro"], indent=1) + "\n")
    dec = {"rule": "spec 9.3", "primary": analysis["primary"], "L": analysis["L"], "n_sentences": analysis["n_sentences"], "n_tokens": analysis["n_tokens"], "n_boot": analysis["n_boot"],
           "seed": analysis["seed"], "single_feature_summary": analysis["single_feature"]["summary"],
           "secondary": {f"{cs}/{v}": analysis["variants"][cs][v]["verdict"] for cs in analysis["variants"] for v in ("minus", "repl")}}
    (out / "decision.json").write_text(json.dumps(dec, indent=1) + "\n")
    return dec
