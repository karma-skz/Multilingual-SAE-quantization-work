"""Partial-evidence report of the Gemma-2-9B GPTQ recovery run (amendment A2). CPU only.

The three-arm analysis of amendment A1 (`phase1_gemma9b_compare.py`) needs all three arms and refuses to run without the matched-RTN arm. With about 3 Jarvis GPU-hours left only the GPTQ arm of tier 1 (Study G)
can be added to the completed legacy-RTN run. This module says what that GPTQ-only evidence can and cannot show. It never gives the A1 verdict (consistent / partly consistent / different): the matched-RTN arm and
tier 2 are missing and stay marked missing. Every number comes from the frozen Study G code (`phase1_llama_compare.evaluate`, `phase1_gain_analysis`, the helpers of the A1 module); nothing is recalibrated.

Pre-specified statistics (the same definitions and thresholds as Q0 to Q2 of A1, restricted to what exists; tested languages = groups of at least 16 members, req(x) = ga.required(n, x)):
  R0  the GPTQ arm satisfies P1 at FP and the dose rule P3a at INT4 (Q0 for the GPTQ arm only);
  R1  r(arm) = median over the tested languages with a positive FP value of the net harm at the deepest down ratio, INT4 over FP. Evaluable only if the legacy arm meets P3b. Holds if r(GPTQ) <= r(legacy) - 0.3 and
      the per-language ratio is below the legacy one in at least req(20) languages (Q1 WITHOUT its clause r(GPTQ) <= r(matched RTN), which cannot be tested);
  R2  only if an INT6 run exists: the GPTQ macro retention at INT6 lies in [0.85, 1.15] (Q2 for the GPTQ arm only);
  R3  reported, never pass or fail: the per-language difference of the INT4-over-FP ratios (GPTQ minus legacy) with a 95 % bootstrap interval over languages, the number of languages where GPTQ is lower, and Q3 (H-G5b,
      languages whose best factor at INT4 is above 1) for the GPTQ arm.
GPTQ-only reading (NOT the A1 verdict): consistent = R0 and R1 (and R2 if run); partly consistent = R0 and not R1 (failed or not evaluable); different = not R0 or R2 failed.
Both arms need the states FP and INT4 (the FP file is the legacy arm's); a missing state or tested language raises a ValueError that names it."""
import argparse
import json
from pathlib import Path

import numpy as np

import phase1_gain_analysis as ga
import phase1_gemma9b_compare as gc
import phase1_llama_compare as lc

ARMS = ("legacy", "gptq")
NOT_EVALUATED = ["the matched-RTN arm (Q0 and Q2 for that arm, and the clause r(GPTQ) <= r(matched RTN) of Q1)", "tier 2 (Phase 1 survival and loss: S1 to S4) for every arm", "the full A1 verdict"]
Q1_DROP = gc.Q1_DROP
Q2_BAND = gc.Q2_BAND


def _check(arms, tested):
    missing = [a for a in ARMS if a not in arms]
    if missing:
        raise ValueError(f"missing arm(s) {missing}: the GPTQ-only report needs {list(ARMS)}")
    for name in ARMS:
        g = arms[name]
        absent = [s for s in ("FP", "INT4") if s not in g.states]
        if absent:
            raise ValueError(f"arm {name}: the state(s) {absent} are missing (needed: FP, INT4)")
        gone = [c for c in tested if c not in g.languages]
        if gone:
            raise ValueError(f"arm {name}: the tested language(s) {gone} are not in its runs")
    ref = arms["legacy"].runs["FP"].ids
    if any(list(arms["gptq"].runs["FP"].ids[c]) != list(ref[c]) for c in tested):
        raise ValueError("arm gptq: the sentence ids of the full-precision run differ from those of arm legacy")


def evaluate_gptq_recovery(arms, tested, n_boot=2000, n_boot_languages=5000, seed=0):
    """arms: {"legacy", "gptq": ga.GainRuns}; tested: the tested languages. -> {"arms", "R0", "R1", "R2", "R3", "Q3", "reading", "not_evaluated", "tested", "n_tested", ...}."""
    tested = list(tested)
    _check(arms, tested)
    per_arm, tables, h5 = {}, {}, {}
    for name in ARMS:
        g = arms[name]
        res = lc.evaluate(g, tested, n_boot, n_boot_languages, seed)
        res["P2a"] = gc._restrict_p2a(res, g)
        per_arm[name] = res
        tables[name] = ga.build_table(g, n_boot=n_boot, seed=seed)
        h5[name] = ga.h_g5(tables[name], g, None, seed, n_boot)
    ratios = {name: gc._ratios(tables[name], arms[name], tested) for name in ARMS}
    n = len(tested); required = ga.required(n, 20)
    r = {a: per_arm[a]["P3b"]["median_ratio"] for a in ARMS}
    evaluable = bool(per_arm["legacy"]["P3b"]["met"])
    common = [c for c in tested if c in ratios["gptq"] and c in ratios["legacy"]]
    lower = int(sum(1 for c in common if ratios["gptq"][c] < ratios["legacy"][c]))
    diff = [ratios["gptq"][c] - ratios["legacy"][c] for c in common]
    lo, hi = lc.median_ci(diff, n_boot_languages, seed) if diff else (None, None)
    r0 = {"P1_gptq": bool(per_arm["gptq"]["P1"]["met"]), "P3a_INT4_gptq": bool(per_arm["gptq"]["P3a"]["INT4"]["met"])}
    r0["met"] = bool(r0["P1_gptq"] and r0["P3a_INT4_gptq"])
    ok1 = evaluable and all(v is not None for v in r.values()) and r["gptq"] <= r["legacy"] - Q1_DROP and lower >= required
    r1 = {"evaluable": evaluable, "legacy_p3b_met": evaluable, "r": r, "required_drop": Q1_DROP, "count_lower": lower, "required": required, "met": bool(ok1)}
    if "INT6" in arms["gptq"].states:
        v = per_arm["gptq"]["P2"]["retention"].get("INT6")
        r2 = {"run": True, "band": list(Q2_BAND), "retention_int6": v, "met": bool(v is not None and Q2_BAND[0] <= v <= Q2_BAND[1])}
    else:
        r2 = {"run": False, "band": list(Q2_BAND), "retention_int6": None, "met": None}
    r3 = {"n_languages": len(common), "median_difference": float(np.median(diff)) if diff else None, "ci95": [lo, hi], "count_gptq_lower": lower, "differences": {c: float(d) for c, d in zip(common, diff)}}
    q3 = {"H-G5b": {"count": h5["gptq"]["b"]["count"], "n": h5["gptq"]["b"]["n"], "met": h5["gptq"]["b"]["met"]}, "H-G5a_met": h5["gptq"]["a"]["met"], "best_factor_above_one": int(h5["gptq"]["alpha_up_count"]["INT4"])}
    if not r0["met"] or r2["met"] is False:
        reading = "different"
    else:
        reading = "consistent" if r1["met"] else "partly consistent"
    return {"arms": per_arm, "R0": r0, "R1": r1, "R2": r2, "R3": r3, "Q3_gptq": q3, "reading": reading, "a1_verdict": "not given", "not_evaluated": NOT_EVALUATED, "tested": tested, "n_tested": n,
            "n_boot": n_boot, "n_boot_languages": n_boot_languages, "seed": seed, "ratios_int4_over_fp": ratios}


def _load(legacy_dirs, gptq_dirs, ratios_json, manifest):
    """-> ({arm: GainRuns}, {arm: info}, tested). The GPTQ arm's full-precision run is the legacy arm's (the directory holding `func_lm_eval_FP.pt`)."""
    fp_dirs = [d for d in legacy_dirs if list(Path(d).glob("func_lm_eval_FP.pt"))]
    if len(fp_dirs) != 1:
        raise ValueError(f"exactly one legacy directory must hold func_lm_eval_FP.pt, found {len(fp_dirs)}")
    man = json.loads(Path(manifest).read_text())
    arms, info = {}, {}
    for name, dirs in (("legacy", list(legacy_dirs)), ("gptq", fp_dirs + list(gptq_dirs))):
        arms[name], info[name] = ga.load_runs(dirs, ratios_json)
        if list(man["languages"]) != list(arms[name].languages):
            raise ValueError(f"the manifest and the {name} runs cover different languages")
    return arms, info, lc.tested_languages(man)


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def report_text(res):
    r0, r1, r2, r3, q3 = res["R0"], res["R1"], res["R2"], res["R3"], res["Q3_gptq"]
    yn = lambda b: "not run" if b is None else ("yes" if b else "no")
    L = ["# Gemma-2-9B GPTQ recovery run: partial evidence (amendment A2)", "",
         "**This is NOT the A1 verdict.** Only the GPTQ arm of tier 1 (Study G) was added to the completed legacy-RTN run. Not evaluated: " + "; ".join(res["not_evaluated"]) + ". One model, one SAE layer, one run per arm; "
         "nothing is recalibrated for 9B. Every difference below is shown with its uncertainty; a result that fails its pre-set rule is a result.", "",
         f"Tested languages: {res['n_tested']} (groups of at least 16 members). Bootstrap: {res['n_boot']} sentence resamples, {res['n_boot_languages']} language resamples, seed {res['seed']}.", "",
         "| statistic | rule (A2) | result | met? |", "|---|---|---|---|",
         f"| R0 GPTQ arm: P1 at FP and the dose rule at INT4 | both hold | P1 {yn(r0['P1_gptq'])}, dose rule at INT4 {yn(r0['P3a_INT4_gptq'])} | **{yn(r0['met'])}** |",
         f"| R1 the INT4 amplification is smaller with GPTQ than with legacy RTN | evaluable only if legacy meets P3b; r(GPTQ) <= r(legacy) - {r1['required_drop']}; GPTQ below legacy in at least {r1['required']} languages | "
         f"legacy meets P3b: {yn(r1['evaluable'])}; r legacy {_f(r1['r']['legacy'])}, r GPTQ {_f(r1['r']['gptq'])}; lower in {r1['count_lower']} of {res['n_tested']} | " + (f"**{yn(r1['met'])}**" if r1["evaluable"] else "**not evaluable**") + " |",
         f"| R2 INT6 macro retention of GPTQ in [{r2['band'][0]}, {r2['band'][1]}] | only if an INT6 run exists | {('retention ' + _f(r2['retention_int6'])) if r2['run'] else 'no INT6 run'} | **{yn(r2['met'])}** |", "",
         f"**R3 (reported, no pass or fail).** Per-language difference of the INT4-over-FP net-harm ratios, GPTQ minus legacy: median {_f(r3['median_difference'])}, 95 % interval over languages [{_f(r3['ci95'][0])}, {_f(r3['ci95'][1])}] "
         f"({r3['n_languages']} languages; GPTQ lower in {r3['count_gptq_lower']}). Q3 for GPTQ: H-G5b {q3['H-G5b']['count']} of {q3['H-G5b']['n']} languages ({'met' if q3['H-G5b']['met'] else 'not met'}); "
         f"languages with a best factor above 1 at INT4: {q3['best_factor_above_one']}.", "",
         f"**GPTQ-only reading: {res['reading']}** (consistent = R0 and R1, and R2 if run; partly consistent = R0 and not R1; different = not R0 or R2 failed). This words only what was run; it does not replace the A1 verdict, which stays 'not given'.", "",
         "Amplified ablation harm does not show that the quantization damage sits in language features; it shows how the harm of switching those features off changes with the weights."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Gemma-2-9B GPTQ recovery run: the partial-evidence report of tier 1 (R0 to R3, amendment A2).")
    ap.add_argument("--legacy-g", nargs="+", required=True, help="the completed legacy job directories (func_lm_eval_<state>.pt + meta_lm_eval.json); exactly one holds the FP run")
    ap.add_argument("--gptq-g", nargs="+", required=True, help="the GPTQ job directories (INT4, optionally INT6)")
    ap.add_argument("--manifest", required=True); ap.add_argument("--ratios-json", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--n-boot-languages", type=int, default=5000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    arms, info, tested = _load(a.legacy_g, a.gptq_g, a.ratios_json, a.manifest)
    res = evaluate_gptq_recovery(arms, tested, a.n_boot, a.n_boot_languages, a.seed)
    res["meta"] = {"study_g_runs": info}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=gc._jsonable) + "\n")
    (out / "report.md").write_text(report_text(res))
    print(f"wrote {a.out}: GPTQ-only reading {res['reading']} (A1 verdict not given)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
