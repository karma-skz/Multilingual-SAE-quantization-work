"""SRW Q3: the pre-declared section-9.2 sensitivity analyses of the 2026-12-08 spec (CPU only; exploratory, NOT part of the Holm family H-Q3 or of the frozen RULES).

 1. draw-0-only recompute. Control draw 0 is the only draw that contains none of the flagged dense features 1041, 6810, 4667, 1178 for English and Japanese (checked against the groups manifest here, not assumed).
    (a) E1 (teacher-forced loss): dE_l = E_INT4 - E_FP of every language against control draw 0 alone (paired sentence bootstrap, same resampled positions for both states; B = 10,000, seed 0 as E1);
    (b) Q3 (generation): X_l^s = N(zero_K64) - N(ctrl0) for FP and INT4, P3.1 contrast with draw 0 only (prompt-id cluster bootstrap, RULES.n_boot / RULES.seed).
    Rule fixed in the spec: if English's INT4 harm drop disappears with draw 0 only, the English result is treated as a control artifact.
 2. exploratory Spearman of E1 dE against the per-language whole-residual restoration share (Q2 config `rescue_full`) and against the per-language loss gap (nats per token), language bootstrap (RULES.n_boot, RULES.seed).
Inputs are read-only; every threshold that exists in `q3_analysis.RULES` is taken from there."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import e1_amplification as e1m  # noqa: E402
from srw import q3_analysis as an  # noqa: E402

FLAGGED = (1041, 6810, 4667, 1178)
N_DRAWS_USED = 3                                           # E1 and Q3 evaluate control draws ctrl0-ctrl2 only (the manifest holds 5)
REPO = Path(__file__).resolve().parents[3]
PROJECT = REPO.parent


def flagged_draws(manifest, lang, k="K64", flagged=FLAGGED):
    """-> (group_flagged, [flagged features in ctrl draw r for r ...]) for one language (group = first k of the `all` ordering as used by q3_generate)."""
    g = set(manifest["groups"][lang]["all"][:64] if k == "K64" else manifest["groups"][lang][k])
    f = set(flagged)
    return sorted(f & g), [sorted(f & set(d)) for d in manifest["controls"][lang][k]]


def clean_draws(manifest, lang):
    return [r for r, fl in enumerate(flagged_draws(manifest, lang)[1]) if not fl]


# ------------------------------------------------------------------------------------------------ E1 draw-0-only
def e1_draws_table(fp, q, draws_keep, n_boot=10000, seed=0, languages=None):
    """fp, q: the func_lm_eval item dicts (torch.load). dE_l computed against the controls named by `draws_keep` (list of draw indices, sorted by the item names ctrl0..). -> {lang: dict}"""
    out = {}
    for c in (languages or fp["languages"]):
        if fp["ids"][c] != q["ids"][c]:
            raise ValueError(f"{c}: sentence ids differ between states")
        raw = {}
        for s, d in (("fp", fp), ("q", q)):
            it = d["items"]
            names = sorted(k for k in it if k.startswith(f"{c}|ctrl") and k.endswith(f"_K64@{c}"))
            raw[s] = {"none": it[f"{c}|none"]["nll"].numpy(), "group": it[f"{c}|zero_K64@{c}"]["nll"].numpy(), "ctrls": np.stack([it[names[r]]["nll"].numpy() for r in draws_keep])}
            raw["ntok"] = it[f"{c}|none"]["ntok"].numpy()
        out[c] = raw
    P = {c: e1m.prepare(r) for c, r in out.items()}
    n = len(next(iter(P.values()))["ntok"])
    D = e1m.draws(n, n_boot, seed)
    res = {}
    for c, p in P.items():
        m, b = e1m.language_metrics(p), e1m.language_metrics(p, D)
        lo, hi = e1m.pct_ci(b["dE"])
        res[c] = {"E_fp": m["E_fp"], "E_q": m["E_q"], "dE": m["dE"], "dE_lo": lo, "dE_hi": hi, "p": e1m.boot_p_two_sided(b["dE"]), "ratio": m["ratio"]}
    return res


# ------------------------------------------------------------------------------------------------ Q3 draw-0-only
def excess_with(a, state, ctrl_idx):
    """X [L, n] = N(zero_K64) - mean over the control columns `ctrl_idx` (0..2 = ctrl0..ctrl2; COND_ORDER columns 2..4)."""
    return a[state][:, 1] - a[state][:, [2 + r for r in ctrl_idx]].mean(1)


def q3_draws_table(records, sets, ctrl_idx, rules=an.RULES, kind="primary"):
    """P3.1-type contrast and per-language X for FP and INT4 using only the control draws in `ctrl_idx`. -> dict. Does not touch dB (it does not involve controls)."""
    langs = list(sets["D3"]) + list(sets["U18"]) + list(sets["flat"])
    a = an.arrays(records, langs, [rules.baseline_state, rules.quant_state], kind)
    n = a[rules.baseline_state].shape[-1]
    ix = {l: i for i, l in enumerate(langs)}
    D = an.prompt_draws(n, rules.n_boot, rules.seed)
    res = {"ctrl_idx": list(ctrl_idx), "n_prompts": n, "per_language": {}}
    for s in (rules.baseline_state, rules.quant_state):
        X = excess_with(a, s, ctrl_idx)
        Xb = an.group_means(X, D)
        for l in langs:
            i = ix[l]
            lo, hi = an._ci(Xb[i])
            res["per_language"].setdefault(l, {})[s] = {"X": float(X[i].mean()), "lo": lo, "hi": hi, "p": e1m.boot_p_two_sided(Xb[i], 0.0)}
        g1, g2 = [ix[l] for l in sets["D3"]], [ix[l] for l in sets["U18"]]
        smp = an.group_contrast_samples(X, g1, g2, D)
        lo, hi = an._ci(smp)
        res[f"P3.1_{s}"] = {"point": float(X[g1].mean() - X[g2].mean()), "lo": lo, "hi": hi, "p": e1m.boot_p_two_sided(smp, 0.0)}
    return res


# ------------------------------------------------------------------------------------------------ exploratory Spearman
def spearman_boot(x, y, n_boot, seed):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = an._spearman(x, y)
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(n_boot):
        k = rng.integers(0, len(x), len(x))
        b.append(an._spearman(x[k], y[k]))
    b = np.array([v for v in b if np.isfinite(v)])
    lo, hi = e1m.pct_ci(b)
    return {"rho": rho, "lo": lo, "hi": hi, "p": e1m.boot_p_two_sided(b, 0.0), "n": len(x)}


def read_q2_restoration(path, config="rescue_full"):
    with open(path, newline="") as f:
        return {r["language"]: {"share": float(r["share"]) if r["share"] not in ("", "nan") else float("nan"), "gap": float(r["gap_nats_per_token"]), "defined": r["share_defined"] == "True"}
                for r in csv.DictReader(f) if r["config"] == config}


def read_e1_full(path):
    with open(path, newline="") as f:
        return {r["language"]: {k: float(r[k]) for k in ("dE", "dE_draw0", "dE_draw1", "dE_draw2", "E_fp", "E_q", "gap")} for r in csv.DictReader(f)}


def spearman_table(e1, q2, rules=an.RULES):
    langs = [l for l in e1 if l in q2]
    out = {"n_languages": len(langs), "languages": langs}
    for ename, ekey in (("dE_3draw", "dE"), ("dE_draw0", "dE_draw0")):
        x = [e1[l][ekey] for l in langs]
        out[f"{ename}_vs_share"] = spearman_boot(x, [q2[l]["share"] for l in langs], rules.n_boot, rules.seed)
        out[f"{ename}_vs_gap"] = spearman_boot(x, [q2[l]["gap"] for l in langs], rules.n_boot, rules.seed)
    return out


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--q3-analysis", default=str(REPO / "out/srw/q3_fallback"), help="dir with lid_labels.jsonl (from the lid stage)")
    ap.add_argument("--manifest", default=str(REPO / "reports/functional_validation/groups_manifest.json"))
    ap.add_argument("--e1-fp", default=str(PROJECT / "transfer_runs/func_inputs/gptq_eval/func_lm_eval_FP.pt"))
    ap.add_argument("--e1-q", default=str(PROJECT / "transfer_runs/func_inputs/gptq_eval/func_lm_eval_INT4.pt"))
    ap.add_argument("--e1-table", default=str(an.E1_TABLE) if hasattr(an, "E1_TABLE") else str(REPO / "out/srw/e1_amplification/gptq_int4/language_level.csv"))
    ap.add_argument("--q2-restoration", default=str(REPO / "out/srw/q2_lowrank/restoration_by_language.csv"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    outd = Path(a.out or a.q3_analysis)
    outd.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.manifest).read_text())
    sets = json.loads((Path(__file__).resolve().parent / "prereg/q3_sets.json").read_text())
    langs = list(sets["D3"]) + list(sets["U18"]) + list(sets["flat"])
    clean = {l: [r for r in clean_draws(manifest, l) if r < N_DRAWS_USED] for l in langs}      # the manifest has 5 control draws, E1 and Q3 only evaluated ctrl0-2
    flagged = {l: {"group": flagged_draws(manifest, l)[0], "ctrl": flagged_draws(manifest, l)[1]} for l in langs}
    res = {"flagged_features": list(FLAGGED), "clean_ctrl_draws": clean, "flagged": {l: v for l, v in flagged.items() if v["group"] or any(v["ctrl"])}}

    import torch
    fp, q = torch.load(a.e1_fp, weights_only=False), torch.load(a.e1_q, weights_only=False)
    e1_all = e1_draws_table(fp, q, [0, 1, 2])
    e1_d0 = e1_draws_table(fp, q, [0])
    e1_clean = {l: e1_draws_table(fp, q, clean[l], languages=[l])[l] if clean[l] else None for l in ("eng_Latn", "jpn_Jpan")}
    res["e1"] = {"all3": e1_all, "draw0": e1_d0, "clean_draws_only": e1_clean}

    records = an.read_jsonl(Path(a.q3_analysis) / "lid_labels.jsonl")
    res["q3"] = {"all3": q3_draws_table(records, sets, [0, 1, 2]), "draw0": q3_draws_table(records, sets, [0])}
    res["q3"]["clean_eng"] = q3_draws_table(records, sets, clean["eng_Latn"])
    res["q3"]["clean_jpn"] = q3_draws_table(records, sets, clean["jpn_Jpan"])

    e1full = read_e1_full(a.e1_table)
    q2 = read_q2_restoration(a.q2_restoration)
    res["spearman"] = spearman_table(e1full, q2)
    res["rules_sha256"] = an.rules_sha256()
    (outd / "sensitivity_draw0.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(outd / "e1_draw0_by_language.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["language", "dE_all3", "dE_all3_lo", "dE_all3_hi", "dE_draw0", "dE_draw0_lo", "dE_draw0_hi", "p_draw0", "E_fp_draw0", "E_q_draw0", "clean_ctrl_draws"])
        for l in e1_all:
            x, y = e1_all[l], e1_d0[l]
            w.writerow([l, x["dE"], x["dE_lo"], x["dE_hi"], y["dE"], y["dE_lo"], y["dE_hi"], y["p"], y["E_fp"], y["E_q"], " ".join(map(str, clean.get(l, [])))])
    with open(outd / "q3_draw0_by_language.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["language", "state", "X_all3", "X_draw0", "X_draw0_lo", "X_draw0_hi", "p_draw0"])
        for l in langs:
            for s in ("FP", "INT4"):
                x, y = res["q3"]["all3"]["per_language"][l][s], res["q3"]["draw0"]["per_language"][l][s]
                w.writerow([l, s, x["X"], y["X"], y["lo"], y["hi"], y["p"]])
    print(json.dumps({k: res[k] for k in ("spearman",)}, indent=1, default=float)[:3000])
    return res


if __name__ == "__main__":
    main()
