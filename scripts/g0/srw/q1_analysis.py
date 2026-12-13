"""SRW WP5 Q1: analysis of the J1 outputs and the PRE-STATED decision rules of spec section 3.1. CPU only; reads the job directory (fetched `srw-q1` output) and produces tables and a rule-based
classification. No verdict prose: the reading of the numbers is written afterwards by the analyst.

Parts
  geometry     per-state aggregation of the per-token geometry (`q1_geometry.aggregate`: per-language value, macro = median over languages, two-stage cluster bootstrap CI, seed 2), the matched-norm
               isotropic controls (ISO4/ISO6, paired difference INT - ISO on the same two-stage draws), the numerical FLOOR, binning by |dx|/|x| (own deciles and COMMON bins for all states), flip counts.
  restoration  the restoration share tables of `gap_stats` (sentence-position CI seed 0 on one set of draws shared by every table, language-cluster CI seed 1): bounds, code families, span/cospan,
               haar/rdict controls, floor/BOS/layer variants, and the language group K64 against activity-matched (act), random-64 (rand64) and norm-matched-64 (nm64) controls; paired contrasts
               with Holm (family H-Q1, 7 contrasts), interactions, the bridge check, the nm64 eval-energy diagnostic. INT6 is reported in nats per token only (no share is defined there).
  within       the within-language FVU test of spec 3.5 (per-sentence FVU, language fixed effects, sentence-id cluster bootstrap, seed 4).
  decide       `decide_q1`: the rules of 3.1 as a pure function of a geometry summary and a restoration summary.

Pre-data decisions (progress.md 2026-12-08, D-1 and the reviewer's recommendations) coded here: P-E is read through nm64, rand64 is only a floor (`RULES.e_control_read/e_floor_control`); the nm64 eval
energy is compared with the group's (table `nm64_energy`, no pass/fail threshold); INT6 is reported in nats per token only (`RULES.int6_shares = False`); the sign convention (dx = FP - quantized; a
positive recovered amount = the edit lowers the quantized model's loss) is checked from the data (`sign_convention_check`, `restoration_sign_checks`).

All thresholds live in the frozen `RULES`; `decide_q1` refuses any other values and writes the rule hash (sha256 of the canonical JSON) into its result."""
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_analysis as fa  # noqa: E402
from srw import e1_amplification as e1m  # noqa: E402
from srw import gap_stats as gs  # noqa: E402
from srw import q1_fvu as fvu  # noqa: E402
from srw import q1_geometry as qg  # noqa: E402

STATES_GEO = ("INT4", "INT6", "FLOOR", "ISO4", "ISO6")
ISO_OF = {"INT4": "ISO4", "INT6": "ISO6"}
FAMILY_CONFIGS = {"bounds": ("all", "error", "full"), "codes": ("amp", "flip", "flip_on", "flip_off"), "span": ("span", "cospan"), "random": ("haar0", "haar1", "rdict"),
                  "floor": ("ulp_jitter",), "bos": ("bos_only", "full_bos"), "layers": ("full_L6", "full_L18")}
INT6_FAMILIES = ("bounds", "codes", "span")
E_CONFIGS = {"group": "rescue_K64@{code}", "act": tuple(f"rescuectrl{r}_K64@{{code}}" for r in range(3)), "rand64": tuple(f"rand64_{r}@{{code}}" for r in range(3)),
             "nm64": tuple(f"nm64_{r}@{{code}}" for r in range(3))}
CONTRAST_PAIRS = {"span-all": ("span", "all"), "span-haar0": ("span", "haar0"), "span-rdict": ("span", "rdict"), "amp-all": ("amp", "all"),
                  "group-nm64mean": ("group", "nm64"), "group-rand64mean": ("group", "rand64"), "group-actmean": ("group", "act")}
INTERACTIONS = {"full=all+error": ("full", "all", "error"), "full=span+cospan": ("full", "span", "cospan"), "all=amp+flip": ("all", "amp", "flip"), "flip=flip_on+flip_off": ("flip", "flip_on", "flip_off")}
DECILE_STATS = ("cos_r_e", "rho_r", "phi_flip", "cos_flip_e", "cos_amp_e")


@dataclasses.dataclass(frozen=True)
class Rules:
    """Pre-stated in docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md section 3.1 (predictions, decision rules, outcome table) and 2.4-2.6; fixed before any Q1 data existed."""
    alpha: float = 0.05
    n_boot: int = 2000
    seed_sentence: int = 0
    seed_language: int = 1
    seed_geometry: int = 2
    seed_fvu: int = 4
    min_gap: float = 0.02
    # B (geometry), on the macro median of cos(dr, de)
    cos_int4_max: float = -0.3
    cos_int6_max: float = -0.5
    falsify_band: float = 0.1
    rho_r_int6_min: float = 1.0
    phi_flip_int6_min: float = 0.5
    phi_flip_int4_min: float = 0.35
    # C (restoration, INT4)
    span_strong_lo: float = 0.25
    span_ratio_min: float = 2.0
    span_weak_hi: float = 0.15
    # ISO, E, BOS, FLOOR
    iso_band: float = 0.1
    e_margin: float = 0.01
    bos_only_max: float = 0.05
    full_bos_delta_max: float = 0.05
    ulp_max: float = 0.01
    # pre-data decisions
    e_control_read: str = "nm64"
    e_floor_control: str = "rand64"
    int6_shares: bool = False
    # bridge to the old numbers (macro shares at INT4: all / error / full)
    bridge_targets: tuple = (("all", 0.108), ("error", -0.044), ("full", 0.414))
    bridge_tol: float = 0.002
    bridge_n_languages: int = 27
    holm_family: tuple = ("span-all", "span-haar0", "span-rdict", "amp-all", "group-nm64mean", "group-rand64mean", "group-actmean")
    # within-language FVU (3.5)
    vif_limit: float = 10.0
    fvu_uninformative_corr: float = 0.9


RULES = Rules()


def rules_sha256(rules=None):
    return hashlib.sha256(json.dumps(dataclasses.asdict(rules or RULES), sort_keys=True).encode()).hexdigest()


def _check_rules(rules):
    if rules != RULES:
        raise ValueError("the rules differ from the pre-stated ones (spec 3.1); thresholds cannot be changed in the analysis")


def _f(x):
    return None if x is None else float(x)


def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ================================================================================================ geometry
def _load_geo(job, state):
    import torch
    return torch.load(Path(job) / f"geometry_{state}.pt", weights_only=False, map_location="cpu")


def paired_macro_diff(geo_a, geo_b, stat, B=2000, seed=2, level=0.95):
    """macro(a) - macro(b) of a `q1_geometry` statistic with a two-stage cluster bootstrap on the SAME draws (languages, then sentences within each drawn language), so the difference is paired.
    Both states must hold the same languages and the same sentences (same keys), as INT4/ISO4 and INT6/ISO6 do. -> {stat, point, lo, hi, B, seed}."""
    spec = qg.STAT_SPECS[stat]
    la, lb = np.asarray(geo_a["lang"]).astype(np.int64), np.asarray(geo_b["lang"]).astype(np.int64)
    langs = sorted(np.unique(la).tolist())
    if langs != sorted(np.unique(lb).tolist()):
        raise ValueError("the two states cover different languages")
    A, Bz = [], []
    for l in langs:
        ma, mb = la == l, lb == l
        sa, sb = np.unique(np.asarray(geo_a["sent"])[ma]), np.unique(np.asarray(geo_b["sent"])[mb])
        if not np.array_equal(sa, sb):
            raise ValueError(f"language index {l}: the two states hold different sentences; a paired difference needs the same sentences")
        A.append(qg._Lang(geo_a, ma, spec)); Bz.append(qg._Lang(geo_b, mb, spec))
    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
    point = med(np.array([x.value() for x in A])) - med(np.array([x.value() for x in Bz]))
    rng = np.random.default_rng(seed)
    s = np.empty(B)
    for b in range(B):
        picks = rng.integers(0, len(A), len(A))
        va, vb = np.empty(len(A)), np.empty(len(A))
        for j, p in enumerate(picks):
            S = A[p].S
            m = np.bincount(rng.integers(0, S, S), minlength=S) if S else None
            va[j] = A[p].value(m) if S else float("nan"); vb[j] = Bz[p].value(m) if S else float("nan")
        s[b] = med(va) - med(vb)
    lo, hi = e1m.pct_ci(s, level)
    return {"stat": stat, "point": float(point), "lo": lo, "hi": hi, "B": B, "seed": seed}


def _by_decile_rows(geo, state, stats):
    ref = np.asarray(geo["rel_dx"], dtype=np.float64)
    rows = []
    for st in stats:
        for r in qg.by_decile(np.asarray(geo[st], dtype=np.float64), ref):
            rows.append({"state": state, "stat": st, **r})
    return rows


def _common_bin_rows(geos, stats, n=10):
    """The same |dx|/|x| bins for every state: the edges are the deciles of the pooled INT4 and INT6 rel_dx (equal perturbation size comparison, spec 3.6 #9)."""
    pool = np.concatenate([np.asarray(geos[s]["rel_dx"], dtype=np.float64) for s in ("INT4", "INT6") if s in geos])
    pool = pool[np.isfinite(pool)]
    edges = np.quantile(pool, np.linspace(0, 1, n + 1))
    rows = []
    for state, geo in geos.items():
        ref = np.asarray(geo["rel_dx"], dtype=np.float64)
        bin_ = np.clip(np.searchsorted(edges, ref, side="right") - 1, 0, n - 1)
        for st in stats:
            v = np.asarray(geo[st], dtype=np.float64)
            for b in range(n):
                m = (bin_ == b) & np.isfinite(v) & np.isfinite(ref)
                rows.append({"state": state, "stat": st, "bin": b, "n": int(m.sum()), "ref_lo": float(edges[b]), "ref_hi": float(edges[b + 1]), "median": float(np.median(v[m])) if m.any() else float("nan")})
    return rows


def _flip_rows(geo, state):
    lang = np.asarray(geo["lang"]).astype(np.int64)
    fc = np.asarray(geo["flip_counts"])
    cols = {k: np.asarray(geo[k], dtype=np.float64) for k in ("cnt_A", "cnt_off", "cnt_on", "l0_fp", "l0_q")}
    rows = []
    for li, code in enumerate(geo["languages"]):
        m = lang == li
        if not m.any():
            continue
        fp, fm = fc[li, 0].astype(np.int64), fc[li, 1].astype(np.int64)
        top = lambda v: float(np.sort(v)[::-1][:10].sum() / v.sum()) if v.sum() > 0 else float("nan")
        rows.append({"state": state, "language": code, "n_tokens": int(m.sum()), "mean_cnt_A": float(cols["cnt_A"][m].mean()), "mean_cnt_off": float(cols["cnt_off"][m].mean()),
                     "mean_cnt_on": float(cols["cnt_on"][m].mean()), "mean_l0_fp": float(cols["l0_fp"][m].mean()), "mean_l0_q": float(cols["l0_q"][m].mean()),
                     "total_f_plus_switched_off": int(fp.sum()), "total_f_minus_switched_on": int(fm.sum()), "n_features_flipped_f_plus": int((fp > 0).sum()),
                     "n_features_flipped_f_minus": int((fm > 0).sum()), "top10_share_f_plus": top(fp), "top10_share_f_minus": top(fm)})
    return rows


def geometry_sign_checks(geo):
    """Data checks of the sign convention (dx = x_fp - x_q, dr + de = dx; F+ = on in FP only = `cnt_off`, F- = on in the quantized state only = `cnt_on`). -> {check: {ok, detail}}."""
    g = lambda k: np.asarray(geo[k], dtype=np.float64)
    out = {}
    s = g("s_r") + g("s_e") + g("s_x")
    fin = np.isfinite(s)
    err = float(np.max(np.abs(s[fin] - 1.0))) if fin.any() else float("nan")
    out["energy_identity"] = {"ok": None if not fin.any() else bool(err < 1e-3), "detail": {"max_abs_error": err, "n_tokens": int(fin.sum())}}
    c, d = g("cos_r_e"), g("dot_re")
    m = np.isfinite(c) & np.isfinite(d) & (np.abs(c) > 1e-6)
    bad = int((np.sign(c[m]) != np.sign(d[m])).sum())
    out["cos_sign_matches_dot"] = {"ok": bool(bad == 0), "detail": {"n_mismatch": bad, "n_checked": int(m.sum())}}
    lang = np.asarray(geo["lang"]).astype(np.int64)
    fc = np.asarray(geo["flip_counts"]).astype(np.int64)
    off = [int(g("cnt_off")[lang == l].sum()) for l in range(fc.shape[0])]
    on = [int(g("cnt_on")[lang == l].sum()) for l in range(fc.shape[0])]
    ok = off == fc[:, 0].sum(1).tolist() and on == fc[:, 1].sum(1).tolist()
    out["flip_counts_match_token_counts"] = {"ok": bool(ok), "detail": {"F_plus_equals_cnt_off": off == fc[:, 0].sum(1).tolist(), "F_minus_equals_cnt_on": on == fc[:, 1].sum(1).tolist()}}
    return out


def sign_convention_check(job):
    """`geometry_sign_checks` on every geometry file of the job -> {"<state>:<check>": {ok, detail}}."""
    out = {}
    for st in STATES_GEO:
        if (Path(job) / f"geometry_{st}.pt").exists():
            for k, v in geometry_sign_checks(_load_geo(job, st)).items():
                out[f"{st}:{k}"] = v
    return out


def analyse_geometry(job, n_boot=None, rules=RULES, stats=None, states=STATES_GEO):
    """-> dict: macro {(state, stat): {macro, lo, hi, n_tokens, n_excluded}}, by_language rows, iso {state: paired INT - ISO difference of cos_r_e} (+ iso_pool for cos_r_e_pool), by_decile, by_common_bins,
    flips, sign (data checks), summary (the input of `decide_q1`)."""
    _check_rules(rules)
    B = rules.n_boot if n_boot is None else n_boot
    stats = list(stats or qg.STAT_SPECS)
    geos = {s: _load_geo(job, s) for s in states if (Path(job) / f"geometry_{s}.pt").exists()}
    if not geos:
        raise FileNotFoundError(f"no geometry_*.pt in {job}")
    macro, by_lang = {}, []
    for s, geo in geos.items():
        langs = list(geo["languages"])
        for st in stats:
            a = qg.aggregate(geo, st, B=B, seed=rules.seed_geometry)
            macro[(s, st)] = {"macro": a["macro"], "lo": a["ci"][0], "hi": a["ci"][1], "n_tokens": int(sum(a["n_tokens"].values())), "n_excluded": int(sum(a["n_excluded"].values()))}
            for li, v in a["per_language"].items():
                by_lang.append({"state": s, "stat": st, "language": langs[li], "value": v, "n_tokens": a["n_tokens"][li], "n_excluded": a["n_excluded"][li]})
    iso, iso_pool = {}, {}
    for s, t in ISO_OF.items():
        if s in geos and t in geos:
            iso[s] = paired_macro_diff(geos[s], geos[t], "cos_r_e", B=B, seed=rules.seed_geometry)
            iso_pool[s] = paired_macro_diff(geos[s], geos[t], "cos_r_e_pool", B=B, seed=rules.seed_geometry)
    dec, flips = [], []
    for s, geo in geos.items():
        dec += _by_decile_rows(geo, s, DECILE_STATS)
        flips += _flip_rows(geo, s)
    common = _common_bin_rows(geos, DECILE_STATS) if "INT4" in geos or "INT6" in geos else []
    sign = {}
    for s, geo in geos.items():
        for k, v in geometry_sign_checks(geo).items():
            sign[f"{s}:{k}"] = v
    summary = {"states": {s: {st: {k: _f(macro[(s, st)][k]) for k in ("macro", "lo", "hi")} for st in stats} for s in ("INT4", "INT6") if s in geos}, "iso": {s: {"stat": v["stat"], **{k: _f(v[k]) for k in ("point", "lo", "hi")}} for s, v in iso.items()},
               "iso_pool": {s: {"stat": v["stat"], **{k: _f(v[k]) for k in ("point", "lo", "hi")}} for s, v in iso_pool.items()}, "rules_sha256": rules_sha256(rules), "n_boot": B}
    return {"macro": macro, "by_language": by_lang, "iso": iso, "iso_pool": iso_pool, "by_decile": dec, "by_common_bins": common, "flips": flips, "sign": sign, "summary": summary}


# ================================================================================================ restoration
def _rebase(run, base):
    """The run with its unedited baseline replaced by `base`'s (same languages, same token counts): used when a family file's `none` is not bitwise the one of the bounds file (a soft gate G-NONE failure)."""
    items = {}
    for (t, n), (nll, nt) in run._items.items():
        items[f"{t}|{n}"] = {"nll": nll, "ntok": nt}
    for t in run.languages:
        nll, nt = base.base(t)
        items[f"{t}|none"] = {"nll": nll, "ntok": nt}
    return fa.Run(run.label, items, run.stats, run.fidelity, run.languages, run.ids)


def _identical_none(a, b):
    return all(np.array_equal(a.base(t)[0], b.base(t)[0]) and np.array_equal(a.base(t)[1], b.base(t)[1]) for t in a.languages)


def _load_precision(job, prec, fams, required):
    job = Path(job)
    runs, none_check = {}, {}
    bounds_path = job / f"restore_{prec}_bounds.pt"
    if not bounds_path.exists():
        raise FileNotFoundError(f"{bounds_path} missing")
    bounds = fa.Run.from_file(bounds_path)
    for fam in fams:
        p = job / f"restore_{prec}_{fam}.pt"
        if not p.exists():
            if required:
                raise FileNotFoundError(f"{p} missing")
            continue
        run = bounds if fam == "bounds" else fa.Run.from_file(p)
        same = _identical_none(run, bounds)
        none_check[fam] = {"identical_to_bounds": bool(same)}
        runs[fam] = run if same else _rebase(run, bounds)
    return runs, none_check


def _energy(run, code, names):
    r = []
    for n in names:
        s = run.stats.get(f"{code}|{n}")
        if s is None or not s.get("sum_dx2"):
            return None
        r.append(float(s["sum_delta2"]) / float(s["sum_dx2"]))
    return float(np.mean(r))


def _norm_ratio(run, code, names):
    r = []
    for n in names:
        s = run.stats.get(f"{code}|{n}")
        if s is None or not s.get("rows") or "sum_norm_ratio" not in s:
            return None
        r.append(float(s["sum_norm_ratio"]) / float(s["rows"]))
    return float(np.mean(r))


def _clean(c):
    return {k: v for k, v in c.items() if k != "samples"}


def _rec_macro(table):
    codes = list(table["languages"])
    if not codes:
        return None
    pt = float(np.mean([table["languages"][c]["rec"]["point"] for c in codes]))
    lo, hi = e1m.pct_ci(np.mean([table["languages"][c]["rec"]["samples"] for c in codes], axis=0))
    return pt, lo, hi


def bridge_check(macros, rules=RULES, n_languages=None):
    """Macro INT4 shares of all / error / full against 0.108 / -0.044 / 0.414 (tolerance 0.002). `ok` None = not checkable (missing, or not the 27-language run)."""
    rows = []
    for cfg, target in rules.bridge_targets:
        v = macros.get(cfg)
        ok = None if v is None or (n_languages is not None and n_languages != rules.bridge_n_languages) else bool(abs(v - target) <= rules.bridge_tol)
        rows.append({"config": cfg, "target": target, "value": v, "diff": None if v is None else v - target, "tolerance": rules.bridge_tol, "ok": ok, "n_languages": n_languages})
    return rows


def bridge_vs_old(new_q, new_fp, old_q, old_fp):
    """Bitwise comparison of the per-sentence `none` NLL (quantized and FP) and of all / error / full with the old rescue files (`rescue_all`, `rescue_error`, `rescue_full`), on the common languages."""
    langs = [c for c in new_q.languages if c in old_q.languages and c in old_fp.languages]
    mx, n, bit = 0.0, 0, True
    pairs = [(new_q, old_q, "none", "none"), (new_fp, old_fp, "none", "none")] + [(new_q, old_q, a, b) for a, b in (("all", "rescue_all"), ("error", "rescue_error"), ("full", "rescue_full"))]
    for rn, ro, an_, bn in pairs:
        for c in langs:
            if not (rn.has(c, an_) and ro.has(c, bn)):
                continue
            x = rn.base(c)[0] if an_ == "none" else rn.delta(c, an_)[0] + rn.base(c)[0]
            y = ro.base(c)[0] if bn == "none" else ro.delta(c, bn)[0] + ro.base(c)[0]
            n += 1
            bit &= bool(np.array_equal(x, y))
            mx = max(mx, float(np.max(np.abs(x - y))) if len(x) else 0.0)
    return {"bitwise": bool(bit and n > 0), "max_abs_diff": mx, "n_comparisons": n, "languages": langs}


def analyse_restoration(job, n_boot=None, rules=RULES):
    """Share tables and contrasts of spec 3.1 (INT4) and the nats-per-token tables of INT6. One set of sentence-position draws (`fa.draws(300, B, 0)`) serves every table, so every contrast is paired.
    -> dict: macro {(precision, config): row}, by_language rows, contrasts (Holm, H-Q1), interactions, descriptive, nm64_energy rows + summary, none_check, bridge, gaps, summary (the `decide_q1` input)."""
    _check_rules(rules)
    B = rules.n_boot if n_boot is None else n_boot
    job = Path(job)
    fp = fa.Run.from_file(job / "restore_FP_none.pt")
    n = len(next(iter(fp.ids.values())))
    D = fa.draws(n, B, rules.seed_sentence)
    macro, by_lang, T, none_check, gaps = {}, [], {}, {}, {}
    runs4, nc4 = _load_precision(job, "INT4", list(FAMILY_CONFIGS) + ["controls"], required=True)
    none_check.update(nc4)
    plan = [("INT4", fam, cfgs) for fam, cfgs in FAMILY_CONFIGS.items()]
    run_of = {}
    for _, fam, cfgs in plan:
        for c in cfgs:
            run_of[("INT4", c)] = (runs4[fam], c)
    for c, names in E_CONFIGS.items():
        run_of[("INT4", c)] = (runs4["controls"], names if isinstance(names, str) else list(names))
    runs6 = {}
    if (job / "restore_INT6_bounds.pt").exists():
        runs6, nc6 = _load_precision(job, "INT6", INT6_FAMILIES, required=False)
        none_check.update({f"INT6_{k}": v for k, v in nc6.items()})
        for fam, run in runs6.items():
            names = sorted({c for code in run.languages for c in run.configs_on(code)})
            for c in names:
                run_of[("INT6", c)] = (run, c)
    for (prec, cfg), (run, spec) in run_of.items():
        t = gs.share_table(run, fp, spec, D=D, min_gap=rules.min_gap if (prec == "INT4" or rules.int6_shares) else float("inf"))
        T[(prec, cfg)] = t
        rec = _rec_macro(t)
        cl = gs.cluster_ci(t, B=B, seed=rules.seed_language)
        m = t["macro"]
        macro[(prec, cfg)] = {"precision": prec, "config": cfg, "n_languages": len(t["languages"]), "n_defined": len(t["defined"]),
                              "share": None if m is None else m["point"], "share_lo": None if m is None else m["lo"], "share_hi": None if m is None else m["hi"],
                              "cl_lo": None if cl is None else cl["lo"], "cl_hi": None if cl is None else cl["hi"],
                              "rec": None if rec is None else rec[0], "rec_lo": None if rec is None else rec[1], "rec_hi": None if rec is None else rec[2]}
        names = [spec] if isinstance(spec, str) else list(spec)
        for code, v in t["languages"].items():
            gaps.setdefault(prec, {})[code] = v["gap"]["point"]
            nm = [x.replace("{code}", code) for x in names]
            glo, ghi = e1m.pct_ci(v["gap"]["samples"]); rlo, rhi = e1m.pct_ci(v["rec"]["samples"])
            sh = v["share"]
            by_lang.append({"precision": prec, "language": code, "config": cfg, "gap": v["gap"]["point"], "gap_lo": glo, "gap_hi": ghi, "rec": v["rec"]["point"], "rec_lo": rlo, "rec_hi": rhi,
                            "share": None if sh is None else sh["point"], "share_lo": None if sh is None else sh["lo"], "share_hi": None if sh is None else sh["hi"], "energy_captured": _energy(run, code, nm)})
    # contrasts: family H-Q1 with Holm, 7 tests (a test that cannot be evaluated counts with p = 1)
    raw, evaluable = {}, {}
    for name, (a, b) in CONTRAST_PAIRS.items():
        ta, tb = T.get(("INT4", a)), T.get(("INT4", b))
        try:
            c = gs.contrast(ta, tb)
            raw[name] = _clean(c); evaluable[name] = True
        except (ValueError, TypeError, AttributeError):
            raw[name] = {"point": None, "lo": None, "hi": None, "p": 1.0}; evaluable[name] = False
    fam = gs.holm_family({k: raw[k] for k in rules.holm_family}, rules.alpha)
    contrasts = {k: {**v, "evaluable": evaluable[k], "reject": bool(v["reject"] and evaluable[k]), "p_holm": float(v["p_holm"])} for k, v in fam.items()}
    inter = {}
    for name, (w, a, b) in INTERACTIONS.items():
        try:
            inter[name] = _clean(gs.interaction(T[("INT4", w)], T[("INT4", a)], T[("INT4", b)])); inter[name]["evaluable"] = True
        except (ValueError, TypeError, AttributeError, KeyError):
            inter[name] = {"point": None, "lo": None, "hi": None, "p": None, "evaluable": False}
    sh = lambda c: macro[("INT4", c)]["share"]
    desc = {}
    for h in ("haar0", "rdict"):
        s_, h_ = sh("span"), sh(h)
        desc[f"span_over_{h}"] = None if s_ is None or h_ is None or h_ <= 0 else s_ / h_
    try:
        desc["full_bos_minus_full"] = _clean(gs.contrast(T[("INT4", "full_bos")], T[("INT4", "full")]))
    except (ValueError, TypeError, AttributeError):
        desc["full_bos_minus_full"] = {"point": None, "lo": None, "hi": None, "p": None}
    desc["layer_order_L6_L12_L18"] = [sh("full_L6"), sh("full"), sh("full_L18")]
    desc["bos_only"] = sh("bos_only"); desc["ulp_jitter"] = sh("ulp_jitter")
    # nm64 eval-energy diagnostic (spec 3.4: the achieved match on eval data, group against norm-matched controls)
    e_run = runs4["controls"]
    e_rows = []
    for code in T[("INT4", "group")]["languages"]:
        ev = {k: _energy(e_run, code, [x.replace("{code}", code) for x in ([v] if isinstance(v, str) else v)]) for k, v in E_CONFIGS.items()}
        nr = {k: _norm_ratio(e_run, code, [x.replace("{code}", code) for x in ([v] if isinstance(v, str) else v)]) for k, v in E_CONFIGS.items()}
        ratio = lambda a, b: None if ev[a] is None or ev[b] in (None, 0) else ev[a] / ev[b]
        e_rows.append({"language": code, "group": ev["group"], "act": ev["act"], "rand64": ev["rand64"], "nm64": ev["nm64"], "nm64_over_group": ratio("nm64", "group"),
                       "rand64_over_group": ratio("rand64", "group"), "act_over_group": ratio("act", "group"), "norm_ratio_group": nr["group"], "norm_ratio_nm64": nr["nm64"], "norm_ratio_rand64": nr["rand64"]})
    rr = [r["nm64_over_group"] for r in e_rows if r["nm64_over_group"] is not None]
    e_sum = {"n_languages": len(rr), "median_ratio": float(np.median(rr)) if rr else None, "min_ratio": float(min(rr)) if rr else None, "max_ratio": float(max(rr)) if rr else None}
    bridge = bridge_check({c: sh(c) for c in ("all", "error", "full")}, rules, n_languages=macro[("INT4", "all")]["n_defined"])
    summary = {"shares": {c: {"point": macro[("INT4", c)]["share"], "lo": macro[("INT4", c)]["share_lo"], "hi": macro[("INT4", c)]["share_hi"], "cl_lo": macro[("INT4", c)]["cl_lo"], "cl_hi": macro[("INT4", c)]["cl_hi"]}
                          for c in sorted({c for (p, c) in macro if p == "INT4"}) if macro[("INT4", c)]["share"] is not None},
               "contrasts": {k: {x: v[x] for x in ("point", "lo", "hi", "p", "p_holm", "reject", "evaluable")} for k, v in contrasts.items()},
               "descriptive": desc, "interactions": inter, "nm64_energy": e_sum, "none_check": none_check, "bridge": bridge, "rules_sha256": rules_sha256(rules), "n_boot": B}
    for key, name in (("e_contrast_group_minus_nm64", "group-nm64mean"), ("e_contrast_group_minus_rand64", "group-rand64mean")):
        c = contrasts[name]
        if c["evaluable"]:
            summary[key] = {x: c[x] for x in ("point", "lo", "hi")}
    return {"macro": macro, "by_language": by_lang, "contrasts": contrasts, "interactions": inter, "descriptive": desc, "nm64_energy": e_rows, "nm64_energy_summary": e_sum, "none_check": none_check,
            "bridge": bridge, "gaps": gaps, "summary": summary}


def restoration_sign_checks(res):
    """Sign convention of the restoration tables: positive recovered amount = the edit lowers the quantized model's loss; the gap (quantized minus FP loss) is positive; share = rec / gap."""
    g4 = res["gaps"].get("INT4", {})
    full = res["macro"].get(("INT4", "full"), {})
    rows = [r for r in res["by_language"] if r["precision"] == "INT4" and r["share"] is not None]
    err = max((abs(r["share"] - r["rec"] / r["gap"]) for r in rows), default=0.0)
    return {"gap_positive": {"ok": bool(g4 and np.mean(list(g4.values())) > 0), "detail": {"mean_gap_nats_per_token": float(np.mean(list(g4.values()))) if g4 else None}},
            "full_recovers": {"ok": bool(full.get("rec") is not None and full["rec"] > 0), "detail": {"macro_rec_full": full.get("rec")}},
            "share_is_rec_over_gap": {"ok": bool(err < 1e-12), "detail": {"max_abs_error": err, "n_languages_checked": len(rows)}}}


# ================================================================================================ within-language FVU
PRED = ("fvu", "log_n", "mean_abs_x")


def _within_arrays(job):
    import torch
    job = Path(job)
    fid = torch.load(job / "fidelity_sent_FP.pt", weights_only=False, map_location="cpu")
    q = fa.Run.from_file(job / "restore_INT4_bounds.pt")
    langs = [c for c in fid["languages"] if c in q.languages]
    Y, X = [], {k: [] for k in PRED}
    for c in langs:
        i = fid["languages"].index(c)
        n_fid = fid["n"][i].numpy().astype(np.int64)
        nll_none, nt = q.base(c)
        if not np.array_equal(n_fid, nt):
            raise ValueError(f"{c}: the token counts of fidelity_sent_FP.pt and of the restoration items differ (sentence misalignment)")
        g = {k: -q.delta(c, k)[0] for k in ("all", "error", "full")}
        Y.append((g["full"] - g["all"] - g["error"]) / nt)
        X["fvu"].append(fid["sum_err2"][i].numpy() / fid["sum_x2"][i].numpy())
        X["log_n"].append(np.log(nt.astype(np.float64)))
        X["mean_abs_x"].append(fid["sum_xnorm"][i].numpy() / nt)
    return langs, np.array(Y, dtype=np.float64), {k: np.array(v, dtype=np.float64) for k, v in X.items()}


def _zscore_within(a):
    """z-score along the sentence axis within each language (axis -1); languages with no variation give zeros."""
    mu = a.mean(-1, keepdims=True)
    sd = a.std(-1, keepdims=True)
    return np.where(sd > 0, (a - mu) / np.where(sd > 0, sd, 1.0), 0.0)


def _fit(Y, X, cols):
    """Pooled OLS of the within-language demeaned outcome on the within-language z-scored predictors (= OLS with language fixed effects). Returns beta per column."""
    y = (Y - Y.mean(-1, keepdims=True)).ravel()
    Z = np.stack([_zscore_within(X[c]).ravel() for c in cols], 1)
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return beta


def within_language(job, n_boot=None, rules=RULES):
    """Spec 3.5, within-language test. Per sentence i of language l: y_i = [g_full - g_all - g_err] / N_i (nats per token, INT4; g_c = NLL_none - NLL_c); predictors FVU_i (FP: sum err^2 / sum x^2), log N_i, mean |x|_i,
    z-scored within language; OLS with language fixed effects; CI: sentence-id cluster bootstrap (the same resampled ids in every language, B draws, seed 4). Models: FVU alone, and FVU with log N and |x|.
    Also the within-language correlations of FVU with log N and |x| and VIFs (on ranks, as `q1_fvu`); the test is uninformative if a correlation reaches `fvu_uninformative_corr`."""
    _check_rules(rules)
    B = rules.n_boot if n_boot is None else n_boot
    langs, Y, X = _within_arrays(job)
    n = Y.shape[1]
    D = np.random.default_rng(rules.seed_fvu).integers(0, n, size=(B, n))
    models = {"alone": ("fvu",), "controlled": PRED}
    out = {}
    for name, cols in models.items():
        pt = _fit(Y, X, cols)
        bs = np.array([_fit(Y[:, d], {k: X[k][:, d] for k in cols}, cols) for d in D])
        out[name] = {c: {"beta": float(pt[j]), "lo": e1m.pct_ci(bs[:, j])[0], "hi": e1m.pct_ci(bs[:, j])[1], "p": e1m.boot_p_two_sided(bs[:, j], 0.0)} for j, c in enumerate(cols)}
    Z = {c: _zscore_within(X[c]).ravel() for c in PRED}
    corr = lambda a, b: float(np.corrcoef(Z[a], Z[b])[0, 1]) if Z[a].std() > 0 and Z[b].std() > 0 else float("nan")
    import pandas as pd
    vif = fvu.vif_table(pd.DataFrame({c: Z[c] for c in PRED}))
    c1, c2 = corr("fvu", "log_n"), corr("fvu", "mean_abs_x")
    unin = bool(max(abs(c1), abs(c2)) >= rules.fvu_uninformative_corr)
    res = {"languages": langs, "n_languages": len(langs), "n_sentences": n, "units": "nats per token per within-language SD of the predictor", "models": out,
           "collinearity": {"corr_fvu_logN": c1, "corr_fvu_absx": c2, "corr_logN_absx": corr("log_n", "mean_abs_x"), "vif": [{"predictor": r["predictor"], "vif": float(r["vif"])} for _, r in vif.iterrows()],
                            "uninformative": unin}, "n_boot": B, "seed": rules.seed_fvu}
    res["decision"] = decide_fvu(res, rules)
    return res


def decide_fvu(res, rules=RULES):
    """'SAE reconstruction quality drives the non-additivity' only if beta_FVU > 0 with CI above 0 both alone and with log N and |x| in the model; 'uninformative' if the within-language collinearity of FVU with
    log N or |x| reaches 0.9; otherwise 'not_separated'."""
    _check_rules(rules)
    if res["collinearity"]["uninformative"]:
        out = "uninformative"
    else:
        a, c = res["models"]["alone"]["fvu"], res["models"]["controlled"]["fvu"]
        out = "fvu_drives_nonadditivity" if (a["beta"] > 0 and a["lo"] > 0 and c["beta"] > 0 and c["lo"] > 0) else "not_separated"
    return {"outcome": out, "rules_sha256": rules_sha256(rules)}


# ================================================================================================ decision rules (spec 3.1)
def _ok(x):
    return x is not None and not (isinstance(x, float) and np.isnan(x))


def _iso_state(d, rules):
    """INT - ISO (macro median cos): 'differs' = INT more negative by >= 0.1 with the CI excluding 0; 'similar' = CI inside (-0.1, 0.1); 'opposite' = ISO more negative by >= 0.1."""
    if d is None or not all(_ok(d.get(k)) for k in ("point", "lo", "hi")):
        return "not_evaluable"
    if d["point"] <= -rules.iso_band and d["hi"] < 0:
        return "differs"
    if d["point"] >= rules.iso_band and d["lo"] > 0:
        return "opposite"
    if d["lo"] > -rules.iso_band and d["hi"] < rules.iso_band:
        return "similar"
    return "indeterminate"


def decide_q1(geometry, restoration, rules=RULES):
    """The decision rules and outcome table of spec 3.1 as a pure function of a geometry summary (`analyse_geometry(...)["summary"]`) and a restoration summary (`analyse_restoration(...)["summary"]`).
    Returns {B, C, ISO, E, row, predictions, rules_sha256}; nothing else is read. Missing inputs give 'not_evaluable', never a guess."""
    _check_rules(rules)
    h = rules_sha256(rules)
    for s in (geometry, restoration):
        if s.get("rules_sha256", h) != h:
            raise ValueError("these summaries were not produced under the pre-stated rules")
    st = geometry.get("states", {})
    cos = lambda s, k="cos_r_e": (st.get(s, {}).get(k) or {})
    c4, c6 = cos("INT4"), cos("INT6")
    # B
    if not all(_ok(x.get(k)) for x in (c4, c6) for k in ("macro", "lo", "hi")):
        B = "not_evaluable"
    elif c4["hi"] < rules.cos_int4_max and c6["hi"] < rules.cos_int6_max:
        B = "confirm"
    elif all(-rules.falsify_band <= x["lo"] and x["hi"] <= rules.falsify_band for x in (c4, c6)):
        B = "falsify"
    else:
        B = "partial"
    # ISO
    iso_in = geometry.get("iso", {})
    iso_states = {s: _iso_state(iso_in.get(s), rules) for s in ("INT4", "INT6")}
    vals = set(iso_states.values())
    iso = vals.pop() if len(vals) == 1 else "mixed"
    # C
    sh = restoration.get("shares", {})
    con = restoration.get("contrasts", {})
    need = ("span", "haar0", "rdict")
    if not all(k in sh and _ok(sh[k].get("point")) for k in need) or not all(_ok(sh["span"].get(k)) for k in ("lo", "hi")):
        C, strong = "not_evaluable", None
    else:
        span = sh["span"]
        ratio_ok = all(span["point"] >= rules.span_ratio_min * sh[h_]["point"] for h_ in ("haar0", "rdict"))
        holm_ok = all(con.get(k, {}).get("reject", False) and con.get(k, {}).get("evaluable", True) for k in ("span-haar0", "span-rdict"))
        strong = bool(span["lo"] >= rules.span_strong_lo and holm_ok and ratio_ok)
        C = "span_strong" if strong else "span_weak" if span["hi"] <= rules.span_weak_hi else "intermediate"
    # outcome table
    if B == "not_evaluable" or C == "not_evaluable":
        row = None
    elif B == "falsify":
        row = "R5_downstream_nonadditivity"
    elif B == "partial":
        row = "R4_partial_no_mechanism_claim"
    elif C == "span_strong":
        row = {"differs": "R1_codes_overreact_iso_differs", "similar": "R2_property_of_sae_iso_similar"}.get(iso, f"unlisted_confirm_span_strong_iso_{iso}")
    elif C == "span_weak":
        row = "R3_codes_cancel_damage_outside_span"
    else:
        row = "unlisted_confirm_intermediate"
    # E (read through nm64; rand64 is only a floor)
    cd = restoration.get("e_contrast_group_minus_nm64")
    cr = restoration.get("e_contrast_group_minus_rand64")
    if not cd or not all(_ok(cd.get(k)) for k in ("point", "lo", "hi")):
        E_out = "not_evaluable"
    elif cd["lo"] > 0:
        E_out = "language_features_carry_more" if cd["point"] >= rules.e_margin else "positive_below_margin"
    elif cd["hi"] < 0:
        E_out = "language_features_carry_less"
    else:
        E_out = "proportional"
    E = {"outcome": E_out, "control_read": rules.e_control_read, "floor_control": rules.e_floor_control, "group_not_above_rand64": None if not cr or not _ok(cr.get("point")) else bool(cr["point"] <= 0)}
    # predictions: point checks against the stated thresholds (descriptive; the decision rules above are the CI-based ones)
    pt = lambda s, k: (st.get(s, {}).get(k) or {}).get("macro")
    cmp = lambda f, *a: None if any(not _ok(x) for x in a) else bool(f(*a))
    pp = lambda c: (sh.get(c) or {}).get("point")
    contr_pt = lambda k: (con.get(k) or {}).get("point")
    p = {"P1_cos_int4": cmp(lambda x: x < rules.cos_int4_max, pt("INT4", "cos_r_e")), "P1_cos_int6": cmp(lambda x: x < rules.cos_int6_max, pt("INT6", "cos_r_e")),
         "P1_rho_int6": cmp(lambda x: x > rules.rho_r_int6_min, pt("INT6", "rho_r")),
         "P2_phi_int6": cmp(lambda x: x >= rules.phi_flip_int6_min, pt("INT6", "phi_flip_pool")), "P2_phi_int4": cmp(lambda x: x >= rules.phi_flip_int4_min, pt("INT4", "phi_flip_pool")),
         "P2_flip_more_anti_aligned": cmp(lambda a4, b4, a6, b6: a4 < b4 and a6 < b6, pt("INT4", "cos_flip_e"), pt("INT4", "cos_amp_e"), pt("INT6", "cos_flip_e"), pt("INT6", "cos_amp_e")),
         "P3_span_ge_0.25": cmp(lambda x: x >= rules.span_strong_lo, pp("span")),
         "P3_span_ge_2x_haar0": cmp(lambda s, h_: s >= rules.span_ratio_min * h_, pp("span"), pp("haar0")), "P3_span_ge_2x_rdict": cmp(lambda s, h_: s >= rules.span_ratio_min * h_, pp("span"), pp("rdict")),
         "P3_amp_ge_all": cmp(lambda a, b: a >= b, pp("amp"), pp("all")),
         "P_ISO_within_0.1": None if not all(_ok((iso_in.get(s) or {}).get("point")) for s in ("INT4", "INT6")) else bool(all(abs(iso_in[s]["point"]) < rules.iso_band for s in ("INT4", "INT6"))),
         "P_E_group_minus_nm64_le_0.01": cmp(lambda x: x <= rules.e_margin, contr_pt("group-nm64mean")), "P_E_group_above_rand64": cmp(lambda x: x > 0, contr_pt("group-rand64mean")),
         "P_BOS_bos_only_lt_0.05": cmp(lambda x: x < rules.bos_only_max, pp("bos_only")), "P_BOS_full_bos_minus_full_le_0.05": cmp(lambda a, b: a - b <= rules.full_bos_delta_max, pp("full_bos"), pp("full")),
         "P_LAYER_order": cmp(lambda a, b, c: a < b < c, pp("full_L6"), pp("full"), pp("full_L18")), "P_FLOOR_ulp_le_0.01": cmp(lambda x: abs(x) <= rules.ulp_max, pp("ulp_jitter"))}
    return {"B": {"outcome": B, "cos_r_e_int4": c4, "cos_r_e_int6": c6}, "C": {"outcome": C, "span_share": sh.get("span"), "strong_conditions_met": strong}, "ISO": {"outcome": iso, "per_state": iso_states},
            "E": E, "row": row, "predictions": p, "rules_sha256": h}
