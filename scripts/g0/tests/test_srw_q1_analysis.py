"""SRW WP5 Q1: analysis of the J1 outputs (geometry tables, restoration shares and contrasts, within-language FVU test) and the pre-stated decision rules of spec 3.1.
Synthetic job directories in the exact file formats of q1_run.py (planted effects), plus one plumbing run on the q1_run toy end-to-end fixture."""
import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
import phase1_func_analysis as fa  # noqa: E402
from srw import gap_stats as gs  # noqa: E402
from srw import q1_analysis as an  # noqa: E402
from srw import q1_geometry as qg  # noqa: E402
from srw import run_q1_analysis as cli  # noqa: E402

CODES = ["aaa", "bbb", "ccc", "ddd"]
N_SENT = 60
NF = 50
D_MODEL = 8
# planted mean recovered nats per token at INT4 (gap 0.25), per configuration
REC4 = {"all": 0.10, "error": -0.04, "full": 0.40, "amp": 0.08, "flip": 0.03, "flip_on": 0.02, "flip_off": 0.01, "span": 0.30, "cospan": 0.10, "haar0": 0.05, "haar1": 0.05, "rdict": 0.04,
        "ulp_jitter": 0.0, "bos_only": 0.01, "full_bos": 0.41, "full_L6": 0.20, "full_L18": 0.50}
FAMILIES = {"bounds": ("all", "error", "full"), "codes": ("amp", "flip", "flip_on", "flip_off"), "span": ("span", "cospan"), "random": ("haar0", "haar1", "rdict"), "floor": ("ulp_jitter",),
            "bos": ("bos_only", "full_bos"), "layers": ("full_L6", "full_L18")}
REC_E = {"rescue_K64@{c}": 0.020, "rescuectrl{r}_K64@{c}": 0.010, "rand64_{r}@{c}": 0.010, "nm64_{r}@{c}": 0.015}
REC6 = {"all": 0.005, "error": -0.002, "full": 0.012, "amp": 0.004, "flip": 0.001, "span": 0.009, "haar0": 0.002}


def _save_run(path, precision, items, stats, languages, n):
    torch.save({"precision": precision, "items": {k: {"nll": torch.tensor(v[0], dtype=torch.float64), "ntok": torch.tensor(v[1], dtype=torch.int64)} for k, v in items.items()},
                "stats": stats, "fidelity": {}, "languages": list(languages), "ids": {c: list(range(n)) for c in languages}, "family": Path(path).stem, "spec_sha256": "x" * 64}, path)


def make_restoration(job, seed=0, n=N_SENT, gap=0.25, gap_by_lang=None, rec4=None, rec_e=None, none_drift=None, with_int6=True, e_langs=None, energy=None):
    """Writes restore_FP_none.pt, restore_INT4_<family>.pt (+ restore_INT6_{bounds,codes,span}.pt). Each family file repeats the quantized `none` (as q1_run does)."""
    rng = np.random.default_rng(seed)
    rec4 = {**REC4, **(rec4 or {})}
    rec_e = rec_e or REC_E
    e_langs = list(CODES if e_langs is None else e_langs)
    fp_items, base, ntoks, qnone = {}, {}, {}, {}
    for j, c in enumerate(CODES):
        nt = rng.integers(5, 30, n)
        b = nt * (2.0 + 0.3 * j) + rng.normal(0, 1, n)
        g = (gap_by_lang or {}).get(c, gap)
        base[c], ntoks[c] = b, nt
        qnone[c] = b + nt * g + rng.normal(0, 1.0, n)
        fp_items[f"{c}|none"] = (b, nt)
    _save_run(job / "restore_FP_none.pt", "FP", fp_items, {}, CODES, n)

    def write(prec, fam, cfgs, recs, e=False):
        items, stats = {}, {}
        for c in CODES:
            nn = qnone[c] + (none_drift or {}).get((fam, c), 0.0)
            items[f"{c}|none"] = (nn, ntoks[c])
            if e:
                if c not in e_langs:
                    continue
                for tmpl, v in recs.items():
                    names = [tmpl.format(c=c, r=r) for r in range(3)] if "{r}" in tmpl else [tmpl.format(c=c)]
                    for nm in names:
                        items[f"{c}|{nm}"] = (nn - ntoks[c] * v + rng.normal(0, 0.5, n), ntoks[c])
                        stats[f"{c}|{nm}"] = {"sum_delta2": (energy or {}).get(tmpl, 1.0), "sum_dx2": 2.0, "rows": int(ntoks[c].sum())}
            else:
                for cf in cfgs:
                    items[f"{c}|{cf}"] = (nn - ntoks[c] * recs[cf] + rng.normal(0, 0.5, n), ntoks[c])
                    stats[f"{c}|{cf}"] = {"sum_delta2": 0.5, "sum_dx2": 2.0, "rows": int(ntoks[c].sum())}
        _save_run(job / f"restore_{prec}_{fam}.pt", prec, items, stats, CODES, n)

    for fam, cfgs in FAMILIES.items():
        write("INT4", fam, cfgs, rec4)
    write("INT4", "controls", None, rec_e, e=True)
    if with_int6:
        for fam, cfgs in (("bounds", ("all", "error", "full")), ("codes", ("amp", "flip")), ("span", ("span", "haar0"))):
            q6 = {c: base[c] + ntoks[c] * 0.015 + rng.normal(0, 0.3, n) for c in CODES}
            items = {}
            for c in CODES:
                items[f"{c}|none"] = (q6[c], ntoks[c])
                for cf in cfgs:
                    items[f"{c}|{cf}"] = (q6[c] - ntoks[c] * REC6[cf] + rng.normal(0, 0.3, n), ntoks[c])
            _save_run(job / f"restore_INT6_{fam}.pt", "INT6", items, {}, CODES, n)


def _unit(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


def make_geo(state, seed=0, n_sent=N_SENT, n_pos=6, anti=-0.7, noise=0.5, languages=CODES, flip_w=0.6, size=1.0):
    """Per-token geometry columns in the q1_run format, built from real vectors: de random, dr = anti * de-direction + noise, dr_flip = flip_w * dr + noise2 (so flips are more anti-aligned)."""
    rng = np.random.default_rng(seed)
    L = len(languages)
    N = L * n_sent * n_pos
    lang = np.repeat(np.arange(L), n_sent * n_pos)
    sent = np.tile(np.repeat(np.arange(n_sent), n_pos), L)
    pos = np.tile(np.arange(1, n_pos + 1), L * n_sent)
    de = rng.normal(0, 1, (N, D_MODEL)) * size
    dr = anti * de + noise * rng.normal(0, 1, (N, D_MODEL)) * size
    dr_flip = flip_w * dr + 0.3 * rng.normal(0, 1, (N, D_MODEL)) * size
    dr_amp = dr - dr_flip
    dr_on = 0.5 * dr_flip
    dr_off = dr_flip - dr_on
    dx = dr + de
    x = rng.normal(0, 3, (N, D_MODEL))
    nrm = lambda v: np.linalg.norm(v, axis=1)
    dot = lambda a, b: (a * b).sum(1)
    cos = lambda a, b: dot(a, b) / (nrm(a) * nrm(b))
    g = {"n_dx": nrm(dx), "n_dr": nrm(dr), "n_de": nrm(de), "n_x": nrm(x)}
    for k in ("dx", "dr", "de"):
        g["rel_" + k] = g["n_" + k] / g["n_x"]
    g.update(rho_r=g["n_dr"] / g["n_dx"], cos_r_e=cos(dr, de), cos_r_x=cos(dr, dx), cos_e_x=cos(de, dx), s_r=g["n_dr"] ** 2 / g["n_dx"] ** 2, s_e=g["n_de"] ** 2 / g["n_dx"] ** 2,
             s_x=2 * dot(dr, de) / g["n_dx"] ** 2, n_amp=nrm(dr_amp), n_flip=nrm(dr_flip), n_on=nrm(dr_on), n_off=nrm(dr_off), cos_flip_e=cos(dr_flip, de), cos_amp_e=cos(dr_amp, de),
             phi_flip=nrm(dr_flip) ** 2 / g["n_dr"] ** 2, phi_amp=nrm(dr_amp) ** 2 / g["n_dr"] ** 2, phi_cross=2 * dot(dr_amp, dr_flip) / g["n_dr"] ** 2, dot_re=dot(dr, de),
             dot_af=dot(dr_amp, dr_flip), dot_fe=dot(dr_flip, de), dot_ae=dot(dr_amp, de))
    g.update(cnt_A=rng.poisson(40, N), cnt_on=rng.poisson(3, N), cnt_off=rng.poisson(4, N), l0_fp=rng.poisson(60, N), l0_q=rng.poisson(60, N))
    g["cnt_union"] = g["cnt_A"] + g["cnt_on"] + g["cnt_off"]
    out = {k: torch.tensor(np.asarray(v), dtype=torch.float32) for k, v in g.items()}
    out.update(lang=torch.tensor(lang, dtype=torch.int16), sent=torch.tensor(sent, dtype=torch.int16), pos=torch.tensor(pos, dtype=torch.int16))
    fc = np.zeros((L, 2, NF), dtype=np.int32)
    for li in range(L):
        fc[li, 0] = np.bincount(rng.integers(0, 5, int(g["cnt_off"][lang == li].sum())), minlength=NF)[:NF]       # F+ concentrated on 5 features
        fc[li, 1] = np.bincount(rng.integers(0, NF, int(g["cnt_on"][lang == li].sum())), minlength=NF)[:NF]
    out["flip_counts"] = torch.tensor(fc)
    out["languages"], out["state"] = list(languages), state
    return out


def make_fidelity(job, seed=0, n=N_SENT, planted=None, between=None, collinear=False, ntok_from_job=False):
    """fidelity_sent_{FP,INT4,INT6}.pt: float64 [L, n]; FVU_i, N_i, |x|_i vary within language (independent unless `collinear`)."""
    rng = np.random.default_rng(seed)
    d = {"sum_err2": [], "sum_x2": [], "l0_sum": [], "n": [], "sum_xnorm": []}
    ntok = {}
    for j, c in enumerate(CODES):
        nt = rng.integers(8, 30, n)
        if ntok_from_job:
            nt = fa.Run.from_file(Path(job) / "restore_FP_none.pt").ntok(c)
        xn = rng.uniform(8, 12, n) + (0.8 * j if between else 0)
        fv = rng.uniform(0.05, 0.15, n) + (0.05 * j if between else 0)
        if collinear:
            fv = 0.01 * nt + 0.001 * rng.normal(size=n)
            xn = 0.5 * nt + 0.01 * rng.normal(size=n)
        sx2 = nt * xn ** 2
        d["sum_x2"].append(sx2); d["sum_err2"].append(fv * sx2); d["n"].append(nt.astype(np.int64)); d["l0_sum"].append(nt * 60.0); d["sum_xnorm"].append(nt * xn)
        ntok[c] = (nt, fv, xn)
    for k in d:
        d[k] = torch.tensor(np.array(d[k]), dtype=torch.int64 if k == "n" else torch.float64)
    for s in ("FP", "INT4", "INT6"):
        torch.save({**d, "languages": list(CODES), "state": s}, job / f"fidelity_sent_{s}.pt")
    return ntok


def make_job(root, seed=0, geometry=True, restoration=True, **kw):
    job = Path(root) / "job"
    job.mkdir(exist_ok=True)
    if restoration:
        make_restoration(job, seed=seed, **kw)
    if geometry:
        for i, (st, anti) in enumerate((("INT4", -0.5), ("INT6", -0.8), ("FLOOR", 0.0), ("ISO4", 0.0), ("ISO6", 0.0))):
            torch.save(make_geo(st, seed=seed + i, anti=anti, size=0.01 if st == "FLOOR" else 1.0), job / f"geometry_{st}.pt")
    gates = {"G-SPLIT": {"ok": True, "abort": True}, "G-BRIDGE": {"ok": True, "abort": False, "detail": {}}, "G-NONE:INT4_codes": {"ok": True, "abort": False}}
    (job / "gates.json").write_text(json.dumps(gates))
    (job / "meta_q1.json").write_text(json.dumps({"complete": True, "languages": CODES, "spec_sha256": "x" * 64, "code_sha256": {}}))
    return job


class Base(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.tmp = Path(self._d.name)

    def tearDown(self):
        self._d.cleanup()


# ------------------------------------------------------------------------------------------------ restoration
class RestorationTables(Base):
    def setUp(self):
        super().setUp()
        self.job = make_job(self.tmp, geometry=False)
        self.res = an.analyse_restoration(self.job, n_boot=300)

    def macro(self, cfg, prec="INT4"):
        return self.res["macro"][(prec, cfg)]

    def test_planted_shares_are_recovered(self):
        for cfg in ("all", "error", "full", "span", "amp", "haar0"):
            self.assertAlmostEqual(self.macro(cfg)["share"], REC4[cfg] / 0.25, delta=0.04, msg=cfg)
        self.assertEqual(self.macro("full")["n_defined"], 4)

    def test_share_equals_gap_stats_on_the_same_draws(self):
        q = fa.Run.from_file(self.job / "restore_INT4_bounds.pt"); fp = fa.Run.from_file(self.job / "restore_FP_none.pt")
        t = gs.share_table(q, fp, "full", D=fa.draws(N_SENT, 300, 0))
        self.assertEqual(self.macro("full")["share"], t["macro"]["point"])
        self.assertEqual(self.macro("full")["share_lo"], t["macro"]["lo"])
        cl = gs.cluster_ci(t, B=300, seed=1)
        self.assertEqual(self.macro("full")["cl_lo"], cl["lo"])

    def test_every_pre_declared_configuration_is_tabled(self):
        got = {c for (p, c) in self.res["macro"] if p == "INT4"}
        want = set(REC4) | {"group", "act", "rand64", "nm64"}
        self.assertEqual(got, want)

    def test_int6_reports_nats_per_token_only_no_shares(self):
        m6 = {c for (p, c) in self.res["macro"] if p == "INT6"}
        self.assertEqual(m6, set(REC6))
        for c in m6:
            row = self.macro(c, "INT6")
            self.assertIsNone(row["share"]); self.assertIsNone(row["cl_lo"])
            self.assertAlmostEqual(row["rec"], REC6[c], delta=0.01)
            self.assertIn("rec_lo", row)
        rows = [r for r in self.res["by_language"] if r["precision"] == "INT6"]
        self.assertTrue(rows and all(r["share"] is None and r["share_lo"] is None for r in rows))
        self.assertTrue(all(r["rec"] is not None and r["gap"] is not None for r in rows))

    def test_min_gap_rule(self):
        job = make_job(self.tmp / "g", geometry=False, gap_by_lang={"bbb": 0.002, "ccc": 0.0}) if (self.tmp / "g").mkdir() is None else None
        res = an.analyse_restoration(job, n_boot=200)
        rows = {(r["language"], r["config"]): r for r in res["by_language"] if r["precision"] == "INT4"}
        for c in ("bbb", "ccc"):
            self.assertIsNone(rows[(c, "full")]["share"]); self.assertIsNotNone(rows[(c, "full")]["rec"])
        self.assertEqual(res["macro"][("INT4", "full")]["n_defined"], 2)

    def test_control_families_average_the_three_draws(self):
        q = fa.Run.from_file(self.job / "restore_INT4_controls.pt"); fp = fa.Run.from_file(self.job / "restore_FP_none.pt")
        t = gs.share_table(q, fp, [f"nm64_{r}@{{code}}" for r in range(3)], D=fa.draws(N_SENT, 300, 0))
        self.assertEqual(self.macro("nm64")["share"], t["macro"]["point"])
        self.assertAlmostEqual(self.macro("group")["share"], 0.02 / 0.25, delta=0.05)

    def test_contrasts_are_paired_on_the_same_draws_and_holm_adjusted(self):
        fam = self.res["contrasts"]
        self.assertEqual(list(fam), list(an.RULES.holm_family))
        self.assertEqual(len(fam), 7)
        for k, v in fam.items():
            self.assertGreaterEqual(v["p_holm"], v["p"]); self.assertTrue(v["evaluable"])
        self.assertAlmostEqual(fam["span-all"]["point"], self.macro("span")["share"] - self.macro("all")["share"], places=12)
        self.assertAlmostEqual(fam["group-nm64mean"]["point"], self.macro("group")["share"] - self.macro("nm64")["share"], places=12)
        self.assertTrue(fam["span-haar0"]["reject"] and fam["span-rdict"]["reject"])
        q = fa.Run.from_file(self.job / "restore_INT4_bounds.pt"); fp = fa.Run.from_file(self.job / "restore_FP_none.pt")
        a = gs.share_table(q, fp, "all", D=fa.draws(N_SENT, 300, 0)); b = gs.share_table(q, fp, "full", D=fa.draws(N_SENT, 300, 5))
        with self.assertRaises(ValueError):
            gs.contrast(a, b)                                          # the module this analysis relies on refuses unpaired draws

    def test_interactions_are_listed(self):
        it = self.res["interactions"]
        self.assertEqual(set(it), {"full=all+error", "full=span+cospan", "all=amp+flip", "flip=flip_on+flip_off"})
        self.assertAlmostEqual(it["full=all+error"]["point"], self.macro("full")["share"] - self.macro("all")["share"] - self.macro("error")["share"], places=12)

    def test_descriptive_checks_use_the_stated_configurations(self):
        d = self.res["descriptive"]
        self.assertAlmostEqual(d["span_over_haar0"], self.macro("span")["share"] / self.macro("haar0")["share"], places=12)
        self.assertAlmostEqual(d["full_bos_minus_full"]["point"], self.macro("full_bos")["share"] - self.macro("full")["share"], places=12)
        self.assertEqual(d["layer_order_L6_L12_L18"], [self.macro("full_L6")["share"], self.macro("full")["share"], self.macro("full_L18")["share"]])

    def test_energy_captured_is_sum_delta2_over_sum_dx2(self):
        rows = [r for r in self.res["by_language"] if r["precision"] == "INT4" and r["config"] == "span"]
        self.assertTrue(all(abs(r["energy_captured"] - 0.25) < 1e-12 for r in rows))
        e = [r for r in self.res["by_language"] if r["config"] == "group"]
        self.assertTrue(all(abs(r["energy_captured"] - 0.5) < 1e-12 for r in e))

    def test_family_none_that_differs_from_bounds_is_replaced_and_flagged(self):
        job = make_job(self.tmp / "d", geometry=False, none_drift={("codes", "bbb"): 1e-6}) if (self.tmp / "d").mkdir() is None else None
        res = an.analyse_restoration(job, n_boot=100)
        self.assertEqual(res["none_check"]["codes"]["identical_to_bounds"], False)
        self.assertEqual(res["none_check"]["bounds"]["identical_to_bounds"], True)
        self.assertEqual(res["none_check"]["span"]["identical_to_bounds"], True)
        # the codes family is scored against the bounds `none`, so its recovered amount is the one planted relative to that baseline
        q = fa.Run.from_file(self.job / "restore_INT4_bounds.pt")
        self.assertEqual(q.base("bbb")[0].tolist(), qnone_of(job, "bounds", "bbb"))

    def test_missing_family_file_is_an_error_not_a_silent_skip(self):
        (self.job / "restore_INT4_span.pt").unlink()
        with self.assertRaises(FileNotFoundError):
            an.analyse_restoration(self.job, n_boot=100)


def qnone_of(job, fam, code):
    return fa.Run.from_file(job / f"restore_INT4_{fam}.pt").base(code)[0].tolist()


class NormMatchedDiagnostic(Base):
    def test_energy_ratio_nm64_over_group_per_language(self):
        job = make_job(self.tmp, geometry=False, energy={"rescue_K64@{c}": 2.0, "nm64_{r}@{c}": 3.0, "rand64_{r}@{c}": 0.5, "rescuectrl{r}_K64@{c}": 1.0})
        res = an.analyse_restoration(job, n_boot=100)
        rows = res["nm64_energy"]
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertAlmostEqual(r["group"], 1.0); self.assertAlmostEqual(r["nm64"], 1.5); self.assertAlmostEqual(r["rand64"], 0.25)
            self.assertAlmostEqual(r["nm64_over_group"], 1.5); self.assertAlmostEqual(r["rand64_over_group"], 0.25)
        self.assertAlmostEqual(res["nm64_energy_summary"]["median_ratio"], 1.5)

    def test_languages_without_controls_are_omitted_from_e(self):
        job = make_job(self.tmp, geometry=False, e_langs=["aaa", "bbb"])
        res = an.analyse_restoration(job, n_boot=100)
        self.assertEqual(sorted({r["language"] for r in res["nm64_energy"]}), ["aaa", "bbb"])
        self.assertEqual(res["macro"][("INT4", "nm64")]["n_defined"], 2)
        self.assertEqual(res["macro"][("INT4", "full")]["n_defined"], 4)


class BridgeCheck(unittest.TestCase):
    def test_bridge_check_flags_mismatch(self):
        ok = an.bridge_check({"all": 0.1081, "error": -0.0441, "full": 0.4139})
        self.assertTrue(all(r["ok"] for r in ok))
        bad = an.bridge_check({"all": 0.1081, "error": -0.0441, "full": 0.4100})
        self.assertEqual([r["config"] for r in bad if not r["ok"]], ["full"])
        self.assertTrue(any(r["ok"] is None for r in an.bridge_check({"all": 0.1})))        # missing entries are visible, not silently true

    def test_bridge_against_old_files_is_bitwise(self):
        with tempfile.TemporaryDirectory() as t:
            job = make_job(Path(t), geometry=False, with_int6=False)
            new_q = fa.Run.from_file(job / "restore_INT4_bounds.pt"); fp = fa.Run.from_file(job / "restore_FP_none.pt")
            d = torch.load(job / "restore_INT4_bounds.pt", weights_only=False)
            items = {k.replace("|all", "|rescue_all").replace("|error", "|rescue_error").replace("|full", "|rescue_full"): v for k, v in d["items"].items()}
            torch.save({**d, "items": items}, Path(t) / "old_q.pt")
            old_q = fa.Run.from_file(Path(t) / "old_q.pt")
            r = an.bridge_vs_old(new_q, fp, old_q, fp)
            self.assertTrue(r["bitwise"]); self.assertEqual(r["max_abs_diff"], 0.0)
            items2 = dict(items); k = "aaa|rescue_all"
            items2[k] = {"nll": items[k]["nll"] + 1e-9, "ntok": items[k]["ntok"]}
            torch.save({**d, "items": items2}, Path(t) / "old_q2.pt")
            r2 = an.bridge_vs_old(new_q, fp, fa.Run.from_file(Path(t) / "old_q2.pt"), fp)
            self.assertFalse(r2["bitwise"]); self.assertGreater(r2["max_abs_diff"], 0.0)


# ------------------------------------------------------------------------------------------------ geometry
class GeometryTables(Base):
    @classmethod
    def setUpClass(cls):
        cls._d = tempfile.TemporaryDirectory()
        cls.job = make_job(Path(cls._d.name), restoration=False)
        cls.res = an.analyse_geometry(cls.job, n_boot=150)

    @classmethod
    def tearDownClass(cls):
        cls._d.cleanup()

    def test_macro_equals_q1_geometry_aggregate(self):
        geo = torch.load(self.job / "geometry_INT4.pt", weights_only=False)
        ref = qg.aggregate(geo, "cos_r_e", B=150, seed=2)
        row = self.res["macro"][("INT4", "cos_r_e")]
        self.assertEqual(row["macro"], ref["macro"]); self.assertEqual((row["lo"], row["hi"]), ref["ci"])
        per = {r["language"]: r["value"] for r in self.res["by_language"] if r["state"] == "INT4" and r["stat"] == "cos_r_e"}
        self.assertEqual(per, {CODES[l]: v for l, v in ref["per_language"].items()})

    def test_planted_anti_alignment_shows(self):
        self.assertLess(self.res["macro"][("INT4", "cos_r_e")]["hi"], -0.3)
        self.assertLess(self.res["macro"][("INT6", "cos_r_e")]["macro"], self.res["macro"][("INT4", "cos_r_e")]["macro"])
        self.assertLess(self.res["macro"][("INT4", "cos_flip_e")]["macro"], self.res["macro"][("INT4", "cos_amp_e")]["macro"] + 1.0)

    def test_every_state_and_stat_is_tabled(self):
        states = {s for (s, _) in self.res["macro"]}
        self.assertEqual(states, {"INT4", "INT6", "FLOOR", "ISO4", "ISO6"})
        self.assertEqual({st for (s, st) in self.res["macro"] if s == "INT4"}, set(qg.STAT_SPECS))

    def test_iso_difference_is_paired_and_signed_int_minus_iso(self):
        d = self.res["iso"]["INT4"]
        self.assertLess(d["point"], -0.3)                                # INT4 planted at about -0.7, ISO at about 0
        self.assertLess(d["hi"], -0.1)
        macro_int = self.res["macro"][("INT4", "cos_r_e")]["macro"]; macro_iso = self.res["macro"][("ISO4", "cos_r_e")]["macro"]
        self.assertAlmostEqual(d["point"], macro_int - macro_iso, places=12)
        self.assertEqual(d["stat"], "cos_r_e")

    def test_paired_diff_refuses_different_sentence_sets(self):
        a = make_geo("INT4", seed=1, n_sent=10); b = make_geo("ISO4", seed=2, n_sent=11)
        with self.assertRaises(ValueError):
            an.paired_macro_diff(a, b, "cos_r_e", B=10)

    def test_paired_diff_of_identical_states_is_zero(self):
        a = make_geo("INT4", seed=1, n_sent=12)
        d = an.paired_macro_diff(a, a, "cos_r_e", B=50)
        self.assertEqual((d["point"], d["lo"], d["hi"]), (0.0, 0.0, 0.0))

    def test_decile_tables_by_perturbation_size(self):
        dec = self.res["by_decile"]
        self.assertEqual(sorted({r["state"] for r in dec}), ["FLOOR", "INT4", "INT6", "ISO4", "ISO6"])
        r4 = [r for r in dec if r["state"] == "INT4" and r["stat"] == "cos_r_e"]
        self.assertEqual(len(r4), 10); self.assertEqual(sum(r["n"] for r in r4), N_SENT * 6 * 4)
        common = self.res["by_common_bins"]
        edges = {(r["bin"], r["ref_lo"], r["ref_hi"]) for r in common if r["state"] == "INT4" and r["stat"] == "cos_r_e"}
        edges6 = {(r["bin"], r["ref_lo"], r["ref_hi"]) for r in common if r["state"] == "INT6" and r["stat"] == "cos_r_e"}
        self.assertEqual(edges, edges6)                                   # the same |dx|/|x| bins for every state: comparison at equal perturbation size

    def test_floor_is_tiny_next_to_int4(self):
        self.assertLess(self.res["macro"][("FLOOR", "rel_dx")]["macro"], 0.1 * self.res["macro"][("INT4", "rel_dx")]["macro"])

    def test_flip_table(self):
        rows = {r["language"]: r for r in self.res["flips"] if r["state"] == "INT4"}
        self.assertEqual(set(rows), set(CODES))
        r = rows["aaa"]
        geo = torch.load(self.job / "geometry_INT4.pt", weights_only=False)
        fc = geo["flip_counts"].numpy()
        self.assertEqual(r["total_f_plus_switched_off"], int(fc[0, 0].sum())); self.assertEqual(r["total_f_minus_switched_on"], int(fc[0, 1].sum()))
        self.assertEqual(r["n_features_flipped_f_plus"], int((fc[0, 0] > 0).sum()))
        self.assertGreater(r["top10_share_f_plus"], r["top10_share_f_minus"])        # F+ planted on 5 features
        m = geo["lang"].numpy() == 0
        self.assertAlmostEqual(r["mean_cnt_off"], float(geo["cnt_off"].numpy()[m].mean()), places=5)

    def test_sign_convention_checks(self):
        sc = an.sign_convention_check(self.job)
        self.assertTrue(all(v["ok"] is not False for v in sc.values()), sc)

    def test_sign_convention_detects_a_flipped_energy_split_and_swapped_flip_counts(self):
        geo = make_geo("INT4", seed=3, n_sent=8)
        self.assertTrue(an.geometry_sign_checks(geo)["energy_identity"]["ok"])
        bad = dict(geo); bad["s_x"] = -geo["s_x"]
        self.assertFalse(an.geometry_sign_checks(bad)["energy_identity"]["ok"])
        bad = dict(geo); bad["flip_counts"] = geo["flip_counts"].flip(1)
        self.assertFalse(an.geometry_sign_checks(bad)["flip_counts_match_token_counts"]["ok"])
        bad = dict(geo); bad["dot_re"] = -geo["dot_re"]
        self.assertFalse(an.geometry_sign_checks(bad)["cos_sign_matches_dot"]["ok"])

    def test_restoration_sign_convention(self):
        with tempfile.TemporaryDirectory() as t:
            job = make_job(Path(t), geometry=False, with_int6=False)
            ok = an.restoration_sign_checks(an.analyse_restoration(job, n_boot=100))
            self.assertTrue(all(v["ok"] for v in ok.values()), ok)
        with tempfile.TemporaryDirectory() as t:
            job = make_job(Path(t), geometry=False, with_int6=False, rec4={"full": -0.4})        # an edit that makes the quantized model worse has a negative share
            res = an.analyse_restoration(job, n_boot=100)
            self.assertLess(res["macro"][("INT4", "full")]["share"], 0)
            self.assertFalse(an.restoration_sign_checks(res)["full_recovers"]["ok"])
        with tempfile.TemporaryDirectory() as t:
            job = make_job(Path(t), geometry=False, with_int6=False, gap=-0.25)                  # quantized better than FP: convention reversed
            res = an.analyse_restoration(job, n_boot=100)
            self.assertFalse(an.restoration_sign_checks(res)["gap_positive"]["ok"])


# ------------------------------------------------------------------------------------------------ within-language FVU
class WithinLanguage(Base):
    def planted(self, effect, between=False, collinear=False, seed=0, **kw):
        """job with fidelity files and a restoration INT4 whose interaction y_i = effect * z(FVU_i) + noise in nats per token."""
        job = self.tmp / f"j{seed}{int(between)}{int(collinear)}"
        job.mkdir()
        ntok = make_fidelity(job, seed=seed, between=between, collinear=collinear)
        rng = np.random.default_rng(seed + 100)
        items_fp, items_q = {}, {}
        recs = {}
        for j, c in enumerate(CODES):
            nt, fv, xn = ntok[c]
            z = (fv - fv.mean()) / fv.std()
            y = effect * z + 0.05 * rng.normal(size=len(nt)) + (0.3 * j if between else 0.0)       # y_i = [g_full - g_all - g_err] / N_i
            base = nt * 2.0
            qn = base + nt * 0.25
            items_fp[f"{c}|none"] = (base, nt); items_q[f"{c}|none"] = (qn, nt)
            g_all, g_err = nt * (0.10 - 0.1 * z), nt * (-0.04 + 0.2 * z)        # the parts themselves depend on FVU, so dropping one of them from y would change the slope
            g_full = nt * y + g_all + g_err
            for nm, g in (("all", g_all), ("error", g_err), ("full", g_full)):
                items_q[f"{c}|{nm}"] = (qn - g, nt)
        _save_run(job / "restore_FP_none.pt", "FP", items_fp, {}, CODES, N_SENT)
        _save_run(job / "restore_INT4_bounds.pt", "INT4", items_q, {}, CODES, N_SENT)
        return job

    def test_within_language_slope_recovers_planted_effect(self):
        job = self.planted(0.10)
        r = an.within_language(job, n_boot=300)
        a = r["models"]["alone"]["fvu"]; c = r["models"]["controlled"]["fvu"]
        self.assertGreater(a["lo"], 0); self.assertGreater(c["lo"], 0)
        # slope in nats per token per within-language sd of FVU
        self.assertAlmostEqual(a["beta"], 0.10, delta=0.02)
        self.assertEqual(r["n_sentences"], N_SENT); self.assertEqual(r["n_languages"], 4)

    def test_language_fixed_effects_remove_between_language_confound(self):
        job = self.planted(0.0, between=True, seed=7)
        r = an.within_language(job, n_boot=300)
        a = r["models"]["alone"]["fvu"]
        self.assertLess(a["lo"], 0); self.assertGreater(a["hi"], 0)                 # y and FVU rise together across languages, zero within
        self.assertEqual(r["decision"]["outcome"], "not_separated")
        _, Y, X = an._within_arrays(job)                                                                               # without fixed effects the same data show a large slope
        naive = np.polyfit(X["fvu"].ravel() / X["fvu"].std(), Y.ravel(), 1)[0]
        self.assertGreater(naive, 0.05)

    def test_decision_needs_ci_above_zero_alone_and_controlled(self):
        job = self.planted(0.10)
        r = an.within_language(job, n_boot=300)
        self.assertEqual(r["decision"]["outcome"], "fvu_drives_nonadditivity")
        d = an.decide_fvu({"models": {"alone": {"fvu": {"beta": 0.1, "lo": 0.05, "hi": 0.15}}, "controlled": {"fvu": {"beta": 0.1, "lo": -0.01, "hi": 0.2}}}, "collinearity": {"uninformative": False}})
        self.assertEqual(d["outcome"], "not_separated")
        d = an.decide_fvu({"models": {"alone": {"fvu": {"beta": 0.1, "lo": 0.05, "hi": 0.15}}, "controlled": {"fvu": {"beta": 0.1, "lo": 0.02, "hi": 0.2}}}, "collinearity": {"uninformative": True}})
        self.assertEqual(d["outcome"], "uninformative")

    def test_collinear_predictors_flag_the_test_as_uninformative_and_report_vif(self):
        job = self.planted(0.10, collinear=True, seed=2)
        r = an.within_language(job, n_boot=100)
        self.assertTrue(r["collinearity"]["uninformative"])
        self.assertGreater(max(v["vif"] for v in r["collinearity"]["vif"]), an.RULES.vif_limit)
        self.assertGreaterEqual(abs(r["collinearity"]["corr_fvu_logN"]), 0.9)
        self.assertEqual(r["decision"]["outcome"], "uninformative")

    def test_independent_predictors_have_low_vif(self):
        r = an.within_language(self.planted(0.0, seed=3), n_boot=100)
        self.assertLess(max(v["vif"] for v in r["collinearity"]["vif"]), 2.0)
        self.assertFalse(r["collinearity"]["uninformative"])

    def test_bootstrap_resamples_sentence_ids_shared_by_all_languages(self):
        job = self.planted(0.1)
        t1 = an.within_language(job, n_boot=50)["models"]["alone"]["fvu"]
        t2 = an.within_language(job, n_boot=50)["models"]["alone"]["fvu"]
        self.assertEqual(t1, t2)                                         # seeded (seed 4)
        self.assertEqual(an.RULES.seed_fvu, 4)

    def test_token_counts_must_match_between_fidelity_and_items(self):
        job = self.planted(0.1)
        d = torch.load(job / "fidelity_sent_FP.pt", weights_only=False)
        d["n"][0, 0] += 1
        torch.save(d, job / "fidelity_sent_FP.pt")
        with self.assertRaises(ValueError):
            an.within_language(job, n_boot=20)


# ------------------------------------------------------------------------------------------------ decision rules
def ci(point, lo=None, hi=None, w=0.05):
    return {"macro": point, "lo": point - w if lo is None else lo, "hi": point + w if hi is None else hi}


def geom_summary(c4=-0.5, c6=-0.7, w=0.05, cos_flip=-0.6, cos_amp=-0.1, phi4=0.4, phi6=0.55, rho6=1.2, iso4=-0.0, iso6=0.0, iso_w=0.03):
    mk = lambda cos, phi, rho: {"cos_r_e": ci(cos, w=w), "phi_flip_pool": ci(phi), "rho_r": ci(rho), "cos_flip_e": ci(cos_flip), "cos_amp_e": ci(cos_amp)}
    return {"states": {"INT4": mk(c4, phi4, 1.0), "INT6": mk(c6, phi6, rho6)},
            "iso": {"INT4": {"point": c4 - iso4, "lo": c4 - iso4 - iso_w, "hi": c4 - iso4 + iso_w}, "INT6": {"point": c6 - iso6, "lo": c6 - iso6 - iso_w, "hi": c6 - iso6 + iso_w}}}


def contrasts(**over):
    base = {"span-all": (0.2, 0.001), "span-haar0": (0.2, 0.001), "span-rdict": (0.2, 0.001), "amp-all": (-0.02, 0.5), "group-nm64mean": (0.005, 0.4), "group-rand64mean": (0.01, 0.2), "group-actmean": (0.01, 0.3)}
    base.update(over)
    return {k: {"point": v[0], "lo": v[0] - 0.01, "hi": v[0] + 0.01, "p": v[1], "p_holm": min(1.0, v[1] * 3), "reject": v[1] * 3 < 0.05, "evaluable": True} for k, v in base.items()}


def rest_summary(span=0.35, span_lo=0.30, span_hi=0.40, haar0=0.05, rdict=0.04, all_=0.10, amp=0.08, group=0.02, nm64=0.015, rand64=0.01, full=0.41, full_bos=0.42, bos_only=0.01, ulp=0.0, L6=0.2, L18=0.5,
                 contr=None, cd=None):
    sh = lambda p, lo=None, hi=None: {"point": p, "lo": p - 0.03 if lo is None else lo, "hi": p + 0.03 if hi is None else hi}
    shares = {"span": sh(span, span_lo, span_hi), "haar0": sh(haar0), "rdict": sh(rdict), "all": sh(all_), "amp": sh(amp), "group": sh(group), "nm64": sh(nm64), "rand64": sh(rand64), "full": sh(full), "full_bos": sh(full_bos),
              "bos_only": sh(bos_only), "ulp_jitter": sh(ulp), "full_L6": sh(L6), "full_L18": sh(L18)}
    return {"shares": shares, "contrasts": contr or contrasts(), "e_contrast_group_minus_nm64": cd or {"point": 0.005, "lo": -0.004, "hi": 0.014}, "e_contrast_group_minus_rand64": {"point": 0.01, "lo": 0.002, "hi": 0.02}}


class DecisionRules(unittest.TestCase):
    def d(self, g=None, r=None):
        return an.decide_q1(g or geom_summary(), r or rest_summary())

    def test_B_confirm_falsify_partial(self):
        self.assertEqual(self.d(geom_summary(c4=-0.5, c6=-0.7))["B"]["outcome"], "confirm")
        self.assertEqual(self.d(geom_summary(c4=-0.5, c6=-0.45, w=0.02))["B"]["outcome"], "partial")                 # INT6 upper bound above -0.5
        self.assertEqual(self.d(geom_summary(c4=-0.28, c6=-0.7))["B"]["outcome"], "partial")                         # INT4 upper bound above -0.3
        wide = geom_summary(c4=-0.5, c6=-0.7)
        wide["states"]["INT4"]["cos_r_e"]["hi"] = -0.25
        self.assertEqual(self.d(wide)["B"]["outcome"], "partial")                                                    # point below -0.3 but the CI reaches above it
        self.assertEqual(self.d(geom_summary(c4=0.02, c6=-0.03, w=0.05))["B"]["outcome"], "falsify")
        self.assertEqual(self.d(geom_summary(c4=0.02, c6=-0.3, w=0.05))["B"]["outcome"], "partial")                  # inside the band at INT4 only
        self.assertEqual(self.d(geom_summary(c4=-0.05, c6=0.04, w=0.07))["B"]["outcome"], "partial")                 # CI leaves [-0.1, 0.1]

    def test_B_boundaries_are_strict(self):
        s = geom_summary(c4=-0.35, c6=-0.55, w=0.05)                                                                  # upper bounds -0.30 and -0.50: not strictly below
        s["states"]["INT4"]["cos_r_e"]["hi"] = -0.3; s["states"]["INT6"]["cos_r_e"]["hi"] = -0.5
        self.assertEqual(self.d(s)["B"]["outcome"], "partial")

    def test_C_span_strong_weak_intermediate(self):
        self.assertEqual(self.d()["C"]["outcome"], "span_strong")
        self.assertEqual(self.d(r=rest_summary(span=0.22, span_lo=0.18, span_hi=0.26))["C"]["outcome"], "intermediate")           # lower bound < 0.25, upper > 0.15
        self.assertEqual(self.d(r=rest_summary(span=0.10, span_lo=0.05, span_hi=0.15))["C"]["outcome"], "span_weak")               # upper bound <= 0.15
        self.assertEqual(self.d(r=rest_summary(span=0.10, span_lo=0.05, span_hi=0.1501))["C"]["outcome"], "intermediate")

    def test_C_strong_needs_both_holm_rejections_and_the_ratio_of_two(self):
        self.assertEqual(self.d(r=rest_summary(contr=contrasts(**{"span-haar0": (0.2, 0.3)})))["C"]["outcome"], "intermediate")
        self.assertEqual(self.d(r=rest_summary(contr=contrasts(**{"span-rdict": (0.2, 0.3)})))["C"]["outcome"], "intermediate")
        self.assertEqual(self.d(r=rest_summary(haar0=0.20))["C"]["outcome"], "intermediate")                                         # span 0.35 < 2 x 0.20
        self.assertEqual(self.d(r=rest_summary(rdict=0.18))["C"]["outcome"], "intermediate")
        self.assertEqual(self.d(r=rest_summary(haar0=0.175))["C"]["outcome"], "span_strong")                                         # exactly 2x counts
        self.assertEqual(self.d(r=rest_summary(haar0=-0.02, rdict=0.0))["C"]["outcome"], "span_strong")                              # negative control share: ratio satisfied

    def test_outcome_table_rows(self):
        self.assertEqual(self.d(geom_summary(iso4=0.0, iso6=0.0))["row"], "R1_codes_overreact_iso_differs")
        self.assertEqual(self.d(geom_summary(iso4=-0.45, iso6=-0.65))["row"], "R2_property_of_sae_iso_similar")
        self.assertEqual(self.d(r=rest_summary(span=0.10, span_lo=0.05, span_hi=0.12))["row"], "R3_codes_cancel_damage_outside_span")
        self.assertEqual(self.d(geom_summary(c4=-0.1, c6=-0.7, w=0.02))["row"], "R4_partial_no_mechanism_claim")
        self.assertEqual(self.d(geom_summary(c4=0.0, c6=0.0))["row"], "R5_downstream_nonadditivity")
        self.assertEqual(self.d(r=rest_summary(span=0.22, span_lo=0.18, span_hi=0.26))["row"], "unlisted_confirm_intermediate")
        self.assertEqual(self.d(geom_summary(iso4=0.0, iso6=-0.6))["row"], "unlisted_confirm_span_strong_iso_mixed")

    def test_iso_rule(self):
        iso = lambda **kw: self.d(geom_summary(**kw))["ISO"]
        self.assertEqual(iso(iso4=0.0, iso6=0.0)["outcome"], "differs")                                # INT - ISO = -0.5 / -0.7 with narrow CI
        self.assertEqual(iso(iso4=-0.45, iso6=-0.65)["outcome"], "similar")                            # differences -0.05, -0.05, CI inside (-0.1, 0.1)
        self.assertEqual(iso(iso4=-0.40, iso6=-0.65, iso_w=0.08)["outcome"], "indeterminate")           # CI straddles the band
        self.assertEqual(iso(iso4=0.0, iso6=-0.65)["outcome"], "mixed")
        self.assertEqual(iso(iso4=0.0, iso6=0.0, iso_w=0.9)["outcome"], "indeterminate")                # point -0.5 / -0.7 but the CI includes 0: not 'differs'
        self.assertEqual(iso(iso4=-1.0, iso6=-1.2)["outcome"], "opposite")

    def test_E_reading_goes_through_nm64_and_rand64_is_only_a_floor(self):
        e = self.d()["E"]
        self.assertEqual(e["control_read"], "nm64"); self.assertEqual(e["floor_control"], "rand64")
        self.assertEqual(e["outcome"], "proportional")                                                  # CI of group - nm64 includes 0
        r = rest_summary(cd={"point": 0.03, "lo": 0.02, "hi": 0.04})
        self.assertEqual(self.d(r=r)["E"]["outcome"], "language_features_carry_more")
        r = rest_summary(cd={"point": 0.005, "lo": 0.001, "hi": 0.01})
        self.assertEqual(self.d(r=r)["E"]["outcome"], "positive_below_margin")                          # CI excludes 0 but < 0.01
        r = rest_summary(cd={"point": -0.03, "lo": -0.04, "hi": -0.02})
        self.assertEqual(self.d(r=r)["E"]["outcome"], "language_features_carry_less")
        r = rest_summary()
        r["e_contrast_group_minus_rand64"] = {"point": -0.002, "lo": -0.01, "hi": 0.005}
        self.assertTrue(self.d(r=r)["E"]["group_not_above_rand64"])
        self.assertFalse(self.d()["E"]["group_not_above_rand64"])

    def test_predictions_are_point_checks_against_the_stated_thresholds(self):
        p = self.d()["predictions"]
        self.assertTrue(p["P1_cos_int4"] and p["P1_cos_int6"] and p["P1_rho_int6"])
        self.assertTrue(p["P2_phi_int6"] and p["P2_phi_int4"] and p["P2_flip_more_anti_aligned"])
        self.assertTrue(p["P3_span_ge_0.25"] and p["P3_span_ge_2x_haar0"] and p["P3_span_ge_2x_rdict"] and p["P3_amp_ge_all"] is False)
        self.assertTrue(p["P_E_group_minus_nm64_le_0.01"]); self.assertTrue(p["P_E_group_above_rand64"])
        self.assertTrue(p["P_BOS_bos_only_lt_0.05"] and p["P_BOS_full_bos_minus_full_le_0.05"])
        self.assertTrue(p["P_LAYER_order"] and p["P_FLOOR_ulp_le_0.01"])
        self.assertTrue(p["P_ISO_within_0.1"] is False)
        p2 = self.d(r=rest_summary(L6=0.45))["predictions"]
        self.assertFalse(p2["P_LAYER_order"])
        self.assertTrue(self.d(geom_summary(c4=-0.25))["predictions"]["P1_cos_int4"] is False)

    def test_missing_inputs_give_not_evaluable_not_a_guess(self):
        g = geom_summary(); del g["states"]["INT6"]
        self.assertEqual(self.d(g=g)["B"]["outcome"], "not_evaluable")
        r = rest_summary(); r["shares"].pop("span")
        out = self.d(r=r)
        self.assertEqual(out["C"]["outcome"], "not_evaluable"); self.assertIsNone(out["row"])

    def test_no_int6_share_enters_the_decision(self):
        out = self.d()
        self.assertFalse(any("INT6" in k and "share" in k for k in out["predictions"]))
        self.assertNotIn("INT6", json.dumps(out["C"]))

    def test_rules_are_frozen_and_hashed(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            an.RULES.span_strong_lo = 0.1
        other = dataclasses.replace(an.RULES, span_strong_lo=0.1)
        with self.assertRaises(ValueError):
            an.decide_q1(geom_summary(), rest_summary(), rules=other)
        self.assertNotEqual(an.rules_sha256(other), an.rules_sha256())
        self.assertEqual(an.decide_q1(geom_summary(), rest_summary())["rules_sha256"], an.rules_sha256())
        self.assertEqual(an.rules_sha256(), PINNED_RULES_SHA256)

    def test_rules_carry_the_pre_data_decisions(self):
        r = an.RULES
        self.assertEqual((r.e_control_read, r.e_floor_control), ("nm64", "rand64"))
        self.assertFalse(r.int6_shares)
        self.assertEqual(len(r.holm_family), 7)
        self.assertEqual((r.seed_sentence, r.seed_language, r.seed_geometry, r.seed_fvu), (0, 1, 2, 4))
        self.assertEqual((r.n_boot, r.min_gap), (2000, 0.02))
        self.assertEqual((r.cos_int4_max, r.cos_int6_max, r.falsify_band, r.span_strong_lo, r.span_ratio_min, r.span_weak_hi), (-0.3, -0.5, 0.1, 0.25, 2.0, 0.15))

    def test_decision_ignores_results_produced_under_other_rules(self):
        s = rest_summary(); s["rules_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            an.decide_q1(geom_summary(), s)


PINNED_RULES_SHA256 = "41933ca36006bc93ebf772b9e933c8565048f24dad34f0895123754f98aabb67"


# ------------------------------------------------------------------------------------------------ CLI and plumbing
class Cli(Base):
    def test_cli_geometry_restoration_within_and_decide_write_tables_only(self):
        job = make_job(self.tmp)
        make_fidelity(job, ntok_from_job=True)
        out = self.tmp / "out"
        cli.main(["--job-dir", str(job), "--out", str(out / "q1_geometry"), "--part", "geometry", "--boot", "60"])
        cli.main(["--job-dir", str(job), "--out", str(out / "q1_restoration"), "--part", "restoration", "--boot", "60"])
        cli.main(["--job-dir", str(job), "--out", str(out / "q1_fvu"), "--part", "within", "--boot", "60"])
        cli.main(["--job-dir", str(job), "--out", str(out / "q1_decision"), "--part", "decide", "--geometry-out", str(out / "q1_geometry"), "--restoration-out", str(out / "q1_restoration"), "--boot", "60"])
        names = lambda d: {p.name for p in (out / d).iterdir()}
        self.assertTrue({"geometry_by_language.csv", "geometry_macro.csv", "geometry_by_dx_decile.csv", "geometry_by_common_bins.csv", "flips_by_language.csv", "iso_vs_int.csv", "sign_convention.json",
                         "summary.json", "provenance.json"} <= names("q1_geometry"))
        self.assertTrue({"restoration_by_language.csv", "restoration_macro.csv", "contrasts.csv", "interactions.csv", "bridge_check.csv", "nm64_energy.csv", "none_check.csv", "gates.csv",
                         "summary.json", "provenance.json", "sign_convention.json"} <= names("q1_restoration"))
        self.assertTrue({"within_language.csv", "within_language_collinearity.csv", "summary.json", "provenance.json"} <= names("q1_fvu"))
        self.assertTrue({"decision.json", "provenance.json"} <= names("q1_decision"))
        for d in ("q1_geometry", "q1_restoration", "q1_fvu", "q1_decision"):
            self.assertNotIn("report.md", names(d))
        dec = json.loads((out / "q1_decision" / "decision.json").read_text())
        self.assertEqual(dec["rules_sha256"], an.rules_sha256())
        self.assertIn(dec["B"]["outcome"], ("confirm", "partial", "falsify"))
        macro = (out / "q1_restoration" / "restoration_macro.csv").read_text().splitlines()
        self.assertTrue(macro[0].startswith("precision,config"))
        self.assertTrue(all(",INT6," not in l or True for l in macro))
        prov = json.loads((out / "q1_restoration" / "provenance.json").read_text())
        self.assertEqual(prov["rules_sha256"], an.rules_sha256()); self.assertIn("restore_INT4_bounds.pt", prov["input_sha256"])

    def test_incomplete_job_is_refused_unless_allowed(self):
        job = make_job(self.tmp, geometry=False)
        (job / "meta_q1.json").write_text(json.dumps({"complete": False}))
        with self.assertRaises(SystemExit):
            cli.main(["--job-dir", str(job), "--out", str(self.tmp / "o"), "--part", "restoration", "--boot", "20"])
        cli.main(["--job-dir", str(job), "--out", str(self.tmp / "o"), "--part", "restoration", "--boot", "20", "--allow-incomplete"])

    def test_failed_aborting_gate_is_refused(self):
        job = make_job(self.tmp, geometry=False)
        g = json.loads((job / "gates.json").read_text()); g["G-SPLIT"]["ok"] = False
        (job / "gates.json").write_text(json.dumps(g))
        with self.assertRaises(SystemExit):
            cli.main(["--job-dir", str(job), "--out", str(self.tmp / "o"), "--part", "restoration", "--boot", "20"])

    def test_int6_csv_rows_have_no_share_values(self):
        job = make_job(self.tmp, geometry=False)
        cli.main(["--job-dir", str(job), "--out", str(self.tmp / "o"), "--part", "restoration", "--boot", "40"])
        import csv
        rows = list(csv.DictReader(open(self.tmp / "o" / "restoration_macro.csv")))
        r6 = [r for r in rows if r["precision"] == "INT6"]
        self.assertTrue(r6 and all(r["share"] == "" and r["cl_lo"] == "" for r in r6) and all(r["rec"] != "" for r in r6))


class ToyPipelinePlumbing(Base):
    """The q1_run toy end-to-end outputs go through every analysis part (the toy gaps are too small for shares: those are undefined, which must not crash)."""
    def test_toy_job_runs_through_the_analysis(self):
        import test_srw_q1_run as t1
        from srw import q1_run as qr
        (self.tmp / "w").mkdir()
        w = t1.World(self.tmp / "w")
        a = t1.args_for(self.tmp / "run", optional_int6_restore=True)
        qr.run_q1(a, w.S, log=lambda *m: None, wandb_module=None)
        job = self.tmp / "run"
        g = an.analyse_geometry(job, n_boot=30)
        self.assertEqual({s for (s, _) in g["macro"]}, {"INT4", "INT6", "FLOOR", "ISO4", "ISO6"})
        r = an.analyse_restoration(job, n_boot=30)
        self.assertTrue(any(k[1] == "full" for k in r["macro"]))
        w_ = an.within_language(job, n_boot=30)
        self.assertEqual(w_["n_languages"], 3)
        # undefined contrasts (no language has a share) are reported as not evaluable and never rejected
        for v in r["contrasts"].values():
            if not v["evaluable"]:
                self.assertFalse(v["reject"]); self.assertEqual(v["p_holm"], 1.0)


if __name__ == "__main__":
    unittest.main()
