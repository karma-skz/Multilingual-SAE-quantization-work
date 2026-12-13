"""SRW WP1 (Q1-B): per-token geometry of the quantization perturbation at the layer-12 residual (spec 2.5 and 3.2). Pure functions, no model loading.

Sign convention: FP minus quantized. For a valid token: dx = x_fp - x_q, dr = (a_fp - a_q) W_dec (b_dec cancels), de = dx - dr.
Feature sets come from the CODES: active = a > 0 exactly (a JumpReLU output is 0 or >= theta); no comparison with theta, no epsilon.
A = active in both (amplitude change), off = active in FP only (F+), on = active in q only (F-); dr = dr_amp + dr_on + dr_off exactly (dr_flip = dr_on + dr_off).
All math is float32 from the given rows with float64 reductions; undefined angles/ratios (a zero-norm vector) are NaN and counted, never 0.
BOS and padding never enter: rows are taken through the `valid` mask (and a mask that contains column 0 raises), keys are (lang, sent, pos) with pos = column index (BOS = 0)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import common as cm  # noqa: E402


class KeyMismatch(ValueError):
    """FP and quantized tokens do not have identical (lang, sent, pos) key sets (or a key is duplicated)."""


# ------------------------------------------------------------------------------------------------ rows and keys
def collect_rows(batches, resids, bos_col=0):
    """Valid-token rows of a list of batches. batches: `make_batches` dicts; resids: matching list of [B, L, d] tensors.
    Returns {lang, sent, pos: int16 numpy arrays; x: float32 [N, d]}. Raises ValueError if `valid` contains the BOS column."""
    lang, sent, pos, xs = [], [], [], []
    for b, r in zip(batches, resids):
        v = b["valid"]
        if bos_col is not None and bool(v[:, bos_col].any()):
            raise ValueError("valid mask contains the BOS column: BOS must never enter a statistic")
        bi, ti = torch.nonzero(v, as_tuple=True)
        xs.append(r[bi, ti].float())
        lang.append(np.full(len(bi), int(b["lang"]), dtype=np.int16))
        sent.append(b["sent"][bi].numpy().astype(np.int16))
        pos.append(ti.numpy().astype(np.int16))
    return {"lang": np.concatenate(lang), "sent": np.concatenate(sent), "pos": np.concatenate(pos), "x": torch.cat(xs)}


def _key(rows):
    return (rows["lang"].astype(np.int64) << 32) | (rows["sent"].astype(np.int64) << 16) | rows["pos"].astype(np.int64)


def _take(rows, idx):
    i = torch.as_tensor(idx)
    return {k: (v[i] if torch.is_tensor(v) else v[idx]) for k, v in rows.items()}


def align(a, b):
    """Reorder both row sets to the sorted common key order. Raises KeyMismatch on a duplicate key or when the key sets differ."""
    ka, kb = _key(a), _key(b)
    if len(np.unique(ka)) != len(ka) or len(np.unique(kb)) != len(kb):
        raise KeyMismatch("duplicate (lang, sent, pos) key")
    if len(ka) != len(kb) or not np.array_equal(np.sort(ka), np.sort(kb)):
        raise KeyMismatch(f"key sets differ ({len(ka)} vs {len(kb)} tokens)")
    return _take(a, np.argsort(ka, kind="stable")), _take(b, np.argsort(kb, kind="stable"))


# ------------------------------------------------------------------------------------------------ deltas
def delta_vectors(x_fp, x_q, encode, W_dec):
    """Vectors for a (small) set of rows: dx, dr, de, dr_amp, dr_on, dr_off, dr_flip, plus the counts of the feature sets and L0."""
    x_fp, x_q = x_fp.float(), x_q.float()
    W = W_dec.float().to(x_fp.device)
    af, aq = encode(x_fp).float(), encode(x_q).float()
    pf, pq = af > 0, aq > 0
    A, off, on = pf & pq, pf & ~pq, ~pf & pq
    da = af - aq
    z = lambda m: (da * m) @ W
    amp, don, doff = z(A), z(on), z(off)
    dr = amp + don + doff
    dx = x_fp - x_q
    cnt = lambda m: m.sum(-1).float()
    return {"dx": dx, "dr": dr, "de": dx - dr, "dr_amp": amp, "dr_on": don, "dr_off": doff, "dr_flip": don + doff,
            "cnt_A": cnt(A), "cnt_on": cnt(on), "cnt_off": cnt(off), "cnt_union": cnt(A | on | off), "l0_fp": cnt(pf), "l0_q": cnt(pq)}


def _nz(n):
    return n > 0


def _cos(dot, na, nb):
    ok = _nz(na) & _nz(nb)
    out = dot / (na * nb).where(ok, torch.ones_like(na))
    return out.where(ok, torch.full_like(out, float("nan"))).clamp(-1, 1)


def _chunk_geometry(x_fp, x_q, encode, W_dec):
    v = delta_vectors(x_fp, x_q, encode, W_dec)
    d = {k: v[k].double() for k in ("dx", "dr", "de", "dr_amp", "dr_flip", "dr_on", "dr_off")}
    nrm = {k: val.norm(dim=-1) for k, val in d.items()}
    dot = lambda a, b: (d[a] * d[b]).sum(-1)
    n_x = x_fp.double().norm(dim=-1)
    nan = float("nan")
    ndx, ndr, nde = nrm["dx"], nrm["dr"], nrm["de"]
    dot_re, dot_af = dot("dr", "de"), dot("dr_amp", "dr_flip")
    ok_dr, ok_dx = _nz(ndr), _nz(ndx)
    nanify = lambda val, ok: val.where(ok, torch.full_like(val, nan))
    safe = lambda n: n.where(_nz(n), torch.ones_like(n))
    out = {
        "n_dx": ndx, "n_dr": ndr, "n_de": nde, "n_x": n_x,
        "rel_dx": ndx / safe(n_x), "rel_dr": ndr / safe(n_x), "rel_de": nde / safe(n_x),
        "rho_r": nanify(ndr / safe(ndx), ok_dx),
        "cos_r_e": _cos(dot_re, ndr, nde), "cos_r_x": _cos(dot("dr", "dx"), ndr, ndx), "cos_e_x": _cos(dot("de", "dx"), nde, ndx),
        "s_r": nanify(ndr ** 2 / safe(ndx) ** 2, ok_dx), "s_e": nanify(nde ** 2 / safe(ndx) ** 2, ok_dx), "s_x": nanify(2 * dot_re / safe(ndx) ** 2, ok_dx),
        "n_amp": nrm["dr_amp"], "n_flip": nrm["dr_flip"], "n_on": nrm["dr_on"], "n_off": nrm["dr_off"],
        "cos_flip_e": _cos(dot("dr_flip", "de"), nrm["dr_flip"], nde), "cos_amp_e": _cos(dot("dr_amp", "de"), nrm["dr_amp"], nde),
        "phi_flip": nanify(nrm["dr_flip"] ** 2 / safe(ndr) ** 2, ok_dr), "phi_amp": nanify(nrm["dr_amp"] ** 2 / safe(ndr) ** 2, ok_dr),
        "phi_cross": nanify(2 * dot_af / safe(ndr) ** 2, ok_dr),
        "dot_re": dot_re, "dot_af": dot_af, "dot_fe": dot("dr_flip", "de"), "dot_ae": dot("dr_amp", "de"),
    }
    out = {k: val.float() for k, val in out.items()}
    for k in ("cnt_A", "cnt_on", "cnt_off", "cnt_union", "l0_fp", "l0_q"):
        out[k] = v[k]
    return out


def token_geometry(x_fp, x_q, encode, W_dec, chunk=4096):
    """Per-token quantities of spec 2.5 for ALREADY ALIGNED valid rows (x_fp[i] and x_q[i] are the same token). Returns {column: float32 [N]}.
    cnt_off = |F+| (active in FP, off in q), cnt_on = |F-|. Zero-norm angles/ratios are NaN."""
    if x_fp.shape != x_q.shape:
        raise ValueError("FP and quantized rows must have the same shape (align first)")
    parts = []
    with torch.no_grad():
        for i in range(0, len(x_fp), chunk):
            parts.append(_chunk_geometry(x_fp[i:i + chunk], x_q[i:i + chunk], encode, W_dec))
    if not parts:
        return {}
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def token_geometry_over_batches(batches_fp, resid_fp, batches_q, resid_q, encode, W_dec, chunk=4096):
    """Collect valid rows of both sides (possibly different batchings), align by (lang, sent, pos), compute the geometry; adds the key columns lang, sent, pos."""
    a, b = align(collect_rows(batches_fp, resid_fp), collect_rows(batches_q, resid_q))
    geo = token_geometry(a["x"], b["x"], encode, W_dec, chunk)
    geo.update({k: torch.as_tensor(a[k].astype(np.int64)).to(torch.int16) for k in ("lang", "sent", "pos")})
    return geo


# ------------------------------------------------------------------------------------------------ ISO control
def iso_rows(x_fp, dx_norm, lang, sent, pos, base_seed, dtype=torch.bfloat16):
    """x_iso = dtype(x_fp + |dx| u), u uniform on the unit sphere, seeded per token: one generator per (lang, sent) (`common.seed_for`), row `pos` of its draw, so the result does not
    depend on batching or row order. The perturbation norm equals |dx| before the cast to `dtype` (bf16 rounding changes it slightly)."""
    lang, sent, pos = (np.asarray(t).astype(np.int64) for t in (lang, sent, pos))
    d = x_fp.shape[-1]
    u = torch.empty(len(x_fp), d, dtype=torch.float64)
    key = (lang << 32) | sent
    for kv in np.unique(key):
        idx = np.nonzero(key == kv)[0]
        rng = np.random.default_rng(cm.seed_for(base_seed, "iso", int(kv >> 32), int(kv & 0xFFFFFFFF)))
        draw = rng.standard_normal((int(pos[idx].max()) + 1, d))
        u[torch.as_tensor(idx)] = torch.as_tensor(draw[pos[idx]])
    u = u / u.norm(dim=-1, keepdim=True)
    y = x_fp.double() + dx_norm.double()[:, None] * u
    return y.to(dtype)


# ------------------------------------------------------------------------------------------------ aggregation
STAT_SPECS = {
    # per-token median of a column
    "cos_r_e": ("median", "cos_r_e"), "cos_r_x": ("median", "cos_r_x"), "cos_e_x": ("median", "cos_e_x"),
    "cos_flip_e": ("median", "cos_flip_e"), "cos_amp_e": ("median", "cos_amp_e"), "rho_r": ("median", "rho_r"),
    "rel_dx": ("median", "rel_dx"), "phi_flip": ("median", "phi_flip"), "phi_amp": ("median", "phi_amp"),
    # token-pooled: cos = sum<a,b> / sqrt(sum|a|^2 sum|b|^2); ratio = sum num^2 / sum den^2
    "cos_r_e_pool": ("cos", "dot_re", "n_dr", "n_de"), "cos_flip_e_pool": ("cos", "dot_fe", "n_flip", "n_de"), "cos_amp_e_pool": ("cos", "dot_ae", "n_amp", "n_de"),
    "phi_flip_pool": ("ratio", "n_flip", "n_dr"), "phi_amp_pool": ("ratio", "n_amp", "n_dr"), "s_r_pool": ("ratio", "n_dr", "n_dx"), "s_e_pool": ("ratio", "n_de", "n_dx"),
}


def _wmedian(vals_sorted, w):
    """Median of the sample in which vals_sorted[i] is repeated w[i] (integer) times (equals np.median of the expanded sample)."""
    cum = np.cumsum(w)
    T = int(cum[-1]) if len(cum) else 0
    if T == 0:
        return float("nan")
    lo, hi = (T - 1) // 2, T // 2
    return 0.5 * (float(vals_sorted[np.searchsorted(cum, lo, side="right")]) + float(vals_sorted[np.searchsorted(cum, hi, side="right")]))


def _np(geo, k):
    return np.asarray(geo[k].detach().cpu().double() if torch.is_tensor(geo[k]) else geo[k], dtype=np.float64)


class _Lang:
    """One language: tokens grouped by sentence (compact ids), with the quantities needed for the point value and for weighted re-evaluation."""
    def __init__(self, geo, mask, spec):
        self.spec = spec
        sent = np.asarray(geo["sent"])[mask].astype(np.int64)
        _, self.sid = np.unique(sent, return_inverse=True)
        self.S = int(self.sid.max()) + 1 if len(self.sid) else 0
        self.n_tokens = int(mask.sum())
        if spec[0] == "median":
            v = _np(geo, spec[1])[mask]
            keep = np.isfinite(v)
            self.n_excluded = int((~keep).sum())
            order = np.argsort(v[keep], kind="stable")
            self.vals = v[keep][order]; self.sid_sorted = self.sid[keep][order]
        else:
            cols = [_np(geo, c)[mask] for c in spec[1:]]
            sq = lambda x: np.nan_to_num(x) ** 2
            if spec[0] == "cos":
                dot, a, b = cols
                ok = np.isfinite(dot) & (a > 0) & (b > 0)
                feats = [np.where(ok, dot, 0.0), np.where(ok, a, 0.0) ** 2, np.where(ok, b, 0.0) ** 2]
            else:
                num, den = cols
                ok = np.isfinite(num) & np.isfinite(den) & (den > 0)
                feats = [np.where(ok, num, 0.0) ** 2, np.where(ok, den, 0.0) ** 2]
            self.n_excluded = int((~ok).sum())
            self.sums = np.stack([np.bincount(self.sid, weights=f, minlength=self.S) for f in feats], 1)

    def value(self, m=None):
        """Statistic with integer sentence multiplicities m (None = every sentence once)."""
        if m is None:
            m = np.ones(self.S, dtype=np.int64)
        if self.spec[0] == "median":
            return _wmedian(self.vals, m[self.sid_sorted]) if len(self.vals) else float("nan")
        s = m @ self.sums
        if self.spec[0] == "cos":
            den = np.sqrt(s[1] * s[2])
            return float(s[0] / den) if den > 0 else float("nan")
        return float(s[0] / s[1]) if s[1] > 0 else float("nan")


def aggregate(geo, stat, B=2000, seed=2, level=0.95):
    """Per-language value, macro (median over languages), two-stage cluster bootstrap CI (resample languages, then sentences within each drawn language; B draws; seed 2 in the spec).
    geo: dict with `lang`, `sent` and the columns of STAT_SPECS[stat]. Returns {stat, per_language, macro, ci, n_tokens, n_excluded, B, seed}.
    n_excluded counts tokens where the quantity is undefined (zero-norm vectors) per language."""
    spec = STAT_SPECS[stat]
    lang = np.asarray(geo["lang"]).astype(np.int64)
    langs = sorted(np.unique(lang).tolist())
    L = [_Lang(geo, lang == l, spec) for l in langs]
    per = {l: x.value() for l, x in zip(langs, L)}
    point = lambda vals: float(np.nanmedian(vals)) if np.isfinite(vals).any() else float("nan")
    macro = point(np.array(list(per.values())))
    rng = np.random.default_rng(seed)
    samples = np.empty(B)
    for b in range(B):
        picks = rng.integers(0, len(L), len(L))
        vals = np.empty(len(L))
        for j, p in enumerate(picks):
            x = L[p]
            m = np.bincount(rng.integers(0, x.S, x.S), minlength=x.S) if x.S else None
            vals[j] = x.value(m) if x.S else float("nan")
        samples[b] = point(vals)
    a = (1 - level) * 50
    ci = tuple(float(v) for v in np.nanpercentile(samples, [a, 100 - a])) if np.isfinite(samples).any() else (float("nan"), float("nan"))
    return {"stat": stat, "per_language": per, "macro": macro, "ci": ci, "n_tokens": {l: x.n_tokens for l, x in zip(langs, L)},
            "n_excluded": {l: x.n_excluded for l, x in zip(langs, L)}, "B": B, "seed": seed}


def by_decile(values, ref, n=10):
    """Median of `values` within quantile bins of `ref` (spec 3.6 #9: compare INT4/INT6 at equal perturbation size: ref = |dx|/|x|). NaN values are dropped."""
    values, ref = np.asarray(values, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    ok = np.isfinite(values) & np.isfinite(ref)
    values, ref = values[ok], ref[ok]
    order = np.argsort(ref, kind="stable")
    out = []
    for i, idx in enumerate(np.array_split(order, n)):
        out.append({"bin": i, "n": int(len(idx)), "ref_lo": float(ref[idx].min()) if len(idx) else float("nan"),
                    "ref_hi": float(ref[idx].max()) if len(idx) else float("nan"), "median": float(np.median(values[idx])) if len(idx) else float("nan")})
    return out
