"""SRW WP0: the restoration engine for Q1/Q2.

`evaluate_deltas` is `phase1_func_run.evaluate_precision` generalised in four ways, with the old engine's semantics kept bit for bit where they overlap:
  * a configuration is either an `fi.apply_edit` kind (`{"name", "kind", "idx", "langs", "kw"}`, executed by the unchanged `apply_edit`) or a per-token delta
    (`{"name", "delta_fn", "langs"}`, optional `"layer"`, optional `"bos_fn"`): x' = bf16(float32(x_q) + delta) on the VALID rows (content tokens; never BOS, never padding), the same
    float32 arithmetic and the same cast back to the residual dtype as `apply_edit`;
  * donors are `LayerDonorCache` objects (content rows, JumpReLU codes at the SAE layer, BOS rows) per split layer;
  * the BOS row (position 0) can be edited ONLY through `bos_fn` (`bos_only`, `full_bos`); content configurations never touch it;
  * extra energy sums are recorded per (language, configuration).
The recipient is whatever weight state the callables `lower` / `upper` currently hold; the donor caches must have been built in the full-precision state (`LayerDonorCache.verify` checks
this bitwise, and `common.gate_donor` aborts if it fails).

Delta context (`ctx`, passed to `delta_fn` / `bos_fn`; float32; every quantity is for the VALID rows of the current batch unless it says BOS): x_q, x_fp, dx = x_fp - x_q, a_q, a_fp (dense JumpReLU
codes [N, F], only at the SAE layer), dr = (a_fp - a_q) W_dec (SAE layer only), bos_q, bos_fp, bos_dx ([B, d]), W_dec, valid, lang, bi, name, layer, device, `seed(base)` = `common.seed_for(base, lang, bi, name)`.
Sign convention: FP minus quantized (a delta is ADDED to the recipient's rows)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_intervene as fi  # noqa: E402
import phase1_func_run as fr  # noqa: E402
from srw import common as cm  # noqa: E402

GateError = fr.GateError
SAE_LAYER = 12
DONOR_KINDS = ("donor", "donor_error", "donor_resid")


class LayerDonorCache(fr.DonorCache):
    """Full-precision donor of ONE split layer: content rows (bf16, host; `get_x`), BOS rows [B, d] (`get_bos`), and, when an `encode` was given (the SAE layer), the JumpReLU codes (sparse, host; `get_a`).
    A drop-in `phase1_func_run.DonorCache`, so that the old edit kinds run unchanged on it."""
    def __init__(self, layer):
        super().__init__()
        self.layer = int(layer)
        self._bos = []
        self.has_codes = False

    def add_batch(self, resid, valid, encode=None):
        x = resid[valid].detach()
        if encode is not None:
            a = encode(x).float()
            self.has_codes = True
        else:
            a = torch.zeros(x.shape[0], 0)                                                  # keeps DonorCache's pairing of rows; no codes at this layer
        self.add(x, a)
        self._bos.append(resid[:, 0].detach().cpu().clone())

    def get_bos(self, bi, device):
        return self._bos[bi].to(device)

    def subset(self, indices):
        """A cache of the listed batches only (shares the stored tensors; read-only use)."""
        out = LayerDonorCache(self.layer)
        out.has_codes = self.has_codes
        out._x = [self._x[i] for i in indices]
        out._a._b = [self._a._b[i] for i in indices]
        out._bos = [self._bos[i] for i in indices]
        return out

    def get_a(self, bi, device):
        if not self.has_codes:
            raise ValueError(f"the donor cache of layer {self.layer} holds no SAE codes (built without an encoder)")
        return super().get_a(bi, device)

    @classmethod
    def build(cls, layer, lower, batches, encode=None, device=None):
        """Run the (full-precision) `lower` stack over the batches once. `lower` must end at `layer` (the caller's responsibility; `common.gate_hook` checks the hook of the SAE layer)."""
        cache = cls(layer)
        with torch.no_grad():
            for b in batches:
                tokens, valid = (b["tokens"], b["valid"]) if device is None else (b["tokens"].to(device), b["valid"].to(device))
                if valid[:, 0].any():
                    raise ValueError("position 0 is valid: the engine expects the `mask` BOS regime (BOS at position 0, never valid)")
                cache.add_batch(lower(tokens), valid, encode)
        return cache

    def verify(self, lower, batches, encode=None, device=None):
        """G-DONOR: rebuild the cache from `lower` in the CURRENT weight state and require bitwise equality with the stored rows (content, BOS, codes). Raises GateError otherwise (e.g. the donor was built from a
        quantized pass, or the weights were not restored)."""
        other = LayerDonorCache.build(self.layer, lower, batches, encode if self.has_codes else None, device)
        if len(other) != len(self):
            raise GateError(f"donor cache of layer {self.layer}: {len(self)} batches stored, {len(other)} rebuilt")
        for bi in range(len(self)):
            if not torch.equal(self.get_x(bi, "cpu"), other.get_x(bi, "cpu")):
                raise GateError(f"donor cache of layer {self.layer}: content rows of batch {bi} differ from a fresh pass in the current weight state")
            if not torch.equal(self.get_bos(bi, "cpu"), other.get_bos(bi, "cpu")):
                raise GateError(f"donor cache of layer {self.layer}: BOS rows of batch {bi} differ from a fresh pass in the current weight state")
            if self.has_codes and not torch.equal(self.get_a(bi, "cpu"), other.get_a(bi, "cpu")):
                raise GateError(f"donor cache of layer {self.layer}: SAE codes of batch {bi} differ from a fresh pass in the current weight state")
        return True


class DeltaContext:
    """What a `delta_fn` / `bos_fn` sees (see the module docstring); expensive quantities are computed on first use."""
    def __init__(self, b, bi, resid, valid, a_q_fn, layer, name, donor, device, W_dec):
        self.lang, self.bi, self.name, self.layer, self.device = b["lang"], bi, name, layer, device
        self.batch, self.valid, self.W_dec = b, valid, W_dec
        self._resid, self._donor, self._a_q_fn, self._cache = resid, donor, a_q_fn, {}
        self.x_q = resid[valid].float()
        self.bos_q = resid[:, 0].float()

    def _memo(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def x_fp(self):
        return self._memo("x_fp", lambda: self._donor.get_x(self.bi, self.device).float())

    @property
    def dx(self):
        return self._memo("dx", lambda: self.x_fp - self.x_q)

    @property
    def bos_fp(self):
        return self._memo("bos_fp", lambda: self._donor.get_bos(self.bi, self.device).float())

    @property
    def bos_dx(self):
        return self._memo("bos_dx", lambda: self.bos_fp - self.bos_q)

    @property
    def a_q(self):
        if self._a_q_fn is None:
            raise ValueError(f"SAE codes exist only at the SAE layer, not at layer {self.layer}")
        return self._memo("a_q", self._a_q_fn)

    @property
    def a_fp(self):
        if self._a_q_fn is None:
            raise ValueError(f"SAE codes exist only at the SAE layer, not at layer {self.layer}")
        return self._memo("a_fp", lambda: self._donor.get_a(self.bi, self.device).float())

    @property
    def dr(self):
        return self._memo("dr", lambda: (self.a_fp - self.a_q) @ self.W_dec.float().to(self.device))

    def seed(self, base=0):
        return cm.seed_for(base, self.lang, self.bi, self.name)


def _is_delta(c):
    return "delta_fn" in c or "bos_fn" in c


def validate_delta_configs(configs):
    seen = set()
    for c in configs:
        for k in ("name", "langs"):
            if k not in c:
                raise ValueError(f"configuration lacks {k!r}: {c}")
        if c["name"] == "none" or c["name"] in seen:
            raise ValueError(f"configuration name {c['name']!r} is reserved or duplicated")
        seen.add(c["name"])
        if _is_delta(c):
            if "kind" in c:
                raise ValueError(f"{c['name']}: a configuration is either an apply_edit kind or a delta, not both")
            for k in ("delta_fn", "bos_fn"):
                if k in c and not callable(c[k]):
                    raise ValueError(f"{c['name']}: {k} must be callable")
        else:
            fr.validate_configs([c])


def _as_layer_dict(x, what, sae_layer):
    if isinstance(x, dict):
        return dict(x)
    return {sae_layer: x}


def _check_rows(t, shape, what, name):
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name}: {what} has shape {tuple(t.shape)}, expected {tuple(shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name}: {what} contains non-finite values")


def evaluate_deltas(lower, upper, encode, W_dec, batches, n_sent, configs, donors, decode=None, nll_chunk=4, device=None, readout=None, sae_layer=SAE_LAYER):
    """Run every configuration over the batches of the languages it applies to (`c["langs"]`), plus the unedited baseline `none` on every batch (through the SAE layer's split).
    lower / upper: a callable (the SAE layer's split) or {layer: callable}; donors: a LayerDonorCache or {layer: LayerDonorCache} built in the FP state; configs as in the module docstring.
    Returns {"items": {(lang, name): {"nll", "ntok"}}, "stats": {(lang, name): sums}, "fidelity": {lang: sums}} exactly as `phase1_func_run.evaluate_precision`, where stats additionally hold, per configuration,
    sum_delta2 (squared norm of the applied change of the valid rows, measured after the cast to the residual dtype), sum_resid2 (squared distance of the edited rows from the FP rows), sum_dx2 (squared distance
    of the unedited quantized rows from the FP rows), bos_rows and sum_bos_delta2; the energy sums are 0 when no donor of the layer exists."""
    validate_delta_configs(configs)
    lowers, uppers = _as_layer_dict(lower, "lower", sae_layer), _as_layer_dict(upper, "upper", sae_layer)
    if isinstance(donors, LayerDonorCache):
        donors = {donors.layer: donors}
    donors = dict(donors or {})
    for L, cache in donors.items():
        if not isinstance(cache, LayerDonorCache) or cache.layer != L:
            raise ValueError(f"the donor registered for layer {L} is {'a ' + type(cache).__name__ if not isinstance(cache, LayerDonorCache) else 'a cache of layer ' + str(cache.layer)}")
        if len(cache) != len(batches):
            raise ValueError(f"the donor cache of layer {L} holds {len(cache)} batches, the run has {len(batches)}")
    for c in configs:
        L = int(c.get("layer", sae_layer))
        if L not in lowers or L not in uppers:
            raise ValueError(f"{c['name']}: no lower/upper stack for layer {L}")
        if _is_delta(c) and L not in donors:
            raise ValueError(f"{c['name']}: no donor cache for layer {L}")
        if not _is_delta(c) and (L != sae_layer or c["kind"] in DONOR_KINDS and sae_layer not in donors):
            raise ValueError(f"{c['name']}: apply_edit kinds run at the SAE layer ({sae_layer}) with its donor cache")
    readout = readout or fr.lm_readout(nll_chunk)
    lo_s, up_s = lowers[sae_layer], uppers[sae_layer]
    items, stats, fid = {}, {}, {}

    def record(l, name, sent, out):
        slot = items.setdefault((l, name), {})
        for key, v in out.items():
            v = v.cpu()
            if key not in slot:
                slot[key] = torch.zeros((n_sent[l],) + tuple(v.shape[1:]), dtype=torch.float64 if v.is_floating_point() else torch.long)
            slot[key][sent] = v.to(slot[key].dtype)

    def acc(l, name, st):
        a = stats.setdefault((l, name), {"sum_norm_ratio": 0.0, "sum_active": 0.0, "rows": 0, "sum_delta2": 0.0, "sum_resid2": 0.0, "sum_dx2": 0.0, "bos_rows": 0, "sum_bos_delta2": 0.0})
        for k, v in st.items():
            a[k] += v

    with torch.no_grad():
        for bi, b in enumerate(batches):
            l = b["lang"]
            tokens, valid = b["tokens"], b["valid"]
            if device is not None:
                tokens, valid = tokens.to(device), valid.to(device)
            if bool(valid[:, 0].any()):
                raise ValueError("position 0 is valid: the engine expects the `mask` BOS regime (BOS at position 0, never valid)")
            for L, cache in donors.items():
                if cache.rows(bi) != int(valid.sum()):
                    raise ValueError(f"the donor cache of layer {L} does not match batch {bi} ({cache.rows(bi)} rows against {int(valid.sum())} valid positions)")
                if cache._bos[bi].shape[0] != tokens.shape[0]:
                    raise ValueError(f"the donor cache of layer {L} does not match the rows of batch {bi}")
            resids = {sae_layer: lo_s(tokens)}
            resid = resids[sae_layer]
            a_q = [None]

            def a_q_fn(resid=resid, valid=valid):
                if a_q[0] is None:
                    a_q[0] = fi.encode_valid(resid, valid, encode)
                return a_q[0]
            record(l, "none", b["sent"], readout(up_s(resid), b, tokens, valid))
            if decode is not None:
                x = resid[valid].float()
                err = x - decode(a_q_fn())
                f = fid.setdefault(l, {"sum_err2": 0.0, "sum_x2": 0.0, "sum_l0": 0.0, "rows": 0.0})
                f["sum_err2"] += float((err.double() ** 2).sum()); f["sum_x2"] += float((x.double() ** 2).sum())
                f["sum_l0"] += float((a_q_fn() > 0).sum()); f["rows"] += float(x.shape[0])
            for c in configs:
                if l not in c["langs"]:
                    continue
                L = int(c.get("layer", sae_layer))
                if L not in resids:
                    resids[L] = lowers[L](tokens)
                r = resids[L]
                donor = donors.get(L)
                x32 = r[valid].float()
                st = {"rows": int(x32.shape[0])}
                if not _is_delta(c):
                    kw = dict(c.get("kw", {}))
                    if c["kind"] in DONOR_KINDS:
                        kw.update(fr._donor_kwargs(donor, bi, c["kind"], valid, r.device))
                    if c["kind"] == "resample":
                        kw["generator"] = torch.Generator().manual_seed(fr._seed(kw.pop("seed", 0), l, bi))
                    r2, est = fi.apply_edit(r, valid, a_q_fn(), W_dec, c["idx"], c["kind"], **kw)
                    st.update({"sum_norm_ratio": est["sum_norm_ratio"], "sum_active": est["sum_active"]})
                else:
                    ctx = DeltaContext(b, bi, r, valid, a_q_fn if L == sae_layer else None, L, c["name"], donor, r.device, W_dec)
                    r2 = r.clone()
                    if "delta_fn" in c:
                        delta = c["delta_fn"](ctx)
                        _check_rows(delta, x32.shape, "the delta", c["name"])
                        x_new = x32 + delta.float()
                        r2[valid] = x_new.to(r.dtype)
                        ratio = (x_new - x32).norm(dim=-1) / x32.norm(dim=-1).clamp_min(1e-12)
                        st["sum_norm_ratio"] = float(ratio.sum())
                    if "bos_fn" in c:
                        bd = c["bos_fn"](ctx)
                        _check_rows(bd, ctx.bos_q.shape, "the BOS delta", c["name"])
                        r2[:, 0] = (ctx.bos_q + bd.float()).to(r.dtype)
                        st["bos_rows"] = int(bd.shape[0])
                        st["sum_bos_delta2"] = float(((r2[:, 0].float() - ctx.bos_q).double() ** 2).sum())
                if donor is not None:
                    xf = donor.get_x(bi, r.device).float()
                    st["sum_dx2"] = float(((xf - x32).double() ** 2).sum())
                    st["sum_delta2"] = float(((r2[valid].float() - x32).double() ** 2).sum())
                    st["sum_resid2"] = float(((xf - r2[valid].float()).double() ** 2).sum())
                record(l, c["name"], b["sent"], readout(uppers[L](r2), b, tokens, valid))
                acc(l, c["name"], st)
    return {"items": items, "stats": stats, "fidelity": fid}


def to_func_lm_eval(out, precision, split, ids, languages):
    """The `func_lm_eval` file format of `phase1_func_run.main` (loadable by `phase1_func_analysis.Run.from_file`): items/stats keyed `"<code>|<config>"`, `ids` {code: [ids]}, `languages` = codes in batch-index order."""
    return {"precision": precision, "split": split, "ids": ids, "languages": list(languages), "preset": "srw",
            "items": {f"{languages[l]}|{n}": v for (l, n), v in out["items"].items()},
            "stats": {f"{languages[l]}|{n}": v for (l, n), v in out["stats"].items()},
            "fidelity": {languages[l]: v for l, v in out["fidelity"].items()}}
