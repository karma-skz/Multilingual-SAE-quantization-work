"""SRW WP2 (Q1-C): per-token restoration deltas for `restore_engine.evaluate_deltas`.

Every `delta_*` factory returns `fn(ctx) -> float32 [N_valid, d]`, the vector ADDED to the quantized recipient's valid rows (sign convention FP minus quantized: delta = x_fp - x_q for `full`), exactly the
`delta_fn` of a restore_engine configuration; `bos_*` functions return [B, d] for `bos_fn`. Content deltas never contain BOS/padding rows (the engine only passes valid rows), BOS is edited only via `bos_fn`.

Span arithmetic (spec 3.3): P_S projects onto span{d_f : f active in FP or quantized} with an SVD of the (zero-padded) stacked decoder rows instead of QR; the subspace is identical and
dependent rows are dropped with a RELATIVE singular-value tolerance (default 1e-5 of the largest singular value, a deliberate loosening of the spec's 1e-6 for float32 SVD noise). Chunks of at most CHUNK tokens.
Random controls: `haar` = rank-matched Haar subspace (k_t = numerical rank of the span; first k_t columns of the QR of a Gaussian [d, kmax] matrix), `rdict` = span of k_t decoder rows drawn uniformly without
replacement among features inactive in both states. Seeds: `ctx.seed(draw)` = `common.seed_for(draw, lang, batch index, config name)`, one `torch.Generator` per delta_fn call, consumed chunk by chunk."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CHUNK = 128
RTOL = 1e-5
CODE_KINDS = ("all", "amp", "flip", "flip_on", "flip_off")


# ------------------------------------------------------------------------------------------------ code deltas
def code_masks(a_fp, a_q):
    """Feature masks from the exact JumpReLU codes: active = code > 0 (no epsilon; a code is 0 or >= theta). amp: active in both; flip_on: active in FP, off in quantized (restoring switches it on);
    flip_off: off in FP, on in quantized (restoring removes it); flip = either; all = any change."""
    fp, q = a_fp.float() > 0, a_q.float() > 0
    return {"amp": fp & q, "flip_on": fp & ~q, "flip_off": ~fp & q, "flip": fp ^ q, "all": fp | q}


def code_delta(a_fp, a_q, W_dec, kind):
    if kind not in CODE_KINDS:
        raise ValueError(f"unknown code-delta kind {kind!r}; expected one of {CODE_KINDS}")
    a_fp, a_q, W = a_fp.float(), a_q.float(), W_dec.float()
    d = a_fp - a_q
    if kind != "all":
        d = d * code_masks(a_fp, a_q)[kind].float()
    return d @ W.to(d.device)


def delta_codes(kind):
    if kind not in CODE_KINDS:
        raise ValueError(f"unknown code-delta kind {kind!r}; expected one of {CODE_KINDS}")

    def fn(ctx):
        return code_delta(ctx.a_fp, ctx.a_q, ctx.W_dec, kind)
    return fn


def delta_full(ctx):
    return ctx.dx.float()


def delta_error(ctx):
    return (ctx.dx - ctx.dr).float()


# ------------------------------------------------------------------------------------------------ span machinery
def _active_rows(S, W):
    """Zero-padded decoder rows of the active features: [c, kmax, d]."""
    c, d = S.shape[0], W.shape[1]
    kmax = int(S.sum(-1).max()) if c else 0
    if kmax == 0:
        return torch.zeros(c, 0, d, device=W.device)
    idx = torch.topk(S.float(), kmax, dim=-1).indices
    keep = torch.arange(kmax, device=S.device)[None, :] < S.sum(-1, keepdim=True)
    return W[idx] * keep[..., None]


def _orthobasis(rows, rtol=RTOL):
    """(V [c, r, d] orthonormal rows, zeros where dropped; rank [c]) of the row space of rows [c, kmax, d]."""
    c, kmax, d = rows.shape
    if kmax == 0:
        return torch.zeros(c, 0, d, device=rows.device), torch.zeros(c, dtype=torch.long, device=rows.device)
    _, s, Vh = torch.linalg.svd(rows, full_matrices=False)
    keep = (s > rtol * s[:, :1]) & (s > 0)
    return Vh * keep[..., None], keep.sum(-1)


def _project(x, V):
    if V.shape[1] == 0:
        return torch.zeros_like(x)
    return torch.einsum("ck,ckd->cd", torch.einsum("cd,ckd->ck", x, V), V)


def _chunks(n, chunk):
    for s in range(0, n, chunk):
        yield slice(s, min(n, s + chunk))


def project_onto_active_span(x, S, W_dec, rtol=RTOL, chunk=CHUNK):
    x, W = x.float(), W_dec.float().to(x.device)
    out = torch.empty_like(x)
    for sl in _chunks(x.shape[0], chunk):
        V, _ = _orthobasis(_active_rows(S[sl], W), rtol)
        out[sl] = _project(x[sl], V)
    return out


def span_rank(S, W_dec, rtol=RTOL, chunk=CHUNK):
    W = W_dec.float().to(S.device)
    out = torch.empty(S.shape[0], dtype=torch.long, device=S.device)
    for sl in _chunks(S.shape[0], chunk):
        out[sl] = _orthobasis(_active_rows(S[sl], W), rtol)[1]
    return out


def _union(ctx):
    return (ctx.a_fp.float() > 0) | (ctx.a_q.float() > 0)


def delta_span(chunk=CHUNK, rtol=RTOL):
    def fn(ctx):
        return project_onto_active_span(ctx.dx, _union(ctx), ctx.W_dec, rtol, chunk)
    return fn


def delta_cospan(chunk=CHUNK, rtol=RTOL):
    def fn(ctx):
        dx = ctx.dx.float()
        return dx - project_onto_active_span(dx, _union(ctx), ctx.W_dec, rtol, chunk)
    return fn


# ------------------------------------------------------------------------------------------------ random-subspace controls
def haar_rows(k, d, gen):
    """Orthonormal rows of a Haar-random k_t-dimensional subspace per token: [c, kmax, d], rows >= k_t zero. Gaussian drawn on CPU from `gen`."""
    c, kmax = int(k.shape[0]), int(k.max()) if k.numel() else 0
    if kmax == 0:
        return torch.zeros(c, 0, d)
    if kmax > d:
        raise ValueError(f"rank {kmax} exceeds the dimension {d}")
    Q = torch.linalg.qr(torch.randn(c, d, kmax, generator=gen)).Q                      # first k columns of Q span the first k Gaussian columns
    keep = torch.arange(kmax)[None, :] < k.cpu()[:, None]
    return Q.transpose(1, 2) * keep[..., None]


def haar_project(x, k, gen):
    V = haar_rows(k, x.shape[1], gen).to(x.device)
    return _project(x.float(), V)


def delta_haar(draw=0, chunk=CHUNK, rtol=RTOL):
    def fn(ctx):
        gen = torch.Generator().manual_seed(ctx.seed(draw))
        S, dx, W = _union(ctx), ctx.dx.float(), ctx.W_dec.float().to(ctx.dx.device)
        out = torch.empty_like(dx)
        for sl in _chunks(dx.shape[0], chunk):
            _, k = _orthobasis(_active_rows(S[sl], W), rtol)
            out[sl] = haar_project(dx[sl], k, gen)
        return out
    return fn


def draw_inactive_rows(inactive, k, gen):
    """Per token, k_t feature indices drawn uniformly without replacement among `inactive` [c, F] (bool): (idx [c, kmax], keep [c, kmax])."""
    inactive = inactive.cpu()
    k = k.cpu()
    if bool((inactive.sum(-1) < k).any()):
        raise ValueError("fewer inactive features than the requested rank")
    kmax = int(k.max()) if k.numel() else 0
    if kmax == 0:
        return torch.zeros(inactive.shape[0], 0, dtype=torch.long), torch.zeros(inactive.shape[0], 0, dtype=torch.bool)
    w = inactive.float() + 1e-20                                                       # active features only fill the unused tail (masked by keep)
    w = torch.where(inactive, torch.ones_like(w), w)
    idx = torch.multinomial(w, kmax, replacement=False, generator=gen)
    return idx, torch.arange(kmax)[None, :] < k[:, None]


def delta_rdict(draw=0, chunk=CHUNK, rtol=RTOL):
    def fn(ctx):
        gen = torch.Generator().manual_seed(ctx.seed(draw))
        a_fp, a_q = ctx.a_fp.float(), ctx.a_q.float()
        S, dx, W = (a_fp > 0) | (a_q > 0), ctx.dx.float(), ctx.W_dec.float().to(ctx.dx.device)
        inactive = ~S
        out = torch.empty_like(dx)
        for sl in _chunks(dx.shape[0], chunk):
            _, k = _orthobasis(_active_rows(S[sl], W), rtol)
            idx, keep = draw_inactive_rows(inactive[sl], k, gen)
            rows = W[idx.to(W.device)] * keep.to(W.device)[..., None] if idx.shape[1] else torch.zeros(dx[sl].shape[0], 0, W.shape[1], device=W.device)
            V, _ = _orthobasis(rows, rtol)
            out[sl] = _project(dx[sl], V)
        return out
    return fn


# ------------------------------------------------------------------------------------------------ bf16 rounding floor
def ulp_jitter_rows(x, gen):
    """x moved by s in {-1, 0, +1} bf16 steps per coordinate (uniform, drawn from `gen`): returns float32 values exactly representable in bf16. A step is one neighbouring bf16 number in value order
    (below a power of two the step is the finer spacing); zero moves to +-smallest subnormal."""
    xb = x.float().to(torch.bfloat16)
    s = torch.randint(-1, 2, tuple(x.shape), generator=gen).to(x.device)
    bits = xb.view(torch.int16).to(torch.int32)
    new = torch.where(bits > 0, bits + s, bits - s)
    new = torch.where(xb.float() == 0, torch.where(s > 0, torch.ones_like(bits), torch.where(s < 0, torch.full_like(bits, -32767), torch.zeros_like(bits))), new)
    return new.to(torch.int16).view(torch.bfloat16).float()


def delta_ulp_jitter(base=0):
    def fn(ctx):
        gen = torch.Generator().manual_seed(ctx.seed(base))
        xq = ctx.x_q.float()
        return ulp_jitter_rows(xq, gen) - xq
    return fn


# ------------------------------------------------------------------------------------------------ BOS
def bos_delta(ctx):
    """[B, d]: FP BOS row minus quantized BOS row (added to position 0 by the engine's `bos_fn` path)."""
    return ctx.bos_dx.float()


def restoration_configs(langs, n_features, layers=(), bos=False, include_random=True):
    """The experiment-C configuration list of spec 3.3 (INT4). `all`/`error`/`full` are the old apply_edit kinds (bit identity); `layers` adds `full_L<layer>` whole-residual patches."""
    langs = set(langs)
    idx = torch.arange(n_features)
    cfgs = [{"name": n, "kind": k, "idx": idx, "langs": langs} for n, k in (("all", "donor"), ("error", "donor_error"), ("full", "donor_resid"))]
    cfgs += [{"name": n, "delta_fn": delta_codes(k), "langs": langs} for n, k in (("amp", "amp"), ("flip", "flip"), ("flip_on", "flip_on"), ("flip_off", "flip_off"))]
    cfgs += [{"name": "span", "delta_fn": delta_span(), "langs": langs}, {"name": "cospan", "delta_fn": delta_cospan(), "langs": langs}]
    if include_random:
        cfgs += [{"name": "haar0", "delta_fn": delta_haar(0), "langs": langs}, {"name": "haar1", "delta_fn": delta_haar(1), "langs": langs},
                 {"name": "rdict", "delta_fn": delta_rdict(0), "langs": langs}, {"name": "ulp_jitter", "delta_fn": delta_ulp_jitter(0), "langs": langs}]
    if bos:
        cfgs += [{"name": "bos_only", "bos_fn": bos_delta, "langs": langs}, {"name": "full_bos", "delta_fn": delta_full, "bos_fn": bos_delta, "langs": langs}]
    cfgs += [{"name": f"full_L{L}", "delta_fn": delta_full, "layer": int(L), "langs": langs} for L in layers]
    return cfgs
