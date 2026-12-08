"""SRW WP6 (Q2 fit part): delta functions for `restore_engine.evaluate_deltas` (config `{"name", "delta_fn", "langs"}`; `delta_fn(ctx) -> float32 rows [N, d]` for the VALID rows; the engine adds it to x_q, casts back to the residual dtype and never touches BOS/padding).

Predictive (deployable) deltas use ONLY `ctx.x_q` (no FP information at test time): `affine_delta_fn` (mean shift, ridge, reduced-rank). Oracle deltas use `ctx.dx` (FP donor): `projection_delta_fn` (oracle subspaces, K64 span, control spans, random subspaces).
Sign convention: delta = FP minus quantized, added to the recipient."""
import numpy as np
import torch


def _f32(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32).to(device)


def affine_delta_fn(aff):
    """delta(z) = mu + U (W (z - m)) (or dense A, or mean shift) from a `q2_fit.Affine`; reads only ctx.x_q. Parameters are cast to float32 once per device."""
    cache = {}

    def fn(ctx):
        dev = ctx.device
        if dev not in cache:
            cache[dev] = {k: _f32(v, dev) for k, v in (("m", aff.m), ("mu", aff.mu), ("U", aff.U), ("W", aff.W), ("A", aff.A)) if v is not None}
        p = cache[dev]
        x = ctx.x_q
        if "U" in p:
            return p["mu"] + ((x - p["m"]) @ p["W"].T) @ p["U"].T
        if "A" in p:
            return p["mu"] + (x - p["m"]) @ p["A"].T
        return p["mu"].expand_as(x).clone()
    return fn


def projection_delta_fn(Q):
    """Oracle: delta = Q Q^T dx for the subspace spanned by the columns of Q ([d, k]); Q is orthonormalised first (so the map is an exact projection, idempotent)."""
    Qo, _ = np.linalg.qr(np.asarray(Q, dtype=np.float64))
    cache = {}

    def fn(ctx):
        dev = ctx.device
        if dev not in cache:
            cache[dev] = _f32(Qo, dev)
        q = cache[dev]
        return (ctx.dx @ q) @ q.T
    return fn


def per_language_delta_fn(fns):
    """{language index (roster index within the run): delta_fn}: each language uses ITS OWN fit; a language without a fit raises (never falls back to another language's fit)."""
    def fn(ctx):
        if ctx.lang not in fns:
            raise KeyError(f"no per-language fit for language {ctx.lang}")
        return fns[ctx.lang](ctx)
    return fn


def config(name, delta_fn, langs):
    return {"name": name, "delta_fn": delta_fn, "langs": set(langs)}


def build_configs(fit, oracle, lang_index, ranks=(1, 2, 8, 64), spans=None, randsub_seeds=None, d=None):
    """All Q2 delta configurations of spec 4.2 (the `full` / `group` references are old-engine kinds and are added by the runner).
    fit = q2_fit.fit_all(...); oracle = q2_fit.oracle_subspaces(...); lang_index = {language code: roster index}; spans = {config name: {language code: Q [d, r]}} for `k64span`, `ctrlspan0..2`;
    randsub_seeds = {k: seed}: one seeded Haar subspace per rank, the same for all languages. Names: mean_global, mean_lang, ridge_global, ridge_lang, rrr_{global,lang}_k*, oracle_{global,lang}_k*, k64span, ctrlspan*, randsub_k*."""
    from srw import q2_fit as qf
    all_idx = set(lang_index.values())
    out = []
    g, L = fit["global"], fit["lang"]
    out.append(config("mean_global", affine_delta_fn(g.models["mean"]), all_idx))
    out.append(config("mean_lang", per_language_delta_fn({i: affine_delta_fn(L[c].models["mean"]) for c, i in lang_index.items()}), all_idx))
    out.append(config("ridge_global", affine_delta_fn(g.models["ridge"]), all_idx))
    out.append(config("ridge_lang", per_language_delta_fn({i: affine_delta_fn(L[c].models["ridge"]) for c, i in lang_index.items()}), all_idx))
    for k in ranks:
        out.append(config(f"rrr_global_k{k}", affine_delta_fn(g.models[f"rrr_k{k}"]), all_idx))
        out.append(config(f"rrr_lang_k{k}", per_language_delta_fn({i: affine_delta_fn(L[c].models[f"rrr_k{k}"]) for c, i in lang_index.items()}), all_idx))
        out.append(config(f"oracle_global_k{k}", projection_delta_fn(oracle["global"][:, :k]), all_idx))
        out.append(config(f"oracle_lang_k{k}", per_language_delta_fn({i: projection_delta_fn(oracle["lang"][c][:, :k]) for c, i in lang_index.items()}), all_idx))
    for name, by_lang in (spans or {}).items():
        out.append(config(name, per_language_delta_fn({lang_index[c]: projection_delta_fn(Q) for c, Q in by_lang.items()}), {lang_index[c] for c in by_lang}))
    for k, seed in (randsub_seeds or {}).items():
        out.append(config(f"randsub_k{k}", projection_delta_fn(qf.haar_subspace(d, k, seed)), all_idx))
    return out
