"""Unstructured pruning baselines on the same Linear targets as RTN.

* Magnitude pruning (Han et al., 2015), per tensor: Duan (2026)'s pruning
  baseline, kept so our RTN-vs-pruning overlap is directly comparable.
* Wanda (Sun et al., 2024): score S_ij = |W_ij| * ||X_j||_2, where ||X_j||_2
  is the L2 norm of input feature j over calibration tokens, pruned per
  output row (the comparison group the Wanda paper found best for LLMs).
  Borobia et al. (2026) report Wanda preserves SAE feature structure better
  than magnitude pruning.

Calibration follows the Wanda reference implementation's *sequential*
procedure: layer l's input norms are collected with layers < l already
pruned, so later layers are calibrated on the activations they will
actually receive. `sequential=False` gives the cheaper one-shot variant
(all norms from the dense model).

Weights are restored on exit via the same CPU-staged context manager as RTN
(`src.rtn_quant.staged_weights`), so FP / RTN / pruned conditions can be
swept on one resident model without OOM.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from src.rtn_quant import quant_targets, staged_weights


def magnitude_prune_weight(weight: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Zero the `sparsity` fraction of smallest-|w| entries of the tensor."""
    w = weight.detach()
    k = int(w.numel() * sparsity)
    if k <= 0:
        return w.clone()
    thresh = w.abs().float().flatten().kthvalue(k).values
    return torch.where(w.abs().float() <= thresh, torch.zeros_like(w), w)


def wanda_prune_weight(weight: torch.Tensor, input_norm: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Wanda: per output row, zero the `sparsity` fraction of weights with the
    lowest |W_ij| * ||X_j||_2.

    weight: [out_features, in_features]; input_norm: [in_features].
    """
    w = weight.detach()
    k = int(w.shape[1] * sparsity)
    if k <= 0:
        return w.clone()
    score = w.abs().float() * input_norm.to(w.device, torch.float32).unsqueeze(0)
    prune_idx = torch.topk(score, k, dim=1, largest=False).indices
    mask = torch.ones_like(w, dtype=torch.bool)
    mask.scatter_(1, prune_idx, False)
    return w * mask


class _StopForward(Exception):
    pass


def _block_index(name: str) -> int | None:
    """'model.layers.7.mlp.up_proj' -> 7."""
    parts = name.split(".")
    for i, p in enumerate(parts[:-1]):
        if p == "layers" and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


@torch.no_grad()
def _collect_norms(model, calib_batches, names: set[str], stop_after_block: int | None) -> dict[str, torch.Tensor]:
    """Sum of squared inputs per input column for the Linear modules in `names`."""
    sq: dict[str, torch.Tensor] = {}
    handles = []
    modules = dict(model.named_modules())

    def make_hook(n):
        def hook(_mod, args):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1])
            sq[n] = sq.get(n, 0) + (x * x).sum(0)
        return hook

    for n in names:
        handles.append(modules[n].register_forward_pre_hook(make_hook(n)))
    if stop_after_block is not None:
        def stop(*_):
            raise _StopForward
        handles.append(model.model.layers[stop_after_block].register_forward_hook(stop))
    try:
        for batch in calib_batches:
            try:
                model(input_ids=batch.to(next(model.parameters()).device))
            except _StopForward:
                pass
    finally:
        for h in handles:
            h.remove()
    return {n: v.sqrt() for n, v in sq.items()}


@contextmanager
def pruned_model(
    model: torch.nn.Module,
    sparsity: float,
    method: str = "wanda",
    calib_batches: list[torch.Tensor] | None = None,
    sequential: bool = True,
):
    """Context manager: prune target Linear weights in place, restore on exit.

    method: "wanda" (needs `calib_batches`, a list of [B, T] input_id tensors
    from a split disjoint from evaluation) or "magnitude".
    Yields a dict with the per-module realized sparsity for logging.
    """
    if method == "magnitude":
        with staged_weights(model, lambda _n, w: magnitude_prune_weight(w, sparsity)) as names:
            yield {"method": method, "sparsity": sparsity, "n_modules": len(names)}
        return
    if method != "wanda":
        raise ValueError(f"unknown pruning method {method!r}")
    if not calib_batches:
        raise ValueError("Wanda needs calibration batches")

    targets = quant_targets(model)
    by_block: dict[int, list[str]] = {}
    for n, _ in targets:
        by_block.setdefault(_block_index(n), []).append(n)

    saved: dict[str, torch.Tensor] = {}
    modules = dict(targets)
    if sequential and None in by_block:
        raise ValueError(f"sequential Wanda needs block-indexed modules; got {by_block[None][:3]}")
    try:
        if sequential:
            # Block by block: calibrate on the partially pruned model, stopping
            # the forward pass right after the block being calibrated.
            for blk in sorted(b for b in by_block if b is not None):
                names = by_block[blk]
                norms = _collect_norms(model, calib_batches, set(names), stop_after_block=blk)
                for n in names:
                    w = modules[n].weight.data
                    saved[n] = w.to("cpu", copy=True)
                    w.copy_(wanda_prune_weight(w, norms[n], sparsity))
        else:
            norms = _collect_norms(model, calib_batches, set(modules), stop_after_block=None)
            for n, m in targets:
                saved[n] = m.weight.data.to("cpu", copy=True)
                m.weight.data.copy_(wanda_prune_weight(m.weight.data, norms[n], sparsity))
        zeros = sum(int((m.weight.data == 0).sum()) for _, m in targets)
        total = sum(m.weight.numel() for _, m in targets)
        yield {"method": method, "sparsity": sparsity, "n_modules": len(targets),
               "realized_sparsity": zeros / total, "sequential": sequential}
    finally:
        for n, m in targets:
            if n in saved:
                m.weight.data.copy_(saved[n].to(m.weight.device))
