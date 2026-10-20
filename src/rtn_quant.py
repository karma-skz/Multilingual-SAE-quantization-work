"""Per-channel round-to-nearest (RTN) fake quantization.

Implemented from scratch (not bitsandbytes/GPTQ) to match Duan (2026)'s
protocol exactly: bitsandbytes' NF4 is a non-uniform, non-linear codebook
(not INT quantization), and GPTQ requires a different calibration procedure.
Plain per-channel symmetric RTN is what the pinned protocol (Phase 0 gate,
Section 4.2 of anlp_revised.txt) specifies.

Modules quantized: attention and MLP/gate `nn.Linear` projections.
Modules excluded: layernorms, embeddings, and the (often tied) lm_head --
matching the module list in Duan (2026) / anlp_revised.txt Section 5.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch


GRANULARITIES = ("per_output_channel", "per_input_channel", "per_tensor", "per_group")


def rtn_fake_quantize(
    weight: torch.Tensor,
    bits: int,
    granularity: str = "per_output_channel",
    group_size: int = 128,
) -> torch.Tensor:
    """Symmetric RTN fake-quantize/dequantize.

    `weight` has shape [out_features, in_features] (standard nn.Linear
    layout). The default, per-output-channel (one scale per row), is the
    scheme Duan (2026) Eq. 2 specifies. The other granularities exist to test
    *why* survival rates differ between pipelines: one scale per input column
    (`per_input_channel`) is what a per-row amax produces if applied to a
    TransformerLens-layout [d_in, d_out] tensor, and it is far coarser when a
    few residual dimensions carry outlier weights.

    Rounding runs in float32 and the result is cast back: in bf16, w/scale
    near +-127 has a grid spacing of 0.5, so round() would mis-round a
    fraction of INT8 weights.
    """
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax - 1
    w = weight.detach().float()
    if granularity == "per_output_channel":
        max_abs = w.abs().amax(dim=1, keepdim=True)
    elif granularity == "per_input_channel":
        max_abs = w.abs().amax(dim=0, keepdim=True)
    elif granularity == "per_tensor":
        max_abs = w.abs().amax()
    elif granularity == "per_group":
        out_f, in_f = w.shape
        if in_f % group_size:
            raise ValueError(f"in_features={in_f} not divisible by group_size={group_size}")
        wg = w.view(out_f, in_f // group_size, group_size)
        scale = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / qmax
        q = torch.clamp(torch.round(wg / scale), qmin, qmax)
        return (q * scale).view(out_f, in_f).to(weight.dtype)
    else:
        raise ValueError(f"unknown granularity {granularity!r}; expected one of {GRANULARITIES}")
    scale = max_abs.clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(w / scale), qmin, qmax)
    return (q * scale).to(weight.dtype)


def _is_quant_target(name: str, module: torch.nn.Module) -> bool:
    if not isinstance(module, torch.nn.Linear):
        return False
    lname = name.lower()
    if "norm" in lname or "embed" in lname or "lm_head" in lname:
        return False
    return any(p in lname for p in ("proj", "gate", "up", "down", "fc"))


def quant_targets(model: torch.nn.Module) -> list[tuple[str, torch.nn.Linear]]:
    """(name, module) for every Linear that RTN / pruning should modify."""
    return [(n, m) for n, m in model.named_modules() if _is_quant_target(n, m)]


@contextmanager
def staged_weights(model: torch.nn.Module, transform):
    """Applies `transform(name, weight) -> new_weight` to every target Linear,
    restoring the original weights on exit.

    Shared by RTN quantization and pruning. Originals are staged on CPU, one
    tensor at a time, so peak extra GPU memory is a single weight matrix
    (see `quantized_model` for why this matters on 8 GB cards).
    """
    saved: dict[str, torch.Tensor] = {}
    targets = quant_targets(model)
    try:
        for name, module in targets:
            saved[name] = module.weight.data.to("cpu", copy=True)
            module.weight.data.copy_(transform(name, module.weight.data))
        yield [name for name, _ in targets]
    finally:
        for name, module in targets:
            if name in saved:
                module.weight.data.copy_(saved[name].to(module.weight.device))


@contextmanager
def quantized_model(model: torch.nn.Module, bits: int, granularity: str = "per_output_channel"):
    """Context manager: quantize target Linear weights in-place for `bits`,
    restoring the original FP weights on exit.

    Original weights are staged on CPU (not cloned on-device): cloning all
    target tensors on GPU would nearly double resident weight memory (the
    quantized Linear projections are ~90% of a transformer's parameters),
    which OOM'd on an 8GB card holding the ~5.2GB bf16 model. The CPU<->GPU
    transfer cost is small next to a forward pass and paid once per entry/exit,
    not per token.

    Usage:
        with quantized_model(model, bits=7):
            out = model(**inputs)
    """
    with staged_weights(model, lambda _n, w: rtn_fake_quantize(w, bits, granularity)) as names:
        yield names
