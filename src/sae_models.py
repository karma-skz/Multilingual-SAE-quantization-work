"""Minimal, dependency-free SAE loaders.

We deliberately avoid `sae_lens` / EleutherAI's `sae` package: both pull in
extra (and version-volatile) dependencies, and their loading APIs have
churned across releases. Each SAE architecture used in this project is a
few dozen lines of plain PyTorch, so we implement them directly against the
raw weight files released by each source. This also makes the "active
feature" definition fully explicit and auditable (see JumpReLUSAE.encode),
which matters for exactly reproducing Duan (2026)'s firing-rate protocol.
"""

from __future__ import annotations

import numpy as np
import torch
from huggingface_hub import hf_hub_download


class JumpReLUSAE(torch.nn.Module):
    """JumpReLU SAE, matching Gemma Scope's released format (Lieberum et al., 2024).

    A feature is "active" iff its pre-activation exceeds a learned,
    per-feature threshold: mask = (pre_acts > threshold). This is NOT the
    same as ReLU(x) > 0 -- using that definition instead would silently
    mismatch Duan (2026)'s reported active-feature counts.
    """

    def __init__(self, d_model: int, d_sae: int):
        super().__init__()
        self.W_enc = torch.nn.Parameter(torch.zeros(d_model, d_sae))
        self.W_dec = torch.nn.Parameter(torch.zeros(d_sae, d_model))
        self.threshold = torch.nn.Parameter(torch.zeros(d_sae))
        self.b_enc = torch.nn.Parameter(torch.zeros(d_sae))
        self.b_dec = torch.nn.Parameter(torch.zeros(d_model))

    @torch.no_grad()
    def encode(self, acts: torch.Tensor) -> torch.Tensor:
        pre_acts = acts.to(self.W_enc.dtype) @ self.W_enc + self.b_enc
        mask = pre_acts > self.threshold
        return mask * torch.nn.functional.relu(pre_acts)

    @torch.no_grad()
    def decode(self, feats: torch.Tensor) -> torch.Tensor:
        return feats @ self.W_dec + self.b_dec

    @classmethod
    def from_gemma_scope(
        cls,
        repo_id: str = "google/gemma-scope-2b-pt-res",
        layer: int = 12,
        width: str = "16k",
        l0: str = "average_l0_82",
        cache_dir: str | None = None,
    ) -> "JumpReLUSAE":
        filename = f"layer_{layer}/width_{width}/{l0}/params.npz"
        path = hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=cache_dir)
        raw = np.load(path)
        d_model, d_sae = raw["W_enc"].shape
        sae = cls(d_model=d_model, d_sae=d_sae)
        with torch.no_grad():
            sae.W_enc.copy_(torch.from_numpy(raw["W_enc"]))
            sae.W_dec.copy_(torch.from_numpy(raw["W_dec"]))
            sae.b_enc.copy_(torch.from_numpy(raw["b_enc"]))
            sae.b_dec.copy_(torch.from_numpy(raw["b_dec"]))
            sae.threshold.copy_(torch.from_numpy(raw["threshold"]))
        sae.eval()
        return sae


class TopKSAE(torch.nn.Module):
    """TopK SAE, matching the EleutherAI `sae` / seonglae FaithfulSAE release format.

    A feature is "active" iff it survives the top-k gate on a given token
    (i.e. its pre-activation is among the k largest for that token AND
    positive). Stretch-only in this project (Llama-3.2-1B extension); not
    required for the guaranteed core.
    """

    def __init__(self, d_model: int, d_sae: int, k: int):
        super().__init__()
        self.W_enc = torch.nn.Parameter(torch.zeros(d_model, d_sae))
        self.W_dec = torch.nn.Parameter(torch.zeros(d_sae, d_model))
        self.b_enc = torch.nn.Parameter(torch.zeros(d_sae))
        self.b_dec = torch.nn.Parameter(torch.zeros(d_model))
        self.k = k

    @torch.no_grad()
    def encode(self, acts: torch.Tensor) -> torch.Tensor:
        pre_acts = torch.nn.functional.relu(
            (acts - self.b_dec).to(self.W_enc.dtype) @ self.W_enc + self.b_enc
        )
        topk_vals, topk_idx = pre_acts.topk(self.k, dim=-1)
        out = torch.zeros_like(pre_acts)
        out.scatter_(-1, topk_idx, topk_vals)
        return out

    @torch.no_grad()
    def decode(self, feats: torch.Tensor) -> torch.Tensor:
        return feats @ self.W_dec + self.b_dec

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "seonglae/Llama-3.2-1B-sae",
        sae_id: str = "Llama-3.2-1B_blocks.12.hook_resid_pre_14336_topk_48_0.0002_42_faithful-llama3.2-1b_512",
        cache_dir: str | None = None,
    ) -> "TopKSAE":
        """Loads a SAELens-format TopK SAE (`<sae_id>/cfg.json` +
        `<sae_id>/sae_weights.safetensors`) without depending on sae_lens.

        The default is the FaithfulSAE (Cho et al., 2025) Llama-3.2-1B SAE at
        blocks.12.hook_resid_pre, width 14,336, k=48. `cfg` is kept on the
        returned module so callers can check hook site / BOS / context size.
        """
        import json

        from safetensors.torch import load_file

        cfg_path = hf_hub_download(repo_id=repo_id, filename=f"{sae_id}/cfg.json", cache_dir=cache_dir)
        w_path = hf_hub_download(repo_id=repo_id, filename=f"{sae_id}/sae_weights.safetensors", cache_dir=cache_dir)
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        if cfg.get("architecture") != "topk":
            raise ValueError(f"{sae_id}: expected architecture 'topk', got {cfg.get('architecture')!r}")
        if not cfg.get("apply_b_dec_to_input", False):
            # encode() subtracts b_dec before the encoder (SAELens semantics
            # for apply_b_dec_to_input=True); refuse rather than silently
            # mis-encode an SAE trained without it.
            raise ValueError(f"{sae_id}: apply_b_dec_to_input=False is not supported")
        if cfg.get("normalize_activations", "none") != "none":
            raise ValueError(f"{sae_id}: activation normalization {cfg['normalize_activations']!r} not supported")
        state = load_file(w_path)
        d_model, d_sae = state["W_enc"].shape
        sae = cls(d_model=d_model, d_sae=d_sae, k=int(cfg["activation_fn_kwargs"]["k"]))
        with torch.no_grad():
            for name in ("W_enc", "W_dec", "b_enc", "b_dec"):
                getattr(sae, name).copy_(state[name].float())
        sae.cfg = cfg
        sae.eval()
        return sae


class TopKGateView(torch.nn.Module):
    """Re-reads a JumpReLU SAE's encoder through a TopK gate instead of its
    learned per-feature thresholds.

    Gate ablation for the cross-model comparison: Gemma-2-2B+JumpReLU vs
    Llama-3.2-1B+TopK changes the model, the SAE training data, the depth
    fraction (12/26 vs 12/16) and the gate all at once. Holding Gemma's
    encoder directions fixed and swapping only the gate isolates the gate.
    Caveat for the write-up: the TopK-gated dictionary was never trained, so
    it is a measurement probe, not an interpretable SAE in its own right.
    """

    def __init__(self, sae: JumpReLUSAE, k: int):
        super().__init__()
        self.sae = sae
        self.k = k

    @torch.no_grad()
    def encode(self, acts: torch.Tensor) -> torch.Tensor:
        pre = torch.nn.functional.relu(acts.to(self.sae.W_enc.dtype) @ self.sae.W_enc + self.sae.b_enc)
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals)
