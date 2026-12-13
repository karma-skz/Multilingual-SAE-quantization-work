"""Experiment D (spec section 9.4): the NOISE4 weight state, full-precision weights plus i.i.d. Gaussian noise on exactly the GPTQ target matrices, each matrix's noise scaled to the Frobenius norm of
that matrix's GPTQ-v1 change. The GPTQ-v1 artifact is built by the frozen code (and hash-checked against the frozen freeze) only to read those norms; it is never applied.

Gate G-NORM: the realised bf16 ratio ||W_noise - W||_F / ||W_GPTQ-v1 - W||_F lies in [0.98, 1.02] for every matrix (else NormGateError: bf16 rounding ate the noise)."""
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gptq_ext import artifact, states  # noqa: E402

NOISE_BITS = 4


class NormGateError(RuntimeError):
    def __init__(self, name, ratio):
        super().__init__(f"G-NORM failed for {name}: realised/target Frobenius ratio {ratio:.4f} outside the gate"); self.name, self.ratio = name, ratio


def _generator_seed(seed, name):
    return seed * 1_000_003 + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 1_000_003


def noise_artifact(original, gptq, seed, lo=0.98, hi=1.02):
    """-> (tensors, report): for every name in `gptq`, original + Gaussian noise of norm ||gptq - original||_F (float32 arithmetic, result in the original dtype)."""
    tensors, per = {}, {}
    for name in sorted(gptq):
        w = original[name].float()
        target = (gptq[name].float() - w).norm().item()
        n = torch.randn(w.shape, generator=torch.Generator().manual_seed(_generator_seed(seed, name)), dtype=torch.float32)
        n = n * (target / n.norm().item()) if target > 0 else torch.zeros_like(w)
        t = (w + n).to(original[name].dtype)
        realised = (t.float() - w).norm().item()
        ratio = realised / target if target > 0 else (1.0 if realised == 0 else float("inf"))
        if not lo <= ratio <= hi:
            raise NormGateError(name, ratio)
        tensors[name] = t
        per[name] = {"target_norm": target, "realised_norm": realised, "ratio": ratio}
    ratios = [v["ratio"] for v in per.values()]
    return tensors, {"seed": seed, "gate": [lo, hi], "per_matrix": per, "ratio_min": min(ratios), "ratio_max": max(ratios), "noise_artifact_sha256": artifact.artifact_sha256(tensors)}


class NoiseQuantizer(states.LazyQuantizer):
    """A LazyQuantizer whose 4-bit state is NOISE4: the parent builds (and hash-checks) the GPTQ-v1 artifact and keeps it in its own cache; the noise tensors are cached apart and are what gets applied."""
    def __init__(self, env, args, log, out_dir, seed):
        super().__init__(env, args, log, out_dir)
        self.seed, self.noise, self._original = seed, {}, None

    def prebuild(self, model, bits, original):
        self._original = original
        super().prebuild(model, bits, original)

    def _have(self, model, bits):
        if bits != NOISE_BITS:
            raise ValueError(f"the noise state exists for {NOISE_BITS} bits only, not {bits}")
        if bits not in self.noise:
            gptq = super()._have(model, bits)
            orig = self.env.get("original_state_cpu")
            orig = orig if orig is not None else self._original
            if orig is None:
                raise RuntimeError("no full-precision state to add the noise to (env['original_state_cpu'] missing)")
            tensors, report = noise_artifact({n: orig[n] for n in gptq}, gptq, self.seed)
            report["gptq_v1_sha256"] = artifact.artifact_sha256(gptq)
            report["bits"] = bits
            if self.out_dir is not None:
                Path(self.out_dir).mkdir(parents=True, exist_ok=True)
                (Path(self.out_dir) / "noise_manifest.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
            self.log("noise state built: seed", self.seed, "ratio range", report["ratio_min"], report["ratio_max"], "gptq-v1", report["gptq_v1_sha256"][:12], "noise", report["noise_artifact_sha256"][:12])
            self.noise[bits] = tensors
        return self.noise[bits]
