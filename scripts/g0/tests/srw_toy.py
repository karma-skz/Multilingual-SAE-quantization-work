"""Toy fixtures for the SRW tests (not collected by pytest: the file name has no `test_` prefix).

ToyModel: a tiny causal model with two split points (`6` and `12`, mirroring the residual hooks blocks.5/blocks.11 .hook_resid_post of the real model at the level of "where the split is") and a `quantize` / `restore` pair that perturbs the weights in place,
so that FP and quantized passes can be built from the SAME object (as the real job does with `restore_model_work` / `quantize_...`). Causal mixing by cumulative means, so right padding cannot influence earlier positions.
ToySAE: JumpReLU SAE with decoder bias, d = 8, F = 32, with `threshold` (= theta) like `sae.threshold` in sae-lens.
make_batches_toy: corpus + `phase1_lib.make_batches` in the `mask` regime (BOS id 1 at position 0, never valid)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_lib as p1  # noqa: E402

V, D, F, BOS = 11, 8, 32, 1
SPLITS = (6, 12)


class ToySAE:
    """JumpReLU SAE with a decoder and a decoder bias (shapes small enough to check by hand). `threshold` is theta, as `sae.threshold` in sae-lens."""
    def __init__(self, d=D, F=F, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.W_enc = torch.randn(d, F, generator=g) * 0.5
        self.b_enc = torch.randn(F, generator=g) * 0.1
        self.threshold = torch.rand(F, generator=g) * 0.3
        self.W_dec = torch.randn(F, d, generator=g)
        self.b_dec = torch.randn(d, generator=g) * 0.1

    def pre(self, x):
        return x.float() @ self.W_enc + self.b_enc

    def encode(self, x):
        pre = self.pre(x)
        return pre * (pre > self.threshold)                    # exactly 0 or >= theta: a feature "at exactly theta" is NOT active (strict >), as in JumpReLU

    def decode(self, a):
        return a @ self.W_dec + self.b_dec


class ToyModel:
    """embed -> block A -> resid at split 6 -> block B -> resid at split 12 -> block C -> logits. `dtype` is the dtype of the residual rows handed between stages (bf16 like the real model on GPU, or float32)."""
    PARAMS = ("E", "MA", "MB", "MC", "U")

    def __init__(self, seed=0, dtype=torch.float32):
        g = torch.Generator().manual_seed(seed)
        self.dtype = dtype
        self.E = torch.randn(V, D, generator=g)
        self.MA = torch.randn(D, D, generator=g) * 0.3
        self.MB = torch.randn(D, D, generator=g) * 0.3
        self.MC = torch.randn(D, D, generator=g) * 0.3
        self.U = torch.randn(D, V, generator=g)
        self._orig = None

    @staticmethod
    def _cmean(x):
        return x.cumsum(1) / torch.arange(1, x.shape[1] + 1, dtype=x.dtype)[None, :, None]

    def _blk(self, resid, M, scale=1.0):
        r = resid.float()
        return (torch.tanh(self._cmean(r) @ M + r) * scale).to(self.dtype)

    def lower_at(self, L):
        if L not in SPLITS:
            raise ValueError(f"toy splits are {SPLITS}, not {L}")

        def lower(tokens):
            x = self._blk(self.E[tokens], self.MA, 3)
            return x if L == 6 else self._blk(x, self.MB, 3)
        return lower

    def upper_at(self, L):
        if L not in SPLITS:
            raise ValueError(f"toy splits are {SPLITS}, not {L}")

        def upper(resid):
            r = resid if L == 12 else self._blk(resid, self.MB, 3)
            return self._blk(r, self.MC, 1.0).float() @ self.U
        return upper

    def full(self, tokens):
        return self.upper_at(12)(self.lower_at(12)(tokens))

    # ---- the weight states (a stand-in for restore_model_work / quantize_...)
    def state_dict(self):
        return {k: getattr(self, k).clone() for k in self.PARAMS}

    def restore(self):
        if self._orig is not None:
            for k, v in self._orig.items():
                setattr(self, k, v.clone())

    def quantize(self, scale=0.05, seed=123, keys=("MA", "MB", "MC", "E")):
        """In-place weight perturbation (deterministic): the toy 'quantized' state. Always starts from the original weights. `keys`: which weights are perturbed (E, MA, MB = below the layer-12 split; MC = above)."""
        if self._orig is None:
            self._orig = self.state_dict()
        self.restore()
        g = torch.Generator().manual_seed(seed)
        for k in keys:
            w = getattr(self, k)
            setattr(self, k, w + scale * torch.randn(w.shape, generator=g))


def toy_corpus(seed=0, sizes=(5, 4, 6), lo=2, hi=9):
    g = torch.Generator().manual_seed(seed)
    data = {}
    for l, n in enumerate(sizes):
        data[l] = [torch.randint(2, V, (int(torch.randint(lo, hi, (1,), generator=g)),), generator=g).tolist() for _ in range(n)]
    return data


def make_batches_toy(seed=0, sizes=(5, 4, 6), batch_size=3, max_tokens=None):
    data = toy_corpus(seed, sizes)
    batches = p1.make_batches(data, BOS, "mask", 0, 256, batch_size=batch_size, max_tokens=max_tokens)
    return data, batches, {l: len(v) for l, v in data.items()}
