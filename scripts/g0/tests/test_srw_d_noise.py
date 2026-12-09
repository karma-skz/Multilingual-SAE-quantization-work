"""Experiment D (spec 9.4), Task 3: the norm-matched Gaussian weight-noise state (NOISE4) and its entry wrapper."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from gptq_ext import artifact  # noqa: E402
from srw import d_noise, d_run  # noqa: E402


def toy(seed=0):
    g = torch.Generator().manual_seed(seed)
    orig = {"blocks.0.attn.W_Q": torch.randn(4, 32, 8, generator=g).to(torch.bfloat16),
            "blocks.0.mlp.W_in": (0.02 * torch.randn(32, 64, generator=g)).to(torch.bfloat16),
            "blocks.1.mlp.W_out": (5.0 * torch.randn(64, 32, generator=g)).to(torch.bfloat16)}
    gptq = {n: (w.float() + 0.05 * w.float().std() * torch.randn(w.shape, generator=g)).to(torch.bfloat16) for n, w in orig.items()}
    return orig, gptq


class TestNoiseArtifact(unittest.TestCase):
    def test_norm_matched_per_matrix(self):
        orig, gptq = toy()
        tensors, rep = d_noise.noise_artifact(orig, gptq, seed=0)
        self.assertEqual(set(tensors), set(gptq))
        for n, t in tensors.items():
            self.assertEqual((t.dtype, t.shape), (orig[n].dtype, orig[n].shape))
            target = (gptq[n].float() - orig[n].float()).norm().item()
            realised = (t.float() - orig[n].float()).norm().item()
            self.assertTrue(0.98 <= realised / target <= 1.02, (n, realised / target))
            self.assertAlmostEqual(rep["per_matrix"][n]["ratio"], realised / target, places=5)
        self.assertEqual(rep["seed"], 0)
        self.assertGreaterEqual(rep["ratio_min"], 0.98); self.assertLessEqual(rep["ratio_max"], 1.02)
        self.assertEqual(rep["noise_artifact_sha256"], artifact.artifact_sha256(tensors))

    def test_deterministic_and_seed_dependent(self):
        orig, gptq = toy()
        a, ra = d_noise.noise_artifact(orig, gptq, seed=0)
        b, rb = d_noise.noise_artifact(orig, gptq, seed=0)
        c, rc = d_noise.noise_artifact(orig, gptq, seed=1)
        self.assertEqual(ra["noise_artifact_sha256"], rb["noise_artifact_sha256"])
        for n in a:
            self.assertTrue(torch.equal(a[n], b[n]))
        self.assertNotEqual(ra["noise_artifact_sha256"], rc["noise_artifact_sha256"])

    def test_matrices_get_independent_noise(self):
        w = torch.randn(16, 16, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
        g = (w.float() + 0.1).to(torch.bfloat16)
        t, _ = d_noise.noise_artifact({"a.W_Q": w, "b.W_Q": w.clone()}, {"a.W_Q": g, "b.W_Q": g.clone()}, seed=0)
        self.assertFalse(torch.equal(t["a.W_Q"], t["b.W_Q"]))

    def test_noise_is_not_the_gptq_change(self):
        g = torch.Generator().manual_seed(5)
        w = torch.randn(256, 256, generator=g).to(torch.bfloat16)
        q = (w.float() + 0.05 * torch.randn(256, 256, generator=g)).to(torch.bfloat16)
        t, _ = d_noise.noise_artifact({"x.W_in": w}, {"x.W_in": q}, seed=0)
        dn, dq = (t["x.W_in"].float() - w.float()).flatten(), (q.float() - w.float()).flatten()
        self.assertLess(abs(torch.nn.functional.cosine_similarity(dn, dq, dim=0).item()), 0.1)

    def test_norm_gate_raises_when_bf16_eats_the_noise(self):
        w = torch.full((64, 64), 1000.0).to(torch.bfloat16)          # bf16 spacing at 1000 is 4
        q = w.clone(); q[0, 0] = 1004.0                                # one-ulp GPTQ change: noise spread over 4096 entries rounds away
        with self.assertRaises(d_noise.NormGateError) as cm:
            d_noise.noise_artifact({"m.W_out": w}, {"m.W_out": q}, seed=0)
        self.assertIn("m.W_out", str(cm.exception))


class TestNoiseQuantizer(unittest.TestCase):
    def _make(self, out_dir, orig, gptq):
        env = {"quantize_rtn_per_output_channel_tl": lambda model, bits=8: None, "original_state_cpu": orig}
        q = d_noise.NoiseQuantizer(env, SimpleNamespace(weights="gptq"), lambda *m: None, out_dir, seed=0)

        def fake_build(model, bits, original=None):               # stands in for the GPTQ-v1 build (hash-checked in the real job)
            q.artifacts[bits] = gptq
        q._build = fake_build
        return q

    def test_quantizer_refuses_other_bits_and_writes_manifest(self):
        orig, gptq = toy()
        with tempfile.TemporaryDirectory() as d:
            q = self._make(d, orig, gptq)
            with self.assertRaises(ValueError):
                q._have(None, 6)
            t = q._have(None, 4)
            man = json.loads((Path(d) / "noise_manifest.json").read_text())
            self.assertEqual(man["gptq_v1_sha256"], artifact.artifact_sha256(gptq))
            self.assertEqual(man["noise_artifact_sha256"], artifact.artifact_sha256(t))
            self.assertEqual(man["seed"], 0)
            self.assertIs(q.artifacts[4], gptq)                     # the parent's cache stays GPTQ-v1
            self.assertIs(q._have(None, 4), t)                       # built once


class TestRunner(unittest.TestCase):
    def test_d_run_requires_noise_seed(self):
        base = ["--entry", "phase1_func_run:main", "--weights", "gptq", "--gptq-freeze", "f.json", "--calibration-freeze", "c.json", "--calibration-text", "d", "--", "--out", "o"]
        with self.assertRaises(SystemExit):
            d_run.main(base)

    def test_d_run_requires_gptq_freeze(self):
        argv = ["--entry", "phase1_func_run:main", "--weights", "gptq", "--noise-seed", "0", "--calibration-freeze", "c.json", "--calibration-text", "d", "--", "--out", "o"]
        with self.assertRaises(SystemExit):
            d_run.main(argv)


if __name__ == "__main__":
    unittest.main()
