"""End-to-end smoke test of scripts/run_phase0_formal_replication.py on tiny,
randomly initialised Gemma-2 / Llama models and random SAEs (no downloads).

Checks wiring, not science: hooks fire at the right site, sliding/chunked
windows run with logits_to_keep, every condition produces finite metrics,
and the FP-vs-FP rerun after the full sweep is exactly r == 1 (no weight
leakage from the CPU-staged RTN / pruning contexts).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.sae_models import JumpReLUSAE, TopKSAE  # noqa: E402


def load_runner():
    spec = importlib.util.spec_from_file_location("runner", REPO / "scripts" / "run_phase0_formal_replication.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeTok:
    bos_token_id = 2


def tiny_model(kind):
    torch.manual_seed(0)
    common = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=16, max_position_embeddings=4096)
    if kind == "gemma-2-2b":
        cfg = transformers.Gemma2Config(num_hidden_layers=21, sliding_window=4096, **common)
        m = transformers.Gemma2ForCausalLM(cfg)
    else:
        cfg = transformers.LlamaConfig(num_hidden_layers=14, **common)
        m = transformers.LlamaForCausalLM(cfg)
    return m.eval()


def random_jumprelu(**_):
    torch.manual_seed(1)
    sae = JumpReLUSAE(32, 64)
    with torch.no_grad():
        sae.W_enc.normal_(0, 1)
        sae.W_dec.normal_(0, 0.1)
        sae.threshold.fill_(1.0)
    return sae


def random_topk(*_a, **_k):
    torch.manual_seed(2)
    sae = TopKSAE(32, 64, k=4)
    with torch.no_grad():
        sae.W_enc.normal_(0, 1)
    sae.cfg = {"hook_name": "blocks.12.hook_resid_pre"}
    return sae


@pytest.mark.parametrize("model_name,extra", [
    ("gemma-2-2b", ["--layers", "3,12,20", "--topk_gate_k", "8"]),
    ("llama-3.2-1b", []),
])
def test_runner_end_to_end(tmp_path, monkeypatch, model_name, extra):
    run = load_runner()
    model = tiny_model(model_name)
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run, "load_model_and_tokenizer", lambda cfg: (model, FakeTok()))
    rng = np.random.default_rng(0)
    monkeypatch.setattr(run, "load_wikitext_token_stream",
                        lambda tok, split, n: rng.integers(3, 128, n).tolist())
    monkeypatch.setattr(run.JumpReLUSAE, "from_gemma_scope", classmethod(lambda cls, **kw: random_jumprelu()))
    monkeypatch.setattr(run.TopKSAE, "from_pretrained", classmethod(random_topk))
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(sys, "argv", [
        "run", "--model", model_name, "--target_tokens", "700", "--window", "256", "--stride", "64",
        "--chunk_len", "128", "--bits", "8,4", "--granularities", "per_output_channel,per_input_channel",
        "--wanda", "0.5", "--magnitude", "0.3", "--wanda_calib_seqs", "2", "--wanda_calib_len", "32",
        "--budget_checkpoints", "200", "--active_rate", "0.0", *extra,
    ])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    run.main()

    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), f"weights not restored: {k}"
    out = json.loads((tmp_path / "reports" / f"phase0_formal_replication_{model_name}.json").read_text())
    for mode in ("sliding", "chunked"):
        res = out["results"][mode]
        assert res["fp_ppl"] and np.isfinite(res["fp_ppl"])
        conds = res["conditions"]
        assert set(conds) == {"RTN_INT8", "RTN_INT4", "RTN_INT8_per_input_channel", "RTN_INT4_per_input_channel",
                              "Wanda_50", "Magnitude_30", "FP_null_after_sweep"}
        for ro, s in conds["FP_null_after_sweep"]["readouts"].items():
            assert s["n_tokens"] == 700
            assert s["pearson_all"]["survived_pct"] == 100.0, ro
            assert s["jaccard"]["median"] == 1.0, ro
        assert conds["FP_null_after_sweep"]["delta_ppl_pct"] == 0.0
        assert "200" in conds["RTN_INT4"]["readouts"][next(iter(out["readouts"]))]["token_budget_sweep"]
        assert res["rtn_vs_pruning_overlap"]
        for ro, rs in res["fp_sae_reconstruction"].items():
            assert rs["n_tokens"] == 700 and np.isfinite(rs["fvu"]) and rs["mean_l0"] > 0, ro
    if model_name == "gemma-2-2b":
        assert set(out["readouts"]) == {"L3_jumprelu", "L12_jumprelu", "L12_topk8_gate", "L20_jumprelu"}
        assert "duan_2026_reference" in out["results"]["sliding"]["conditions"]["RTN_INT8"]
    npz = np.load(next((tmp_path / "reports" / "per_feature").glob("*.npz")))
    assert "RTN_INT4__pearson_active" in npz.files and "peak_act_fp" in npz.files


def test_skip_ppl_early_exit_gives_identical_features(tmp_path, monkeypatch):
    """--skip_ppl stops the forward after the read-out layer; features must
    be unchanged (only the loss is dropped)."""
    run = load_runner()
    model = tiny_model("llama-3.2-1b")
    sae = random_topk()
    readouts = [{"name": "L12", "layer": 12, "site": "pre", "sae": sae, "d_sae": 64}]
    win = run.make_windows(list(range(3, 100)), "chunked", 64)[0]
    full = run.Forwarder(model, readouts, 2, "cpu", True, torch.float32)
    f1, nll, n = full(win)
    full.close()
    fast = run.Forwarder(model, readouts, 2, "cpu", False, torch.float32)
    f2, _, _ = fast(win)
    fast.close()
    assert n == 64 and nll > 0
    torch.testing.assert_close(f1["L12"], f2["L12"])
