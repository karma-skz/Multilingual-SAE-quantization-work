"""Tests for scripts/run_feature_restoration_patching.py on tiny, randomly
initialised Gemma-2 models and synthetic SAEs (no downloads).

The headline check is exactness: when layer 12 is the last block the
compressed model touches and the SAE reconstructs perfectly, restoring
S = all features puts the FP residual back at every scored position, so it
must recover exactly 100% of the cross-entropy gap. In float64 any
off-by-one in the position alignment or the BOS handling breaks this.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.pipeline import make_capture  # noqa: E402
from src.rtn_quant import quantized_model  # noqa: E402
from src.sae_models import JumpReLUSAE  # noqa: E402

D_MODEL = 32


def load_script():
    spec = importlib.util.spec_from_file_location("restore", REPO / "scripts" / "run_feature_restoration_patching.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeTok:
    bos_token_id = 2

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(ch) * 7) % 125 for ch in text]}


def fake_sentences(code, split):
    rng = np.random.default_rng(zlib.crc32(f"{code}/{split}".encode()))
    alphabet = list("abcdefghij klmnopqrst") if code.startswith("eng") else list("uvwxyz0123 456789")
    return ["".join(rng.choice(alphabet, size=40)) for _ in range(60)]


def tiny_gemma(n_layers, dtype=torch.float64):
    torch.manual_seed(0)
    cfg = transformers.Gemma2Config(vocab_size=128, hidden_size=D_MODEL, intermediate_size=64, num_attention_heads=2,
                                    num_key_value_heads=1, head_dim=16, max_position_embeddings=4096,
                                    num_hidden_layers=n_layers, sliding_window=4096)
    return transformers.Gemma2ForCausalLM(cfg).to(dtype).eval()


def perfect_sae():
    """JumpReLU SAE with f = [relu(x), relu(-x)], decode(f) = x exactly."""
    sae = JumpReLUSAE(D_MODEL, 2 * D_MODEL)
    eye = torch.eye(D_MODEL)
    with torch.no_grad():
        sae.W_enc.copy_(torch.cat([eye, -eye], 1))
        sae.W_dec.copy_(torch.cat([eye, -eye], 0))
    return sae


def random_sae():
    torch.manual_seed(1)
    sae = JumpReLUSAE(D_MODEL, 64)
    with torch.no_grad():
        sae.W_enc.normal_(0, 1)
        sae.W_dec.normal_(0, 0.1)
        sae.threshold.fill_(1.0)
    return sae


def run_main(script, tmp_path, monkeypatch, model, sae, extra):
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(script, "load_model_and_tokenizer", lambda cfg: (model, FakeTok()))
    monkeypatch.setattr(script, "load_sentences", fake_sentences)
    rng = np.random.default_rng(0)
    monkeypatch.setattr(script, "load_wikitext_token_stream", lambda tok, split, n: rng.integers(3, 128, n).tolist())
    monkeypatch.setattr(script.JumpReLUSAE, "from_gemma_scope", classmethod(lambda cls, **kw: sae))
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(sys, "argv", [
        "run", "--languages", "eng_Latn,hin_Deva", "--tokens_per_lang", "256", "--seq_len", "64",
        "--wikitext_tokens", "256", "--wikitext_offset", "512", "--recompute_tokens", "512",
        "--tag_tokens", "300", "--n_random_seeds", "2", "--n_boot", "200", "--active_rate", "0.0",
        "--model_dtype", "float64", "--tag", "t", *extra,
    ])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    n_hooks = len(model.model.layers[12]._forward_hooks)
    script.main()
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), f"weights not restored: {k}"
    assert len(model.model.layers[12]._forward_hooks) == n_hooks, "restoration hook left attached"
    return json.loads((tmp_path / "reports" / "restoration_patching_t.json").read_text())


def test_all_features_recovers_exactly_100pct(tmp_path, monkeypatch):
    """13 blocks: layers[12] is the last block, so (perfect SAE) S = all
    features restores the FP residual at every scored position."""
    script = load_script()
    out = run_main(script, tmp_path, monkeypatch, tiny_gemma(13), perfect_sae(),
                   ["--bits", "4", "--sae_dtype", "float64"])
    res = out["results"]
    assert set(res) == {"eng_Latn", "hin_Deva", "wikitext2", "flores_pooled", "tier_high", "tier_mid"}
    for name, r in res.items():
        assert r["delta_ce"] != 0, name  # sign is arbitrary for a random model
        conds = r["conditions"]
        assert conds["all_features"]["recovery"] == pytest.approx(1.0, abs=1e-6), name
        assert conds["full_resid"]["recovery"] == pytest.approx(1.0, abs=1e-6), name
        for c in ("nonsurvived", "random_matched"):
            assert np.isfinite(conds[c]["recovery"]), (name, c)
            lo, hi = conds[c]["ci95"]
            assert lo <= hi
        assert "nonsurvived_minus_random_matched" in r
    for lang in ("eng_Latn", "hin_Deva"):
        assert "selective" in res[lang]["conditions"] and "selective_random" in res[lang]["conditions"]

    fs = out["feature_sets"]
    assert fs["n_nonsurvived"] > 0
    z = np.load(tmp_path / "reports" / "per_feature" / "restoration_t.npz")
    ns = z["set__nonsurvived"]
    for k in range(2):
        rs = z[f"set__random_matched_s{k}"]
        assert len(rs) == len(ns) == len(np.unique(rs))
        if fs["control_pool"] == "survived":
            assert not np.intersect1d(rs, ns).size
    energy = z["damage_energy"]
    assert energy.shape == (2 * D_MODEL,) and (energy >= 0).all() and energy[ns].sum() > 0
    assert fs["damage_matched"]["control_pool"] == "all_active"
    assert 0 < fs["damage_energy"]["nonsurvived_share_of_active"] <= 1
    for k in range(2):
        ds = z[f"set__damage_matched_s{k}"]
        assert len(ds) == len(ns) == len(np.unique(ds))
        assert fs["damage_matched"][f"s{k}"]["overlap_with_nonsurvived"] == np.intersect1d(ds, ns).size
    for name, r in res.items():
        dm = r["conditions"]["damage_matched"]
        assert np.isfinite(dm["recovery"]) and len(dm["per_seed"]) == 2, name
        assert "nonsurvived_minus_damage_matched" in r, name
    assert z["nll__eng_Latn__int"].shape == (4,)  # 256 tokens / 64

    spec = importlib.util.spec_from_file_location("gmr", REPO / "scripts" / "generate_master_results.py")
    gmr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gmr)
    tables = gmr._restoration_tables("t", out)
    assert set(tables) == {"tab_restoration_t.tex", "tab_restoration_t_languages.tex"}
    main_tab = tables["tab_restoration_t.tex"]
    assert "WikiText-2" in main_tab and "FLORES (all)" in main_tab and "Low-res." not in main_tab
    assert r"100.0 {\scriptsize[100, 100]}" in main_tab  # all_features / full_resid
    assert "Dmg.-matched" in main_tab and r"Non-surv.\ $-$ dmg.-matched" in main_tab
    header = next(l for l in main_tab.splitlines() if l.startswith("Text"))
    wiki_row = next(l for l in main_tab.splitlines() if l.startswith("WikiText-2"))
    assert header.count("&") == wiki_row.count("&") == len(gmr.RESTORE_COLS) + 1
    assert "English (high)" in tables["tab_restoration_t_languages.tex"]


def test_upto_layer_scope_full_resid_is_exact(tmp_path, monkeypatch):
    """21 blocks, only 0..12 quantized: replacing the whole layer-12
    residual (incl. BOS) must recover exactly 100%; the feature patch with a
    lossy random SAE cannot, but must stay finite."""
    script = load_script()
    out = run_main(script, tmp_path, monkeypatch, tiny_gemma(21), random_sae(),
                   ["--bits", "4", "--quant_scope", "upto_layer", "--sae_dtype", "float64", "--no_selective"])
    assert out["n_quantized_modules"] == 13 * 7
    for name, r in out["results"].items():
        assert r["conditions"]["full_resid"]["recovery"] == pytest.approx(1.0, abs=1e-6), name
        assert np.isfinite(r["conditions"]["all_features"]["recovery"]), name
        assert "selective" not in r["conditions"]


def test_hook_patches_only_selected_features_then_detaches():
    script = load_script()
    model = tiny_gemma(21, torch.float32)
    sae = random_sae()
    patcher = script.Patcher(model, 12, sae, torch.float32)
    ids = list(range(3, 40))
    cap = make_capture(model, 12)  # registered first; sees the unpatched output
    with patcher.attached():
        script.forward(model, ids, 2, "cpu", with_loss=False)
        f_fp = sae.encode(patcher.captured[0, 1:])
        with quantized_model(model, 4):
            script.forward(model, ids, 2, "cpu", with_loss=False)
            r_q = cap.activation[0].clone()
            S = torch.tensor([1, 5, 17, 40])
            patcher.mode, patcher.S, patcher.f_fp = "features", S, f_fp
            post = make_capture(model, 12)  # registered after the patcher; sees the patched output
            nll_patched = script.forward(model, ids, 2, "cpu", with_loss=True)
            patched = post.activation[0].clone()
            patcher.S = torch.tensor([], dtype=torch.long)
            nll_empty = script.forward(model, ids, 2, "cpu", with_loss=True)
            empty = post.activation[0].clone()
            patcher.mode = None
            nll_q = script.forward(model, ids, 2, "cpu", with_loss=True)
            post.remove()
    cap.remove()
    assert len(model.model.layers[12]._forward_hooks) == 0
    f_q = sae.encode(r_q[1:])
    want = r_q[1:] + (f_fp[:, S] - f_q[:, S]) @ sae.W_dec[S]
    torch.testing.assert_close(patched[1:], want)
    assert torch.equal(patched[0], r_q[0])  # BOS untouched
    assert torch.equal(empty, r_q) and nll_empty == nll_q  # empty S is an exact no-op
    assert nll_patched != nll_q


def test_matched_random_set_is_disjoint_equal_size_and_matched():
    script = load_script()
    rng = np.random.default_rng(0)
    n = 2000
    rate = 10 ** rng.uniform(-4, -1, n)
    peak = 10 ** rng.uniform(0, 2, n)
    target = np.flatnonzero(rate < 1e-3)[:100]
    pool = np.setdiff1d(np.arange(n), target)
    ids, q = script.matched_random_set(target, pool, rate, peak, np.random.default_rng(1))
    assert len(ids) == len(target) == len(np.unique(ids))
    assert not np.intersect1d(ids, target).size
    assert np.median(np.log10(rate[ids])) == pytest.approx(np.median(np.log10(rate[target])), abs=0.3)
    assert q["median_abs_dlog10_rate"] < 0.3
    ids2, _ = script.matched_random_set(target, pool, rate, peak, np.random.default_rng(2))
    assert not np.array_equal(ids, ids2)
    with pytest.raises(ValueError):
        script.matched_random_set(target, pool[:50], rate, peak, rng)


def test_damage_energy_is_the_energy_of_each_features_patch():
    """recompute_damage's energy[j] must equal sum_t ||patched_t - r_q,t||^2
    when the hook restores S = {j} alone on the same windows."""
    from types import SimpleNamespace

    from src.data_utils import make_windows

    script = load_script()
    model = tiny_gemma(21)
    sae = random_sae().double()
    patcher = script.Patcher(model, 12, sae, torch.float64)
    windows = make_windows(np.random.default_rng(0).integers(3, 128, 96).tolist(), "chunked", 32)
    args = SimpleNamespace(bits=4, granularity="per_output_channel", quant_scope="all", layer=12, active_rate=0.0)
    with patcher.attached():
        dmg = script.recompute_damage(model, patcher, windows, 2, "cpu", args)
        fp = list(script.encode_windows(model, patcher, windows, 2, "cpu"))  # float32, as in the energy
        energy = dmg["damage_energy"]
        assert energy.shape == (64,) and (energy >= 0).all()
        js = [int(j) for j in np.argsort(energy)[-3:]] + [int(np.argmin(energy))]
        post = make_capture(model, 12)  # registered after the patcher; sees the patched output
        with quantized_model(model, 4):
            r_q = []
            for w in windows:
                script.forward(model, w.input_ids, 2, "cpu", with_loss=False)
                r_q.append(post.activation[0, 1:].clone())
            patcher.mode = "features"
            for j in js:
                patcher.S = torch.tensor([j])
                got = 0.0
                for wi, w in enumerate(windows):
                    patcher.f_fp = fp[wi].double()
                    script.forward(model, w.input_ids, 2, "cpu", with_loss=False)
                    got += float(((post.activation[0, 1:] - r_q[wi]) ** 2).sum())
                # rel 1e-5: encode_windows rounds features to float32, the hook does not
                assert got == pytest.approx(energy[j], rel=1e-5, abs=1e-9), j
            patcher.mode = None
        post.remove()
    assert energy[js[:3]].min() > 0


def test_damage_matched_random_set_matches_energy_and_may_draw_target():
    script = load_script()
    rng = np.random.default_rng(0)
    n = 3000
    rate = 10 ** rng.uniform(-4, -1, n)
    energy = 10 ** rng.normal(0, 1.5, n)
    energy[rng.choice(n, 20, replace=False)] = 0.0  # floored, must not produce -inf
    target = np.flatnonzero(energy > 10)[:150]  # high-damage features
    pool = np.arange(n)  # all active, target included
    ids, q = script.damage_matched_random_set(target, pool, energy, rate, np.random.default_rng(1))
    assert len(ids) == len(target) == len(np.unique(ids))
    assert np.median(np.log10(energy[ids])) == pytest.approx(np.median(np.log10(energy[target])), abs=0.3)
    assert q["median_abs_dlog10_energy"] < 0.3 and q["median_abs_dlog10_rate"] < 0.5
    assert 0.3 < q["energy_ratio_control_to_target"] < 3
    # The rate/peak control from the complement is far less damaged.
    rm, _ = script.matched_random_set(target, np.setdiff1d(pool, target), rate, energy * 0 + 1, np.random.default_rng(1))
    assert np.median(np.log10(energy[rm])) < np.median(np.log10(energy[target])) - 1
    # Drawing from all features, part of the target is drawn back.
    assert 0 < np.intersect1d(ids, target).size < len(target)
    ids2, _ = script.damage_matched_random_set(target, pool, energy, rate, np.random.default_rng(2))
    assert not np.array_equal(ids, ids2)
    empty, qe = script.damage_matched_random_set(np.array([], dtype=np.int64), pool, energy, rate, rng)
    assert len(empty) == 0 and qe == {"n": 0}
    with pytest.raises(ValueError):
        script.damage_matched_random_set(target, pool[:50], energy, rate, rng)


def test_recovery_statistics():
    script = load_script()
    rng = np.random.default_rng(0)
    fp = rng.uniform(100, 110, 40)
    q = fp + rng.uniform(1, 3, 40)
    idx = script.boot_indices(np.repeat([0, 1], 20), 500, rng)
    assert script.recovery(fp, q, fp, idx)["recovery"] == pytest.approx(1.0)
    assert script.recovery(fp, q, q, idx)["recovery"] == pytest.approx(0.0)
    half = script.recovery(fp, q, (fp + q) / 2, idx)
    assert half["recovery"] == pytest.approx(0.5) and half["ci95"][0] == pytest.approx(0.5)
    d = script.difference(fp, q, fp, np.stack([q, q]), idx)
    assert d["diff"] == pytest.approx(1.0) and d["p_one_sided"] == 0.0
    assert (idx[:, :20] < 20).all() and (idx[:, 20:] >= 20).all()  # stratified
