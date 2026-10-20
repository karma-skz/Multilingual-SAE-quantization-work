"""End-to-end smoke test of the Phase-1 selectivity -> matched-survival chain
on a tiny random Gemma-2, a random JumpReLU SAE, a character-level fake
tokenizer and synthetic "FLORES" sentences (no downloads).

Checks wiring, not science: every selective feature is a unit, partners are
scored on the partner language's tokens, the streaming accumulators see the
requested token budget, and statistical_analysis.py re-derives the same
confirmatory p-values from the saved sidecar.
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

from src.sae_models import JumpReLUSAE  # noqa: E402

LANGS = ["eng_Latn", "rus_Cyrl", "yor_Latn", "khm_Khmr"]  # 2 high + 2 low, Latin + non-Latin


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CharTok:
    """One token per character; ids 3..127 (0 pad, 2 BOS)."""

    bos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(c) - 0x100) for c in text]

    def decode(self, ids):
        return "".join(chr(0x100 + i - 3) for i in ids)

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None):
        ids = [self.bos_token_id, *self.encode(text)]
        if truncation and max_length:
            ids = ids[:max_length]
        if return_tensors == "pt":
            t = torch.tensor([ids])
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids}


def fake_sentences(lang, split="dev"):
    """Each language draws mostly from its own slice of the alphabet."""
    i = LANGS.index(lang)
    rng = np.random.default_rng(100 * i + (split == "devtest"))
    own = np.arange(30 * i, 30 * i + 30)
    return ["".join(chr(0x100 + int(c)) for c in np.where(rng.random(n) < 0.8, rng.choice(own, n),
                                                           rng.integers(0, 125, n)))
            for n in rng.integers(20, 50, 120)]


def tiny_gemma():
    torch.manual_seed(0)
    cfg = transformers.Gemma2Config(num_hidden_layers=13, vocab_size=128, hidden_size=32, intermediate_size=64,
                                    num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                    max_position_embeddings=512, sliding_window=512)
    return transformers.Gemma2ForCausalLM(cfg).eval()


def random_sae(cfg=None, **_):
    torch.manual_seed(1)
    sae = JumpReLUSAE(32, 96)
    with torch.no_grad():
        sae.W_enc.normal_(0, 1)
        sae.W_dec.normal_(0, 0.1)
        sae.threshold.fill_(1.5)
    return sae


def patch(mod, monkeypatch, tmp_path, model):
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(mod, "load_model_and_tokenizer", lambda cfg: (model, CharTok()))
    monkeypatch.setattr(mod, "load_sae", random_sae)
    monkeypatch.setattr(mod, "load_sentences", fake_sentences)
    if hasattr(mod, "ensure_flores_dataset"):
        monkeypatch.setattr(mod, "ensure_flores_dataset", lambda: None)


def synthetic_selectivity(tmp_path, per_lang=4):
    langs = {}
    for i, l in enumerate(LANGS):
        ids = list(range(per_lang * i, per_lang * (i + 1)))
        langs[l] = {"tier": "high" if i < 2 else "low", "n_selective_features": per_lang,
                    "top5_selective_feature_ids": ids[:5], "selective_feature_ids": ids}
    path = tmp_path / "reports" / "sel.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"languages": langs}))
    return "reports/sel.json"


def test_survival_cli_end_to_end(tmp_path, monkeypatch):
    run = load_script("run_phase1_survival_quintile_matching")
    model = tiny_gemma()
    patch(run, monkeypatch, tmp_path, model)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    report = synthetic_selectivity(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run", "--report", report, "--bitwidths", "7,3", "--tokens", "400", "--chunk_len", "32",
        "--output", "reports/surv.json", "--device", "cpu", "--confirmatory_bitwidths", "7,3",
        "--h3_bitwidth", "3", "--n_perm", "100", "--min_pairs_per_lang", "1",
    ])
    run.main()

    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), f"weights not restored: {k}"
    out = json.loads((tmp_path / "reports" / "surv.json").read_text())
    assert out["design"] == "matched_pairs_v2"
    assert out["n_selective_listed"] == 16
    assert out["n_selective_units"] + out["n_selective_inactive_on_devtest"] == 16
    assert out["n_matched_pairs"] > 0
    # BOS dropped: exactly the chunked budget per language reaches the accumulators.
    assert set(out["tokens_per_lang"].values()) == {13 * 32}  # whole chunks: ceil(400 / 32)
    for bw in ("INT7", "INT3"):
        r = out["results_by_bitwidth"][bw]
        assert set(r["by_metric"]) == {"pearson_all", "pearson_active", "jaccard"}
        assert {"survived_pct", "degraded_pct", "damaged_pct"} <= set(r["by_metric"]["pearson_all"]["selective"])
        assert "full_pool" in r["logistic_regression"]["pearson_all"]
    assert [t["name"][:2] for t in out["confirmatory"]["tests"]][:2] == ["H1", "H2"]

    units = dict(np.load(tmp_path / out["units_npz"]))
    m = units["pair_univ_fid"] >= 0
    sel = set(units["pair_sel_fid"].tolist())
    assert not sel & set(units["pair_univ_fid"][m].tolist())
    assert len(np.unique(units["pair_univ_fid"][m])) == m.sum()
    assert units["eligible_univ"][units["pair_lang_idx"][m], units["pair_univ_fid"][m]].all()
    # Partners are scored on the partner language: their FP rate there is the matching covariate.
    assert (units["cov_rate"][units["pair_lang_idx"][m], units["pair_univ_fid"][m]] > 0.001).all()

    # statistical_analysis.py reproduces the confirmatory family from the sidecar.
    sa = load_script("statistical_analysis")
    monkeypatch.setattr(sa, "REPO_ROOT", tmp_path)
    res = sa.analyze_phase1_results("reports/surv.json")
    assert [t["p_value"] for t in res["confirmatory"]["tests"]] == \
           [t["p_value"] for t in out["confirmatory"]["tests"]]


def test_survival_rejects_top5_only_report_unless_allowed(tmp_path):
    run = load_script("run_phase1_survival_quintile_matching")
    sel = {"languages": {"eng_Latn": {"n_selective_features": 9, "top5_selective_feature_ids": [1, 2]}}}
    with pytest.raises(KeyError, match="selective_feature_ids"):
        run.load_selective_features(sel)
    assert run.load_selective_features(sel, allow_top5_fallback=True) == {1: "eng_Latn", 2: "eng_Latn"}


def test_selectivity_exports_full_ids_and_chains_into_survival(tmp_path, monkeypatch):
    sel_mod = load_script("run_phase1_selectivity_pipeline")
    model = tiny_gemma()
    patch(sel_mod, monkeypatch, tmp_path, model)
    summary = sel_mod.run_selectivity_pipeline(languages=LANGS, target_tokens_per_lang=300, chunk_len=32,
                                               device="cpu", output_file="reports/sel_full.json")
    ids = {l: v["selective_feature_ids"] for l, v in summary["languages"].items()}
    assert sum(map(len, ids.values())) == summary["total_selective_features"]
    for v in summary["languages"].values():
        assert v["top5_selective_feature_ids"] == v["selective_feature_ids"][:5]
    table = np.load(tmp_path / summary["feature_table_npz"])
    assert table["selectivity_S"].shape == (96,) and table["rate_by_lang"].shape == (4, 96)
    assert set(np.flatnonzero(table["is_selective"])) == {f for v in ids.values() for f in v}

    run = load_script("run_phase1_survival_quintile_matching")
    patch(run, monkeypatch, tmp_path, model)
    out = run.run_survival_pipeline("reports/sel_full.json", bitwidths=[4], tokens_per_lang=200, chunk_len=32,
                                    device="cpu", output_file="reports/surv_full.json", universal_max_s=2.0,
                                    confirmatory_bitwidths=(4,), h3_bitwidth=4, n_perm=50)
    assert out["n_selective_listed"] == summary["total_selective_features"]
    units = np.load(tmp_path / out["units_npz"])
    S = table["selectivity_S"]
    assert (S[np.nonzero(units["eligible_univ"])[1]] <= 2.0).all()
