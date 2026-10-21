"""Phase-0 formal replication of Duan (2026), plus the final-submission
extensions, on one shared FP baseline.

Everything below is compared against the *same* FP SAE activations on the
*same* token positions, so survival rates, PPL deltas and cross-method
overlaps are directly comparable:

  * RTN INT8..INT4 (Duan 2026 Eq. 2), optionally at several quantization
    granularities (the leading explanation for our mid-submission gap to
    Duan's bands -- see reports/final_audit.md).
  * Wanda / magnitude pruning at fixed sparsities (Task 4).
  * Multiple read-outs per forward pass: several Gemma Scope layers
    (e.g. 3/12/20) and a TopK-gate view of the layer-12 JumpReLU encoder.
  * Llama-3.2-1B + FaithfulSAE TopK (k=48) at blocks.12.hook_resid_pre.

Per feature we report Duan's all-token Pearson c_j (the only metric whose
rates are comparable to Duan's Table 1), active-conditioned Pearson and
firing-set Jaccard. Token-budget checkpoints within the run test directly
whether the budget moves survival.

Example (gnode004):
  python scripts/run_phase0_formal_replication.py --model gemma-2-2b \
      --target_tokens 50000 --context_modes sliding,chunked --wanda 0.4,0.5

Outputs:
  reports/phase0_formal_replication_<tag>.json       summary
  reports/per_feature/phase0_<tag>_<mode>_<readout>.npz   per-feature arrays
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

# Prevent CUDA allocator fragmentation on constrained GPUs (e.g. 11GB RTX 2080 Ti)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src.data_utils import load_wikitext_token_stream, make_windows
from src.feature_stats import SurvivalAccumulator, metrics_from_state
from src.pipeline import ModelConfig, load_model_and_tokenizer, make_capture
from src.pruning import pruned_model
from src.rtn_quant import quantized_model
from src.sae_models import JumpReLUSAE, TopKGateView, TopKSAE
from src.survival import nonsurvived_set_overlap, survival_summary

# Duan (2026) Table 1, Gemma-2-2B layer 12, survived % (c_j > 0.9).
DUAN_GEMMA_SURVIVED = {8: 99.090, 7: 81.257, 6: 51.302, 5: 27.716, 4: 12.402}

MODELS = {
    "gemma-2-2b": {"model_id": "unsloth/gemma-2-2b", "attn": "eager", "site": "post", "default_layers": [12]},
    "llama-3.2-1b": {"model_id": "unsloth/Llama-3.2-1B", "attn": None, "site": "pre", "default_layers": [12]},
}
# Gemma Scope 16k residual SAEs: per layer, the released L0 closest to ~100.
GEMMA_SCOPE_L0 = {3: "average_l0_59", 12: "average_l0_82", 20: "average_l0_71"}


def parse_list(s: str, typ=str) -> list:
    return [typ(x) for x in s.split(",") if x.strip()] if s else []


def build_readouts(args, device) -> list[dict]:
    """Each read-out = one SAE applied at one residual site."""
    spec = MODELS[args.model]
    sae_dtype = getattr(torch, args.sae_dtype)
    readouts = []
    layers = args.layers or spec["default_layers"]
    if args.model == "gemma-2-2b":
        for layer in layers:
            l0 = GEMMA_SCOPE_L0.get(layer)
            if l0 is None:
                raise ValueError(f"no default Gemma Scope L0 for layer {layer}; add it to GEMMA_SCOPE_L0")
            sae = JumpReLUSAE.from_gemma_scope(layer=layer, l0=l0, cache_dir="data/hf_cache")
            sae = sae.to(device, sae_dtype)
            readouts.append({"name": f"L{layer}_jumprelu", "layer": layer, "site": "post", "sae": sae,
                             "sae_desc": f"google/gemma-scope-2b-pt-res layer_{layer}/width_16k/{l0}"})
            if args.topk_gate_k and layer == 12:
                readouts.append({"name": f"L{layer}_topk{args.topk_gate_k}_gate", "layer": layer, "site": "post",
                                 "sae": TopKGateView(sae, args.topk_gate_k),
                                 "sae_desc": f"gemma-scope layer_{layer} encoder, TopK(k={args.topk_gate_k}) gate"})
    else:
        if layers != [12]:
            raise ValueError("the released Llama-3.2-1B SAE is at blocks.12 only")
        sae = TopKSAE.from_pretrained(args.llama_sae_repo, args.llama_sae_id, cache_dir="data/hf_cache")
        if sae.cfg["hook_name"] != "blocks.12.hook_resid_pre":
            raise ValueError(f"unexpected SAE hook {sae.cfg['hook_name']}")
        readouts.append({"name": "L12_topk48", "layer": 12, "site": "pre", "sae": sae.to(device, sae_dtype),
                         "sae_desc": f"{args.llama_sae_repo}/{args.llama_sae_id}"})
    for r in readouts:
        inner = r["sae"].sae if isinstance(r["sae"], TopKGateView) else r["sae"]
        r["d_sae"] = inner.W_enc.shape[1]
    return readouts


class Forwarder:
    """Runs windows through the model, returning SAE features at scored
    positions for every read-out plus (optionally) the summed next-token NLL."""

    class _Stop(Exception):
        pass

    def __init__(self, model, readouts, bos_id, device, compute_loss: bool, sae_dtype):
        self.model, self.readouts, self.bos_id, self.device = model, readouts, bos_id, device
        self.compute_loss, self.sae_dtype = compute_loss, sae_dtype
        self.recon = None  # set to {} to accumulate SAE reconstruction stats
        self.captures = {}
        for r in readouts:
            key = (r["layer"], r["site"])
            if key not in self.captures:
                self.captures[key] = make_capture(model, r["layer"], r["site"])
        # Features only: skip every block after the deepest read-out. The hook
        # is attached per call so Wanda calibration passes are unaffected.
        # (A resid_pre capture is a pre-hook on block `layer`, so that block
        # must still be entered; stopping after it costs one extra block.)
        self.deepest = max(r["layer"] for r in readouts)

    def _raise(self, *_):
        raise Forwarder._Stop

    @torch.no_grad()
    def __call__(self, win):
        offset = 1 if self.bos_id is not None else 0
        ids = ([self.bos_id] if offset else []) + win.input_ids
        T = len(ids)
        first = offset + win.score_start  # first scored position
        x = torch.tensor([ids], device=self.device)
        nll, n_pred = 0.0, 0
        if self.compute_loss:
            p_min = max(first, 1)  # position 0 has no prediction
            k = T - p_min + 1
            logits = self.model(input_ids=x, logits_to_keep=k).logits[0, :-1]
            targets = x[0, p_min:]
            nll = float(torch.nn.functional.cross_entropy(logits, targets, reduction="sum"))
            n_pred = int(targets.numel())
            del logits
        else:
            handle = self.model.model.layers[self.deepest].register_forward_hook(self._raise)
            try:
                self.model(input_ids=x)
            except Forwarder._Stop:
                pass
            finally:
                handle.remove()
        feats = {}
        for r in self.readouts:
            resid = self.captures[(r["layer"], r["site"])].activation[0, first:].to(self.sae_dtype)
            f = r["sae"].encode(resid)
            feats[r["name"]] = f.float()
            if self.recon is not None and hasattr(r["sae"], "decode"):
                x = resid.double()
                st = self.recon.setdefault(r["name"], {"sse": 0.0, "sx": 0, "sxx": 0.0, "n": 0, "l0": 0})
                st["sse"] += float(((r["sae"].decode(f).double() - x) ** 2).sum())
                st["sx"] = st["sx"] + x.sum(0)
                st["sxx"] += float((x ** 2).sum())
                st["n"] += x.shape[0]
                st["l0"] += int((f > 0).sum())
        for cap in self.captures.values():
            cap.activation = None
        return feats, nll, n_pred

    def recon_summary(self) -> dict:
        """Fraction of variance unexplained + mean L0 per read-out on the FP
        pass: a wrong hook site or b_dec convention shows up as FVU near or
        above 1 and an L0 far from the SAE's nominal value."""
        out = {}
        for name, st in (self.recon or {}).items():
            n = st["n"]
            total_var = st["sxx"] - float((st["sx"] ** 2).sum()) / n
            out[name] = {"fvu": round(st["sse"] / total_var, 4), "mean_l0": round(st["l0"] / n, 2), "n_tokens": n}
        return out

    def close(self):
        for c in self.captures.values():
            c.remove()


def condition_list(args) -> list[dict]:
    conds = []
    for gran in args.granularities:
        for b in args.bits:
            suffix = "" if gran == "per_output_channel" else f"_{gran}"
            conds.append({"name": f"RTN_INT{b}{suffix}", "kind": "rtn", "bits": b, "granularity": gran})
    for s in args.wanda:
        conds.append({"name": f"Wanda_{int(round(s * 100))}", "kind": "wanda", "sparsity": s})
    for s in args.magnitude:
        conds.append({"name": f"Magnitude_{int(round(s * 100))}", "kind": "magnitude", "sparsity": s})
    # Last on purpose: an FP-vs-FP rerun after every compressed condition
    # verifies the CPU-staged restore leaked nothing (expect r == 1 exactly).
    conds.append({"name": "FP_null_after_sweep", "kind": "fp"})
    return conds


@contextmanager
def apply_condition(model, cond, calib_batches, sequential_wanda):
    if cond["kind"] == "rtn":
        with quantized_model(model, cond["bits"], cond["granularity"]) as names:
            yield {"n_modules": len(names)}
    elif cond["kind"] in ("wanda", "magnitude"):
        with pruned_model(model, cond["sparsity"], cond["kind"], calib_batches, sequential_wanda) as info:
            yield info
    else:
        with nullcontext():
            yield {}


def summarize(st: dict, active_rate: float) -> dict:
    m = metrics_from_state(st, active_rate)
    act = m["active"]
    out = {
        "n_tokens": int(st["n_tokens"]),
        "n_active_features": int(act.sum()),
        "pearson_all": survival_summary(m["pearson_all"][act]),
        "pearson_active": survival_summary(m["pearson_active"][act]),
        "jaccard": survival_summary(m["jaccard"][act]),
    }
    r = m["pearson_all"][act]
    ok = ~np.isnan(r)
    if ok.sum() > 2:
        from scipy import stats
        out["spearman_r_vs_log_peak"] = round(float(stats.spearmanr(r[ok], np.log(m["peak_act_fp"][act][ok] + 1e-6)).statistic), 4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(MODELS), default="gemma-2-2b")
    ap.add_argument("--layers", type=lambda s: parse_list(s, int), default=None,
                    help="comma list; gemma supports 3,12,20 (default 12)")
    ap.add_argument("--target_tokens", type=int, default=50_000)
    ap.add_argument("--corpus_split", default="test", help='wikitext-2 split(s), e.g. "test" or "test+train"')
    ap.add_argument("--context_modes", type=parse_list, default=["sliding", "chunked"])
    ap.add_argument("--window", type=int, default=2048, help="sliding-window length W")
    ap.add_argument("--stride", type=int, default=512, help="sliding-window stride S")
    ap.add_argument("--chunk_len", type=int, default=256, help="chunked-mode block length L (Duan: 256 for Gemma)")
    ap.add_argument("--bits", type=lambda s: parse_list(s, int), default=[8, 7, 6, 5, 4])
    ap.add_argument("--granularities", type=parse_list, default=["per_output_channel"],
                    help="add per_input_channel / per_tensor / per_group to test the Duan-gap hypothesis")
    ap.add_argument("--wanda", type=lambda s: parse_list(s, float), default=[0.4, 0.5])
    ap.add_argument("--magnitude", type=lambda s: parse_list(s, float), default=[],
                    help="magnitude-pruning sparsities (Duan's baseline matched INT6 at ~0.16)")
    ap.add_argument("--wanda_calib_split", default="validation")
    ap.add_argument("--wanda_calib_seqs", type=int, default=64)
    ap.add_argument("--wanda_calib_len", type=int, default=512)
    ap.add_argument("--wanda_one_shot", action="store_true", help="calibrate all layers on the dense model")
    ap.add_argument("--topk_gate_k", type=int, default=0, help="gemma: add a TopK(k) gate view of the L12 SAE (82 = its L0)")
    ap.add_argument("--llama_sae_repo", default="seonglae/Llama-3.2-1B-sae")
    ap.add_argument("--llama_sae_id",
                    default="Llama-3.2-1B_blocks.12.hook_resid_pre_14336_topk_48_0.0002_42_faithful-llama3.2-1b_512")
    ap.add_argument("--bos", choices=["prepend", "none"], default="prepend",
                    help="'none' feeds raw stream slices (a suspected difference in Duan's pipeline)")
    ap.add_argument("--budget_checkpoints", type=lambda s: parse_list(s, int), default=[2048, 10_000])
    ap.add_argument("--active_rate", type=float, default=0.001)
    ap.add_argument("--model_dtype", default="bfloat16")
    ap.add_argument("--sae_dtype", default="float32")
    ap.add_argument("--attn_impl", default=None, help="override attention implementation")
    ap.add_argument("--skip_ppl", action="store_true", help="features only; stops the forward after the read-out layer")
    ap.add_argument("--tag", default=None, help="output name suffix (default: model)")
    args = ap.parse_args()

    import transformers
    from packaging.version import Version
    if not args.skip_ppl and Version(transformers.__version__) < Version("4.50"):
        raise RuntimeError(f"transformers {transformers.__version__} lacks `logits_to_keep`; upgrade to >=4.50 "
                           "(requirements.txt pins 5.17.0) or pass --skip_ppl")
    tag = args.tag or args.model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = MODELS[args.model]
    if args.wanda and args.wanda_calib_split in args.corpus_split.split("+"):
        raise ValueError("Wanda calibration split overlaps the evaluation split")

    log = {"stage": "phase0_formal_replication", "tag": tag, "config": vars(args) | {"device": device},
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"[setup] {args.model} on {device}")
    cfg = ModelConfig(model_id=spec["model_id"], dtype=getattr(torch, args.model_dtype), device=device,
                      attn_implementation=args.attn_impl or spec["attn"])
    model, tokenizer = load_model_and_tokenizer(cfg)
    readouts = build_readouts(args, device)
    log["readouts"] = {r["name"]: r["sae_desc"] for r in readouts}
    bos_id = tokenizer.bos_token_id if args.bos == "prepend" else None

    stream = load_wikitext_token_stream(tokenizer, args.corpus_split, args.target_tokens)
    calib = []
    if args.wanda:
        cal = load_wikitext_token_stream(tokenizer, args.wanda_calib_split,
                                         args.wanda_calib_seqs * args.wanda_calib_len)
        prefix = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        calib = [torch.tensor([prefix + cal[i:i + args.wanda_calib_len]])
                 for i in range(0, len(cal), args.wanda_calib_len)]
    conds = condition_list(args)
    sae_dtype = getattr(torch, args.sae_dtype)
    fwd = Forwarder(model, readouts, bos_id, device, compute_loss=not args.skip_ppl, sae_dtype=sae_dtype)

    out_dir = REPO_ROOT / "reports" / "per_feature"
    out_dir.mkdir(parents=True, exist_ok=True)
    log["results"] = {}

    for mode in args.context_modes:
        win_len = args.window if mode == "sliding" else args.chunk_len
        windows = make_windows(stream, mode, win_len, args.stride if mode == "sliding" else None)
        print(f"\n[{mode}] {len(windows)} windows over {len(stream)} tokens")

        # FP baseline: keep per-window features sparse on CPU (L0 ~ 100 of
        # 16k, so ~1% of the dense size).
        t0 = time.time()
        fp_store = {r["name"]: [] for r in readouts}
        fp_nll, fp_n = 0.0, 0
        fwd.recon = {}
        for w in windows:
            feats, nll, n = fwd(w)
            fp_nll += nll
            fp_n += n
            for name, f in feats.items():
                fp_store[name].append(f.to_sparse().cpu())
            del feats
        fp_ppl = math.exp(fp_nll / fp_n) if fp_n else None
        recon = fwd.recon_summary()
        fwd.recon = None
        print(f"  FP: ppl={fp_ppl if fp_ppl is None else round(fp_ppl, 3)}  ({time.time() - t0:.0f}s)")
        for name, rs in recon.items():
            flag = "  <-- CHECK HOOK SITE / SAE LOADING" if rs["fvu"] > 0.5 else ""
            print(f"  SAE {name}: FVU={rs['fvu']} mean L0={rs['mean_l0']}{flag}")
        mode_res = {"n_windows": len(windows), "fp_ppl": fp_ppl, "fp_sae_reconstruction": recon, "conditions": {}}
        per_feature = {r["name"]: {} for r in readouts}
        fp_static = {}

        for cond in conds:
            t0 = time.time()
            accs = {r["name"]: SurvivalAccumulator(r["d_sae"], device) for r in readouts}
            checkpoints = sorted(c for c in args.budget_checkpoints if c < len(stream))
            snaps = {name: {} for name in accs}
            nll_sum, n_sum, seen = 0.0, 0, 0
            with apply_condition(model, cond, calib, not args.wanda_one_shot) as info:
                for wi, w in enumerate(windows):
                    feats, nll, n = fwd(w)
                    nll_sum += nll
                    n_sum += n
                    for name, f in feats.items():
                        accs[name].update(fp_store[name][wi].to(device).to_dense(), f)
                    seen += feats[readouts[0]["name"]].shape[0]
                    del feats
                    while checkpoints and seen >= checkpoints[0]:
                        for name, acc in accs.items():
                            snaps[name][checkpoints[0]] = acc.state()
                        checkpoints.pop(0)
            ppl = math.exp(nll_sum / n_sum) if n_sum else None
            cres = {"info": info, "seconds": round(time.time() - t0, 1), "ppl": ppl,
                    "delta_ppl_pct": round(100 * (ppl / fp_ppl - 1), 3) if ppl and fp_ppl else None,
                    "readouts": {}}
            for name, acc in accs.items():
                st = acc.state()
                summ = summarize(st, args.active_rate)
                summ["token_budget_sweep"] = {str(k): summarize(v, args.active_rate)["pearson_all"]
                                              | {"n_active_features": int(metrics_from_state(v, args.active_rate)["active"].sum())}
                                              for k, v in snaps[name].items()}
                cres["readouts"][name] = summ
                m = metrics_from_state(st, args.active_rate)
                for k in ("pearson_all", "pearson_active", "jaccard", "rel_l0_change"):
                    per_feature[name][f"{cond['name']}__{k}"] = m[k].astype(np.float32)
                fp_static[name] = {k: m[k] for k in ("active", "firing_rate_fp", "mean_act_fp", "peak_act_fp")}
            if cond["kind"] == "rtn" and cond["granularity"] == "per_output_channel" and args.model == "gemma-2-2b":
                ref = DUAN_GEMMA_SURVIVED.get(cond["bits"])
                main_ro = "L12_jumprelu"
                if ref is not None and main_ro in cres["readouts"]:
                    ours = cres["readouts"][main_ro]["pearson_all"]["survived_pct"]
                    cres["duan_2026_reference"] = {"duan_survived_pct": ref, "ours_survived_pct": ours,
                                                   "difference_pp": round(ours - ref, 2)}
            mode_res["conditions"][cond["name"]] = cres
            head = cres["readouts"][readouts[0]["name"]]
            print(f"  {cond['name']:<24} ppl={'-' if ppl is None else f'{ppl:.3f}'} "
                  f"survived(all-token r)={head['pearson_all'].get('survived_pct')}% "
                  f"(active-cond r)={head['pearson_active'].get('survived_pct')}% "
                  f"jaccard_med={head['jaccard'].get('median')}  [{cres['seconds']}s]")

        # Which features do quantization and pruning both fail to preserve?
        overlaps = {}
        rtn_names = [c["name"] for c in conds if c["kind"] == "rtn"]
        prune_names = [c["name"] for c in conds if c["kind"] in ("wanda", "magnitude")]
        for ro in per_feature:
            act = fp_static[ro]["active"]
            pairs = {}
            for a in rtn_names:
                for b in prune_names:
                    o = nonsurvived_set_overlap(per_feature[ro][f"{a}__pearson_all"],
                                                per_feature[ro][f"{b}__pearson_all"], act)
                    pa, pb = mode_res["conditions"][a]["ppl"], mode_res["conditions"][b]["ppl"]
                    o["abs_log_ppl_ratio"] = abs(math.log(pa / pb)) if pa and pb else None
                    pairs[f"{a}__vs__{b}"] = o
            overlaps[ro] = pairs
            np.savez_compressed(out_dir / f"phase0_{tag}_{mode}_{ro}.npz",
                                **{k: v for k, v in fp_static[ro].items()}, **per_feature[ro])
        mode_res["rtn_vs_pruning_overlap"] = overlaps
        log["results"][mode] = mode_res
        del fp_store

    fwd.close()
    log["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out_path = REPO_ROOT / "reports" / f"phase0_formal_replication_{tag}.json"
    out_path.write_text(json.dumps(log, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
