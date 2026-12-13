"""SRW WP6: job J2 (`srw-q2`): is the restorable 4-bit damage at layer 12 language-specific and low-rank, and is it aligned with the language features? (spec 4, section 4.2 / 4.6 / 6.2)

Entry point `srw.q2_run:main`, run under `run_gptq.sbatch ... wrap --entry srw.q2_run:main --weights gptq -- --out {OUT} ... --precisions FP 4 ...`: the weight wrapper patches `their_code.build_namespace`, so the stack is loaded through
`common.load_stack` (which looks the function up at call time) and `--precisions` names the states (the wrapper prebuilds the INT4 artifact from it).

Stages (each a `StageStore` stage: atomic files with sha256, resume only under an identical fingerprint of arguments + spec + code + artifacts):
  gates   G-MANIFEST, G-DISJ, G-ART, G-SPLIT, G-HOOK, G-THR (cheap, re-run on every start; abort before any work)
  fit     FP rows of FLORES dev ids F (host, bf16), INT4 rows, streaming statistics and fits (`q2_stream.StreamingFitter`: only ONE language's d x d matrices alive), spans, saved fits
  fp_none FP donor cache on devtest ids E, FP `none` NLL + fidelity (G-FVU)
  eval    INT4 recipient with the FP donor, one result file per configuration group (bounds, mean, ridge, rrr, oracle, spans), G-STATE, then G-DONOR and G-BRIDGE
  meta    `meta_q2.json` (complete = true)
Every number is a function of the saved files; nothing is interpreted here (the analysis is `q2_analysis`)."""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_analysis as fa  # noqa: E402
import phase1_func_run as fr  # noqa: E402
from srw import common as cm  # noqa: E402
from srw import gap_stats as gs  # noqa: E402
from srw import q2_deltas as qd  # noqa: E402
from srw import q2_fit as qf  # noqa: E402
from srw import q2_stream as qs  # noqa: E402
from srw import restore_engine as re_  # noqa: E402

REPO = cm.REPO
FROZEN_INT4_SHA = "e595f8af1cb47de7f01b42c1b646bdc5f3b076f52d34ec1ed64430e9045b3ae5"
GROUPS = ("bounds", "mean", "ridge", "rrr", "oracle", "spans")      # one result file each: restore_INT4_q2_<group>.pt
STAGES = ("gates", "fit", "fp_none", "eval")
SPAN_LABEL = "K64"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SRW J2: language-specific low-rank correction of the INT4 layer-12 residual (Q2).")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flores-root", required=True)
    ap.add_argument("--selectivity", required=True, help="selectivity.pt the groups manifest was built from (its sha256 must equal the manifest's source hash)")
    ap.add_argument("--manifest", default=str(REPO / "reports/functional_validation/groups_manifest.json"))
    ap.add_argument("--roster", default=str(REPO / "reports/g0/phase1_languages.json"))
    ap.add_argument("--commit", default="unknown")
    ap.add_argument("--precisions", nargs="*", default=["FP", "4"], help="the states of this job; read by the weight wrapper to prebuild the INT4 artifact")
    ap.add_argument("--fit-n", type=int, default=300, help="dev sentences per language for the fit (300 = the pre-registered set; fewer only for smoke runs)")
    ap.add_argument("--ranks", nargs="*", type=int, default=list(qf.RANKS))
    ap.add_argument("--n-controls", type=int, default=3, help="activity-matched control draws of the manifest used as control spans")
    ap.add_argument("--randsub-ranks", nargs="*", type=int, default=[2, 8, 64])
    ap.add_argument("--stages", nargs="*", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--groups", nargs="*", default=list(GROUPS), choices=list(GROUPS))
    ap.add_argument("--languages", nargs="*")
    ap.add_argument("--max-sentences", type=int, help="smoke runs: use only the first n sentences of both sets (the 300-sentence gates are then skipped, and reported as skipped)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--expected-int4-sha", default=FROZEN_INT4_SHA)
    ap.add_argument("--thresholds-csv", default=str(REPO / "reports/phase1/sae_thresholds.csv"))
    ap.add_argument("--fidelity-csv", default=str(REPO / "out/srw/q1_ref/fidelity.csv"))
    ap.add_argument("--bridge-fp", default=str(REPO / "out/srw/q1_ref/func_lm_eval_FP.pt"))
    ap.add_argument("--bridge-int4", default=str(REPO / "out/srw/q1_ref/func_lm_eval_INT4.pt"))
    ap.add_argument("--wandb-project", default="anlp-project", help="OPEN-12: the project of reports/wandb_schema_v2.md; offline by default (WANDB_MODE)")
    ap.add_argument("--no-compact-ridge", action="store_true", help="keep the per-language dense ridge matrices in float64 (about 2x the host memory of that part)")
    a = ap.parse_args(argv)
    if a.precisions != ["FP", "4"] and a.precisions != ["4"] and a.precisions != ["FP"]:
        raise SystemExit(f"--precisions must be FP and/or 4 (INT6 has no defined share), got {a.precisions}")
    return a


# ------------------------------------------------------------------------------------------------ small helpers
def _write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6            # ru_maxrss is in kB on Linux


def file_sha256(path):
    return cm._sha_file(path)


def _cfg_dict(a):
    return {k: v for k, v in vars(a).items()}


def start_wandb(a, name, config):
    from g0_wandb import G0Logger
    return G0Logger.start(project=a.wandb_project, name=name, config=config, out_dir=Path(a.out) / "wandb", tags=("srw", "q2", "exploratory"))


def wb_log(lg, d, summary=True):
    """Never raises: logging must not break the job."""
    try:
        if lg is not None and lg.active:
            lg.log(d)
            if summary:
                lg.run.summary.update(d)
    except Exception as e:  # noqa: BLE001
        print(f"[q2_run] wandb logging failed: {type(e).__name__}: {e}", file=sys.stderr)


# ------------------------------------------------------------------------------------------------ fits <-> state dict
def _aff_state(aff):
    return {k: getattr(aff, k) for k in ("m", "mu", "U", "W") if getattr(aff, k) is not None}


def _modelset_state(ms):
    return {"c": ms.c, "cv": ms.cv, "cv_mean_mse": ms.cv_mean_mse, "cv_energy": ms.cv_energy,
            "models": {n: _aff_state(m) for n, m in ms.models.items() if n != "ridge"}, "ridge_mp": {"m": ms.models["ridge"].m, "mu": ms.models["ridge"].mu}}


def fit_to_state(fit, oracle):
    """-> (small state, {"global": A, "lang": {code: A}}): the small state (about 30 MB) holds everything but the dense ridge matrices, which go to their own file."""
    state = {"global": _modelset_state(fit["global"]), "lang": {l: _modelset_state(ms) for l, ms in fit["lang"].items()}, "cv_table": fit["cv_table"],
             "oracle": {"global": oracle["global"], "lang": dict(oracle["lang"])}}
    ridge = {"global": fit["global"].models["ridge"].A, "lang": {l: ms.models["ridge"].A for l, ms in fit["lang"].items()}}
    return state, ridge


def _modelset_from(s, A):
    models = {n: qf.Affine(name=n, **v) for n, v in s["models"].items()}
    models["ridge"] = qf.Affine(m=s["ridge_mp"]["m"], mu=s["ridge_mp"]["mu"], A=A, name="ridge")
    return qf.ModelSet(c=s["c"], models=models, cv=s["cv"], cv_mean_mse=s["cv_mean_mse"], cv_energy=s["cv_energy"])


def fit_from_state(state, ridge):
    fit = {"global": _modelset_from(state["global"], ridge["global"]), "lang": {l: _modelset_from(s, ridge["lang"][l]) for l, s in state["lang"].items()}, "cv_table": state["cv_table"]}
    return fit, state["oracle"]


# ------------------------------------------------------------------------------------------------ gates
def sent_ids_of(batch, ids):
    """FLORES sentence id of every VALID row of a batch (rows in the order of `x[valid]`)."""
    rows = batch["sent"][:, None].expand_as(batch["valid"])[batch["valid"]]
    return np.asarray(ids)[rows.numpy()]


def run_setup_gates(a, stack, inputs, rec, log):
    man, fit, ev, codes = inputs["man"], inputs["fit"], inputs["ev"], inputs["codes"]
    dev = stack.device
    src = man.get("source", {}).get("sha256")
    sel_sha = inputs.get("selectivity_sha256")
    if sel_sha is not None:
        rec.record("G-MANIFEST", src == sel_sha, {"manifest_source_sha256": src, "selectivity_sha256": sel_sha})
    if list(man["languages"]) != list(inputs["roster_codes"]):
        rec.record("G-MANIFEST-LANGS", False, "the groups manifest was built for another language order")
    res = cm.check_disjoint(fit["lines"], ev["lines"])
    rec.record("G-DISJ", res["ok"], res)
    wm = inputs.get("weights_manifest")
    if wm is not None:
        sha = wm["artifact_sha256"].get("4")
        rec.run("G-ART", cm.gate_artifact, sha, a.expected_int4_sha)
    elif inputs.get("allow_no_weights_manifest"):                                          # toy tests only; load_inputs never sets this
        rec.record("G-ART", None, "no weights manifest (not run under the weight wrapper)", abort=False)
    else:                                                                                  # review 2026-12-07: without the wrapper quantize(4) is Duan's RTN, silently (GPTQ-only rule)
        rec.record("G-ART", False, "no weights_manifest.json: the entry must run through run_gptq.sbatch wrap mode with --weights gptq, otherwise quantize(4) is RTN", abort=True)
    probe = ev["batches"][0]
    tokens, valid = probe["tokens"].to(dev), probe["valid"].to(dev)
    lower, upper = stack.lower_at(cm.LAYER), stack.upper_at(cm.LAYER)
    stack.restore()
    idx = torch.tensor(man["groups"][codes[0]]["all"][:man["sizes"][codes[0]][SPAN_LABEL]], dtype=torch.long)
    rec.run("G-SPLIT", cm.gate_split, stack.full, lower, upper, stack.encode, stack.W_dec, tokens, valid, idx)
    if hasattr(stack.model, "run_with_cache"):
        rec.run("G-HOOK", cm.gate_hook, stack.model, lower, tokens, cm.LAYER)
    else:
        rec.record("G-HOOK", None, "model has no run_with_cache (toy)", abort=False)
    if a.thresholds_csv and Path(a.thresholds_csv).exists() and hasattr(stack.sae, "threshold"):
        x = lower(tokens)[valid]
        rec.run("G-THR", cm.gate_threshold, stack.sae.threshold, a.thresholds_csv, stack.encode(x))
    else:
        rec.record("G-THR", None, "thresholds CSV not available (toy)", abort=False)
    log("setup gates passed")


# ------------------------------------------------------------------------------------------------ fit stage
def span_indices(man, codes, n_controls):
    """{config name: {code: feature index list}}: `k64span` = the language's K64 group, `ctrlspan<r>` = activity-matched control draws r of the manifest."""
    out = {"k64span": {c: list(man["groups"][c]["all"][:man["sizes"][c][SPAN_LABEL]]) for c in codes}}
    for r in range(n_controls):
        out[f"ctrlspan{r}"] = {c: list(man["controls"][c][SPAN_LABEL][r]) for c in codes}
    return out


def span_bases(idx_by_cfg, W_dec):
    W = W_dec.detach().float().cpu().numpy()
    return {name: {c: qf.orthonormal_basis(W[np.asarray(ix, dtype=np.int64)]) for c, ix in by.items()} for name, by in idx_by_cfg.items()}


def fit_stage(a, stack, inputs, store, rec, lg, log):
    fit, codes, d = inputs["fit"], inputs["codes"], stack.W_dec.shape[1]
    dev = stack.device
    lower = stack.lower_at(cm.LAYER)
    t0 = time.time()
    stack.restore()
    fp_rows = {}
    for bi, b in enumerate(fit["batches"]):
        fp_rows[bi] = lower(b["tokens"].to(dev))[b["valid"].to(dev)].detach().cpu()
    log("fit pass: FP rows of the dev ids stored on the host:", sum(v.shape[0] for v in fp_rows.values()), "rows;", f"max RSS {rss_gb():.1f} GB")
    stack.quantize(4)
    rec.run("G-STATE-fit", cm.gate_state, stack.model.state_dict(), stack.original_state_cpu, "differs")
    sf = qs.StreamingFitter(d, codes, ranks=a.ranks, compact_ridge=not a.no_compact_ridge)
    for bi, b in enumerate(fit["batches"]):
        code = codes[b["lang"]]
        xq = lower(b["tokens"].to(dev))[b["valid"].to(dev)].detach().cpu()
        xf = fp_rows.pop(bi)
        sf.add_rows(code, "dev", sent_ids_of(b, fit["ids"]), xq, xf, np.zeros(xq.shape[0], dtype=bool))
        nxt = fit["batches"][bi + 1]["lang"] if bi + 1 < len(fit["batches"]) else None
        if nxt != b["lang"]:
            sf.finish_language(code)
            log(f"fitted {code}", f"[{time.time() - t0:.0f}s, max RSS {rss_gb():.1f} GB]")
    stack.restore()
    rec.run("G-STATE-fit-restore", cm.gate_state, stack.model.state_dict(), stack.original_state_cpu, "equal")
    fit_res, oracle = sf.finalize()
    idx = span_indices(inputs["man"], codes, a.n_controls)
    Q = span_bases(idx, stack.W_dec)
    state, ridge = fit_to_state(fit_res, oracle)
    state.update({"languages": codes, "ranks": list(a.ranks), "span_idx": idx, "span_basis_float32": {n: {c: q.astype(np.float32) for c, q in by.items()} for n, by in Q.items()},
                  "fold_rule": "int(sha256('q2:<id>'),16) % 5", "n_folds": qf.N_FOLDS, "c_grid": list(qf.C_GRID), "global_covariance": "equal-weight language mixture (within + between)",
                  "fit_ids": fit["ids"], "memory_estimate_gb": qs.peak_memory_gb(d, len(codes), qf.N_FOLDS, not a.no_compact_ridge)})
    store.save("fit", "q2_fits.pt", state)
    store.save("fit", "q2_ridge_full.pt", ridge)
    diag = {"chosen_c": {"global": fit_res["global"].c, **{l: ms.c for l, ms in fit_res["lang"].items()}},
            "cv_heldout_r2_ridge": {"global": fit_res["global"].heldout_r2(), **{l: ms.heldout_r2() for l, ms in fit_res["lang"].items()}},
            "cv_mean_only_r2": {"global": 1 - fit_res["global"].cv_mean_mse / fit_res["global"].cv_energy, **{l: 1 - ms.cv_mean_mse / ms.cv_energy for l, ms in fit_res["lang"].items()}},
            "rows_per_language": {c: int(sum(b["valid"].sum() for b in fit["batches"] if codes[b["lang"]] == c)) for c in codes},
            "max_rss_gb": rss_gb(), "seconds": time.time() - t0}
    store.save_json("fit", "fit_diagnostics.json", diag)
    store.mark_done("fit", seconds=time.time() - t0)
    wb_log(lg, {"fit/chosen_c_global": diag["chosen_c"]["global"], "fit/cv_r2_ridge_global": diag["cv_heldout_r2_ridge"]["global"], "fit/max_rss_gb": diag["max_rss_gb"], "fit/seconds": diag["seconds"]})
    for c in codes:
        wb_log(lg, {f"fit/chosen_c/{c}": diag["chosen_c"][c], f"fit/cv_r2_ridge/{c}": diag["cv_heldout_r2_ridge"][c]}, summary=True)
    del sf
    return fit_res, oracle


def load_fit(store):
    return fit_from_state(store.load("q2_fits.pt"), store.load("q2_ridge_full.pt"))


# ------------------------------------------------------------------------------------------------ eval stage
def group_of(name):
    if name.startswith("mean_"):
        return "mean"
    if name.startswith("ridge_"):
        return "ridge"
    if name.startswith("rrr_"):
        return "rrr"
    if name.startswith("oracle_"):
        return "oracle"
    if name.startswith(("k64span", "ctrlspan", "randsub")):
        return "spans"
    raise ValueError(f"no group for configuration {name}")


def build_group_configs(a, stack, inputs, fit, oracle):
    """{group: [configs]}: the delta configurations of q2_deltas split by group, plus the `bounds` group of the old engine (`rescue_all`, `rescue_error`, `rescue_full`, `rescue_K64@<code>`)."""
    man, codes = inputs["man"], inputs["codes"]
    lang_index = {c: i for i, c in enumerate(codes)}
    spans = span_bases(span_indices(man, codes, a.n_controls), stack.W_dec)
    d = stack.W_dec.shape[1]
    seeds = {k: cm.seed_for(0, "randsub", k) for k in a.randsub_ranks}
    cfgs = qd.build_configs(fit, oracle, lang_index, ranks=tuple(a.ranks), spans=spans, randsub_seeds=seeds, d=d)
    groups = {g: [] for g in GROUPS}
    for c in cfgs:
        groups[group_of(c["name"])].append(c)
    old = fr.build_configs(man, codes, codes, [], {"rescue": [SPAN_LABEL], "n_controls": {SPAN_LABEL: 1}, "rescue_bounds": [True]}, n_features=stack.n_features)
    groups["bounds"] = [c for c in old if not c["name"].startswith("rescuectrl")]
    return groups


def to_file(out, precision, inputs):
    ev, codes = inputs["ev"], inputs["codes"]
    return re_.to_func_lm_eval(out, precision, ev["split"], {c: list(ev["ids"]) for c in codes}, codes)


def fp_none_stage(a, stack, inputs, store, rec, lg, log):
    ev, codes = inputs["ev"], inputs["codes"]
    dev = stack.device
    t0 = time.time()
    stack.restore()
    lower, upper = stack.lower_at(cm.LAYER), stack.upper_at(cm.LAYER)
    donors = re_.LayerDonorCache.build(cm.LAYER, lower, ev["batches"], stack.encode, dev)
    out = re_.evaluate_deltas(lower, upper, stack.encode, stack.W_dec, ev["batches"], ev["n_sent"], [], donors, decode=stack.decode, device=dev)
    fvu = {codes[l]: f["sum_err2"] / f["sum_x2"] for l, f in out["fidelity"].items()}
    complete = inputs.get("eval_complete", inputs["complete"])          # review 2026-12-07: G-FVU needs all 300 eval sentences of each run language, not all 27 languages
    if complete:
        if not Path(a.fidelity_csv).exists():
            rec.record("G-FVU", False, f"reference file {a.fidelity_csv} not found")
        rec.run("G-FVU", cm.gate_fvu, fvu, a.fidelity_csv, codes, 1e-4, True)
    else:
        rec.record("G-FVU", None, {"skipped": "subset of sentences or languages"}, abort=False)
    store.save("fp_none", "restore_FP_none.pt", to_file(out, "FP", inputs))
    store.save_json("fp_none", "fvu_FP.json", fvu)
    store.mark_done("fp_none", seconds=time.time() - t0)
    wb_log(lg, {"fp_none/seconds": time.time() - t0, "fp_none/median_fvu": float(np.median(list(fvu.values())))})
    return donors


def bridge_check(a, inputs, store, rec, log):
    """G-BRIDGE (soft): the per-sentence `none` NLL of FP and INT4 equal the old files bitwise and the macro shares of all / error / full are 0.108 / -0.044 / 0.414 within 0.002."""
    codes = inputs["codes"]
    eval_complete = inputs.get("eval_complete", inputs["complete"])                     # per-sentence bitwise check: needs all 300 sentences of each run language (batches are single-language)
    all_languages = inputs.get("all_languages", inputs["complete"]) and eval_complete   # macro 0.108 / -0.044 / 0.414: needs all 27 languages
    if not eval_complete or not (Path(a.bridge_fp).exists() and Path(a.bridge_int4).exists()):
        rec.record("G-BRIDGE", None, {"skipped": "sentence subset or legacy item files not found"}, abort=False)
        return
    run_fp = fa.Run.from_file(store.dir / "restore_FP_none.pt")
    run_q = fa.Run.from_file(store.dir / "restore_INT4_q2_bounds.pt")
    old = {"FP": torch.load(a.bridge_fp, weights_only=False), "INT4": torch.load(a.bridge_int4, weights_only=False)}
    new_nll = {f"{s}|{c}": run.base(c)[0] for s, run in (("FP", run_fp), ("INT4", run_q)) for c in codes}
    old_nll = {f"{s}|{c}": old[s]["items"][f"{c}|none"]["nll"].numpy() for s in old for c in codes}
    macro = {}
    for key, cfg in (("all", "rescue_all"), ("error", "rescue_error"), ("full", "rescue_full")):
        t = gs.share_table(run_q, run_fp, cfg, languages=codes)
        macro[key] = t["macro"]["point"] if t["macro"] else float("nan")
    res = cm.gate_bridge(new_nll, old_nll, macro if all_languages else None)
    res["macro"] = macro
    if not all_languages:
        res["ok"] = res["bitwise"]
        res["macro_skipped"] = "language subset: the 27-language macro targets do not apply (per-language shares are in the bounds file)"
    rec.record("G-BRIDGE", res["ok"], res, abort=False)
    log("G-BRIDGE", res)


def eval_stage(a, stack, inputs, store, rec, lg, log, fit, oracle, donors):
    ev, codes = inputs["ev"], inputs["codes"]
    dev = stack.device
    lower, upper = stack.lower_at(cm.LAYER), stack.upper_at(cm.LAYER)
    groups = build_group_configs(a, stack, inputs, fit, oracle)
    todo = [g for g in a.groups if not store.is_done(f"eval:{g}")]
    log("eval groups to run:", todo, "(done:", [g for g in a.groups if g not in todo], ")")
    if todo:
        stack.restore()
        stack.quantize(4)
        rec.run("G-STATE-eval", cm.gate_state, stack.model.state_dict(), stack.original_state_cpu, "differs")
        lower, upper = stack.lower_at(cm.LAYER), stack.upper_at(cm.LAYER)
        for g in todo:
            t0 = time.time()
            out = re_.evaluate_deltas(lower, upper, stack.encode, stack.W_dec, ev["batches"], ev["n_sent"], groups[g], donors, decode=stack.decode, device=dev)
            store.save(f"eval:{g}", f"restore_INT4_q2_{g}.pt", to_file(out, "INT4", inputs))
            store.mark_done(f"eval:{g}", seconds=time.time() - t0, extra={"configs": [c["name"] for c in groups[g]]})
            log(f"group {g}: {len(groups[g])} configurations", f"[{time.time() - t0:.0f}s, max RSS {rss_gb():.1f} GB]")
            wb_log(lg, {f"eval/{g}/seconds": time.time() - t0, f"eval/{g}/n_configs": len(groups[g])})
            if g == "bounds":
                bridge_check(a, inputs, store, rec, log)
        stack.restore()
        rec.run("G-STATE-eval-restore", cm.gate_state, stack.model.state_dict(), stack.original_state_cpu, "equal")
        lower, upper = stack.lower_at(cm.LAYER), stack.upper_at(cm.LAYER)
        rec.run("G-DONOR", cm.gate_donor, lower, ev["batches"], {cm.LAYER: donors}, stack.encode, dev, upper, stack.W_dec)


# ------------------------------------------------------------------------------------------------ main flow
def fingerprint_of(a, inputs):
    art = (inputs.get("weights_manifest") or {}).get("artifact_sha256", {})
    args = {k: v for k, v in _cfg_dict(a).items() if k not in ("stages", "groups", "out", "wandb_project")}      # stage/group selection must not change the fingerprint (resume)
    return cm.fingerprint(args, cm.spec_sha256(), cm.code_sha256s(), art)


def run_q2(a, stack, inputs):
    """The whole job on an already loaded stack and prepared inputs (`inputs`: codes, roster_codes, man, fit, ev, complete, optional selectivity_sha256 / weights_manifest)."""
    t0 = time.time()
    log = lambda *m: print(f"[q2 {time.time() - t0:7.0f}s]", *m, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fp = fingerprint_of(a, inputs)
    store = cm.StageStore(out, fp)
    rec = cm.GateRecorder(out / "gates.json")
    job = os.environ.get("SLURM_JOB_ID", "local")
    lg = start_wandb(a, f"srw-q2-{job}", {"experiment": "srw-q2", "slurm_job": job, "code_ref": a.commit, "fingerprint": fp, "spec_sha256": cm.spec_sha256(), "args": _cfg_dict(a)})
    meta = {"experiment": "srw-q2", "spec_sha256": cm.spec_sha256(), "code_sha256": cm.code_sha256s(), "argv": sys.argv[1:], "args": _cfg_dict(a), "fingerprint": fp, "commit": a.commit, "slurm_job": job,
            "artifact_sha256": (inputs.get("weights_manifest") or {}).get("artifact_sha256"), "model": getattr(stack, "model_name", None), "languages": inputs["codes"],
            "n_fit_sentences": len(inputs["fit"]["ids"]), "n_eval_sentences": len(inputs["ev"]["ids"]), "complete": False, "design": "global covariance = equal-weight language mixture (decision for review)",
            "memory_estimate_gb": qs.peak_memory_gb(stack.W_dec.shape[1], len(inputs["codes"]), qf.N_FOLDS, not a.no_compact_ridge), "wandb_run": getattr(getattr(lg, "run", None), "id", None)}
    _write_json(out / "meta_q2.json", meta)
    try:
        if "gates" in a.stages:
            run_setup_gates(a, stack, inputs, rec, log)
        fit_res = oracle = donors = None
        if "fit" in a.stages:
            if store.is_done("fit"):
                log("fit stage already done under this fingerprint: loading")
            else:
                fit_stage(a, stack, inputs, store, rec, lg, log)
        if "fp_none" in a.stages and not store.is_done("fp_none"):
            donors = fp_none_stage(a, stack, inputs, store, rec, lg, log)
        if "eval" in a.stages:
            if not store.is_done("fp_none"):
                raise RuntimeError("the eval stage needs the fp_none stage (FP donor and baseline)")
            fit_res, oracle = load_fit(store)
            if donors is None:
                stack.restore()
                donors = re_.LayerDonorCache.build(cm.LAYER, stack.lower_at(cm.LAYER), inputs["ev"]["batches"], stack.encode, stack.device)
            eval_stage(a, stack, inputs, store, rec, lg, log, fit_res, oracle, donors)
        done = all(store.is_done(s) for s in (["fit"] if "fit" in a.stages else []) + (["fp_none"] if "fp_none" in a.stages else []) + [f"eval:{g}" for g in (a.groups if "eval" in a.stages else [])])
        meta.update({"full_data": bool(inputs["complete"]), "complete": bool(done and set(a.stages) == set(STAGES) and set(a.groups) == set(GROUPS)), "seconds": time.time() - t0, "max_rss_gb": rss_gb(),
                     "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0, "gates": rec.gates, "soft_gate_failures": rec.failed_soft(),
                     "stage_hashes": store.meta["stages_done"]})
        _write_json(out / "meta_q2.json", meta)
        wb_log(lg, {"complete": meta["complete"], "seconds": meta["seconds"], "max_rss_gb": meta["max_rss_gb"], "peak_gpu_gb": meta["peak_gpu_gb"]})
    finally:
        try:
            if lg is not None and lg.active:
                lg.run.finish()
        except Exception:  # noqa: BLE001
            pass
    log("done; complete =", meta["complete"])
    return meta


def load_inputs(a, stack):
    """Roster, manifest, the two data sets (dev ids F for the fit, devtest ids E for the evaluation) and the hashes the gates need."""
    roster = cm.load_codes(a.roster)
    codes = [c for c in roster if not a.languages or c in set(a.languages)]
    fit_cap = a.fit_n if a.fit_n < cm.FIT["n_eval"] else None
    if a.max_sentences:
        fit_cap = min(fit_cap or a.max_sentences, a.max_sentences)
    fit = cm.fit_data(stack.tok, a.flores_root, roster, stack.bos, stack.pad, a.languages, fit_cap, a.batch_size, a.max_tokens)
    ev = cm.eval_data(stack.tok, a.flores_root, roster, stack.bos, stack.pad, a.languages, a.max_sentences, a.batch_size, a.max_tokens)
    man = json.loads(Path(a.manifest).read_text())
    wm_path = Path(a.out) / "weights_manifest.json"
    return {"codes": codes, "roster_codes": roster, "man": man, "fit": fit, "ev": ev, "complete": not (a.languages or a.max_sentences or fit_cap),
            "eval_complete": not a.max_sentences, "all_languages": not a.languages,
            "selectivity_sha256": file_sha256(a.selectivity), "weights_manifest": json.loads(wm_path.read_text()) if wm_path.exists() else None}


def main(argv=None, tc=None, pr=None, device=None, modules=None):
    """`tc`, `pr`, `device`, `modules` are for tests (injected stand-ins of `their_code`, `phase1_run`, ...); in the job they are None and `common.load_stack` imports the real modules AT CALL TIME, so the wrapper's patch of
    `their_code.build_namespace` applies."""
    os.environ.setdefault("WANDB_MODE", "offline")
    a = parse_args(argv)
    stack = cm.load_stack(a, tc=tc, pr=pr, device=device, modules=modules)
    inputs = load_inputs(a, stack)
    return run_q2(a, stack, inputs)


if __name__ == "__main__":
    main()
