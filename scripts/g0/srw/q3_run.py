"""SRW WP7 Q3 runner (spec section 5.7): output-language check of K64 ablation under FP and GPTQ INT4 (INT6 optional). Entry point `srw.q3_run:main`, run through `run_gptq.sbatch ... wrap` so that the GPTQ
artifacts come from the weight wrapper (the entry point names its states with `--precisions`, calls `cm.load_stack`, which stores `original_state_cpu` right after loading).

Three stages, selectable with `--stages` (default: generate only, so the GPU job needs neither fastText nor the GlotLID model):
  generate  GPU. For each state (FP, INT4, ...): `enter_state` (restore, quantize, G-STATE gate), then for each language the 5 conditions (none, zero_K64, ctrl0-2) on the frozen prompts. One part file per (state, language);
            a restart skips finished pairs. Gates: G-HOOK, G-SPLIT (first state), G-STATE-<s>, G-SHAM-<s> (abort), G-RERUN-<s> (warn), G-STATES-DIFFER, G-ART6 (report). `meta_q3.json` holds the provenance hashes.
  lid       CPU. GlotLID on every continuation and on the gold continuations -> `lid_labels.jsonl`, `gold_calibration.csv`, `meta_lid.json`. Refuses to run while the label map is unverified.
  analysis  CPU. `q3_analysis.write_tables` -> the tables and `decision.json` (the pre-stated rule applied mechanically; no prose).
Logging to wandb is on by default and offline unless WANDB_MODE says otherwise (`wandb sync` from the login node); `--no-wandb` is for tests."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import common as cm  # noqa: E402
from srw import q3_analysis as an  # noqa: E402
from srw import q3_generate as q3g  # noqa: E402
from srw import q3_lid as lid  # noqa: E402
from srw import q3_prompts as q3p  # noqa: E402

REPO = cm.REPO
PREREG = Path(__file__).resolve().parent / "prereg"
INT6_FROZEN = "2f6bb0b908d69e9eafaa44d7f4126416e985ee3fdedf77f54f71f5af92be6b58"      # recorded by the old rescue job; checked after the job (G-ART6, report level)
INT4_FROZEN = "e595f8af1cb47de7f01b42c1b646bdc5f3b076f52d34ec1ed64430e9045b3ae5"      # reports/gptq_extension/artifact_hashes.json (spec 2.1, G-ART)
WANDB_PROJECT = "anlp-project"
E1_TABLE = REPO / "out/srw/e1_amplification/gptq_int4/language_level.csv"


class LabelMapUnverified(RuntimeError):
    """The FLORES-code -> GlotLID-label map has not been checked against `model.get_labels()`."""


def states_from_precisions(prec):
    out = []
    for p in prec:
        s = "FP" if str(p).upper() == "FP" else {"4": "INT4", "6": "INT6"}.get(str(p))
        if s is None:
            raise ValueError(f"unsupported precision {p!r}: use FP, 4 or 6")
        out.append(s)
    if not out or out[0] != "FP":
        raise ValueError("the first state must be FP (it is the baseline of X^FP and dB)")
    return out


def wandb_env():
    os.environ.setdefault("WANDB_MODE", "offline")                         # OPEN-2: compute nodes may have no internet; `wandb sync` from the login node


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _write_text(path, text):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ logging
class WandbLogger:
    """Thin wrapper over `g0_wandb.G0Logger` (never raises); same three methods as the test double."""
    def __init__(self, lg):
        self.lg = lg

    @classmethod
    def start(cls, name, config, out_dir, enabled=True):
        import g0_wandb
        return cls(g0_wandb.G0Logger.start(project=WANDB_PROJECT, name=name, config=config, out_dir=out_dir, tags=("srw", "q3"), enabled=enabled))

    def log(self, d):
        self.lg.log(d)

    def set_run_summary(self, d):
        if self.lg.active:
            try:
                self.lg.run.summary.update(d)
            except Exception as e:  # noqa: BLE001
                print(f"[q3_run] wandb summary failed: {e}", file=sys.stderr)

    def close(self):
        if self.lg.active:
            try:
                self.lg.run.finish()
            except Exception as e:  # noqa: BLE001
                print(f"[q3_run] wandb finish failed: {e}", file=sys.stderr)


# ------------------------------------------------------------------------------------------------ gates that need the real model
def real_gates(gates, stack, doc, languages, conds, n_prompts):
    """G-HOOK (the cached hook activation equals the lower stack output) and G-SPLIT (`phase1_func_run.run_gates`) on a probe batch of the first language. Only the smoke/real job can run these."""
    l0 = languages[0]
    toks = torch.tensor([p["prompt_token_ids"] for p in doc["prompts"][l0][:n_prompts]], dtype=torch.long)
    if stack.device is not None:
        toks = toks.to(stack.device)
    lower, upper = stack.lower_at(cm.LAYER), stack.upper_at(cm.LAYER)
    gates.run("G-HOOK", cm.gate_hook, stack.model, lower, toks)
    valid = torch.ones(toks.shape, dtype=torch.bool, device=toks.device)
    valid[:, 0] = False
    gates.run("G-SPLIT", cm.gate_split, stack.full, lower, upper, stack.encode, stack.W_dec, toks, valid, conds[l0][1].idx)


def _soft(gates, name, fn, *a):
    try:
        res = fn(*a)
    except cm.GateError as e:
        gates.record(name, False, str(e), abort=False)
        return False
    gates.record(name, True, res, abort=False)
    return True


def _tensor(prompts, bos, device):
    t = q3g.prompts_to_tensor([p["prompt_token_ids"] for p in prompts], bos)
    return t if device is None else t.to(device)


# ------------------------------------------------------------------------------------------------ generation stage
def run_generation(stack, doc, manifest, states, out_dir, gates, *, n_new=32, batch=25, languages=None, max_prompts=None, k=q3g.K, logger=None, probe_gates=None, meta_extra=None):
    """The generation stage (see module docstring). `stack` needs: lower_at, upper_at, encode, W_dec, bos, tok, device, model (for state_dict), restore, quantize, original_state_cpu. -> meta dict."""
    out = Path(out_dir)
    states = list(states)
    for s in states:
        q3g.state_bits(s)
    q3p.verify_prompts(doc)
    if doc["bos_id"] != stack.bos:
        raise ValueError(f"the prompts were built with BOS {doc['bos_id']} but the tokenizer's BOS is {stack.bos}")
    langs = list(languages or doc["languages"])
    unknown = [l for l in langs if l not in doc["prompts"]]
    if unknown:
        raise ValueError(f"no prompts for {unknown}")
    conds = {l: q3g.make_conditions(l, manifest, k) for l in langs}              # raises before any model work
    prompts = {l: doc["prompts"][l][:max_prompts] if max_prompts else doc["prompts"][l] for l in langs}
    prompts_sha = q3p.prompts_sha256(doc)
    manifest_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    args = {"states": states, "n_new": n_new, "batch": batch, "languages": langs, "max_prompts": max_prompts, "k": k}
    code, spec = cm.code_sha256s(), cm.spec_sha256()
    fp = cm.fingerprint(args, spec, code, {"prompts": prompts_sha, "manifest": manifest_sha})
    cm.StageStore(out, fp)                                                        # raises FingerprintError when `out` belongs to another configuration
    gj = out / "gates.json"
    if gj.exists():
        gates.gates.update(json.loads(gj.read_text()))
    _write_text(out / "prompts_q3.json", json.dumps(doc, ensure_ascii=False) + "\n")
    old = json.loads((out / "meta_q3.json").read_text()) if (out / "meta_q3.json").exists() else {}
    seconds = dict(old.get("seconds_per_state", {}))
    get_state = lambda: stack.model.state_dict()
    lower, upper = stack.lower_at(cm.LAYER), stack.upper_at(cm.LAYER)
    touched, probed = False, False
    try:
        for s in states:
            if all(q3g.pair_done(out, s, l) for l in langs):
                if not (out / f"gen_{s}.jsonl").exists():
                    q3g.merge_parts(out, s, langs)
                continue
            t0 = time.time()
            gates.run(f"G-STATE-{s}", q3g.enter_state, s, stack.restore, stack.quantize, get_state, stack.original_state_cpu)
            touched = True
            if probe_gates is not None and not probed:
                probe_gates(gates, stack, doc, langs, conds, min(batch, len(prompts[langs[0]])))
                probed = True
            first_chunk = prompts[langs[0]][:batch]
            gates.run(f"G-SHAM-{s}", q3g.gate_sham_equals_none, lower, upper, stack.encode, stack.W_dec, _tensor(first_chunk, stack.bos, stack.device), n_new, conds[langs[0]][1].idx, stack.bos)
            for l in langs:
                if q3g.pair_done(out, s, l):
                    continue
                rows = q3g.generate_language(s, l, prompts[l], conds[l], lower, upper, stack.encode, stack.W_dec, n_new, batch, stack.bos, tok=stack.tok, device=stack.device)
                q3g.write_pair(out, s, l, rows)
                if logger is not None:
                    logger.log({f"progress/{s}": langs.index(l) + 1})
            q3g.merge_parts(out, s, langs)
            zero = conds[langs[0]][1]
            part = [json.loads(x) for x in (out / "gen_parts" / s / f"{langs[0]}.jsonl").read_text().splitlines()]
            first = torch.tensor([r["gen_token_ids"] for r in part if r["cond"] == zero.name][:len(first_chunk)], dtype=torch.long)
            _soft(gates, f"G-RERUN-{s}", q3g.gate_rerun, lower, upper, stack.encode, stack.W_dec, _tensor(first_chunk, stack.bos, stack.device), n_new, zero, first, stack.bos)
            seconds[s] = time.time() - t0
            if logger is not None:
                logger.log({f"seconds/{s}": seconds[s], f"n_generations/{s}": sum(len(prompts[l]) for l in langs) * len(conds[langs[0]])})
    finally:
        if touched:
            stack.restore()
    n_gen = {s: sum(len(prompts[l]) for l in langs) * 5 for s in states}
    if len(states) > 1:
        gates.run("G-STATES-DIFFER", _gate_states_differ, out, states, langs)
    wm = out / "weights_manifest.json"
    if "INT6" in states and wm.exists():
        art = json.loads(wm.read_text()).get("artifact_sha256", {})
        got = art.get("6", art.get(6))
        gates.record("G-ART6", got == INT6_FROZEN if got else None, {"sha256": got, "frozen": INT6_FROZEN}, abort=False)
    outputs = {n: _sha_file(out / n) for n in sorted([f"gen_{s}.jsonl" for s in states] + ["prompts_q3.json", "gates.json"] + (["weights_manifest.json"] if wm.exists() else []))}
    prereg = {p.name: _sha_file(p) for p in sorted(PREREG.glob("q3_*.json"))}
    meta = {"fingerprint": fp, "args": args, "commit": (meta_extra or {}).get("commit"), "spec_sha256": spec, "code_sha256": code, "prompts_sha256": prompts_sha, "manifest_sha256": manifest_sha,
            "prereg_sha256": prereg, "states": states, "seconds_per_state": seconds, "n_generations": n_gen, "outputs_sha256": outputs, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "torch": torch.__version__, "weights_manifest": json.loads(wm.read_text()) if wm.exists() else None, **{k_: v for k_, v in (meta_extra or {}).items() if k_ != "commit"}}
    _write_text(out / "meta_q3.json", json.dumps(meta, indent=1, default=str) + "\n")
    if logger is not None:
        bad = [n for n, g_ in gates.gates.items() if g_["ok"] is False]
        logger.set_run_summary({"gates_ok": not bad, "gates_failed": bad, "n_generations_total": sum(n_gen.values()), **{f"outputs_sha256/{n}": h for n, h in outputs.items()}, "spec_sha256": spec,
                                "prompts_sha256": prompts_sha, "fingerprint": fp})
        logger.close()
    return meta


def check_weights_manifest(out_dir, states):
    """G-ART (abort; review 2026-12-07): a quantized state needs `weights_manifest.json` of the weight wrapper with method gptq and the frozen INT4 hash. Without the wrapper,
    env["quantize_rtn_per_output_channel_tl"] is Duan's RTN and INT4 would silently be RTN. INT6 is only recorded here (G-ART6 is report level)."""
    if all(s == "FP" for s in states):
        return {"ok": True, "note": "FP only"}
    p = Path(out_dir) / "weights_manifest.json"
    if not p.exists():
        raise cm.GateError("G-ART: no weights_manifest.json in --out: run through run_gptq.sbatch wrap --weights gptq (otherwise the quantized states are RTN)")
    wm = json.loads(p.read_text())
    art = wm.get("artifact_sha256", {})
    if wm.get("method") != "gptq":
        raise cm.GateError(f"G-ART: weights method {wm.get('method')!r}, expected 'gptq'")
    if "INT4" in states and art.get("4") != INT4_FROZEN:
        raise cm.GateError(f"G-ART: INT4 artifact sha256 {art.get('4')} != frozen {INT4_FROZEN}")
    return {"ok": True, "method": wm.get("method"), "sha256": art}


def _gate_states_differ(out, states, langs):
    """Spec 5.3 #5: at least one `none` continuation of a quantized state differs from the FP one (otherwise FP and quantized passes were mixed up)."""
    def none(s):
        return {(r["lang"], r["prompt_id"]): r["gen_token_ids"] for r in map(json.loads, (out / f"gen_{s}.jsonl").read_text().splitlines()) if r["cond"] == "none"}
    base = none(states[0])
    for s in states[1:]:
        q = none(s)
        if not any(base[k] != q[k] for k in base):
            raise cm.GateError(f"every 'none' continuation of {s} equals the FP one: the quantized state was not used")
    return {"ok": True}


# ------------------------------------------------------------------------------------------------ LID stage
def check_label_map_verified(label_doc, overrides, codes):
    """The map in prereg/q3_glotlid_labels.json is an UNVERIFIED identity assumption until someone has compared it with `model.get_labels()`: refuse to score unless the doc says `verified: true`,
    or `--label-overrides` names a label for EVERY roster language (the file is then the verification record and is logged)."""
    if label_doc.get("verified") is True:
        return
    missing = [c for c in codes if not (overrides or {}).get(c)]
    if missing:
        raise LabelMapUnverified("the GlotLID label map is unverified (prereg/q3_glotlid_labels.json has verified=false, labels are an identity assumption and zho_Hans is unresolved). Check every label against "
                                 "model.get_labels() of the downloaded GlotLID model and pass the checked map with --label-overrides <json {code: label}> covering all languages "
                                 f"(missing: {missing}), or set verified=true in the prereg file and log the change in progress.md.")


def run_lid(out_dir, doc, *, model, decode, eos_id, special_ids, label_doc, siblings_doc, overrides=None, states=None, meta_extra=None):
    out = Path(out_dir)
    codes = list(doc["languages"])
    check_label_map_verified(label_doc, overrides, codes)
    L = lid.Lid(model)
    labels = L.labels()
    label_map = lid.resolve_label_map(codes, label_doc, labels, overrides)
    siblings = lid.resolve_siblings(siblings_doc, labels, label_map)
    states = states or [s for s in ("FP", "INT4", "INT6") if (out / f"gen_{s}.jsonl").exists()]
    if not states:
        raise FileNotFoundError(f"no gen_<state>.jsonl in {out}")
    text = ""
    n = 0
    for s in states:
        for line in (out / f"gen_{s}.jsonl").read_text().splitlines():
            rec = lid.score_row(json.loads(line), L, decode, eos_id, set(special_ids), label_map, siblings)
            text += json.dumps(rec, ensure_ascii=False) + "\n"
            n += 1
    _write_text(out / "lid_labels.jsonl", text)
    gold = {l: [{"id": p["id"], "gold_token_ids": p["gold_token_ids"]} for p in doc["prompts"][l]] for l in codes}
    cal = lid.gold_calibration(gold, L, decode, eos_id, set(special_ids), label_map, siblings)
    with open(out / "gold_calibration.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lang", "accuracy", "n", *lid.CATEGORIES])
        for l in codes:
            w.writerow([l, cal[l]["accuracy"], cal[l]["n"], *[cal[l]["counts"][c] for c in lid.CATEGORIES]])
    stats = {}
    for l in codes:
        txt = [decode(p["gold_token_ids"], skip_special_tokens=True) for p in doc["prompts"][l]]
        ntok = sum(len(p["gold_token_ids"]) for p in doc["prompts"][l])
        nch = sum(len(t) for t in txt)
        stats[l] = {"mean_chars": nch / max(len(txt), 1), "mean_chars_per_token": nch / max(ntok, 1)}
    (out / "gold_stats.json").write_text(json.dumps({"accuracy": {l: {"accuracy": cal[l]["accuracy"]} for l in codes}, "prompt_stats": stats}, indent=1) + "\n")
    flagged = lid.flag_low_gold(cal)
    meta = {"label_overrides": dict(overrides or {}), "label_map": label_map, "label_doc_verified": bool(label_doc.get("verified")), "siblings": siblings, "flagged_low_gold": flagged, "n_scored": n, "states": states,
            "n_model_labels": len(labels), "spec_sha256": cm.spec_sha256(), "code_sha256": cm.code_sha256s(), "prereg_sha256": {p.name: _sha_file(p) for p in sorted(PREREG.glob("q3_*.json"))},
            "outputs_sha256": {n_: _sha_file(out / n_) for n_ in ("lid_labels.jsonl", "gold_calibration.csv", "gold_stats.json")}, **(meta_extra or {})}
    _write_text(out / "meta_lid.json", json.dumps(meta, indent=1, default=str) + "\n")
    return meta


# ------------------------------------------------------------------------------------------------ analysis stage
def run_analysis(out_dir, doc, sets, e1, siblings=None, analysis_dir=None):
    out = Path(out_dir)
    adir = Path(analysis_dir) if analysis_dir else out / "analysis"
    records = an.read_jsonl(out / "lid_labels.jsonl")
    gs_ = json.loads((out / "gold_stats.json").read_text())
    dec = an.write_tables(records, sets, e1, adir, siblings=siblings, gold_accuracy=gs_["accuracy"], prompt_stats=gs_["prompt_stats"])
    for n in ("gold_calibration.csv", "lid_labels.jsonl"):
        (adir / n).write_bytes((out / n).read_bytes())
    return dec


# ------------------------------------------------------------------------------------------------ CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--flores-root", help="accepted for the job command line; prompts are frozen in --prompts")
    ap.add_argument("--roster", default=str(REPO / "reports/g0/phase1_languages.json"))
    ap.add_argument("--manifest", default=str(REPO / "reports/functional_validation/groups_manifest.json"))
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--commit", default="unknown")
    ap.add_argument("--precisions", nargs="*", default=["FP", "4"])
    ap.add_argument("--n-new", type=int, default=32)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--k", type=int, default=q3g.K)
    ap.add_argument("--languages", nargs="*")
    ap.add_argument("--max-prompts", type=int, help="smoke runs only")
    ap.add_argument("--stages", nargs="*", default=["generate"], choices=["generate", "lid", "analysis"])
    ap.add_argument("--glotlid-model", help="path of the GlotLID v3 fastText .bin (outside the repo)")
    ap.add_argument("--tokenizer", default="google/gemma-2-2b")
    ap.add_argument("--label-overrides", help="json {FLORES code: GlotLID label}, checked against model.get_labels(); required while the prereg map is unverified")
    ap.add_argument("--e1-table", default=str(E1_TABLE))
    ap.add_argument("--analysis-out", default=str(REPO / "out/srw/q3_fallback"))
    ap.add_argument("--no-wandb", action="store_true")
    return ap


def _load_doc(a):
    doc = json.loads(Path(a.prompts).read_text())
    q3p.verify_prompts(doc)
    return doc


def main(argv=None):
    a = build_parser().parse_args(argv)
    wandb_env()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = _load_doc(a)
    if "generate" in a.stages:
        _main_generate(a, doc, out)
    if "lid" in a.stages:
        _main_lid(a, doc, out)
    if "analysis" in a.stages:
        sets = lid.validate_sets(json.loads((PREREG / "q3_sets.json").read_text()), doc["languages"])
        sib = json.loads((out / "meta_lid.json").read_text())["siblings"]
        run_analysis(out, doc, sets, an.read_e1(a.e1_table), siblings=sib, analysis_dir=a.analysis_out)


def _main_generate(a, doc, out):
    states = states_from_precisions(a.precisions)
    codes = cm.load_codes(a.roster)
    man = json.loads(Path(a.manifest).read_text())
    if man["languages"] != codes:
        raise ValueError("the groups manifest was built for another language order")
    if doc["languages"] != codes and not a.languages:
        raise ValueError("the prompt file covers other languages than the roster")
    stack = cm.load_stack(a)
    name = f"srw-q3-{os.environ.get('SLURM_JOB_ID', 'local')}"
    cfg = {"experiment": "srw-q3", "stack": "gemma-2-2b + gemma-scope L12 16k", "quantizer": "GPTQ", "layer": cm.LAYER, "model": stack.model_name, "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "code_ref": a.commit, "states": states, "n_new": a.n_new, "batch": a.batch, "k": a.k, "spec_sha256": cm.spec_sha256(), "prompts_file_sha256": _sha_file(a.prompts), "wandb_mode": os.environ.get("WANDB_MODE")}
    logger = WandbLogger.start(name, cfg, out, enabled=not a.no_wandb)
    gates = cm.GateRecorder(out / "gates.json")
    gj = out / "gates.json"
    if gj.exists():
        gates.gates.update(json.loads(gj.read_text()))
    try:
        gates.run("G-ART", check_weights_manifest, out, states)                    # the wrapper wrote the manifest inside load_stack (clone_state_to_cpu prebuild)
        run_generation(stack, doc, man, states, out, gates, n_new=a.n_new, batch=a.batch, languages=a.languages, max_prompts=a.max_prompts, k=a.k, logger=logger, probe_gates=real_gates,
                       meta_extra={"commit": a.commit, "prompts_file_sha256": _sha_file(a.prompts), "model": stack.model_name, "wandb_run": name})
    except BaseException as e:
        logger.set_run_summary({"failed": f"{type(e).__name__}: {e}"[:500]})
        logger.close()
        raise


def _main_lid(a, doc, out):
    if not a.glotlid_model:
        raise SystemExit("--glotlid-model is required for the lid stage")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ov = json.loads(Path(a.label_overrides).read_text()) if a.label_overrides else None
    run_lid(out, doc, model=lid.load_model(a.glotlid_model), decode=tok.decode, eos_id=tok.eos_token_id, special_ids={tok.bos_token_id, tok.eos_token_id, tok.pad_token_id},
            label_doc=lid.read_json(PREREG / "q3_glotlid_labels.json"), siblings_doc=lid.read_json(PREREG / "q3_siblings.json"), overrides=ov,
            meta_extra={"glotlid_model_sha256": _sha_file(a.glotlid_model), "tokenizer": a.tokenizer})


if __name__ == "__main__":
    main()
