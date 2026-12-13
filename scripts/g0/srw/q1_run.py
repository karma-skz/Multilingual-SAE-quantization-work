"""SRW WP4: the Q1 runner, job J1 `srw-q1` (spec docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md, sections 2, 3.2 to 3.4, 3.7, 3.9).

Entry `srw.q1_run:main`, run through the weight wrapper (`run_gptq.sbatch NAME wrap --entry srw.q1_run:main --weights gptq -- <arguments below>`), so that `their_code.build_namespace` is patched and the GPTQ INT4/INT6
artifacts are built (hash-checked) inside `clone_state_to_cpu`, which `common.load_stack` calls right after loading the model. `--precisions` is the state list the wrapper reads (`FP 4 6`).

Stage order (spec 3.9; the order of `--stages` on the command line does not matter):
  setup gates -> FP (baseline loss and FVU, G-FVU) -> B (per-token geometry INT4/INT6/FLOOR/ISO4/ISO6, per-sentence fidelity) -> Esel (dev statistic, controls_q1.json, written BEFORE any control restoration)
  -> C (INT4 restoration families bounds, codes, floor, bos, layers; one file each) -> E (group and control restorations on the language's own text) -> C span, random (the slow per-token SVD
  families last, review change) -> optional C6 (INT6 raw restoration) -> G-DONOR -> restore, meta, provenance.
Each stage is a `StageStore` stage: its files are written atomically, `stages.json` records their sha256 and the fingerprint (arguments except the stage list, spec, code, artifact and input hashes), a restart skips stages whose
files are intact and refuses a directory written under another fingerprint. Gates are written to `gates.json` BEFORE a failing gate raises, and gates of earlier invocations are kept.

Deviations from the letter of the spec, all deliberate:
  * the FP donor caches are built when the first restoration stage that has to run starts (after B), not before B, so that B's per-token tensors and the donor caches (about 19 GB) never sit in host memory together;
  * the dev statistic of the norm-matched controls (a lower-only FP and INT4 pass over the dev ids) is its own stage `Esel`, executed right after B and before C;
  * languages with fewer than 64 selective features are SKIPPED in experiment E by an explicit policy (see `group_policy`), recorded in `controls_q1_policy.json`, `meta_q1.json` and wandb.
Added by the independent review (reports/srw_code_review_q1q2q3_part2_q1_run.md): G-ID with an independent error term (decode); G-SPLIT:<L> for the extra split layers; G-NONE (soft: every family's `none` equals the bounds file's bitwise);
G-DONOR also on a resume whose restorations finished earlier; `complete` is never written while an aborting gate is failed; the ISO rows are built in chunks (host RAM); G-FVU runs for a language subset with
all 300 sentences; `dev_statistic_q1.pt` and `span_rank_INT{4,6}.pt` (k_t sample); per-stage host/GPU in stages.json.
Not run here and not testable on the CPU: the real model, SAE, GPTQ artifacts, GPU memory, Slurm and wandb sync (the Ada smoke job checks those)."""
import argparse
import json
import os
import platform
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_analysis as fa  # noqa: E402
import phase1_func_groups as fg  # noqa: E402
import phase1_func_run as fr  # noqa: E402
import phase1_lib as p1  # noqa: E402
from srw import common as cm  # noqa: E402
from srw import gap_stats as gs  # noqa: E402
from srw import q1_controls as qc  # noqa: E402
from srw import q1_deltas as qd  # noqa: E402
from srw import q1_geometry as qg  # noqa: E402
from srw import restore_engine as re_  # noqa: E402

REPO = cm.REPO
LAYER = cm.LAYER
GateError = cm.GateError
K_GROUP = 64
MIN_GROUP = 64
N_DRAWS = 3
STAGE_CHOICES = ("B", "E", "C")
WANDB_PROJECT = "anlp-project"                                      # reports/wandb_schema_v2.md (OPEN-12)
FROZEN_ARTIFACTS = {"4": "e595f8af1cb47de7f01b42c1b646bdc5f3b076f52d34ec1ed64430e9045b3ae5",    # reports/gptq_extension/artifact_hashes.json
                    "6": "2f6bb0b908d69e9eafaa44d7f4126416e985ee3fdedf77f54f71f5af92be6b58"}    # jobs/gptq-func-rescue-int6/weights_manifest.json (not frozen there: checked, report-level)
SEEDS = {"bootstrap_sentence": 0, "bootstrap_language": 1, "bootstrap_two_stage_geometry": 2, "bootstrap_q3_prompt": 3, "bootstrap_within_language_fvu": 4,
         "lm_ids_eval": dict(cm.EVAL), "lm_ids_fit": dict(cm.FIT), "iso_base": 0, "haar_draws": [0, 1], "rdict_draw": 0, "ulp_jitter_base": 0,
         "controls": {"R": N_DRAWS, "M": 3, "rand64": "seed_for(0, code, r)", "nm64": "seed_for(0, code, 64, r)"}, "per_config_seeds": "common.seed_for(draw, language, batch index, config name)"}
INT4_FAMILIES = {"bounds": ["all", "error", "full"], "codes": ["amp", "flip", "flip_on", "flip_off"], "span": ["span", "cospan"], "random": ["haar0", "haar1", "rdict"],
                 "floor": ["ulp_jitter"], "bos": ["bos_only", "full_bos"], "layers": None}      # layers: full_L<layer> for the layers of the setup
SVD_FAMILIES = ("span", "random")      # one batched SVD of [128, k_t, 2304] per 128 tokens and configuration (q1_deltas): run after the cheap families and E
INT6_FAMILIES = {"bounds": ["all", "error", "full"], "codes": ["amp", "flip"], "span": ["span", "haar0"]}
FP_FILE = "restore_FP_none.pt"
GEOMETRY_STATES = ("INT4", "INT6", "FLOOR", "ISO4", "ISO6")
POLICY_TEXT = ("Languages with fewer than 64 selective features (their manifest group 'all' is shorter than 64) are SKIPPED in experiment E: no K64 group configuration, no activity-matched control draws, "
               "no rand64 and no nm64 configuration exists for them, and controls_q1.json contains no entry for them. They still take part in every global configuration of experiment B and C.")
LAYOUT = {"raw_job_dir": "the --out directory (fetched to transfer_runs/srw-q1-<jobid>/)", "geometry": "out/srw/q1_geometry", "restoration": "out/srw/q1_restoration", "fvu": "out/srw/q1_fvu",
          "note": "the analysis directories under out/srw are written by the WP5 analysis from these raw files; this runner writes only the flat raw layout of spec 3.7 into --out"}
SKIP_HASH = {"meta_q1.json", "provenance.json", "stages.json", "wandb_run_id.txt", "gpu_mem.log"}


# ------------------------------------------------------------------------------------------------ arguments
def parse_precisions(values):
    """['FP', '4', '6'] -> ['FP', 4, 6]. FP is required (donor and baseline), only the specified widths 4 and 6 exist."""
    out = []
    for v in values:
        s = str(v).upper()
        s = s[3:] if s.startswith("INT") else s
        if s == "FP":
            key = "FP"
        elif s in ("4", "6"):
            key = int(s)
        else:
            raise ValueError(f"unsupported state {v!r}: this runner knows FP, 4 and 6")
        if key not in out:
            out.append(key)
    if "FP" not in out:
        raise ValueError("--precisions must contain FP (baseline and donor)")
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Q1 runner (job J1 srw-q1): per-token geometry, restoration variants and restoration controls of GPTQ weight quantization at the layer-12 residual.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flores-root", required=True)
    ap.add_argument("--selectivity", required=True)
    ap.add_argument("--roster", default=str(REPO / "reports/g0/phase1_languages.json"))
    ap.add_argument("--manifest", default=str(REPO / "reports/functional_validation/groups_manifest.json"))
    ap.add_argument("--thresholds", default=str(REPO / "reports/phase1/sae_thresholds.csv"))
    ap.add_argument("--fidelity-ref", default=str(REPO / "out/srw/q1_ref/fidelity.csv"))
    ap.add_argument("--bridge-ref-dir", default=str(REPO / "out/srw/q1_ref"), help="holds func_lm_eval_FP.pt and func_lm_eval_INT4.pt of the old jobs (G-BRIDGE)")
    ap.add_argument("--weights-manifest", help="default: <out>/weights_manifest.json (written by the weight wrapper)")
    ap.add_argument("--commit", default="unknown")
    ap.add_argument("--snapshot", default=None, help="name of the deployed snapshot (default: basename of $REPO)")
    ap.add_argument("--precisions", nargs="*", default=["FP", "4", "6"])
    ap.add_argument("--stages", nargs="*", choices=STAGE_CHOICES, default=list(STAGE_CHOICES))
    ap.add_argument("--languages", nargs="*")
    ap.add_argument("--max-sentences", type=int)
    ap.add_argument("--optional-int6-restore", action="store_true", help="stage C6: raw INT6 restoration (all, error, full, amp, flip, span, haar0), only if the Slurm time covers 1.1 x the INT4 stage")
    ap.add_argument("--wandb-project", default=WANDB_PROJECT)
    ns = ap.parse_args(argv)
    ns.argv = list(argv) if argv is not None else sys.argv[1:]
    return ns


def check_args(a):
    precs = parse_precisions(a.precisions)
    if ("B" in a.stages or "C" in a.stages or "E" in a.stages) and 4 not in precs:
        raise ValueError("every stage needs the INT4 state: add 4 to --precisions")
    if a.optional_int6_restore and (6 not in precs or "C" not in a.stages):
        raise ValueError("--optional-int6-restore needs the INT6 state (6 in --precisions) and stage C")
    return precs


def default_wandb_mode(env=None):
    """OPEN-2: compute nodes may have no internet, so wandb runs offline unless the caller says otherwise (`wandb sync` from the login node afterwards)."""
    env = os.environ if env is None else env
    env.setdefault("WANDB_MODE", "offline")
    return env["WANDB_MODE"]


# ------------------------------------------------------------------------------------------------ the setup (what a runner needs from the loaded stack)
class Setup(types.SimpleNamespace):
    """Everything the runner takes from the outside, so that the same core runs on the toy model (tests) and on the real stack (`build_setup`).
    run_codes / roster_codes; eval_d / fit_d (`common.eval_data` / `fit_data` results); bos, pad, device; lower_at(L), upper_at(L), full, encode, decode, W_dec, n_features; restore(), quantize(bits), state_now(),
    state_orig; sel (selectivity dict), man (groups manifest); layers (extra split layers for full_L<L>); probe_idx; gate_fns {hook(L, tokens), threshold(a), manifest()}; artifacts {bits: sha256} as built,
    expected_artifacts; fvu_ref (csv path or None); bridge_ref {FP, INT4: paths} or None; inputs {name: sha256}; versions {name: version}; bridge_check_macro; require_refs."""
    REQUIRED = ("run_codes", "roster_codes", "eval_d", "fit_d", "bos", "pad", "device", "lower_at", "upper_at", "full", "encode", "decode", "W_dec", "n_features", "restore", "quantize", "state_now",
                "state_orig", "sel", "man", "artifacts")
    DEFAULTS = {"layers": (), "probe_idx": None, "gate_fns": {}, "expected_artifacts": FROZEN_ARTIFACTS, "fvu_ref": None, "bridge_ref": None, "inputs": {}, "versions": {},
                "bridge_check_macro": True, "require_refs": False}

    def __init__(self, **kw):
        missing = [k for k in self.REQUIRED if k not in kw]
        if missing:
            raise TypeError(f"Setup lacks {missing}")
        super().__init__(**{**self.DEFAULTS, **kw})


GAP_ATOL = 1e-9   # the control `gap` entries are float diagnostics (mean |dlog mu|) that can differ in the last ulps between torch/CPU builds; every other entry must match exactly


def _manifest_diffs(a, b, path="", out=None, limit=8):
    """Paths at which two JSON-like manifests differ; entries under a `gap` key are compared with GAP_ATOL, everything else exactly."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: key only in {'rebuild' if k in a else 'manifest'}")
            else:
                _manifest_diffs(a[k], b[k], f"{path}/{k}", out, limit)
    elif path.split("/")[-1] == "gap" or "/gap/" in path + "/":
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            if any(abs(x - y) > GAP_ATOL for x, y in zip(a, b)):
                out.append(f"{path}: gap values differ by more than {GAP_ATOL}")
        elif a != b:
            out.append(f"{path}: gap shape differs")
    elif a != b:
        out.append(f"{path}: {str(b)[:60]} (manifest) != {str(a)[:60]} (rebuild)")
    return out


def verify_manifest_like_for_like(man, selectivity_path):
    """G-MANIFEST: the manifest must come from this exact selectivity file (sha256) and equal a fresh deterministic rebuild of ALL its languages (never a language subset: the manifest is frozen for the whole roster).
    Same as fg.verify_manifest except that the float `gap` diagnostics are compared with GAP_ATOL (groups, sizes and control sets stay exact), and the first differing paths are named in the error."""
    if man["source"]["sha256"] != fg._sha256(selectivity_path):
        raise ValueError("the selectivity file differs from the one the manifest was built from")
    fresh = json.loads(json.dumps(fg.build_manifest(selectivity_path, tuple(man["Ks"]), tuple(man["Rs"]), man["seed"])))
    diffs = _manifest_diffs(fresh, json.loads(json.dumps(man)))
    if diffs:
        raise ValueError("the manifest differs from a fresh rebuild: " + "; ".join(diffs))
    return True


def _sha(path):
    return cm._sha_file(path)


def _versions():
    out = {"python": platform.python_version(), "torch": torch.__version__}
    try:
        from importlib import metadata
        for pkg in ("transformers", "transformer-lens", "sae-lens", "numpy", "wandb"):
            try:
                out[pkg] = metadata.version(pkg)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    return out


def build_setup(a, log=print):
    """The real setup (needs the Ada environment). `cm.load_stack` goes through `their_code.build_namespace` read from the module at call time: under the weight wrapper that is the patched function that leaves a
    LazyQuantizer in env and prebuilds the artifacts of `--precisions` inside `clone_state_to_cpu`."""
    st = cm.load_stack(a)
    roster = cm.load_codes(a.roster)
    unknown = sorted(set(a.languages or []) - set(roster))
    if unknown:
        raise ValueError(f"unknown languages {unknown}")
    run_codes = [c for c in roster if not a.languages or c in set(a.languages)]
    eval_d = cm.eval_data(st.tok, a.flores_root, roster, st.bos, st.pad, a.languages, a.max_sentences)
    fit_d = cm.fit_data(st.tok, a.flores_root, roster, st.bos, st.pad, a.languages, a.max_sentences)
    sel = torch.load(a.selectivity, weights_only=False)
    if list(sel["languages"]) != roster:
        raise GateError("the selectivity file was built for another language order")
    man = json.loads(Path(a.manifest).read_text())
    if man["languages"] != roster:
        raise GateError("the groups manifest was built for another language order")
    wm = Path(a.weights_manifest) if a.weights_manifest else Path(a.out) / "weights_manifest.json"
    artifacts = {str(k): v for k, v in json.loads(wm.read_text())["artifact_sha256"].items()} if wm.exists() else {}
    ref_dir = Path(a.bridge_ref_dir)
    bridge = {"FP": ref_dir / "func_lm_eval_FP.pt", "INT4": ref_dir / "func_lm_eval_INT4.pt"}
    bridge = bridge if all(p.exists() for p in bridge.values()) else None
    fvu_ref = a.fidelity_ref if Path(a.fidelity_ref).exists() else None
    inputs = {"selectivity": _sha(a.selectivity), "manifest": _sha(a.manifest), "thresholds": _sha(a.thresholds), "roster": _sha(a.roster), "spec": cm.spec_sha256()}
    if fvu_ref:
        inputs["fidelity_ref"] = _sha(fvu_ref)
    if bridge:
        inputs.update({f"bridge_{k}": _sha(v) for k, v in bridge.items()})
    gf = REPO / "reports/gptq_extension/artifact_hashes.json"
    if gf.exists():
        inputs["gptq_artifact_hashes"] = _sha(gf)
    layers = tuple(L for L in (6, 18))
    log("setup:", len(run_codes), "languages,", len(eval_d["batches"]), "eval batches,", len(fit_d["batches"]), "fit batches; artifacts", {k: v[:12] for k, v in artifacts.items()})
    return Setup(run_codes=run_codes, roster_codes=roster, eval_d=eval_d, fit_d=fit_d, bos=st.bos, pad=st.pad, device=st.device, lower_at=st.lower_at, upper_at=st.upper_at, full=st.full,
                 encode=st.encode, decode=st.decode, W_dec=st.W_dec, n_features=st.n_features, restore=st.restore, quantize=st.quantize, state_now=lambda: st.model.state_dict(),
                 state_orig=st.original_state_cpu, sel=sel, man=man, layers=layers, probe_idx=torch.tensor(man["groups"][run_codes[0]]["all"][:64], dtype=torch.long),
                 gate_fns={"hook": lambda L, tokens: cm.gate_hook(st.model, st.lower_at(L), tokens, L), "threshold": lambda act: cm.gate_threshold(st.sae.threshold, a.thresholds, act),
                           "manifest": lambda: verify_manifest_like_for_like(man, a.selectivity)},
                 artifacts=artifacts, expected_artifacts=FROZEN_ARTIFACTS, fvu_ref=fvu_ref, bridge_ref=bridge, inputs=inputs, versions={**_versions(), "model": st.model_name}, require_refs=True)


# ------------------------------------------------------------------------------------------------ context, helpers
def _jsonable_args(a):
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}


class Ctx:
    def __init__(self, a, S, log, precs, store, gates, wb_logger=None):
        self.a, self.S, self.log, self.precs, self.store, self.gates, self.lg = a, S, log, precs, store, gates, wb_logger
        self.out = store.dir
        self.run_codes = list(S.run_codes)
        self.n_lang = len(self.run_codes)
        self.ids = {c: list(S.eval_d["ids"]) for c in self.run_codes}
        self.complete = not a.languages and not a.max_sentences
        # every eval sentence of each run language: per-language references (fidelity.csv FVU, old per-sentence NLL with identical single-language batches) apply even to a language subset
        self.full_sentences = not a.max_sentences or a.max_sentences >= cm.EVAL["n_eval"]
        self.donors = None
        self.t0 = time.time()
        self.bridge_ok = None
        self.skipped_for_time = []
        self.policy = None
        self.error = None

    def lowers(self, layers=(LAYER,)):
        return {L: self.S.lower_at(L) for L in layers}

    def uppers(self, layers=(LAYER,)):
        return {L: self.S.upper_at(L) for L in layers}


def make_context(a, S, log=print, wandb_module=None, start_wandb=False):
    precs = check_args(a)
    skip = {"out", "stages", "optional_int6_restore", "wandb_project", "argv", "snapshot"}
    args = {k: v for k, v in _jsonable_args(a).items() if k not in skip}
    args["precisions"] = [str(p) for p in precs]
    fp = cm.fingerprint(args, cm.spec_sha256(), cm.code_sha256s(), {"weights": dict(S.artifacts), "inputs": dict(S.inputs)})
    store = cm.StageStore(a.out, fp)                                  # raises FingerprintError for a directory of another run
    gates = cm.GateRecorder(Path(a.out) / "gates.json")
    gp = Path(a.out) / "gates.json"
    if gp.exists():
        gates.gates.update(json.loads(gp.read_text()))                # gates of earlier invocations stay on disk
    return Ctx(a, S, log, precs, store, gates)


def enter_state(ctx, bits):
    """Put the model in FP (bits None) or the GPTQ state of `bits`; both transitions are gated (G-STATE) so that FP and quantized passes can never be mixed up silently."""
    S = ctx.S
    S.restore()
    ctx.gates.run("G-STATE:restore", cm.gate_state, S.state_now(), S.state_orig, "equal")
    if bits is not None:
        S.quantize(bits)
        ctx.gates.run(f"G-STATE:INT{bits}", cm.gate_state, S.state_now(), S.state_orig, "differs")


def resids(S, batches, L=LAYER):
    low = S.lower_at(L)
    with torch.no_grad():
        return [low(b["tokens"].to(S.device)).cpu() for b in batches]


def _gpu_reset():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _gpu_peak():
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0


def run_stage(ctx, name, fn, *args):
    """Run `fn(ctx, *args)` unless `name` is done under this fingerprint with intact files; mark it done after the function (and its gates) returned."""
    if ctx.store.is_done(name):
        ctx.log(f"stage {name}: done, skipped")
        return False
    t = time.time()
    _gpu_reset()
    ctx.log(f"stage {name}: start")
    fn(ctx, *args)
    sec, peak = time.time() - t, _gpu_peak()
    ctx.store.mark_done(name, seconds=sec, extra={"peak_gpu_gb": peak, "host": platform.node(), "gpu": _gpu_name(), "slurm_job": os.environ.get("SLURM_JOB_ID")})   # a resumed run may land on another node
    ctx.log(f"stage {name}: done in {sec:.0f}s, peak GPU {peak:.2f} GB")
    if ctx.lg is not None and ctx.lg.active:
        ctx.lg.log({f"seconds/{name}": sec, f"peak_gpu_gb/{name}": peak})
    write_meta(ctx, False)
    return True


def _func_file(ctx, out, precision, family):
    d = re_.to_func_lm_eval(out, precision, ctx.S.eval_d["split"], ctx.ids, ctx.run_codes)
    d["family"] = family
    d["spec_sha256"] = cm.spec_sha256()
    return d


# ------------------------------------------------------------------------------------------------ setup gates
def gate_split_layer(full, lower, upper, tokens, L):
    """G-SPLIT at an extra split layer (full_L6 / full_L18): upper_at(L)(lower_at(L)(tokens)) equals the full forward bitwise. Without it a split artifact at L would be read as restoration (the `none` baseline
    runs through the layer-12 split)."""
    with torch.no_grad():
        ok = torch.equal(full(tokens), upper(lower(tokens)))
    if not ok:
        raise GateError(f"G-SPLIT:{L}: the split at layer {L} does not reproduce the full forward bitwise")
    return {"ok": True, "layer": L}


def setup_gates(ctx):
    S, g = ctx.S, ctx.gates
    ed, fd = S.eval_d, S.fit_d
    g.run("G-DISJ", cm.check_disjoint, fd["lines"], ed["lines"])
    for bits in (4, 6):
        if bits not in ctx.precs:
            continue
        key, actual, expected = str(bits), S.artifacts.get(str(bits)), S.expected_artifacts.get(str(bits))
        name = f"G-ART:INT{bits}"
        if actual is None:
            g.record(name, False, "no artifact hash: the entry must run through run_gptq.sbatch wrap mode with --weights gptq (no weights_manifest.json)", abort=(bits == 4))
        elif bits == 4:
            g.run(name, cm.gate_artifact, actual, expected)
        else:
            g.record(name, actual == expected, {"sha256": actual, "frozen": expected, "note": "INT6 is not in the extension freeze: compared with the hash of the old rescue job (G-ART6)"}, abort=False)
    fn = S.gate_fns.get("manifest")
    if fn is not None:
        def man_gate():
            try:
                fn()
            except ValueError as e:
                raise GateError(f"G-MANIFEST: {e}")
            return {"ok": True}
        g.run("G-MANIFEST", man_gate)
    enter_state(ctx, None)
    b = ed["batches"][0]
    tokens, valid = b["tokens"].to(S.device), b["valid"].to(S.device)
    probe = S.probe_idx if S.probe_idx is not None else torch.arange(min(8, S.n_features))
    g.run("G-SPLIT", cm.gate_split, S.full, S.lower_at(LAYER), S.upper_at(LAYER), S.encode, S.W_dec, tokens, valid, probe)
    for L in [x for x in S.layers if x != LAYER]:
        g.run(f"G-SPLIT:{L}", gate_split_layer, S.full, S.lower_at(L), S.upper_at(L), tokens, L)
    hook = S.gate_fns.get("hook")
    for L in [LAYER] + [x for x in S.layers if x != LAYER]:
        if hook is not None:
            def hook_gate(L=L):
                hook(L, tokens)
                return {"ok": True, "layer": L}
            g.run(f"G-HOOK:{L}", hook_gate)
    thr = S.gate_fns.get("threshold")
    if thr is not None:
        with torch.no_grad():
            act = S.encode(S.lower_at(LAYER)(tokens)[valid])
        g.run("G-THR", thr, act)


# ------------------------------------------------------------------------------------------------ stage FP
def stage_FP(ctx):
    S, ed = ctx.S, ctx.S.eval_d
    enter_state(ctx, None)
    out = re_.evaluate_deltas(S.lower_at(LAYER), S.upper_at(LAYER), S.encode, S.W_dec, ed["batches"], ed["n_sent"], [], {}, decode=S.decode, device=S.device)
    ctx.store.save("FP", FP_FILE, _func_file(ctx, out, "FP", "none"))
    if S.fvu_ref is None:
        if S.require_refs and ctx.full_sentences:
            ctx.gates.record("G-FVU", False, "reference fidelity.csv missing (prerequisite 6.1 step 3)")
        ctx.gates.record("G-FVU", None, {"skipped": "no reference file"})
    else:
        fvu = {ctx.run_codes[l]: f["sum_err2"] / f["sum_x2"] for l, f in out["fidelity"].items()}
        ctx.gates.run("G-FVU", cm.gate_fvu, fvu, S.fvu_ref, ctx.run_codes, 1e-4, ctx.full_sentences)      # per language: valid for a language subset, not for a sentence subset


# ------------------------------------------------------------------------------------------------ stage B
def geometry_rows(S, x_fp, x_q, chunk=2048):
    """Per-token geometry of aligned rows, chunk by chunk on the compute device (the rows live on the host)."""
    parts = []
    for i in range(0, len(x_fp), chunk):
        g = qg.token_geometry(x_fp[i:i + chunk].to(S.device), x_q[i:i + chunk].to(S.device), S.encode, S.W_dec, chunk)
        parts.append({k: v.cpu() for k, v in g.items()})
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]} if parts else {}


def flip_counts(S, x_fp, x_q, lang, n_lang, chunk=2048):
    """int32 [n_lang, 2, F]: [:, 0] = F+ (active in FP, off in the other state), [:, 1] = F- (off in FP, on in the other state)."""
    off, on = torch.zeros(n_lang, S.n_features, dtype=torch.int32), torch.zeros(n_lang, S.n_features, dtype=torch.int32)
    lang = torch.as_tensor(np.asarray(lang).astype(np.int64))
    with torch.no_grad():
        for i in range(0, len(x_fp), chunk):
            af = S.encode(x_fp[i:i + chunk].to(S.device)).float() > 0
            aq = S.encode(x_q[i:i + chunk].to(S.device)).float() > 0
            li = lang[i:i + chunk]
            off.index_add_(0, li, (af & ~aq).cpu().int())
            on.index_add_(0, li, (~af & aq).cpu().int())
    return torch.stack([off, on], dim=1)


def sentence_fidelity(S, rows, n_lang, chunk=2048):
    """Per (language, sentence) sums over the valid tokens of one state: sum_err2, sum_x2, l0_sum, n, sum_xnorm (float64; n int64), arrays [n_lang, max sentences]."""
    n_max = max(S.eval_d["n_sent"].values())
    acc = {k: np.zeros(n_lang * n_max, dtype=np.float64) for k in ("sum_err2", "sum_x2", "l0_sum", "n", "sum_xnorm")}
    lang, sent = rows["lang"].astype(np.int64), rows["sent"].astype(np.int64)
    with torch.no_grad():
        for i in range(0, len(rows["x"]), chunk):
            x = rows["x"][i:i + chunk].to(S.device).float()
            a = S.encode(x).float()
            err = x - S.decode(a)
            vals = {"sum_err2": (err.double() ** 2).sum(-1), "sum_x2": (x.double() ** 2).sum(-1), "l0_sum": (a > 0).sum(-1).double(), "n": torch.ones(len(x), dtype=torch.float64),
                    "sum_xnorm": x.double().norm(dim=-1)}
            idx = lang[i:i + chunk] * n_max + sent[i:i + chunk]
            for k, v in vals.items():
                np.add.at(acc[k], idx, v.cpu().numpy())
    out = {k: torch.as_tensor(v.reshape(n_lang, n_max)) for k, v in acc.items()}
    out["n"] = out["n"].long()
    return out


def _geo_file(ctx, geo, rows, x_other, label):
    d = dict(geo)
    for k in ("lang", "sent", "pos"):
        d[k] = torch.as_tensor(np.asarray(rows[k]).astype(np.int64)).to(torch.int16)
    d["flip_counts"] = flip_counts(ctx.S, rows["x"], x_other, rows["lang"], ctx.n_lang)
    d["languages"] = list(ctx.run_codes)
    d["state"] = label
    return d


def _same_keys(a, b):
    return np.array_equal(qg._key(a), qg._key(b))


def stage_B(ctx):
    S, ed = ctx.S, ctx.S.eval_d
    enter_state(ctx, None)
    fp_resid = resids(S, ed["batches"])
    rows_fp = qg.collect_rows(ed["batches"], fp_resid)
    del fp_resid
    ctx.store.save("B", "fidelity_sent_FP.pt", {**sentence_fidelity(S, rows_fp, ctx.n_lang), "languages": list(ctx.run_codes), "state": "FP"})
    # FLOOR: FP again with another batching (spec 3.2): the numerical floor of dx in bf16
    fb = p1.make_batches(ed["data"], S.bos, "mask", S.pad, 256, 7, None)
    rows_fl = qg.collect_rows(fb, resids(S, fb))
    a_, b_ = qg.align(rows_fp, rows_fl)
    ctx.store.save("B", "geometry_FLOOR.pt", _geo_file(ctx, geometry_rows(S, a_["x"], b_["x"]), a_, b_["x"], "FLOOR"))
    del rows_fl, a_, b_
    for bits in [b for b in (6, 4) if b in ctx.precs]:
        enter_state(ctx, bits)
        rows_q = qg.collect_rows(ed["batches"], resids(S, ed["batches"]))
        if _same_keys(rows_fp, rows_q):
            a_, b_ = rows_fp, rows_q
        else:
            a_, b_ = qg.align(rows_fp, rows_q)
        geo = geometry_rows(S, a_["x"], b_["x"])
        ctx.store.save("B", f"geometry_INT{bits}.pt", _geo_file(ctx, geo, a_, b_["x"], f"INT{bits}"))
        ctx.store.save("B", f"fidelity_sent_INT{bits}.pt", {**sentence_fidelity(S, b_, ctx.n_lang), "languages": list(ctx.run_codes), "state": f"INT{bits}"})
        pi = _strided(len(a_["x"]), 2048)                               # every language, not only the first batches
        ctx.gates.run("G-ID" if bits == 4 else f"G-ID:INT{bits}", gate_identity_decoder, a_["x"][pi].to(S.device), b_["x"][pi].to(S.device), S.encode, S.decode, S.W_dec)
        ctx.store.save("B", f"span_rank_INT{bits}.pt", span_rank_sample(S, a_, b_))
        # ISO control (matched per-token norm, random direction): activation-space only, NOT a substitute for weight noise (OPEN-10)
        x_iso = iso_rows_chunked(a_, geo["n_dx"], ed_dtype(S, a_["x"]))
        ctx.store.save("B", f"geometry_ISO{bits}.pt", _geo_file(ctx, geometry_rows(S, a_["x"], x_iso), a_, x_iso, f"ISO{bits}"))
        del rows_q, x_iso, geo, a_, b_
    enter_state(ctx, None)


def _strided(N, n):
    return torch.unique(torch.linspace(0, max(N - 1, 0), min(n, N)).round().long()) if N else torch.zeros(0, dtype=torch.long)


def gate_identity_decoder(x_fp, x_q, encode, decode, W_dec, tol=1e-4):
    """G-ID with an INDEPENDENT error term: de = (x_fp - decode(a_fp)) - (x_q - decode(a_q)) through the SAE's own `decode`, against dx and dr = (a_fp - a_q) W_dec as the geometry and the engine define them.
    `q1_geometry.delta_vectors` defines de as dx - dr, so passing its de made the identity true by construction (review finding WP4-1); what must be caught is a decoder that is not a W_dec + b_dec
    (a scaling or normalisation inside sae-lens), under which the code/error split of the whole study would be wrong. Tolerance relative to |x_fp| (float32 round-off of the decoder is ~1e-6 of |x|;
    relative to |dx| it would fail spuriously on tokens with a one-ulp perturbation)."""
    with torch.no_grad():
        x_fp, x_q = x_fp.float(), x_q.float()
        af, aq = encode(x_fp).float(), encode(x_q).float()
        dx = (x_fp - x_q).double()
        dr = ((af - aq) @ W_dec.float().to(af.device)).double()
        de = ((x_fp - decode(af).float()) - (x_q - decode(aq).float())).double()
        rel = (dx - dr - de).norm(dim=-1) / x_fp.double().norm(dim=-1).clamp_min(1e-30)
    worst = float(rel.max()) if rel.numel() else 0.0
    if worst >= tol:
        raise GateError(f"G-ID: max |dx - dr - de| / |x_fp| = {worst:.3e} >= {tol:g} with de from the SAE's decode: the decoder is not a W_dec + b_dec (scaling/normalisation in sae-lens?)")
    return {"ok": True, "max_relative_to_x": worst, "n_rows": int(rel.numel())}


SPAN_RANK_SAMPLE = 4096


def span_rank_sample(S, a_, b_, n=None):
    """Spec 3.6 #10: numerical rank k_t of the active decoder span (FP or quantized active, as in the `span` configuration) and the number of stacked rows |S_t| on an evenly strided sample of the
    aligned tokens (all languages), so that the report can give the distribution of k_t and the share of dropped (dependent) rows. -> {idx, lang, sent, pos, k, n_union, rtol}."""
    n = n or SPAN_RANK_SAMPLE
    idx = _strided(len(a_["x"]), n)
    with torch.no_grad():
        af = S.encode(a_["x"][idx].to(S.device)).float()
        aq = S.encode(b_["x"][idx].to(S.device)).float()
        union = (af > 0) | (aq > 0)
        k = qd.span_rank(union, S.W_dec).cpu()
    ix = idx.numpy()
    return {"idx": idx, "lang": torch.as_tensor(np.asarray(a_["lang"])[ix].astype(np.int64)), "sent": torch.as_tensor(np.asarray(a_["sent"])[ix].astype(np.int64)),
            "pos": torch.as_tensor(np.asarray(a_["pos"])[ix].astype(np.int64)), "k": k, "n_union": union.sum(-1).cpu(), "rtol": qd.RTOL}


ISO_CHUNK = 32768        # rows per iso_rows call: iso_rows works in float64 with about four [n, d] temporaries, i.e. about 33 GB for the 442k eval tokens at once (the job has 40 GB of host RAM)


def iso_rows_chunked(rows, n_dx, dtype, chunk=None):
    """`q1_geometry.iso_rows` over contiguous row chunks, written into one float32 [N, d] tensor. The draw of a token depends only on (lang, sent, pos) (one generator per sentence, row `pos` of a
    standard-normal draw whose first rows do not depend on how many rows are drawn), so the result equals the unchunked call bitwise."""
    chunk = chunk or ISO_CHUNK
    x = rows["x"]
    out = torch.empty(x.shape, dtype=torch.float32)
    for i in range(0, len(x), chunk):
        sl = slice(i, i + chunk)
        out[sl] = qg.iso_rows(x[sl], n_dx[sl], rows["lang"][sl], rows["sent"][sl], rows["pos"][sl], SEEDS["iso_base"], dtype=dtype).float()
    return out


def ed_dtype(S, x):
    """The residual dtype of the model (bf16 on the GPU), probed on one row."""
    with torch.no_grad():
        b = S.eval_d["batches"][0]
        return S.lower_at(LAYER)(b["tokens"][:1].to(S.device)).dtype


# ------------------------------------------------------------------------------------------------ controls (dev statistic, groups, policy)
def dev_statistic(S, resid_fp, resid_q):
    """The dev statistic of the norm-matched controls: m_{l,f} from FP codes (`a_fp`) and INT4 codes (`a_q`) of the content rows of the FIT (dev) batches. `resid_fp[i]` / `resid_q[i]` are the layer-12 residuals
    of `fit_d['batches'][i]` in the FP and the INT4 state. Refuses eval data (leakage), BOS in the valid mask, and an all-zero statistic (identical states: mixed-up weight states)."""
    fd = S.fit_d
    acc = qc.DevStatAccumulator(S.W_dec, split=fd["split"])
    codes = list(S.run_codes)
    with torch.no_grad():
        for b, rf, rq in zip(fd["batches"], resid_fp, resid_q):
            v = b["valid"]
            if bool(v[:, 0].any()):
                raise ValueError("position 0 (BOS) is valid in a fit batch: BOS must never enter the dev statistic")
            a_fp = S.encode(rf[v].to(S.device)).float()
            a_q = S.encode(rq[v].to(S.device)).float()
            acc.add(codes[b["lang"]], a_fp, a_q)
    stat = acc.finalize()
    stat.m = {c: m.cpu() for c, m in stat.m.items()}
    dead = [c for c, m in stat.m.items() if not bool((m > 0).any())]
    if dead:
        raise GateError(f"the dev statistic is all zero for {dead}: the FP and INT4 codes are identical (FP/quantized states mixed up?)")
    return stat


def group_policy(S, run_codes):
    """(groups {code: (roster index, K64 group ids)}, policy dict). A language is in experiment E iff its manifest group `all` has at least 64 features (then K64 = the first 64, as in the old rescue jobs)."""
    groups, skipped = {}, {}
    for code in run_codes:
        members = list(S.man["groups"][code]["all"])
        if len(members) >= MIN_GROUP:
            if S.man["sizes"][code].get("K64") != K_GROUP:
                raise GateError(f"{code}: the manifest's K64 size is {S.man['sizes'][code].get('K64')}, expected {K_GROUP}")
            groups[code] = (S.roster_codes.index(code), members[:K_GROUP])
        else:
            skipped[code] = len(members)
    return groups, {"min_group": MIN_GROUP, "policy": POLICY_TEXT, "included": sorted(groups), "skipped": skipped}


def stage_Esel(ctx):
    S, fd = ctx.S, ctx.S.fit_d
    groups, policy = group_policy(S, ctx.run_codes)
    ctx.policy = policy
    enter_state(ctx, None)
    rf = resids(S, fd["batches"])
    enter_state(ctx, 4)
    rq = resids(S, fd["batches"])
    enter_state(ctx, None)
    stat = dev_statistic(S, rf, rq)
    del rf, rq
    ctx.store.save("Esel", "dev_statistic_q1.pt", {"split": stat.split, "definition": qc.STAT_DEFINITION, "m": dict(stat.m), "languages": list(ctx.run_codes)})   # the values the nm64 draws were matched on
    ctx.store.save_json("Esel", "controls_q1_policy.json", {**policy, "n_selective": {c: len(S.man["groups"][c]["all"]) for c in ctx.run_codes}})
    if groups:
        tmp = ctx.out / ".controls_q1.json.scratch"
        try:
            qc.write_controls_json(tmp, S.sel, groups, stat, R=N_DRAWS, M=3)
            obj = json.loads(tmp.read_text())
        finally:
            if tmp.exists():
                tmp.unlink()
        body = {k: v for k, v in obj.items() if k != "sha256"}
        if qc.payload_sha256(body) != obj["sha256"]:
            raise RuntimeError("controls_q1.json failed its own content hash")
        ctx.store.save_json("Esel", "controls_q1.json", obj)


# ------------------------------------------------------------------------------------------------ restoration stages
def ensure_donors(ctx):
    """FP donor caches (content rows at every split layer, BOS rows, SAE codes at the SAE layer), built once per process in a verified full-precision state."""
    if ctx.donors is not None:
        return ctx.donors
    S, ed = ctx.S, ctx.S.eval_d
    enter_state(ctx, None)
    donors = {}
    for L in [LAYER] + [x for x in S.layers if x != LAYER]:
        donors[L] = re_.LayerDonorCache.build(L, S.lower_at(L), ed["batches"], S.encode if L == LAYER else None, device=S.device)
    ctx.donors = donors
    ctx.log("donor caches built:", {L: len(c) for L, c in donors.items()})
    return donors


def gate_full_recovers(out):
    """Confound 6: the whole-residual patch must recover loss at INT4, otherwise the donor was built from the wrong state (abort). out: `evaluate_deltas` result."""
    gain = 0.0
    for (l, name), v in out["items"].items():
        if name == "full":
            gain += float((out["items"][(l, "none")]["nll"] - v["nll"]).sum())
    if not gain > 0:
        raise GateError(f"G-FULL: the whole-residual patch recovered {gain:.6g} nats in total at INT4 (must be > 0): donor built from the wrong state?")
    return {"ok": True, "total_gain_nats": gain}


def _run_from_dict(d):
    items = {k: {"nll": v["nll"].numpy(), "ntok": v["ntok"].numpy()} for k, v in d["items"].items()}
    return fa.Run(d["precision"], items, d["stats"], d["fidelity"], d["languages"], d["ids"])


def _family_configs(ctx, names):
    S = ctx.S
    cfgs = qd.restoration_configs(set(range(ctx.n_lang)), S.n_features, layers=S.layers, bos=True)
    if names is None:
        names = [f"full_L{L}" for L in S.layers]
    by = {c["name"]: c for c in cfgs}
    missing = [n for n in names if n not in by]
    if missing:
        raise ValueError(f"unknown restoration configurations {missing}")
    return [by[n] for n in names]


def stage_C_family(ctx, bits, fam, names):
    S, ed = ctx.S, ctx.S.eval_d
    cfgs = _family_configs(ctx, names)
    layers = [LAYER] + ([x for x in S.layers if x != LAYER] if fam == "layers" else [])
    donors = ensure_donors(ctx)
    enter_state(ctx, bits)
    out = re_.evaluate_deltas(ctx.lowers(layers), ctx.uppers(layers), S.encode, S.W_dec, ed["batches"], ed["n_sent"], cfgs, {L: donors[L] for L in layers},
                              decode=S.decode if fam == "bounds" else None, device=S.device)
    ctx.store.save(f"C_{fam}" if bits == 4 else f"C6_{fam}", f"restore_INT{bits}_{fam}.pt", _func_file(ctx, out, f"INT{bits}", fam))
    if fam != "bounds":
        gate_none(ctx, bits, fam, out)
    if fam == "bounds" and bits == 4:
        ctx.gates.run("G-FULL", gate_full_recovers, out)
        gate_bridge_stage(ctx, out)


def stage_E(ctx):
    S, ed = ctx.S, ctx.S.eval_d
    if not ctx.store.is_done("Esel"):
        raise RuntimeError("controls_q1.json has not been written (stage Esel is not done): the control restorations must come after it")
    cp = ctx.out / "controls_q1.json"
    pol = json.loads((ctx.out / "controls_q1_policy.json").read_text())
    ctx.policy = {k: pol[k] for k in ("min_group", "policy", "included", "skipped")}
    if not pol["included"]:
        ctx.log("experiment E: no language has 64 selective features, nothing to restore")
        return
    ctrl = json.loads(cp.read_text())
    body = {k: v for k, v in ctrl.items() if k != "sha256"}
    if qc.payload_sha256(body) != ctrl["sha256"]:
        raise RuntimeError("controls_q1.json does not match its embedded sha256")
    index = {c: i for i, c in enumerate(ctx.run_codes)}
    included = [c for c in ctx.run_codes if c in ctrl["languages"]]
    cfgs = fr.build_configs(S.man, ctx.run_codes, included, [], {"rescue": ["K64"], "n_controls": {"K64": N_DRAWS}}, n_features=S.n_features)
    for code in included:
        rec = ctrl["languages"][code]
        for r in range(N_DRAWS):
            cfgs.append({"name": f"rand64_{r}@{code}", "kind": "donor", "idx": torch.tensor(rec["rand64"][r], dtype=torch.long), "langs": {index[code]}})
            cfgs.append({"name": f"nm64_{r}@{code}", "kind": "donor", "idx": torch.tensor(rec["nm64"][r], dtype=torch.long), "langs": {index[code]}})
    donors = ensure_donors(ctx)
    enter_state(ctx, 4)
    out = re_.evaluate_deltas(ctx.lowers(), ctx.uppers(), S.encode, S.W_dec, ed["batches"], ed["n_sent"], cfgs, {LAYER: donors[LAYER]}, device=S.device)
    ctx.store.save("E", "restore_INT4_controls.pt", _func_file(ctx, out, "INT4", "controls"))
    gate_none(ctx, 4, "controls", out)


def gate_none(ctx, bits, family, out):
    """G-NONE (soft, stop and investigate): the `none` baseline that every family file recomputes must equal the bounds file's `none` bitwise (per sentence nll and ntok), because the paired contrasts
    between families (span - all, group - controls, ...) take each share from its own file. A mismatch means nondeterministic kernels, another node after a resume, or a family run in the wrong weight state;
    the analysis must then use the bounds file's `none` for every family and say so."""
    name = f"G-NONE:INT{bits}_{family}"
    ref_stage = "C_bounds" if bits == 4 else "C6_bounds"
    if not ctx.store.is_done(ref_stage):
        ctx.gates.record(name, None, {"skipped": f"{ref_stage} not run in this directory"}, abort=False)
        return
    ref = ctx.store.load(f"restore_INT{bits}_bounds.pt")
    differ = []
    for (l, n), v in out["items"].items():
        if n != "none":
            continue
        code = ctx.run_codes[l]
        r = ref["items"][f"{code}|none"]
        if not (torch.equal(v["nll"].cpu(), r["nll"]) and torch.equal(v["ntok"].cpu(), r["ntok"])):
            differ.append(code)
    ok = not differ
    ctx.gates.record(name, ok, {"reference": f"restore_INT{bits}_bounds.pt", "languages_differing": differ}, abort=False)
    if not ok:
        ctx.log(f"WARNING {name} failed: the {family} file's none baseline differs from the bounds file for {differ}")


def gate_bridge_stage(ctx, out_q):
    """G-BRIDGE (soft): the new `none` losses of FP and INT4 against the old job files (bitwise per sentence), and for a complete run the macro shares of all/error/full against 0.108 / -0.044 / 0.414."""
    S, g = ctx.S, ctx.gates
    if not S.bridge_ref:
        if S.require_refs and ctx.full_sentences:                     # the real job: a missing reference is a failed (soft) bridge, never a silent skip
            ctx.bridge_ok = False
            g.record("G-BRIDGE", False, {"missing": "func_lm_eval_FP.pt and/or func_lm_eval_INT4.pt not found in --bridge-ref-dir (prerequisite 6.1 step 3; exact file names)"}, abort=False)
            ctx.log("WARNING G-BRIDGE: reference files missing in", ctx.a.bridge_ref_dir)
            return
        g.record("G-BRIDGE", None, {"skipped": "no reference files (out/srw/q1_ref)"}, abort=False)
        return
    fp = ctx.store.load(FP_FILE)
    q = _func_file(ctx, out_q, "INT4", "bounds")
    new, old, bad_ids = {}, {}, []
    for label, d in (("FP", fp), ("INT4", q)):
        o = torch.load(S.bridge_ref[label], weights_only=False)
        for code in ctx.run_codes:
            n = len(ctx.ids[code])
            if list(o["ids"][code])[:n] != ctx.ids[code]:
                bad_ids.append(f"{label}|{code}")
            new[f"{label}|{code}"] = np.asarray(d["items"][f"{code}|none"]["nll"], dtype=np.float64)
            old[f"{label}|{code}"] = np.asarray(o["items"][f"{code}|none"]["nll"], dtype=np.float64)[:n]
    macro = None
    if S.bridge_check_macro and ctx.complete:
        run_q, run_fp = _run_from_dict(q), _run_from_dict(fp)
        macro = {}
        for name in ("all", "error", "full"):
            m = gs.share_table(run_q, run_fp, name)["macro"]
            macro[name] = None if m is None else m["point"]
        macro = {k: v for k, v in macro.items() if v is not None}
        res = cm.gate_bridge(new, old, macro)
    else:
        bitwise = set(new) == set(old) and all(np.array_equal(new[k], old[k]) for k in new)
        res = {"ok": bool(bitwise), "bitwise": bool(bitwise), "macro_ok": None, "macro": "skipped (subset run or macro check off)"}
    if bad_ids:
        res = {**res, "ok": False, "ids_differ": bad_ids}
    # diagnostics: with --max-sentences the batches differ from the old jobs', so a bitwise miss there is not by itself a fault
    res = {**res, "batching_identical_to_old_jobs": bool(ctx.full_sentences),
           "max_abs_diff": {k: float(np.max(np.abs(new[k] - old[k]))) if len(new[k]) == len(old[k]) and len(new[k]) else None for k in new}}
    ctx.bridge_ok = bool(res["ok"])
    g.record("G-BRIDGE", res["ok"], res, abort=False)
    if not res["ok"]:
        ctx.log("WARNING G-BRIDGE failed: stop and investigate before interpreting anything new:", res)


def stage_C6_ok(ctx):
    rem = fr.slurm_remaining_seconds()
    dur = sum((ctx.store.meta["stages_done"].get(f"C_{f}", {}).get("seconds") or 0.0) for f in INT4_FAMILIES)
    if not fr.next_precision_fits(rem, [dur] if dur else []):
        ctx.skipped_for_time.append("INT6 restoration")
        ctx.log("not starting C6: remaining", rem, "s is less than 1.1 times the INT4 restoration stage")
        return False
    return True


# ------------------------------------------------------------------------------------------------ meta, provenance, wandb
def _macro_median(geo, col):
    lang, v = geo["lang"].numpy(), geo[col].numpy().astype(np.float64)
    meds = [np.nanmedian(v[lang == l]) for l in np.unique(lang) if np.isfinite(v[lang == l]).any()]
    return float(np.median(meds)) if meds else float("nan")


def headline_metrics(ctx):
    """Point values for the wandb summary (the CIs and decision rules are WP5's job)."""
    out = {}
    for st in GEOMETRY_STATES:
        f = ctx.out / f"geometry_{st}.pt"
        if f.exists() and ctx.store.is_done("B"):
            geo = torch.load(f, weights_only=False)
            v = _macro_median(geo, "cos_r_e")
            if np.isfinite(v):
                out[f"headline/median_cos_r_e/{st}"] = v
            if st in ("INT4", "INT6"):
                den = float((geo["n_dr"].double() ** 2).sum())
                if den > 0:
                    out[f"headline/phi_flip_pool/{st}"] = float((geo["n_flip"].double() ** 2).sum()) / den
    bf = ctx.out / "restore_INT4_bounds.pt"
    if bf.exists() and ctx.store.is_done("C_bounds"):
        d = torch.load(bf, weights_only=False)
        run_q, run_fp = _run_from_dict(d), _run_from_dict(ctx.store.load(FP_FILE))
        for name in ("all", "error", "full"):
            tot = sum(float(-run_q.delta(c, name)[0].sum()) for c in ctx.run_codes)
            nt = sum(float(run_q.ntok(c).sum()) for c in ctx.run_codes)
            out[f"headline/rec_{name}_nats_per_token/INT4"] = tot / nt
            m = gs.share_table(run_q, run_fp, name)["macro"]
            if m is not None:
                out[f"headline/macro_share_point/{name}/INT4"] = m["point"]
    return out


def output_hashes(ctx):
    h = {}
    for p in sorted(ctx.out.iterdir()):
        if p.is_file() and p.name not in SKIP_HASH and not p.name.startswith(".") and not p.name.endswith(".log"):
            h[p.name] = _sha(p)
    return h


def _base_record(ctx):
    a = ctx.a
    return {"commit": a.commit, "snapshot": a.snapshot or Path(os.environ.get("REPO", "")).name or "unknown", "spec_sha256": cm.spec_sha256(), "code_sha256": cm.code_sha256s(),
            "args": _jsonable_args(a), "artifact_sha256": dict(ctx.S.artifacts), "expected_artifact_sha256": dict(ctx.S.expected_artifacts), "input_sha256": dict(ctx.S.inputs),
            "seeds": SEEDS, "versions": dict(ctx.S.versions), "slurm_job": os.environ.get("SLURM_JOB_ID"), "host": platform.node()}


def write_meta(ctx, complete, extra=None):
    controls_sha = None
    cp = ctx.out / "controls_q1.json"
    if cp.exists():
        controls_sha = json.loads(cp.read_text()).get("sha256")
    meta = {**_base_record(ctx), "precisions": [str(p) for p in ctx.precs], "languages": ctx.run_codes, "n_sentences": len(ctx.S.eval_d["ids"]), "stages": list(ctx.a.stages),
            "gates": ctx.gates.gates, "stages_done": ctx.store.meta["stages_done"], "complete": bool(complete), "e_policy": ctx.policy, "controls_sha256": controls_sha, "bridge_ok": ctx.bridge_ok,
            "skipped_for_time": ctx.skipped_for_time, "seconds": time.time() - ctx.t0, "peak_gpu_gb": _gpu_peak(), "error": ctx.error, "fingerprint": ctx.store.fingerprint, **(extra or {})}
    tmp = ctx.out / f".meta_q1.json.tmp{os.getpid()}"
    tmp.write_text(json.dumps(meta, indent=1, default=str) + "\n")
    os.replace(tmp, ctx.out / "meta_q1.json")
    return meta


def write_provenance(ctx):
    rec = {**_base_record(ctx), "argv": list(getattr(ctx.a, "argv", []) or []), "gates": ctx.gates.gates, "output_sha256": output_hashes(ctx), "layout": LAYOUT, "controls_sha256": json.loads(
        (ctx.out / "controls_q1.json").read_text()).get("sha256") if (ctx.out / "controls_q1.json").exists() else None, "finished_unix": time.time(),
        "note": "raw job output of J1 (spec 3.7). Hashes of the fetched copy must equal output_sha256 (verify after scp)."}
    tmp = ctx.out / f".provenance.json.tmp{os.getpid()}"
    tmp.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    os.replace(tmp, ctx.out / "provenance.json")
    return rec


def start_wandb(ctx, wandb_module):
    from g0_wandb import G0Logger
    base = _base_record(ctx)
    cfg = {"code_ref": ctx.a.commit, "experiment": "srw-q1", "slurm_job": os.environ.get("SLURM_JOB_ID", "local"), **{k: v for k, v in base.items() if k != "args"}, "args": base["args"],
           "stages": list(ctx.a.stages), "precisions": [str(p) for p in ctx.precs], "bootstrap": {k: v for k, v in SEEDS.items() if k.startswith("bootstrap")}}
    lg = G0Logger.start(project=ctx.a.wandb_project, name=f"srw-q1-{os.environ.get('SLURM_JOB_ID', 'local')}", config=cfg, out_dir=ctx.out, tags=("srw", "q1", "exploratory"), wandb_module=wandb_module)
    if lg.active:
        try:
            lg.run.config.update(json.loads(json.dumps(cfg, default=str)), allow_val_change=True)
        except Exception as e:  # noqa: BLE001
            print(f"[q1_run] wandb config update failed ({type(e).__name__}: {e}); continuing", file=sys.stderr)
    return lg


def finish_wandb(ctx, complete):
    lg = ctx.lg
    if lg is None or not lg.active:
        return
    try:
        s = {"complete": bool(complete), "bridge_ok": ctx.bridge_ok, "seconds_total": time.time() - ctx.t0, "peak_gpu_gb": _gpu_peak()}
        for name, rec in ctx.gates.gates.items():
            s[f"gates/{name}"] = rec["ok"]
        for name, rec in ctx.store.meta["stages_done"].items():
            s[f"seconds/{name}"] = rec.get("seconds")
        for name, sha in output_hashes(ctx).items():
            s[f"sha256/{name}"] = sha
        s.update(headline_metrics(ctx))
        lg.run.summary.update(s)
        lg.run.finish()
    except Exception as e:  # noqa: BLE001
        print(f"[q1_run] wandb summary failed ({type(e).__name__}: {e}); continuing", file=sys.stderr)


# ------------------------------------------------------------------------------------------------ the run
def run_q1(a, S, log=print, wandb_module=None):
    """Run the stages of `a.stages` on `S` (resuming a directory of the same fingerprint) and return the final meta dict. Any exception leaves meta_q1.json (complete false, error text), gates.json and the
    finished stages on disk and is re-raised."""
    ctx = make_context(a, S, log)
    ctx.lg = start_wandb(ctx, wandb_module)
    try:
        setup_gates(ctx)
        stages = set(a.stages)
        run_stage(ctx, "FP", stage_FP)
        if "B" in stages:
            run_stage(ctx, "B", stage_B)
        if "E" in stages:
            run_stage(ctx, "Esel", stage_Esel)
        did_restoration = False
        # the per-token SVD families (span, random) are by far the slowest and may not fit the time limit: the cheap families and E run first, so a time-out costs only those (resume finishes them)
        heavy = [f for f in INT4_FAMILIES if f in SVD_FAMILIES]
        if "C" in stages:
            for fam, names in INT4_FAMILIES.items():
                if fam not in heavy:
                    did_restoration |= run_stage(ctx, f"C_{fam}", stage_C_family, 4, fam, names)
        if "E" in stages:
            did_restoration |= run_stage(ctx, "E", stage_E)
        if "C" in stages:
            for fam in heavy:
                did_restoration |= run_stage(ctx, f"C_{fam}", stage_C_family, 4, fam, INT4_FAMILIES[fam])
        if a.optional_int6_restore and "C" in stages and 6 in ctx.precs and stage_C6_ok(ctx):
            for fam, names in INT6_FAMILIES.items():
                did_restoration |= run_stage(ctx, f"C6_{fam}", stage_C_family, 6, fam, names)
        # G-DONOR after the quantized passes; also when the restoration stages finished in an earlier invocation that ended before this gate (crash, time limit), so that it can never be skipped
        restored = [s for s in ctx.store.meta["stages_done"] if s == "E" or s.startswith(("C_", "C6_"))]
        if did_restoration or (restored and (ctx.gates.gates.get("G-DONOR") or {}).get("ok") is not True):
            donors = ensure_donors(ctx)
            enter_state(ctx, None)
            ctx.gates.run("G-DONOR", cm.gate_donor, ctx.lowers(list(donors)), S.eval_d["batches"], donors, S.encode, S.device, S.upper_at(LAYER), S.W_dec)
        enter_state(ctx, None)
        failed = sorted(k for k, v in ctx.gates.gates.items() if v.get("ok") is False and v.get("abort", True))
        if failed:                                                     # e.g. an aborting gate of an earlier invocation whose stages are done: never write complete over it
            raise GateError(f"aborting gate(s) failed and were not passed since: {failed}")
        write_meta(ctx, True)
        write_provenance(ctx)
        finish_wandb(ctx, True)
        return json.loads((ctx.out / "meta_q1.json").read_text())
    except BaseException as e:  # noqa: BLE001
        ctx.error = f"{type(e).__name__}: {e}"
        try:
            write_meta(ctx, False)
            write_provenance(ctx)
        finally:
            finish_wandb(ctx, False)
        raise


def main(argv=None):
    default_wandb_mode()
    a = parse_args(argv)
    check_args(a)
    t0 = time.time()
    log = lambda *m: print(f"[q1 {time.time() - t0:7.0f}s]", *m, flush=True)
    S = build_setup(a, log)
    run_q1(a, S, log=log)


if __name__ == "__main__":
    main()
