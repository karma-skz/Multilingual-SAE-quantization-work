"""SRW WP0: shared utilities of the Q1/Q2/Q3 runners (spec docs/superpowers/plans/2026-12-08-q1-q2-q3-experiment-specs.md, sections 2 and 8).

  * seeds and hashes: `seed_for` (sha256, as `phase1_func_run._seed`), `spec_sha256`, `code_sha256s`, `fingerprint`;
  * `StageStore`: atomic result files, per-stage completion with sha256, resume only under an identical fingerprint;
  * `load_stack`: the setup of `phase1_func_run.main` (their frozen functions, TransformerLens model, Gemma Scope SAE) through `their_code.build_namespace` looked up at call time, so that the
    `gptq_ext/run_with_weights.py` patch (a LazyQuantizer in `env`, artifact prebuild inside `clone_state_to_cpu`) takes effect; `lower_at(L)` / `upper_at(L)` split at `blocks.L.hook_resid_post`;
  * `eval_data` / `fit_data`: the exact batches of spec 2.2 (FLORES devtest ids E for evaluation, dev ids F for fitting and selection);
  * the gates of spec 2.7 (G-SPLIT, G-HOOK, G-THR, G-FVU, G-ART, G-STATE, G-DONOR, G-DISJ, G-BRIDGE, G-ID) and `GateRecorder`, which writes `gates.json` BEFORE a failed gate raises.
Nothing here edits or reimplements the pinned files (spec 0.1): they are imported."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_data as pd_  # noqa: E402
import phase1_func_run as fr  # noqa: E402
import phase1_func_tasks as ft  # noqa: E402
import phase1_lib as p1  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SPEC_PATH = REPO / "docs" / "superpowers" / "plans" / "2026-12-08-q1-q2-q3-experiment-specs.md"
LAYER = 12
GateError = fr.GateError
# sha256-pinned by reports/functional_validation/evaluation_freeze_lm.json (the first five) or imported unchanged by the SRW code: never edited
PINNED = ("scripts/g0/phase1_func_run.py", "scripts/g0/phase1_func_intervene.py", "scripts/g0/phase1_func_groups.py", "scripts/g0/phase1_func_tasks.py", "scripts/g0/phase1_lib.py",
          "scripts/g0/phase1_func_analysis.py", "scripts/g0/phase1_data.py")
EVAL = {"split": "devtest", "n_total": 1012, "n_pilot": 150, "n_eval": 300, "seed": 0}   # = ft.lm_ids(1012, 150, 300, 0)["eval"], the ids of the old rescue jobs
FIT = {"split": "dev", "n_total": 997, "n_pilot": 0, "n_eval": 300, "seed": 0}             # = ft.lm_ids(997, 0, 300, 0)["eval"]
BRIDGE_TARGETS = {"all": 0.108, "error": -0.044, "full": 0.414}


class FingerprintError(RuntimeError):
    """The output directory belongs to a run with another fingerprint (arguments, spec, code or artifacts changed): use a new --out."""


# ------------------------------------------------------------------------------------------------ seeds and hashes
def seed_for(*parts):
    """Deterministic integer seed from (base, language, batch index, configuration name, ...): identical to `phase1_func_run._seed` (sha256 of the ':'-joined parts, first 12 hex digits)."""
    return fr._seed(*parts)


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def spec_sha256(path=None):
    return _sha_file(Path(path) if path is not None else SPEC_PATH)


def code_sha256s(extra=()):
    """{repo-relative path: sha256} of every scripts/g0/srw/*.py, the pinned files and `extra` (paths relative to the repo or absolute)."""
    paths = sorted((REPO / "scripts/g0/srw").glob("*.py")) + [REPO / p for p in PINNED] + [Path(p) if Path(p).is_absolute() else REPO / p for p in extra]
    out = {}
    for p in paths:
        out[str(p.relative_to(REPO))] = _sha_file(p)
    return out


def fingerprint(args, spec, code, artifacts):
    """sha256 over the arguments, the spec hash, the code hashes and the artifact hashes (canonical JSON): a run can resume only into a directory written under the same fingerprint."""
    blob = json.dumps({"args": args, "spec": spec, "code": code, "artifacts": artifacts}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ stage store
class StageStore:
    """Result files of a job, written atomically (temp file + `os.replace`), and `stages.json` with the fingerprint and, per finished stage, its files with sha256 and timing.
    `is_done(stage)` is true only if the stage was marked done under this fingerprint AND every one of its files still exists with the recorded hash."""
    META = "stages.json"

    def __init__(self, out_dir, fingerprint):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self._pending = {}
        p = self.dir / self.META
        if p.exists():
            meta = json.loads(p.read_text())
            if meta.get("fingerprint") != fingerprint:
                raise FingerprintError(f"{self.dir} was written under another fingerprint ({str(meta.get('fingerprint'))[:12]} vs {fingerprint[:12]}); use a new --out")
            self.meta = meta
        else:
            self.meta = {"fingerprint": fingerprint, "stages_done": {}}
            self._write_meta()

    def _atomic(self, name, writer):
        target = self.dir / name
        tmp = self.dir / f".{name}.tmp{os.getpid()}"
        try:
            writer(tmp)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink()
        return target

    def _write_meta(self):
        self._atomic(self.META, lambda t: t.write_text(json.dumps(self.meta, indent=1, default=str) + "\n"))

    def save(self, stage, name, obj):
        self._atomic(name, lambda t: torch.save(obj, t))
        self._pending.setdefault(stage, [])
        if name not in self._pending[stage]:
            self._pending[stage].append(name)

    def save_json(self, stage, name, obj):
        self._atomic(name, lambda t: t.write_text(json.dumps(obj, indent=1, default=str) + "\n"))
        self._pending.setdefault(stage, [])
        if name not in self._pending[stage]:
            self._pending[stage].append(name)

    def load(self, name):
        return torch.load(self.dir / name, weights_only=False)

    def mark_done(self, stage, seconds=None, extra=None):
        files = list(self._pending.get(stage, []))
        self.meta["stages_done"][stage] = {"files": files, "sha256": {n: _sha_file(self.dir / n) for n in files}, "seconds": seconds, **(extra or {})}
        self._write_meta()

    def stages_done(self):
        return [s for s in self.meta["stages_done"] if self.is_done(s)]

    def is_done(self, stage):
        rec = self.meta["stages_done"].get(stage)
        if rec is None:
            return False
        for n in rec["files"]:
            p = self.dir / n
            if not p.exists() or _sha_file(p) != rec["sha256"][n]:
                return False
        return True


# ------------------------------------------------------------------------------------------------ model stack
def lower_at(model, L):
    """Tokens -> residual stream at `blocks.L.hook_resid_post` (exactly the split of `phase1_func_run.main`: stop_at_layer = L + 1)."""
    return lambda tokens: model(tokens, stop_at_layer=L + 1)


def upper_at(model, L):
    """Residual at `blocks.L.hook_resid_post` -> logits (start_at_layer = L + 1)."""
    return lambda resid: model(resid, start_at_layer=L + 1)


def sae_hook_name(sae):
    """The hook the SAE declares (`cfg.hook_name`, or `cfg.metadata.hook_name` in newer sae-lens), or None if neither exists. The assert in `phase1_func_run.main` is vacuous when this is None, so the runners
    also use the independent `gate_hook`."""
    cfg = getattr(sae, "cfg", None)
    h = getattr(cfg, "hook_name", None)
    if h:
        return h
    return getattr(getattr(cfg, "metadata", None), "hook_name", None) or None


class Stack:
    """Everything a runner needs from the loaded model; callables use the CURRENT weight state of `model` (full precision after `restore()`, quantized after `quantize(bits)`)."""
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def lower_at(self, L):
        return lower_at(self.model, L)

    def upper_at(self, L):
        return upper_at(self.model, L)


def load_stack(args, tc=None, pr=None, device=None, modules=None, layer=LAYER):
    """Mirror of the setup in `phase1_func_run.main`: verify their functions against the frozen manifest, build the namespace (`tc.build_namespace` is read from the module at call time so that the weight wrapper's patch
    applies), load model and SAE, store `env["original_state_cpu"] = env["clone_state_to_cpu"](model)` immediately (the wrapper prebuilds the GPTQ artifacts inside that call, while the model is still full precision).
    tc / pr / modules are injectable for tests; `args` is accepted for symmetry with the runners (unused here)."""
    torch.set_grad_enabled(False)
    injected = tc is not None
    if tc is None:
        import their_code as tc
    if pr is None:
        import phase1_run as pr
    if modules is None and injected:
        modules = {}                                                         # tests: no heavy imports
    if modules is None:
        import gc
        from tqdm.auto import tqdm
        from transformer_lens import HookedTransformer
        from sae_lens import SAE
        modules = {"np": np, "tqdm": tqdm, "gc": gc, "HookedTransformer": HookedTransformer, "SAE": SAE}
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    env = {"torch": torch, "DEVICE": dev, "WORK_DEVICE": dev, "BATCH_SIZE": 1, "FIRING_THRESHOLD": 0.001, **modules}
    ex = tc.extract_functions(tc.PRISTINE, tc.THEIR_FUNCTIONS)
    tc.verify_hashes(ex, json.loads(tc.MANIFEST.read_text())["functions"])
    tc.build_namespace(ex, env)
    model, model_name = env["load_gemma_tl_model"](pr.MODEL_CANDIDATES)
    sae = env["load_sae_compat"](pr.SAE_RELEASE, pr.SAE_ID, dev)
    hook = sae_hook_name(sae)
    want = f"blocks.{layer}.hook_resid_post"
    if hook is not None and hook != want:
        raise GateError(f"the SAE declares hook {hook!r}, expected {want!r}")
    if sae.cfg.d_in != model.cfg.d_model:
        raise GateError(f"SAE input width {sae.cfg.d_in} != model width {model.cfg.d_model}")
    env["model_work"] = model
    state = env["clone_state_to_cpu"](model)
    env["original_state_cpu"] = state
    tok = model.tokenizer
    bos = tok.bos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    quant = env["quantize_rtn_per_output_channel_tl"]                      # the LazyQuantizer under the weight wrapper, Duan's RTN function otherwise (new runners always run under the wrapper)
    return Stack(model=model, model_name=model_name, sae=sae, tok=tok, bos=bos, pad=pad, device=dev, env=env, original_state_cpu=state, declared_hook=hook, hook=want, layer=layer,
                 W_dec=sae.W_dec, n_features=int(sae.cfg.d_sae), full=lambda tokens: model(tokens), encode=lambda x: env["encode_sae"](sae, x), decode=lambda a: sae.decode(a),
                 restore=env["restore_model_work"], quantize=lambda bits: quant(model, bits=bits))


# ------------------------------------------------------------------------------------------------ data
def load_codes(roster_path):
    return [r["code"] for r in pd_.load_roster(roster_path)]


def _data(cfg, tok, flores_root, codes, bos, pad, languages=None, max_sentences=None, batch_size=32, max_tokens=1024):
    names = [c for c in codes if not languages or c in set(languages)]
    ids = ft.lm_ids(cfg["n_total"], cfg["n_pilot"], cfg["n_eval"], cfg["seed"])["eval"]
    if max_sentences:
        ids = ids[:max_sentences]
    data, lines = {}, {}
    for i, code in enumerate(names):
        all_lines = pd_.read_flores_split(flores_root, code, cfg["split"], cfg["n_total"])
        lines[code] = [all_lines[j] for j in ids]
        data[i] = pd_.encode_sentences(tok, lines[code])
    batches = p1.make_batches(data, bos, "mask", pad, 256, batch_size, max_tokens)
    return {"codes": names, "ids": ids, "data": data, "batches": batches, "n_sent": {i: len(v) for i, v in data.items()}, "lines": lines, "split": cfg["split"]}


def eval_data(tok, flores_root, codes, bos, pad, languages=None, max_sentences=None, batch_size=32, max_tokens=1024):
    """The evaluation batches of spec 2.2: FLORES devtest ids `lm_ids(1012, 150, 300, 0)["eval"]`, `make_batches(data, bos, "mask", pad, 256, 32, 1024)`, data keyed by the index within the run's languages (roster order)."""
    return _data(EVAL, tok, flores_root, codes, bos, pad, languages, max_sentences, batch_size, max_tokens)


def fit_data(tok, flores_root, codes, bos, pad, languages=None, max_sentences=None, batch_size=32, max_tokens=1024):
    """The fit/selection batches of spec 2.2: FLORES dev ids `lm_ids(997, 0, 300, 0)["eval"]`, same batching."""
    return _data(FIT, tok, flores_root, codes, bos, pad, languages, max_sentences, batch_size, max_tokens)


def _norm_ws(s):
    return " ".join(s.split())


def check_disjoint(dev_lines, test_lines):
    """G-DISJ: {language: [strings]} of the fit ids and of the eval ids; ok iff no dev string equals a devtest string after whitespace normalisation (in that language)."""
    overlaps = {}
    for code in dev_lines:
        n = len({_norm_ws(s) for s in dev_lines[code]} & {_norm_ws(s) for s in test_lines.get(code, [])})
        if n:
            overlaps[code] = n
    return {"ok": not overlaps, "overlaps": overlaps}


# ------------------------------------------------------------------------------------------------ gates
class GateRecorder:
    """Collects the gates in `gates.json` (rewritten after every gate, before any failure is raised)."""
    def __init__(self, path):
        self.path = Path(path)
        self.gates, self._soft = {}, []
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self):
        tmp = self.path.with_name(f".{self.path.name}.tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.gates, indent=1, default=str) + "\n")
        os.replace(tmp, self.path)

    def record(self, name, ok, detail=None, abort=True):
        self.gates[name] = {"ok": ok, "abort": abort, "detail": detail}
        self._write()
        if ok is False:
            if abort:
                raise GateError(f"{name} failed: {detail}")
            self._soft.append(name)
        return ok

    def run(self, name, fn, *a, abort=True, **kw):
        """Call a gate function; its result dict (or its GateError) is recorded under `name` before an abort is raised."""
        try:
            res = fn(*a, **kw)
        except GateError as e:
            self.record(name, False, str(e), abort=True)
            raise
        ok = res.get("ok", True) if isinstance(res, dict) else True
        self.record(name, ok, res, abort=abort)
        return res

    def failed_soft(self):
        return list(self._soft)


def gate_split(full, lower, upper, encode, W_dec, tokens, valid, idx):
    """G-SPLIT: `phase1_func_run.run_gates` (split equals full forward bitwise, identity edits bitwise for 16-bit residuals). Raises GateError."""
    return fr.run_gates(full, lower, upper, encode, W_dec, tokens, valid, idx)


def gate_hook(model, lower, tokens, layer=LAYER):
    """G-HOOK: the activation cached at `blocks.<layer>.hook_resid_post` equals `lower(tokens)` bitwise; independent of what the SAE config declares."""
    name = f"blocks.{layer}.hook_resid_post"
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens, names_filter=name)
        ok = torch.equal(cache[name], lower(tokens))
    if not ok:
        raise GateError(f"{name}: the cached hook activation differs from the lower stack's output (wrong split point?)")
    return {"ok": True, "hook": name}


def gate_threshold(sae_threshold, csv_path, a):
    """G-THR: `sae.threshold` equals the local CSV to float32 equality, and every non-zero code in `a` ([N, F]) is >= its feature's threshold."""
    import extract_sae_thresholds as xt
    ref = torch.from_numpy(xt.read_thresholds(csv_path))
    thr = sae_threshold.detach().float().cpu()
    if thr.shape != ref.shape or not torch.equal(thr, ref):
        raise GateError("sae.threshold differs from the thresholds CSV")
    a = a.detach().float().cpu()
    bad = int(((a > 0) & (a < ref[None, :])).sum())
    if bad:
        raise GateError(f"{bad} active codes lie below their feature's threshold (not JumpReLU output?)")
    return {"ok": True, "n_features": int(ref.numel()), "n_active_checked": int((a > 0).sum())}


def read_fvu_reference(csv_path, precision="FP"):
    import csv
    with open(csv_path, newline="") as f:
        return {r["language"]: float(r["fvu"]) for r in csv.DictReader(f) if r["precision"] == precision}


def gate_fvu(fvu_by_lang, ref_csv, languages=None, rtol=1e-4, complete=True):
    """G-FVU: the FP per-language FVU of the eval set equals `analysis_gptq_rescue/fidelity.csv` to a relative 1e-4. Only meaningful on the full 300 ids: with `complete=False` (a smoke subset) the gate is skipped
    (ok None) and the caller must say so in the report."""
    if not complete:
        return {"ok": None, "skipped": "subset of the sentences: the 300-sentence reference FVU cannot be reproduced"}
    ref = read_fvu_reference(ref_csv)
    langs = list(languages) if languages is not None else list(fvu_by_lang)
    worst = 0.0
    for c in langs:
        if c not in fvu_by_lang:
            raise GateError(f"G-FVU: no measured FVU for {c}")
        if c not in ref:
            raise GateError(f"G-FVU: {c} is not in the reference file")
        rel = abs(fvu_by_lang[c] - ref[c]) / abs(ref[c])
        worst = max(worst, rel)
        if rel > rtol:
            raise GateError(f"G-FVU: {c}: measured {fvu_by_lang[c]!r} vs reference {ref[c]!r} (relative {rel:.2e} > {rtol:g}): wrong SAE, layer, normalisation or data?")
    return {"ok": True, "max_relative_difference": worst, "n_languages": len(langs)}


def gate_state(current, original, expect):
    """G-STATE: `expect` = "differs" (after quantize: at least one parameter differs from the saved original) or "equal" (after restore: all equal). `current`/`original`: {name: tensor}."""
    if expect not in ("differs", "equal"):
        raise ValueError("expect must be 'differs' or 'equal'")
    if set(current) != set(original):
        raise GateError("G-STATE: the parameter names differ")
    n_diff = sum(0 if torch.equal(current[k].detach().cpu(), original[k].detach().cpu()) else 1 for k in original)
    if expect == "differs" and n_diff == 0:
        raise GateError("G-STATE: the model equals the original weights, so quantize() changed nothing")
    if expect == "equal" and n_diff:
        raise GateError(f"G-STATE: {n_diff} parameters differ from the original after restore()")
    return {"ok": True, "n_parameters_differing": n_diff, "expect": expect}


def gate_artifact(actual, expected):
    """G-ART / G-ART6: artifact sha256 equals the frozen value."""
    if actual != expected:
        raise GateError(f"artifact sha256 {actual} != frozen {expected}")
    return {"ok": True, "sha256": actual}


def gate_donor(lower, batches, caches, encode=None, device=None, upper=None, W_dec=None):
    """G-DONOR: (1) in the CURRENT (full-precision) state, rebuilding every donor cache gives bitwise the stored rows; (2) with `upper` and `W_dec`: the donor patches `full` and `all` on the first batch reproduce
    `none` bitwise (a patch with the model's own rows changes nothing). `lower`: a callable (single cache) or {layer: callable}."""
    from srw import restore_engine as re_
    caches = dict(caches)
    lowers = lower if isinstance(lower, dict) else {next(iter(caches)): lower}
    if not isinstance(lower, dict) and len(caches) != 1:
        raise ValueError("several donor caches need a {layer: lower} dict")
    for L, cache in caches.items():
        cache.verify(lowers[L], batches, encode if cache.has_codes else None, device)
    if upper is not None and W_dec is not None and LAYER in caches:
        one = [batches[0]]
        sub = caches[LAYER].subset([0])
        cfgs = [{"name": "full", "delta_fn": lambda c: c.dx, "langs": {batches[0]["lang"]}}, {"name": "all", "delta_fn": lambda c: c.dr, "langs": {batches[0]["lang"]}}]
        out = re_.evaluate_deltas(lowers[LAYER], upper, encode, W_dec, one, {batches[0]["lang"]: int(one[0]["sent"].max()) + 1}, cfgs, sub, device=device)
        l = batches[0]["lang"]
        for n in ("full", "all"):
            if not torch.equal(out["items"][(l, n)]["nll"], out["items"][(l, "none")]["nll"]):
                raise GateError(f"G-DONOR: patching the FP model with its own '{n}' rows changed the loss")
    return {"ok": True, "layers": sorted(caches)}


def gate_bridge(new_nll, old_nll, macro=None, targets=None, tol=0.002):
    """G-BRIDGE (stop and investigate, never an abort): per-sentence `none` NLL of every state equals the old files bitwise ({label: array}), and the macro shares of all/error/full reproduce the
    0.108 / -0.044 / 0.414 targets within `tol`. -> dict with ok, bitwise, macro_ok, macro_off."""
    targets = targets or BRIDGE_TARGETS
    bitwise = set(new_nll) == set(old_nll) and all(np.array_equal(np.asarray(new_nll[k]), np.asarray(old_nll[k])) for k in new_nll)
    off = [k for k, t in targets.items() if macro is not None and (k not in macro or abs(macro[k] - t) > tol)]
    macro_ok = macro is not None and not off
    return {"ok": bool(bitwise and macro_ok), "bitwise": bool(bitwise), "macro_ok": bool(macro_ok), "macro_off": off, "tol": tol}


def gate_identity(dx, dr, de, tol=1e-4):
    """G-ID: max over tokens of |dx - dr - de| / |dx| < tol (the SAE split of the perturbation is exact)."""
    dx, dr, de = dx.double(), dr.double(), de.double()
    n = dx.norm(dim=-1)
    keep = n > 0
    worst = float(((dx - dr - de).norm(dim=-1)[keep] / n[keep]).max()) if bool(keep.any()) else 0.0
    if worst >= tol:
        raise GateError(f"G-ID: max relative |dx - dr - de| = {worst:.3e} >= {tol:g}")
    return {"ok": True, "max_relative_error": worst}
