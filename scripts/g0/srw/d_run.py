"""Experiment D (spec section 9.4): run a frozen entry point with the NOISE4 weight state (srw/d_noise.py) in place of GPTQ INT4, without editing the entry point. Same command line as
`gptq_ext/run_with_weights.py` plus `--noise-seed`; `--weights gptq` and `--gptq-freeze` are required, because the noise is scaled to the hash-checked GPTQ-v1 artifact.

  python srw/d_run.py --entry phase1_func_run:main --weights gptq --noise-seed 0 --gptq-freeze F --calibration-freeze C --calibration-text D -- <entry arguments, including --out and --precisions 4>"""
import argparse
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gptq_ext import run_with_weights as rww, states  # noqa: E402
from srw import d_noise  # noqa: E402


def patch_loader(args, out_dir, log, seed, hint=()):
    """As run_with_weights.patch_loader, with a NoiseQuantizer. -> the original build_namespace."""
    import their_code
    original = their_code.build_namespace

    def patched(extracted, env):
        env = original(extracted, env)
        lazy = d_noise.NoiseQuantizer(env, args, log, out_dir, seed)
        env["quantize_rtn_per_output_channel_tl"] = lazy
        if hint and "clone_state_to_cpu" in env:
            clone = env["clone_state_to_cpu"]

            def clone_and_prebuild(model):
                state = clone(model)
                lazy.prebuild(model, hint, state)
                return state
            env["clone_state_to_cpu"] = clone_and_prebuild
        return env
    their_code.build_namespace = patched
    return original


def main(argv=None):
    mine, theirs = rww.split_argv(list(sys.argv[1:] if argv is None else argv))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--entry", required=True); ap.add_argument("--noise-seed", type=int, required=True)
    states.add_weights_args(ap)
    a = ap.parse_args(mine)
    if a.weights != "gptq":
        raise SystemExit("the noise state is scaled to the GPTQ-v1 artifact: --weights gptq is required")
    if not a.gptq_freeze:
        raise SystemExit("--gptq-freeze is required: the noise must be scaled to the hash-checked GPTQ-v1 artifact")
    if not (a.calibration_freeze and a.calibration_text):
        raise SystemExit("--calibration-freeze and --calibration-text are required")
    out = rww.out_dir_of(theirs)
    if out is None:
        raise SystemExit("the entry point has no --out")
    hint = [b for b in rww.bits_hint(theirs) if b in states.ARTIFACT_BITS]
    if any(b != d_noise.NOISE_BITS for b in hint):
        raise SystemExit(f"the noise state exists for {d_noise.NOISE_BITS} bits only; the entry asks for {hint}")
    t0 = time.time(); log = lambda *m: print(f"[noise {time.time() - t0:7.0f}s]", *m, flush=True)
    patch_loader(a, out, log, a.noise_seed, hint)
    log("weights: NOISE4 seed", a.noise_seed, "(scaled to GPTQ-v1) entry:", a.entry, "out:", out)
    mod, func = a.entry.split(":")
    return getattr(importlib.import_module(mod), func)(theirs)


if __name__ == "__main__":
    main()
