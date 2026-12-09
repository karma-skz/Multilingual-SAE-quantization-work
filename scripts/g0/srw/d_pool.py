"""Experiment D (spec section 9.4): GPTQ calibration pools for new calibration draws. Same rules as the frozen pool (`gptq_ext/calibration.py`, unchanged) except the article-order salt.

The frozen builder reads the module-level `SALT` at call time (it orders the articles and is recorded in the freeze's `parameters.salt`), so this wrapper sets it, runs the frozen `main` with every other
argument unchanged, and restores it. Run on the Ada login node, like the original pool build:
  python -m srw.d_pool --salt gptq-calibration-v1-seed2 --download --shards-dir /tmp/karma_shards --flores-root <flores200_dataset> --text-dir <dir> --freeze-out <json> --external-freeze <json> --commit <c>"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gptq_ext import calibration  # noqa: E402

V1_SALT = "gptq-calibration-v1"


def main(argv=None, _main=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--salt", required=True)
    own, rest = ap.parse_known_args(argv)
    if own.salt == V1_SALT:
        raise SystemExit(f"--salt {V1_SALT} is the frozen pool; a new calibration draw needs another salt")
    old = calibration.SALT
    calibration.SALT = own.salt
    try:
        return (_main or calibration.main)(rest)
    finally:
        calibration.SALT = old


def passage_overlap(freeze_a, freeze_b):
    """Per language present in both freezes: Jaccard index of the article ids of their passages."""
    out = {}
    for code, la in freeze_a["languages"].items():
        lb = freeze_b["languages"].get(code)
        if lb is None:
            continue
        a = {p["article_id"] for p in la["passages"]}; b = {p["article_id"] for p in lb["passages"]}
        out[code] = len(a & b) / len(a | b) if a | b else float("nan")
    return out


if __name__ == "__main__":
    main()
