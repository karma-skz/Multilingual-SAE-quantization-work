"""SRW WP7 Q3: frozen prompts for the output-language check (spec section 5.2).

Prompt = BOS + the first 16 content tokens of a FLORES devtest sentence; gold continuation = the next GOLD_LEN = 12 tokens (LID calibration only; the generated length is --n-new 32 in q3_run).
The same sentence ids in every language, ascending, chosen by the rule "at least PROMPT_LEN + GOLD_LEN = 28 content tokens in EVERY language". No fallback (Decision 2026-12-08, before any data: the 48/40 rule gave 7/19 of 300 ids). Needs the (gated) tokenizer: run on the Ada login node.
CLI: python -m srw.q3_prompts --flores-root R --roster reports/g0/phase1_languages.json --tokenizer google/gemma-2-2b --out scripts/g0/srw/prereg/prompts_q3.json"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
PROMPT_LEN, GOLD_LEN, N_PROMPTS = 16, 12, 100
MIN_TOKENS = PROMPT_LEN + GOLD_LEN
SPLIT = "devtest"


def eval_ids():
    """The 300 devtest ids of the old rescue jobs and of E1 (`common.EVAL`)."""
    import phase1_func_tasks as ft
    from srw import common as cm
    return ft.lm_ids(cm.EVAL["n_total"], cm.EVAL["n_pilot"], cm.EVAL["n_eval"], cm.EVAL["seed"])["eval"]


def select_prompt_ids(lens, ids, n_prompts=N_PROMPTS, prompt_len=PROMPT_LEN, gold_len=GOLD_LEN):
    """lens: {lang: [content-token count per id, aligned with `ids`]}; ids ascending. First n_prompts ids with >= prompt_len + gold_len tokens in every language; raises if fewer qualify (no fallback).
    -> {ids, min_tokens, gold_len, n_qualifying}."""
    ids = list(ids)
    if ids != sorted(set(ids)):
        raise ValueError("ids must be strictly ascending")
    for l, v in lens.items():
        if len(v) != len(ids):
            raise ValueError(f"{l}: {len(v)} lengths for {len(ids)} ids")
    m = prompt_len + gold_len
    ok = [i for k, i in enumerate(ids) if all(lens[l][k] >= m for l in lens)]
    if len(ok) < n_prompts:
        raise ValueError(f"only {len(ok)} ids have >= {m} tokens in every language; need {n_prompts}")
    return {"ids": ok[:n_prompts], "min_tokens": m, "gold_len": gold_len, "n_qualifying": len(ok)}


def build_prompts(tok, lines_by_lang, ids, n_prompts=N_PROMPTS, split=SPLIT, codes=None, **sel_kw):
    """lines_by_lang: {code: all lines of the FLORES split}; ids index into them. Only `devtest` is accepted (dev is the fit/selection split)."""
    if split != SPLIT:
        raise ValueError(f"prompts come from FLORES {SPLIT}, not {split!r}")
    codes = list(codes or lines_by_lang)
    missing = [c for c in codes if c not in lines_by_lang]
    if missing:
        raise ValueError(f"no lines for {missing}")
    bos = tok.bos_token_id
    enc = {c: {i: list(tok.encode(lines_by_lang[c][i], add_special_tokens=False)) for i in ids} for c in codes}
    sel = select_prompt_ids({c: [len(enc[c][i]) for i in ids] for c in codes}, ids, n_prompts=n_prompts, **sel_kw)
    pl, gl = sel_kw.get("prompt_len", PROMPT_LEN), sel["gold_len"]
    prompts = {c: [{"id": i, "prompt_token_ids": [bos] + enc[c][i][:pl], "gold_token_ids": enc[c][i][pl:pl + gl], "n_chars": len(lines_by_lang[c][i])} for i in sel["ids"]] for c in codes}
    doc = {"schema": "q3_prompts_v1", "split": split, "bos_id": bos, "prompt_len": pl, "gold_len": gl, "min_tokens": sel["min_tokens"], "n_qualifying": sel["n_qualifying"],
           "languages": codes, "ids": sel["ids"], "prompts": prompts}
    verify_prompts(doc, tok=tok, lines_by_lang=lines_by_lang)
    return doc


def verify_prompts(doc, tok=None, lines_by_lang=None):
    """Structure always; with tok + lines_by_lang also re-tokenises the source sentence of every prompt (catches wrong language, wrong split, shifted or overlapping continuation)."""
    if doc.get("split") != SPLIT:
        raise ValueError(f"split is {doc.get('split')!r}, expected {SPLIT!r}")
    pl, gl, bos = doc["prompt_len"], doc["gold_len"], doc["bos_id"]
    langs = doc["languages"]
    if set(doc["prompts"]) != set(langs):
        raise ValueError("prompt languages differ from the declared languages")
    ids = doc["ids"]
    if ids != sorted(set(ids)):
        raise ValueError("ids not ascending")
    for c in langs:
        if [p["id"] for p in doc["prompts"][c]] != ids:
            raise ValueError(f"{c}: sentence ids differ from the common id list")
        for p in doc["prompts"][c]:
            pr, g = p["prompt_token_ids"], p["gold_token_ids"]
            if len(pr) != pl + 1 or pr[0] != bos:
                raise ValueError(f"{c}/{p['id']}: prompt must be BOS + {pl} tokens")
            if len(g) != gl:
                raise ValueError(f"{c}/{p['id']}: gold continuation has {len(g)} tokens, expected {gl}")
            if tok is not None and lines_by_lang is not None:
                full = list(tok.encode(lines_by_lang[c][p["id"]], add_special_tokens=False))
                if pr[1:] != full[:pl] or g != full[pl:pl + gl]:
                    raise ValueError(f"{c}/{p['id']}: prompt/continuation is not the prefix/next slice of the tokenised source sentence (wrong language, split, or overlapping split)")
    return True


def prompts_sha256(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--flores-root", required=True)
    ap.add_argument("--roster", required=True)
    ap.add_argument("--tokenizer", default="google/gemma-2-2b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-prompts", type=int, default=N_PROMPTS)
    a = ap.parse_args(argv)
    import phase1_data as pd_
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    codes = [r["code"] for r in pd_.load_roster(a.roster)]
    lines = {c: pd_.read_flores_split(a.flores_root, c, SPLIT, expect=1012) for c in codes}
    doc = build_prompts(tok, lines, eval_ids(), n_prompts=a.n_prompts, split=SPLIT, codes=codes)
    doc["tokenizer"] = a.tokenizer
    doc["sha256_without_this_field"] = prompts_sha256({k: v for k, v in doc.items() if k != "sha256_without_this_field"})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False) + "\n")
    print(json.dumps({k: doc[k] for k in ("min_tokens", "gold_len", "n_qualifying", "sha256_without_this_field")}))


if __name__ == "__main__":
    main()
