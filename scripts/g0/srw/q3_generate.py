"""SRW WP7 Q3: greedy generation under an SAE-feature edit (spec section 5.2). Pure functions: model access arrives as callables, so the toy model tests the exact code path of the job.

Every step recomputes lower -> edit -> upper on the WHOLE sequence (no KV cache), so the edit path is the teacher-forced one: `fi.apply_edit` at every non-BOS position (prompt and generated so far).
Greedy = argmax of float32 logits of the last position, ties to the lowest token id (deterministic on every device)."""
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_intervene as fi  # noqa: E402
from srw import common as cm  # noqa: E402

K = 64
N_CTRL = 3
STATE_BITS = {"FP": None, "INT4": 4, "INT6": 6}


@dataclass
class Condition:
    name: str
    kind: object                  # None (no edit), "ablate" or "sham"
    idx: object                   # 1-D LongTensor of SAE feature indices, or None


def state_bits(state):
    if state not in STATE_BITS:
        raise ValueError(f"unknown state {state!r}; choose from {list(STATE_BITS)}")
    return STATE_BITS[state]


def enter_state(state, restore, quantize, get_state, original_state):
    """Bring the model into `state` and prove it (G-STATE): restore() first; FP must then equal the saved original, a quantized state must differ from it. -> gate dict."""
    bits = state_bits(state)
    restore()
    if bits is None:
        return cm.gate_state(get_state(), original_state, "equal")
    quantize(bits)
    return cm.gate_state(get_state(), original_state, "differs")


def prompts_to_tensor(prompt_ids, bos):
    lens = {len(p) for p in prompt_ids}
    if len(lens) != 1:
        raise ValueError(f"prompts must have equal length (no padding), got {sorted(lens)}")
    t = torch.tensor(prompt_ids, dtype=torch.long)
    if not bool((t[:, 0] == bos).all()):
        raise ValueError("every prompt must start with BOS")
    return t


def _argmax_low(logits):
    m = logits.max(-1, keepdim=True).values
    ids = torch.arange(logits.shape[-1], device=logits.device)
    return torch.where(logits == m, ids, torch.full_like(ids, logits.shape[-1])).min(-1).values


def greedy_generate(lower, upper, encode, W_dec, prompts, n_new, cond, bos):
    """prompts [B, P] long (BOS at position 0, equal length) -> new tokens [B, n_new]. `cond`: None / Condition(kind None) = no edit; otherwise `fi.apply_edit` with that kind and group at layer-12 rows 1..end."""
    toks = prompts.clone()
    if not bool((toks[:, 0] == bos).all()):
        raise ValueError("every prompt must start with BOS")
    edit = cond is not None and cond.kind is not None
    new = []
    with torch.no_grad():
        for _ in range(n_new):
            resid = lower(toks)
            if edit:
                if W_dec.shape[1] != resid.shape[-1]:
                    raise ValueError(f"decoder width {W_dec.shape[1]} != residual width {resid.shape[-1]}")
                valid = torch.ones(resid.shape[:2], dtype=torch.bool, device=resid.device)
                valid[:, 0] = False                                            # BOS is never edited
                a = fi.encode_valid(resid, valid, encode)
                resid, _ = fi.apply_edit(resid, valid, a, W_dec, cond.idx, cond.kind)
            nxt = _argmax_low(upper(resid)[:, -1].float())
            new.append(nxt)
            toks = torch.cat([toks, nxt[:, None].to(toks.device)], 1)
    return torch.stack(new, 1)


def gate_sham_equals_none(lower, upper, encode, W_dec, prompts, n_new, idx, bos):
    """In-job gate (spec 5.3 #4): a `sham` edit of the group must reproduce `none` token for token."""
    a = greedy_generate(lower, upper, encode, W_dec, prompts, n_new, None, bos)
    b = greedy_generate(lower, upper, encode, W_dec, prompts, n_new, Condition("sham", "sham", idx), bos)
    if not torch.equal(a, b):
        raise cm.GateError("sham generation differs from none: the edit path changes the model even when it should be the identity")
    return {"ok": True}


def gate_rerun(lower, upper, encode, W_dec, prompts, n_new, cond, first, bos):
    """Rerun one batch; tokens must reproduce exactly (spec 5.3 #10; recorded as a warn gate by the runner)."""
    again = greedy_generate(lower, upper, encode, W_dec, prompts, n_new, cond, bos)
    if not torch.equal(again.cpu(), first.cpu()):
        raise cm.GateError("rerun of the batch did not reproduce the generated tokens")
    return {"ok": True}


def make_conditions(lang, manifest, k=K, n_ctrl=N_CTRL):
    """none, zero_K64 (first k of the language's own `all` group), ctrl0..ctrl{n_ctrl-1} (activity-matched control draws of the SAME language: size k, disjoint from the group). Raises on any mismatch."""
    if lang not in manifest["groups"] or lang not in manifest["controls"]:
        raise ValueError(f"{lang}: not in the groups manifest")
    grp = list(manifest["groups"][lang]["all"][:k])
    if len(grp) != k:
        raise ValueError(f"{lang}: group has {len(grp)} < {k} features")
    draws = manifest["controls"][lang].get(f"K{k}")
    if draws is None or len(draws) < n_ctrl:
        raise ValueError(f"{lang}: need {n_ctrl} control draws of size {k}")
    conds = [Condition("none", None, None), Condition(f"zero_K{k}", "ablate", torch.tensor(grp, dtype=torch.long))]
    for r in range(n_ctrl):
        d = list(draws[r])
        if len(d) != k or len(set(d)) != k:
            raise ValueError(f"{lang}: control draw {r} has {len(d)} features (need {k} distinct)")
        if set(d) & set(grp):
            raise ValueError(f"{lang}: control draw {r} overlaps the ablated group")
        conds.append(Condition(f"ctrl{r}", "ablate", torch.tensor(d, dtype=torch.long)))
    return conds


def generate_language(state, lang, prompts, conds, lower, upper, encode, W_dec, n_new, batch, bos, tok=None, device=None):
    """prompts: [{id, prompt_token_ids}] of one language; -> rows (condition-major, prompt order): state, lang, cond, prompt_id, prompt_token_ids, gen_token_ids, gen_text.
    The caller must have entered `state` (`enter_state`); the state name is only a label here."""
    state_bits(state)
    rows = []
    for c in conds:
        for s in range(0, len(prompts), batch):
            chunk = prompts[s:s + batch]
            t = prompts_to_tensor([p["prompt_token_ids"] for p in chunk], bos)
            if device is not None:
                t = t.to(device)
            out = greedy_generate(lower, upper, encode, W_dec, t, n_new, c, bos=bos).cpu().tolist()
            for p, o in zip(chunk, out):
                rows.append({"state": state, "lang": lang, "cond": c.name, "prompt_id": p["id"], "prompt_token_ids": list(p["prompt_token_ids"]), "gen_token_ids": o,
                             "gen_text": tok.decode(o, skip_special_tokens=False) if tok is not None else None})
    return rows


# ------------------------------------------------------------------------------------------------ resume: one file per (state, language)
def _part(out_dir, state, lang):
    return Path(out_dir) / "gen_parts" / state / f"{lang}.jsonl"


def pair_done(out_dir, state, lang):
    return _part(out_dir, state, lang).exists()


def write_pair(out_dir, state, lang, rows):
    p = _part(out_dir, state, lang)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.replace(tmp, p)
    return p


def merge_parts(out_dir, state, langs):
    """gen_<state>.jsonl in language order from the per-language parts; a missing part is an error."""
    out = Path(out_dir) / f"gen_{state}.jsonl"
    text = ""
    for l in langs:
        p = _part(out_dir, state, l)
        if not p.exists():
            raise FileNotFoundError(p)
        text += p.read_text()
    tmp = out.with_name(f".{out.name}.tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, out)
    return out
