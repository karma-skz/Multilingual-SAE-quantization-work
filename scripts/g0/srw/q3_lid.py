"""SRW WP7 Q3: language ID of generated continuations with GlotLID v3 (fastText), CPU only (spec sections 5.2, 5.3, 5.8).

Rules that matter for validity: only the continuation is classified (never the prompt, never BOS/EOS/pad); text is cut at the first EOS; too-short, degenerate and low-confidence texts get their
own categories and are never scored as confident; the FLORES-code -> GlotLID-label map is checked against `model.get_labels()` and raises on anything missing (no identity fallback).
The fastText model is passed in (`Lid(model)`), so tests use a stub; `load_model(path)` imports fasttext lazily (separate venv, OPEN-4)."""
import json
from pathlib import Path

PREFIX = "__label__"
MIN_CHARS = 10
MIN_DISTINCT_RATIO = 0.25
MIN_PROB = 0.5
NONTARGET_UNCONFIDENT = ("low_confidence", "too_short", "degenerate")
CATEGORIES = ("target", "sibling", "other_same_script", "other_script", "low_confidence", "too_short", "degenerate")


def _strip(label):
    return label[len(PREFIX):] if label.startswith(PREFIX) else label


def _script(label):
    return label.rsplit("_", 1)[-1]


# ------------------------------------------------------------------------------------------------ labels
def resolve_label_map(codes, doc, model_labels, overrides=None):
    """{FLORES code: GlotLID label} for `codes`. `doc` = prereg/q3_glotlid_labels.json content; `overrides` (e.g. from the CLI after manual verification) win and must be logged by the caller.
    Raises ValueError for: a code without an entry, a null label, a label not in `model_labels`, two codes sharing a label."""
    have = {_strip(l) for l in model_labels}
    overrides = overrides or {}
    out, problems = {}, []
    for c in codes:
        lab = overrides.get(c)
        if lab is None:
            ent = doc["map"].get(c)
            if ent is None:
                problems.append(f"{c}: no entry")
                continue
            lab = ent.get("label")
        if lab is None:
            problems.append(f"{c}: label unresolved (null)")
        elif lab not in have:
            problems.append(f"{c}: label {lab!r} is not in model.get_labels()")
        else:
            out[c] = lab
    if problems:
        raise ValueError("GlotLID label map not usable: " + "; ".join(problems))
    dup = {l for l in out.values() if list(out.values()).count(l) > 1}
    if dup:
        raise ValueError(f"several codes map to the same label: {sorted(dup)}")
    return out


def resolve_siblings(doc, model_labels, label_map=None):
    """{FLORES code: [sibling labels]} from `siblings` and `comparators` of q3_siblings.json. Sibling strings are GlotLID labels and must exist in the model; a language is never its own sibling
    (own label = label_map[code] if given else the code)."""
    have = {_strip(l) for l in model_labels}
    label_map = label_map or {}
    out = {}
    for part in ("siblings", "comparators"):
        for c, sibs in doc.get(part, {}).items():
            missing = [s for s in sibs if s not in have]
            if missing:
                raise ValueError(f"{c}: sibling labels not in model.get_labels(): {missing}")
            if label_map.get(c, c) in sibs:
                raise ValueError(f"{c}: lists its own label as a sibling")
            if c in out:
                raise ValueError(f"{c}: listed in both siblings and comparators")
            out[c] = list(sibs)
    return out


def validate_sets(doc, codes):
    """prereg/q3_sets.json: D3 subset of D4 = D3 + pol; D3, U18, flat partition the roster; sizes 3/4/18/6."""
    D3, D4, U, fl = (list(doc[k]) for k in ("D3", "D4", "U18", "flat"))
    if len(set(D3 + U + fl)) != len(D3 + U + fl) or set(D3 + U + fl) != set(codes):
        raise ValueError("D3, U18 and flat must partition the roster")
    if set(D4) != set(D3) | {"pol_Latn"} or "pol_Latn" not in fl:
        raise ValueError("D4 must be D3 plus pol_Latn (pol_Latn belongs to the flat set)")
    if (len(D3), len(D4), len(U), len(fl)) != (3, 4, 18, 6):
        raise ValueError("set sizes must be 3 / 4 / 18 / 6")
    return {"D3": D3, "D4": D4, "U18": U, "flat": fl}


# ------------------------------------------------------------------------------------------------ model wrapper
class Lid:
    def __init__(self, model):
        self.model = model

    def labels(self):
        return list(self.model.get_labels())

    def predict(self, text, k=3):
        text = text.replace("\n", " ")
        try:
            labs, probs = self.model.predict(text, k=k)
            return [(_strip(l), float(p)) for l, p in zip(labs, probs)]
        except ValueError:                                                      # fastText + numpy 2: "Unable to avoid copy" in the python wrapper; use the C++ binding directly
            pairs = self.model.f.predict(text + "\n", k, 0.0, "strict")
            return [(_strip(l), float(p)) for p, l in pairs]


def load_model(path):
    import fasttext
    return fasttext.load_model(str(path))


# ------------------------------------------------------------------------------------------------ text and categories
def continuation_text(gen_ids, decode, eos_id, special_ids):
    """Decoded NEW tokens only: cut at the first EOS, drop every special id (BOS, pad, EOS) before decoding."""
    ids = list(gen_ids)
    if eos_id in ids:
        ids = ids[:ids.index(eos_id)]
    ids = [i for i in ids if i not in special_ids]
    return decode(ids, skip_special_tokens=True).strip()


def _content_ids(gen_ids, eos_id, special_ids):
    ids = list(gen_ids)
    if eos_id in ids:
        ids = ids[:ids.index(eos_id)]
    return [i for i in ids if i not in special_ids]


def classify_generation(Lid, lang, gen_ids, decode, eos_id, special_ids, label_map, siblings, min_chars=MIN_CHARS, min_distinct=MIN_DISTINCT_RATIO, min_prob=MIN_PROB):
    """-> {category, top3 [[label, p]...], n_chars, text}. Priority: too_short, degenerate, low_confidence, then target / sibling / other_same_script / other_script. KeyError for an unmapped `lang`."""
    target = label_map[lang]
    text = continuation_text(gen_ids, decode, eos_id, special_ids)
    n_chars = sum(1 for ch in text if not ch.isspace())
    ids = _content_ids(gen_ids, eos_id, special_ids)
    if n_chars < min_chars:
        return {"category": "too_short", "top3": [], "n_chars": n_chars, "text": text}
    if len(set(ids)) / max(len(ids), 1) < min_distinct:
        return {"category": "degenerate", "top3": [], "n_chars": n_chars, "text": text}
    top3 = Lid.predict(text, 3)
    top, p = top3[0]
    if p < min_prob:
        cat = "low_confidence"
    elif top == target:
        cat = "target"
    elif top in siblings.get(lang, ()):
        cat = "sibling"
    elif _script(top) == _script(target):
        cat = "other_same_script"
    else:
        cat = "other_script"
    return {"category": cat, "top3": [[l, q] for l, q in top3], "n_chars": n_chars, "text": text}


def is_nontarget(cat):
    return cat != "target"


def is_confident_nontarget(cat):
    return cat != "target" and cat not in NONTARGET_UNCONFIDENT


def score_row(row, Lid, decode, eos_id, special_ids, label_map, siblings):
    """One generation row (q3_generate output) -> record without token ids. The prompt is never classified; a generation that starts with its own prompt is rejected (it would score the prompt's language)."""
    pr, gen = list(row.get("prompt_token_ids", [])), list(row["gen_token_ids"])
    if pr and gen[:len(pr)] == pr:
        raise ValueError("gen_token_ids contain the prompt: only the new tokens may be scored")
    r = classify_generation(Lid, row["lang"], gen, decode, eos_id, special_ids, label_map, siblings)
    r.pop("text")
    return {**{k: row[k] for k in ("state", "lang", "cond", "prompt_id") if k in row}, "lang": row["lang"], **r}


def gold_calibration(gold, Lid, decode, eos_id, special_ids, label_map, siblings):
    """gold: {lang: [{id, gold_token_ids}]} -> {lang: {accuracy (share target of all), n, counts}}. Same classifier and thresholds as for generations."""
    out = {}
    for lang, items in gold.items():
        counts = dict.fromkeys(CATEGORIES, 0)
        for it in items:
            counts[classify_generation(Lid, lang, it["gold_token_ids"], decode, eos_id, special_ids, label_map, siblings)["category"]] += 1
        n = len(items)
        out[lang] = {"accuracy": counts["target"] / n if n else float("nan"), "n": n, "counts": counts}
    return out


def flag_low_gold(acc, threshold=0.9):
    return sorted(l for l, v in acc.items() if not v["accuracy"] >= threshold)


def read_json(path):
    return json.loads(Path(path).read_text())
