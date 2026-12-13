"""Q3 step: check the FLORES -> GlotLID label map against model.get_labels() (run in lidenv; needs only fasttext).
Writes the checked map (all 27 roster codes) as --out (label_overrides.json) and a record --report. Exit 1 if any roster label (other than the pre-declared zho_Hans candidates) or any sibling/comparator label is missing.
zho_Hans rule (stated here before looking at the labels): the first of the candidates in the order cmn_Hani, cmn_Hans, zho_Hans that exists in the model; every candidate that exists is recorded."""
import argparse, hashlib, json, sys
from pathlib import Path
import fasttext

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prereg", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--report", required=True)
a = ap.parse_args()
P = Path(a.prereg)
labels_doc = json.loads((P / "q3_glotlid_labels.json").read_text())
sib = json.loads((P / "q3_siblings.json").read_text())
m = fasttext.load_model(a.model)
have = {l[len("__label__"):] if l.startswith("__label__") else l for l in m.get_labels()}
CAND = ["cmn_Hani", "cmn_Hans", "zho_Hans"]
ov, problems = {}, []
for c, ent in labels_doc["map"].items():
    lab = ent["label"]
    if lab is None:
        present = [x for x in CAND if x in have]
        if not present:
            problems.append(f"{c}: none of {CAND} in the model")
            continue
        lab = present[0]
    if lab not in have:
        problems.append(f"{c}: {lab} not in model labels")
        continue
    ov[c] = lab
sib_missing = {c: [s for s in v if s not in have] for part in ("siblings", "comparators") for c, v in sib[part].items() if any(s not in have for s in v)}
zlike = sorted(l for l in have if l.split("_")[0] in ("cmn", "zho", "yue", "wuu", "hak", "nan", "gan", "lzh") or "Hani" in l or "Hant" in l or "Hans" in l)
dup = sorted({v for v in ov.values() if list(ov.values()).count(v) > 1})
rep = {"n_model_labels": len(have), "model_sha256": hashlib.sha256(Path(a.model).read_bytes()).hexdigest(), "n_roster": len(labels_doc["map"]), "n_resolved": len(ov), "problems": problems,
       "zho_Hans_candidates_present": [x for x in CAND if x in have], "zho_Hans_chosen": ov.get("zho_Hans"), "chinese_like_model_labels": zlike, "sibling_labels_missing": sib_missing, "duplicate_labels": dup,
       "identity_for_all_other_codes": all(ov[c] == c for c in ov if c != "zho_Hans")}
Path(a.report).write_text(json.dumps(rep, indent=1) + "\n")
print(json.dumps(rep, indent=1))
if problems or sib_missing or dup:
    sys.exit(1)
Path(a.out).write_text(json.dumps(ov, indent=1) + "\n")
print("wrote", a.out)
