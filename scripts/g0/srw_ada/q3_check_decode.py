"""Q3 step: decode(gen_token_ids, skip_special_tokens=False) must equal the stored gen_text on every row of gen_<state>.jsonl (q3_generate writes gen_text that way). Exit 1 on any mismatch."""
import argparse, json, sys
from pathlib import Path
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--job", required=True)
ap.add_argument("--report", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.tokenizer)
n = bad = 0
ex = []
for s in ("FP", "INT4", "INT6"):
    p = Path(a.job) / f"gen_{s}.jsonl"
    if not p.exists():
        continue
    for line in p.read_text().splitlines():
        r = json.loads(line)
        n += 1
        if tok.decode(r["gen_token_ids"], skip_special_tokens=False) != r["gen_text"]:
            bad += 1
            if len(ex) < 5:
                ex.append({k: r[k] for k in ("state", "lang", "cond", "prompt_id")})
rep = {"tokenizer": a.tokenizer, "n_rows": n, "n_mismatch": bad, "examples": ex, "bos": tok.bos_token_id, "eos": tok.eos_token_id, "pad": tok.pad_token_id}
Path(a.report).write_text(json.dumps(rep, indent=1) + "\n")
print(json.dumps(rep))
sys.exit(1 if bad or n == 0 else 0)
