#!/usr/bin/env python3
"""Check that every commit cited in the paper, reports, wandb runs and Hugging Face uploads
resolves in this repository with the recorded file tree.  Run from a clone (tags included):
    python3 reproducibility/verify.py
"""
import csv, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(here, "cited_commits.csv"))))
def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, cwd=here)
bad = 0
for r in rows:
    c = r["commit"]
    if git("cat-file", "-t", c).stdout.strip() != "commit":
        print("MISSING ", c); bad += 1; continue
    if git("rev-parse", c + "^{tree}").stdout.strip() != r["tree"]:
        print("TREE MISMATCH", c); bad += 1; continue
    if git("merge-base", "--is-ancestor", c, r["history_tag"]).returncode != 0:
        print("NOT IN TAG", c, r["history_tag"]); bad += 1
print(f"{len(rows)} cited commits checked, {bad} problems")
sys.exit(1 if bad else 0)
