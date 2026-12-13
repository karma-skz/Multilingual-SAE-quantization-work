# Reproducibility and traceability

The paper, the reports in this tree, the wandb runs and the Hugging Face uploads refer to
commits of the project's development history by hash. **All 220 of those hashes resolve
in this repository**, each with the file tree it had when the runs were made.

## Where the commits are

`main` holds the release: code, results and paper sources. The commits that the records cite
are under seven tags:

| tag | contains |
|---|---|
| `history/oct-pipeline` | the October pipeline and all study freezes (tip `dc090fe`) |
| `history/dec-srw` | the December EACL SRW work: Q1-Q3, Experiments D and E1, paper drafts (tip `3ff953b`) |
| `history/gemma9b-confirmation` | the Gemma-2-9B confirmation branch (tip `639c36c`) |
| `history/q3-labels-snapshot` | the snapshot used to label the Q3 language-ID runs (`76c2104`) |
| `history/pin-646e2a3`, `history/pin-d1e0402`, `history/pin-f865421` | three further cited commits |

The tags hold the cited commits and their ancestors.

## Specifications

The pre-registered specifications and plans are in `docs/superpowers/plans/` and
`docs/superpowers/specs/`, the paths the code reads them from. Jobs record the sha256 of the
specification they ran with. `docs/superpowers/plans/as-run/` holds those exact copies; each file name
ends in the first 12 hexadecimal characters of its sha256, so `sha256sum` reproduces the value in
the job record (`spec_sha256` in `out/srw/job_meta/*/meta_*.json`).

## Check it

```
git clone <this repository> && cd <clone>
python3 reproducibility/verify.py        # every cited commit exists, has the recorded tree, lies in its tag
git show <hash>                          # any hash from the paper, a log or a wandb run
git checkout <hash>                      # the exact code state of that run
```

`reproducibility/cited_commits.csv` lists every cited commit with its date, tree hash, the tag
that holds it, and where it is cited: a file in this tree, a wandb run, a Hugging Face file, or,
written as `history/<tag>:<path>`, a file that exists only in that history tag (show it with
`git show history/<tag>:<path>`).

## External records

* wandb: project `karma-skz-/anlp-project`. Each run's `commit` field is a commit from this
  history; run ids per job are in `out/srw/job_meta/*/wandb_run_id.txt`.
* Hugging Face: dataset `karma-skz/always-late-artifacts`. `out/srw/job_meta/archive_index.csv`
  lists, per job, its folder in the dataset, the upload commit, the sha256 of the uploaded file
  list (`HF_MANIFEST.sha256`) and the wandb run id.
