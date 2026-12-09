"""Experiment D (spec 9.4): the entry wrapper that runs the frozen phase1_func_run unchanged and records each state's provenance (meta_d.json and a wandb run)."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from srw import d_entry  # noqa: E402


class FakeLogger:
    def __init__(self, **kw):
        self.kw, self.logged, self.active = kw, [], True
        self.run = SimpleNamespace(summary={}, id="abc12345", finished=False)
        self.run.finish = lambda: setattr(self.run, "finished", True)

    def log(self, d):
        self.logged.append(d)


class TestEntry(unittest.TestCase):
    def _run(self, d, extra_files=None, state="GPTQ-s2", pool="p00l"):
        seen, loggers = [], []

        def stub(argv):
            seen.append(list(argv))
            (Path(d) / "func_lm_eval_INT4.pt").write_bytes(b"items")
            (Path(d) / "weights_manifest.json").write_text(json.dumps({"pool_sha256": pool, "artifact_sha256": {"4": "a4"}}))
            for name, text in (extra_files or {}).items():
                (Path(d) / name).write_text(text)

        def start(**kw):
            loggers.append(FakeLogger(**kw)); return loggers[-1]
        argv = ["--d-state", state, "--out", d, "--precisions", "4", "--commit", "c0ffee", "--split", "eval"]
        meta = d_entry.main(argv, run=stub, wandb_start=start)
        return seen, loggers, meta

    def test_runs_entry_with_its_args_unchanged_and_writes_meta(self):
        with tempfile.TemporaryDirectory() as d:
            seen, loggers, meta = self._run(d)
            self.assertEqual(seen, [["--out", d, "--precisions", "4", "--commit", "c0ffee", "--split", "eval"]])
            m = json.loads((Path(d) / "meta_d.json").read_text())
            self.assertEqual(m["state"], "GPTQ-s2"); self.assertEqual(m["spec"], "9.4")
            self.assertEqual(m["item_files_sha256"], {"func_lm_eval_INT4.pt": hashlib.sha256(b"items").hexdigest()})
            self.assertEqual(m["weights"]["pool_sha256"], "p00l"); self.assertIsNone(m["noise"])
            lg = loggers[0]
            self.assertEqual(lg.kw["config"]["state"], "GPTQ-s2"); self.assertEqual(lg.kw["config"]["commit"], "c0ffee")
            self.assertEqual(lg.run.summary["item_files_sha256"], m["item_files_sha256"]); self.assertTrue(lg.run.finished)
            self.assertEqual((Path(d) / "wandb_run_id.txt").read_text().strip(), "abc12345")

    def test_noise_manifest_is_recorded(self):
        noise = {"seed": 1, "ratio_min": 0.999, "ratio_max": 1.001, "noise_artifact_sha256": "n0", "gptq_v1_sha256": "e595"}
        with tempfile.TemporaryDirectory() as d:
            _, loggers, meta = self._run(d, {"noise_manifest.json": json.dumps(noise)}, state="NOISE4-n1", pool=d_entry.V1_POOL_SHA256)
            self.assertEqual(meta["noise"], {k: noise[k] for k in ("seed", "ratio_min", "ratio_max", "noise_artifact_sha256", "gptq_v1_sha256")})
            self.assertEqual(loggers[0].run.summary["noise_ratio_min"], 0.999)

    def test_state_label_must_match_weights(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):                                   # a NOISE4 label without a noise manifest
                self._run(d, state="NOISE4-n0")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):                                   # a GPTQ label with a noise manifest
                self._run(d, {"noise_manifest.json": "{}"}, state="GPTQ-s3")

    def test_gptq_seed_label_refuses_the_v1_pool(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):                                   # GPTQ-s2 label, but the v1 pool was used (sbatch defaults)
                self._run(d, state="GPTQ-s2", pool=d_entry.V1_POOL_SHA256)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):                                   # GPTQ-v1 label on another pool
                self._run(d, state="GPTQ-v1", pool="p00l")

    def test_noise_label_must_match_the_seed(self):
        noise = {"seed": 1, "ratio_min": 1.0, "ratio_max": 1.0, "noise_artifact_sha256": "n", "gptq_v1_sha256": "e"}
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                self._run(d, {"noise_manifest.json": json.dumps(noise)}, state="NOISE4-n0", pool=d_entry.V1_POOL_SHA256)

    def test_refuses_unknown_state_and_missing_out(self):
        for argv in (["--d-state", "RTN-x", "--out", "o", "--precisions", "4"], ["--d-state", "GPTQ-s2", "--precisions", "4"], ["--out", "o", "--precisions", "4"]):
            with self.assertRaises(SystemExit):
                d_entry.main(argv, run=lambda a: None, wandb_start=lambda **k: None)


if __name__ == "__main__":
    unittest.main()
