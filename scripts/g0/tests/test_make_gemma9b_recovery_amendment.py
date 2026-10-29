"""Tests of make_gemma9b_recovery_amendment.py: amendment A2 of the Gemma-2-9B freeze (the GPTQ-only recovery run). Stdlib only; a toy repository root with a toy report module, freeze and A1 file."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import make_gemma9b_recovery_amendment as ma   # noqa: E402

REAL_ROOT = Path(__file__).resolve().parents[3]
REPORT_TEXT = '''"""Header.

Pre-specified statistics (the same definitions):
  R0  the GPTQ arm satisfies P1 and P3a;
  R1  r(arm) <= r(legacy) - 0.3.
GPTQ-only reading (NOT the A1 verdict): consistent = R0 and R1.
Tail text that is not part of the amendment."""
x = 1
'''


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Toy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        (self.root / "scripts/g0").mkdir(parents=True); (self.root / ma.REPORT).write_text(REPORT_TEXT)
        self.freeze = self.root / "freeze.json"; self.freeze.write_text('{"a": 1}\n'); self.a1 = self.root / "a1.json"; self.a1.write_text('{"id": "A1"}\n')
        self.out = self.root / "amendment_A2.json"
        d = self.root / "legacy"; (d / "results/analysis").mkdir(parents=True); self.legacy = d
        self.files = {"func_lm_eval_FP.pt": b"fp-bytes", "func_lm_eval_INT4.pt": b"int4-bytes"}
        for n, b in self.files.items():
            (d / n).write_bytes(b)
        (d / "manifest.json").write_bytes(b"manifest-bytes")
        self.analysis = d / "results/analysis/analysis.json"
        self.analysis.write_text(json.dumps({"meta": {"runs": {"FP": {"file": "func_lm_eval_FP.pt", "sha256": sha(b"fp-bytes")}, "INT4": {"file": "func_lm_eval_INT4.pt", "sha256": sha(b"int4-bytes")}}}}))
        self.prov = d / "import_provenance.json"
        self.prov.write_text(json.dumps({"artifact_files": {"repo": "r/x", "revision": "abc", "prefix": "p/", "files": [{"path": "manifest.json", "sha256": sha(b"manifest-bytes")}]}}))
        (d / "results").mkdir(exist_ok=True); (d / "results/manifest.json").write_text(json.dumps({"source": {"sha256": "selectivity-hash"}}))

    def tearDown(self):
        self.tmp.cleanup()

    def write(self):
        inputs = ma.legacy_inputs(self.analysis, self.prov)
        self.out.write_text(json.dumps(ma.build("2026-10-29 18:00", "deadbeef", inputs, self.root, ma.CODE, self.freeze, self.a1)))
        return json.loads(self.out.read_text())

    def verify(self, **kw):
        return ma.verify(self.out, root=self.root, freeze_path=self.freeze, a1_path=self.a1, **kw)


class Build(Toy):
    def test_the_text_is_the_docstring_block_verbatim_and_hashed(self):
        a = self.write()
        self.assertTrue(a["text"].startswith("Pre-specified statistics")); self.assertTrue(a["text"].rstrip().endswith("consistent = R0 and R1."))
        self.assertNotIn("Tail text", a["text"]); self.assertNotIn("Header", a["text"]); self.assertEqual(a["text_sha256"], sha(a["text"].encode()))

    def test_the_amendment_records_the_run_the_reused_inputs_and_every_pin(self):
        a = self.write()
        self.assertEqual(a["id"], "A2"); self.assertEqual(a["run"]["arm"], "gptq"); self.assertEqual(a["run"]["budget_hours"], 3.0); self.assertIn("rtn-matched arm", a["run"]["not_run"])
        self.assertEqual(a["inputs_reused"]["state_files"]["FP"]["sha256"], sha(b"fp-bytes")); self.assertEqual(a["inputs_reused"]["manifest_sha256"], sha(b"manifest-bytes"))
        self.assertEqual(a["inputs_reused"]["selectivity_sha256"], "selectivity-hash"); self.assertEqual(a["inputs_reused"]["artifact_revision"], "abc")
        self.assertEqual(a["code_sha256"], {ma.REPORT: ma.sha(self.root / ma.REPORT)}); self.assertEqual(a["freeze_sha256"], ma.sha(self.freeze)); self.assertEqual(a["amendment_A1_sha256"], ma.sha(self.a1))
        self.assertTrue(any("A1 verdict is NOT given" in r for r in a["rules"]))

    def test_a_report_module_without_the_block_is_refused(self):
        (self.root / ma.REPORT).write_text('"""No block here."""\n')
        with self.assertRaises(ValueError):
            ma.extract_text(self.root / ma.REPORT)


class Verify(Toy):
    def test_an_untouched_checkout_verifies(self):
        self.write(); self.assertEqual(self.verify(), [])

    def test_each_kind_of_change_is_named(self):
        self.write()
        (self.root / ma.REPORT).write_text(REPORT_TEXT + "y = 2\n"); self.assertEqual(self.verify(), ["code:" + ma.REPORT])                                    # code changed, text block unchanged
        (self.root / ma.REPORT).write_text(REPORT_TEXT.replace("0.3", "0.4")); self.assertEqual(self.verify(), ["report_text", "code:" + ma.REPORT])          # threshold changed after the fact
        (self.root / ma.REPORT).write_text(REPORT_TEXT)
        self.freeze.write_text('{"a": 2}\n'); self.assertEqual(self.verify(), ["freeze.json"]); self.freeze.write_text('{"a": 1}\n')
        self.a1.write_text('{"id": "A1b"}\n'); self.assertEqual(self.verify(), ["amendment_A1"]); self.a1.write_text('{"id": "A1"}\n')
        a = json.loads(self.out.read_text()); a["text"] += "x"; self.out.write_text(json.dumps(a)); self.assertIn("text_sha256", self.verify())

    def test_the_reused_inputs_are_checked_by_hash_when_a_directory_is_given(self):
        self.write(); self.assertEqual(self.verify(inputs_dir=self.legacy), [])
        (self.legacy / "func_lm_eval_INT4.pt").write_bytes(b"other"); self.assertEqual(self.verify(inputs_dir=self.legacy), ["input:func_lm_eval_INT4.pt"])
        (self.legacy / "func_lm_eval_INT4.pt").write_bytes(b"int4-bytes"); (self.legacy / "manifest.json").write_bytes(b"x"); self.assertEqual(self.verify(inputs_dir=self.legacy), ["input:manifest.json"])
        (self.legacy / "manifest.json").unlink(); (self.legacy / "func_lm_eval_FP.pt").unlink()
        self.assertEqual(sorted(self.verify(inputs_dir=self.legacy)), ["input:func_lm_eval_FP.pt", "input:manifest.json"])


class Cli(Toy):
    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ma.main(list(argv))
        return out.getvalue()

    def base(self):
        return ["--out", str(self.out), "--root", str(self.root), "--freeze", str(self.freeze), "--a1", str(self.a1)]

    def test_write_verify_and_refuse_to_overwrite(self):
        self.run_cli(*self.base(), "--base-commit", "abc", "--legacy-analysis", str(self.analysis), "--provenance", str(self.prov))
        self.assertTrue(self.out.exists()); self.assertIn("verified", self.run_cli(*self.base(), "--verify"))
        with self.assertRaises(SystemExit) as cm:
            self.run_cli(*self.base(), "--base-commit", "abc", "--legacy-analysis", str(self.analysis), "--provenance", str(self.prov))
        self.assertIn("never rewritten", str(cm.exception))
        self.assertIn("inputs match", self.run_cli(*self.base(), "--verify-inputs", str(self.legacy)))

    def test_verify_exits_with_the_names_of_the_changed_items(self):
        self.run_cli(*self.base(), "--base-commit", "abc", "--legacy-analysis", str(self.analysis), "--provenance", str(self.prov))
        self.freeze.write_text("changed\n")
        with self.assertRaises(SystemExit) as cm:
            self.run_cli(*self.base(), "--verify")
        self.assertIn("freeze.json", str(cm.exception))

    def test_writing_needs_its_arguments(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ma.main(["--out", str(self.out)])


class RealRepository(unittest.TestCase):
    def test_the_real_report_module_has_the_block_the_amendment_extracts(self):
        text = ma.extract_text(REAL_ROOT / ma.REPORT)
        for s in ("R0", "R1", "R2", "R3", "Q1 WITHOUT its clause", "req(x)"):
            self.assertIn(s, text)
        self.assertTrue(text.rstrip().splitlines()[-1].startswith("GPTQ-only reading (NOT the A1 verdict)"))


if __name__ == "__main__":
    unittest.main()
