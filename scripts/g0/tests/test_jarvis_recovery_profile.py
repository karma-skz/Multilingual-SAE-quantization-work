"""Tests of PROFILE=gptq-recovery of `jarvis_run_all.sh` (amendment A2): the GPTQ-only recovery run that fits about 3 Jarvis GPU-hours. Part 1: dry runs (the plan, the units, the refusals). Part 2: the real orchestration
with the stub python of the rehearsal tests (the planner and the hash checks run for real, nothing touches a GPU or the network)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_jarvis_rehearsal as rh   # noqa: E402

SCRIPT = rh.SCRIPT
SCRIPTS = rh.SCRIPTS
BASH = rh.BASH
BLACKWELL = {"FAKE_GPUS": "98304", "FAKE_RAM_GB": "160", "FAKE_CC": "12.0", "FAKE_DRIVER": "580.65"}
CLEAN = ("HF_TOKEN", "FAKE_GPUS", "FAKE_RAM_GB", "STATES", "SKIP_SMOKE", "MAX_PARALLEL", "FOREGROUND", "FAKE_CC", "FAKE_DRIVER", "ARMS", "STAGES", "STATES_NEW", "PROCS_PER_GPU", "TORCH_INDEX", "P1_BITS_LEGACY",
         "P1_BITS_NEW", "PROFILE", "LEGACY_TAG_DIR", "BUDGET_HOURS", "BUDGET_OVERRIDE", "SMOKE_GPTQ", "LM_EXTRA", "STOP_AFTER")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def run_dry(env_extra, base):
    env = {k: v for k, v in os.environ.items() if k not in CLEAN}
    env.update({"BASE": str(base), "REPO": str(SCRIPTS.parent), "DRY_RUN": "1", "PROFILE": "gptq-recovery", **BLACKWELL}); env.update(env_extra)
    return subprocess.run([BASH, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=120)


@unittest.skipUnless(BASH, "bash is not available")
class DryRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_plan_is_one_gptq_unit_at_int4_with_no_tagging_no_other_arm_and_no_tier_two(self):
        r = run_dry({}, self.base)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        out = r.stdout
        self.assertEqual([l for l in out.splitlines() if l.startswith("+ UNIT")].__len__(), 1)
        self.assertIn("+ UNIT g gptq 4 ::", out); self.assertIn("--weights gptq", out); self.assertIn("--precisions 4", out)
        for gone in ("UNIT g legacy", "UNIT g rtn-matched", "UNIT p1", "phase1_gemma9b_run.py tag", "== smoke_p1", "== smoke_gptq", "--methods gptq rtn-matched"):
            self.assertNotIn(gone, out, gone)
        self.assertIn("reuse the legacy tagging", out); self.assertIn("legacy feature groups reused (no tagging)", out)
        self.assertIn("gate --out", out); self.assertIn("--methods gptq --bits 4", out)
        self.assertFalse((self.base / "state").exists())

    def test_the_budget_plan_and_the_amendment_check_are_printed(self):
        out = run_dry({}, self.base).stdout
        self.assertIn("== budget plan", out); self.assertIn("TOTAL (hours)", out); self.assertIn("630 INR", out); self.assertIn("BUDGET OK", out)
        self.assertIn("make_gemma9b_recovery_amendment.py --verify", out); self.assertIn("make_gemma9b_amendment.py --verify", out); self.assertIn("test_phase1_gemma9b_gptq_report", out)

    def test_a_second_state_adds_a_unit_and_the_gate_covers_both_bit_widths(self):
        out = run_dry({"STATES_NEW": "4 6"}, self.base).stdout
        units = [l for l in out.splitlines() if l.startswith("+ UNIT")]
        self.assertEqual([u.split("::")[0].strip() for u in units], ["+ UNIT g gptq 4", "+ UNIT g gptq 6"]); self.assertIn("--methods gptq --bits 4 6", out)

    def test_the_gptq_smoke_is_off_unless_asked_for_and_then_counted_in_the_plan(self):
        self.assertNotIn("== smoke_gptq", run_dry({}, self.base).stdout)
        out = run_dry({"SMOKE_GPTQ": "1"}, self.base).stdout
        self.assertIn("== smoke_gptq", out); self.assertIn("smoke_gptq yes", out); self.assertIn("smoke_gptq ", out)

    def test_other_arms_tier_two_unknown_profiles_and_a_bad_budget_are_refused(self):
        for extra, needle in (({"ARMS": "legacy gptq"}, "GPTQ arm of tier 1 only"), ({"ARMS": "gptq rtn-matched"}, "GPTQ arm of tier 1 only"), ({"STAGES": "g p1"}, "GPTQ arm of tier 1 only"),
                              ({"PROFILE": "everything"}, "unknown PROFILE"), ({"BUDGET_HOURS": "0"}, "BUDGET_HOURS must be a positive number"), ({"BUDGET_HOURS": "abc"}, "BUDGET_HOURS must be a positive number")):
            r = run_dry(extra, self.base)
            self.assertNotEqual(r.returncode, 0, extra); self.assertIn(needle, r.stderr, extra)

    def test_a_budget_the_plan_cannot_meet_stops_before_the_gate_and_the_override_continues(self):
        r = run_dry({"BUDGET_HOURS": "1"}, self.base)
        self.assertEqual(r.returncode, 3, r.stdout[-1500:] + r.stderr); self.assertIn("BUDGET EXCEEDED", r.stdout); self.assertIn("BUDGET STOP before gate9b", r.stdout); self.assertNotIn("== gate9b", r.stdout)
        r = run_dry({"BUDGET_HOURS": "1", "BUDGET_OVERRIDE": "1"}, self.base)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr); self.assertIn("BUDGET_OVERRIDE=1: continuing over the budget", r.stdout)

    def test_without_the_profile_the_driver_is_the_unchanged_three_arm_plan(self):
        env = {k: v for k, v in os.environ.items() if k not in CLEAN}
        env.update({"BASE": str(self.base), "REPO": str(SCRIPTS.parent), "DRY_RUN": "1", **BLACKWELL})
        r = subprocess.run([BASH, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr); self.assertNotIn("budget plan", r.stdout); self.assertIn("--methods gptq rtn-matched", r.stdout); self.assertIn("tag all 27 languages", r.stdout)


STUB = rh.STUB.replace('if [[ "$*" == *make_gemma9b_freeze.py* ]]', 'if [[ "$*" == *make_gemma9b_recovery_amendment.py* ]] && [ -n "${STUB_FAIL_A2:-}" ]; then echo "amendment A2 differs"; exit 1; fi\nif [[ "$*" == *make_gemma9b_freeze.py* ]]', 1)
assert STUB != rh.STUB


@unittest.skipUnless(BASH, "bash is not available")
class Rehearsal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); t = Path(self.tmp.name)
        self.base, self.repo = t / "base", t / "repo"
        d = self.repo / "reports/functional_validation/gemma9b"; d.mkdir(parents=True); (self.repo / "reports/gptq_extension").mkdir(parents=True); (self.repo / "reports/g0").mkdir(parents=True)
        (self.repo / "scripts").symlink_to(SCRIPTS); (self.repo / "COMMIT").write_text("deadbeef\n"); (d / "amendment_A1_three_arm.json").write_text("{}")
        (self.base / "venv/bin").mkdir(parents=True); (self.base / "data/flores200_dataset/dev").mkdir(parents=True); (self.base / "data/flores200_dataset/devtest").mkdir(parents=True); (self.base / "gptq/calibration").mkdir(parents=True)
        py = self.base / "venv/bin/python"; py.write_text(STUB); py.chmod(0o755)
        self.log = t / "stub.log"; self.log.write_text("")
        self.tag = self.base / "legacy_tagging"; (self.tag / "eq").mkdir(parents=True)
        (self.tag / "eq/selectivity.pt").write_bytes(b"selectivity-bytes"); (self.tag / "groups_manifest.json").write_bytes(b'{"languages": ["a"]}')
        self.a2 = d / "amendment_A2_gptq_recovery.json"
        self.a2.write_text(json.dumps({"inputs_reused": {"manifest_sha256": sha(b'{"languages": ["a"]}'), "selectivity_sha256": sha(b"selectivity-bytes")}}))

    def tearDown(self):
        self.tmp.cleanup()

    def run_driver(self, **extra):
        env = {k: v for k, v in os.environ.items() if k not in CLEAN}
        env.update({"BASE": str(self.base), "REPO": str(self.repo), "HF_TOKEN": "hf_stub", "FOREGROUND": "1", "STUB_LOG": str(self.log), "MODEL_GB": "0.1", "TARGET_GB": "0.1", "POLL_SECONDS": "0.2",
                    "PROFILE": "gptq-recovery", **BLACKWELL}); env.update(extra)
        return subprocess.run([BASH, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=300)

    def calls(self):
        return [l for l in self.log.read_text().splitlines() if l]

    def done(self):
        return {n[:-5] for n in os.listdir(self.base / "state") if n.endswith(".done")} if (self.base / "state").exists() else set()

    def seed_after_gate(self, gate_seconds):
        """A resumed run: every step up to the gate is done and recorded, the hashes exist."""
        st = self.base / "state"; st.mkdir(parents=True, exist_ok=True)
        for n in ("env", "flores", "access_and_download", "checks", "tokenizer", "pool", "smoke", "gate9b"):
            (st / f"{n}.done").write_text("")
        (st / "durations.tsv").write_text("".join(f"{n}\t{s}\n" for n, s in (("env", 300), ("flores", 20), ("access_and_download", 700), ("checks", 80), ("tokenizer", 40), ("pool", 10), ("smoke", 250), ("gate9b", gate_seconds))))
        (self.repo / "reports/functional_validation/gemma9b/artifact_hashes.json").write_text(json.dumps({"artifact_sha256": {"gptq": {"4": "gptq4"}}}))

    def test_the_real_path_runs_one_gptq_unit_reuses_the_legacy_groups_and_records_the_durations(self):
        r = self.run_driver()
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-2000:])
        self.assertIn("ALL DONE", r.stdout); self.assertIn("BUDGET OK", r.stdout)
        done = self.done()
        for name in ("env", "flores", "access_and_download", "checks", "tokenizer", "pool", "smoke", "gate9b", "full", "unit_g_gptq_4"):
            self.assertIn(name, done, name)
        for gone in ("smoke_p1", "smoke_gptq", "unit_g_gptq_6", "unit_p1_gptq", "unit_p1_legacy", "state_FP", "unit_g_rtn-matched_4"):
            self.assertNotIn(gone, done, gone)
        calls = self.calls()
        self.assertFalse([c for c in calls if "phase1_gemma9b_run.py tag" in c or "phase1_gemma9b_run.py manifest" in c])             # nothing is re-tagged and the manifest is not regenerated
        gate = [c for c in calls if "phase1_gemma9b_ext.py gate" in c]; self.assertEqual(len(gate), 1); self.assertIn("--methods gptq --bits 4", gate[0])
        out = self.base / "out/phase1/g9-tag"
        self.assertEqual((out / "groups_manifest.json").read_bytes(), b'{"languages": ["a"]}'); self.assertEqual((out / "eq/selectivity.pt").read_bytes(), b"selectivity-bytes")
        self.assertTrue(any("make_gemma9b_recovery_amendment.py" in c and "--verify" in c for c in calls)); self.assertTrue(any("test_phase1_gemma9b_gptq_report" in c for c in calls))
        rows = dict(l.split("\t") for l in (self.base / "state/durations.tsv").read_text().splitlines())
        for name in ("env", "smoke", "gate9b", "unit_g_gptq_4"):
            self.assertIn(name, rows, name)
        self.assertTrue((self.base / "gemma9b_results.tar.gz").exists())

    def test_the_unit_uses_the_legacy_feature_groups_and_the_gptq_weights(self):
        self.run_driver()
        unit = next(c for c in self.calls() if "--weights gptq" in c and " lm " in c and "g9-lm-gptq-4" in c)
        self.assertIn(str(self.base / "out/phase1/g9-tag/groups_manifest.json"), unit); self.assertIn(str(self.base / "out/phase1/g9-tag/eq/selectivity.pt"), unit); self.assertIn("--gptq-freeze", unit)

    def test_legacy_groups_that_are_not_the_ones_amendment_a2_names_stop_the_run_before_any_unit(self):
        (self.tag / "groups_manifest.json").write_bytes(b'{"languages": ["b"]}')
        r = self.run_driver()
        self.assertNotEqual(r.returncode, 0); self.assertIn("not the ones amendment A2 names", r.stderr)
        self.assertNotIn("unit_g_gptq_4", self.done())
        (self.tag / "groups_manifest.json").write_bytes(b'{"languages": ["a"]}'); (self.tag / "eq/selectivity.pt").write_bytes(b"other")
        r = self.run_driver(); self.assertNotEqual(r.returncode, 0); self.assertIn("not the ones amendment A2 names", r.stderr)

    def test_missing_legacy_groups_or_a_missing_amendment_are_refused_with_the_reason(self):
        shutil.rmtree(self.tag)
        r = self.run_driver(); self.assertNotEqual(r.returncode, 0); self.assertIn("needs the completed legacy run's feature groups", r.stderr)
        self.setUp_tag_again = None
        (self.tag / "eq").mkdir(parents=True); (self.tag / "eq/selectivity.pt").write_bytes(b"selectivity-bytes"); (self.tag / "groups_manifest.json").write_bytes(b'{"languages": ["a"]}')
        self.a2.unlink(); r = self.run_driver(); self.assertNotEqual(r.returncode, 0); self.assertIn("amendment A2", r.stderr)

    def test_a_failing_amendment_check_stops_the_run_at_verify_frozen(self):
        r = self.run_driver(STUB_FAIL_A2="1")
        self.assertNotEqual(r.returncode, 0); self.assertFalse(self.done())
        self.assertFalse([c for c in self.calls() if "pip" in c and "install" in c])

    def test_a_slow_measured_gate_stops_the_run_before_the_unit_and_still_packages_what_exists(self):
        self.seed_after_gate(gate_seconds=180 + 2 * 2400 + 90)                       # the gate job showed a GPTQ build of 2,400 s
        r = self.run_driver()
        self.assertNotEqual(r.returncode, 0, r.stdout[-2500:]); self.assertIn("BUDGET EXCEEDED", r.stdout); self.assertIn("measured GPTQ build 2400 s", r.stdout); self.assertIn("BUDGET STOP before unit g gptq 4", r.stdout)
        self.assertNotIn("unit_g_gptq_4", self.done()); self.assertFalse([c for c in self.calls() if "--weights gptq" in c and " lm " in c])
        self.assertTrue((self.base / "gemma9b_results.tar.gz").exists()); self.assertIn("PARTIAL", r.stdout)

    def test_a_fast_measured_gate_lets_the_unit_run_and_the_override_runs_a_slow_one(self):
        self.seed_after_gate(gate_seconds=180 + 2 * 500 + 90)
        r = self.run_driver(); self.assertEqual(r.returncode, 0, r.stdout[-2500:]); self.assertIn("measured GPTQ build 500 s", r.stdout); self.assertIn("unit_g_gptq_4", self.done())
        shutil.rmtree(self.base / "state"); self.seed_after_gate(gate_seconds=180 + 2 * 2400 + 90)
        r = self.run_driver(BUDGET_OVERRIDE="1"); self.assertEqual(r.returncode, 0, r.stdout[-2500:]); self.assertIn("BUDGET_OVERRIDE=1: continuing over the budget", r.stdout); self.assertIn("unit_g_gptq_4", self.done())

    def test_a_second_run_skips_everything_that_is_done(self):
        self.assertEqual(self.run_driver().returncode, 0)
        n = len(self.calls()); r = self.run_driver()
        self.assertEqual(r.returncode, 0, r.stdout[-1500:]); self.assertIn("[skip] full (already done)", r.stdout)
        self.assertEqual([c for c in self.calls()[n:] if " lm " in c or "gate" in c], [])

    def test_a_budget_too_small_for_the_first_projection_stops_before_the_gate(self):
        r = self.run_driver(BUDGET_HOURS="0.5")
        self.assertEqual(r.returncode, 3, r.stdout[-2000:] + r.stderr[-1000:]); self.assertIn("BUDGET STOP before gate9b", r.stdout); self.assertNotIn("gate9b", self.done())
        self.assertFalse([c for c in self.calls() if "phase1_gemma9b_ext.py gate" in c])


if __name__ == "__main__":
    unittest.main()
