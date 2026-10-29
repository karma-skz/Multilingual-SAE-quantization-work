"""Time and money plan of a Jarvis run of the Gemma-2-9B confirmation, and the budget guard the driver (`jarvis_run_all.sh`) calls between steps. Stdlib only.

Why it exists: the user has about 3 Jarvis GPU-hours left (2026-10-29). The full three-arm driver needs many more. The recovery profile `gptq-recovery` runs only the missing GPTQ arm of tier 1 (Study G) at INT4, reuses the
completed legacy-RTN outputs and the legacy feature groups, and stops BEFORE a step that would push the projected total over the budget. Nothing here is a measurement of the 9B GPTQ build: those numbers do not exist yet.

Where the numbers come from (seconds; billed time of the machine, not only GPU time):
  MEASURED  tier-1 unit, INT4, legacy RTN, RTX PRO 6000: 1,768 s in total (summary of the completed run: 1,739.7 s of passes, 999 configurations, 17.9 M token passes; `meta_lm_eval.json`), peak GPU 23.6 GB.
  MEASURED  tagging of all 27 languages: 177 s (it is NOT run in the recovery profile: the legacy feature groups are reused).
  ASSUMED   one GPTQ weight-set build on the 9B model: low 420, mid 900, high 2,100 s. Basis: the 2B build took about 1,140 s on an RTX 2080 Ti (stage-1 jobs, D-103); 9B has 3.5 times the parameters and a
            wider hidden size (3,584 against 2,304), the Blackwell card is roughly 3 to 9 times faster for the fp32 Cholesky work. The first measured build replaces this assumption (see `build_from_gate`).
  ASSUMED   setup (environment, FLORES check, 37 GB download, unit tests): low 900, mid 1,800, high 3,600 s; tokenizer and pool checks 60 / 120 / 300 s; smoke 200 / 300 / 600 s; model load per job 150 / 180 / 250 s;
            gate checks 60 / 90 / 150 s; packaging 60 / 120 / 300 s.
The gate job builds the weight set once and rebuilds it once for the determinism check (2 builds per gate job). Every unit builds its weight set again (the artifacts live in RAM only).

  python plan_jarvis_budget.py plan  --profile gptq-recovery --states 4 --budget-hours 3
  python plan_jarvis_budget.py check --profile gptq-recovery --states 4 --budget-hours 3 --durations <file> --next unit
  python plan_jarvis_budget.py record --durations <file> --step gate9b --seconds 2140
`check` exits 0 when the projected total stays inside the budget, 3 when it does not (the driver then stops cleanly and says so); it projects with the measured build time once a gate job has been recorded."""
import argparse
import sys
from pathlib import Path

LOW, MID, HIGH = "low", "mid", "high"
SCENARIOS = (LOW, MID, HIGH)
MEASURED_UNIT_SECONDS = 1768.0            # tier-1 unit at INT4 on the target machine, legacy RTN (the same passes run for a GPTQ weight set)
ASSUMED = {
    "setup": {LOW: 900.0, MID: 1800.0, HIGH: 3600.0},
    "tokenizer_pool": {LOW: 60.0, MID: 120.0, HIGH: 300.0},
    "smoke": {LOW: 200.0, MID: 300.0, HIGH: 600.0},
    "model_load": {LOW: 150.0, MID: 180.0, HIGH: 250.0},
    "gate_checks": {LOW: 60.0, MID: 90.0, HIGH: 150.0},
    "build": {LOW: 420.0, MID: 900.0, HIGH: 2100.0},
    "package": {LOW: 60.0, MID: 120.0, HIGH: 300.0},
}
GATE_BUILDS = 2                           # the build and the determinism rebuild of the gate job
PROFILES = ("gptq-recovery",)
DEFAULT_BUDGET_HOURS = 3.0
INR_PER_HOUR = 210.0


def _get(name, scenario, build=None):
    if name == "build" and build is not None:
        return float(build)
    return ASSUMED[name][scenario]


def plan_steps(profile="gptq-recovery", states=("4",), smoke_gptq=False):
    """-> [(step name, seconds as a function of the scenario and an optional measured build time)] in run order. One tier-1 unit per state."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; known: {list(PROFILES)}")
    states = [str(s) for s in states]
    if not states or any(s not in ("4", "5", "6", "7", "8") for s in states):
        raise ValueError(f"states must be artifact bit widths 4 to 8, got {states}")
    steps = [("setup", lambda sc, b=None: _get("setup", sc, b)), ("tokenizer_pool", lambda sc, b=None: _get("tokenizer_pool", sc, b)), ("smoke", lambda sc, b=None: _get("smoke", sc, b)),
             ("gate9b", lambda sc, b=None: _get("model_load", sc, b) + GATE_BUILDS * _get("build", sc, b) + _get("gate_checks", sc, b))]
    if smoke_gptq:
        steps.append(("smoke_gptq", lambda sc, b=None: _get("model_load", sc, b) + _get("build", sc, b) + _get("smoke", sc, b)))
    for s in states:
        steps.append((f"unit_g_gptq_{s}", lambda sc, b=None: _get("model_load", sc, b) + _get("build", sc, b) + MEASURED_UNIT_SECONDS))
    steps.append(("package", lambda sc, b=None: _get("package", sc, b)))
    return steps


def estimate(profile="gptq-recovery", states=("4",), smoke_gptq=False, scenario=MID, build=None):
    """-> {step: seconds} for the scenario; `build` (seconds of one measured GPTQ build) replaces the assumed build time."""
    return {name: fn(scenario, build) for name, fn in plan_steps(profile, states, smoke_gptq)}


def build_from_gate(gate_seconds):
    """One GPTQ build from the measured duration of the gate job: (duration - model load - gate checks) / 2, with the mid assumptions for the load and the checks. Never below 60 s."""
    return max(60.0, (float(gate_seconds) - ASSUMED["model_load"][MID] - ASSUMED["gate_checks"][MID]) / GATE_BUILDS)


ALIASES = {"env": "setup", "flores": "setup", "access_and_download": "setup", "checks": "setup", "tokenizer": "tokenizer_pool", "pool": "tokenizer_pool"}


def read_durations(path):
    """{planner step: seconds} from the tab-separated file the driver appends to ('' or missing file -> {}). A step recorded twice keeps its last value (a resume); the driver's finer steps are summed into the
    planner step they belong to (`ALIASES`: env, flores, access_and_download and checks are `setup`; tokenizer and pool are `tokenizer_pool`)."""
    p = Path(path)
    raw = {}
    if not p.exists():
        return {}
    for line in p.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, sec = line.split("\t")[:2]
        raw[name] = float(sec)
    out = {}
    for name, sec in raw.items():
        key = ALIASES.get(name, name)
        out[key] = out.get(key, 0.0) + sec
    return out


def record(path, step, seconds):
    with open(path, "a") as f:
        f.write(f"{step}\t{float(seconds):.1f}\n")


def projection(profile, states, smoke_gptq, durations, scenario=MID, next_step=None):
    """Spent (sum of the recorded steps), the projected remaining seconds from `next_step` on (or from the first step without a record) and the build time used.
    The first recorded gate job replaces the assumed build time in the projection of everything after it."""
    build = build_from_gate(durations["gate9b"]) if "gate9b" in durations else None
    steps = plan_steps(profile, states, smoke_gptq)
    names = [n for n, _ in steps]
    if next_step is not None and next_step not in names:
        raise ValueError(f"unknown step {next_step!r}; the plan has {names}")
    spent = sum(durations.get(n, 0.0) for n in names)
    todo = [n for n in (names[names.index(next_step):] if next_step else names) if n not in durations]            # a step that already has a record is spent, not remaining
    remaining = sum(fn(scenario, build) for n, fn in steps if n in todo)
    return {"spent": spent, "remaining": remaining, "total": spent + remaining, "build_seconds": (build if build is not None else ASSUMED["build"][scenario]), "build_measured": build is not None, "todo": todo}


def check(profile, states, smoke_gptq, durations, budget_hours, next_step=None, scenario=MID):
    """-> (ok, message). ok is False when the projected total (spent plus the remaining steps at the given scenario) exceeds the budget."""
    p = projection(profile, states, smoke_gptq, durations, scenario, next_step)
    budget = float(budget_hours) * 3600.0
    msg = (f"spent {p['spent'] / 3600:.2f} h, remaining {p['remaining'] / 3600:.2f} h at the {scenario} estimate "
           f"({'measured' if p['build_measured'] else 'assumed'} GPTQ build {p['build_seconds']:.0f} s), projected total {p['total'] / 3600:.2f} h against a budget of {budget_hours:g} h")
    return p["total"] <= budget, msg


def plan_text(profile, states, smoke_gptq, budget_hours, durations=None):
    durations = durations or {}
    rows = {sc: estimate(profile, states, smoke_gptq, sc, build_from_gate(durations["gate9b"]) if "gate9b" in durations else None) for sc in SCENARIOS}
    lines = [f"Plan {profile}, states {' '.join(states)}, smoke_gptq {'yes' if smoke_gptq else 'no'}, budget {budget_hours:g} h (about {budget_hours * INR_PER_HOUR:.0f} INR at {INR_PER_HOUR:.0f} INR/h)",
             f"{'step':<18}{'low (min)':>11}{'mid (min)':>11}{'high (min)':>12}"]
    for name in rows[MID]:
        lines.append(f"{name:<18}" + "".join(f"{rows[sc][name] / 60:>{w}.1f}" for sc, w in zip(SCENARIOS, (11, 11, 12))))
    tot = {sc: sum(rows[sc].values()) for sc in SCENARIOS}
    lines.append(f"{'TOTAL (hours)':<18}" + "".join(f"{tot[sc] / 3600:>{w}.2f}" for sc, w in zip(SCENARIOS, (11, 11, 12))))
    verdict = ", ".join(f"{sc}: {'fits' if tot[sc] <= budget_hours * 3600 else 'EXCEEDS'}" for sc in SCENARIOS)
    lines.append(f"Against the budget -> {verdict}.")
    lines.append("Only the unit passes (1,768 s) are measured; every other line is an assumption (see the module text). The guard re-projects with the measured GPTQ build after the gate job.")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["plan", "check", "record"])
    ap.add_argument("--profile", default="gptq-recovery"); ap.add_argument("--states", nargs="+", default=["4"]); ap.add_argument("--budget-hours", type=float, default=DEFAULT_BUDGET_HOURS)
    ap.add_argument("--smoke-gptq", action="store_true"); ap.add_argument("--durations"); ap.add_argument("--next"); ap.add_argument("--scenario", choices=SCENARIOS, default=MID)
    ap.add_argument("--step"); ap.add_argument("--seconds", type=float)
    a = ap.parse_args(argv)
    if a.cmd == "record":
        if not (a.durations and a.step and a.seconds is not None):
            ap.error("record needs --durations, --step and --seconds")
        record(a.durations, a.step, a.seconds)
        return 0
    durations = read_durations(a.durations) if a.durations else {}
    if a.cmd == "plan":
        print(plan_text(a.profile, a.states, a.smoke_gptq, a.budget_hours, durations))
        return 0
    ok, msg = check(a.profile, a.states, a.smoke_gptq, durations, a.budget_hours, a.next, a.scenario)
    print(("BUDGET OK: " if ok else "BUDGET EXCEEDED: ") + msg)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
