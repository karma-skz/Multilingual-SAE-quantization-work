"""SRW plan Task 2: build the same-yardstick read/write table from the saved F5 per-state files (no GPU). Usage: python run_symmetric.py [out_dir]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srw import symmetric as sy

ROOT = Path(__file__).resolve().parents[4] / "transfer_runs" / "func_inputs"
# the INT16 floor state exists only for legacy weights (bf16-level noise, quantizer independent); the same 1,487 features are used by every run
FLOOR = ROOT / "legacy_f5_a" / "f5_state_INT16.pt"
RUNS = {"legacy": ROOT / "legacy_f5_b", "matched": ROOT / "jobs" / "rtnm-f5-int64", "gptq": ROOT / "jobs" / "gptq-f5-int64"}


def load(p):
    s = torch.load(p, map_location="cpu", weights_only=False)
    return {"read": np.asarray(s["read"]["corr"]), "write": np.asarray(s["write"]["cos"])}


def main(out):
    floor = load(FLOOR)
    states = {f"{q}@{b}": load(d / f"f5_state_{b}.pt") for q, d in RUNS.items() for b in ("INT6", "INT4")}
    df = sy.symmetric_table(states, floor)
    df["quantizer"], df["bits"] = df["state"].str.split("@").str[0], df["state"].str.split("@").str[1]
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "symmetric_table.csv", index=False)
    print(df.round(3).to_string(index=False))
    for side in ("read", "write"):
        print(side, "floor median drift", float(1 - pd.Series(floor[side]).median()))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[4] / "always-late" / "out" / "srw")
