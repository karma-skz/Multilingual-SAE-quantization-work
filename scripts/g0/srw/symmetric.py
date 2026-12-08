"""SRW plan Task 2 (Gate G1): put the read side (activation correlation R1) and the write side (effect-fingerprint cosine W1) on one yardstick, the drift of the INT16 numerical-floor state.
Drift = 1 - similarity; a state's drift in floor units = median drift / median floor drift. Pure numpy/pandas."""
import numpy as np
import pandas as pd


def _clean(x):
    x = np.asarray(x, dtype=np.float64)
    return x[~np.isnan(x)]


def floor_units(sim, floor_sim):
    """Median drift (1 - similarity) of `sim` divided by the median drift of the floor state. NaNs are dropped; raises ValueError if the floor drift is not positive."""
    d_floor = np.median(1.0 - _clean(floor_sim))
    if not d_floor > 0:
        raise ValueError("floor drift is zero or undefined; floor units undefined")
    return float(np.median(1.0 - _clean(sim)) / d_floor)


def above_floor_share(sim, floor_sim, q=0.05):
    """Share of defined values of `sim` at or above the q-quantile of the floor similarity (the same rule on both sides)."""
    tau = np.quantile(_clean(floor_sim), q)
    s = _clean(sim)
    return float((s >= tau).mean())


def symmetric_table(states, floor):
    """states: {label: {"read": R1 array, "write": W1 array}}; floor: {"read": ..., "write": ...} (INT16 state). One row per (state, side): median similarity, floor units, share above the floor's 5th percentile."""
    rows = []
    for label, sides in states.items():
        for side in ("read", "write"):
            s = sides[side]
            rows.append({"state": label, "side": side, "n": int(_clean(s).size), "median_sim": float(np.median(_clean(s))),
                         "floor_units": floor_units(s, floor[side]), "above_floor": above_floor_share(s, floor[side])})
    return pd.DataFrame(rows)
