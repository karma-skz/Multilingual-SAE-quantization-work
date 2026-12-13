"""SRW WP3 (Q1-E, spec 3.4): random-64 and norm-matched-64 control sets for the K64 language-group restoration.

All selection uses FLORES DEV only: the selectivity fields of `phase1_func_groups.dev_view` and the dev statistic m_{l,f} = mean over dev content tokens of ((a_fp - a_q)_f)^2 |d_f|^2
(INT4 codes vs FP codes on the same tokens, d_f = decoder row). No eval (devtest) quantity can enter: the accumulator refuses any split but "dev" and `normmatched64` refuses a statistic
that is not labelled dev. Pool = `pool_ids` (supported, non-selective), minus the group, minus features that never fire on language l in dev (rates[l, f] == 0; ADDED to the spec's pool so
a control can never be a feature that is dead on the language). Seeds: random64 `seed_for(0, code, r)`, normmatched64 `seed_for(0, code, 64, r)` (same sha256 scheme as `seed_for`)."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase1_func_groups as fg  # noqa: E402

K_DEFAULT = 64
DEV_SPLIT = "dev"                      # = common.FIT["split"]
LOG_FLOOR = 1e-30
STAT_DEFINITION = "m_{l,f} = mean over dev content tokens of ((a_fp - a_q)_f)^2 * |d_f|^2, INT4 quantized codes vs FP codes on the same tokens"


def _seed(*parts):
    return fg._seed(*parts)            # identical to common.seed_for (sha256 of the ':'-joined parts, first 12 hex digits)


def _check_group(group, k):
    grp = [int(f) for f in torch.as_tensor(group, dtype=torch.long).tolist()]
    if not grp:
        raise ValueError("empty group")
    if len(set(grp)) != len(grp):
        raise ValueError("group contains duplicate features")
    if k is not None and len(grp) != k:
        raise ValueError(f"group has {len(grp)} features, expected {k}")
    return grp


def _pool(sel, l, group):
    """Candidate controls for language l: supported non-selective, not in the group, firing on l in dev (rate > 0). Dev fields only."""
    s = fg.dev_view(sel)
    ok = torch.zeros(s["selective"].numel(), dtype=torch.bool)
    ok[fg.pool_ids(s)] = True
    ok &= s["rates"][l] > 0
    ok[torch.tensor(group, dtype=torch.long)] = False
    return ok.nonzero().squeeze(1)


def random64(sel, l, group, R, code, k=K_DEFAULT):
    """R sorted id lists of len(group) features drawn uniformly without replacement from the pool, draw r seeded by seed_for(0, code, r) (independent of R and of the global RNG)."""
    grp = _check_group(group, k)
    pool = _pool(sel, l, grp)
    if pool.numel() < len(grp):
        raise ValueError(f"control pool has {pool.numel()} usable features, fewer than the group's {len(grp)}")
    out = []
    for r in range(R):
        g = torch.Generator().manual_seed(_seed(0, code, r))
        out.append(sorted(int(pool[i]) for i in torch.randperm(pool.numel(), generator=g)[:len(grp)]))
    return out


class DevStat:
    """Per-language dev statistic m (float64 [F]) labelled with the split it came from."""
    def __init__(self, split, m):
        self.split, self.m = split, m


class DevStatAccumulator:
    """Accumulates sum over valid rows of (a_fp - a_q)^2 per feature; finalize() gives m = mean * |d_f|^2. Rows must be CONTENT rows (BOS/padding excluded via `valid`)."""
    def __init__(self, W_dec, split=DEV_SPLIT):
        if split != DEV_SPLIT:
            raise ValueError(f"the control statistic may only be computed on the fit split '{DEV_SPLIT}', not '{split}' (leakage)")
        self.split = split
        W = torch.as_tensor(W_dec).double()
        if W.dim() != 2:
            raise ValueError("W_dec must be [F, d]")
        self.d2 = (W ** 2).sum(1)
        self.sum, self.n = {}, {}

    def add(self, code, a_fp, a_q, valid=None):
        if a_fp.shape != a_q.shape:
            raise ValueError("a_fp and a_q shapes differ")
        if a_fp.shape[-1] != self.d2.numel():
            raise ValueError("feature dimension does not match W_dec")
        x = a_fp.reshape(-1, a_fp.shape[-1]).double() - a_q.reshape(-1, a_q.shape[-1]).double()
        if valid is not None:
            v = valid.reshape(-1).bool()
            if v.numel() != x.shape[0]:
                raise ValueError("valid mask does not match the rows")
            x = x[v]
        self.sum[code] = self.sum.get(code, 0) + (x ** 2).sum(0)
        self.n[code] = self.n.get(code, 0) + x.shape[0]

    def finalize(self):
        if not self.sum or any(n == 0 for n in self.n.values()):
            raise ValueError("no valid rows accumulated for at least one language")
        return DevStat(self.split, {c: (self.sum[c] / self.n[c]) * self.d2 for c in self.sum})


def normmatched64(sel, l, code, group, stat, R, M=3, k=K_DEFAULT):
    """R sorted id lists. Group members in descending m (ties by id); each takes a uniformly chosen one of the M nearest still-available pool features in |log m - log m_g| (m = 0 members: uniform among
    available m = 0 pool features, falling back to the M-nearest rule if none is left). Draw r seeded by seed_for(0, code, 64, r)."""
    if stat.split != DEV_SPLIT:
        raise ValueError(f"statistic comes from split '{stat.split}', only '{DEV_SPLIT}' may be used for selection (leakage)")
    grp = _check_group(group, k)
    m = stat.m[code].double()                       # KeyError if the language has no statistic
    pool = _pool(sel, l, grp)
    if pool.numel() < len(grp):
        raise ValueError(f"control pool has {pool.numel()} usable features, fewer than the group's {len(grp)}")
    pm = m[pool]
    lp = torch.log(pm.clamp_min(LOG_FLOOR))
    order = sorted(grp, key=lambda f: (-float(m[f]), f))
    out = []
    for r in range(R):
        g = torch.Generator().manual_seed(_seed(0, code, K_DEFAULT, r))
        avail = torch.ones(pool.numel(), dtype=torch.bool)
        chosen = []
        for f in order:
            cand = None
            if float(m[f]) == 0.0:
                z = (avail & (pm == 0)).nonzero().squeeze(1)
                if z.numel():
                    cand = z
            if cand is None:
                d = torch.where(avail, (lp - torch.log(m[f].clamp_min(LOG_FLOOR))).abs(), torch.full_like(lp, float("inf")))
                cand = torch.sort(d, stable=True).indices[:min(M, int(avail.sum()))]
            j = int(cand[int(torch.randint(0, cand.numel(), (1,), generator=g))])
            avail[j] = False
            chosen.append(int(pool[j]))
        out.append(sorted(chosen))
    return out


def payload_sha256(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_controls_json(path, sel, groups, stat, R=3, M=3):
    """`groups` = {code: (language index, group feature ids)}. Writes controls_q1.json atomically (sorted keys, embedded content sha256) and returns the sha256.
    Must be called BEFORE any eval-set restoration starts."""
    if stat.split != DEV_SPLIT:
        raise ValueError(f"statistic comes from split '{stat.split}', only '{DEV_SPLIT}' may be used (leakage)")
    langs = {}
    for code, (l, group) in groups.items():
        grp = _check_group(group, K_DEFAULT)
        rnd = random64(sel, l, grp, R, code)
        nm = normmatched64(sel, l, code, grp, stat, R, M)
        m = stat.m[code].double()
        langs[code] = {"language_index": int(l), "group": grp, "rand64": rnd, "nm64": nm,
                       "match": {"group_sum_m": float(m[grp].sum()), "nm64_sum_m": [float(m[s].sum()) for s in nm], "rand64_sum_m": [float(m[s].sum()) for s in rnd]}}
    payload = {"schema": 1, "R": R, "M": M, "statistic": {"split": stat.split, "definition": STAT_DEFINITION},
               "seeds": {"rand64": "seed_for(0, code, r)", "nm64": "seed_for(0, code, 64, r)"}, "languages": langs}
    sha = payload_sha256(payload)
    body = json.dumps({**payload, "sha256": sha}, sort_keys=True, indent=1)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(body)
    os.replace(tmp, path)
    return sha
