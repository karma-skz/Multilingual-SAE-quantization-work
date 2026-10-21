"""Firing fidelity: joint full-precision / quantized statistics per language (labelled: new code ON TOP of Duan et al.'s setup; proposed amendment, DECISIONS.md M-2).

The existing accumulators keep reference-side firing statistics (phase1_lib.LangPearson) and each condition's own response profile
(phase1_association_collect.ProfileSink), but no JOINT statistic of the two sides (reports/survival_method_reassessment.md section 5).
This sink adds the joint sums, per language and stream, from which two per-feature scores follow:
  firing-set Jaccard   J_j = |{t: x>0} & {t: y>0}| / |{t: x>0} | {t: y>0}|        (on/off agreement; ignores magnitude)
  active-conditioned r  Pearson of x and y over the tokens where x>0 or y>0       (magnitude agreement where the feature is in play)
x = full-precision features, y = the condition's features, on identical valid positions. Since x and y are zero off their own support, sums over the union
equal sums over all tokens, so both scores come from n_x, n_y, n_xy, Sx, Sy, Sxx, Syy, Sxy (float64).

It rides along run_survival through the profile_sink hook (TeeSink combines it with the association sink): the run's survival results are unchanged.
The full-precision features are cached sparsely during the FP condition, mirroring run_survival's own cache; batches must arrive in the same order
in every condition, which run_survival guarantees (one batch list for all conditions)."""
import torch

import phase1_lib as p1

FIELDS = ("n", "nx", "ny", "nxy", "sx", "sy", "sxx", "syy", "sxy")
SUMMARY_THRESHOLD = 0.9


class FidelityError(ValueError):
    pass


class TeeSink:
    """Forwards the profile_sink protocol (start_condition, update, finish_condition) to several sinks in order; None entries are skipped."""
    def __init__(self, *sinks):
        self.sinks = [s for s in sinks if s is not None]

    def start_condition(self, condition):
        for s in self.sinks:
            s.start_condition(condition)

    def update(self, batch, features):
        for s in self.sinks:
            s.update(batch, features)

    def finish_condition(self):
        for s in self.sinks:
            s.finish_condition()


class FidelitySink:
    def __init__(self, n_lang, n_feat, conditions, streams=("eq", "all"), min_union=10):
        if "FP" not in conditions:
            raise FidelityError("the conditions must include the full-precision reference 'FP'")
        bad = [s for s in streams if s not in ("eq", "all")]
        if bad:
            raise FidelityError(f"unknown streams {bad}; choose from eq, all")
        self.n_lang, self.n_feat, self.conditions, self.streams, self.min_union = int(n_lang), int(n_feat), list(conditions), tuple(streams), int(min_union)
        self._cache, self._done, self._sums, self._cur = p1.SparseRows(), [], {}, None

    # ---------------------------------------------------------------- profile_sink protocol
    def start_condition(self, condition):
        if condition not in self.conditions:
            raise FidelityError(f"unknown condition {condition!r}; expected one of {self.conditions}")
        if self._cur is not None:
            raise FidelityError(f"condition {self._cur['name']} was not finished")
        if condition in self._done:
            raise FidelityError(f"condition {condition} was already collected")
        if condition != "FP" and "FP" not in self._done:
            raise FidelityError("the full-precision reference 'FP' must be collected first")
        self._cur = {"name": condition, "i": 0, "acc": None}

    def _acc(self, dev):
        z = lambda: torch.zeros(self.n_lang, self.n_feat, dtype=torch.float64, device=dev)
        return {s: {k: (torch.zeros(self.n_lang, dtype=torch.float64, device=dev) if k == "n" else z()) for k in FIELDS} for s in self.streams}

    def update(self, batch, features):
        """batch: a phase1_lib.make_batches batch; features: this condition's encoder outputs [batch, position, n_feat]."""
        if self._cur is None:
            raise FidelityError("update outside a condition: call start_condition first")
        if features.ndim != 3 or features.shape[-1] != self.n_feat:
            raise FidelityError(f"features must have shape [batch, position, {self.n_feat}], got {tuple(features.shape)}")
        dev = features.device
        if self._cur["acc"] is None:
            self._cur["acc"] = self._acc(dev)
        valid = batch["valid"].to(dev)
        if valid.shape != features.shape[:2]:
            raise FidelityError("valid mask and features disagree in shape")
        y = features[valid]
        i = self._cur["i"]; self._cur["i"] += 1
        if self._cur["name"] == "FP":
            self._cache.add(y); x = y
        else:
            if i >= len(self._cache._b):
                raise FidelityError(f"batch {i} has no full-precision reference (the reference pass had {len(self._cache._b)} batches)")
            x = self._cache.get(i, dev)
            if x.shape != y.shape:
                raise FidelityError(f"batch {i} does not match the reference pass (shape {tuple(y.shape)} vs {tuple(x.shape)}): batches must arrive in the same order")
        lang = int(batch["lang"])
        for s in self.streams:
            m = None if s == "all" else batch["eq"].to(dev)[valid]
            xs, ys = (x, y) if m is None else (x[m], y[m])
            if xs.shape[0] == 0:
                continue
            xs, ys = xs.double(), ys.double(); fx, fy = xs > 0, ys > 0
            a = self._cur["acc"][s]
            a["n"][lang] += xs.shape[0]
            a["nx"][lang] += fx.sum(0); a["ny"][lang] += fy.sum(0); a["nxy"][lang] += (fx & fy).sum(0)
            a["sx"][lang] += xs.sum(0); a["sy"][lang] += ys.sum(0); a["sxx"][lang] += (xs * xs).sum(0); a["syy"][lang] += (ys * ys).sum(0); a["sxy"][lang] += (xs * ys).sum(0)

    def finish_condition(self):
        if self._cur is None:
            raise FidelityError("finish_condition without start_condition")
        if self._cur["name"] != "FP" and self._cur["i"] != len(self._cache._b):
            raise FidelityError(f"condition {self._cur['name']} saw {self._cur['i']} batches, the reference pass {len(self._cache._b)}")
        acc = self._cur["acc"] or self._acc("cpu")
        self._sums[self._cur["name"]] = {s: {k: v.cpu() for k, v in acc[s].items()} for s in self.streams}
        self._done.append(self._cur["name"]); self._cur = None

    # ---------------------------------------------------------------- results
    def _scores(self, t):
        nu = t["nx"] + t["ny"] - t["nxy"]
        jac = torch.where(nu > 0, t["nxy"] / nu.clamp_min(1), torch.full_like(nu, float("nan")))
        safe = nu.clamp_min(1)
        cov = t["sxy"] - t["sx"] * t["sy"] / safe
        vx = t["sxx"] - t["sx"] ** 2 / safe; vy = t["syy"] - t["sy"] ** 2 / safe
        eps = 1e-12
        ok = (nu >= self.min_union) & (vx > eps * t["sxx"].clamp_min(eps)) & (vy > eps * t["syy"].clamp_min(eps))
        act = torch.where(ok, torch.clamp(cov / torch.sqrt((vx * vy).clamp_min(1e-300)), -1.0, 1.0), torch.full_like(nu, float("nan")))
        return {"jaccard": jac, "active_corr": act, "n_union": nu}

    def result(self, condition, stream):
        if condition not in self._sums:
            raise FidelityError(f"condition {condition!r} was not collected")
        t = self._sums[condition][stream]
        out = {**self._scores(t), "n": t["n"].clone(), "firing_rate_fp": t["nx"] / t["n"].clamp_min(1)[:, None]}
        pooled = {k: v.sum(0) for k, v in t.items()}
        out["pooled"] = {**self._scores(pooled), "n": pooled["n"].clone(), "firing_rate_fp": pooled["nx"] / pooled["n"].clamp_min(1)}
        return out

    def summary_rows(self, stream, threshold=0.001):
        """One row per condition, pooled over languages, over the FP-active features (pooled FP firing rate > threshold, as in survival_summary)."""
        fp = self.result("FP", stream)["pooled"]; active = fp["firing_rate_fp"] > threshold
        rows = []
        for c in self._done:
            r = self.result(c, stream)["pooled"]
            j = r["jaccard"][active]; a = r["active_corr"][active]; a = a[~torch.isnan(a)]
            rows.append({"condition": c, "stream": stream, "n_active_features": int(active.sum()), "n_tokens": int(r["n"]),
                         "median_jaccard": float(j.median()), f"jaccard_>{SUMMARY_THRESHOLD}_pct": float((j > SUMMARY_THRESHOLD).double().mean() * 100),
                         "n_active_corr_defined": int(a.numel()),
                         "median_active_corr": float(a.median()) if a.numel() else float("nan"),
                         f"active_corr_>{SUMMARY_THRESHOLD}_pct": float((a > SUMMARY_THRESHOLD).double().mean() * 100) if a.numel() else float("nan")})
        return rows

    def save(self, out_dir, stream, lang_names, threshold=0.001):
        """fidelity.pt (the raw float64 sums per condition and language: every score can be recomputed) and fidelity_summary.csv; returns the summary rows."""
        import csv
        from pathlib import Path
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        torch.save({"schema_version": 1, "stream": stream, "languages": list(lang_names), "conditions": list(self._done), "min_union": self.min_union,
                    "sums": {c: self._sums[c][stream] for c in self._done}}, out / "fidelity.pt")
        rows = self.summary_rows(stream, threshold)
        with open(out / "fidelity_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        return rows
