"""Figure 1 of the SRW papers (fig-harm), GPTQ only.

(a) full-precision excess harm of removing a language's K64 group, per language, grouped by tier, 95% sentence-bootstrap CI;
(b) per-language ratio E_b/E_FP of excess harm at GPTQ 6 and 4 bits (median marked).
Source: out/srw/e1_amplification/gptq_int{6,4}/language_level.csv (columns E_fp, E_fp_lo, E_fp_hi, ratio).
Run: python scripts/g0/srw/make_fig_harm_gptq.py  (needs matplotlib; writes paper/srw/shared/figures/fig-harm.{pdf,png}).
Reuses the style of paper/course-report/make_figures.py (light theme).
"""
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper/course-report"))
import matplotlib.ticker  # noqa: E402
import make_figures as mf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

E1 = ROOT / "out/srw/e1_amplification"
OUT = ROOT / "paper/srw/shared/figures"


def read(bits):
    with (E1 / f"gptq_int{bits}/language_level.csv").open() as f:
        return {r["language"]: r for r in csv.DictReader(f)}


def main(figsize=(6.4, 2.55), name="fig-harm"):
    mf.apply_theme("light")
    T = mf.T
    T["out"] = OUT
    langs = json.loads((ROOT / "reports/g0/phase1_languages.json").read_text())["languages"]
    tier = {l["code"]: l["tier"] for l in langs}
    d4, d6 = read(4), read(6)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=figsize, width_ratios=[2.1, 1], layout="constrained")
    x, ticks, names = 0, [], []
    for t in ["high", "mid", "low"]:
        codes = sorted((c for c in d4 if tier[c] == t), key=lambda c: -float(d4[c]["E_fp"]))
        start = x
        for c in codes:
            e, lo, hi = (float(d4[c][k]) for k in ("E_fp", "E_fp_lo", "E_fp_hi"))
            ax.bar(x, e, width=0.72, color=T["bar"])
            ax.plot([x, x], [lo, hi], color=T["ink"], linewidth=0.6)
            ticks.append(x); names.append(c.split("_")[0]); x += 1
        ax.text((start + x - 1) / 2, 14, t.capitalize(), ha="center", va="bottom", fontsize=8.5, color=T["muted"])
        x += 0.8
    ax.set_yscale("log"); ax.set_ylim(0.003, 25)
    ax.set_xticks(ticks, names, rotation=90, fontsize=8)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_xlim(-0.7, x - 0.8 + 0.1)
    ax.set_ylabel("Excess harm at FP\n(nats/token, log scale)")
    ax.set_title("(a) Excess harm at FP")
    mf.grid(ax)

    for i, (label, d) in enumerate([("6", d6), ("4", d4)]):
        r = [float(v["ratio"]) for v in d.values()]
        color = T["accent"] if label == "4" else T["bar"]
        bx.scatter([i + ((k % 7) - 3) * 0.06 for k in range(len(r))], r, s=8, color=color, alpha=0.65, linewidths=0)
        m = statistics.median(r)
        bx.plot([i - 0.3, i + 0.3], [m, m], color=T["ink"], linewidth=1.4)
    bx.axhline(1, color=T["muted"], linewidth=0.7, linestyle="--")
    bx.set_yscale("log"); bx.set_ylim(0.5, 8)
    bx.set_yticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    bx.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    bx.set_xticks(range(2), ["6", "4"]); bx.set_xlim(-0.6, 1.6)
    bx.set_xlabel("GPTQ weight precision (bits)")
    bx.set_ylabel("Harm relative to FP (log)")
    bx.set_title("(b) Change with precision")
    bx.text(0.03, 0.97, "bar = median\n1 = same as FP", transform=bx.transAxes, va="top", fontsize=7.5, color=T["muted"])
    mf.grid(bx)
    mf.save(fig, name)
    # 'save' also wrote a png next to the pdf; keep only the pdf in the paper figure folder.
    (OUT / f"{name}.png").unlink(missing_ok=True)
    print("wrote", OUT / f"{name}.pdf")


if __name__ == "__main__":
    main()
