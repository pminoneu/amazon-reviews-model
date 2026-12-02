"""Figures for RETRAINING_REPORT.md. Run after scripts/retrain_calibrated.py."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.retrain_calibrated import build_products

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "retrain"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY, TEXT, MUTED = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
RELIABLE_END = pd.Timestamp("2023-03-31")

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.titlecolor": TEXT, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})

names = {"All_Beauty": "All Beauty", "Beauty_and_Personal_Care": "Beauty & Personal Care"}
colors = {"All_Beauty": BLUE, "Beauty_and_Personal_Care": ORANGE}
reviews = {k: pd.read_parquet(ROOT / "data" / f"{k}.reviews.parquet") for k in names}

# 1) Monthly review volume, indexed (2022 average = 100) so both categories share one axis.
fig, ax = plt.subplots(figsize=(7.5, 3.4))
for key, r in reviews.items():
    months = pd.to_datetime(r["timestamp"], unit="ms").dt.to_period("M").value_counts().sort_index()
    months = months.loc["2019-01":]
    index = 100 * months / months.loc["2022-01":"2022-12"].mean()
    ax.plot(index.index.to_timestamp(), index.values, color=colors[key], lw=2, label=names[key])
ax.axvline(RELIABLE_END, color=GRAY, lw=1.2, ls="--")
ax.text(RELIABLE_END, ax.get_ylim()[1] * 0.97, " reliable end\n 2023-03-31", color=MUTED, va="top", fontsize=9)
ax.set_title("Review collection collapses after March 2023")
ax.set_ylabel("Monthly reviews (2022 avg = 100)")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "review_volume.png", dpi=160)

# 2) Six-month success rate by cutoff quarter, using every collected review (no reliable-end cut).
fig, ax = plt.subplots(figsize=(7.5, 3.4))
for key, r in reviews.items():
    p = build_products(r, int(r["timestamp"].max()), key)
    p = p.loc[p["half_year"].ge(0)]
    q = pd.to_datetime(p["cutoff"], unit="ms").dt.to_period("Q")
    rate = p.groupby(q)["half_year"].mean().loc["2019Q1":]
    ax.plot(rate.index.to_timestamp(), 100 * rate.values, color=colors[key], lw=2, marker="o", ms=4, label=names[key])
ax.axvspan(pd.Timestamp("2022-10-01"), pd.Timestamp("2023-03-31"), color="#f2f2f2", zorder=0)
ax.text(pd.Timestamp("2022-10-05"), 2, "outcome window\nruns into the gap", color=MUTED, fontsize=8)
ax.set_title("Six-month success rate by cohort (quarter of 20th review)")
ax.set_ylabel("Successful products (%)")
ax.set_ylim(0, None)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "success_rate_by_cohort.png", dpi=160)

# 3) Reliability on the All Beauty six-month test cohort.
metrics = json.loads((ROOT / "results" / "retrain" / "retrain_metrics.json").read_text())
test = metrics["experiments"]["combined_half_year"]["tests"]["All_Beauty"]
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--", label="perfect calibration")
for result, color, label in [
    (test["teammate_setup_reference"], ORANGE, f"previous setup (ECE {test['teammate_setup_reference']['ece']:.3f})"),
    (test["category_calibrated"], BLUE, f"retrained + calibrated (ECE {test['category_calibrated']['ece']:.3f})"),
]:
    x = [b["mean_predicted"] for b in result["reliability"]]
    y = [b["observed_rate"] for b in result["reliability"]]
    ax.plot(x, y, color=color, lw=2, marker="o", ms=5, label=label)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Predicted probability (decile mean)")
ax.set_ylabel("Observed success rate")
ax.set_title("All Beauty test cohort: calibration")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "calibration_all_beauty.png", dpi=160)
print("Saved figures to", OUT)
