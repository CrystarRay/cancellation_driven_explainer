"""Plot all prospective cases, without fitting a trend or selecting examples."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2]
RESULTS = BASE / "results"
lock = json.loads((RESULTS / "tgat_history_prediction_lock.json").read_text())
analysis = json.loads((RESULTS / "tgat_history_prediction_analysis.json").read_text())
fig, axes = plt.subplots(2, 2, figsize=(9.5, 7), sharey=True, constrained_layout=True)
for column, dataset in enumerate(("wikipedia", "reddit")):
    predictions = lock["datasets"][dataset]["cases"]
    cases = json.loads((RESULTS / f"{dataset}_history_prediction_holdout100.json").read_text())["cases"]
    y = [row["outcome"]["excess"] for row in cases]
    for row_index, feature in enumerate(("history", "full")):
        ax = axes[row_index, column]
        x = [row["features"][feature] for row in predictions]
        ax.scatter(x, y, s=20, alpha=.65, edgecolors="none", color="#276A9A")
        if feature == "history":
            for cutoff in lock["datasets"][dataset]["group_cutoffs"]:
                ax.axvline(cutoff, color="#A56D16", linestyle="--", linewidth=1)
        ax.axhline(0, color="gray", linewidth=.8)
        correlation = analysis["datasets"][dataset]["correlations"][feature]
        lo, hi = correlation["bootstrap_95_interval"]
        ax.set_title(f"{dataset.capitalize()}, new n=100\nSpearman ρ={correlation['rho']:.2f} [{lo:.2f}, {hi:.2f}]")
        ax.set_xlabel("Pre-crossing history contrast" if feature == "history" else "Pre-crossing full-token contrast")
        if column == 0:
            ax.set_ylabel("Nonboundary dependency excess\n(crossing − max time control)")
        ax.spines[["top", "right"]].set_visible(False)
for suffix in ("png", "pdf"):
    fig.savefig(BASE / f"TGAT_HISTORY_PREDICTION.{suffix}", dpi=180)
