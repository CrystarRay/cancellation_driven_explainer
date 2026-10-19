"""All matched cases: full versus frozen organization sensitivity."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[2]
analysis = json.loads((BASE / "results/tgat_organization_match_analysis.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), constrained_layout=True)
for ax, dataset in zip(axes, ("wikipedia", "reddit")):
    cases = json.loads((BASE / f"results/{dataset}_organization_match_full.json").read_text())["cases"]
    x = np.array([row["frozen_metrics"]["interactions"]["rebound"]["effect"] for row in cases])
    y = np.array([row["full_metrics"]["interactions"]["rebound"]["effect"] for row in cases])
    low, high = min(0., x.min(), y.min()), max(x.max(), y.max()) * 1.05
    ax.scatter(x, y, color="#236D91", s=23, alpha=.65, edgecolors="none")
    ax.plot([low, high], [low, high], color="gray", linewidth=1, linestyle="--")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    row = analysis["datasets"][dataset]
    ax.set_title(f"{dataset.capitalize()}, matched n={len(cases)}\nMedian full − frozen = {row['full_minus_frozen']['median']:.4f}")
    ax.set_xlabel("Frozen-message organization effect")
    ax.set_ylabel("Full TGAT organization effect")
    ax.spines[["top", "right"]].set_visible(False)
fig.supxlabel("Mean absolute raw interaction minus maximum time control (logit / readout event)", fontsize=9)
for suffix in ("png", "pdf"):
    fig.savefig(BASE / f"TGAT_ORGANIZATION_MATCH.{suffix}", dpi=180)
