"""All new-case recursive-residual forecasts and locked interventions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[2]
analysis = json.loads((BASE / "results/tgat_path_direction_analysis.json").read_text())
fig, axes = plt.subplots(1,2,figsize=(10,4.7),constrained_layout=True)
for ax,dataset in zip(axes,("wikipedia","reddit")):
    p = json.loads((BASE/f"results/{dataset}_path_direction_predictions.json").read_text())["holdout"]
    y = json.loads((BASE/f"results/{dataset}_path_direction_outcomes.json").read_text())["holdout"]
    actual,forecast = [],[]
    for a,b in zip(p,y):
        for event in a["panel"]:
            key=str(event); score=a["cross"][key]
            actual.append(b["effects"]["crossing_inside"][key]-b["effects"]["crossing_outside"][key]-score["frozen"])
            forecast.append(score["history"])
    limit=max(np.max(np.abs(actual)),np.max(np.abs(forecast)),.02)*1.05
    ax.scatter(actual,forecast,s=7,alpha=.3,edgecolors="none",color="#236B91")
    ax.plot([-limit,limit],[-limit,limit],"--",color="gray",linewidth=1)
    ax.set_xscale("symlog",linthresh=.01);ax.set_yscale("symlog",linthresh=.01)
    ax.axhline(0,color="gray",lw=.5);ax.axvline(0,color="gray",lw=.5)
    accuracy=analysis["datasets"][dataset]["holdout"]["natural"]["history"]["all"]["direction_accuracy"]
    accuracy_text=f"{100*accuracy:.1f}%" if accuracy is not None else "N/A"
    ax.set_title(f"{dataset.capitalize()}, new contexts=100\nMeaningful residual direction accuracy={accuracy_text}")
    ax.set_xlabel("Actual recursive residual R");ax.set_ylabel("Locked signed-path forecast")
    ax.spines[["top","right"]].set_visible(False)
for suffix in ("png","pdf"):
    fig.savefig(BASE/f"TGAT_PATH_DIRECTION.{suffix}",dpi=180)
fig,axes=plt.subplots(1,2,figsize=(10,4.7),constrained_layout=True)
for ax,dataset in zip(axes,("wikipedia","reddit")):
    rows=analysis["datasets"][dataset]["holdout"]["intervention_rows"]
    for chosen,color,label in ((False,"#A0A0A0","Predicted shift"),(True,"#236B91","Predicted flip")):
        selected=[r for r in rows if r["predicted_flip"]==chosen]
        if selected:
            ax.scatter([r["original_actual"] for r in selected],[r["rebound_actual"] for r in selected],
                       s=22,alpha=.7,color=color,label=label,edgecolors="none")
    ax.axhline(0,color="gray",lw=.8);ax.axvline(0,color="gray",lw=.8)
    ax.set_xscale("symlog",linthresh=.01);ax.set_yscale("symlog",linthresh=.01)
    flips=analysis["datasets"][dataset]["holdout"]["flips"]
    ax.set_title(f"{dataset.capitalize()}\nCorresponding predicted flips: {flips['successes']}/{flips['count']}")
    ax.set_xlabel("Original actual recursive residual R");ax.set_ylabel("Rebound actual recursive residual R")
    ax.legend(fontsize=8);ax.spines[["top","right"]].set_visible(False)
for suffix in ("png","pdf"):
    fig.savefig(BASE/f"TGAT_PATH_DIRECTION_INTERVENTION.{suffix}",dpi=180)
