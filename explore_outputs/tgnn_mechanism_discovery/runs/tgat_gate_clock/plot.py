"""Standalone scientific figures for fixed-clock admission and oracle capability."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/"results"


def read(name): return json.loads((RESULTS/name).read_text())


analysis=read("tgat_gate_clock_analysis.json")
oracle=read("tgat_reversal_oracle_analysis.json")
fig,axes=plt.subplots(2,2,figsize=(12,10),constrained_layout=True)
for column,dataset in enumerate(("wikipedia","reddit")):
    cases=read(f"{dataset}_gate_clock_outcomes.json")["cases"]
    ax=axes[0,column]
    generic=np.array([row["derived"]["full"]["norms"]["G"] for row in cases])
    natural=np.array([row["derived"]["full"]["norms"]["C"] for row in cases])
    ax.scatter(generic,natural,s=22,alpha=.65)
    maximum=max(generic.max(),natural.max())*1.1
    ax.plot([0,maximum],[0,maximum],"--",color=".5")
    ax.set(xlabel="Fixed-clock admission effect norm",ylabel="Natural crossing effect norm",
           title=f"{dataset.capitalize()}, examined n=100")
    ax=axes[1,column]
    crossing=np.array([row["derived"]["recursive"]["norms"]["I"] for row in cases])
    control=np.array([max(row["derived"]["recursive"]["norms"][name] for name in ("outside_control","inside_control")) for row in cases])
    maximum=max(crossing.max(),control.max())*1.1
    ax.scatter(control,crossing,s=22,alpha=.65)
    ax.plot([0,maximum],[0,maximum],"--",color=".5")
    ax.set_xscale("symlog",linthresh=.001)
    ax.set_yscale("symlog",linthresh=.001)
    primary=analysis["datasets"][dataset]["primary_recursive_excess"]
    ax.set(xlabel="Maximum time-control interaction norm",ylabel="Recursive gate × clock interaction norm",
           title=f"Median excess={primary['median']:.5f}; >.01: {primary['above_point01_count']}/100")
fig.suptitle("Gate × clock factorial: mean absolute logit change per retained readout")
for extension in ("png","pdf"):
    fig.savefig(BASE/f"TGAT_GATE_CLOCK.{extension}",dpi=180)
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
keys=("locked_corresponding_predicted_flip","original8_same_focal","original8_any_event","pool64_any_event","pool64_control_qualified")
labels=("Locked\nchoice","Same B\nold candidates","Any B\nold candidates","Any B\nfull pool","Full pool\ncontrol-qualified")
for ax,dataset in zip(axes,("wikipedia","reddit")):
    record=oracle["datasets"][dataset]["previous_predicted_flips"]
    n=record["case_count"]
    counts=[record["capability_counts"][key] for key in keys]
    ax.bar(range(5),np.array(counts)*100/n,color=[".6","#367a9a","#367a9a","#367a9a","#87afbf"])
    ax.set(xticks=range(5),xticklabels=labels,ylim=(0,105),ylabel="Cases with an actual reversal (%)",
           title=f"{dataset.capitalize()}, previous predicted-flip cases n={n}")
    for index,count in enumerate(counts): ax.text(index,count*100/n+2,f"{count}/{n}",ha="center",fontsize=10)
fig.suptitle("Finite-pool oracle opportunity — outcome-informed capability, not prediction accuracy")
for extension in ("png","pdf"):
    fig.savefig(BASE/f"TGAT_REVERSAL_ORACLE.{extension}",dpi=180)
plt.close(fig)
