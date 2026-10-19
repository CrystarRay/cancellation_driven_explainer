"""Export exact cancellation and the fixed overlap-condition comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/"results"


def read(name): return json.loads((RESULTS/name).read_text())


development=read("tgat_exact_cancellation_analysis.json")
fresh=read("tgat_cancellation_condition_analysis.json")
fig,axes=plt.subplots(2,2,figsize=(12,10),constrained_layout=True)
for column,dataset in enumerate(("wikipedia","reddit")):
    features=read(f"{dataset}_cancellation_condition_features.json")
    outcomes=read(f"{dataset}_cancellation_condition_outcomes.json")
    points=[]
    for p,y in zip(features["cases"],outcomes["cases"]):
        for event in p["panel"]:
            key=str(event)
            if p["events"][key]["eligible"]:
                row=y["contexts"]["old"][key]["physical"]
                points.append((row["ep"],row["ec"],row["qualified"]))
    points=np.array(points)
    ax=axes[0,column]
    for positive,color,label in ((False,".65","Other eligible readouts"),(True,"#267b9d","Qualified cancellation")):
        mask=points[:,2]==positive
        ax.scatter(points[mask,0],points[mask,1],s=10,alpha=.45,c=color,label=label)
    maximum=max(np.max(np.abs(points[:,:2])),.1)
    ax.plot([-maximum,maximum],[maximum,-maximum],"--",color=".5",lw=1)
    ax.axhline(0,color=".5",lw=.7); ax.axvline(0,color=".5",lw=.7)
    ax.set_xscale("symlog",linthresh=.01); ax.set_yscale("symlog",linthresh=.01)
    summary=fresh["datasets"][dataset]["exact_cancellation"]
    ax.set(xlabel="Indirect deletion effect through focal packet",ylabel="Indirect deletion effect through other packets",
           title=f"{dataset.capitalize()}, new queries=100\n{summary['qualified_events']}/{summary['eligible_events']} eligible event–query readouts")
    ax.legend(fontsize=8)
    ax=axes[1,column]
    records=[development["datasets"][dataset]["eligible_query_weighted_rate"],summary["eligible_query_weighted_rate"]]
    means=np.array([row["mean"] for row in records]); intervals=np.array([row["bootstrap_95_interval"] for row in records])
    ax.bar([0,1],100*means,color=[".6","#267b9d"],width=.6)
    ax.errorbar([0,1],100*means,yerr=100*np.array([means-intervals[:,0],intervals[:,1]-means]),fmt="none",color="black",capsize=5)
    ax.set(xticks=[0,1],xticklabels=["Examined development","New query contexts"],ylabel="Query-weighted eligible-readout cancellation rate (%)",ylim=(0,max(50,100*intervals[:,1].max()+5)))
fig.suptitle("Exact cancellation between physical history packets; original TGAT weights")
for ext in ("png","pdf"): fig.savefig(BASE/f"TGAT_EXACT_CANCELLATION.{ext}",dpi=180)
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
for ax,dataset in zip(axes,("wikipedia","reddit")):
    row=fresh["datasets"][dataset]
    records=[row["group_query_weighted_rates"][name] for name in ("low","high")]
    means=np.array([r["mean"] for r in records]); ci=np.array([r["bootstrap_95_interval"] for r in records])
    ax.bar([0,1],100*means,color=[".6","#267b9d"],width=.6)
    ax.errorbar([0,1],100*means,yerr=100*np.array([means-ci[:,0],ci[:,1]-means]),fmt="none",color="black",capsize=5)
    ax.set(xticks=[0,1],xticklabels=["Low overlap","High overlap"],ylabel="Query-weighted cancellation rate (%)",
           title=f"{dataset.capitalize()}, new query contexts\nPositive-overlap rule AUC={row['auc']['score']['auc']:.3f}",ylim=(0,max(50,100*ci[:,1].max()+5)))
fig.suptitle("Predeclared surrounding-history overlap rule; thresholds frozen on development")
for ext in ("png","pdf"): fig.savefig(BASE/f"TGAT_CANCELLATION_CONDITION.{ext}",dpi=180)
plt.close(fig)
