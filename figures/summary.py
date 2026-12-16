"""Plot the synthetic validation panel from the archived decisions."""
from pathlib import Path
import os, sys
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "simulation"))
import run
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

run.verify_assets()
design, policies = run.strategies("validation", False)
baseline = policies["Native"]
joint = policies["Combined"]
state = policies["Reheater"]
benefit = (baseline.cost - joint.cost).to_numpy()
quant = run.bootstrap(design, benefit[:, None])[:, 0]
assert len(benefit) == 720
n = [(benefit > 1e-7).sum(), (np.abs(benefit) <= 1e-7).sum(), (benefit < -1e-7).sum()]
assert sum(n) == len(benefit)
mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"]})
ink, slate, green, light, rule = "#142F43", "#425970", "#056F62", "#E5EBEF", "#B9C8CF"
fig = plt.figure(figsize=(11.5, 4.05), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis("off")
def label(x, y, text, size=13, weight="normal", color=ink, ha="left"):
    ax.text(x,y,text,fontsize=size,fontweight=weight,color=color,va="center",ha=ha)
label(.024,.902,"Grouping maintenance under a shared budget",22,"bold")
label(.975,.902,f"{len(benefit)} synthetic histories",14,"bold",green,"right")
ax.plot([.024,.975],[.815,.815],color=rule,lw=1)
label(.024,.721,"Decision rule",14,"bold")
label(.465,.721,"Cycle cost",14,"bold",ink,"right")
label(.626,.721,"Downtime (h)",14,"bold",ink,"right")
for i,(t,df) in enumerate([("Original rolling strategy",baseline),("Reheater loss and time remaining",joint),("Reheater loss alone",state)]):
    y = .594 - i * .13
    color, wt = (green,"bold") if i==1 else (ink,"normal")
    label(.024,y,t,13.2,wt,color)
    label(.465,y,f"{df.cost.mean():.2f}",14,wt,color,"right")
    label(.626,y,f"{df.downtime_h.mean():.1f}",14,wt,color,"right")
ax.plot([.657,.657],[.276,.752],color=rule,lw=.85)
label(.685,.721,"Change from the original strategy",13.3,"bold")
for i,(txt,v) in enumerate(zip(("Lower cost","Same cost","Higher cost"),n)):
    y=.594-i*.13
    label(.685,y,txt,12.6)
    ax.add_patch(Rectangle((.792,y-.023),.124*v/max(n),.046,color=[green,"#93A8B7",slate][i]))
    label(.974,y,str(v),13,"bold",ink,"right")
ax.plot([.024,.975],[.247,.247],color=rule,lw=1)
label(.024,.16,f"The combined rule saved {benefit.mean():.2f} cost units per cycle on average (paired 95% interval {quant[0]:.2f} to {quant[1]:.2f}).",13.5,"bold",green)
label(.024,.068,"The three right-hand counts compare the combined rule with the original strategy. Costs are in simulation units.",12, "normal",slate)
fig.savefig(here / "synthetic-results.png",dpi=150,metadata={"Software":"Matplotlib"})
