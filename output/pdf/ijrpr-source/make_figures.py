import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

base = Path("results")
out = Path("output/pdf/ijrpr-source/figures")
transfer = json.loads((base/"transfer_learning/metrics.json").read_text())
wide = json.loads((base/"transfer_learning/wide_metrics.json").read_text())
plt.rcParams.update({"font.size":9, "axes.spines.top":False, "axes.spines.right":False})
purple, teal, rust = "#5e3e9e", "#11796b", "#ad5626"

def save(fig, name):
    fig.savefig(out/name,dpi=250,bbox_inches="tight",pad_inches=.09)
    plt.close(fig)

fig,ax=plt.subplots(figsize=(7,1.35),layout="constrained")
ax.set_axis_off()
for i,(a,b) in enumerate([("CIFAR-10","32 × 32 RGB"),("Frozen ResNet-18","512 features"),("Trainable projection","8 groups × 4 angles"),("Shared 4-qubit circuit","8 passes × 4 measurements"),("Classical decoder","32 values → 10 classes")]):
    x=.010+.20*i
    ax.add_patch(plt.Rectangle((x,.19),.183,.62,color="#eee9f7",lw=0))
    ax.text(x+.0915,.58,a,ha="center",weight="bold",fontsize=8)
    ax.text(x+.0915,.37,b,ha="center",fontsize=7)
    if i<4: ax.annotate("",(x+.2,.50),(x+.183,.50),arrowprops={"arrowstyle":"->","color":purple})
save(fig,"architecture.png")

fig,ax=plt.subplots(figsize=(6.8,2.45),layout="constrained")
items=[("Original quantum head",wide["baseline"]["accuracy_pct"],purple),("Four-unit classical control",transfer["tasks"]["all-classes"]["models"]["classical"]["accuracy_pct"],teal),("Wide quantum head",wide["model"]["accuracy_pct"],rust)]
for i,(label,val,color) in enumerate(items):
    ax.barh(i,val,color=color,height=.56)
    ax.text(val+1.4,i,f"{val:.2f}%",va="center")
ax.set(yticks=range(len(items)),yticklabels=[x[0] for x in items],xlim=(0,100),xlabel="Test accuracy (%)")
ax.invert_yaxis()
save(fig,"transfer_accuracy.png")

fig, axes=plt.subplots(1,3,figsize=(7,2.75),layout="constrained")
task=transfer["tasks"]["all-classes"]
for ax,(label,model) in zip(axes,[("Original quantum",wide["baseline"]),("Classical control",task["models"]["classical"]),("Wide quantum",wide["model"])]):
    cm=np.array(model["confusion_matrix"])
    im=ax.imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap="Purples")
    ax.set(xticks=range(10),yticks=range(10),xlabel="Predicted class ID")
    ax.set_title(label,fontsize=9,weight="bold")
    ax.tick_params(length=0,labelsize=7)
axes[0].set_ylabel("True class ID")
fig.colorbar(im,ax=axes,shrink=.73,label="Share per true class")
save(fig,"confusion.png")

with (base/"transfer_learning/wide_training_history.csv").open() as f:
    history=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(7,2.4),layout="constrained")
epoch=[int(r["epoch"]) for r in history]
for ax,key,ylabel in ((axes[0],"accuracy_pct","Accuracy (%)"),(axes[1],"loss","Negative log likelihood")):
    for part,style in (("train","-"),("validation","--")):
        ax.plot(epoch,[float(r[f"{part}_{key}"]) for r in history],style,label=part.title(),color=purple if part=="train" else rust)
    ax.axvline(wide["model"]["selected_epoch"],color="#757575",lw=1,ls=":")
    ax.set(xlabel="Epoch",ylabel=ylabel,xticks=[1,4,6,8,12,16])
    ax.legend(frameon=False,fontsize=8)
save(fig,"wide_learning.png")
