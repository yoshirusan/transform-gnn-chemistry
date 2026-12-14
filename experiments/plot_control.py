"""Plot only the paired DFT control and fixed-composition ranking."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]/"reports/018"
INK, GREEN, RED, PURPLE = "#182f46", "#007b78", "#b04b13", "#6a519d"


def draw():
    gaps = pd.read_csv(OUT/"voltages.csv")
    gaps = gaps[gaps["mode"].eq("structure") & gaps.full].sort_values("workflow_gap")
    ranking = pd.read_csv(OUT/"ordering_systems.csv")
    order = ranking[ranking.model == "chgnet"].sort_values("regret_meV").system
    plt.rcParams.update({"font.size":10, "text.color":INK, "axes.labelcolor":INK,
                         "xtick.color":INK,"ytick.color":INK,"svg.hashsalt":"workflow018"})
    fig, (a,b) = plt.subplots(1,2,figsize=(10.8,5.8),layout="constrained")
    for ax, title in [(a,"A    Matched full reactions"),(b,"B    Selection at fixed composition")]:
        ax.set_title(title, loc="left", pad=12, fontsize=12, fontweight="bold")
        ax.spines[["left","right","top"]].set_visible(False)
        ax.spines["bottom"].set_color("#a2b8bf")
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dce6ea")
        ax.tick_params(length=0,pad=5)
    y = np.arange(len(gaps))
    a.axvline(0,color=INK,lw=1)
    for i,(key,name,color,marker) in enumerate([
            ("workflow_gap","MPtrj DFT",INK,"s"),
            ("chgnet_external_gap","CHGNet",GREEN,"o"),
            ("mace_external_gap","MACE",RED,"^")]):
        offset = (.19-i*.19)
        a.hlines(y+offset,gaps[key],0,color=color,alpha=.4,lw=1.6)
        a.scatter(gaps[key], y+offset, s=42, marker=marker, color=color,label=name,zorder=3)
    a.set(yticks=y, yticklabels=gaps.system, xlim=(-.95,.04), ylim=(-.9,5.65),
          xlabel="Voltage minus external DFT (V)")
    a.legend(loc="lower left",ncols=3,frameon=False,fontsize=9,handletextpad=.3,columnspacing=1)
    y = np.arange(len(order))
    for model,metric,name,color,marker,offset in [
            ("chgnet","regret_meV","CHGNet",GREEN,"o",.12),
            ("mace","regret_meV","MACE",RED,"^",-.12),
            ("chgnet","random_meV","Random",INK,"s",0)]:
        group = ranking[ranking.model == model].set_index("system").loc[order]
        b.scatter(group[metric],y+offset,color=color,s=28,marker=marker,label=name)
    b.set_xscale("symlog",linthresh=2)
    b.set(yticks=y,yticklabels=order.str.replace("_","–"),xlim=(-.3,220),ylim=(-1.85,16.7),
          xlabel="Mean excess DFT energy (meV per TMO₂)")
    b.set_xticks([0,1,2,5,10,20,50,100,200],["0","1","2","5","10","20","50","100","200"])
    b.legend(loc="lower left",ncols=3,frameon=False,fontsize=9,handletextpad=.3,columnspacing=1)
    fig.get_layout_engine().set(w_pad=.12,h_pad=.12,wspace=.06)
    fig.savefig(OUT/"control.png",dpi=300)
    fig.savefig(OUT/"control.svg",metadata={"Date":None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
