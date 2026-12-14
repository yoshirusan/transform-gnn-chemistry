"""Make a vector figure and a PNG from the saved development predictions."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = ROOT / "reports/011"
BLUE, ORANGE, GREY = "#006D77", "#BE5525", "#526477"


def main():
    results = json.loads((OUT / "summary.json").read_text())
    scores = results["scores"]
    df = pd.read_csv(OUT / "dev_oof.csv")
    has_pair = df.negative_insertion_eV_Na.notna()
    pred = df.filter(regex=r"^balanced_r\d+$").mean(axis=1)
    plt.rcParams.update({"font.size": 10, "axes.spines.right": False,
                         "axes.spines.top": False, "svg.fonttype": "none",
                         "svg.hashsalt": "experiment011", "axes.edgecolor": GREY})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(left=.075, right=.97, bottom=.16, top=.86, wspace=.6)
    ax.plot([.8, 5.6], [.8, 5.6], ls="--", color=GREY, lw=1, zorder=0)
    for mask, color, name, marker in [(has_pair, BLUE, "Both endpoints", "o"),
                                       (~has_pair, ORANGE, "Host fallback", "^")]:
        ax.scatter(df.average_voltage[mask], pred[mask], color=color, marker=marker,
                   label=f"{name} (n = {mask.sum()})", alpha=.8, s=28,
                   edgecolors="white", linewidths=.4)
    ax.set(aspect="equal", xlim=(.8, 5.6), ylim=(.8, 5.6),
           xlabel="DFT average voltage (V)", ylabel="Predicted average voltage (V)")
    ax.set_title("A   Grouped cross-validation", loc="left", weight="bold", pad=14)
    ax.legend(loc="upper left", frameon=False, fontsize=9, handletextpad=.35)
    base, new = [scores[key]["leave_one_family_out"] for key in ("009_rebuilt", "balanced")]
    families = sorted(new, key=lambda f: -new[f][0])
    for i, f in enumerate(families):
        bx.plot([new[f][1], base[f][1]], [i, i], color="#C2CAD0", lw=2, zorder=1)
    for data, color, name, mark in [(base, GREY, "Previous ensemble", "s"),
                                     (new, BLUE, "Balanced model", "o")]:
        bx.scatter([data[f][1] for f in families], range(len(families)), color=color,
                   s=48, label=name, marker=mark, zorder=2)
    bx.set_yticks(range(len(families)), [f"{f.capitalize()} ({new[f][0]})" for f in families])
    bx.set(xlim=(0, .7), ylim=(len(families)-.5, -1.25), xlabel="Mean absolute error (V)")
    bx.set_title("B   Leave-one-family-out error", loc="left", weight="bold", pad=14)
    bx.set_axisbelow(True)
    bx.grid(axis="x", alpha=.25)
    bx.legend(loc="upper left", ncols=2, frameon=False, fontsize=9,
              columnspacing=1, handletextpad=.35)
    fig.savefig(OUT / "validation.svg", metadata={"Date": None}, bbox_inches="tight")
    fig.savefig(OUT / "validation.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
