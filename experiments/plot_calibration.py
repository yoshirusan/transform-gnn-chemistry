"""Draw Figure 3 from experiment 017 tables without network access."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]/"reports/017"
INK, RAW, PARENT, SHARED = "#152e42", "#b65316", "#007d78", "#6f549d"


def draw():
    scores = pd.read_csv(OUT/"systems.csv")
    table = scores[scores.model == "chgnet"].pivot(
        index="system", columns="method", values="profile_mae").sort_values("raw")
    permutations = pd.read_csv(OUT/"permutations.csv")
    runs = permutations[permutations.model == "chgnet"]
    assigned = runs[runs.original].profile_mae.item()
    count = (runs.profile_mae <= assigned + 1e-10).sum()
    plt.rcParams.update({"font.size": 10, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "svg.hashsalt": "calibration17"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.2), layout="constrained",
                               gridspec_kw={"width_ratios": [1.2, 1]})
    for ax, title in zip((a, b), ("A    Error against measured curves", "B    Reassigning the metal offsets")):
        ax.set_title(title, fontsize=12, fontweight="bold", pad=14, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is a else "y", color="#e0e8ec")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a1b2bc")
        ax.tick_params(length=0, pad=5)
    y = np.arange(len(table))
    a.hlines(y, table.experiment_parents, table.raw, color="#b1c1ca", lw=2)
    for label, col, marker, color in [("Raw CHGNet","raw","o",RAW),
                                      ("Five-metal offset","experiment","^",SHARED),
                                      ("Two-parent offset","experiment_parents","D",PARENT)]:
        a.scatter(table[col], y + (.19 if col == "experiment" else 0), marker=marker, s=44, label=label, color=color,
                  edgecolor="white", lw=.6, zorder=3)
    a.set(yticks=y, yticklabels=table.index.str.replace("_","–"), xlim=(0,1.2),
          ylim=(-.55,5.55), xlabel="Profile MAE (V)")
    a.legend(loc="lower right", fontsize=9, frameon=False, handletextpad=.4)
    edges = np.arange(.20, max(.48, runs.profile_mae.max()+.021), .02)
    b.hist(runs.profile_mae, bins=edges, color="#aec4d3", edgecolor="white")
    b.axvline(assigned, color=PARENT, lw=2)
    b.text(.96, .96, f"{count} of {len(runs)} assignments\nscored as well or better",
           transform=b.transAxes, ha="right", va="top", fontsize=9.5)
    b.text(assigned-.005, .72, f"Original\n{assigned:.3f} V", ha="right", va="top",
           transform=b.get_xaxis_transform(), color=PARENT, fontweight="bold")
    b.set(xlim=(edges[0],edges[-1]), xlabel="Mean profile MAE across six mixtures (V)",
          ylabel="Number of assignments")
    b.set_ylim(top=b.get_ylim()[1]*1.24)
    fig.get_layout_engine().set(w_pad=.11, h_pad=.12, wspace=.05)
    fig.savefig(OUT/"calibration.png", dpi=300)
    fig.savefig(OUT/"calibration.svg", metadata={"Date":None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
