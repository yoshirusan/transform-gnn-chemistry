"""Draw the profile and prioritization results from the saved tables offline."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"reports/014"
INK, RAW, CAL, ACCENT = "#152e42", "#b65316", "#007d78", "#6f549d"


def comparisons(ax, source):
    rows = pd.read_csv(OUT/f"{source}_comparison.csv")
    table = rows[rows.system.str.contains("_")].pivot(
        index="system", columns="method", values="profile_mae").sort_values("chgnet")
    y = np.arange(len(table))
    ax.hlines(y, table.chgnet, table.chgnet_curve, color="#a1b2bc", lw=1.8)
    for label, key, color, marker in [("Raw", "chgnet", RAW, "o"),
                                        ("Corrected", "chgnet_curve", CAL, "D")]:
        ax.scatter(table[key], y, s=78 if key == "chgnet" else 24, edgecolor=color,
                   facecolor="none" if key == "chgnet" else color, linewidth=1.6,
                   marker=marker, label=label, zorder=3)
    ax.set_yticks(y, table.index.str.replace("_", "–"))
    ax.set_ylim(-.7, len(y)-.3)
    ax.set_xlim(left=0)
    ax.set_xlabel("Mean absolute profile error (V)")
    ax.legend(loc="lower right", handletextpad=.25, facecolor="white", framealpha=.95, edgecolor="none")


def draw():
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "legend.fontsize": 9,
                         "svg.hashsalt": "oxide-014"})
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(10.5, 7.5), layout="constrained")
    for ax, title in zip((a, b, c, d), [
            "A    Mn–Ni voltage profile", "B    CHGNet vs DFT  ·  10 mixtures",
            "C    CHGNet vs measurements  ·  6 mixtures", "D    DFT rechecks  ·  10 mixtures"], strict=True):
        ax.set_title(title, loc="left", pad=12, fontweight="bold", fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax in (b, c) else "y", color="#e0e8ec")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b9c8ce")
        ax.tick_params(length=0, pad=6)
    segments = pd.read_csv(OUT/"profiles.csv")
    for method, label, color, style in [
            ("dft", "DFT", INK, "-"), ("chgnet", "Raw CHGNet", RAW, "--"),
            ("chgnet_curve", "Corrected CHGNet", CAL, "-")]:
        t = segments[(segments.system == "Mn_Ni") & (segments.method == method)].sort_values("x0")
        a.stairs(t.voltage, np.r_[t.x0, t.x1.iloc[-1]], baseline=None,
                 label=label, color=color, lw=2, linestyle=style)
    a.set(xlim=(0, 1), ylim=(1.95, 4.8), xlabel="Sodium content x", ylabel="Voltage vs Na/Na⁺ (V)")
    a.legend(loc="lower left", frameon=False)
    comparisons(b, "dft")
    comparisons(c, "measurement")
    scores = pd.read_csv(ROOT/"reports/015/summary.csv")
    for key, label, color, style in [
            ("random", "Random", INK, "o--"), ("even", "Evenly spaced", ACCENT, "s:"),
            ("mean", "Model-guided", CAL, "D-")]:
        t = scores[scores.method == key].sort_values("budget")
        d.plot(t.budget, t.profile_mae, style, label=label, color=color, lw=2, markersize=5)
    d.set(ylim=(0, .35), xticks=sorted(scores.budget.unique()),
          xlabel="Attempted calculations per system (of 82)", ylabel="Mean profile error (V)")
    d.legend(loc="upper right", frameon=False)
    fig.get_layout_engine().set(w_pad=.12, h_pad=.12, wspace=.06, hspace=.07)
    fig.savefig(OUT/"profiles.png", dpi=300)
    fig.savefig(OUT/"profiles.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
