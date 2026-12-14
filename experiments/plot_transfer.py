"""Plot the frozen benchmark and visually separate the exploratory analysis."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = ROOT / "reports/012"
TEAL, RED, GREY = "#006D77", "#B54418", "#50647B"


def main():
    dev = pd.read_csv(OUT / "dev_pairs.csv")
    external = pd.read_csv(OUT / "external_full.csv")
    mixed = pd.read_csv(ROOT / "reports/013/mixed_predictions.csv").sort_values("dft")
    plt.rcParams.update({"font.size": 10, "axes.spines.right": False,
                         "axes.spines.top": False, "svg.fonttype": "none",
                         "svg.hashsalt": "Na-transfer", "axes.edgecolor": GREY})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    a.set_title("A   CHGNet transfer", loc="left", fontweight="bold", pad=12)
    a.plot([.8, 5.6], [.8, 5.6], "--", color=GREY, lw=1)
    for data, label, color, marker in [(dev, "Development (160)", GREY, "o"),
                                      (external, "External (17)", RED, "^")]:
        a.scatter(data.dft, data.chgnet, label=label, c=color, alpha=.54 if data is dev else 1,
                  marker=marker, s=22 if data is dev else 42, edgecolors="white", linewidths=.4)
    a.set(xlabel="DFT average voltage (V)", ylabel="Predicted average voltage (V)",
          xlim=(.75, 5.65), ylim=(.75, 5.65))
    a.legend(loc="upper left", frameon=False, fontsize=9)
    b.set_title("B   External voltage errors", loc="left", fontweight="bold", pad=12)
    order = external.sort_values("dft")
    y = np.arange(len(order))
    b.hlines(y, order.chgnet-order.dft, order.mace-order.dft, lw=1, color="#A8B6C0")
    b.scatter(order.chgnet-order.dft, y, label="CHGNet", c=TEAL, s=23, zorder=3)
    b.scatter(order.mace-order.dft, y, label="MACE", c=RED, s=22, marker="s", zorder=3)
    b.axvline(0, color=GREY, lw=1, ls="--")
    b.set(yticks=y, yticklabels=order.system.str.replace("_", "–"),
          xlabel="Prediction minus DFT (V)", xlim=(-.95, .08), ylim=(-1, 18.5))
    b.tick_params(axis="y", labelsize=8)
    b.legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
    c.set_title("C   Exploratory calibration", loc="left", fontweight="bold", pad=12)
    y = np.arange(len(mixed))
    c.axvline(0, color=GREY, lw=1, ls="--")
    raw = mixed.chgnet_raw-mixed.dft
    corrected = mixed.chgnet_global-mixed.dft
    c.hlines(y, raw, corrected, lw=1, color="#A8B6C0")
    c.scatter(raw, y, c=GREY, s=28, marker="s", label="Raw", zorder=3)
    c.scatter(corrected, y, c=TEAL, s=28, label="Calibrated", zorder=3)
    c.set(yticks=y, yticklabels=mixed.system.str.replace("_", "–"), xlim=(-.72, .32),
          xlabel="CHGNet minus DFT (V)", ylim=(-.65, 10.5))
    c.legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
    for ax in (b, c):
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
    fig.savefig(OUT / "transfer.svg", metadata={"Date": None})
    fig.savefig(OUT / "transfer.png", dpi=300)
    fig.savefig(ROOT / "cache/transfer_preview.png", dpi=90)


if __name__ == "__main__":
    main()
