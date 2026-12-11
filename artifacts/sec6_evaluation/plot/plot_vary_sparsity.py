#!/usr/bin/env python3
"""Plot Qwen3 gate/up kernel latency across HiBNM sparsity ratios."""

from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "qwen3_vary_sparsity_aligned_16k.csv"
OUTPUT = HERE.parent / "figures/kernel_analysis/qwen3_vary_sparsity.pdf"


def main():
    with SOURCE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: float(row["element_sparsity"]))

    sparsity = [100 * float(row["element_sparsity"]) for row in rows]
    patterns = [f'{row["block_n"]}:{row["block_m"]}' for row in rows]
    deep = np.array([float(row["deepgemm_mean_us"]) / 1000 for row in rows])
    sparse = np.array([float(row["losparse_mean_us"]) / 1000 for row in rows])
    speedup = np.array([float(row["speedup_over_deepgemm"]) for row in rows])

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.4,
        "hatch.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(3.33, 1.72))
    x = np.arange(len(rows))
    edge = "#4E5961"
    ax.fill_between(x, sparse, deep, color="#E7A28D", alpha=0.18, zorder=1)
    ax.plot(x, deep, color="#7F8A92", linewidth=1.35, marker="o",
            markersize=5.0, markerfacecolor="#B9C0C5", markeredgecolor=edge,
            markeredgewidth=0.55, label="DeepGEMM", zorder=3)
    ax.plot(x, sparse, color="#C97860", linewidth=1.55, marker="D",
            markersize=5.1, markerfacecolor="#E7A28D", markeredgecolor=edge,
            markeredgewidth=0.55, label="LoSparse", zorder=4)

    for xi, latency, value in zip(x, sparse, speedup):
        ax.text(xi, latency - 0.13, f"{value:.2f}$\\times$",
                ha="center", va="top",
                fontsize=7.0, fontweight="bold", color="#30373C")

    ax.set_xticks(x, [f"{s:g}%\n({pattern})" for s, pattern in zip(sparsity, patterns)])
    ax.set_xlabel("Element sparsity (HiBNM pattern)", fontweight="bold", labelpad=2)
    ax.set_ylabel("Latency (ms)", fontweight="bold")
    ax.set_xlim(-0.14, len(rows) - 0.86)
    ax.set_ylim(4.05, 6.15)
    ax.set_yticks([4.0, 4.5, 5.0, 5.5, 6.0])
    ax.grid(axis="y", color="#E3E7EA", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#64717A")
    ax.tick_params(axis="both", length=2.5, width=0.6, color="#64717A", pad=1.5)
    ax.legend(loc="lower left", frameon=False, ncol=2, columnspacing=1.0,
              handlelength=1.5, handletextpad=0.4, borderaxespad=0.25)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.25)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300,
                bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
