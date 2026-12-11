#!/usr/bin/env python3
"""Plot the Qwen3 M=16K end-to-end time breakdown."""

from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "remote_results"
OUTPUT = HERE.parent / "figures/e2e/qwen3_m16k_breakdown.pdf"

BACKENDS = ["deep_gemm", "sparse_gemm"]
LABELS = ["DeepGEMM", "Lattice"]
EDGE = "#4E5961"


def read_rows(path):
    with path.open(newline="") as stream:
        return {row["backend"]: row for row in csv.DictReader(stream)}


def stacked_panel(ax, rows, fields, names, colors, title, show_xlabel):
    y = np.arange(len(BACKENDS))
    left = np.zeros(len(BACKENDS))
    totals = np.zeros(len(BACKENDS))
    for field, name, color in zip(fields, names, colors):
        values = np.array([float(rows[backend][field]) for backend in BACKENDS])
        ax.barh(
            y, values, left=left, height=0.36, color=color, edgecolor=EDGE,
            linewidth=0.45, label=name, zorder=3,
        )
        left += values
        totals += values

    for yi, total in zip(y, totals):
        ax.text(total + 7, yi, f"{total:.1f} ms", ha="left", va="center",
                fontsize=6.8, fontweight="bold", color="#30373C")

    ax.set_title(title, loc="left", fontsize=8.0, fontweight="bold", pad=22)
    ax.set_yticks(y, LABELS)
    ax.invert_yaxis()
    ax.set_ylim(1.336, -0.336)  # Preserve row spacing while slimming the bars.
    ax.set_xlim(0, 600)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.grid(axis="x", color="#E3E7EA", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#64717A")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=2.5, width=0.6, color="#64717A", pad=1.5)
    if show_xlabel:
        ax.set_xlabel("Latency (ms)", fontsize=7.4, fontweight="bold", labelpad=2)
    else:
        ax.tick_params(labelbottom=False)
        ax.spines["bottom"].set_visible(False)
    ax.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=len(fields),
        frameon=False, handlelength=1.15, columnspacing=0.8,
        handletextpad=0.35, borderaxespad=0, fontsize=5.65,
    )


def main():
    overall = read_rows(RESULTS / "e2e_breakdown.csv")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 7.2,
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(3.33, 1.50))
    stacked_panel(
        ax, overall,
        ["attention_ms", "routed_moe_ms", "layer_other_ms", "framework_other_ms"],
        ["Attention", "Routed MoE", "Layer other", "Framework other"],
        ["#9DBCD2", "#E7A28D", "#C8CDD1", "#EEE1B7"],
        "", True,
    )
    fig.subplots_adjust(left=0.235, right=0.98, top=0.68, bottom=0.29)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
