#!/usr/bin/env python3
"""Plot the audited prefill and decode serving results."""

from pathlib import Path
import argparse
import csv
import math

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
PAPER_ROOT = HERE.parents[1]
SOURCE = (
    PAPER_ROOT.parents[1]
    / "experiments/e2e/slidesparse_20260906/paper_figure_data.csv"
)
MODELS = ["qwen15", "deepseek_v2_lite", "qwen3", "llama4_scout"]
MODEL_LABELS = ["Qwen1.5", "DeepSeek-V2", "Qwen3", "Llama 4"]
PREFILL_CASES = ["m4096", "m8192", "m16384", "m32768"]
PREFILL_LABELS = ["$M$=4K", "$M$=8K", "$M$=16K", "$M$=32K"]
DECODE_CASES = ["c8", "c16", "c32", "c64"]
DECODE_LABELS = [
    "$\\mathbf{BS}$=8",
    "$\\mathbf{BS}$=16",
    "$\\mathbf{BS}$=32",
    "$\\mathbf{BS}$=64",
]

LOSPARSE_COLOR = "#E7A28D"
DEEP_COLOR = "#B9C0C5"
SLIDESPARSE_COLOR = "#9DBCD2"
BAR_EDGE = "#4E5961"


def configure_axis(ax, title, show_ylabel, ylabel, ylim, yticks):
    ax.set_title(
        title,
        loc="left",
        pad=1.5,
        fontsize=7.8,
        fontweight="bold",
    )
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.axhline(1.0, color="#242A2E", linewidth=1.0, linestyle=(0, (4, 2)), zorder=4)
    ax.grid(axis="y", color="#E5E8EA", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#59636B")
    ax.spines["bottom"].set_color("#59636B")
    ax.tick_params(axis="both", length=2.5, width=0.65, color="#59636B", pad=1.5)
    if show_ylabel:
        ax.set_ylabel(ylabel, fontsize=7.8, fontweight="bold")
    else:
        ax.tick_params(labelleft=False)


def plot_panel(ax, values, title, ylabel, ylim, yticks, show_ylabel=False, slidesparse=None):
    x = np.arange(len(MODELS))
    width = 0.23 if slidesparse is not None else 0.34
    bars = ax.bar(
        x - width if slidesparse is not None else x - width / 2,
        values,
        width,
        color=LOSPARSE_COLOR,
        edgecolor=BAR_EDGE,
        linewidth=0.45,
        hatch="xx",
        label="LATTICE",
        zorder=3,
    )
    ax.bar(
        x if slidesparse is not None else x + width / 2,
        np.ones(len(MODELS)),
        width,
        color=DEEP_COLOR,
        edgecolor=BAR_EDGE,
        linewidth=0.45,
        label="DeepGEMM",
        zorder=3,
    )
    if slidesparse is not None:
        ax.bar(
            x + width, slidesparse, width, color=SLIDESPARSE_COLOR,
            edgecolor=BAR_EDGE, linewidth=0.45, hatch="/",
            label="SlideSparse", zorder=3,
        )
    for bar, value in zip(bars, values):
        y = value + 0.035
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.0,
            fontweight="bold",
            color="#2F3539",
            clip_on=False,
        )
    ax.set_xticks(x, MODEL_LABELS, rotation=18, ha="right", rotation_mode="anchor")
    ax.margins(x=0.035)
    configure_axis(ax, title, show_ylabel, ylabel, ylim, yticks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-stem", type=Path, default=HERE / "serving_performance")
    args = parser.parse_args()
    with args.source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {
        (row["profile"], row["case"], row["model"]): float(row["speedup"])
        for row in rows
    }
    expected = {(p, c, m) for p, cases in (("prefill", PREFILL_CASES), ("decode", DECODE_CASES))
                for c in cases for m in MODELS}
    if set(lookup) != expected or len(rows) != len(expected):
        raise ValueError("Expected exactly 32 unique serving configurations")
    slidesparse_lookup = None
    if rows and "slidesparse_speedup" in rows[0]:
        slidesparse_lookup = {
            (r["profile"], r["case"], r["model"]): float(r["slidesparse_speedup"])
            for r in rows
        }
    for values in (lookup, slidesparse_lookup or {}):
        if any(not math.isfinite(v) or v <= 0 for v in values.values()):
            raise ValueError("Speedups must be finite and positive")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 8,
            "hatch.linewidth": 0.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(7.08, 2.95))
    grid = fig.add_gridspec(
        2,
        12,
        left=0.075,
        right=0.995,
        bottom=0.16,
        top=0.85,
        hspace=0.68,
        wspace=0.42,
    )
    prefill_axes = [fig.add_subplot(grid[0, i * 3 : (i + 1) * 3]) for i in range(4)]
    decode_axes = [fig.add_subplot(grid[1, i * 3 : (i + 1) * 3]) for i in range(4)]

    for index, (ax, case, label) in enumerate(
        zip(prefill_axes, PREFILL_CASES, PREFILL_LABELS)
    ):
        values = [lookup[("prefill", case, model)] for model in MODELS]
        plot_panel(
            ax,
            values,
            label,
            "Prefill speedup",
            (0.0 if slidesparse_lookup is not None else 0.5, 4.25),
            [0.0 if slidesparse_lookup is not None else 0.5, 1.0, 2.0, 3.0, 4.0],
            show_ylabel=index == 0,
            slidesparse=([slidesparse_lookup[("prefill", case, model)] for model in MODELS]
                         if slidesparse_lookup is not None else None),
        )

    for index, (ax, case, label) in enumerate(
        zip(decode_axes, DECODE_CASES, DECODE_LABELS)
    ):
        values = [lookup[("decode", case, model)] for model in MODELS]
        plot_panel(
            ax,
            values,
            label,
            "Decode speedup",
            (0.0 if slidesparse_lookup is not None else 0.5, 1.6),
            ([0.0, 0.5, 1.0, 1.5] if slidesparse_lookup is not None else [0.5, 1.0, 1.5]),
            show_ylabel=index == 0,
            slidesparse=([slidesparse_lookup[("decode", case, model)] for model in MODELS]
                         if slidesparse_lookup is not None else None),
        )

    fig.supxlabel("Model", y=0.025, fontsize=8.2)
    handles, labels = prefill_axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3 if slidesparse_lookup is not None else 2,
        frameon=False,
        bbox_to_anchor=(0.53, 0.995),
        handlelength=1.45,
        columnspacing=1.5,
    )

    fig.savefig(args.output_stem.with_suffix(".pdf"))
    fig.savefig(args.output_stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
