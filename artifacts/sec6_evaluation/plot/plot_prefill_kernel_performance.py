#!/usr/bin/env python3
"""Plot prefill-scale LoSparse speedups across MoE model shapes."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = (
    ROOT
    / "experiments/kernel/paper_kernel_20260824/processed/"
    "full_baselines_bf16_expanded/per_seed_paired.csv"
)

BATCHES = [4096, 8192, 16384, 32768]
SERIES = [
    ("LATTICE", "sparse_gemm_us", "#E7A28D", "xx"),
    ("DeepGEMM", "deepgemm_grouped_us", "#B9C0C5", ""),
    ("SlideSparse", "slidesparse_cusparselt_us", "#9DBDD7", "//"),
    (
        "SlideSparse + Prep.",
        "slidesparse_cusparselt_with_activation_us",
        "#C7D9E8",
        "\\\\",
    ),
]


def load_rows() -> dict[tuple[int, str, str], list[dict[str, str]]]:
    grouped: dict[tuple[int, str, str], list[dict[str, str]]] = defaultdict(list)
    with SOURCE.open(newline="") as stream:
        for row in csv.DictReader(stream):
            batch = int(row["token_bs"])
            if batch in BATCHES:
                grouped[(batch, row["model"], row["projection"])].append(row)
    return grouped


def summarize(
    rows: dict[tuple[int, str, str], list[dict[str, str]]],
    batch: int,
    latency_key: str,
) -> tuple[float, float, float]:
    shape_means = []
    for (row_batch, _, _), samples in rows.items():
        if row_batch != batch:
            continue
        shape_means.append(
            mean(
                float(sample["deepgemm_grouped_us"]) / float(sample[latency_key])
                for sample in samples
            )
        )

    log_values = [math.log(value) for value in shape_means]
    geometric_mean = math.exp(mean(log_values))
    geometric_std = math.exp(stdev(log_values)) if len(log_values) > 1 else 1.0
    return (
        geometric_mean,
        geometric_mean - geometric_mean / geometric_std,
        geometric_mean * geometric_std - geometric_mean,
    )


def main() -> None:
    rows = load_rows()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 7.2,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.3,
            "hatch.linewidth": 0.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(3.35, 2.12))
    x = np.arange(len(BATCHES), dtype=float)
    bar_width = 0.145

    for series_index, (label, latency_key, color, hatch) in enumerate(SERIES):
        summaries = [summarize(rows, batch, latency_key) for batch in BATCHES]
        values = [summary[0] for summary in summaries]
        lower = [summary[1] for summary in summaries]
        upper = [summary[2] for summary in summaries]
        offset = (series_index - (len(SERIES) - 1) / 2) * bar_width
        ax.bar(
            x + offset,
            values,
            bar_width,
            yerr=np.array([lower, upper]),
            label=label,
            color=color,
            edgecolor="#4E5961",
            linewidth=0.45,
            hatch=hatch,
            error_kw={
                "elinewidth": 0.5,
                "ecolor": "#4E5961",
                "capsize": 1.3,
                "capthick": 0.5,
            },
            zorder=3,
        )

    ax.axhline(1.0, color="#242A2E", linewidth=1.0, linestyle=(0, (4, 2)), zorder=4)
    ax.set_ylim(0, 1.58)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.set_xticks(x, ["4K", "8K", "16K", "32K"])
    ax.set_xlabel("M")
    ax.set_ylabel("Speedup over DeepGEMM")
    ax.grid(axis="y", color="#E5E8EA", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#59636B")
    ax.spines["bottom"].set_color("#59636B")
    ax.tick_params(length=2.5, width=0.65, color="#59636B")

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.185, 0.955),
        frameon=False,
        handlelength=1.35,
        columnspacing=0.9,
        labelspacing=0.30,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.185, right=0.99, bottom=0.205, top=0.825)
    fig.savefig(HERE / "h20_prefill_kernel_performance.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        HERE / "h20_prefill_kernel_performance.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
