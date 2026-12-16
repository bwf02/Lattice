#!/usr/bin/env python3
"""Plot NVIDIA A100 (Ampere SM80) MoE and Dense 2D kernel benchmarks in LATTICE EuroSys style."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path(__file__).resolve().parents[3] / "artifacts/results/a100_ampere"
THESIS_FIG_DIR = Path("/Users/buwf/Code/papers/xidian-master-paper/latex/xidian/figs/ch4")

# Exact LATTICE EuroSys color palette
ORANGE = "#E7A28D"
GRAY = "#B9C0C5"
BLUE = "#9DBDD7"
LIGHT_BLUE = "#C7D9E8"
PURPLE = "#CAB5D7"
EDGE = "#4E5961"
GRID = "#E5E8EA"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "axes.linewidth": 0.65,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "hatch.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelcolor": EDGE,
        "text.color": "#242A2E",
        "xtick.color": EDGE,
        "ytick.color": EDGE,
        "savefig.facecolor": "white",
    })


def style_ax(ax, baseline: bool = True) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#59636B")
    ax.tick_params(length=2.5, width=0.65, pad=2)
    ax.grid(axis="y", color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    if baseline:
        ax.axhline(1.0, color="#242A2E", linewidth=0.95, linestyle=(0, (4, 2)), zorder=4)


def save_fig(fig, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    THESIS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(THESIS_FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def geomean(vals: list[float]) -> float:
    return math.exp(mean(math.log(v) for v in vals))


def plot_moe_decoding(rows: list[dict]) -> None:
    """Figure 1: RTX 3090 MoE Decoding (BS=8..128) speedup over cuBLAS Grouped."""
    by_key = defaultdict(dict)
    for r in rows:
        by_key[(r["model"], r["projection"], int(r["token_bs"]))][r["backend"]] = float(r["latency_us"])

    models = [("qwen15", "Q1.5"), ("deepseek_v2_lite", "DS-V2"), ("qwen3_30b", "Q3"), ("llama4_scout", "L4")]
    batches = [8, 16, 32, 64, 128]
    series = [
        ("LATTICE (A100)", "lattice_ampere", ORANGE, "xx"),
        ("Ideal-SlideSparse", "slidesparse_cusparselt", BLUE, "//"),
        ("SlideSparse", "slidesparse_cusparselt_with_activation", LIGHT_BLUE, "\\\\"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.05), sharey=True)
    x = np.arange(len(batches), dtype=float)
    w = 0.19
    handles = None

    for ax, (m_key, m_lbl) in zip(axes, models):
        style_ax(ax, baseline=True)
        ax.set_title(m_lbl, pad=4, fontweight="bold")
        for idx, (lbl, b_key, col, hatch) in enumerate(series):
            ys = []
            for bs in batches:
                vals = []
                for proj in ("gate_up", "down"):
                    d = by_key.get((m_key, proj, bs), {})
                    if "cublas_grouped" in d and b_key in d:
                        vals.append(d["cublas_grouped"] / d[b_key])
                ys.append(geomean(vals) if vals else 0.0)
            xpos = x + (idx - 1.0) * w
            bars = ax.bar(
                xpos, ys, width=w,
                color=col, edgecolor=EDGE, linewidth=0.55, hatch=hatch, label=lbl, zorder=3,
            )
            if idx == 0:
                for xi, yi in zip(xpos, ys):
                    if yi > 0:
                        ax.text(xi, yi + 0.03, f"{yi:.2f}", ha="center", va="bottom", fontsize=5.8, color="#242A2E")
        ax.set_xticks(x)
        ax.set_xticklabels([str(b) for b in batches])
        ax.set_xlabel("Batch Size")
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    axes[0].set_ylabel("Speedup over cuBLAS Grouped")
    axes[0].set_ylim(0, 1.72)
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.6)
    save_fig(fig, "a100_moe_decoding_speedup")


def plot_moe_prefill(rows: list[dict]) -> None:
    """Figure 2: RTX 3090 MoE Prefill (BS=4K..32K) geomean speedup over cuBLAS Grouped."""
    by_key = defaultdict(dict)
    for r in rows:
        by_key[(r["model"], r["projection"], int(r["token_bs"]))][r["backend"]] = float(r["latency_us"])

    batches = [4096, 8192, 16384, 32768]
    batch_labels = ["4K", "8K", "16K", "32K"]
    models = ["qwen15", "deepseek_v2_lite", "qwen3_30b", "llama4_scout"]
    series = [
        ("LATTICE (A100)", "lattice_ampere", ORANGE, "xx"),
        ("Ideal-SlideSparse", "slidesparse_cusparselt", BLUE, "//"),
        ("SlideSparse (w/ act)", "slidesparse_cusparselt_with_activation", LIGHT_BLUE, "\\\\"),
    ]

    fig, ax = plt.subplots(figsize=(4.4, 2.2))
    style_ax(ax, baseline=True)
    x = np.arange(len(batches), dtype=float)
    w = 0.18

    for idx, (lbl, b_key, col, hatch) in enumerate(series):
        gms, los, his = [], [], []
        for bs in batches:
            vals = []
            for m in models:
                for proj in ("gate_up", "down"):
                    d = by_key.get((m, proj, bs), {})
                    if "cublas_grouped" in d and b_key in d:
                        vals.append(d["cublas_grouped"] / d[b_key])
            gm = geomean(vals)
            gs = math.exp(stdev(math.log(v) for v in vals)) if len(vals) > 1 else 1.0
            gms.append(gm)
            los.append(gm - gm / gs)
            his.append(gm * gs - gm)
        xpos = x + (idx - 1.0) * w
        ax.bar(
            xpos, gms, width=w, yerr=[los, his],
            color=col, edgecolor=EDGE, linewidth=0.55, hatch=hatch, label=lbl,
            error_kw={"elinewidth": 0.65, "capsize": 2, "ecolor": EDGE}, zorder=3,
        )
        if idx == 0:
            for xi, yi, hi in zip(xpos, gms, his):
                ax.text(xi, yi + hi + 0.04, f"{yi:.2f}×", ha="center", va="bottom", fontsize=6.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(batch_labels)
    ax.set_xlabel("Token Batch Size (Prefill)")
    ax.set_ylabel("Geomean Speedup vs cuBLAS Grouped")
    ax.set_ylim(0, 2.65)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.18), columnspacing=0.9)
    fig.tight_layout()
    save_fig(fig, "a100_moe_prefill_speedup")


def plot_dense_2d(rows: list[dict]) -> None:
    """Figure 3: RTX 3090 Dense 2D GEMM speedup over cuBLAS (torch.mm) for gate_up & down."""
    by_key = defaultdict(dict)
    for r in rows:
        by_key[(r["model"], r["projection"], int(r["M"]))][r["backend"]] = float(r["latency_us"])

    models = [
        ("qwen3_8b", "Qwen3-8B", ORANGE, "o"),
        ("llama31_8b", "Llama-3.1-8B", BLUE, "s"),
        ("qwen25_14b", "Qwen2.5-14B", PURPLE, "^"),
        ("llama31_70b", "Llama-3.1-70B", "#7FB5A4", "D"),
    ]
    ms = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    x = np.arange(len(ms), dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), sharey=True)
    max_y = 1.45
    for ax, proj, title in zip(axes, ("gate_up", "down"), ("FFN gate_up Projection", "FFN down Projection")):
        style_ax(ax, baseline=True)
        ax.set_title(title, pad=5, fontweight="bold")
        for m_key, m_lbl, col, mk in models:
            ys = [by_key[(m_key, proj, m)]["cublas_mm"] / by_key[(m_key, proj, m)]["lattice_ampere_2d"] for m in ms]
            max_y = max(max_y, max(ys))
            ax.plot(x, ys, marker=mk, markersize=4.2, linewidth=1.35, color=col, label=m_lbl, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([str(m) for m in ms], rotation=25)
        ax.set_xlabel("Tokens (M)")

    axes[0].set_ylabel("Speedup over cuBLAS (torch.mm)")
    axes[0].set_ylim(0.90, max_y + 0.08)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.8)
    save_fig(fig, "a100_dense_2d_speedup")


def main() -> None:
    apply_style()
    moe_rows = load_csv(OUT_DIR / "results_moe_a100.csv")
    dense_rows = load_csv(OUT_DIR / "results_dense_2d_a100.csv")
    plot_moe_decoding(moe_rows)
    plot_moe_prefill(moe_rows)
    plot_dense_2d(dense_rows)


if __name__ == "__main__":
    main()
