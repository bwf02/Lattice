#!/usr/bin/env python3
"""Plot NVIDIA A100 (Ampere SM80) 3-model x 3-backend SGLang E2E benchmarks in LATTICE EuroSys style."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path(__file__).resolve().parents[3] / "artifacts/results/a100_e2e"
THESIS_FIG_DIR = Path("/Users/buwf/Code/papers/xidian-master-paper/latex/xidian/figs/ch4")

# Exact LATTICE EuroSys color palette
ORANGE = "#E7A28D"
GRAY = "#B9C0C5"
BLUE = "#9DBDD7"
LIGHT_BLUE = "#C7D9E8"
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


def load_summary(model_dir: str) -> dict:
    with (OUT_DIR / model_dir / "summary.json").open() as f:
        return json.load(f)


def plot_e2e_decode(summaries: list[tuple[str, str, dict]]) -> None:
    """3-panel Decode TPOT speedup over Native SGLang (c8, c16, c32, c64)."""
    batches = ["c8", "c16", "c32", "c64"]
    labels_x = ["8", "16", "32", "64"]
    series = [
        ("LATTICE (25% HiBNM)", "sparse_gemm", ORANGE, "xx"),
        ("SlideSparse (25% 2:8->2:4)", "slidesparse", LIGHT_BLUE, "\\\\"),
    ]

    fig, axes = plt.subplots(1, len(summaries), figsize=(7.0, 2.15), sharey=True)
    x = np.arange(len(batches), dtype=float)
    w = 0.28
    handles = None
    max_y = 1.4

    for ax, (_, title, data) in zip(axes, summaries):
        style_ax(ax, baseline=True)
        ax.set_title(title, pad=4, fontweight="bold")
        base_dec = data["backends"]["baseline"]["decode"]
        for idx, (lbl, b_key, col, hatch) in enumerate(series):
            b_dec = data["backends"].get(b_key, {}).get("decode", {})
            ys = [
                base_dec[c]["median_tpot_ms"] / b_dec[c]["median_tpot_ms"]
                if c in base_dec and c in b_dec else 0.0
                for c in batches
            ]
            max_y = max(max_y, max(ys, default=1.0))
            xpos = x + (idx - 0.5) * w
            ax.bar(
                xpos, ys, width=w,
                color=col, edgecolor=EDGE, linewidth=0.55, hatch=hatch, label=lbl, zorder=3,
            )
            for xi, yi in zip(xpos, ys):
                if yi > 0:
                    ax.text(
                        xi, yi + 0.025, f"{yi:.2f}×",
                        ha="center", va="bottom", fontsize=5.8,
                        fontweight="bold" if idx == 0 else "normal", color="#242A2E",
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(labels_x)
        ax.set_xlabel("Concurrency")
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    axes[0].set_ylabel("Decode TPOT Speedup vs Native")
    axes[0].set_ylim(0, max_y + 0.22)
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07), columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.7)
    save_fig(fig, "a100_e2e_decode_speedup")


def plot_e2e_prefill(summaries: list[tuple[str, str, dict]]) -> None:
    """3-panel Prefill throughput speedup over Native SGLang (m4096, m8192, m16384)."""
    batches = ["m4096", "m8192", "m16384"]
    labels_x = ["4K", "8K", "16K"]
    series = [
        ("LATTICE (25% HiBNM)", "sparse_gemm", ORANGE, "xx"),
        ("SlideSparse (25% 2:8->2:4)", "slidesparse", LIGHT_BLUE, "\\\\"),
    ]

    fig, axes = plt.subplots(1, len(summaries), figsize=(7.0, 2.15), sharey=True)
    x = np.arange(len(batches), dtype=float)
    w = 0.28
    handles = None
    max_y = 1.35

    for ax, (_, title, data) in zip(axes, summaries):
        style_ax(ax, baseline=True)
        ax.set_title(title, pad=4, fontweight="bold")
        base_pre = data["backends"]["baseline"]["prefill"]
        for idx, (lbl, b_key, col, hatch) in enumerate(series):
            b_pre = data["backends"].get(b_key, {}).get("prefill", {})
            ys = [
                b_pre[m]["prefill_throughput_tok_s"] / base_pre[m]["prefill_throughput_tok_s"]
                if m in base_pre and m in b_pre else 0.0
                for m in batches
            ]
            max_y = max(max_y, max(ys, default=1.0))
            xpos = x + (idx - 0.5) * w
            ax.bar(
                xpos, ys, width=w,
                color=col, edgecolor=EDGE, linewidth=0.55, hatch=hatch, label=lbl, zorder=3,
            )
            for xi, yi in zip(xpos, ys):
                if yi > 0:
                    ax.text(
                        xi, yi + 0.025, f"{yi:.2f}×",
                        ha="center", va="bottom", fontsize=5.8,
                        fontweight="bold" if idx == 0 else "normal", color="#242A2E",
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(labels_x)
        ax.set_xlabel("Prefill Tokens")
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    axes[0].set_ylabel("Prefill Speedup vs Native")
    axes[0].set_ylim(0, max_y + 0.22)
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07), columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.7)
    save_fig(fig, "a100_e2e_prefill_speedup")


def main() -> None:
    apply_style()
    models = [
        ("qwen3_8b", "Qwen3-8B (Dense)"),
        ("qwen15_moe", "Qwen1.5-MoE-A2.7B"),
        ("deepseek_v2_lite", "DeepSeek-V2-Lite"),
    ]
    summaries = [(d, title, load_summary(d)) for d, title in models if (OUT_DIR / d / "summary.json").exists()]
    plot_e2e_decode(summaries)
    plot_e2e_prefill(summaries)


if __name__ == "__main__":
    main()
