#!/usr/bin/env python3
"""Rebuild the Qwen3 sparsity/accuracy data table and optional figure."""

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"


def csv_rows(name):
    with (SOURCE / name).open(newline="") as file:
        return {row["configuration"]: row for row in csv.DictReader(file)}


def json_result(name):
    return json.loads((SOURCE / name).read_text())


def build_rows():
    sweep = csv_rows("wiki_sweep_summary.csv")
    hibnm_gsm = csv_rows("hibnm_gsm8k_summary.csv")["hb_nm_25"]
    hibnm_math = json_result("hibnm_math500.json")
    nm_gsm = csv_rows("nm2_8_gsm8k_summary.csv")["nm_2_8"]
    nm_math = json_result("nm2_8_math500.json")

    assert float(hibnm_math["actual_sparsity"]) == 0.25
    assert hibnm_math["task_counts"]["math500"] == 500
    assert float(nm_gsm["actual_sparsity"]) == 0.75
    assert int(nm_gsm["num_samples"]) == 1319
    assert float(nm_math["actual_sparsity"]) == 0.75
    assert nm_math["task_counts"]["math500"] == 500

    points = [
        ("Dense", 0, "none", float(sweep["dense"]["gsm8k_strict_match"]),
         float(sweep["dense"]["math500"]), "wiki_sweep_summary.csv"),
        ("HiBNM", 25, "GSM8K train", float(hibnm_gsm["strict_accuracy"]) / 100,
         float(hibnm_math["scores"]["math500"]),
         "hibnm_gsm8k_summary.csv;hibnm_math500.json"),
        ("2:4", 50, "WikiText-2 train", float(sweep["uniform_2_4"]["gsm8k_strict_match"]),
         float(sweep["uniform_2_4"]["math500"]), "wiki_sweep_summary.csv"),
        ("2:8", 75, "WikiText-2 train", float(nm_gsm["gsm8k_strict_match"]),
         float(nm_math["scores"]["math500"]),
         "nm2_8_gsm8k_summary.csv;nm2_8_math500.json"),
    ]
    return [
        {"pattern": pattern, "sparsity_percent": sparsity, "dataset": dataset,
         "accuracy_percent": round(100 * score, 4), "calibration": calibration,
         "source": source}
        for pattern, sparsity, calibration, gsm, math, source in points
        for dataset, score in (("GSM8K", gsm), ("MATH-500", math))
    ]


def plot(rows):
    import matplotlib.pyplot as plt

    edge = "#4E5961"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                         "axes.labelsize": 8, "legend.fontsize": 7.5,
                         "axes.linewidth": .6, "axes.labelcolor": edge,
                         "text.color": "#242A2E", "xtick.color": edge,
                         "ytick.color": edge, "xtick.labelsize": 7,
                         "ytick.labelsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.35, 2.02))
    styles = {"GSM8K": ("#C47E68", "#E7A28D", "o", "-"),
              "MATH-500": ("#6189AA", "#9DBDD7", "s", (0, (4, 2)))}
    for dataset, (color, fill, marker, linestyle) in styles.items():
        series = [row for row in rows if row["dataset"] == dataset]
        ax.plot([row["sparsity_percent"] for row in series],
                [row["accuracy_percent"] for row in series],
                color=color, marker=marker, linewidth=1.2, markersize=4,
                markerfacecolor=fill, markeredgecolor=edge,
                markeredgewidth=.55, linestyle=linestyle,
                label=dataset, zorder=3)
        dense = series[0]["accuracy_percent"]
        ax.axhline(dense, color=color, linewidth=.65,
                   linestyle=(0, (2, 3)), alpha=.85, zorder=1)
        for row in series[1:]:
            x, y = row["sparsity_percent"], row["accuracy_percent"]
            delta = y - dense
            # Offset the paired vertical indicators to avoid overlapping them.
            arrow_x = x + (2.3 if dataset == "GSM8K" else 5.7)
            if x == 25:
                arrow_x = x + 2.3
            ax.plot([x, arrow_x], [y, y], color=color, linewidth=.45,
                    alpha=.8, zorder=2)
            ax.annotate("", xy=(arrow_x, y), xytext=(arrow_x, dense),
                        arrowprops=dict(arrowstyle="-" if x == 25 else "<->", color=color,
                                        lw=.65, shrinkA=0, shrinkB=0,
                                        mutation_scale=5), zorder=4)
            if x == 25:
                text_x, text_y = x, y + 6
            elif x == 50:
                text_x, text_y = arrow_x + 2, (dense + y) / 2
            else:
                text_x, text_y = arrow_x + 1.5, (dense + y) / 2
            ax.text(text_x, text_y, f"{delta:+.2f} pp", color=color,
                    fontsize=6.1, ha="left" if x == 50 else "center",
                    rotation=90 if x == 75 else 0, va="center", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.5, alpha=.9))
    ax.set_xticks([0, 25, 50, 75], ["Dense: 0%", "HiBNM: 25%", "2:4: 50%", "2:8: 75%"])
    ax.set_xlim(-4, 84)
    ax.set_xlabel("Sparsity", labelpad=2)
    ax.set_ylabel("Accuracy (%)", labelpad=3)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(length=2.5, width=.6, pad=2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5E8EA", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(edge)
    ax.legend(frameon=False, ncol=2, loc="lower center",
              bbox_to_anchor=(.5, 1.01), borderaxespad=0,
              handlelength=2, handletextpad=.5, columnspacing=1.5)
    fig.subplots_adjust(left=.14, right=.99, top=.86, bottom=.18)
    fig.savefig(ROOT / "accuracy_curve_sys.pdf")
    fig.savefig(ROOT / "accuracy_curve_sys.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="render PDF/PNG (requires matplotlib)")
    args = parser.parse_args()
    rows = build_rows()
    with (ROOT / "accuracy_curve.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if args.plot:
        plot(rows)


if __name__ == "__main__":
    main()
