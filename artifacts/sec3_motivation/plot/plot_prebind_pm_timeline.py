#!/usr/bin/env python3
"""Plot Tensor Pipe PM samples for global and prebound MoE scheduling."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parents[3]
REPORT_DIR = WORKSPACE / "traces" / "pm_sampling" / "qwen15_gate_up_bs8_20260827"
NCU_PYTHON = Path("/Applications/NVIDIA Nsight Compute.app/Contents/MacOS/python")
METRIC = "pmsampling:sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed"
THRESHOLD = 10.0

if NCU_PYTHON.is_dir():
    sys.path.insert(0, str(NCU_PYTHON))

import ncu_report  # noqa: E402


def read_samples(report_path):
    report = ncu_report.load_report(str(report_path))
    action = report.range_by_idx(0).action_by_idx(0)
    metric = action.metric_by_name(METRIC)
    timestamps = metric.correlation_ids()
    values = [metric.as_double(i) for i in range(metric.num_instances())]
    times = [timestamps.as_uint64(i) / 1_000.0 for i in range(timestamps.num_instances())]
    nonzero = [i for i, value in enumerate(values) if value > 0]
    first, last = min(nonzero), max(nonzero)
    origin = times[first]
    return [time - origin for time in times[first : last + 1]], values[first : last + 1]


def last_threshold_crossing(times, values):
    return max(time for time, value in zip(times, values) if value >= THRESHOLD)


def write_csv(series):
    output = SCRIPT_DIR / "prebind_pm_tensor_timeline.csv"
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("scheduler", "time_us", "tensor_pipe_throughput_pct"))
        for scheduler, (times, values) in series.items():
            writer.writerows((scheduler, f"{time:.3f}", f"{value:.6f}") for time, value in zip(times, values))


def main():
    series = {
        "Global persistent": read_samples(REPORT_DIR / "qwen15_gate_up_bs8_global_pm_apprange.ncu-rep"),
        "Active-expert prebind": read_samples(REPORT_DIR / "qwen15_gate_up_bs8_prebind_pm_apprange.ncu-rep"),
    }
    write_csv(series)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 7.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    colors = {"Global persistent": "#D55E00", "Active-expert prebind": "#0072B2"}
    fig, axes = plt.subplots(2, 1, figsize=(3.32, 2.15), sharex=True, sharey=True)

    for index, (axis, (scheduler, (times, values))) in enumerate(zip(axes, series.items())):
        color = colors[scheduler]
        completion = times[-1]
        tail_start = last_threshold_crossing(times, values)
        tail = completion - tail_start
        axis.fill_between(times, values, color=color, alpha=0.16, linewidth=0)
        axis.plot(times, values, color=color, linewidth=1.05)
        axis.axhline(THRESHOLD, color="#666666", linestyle=(0, (2, 2)), linewidth=0.65)
        axis.axvspan(tail_start, completion, color="#777777", alpha=0.12, linewidth=0)
        axis.axvline(completion, color=color, linestyle=":", linewidth=0.75)
        axis.text(
            3,
            19.1,
            f"({chr(ord('a') + index)}) {scheduler}",
            fontsize=7.5,
            weight="bold",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.2},
        )
        axis.annotate(
            rf"{tail:.1f} $\mu$s tail",
            xy=((tail_start + completion) / 2, 2.8),
            ha="center",
            va="center",
            fontsize=6.5,
            color="#3F3F3F",
        )
        axis.set_ylim(0, 22)
        axis.set_yticks((0, 10, 20))
        axis.grid(axis="y", color="#D8D8D8", linewidth=0.5)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.set_axisbelow(True)

    axes[0].text(218, 10.6, "10%", fontsize=6, color="#555555", ha="right")
    axes[1].set_xlim(0, 225)
    axes[1].set_xticks((0, 50, 100, 150, 200))
    axes[1].set_xlabel(r"Time since Tensor Pipe activation ($\mu$s)")
    fig.supylabel("SM Tensor Pipe throughput (%)", x=0.005, fontsize=8)
    fig.tight_layout(pad=0.35, h_pad=0.2)
    for suffix in ("pdf", "png"):
        fig.savefig(SCRIPT_DIR / f"prebind_pm_tensor_timeline.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
