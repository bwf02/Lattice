#!/usr/bin/env python3
"""Restyle EuroSys evaluation from archived data; Figure 7 is the style reference.

Run with Python + numpy + matplotlib. Inputs remain read-only. Figure 7 is
preserved, including its current H800 placeholder (not substituted silently).
"""
from pathlib import Path
from collections import defaultdict
import csv
import json
from statistics import mean, stdev
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT.parent / "eurosys"
OUT = PAPER / "figures"
ORANGE, GRAY, BLUE, PURPLE = "#E7A28D", "#B9C0C5", "#9DBDD7", "#CAB5D7"
EDGE, GRID = "#4E5961", "#E5E8EA"
AUDIT = {}

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5,
        "axes.labelsize": 8, "axes.linewidth": .65,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False,
        "hatch.linewidth": .4, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.labelcolor": EDGE, "text.color": "#242A2E",
        "xtick.color": EDGE, "ytick.color": EDGE,
        "savefig.facecolor": "white",
    })

def axis(ax, baseline=False, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#59636B")
    ax.tick_params(length=2.5, width=.65, pad=2)
    ax.grid(axis=grid, color=GRID, linewidth=.55)
    ax.set_axisbelow(True)
    if baseline:
        ax.axhline(1, color="#242A2E", linewidth=1,
                   linestyle=(0, (4, 2)), zorder=4)

def save(fig, name):
    target = OUT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    # Check all visible labels and legends against the exported figure bounds.
    renderer = fig.canvas.get_renderer()
    for item in [*fig.findobj(matplotlib.text.Text), *fig.legends]:
        if not item.get_visible():
            continue
        box = item.get_window_extent(renderer)
        if box.width and box.height:
            assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= fig.bbox.width+1 and box.y1 <= fig.bbox.height+1, (name, str(item), box)
    fig.savefig(target.with_suffix(".pdf"))
    fig.savefig(target.with_suffix(".png"), dpi=220)
    plt.close(fig)

def prefill():
    rows = read(ROOT / "experiments/kernel/cublas_grouped_20260906/original_layout_cublas_reference/prefill_merged_latency.csv")
    grouped = defaultdict(list)
    for r in rows:
        grouped[(int(r["token_bs"]), r["model"], r["projection"])].append(r)
    assert len(grouped) == 32 and all(len(v)==5 for v in grouped.values())
    series = [("LATTICE", "sparse_gemm_us", ORANGE, "xx"),
              ("DeepGEMM", "deepgemm_grouped_us", GRAY, ""),
              ("Ideal-SlideSparse", "slidesparse_cusparselt_us", BLUE, "//"),
              ("SlideSparse", "slidesparse_cusparselt_with_activation_us", "#C7D9E8", "\\\\")]
    fig, ax = plt.subplots(figsize=(3.35, 1.62))
    fig.subplots_adjust(left=.155, right=.99, bottom=.4042/1.62, top=1-.344/1.62)
    maximum = 0
    x = np.arange(4, dtype=float)
    bar_width = .155
    for idx, (label, field, color, hatch) in enumerate(series):
        stats=[]
        for batch in (4096,8192,16384,32768):
            vals=[mean(float(r["cublas_grouped_us"])/float(r[field]) for r in samples)
                  for (b,_,_),samples in grouped.items() if b==batch]
            gm=math.exp(mean(map(math.log, vals)))
            gs=math.exp(stdev(map(math.log, vals)))
            stats.append((gm,gm-gm/gs,gm*gs-gm))
        vals,lo,hi=np.array(stats).T
        AUDIT[label]=stats
        maximum=max(maximum,max(vals+hi))
        offset = (idx - (len(series)-1)/2) * bar_width
        ax.bar(x+offset, vals, bar_width, yerr=[lo,hi], color=color,
               hatch=hatch, edgecolor=EDGE, linewidth=.45, label=label, zorder=3,
               error_kw=dict(elinewidth=.5,ecolor=EDGE,capsize=1.2,capthick=.5))
    axis(ax)
    ax.axhline(1, color="#242A2E", linewidth=1, linestyle=(0,(4,2)),
               label="cuBLAS", zorder=4)
    ax.set_ylim(0,maximum+.10)
    ax.set_yticks(np.arange(0,maximum+.1,.5))
    ax.set_xlim(-.45,3.45)
    ax.set_xticks(x,["4K","8K","16K","32K"])
    ax.set_xlabel("Number of tokens",labelpad=3)
    ax.set_ylabel("Speedup over cuBLAS",labelpad=2)
    handles, labels = ax.get_legend_handles_labels()
    handle_by_label = dict(zip(labels, handles))
    legend_order = ["LATTICE", "SlideSparse", "DeepGEMM",
                    "cuBLAS", "Ideal-SlideSparse"]
    fig.legend([handle_by_label[label] for label in legend_order], legend_order,
               loc="upper center",ncol=3,
               bbox_to_anchor=(.56,.985),columnspacing=.75,handlelength=1.25,
               labelspacing=.30,fontsize=6.0)
    save(fig,"kernel_analysis/h20_prefill_kernel_performance")

def sparsity():
    rows=sorted(read(PAPER/"qwen3-vary-sparsity-results/qwen3_vary_sparsity_aligned_16k.csv"),key=lambda r:float(r["element_sparsity"]))
    x=np.arange(len(rows))
    fig,ax=plt.subplots(figsize=(3.35,1.92))
    fig.subplots_adjust(left=.165,right=.975,bottom=.275,top=.80)
    for label,field,color,marker in [("LATTICE","losparse_mean_us",ORANGE,"D"),("DeepGEMM","deepgemm_mean_us",GRAY,"o")]:
        ys=[float(r[field])/1000 for r in rows]
        ax.plot(x,ys,color=color,marker=marker,markersize=4.5,linewidth=1.5,
                markeredgecolor=EDGE,markeredgewidth=.55,label=label,zorder=3)
    for i,r in enumerate(rows):
        ax.annotate(f'{float(r["speedup_over_deepgemm"]):.2f}'+r'$\times$',
                    (i,float(r["losparse_mean_us"])/1000),xytext=(0,-9 if i==0 else 9),
                    textcoords="offset points",ha="center",va="top" if i==0 else "bottom",fontsize=7)
    axis(ax)
    ax.set_ylim(4.05,6.12); ax.set_yticks([4.5,5,5.5,6])
    ax.set_xlim(-.22,2.22)
    ax.set_xticks(x,[f'{float(r["element_sparsity"])*100:g}%\n({r["block_n"]}:{r["block_m"]})' for r in rows])
    ax.set_xlabel("Sparsity (HiBNM pattern)",labelpad=3)
    ax.set_ylabel("Latency (ms)",labelpad=3)
    fig.legend(*ax.get_legend_handles_labels(),loc="upper center",ncol=2,bbox_to_anchor=(.56,.99))
    save(fig,"kernel_analysis/qwen3_vary_sparsity")

def ablation():
    rows=read(ROOT/"papers/asplos27/experiments/ablation/prebind_selector_h20_20260826/latency_summary.csv")
    lookup={(r["projection"],int(r["token_bs"])):r for r in rows if r["prebind"]=="1" and r["bitmask_selector"]=="0"}
    assert len(lookup)==10
    fig,ax=plt.subplots(figsize=(3.35,1.55))
    fig.subplots_adjust(left=.165,right=.975,bottom=.275,top=.95)
    rs=[lookup["gate_up",b] for b in (8,16,32,64,128)]
    ax.errorbar(range(5),[float(r["speedup_over_base"]) for r in rs],
                yerr=[float(r["paired_speedup_ci95"]) for r in rs],
                color=ORANGE,marker="D",markersize=4.5,linewidth=1.4,
                markeredgecolor=EDGE,markeredgewidth=.55,ecolor=EDGE,
                elinewidth=.55,capsize=2,capthick=.55,zorder=3)
    axis(ax,True)
    ax.set_xticks(range(5),[8,16,32,64,128]);ax.set_xlim(-.2,4.2)
    ax.set_ylim(.97,1.82);ax.set_yticks([1,1.2,1.4,1.6,1.8])
    ax.set_xlabel("Batch size",labelpad=3);ax.set_ylabel("Speedup over Global",labelpad=3)
    save(fig,"ablation/prebind_scheduler_ablation")

def serving():
    rows=read(ROOT/"experiments/e2e/slidesparse_20260906/paper_figure_data.csv")
    lookup={(r["profile"],r["case"],r["model"]):r for r in rows}
    assert len(lookup)==32
    models=[("qwen15","Q1.5"),("deepseek_v2_lite","DS-V2"),("qwen3","Q3"),("llama4_scout","L4")]
    # Export the two panels separately so LaTeX supplies the (a)/(b) labels.
    # Both PDFs retain the same 7.05-inch width and 0.68-inch axes height.
    for profile,cases,labels,top,ticks,name,show_legend in [
        ("prefill",["m4096","m8192","m16384","m32768"],["4K","8K","16K","32K"],4.2,[0,1,2,3,4],"serving_prefill",True),
        ("decode",["c8","c16","c32","c64"],["BS8","BS16","BS32","BS64"],1.60,[0,.5,1,1.5],"serving_decode",False)]:
        height = 1.29 if show_legend else 1.09
        top_margin = .25 if show_legend else .05
        fig,ax=plt.subplots(figsize=(7.05,height))
        fig.subplots_adjust(left=.078,right=.995,bottom=.36/height,top=1-top_margin/height)
        rs=[lookup[profile,c,m] for c in cases for m,_ in models]
        for idx,(label,field,color,hatch) in enumerate([
            ("LATTICE","speedup",ORANGE,"xx"),("DeepGEMM",None,GRAY,""),
            ("SlideSparse","slidesparse_speedup",BLUE,"//")]):
            ax.bar(np.arange(16)+(idx-1)*.23,[float(r[field]) if field else 1 for r in rs],.23,
                   color=color,hatch=hatch,edgecolor=EDGE,linewidth=.45,label=label,zorder=3)
        axis(ax,True)
        for xx in [3.5,7.5,11.5]:
            ax.axvline(xx,color="#9AA3A9",linewidth=.75,linestyle=(0,(3,2)),zorder=2)
        ax.set_xlim(-.65,15.65);ax.set_ylim(0,top);ax.set_yticks(ticks)
        ax.set_xticks(range(16),[f'{m}/{size}' for size in labels for _,m in models],
                      rotation=35,ha="right",rotation_mode="anchor",fontsize=5.6)
        ax.tick_params(axis="x",length=0,pad=0)
        ax.set_ylabel('Speedup',labelpad=4)
        if show_legend:
            fig.legend(*ax.get_legend_handles_labels(),loc="upper center",ncol=3,
                       bbox_to_anchor=(.55,.995),fontsize=7.4,
                       handlelength=1.4,columnspacing=1.8)
        save(fig,f"e2e/{name}")

def breakdown():
    source=PAPER/"qwen3-m16k-breakdown-results/remote_results"
    fig,ax=plt.subplots(figsize=(3.35,1.50))
    axes=[ax]
    fig.subplots_adjust(left=.235,right=.98,bottom=.29,top=.68)
    configs=[("e2e_breakdown.csv",["attention_ms","routed_moe_ms","layer_other_ms","framework_other_ms"],
              ["Attention","Routed MoE","Layer other","Framework other"],
              [BLUE,ORANGE,GRAY,PURPLE],["//","xx","","\\\\"],"End-to-end GPU timeline",600)]
    for ax,(filename,fields,names,colors,hatches,title,limit) in zip(axes,configs):
        rows={r["backend"]:r for r in read(source/filename)}
        left=np.zeros(2)
        for field,name,c,h in zip(fields,names,colors,hatches):
            vals=np.array([float(rows[b][field]) for b in ["deep_gemm","sparse_gemm"]])
            ax.barh([0,1],vals,left=left,height=.5,color=c,hatch=h,
                    edgecolor=EDGE,linewidth=.45,label=name,zorder=3)
            left+=vals
        for y,total in enumerate(left):
            ax.text(total+6,y,f'{total:.1f} ms',va="center",fontsize=7)
        axis(ax,grid="x")
        ax.set_yticks([0,1],["DeepGEMM","LATTICE"]);ax.invert_yaxis()
        ax.set_ylim(1.55,-.55);ax.set_xlim(0,limit)
        ax.set_xticks(np.arange(0,limit,100));ax.tick_params(axis="y",length=0,pad=4)
        ax.spines["left"].set_visible(False)
        ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=2,fontsize=6.4,
                  borderaxespad=0,handlelength=1.1,columnspacing=.7,labelspacing=.3)
    ax.set_xlabel("Latency (ms)",labelpad=3)
    save(fig,"e2e/qwen3_m16k_breakdown")

if __name__ == "__main__":
    style()
    prefill(); sparsity(); ablation(); serving(); breakdown()
    print(json.dumps({"prefill_statistics":AUDIT,"figures_updated":5},indent=2))
