# LATTICE Paper Artifacts

This directory organizes the plotting scripts and figure source files for the LATTICE paper by paper section. Generated results (`artifacts/results/`) and `.drawio` diagram sources (`artifacts/*/drawio/`) are excluded from Git via `.gitignore`.

## Directory Layout

```text
artifacts/
├── README.md
├── sec2_background/
│   └── drawio/                     # Structured sparsity diagram source (gitignored)
├── sec3_motivation/
│   └── plot/                       # Accuracy-sparsity curve & prebind timeline plots
├── sec4_design/
│   └── drawio/                     # System overview, HiBNM format & kernel diagrams (gitignored)
├── sec6_evaluation/
│   └── plot/                       # Kernel, sparsity scaling, serving, breakdown & ablation plots
└── results/                        # Local experiment outputs (gitignored)
```

## Figure-to-Script Mapping

| Paper Section | Paper Figure | Source Script / Diagram |
|---|---|---|
| Sec 2 (Background) | `structured_sparsity_hare.pdf` | `sec2_background/drawio/hybrid_sparse_pattern.drawio` |
| Sec 3 (Motivation) | `qwen3_sparsity_accuracy.pdf` | `sec3_motivation/plot/plot_accuracy_curve.py` |
| Sec 3 (Motivation) | `prebind_compute_gap_timeline.pdf` | `sec3_motivation/plot/plot_prebind_pm_timeline.py` |
| Sec 4 (Design) | `sys-overview-final.pdf` | `sec4_design/drawio/sys-overview-final.drawio` |
| Sec 4 (Design) | `hibnm_format_readable.pdf` | `sec4_design/drawio/hibnm_readable_preview.drawio` |
| Sec 4 (Design) | `hybrid_gemm_design_expert_stacked.pdf` | `sec4_design/drawio/hybrid_gemm_design_expert_stacked.drawio` |
| Sec 6 (Evaluation) | `h20_prefill_kernel_performance.pdf` | `sec6_evaluation/plot/plot_prefill_kernel_performance.py` / `plot_evaluation_unified.py` |
| Sec 6 (Evaluation) | `h20_sparsity_scaling.pdf` | `sec6_evaluation/plot/plot_vary_sparsity.py` / `plot_evaluation_unified.py` |
| Sec 6 (Evaluation) | `serving_prefill.pdf`, `serving_decode.pdf` | `sec6_evaluation/plot/plot_serving_performance.py` / `plot_evaluation_unified.py` |
| Sec 6 (Evaluation) | `qwen3_m16k_breakdown.pdf` | `sec6_evaluation/plot/plot_breakdown.py` |
| Sec 6 (Evaluation) | `pipeline_aep_ablation.pdf` | `sec6_evaluation/plot/plot_ablation_sys.py` |
