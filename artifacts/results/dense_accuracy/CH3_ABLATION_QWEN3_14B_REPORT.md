# Chapter 3 Pruning Algorithm 3×2 Ablation Report (`Qwen3-14B`, Dense FFN)

## 1. Experimental Setup
- **Model**: `Qwen/Qwen3-14B` (BF16, 40 Transformer layers, FFN intermediate size $17{,}408$, hidden size $5{,}120$)
- **Pruning Configuration** (strictly matching Thesis Table 3.2):
  - Pattern: HiBNM `64×64` `1:2` (`sparsity_ratio = 0.25`)
  - Target Scope: `dense_mlp` with `skip_last_layers = 2` (114 FFN linear projections pruned; verified exact `25.0000%` sparsity across all 6 configurations)
  - Calibration: WikiText-2 train split, 32 samples × 2,048 tokens, `seed = 0`
- **3×2 Factorial Matrix**:
  - Element Saliency: `Magnitude` ($|W_{ij}|$), `Wanda` ($|W_{ij}| \cdot \|X_j\|_2$), `SparseGPT` (full layer-wise second-order $H = \frac{2}{N} X^\top X + \lambda I$, Cholesky $H^{-1}$, OBD saliency $|W_{ij}| / [H^{-1}]_{jj}$ + sequential column/block error compensation)
  - Block-Level Selection Loss: `SoS` (`squared_sum`) vs `MRSS` (`max_row_squared`)
- **Evaluation Protocol**:
  - `GSM8K`: full test split (1,319 samples, 5-shot, `lm-eval==0.4.11` via SGLang BF16)
  - `MATH-500`: full test split (500 samples, 4-shot Minerva, `math_verify`, `lm-eval==0.4.11` via SGLang BF16)
  - `WikiText-2 PPL`: full test split (147 windows × 2,048 tokens = 298,931 predicted tokens)
  - `KL Div.`: exact full-vocabulary `KL(p_dense || p_pruned)` over first 8 WikiText-2 test windows (16,376 predicted tokens)
  - `Prune Time`: offline wall-clock pruning time (`pruning_wall_s`) on 1× NVIDIA A100-SXM4-40GB
- **Execution & Cost**:
  - Platform: Modal isolated App `lattice-ch3-ablation-14b` + Volume `lattice-ch3-ablation-vol` (`1× A100-40GB`, `$2.19/hr`, `Lattice@6cfe0fe`)
  - Total GPU Runtime: `1h 08m 33s` (zero OOM, zero errors); total Modal credits consumed: `$4.04` (`$0.00` billed); verified `0` active containers remaining after completion.
- **Raw Data**: [summary_all.json](file:///Users/buwf/Code/papers/xidian-master-paper/code/Lattice/artifacts/results/dense_accuracy/qwen3-14b-ch3-ablation/summary_all.json)

## 2. Full 3×2 Ablation Results

| Saliency Metric | Block Loss | GSM8K (%) ↑ | MATH-500 (%) ↑ | 2-Task Avg. ($\Delta$) ↑ | WikiText-2 PPL ↓ | KL Div. ↓ | Prune Time (s) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Unpruned (0%) | — | 89.31 | 52.80 | 71.06 (—) | 8.65 | 0.000 | — |
| Magnitude | SoS | 86.13 | 52.00 | 69.06 ($-2.00$) | 9.55 | 0.224 | 13.46 |
| Magnitude | MRSS | 84.76 | 50.80 | 67.78 ($-3.28$) | 9.65 | 0.225 | 13.44 |
| Wanda | SoS | **88.70** | 54.20 | **71.45 ($+0.39$)** | 9.38 | 0.166 | 41.35 |
| Wanda | MRSS* | 87.41 | 53.40 | 70.41 ($-0.65$) | 9.39 | 0.169 | 41.50 |
| SparseGPT ($H^{-1}$) | SoS | 87.57 | **54.40** | 70.98 ($-0.08$) | **9.27** | **0.130** | 371.60 |
| SparseGPT ($H^{-1}$) | MRSS | 88.25 | 52.60 | 70.42 ($-0.64$) | 9.29 | 0.139 | 350.78 |

> *Note*: `Wanda + MRSS` `GSM8K` (`87.41%`) and `MATH-500` (`53.40%`) are from the identical Table 3.2 evaluation (`ACCURACY_EXPERIMENTS_REPORT.md`); Stage 1 was re-executed in this run under the exact same seed and calibration split, reproducing `WikiText-2 PPL = 9.3870` (Table 3.2: `9.39`) and measuring `KL = 0.168816` and `pruning_wall_s = 41.50s`.

## 3. Key Findings

1. **Activation-Aware Saliency Is the Dominant Factor**:
   - Replacing `Magnitude` with `Wanda` improves 2-task average accuracy by **+2.39 pp** under `SoS` (`69.06% → 71.45%`) and **+2.63 pp** under `MRSS` (`67.78% → 70.41%`), reduces WikiText-2 PPL by `0.17–0.26`, and cuts full-vocabulary KL divergence by **25%–26%** (`0.224/0.225 → 0.166/0.169`).
   - Total offline pruning time on 1× A100-40GB is only **~41.4 s** (`3.1×` Magnitude's `13.4 s`).

2. **Second-Order `SparseGPT` ($H^{-1}$ + Error Compensation) Tightens Distributional Fidelity at 8.5–9.0× Offline Cost**:
   - Relative to `Wanda`, `SparseGPT` lowers WikiText-2 PPL by an additional `0.10–0.11` (`9.38 → 9.27`, `9.39 → 9.29`) and reduces KL divergence by **18%–21%** (`0.166 → 0.130`, `0.169 → 0.139`).
   - However, because `Wanda` already recovers downstream reasoning accuracy to within `±0.65 pp` of the unpruned baseline at 25% sparsity, `SparseGPT` (`70.98%` / `70.42%`) does not yield further average accuracy gains while increasing offline pruning time by **8.5×–9.0×** (`41.4 s → 350.8–371.6 s`) due to $\mathcal{O}(K^3)$ Cholesky inversion on `down_proj` ($K = 17{,}408$). First-order activation-aware `Wanda` therefore offers the best accuracy–efficiency trade-off at low sparsity.

3. **Architecture-Dependent Behavior of `SoS` vs `MRSS` (MoE vs Dense)**:
   - On sparsely-routed **MoE (`Qwen3-30B-A3B`)**, expert activations are concentrated on specialized token subsets, making worst-row outlier protection (`MRSS`) critical (`Wanda + MRSS` outperforms `Magnitude + SoS` by `+17.0 pp`: `-16.5 → +0.5`).
   - On **Dense (`Qwen3-14B`)**, all tokens uniformly activate every FFN channel, yielding more balanced per-row sensitivity within each `64×64` block: `Wanda + SoS` and `Wanda + MRSS` achieve nearly identical PPL (`9.38` vs `9.39`) and KL (`0.166` vs `0.169`), with `SoS` slightly ahead on 2-task average (`71.45%` vs `70.41%`; similarly `70.98%` vs `70.42%` under `SparseGPT`). Under uncalibrated `Magnitude`, `MRSS` is more susceptible to unnormalized single-row weight outliers (`67.78%` vs `69.06%`).
   - Overall, activation-aware weighting is essential for both MoE and Dense architectures, while `MRSS` provides strong worst-row protection on MoE experts and maintains near-unpruned accuracy (`-0.65 pp` on 2-task avg, `-0.24 pp` on 4-task avg) on Dense FFN layers.
