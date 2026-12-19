# Qwen3-14B 稀疏剪枝全集精度实验报告（表 3.2）

> **完成时间**：2026-12-19 11:19 (CST)  
> **状态**：✅ **全部 3 组方法 × 4 项基准 + WikiText-2 PPL 全集实测完成并归档**  
> **目标模型**：`Qwen/Qwen3-14B`（40 层 Dense，BF16）  
> **剪枝配置**：仅剪枝 FFN 层（`target_scope=dense_mlp`，`gate/up/down_proj`），保留注意力投影及最后 2 层解码器（`skip_last_layers=2`，共剪枝 114 个投影矩阵）；Wanda 校准（WikiText-2 train，32 样本 × 2048 tokens，seed=0）。  
> **评测环境**：NVIDIA A100-SXM4-40GB（Colab `a100-work`，`9.59 CU/hr`），Lattice 固定版本 SGLang（`bwf02/sglang@33dc0d71`），`Lattice@feat/dense-accuracy-eval`（`5a6495a`），`lm-eval==0.4.11`。

---

## 1. 表 3.2：FFN 剪枝后 Qwen3-14B 在四项基准上的全集准确率对比（%，越高越好）

| 方法 | GSM8K | MATH-500 | MMLU | ASDiv | 四项平均 | WikiText-2 PPL (↓) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dense (0%)** | **89.31** | 52.80 | **78.83** | 83.08 | 76.00 | **8.65** |
| **Unstructured (25%, Wanda)** | 88.70 | **54.80** | 78.48 | 85.08 | **76.76** | 8.69 |
| **HiBNM (25%, MRSS)** | 87.41 | 53.40 | 75.84 | **86.38** | **75.76** | 9.39 |

### 核心结论
1. **整体精度几乎无损**：在 25% 权重稀疏度且满足块内 2:4 硬件约束条件下，`HiBNM (25%, MRSS)` 四项平均准确率达到 **75.76%**，较稠密基线（`76.00%`）仅相差 **`-0.24` 个百分点**，较无结构约束的 `Unstructured (25%, Wanda)`（`76.76%`）仅相差 `1.00` 个百分点。
2. **分项表现稳健**：相对稠密基线，`HiBNM (25%, MRSS)` 在 `GSM8K`、`MATH-500`、`MMLU` 与 `ASDiv` 上分别变化 `-1.90`、`+0.60`、`-2.99` 与 `+3.30` 个百分点；`WikiText-2 PPL` 仅微增 `+0.73`（`8.65 → 9.39`），趋势与 MoE 模型 `Qwen3-30B-A3B`（表 3.1）高度一致。

---

## 2. 精确耗时与算力消耗记录（Colab A100-SXM4-40GB）

> 本次完整 3×4 评测于 `2026-12-19 04:22:59 CST` 抢到 A100 后启动，配合 **3 分钟高频 Jupyter kernel 心跳保活** 连续无中断运行至 `11:18:55 CST` 全部完成。

| 阶段 / 任务 | 完成时间（CST） | 实际耗时 | 备注 |
| --- | --- | ---: | --- |
| 环境初始化（双 venv + SGLang 编译 + 40 单测）+ 模型下载（28 GB）+ `Dense` Stage 1（PPL） | `04:23:00` – `04:32:28` | **9m 28s** | 含 `Qwen3-14B` HF 下载 ~1m20s |
| `Dense` — `GSM8K`（1,319 题，5-shot，并发 32） | `04:32:28` – `04:40:08` | **7m 40s** | 含 SGLang 启动 |
| `Dense` — `MATH-500`（500 题，4-shot Minerva，并发 32） | `04:40:08` – `04:43:53` | **3m 45s** | — |
| `Dense` — `MMLU`（14,042 题，5-shot，并发 32） | `04:43:53` – `06:38:41` | **1h 54m 48s** | 57 科目全集（含 `professional_law`） |
| `Dense` — `ASDiv`（2,305 题，8-shot CoT，并发 32） | `06:38:41` – `06:44:22` | **5m 41s** | — |
| `Unstructured 25%` — Stage 1（Wanda 校准 + 剪枝存盘 + PPL） | `06:44:30` – `06:52:00` | **7m 30s** | 114 个 FFN 投影矩阵 |
| `Unstructured 25%` — `GSM8K` | `06:52:00` – `06:58:01` | **6m 01s** | 含 SGLang 启动 |
| `Unstructured 25%` — `MATH-500` | `06:58:01` – `07:01:51` | **3m 50s** | — |
| `Unstructured 25%` — `MMLU` | `07:01:51` – `08:55:29` | **1h 53m 38s** | 57 科目全集 |
| `Unstructured 25%` — `ASDiv` | `08:55:29` – `09:01:09` | **5m 40s** | — |
| `HiBNM 25%` — Stage 1（Wanda 校准 + MRSS 剪枝存盘 + PPL） | `09:01:16` – `09:09:36` | **8m 20s** | 114 个 FFN 投影矩阵 |
| `HiBNM 25%` — `GSM8K` | `09:09:36` – `09:15:40` | **6m 04s** | 含 SGLang 启动 |
| `HiBNM 25%` — `MATH-500` | `09:15:40` – `09:19:26` | **3m 46s** | — |
| `HiBNM 25%` — `MMLU` | `09:19:26` – `11:13:02` | **1h 53m 36s** | 57 科目全集 |
| `HiBNM 25%` — `ASDiv` | `11:13:02` – `11:18:46` | **5m 44s** | — |
| **完整 3×4 评测总耗时** | `04:23:00` – `11:18:55` | **6h 55m 55s** | 约消耗 **66.5 CU**（`9.59 CU/hr`） |

---

## 3. 异常问题与排查修复记录

### 3.1 `MATH-500` 异常低分与剪枝倒挂（`8.40% vs 17.20%`）
- **异常现象**：早期首轮试跑 `Qwen3-14B` 时，`Dense (0%)` 在 `MATH-500` 上仅得 `8.40%`，反而低于 `HiBNM 25%`（`17.20%`），明显违背常识。
- **根因定位**：`evaluation/run_sparse_accuracy.py` 第 163 行硬编码了 `fewshot = 5 if group in {"gsm8k", "mmlu"} else 0`，强行覆盖了 `lm-eval` 中 `minerva_math500` 原生配置的 **`num_fewshot: 4`**（Minerva 4-shot 示范）。在 0-shot 裸补全下，`Qwen3-14B` 稠密模型输出自由长推导导致 1024-token 截断或未能按 `Final Answer: The final answer is $...$` 输出，造成虚假低分与倒挂。
- **修复与验证**：提交 `Lattice@5a6495a` 恢复 `minerva_math500` 原生 4-shot 配置；16 样本冒烟立即升至 `50.0%`，全量复测 `Dense = 52.80%`、`Unstructured = 54.80%`、`HiBNM = 53.40%`，完全恢复正常。

### 3.2 `ASDiv` 提取失配（0-shot `0.04%` → 续写越界 `12.5%` → 修复后 `83%–86%`）
- **异常现象**：原脚本将 `asdiv` 强制设为 0-shot `loglikelihood`（`is_greedy`），在 Qwen3 上准确率仅 `0.04%`；首次切换至 `asdiv_cot_llama`（8-shot CoT）冒烟也仅得 `12.5%`。
- **根因定位**：检查 16 样本原始输出日志发现，模型第一行已正确算出答案（如 `The final answer is 9`），但 `asdiv-cot-llama.yaml` 缺少 `"\n\n"` 与 `"Given the following problem"` 停止词，导致模型继续续写下一道假题目，正则 `group_select: -1` 误抽了第二道假题的答案。
- **修复与验证**：在 `Lattice@5a6495a` 中将 `asdiv` 映射为 `asdiv_cot_llama` 并向 `generation_kwargs["until"]` 追加 `"\n\n"` 与 `"Given the following problem"`；16 样本冒烟直接升至 **`100.0%`（16/16）**，全量实测 `Dense = 83.08%`、`Unstructured = 85.08%`、`HiBNM = 86.38%`。

### 3.3 Colab A100 中途空闲回收问题
- **异常现象**：2026-12-18 下午首轮 3×4 评测在运行 2 小时 18 分钟（`Dense MMLU` 尾声）时因 20 分钟巡检间隔无 Jupyter 前端执行，触发 Colab 空闲回收。
- **修复与验证**：按 `rule.md` §4 建立 **3 分钟高频 Jupyter kernel 心跳守护进程** + **逐数据集实时回传本地**；本次近 7 小时连续评测全程零中断、零掉线。

---

## 4. 原始结果文件归档

- 完整 3×4 全集 JSON 归档路径：`code/Lattice/artifacts/results/dense_accuracy/qwen3-14b-full4/`
  - `accuracy/{dense,unstructured25,hibnm25}_{gsm8k,math500,mmlu,asdiv}.json` 与合并文件 `accuracy/{dense,unstructured25,hibnm25}.json`
  - `pruning/{dense,unstructured25,hibnm25}.json`（含 `WikiText-2 PPL` 与 114 个 FFN 投影矩阵剪枝统计）
