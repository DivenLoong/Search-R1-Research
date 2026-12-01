# Search-R1-Research: 单卡 8 GB 显存下的多轮检索增强推理复现、协议对齐与重排优化

[![Tests](https://img.shields.io/badge/unittest-20%2F20%20passing-brightgreen)](#4-核心代码入口与复现方式)
[![Hardware](https://img.shields.io/badge/GPU-RTX%204070%208GB-blue)](#5-硬件限制推理成本与研究局限)
[![Base Model](https://img.shields.io/badge/Model-Search--R1%203B%20GRPO-teal)](https://arxiv.org/abs/2503.09516)
[![License](https://img.shields.io/badge/License-Apache%202.0-slate)](LICENSE)

本仓库整理自 **Search-R1**（COLM 2025, `arXiv:2503.09516`）冻结权重下的检索与测试时推理工程研究可公开成果，聚焦如何在**单张 8 GB 显存消费级 GPU + 24 GB 系统内存**环境下，实现严格对齐官方语义的多轮 Agentic RAG 评测、60.13 GB 向量索引免重建磁盘流式检索，以及可控统计检验下的检索/重排端到端验证。

> **开源边界声明**：由于项目有后续论文投稿计划，本仓库**仅公开基础系统代码、评测协议、基线复现与标准检索/重排实验结论**，不涉及未发表的后续核心创新模块与实验设计。

---

## 1. 研究背景、技术架构与核心问题

Search-R1 通过强化学习训练大语言模型在生成过程中自主交替执行 `<think>` 推理、`<search>` 检索与 `<answer>` 作答。但在消费级单卡工作站上部署与研究该系统面临三个核心瓶颈：

1. **大规模索引内存墙**：官方 Wiki-18（21,015,324 篇文档）E5 Flat 索引体积达 **60.13 GB**，无法整体加载进 24 GB 主机内存或 8 GB 显存。
2. **评测链路语义偏差与吞吐瓶颈**：多轮解码中若未严格对齐官方 `generation.py` / `evaluate.sh` / `qa_em.py` 细节（如非法动作重试、标签优先级、左填充、末轮 `do_search=False`），端到端 Exact Match（EM）会出现高达 **19 个百分点**的虚低偏差（`23.70%` vs. `42.77%`）；同时无早停策略的定长 500-token 生成在 8 GB 显存上吞吐极低。
3. **离线排序收益向端到端 EM 的传导失真**：并非所有在离线 Recall@3 上提升的检索/重排方法都能在多轮生成中带来真实 EM 增益，必须通过同批次、同种子的严格配对试验区分“真有效优化”与“无效复杂度”。

![System Architecture](docs/architecture.png)

系统由三个完全解耦的模块构成（架构见上图）：
- **`inference/`（协议对齐多轮推理引擎）**：实现强制左填充的 4-bit NF4 / 8-bit 量化加载、自适应长度分桶批处理、无损早停准则 `StopOnMarkerOrEos`，以及与上游语义等价的动作解析与上下文拼接。
- **`retrieval/`（磁盘流式检索与重排网关）**：通过 `MemmapFlatSearch` 分块扫描 60.13 GB FAISS Flat 索引，配合 $O(1)$ 字节偏移文本库 `CorpusStore` 和 FastAPI `/retrieve` 接口，支持在每次请求后自动将 E5 / Reranker 卸载回 CPU，避免与生成器争抢 8 GB 显存。
- **`evaluation/`（可控统计评测栈）**：复现官方 `qa_em.py` 归一化与抽取口径，提供秩分层样本重加权、双侧精确 McNemar 检验及 10,000 次配对 Bootstrap 置信区间。

---

## 2. 本人承担的工作与工程改进

1. **官方推理评测链路逐行审计与 10 项偏差修复（EM `23.70% → 42.77%`）**：
   - 修正 **非法动作判终止**（官方为追加纠错提示并继续）、**`</search>` 与 `</answer>` 截断优先级**、**上下文必须拼接截断后文本**（阻断标签后幻觉）、**decoder-only 强制左填充**（消除 ~17% 短序列退化）、**循环外 `max_turns + 1` 末轮生成**及 **500-token Observation 截断**。
   - 设计 **`StopOnMarkerOrEos`** 批内早停准则：经 99 条真实生成样本逐条核验截断输出零差异，将 3B 首轮生成吞吐从 63 tok/s 提升至 **259 tok/s（2.5–5× 提速）**。
2. **免重建 60 GB 索引磁盘流式检索（`MemmapFlatSearch` + `CorpusStore`）**：
   - 利用 FAISS `IndexFlat`「45 字节头部 + 连续 float32 向量」结构直接 `mmap` 分块执行 GPU 内积计算；抽样重编码余弦相似度 **0.9998–1.0002**，免去约 12 小时索引重建，51,713 条查询全量扫描 2,101 万文档取 Top-100 仅需 **382 秒（55,043 文档/秒）**。
   - 通过 `offsets.npy` 字节偏移表实现 2,101 万篇文档的线程安全 $O(1)$ 随机读取，并与 Pyserini BM25、加权 RRF、BGE / Qwen3 重排器统一封装为上游兼容的 `/retrieve` 服务。
3. **可控实验设计与统计归因**：
   - 构建 **300 题 E5 秩分层开发面板 → 1,000 题独立留出确认集 → 725 题七数据源跨域面板** 的递进验证流程；完成 4-bit vs. 8-bit 配对量化损失归因，并严格区分代理指标（答案串匹配）与端到端 EM。

---

## 3. 基线、改进方案与独立留出实验结果

所有端到端实验均在冻结 `searchr1-3b-em-grpo-v0.3` 权重下进行（`max_turns=4`, `topk=3`, `max_obs_length=500`, `temperature=1.0`, `top_p=0.95`, `seed=0`）。详细逐实验数据见 [experiments/README.md](experiments/README.md) 与 [docs/research_summary.pdf](docs/research_summary.pdf)。

### 3.1 协议对齐与 4-bit / 8-bit 量化对照（NQ, `n = 4,000` 同题同种子）

| 实验设定 | 精度 | 样本量 | EM (%) | 持续非法动作样本 | 耗时 / 吞吐 |
|---|---|---:|---:|---:|---:|
| Search-R1 论文基线 (Table 2) | `bf16` | 51,713 | 42.10 | -- | -- |
| 修复前未对齐实现（基准对照） | `4-bit NF4` | 4,000 | 23.70 | -- | -- |
| **对齐后复现（主线默认）** | **`4-bit NF4`** | **4,000** | **42.77 ± 0.78** | **100 (2.50%)** | **118 min / 93 tok/s** |
| 对齐后高精度对照 | `8-bit` | 4,000 | 44.62 ± 0.79 | 10 (0.25%) | 301 min / 46 tok/s |

- **关键发现**：4-bit 与 8-bit 预测字符串完全一致率达 **64.4%**（2,577/4,000），两者 1.85 个百分点的 EM 差距主要来源于 4-bit 下**全程未产出合法动作的彻底失败样本多出 10 倍**（100 题 vs. 10 题，直接损失约 2.2 个百分点）。此外，分轮统计表明**第 2 轮准确率最高**（4-bit 44.4% / 8-bit 49.8%），后续第 3–5 轮准确率逐步下降。

### 3.2 检索、融合与重排端到端结果（开发集筛选 → 独立留出确认）

| 评测面板 | 方法（最终返回 Top-3） | 样本量 | EM (%) | F1 (%) | 相比 Dense $\Delta$EM | 95% Bootstrap CI / McNemar $p$ |
|---|---|---:|---:|---:|---:|---|
| NQ 秩分层开发集 | Dense E5（基准） | 300 | 25.33 (加权 43.47) | 33.04 | 0.00 pp | -- |
| NQ 秩分层开发集 | BM25 Lucene | 300 | 12.33 (加权 21.94) | 20.67 | $-$13.00 pp | $p = 8.07\times 10^{-8}$ |
| NQ 秩分层开发集 | 加权 RRF（D50+B50, k=10, 5:1） | 300 | 23.67 (加权 41.71) | 30.77 | $-$1.67 pp | $p = 0.3833$（无增益） |
| **NQ 独立留出确认集** | Dense E5（基准） | 1,000 | 41.20 | 49.97 | 0.00 pp | -- |
| **NQ 独立留出确认集** | Qwen3-Reranker-0.6B (R20) | 1,000 | 41.40 | 49.83 | $+$0.20 pp | $[-2.20, +2.70]$ pp, $p=0.9366$ |
| **NQ 独立留出确认集** | **`BGE-reranker-v2-m3` (R20)** | **1,000** | **44.40** | **53.37** | **+3.20 pp** | **`[+0.80, +5.60]` pp, $p=0.0117$（92↑/60↓）** |
| **七源跨域面板** | Dense E5（基准） | 725 | 37.38 | 44.69 | 0.00 pp | -- |
| **七源跨域面板** | **`BGE-reranker-v2-m3` (R20)** | **725** | **40.41** | **49.32** | **+3.03 pp** | **`[+0.14, +5.93]` pp, $p=0.0487$（68↑/46↓）** |
| 全量 NQ 参考* | Dense (batch$\le$8) vs. BGE (batch$\le$32) | 3,610 | 42.24 → 44.29 | 50.30 → 52.66 | $+$2.05 pp | $[+0.75, +3.35]$ pp, $p=0.0026$（跨批参考） |

**七数据源逐任务提升（`n = 725`, Dense E5 → BGE-reranker-v2-m3）**：
`2WikiMultiHopQA`: **40.0% → 46.0%** (+6.0 pp) · `HotpotQA`: **35.0% → 40.0%** (+5.0 pp) · `MuSiQue`: **11.0% → 16.0%** (+5.0 pp) · `TriviaQA`: **60.0% → 65.0%** (+5.0 pp) · `PopQA`: **44.0% → 46.0%** (+2.0 pp) · `Bamboogle`: **28.8% → 29.6%** (+0.8 pp) · `NQ-100`: **45.0% → 43.0%** (-2.0 pp)。

### 3.3 关键负面结果与工程决策
- **BM25 与加权 RRF 无端到端收益**：在 NQ 3,610 题 Depth-50 下，BM25 仅能为 37 题提供 Dense 池外唯一含答案文档；RRF 会抬升弱稀疏结果而无法转化为 EM 提升。
- **Qwen3-Reranker-0.6B 排序收益未传导至端到端 EM**：离线 Recall@3 代理提升 +2.50 pp（`68.90% → 71.40%`），虽将 `rank 4-20` 提升至 `18.07%`（原 `9.64%`），但导致 `rank 1` 从 `64.20%` 回落至 `61.17%`，总体 EM 持平（`+0.20 pp`, $p=0.9366$），且 P50 检索延迟增至 0.333 s（BGE 仅 0.123 s）。
- **扩大上下文窗口性价比极低**：在 300 题开发面板上从 `K3/500` 扩至 `K10/2000` 使平均输入 token 翻倍至 **2.28×**（`938 → 2,139` tokens，显存峰值 7,502 MiB），但 EM 仅变 `+1.00 pp`（95% CI `[-2.67, +4.67]` pp, $p=0.7201$），因此**冻结 `Dense → BGE R20 → Top-3 / 500-token`** 为标准基线。
- **朴素跨轮去重有害（`n = 22`）**：强制过滤跨轮重复 `doc_id` 后 EM 从 `5/22` 降至 `4/22` 且检索轮数增加，重复文档在冻结策略中可能充当隐式停止信号。

---

## 4. 核心代码入口与复现方式

### 仓库结构

```text
Search-R1-Research/
├── README.md
├── requirements.txt
├── LICENSE
├── configs/
│   ├── eval_3b_grpo_nf4.yaml         # 官方对齐 4-bit NF4 多轮评测配置
│   ├── eval_3b_grpo_8bit.yaml        # 8-bit 量化对照配置
│   ├── retrieval_dense_e5.yaml       # Dense E5 + MemmapFlatSearch 配置
│   ├── retrieval_bge_rerank.yaml     # 最优冻结方案: E5 Top-20 -> BGE Top-3
│   ├── retrieval_qwen3_rerank.yaml   # Qwen3-Reranker-0.6B 对比配置
│   └── retrieval_hybrid_rrf.yaml     # Dense + BM25 加权 RRF 配置
├── retrieval/
│   ├── memmap_search.py              # 60+ GB FAISS Flat 磁盘分块精确检索
│   ├── corpus_store.py               # 基于 offsets.npy 的 O(1) 原文随机读取
│   ├── rerankers.py                  # BGE / Qwen3 / SentenceTransformer 重排适配器
│   ├── fusion.py                     # 确定性 RRF 与 Min-Max 校准融合
│   ├── bm25_service.py               # 独立 JVM 环境 BM25 FastAPI 微服务
│   └── retrieval_service.py          # Search-R1 兼容 /retrieve 统一网关（含 CPU 卸载）
├── inference/
│   ├── protocol.py                   # 截断优先级、动作解析、Observation 构造与早停
│   ├── quantization.py               # 4-bit/8-bit/bf16 加载与强制左填充
│   └── eval_agentic.py               # 多轮评测主入口（支持 YAML 与 HTTP/本地检索）
├── evaluation/
│   ├── metrics.py                    # 官方 qa_em.py 评分与检索代理指标
│   ├── stats.py                      # 双侧精确 McNemar、Bootstrap CI 与 Wilson 区间
│   └── aggregate_e2e.py              # 结果聚合、分层重加权与配对统计 CLI
├── experiments/                      # 经核实的可公开实验汇总 JSON 与 CSV
├── tests/                            # 20 项离线单元测试与官方协议一致性测试
└── docs/
    ├── architecture.png              # 系统架构图
    ├── evaluation_protocol.md        # 评测协议、面板隔离与统计规范
    └── research_summary.pdf          # 中文可打印技术总结报告
```

### 快速验证与复现命令

**1. 安装依赖与运行全部单元测试（无需大模型权重或 60 GB 索引）**

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```
> 单元测试覆盖官方动作截断/解析、`qa_em.py` 抽取与归一化、`StopOnMarkerOrEos`、`MemmapFlatSearch` 合成索引精确一致验证、`CorpusStore` 随机读、`RRF/Score` 融合、重排隔离及 McNemar/Bootstrap 统计检验（实测 `20/20` 通过）。

**2. 启动最优检索重排网关（`Dense E5 Top-20 → BGE Top-3`）**

```bash
python -m retrieval.retrieval_service --config configs/retrieval_bge_rerank.yaml
```
*(若需单独启动稀疏检索微服务供混合检索使用，可在 JDK 21 + Pyserini 环境中运行 `python -m retrieval.bm25_service --index <bm25_dir> --corpus <jsonl> --offsets <npy> --port 8001`。)*

**3. 运行协议对齐的多轮推理评测**

```bash
python -m inference.eval_agentic \
  --config configs/eval_3b_grpo_nf4.yaml \
  --out outputs/bge_holdout1000.jsonl
```

**4. 计算分层重加权与配对显著性统计**

```bash
python -m evaluation.aggregate_e2e \
  --results outputs/bge_holdout1000.jsonl \
  --panel data/holdout1000_panel.jsonl \
  --baseline outputs/dense_holdout1000.jsonl \
  --out-dir outputs/bge_vs_dense_summary
```

---

## 5. 硬件限制、推理成本与研究局限

- **显存边界与精度折中**：本仓库全部实验在 **RTX 4070 Laptop（8 GB VRAM）** 与 **WSL2（24 GB RAM）** 上完成。`3B bf16`（约 5.85 GB 权重）在第 4 轮多轮拼接后触发 OOM，`7B 8-bit`（约 7.6 GB 权重）无 KV Cache 余量，因此端到端大规模对比基于 `4-bit NF4`（`8-bit` 用于 4,000 题量化误差标定）。
- **推理吞吐与服务时延**：
  - 生成侧瓶颈在于多轮累积后的 **Prefill 上下文长度**（3B 短 prompt 为 265 tok/s，1,000-token 上下文降至 55 tok/s；4,000 题 4-bit 耗时 118 min，8-bit 耗时 301 min）。
  - 检索网关 P50 单次调用延迟（1,000 题留出集实测）：Dense E5 `0.062 s` vs. BGE `0.123 s` vs. Qwen3 `0.333 s`。
- **研究与评测局限**：
  - 离线 `answer_in_text` 属于答案字符串代理指标，会高估完整语义证据召回，不可替代真实人工充分性判断或端到端 EM。
  - 在 1,000 题独立留出与 725 题跨域面板上，BGE 重排稳定提升 +3.0～+3.2 pp EM，但仅靠调整固定候选池内的单轮排序或扩大 Observation 长度已显现边际瓶颈；更深层的推理修复与证据校验研究仍在推进中，待后续发表后补充公开。

---

## 致谢

本项目基于开源工作 [Search-R1](https://github.com/PeterGriffinJin/Search-R1)（Jin et al., COLM 2025）展开评测审计与系统扩展，遵守 Apache-2.0 开源协议。
