# 评测协议与实验控制规范 (Evaluation Protocol)

本文件定义 `Search-R1-Research` 仓库所采用的可复现推理、检索与统计评测口径，确保在单机消费级硬件（8 GB VRAM）约束下，所有基线与改进方案均在同一控制变量下公平对比。

---

## 1. 推理与多轮交互口径（严格对齐上游 Search-R1）

所有端到端实验均对齐官方 `scripts/nq_hotpotqa/evaluate.sh`、`search_r1/llm_agent/generation.py` 与 `verl/utils/reward_score/qa_em.py`：

| 参数 / 机制 | 设定值 | 说明与代码依据 |
|---|---|---|
| 生成模型 | `searchr1-3b-em-grpo-v0.3` | 冻结权重，不进行额外 RL/SFT 训练 |
| 数值精度 | `4-bit NF4`（主线）/ `8-bit`（精度对照） | 8 GB 显存下 `3B bf16`（5.85 GB 权重）在第 4 轮多轮上下文下发生 OOM |
| 最大检索轮数 | `max_turns = 4` | 总生成步数为 `max_turns + 1 = 5`（循环后含一轮 `do_search=False` 末轮生成） |
| 单轮最大生成长度 | `max_new_tokens = 500` | 启用 `StopOnMarkerOrEos` 在批内全员遇到 `</search>`、`</answer>` 或 EOS 时提前停止 |
| 检索 Observation 预算 | `max_obs_length = 500` tokens，`topk = 3` | 拼接 `<information>Doc 1..3</information>` 后按 token 截断 |
| 采样参数 | `temperature = 1.0`, `top_p = 0.95`, `seed = 0` | 对齐 `evaluate.sh` 实际生效默认配置 |
| 截断与解析优先级 | `</search>` 优先于 `</answer>` | 遵循 `generation.py:61`；上下文拼接截断后文本，屏蔽标签后幻觉 |
| 非法动作处理 | 追加官方纠错提示并继续下一轮 | 遵循 `generation.py:396`，非直接判为终止 |
| Padding 方向 | 强制 `padding_side = "left"` | 避免 decoder-only 批量生成时短序列位置错位退化 |

---

## 2. 评测面板与留出隔离

1. **NQ 全量与精度对照（`n = 4,000`）**：取测试集同题号、同 `seed=0`、同分档 batch，用于对比 4-bit NF4 与 8-bit 量化的精确差异。
2. **NQ 秩分层开发面板（`n = 300`）**：按 E5 首轮检索秩的 5 个分档（`rank1`, `rank2-3`, `rank4-20`, `rank21-100`, `top100miss`）等额各抽 60 题，用于低成本筛选检索/重排/窗口超参。
   - **重要口径**：该分层面板刻意放大难例占比，汇报时必须同时报告**未加权面板 EM** 与按全量 NQ（3,610 题）先验分布重加权的 **人口估计 EM**，严禁直接将未加权 300 题 EM 与全量 42%+ 混比。
3. **NQ 独立留出确认集（`n = 1,000`）**：与开发/调参过程隔离的独立留出集，在同批次、同种子下执行 Dense vs. Qwen3 vs. BGE 端到端确认实验。
4. **七数据源跨域泛化面板（`n = 725`）**：覆盖单跳与多跳 QA（`NQ` 100、`TriviaQA` 100、`PopQA` 100、`HotpotQA` 100、`2WikiMultiHopQA` 100、`MuSiQue` 100、`Bamboogle` 125）。
5. **全量 NQ 参考（`n = 3,610`）**：明确标注历史 Dense 使用 `batch<=8` 而 BGE 使用 `batch<=32`，仅作为跨批次参考，不替代同批 1,000 题确认结论。

---

## 3. 评价指标与统计检验规范

- **端到端主指标**：`Exact Match (EM)` 与 token-level `F1`，采用 `qa_em.py` 归一化规则（小写、去标点、去冠词 `a/an/the`、空白规整）及 `official_extract`（`prompt + response` 中提取最后一个 `<answer>`）。
- **检索代理指标边界**：离线 `Recall@k` / `MRR@10` / `nDCG@10` 使用词边界答案串匹配（`answer_in_text`）作为诊断代理。该代理仅衡量答案字符串是否出现在文本中，**不等价于完整语义证据充分性，也不能替代端到端 EM**。
- **配对显著性检验**：
  - 二分类指标（EM、Hit@k）统一采用**双侧精确 McNemar 检验**，同步报告改善/退化题数（`only_treatment / only_baseline`）。
  - 差值置信区间采用 **10,000 次 QID 配对 Bootstrap**（95% 百分位区间）。
  - 任何对照均记录真实端到端开销：检索轮数（`search_calls`）、输入/生成 token 数、P50/P95 时延、总耗时与显存占用。
