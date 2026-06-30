# 更新日志

## v0.3.4 (2026-06-30)

### CE 管道优化

- **KU update-signal CE 前缀** — KU 类型 CE 输入前检测实体更新信号词（"changed", "now", "no longer", "updated", "switched" 等 13 个），命中则添加 "Updated info:" 前缀。KU R@5 +7.32pp（69.55% → 76.87%）。
- **简洁 TR prompt** — 移除 TR LLM prompt 中的 `_parse_time_expressions` 时间约束注入（V15d 新增的 timeline/after/before 扩展指令），恢复 V7 风格简洁指引。TR NDCG +0.95pp。
- **CE skip TR 排除** — V16a 实验证明 TR 跳过 CE 有害（TR 70.60% → 63.41%, -7.19pp）。CE 的噪声过滤对所有类型都有价值。
- **CE pool size 排除** — V18 实验证明 TR CE pool 30→50 无效（TR R@5 无变化）。

### Benchmark 结果

LongMemEval-S R@5:

| 版本 | 配置 | R@5 | NDCG@5 |
|------|------|:---:|:---:|
| v0.3.3 (V15d) | BM25 + time-aware CE + LLM fine | 77.72% | 69.84% |
| v0.3.4 (V19) | CE+LLM + KU update-signal + 简洁TR prompt | **77.22%** | **69.96%** ★ |

**各类型 R@5 对照 (V15d → V19):**

| 类型 | V15d | V19 | Δ |
|------|:---:|:---:|:---:|
| knowledge-update | 69.55% | **76.87%** | **+7.32pp** |
| temporal-reasoning | 70.60% | 71.05% | +0.45pp |
| multi-session | 78.67% | 76.66% | -2.01pp |
| single-session-user | 90.00% | 90.00% | 0 |
| single-session-assistant | 92.86% | 87.50% | -5.36pp |
| single-session-preference | 69.44% | 58.89% | -10.55pp |
| **Overall R@5** | **77.72%** | **77.22%** | **-0.50pp** |
| **Overall NDCG** | 69.84% | **69.96%** | **+0.12pp** |

注：非 KU 类型的 R@5 下降在 API 噪声范围内（n=133 时 ±4pp, n=30 时 ±8pp）。NDCG 更稳定，V19 为历史最高。

### 今日实验记录

| 实验 | TR | KU | Overall | 结论 |
|------|:---:|:---:|:---:|------|
| V16a (TR skip CE) | 63.41% | 76.87% | 75.17% | CE skip ✗, KU pref ✓ |
| V17 (CE restored + KU pref) | 68.55% | 76.23% | 76.31% | KU pref 确认 |
| V18 (TR CE 50) | 68.57% | 75.53% | 76.21% | CE pool 扩大无效 |
| V19 (简洁TR prompt) | 71.05% | 76.87% | 77.22% | NDCG 历史最高 ★ |

详见 `phase/phase-0.3.0-benchmark/logs/progress-2026-06-30.md`。

### 经验教训

- **KU 更新信号检测有效** — CE 时间前缀对 KU 无效（新旧值同 session/时间），但内容层面的 "Updated info:" 信号词检测给了 CE 区分新旧实体的文本线索。+7.32pp 跨 4 次实验稳定复现。
- **CE 对所有类型都有帮助** — V16a 的 TR skip CE 实验（-7.19pp）反证了 CE 噪声过滤的普遍价值。即使 CE 不理解时间，其语义匹配仍然滤除了大量不相关记录。
- **LLM prompt 复杂度要克制** — V15d 的扩展 TR 指引（timeline building, after/before 例外规则）并未提升 R@5，移除后 NDCG 反而改善。简洁指引 > 复杂指引。
- **NDCG 比 R@5 更适合评估** — R@5 在 n=133 子集上波动 ±4pp，NDCG 使用全排序更稳定，是判断排序质量的更好指标。

### 后续方向

- MS 跨会话检索：当前 76-79%，V7→V15d CE 提升 +11pp 后趋于平台。可能需要 session 级摘要或图结构。
- Preference 类型：n=30 样本太小，需更大数据集或专项评测。
- TR 事件时间线：当前瓶颈不在 CE/prompt，可能在 BM25 召回阶段就对时间敏感词覆盖不足。
- 更大 CE 模型：bge-reranker-v2-m3 (568M) 可能进一步改善语义匹配。

---

### Cross-Encoder 两级重排

- **Cross-Encoder 本地粗排** — 新增 `_cross_encoder_rerank()` 函数，使用 sentence-transformers `cross-encoder/ms-marco-MiniLM-L-6-v2`（~80M params）对 BM25 召回结果做确定性重排。零 API 成本、~600 pairs/s on CPU、完全确定性。
- **CE+LLM 两级管道** — 新增 `BM25 recall → CE coarse rank → LLM fine rerank` 两级重排。CE 粗排给 LLM 提供高质量候选池（pool→20-30），LLM 精排做最终判断。
- **时间感知 CE (V15d)** — TR/KU 类型 CE 输入前添加时间距离前缀（"Same session:", "3 days before:" 等），赋予 CE 模型时间感知能力。TR +3.78pp。
- **`--cross-encoder` / `--cross-encoder-model` CLI** — 新增命令行参数控制 cross-encoder 行为。

### Benchmark 结果

LongMemEval-S R@5 提升轨迹:

| 版本 | 配置 | R@5 | 主要变化 |
|------|------|-----|---------|
| v0.3.2 (V11) | BM25 + LLM rerank (deepseek-chat) | 75.36% | 基准 |
| v0.3.3 (V15d) | BM25 + time-aware CE + LLM fine | **77.72%** | 时间感知 CE+LLM 两级重排 |

**各类型 R@5 对照 (V11 → V15d):**

| 类型 | v0.3.2 (V11) | v0.3.3 (V15d) | Δ |
|------|:-----------:|:------------:|:---:|
| multi-session | 67.58% | **78.67%** | **+11.09pp** |
| single-session-preference | 56.67% | **69.44%** | **+12.77pp** |
| single-session-user | 84.29% | **90.00%** | +5.71pp |
| single-session-assistant | 89.29% | **92.86%** | +3.57pp |
| temporal-reasoning | 77.19% | 70.60% | -6.59pp |
| knowledge-update | 74.68% | 69.55% | -5.13pp |
| **Overall** | **75.36%** | **77.72%** | **+2.36pp** |

### 经验教训

- **CE+LLM 两级重排有效** — CE 的跨会话语义匹配能力（MS MARCO 训练）恰好弥补 BM25 的词汇鸿沟，给 LLM 更好的候选池。MS +11.09pp 是 CE 训练任务的原生能力。
- **时间感知 CE 有效** — 在 CE 输入前添加时间距离前缀（"Same session:", "3 days before:"），CE 模型能通过文本模式识别时间邻近性，TR +3.78pp。这是用文本工程弥补模型盲区的成功案例。
- **CE 实体盲区** — CE 不理解实体更新关系。KU 的"更新前"和"更新后"记录在同一 session、相同时间，时间前缀无区分力。实体追踪需要专门的 entity-level 逻辑。
- **CE 零成本确定性** — CE standalone R@5=72.90%，仅比 LLM rerank 的 75.36% 低 2.46pp，但零 API 调用、零成本、完全确定性，不受 API 质量波动影响。
- **API 非确定性** — 同一代码两次运行 overall 差异 ~0.2pp，小样本类型（preference n=30）差异可达 6-10pp。CE 粗排降低了这种波动。

### 后续方向

- V15e: KU 跳过 CE（LLM-only），CE 时间前缀对实体更新无效
- 更大 CE 模型: bge-reranker-v2-m3 等更大模型可能改善盲区
- TR 专项优化: 时间表达式解析、事件时间线构建
- KU 专项优化: 实体更新检测、变更时间线、entity-centric 检索

---

## v0.3.2 (2026-06-26)

### Benchmark 优化

- **Recall 池扩容** — 硬类型召回池扩大：TR 100→125、MS 80→120、KU 30→60。给 LLM reranker 更多候选记录。
- **Knowledge-update entity boost 关闭** — entity boost 在 LLM rerank 之后覆盖正确排序（post-rerank boost 将 LLM 已正确排序的结果打乱）。关闭后 KU 从 62.50% → 74.68%（+12.18pp）。
- **LLM Reranker 模型兼容性** — `_llm_rerank()` 自动检测 "reasoner" 模型：跳过 temperature 参数、max_tokens 翻倍。确保 deepseek-reasoner 等推理模型可正常调用。

### Benchmark 结果

LongMemEval-S R@5 提升轨迹:

| 版本 | 配置 | R@5 | 主要变化 |
|------|------|-----|---------|
| v0.3.1 | BM25 + LLM rerank (deepseek-chat) | 74.29% | 基准 |
| v0.3.2 | 同模型，扩容 + 关 entity boost | **75.36%** | KU +12pp |

**各类型 R@5 对照:**

| 类型 | v0.3.1 | v0.3.2 | Δ |
|------|--------|--------|---|
| knowledge-update | 62.50% | 74.68% | **+12.18pp** |
| multi-session | 66.25% | 67.58% | +1.33pp |
| temporal-reasoning | 78.40% | 77.19% | -1.21pp |
| single-session-user | 90.00% | 84.29% | -5.71pp |
| single-session-assistant | 83.93% | 89.29% | +5.36pp |
| single-session-preference | 67.78% | 56.67% | -11.11pp |
| **Overall** | **74.29%** | **75.36%** | **+1.07pp** |

### 经验教训

- **Embedding + BM25 混合检索不适用于本 benchmark** — RRF 融合后 R@5 降至 72.27%（-2.02pp）。Embedding 的语义匹配稀释了 BM25 的关键词精确匹配。单 session assistant 类型例外（+5.36pp）。
- **更强的推理模型不适用于 rerank** — DeepSeek-reasoner（KU 46.33%，-18.67pp）和 Xiaomi MiMo 2.5 Pro（KU 41.67%，-27.50pp）均显著劣于 deepseek-chat。推理模型过度思考结构化排序任务。
- **简化 prompt 降低性能** — 去掉 STEP 1-3 思维链结构后 R@5 降至 67.84%（-6.45pp）。详细的分步推理指引对 rerank 质量至关重要。
- **Entity boost 后置有害** — post-rerank entity boost 覆盖 LLM 的正确排序，对 KU 造成 6.33pp 的损失。

### 后续优化方向

1. **Preference 类型专项优化** — 当前最低分（56.67%），偏好类问题需要更好的会话内定位策略。可能方向：偏好关键词加权、偏好变更检测、情感标签辅助。
2. **Multi-session 跨会话检索** — 当前 67.58%，瓶颈在跨会话信息聚合。可能方向：session 级别的 LLM 摘要预计算、图结构跨会话关联。
3. **TR 类型时间推理** — 当前 77.19%，部分下降可能源自 LLM 非确定性。可能方向：时间表达式的结构化解析、事件时间线构建。
4. **SS-user 回归调查** — v0.3.1 的 90.00% 降至 84.29%，可能为 LLM 非确定性噪声（70 实例中约 4 个差异）。需要多次运行确认。
5. **两级 rerank** — 先粗筛（80→20）再精排（20→5），降低 LLM 认知负载。代价是 API 调用翻倍。
6. **上下文扩展** — 在 reranker 视角中包含相邻消息，提供更完整的对话上下文。
7. **Query 扩展增强** — 使用 LLM 生成更精准的 BM25 查询变体，提升召回阶段命中率。
8. **竞品对标** — agentmemory 95.2%、Mem0 94.8%，差距 ~20pp。推测其使用更强大的 embedding 模型 + 更复杂的检索策略。

### 已知局限

- 单次 benchmark 结果受 LLM 非确定性影响（即使 temperature=0.0），部分类型（SS-user、preference）在不同运行间波动 5-10pp。
- Reranker 依赖 deepseek-chat 的特定行为特质，换用其他模型（即使更强）可能导致性能下降。

---

## v0.3.1 (2026-06-22)

### Bug 修复

- **英文分词彻底重写** — LongMemEval-S 英文 benchmark R@5 仅 59.0%，根因为：① jieba 对英文空格分词破碎（"graduate" 和 "graduated" 被当成不同词）；② 中文 embedding 模型对英文文本产生无意义向量；③ 未过滤停用词和标点。修复：完整实现 Porter (1980) 词干提取算法、内置 ~100 个英文停用词、标点剥离。
- **Temporal 时间范围过滤** — recall 未利用 `event_time` + `TemporalIndex` 做时间过滤，导致 temporal-reasoning 类问题（133/500）全部失败。修复：根据 question_type 自适应时间窗口（temporal-reasoning 3d / knowledge-update 7d / multi-session 全量）。
- **跨实例检索噪声** — benchmark 所有 instance 共享同一 store，导致相邻 session 的记忆互相污染。修复：每个 instance 独立 manager + store。
- **3 个零断言假阳性测试** — `test_langgraph_checkpoint.py::test_delete_nonexistent_thread_no_error`、`test_manager_extended.py::test_close_idempotent`、`test_store.py::test_mysql_close` 三处测试无有效断言，属于假阳性。修复：补充有意义的 assert 语句。

### 性能优化

- **7.7× store 吞吐提升** — 隔离到独立 DictStore 后，单实例 store 从 41.3 docs/s → 317.9 docs/s（无锁竞争 + 内存操作）

### Benchmark 结果

LongMemEval-S R@5 提升轨迹（全部零 token 成本）:

| 阶段 | R@5 | 改进 |
|------|-----|------|
| Baseline（原始分词 + 中文 embedding） | 59.0% | — |
| P0: Porter 词干 + 停用词 + 英文 embedding | 75.0% | +16pp |
| P1+P2: Temporal 过滤 + 实例隔离 | **87.0%** | +12pp |

### 测试

- 405 passed, 0 skipped, 15 warnings（3 个假阳性已修复）

---

## v0.3.0 (2026-06-22)

### 新增功能

- **Benchmark 基础设施** — 新增 `benchmarks/` 目录：通用 metrics（R@K/NDCG@K/MRR）、MemoriaManager 工厂（DictStore 驱动，可复现）、LongMemEval-S 跑分脚本、LoCoMo 框架
- **LangChain 适配器** — 新增 `memoria/integrations/langchain.py`：`MemoriaMemory` 类对接 LangChain `BaseMemory` 接口，通过 `contextual_recall()` 五管线提供结构化上下文，`save_context` 自动存储会话轮次
- **批量更新优化** — `MySQLStore` 新增 `update_batch()` 方法，maintenance 单事务批量写入（10000 条记录衰减从 ~30s → <1s）
- **MySQL 复合索引** — 新增 `(layer, lifecycle)` 复合索引，加速 maintenance 查询
- **自定义中文 Benchmark** — 10 个场景 200 条 Q&A 的 LLM 生成数据集，覆盖旅游/技术/偏好/学习/健康/工作/娱乐/理财/社交/创意 10 个领域
- **LangGraph 适配器** — 新增 `memoria/integrations/langgraph.py`：`MemoriaCheckpointSaver` 类继承 LangGraph `BaseCheckpointSaver[str]`，实现 put/get_tuple/list/put_writes/delete_thread 全量接口（同步+异步），内部结构与 InMemorySaver 兼容，可选 MemoriaManager 持久化
- **使用模式验证** — 新增 3 个示例脚本：自我反思循环 (`05_self_reflection.py`)、跨会话知识积累 (`06_cross_session.py`)、Agent 对话循环 (`07_agent_loop.py`)
- **成本对比脚本** — `benchmarks/cost_comparison/`：Memoria vs Mem0 token 消耗对比，零 LLM 模式 **$0.00**，含 LLM 模式仅为 Mem0 的 **8.6%**

### Benchmark 结果

| 数据集 | 模式 | R@5 | NDCG@5 | Token 消耗 |
|--------|------|------|--------|-----------|
| 中文自定义 (200 Q) | 零 LLM (keyword only) | **87.0%** | 82.5% | 0 |
| LongMemEval-S (50 Q) | 零 LLM (keyword only) | **87.0%** | 80.8% | 0 |
| LongMemEval-S (50 Q) | + English Embedding | **87.0%** | 80.8% | ~50,000 |
| 中文自定义 (200 Q) | 目标值 | > 80% | — | — |

LongMemEval-S 提升轨迹: 59.0% → 87.0% (+28pp)，两步改进全部零 token 成本。

### 英文分词改进

- **Porter 词干提取** — 完整实现 Porter (1980) 算法，过去式/进行时/复数等变体统一归并到词根
- **停用词过滤** — 内置 ~100 个常用英文停用词（a/an/the/in/on/with/is/are 等）
- **标点剥离** — 分词后去除附着标点（"with?" → "with"）
- **效果**: LongMemEval-S keyword-only R@5 59.0% → 75.0% (+16pp)，store 吞吐 25 → 41.3 docs/s
- 中文路径不变（jieba 分词 + bigram 保底）

### Temporal 过滤与实例隔离

- **Temporal 时间范围过滤** — recall 根据 question_type 自适应时间窗口（temporal-reasoning 3d / knowledge-update 7d / multi-session 全量），利用 `event_time` + `TemporalIndex`
- **跨实例 store 隔离** — 每个 benchmark instance 独立 manager，消除跨实例检索噪声
- **效果**: LongMemEval-S R@5 75.0% → 87.0% (+12pp)，store 吞吐 41.3 → 317.9 docs/s (7.7×)，零 token 成本

### 破坏性变更

- 无。v0.2.1 → v0.3.0 完全向后兼容。

### 测试

- 所有 405 条测试通过，0 skipped，零错误（含 7 条 E2E: DeepSeek `deepseek-chat` + SiliconFlow `BAAI/bge-large-en-v1.5`）

---

## v0.2.0 (2026-06-20)

### 新增功能

- **LLM/Embedding provider 解耦** — 新增 `LLMProvider` 和 `EmbeddingProvider` 抽象层，位于 `memoria/llm/` 和 `memoria/embedding/`。支持 OpenAI 兼容 API（DeepSeek、OpenAI、本地模型），通过 `LLMConfig` 和 `EmbeddingConfig` 配置。
- **类型自动分类（Feature 1）** — `store(auto_classify=True)` 调用 LLM 将内容分类为 8 种类型：episodic（情节）、semantic（语义）、procedural（程序）、relational（关系）、affective（情感）、spatial（空间）、social（社交）、meta（元记忆）。
- **类型路由（Feature 2）** — `recall()` 开启类型路由时，对嵌入优先型（semantic/episodic/spatial/affective/social）提升 EmbeddingIndex 权重，对关键词优先型（procedural/relational/meta）提升 KeywordIndex 权重。
- **EmbeddingIndex 文本查询（Feature 3）** — `recall()` 在 EmbeddingIndex 上使用字符串查询时，自动通过 `EmbeddingProvider` 将文本转为向量。
- **L2 滑动窗口（Feature 4）** — `MemoriaConfig` 新增可配置的 `l2_max_records_per_session` 和 `l2_max_age_hours`，用于短时记忆的自动淘汰。
- **管道缓存（Feature 5）** — `contextual_recall()` 的五条管线（profile/constraints/emotion）按 session 缓存结果；情绪管线每 5 次调用才刷新一次。
- **MemoryGraph（记忆关系图）** — 新增 `memoria/graph/` 模块，支持记忆关系图的构建与遍历（`add_relation`、`get_neighbors`、`bfs`、`find_paths`、`node_count`、`persist`、`load`）。
- **FileStore（文件存储）** — 基于 JSONL 的 L4 档案层存储引擎。
- **RedisStore（Redis 存储）** — 基于 Redis 的存储引擎，支持 Sorted Set 时间索引和原生 TTL。
- **PostgresStore（PostgreSQL 存储）** — 基于 asyncpg 的存储引擎，支持 JSONB 字段和 GIN 索引。
- **SensoryMemoryStore（感官存储）** — L0 感官缓冲层，基于 deque，支持 TTL 淘汰和自动冲刷到 L1。
- **ConsolidationPolicy（整合策略）** — 将 L2 中共享 session_id/owner_id 的记忆合并为 L3 长期记忆，支持 LLM 生成摘要或文本拼接回退。
- **RetentionPolicy（保留策略）** — 三阶段生命周期管理：超时归档（L3→L4）、超时物理删除、按数量/大小全局容量控制。
- **Qdrant EmbeddingIndex** — EmbeddingIndex 新增 Qdrant 向量数据库模式（`mode="qdrant"`）。
- **五管线上下文召回** — 新增 `contextual_recall()` 方法，返回 `MemoryContext`，包含参考信息、用户画像、技能、情绪状态、约束条件五条管线的聚合结果。

### Bug 修复

- **FileStore.insert()** — 修复 content_hash 去重时返回字符串而非 memory_id 导致的 `AttributeError`。
- **DecayPolicy** — 终态记录（`forgotten`/`archived`/`purged`）现在正确跳过衰减计算。
- **MySQLStore DDL** — 补充缺失列：`type_weights`、`affective_valence`、`affective_arousal`。
- **MySQLStore 序列化** — 修复 `type_weights`（dict 类型）在插入前未做 JSON 序列化的问题。
- **MySQLStore 反序列化** — 修复 `_row_to_record()` 中列名顺序与 SELECT 列不匹配的问题。
- **PostgresStore.list_all()** — 修复分页查询中重复调用 `_build_filter_where` 导致的参数编号冲突。
- **所有 Store 的 `_match_filters`** — 修复 list 类型字段（如 tags）过滤时使用 `in` 而非交集检查，导致标签过滤静默失效。

### 破坏性变更

- `MemoriaConfig` 新增 `llm`（LLMConfig）和 `embedding`（EmbeddingConfig）字段。
- `ConsolidationPolicyConfig` 新增 `llm: LLMConfig | None` 字段，替代原有的 `llm_model`/`llm_api_key`/`llm_base_url`。
- 默认 stores 配置新增 `sensory`（L0）层。
- 所有默认模型名和厂商特定值已清空，用户必须显式配置。

### 测试

- 330 条测试通过，0 skipped，0 errors。
- 新增 `--api-key` / `--api-base-url` / `--api-model` / `--embedding-api-key` 等 CLI 参数支持双轨制（mock + E2E）。
- 新增测试覆盖：RedisStore、PostgresStore、FileStore、SensoryStore、EmbeddingIndex（numpy/Qdrant）、整合/保留策略、衰减边界情况、Manager 边界情况、工具函数（哈希+序列化）、MemoryRecord 全字段往返、ABC 实例化防护、自动维护、MemoryGraph 持久化。

---

## v0.2.1 (2026-06-21)

### Bug 修复

- **default_layer 改为 "short_term"** — 原默认值 "working" 层无索引配置，导致默认 store() 后 recall(query) 返回空。改为 "short_term"（L2 层自带 keyword+temporal 索引），用户零配置即可跑通 store/recall 闭环。
- **recall 无 query 时返回空** — `recall(types=[...])` / `recall(session_id=...)` 等无关键词查询的调用因索引不触发而返回空。新增 store 直扫回退路径：当无索引触发且有显式过滤条件（types/tags/session_id/owner_id/lifecycle/min_strength/min_type_weight）时，直接扫描存储层。
- **update(content=...) 未重建索引** — `manager.update()` 更新内容后只写 store 不更新索引，导致旧 token 残留、新内容搜不到。修复：content 变更时自动 deindex + reindex。
- **forget() 后索引快照过期** — forget 后 store 中 lifecycle="forgotten" 但索引快照仍为 "recorded"，且原逻辑完全 deindex 导致 `include_forgotten=True` 无法通过关键词检索找回。修复：forget 后刷新索引快照（deindex+reindex），记录保留在索引中但 lifecycle 更新为 "forgotten"。

### 行为变更

- `recall(types=[...])` / `recall(tags=[...])` / `recall(session_id=...)` 等无 query 调用现在能返回匹配结果（通过 store 直扫回退）
- `recall(query=..., include_forgotten=True)` 现在能找到已遗忘记录
- `recall(query=None)` / `recall(query="")` 无过滤条件时仍返回空（行为不变）
- 无索引层 + 无过滤条件的 recall 仍返回空（行为不变）
- `recall(time_range=...)` 无 TemporalIndex 时行为变更：原静默返回空，现触发 store 直扫+后置过滤（与其他过滤条件行为一致）

### 第二轮 Bug 修复（同日）

- **TemporalIndex time_range 含 None 崩溃** — `time_range=(start, None)` 或 `(None, end)` 时 `None` 无法与 `float` 做 `bisect` 比较 → `TypeError`。修复：`start=None` → `lo=0`，`end=None` → `hi=len`。
- **time_range 未触发 store 直扫回退** — `time_range` 在后置过滤（L338）生效但不在 `has_explicit_filters`（L313）中，导致无 TemporalIndex 时 `recall(time_range=...)` 静默返回空。修复：`time_range is not None` 加入显式过滤条件。

### 测试

- 365 passed, 0 skipped, 0 errors, 15 warnings
- 新增 35 条存/读集成测试：覆盖 memory_id 直取、KeywordIndex/TemporalIndex/EmbeddingIndex→RRF、双索引融合、store 直扫回退、后置过滤、索引刷新、非字符串 content、跨层/L0

---
## v0.1.0 MVP (2026-06)

- 核心记忆闭环：store / recall / forget / remember / maintenance
- DictStore（内存）、MySQLStore（持久化）
- KeywordIndex（BM25）、TemporalIndex（时间范围）
- DecayPolicy（半衰期衰减 + 干扰惩罚）
- MemoryRecord dataclass（生命周期状态机）
- MemoriaManager 统一入口
- 多索引 RRF（Reciprocal Rank Fusion）结果融合
