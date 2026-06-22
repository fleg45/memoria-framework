# 更新日志

## v0.3.0 (2026-06-22)

### 新增功能

- **Benchmark 基础设施** — 新增 `benchmarks/` 目录：通用 metrics（R@K/NDCG@K/MRR）、MemoriaManager 工厂（DictStore 驱动，可复现）、LongMemEval-S 跑分脚本、LoCoMo 框架
- **LangChain 适配器** — 新增 `memoria/integrations/langchain.py`：`MemoriaMemory` 类对接 LangChain `BaseMemory` 接口，通过 `contextual_recall()` 五管线提供结构化上下文，`save_context` 自动存储会话轮次
- **批量更新优化** — `MySQLStore` 新增 `update_batch()` 方法，maintenance 单事务批量写入（10000 条记录衰减从 ~30s → <1s）
- **MySQL 复合索引** — 新增 `(layer, lifecycle)` 复合索引，加速 maintenance 查询
- **自定义中文 Benchmark** — 10 个场景 200 条 Q&A 的 LLM 生成数据集，覆盖旅游/技术/偏好/学习/健康/工作/娱乐/理财/社交/创意 10 个领域
- **使用模式验证** — 新增 3 个示例脚本：自我反思循环 (`05_self_reflection.py`)、跨会话知识积累 (`06_cross_session.py`)、Agent 对话循环 (`07_agent_loop.py`)
- **成本对比脚本** — `benchmarks/cost_comparison/`：Memoria vs Mem0 token 消耗对比，零 LLM 模式 **$0.00**，含 LLM 模式仅为 Mem0 的 **8.6%**

### Benchmark 结果

| 数据集 | 模式 | R@5 | NDCG@5 | Token 消耗 |
|--------|------|------|--------|-----------|
| 中文自定义 (200 Q) | 零 LLM (keyword only) | **87.0%** | 82.5% | 0 |
| 中文自定义 (200 Q) | 目标值 | > 80% | — | — |

### 破坏性变更

- 无。v0.2.1 → v0.3.0 完全向后兼容。

### 测试

- 所有 373 条测试通过（365 已有 + 8 新增 LangChain adapter 测试）
- 全量回归零假阳性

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
