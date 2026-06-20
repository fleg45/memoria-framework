# 阶段 v0.2.0 — 全功能版本（第 3-4.5 周）

> 目标：Redis / FileStore / Embedding / Qdrant / LLM 摘要 / Graph / Retention / 注意力 / 类型系统 / 层间迁移 / 五管线检索分层 全部到位
> 代码量：约 4000 行增量
> 时间：2.5 周（约 12 天）
> 状态：未开始（依赖 v0.1.0 完成）

---

## 一、本阶段目标

把 v0.1.0 MVP 扩展为功能完整的记忆框架。本阶段结束后，Memoria 在功能广度上不输 Mem0。

**完成标志：** 12 维度功能矩阵全部打勾，可以在内部作为"完整记忆框架"使用。

---

## 二、任务清单

### 新增存储后端（Day 1-2）

#### `store/redis_store.py` — RedisStore

| # | 内容 | 验收 |
|---|------|------|
| 1 | Hash 存记忆：`memoria:{layer}:{memory_id}` → JSON 序列化的 MemoryRecord | HSET → HGET 往返正确 |
| 2 | Sorted Set 时间索引：`memoria:{layer}:timeline`，score = created_at timestamp | ZRANGEBYSCORE 时间范围查询正确 |
| 3 | 原生 TTL：`EXPIRE memoria:{layer}:{memory_id} ttl_seconds` | TTL 到期后 key 消失 |
| 4 | 批量操作：pipeline 批量 insert/delete | 500 条批量 insert < 1s |
| 5 | insert 幂等：用 content_hash 做去重 key | 相同 content 重复插入返回已有 memory_id |

#### `store/file_store.py` — FileStore

| # | 内容 | 验收 |
|---|------|------|
| 6 | JSONL 文件：`{base_dir}/{layer}/YYYY/MM/DD.jsonl` | 文件自动创建 |
| 7 | 追加写：`a+` 模式打开文件，一行一条 JSON | 不覆盖已有行 |
| 8 | 时间范围读取：根据时间范围定位需要扫描哪些文件 → 流式扫描 | 跨天查询正确 |
| 9 | `list_all` 实现：按时间倒序返回 | 分页正确 |

#### `store/sensory_store.py` — SensoryMemoryStore（L0 专用）

| # | 内容 | 验收 |
|---|------|------|
| 10 | `collections.deque` 作为底层结构，仅支持右侧追加、左侧自动丢弃 | — |
| 11 | `flush()` 方法：将 L0 中所有记忆批量提升到 L1（调用 L1 store.insert），L0 清空 | flush 后 L1 可见，L0 为空 |
| 12 | 超容量自动丢弃：deque 长度超限时自动 popleft，触发 `on_discard` 回调通知上层 | 丢弃回调被调用 |
| 13 | 不参与检索：L0 仅做缓冲，不在任何 Index 中注册 | recall 查不到 L0 数据 |
| 14 | 容量上限默认 50 条，TTL 默认 30 秒 | 配置生效 |

#### `store/postgres_store.py` — PostgresStore（可选后端）

| # | 内容 | 验收 |
|---|------|------|
| 15 | 用 `asyncpg` 或 `psycopg` 连接 PostgreSQL | 连接成功 |
| 16 | JSONB 列存 content / context / metadata，GIN 索引支持 JSON 内字段查询 | JSONB 查询正确 |
| 17 | 继承 AbstractMemoryStore，实现全部 12 个方法 | 接口一致 |
| 18 | 连接池管理（min=2, max=10） | 并发安全 |
| 19 | PostgreSQL 独有功能：tsvector 全文索引 + JSONB 路径查询（替代 MySQL 的 JSON_CONTAINS） | 中文全文检索有效，JSONB 路径查询正确 |

### 嵌入提供者（Day 2-3）

#### `embedding/base.py`

| # | 内容 | 验收 |
|---|------|------|
| 20 | `AbstractEmbeddingProvider` 抽象类 | — |
| 21 | `embed(texts) -> list[list[float]]` + `dimension: int` | — |

#### `embedding/openai_provider.py`

| # | 内容 | 验收 |
|---|------|------|
| 22 | `OpenAIEmbeddingProvider`，用 `openai.AsyncOpenAI` | — |
| 23 | 支持自定义 `base_url`（兼容 DeepSeek / 硅基流动） | 分别用 DeepSeek 和硅基流动 API 验证 |
| 24 | 默认模型 `text-embedding-3-small`（1536 维） | 调用返回 1536 维向量 |
| 25 | 批量调用 API，自动处理 > batch_size 的分批 | 100 条文本分批正确 |

#### `embedding/local_provider.py`

| # | 内容 | 验收 |
|---|------|------|
| 26 | `LocalEmbeddingProvider`，用 `sentence-transformers` | — |
| 27 | 默认模型 `BAAI/bge-small-zh-v1.5`（512 维） | 首次下载后缓存 |
| 28 | 自动 GPU 检测：`torch.cuda.is_available()` → 设备选择 | GPU 可用时推理速度明显快于 CPU |
| 29 | `max_seq_length` 处理：超长文本自动截断 | — |

### 向量索引（Day 3-5）

#### `index/embedding_index.py`

| # | 内容 | 验收 |
|---|------|------|
| 30 | numpy 本地模式：`np.ndarray` 存所有向量，cosine similarity 检索 | 1000 条检索 < 10ms |
| 31 | `index(record)`：从 record.embedding 取向量 → 追加到 matrix | 索引后 search 能找到 |
| 32 | `deindex(memory_id)`：从 matrix 移除对应行 | deindex 后搜不到 |

**Qdrant 远端模式（`pip install memoria[vector]`）：**

| # | 内容 | 验收 |
|---|------|------|
| 33 | `QdrantClient` 集成：创建 collection → upsert → search | — |
| 34 | 自动判断模式：`qdrant_client` 参数传了就用 Qdrant，否则用 numpy | 切换无缝 |
| 35 | Qdrant collection 按 layer 分：`memoria_{layer}` | 各层向量隔离 |

### 策略扩展（Day 5-7）

#### `policy/consolidation.py`

| # | 内容 | 验收 |
|---|------|------|
| 36 | 查询 L2 层 `created_at > consolidation_delay_hours` 且 `lifecycle != "consolidated"` 的记忆 | 查询效率可接受 |
| 37 | 按 `session_id + owner_id` 分组 | 分组正确 |
| 38 | 无 LLM 模式：取 importance 最高的 3 条 content 拼接为 summary | summary 不为空 |
| 39 | LLM 模式：调 OpenAI API 生成摘要 + 关键事实提取 | 摘要质量明显优于拼接 |
| 40 | 原始记忆 → `lifecycle = "consolidated"`，`consolidated_to` 指向新记忆 | — |
| 41 | 新记忆 → L3 层，`consolidated_from` 指向原始 memory_ids | — |

**LLM 摘要的 Prompt 设计：**
```
你是一个记忆整合助手。以下是同一会话/实体下的多条短期记忆，
请将它们合并为一条简洁的长期记忆摘要，并提取不超过 5 条关键事实。

短期记忆列表：
1. {content_1}
2. {content_2}
...

请返回 JSON：
{
  "summary": "整合后的摘要（100 字以内）",
  "key_facts": ["事实1", "事实2", ...],
  "suggested_importance": 0.7,
  "suggested_types": ["episodic", "semantic"]
}
```

#### `policy/retention.py`

| # | 内容 | 验收 |
|---|------|------|
| 42 | archive：超过 `archive_after_hours` 的记忆从原 store 移到 FileStore（L4） | 原 store 删除，FileStore 存在 |
| 43 | purge：超过 `purge_after_hours` 的档案物理删除 | 文件不存在了 |
| 44 | 全局容量控制：`max_total_records` 超限时按 strength 升序删除 | 超限后数量不超标 |
| 45 | 全局大小控制：`max_total_size_mb` 超限时按 strength 升序删除 | 超限后大小不超标 |

### 注意力与类型系统（Day 7-8）

#### Attention 机制落地

DESIGN.md 为 L0/L1 设计了注意力权重系统，需要在 v0.2.0 落地：

| # | 内容 | 验收 |
|---|------|------|
| 46 | `attention_weight` 动态更新：recall 命中或 update 时 +0.05（上限 1.0），定时衰减 ×0.95/小时 | 权重随使用变化 |
| 47 | `focus(memory_id)` 方法：手动将 attention_weight 置为 1.0，强制保留在工作记忆中 | 调用后权重=1.0 |
| 48 | `defocus(memory_id)` 方法：将 attention_weight 降至 0.1，触发降层检查 | 调用后可能触发 L1→L2 |
| 49 | DictStore 淘汰策略改为 `strength × attention_weight × recency_factor` | 淘汰最不相关记忆 |
| 49a | DictStore 新增 `max_size_bytes` 配置（默认 64KB），总 content_size_bytes 超限时触发淘汰，与 max_items 以先到为准 | 大小超限后自动淘汰 |

#### 记忆类型系统落地

DESIGN.md 定义了 8 种记忆类型，v0.2.0 需要在数据层面落地差异化：

| # | 内容 | 验收 |
|---|------|------|
| 50 | `MemoryRecord` 新增 `type_weights: dict[str, float]` 字段，记录记忆在每个类型上的强度 | 创建时默认各类型 1.0 |
| 51 | `MemoryRecord` 新增 `affective_valence: float | None` 和 `affective_arousal: float | None`，支持 affective 类型的效价/唤醒度 | 字段正确序列化 |
| 52 | `MemoryRecord.context` 扩展支持 `spatial_location: str | None`，用于 spatial 类型的路径/位置信息 | 检索时可过滤 |
| 53 | `store()` 时根据 `types` 自动设置对应字段默认值（如 affective → valence=0.0, arousal=0.5） | 自动填充生效 |
| 54 | `recall()` 支持按 `type_weight` 过滤：`min_type_weight=0.5` 只返回某类型上足够强的记忆 | 过滤正确 |

### 层间迁移机制（Day 8）

DESIGN.md 定义了 5 层之间的迁移规则，v0.2.0 需要落地核心迁移逻辑：

| # | 内容 | 验收 |
|---|------|------|
| 55 | L0 → L1：`SensoryMemoryStore.flush()` 批量提升到 L1 | flush 后 L1 可见 |
| 56 | L1 → L2：`attention_weight < 0.15` 且 `importance > 0.3` 的记忆自动降级 | maintenance 时自动迁移 |
| 57 | L2 → L1：`access_count > 5` 且 `strength > 0.7` 的热数据自动提升回 L1 | 频繁访问的记忆回到工作层 |
| 58 | L2 → L3：`ConsolidationPolicy` 触发整合时写入 L3（已有 #40-41） | 整合工作正常 |
| 59 | L3 → L4：`RetentionPolicy.archive` 将超时记忆移到 FileStore（已有 #42） | 归档工作正常 |

### 关系图（Day 8）

#### `graph/memory_graph.py`

| # | 内容 | 验收 |
|---|------|------|
| 60 | `add_edge(source, target, relation_type, bidirectional)` | 查询边存在 |
| 61 | `remove_edge(source, target, relation_type)` | 边不存在 |
| 62 | `get_neighbors(memory_id, relation_type, direction)` | 返回正确的邻居列表 |
| 63 | `traverse(start_id, relation_types, max_depth)` BFS | 正确遍历子图 |
| 64 | 可选持久化到 MySQL `memory_edges` 表 | 重启后图不丢失 |
| 65 | 三元组存储：`(主体, 关系类型, 客体, 强度)` 格式，支持 Design.md 定义的 relational 类型 | 三元组查询正确 |

### Manager 扩展（Day 8-10）

| # | 内容 | 验收 |
|---|------|------|
| 66 | 支持多 Store 配置（不同层用不同后端） | DictStore(working) + MySQLStore(long_term) 同时工作 |
| 67 | 支持多 Index 配置（不同层用不同索引） | keyword + temporal + embedding 三索引并行检索 |
| 67a | L3 类型路由：store/recall 时根据 types[0] 自动路由到 Qdrant（语义匹配型）或 MySQL（结构化查询型），recall 时跨后端并行检索后 RRF 融合 | semantic/episodic→Qdrant, procedural→MySQL, 跨后端 RRF 结果正确 |
| 68 | RRF 融合三路检索结果 | 融合后排名合理 |
| 69 | `focus(memory_id)` / `defocus(memory_id)` 方法 | attention_weight 正确变化 |
| 70 | `link()` 方法：将 source_id 和 target_id 的关系写入 MemoryGraph | — |
| 71 | `export()` / `import_memories()` 方法 | 导出 JSONL → 重新导入 → 数据一致 |
| 72 | `maintenance()` 扩展：依次执行 Decay → Consolidation → Retention → LayerMigration | 返回处理统计 |
| 73 | L2 滑动窗口：`max_records_per_session` 和 `max_age_hours` 配置，超窗口记忆标记 inactive | 窗口外的记忆不参与常规检索 |
| 73a | L4 手动查询接口：`query_archive(layers=["archive"], time_range, filters, limit)` 方法，支持按时间范围和过滤条件查询已归档记忆 | 能查到 L4 中的历史记忆 |
| 74 | recall 时 `access_count` 仅对最终选入 context 的记忆 +1（非所有命中结果） | 精准计数 |
| 75 | 自动维护：`enable_auto_maintenance=True` 时，定期触发 maintenance | 不阻塞正常 API 调用 |

### 检索分层模型 — 五管线（Day 9-10）

存储三维（Layer × Types × StorageForm）决定了记忆"存哪、怎么找"。检索五管线（参考/画像/技能/情绪/约束）决定记忆"取出来干什么"。recall() 返回的不再是扁平列表，而是 `MemoryContext` 结构化对象。

| # | 内容 | 验收 |
|---|------|------|
| 76 | `MemoryContext` 数据结构：包含 reference/profile/active_skills/emotional_state/constraints 五个字段 | 类型定义正确 |
| 77 | 参考信息管线：episodic/semantic/spatial → RRF 融合 → 格式化为 prompt 段落 | 同查询下相关记忆正确返回 |
| 78 | 用户画像管线：按 owner_id 聚合 L3 social → 编译 UserProfile（role, expertise, preferences） | 画像字段正确映射到 system prompt |
| 79 | 用户画像缓存：session 启动时加载到 L1，store(types=["social"]) 时增量更新 | 缓存命中率 > 99% |
| 80 | 技能激活管线：procedural → KW + condition 条件匹配 → 编译 Skill 对象（含 steps, parameters, success_rate） | 匹配条件准确，编译后可注册为 tool |
| 81 | 情绪状态管线：affective 最近 10 条 → 线性回归 valence/arousal 趋势 → EmotionalState | 趋势判断正确（improving/stable/deteriorating） |
| 82 | 约束条件管线：meta → prohibition/avoidance；relational → permission/notification | 硬约束可拦截，软约束注入 prompt |
| 83 | 约束条件缓存：session 启动时加载，store(types=["meta","relational"]) 时增量更新 | 缓存同步正确 |
| 84 | recall() 流程改造：查询解析 → 并行检索 → RRF → 后过滤 → 三维增强 → Types 分流 → 五管线 | 端到端流程正确 |
| 85 | 三维增强：lifecycle 状态影响排名（activated×1.1, decayed×0.9），consolidated 自动展开 from→to 链 | 增强后排序更合理 |
| 86 | `load_profile(owner_id)` 公开方法：加载/刷新用户画像 | session 启动可用 |
| 86a | 管线触发策略：参考信息每次 recall 触发；用户画像 session 启动时加载到 L1 缓存；技能激活每次 recall 触发；情绪状态每 5 轮或检测到情绪词时更新；约束条件 session 启动时加载缓存 | 各管线触发频率符合设计，缓存命中率可验证 |

### 测试 + 修边（Day 10-12）

| # | 内容 | 验收 |
|---|------|------|
| 87 | Redis 集成测试（需本地 Redis） | 通过 |
| 88 | Qdrant 集成测试（需本地 Qdrant） | 通过 |
| 89 | LLM 摘要测试（mock LLM） | 通过 |
| 90 | 多 Store 混合配置端到端测试 | 通过 |
| 91 | 层间迁移端到端测试（L0→L1→L2→L3→L4） | 各层流转正确 |
| 92 | 三索引融合检索准确率测试 | — |
| 93 | 注意力机制测试（focus/defocus/attention_weight 衰减） | — |
| 94 | 五管线端到端检索测试（MemoryContext 结构化输出验证） | 各管线输出格式正确 |
| 95 | 修边 + 修复 | 无已知 bug |

---

## 三、本阶段与前阶段的增量

| 模块 | v0.1.0 | v0.2.0 新增 |
|------|--------|------------|
| 存储 | DictStore, MySQLStore | **SensoryMemoryStore, RedisStore, PostgresStore, FileStore** |
| 索引 | KeywordIndex, TemporalIndex | **EmbeddingIndex (numpy + Qdrant)** |
| 策略 | DecayPolicy | **ConsolidationPolicy (含 LLM), RetentionPolicy** |
| 图 | — | **MemoryGraph (含三元组)** |
| 嵌入 | — | **OpenAIProvider, LocalProvider** |
| 类型系统 | 自由标签 list[str] | **type_weights, affective 字段, spatial 字段, 类型过滤** |
| 注意力 | 静态 attention_weight | **focus/defocus, 动态衰减, 淘汰公式增强** |
| 层间迁移 | 无 | **L0→L1 flush, L1↔L2 双向, L2→L3 整合, L3→L4 归档** |
| 检索分层 | 扁平列表返回 | **五管线（参考/画像/技能/情绪/约束），MemoryContext 结构化输出** |
| Manager API | store, recall, forget, remember, maintenance, stats | **focus, defocus, link, export, import, auto_maintenance, load_profile** |

---

## 四、验收标准

- [ ] 12 维度功能矩阵全部通过（见 PROJECT_MAP.md 5.2 对比表）
- [ ] 5 种存储后端都能正常切换（Dict / Sensory / MySQL / Redis / PostgreSQL / FileStore）
- [ ] 3 路检索融合（keyword + temporal + embedding）正常工作
- [ ] LLM 摘要生成的摘要质量可接受
- [ ] 衰减 + 整合 + 保留 + 层间迁移四个策略协作正常
- [ ] L0 flush → L1 可见，L1↔L2 热数据升降正常
- [ ] focus/defocus 注意力调整生效
- [ ] 8 种记忆类型有差异化字段和过滤支持
- [ ] Redis 和 Qdrant 的集成测试通过
- [ ] 零 LLM 模式和 LLM 模式都能正常工作
- [ ] 无外部依赖模式（仅 pip install memoria）和全依赖模式都能运行

---

## 五、相关文件

```
phase-0.2.0-full/
├── README.md            # 本文件
└── logs/
    └── progress-YYYY-MM-DD.md
```
