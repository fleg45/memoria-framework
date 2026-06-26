# Memoria 项目地图（开发者导航）

> 最后更新：2026-06-24
> 这份文档告诉你：每个目录/文件是干什么的、后续新增功能时应该改哪里。

---

## 一、目录总览

```
memoria/
├── __init__.py              # 公开 API 入口，决定对外暴露哪些类
├── record.py                # 核心数据结构：MemoryRecord
├── config.py                # 配置系统：所有组件的 Config 类
├── db_config.py             # MySQL 连接配置（环境变量驱动，单一来源）
├── manager.py               # 统一入口：MemoriaManager（协调所有引擎）
│
├── store/                   # 存储引擎 —— 记忆"存在哪里"
│   ├── base.py              #   AbstractMemoryStore 抽象接口
│   ├── dict_store.py        #   纯内存存储（L0/L1 层默认）
│   ├── sensory_store.py     #   感官记忆专用存储（L0 deque 缓冲）
│   ├── mysql_store.py        #   MySQL 存储（L2/L3 层默认）
│   ├── redis_store.py       #   Redis 存储（分布式场景）
│   ├── postgres_store.py    #   PostgreSQL 存储（大规模场景）
│   ├── file_store.py        #   文件追加存储（L4 档案层默认）
│   ├── s3_store.py          #   S3/MinIO 对象存储（L4 云端档案）
│   └── parquet_store.py     #   Parquet 列存（L4 分析场景）
│
├── index/                   # 检索引擎 —— 记忆"怎么找"
│   ├── base.py              #   AbstractMemoryIndex 抽象接口
│   ├── keyword_index.py     #   关键词索引（jieba 分词 + BM25 排序）
│   ├── temporal_index.py    #   时序索引（按时间范围查询）
│   └── embedding_index.py   #   向量索引（numpy 本地 / Qdrant 远程）
│
├── policy/                  # 策略引擎 —— 记忆"怎么演化"
│   ├── base.py              #   AbstractMemoryPolicy 抽象接口
│   ├── decay.py             #   衰减策略（半衰期公式 + 回忆增强 + 干扰衰减）
│   ├── consolidation.py     #   整合策略（短期→长期，可选 LLM 摘要）
│   └── retention.py         #   保留策略（归档 + 清除）
│
├── graph/                   # 关系图 —— 记忆"之间怎么关联"
│   └── memory_graph.py      #   有向图：记忆→关系类型→记忆
│
├── embedding/               # 嵌入提供者 —— 文本"怎么向量化"
│   ├── base.py              #   AbstractEmbeddingProvider 抽象接口
│   ├── openai_provider.py   #   OpenAI 兼容 API（含 DeepSeek/硅基流动）
│   └── local_provider.py    #   本地 sentence-transformers 模型
│
└── utils/                   # 工具函数
    ├── hashing.py           #   SHA256 内容哈希（去重用）
    └── serialization.py     #   JSON 序列化/反序列化辅助
```

---

## 二、每个文件的职责

### 2.1 根目录文件

| 文件 | 职责 | 何时改 |
|------|------|--------|
| `pyproject.toml` | 项目元数据、依赖声明、构建配置 | 新增依赖包时改 `dependencies` 和 `[optional-dependencies]` |
| `README.md` | 项目介绍、快速开始、安装方式 | 功能有重大变化时更新 |
| `DESIGN.md` | 完整架构设计文档（理论层） | 架构设计有根本性变化时更新 |
| `PROJECT_MAP.md` | 本文件 —— 开发者导航 | 新增/删除文件时更新 |

### 2.2 memoria/__init__.py

**职责**：包的公开入口。决定 `from memoria import X` 能导入什么。

**何时改**：新增了顶层类需要暴露给用户时，在这里加 import 和 `__all__` 条目。

### 2.3 memoria/record.py

**职责**：定义 `MemoryRecord` 数据结构。这是整个系统唯一的数据载体，所有引擎都读写这个结构。

**字段分组**：
- 标识：`memory_id`, `session_id`
- 三维分类：`layer`, `types`, `storage_form`（内存/SQL/向量/文件）
- 内容：`content`, `content_hash`, `content_size_bytes`, `summary`
- 强度：`importance`, `strength`, `half_life_hours`, `attention_weight`
- 时间：`event_time`, `created_at`, `updated_at`, `last_accessed_at`, `access_count`
- 归属：`owner_id`, `source`, `tags`, `context`
- 关系：`related_memories`, `consolidated_from`, `consolidated_to`
- 嵌入：`embedding`, `embedding_model`
- 元数据：`metadata`, `version`

**何时改**：需要新增记忆字段时。

### 2.4 memoria/config.py

**职责**：定义所有组件的配置类。每个引擎、每个后端、每个策略的配置参数都在这里。
MySQL 连接默认值从 `db_config.py` 读取。

**包含的 Config 类**：
- 存储：`DictStoreConfig`, `MySQLStoreConfig`, `RedisStoreConfig`, `FileStoreConfig`
- 索引：`KeywordIndexConfig`, `TemporalIndexConfig`, `EmbeddingIndexConfig`
- 策略：`DecayPolicyConfig`, `ConsolidationPolicyConfig`, `RetentionPolicyConfig`
- 嵌入：`EmbeddingConfig`
- 总配置：`MemoriaConfig`（聚合以上所有）

**何时改**：新增组件需要新参数时；现有组件需要更多可调参数时。

### 2.4b memoria/db_config.py

**职责**：MySQL 连接配置的单一来源。通过环境变量读取，避免密码散落在多处。

**环境变量**：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MEMORIA_MYSQL_HOST` | localhost | 主机地址 |
| `MEMORIA_MYSQL_PORT` | 3306 | 端口 |
| `MEMORIA_MYSQL_USER` | root | 用户名 |
| `MEMORIA_MYSQL_PASSWORD` | (空) | 密码 |
| `MEMORIA_MYSQL_DATABASE` | memoria | 生产数据库名 |
| `MEMORIA_MYSQL_TEST_DATABASE` | memoria_test | 测试数据库名 |
| `MEMORIA_MYSQL_POOL_MIN` | 2 | 连接池最小值 |
| `MEMORIA_MYSQL_POOL_MAX` | 10 | 连接池最大值 |

**何时改**：MySQL 连接参数变更时只需修改环境变量，不碰代码。

### 2.5 memoria/manager.py

**职责**：`MemoriaManager` 是用户唯一需要交互的类。它持有所有 Store/Index/Policy/Graph/Embedding 实例，协调它们完成 `store()` / `recall()` / `forget()` / `maintenance()` 等操作。

**recall() 的检索分层**：不再返回扁平列表，而是返回 `MemoryContext` 结构化对象，记忆按类型分流进入五条消费管线：
- 参考信息（episodic/semantic/spatial）→ prompt context
- 用户画像（social）→ system prompt 调整
- 技能激活（procedural）→ 可执行工具
- 情绪状态（affective）→ 回答策略
- 约束条件（meta/relational）→ 行为护栏

**何时改**：
- 新增顶层 API 方法时
- 修改 store/recall/maintenance 的协调逻辑时
- 修改融合检索（RRF）的权重策略时
- 修改管线路由逻辑时

---

### 2.6 store/（存储层）

#### store/__init__.py
导出所有 Store 类。

#### store/base.py — `AbstractMemoryStore`

所有存储后端必须实现的方法：

```python
initialize()                     # 初始化（建表/建连接）
close()                          # 关闭释放资源
insert(record) -> str            # 插入，返回 memory_id，幂等
insert_batch(records) -> list[str]
update(record) -> bool           # 更新（乐观锁，version 不匹配返回 False）
get(memory_id) -> MemoryRecord | None
get_batch(memory_ids) -> list[MemoryRecord]
delete(memory_id) -> bool
delete_batch(memory_ids) -> int
count(filters) -> int
size_bytes() -> int
list_all(limit, offset, filters) -> list[MemoryRecord]  # maintenance 用
```

#### store/dict_store.py — `DictStore`
- 适用层：L0（感官记忆）、L1（工作记忆）
- 内部：`OrderedDict[str, MemoryRecord]` + `asyncio.Lock`
- TTL 通过惰性检查 `created_at + ttl_seconds` 实现
- 超容量时按 `strength × attention_weight × recency_factor` 淘汰

#### store/sensory_store.py — `SensoryMemoryStore`
- 适用层：L0（感官记忆）
- 内部：`collections.deque`，仅支持右侧追加、左侧自动丢弃
- 超容量自动 popleft，触发 `on_discard` 回调
- `flush()` 批量提升到 L1
- 容量默认 50 条，TTL 默认 30 秒

#### store/mysql_store.py — `MySQLStore`
- 适用层：L2（短期记忆）、L3（长期记忆）
- 默认后端，aiomysql + 连接池
- 连接参数从 `db_config.py` 读取（环境变量驱动）
- 关键设计：InnoDB 引擎、原生 JSON 列、content_hash 唯一索引（幂等）

#### store/redis_store.py — `RedisStore`
- 适用层：L1（工作记忆）、L2（短期记忆）
- 依赖：`pip install memoria[redis]`
- 关键设计：Hash 存记忆、Sorted Set 做时间索引、原生 TTL

#### store/postgres_store.py — `PostgresStore`
- 适用层：L2（短期记忆）、L3（长期记忆）
- 依赖：`pip install memoria[postgres]`
- JSONB 列 + GIN 索引，连接池管理

#### store/file_store.py — `FileStore`
- 适用层：L4（档案记忆）
- 内部：JSONL 文件按 `{base_dir}/{layer}/YYYY/MM/DD.jsonl` 组织
- 只追加不修改，适合审计和训练数据导出

#### store/s3_store.py — `S3Store`
- 适用层：L4（云端档案）
- 依赖：`pip install memoria[s3]`
- 对象存储按时间分区，支持 STANDARD → GLACIER 自动转换

#### store/parquet_store.py — `ParquetStore`
- 适用层：L4（分析档案）
- 依赖：`pip install memoria[parquet]`
- 列存压缩（snappy/gzip），支持 DuckDB/ClickHouse 外部查询

---

### 2.7 index/（检索层）

#### index/__init__.py
导出所有 Index 类。

#### index/base.py — `AbstractMemoryIndex`

所有检索引擎必须实现的方法：

```python
index(record)                                      # 将记忆加入索引
deindex(memory_id)                                 # 从索引移除
search(query, filters, limit, offset) -> [(memory_id, score)]
clear()                                            # 清空索引
```

#### index/keyword_index.py — `KeywordIndex`
- 默认索引，零外部依赖
- jieba 中文分词 + 简单空格英文分词
- 倒排索引 + BM25 排序（k1=1.5, b=0.75）
- 对 `content`（转字符串）、`summary`、`tags` 建索引

#### index/temporal_index.py — `TemporalIndex`
- 内部用 `bisect` 维护排序列表
- 支持时间范围查询、按 recency 排序
- 零外部依赖

#### index/embedding_index.py — `EmbeddingIndex`
- 依赖 embedding provider 提供向量
- 小规模（<10000 条）：numpy brute-force cosine similarity
- 大规模：Qdrant 后端（`pip install memoria[vector]`）

---

### 2.8 policy/（策略层）

#### policy/__init__.py
导出所有 Policy 类。

#### policy/base.py — `AbstractMemoryPolicy`

所有策略必须实现的方法：

```python
evaluate(record, store, index_manager) -> MemoryRecord
evaluate_batch(records, store, index_manager) -> list[MemoryRecord]
```

#### policy/decay.py — `DecayPolicy`
- 半衰期公式：`strength = importance × 2^(-age/half_life) + recall_bonus - interference_penalty`
- 惰性评估：不在后台线程定时跑，而是在检索或 maintenance 时计算
- 当 strength < forget_threshold → lifecycle = "forgotten"

#### policy/consolidation.py — `ConsolidationPolicy`
- 将 L2 中停留超过阈值的多条短期记忆合并为一条 L3 长期记忆
- 按 `session_id + owner_id` 分组
- LLM 摘要功能（需 `pip install memoria[llm]`）：调用 LLM 生成摘要
- 不用 LLM 时：取 importance 最高的几条 content 拼接

#### policy/retention.py — `RetentionPolicy`
- archive：超过时间的记忆从活跃层移到 L4 档案
- purge：超过时间的档案物理删除
- 全局容量控制：超限时按 strength 升序删除

---

### 2.9 graph/（关系图）

#### graph/memory_graph.py — `MemoryGraph`
- 有向边：`(source_id) --[relation_type]--> (target_id)`
- 方法：`add_edge`, `remove_edge`, `get_neighbors`, `traverse`（BFS）

---

### 2.10 embedding/（嵌入提供者）

#### embedding/__init__.py
导出所有 EmbeddingProvider 类。

#### embedding/base.py — `AbstractEmbeddingProvider`

```python
embed(texts: list[str]) -> list[list[float]]  # 批量向量化
dimension: int                                  # 向量维度
```

#### embedding/openai_provider.py — `OpenAIEmbeddingProvider`
- 用 `openai.AsyncOpenAI`，兼容任何 OpenAI 格式 API
- 默认模型：`text-embedding-3-small`（1536 维）
- 可通过 `base_url` 切换到 DeepSeek / 硅基流动等

#### embedding/local_provider.py — `LocalEmbeddingProvider`
- 用 `sentence-transformers` 本地加载模型
- 默认模型：`BAAI/bge-small-zh-v1.5`（512 维，中文友好）
- 自动检测 GPU

---

### 2.11 utils/（工具函数）

#### utils/hashing.py
- `hash_content(content) -> str`：SHA256 哈希，用于去重

#### utils/serialization.py
- `serialize_record(record) -> dict`
- `deserialize_record(data: dict) -> MemoryRecord`

---

## 三、新增功能指南

### 场景 A：新增一个存储后端（如 MongoDB）

1. 在 `store/` 下新建 `mongo_store.py`
2. 继承 `store/base.py` 的 `AbstractMemoryStore`，实现全部方法
3. 在 `config.py` 新增 `MongoStoreConfig`
4. 在 `store/__init__.py` 导出新类
5. 在 `pyproject.toml` 的 `[optional-dependencies]` 加 `mongo` 组
6. 在 `manager.py` 的 `_build_store()` 方法中增加 `MongoStoreConfig` 分支

### 场景 B：新增一种检索索引（如全文检索）

1. 在 `index/` 下新建 `fulltext_index.py`
2. 继承 `index/base.py` 的 `AbstractMemoryIndex`，实现全部方法
3. 在 `config.py` 新增 `FulltextIndexConfig`
4. 在 `index/__init__.py` 导出新类
5. 在 `manager.py` 的 `_build_indexes()` 和 `recall()` 融合检索中增加新索引

### 场景 C：新增一种策略（如重要性自动评估）

1. 在 `policy/` 下新建 `auto_importance.py`
2. 继承 `policy/base.py` 的 `AbstractMemoryPolicy`，实现 `evaluate()`
3. 在 `config.py` 新增 `AutoImportanceConfig`
4. 在 `policy/__init__.py` 导出新类
5. 在 `manager.py` 的 `_build_policies()` 和 `maintenance()` 中增加新策略

### 场景 D：新增一种嵌入提供者（如 HuggingFace TEI）

1. 在 `embedding/` 下新建 `tei_provider.py`
2. 继承 `embedding/base.py` 的 `AbstractEmbeddingProvider`
3. 在 `config.py` 的 `EmbeddingConfig` 中增加 `provider="tei"` 选项
4. 在 `embedding/__init__.py` 导出新类
5. 在 `manager.py` 的 `_build_embedding()` 中增加 TEI 分支

### 场景 E：启用 LLM 摘要

确保已安装 `pip install memoria[llm]`，然后在配置中启用：

```python
MemoriaConfig(
    policies={
        "consolidation": ConsolidationPolicyConfig(
            use_llm_for_summary=True,
            llm_model="deepseek-chat",
            llm_base_url="https://api.deepseek.com/v1",
            llm_api_key="sk-xxx",
        ),
    }
)
```

### 场景 F：启用向量检索

**本地模式（小规模 <10000 条）**：
```python
MemoriaConfig(
    embedding=EmbeddingConfig(provider="local"),
    indexes={"long_term": ["keyword", "temporal", "embedding"]},
)
```

**Qdrant 模式（大规模）**：
```python
# 需要 pip install memoria[vector]
MemoriaConfig(
    embedding=EmbeddingConfig(provider="openai"),
    indexes={"long_term": ["keyword", "temporal", "embedding"]},
)
```

### 场景 G：启用 Redis 分布式存储

```python
MemoriaConfig(
    stores={
        "working": RedisStoreConfig(url="redis://localhost:6379", ttl_seconds=1800),
        "long_term": MySQLStoreConfig(host="localhost", port=3306, database="memoria"),
    }
)
```

---

## 四、实施顺序

代码文件按依赖关系从底层到上层：

```
第 1 批（无依赖）：
  utils/hashing.py
  utils/serialization.py
  record.py
  db_config.py

第 2 批（依赖 record + utils + db_config）：
  config.py

第 3 批（依赖 record + config）：
  store/base.py -> store/dict_store.py -> store/mysql_store.py
                 -> store/redis_store.py -> store/file_store.py
  embedding/base.py -> embedding/openai_provider.py -> embedding/local_provider.py

第 4 批（依赖 store + embedding）：
  index/base.py -> index/keyword_index.py -> index/temporal_index.py
                -> index/embedding_index.py

第 5 批（依赖 store + index）：
  policy/base.py -> policy/decay.py -> policy/consolidation.py -> policy/retention.py

第 6 批（独立模块）：
  graph/memory_graph.py

第 7 批（依赖所有以上）：
  manager.py
  memoria/__init__.py（更新导出列表）

第 8 批（验证）：
  tests/*
  examples/*
```

---

## 五、市场竞争分析（2026 年 6 月 · 更新于 6/24）

> 2026 年 AI Agent 记忆框架赛道已从年初的 5-6 个项目暴增至 20+。以下按体量和定位分三层梳理。

### 5.1 完整竞品版图

#### 第一梯队：万星以上（10 个）

| 项目 | Stars | 融资/背景 | 核心定位 | LongMemEval | 许可 |
|------|:-----:|------|----------|:---:|------|
| **Mem0** | ~48K | $24M YC, AWS 合作伙伴 | 通用记忆层，云端优先，21+ 框架集成，SOC2/HIPAA | 94.8% (新算法) | Apache 2.0 |
| **MemPalace** | ~43K | 2026.4 病毒式增长 | 全量原文存储不摘要，ChromaDB 语义检索，`store everything, find it later` | **96.6%** | 开源 |
| **Zep / Graphiti** | ~24K | — | 双时态知识图谱，事实带有效期窗口，时间推理最强 | 63.8% | 开源 |
| **SuperMemory** | ~22K | — | 记忆+RAG+用户画像一体平台，侧重编码 Agent | 81.6% | 闭源核心 |
| **OpenViking** | ~22K | 字节跳动/火山引擎 | 文件系统式分层记忆，L0/L1/L2 按需加载 | — | 开源 |
| **Letta (MemGPT)** | ~21K | UC Berkeley 学术背景 | OS 风格三层记忆(核心/归档/回)，自我编辑，完整 Agent 运行时 | — | Apache 2.0 |
| **GBrain** | ~14K | YC CEO | Markdown-native，git 做数据源，文件即记忆 | — | MIT |
| **memU** | ~13.8K | NevaMind-AI | 结构化存储 + 意图捕获 | — | 开源 |
| **Hindsight** | ~13K | Vectorize.io | 4 路并行检索(semantic+BM25+graph+temporal) + cross-encoder 重排 | **94.6%** | MIT |
| **Cognee** | ~12K | — | 30+ 连接器多模态摄取 → KG + Vector，本地优先 | — | 开源核心 |

#### 第二梯队：专业化选手（5 个）

| 项目 | Stars | 差异化 | 适用场景 |
|------|:-----:|------|------|
| **AgentMemory** | ~9.4K | BM25+Vector+Graph 混合，零外部依赖 | 通用 Agent，本地部署 |
| **code-review-graph** | ~7.3K | Tree-sitter + GraphRAG，专做代码库知识图谱 | 代码库问答、Code Review |
| **AtomicMemory** | 新 | AUDN-SC 变异模型(Add/Update/Delete/Supersede/Clarify)，BEAM-1M 领先 | 长文档记忆，成本敏感 |
| **LangMem** | ~1.3K | LangChain 官方，episodic+semantic+procedural 三记忆类型 | LangChain/LangGraph 生态 |
| **engram** | ~2.4K | Go 编写，SQLite+FTS5，单二进制零依赖 | 嵌入式场景，非 Python 栈 |

#### 第三梯队：新兴/特定场景（8 个）

| 项目 | 特色 |
|------|------|
| **MindForge** | 12 种记忆类型，sqlite-vec 本地向量，概念图+扩散激活 |
| **memg-core** | YAML schema 定义记忆结构，Qdrant+Kuzu 图库，100% 本地 |
| **MemForest** | 认知分层：消息→会话→长期，自动遗忘机制，asyncio 优先 |
| **MemoRizz** | MongoDB Atlas，多 Agent 黑板模式，内置 persona 系统 |
| **memory-agent** | LangGraph 专用，Redis(短期)+Qdrant(长期) 双层 |
| **Cuba-Memorys** | Rust 核心，神经科学驱动(FSRS-6 间隔重复 + Hebbian 可塑性)，MCP 协议 |
| **CogniCoreAI** | 行为模拟系统，部署前可测试 Agent 推理 |
| **YourMemory** | Ebbinghaus 遗忘曲线衰减，最小化设计 |

### 5.2 LongMemEval 基准测试格局

LongMemEval 是当前 Agent 记忆的事实标准 benchmark（500 问题，6 种类型，~500 轮对话/实例）：

| 系统 | R@5 | 方案 | LLM 调用 |
|------|:---:|------|:---:|
| **MemPalace** (raw mode) | **96.6%** | 全量原文 + ChromaDB 语义检索 | 0 (检索) |
| **Hindsight** | **94.6%** | 4 路并行 + cross-encoder 重排 | 0 |
| **Mem0** (新算法, 2026.4) | **94.8%** | Vector + Graph RRF | 多次/add |
| **Awareness Memory** | **95.6%** | BM25 + Embedding RRF | 0 |
| **agentmemory** | **95.2%** | BM25 + Vector hybrid | 0 |
| agentmemory (BM25-only) | 86.2% | 纯 BM25 | 0 |
| **SuperMemory** | 81.6% | Memory + RAG 混合 | — |
| GPT-4o (full context) | 60.6% | 无记忆系统，全上下文注入 | 1 |
| Zep / Graphiti | 63.8% | 时态知识图谱 | 0 (检索) |
| Mem0 (旧算法) | 49.0% | Vector + Graph RRF | 多次/add |
| **Memoria (当前)** | **74.29%** | BM25 + LLM rerank (DeepSeek-chat) | 500 |
| Memoria (BM25-only, 无 rerank) | 46.27% | 纯 BM25 + entity boost | 0 |

> ⚠️ **注意**: Mem0 94.8% 和 MemPalace 96.6% 为官方自报，独立复现待验证。Hindsight 94.6% 和 agentmemory 95.2% 有社区复现确认。

### 5.3 架构流派分析

2026 年的 20+ 个项目按核心架构可归为 6 个流派：

| 流派 | 代表项目 | 核心理念 | 优势 | 劣势 |
|------|------|------|------|------|
| **混合检索派** | Mem0, Hindsight, AgentMemory | BM25 + Vector + Graph → RRF 融合 | 成熟稳定，benchmark 验证充分 | 同质化严重，差异化靠调参 |
| **全量存储派** | MemPalace | 不做摘要/衰减，全部原文存，靠语义检索找 | 信息零损失，实现简单 | 存储成本高，无遗忘机制 |
| **知识图谱派** | Zep/Graphiti, Cognee | 事实提取→实体关系→时态图谱 | 时间推理强，可解释 | 构建成本高，需要 LLM |
| **OS 模拟派** | Letta (MemGPT) | Agent 自己管理自己的记忆，像 OS 管理内存 | 自主决策，学术基础扎实 | 绑定运行时，不可插拔 |
| **文件系统派** | GBrain, OpenViking | 记忆即文件，git/文件系统原生分层 | 工具链成熟，可审计 | 检索能力弱 |
| **认知模拟派** | MemForest, Cuba-Memorys | 模拟人脑遗忘曲线/间隔重复 | 理论优雅，自动淘汰 | 工程化程度低 |

**Memoria 不属于上述任何一派**，而是试图融合它们：混合检索（BM25+向量+时序）+ 全量存储（L4 档案层）+ 知识图谱（MemoryGraph）+ 认知模拟（半衰期衰减）+ 五管线分层消费。代价是实现复杂度更高。

### 5.4 各维度逐项对比（12 维度）

| 能力 | Mem0 | Hindsight | Zep | Letta | MemPalace | Cognee | AgentMemory | **Memoria** |
|------|------|------|------|------|------|------|------|-------------|
| 记忆分层 | 无 | 无 | 无 | 3 层 | 无(全量) | 无 | 无 | **5 层 (L0-L4)** |
| 衰减/遗忘 | 无 | 无 | 时态窗口 | 有 | 无 | 无 | 无 | **半衰期+回忆增强+干扰衰减** |
| LLM 成本 | 每 add 多次 | 零(检索) | 零(检索) | 中等 | 零(检索) | 摄取时调 LLM | 零(检索) | **零(默认)，LLM 仅可选** |
| 框架绑定 | 独立 | 独立 | 独立 | 绑定 Letta 运行时 | 独立 | 独立 | 独立 | **独立** |
| 零依赖启动 | 需云服务 | 嵌入式 PG | 需 LLM 摄取 | 需 LLM | ChromaDB | 多种 DB | 零 | **MySQL+jieba 直接跑** |
| 向量检索 | 云端默认 | 内置 pgvector | 内置 | 有 | ChromaDB | LanceDB | 有 | **numpy 本地/Qdrant 远端** |
| 策略可插拔 | 无 | 无 | 无 | 无 | 无 | 无 | 无 | **全部可替换** |
| 中文支持 | 一般 | 一般 | 无 | 无 | 一般 | 无 | 一般 | **jieba+BGE 中文模型** |
| 记忆类型 | 3 种 | 无明确分类 | 事实型 | 2 种 | 无 | 实体型 | 无明确分类 | **8 种可扩展标记** |
| 分层检索管线 | 无(打平入 prompt) | 无 | 无 | 无 | 无 | 无 | 无 | **5 管线(参考/画像/技能/情绪/约束)** |
| 关系图 | 企业版($249/月) | 内置 entity graph | 时态 KG | 无 | 无 | 内置 KG | 内置 | **内置 (MIT)** |
| 许可 | Apache 2.0 | MIT | 开源 | Apache 2.0 | 开源 | 开源核心 | MIT | **MIT** |

### 5.5 各流派代表竞品深度分析

#### Mem0 — 最需要关注的对手

- **优势**: 48K stars 的生态位很难撼动；$24M 融资保证长期迭代；AWS Strands Agent SDK 独家记忆供应商；SOC2/HIPAA 合规
- **劣势**: 每次 `add()` 触发 3-5 次 LLM 调用，成本被广泛吐槽；图记忆功能锁在 $249/月 Pro 墙后；旧算法 LongMemEval 仅 49%，新算法 94.8% 尚未被独立验证；中文支持薄弱
- **对 Memoria 的启示**: 不要正面竞争。Mem0 的用户是愿意为便利付费的团队。Memoria 的目标用户是不想被成本捆绑、需要本地部署、中文场景的开发者

#### MemPalace — 2026 年最大的行业冲击

- **2026.4 上线**，5 天内 36K stars，创记忆框架增长纪录
- **核心理念**: 不摘要、不衰减、不遗忘。全部原文存入 ChromaDB，检索时用语义搜索找到原文。主张"存储便宜，信息损失昂贵"
- **96.6% LongMemEval** 是目前最高自报分，但 AAAK 压缩声明已被社区在 48 小时内证伪
- **对 Memoria 的启示**: "不遗忘"路线在 benchmark 上极其有效，但生产环境中的存储成本和检索延迟是真实问题。Memoria 的衰减机制需要证明在实际场景中比"全量存储"更实用

#### Hindsight — 技术实力最强的独立项目

- **94.6% LongMemEval**（社区复现确认），BEAM-10M 64.1%（断层领先）
- **4 路并行检索**: semantic + BM25 + entity graph traversal + temporal reasoning，经 cross-encoder 重排
- **MIT 许可**，嵌入式 PostgreSQL（单依赖），Python/TS/Go 三语言 SDK，MCP 原生支持
- **对 Memoria 的启示**: 在检索架构上最值得参考的项目。4 路并行 + cross-encoder 的模式与 Memoria 的多索引 RRF 融合思路一致，但 Hindsight 胜在执行成熟度

#### Zep / Graphiti — 时间推理的标杆

- 双时态知识图谱：每条事实存储 `valid_from` 和 `valid_until`
- LongMemEval 仅 63.8%，但对 temporal-reasoning 子类效果可能远超此数
- **对 Memoria 的启示**: Memoria 的 TemporalIndex 目前是粗粒度时间范围过滤，要追上 Zep 的时间推理能力需要增强到事实级别的时态标记

#### Cognee — 数据摄取最完整

- 30+ 连接器(PDF/Slack/Notion/Google Drive/图片/音频)，Pipeline: 摄取→提取实体→消解关系→写 KG+Vector
- **对 Memoria 的启示**: 互补而非竞争。Memoria 可以做 Cognee 的下游——Cognee 构建的知识图谱对接 Memoria 的检索分层管线

### 5.6 核心发现

**1. 赛道确实拥挤，但同质化严重。** 20+ 个项目中至少 15 个是 "Vector + BM25 + RRF" 的变体。真正有独特架构主张的只有 5-6 个（MemPalace 全量存储、Zep 时态 KG、Letta OS 模型、Cognee 多模态管道、Memoria 五管线分层）。差异化在变难，但做成了壁垒也更高。

**2. Benchmark 话语权在快速集中。** LongMemEval 95%+ 的前排全是英文场景。中文 benchmark 目前是**完全空白**的状态——这是 Memoria 的窗口。

**3. "零 LLM 成本"正在成为新共识。** MemPalace 和 Hindsight 在检索阶段都不调 LLM，分别达到 96.6% 和 94.6%。Memoria 的零 LLM 默认模式不再是独有卖点，需要升级为 **"零 LLM 也能做好中文"** 才能保持差异化。

**4. 记忆类型分流（而非打平入 prompt）只有 Memoria 在做。** 竞品全是扁平检索→塞 prompt 模式。五管线将不同类型记忆路由到不同消费者（参考→prompt、画像→system prompt、技能→tools、情绪→策略、约束→护栏），这个架构设计在 20+ 个竞品中独一无二。

### 5.7 更新后的 Memoria 差异化定位

搜索发现 20+ 个竞品后，原有 4 条差异化需要重新评估：

| 原定位 | 状态 | 说明 |
|------|:---:|------|
| "零 LLM 成本默认模式" | ⚠️ 削弱 | MemPalace/Hindsight/agentmemory 也做到零 LLM 检索且 bench 更高。需升级为 **"零 LLM + 中文最优"** |
| "中文优先" | ✅ 强化 | 20+ 个竞品全部英文优先。中文 benchmark 完全空白，先发优势窗口仍然打开 |
| "完全可插拔" | ✅ 保持 | 仍只有 Memoria 从底层设计就把 Store/Index/Policy 全部抽象为可替换接口 |
| "五管线分层消费" | ✅ **新壁垒** | 确认所有竞品都是扁平检索→prompt。五管线是 Memoria 独有的架构主张 |

**新增差异化点：**
- **记忆衰减/遗忘机制**: 20+ 个竞品中只有 Letta 和 MemForest 有类似机制，且都不如 Memoria 的半衰期公式成熟
- **L0 感官记忆**: 流式 LLM 输出的 token 缓冲层，所有竞品都没有这个设计
- **MIT 许可 + 中文文档**: 针对国内开发者的一站式友好度

**修正后的定位**: "**唯一做分层消费的中文 Agent 记忆框架 —— 零 LLM 起步，5 层衰减，5 管线结构化输出，完全可插拔。**"

### 5.8 热度可行性评估（更新）

**有利因素：**

1. **时机正确 + 中文空白叠加**。2026 年记忆层被确认为独立基础设施，但 20+ 个竞品全部英文优先。中文 Agent 生态的记忆方案空缺是真实的蓝海。

2. **五管线是真正的 moat。** 扁平检索→prompt 的范式已被 MemPalace 做到极致（96.6%），但记忆的消费方式（参考/画像/技能/情绪/约束）差异化是所有人都没做的维度。

3. **零成本路径仍有说服力。** 虽然不再是独有，但结合中文优化后，"零成本做中文 Agent 记忆"仍是有效卖点。

4. **MIT 许可在 20+ 竞品中仍是少数。** Mem0 Apache 2.0、Letta Apache 2.0、Cognee 开源核心——MIT 的商用友好度对国内企业有吸引力。

**不利因素：**

1. **先发劣势加剧。** Mem0 48K stars + $24M + AWS 独家合作，MemPalace 43K stars 病毒式增长。后来者需要在极短时间内证明价值。

2. **Benchmark 差距明显。** 当前 74.29% vs 竞品 94-96%。需要在 v0.3.0 完成前启用 embedding 混合检索弥合差距。

3. **工程成熟度差距。** 竞品有 SOC2/HIPAA、多语言 SDK、MCP 协议支持、30+ 连接器。Memoria 目前只有 Python + LangChain/LangGraph 适配器。

4. **单人项目印象未变。** GitHub Organization 迁移是打破这个印象的必要步骤。

**结论：窗口仍在但收窄。** 竞品数量的激增反而凸显了同质化——真正在"如何消费记忆"这个维度上做文章的只有 Memoria。当前的核心任务是：(1) 把 benchmark 做到 85%+ 以建立基本可信度，(2) 尽快公开发布并占据"中文 Agent 记忆"的 SEO/心智入口，(3) 用五管线 demo 展示"记忆不只塞 prompt"的体验差异。

---

## 六、按版本的技术含量与竞争能力

### v0.1.0 — "能跑"（MVP，约 1000 行）

**包含：** MemoryRecord + DictStore + MySQLStore + KeywordIndex + TemporalIndex + DecayPolicy + MemoriaManager 基础 API

**技术含量：★★☆☆☆**

此时的核心竞争力是 **架构设计，不是功能**。5 层模型 + 三维分类（Layer×Types×StorageForm）+ 可插拔引擎 + 五管线检索这些概念已经在代码层面落地了
- 存储只有 MySQL 和内存（竞品都有）
- 检索只有关键词和时序（竞品都有）
- 衰减只有半衰期（Letta 和 MemoryOS 也有）
- 没有向量、没有 LLM 摘要、没有分布式

**热度预期：低。** 这是给内部用的阶段，不适合对外宣传。但如果架构做得好（抽象接口清晰、扩展方便），可以为后续版本打下基础。

**建议动作：** 不对外发布。完成代码后，开始在个人项目（games-deploy）中吃自己的 dogfood。

### v0.2.0 — "完整"（全功能版本）

**新增：** RedisStore + FileStore + EmbeddingIndex（numpy 本地 + Qdrant 远端）+ OpenAIEmbedding + LocalEmbedding + ConsolidationPolicy（含 LLM 摘要）+ RetentionPolicy + MemoryGraph + **五管线检索分层（参考/画像/技能/情绪/约束）**

**技术含量：★★★★☆**

此时 Memoria 在功能广度上已经不输 Mem0：

| 能力 | Mem0 | Memoria v0.2.0 |
|------|------|----------------|
| 多后端存储 | 19 种向量库 | 4 种存储 + 2 种向量 |
| 混合检索 | BM25 + 向量 + 实体 | BM25 + 时序 + 向量 + RRF 融合 + **五管线分流** |
| 衰减/遗忘 | 无 | 半衰期 + 干扰衰减 + 遗忘 |
| LLM 摘要 | 每次 add 调 LLM | 仅在 consolidation 时可选调 LLM |
| 关系图 | 企业版 | 内置 |
| 嵌入 | 云端 | 本地 + 云端可选 |
| 中文 | 一般 | jieba + bge 中文模型 |

差异化亮点在这个版本变得具体可见。

**热度预期：中。** 如果此时配上：
- 一篇高质量的技术博客（"我为什么重新发明了记忆框架"）
- 中文版 README
- 在 V2EX / Reddit / Hacker News 发帖
- LangChain / CrewAI 集成示例

有望在中文技术社区获得 500-2000 stars。但需要在功能之外有额外的工作证明：比如在 LongMemEval 或 LoCoMo 上的 benchmark 数据。

**建议动作：** 跑 benchmark，写对比文章，开始对外宣传。

### v0.3.0 — "性能验证"（benchmark + 优化）

**新增：** Benchmark 套件（LongMemEval-S / LoCoMo 子集）、性能优化（批量衰减、索引持久化）、LangChain Memory 适配器

**技术含量：★★★★☆**

这个版本的核心目标是**用数据证明架构的优势**。关键指标：

| 指标 | v0.3.x 当前 | v0.3.0 目标 | 竞品参考 |
|------|:---:|:---:|------|
| LongMemEval-S R@5 | 74.29% (BM25+LLM rerank) | > 85% (启用 embedding hybrid) | MemPalace: 96.6%, Hindsight: 94.6%, Mem0: 94.8% |
| BM25-only R@5 | 46.27% (零 LLM, 零 embedding) | > 60% (英文分词修复) | agentmemory BM25-only: 86.2% |
| 检索延迟 | < 10ms (keyword) | < 50ms (keyword+embedding RRF 本地) | Mem0 云端: 100-400ms |
| 写入吞吐 | ~300 docs/s (per-instance DictStore) | > 500 docs/s (批量) | — |
| LLM token 消耗 (500 题) | ~$0.35 (LLM rerank only) | **$0.00** (embedding hybrid 替代 rerank) | Mem0: 每次 add 多次 LLM 调用 |
| 中文 Benchmark R@5 | 87.0% (keyword-only, 零 token) | > 90% (+ embedding) | 无竞品 (中文空白) |

**热度预期：中高。** benchmark 数据是开源项目最重要的信任状之一。核心叙事：纯 BM25+时序 46% → LLM rerank 74% → embedding hybrid 85%+，每一步的 token 成本和提升幅度都量化清楚，形成"随需扩展"的故事线。

### v0.4.0 — "生态集成"（适配器 + 多语言 SDK）

**新增：** LangChain Memory 适配器、CrewAI Memory 适配器、REST API server（给非 Python 项目用）、TypeScript 客户端 SDK

**技术含量：★★★☆☆**（功能上没新东西，但集成工作量大）

**热度预期：高。** 适配器是多框架共享记忆的关键，这也是 Mem0 最被认可的价值之一。如果能做到"一个 memoria 实例同时给 LangChain 和 CrewAI 提供记忆"，这就是明确的竞争差异。

### v1.0.0 — "生产就绪"

**新增：** 完整的文档站、性能压测报告、安全审计、中文 + English 双语文档、企业版功能（RBAC、加密、审计日志）

**技术含量：★★★★★**（架构 + 功能 + 性能 + 安全 + 文档的完整闭环）

**热度预期：高。** 此时可以迁移到 Organization，正式对外作为产品运营。定位是 "最灵活的 Agent 记忆框架 —— 零成本起步，全功能扩展"。

---

## 七、总结：Memoria 拿到热度的关键路径

```
v0.1.0 (不公开)       →  架构落地，dogfood 验证
        │
        ▼
v0.2.0 (内部发布)     →  功能完整度对齐竞品，写技术博客
        │
        ▼
v0.3.0 (benchmark)   →  用数据证明差异化（低成本 + 高性能 + 中文）
        │
        ▼
v0.4.0 (生态适配)    →  LangChain / CrewAI 适配器，覆盖更广用户
        │
        ▼
v1.0.0 (对外产品)    →  迁移 Organization，正式运营
```

三个必须在 v0.3.0 前建立的竞争壁垒：

1. **中文 Agent 记忆的首选方案** — 目前没人做，先到先得
2. **零 LLM 成本的默认模式** — Mem0 最大的吐槽点是 LLM 开销，Memoria 的直接答案
3. **完全可插拔的架构** — 让用户觉得"这不是又一个框架，这是我可以定制的基础设施"

Sources:
- [Best AI Agent Memory Systems in 2026: 8 Frameworks Compared](https://vectorize.io/articles/best-ai-agent-memory-systems)
- [Best AI Agent Memory Frameworks in 2026: Compared and Ranked](https://atlan.com/know/best-ai-agent-memory-frameworks-2026/)
- [The Agent Memory Race of 2026: 5 Repos, 4 Architectures, 1 Unsolved Problem](https://ossinsight.io/blog/agent-memory-race-2026)
- [State of AI Agent Memory 2026](https://mem0.ai/blog/state-of-ai-agent-memory-2026)
- [Mem0 vs Cognee: AI Agent Memory Compared (2026)](https://vectorize.io/articles/mem0-vs-cognee)
- [Hindsight vs SuperMemory: Agent Memory Compared (2026)](https://vectorize.io/articles/hindsight-vs-supermemory)
- [Hindsight vs Cognee: AI Agent Memory Comparison (2026)](https://vectorize.io/articles/hindsight-vs-cognee)
- [Best Agent Memory APIs in 2026: A Practitioner's Comparison](https://dev.to/adam_cipher/best-agent-memory-apis-in-2026-a-practitioners-comparison-f8j)
- [Mem0 vs Honcho for AI Agent Memory in Production](https://mem0.ai/blog/mem0-vs-honcho)
- [Mem0 能不能上生产-优劣势和竞品全面对比](https://mp.weixin.qq.com/s?__biz=Mzg2NDc0NDIzNQ==&mid=2247484158&idx=1&sn=f8ec5aa45903dbc68d31ee005dd459bd)
- [GBrain Alternatives: 5 Best Agent Memory Systems](https://vectorize.io/articles/gbrain-alternatives)
- [agentmemory Review: Persistent Memory for AI Coding Agents](https://dev.to/andrew-ooo/agentmemory-review-persistent-memory-for-ai-coding-agents-55g2)
- [I Read Every Line of MemPalace — 7,600 Lines of Python, 30K Stars](https://dev.to/neuzhou/i-read-every-line-of-milla-jovovichs-mempalace-7600-lines-of-python-30k-stars-5abj)
- [engram Competitive Analysis](https://github.com/ashita-ai/engram/blob/main/docs/research/competitive.md)
