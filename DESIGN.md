# Memoria — 通用记忆框架设计文档

> 版本: 0.2.0-draft
> 语言: Python 3.12+
> 授权: MIT

---

## 一、定位与边界

### 1.1 是什么

Memoria 是一个**通用的、可嵌入的记忆系统框架**。它为任何需要"记住并回忆信息"的 AI 应用提供开箱即用的记忆能力。

### 1.2 不是什么

- 不是数据库 — 它坐在数据库上面，提供记忆语义而非 SQL
- 不是向量库 — 向量检索只是它可选的检索方式之一
- 不绑定任何 Agent 框架 — 它只做记忆，谁都可以用
- 不是 RAG — 记忆按类型进入不同管线（参考/画像/技能/情绪/约束），而非打平为 prompt 段落
- 不绑定任何 LLM — LLM 仅用于可选的摘要/整合步骤

### 1.3 核心命题

> "一个 Agent 需要在正确的时刻，用最小的代价，获取到当前任务最相关的信息。"

这意味三个能力：
- **存** — 以合适的粒度和结构写入
- **存得对** — 自动衰减、整合、去重
- **取** — 多策略检索、融合排序

---

## 二、三维记忆分类体系

任一记忆由三个正交维度共同定位：

```
Memory = Layer × Types × StorageForm
```

三个维度各自对应检索流程中的一个决策点：Types 决定管线路由，Layer 决定搜索范围，StorageForm 决定检索机制。
### 2.1 维度一：层次（Layer）

层次决定了记忆的**物理存储位置、访问延迟和容量上限**。

#### L0 — 感官记忆（Sensory Memory）

| 属性 | 值 |
|------|-----|
| 存储引擎 | 纯内存 `collections.deque` |
| 容量上限 | 极少（默认 50 条） |
| TTL | 秒级（默认 30s） |
| 持久化 | 否 |
| 并发安全 | 单线程（asyncio 协程安全即可） |
| 访问延迟 | < 0.1ms |

**用途：**
- 流式 LLM 输出的 token 缓冲（还没输出完的句子暂存于此）
- 用户连续多段输入的合并窗口（用户分三条消息说的同一件事）
- 信号预处理（比如检测到用户发了 `/reset`，直接清空）

**设计要点：**
- 只支持按时间顺序追加，不支持随机读写
- 超容量时自动丢弃最旧条目（带回调通知上层）
- 不参与检索，仅在上层显式 `flush()` 时批量提升到 L1

#### L1 — 工作记忆（Working Memory）

| 属性 | 值 |
|------|-----|
| 存储引擎 | `dict`（内存）或 Redis（多进程共享） |
| 容量上限 | 小（默认 200 条或 64KB 总大小，以先到为准） |
| TTL | 分钟-小时（默认 30min） |
| 持久化 | 可选（Redis 模式天然持久化；内存模式丢失即丢失） |
| 并发安全 | 需锁（Redis 天然原子；内存需 `asyncio.Lock`） |
| 访问延迟 | < 0.5ms |

**用途：**
- 当前任务的注意焦点 — "现在在解决什么问题"
- 推理中间态 — chain-of-thought 的步骤、正在验证的假设
- 用户当前意图的解析结果
- 工具的调用栈和返回值的临时持有

**与 L0 的关系：**
- L0 flush 的内容进入 L1
- L1 中的记忆经过 `consolidate()` 可提升到 L2

**与 L2 的关系：**
- L2 中被频繁召回的记忆（`access_count > 5` 且 `strength > 0.7`）可提升回 L1（热数据升层）

**设计要点：**
- 支持"注意力权重"：每条记忆有 `attention_weight`，被检索/更新次数越多越高
- 容量满时，按 `attention_weight × recency` 排序淘汰最低的
- 提供 `focus(memory_id)` 方法手动提升注意力，`defocus()` 降低

#### L2 — 短期记忆（Short-Term Memory）

| 属性 | 值 |
|------|-----|
| 存储引擎 | MySQL（默认）/ Redis（可选）|
| 容量上限 | 中等（默认 10,000 条/session） |
| TTL | 小时-天（默认 24h，可配） |
| 持久化 | 是 |
| 并发安全 | MySQL InnoDB + 连接池 |
| 访问延迟 | < 5ms |

**用途：**
- 当前会话的对话历史
- 最近 N 轮交互的完整上下文
- 当前会话中产生的临时知识（会话结束可能丢弃）
- 短期内反复被引用的信息

**与 L1 的关系：**
- L1 中 `attention_weight` 衰减到阈值以下但 `importance > 0.3` 的记忆降级到 L2
- L2 被频繁召回的记忆可以提升回 L1（热数据升层）

**设计要点：**
- 支持滑动窗口：保留最近 N 条或最近 M 小时的记忆
- 窗口外的记忆不删除，而是标记 `inactive` + 写入摘要后推入 L3
- 查询时默认只查 `active` 的记忆，显式指定才查 `inactive`

#### L3 — 长期记忆（Long-Term Memory）

| 属性 | 值 |
|------|-----|
| 存储引擎 | MySQL / PostgreSQL / Qdrant |
| 容量上限 | 大（默认 100 万条，实际受磁盘限制） |
| TTL | 天-年（按半衰期衰减，非硬 TTL） |
| 持久化 | 是 |
| 并发安全 | 取决于后端 |
| 访问延迟 | < 20ms |

**存储分叉：** L3 按类型检索需求分叉为两个后端（详见 2.3 节）：
- **Qdrant**（语义匹配型）：semantic, episodic, affective, spatial, social — 走向量检索
- **MySQL**（结构化查询型）：procedural, relational, meta — 走 KeywordIndex + 条件过滤 / Graph 遍历

**用途：**
- 跨会话的持久知识（"用户偏好简洁回答"）
- 重要事件的长期保留（"三个月前用户提到过这个 bug"）
- 经过整合的结构化知识片段
- 关系记忆的主要存储层

**核心机制 — 半衰期衰减：**
每条记忆有一个 `half_life_hours` 和初始 `importance`。当前强度计算公式：

```
strength = importance × 2^(-age_hours / half_life_hours)
         + recall_bonus
         - interference_penalty
```

其中：
- `recall_bonus = min(recall_count × 0.05, 0.3)` — 每次回忆微量增强，上限 0.3
- `interference_penalty` — 当同类记忆超过密度阈值时，每条记忆加速衰减

当 `strength < forget_threshold`（默认 0.1）时，记忆被标记为 `forgotten`：
- 不再参与常规检索
- 但数据不删除 — 仍可通过显式查询"已遗忘记忆"找回

**整合机制：**
短期记忆在 L2 中停留超过 `consolidation_delay_hours`（默认 6h）且 `importance > 0.4` 时，触发整合：
1. 多条相关短期记忆合并为一条"整合记忆"
2. 摘要由可选的 LLM 调用生成（也可以仅拼接去重）
3. 整合后的记忆写入 L3，原始短期记忆标记为 `consolidated`

#### L4 — 档案记忆（Archive Memory）

| 属性 | 值 |
|------|-----|
| 存储引擎 | 文件系统 / S3 / PostgreSQL / Parquet |
| 容量上限 | 极大（仅受存储预算限制） |
| TTL | 永久（除非显式删除或按保留策略清理） |
| 持久化 | 是 |
| 并发安全 | 写多读少，追加为主 |
| 访问延迟 | < 100ms（不要求实时） |

**用途：**
- 所有交互的完整原始日志（不可变）
- 审计追踪和时间线回放
- 训练数据导出
- 合规要求（"该 Agent 在过去 30 天内做了什么？"）

**设计要点：**
- 只追加（append-only），永远不修改已有记录
- 按时间分区存储（年/月/日目录结构或分区表）
- 支持按时间范围批量导出
- 默认不参与实时检索，但保留手动查询接口
- 可配置保留策略（按时间或按容量自动清理最旧数据）

#### 层间迁移与生命周期（Lifecycle）

记忆在各层之间迁移，每个阶段有对应的生命周期状态标记。不是所有记忆都走完全部阶段：

```
store() → L0/内存  ──flush()──→  L1/内存  ──降级──→  L2/SQL  ──整合──→  L3/SQL或向量  ──归档──→  L4/文件  ──清除──→ 物理删除
              │                    │                  │                  │                    │
              RECORDED             RECORDED           DECAYED            CONSOLIDATED        ARCHIVED→PURGED
                                   ACTIVATED          ACTIVATED
                                   DECAYED            FORGOTTEN
```

**迁移规则：**

| 迁移 | 触发条件 | 原层操作 | 目标层操作 |
|------|---------|---------|-----------|
| L0→L1 | `SensoryMemoryStore.flush()` | deque popleft | DictStore.insert |
| L1→L2 | `attention_weight < 0.15` 且 `importance > 0.3` | DictStore.delete | MySQLStore.insert (st_) |
| L2→L1 | `access_count > 5` 且 `strength > 0.7` | MySQLStore.delete (st_) | DictStore.insert |
| L2→L3 | ConsolidationPolicy 触发 | MySQLStore.update (mark consolidated) | MySQLStore.insert (lt_) 或 Qdrant.upsert |
| L3→L4 | RetentionPolicy 归档 | MySQLStore.delete / Qdrant.delete | FileStore.append |
| L4→清除 | RetentionPolicy 清除 | FileStore.delete (物理) | — |

**生命周期状态标记：**

| 状态 | 含义 | 检索行为 |
|------|------|---------|
| RECORDED | 刚存入，未被检索触及 | 正常参与检索 |
| ACTIVATED | 被 recall() 命中过，access_count 增加 | 排名微量加成（×1.1） |
| DECAYED | 强度随时间下降到初始值以下 | 排名微量惩罚（×0.9） |
| CONSOLIDATED | 已被整合为新记忆，consolidated_to 指向新记忆 | 检索时自动展开 consolidated_to 链 |
| FORGOTTEN | strength < 0.1，从活跃索引移除 | 不参与常规检索，数据保留可恢复 |
| ARCHIVED | 移到 L4 冷存储 | 不参与实时检索，仅手动 query_archive() |
| PURGED | 物理删除 | 不可恢复 |

---


### 2.2 维度二：功能类型（Memory Types）

类型是一个**可扩展的标记系统**，不是枚举。一条记忆可以同时属于多个类型。每个类型附带一个 `type_weight`（该记忆在此类型上的强度），默认 1.0。

#### `episodic` — 情景记忆

记录"发生了什么"。时间线上的一次事件。

**存储内容：**
- 事件描述："用户询问了 Python 协程的实现方式"
- 时间戳：精确到毫秒
- 参与者：user / agent / tool / system
- 上下文锚点：关联的 session_id、task_id

**检索特征：**
- 强时间性："上周发生了什么？"
- 强因果性："在此之前做了什么导致了这个错误？"

#### `semantic` — 语义记忆

记录"是什么"。事实、概念、知识。

**存储内容：**
- 事实陈述："Python 3.13 引入了 free-threaded 模式"
- 概念定义："asyncio 是基于事件循环的异步 I/O 框架"
- 实体属性："用户 A 的 Python 版本是 3.12"

**与 episodic 的区别：**
- 情景记忆回答"什么时候发生了什么"
- 语义记忆回答"X 是什么 / Y 的属性是什么"
- 示例：`episodic` = "上周三用户学会了 Python 协程"，`semantic` = "Python 协程是..."

#### `procedural` — 程序记忆

记录"怎么做"。步骤、流程、工作流。

**存储内容：**
- 操作步骤序列："部署流程：docker build → push → kubectl apply"
- 条件-动作规则："当 CI 失败且错误包含 'OOM'，增加内存限制重试"
- 习惯路径："用户通常输入 'fix that bug' 来请求修复上一个提到的 bug"

**检索特征：**
- 上下文匹配："当前在部署阶段，之前遇到这个问题时做了什么？"
- 支持步骤化检索：不需要完整流程，只需要当前步骤的下一步

#### `relational` — 关系记忆

记录"之间是什么关系"。实体间的关联。

**存储内容：**
- 三元组：`(主体, 关系类型, 客体, 强度)`
  - `(User_A, trusts, Agent_B, 0.8)`
  - `(File_X, depends_on, Module_Y, 1.0)`
  - `(Bug_123, caused_by, Commit_abc, 0.9)`
- 关系类型不是预定义的枚举，而是自由字符串

**检索特征：**
- 图遍历："这个模块依赖哪些其他模块？"
- 双向查询："谁依赖这个模块？"
- 传递推理："A 信任 B，B 依赖 C → A 间接依赖 C"

#### `affective` — 情感记忆

记录"感受如何"。交互中的情感维度。

**存储内容：**
- 情感标签 + 效价/唤醒度
  - `{"label": "frustration", "valence": -0.6, "arousal": 0.7}`
  - `{"label": "satisfaction", "valence": 0.8, "arousal": 0.3}`
- 触发该情感的事件引用
- 情感变化轨迹（从什么变为什么）

**检索特征：**
- 趋势分析："用户今天越来越不耐烦了吗？"
- 触发点关联："什么类型的问题容易引发负面情绪？"
- 自适应响应："用户情绪低落时改用更温和的语气"

#### `spatial` — 空间记忆

记录"在哪里"。位置、结构、组织信息。

**存储内容：**
- 文件系统位置："配置文件在 ~/.config/app/settings.json"
- 代码结构："认证中间件在 src/middleware/auth.py:42"
- 目录组织："日志文件按 /var/log/app/YYYY/MM/DD/ 组织"
- 虚拟空间："用户在 dashboard 页面的第三个 tab"

**检索特征：**
- 路径查询："auth 相关的逻辑在哪些文件里？"
- 邻近查询："settings.json 旁边的目录里还有什么？"

#### `social` — 社交记忆

记录"谁是谁"。关于交互对方的角色、身份、偏好。

**存储内容：**
- 角色信息："User B 是本项目的 tech lead"
- 偏好记录："User A 喜欢代码示例而不是文字解释"
- 权限边界："User C 只能查看不能修改"
- 交互风格："此人习惯先给结论再展开"

**与 relational 的区别：**
- `social` 是"对方的属性/偏好"
- `relational` 是"双方之间的关系"
- `social: "User A 是后端工程师"` vs `relational: "User A —信任→ Agent"`

#### `meta` — 元记忆

关于记忆本身的信息。

**存储内容：**
- "Agent 上次尝试用方案 X 解决这个问题，失败了"
- "目前关于 Python 协程的知识可能已经过时了（最后更新 2024 年）"
- "这条记忆曾经被纠正过 3 次"
- "当前 session 中记忆密度过高，需要触发整合"

**检索特征：**
- 自我反思："我之前试过哪些方法？"
- 置信度校准："我对这个领域有足够的信息吗？"
- 策略调整："现在是不是该回去整合旧记忆了？"

---

### 2.3 维度三：存储形式（Storage Form）

存储形式决定了记忆的**物理存储介质和对应的检索机制**。四种形式覆盖从热到冷的数据生命周期：

| 存储形式 | 存储介质 | 检索机制 | 适用层 | 适用类型（L3按此分叉） |
|---------|---------|---------|--------|---------------------|
| **内存** | `collections.deque` / `OrderedDict` / Redis Hash | 全量扫描（容量极小） | L0, L1 | 全部 |
| **内存（Redis）** | Redis Hash + Sorted Set + 原生 TTL | 全量扫描 + ZRANGEBYSCORE 时间范围 | L1, L2（可选） | 全部 |
| **SQL** | MySQL InnoDB（JSON 列） | KeywordIndex(BM25) + TemporalIndex + 条件过滤 + Graph 遍历 | L2, L3 | L2:全部 / L3:procedural, relational, meta |
| **向量** | Qdrant payload（全量 JSON + 原生 vector） | Embedding（cosine similarity）+ payload 过滤 | L3 | semantic, episodic, affective, spatial, social |
| **文件** | JSONL 按日分区追加写 / S3 / Parquet | TemporalIndex（定位文件） | L4 | 全部 |

#### L3 分叉决策

L3 不按"层"统一存储，而是按**类型的检索需求**分叉：

```
语义匹配型（走 Qdrant）：               结构化查询型（走 MySQL）：
  semantic    → "Python 协程" 匹配 "asyncio"    procedural  → "当前部署阶段下一步做什么"
  episodic    → "上周发生了什么"                relational  → "这个模块依赖哪些模块"
  affective   → "用户什么时候沮丧过"            meta        → "之前试过什么方法失败了"
  spatial     → "auth 相关代码在哪"
  social      → "用户喜欢什么风格"
```

分叉依据：procedural 需要 JSON_CONTAINS 精确步骤匹配 + UPDATE 成功率，relational 需要图遍历 BFS，meta 仅内部 reflect() 使用——这三种不需要向量语义匹配，用 SQL 更高效。

---

## 三、MemoryRecord — 通用记忆数据结构

```python
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import uuid4

@dataclass
class MemoryRecord:
    # ========== 标识 ==========
    memory_id: str = field(default_factory=lambda: str(uuid4()))

    # ========== 三维分类 ==========
    layer: str = "working"          # sensory | working | short_term | long_term | archive
    types: list[str] = field(default_factory=list)   # episodic, semantic, relational, ...
    type_weights: dict[str, float] = field(default_factory=dict)  # 各类型强度，默认 1.0
    lifecycle: str = "recorded"     # recorded | activated | decayed | consolidated | forgotten | archived | purged

    # ========== 内容 ==========
    content: Any = None             # 任意可序列化内容 (str / dict / list / bytes)
    content_hash: str = ""          # SHA256, 去重用
    content_size_bytes: int = 0     # 内容大小, 用于容量计算
    summary: str | None = None      # LLM 生成的摘要 (整合后填入)

    # ========== 强度 & 重要性 ==========
    importance: float = 0.5         # 0.0 - 1.0, 写入时的初始重要性
    strength: float = 0.5           # 0.0 - 1.0, 当前强度 (会随时间衰减)
    half_life_hours: float = 168.0  # 半衰期, 默认 7 天
    attention_weight: float = 0.5   # 0.0 - 1.0, 仅在 L0/L1 使用, 注意力权重

    # ========== 时间戳 ==========
    event_time: datetime | None = None    # 事件发生的时间 (可以和写入时间不同)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    last_accessed_at: datetime | None = None
    access_count: int = 0
    decayed_at: datetime | None = None    # 首次进入 decayed 状态的时间

    # ========== 归属 & 来源 ==========
    session_id: str = ""
    owner_id: str = ""              # 所属实体: npc_id / player_id / agent_id / task_id
    source: str = "user_input"      # user_input | agent_reasoning | tool_output | system | external
    tags: list[str] = field(default_factory=list)  # 自由标签

    # ========== 上下文 ==========
    context: dict = field(default_factory=dict)
    # 示例: {"location": "铁匠铺", "task": "bug_fix", "emotion": "frustrated"}

    # ========== 关系 ==========
    related_memories: list[str] = field(default_factory=list)  # 关联的其他 memory_id
    consolidated_from: list[str] = field(default_factory=list) # 由哪些记忆整合而来
    consolidated_to: str | None = None  # 被整合到了哪条记忆

    # ========== 嵌入 ==========
    embedding: list[float] | None = None
    embedding_model: str | None = None

    # ========== 元数据 ==========
    metadata: dict = field(default_factory=dict)  # 后端专用元数据, 上层不必关心
    version: int = 1                # 乐观锁版本号
```

---

## 四、核心引擎与检索模型

### 4.1 MemoryStore — 存储引擎

#### AbstractMemoryStore

```python
from abc import ABC, abstractmethod

class AbstractMemoryStore(ABC):
    """存储引擎抽象基类。所有存储后端必须实现此接口。"""

    # ---- 生命周期 ----
    @abstractmethod
    async def initialize(self) -> None: ...
    @abstractmethod
    async def close(self) -> None: ...

    # ---- 写入 ----
    @abstractmethod
    async def insert(self, record: MemoryRecord) -> str:
        """插入一条记忆, 返回 memory_id。幂等: 相同 content_hash 不重复插入。"""
        ...

    @abstractmethod
    async def insert_batch(self, records: list[MemoryRecord]) -> list[str]:
        """批量插入。后端可优化的批量写入。"""
        ...

    @abstractmethod
    async def update(self, record: MemoryRecord) -> bool:
        """更新一条记忆 (按 memory_id)。乐观锁: version 不匹配返回 False。"""
        ...

    # ---- 读取 ----
    @abstractmethod
    async def get(self, memory_id: str) -> MemoryRecord | None: ...

    @abstractmethod
    async def get_batch(self, memory_ids: list[str]) -> list[MemoryRecord]: ...

    # ---- 删除 ----
    @abstractmethod
    async def delete(self, memory_id: str) -> bool: ...

    @abstractmethod
    async def delete_batch(self, memory_ids: list[str]) -> int:
        """返回实际删除数量。"""
        ...

    # ---- 容量 ----
    @abstractmethod
    async def count(self, filters: dict | None = None) -> int: ...

    @abstractmethod
    async def size_bytes(self) -> int: ...
```

#### 内置实现

| 实现类 | 适用层 | 特点 |
|--------|--------|------|
| `DictStore` | L0, L1 | 纯内存，极快，不持久化 |
| `MySQLStore` | L2, L3 | 默认后端，InnoDB 引擎，连接池 |
| `RedisStore` | L1, L2 | 分布式，天然 TTL |
| `FileStore` | L4 | 追加写，JSONL/Parquet 格式 |

### 4.2 MemoryIndex — 检索引擎

#### AbstractMemoryIndex

```python
class AbstractMemoryIndex(ABC):
    """检索引擎抽象基类。一个 Store 可以有多个 Index。"""

    @abstractmethod
    async def index(self, record: MemoryRecord) -> None:
        """将一条记忆加入索引。"""
        ...

    @abstractmethod
    async def deindex(self, memory_id: str) -> None:
        """从索引中移除。"""
        ...

    @abstractmethod
    async def search(
        self,
        query: Any,
        filters: dict | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> list[tuple[str, float]]:
        """返回 [(memory_id, relevance_score), ...], 按得分降序。"""
        ...
```

#### 内置索引实现

**KeywordIndex（关键词索引）**
- 默认索引，零外部依赖。
- 对 `content` + `summary` + `tags` 做分词 + 倒排索引。
- 支持 BM25 排序。
- 中文用 jieba，英文用空格分词。

**TemporalIndex（时序索引）**
- 按 `event_time` / `created_at` 建 B-tree。
- 支持：最近 N 天、某时间范围、某时间点前后。
- 不参与语义匹配，仅用于时间过滤和排序。

**EmbeddingIndex（向量索引）**
- 可选索引，需要配置 embedding provider。
- 默认用内存 numpy 做 brute-force cosine similarity。
- 超过 10,000 条建议切换到 Qdrant 后端。

#### 融合检索（Hybrid Search）

```
用户查询
    │
    ├─→ KeywordIndex.search(query)     → [(id, bm25_score), ...]
    ├─→ TemporalIndex.search(filters)  → [(id, recency_score), ...]
    └─→ EmbeddingIndex.search(query)   → [(id, cosine_score), ...]  (可选)
           │
           ▼
    ┌─────────────────────────────┐
    │  Reciprocal Rank Fusion     │
    │  (或加权线性组合)            │
    └─────────────┬───────────────┘
                  ▼
           Top-N 结果
```

默认融合算法：**Reciprocal Rank Fusion (RRF)**
```
RRF_score(d) = Σ 1 / (k + rank_i(d))
```
其中 k=60（经典常数），rank_i 是该文档在第 i 个检索器中的排名。

### 4.3 MemoryPolicy — 策略引擎

#### AbstractMemoryPolicy

```python
class AbstractMemoryPolicy(ABC):
    """策略引擎抽象基类。定义记忆如何随时间演化。"""

    @abstractmethod
    async def evaluate(self, record: MemoryRecord) -> MemoryRecord:
        """评估单条记忆，返回修改后的记忆 (可能改了 strength / lifecycle 等)。"""
        ...
```

#### 内置策略

**DecayPolicy（衰减策略）**
```python
class DecayPolicy(AbstractMemoryPolicy):
    """半衰期衰减策略。

    参数:
        default_half_life_hours: float = 168   # 默认 7 天
        forget_threshold: float = 0.1           # 低于此值标记 forgotten
        recall_bonus_per_access: float = 0.05   # 每次激活增强
        max_recall_bonus: float = 0.3           # 激活增强上限
        interference_enabled: bool = True       # 是否启用同类干扰衰减
        interference_density_threshold: int = 100  # 同类超过此数量触发干扰
    """

    async def evaluate(self, record: MemoryRecord) -> MemoryRecord:
        now = datetime.utcnow()
        age_hours = (now - record.created_at).total_seconds() / 3600

        # 1. 基础半衰期衰减
        decay_constant = math.log(2) / record.half_life_hours
        base_strength = record.importance * math.exp(-decay_constant * age_hours)

        # 2. 回忆增强
        recall_bonus = min(record.access_count * self.recall_bonus_per_access,
                          self.max_recall_bonus)
        record.strength = min(base_strength + recall_bonus, 1.0)

        # 3. 同类干扰 (由 Manager 层在执行前根据全局密度计算并传入)
        if self.interference_enabled:
            density_penalty = record.metadata.get("interference_penalty", 0.0)
            record.strength = max(record.strength - density_penalty, 0.0)

        # 4. 生命周期更新
        if record.strength < self.forget_threshold:
            record.lifecycle = "forgotten"
            if record.decayed_at is None:
                record.decayed_at = now
        elif record.strength < record.importance * 0.5:
            record.lifecycle = "decayed"

        record.updated_at = now
        return record
```

**ConsolidationPolicy（整合策略）**
```python
class ConsolidationPolicy(AbstractMemoryPolicy):
    """将分散的短期记忆合并为结构化的长期记忆。

    参数:
        consolidation_delay_hours: float = 6    # 在 L2 停留多久后考虑整合
        importance_threshold: float = 0.4        # 低于此值不整合
        max_group_size: int = 20                 # 一次整合最多合并多少条
        group_by: list[str] = ["session_id", "owner_id"]  # 分组维度
        use_llm_for_summary: bool = False        # 是否用 LLM 生成摘要
        llm_model: str = "deepseek-chat"         # LLM 模型
    """
```

**RetentionPolicy（保留策略）**
```python
class RetentionPolicy(AbstractMemoryPolicy):
    """按规则自动归档或清除记忆。

    参数:
        archive_after_hours: float = 720         # 多久后归档 (默认 30 天)
        purge_after_hours: float | None = None   # 多久后物理删除 (None = 不自动删除)
        max_total_records: int | None = None     # 总量上限
        max_total_size_mb: int | None = None     # 总大小上限
    """
```

---

### 4.4 检索分层模型 — 五管线消费

检索不是"搜到记忆 → 打平塞进 prompt"。不同类型的记忆在检索后进入不同管线，最终构成 `MemoryContext` 结构化输出：

```python
@dataclass
class MemoryContext:
    reference: list[MemoryRecord]       # → prompt context
    profile: UserProfile                # → 修改 system prompt
    active_skills: list[Skill]          # → 注册为可调用工具
    emotional_state: EmotionalState     # → 调整回答策略
    constraints: list[Constraint]       # → 硬约束拦截 + 软约束注入
```

#### 管线 1: 参考信息（Reference）

来源类型: episodic, semantic, spatial
检索方式: KW + Temporal + Embedding → RRF 融合
产出:     格式化的 prompt 文本段落
用途:     唯一的直接注入 prompt context 的记忆层

#### 管线 2: 用户画像（Profile）

来源类型: social
检索方式: session 启动时按 owner_id 聚合 L3 social → 编译 UserProfile → 缓存 L1
产出:     结构化画像 (role, expertise, preferences, trust_level)
用途:     修改 system prompt 的语气、格式、深度，每次对话始终生效

```
多条 social 记忆按 preference_type 分组 →
同组取 observed_count 最高、confidence 最高的值 →
编译为 system prompt 指令: "使用 Go 示例，先给结论再展开"
```

#### 管线 3: 技能激活（Active Skills）

来源类型: procedural
检索方式: KW + condition 条件匹配 → 按 success_rate 排序 → 编译 Skill 对象
产出:     list[Skill] (含 steps, parameters, success_rate)
用途:     注册为 agent 可调用工具，可执行、可追踪、成功率自动更新

```
匹配逻辑:
  query 含 "部署" + "bug" → 命中 docker_deploy + oom_diagnosis + rollback
  condition 字段与当前上下文匹配 → 激活 → 编译为 function tool
```

#### 管线 4: 情绪状态（Emotional State）

来源类型: affective
检索方式: 聚合最近 N 条 → 线性回归 valence/arousal 趋势
产出:     EmotionalState (current, trend, trigger_pattern, suggested_strategy)
用途:     调整回答策略（deteriorating → 简化安抚 / improving → 可引入复杂方案）

#### 管线 5: 约束条件（Constraints）

来源类型: meta, relational
检索方式: meta 查失败/教训 → prohibition/avoidance; relational 查权限/依赖 → permission/notification
产出:     list[Constraint] (type, rule, reason, severity)
用途:     硬约束（prohibition）在 agent plan 阶段直接拦截；软约束（avoidance）注入 system prompt

#### 完整检索流程

```
recall(query, layers, types, ...)
  │
  ├─→ 查询意图解析 (时间/语义/精确 → 调整索引权重)
  ├─→ 并行检索 (L1扫描 + L2 KW+Temporal + L3 分叉)
  ├─→ RRF 融合 (跨索引、跨后端、跨层)
  ├─→ 后过滤 (lifecycle/strength/time_range/type_weight)
  ├─→ 三维增强 (lifecycle→排名修正, consolidated→展开链)
  ├─→ Types 分流 → 五管线各自处理
  └─→ 返回 MemoryContext
```

#### 管线触发策略

| 管线 | 触发时机 | 频率 | 缓存策略 |
|------|---------|------|---------|
| 参考信息 | 每次 recall() | 每次 | 无缓存（每次重新检索） |
| 用户画像 | session 启动 + social 写入 | 极少 | L1 缓存，TTL 3600s，写入时增量更新 |
| 技能激活 | 每次 recall() | 每次 | 无缓存（按 query 动态匹配） |
| 情绪状态 | 每 5 轮或检测到情绪词 | 低频 | 最近 10 条 affective 在 L1/L2，更新间隔内复用 |
| 约束条件 | session 启动 + meta/rel 写入 | 极少 | L1 缓存，TTL 1800s，写入时增量更新 |

---

## 五、MemoriaManager — 统一入口

```python
class MemoriaManager:
    """Memoria 记忆框架的统一入口。

    使用示例:
        manager = MemoriaManager(config=MemoriaConfig(
            stores={
                "working": MySQLStoreConfig(host="localhost", port=3306, database="memoria", user="root"),
                "long_term": MySQLStoreConfig(host="localhost", port=3306, database="memoria", user="root"),
            },
            indexes={
                "long_term": ["keyword", "temporal"],
            },
            policies={
                "decay": DecayPolicyConfig(forget_threshold=0.1),
                "consolidation": ConsolidationPolicyConfig(use_llm_for_summary=True),
            }
        ))

        # 存储
        await manager.store(
            content="用户偏好简洁的代码示例",
            layer="long_term",
            types=["semantic", "social"],
            importance=0.8,
        )

        # 检索
        memories = await manager.recall(
            query="用户喜欢什么风格的回复？",
            layers=["working", "short_term", "long_term"],
            limit=10,
        )

        # 手动遗忘
        await manager.forget(memory_id="...")

        # 维护 (定时任务触发)
        await manager.maintenance()  # 衰减、整合、归档
    """

    # ---- 核心 API ----

    async def store(
        self,
        content: Any,
        *,
        layer: str = "working",
        types: list[str] | None = None,
        importance: float = 0.5,
        half_life_hours: float | None = None,
        session_id: str = "",
        owner_id: str = "",
        source: str = "user_input",
        tags: list[str] | None = None,
        context: dict | None = None,
        event_time: datetime | None = None,
    ) -> str:
        """存入一条记忆。返回 memory_id。"""
        ...

    async def recall(
        self,
        query: str | None = None,
        *,
        memory_id: str | None = None,
        layers: list[str] | None = None,
        types: list[str] | None = None,
        session_id: str | None = None,
        owner_id: str | None = None,
        tags: list[str] | None = None,
        time_range: tuple[datetime, datetime] | None = None,
        lifecycle: str | None = None,       # 默认只查非 forgotten/archived
        min_strength: float | None = None,
        limit: int = 10,
        include_forgotten: bool = False,
    ) -> list[MemoryRecord]:
        """检索记忆。query 为空时仅按过滤条件返回。"""
        ...

    async def forget(self, memory_id: str) -> bool:
        """手动遗忘。将 strength 设为 0，lifecycle 设为 forgotten。"""
        ...

    async def remember(self, memory_id: str) -> bool:
        """恢复已遗忘的记忆。strength 重置为 importance × 0.5。"""
        ...

    async def update(
        self,
        memory_id: str,
        *,
        content: Any = ...,
        importance: float = ...,
        types: list[str] = ...,
        tags: list[str] = ...,
        context: dict = ...,
    ) -> bool:
        """更新记忆的部分字段。"""
        ...

    async def link(
        self,
        source_id: str,
        target_id: str,
        relation: str,          # 关系类型: "references", "contradicts", "follows", "causes"
        bidirectional: bool = False,
    ) -> None:
        """在两条记忆之间建立关系边。"""
        ...

    async def maintenance(self) -> dict:
        """执行一次完整维护周期: 衰减 → 整合 → 归档。
        返回: {"decayed": 42, "consolidated": 5, "archived": 3, "purged": 0}
        """
        ...

    async def stats(self) -> dict:
        """各层记忆统计: 数量、大小、生命周期分布、类型分布。"""
        ...

    async def export(
        self,
        layers: list[str] | None = None,
        time_range: tuple[datetime, datetime] | None = None,
        format: str = "jsonl",
    ) -> str:
        """导出记忆到文件，返回文件路径。"""
        ...

    async def import_memories(
        self,
        file_path: str,
        format: str = "jsonl",
        conflict: str = "skip",  # skip | overwrite | duplicate
    ) -> int:
        """从文件导入记忆，返回导入数量。"""
        ...
```

---

## 六、配置系统

### 6.1 MySQL 连接配置（`db_config.py`）

MySQL 连接参数通过环境变量集中管理，避免密码散落在代码中：

```python
# memoria/db_config.py
import os

MYSQL_HOST     = os.getenv("MEMORIA_MYSQL_HOST", "localhost")
MYSQL_PORT     = int(os.getenv("MEMORIA_MYSQL_PORT", "3306"))
MYSQL_USER     = os.getenv("MEMORIA_MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MEMORIA_MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MEMORIA_MYSQL_DATABASE", "memoria")
MYSQL_TEST_DATABASE = os.getenv("MEMORIA_MYSQL_TEST_DATABASE", "memoria_test")
MYSQL_POOL_MIN = int(os.getenv("MEMORIA_MYSQL_POOL_MIN", "2"))
MYSQL_POOL_MAX = int(os.getenv("MEMORIA_MYSQL_POOL_MAX", "10"))
```

使用时只需设置环境变量：
```bash
export MEMORIA_MYSQL_PASSWORD=your_password
pytest tests/ -v
```

`MySQLStoreConfig` 默认值从 `db_config` 导入，用户不必每次手动传入连接信息。

### 6.2 全局配置（`config.py`）

```python
@dataclass
class MemoriaConfig:
    """Memoria 全局配置"""

    # 存储后端配置（MySQL 连接信息从 db_config 读取，无需在此硬编码）
    stores: dict[str, StoreConfig] = field(default_factory=lambda: {
        "working":    DictStoreConfig(max_items=200, ttl_seconds=1800),
        "short_term": MySQLStoreConfig(table_prefix="st_"),
        "long_term":  MySQLStoreConfig(table_prefix="lt_"),
        "archive":    FileStoreConfig(base_dir="./memoria_archive", format="jsonl"),
    })

    # 索引配置 (按层指定使用哪些索引)
    indexes: dict[str, list[str]] = field(default_factory=lambda: {
        "short_term": ["keyword", "temporal"],
        "long_term":  ["keyword", "temporal"],
        "archive":    ["temporal"],       # 档案只按时间检索
    })

    # 策略配置
    policies: dict[str, PolicyConfig] = field(default_factory=lambda: {
        "decay":         DecayPolicyConfig(),
        "consolidation": ConsolidationPolicyConfig(),
        "retention":     RetentionPolicyConfig(),
    })

    # 嵌入配置 (可选)
    embedding: EmbeddingConfig | None = None

    # 全局参数
    default_layer: str = "working"
    default_limit: int = 10
    enable_auto_maintenance: bool = False      # 是否每次 store/recall 后自动维护
    auto_maintenance_interval_seconds: int = 3600  # 自动维护最小间隔
```

---

## 七、四层集成模式

Memoria 作为通用框架，支持从简单到复杂的四种使用深度：

### Level 1: 开箱即用（5 行代码）

前提：设置 MySQL 密码环境变量 `export MEMORIA_MYSQL_PASSWORD=your_password`，确保 `memoria` 数据库已创建。

```python
from memoria import MemoriaManager

manager = MemoriaManager()  # 全部默认配置，MySQL 自动建表

await manager.store("用户叫张三", layer="long_term", types=["semantic", "social"])
results = await manager.recall("用户叫什么名字？")
```

### Level 2: 定制配置

```python
# 连接信息通过环境变量设置（也可显式传入，但不推荐硬编码密码）
manager = MemoriaManager(config=MemoriaConfig(
    stores={
        "long_term": MySQLStoreConfig(database="memoria_prod"),
    },
    indexes={
        "long_term": ["keyword", "temporal"],
    },
    policies={
        "decay": DecayPolicyConfig(forget_threshold=0.05),
    }
))
```

### Level 3: 自定义插件

```python
class MyPostgresStore(AbstractMemoryStore):
    async def insert(self, record): ...
    # ... 实现全部接口

class MyCustomPolicy(AbstractMemoryPolicy):
    async def evaluate(self, record): ...
    # ... 自定义逻辑

manager = MemoriaManager(config=MemoriaConfig(
    stores={"long_term": MyPostgresStore(...)},
    policies={"custom": MyCustomPolicy(...)},
))
```

### Level 4: 嵌入式集成（在 Agent 框架内）

```python
# 与 LangChain / CrewAI 等集成时只需在 Agent 的 tool 列表中注册
tools = [
    StoreMemoryTool(manager),
    RecallMemoryTool(manager),
    ForgetMemoryTool(manager),
]
```

---

## 八、通用使用模式

### 模式 1: Agent 对话循环

```python
# 每轮对话
async def agent_turn(user_input: str):
    # 1. 存用户输入
    await manager.store(user_input, layer="short_term", types=["episodic"],
                        session_id=session_id, source="user_input", importance=0.6)

    # 2. 检索相关记忆构建 context
    relevant = await manager.recall(
        query=user_input,
        layers=["working", "short_term", "long_term"],
        session_id=session_id,
        limit=10,
    )

    # 3. 推理
    context_str = format_context(relevant)
    response = await llm.generate(context_str, user_input)

    # 4. 存 Agent 回复
    await manager.store(response, layer="short_term", types=["episodic"],
                        session_id=session_id, source="agent_reasoning", importance=0.5)

    # 5. 提取知识 (异步)
    await extract_and_store_knowledge(user_input, response, manager)

    return response
```

### 模式 2: 跨会话知识积累

```python
# 会话结束时
async def end_session(session_id: str):
    # 将本会话重要记忆提升为长期
    await manager.maintenance()  # 触发整合

# 新会话开始时
async def start_session(session_id: str, user_id: str):
    # 加载用户画像
    user_memories = await manager.recall(
        owner_id=user_id,
        types=["social", "semantic"],
        layers=["long_term"],
        limit=20,
    )
    # 加载全局知识
    knowledge = await manager.recall(
        types=["semantic", "procedural"],
        layers=["long_term"],
        limit=10,
    )
    return build_system_prompt(user_memories, knowledge)
```

### 模式 3: 自我反思循环

```python
# 定期反思
async def reflect():
    # 查询失败经验
    failures = await manager.recall(
        query="失败 错误 问题",
        types=["episodic", "meta"],
        layers=["long_term"],
        limit=20,
    )
    # 分析模式
    insights = await llm.analyze("从以下经验中总结可以改进的地方:", failures)
    # 存为元记忆
    await manager.store(insights, layer="long_term", types=["meta", "procedural"],
                        importance=0.9)
```

---

## 九、与 games-deploy 项目的集成

`memoria` 作为独立库发布后，在 games-deploy 项目中的使用示例：

```python
# games-deploy/apps/npc_api/npc_memory.py
from memoria import MemoriaManager, MemoriaConfig

class NPCMemorySystem:
    """NPC 记忆系统的薄封装层"""

    def __init__(self, npc_id: str, db_path: str):
        self.npc_id = npc_id
        self.manager = MemoriaManager(config=MemoriaConfig(
            stores={
                "working":    DictStoreConfig(max_items=100, ttl_seconds=900),
                "short_term": MySQLStoreConfig(host="localhost", port=3306, database=db_path),
                "long_term":  MySQLStoreConfig(host="localhost", port=3306, database=db_path),
                "archive":    FileStoreConfig(base_dir=f"{db_path}_archive"),
            },
            policies={
                "decay": DecayPolicyConfig(
                    default_half_life_hours=168,  # 7天
                    forget_threshold=0.1,
                ),
            }
        ))

    async def handle_dialogue(self, player_id: str, message: str, context: dict):
        # 存玩家消息
        await self.manager.store(
            message,
            layer="short_term",
            types=["episodic", "dialogue"],
            owner_id=self.npc_id,
            session_id=player_id,
            context=context,
            importance=self._assess_importance(message),
        )

        # 检索 NPC 相关记忆
        memories = await self.manager.recall(
            query=message,
            layers=["working", "short_term", "long_term"],
            owner_id=self.npc_id,
            types=["episodic", "semantic", "relational", "affective"],
            limit=15,
        )

        # 构建 prompt → 调用 LLM → 存回复
        ...
```

框架不包含任何游戏逻辑。NPC 人设、世界观知识、对话上下文管理全部在上层通过 memoria 的标记系统和检索 API 实现。

---

## 十、开发路线

### Phase 1: Core MVP（约 1600 行）✅ 已完成

- [x] `MemoryRecord` 数据结构
- [x] `DictStore` + `MySQLStore`
- [x] `KeywordIndex` + `TemporalIndex`
- [x] `DecayPolicy`（半衰期衰减）
- [x] `MemoriaManager` 基础 API：`store()` / `recall()` / `forget()` / `remember()`
- [x] 标准库 + aiomysql 依赖
- [x] 基本测试覆盖（30 个测试）

### Phase 2: 全功能版本（约 4000 行增量）⏳ 规划中

- [ ] `SensoryMemoryStore` + `RedisStore` + `PostgresStore` + `FileStore`
- [ ] `EmbeddingIndex`（numpy 本地 + Qdrant 远端）
- [ ] `OpenAIEmbeddingProvider` + `LocalEmbeddingProvider`
- [ ] `ConsolidationPolicy`（含 LLM 摘要）+ `RetentionPolicy`
- [ ] `MemoryGraph`（三元组存储 + BFS 遍历 + MySQL 持久化）
- [ ] 注意力机制（focus/defocus）+ 类型系统落地（type_weights / 差异化字段）
- [ ] 层间迁移（L0→L1→L2↔L3→L4）
- [ ] 五管线检索分层（参考/画像/技能/情绪/约束）+ `MemoryContext`
- [ ] L3 类型路由（语义匹配型→Qdrant，结构化查询型→MySQL）
- [ ] `maintenance()` 全流程自动化

### Phase 3: Benchmark + 优化（约 500 行增量）⏳ 规划中

- [ ] LongMemEval-S + LoCoMo 评测套件
- [ ] Token 消耗对比（Memoria vs Mem0）
- [ ] 性能优化（批量 decay、索引持久化）
- [ ] LangChain Memory 适配器
- [ ] 使用模式验证（自我反思循环等）

### Phase 4: 生态集成（约 1200 行增量）⏳ 规划中

- [ ] CrewAI Memory 适配器
- [ ] REST API Server（FastAPI + Docker）
- [ ] TypeScript 客户端 SDK
- [ ] S3 / Parquet 存储后端
- [ ] 跨框架/跨语言集成测试

### Phase 5: 生产就绪（约 500 行增量）⏳ 规划中

- [ ] VitePress 文档站（中文 + English 双语）
- [ ] 安全审计（SQL 注入 / 路径遍历 / 输入校验）
- [ ] 性能压测报告
- [ ] GitHub Actions CI/CD
- [ ] PyPI 正式发布
- [ ] RBAC + 加密 + 审计日志（企业版）
