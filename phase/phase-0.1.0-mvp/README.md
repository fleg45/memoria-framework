# 阶段 v0.1.0 — MVP（第 1-2 周）

> 目标：MemoriaManager 能 store / recall / forget / maintenance 的最小闭环
> 代码量：约 1600 行（含文档字符串）
> 时间：2 周（约 10 天）
> 状态：✅ 代码已完成（2026-06-10）/ ⏳ games-deploy 集成 + 并发测试 待完成

---

## 一、本阶段目标

用 MySQL + 关键词索引 + 半衰期衰减跑通整个链路。不公开，内部 dogfood 验证。

**完成标志：** 在 games-deploy 项目的 NPC API 中替换掉原有的简易记忆模块，用 MemoriaManager 跑起来。

---

## 二、任务清单

### 第 1 批：无依赖模块（Day 1）✅

| # | 文件 | 内容 | 验收 |
|---|------|------|------|
| 1 | `utils/hashing.py` | `hash_content(content) -> str`，SHA256 | ✅ str/dict/list 三种类型测试通过 |
| 2 | `utils/serialization.py` | `serialize_record()` / `deserialize_record()`，datetime ISO format | ✅ 往返测试：record → dict → record 字段完全一致 |
| 3 | `record.py` | `MemoryRecord` dataclass，所有字段 + 默认值 + `to_dict()` / `from_dict()` | ✅ 创建实例 → 序列化 → 反序列化 → 字段一致 |

### 第 2 批：配置系统（Day 1-2）✅

| # | 文件 | 内容 | 验收 |
|---|------|------|------|
| 4 | `config.py` | 所有 Config 类（`DictStoreConfig`, `MySQLStoreConfig`, `KeywordIndexConfig`, `TemporalIndexConfig`, `DecayPolicyConfig`, `MemoriaConfig`） | ✅ dataclass 默认值正确，中英文文档齐全 |

### 第 3 批：存储层（Day 2-4）✅

| # | 文件 | 内容 | 验收 |
|---|------|------|------|
| 5 | `store/base.py` | `AbstractMemoryStore` 抽象类，全部方法签名 + docstring | ✅ import 无报错 |
| 6 | `store/__init__.py` | 导出 `DictStore`, `MySQLStore` | ✅ |
| 7 | `store/dict_store.py` | `DictStore` 实现 | ✅ insert → get 一致；超容量淘汰正确；TTL 惰性过期正确 |
| 8 | `store/mysql_store.py` | `MySQLStore` 实现 | ✅ 建表 + InnoDB 引擎；insert → get 一致；content_hash 幂等；update 乐观锁；list_all 分页 |

### 第 4 批：检索层（Day 4-6）✅

| # | 文件 | 内容 | 验收 |
|---|------|------|------|
| 9 | `index/base.py` | `AbstractMemoryIndex` 抽象类 | ✅ import 无报错 |
| 10 | `index/__init__.py` | 导出 `KeywordIndex`, `TemporalIndex` | ✅ |
| 11 | `index/keyword_index.py` | `KeywordIndex` 实现（jieba 分词 + 倒排索引 + BM25） | ✅ index → search 能找到插入的记忆；deindex 后搜不到；中文分词正确 |
| 12 | `index/temporal_index.py` | `TemporalIndex` 实现（bisect 排序列表） | ✅ 时间范围查询正确；recent_first 排序正确 |

### 第 5 批：策略层（Day 6-7）✅

| # | 文件 | 内容 | 验收 |
|---|------|------|------|
| 13 | `policy/base.py` | `AbstractMemoryPolicy` 抽象类 | ✅ import 无报错 |
| 14 | `policy/__init__.py` | 导出 `DecayPolicy` | ✅ |
| 15 | `policy/decay.py` | `DecayPolicy` 实现（半衰期 + recall_bonus + interference_penalty） | ✅ 模拟 7 天后 strength 正确下降；多次 recall 后 strength 增强；strength < 0.1 后 lifecycle = "forgotten" |

### 第 6 批：统一入口（Day 7-9）✅

| # | 文件 | 内容 | 验收 |
|---|------|------|------|
| 16 | `manager.py` | `MemoriaManager` 实现 | ✅ store → recall 能找到；forget 后 recall 找不到；remember 恢复后能找到；maintenance 执行衰减 |

**manager.py 已实现的方法：**

```python
class MemoriaManager:
    def __init__(self, config: MemoriaConfig): ...     # ✅ 按 config 创建各引擎实例
    async def store(self, ...) -> str: ...              # ✅ 构造 MemoryRecord → 写入 store → 更新 index
    async def recall(self, ...) -> list[MemoryRecord]:  # ✅ 并行检索各 index → RRF 融合 → 取 top-N
    async def forget(self, memory_id) -> bool: ...      # ✅ strength=0, lifecycle="forgotten", deindex
    async def remember(self, memory_id) -> bool: ...    # ✅ strength=importance*0.5, lifecycle="recorded", reindex
    async def update(self, memory_id, **kwargs) -> bool: ...  # ✅
    async def maintenance(self) -> dict: ...            # ✅ 遍历 active 记忆 → DecayPolicy.evaluate() → 写回
    async def stats(self) -> dict: ...                  # ✅ 各层 count + lifecycle 分布
```

### 第 7 批：验证（Day 9-10）✅

| # | 内容 | 验收 |
|---|------|------|
| 17 | 端到端测试：store → recall → forget → remember → maintenance | ✅ 30 测试全部通过（1.34s），含测试质量审计（3 个弱断言已修复） |
| 18 | 集成到 games-deploy 项目，替换 NPC 简易记忆模块 | ⏳ 待集成 |
| 19 | 修边 + 修复 | ✅ 10 个问题已修复（详见日志） |
| 20 | 测试质量审计 | ✅ 3 个假绿测试已修复（test_maintenance / test_decay_batch_interference / test_temporal_index_recency） |

---

## 三、DO NOT DO（本阶段明确不做）

- ❌ `redis_store.py` — 等 v0.2.0
- ❌ `file_store.py` — 等 v0.2.0
- ❌ `embedding/` 全部 — 等 v0.2.0
- ❌ `embedding_index.py` — 等 v0.2.0
- ❌ `consolidation.py` — 等 v0.2.0
- ❌ `retention.py` — 等 v0.2.0
- ❌ `memory_graph.py` — 等 v0.2.0
- ❌ LLM 调用 — 等 v0.2.0
- ❌ benchmark — 等 v0.3.0
- ❌ 外部发布 — 等 v0.3.0
- ❌ REST API — 等 v0.4.0

---

## 四、每日计划

| 天 | 任务 | 产出 | 状态 |
|----|------|------|------|
| Day 1 | hashing + serialization + record.py + config.py | 数据结构 + 配置体系 | ✅ |
| Day 2 | store/base.py + dict_store.py | 内存存储可用 | ✅ |
| Day 3 | mysql_store.py（建表 + insert + get） | 基本读写 | ✅ |
| Day 4 | mysql_store.py（update + delete + batch + list_all） | MySQL 完整实现 | ✅ |
| Day 5 | index/base.py + keyword_index.py | 关键词检索可用 | ✅ |
| Day 6 | temporal_index.py + policy/base.py + decay.py | 时序检索 + 衰减策略 | ✅ |
| Day 7 | manager.py（store + recall 基础链路） | 存→取跑通 | ✅ |
| Day 8 | manager.py（forget + remember + maintenance + stats） | 全部 API 可用 | ✅ |
| Day 9 | 端到端测试 + 集成 games-deploy | 实际项目跑通 | ✅（测试）/ ⏳（集成） |
| Day 10 | 修边 + 修复 + 文档字符串 + 日志记录 | 无遗留问题 | ✅ |
| Day 11 | 测试质量审计 + DESIGN.md 阶段文档对照 | 3 个假绿修复、阶段文档补全 | ✅ |

---

## 五、验收标准

- [x] `pip install -e .` 能成功安装
- [x] `from memoria import MemoriaManager` 正常
- [x] 默认配置（零参数）能创建 manager 并 store/recall
- [x] MySQL 数据库自动建表，`memoria` 数据库
- [x] store 100 条 → recall 能找到 → forget 后找不到 → remember 恢复
- [x] 模拟时间流逝后 maintenance 正确衰减 strength
- [ ] 10 并发 store 不出错（待测试）
- [ ] games-deploy NPC 对话中能正常使用（待集成）

---

## 六、已修复问题（11 个）

| # | 问题 | 根因 | 修复方案 |
|---|------|------|---------|
| 1 | f-string `'{}'` SyntaxError | Python 解析 `{}` 为空表达式 | 转义为 `'{{}}'` |
| 2 | TTL 瞬时过期 | `datetime.utcnow()` 生成 naive datetime | 全局替换为 `datetime.now(timezone.utc)` |
| 3 | KeywordIndex deindex 未 await | `async def index()` 内调用 `self.deindex()` 无 `await` | 提取同步 `_remove()` 方法 |
| 4 | TemporalIndex 同问题 | 同上 | 同上 |
| 5 | jieba 分词不一致 | 单字查询与上下文分词结果不同 | `cut_for_search` + 字符 bigram 保底 |
| 6 | 关键词大小写不匹配 | jieba 保留原大小写，英文分支统一小写 | 两分支均 lowercase |
| 7 | TemporalIndex 稀释关键词结果 | 无 time_range 时返回全部记录 | 仅在 time_range 明确传入时启用 |
| 8 | jieba3k import 失败 | pyproject.toml 改为 jieba3k 后 conda env pip 未同步 | 显式 `pip install jieba3k` |
| 9 | pytest-asyncio 未安装 | dev 依赖缺失 | `pip install pytest-asyncio` |
| 10 | 3 个测试断言过弱（假绿） | test_maintenance 仅检查 key 存在未验证实际衰减、test_decay_batch_interference 同一对象被覆盖导致比较无效、test_temporal_index_recency 仅比较首尾得分 | 分别改为：插入旧记忆验证 lifecycle="forgotten"、捕获 evaluate 前 strength 值、断言最新的 memory_id 排第一 |
| 11 | SQLite → MySQL 迁移 | 框架应支持多种数据库后端，需将默认存储从 SQLite 切换为 MySQL | 新增 `memoria/store/mysql_store.py`（aiomysql + 连接池），删除 `sqlite_store.py`，新增 `db_config.py` 集中管理连接参数（环境变量驱动），所有测试和文档同步更新 |

---

## 七、源文件清单

```
memoria/
├── __init__.py              # 公开 API 导出
├── config.py                # 6 个 Config dataclass
├── db_config.py             # MySQL 连接配置（环境变量驱动）
├── record.py                # MemoryRecord dataclass（30+ 字段）
├── manager.py               # MemoriaManager 统一入口（7 个核心 API）
├── utils/
│   ├── hashing.py           # SHA256 内容哈希
│   └── serialization.py     # 序列化/反序列化
├── store/
│   ├── base.py              # AbstractMemoryStore ABC
│   ├── dict_store.py        # DictStore（OrderedDict + TTL + 淘汰）
│   └── mysql_store.py       # MySQLStore（aiomysql + InnoDB + JSON 列）
├── index/
│   ├── base.py              # AbstractMemoryIndex ABC
│   ├── keyword_index.py     # KeywordIndex（jieba 分词 + BM25）
│   └── temporal_index.py    # TemporalIndex（bisect + recency）
└── policy/
    ├── base.py              # AbstractMemoryPolicy ABC
    └── decay.py             # DecayPolicy（半衰期 + 回忆奖励 + 干扰惩罚）

tests/
├── test_record.py           # 6 tests
├── test_store.py            # 8 tests (4 Dict + 4 MySQL)
├── test_index.py            # 5 tests
├── test_manager.py          # 6 tests
└── test_policy.py           # 5 tests
```

---

## 八、相关文件

```
phase-0.1.0-mvp/
├── README.md                       # 本文件
└── logs/
    └── progress-2026-06-10.md      # Day 10-11 日志（完成 + 补充）
```

---

## 九、测试质量审计结果

对 30 个测试断言逐一审查，发现 3 个弱断言（假绿）全部修复：

| 测试 | 原始断言 | 问题 | 修复后断言 |
|------|---------|------|-----------|
| `test_maintenance` | `assert "decayed" in result` | 只检查 key 存在，maintenance 不干活也通过 | 插入 created_at=60 天前的记录 → maintenance → 断言 lifecycle=="forgotten" |
| `test_decay_batch_interference` | `assert single.strength > batch_result.strength` | evaluate_batch 会原地覆盖同一对象，两者读到相同值 | 先捕获 single_strength 再执行 evaluate_batch，对比两次结果 |
| `test_temporal_index_recency` | `assert scores[0] >= scores[-1]` | 首尾比较不验证排序正确性 | `assert results[0][0] == r2.memory_id`，精确断言最新记忆排第一 |

其余 27 个测试断言经审查全部有效，无假绿。
