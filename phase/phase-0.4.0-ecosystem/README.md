# 阶段 v0.4.0 — 生态集成（第 7-8 周）

> 目标：CrewAI 适配器 + REST API Server + TypeScript SDK，让非 Python 项目也能用
> 代码量：约 1200 行增量
> 时间：1.5 周（约 7.5 天）
> 状态：未开始（依赖 v0.3.0 完成）

---

## 一、本阶段目标

把 Memoria 从 "Python 库" 扩展为 "跨语言、跨框架的记忆基础设施"。本阶段结束后：
- Python 用户可以直接 `pip install` + 适配器对接 LangChain / CrewAI
- 非 Python 用户可以通过 REST API 使用
- TypeScript 用户有官方 SDK

---

## 二、任务清单

### CrewAI 适配器（Day 1）

CrewAI 的 Memory 接口和 LangChain 不同，需要单独适配。

```python
# from memoria.integrations.crewai import MemoriaCrewMemory

from crewai.memory import Memory
from crewai.memory.storage import Storage

class MemoriaCrewMemory(Memory):
    """CrewAI 兼容的记忆适配器"""

    def __init__(self, manager: MemoriaManager, crew_id: str):
        ...
        # 对接 CrewAI 的三种记忆：
        # - short_term:  → manager L2 层
        # - long_term:   → manager L3 层
        # - entity:      → manager L3 semantic 类型

    def search(self, query: str, limit: int = 10, score_threshold: float = 0.3):
        ...
```

| # | 内容 | 验收 |
|---|------|------|
| 1 | 实现 `MemoriaCrewMemory` | — |
| 2 | 对接 CrewAI short_term / long_term / entity 三种记忆 | 三种记忆分别正确存储和检索 |
| 3 | CrewAI 集成示例：多 Agent 团队共享 Memoria 记忆 | 跨 Agent 记忆共享正常 |

### REST API Server（Day 2-4）

用 FastAPI 把 MemoriaManager 的所有方法暴露为 HTTP API。这是给非 Python 项目用的。

```
POST   /api/v1/memories              # store
GET    /api/v1/memories              # recall (query params)
GET    /api/v1/memories/{id}         # get one
PUT    /api/v1/memories/{id}         # update
DELETE /api/v1/memories/{id}         # forget
POST   /api/v1/memories/{id}/remember  # remember
POST   /api/v1/maintenance           # trigger maintenance
GET    /api/v1/stats                 # stats
POST   /api/v1/export               # export
POST   /api/v1/import               # import
```

| # | 内容 | 验收 |
|---|------|------|
| 4 | FastAPI app 骨架 + `/health` | 服务启动，health 返回 200 |
| 5 | `POST /api/v1/memories` store 端点 | curl 测试通过 |
| 6 | `GET /api/v1/memories` recall 端点（支持 query + filters） | curl 测试通过 |
| 7 | 其余所有端点实现 | 全部 curl 测试通过 |
| 8 | OpenAPI 文档自动生成（FastAPI 自带） | `/docs` 可见 |
| 9 | API Key 认证中间件 | 无 Key 返回 401 |
| 10 | 速率限制中间件（可选） | 超限返回 429 |
| 11 | Dockerfile + docker-compose.yml | `docker compose up` 一键启动 |
| 12 | 性能测试：100 并发 recall，延迟 p95 < 200ms | — |

### 云端存储扩展（Day 3-4）

DESIGN.md L4 档案层支持 S3 / Parquet 等云端后端，本阶段补齐：

#### `store/s3_store.py` — S3Store

| # | 内容 | 验收 |
|---|------|------|
| 13 | 用 `boto3` 连接 AWS S3 / MinIO / 兼容 S3 的对象存储 | 连接成功 |
| 14 | 按时间分区：`s3://bucket/{layer}/YYYY/MM/DD/{memory_id}.json` | 分区正确 |
| 15 | 只追加（append-only），不修改已有对象 | PUT 新对象，从不覆盖 |
| 16 | 按时间范围查询：列出前缀 → 批量 GET → 反序列化 | 跨天查询正确 |
| 17 | 退役策略：超过保留期的对象自动转换存储类型（STANDARD → GLACIER）或删除 | 配置生效 |

#### `store/parquet_store.py` — ParquetStore

| # | 内容 | 验收 |
|---|------|------|
| 18 | 用 `pyarrow` 写 Parquet 文件，按天分区 | 文件生成 |
| 19 | 列存压缩（snappy/gzip），节省磁盘空间 | 文件大小明显小于 JSONL |
| 20 | 批量读取：`pq.read_table()` 加载整日数据 → 过滤 → 返回 | 查询延迟 < 100ms |
| 21 | 支持 DuckDB/ClickHouse 等 OLAP 引擎直接查询 Parquet 文件 | 外部查询正常 |

### TypeScript SDK（Day 4-6）

```typescript
// npm install memoria-client

import { MemoriaClient } from "memoria-client";

const client = new MemoriaClient({
  baseUrl: "http://localhost:8000",
  apiKey: "sk-xxx",
});

// Store
const id = await client.store({
  content: "User prefers TypeScript over Python",
  layer: "long_term",
  types: ["semantic", "social"],
});

// Recall
const memories = await client.recall({
  query: "language preference?",
  layers: ["long_term"],
  limit: 10,
});
```

| # | 内容 | 验收 |
|---|------|------|
| 22 | TypeScript 项目初始化（`npm init` + TypeScript 配置） | — |
| 23 | `MemoriaClient` 类，封装全部 REST API | 所有方法可用 |
| 24 | 类型定义：`MemoryRecord`, `StoreParams`, `RecallParams` 等 | TypeScript 类型检查通过 |
| 25 | 错误处理：HTTP 错误 → 类型化异常 | 网络错误不崩溃 |
| 26 | npm 包发布准备（package.json, README） | — |

### 集成测试（Day 6-7）

| # | 内容 | 验收 |
|---|------|------|
| 27 | 跨框架测试：LangChain Agent 和 CrewAI Agent 共享同一 Memoria 实例 | 两个框架能读写同一份记忆 |
| 28 | 跨语言测试：Python 写 → TypeScript 读（通过 REST API） | 数据一致 |
| 29 | S3/Parquet 后端集成测试 | 数据读写一致 |
| 30 | Docker 一键部署测试（含 MinIO 本地 S3 模拟） | `docker compose up` 后所有端点正常 |

---

## 三、验收标准

- [ ] CrewAI 适配器可用（附带示例代码）
- [ ] REST API Server 全部端点可用
- [ ] `/docs` 能看到完整的 OpenAPI 文档
- [ ] TypeScript SDK 覆盖所有 API
- [ ] S3 / Parquet 存储后端可用
- [ ] Docker Compose 一键启动（Memoria Server + Redis + Qdrant + MinIO 可选）
- [ ] 跨框架共享记忆测试通过
- [ ] 跨语言（Python/TypeScript）共享记忆测试通过
- [ ] 所有新增模块有基本文档

---

## 四、相关文件

```
phase-0.4.0-ecosystem/
├── README.md            # 本文件
└── logs/
    └── progress-YYYY-MM-DD.md
```
