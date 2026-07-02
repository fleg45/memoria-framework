# 阶段 v0.3.0 — Benchmark + 优化（第 5-6.5 周）

> 目标：用 benchmark 数据证明架构优势，对外首发
> 代码量：约 500 行增量（主要是 benchmark 脚本 + LangChain 适配器）
> 时间：2 周（约 9 天）
> 状态：**进行中**（R@5=78.52%, NDCG@5=71.18%, BM25 召回天花板=95.0%）

---

## 一、本阶段目标

这是 Memoria 从"内部项目"变为"对外产品"的关键阶段。核心产出是三样东西：
1. **Benchmark 数据** — 在 LongMemEval-S 和 LoCoMo 上的得分
2. **成本对比文章** — "Memoria 零 LLM 模式的 token 成本仅为 Mem0 的 20%"
3. **LangChain 适配器** — 让 LangChain 用户能直接用 Memoria

---

## 二、Benchmark 计划

### 2.1 评测数据集

| 数据集 | 规模 | 评测指标 | 目标值 | 竞品参考 |
|--------|------|----------|--------|----------|
| **LongMemEval-S** | 500 问题 | R@5, NDCG@5 | > 85% | Mem0: 94.4%, AgentMemory: 95.2% |
| **LoCoMo**（子集） | 500 问题 | R@5 | > 75% | Mem0: 92.5% |
| 自定义中文对话记忆 | 200 问题 | R@5 | > 80% | 无竞品（中文空白） |

### 2.2 评测维度

| 维度 | 测试内容 | Memoria 特有优势 |
|------|----------|-----------------|
| 语义检索 | 查询含义相近但用词不同的记忆 | 向量索引 + BM25 互补 |
| 时序检索 | "上周发生了什么" 类问题 | TemporalIndex 专门优化 |
| 衰减遗忘 | 低重要性记忆是否被正确遗忘 | DecayPolicy 是核心能力 |
| 跨会话 | 会话 A 存储，会话 B 召回 | 5 层持久化 |
| 零 LLM vs LLM | 无 LLM 摘要和有 LLM 摘要的召回差距 | 证明零成本模式可用 |

### 2.3 Benchmark 脚本

创建 `benchmarks/` 目录：

```
benchmarks/
├── longmemeval_s/
│   ├── run.py              # 跑 LongMemEval-S 评测
│   ├── prepare_data.py     # 数据预处理
│   └── results/            # 结果输出
├── locomo/
│   ├── run.py
│   └── prepare_data.py
├── custom_chinese/
│   ├── dataset.json        # 自建中文评测集
│   └── run.py
├── cost_comparison/
│   ├── token_counter.py    # Token 消耗对比脚本
│   └── compare_mem0.py     # 与 Mem0 的成本对比
└── common/
    ├── metrics.py           # R@K, NDCG, MRR 计算
    └── reporter.py          # 结果报告生成
```

### 2.4 Benchmark 任务

| # | 内容 | 验收 |
|---|------|------|
| 1 | 搭建 LongMemEval-S 评测环境：下载数据集 + 评估脚本 | 能成功运行并出分 |
| 2 | 用 Memoria 默认配置（MySQL + keyword + temporal，无 LLM）跑 LongMemEval-S | 获得基线分数 |
| 3 | 启用 embedding_index（本地 bge-small）跑 LongMemEval-S | 对比向量索引的提升 |
| 4 | 启用 LLM 摘要模式跑 LongMemEval-S | 对比 LLM 摘要的提升 |
| 5 | 切换到 Qdrant 后端跑 LongMemEval-S | 对比 Qdrant vs numpy 的差异 |
| 6 | RRF 融合权重调优：grid search `k` 参数 | 找到最优 k 值 |
| 7 | LoCoMo 子集评测（同上流程） | 获得 LocCoMo 分数 |
| 8 | 自建 200 条中文记忆评测集 + 跑分 | 中文场景基准 |
| 9 | Token 消耗对比脚本：同任务 Memoria vs Mem0 的 LLM token 消耗 | 量化成本差异 |

---

## 三、性能优化

| # | 内容 | 验收 |
|---|------|------|
| 10 | 批量 decay 优化：用 SQL 批量更新 `strength` 字段，而非逐条读-算-写 | 10000 条 decay < 1s |
| 11 | 索引持久化：KeywordIndex 的倒排索引序列化到 MySQL，重启后不重建 | 重启后首次检索 < 50ms（不需重建索引） |
| 12 | MySQLStore 查询优化：EXPLAIN 检查所有查询是否走索引 | 全部走索引 |
| 13 | embedding 批量推理优化：sentence-transformers 的 batch_size 调优 | 找到最优 batch_size |

---

## 四、LangChain 适配器

```python
# from memoria.integrations.langchain import MemoriaMemory

from langchain.memory import BaseMemory
from memoria import MemoriaManager

class MemoriaMemory(BaseMemory):
    """LangChain 兼容的记忆适配器"""

    def __init__(self, manager: MemoriaManager, session_id: str, ...):
        self.manager = manager
        self.session_id = session_id

    @property
    def memory_variables(self) -> list[str]:
        return ["chat_history", "relevant_context"]

    def load_memory_variables(self, inputs: dict) -> dict:
        # 调 manager.recall() 获取相关记忆
        ...

    def save_context(self, inputs: dict, outputs: dict) -> None:
        # 调 manager.store() 保存对话
        ...

    def clear(self) -> None:
        # 调 manager.maintenance() 清理
        ...
```

| # | 内容 | 验收 |
|---|------|------|
| 14 | `MemoriaMemory` 类实现 `BaseMemory` 接口 | `load_memory_variables` 和 `save_context` 正常 |
| 15 | 集成示例：LangChain ConversationChain + MemoriaMemory | 多轮对话记忆正常 |

---

## 五、使用模式验证

| # | 内容 | 验收 |
|---|------|------|
| 15a | 自我反思循环（Pattern 3）：查失败经验 → LLM 分析失败模式 → 存为 meta 记忆 → 生成约束/策略建议 | 端到端：手动注入 3 条失败记忆 → reflect() → 输出正确的 avoidance 约束 |
| 15b | 跨会话知识积累（Pattern 2）：会话 A 存储 → 会话 B 召回 | 跨会话记忆一致性 |
| 15c | Agent 对话循环（Pattern 1）端到端验证：多轮对话中 store → recall → 五管线消费 → LLM 生成 | 10 轮对话不丢记忆，管线输出正确 |

---

## 六、对外首发准备

| # | 内容 | 验收 |
|---|------|------|
| 16 | 技术博客：《Memoria：轻量级 Agent 记忆框架，零 LLM 成本起步》 | 含 benchmark 图表 + 竞品对比表 |
| 17 | README.md 全面更新：安装方式、快速开始、API 文档链接 | 新用户 5 分钟能跑起来 |
| 18 | 中文版 README（README_zh.md） | 内容与英文版对齐 |
| 19 | V2EX / Reddit r/LocalLLaMA / Hacker News 发帖 | — |

---

## 七、核心指标目标

| 指标 | v0.2.0 基线 | v0.3.5 当前 | v0.3.0 目标 | 竞品参考 |
|------|------------|------------|------------|----------|
| LongMemEval-S R@5 | — | **78.52%** | > 85% | Mem0: 94.4% |
| LongMemEval-S NDCG@5 | — | **71.18%** | — | — |
| BM25 召回天花板 | — | **95.0%** | — | — |
| CE+LLM 排序损失 (BM25→R@5) | — | **-16.5pp** | — | — |
| LoCoMo R@5 | — | 未跑 | > 75% | Mem0: 92.5% |
| 检索延迟（本地 1 万条） | — | ~0.3 q/s (LLM) | < 50ms | — |
| 写入吞吐（批量） | — | ~250 docs/s | > 500 docs/s | — |
| 零 LLM 模式 vs LLM 模式的召回差距 | — | 未测 | < 15% | — |
| Memoria token 消耗 vs Mem0 | — | 未测 | < 20% | — |

### Benchmark 进展

LongMemEval-S R@5 提升轨迹:

| 版本 | 日期 | 配置 | R@5 | NDCG@5 |
|------|------|------|:---:|:---:|
| v0.3.2 (V11) | 6/26 | BM25 + LLM rerank | 75.36% | — |
| v0.3.3 (V15d) | 6/29 | BM25 + time-aware CE + LLM fine | 77.72% | 69.84% |
| v0.3.4 (V19) | 6/30 | CE+LLM + KU update-signal + 简洁TR prompt | 77.22% | 69.96% |
| v0.3.5 (V23) | 7/2 | **MiniLM-L-12-v2 CE** (12层) | **78.52%** ★ | **71.18%** ★ |

**BM25 召回天花板 (D1)**: 95.0% — 仅 25/500 题答案不在 BM25 池中。
排序损失 = 95.0% - 78.5% = **16.5pp**。瓶颈在 CE+LLM 排序质量，不在召回。 |

各类型 R@5 (V23):

| 类型 | n | R@5 | NDCG@5 |
|------|------|:---:|:---:|
| multi-session | 133 | 76.44% | 0.6905 |
| temporal-reasoning | 133 | 73.31% | 0.6404 |
| knowledge-update | 78 | 76.45% | 0.6523 |
| single-session-user | 70 | 90.00% | 0.8789 |
| single-session-assistant | 56 | 87.50% | 0.8404 |
| single-session-preference | 30 | 72.78% | 0.6479 |

已确认有效改进:
- **CE 模型升级**: MiniLM-L-6-v2 → MiniLM-L-12-v2 (128MB, 12层), +1.84pp (76.68%→78.52%), 统计显著
- **KU update-signal CE 前缀**: +7.32pp (69.55% → 76.87%)，4 次实验稳定复现
- **简洁 TR prompt**: 移除时间约束注入，TR NDCG 历史最高

已排除方向: CE skip TR (有害 -7pp), TR CE pool 30→50 (无效), Prompt 增强 distractor (有害 -10pp), MS 实体跨会话扩展 (无效 -1.1pp), TR 时间距离标注 (无效)

**D1 重大发现**: BM25 召回天花板 95.0%，仅 25 题答案不在池中。之前 H2/H3/召回上限调整均在优化错误的方向。真正瓶颈是 CE+LLM 排序质量（16.5pp 损失）。

详见 `logs/progress-2026-07-02.md`。

---

## 八、验收标准

- [ ] LongMemEval-S R@5 > 85%
- [ ] LoCoMo 子集 R@5 > 75%
- [ ] 中文记忆评测 R@5 > 80%
- [ ] 所有优化项的性能指标达标
- [ ] LangChain 适配器可用（附带示例代码）
- [ ] benchmark 对比文章已发布
- [ ] README 更新完毕，新用户能 5 分钟上手
- [ ] 对外首发完成（至少 1 个技术社区发帖）

---

## 九、相关文件

```
phase-0.3.0-benchmark/
├── README.md            # 本文件
└── logs/
    ├── progress-2026-06-26.md  # v0.3.2 实验记录
    ├── progress-2026-06-28.md  # v0.3.3 CE+LLM 实验记录
    ├── progress-2026-06-29.md  # v0.3.3 V15d/V15e/V15f 实验记录
    └── progress-2026-06-30.md  # v0.3.4 V16-V19 实验记录
```
