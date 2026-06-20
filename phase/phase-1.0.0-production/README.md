# 阶段 v1.0.0 — 生产就绪（第 9-10 周）

> 目标：文档站 + 安全审计 + 性能压测 + 双语文档 + 迁移 Organization + PyPI 正式发布
> 代码量：约 500 行增量（主要是文档和 CI/CD）
> 时间：2 周（约 9 天）
> 状态：未开始（依赖 v0.4.0 完成）

---

## 一、本阶段目标

从"开源项目"升级为"可信任的生产级产品"。核心是建立信任——文档、安全、性能、稳定性。

**完成标志：** GitHub Organization 上的 `memoria` 仓库 + PyPI 正式发布 + 完整文档站 + 安全审计通过。

---

## 二、任务清单

### 文档站（Day 1-3）

用 VitePress 搭建文档站，内容结构：

```
docs/
├── .vitepress/
│   └── config.js
├── index.md                    # 首页
├── guide/
│   ├── getting-started.md      # 5 分钟快速开始
│   ├── installation.md         # 安装指南（含所有可选依赖）
│   ├── configuration.md        # 完整配置参考
│   ├── layers.md               # 5 层记忆模型详解
│   ├── types.md                # 8 种记忆类型详解
│   ├── lifecycle.md            # 生命周期详解
│   └── best-practices.md       # 最佳实践
├── api/
│   ├── manager.md              # MemoriaManager API 参考
│   ├── record.md               # MemoryRecord 参考
│   ├── stores.md               # 存储引擎 API
│   ├── indexes.md              # 检索引擎 API
│   ├── policies.md             # 策略引擎 API
│   └── embedding.md            # 嵌入提供者 API
├── integrations/
│   ├── langchain.md            # LangChain 集成指南
│   ├── crewai.md               # CrewAI 集成指南
│   └── rest-api.md             # REST API 使用指南
├── advanced/
│   ├── custom-store.md         # 自定义存储后端
│   ├── custom-index.md         # 自定义检索引擎
│   ├── custom-policy.md        # 自定义策略
│   └── benchmark.md            # Benchmark 结果与方法
└── about/
    ├── comparison.md           # 竞品对比
    ├── roadmap.md              # 路线图
    └── contributing.md         # 贡献指南
```

| # | 内容 | 验收 |
|---|------|------|
| 1 | VitePress 项目初始化 + 配置 | `npm run dev` 能看到站点 |
| 2 | 首页 + 快速开始 + 安装指南 | 新用户能跟随文档 5 分钟跑起来 |
| 3 | 完整 API 参考（所有公开类和方法） | 每个方法有参数说明 + 示例 |
| 4 | 集成指南（LangChain + CrewAI + REST API） | 每篇含可运行的示例代码 |
| 5 | 高级指南（自定义 Store / Index / Policy） | 每篇含完整示例 |
| 6 | 竞品对比页 | 数据准确 |
| 7 | 英文版文档（翻译 + 校对） | 不低于中文版质量 |

### 安全审计（Day 3-4）

| # | 内容 | 验收 |
|---|------|------|
| 8 | SQL 注入检查：所有 MySQLStore 的查询是否用参数化 | 无字符串拼接 SQL |
| 9 | 输入校验：store/recall 的参数是否有长度/类型校验 | 恶意输入不崩溃 |
| 10 | .env 配置泄露检查 | 配置中的 API Key 不暴露在日志/错误信息中 |
| 11 | 依赖漏洞扫描：`pip-audit` | 无 known vulnerability |
| 12 | 文件路径遍历检查：FileStore 的路径拼接 | 无法通过构造 memory_id 读取任意文件 |

### 性能压测（Day 4-5）

| # | 场景 | 目标 |
|---|------|------|
| 13 | 单线程写入吞吐 | > 500 docs/s |
| 14 | 10 并发写入 | 无死锁，错误率 < 0.1% |
| 15 | 100 并发 recall（1 万条记忆库） | p50 < 20ms, p95 < 100ms |
| 16 | 100 万条记忆衰减（maintenance） | < 30s |
| 17 | 长时间运行稳定性（1 小时持续读写） | 无内存泄漏，无连接泄漏 |

| # | 内容 | 验收 |
|---|------|------|
| 18 | 压测脚本（用 `asyncio` + `httpx` / 直接用 Python 调 manager） | — |
| 19 | 执行压测 + 生成报告（含图表） | 所有指标达标 |
| 20 | 性能调优：根据压测结果修瓶颈 | 指标达标 |

### 企业版功能（Day 5-6）

| # | 内容 | 验收 |
|---|------|------|
| 21 | RBAC：用户/角色/权限模型（admin / read / write） | 权限检查生效 |
| 22 | 加密存储：敏感 memory 的 content 字段 AES 加密 | 数据库里是密文 |
| 23 | 审计日志：所有 store/recall/forget 操作记录到 audit log | 日志包含操作者、时间、操作类型 |

### CI/CD + 发布（Day 6-7）

| # | 内容 | 验收 |
|---|------|------|
| 24 | GitHub Actions CI：push → lint + test（3 个 Python 版本） | 全部通过 |
| 25 | GitHub Actions CD：tag → build → publish PyPI | `pip install memoria==1.0.0` 成功 |
| 26 | pre-commit hooks：ruff format + ruff check | 提交前自动检查 |

### 迁移 Organization（Day 7-8）

| # | 内容 | 验收 |
|---|------|------|
| 27 | 创建 GitHub Organization（如 `memoria-ai`） | — |
| 28 | Transfer 仓库：`fleg45/memoria` → `memoria-ai/memoria` | 旧 URL 301 重定向，star/issue 不丢 |
| 29 | 更新 `pyproject.toml` 的 URLs | 指向新 org |
| 30 | 更新文档站中所有链接 | 全部有效 |

### 正式发布（Day 8-9）

| # | 内容 | 验收 |
|---|------|------|
| 31 | CHANGELOG.md 整理（从 v0.1.0 到 v1.0.0） | 按版本列出变更 |
| 32 | Release Notes（v1.0.0 特别版） | 含核心亮点 + 升级指南 |
| 33 | PyPI 发布：`hatch publish` | `pip install memoria` 成功 |
| 34 | GitHub Release + tag `v1.0.0` | 页面正常 |
| 35 | 社交媒体官宣（V2EX / Reddit / HN / Twitter） | — |

---

## 三、v1.0.0 质量基线

| 维度 | 标准 |
|------|------|
| 功能完整性 | 12 维度功能矩阵全部绿灯 |
| 性能 | 100 并发检索 p95 < 100ms |
| 安全 | SQL 注入 / 路径遍历 / 输入校验 无问题 |
| 稳定性 | 1 小时持续读写无泄漏 |
| 文档 | 中文 + 英文双语文档站，覆盖所有 API |
| 测试 | 核心模块测试覆盖率 > 80% |
| CI/CD | push → lint → test → publish 全自动 |
| 分发 | PyPI 正式发布，`pip install memoria` 可用 |

---

## 四、验收标准

- [ ] 文档站上线（memoria-docs.vercel.app 或类似域名）
- [ ] 安全审计报告通过
- [ ] 性能压测报告已发布（含图表）
- [ ] CHANGELOG.md 完整
- [ ] PyPI 发布成功
- [ ] GitHub Organization 迁移完成
- [ ] CI/CD 全部绿灯
- [ ] 至少 1 篇正式官宣博客
- [ ] GitHub stars > 500（里程碑目标）

---

## 五、相关文件

```
phase-1.0.0-production/
├── README.md            # 本文件
└── logs/
    └── progress-YYYY-MM-DD.md
```
