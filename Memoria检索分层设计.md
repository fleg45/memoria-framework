# Memoria 检索分层设计 — 从 RAG 到结构化记忆上下文

> 版本: v0.2.0 设计参考
>
> 核心论点: 记忆的不同类型在检索过程中应进入不同管线，而不是统一打平为 prompt 段落。
> RAG 把记忆当成"要读的文档"。分层记忆把记忆当成"系统的不同组成部分"。

---

## 一、RAG 的问题

```
当前 RAG 模型:

  recall("部署的bug怎么修")
      │
      ▼
  各种记忆混在一起 → RRF排序 → top-10 → 全塞进 prompt
      │
      语义记忆 "Docker是..."
      情景记忆 "上周用户问过..."
      社交记忆 "用户喜欢简洁回答"
      程序记忆 "部署流程: build→push→apply"
      情感记忆 "用户当时很沮丧"
      │
      ▼
  全部变成 context 段落, LLM 自己判断怎么用

五类浪费:
  1. "用户喜欢简洁回答" → 不应该是一条 context, 应该改变 system prompt
  2. "部署流程: build→push→apply" → 不应该是一段文本, 应该是一个可执行工具
  3. "用户当时很沮丧" → 不应该参与 BM25 排序, 应该调整回答策略
  4. "方案X在这个问题上失败过3次" → 不应该混在上下文里等LLM注意, 应该是硬约束
  5. "User_B只有读权限" → 把性格、技能、情绪和历史事实混在一起让LLM自己分辨, 浪费token且不可靠
```

---

## 二、分层检索模型

```
recall("部署的bug怎么修")
      │
      ▼
检索 + 类型分流 → 不同类型进不同管线
      │
      ├── 参考信息层 → prompt context       [episodic, semantic, spatial]
      ├── 用户画像层 → system prompt 调整     [social]
      ├── 技能激活层 → 可执行工具/workflow    [procedural]
      ├── 情绪调节层 → 回答策略/语气          [affective]
      └── 约束层     → 行为护栏               [meta, relational]
```

### 核心数据结构: MemoryContext

```python
@dataclass
class MemoryContext:
    """recall() 的结构化输出, 不同消费者各取所需"""

    # 层1: 参考信息 — 注入 prompt 作为上下文
    reference: list[MemoryRecord]       # episodic + semantic + spatial

    # 层2: 用户画像 — 修改 system prompt
    profile: UserProfile                # 从 social 聚合而来

    # 层3: 激活技能 — 可执行的工作流/工具
    active_skills: list[Skill]          # 从 procedural 编译而来

    # 层4: 情绪状态 — 调整回答策略
    emotional_state: EmotionalState     # 从 affective 聚合而来

    # 层5: 约束条件 — 行为护栏
    constraints: list[Constraint]       # 从 meta + relational 提取而来
```

---

## 三、五层详解

### 层1: 参考信息 (Reference)

```
═══════════════════════════════════════════════════════════════
来源类型: episodic + semantic + spatial
检索方式: KW + Temporal + Embedding → RRF
产出:     list[MemoryRecord], 按相关度排序
用途:     直接拼入 prompt 作为 "相关记忆: ..."
═══════════════════════════════════════════════════════════════

  例:
  - (episodic) "用户上周三报告了部署阶段的 OOM 错误"
  - (semantic) "OOM 通常由 JVM 堆内存不足或容器内存限制引起"
  - (spatial) "Dockerfile 在 src/deploy/Dockerfile, JVM 参数在第 12 行"

  注入方式:
    系统: "以下是与此问题相关的历史记忆, 请在回答时参考:"
    1. ...
    2. ...

  处理流程:
    1. 并行检索 (KW + Temporal + Embedding)
    2. RRF 融合 → 排序
    3. 后过滤 (strength / lifecycle / time_range)
    4. 取 top-N → 格式化为 prompt 段落
    5. 产出: 格式化文本块

  关键: 这是唯一直接进入 prompt context 的记忆层
```

---

### 层2: 用户画像 (Profile)

```
═══════════════════════════════════════════════════════════════
来源类型: social
检索方式: 按 owner_id 聚合 L3 social 记忆 → 编译为结构化画像
产出:     UserProfile 对象
用途:     修改 system prompt 的语调和格式偏好
触发:     session 开始时全量加载到 L1 缓存, 不参与每次 recall
         仅在新 social 记忆写入时增量更新
═══════════════════════════════════════════════════════════════

  原始 social 记忆:
  - "用户偏好简洁的代码示例"
  - "用户习惯先给结论再展开"
  - "用户是后端工程师, 熟悉 Go 和 K8s"
  - "用户不喜欢过度解释基础概念"
  - "用户信任此 Agent, trust_level=0.85"

  编译后的 UserProfile:
  {
    "role": "backend_engineer",
    "expertise": ["Go", "K8s", "Docker"],
    "preferences": {
      "response_style": "concise_code_examples",    # 先代码后解释
      "explanation_depth": "assume_expert",          # 不解释基础概念
      "code_language": "go",                         # 示例优先用 Go
      "structure": "conclusion_first"                # 先结论再展开
    },
    "trust_level": 0.85,
    "permissions": "read_write"
  }

  注入方式 (不在 prompt 里, 在构建 system prompt 阶段):
    系统: "你正在协助一位后端工程师。回答时:
            - 使用 Go 代码示例
            - 先给结论再展开
            - 不要解释 Docker/K8s 基础概念
            - 保持简洁, 避免冗长"

  编译逻辑:
    多条 social 记忆按 preference_type 分组 →
    同组内取 observed_count 最高、confidence 最高的值 →
    冲突时取最近写入的

  加载时机:
    session 启动时: profile = await manager.load_profile(owner_id)
    → L3 social 全量聚合 → 缓存在 L1 工作记忆中
    → 后续 recall() 直接从 L1 读, 不再重复聚合

  增量更新:
    当 store(types=["social"], ...) 写入新偏好 →
    检查是否与当前 profile 冲突 →
    更新 profile 对应字段 + 刷新 L1 缓存

  与 RAG 的区别:
    RAG: 偏好是一条文本 "用户喜欢简洁代码", 混在 top-10 里可能排第 8
    分层: 偏好是结构化配置, 直接控制 system prompt, 每次对话始终生效
```

---

### 层3: 激活技能 (Active Skills)

```
═══════════════════════════════════════════════════════════════
来源类型: procedural
检索方式: KW + 条件匹配 → 匹配当前上下文 → 编译为可执行 Skill
产出:     list[Skill]
用途:     作为可调用工具注入 agent 的工具列表, 不是文本
═══════════════════════════════════════════════════════════════

  原始 procedural 记忆:
  - {
      "workflow": "docker_deploy",
      "steps": [
        "docker build -t {image}",
        "docker push {image}",
        "kubectl apply -f {manifest}"
      ],
      "condition": "当前任务涉及容器部署",
      "success_rate": 0.92
    }
  - {
      "workflow": "oom_diagnosis",
      "steps": [
        "kubectl top pods",
        "kubectl describe pod {name}",
        "检查 JVM -Xmx 参数"
      ],
      "condition": "错误信息包含 'OOM' 或 'OutOfMemory'",
      "success_rate": 0.88
    }
  - {
      "workflow": "rollback",
      "steps": [
        "kubectl rollout undo deployment/{name}",
        "kubectl rollout status deployment/{name}"
      ],
      "condition": "部署后出现问题需要回滚",
      "success_rate": 0.95
    }

  匹配逻辑:
    query 包含 "部署" + "bug" + 当前上下文是部署阶段
    → 命中: docker_deploy (部署相关)
    → 命中: oom_diagnosis (bug可能与OOM相关, condition匹配)
    → 命中: rollback (修bug可能需要回滚)

  匹配算法:
    1. KeywordIndex.search(query) → 候选 procedural 记录
    2. 对每条候选, 检查 condition 是否与当前上下文匹配:
       - 关键词匹配: "OOM" in error_message → oom_diagnosis
       - 阶段匹配: 当前在 "deploy" 阶段 → docker_deploy
       - 状态匹配: 部署后 + 有bug → rollback
    3. 按 (condition_match_score × 0.6 + keyword_score × 0.2 + success_rate × 0.2) 排序
    4. 取 top-5

  编译后的 Skill:
  [
    {
      "name": "oom_diagnosis",
      "description": "诊断容器 OOM 错误",
      "steps": [
        {"index":1, "action":"kubectl top pods", "expected_output":"资源使用列表"},
        {"index":2, "action":"kubectl describe pod {name}", "expected_output":"事件和状态"},
        {"index":3, "action":"检查 JVM -Xmx 参数", "expected_output":"内存配置值"}
      ],
      "parameters": {"name": "来自查询中提取的 pod 名称"},
      "success_rate": 0.88,
      "trigger_condition": "错误含 OOM"
    },
    {
      "name": "docker_deploy",
      "description": "标准 Docker 部署流程",
      "steps": [...],
      "parameters": {"image": "...", "manifest": "..."},
      "success_rate": 0.92
    }
  ]

  注入方式:
    方式A (Agent 框架):
      for skill in ctx.active_skills:
          agent.register_tool(skill.as_function_tool())
      # skill 变成 LLM 可调用的 function

    方式B (无 Agent 框架):
      系统: "以下工作流可能与当前问题相关, 你可以建议用户执行:
             - oom_diagnosis: kubectl top pods → describe pod → 检查 JVM 参数
             - rollback: kubectl rollout undo deployment/{name}"

  与 RAG 的区别:
    RAG:    "部署流程是 docker build → push → apply"  ← 一段文本, LLM 自己理解
    Skill:  agent.tools["docker_deploy"].run(image="app:v2")  ← 可执行, 有返回值, 可追踪

  Skill 生命周期:
    使用后: skill.success_rate 更新 (成功+1 或 失败-0.1)
    多次失败: skill 被标记为 deprecated, 不再激活
    积累足够成功后: skill.importance 提升, 更难被衰减遗忘
```

---

### 层4: 情绪状态 (Emotional State)

```
═══════════════════════════════════════════════════════════════
来源类型: affective
检索方式: 按 owner_id + session_id 聚合最近 N 条 affective → 计算趋势
产出:     EmotionalState 对象
用途:     调整回答策略, 不影响检索排序
═══════════════════════════════════════════════════════════════

  原始 affective 记忆 (最近 10 条):
  - {valence: -0.2, arousal: 0.3, label: "mild_frustration"}
  - {valence: -0.5, arousal: 0.6, label: "frustration"}
  - {valence: -0.7, arousal: 0.8, label: "high_frustration"}
  → 趋势: valence 持续下降, arousal 持续上升 → 用户越来越烦躁

  编译后的 EmotionalState:
  {
    "current": {"valence": -0.7, "arousal": 0.8, "label": "high_frustration"},
    "trend": "deteriorating",            # improving / stable / deteriorating
    "trend_detail": {
      "valence_slope": -0.25,             # 每轮变化
      "arousal_slope": 0.25,
      "data_points": 3
    },
    "trigger_pattern": "反复编译错误",    # 从多次 affective 的 trigger_event 聚合
    "suggested_strategy": "calm_first"    # 先安抚, 给确定性的简单方案
  }

  趋势计算:
    slope = (最近N条的线性回归斜率)
    slope < -0.1 × N → "deteriorating"
    slope > 0.1 × N  → "improving"
    否则              → "stable"

  策略映射:
    trend == "deteriorating" →
      系统: "用户当前情绪持续低落。策略调整:
              - 优先给一定能解决的简单方案
              - 不要给多个选项让用户选 (增加认知负担)
              - 先承认问题的烦人之处再给解决方案
              - 如果成功解决, 主动总结进展来提升用户信心"

    trend == "improving" →
      系统: "用户情绪在好转。可以适当引入更复杂的优化方案。"

    trend == "stable" + valence < -0.5 →
      系统: "用户目前比较沮丧但没有恶化。正常回答, 但语气可以稍微温和一些。"

    arousal > 0.8 (无关心情好坏, 高度激动) →
      系统: "用户处于高度激动状态。回答要简短明确, 避免大段文字。"

  注入方式:
    不在 prompt context 里, 直接修改 system prompt 的 "回答策略" 段落
```

---

### 层5: 约束条件 (Constraints)

```
═══════════════════════════════════════════════════════════════
来源类型: meta + relational
检索方式: meta 查过去失败/教训, relational 查权限/信任/依赖关系
产出:     list[Constraint]
用途:     硬性阻止某些行为, 不是 "建议" 而是 "禁止"
═══════════════════════════════════════════════════════════════

  原始 meta 记忆:
  - "上次尝试直接修改生产环境配置来解决 bug, 导致服务中断 10 分钟"
  - "方案 X (增加内存限制) 在类似问题上失败过 3 次, 原因是不解决根本原因"
  - "用户对'删除数据库'操作极其敏感, 提到过 2 次"

  原始 relational 记忆:
  - "User_B 只有 read 权限, 不能执行写操作"
  - "prod_db 被 3 个服务依赖, 修改其配置需要通知 A 和 B"

  编译后的 Constraint:
  [
    {
      "type": "prohibition",
      "rule": "不要直接修改生产环境配置",
      "reason": "上次导致服务中断 10 分钟 (2026-06-10)",
      "severity": "hard",
      "source_memory": "mem_uuid_001"
    },
    {
      "type": "avoidance",
      "rule": "避免推荐'增加内存限制'方案",
      "reason": "在类似问题上失败 3 次, 是治标不治本",
      "severity": "soft",
      "unless": "其他方案都不可行时作为最后手段",
      "source_memory": "mem_uuid_002"
    },
    {
      "type": "permission_check",
      "rule": "User_B 没有写权限, 涉及修改操作需要先确认",
      "severity": "hard",
      "source_memory": "mem_uuid_003"
    },
    {
      "type": "notification",
      "rule": "修改 prod_db 配置前必须通知服务 A 和服务 B",
      "reason": "这两个服务依赖 prod_db",
      "severity": "hard",
      "source_memory": "mem_uuid_004"
    }
  ]

  约束类型:

    prohibition:
      硬禁止, 违反直接拦截
      例: "不要直接修改生产环境配置"
      触发: agent plan 生成后, 执行前检查

    avoidance:
      软规避, 优先避免但允许例外
      例: "避免推荐方案 X"
      触发: 注入 system prompt 作为 "注意事项"

    permission_check:
      权限验证, 操作前确认
      例: "User_B 无写权限"
      触发: 工具调用前检查权限映射表

    notification:
      通知义务, 操作前后告知
      例: "修改前必须通知 A 和 B"
      触发: 相关操作前弹确认或自动发通知

  注入方式:
    硬约束 (prohibition / permission_check):
      → 在 agent plan → execute 之间插入拦截器
      → 如果 LLM 生成的计划违反硬约束, 直接拒绝并告知原因
      → 不依赖 LLM 自己注意

    软约束 (avoidance):
      → 注入 system prompt "注意事项" 段落
      → LLM 自行判断, 但会在上下文中看到

    通知约束 (notification):
      → 在相关工具执行前后触发 hook

  约束的生命周期:
    meta 来源: 随着新成功/失败经验积累, 自动更新
    relational 来源: 随着权限/信任关系变化, 自动更新
    每条约束有 source_memory → 可以追溯 "为什么有这个约束"
    约束过时可以手动 dismiss → 对应 meta 记忆标记为 superseded
```

---

## 四、完整检索流程

```
manager.recall(query, layers, types, filters, limit)
  │
  ├─→ 阶段1: 查询意图解析
  │     检测时间意图 / 语义意图 / 精确意图
  │     → 输出各索引权重调整
  │
  ├─→ 阶段2: 并行检索
  │     ├─→ L1 全量扫描 (<200 条)
  │     ├─→ L2 KW + Temporal (MySQL)
  │     │      (procedural 走 KW+条件匹配, relational 走 Graph)
  │     └─→ L3 KW + Temporal + Embedding (Qdrant + MySQL)
  │            (procedural/relational/meta 走 MySQL, 其余走 Qdrant)
  │
  ├─→ 阶段3: RRF 融合
  │     跨索引、跨后端、跨层统一排名
  │     RRF_score(d) = Σ 1/(k + rank_i(d))
  │
  ├─→ 阶段4: 类型分流 ← 关键分叉点
  │     │
  │     ├─→ episodic + semantic + spatial → 参考信息管线
  │     ├─→ social                        → 用户画像管线
  │     ├─→ procedural                    → 技能激活管线
  │     ├─→ affective                     → 情绪状态管线
  │     └─→ meta + relational             → 约束条件管线
  │
  ├─→ 阶段5: 各管线独立处理
  │     │
  │     ├─→ 参考信息管线:
  │     │     后过滤 → top-N → 格式化为 prompt 段落
  │     │     产出: str (直接拼入 prompt)
  │     │
  │     ├─→ 用户画像管线:
  │     │     从 L1 缓存读取 profile (session 启动时已加载)
  │     │     如果缓存过期 → 从 L3 重新聚合
  │     │     产出: UserProfile → 修改 system prompt
  │     │
  │     ├─→ 技能激活管线:
  │     │     KW 搜索 procedural → condition 匹配当前上下文
  │     │     → 编译为 Skill → 去重 → 按 success_rate 排序
  │     │     产出: list[Skill] → 注册到 agent 工具列表
  │     │
  │     ├─→ 情绪状态管线:
  │     │     聚合最近 10 条 affective → 线性回归计算趋势
  │     │     → 选择对应回答策略
  │     │     产出: EmotionalState → 调整 system prompt
  │     │
  │     └─→ 约束条件管线:
  │           meta: 查失败/教训 → 编译为 prohibition/avoidance
  │           relational: 查权限/依赖 → 编译为 permission/notification
  │           产出: list[Constraint] → 硬约束拦截 / 软约束注入 prompt
  │
  ├─→ 阶段6: 副作用更新
  │     ├─→ 参考信息 top-N: access_count += 1
  │     ├─→ 激活的 skill: access_count += 1 (后续可能更新 success_rate)
  │     └─→ 其他管线: 不更新 access_count (它们是聚合产物, 不是单条检索命中)
  │
  └─→ 阶段7: 返回 MemoryContext (结构化对象)
```

---

## 五、管线触发策略

并非每次 recall 都跑全部五条管线:

```
管线            触发时机                    频率        耗时
────────────────────────────────────────────────────────────
参考信息        每次 recall()               每次        < 100ms (正常检索)
用户画像        session 启动 + social 写入   极少        加载: ~200ms / 增量: ~5ms
技能激活        每次 recall()               每次        < 30ms (KW + 条件匹配, 不走向量)
情绪状态        每 5 轮 或 检测到情绪词      低频        < 10ms (聚合最近 N 条)
约束条件        session 启动 + meta/rel 写入  极少        加载: ~50ms / 增量: ~5ms
```

**用户画像为什么不每次检索:**

```
用户画像 = 该用户所有 social 记忆的聚合

如果每次 recall 都聚合:
  - 需要读 L3 的所有 social 记忆 (可能几百条)
  - 需要做编译推理 (preference_type 分组 → 取最高 confidence)
  - 但 99% 的情况下, 用户画像在上一次 recall 之后没变过

正确做法:
  session 启动时: 全量聚合 → 缓存在 L1
  store(types=["social"], ...) 时: 增量更新缓存
  recall() 时: 直接从 L1 读缓存, O(1)
```

**情绪状态同理:**
- 最近 10 条 affective 已经在 L1/L2 里
- 如果有新的 affective 写入, 重新计算趋势
- 不需要每次 recall 都算

---

## 六、与 Agent 的集成

```python
class MemoriaAgent:
    def __init__(self, manager: MemoriaManager):
        self.manager = manager
        self.profile = None          # 会话级缓存 → L1
        self.active_skills = []      # 本轮激活
        self.emotional_state = None  # 最近一次计算
        self.constraints = []        # 会话级缓存 → L1

    async def prepare_response(self, user_input: str) -> str:
        # 1. 查记忆 → 得到结构化上下文
        ctx = await self.manager.recall(
            query=user_input,
            layers=["working", "short_term", "long_term"],
            types=["episodic","semantic","spatial","procedural","affective","meta","relational"],
            limit=10,
        )

        # 2. 每层各司其职

        # 层1: 参考信息 → 拼入 prompt
        context_block = self._format_reference(ctx.reference)

        # 层2: 用户画像 → 修改 system prompt
        system_prompt = self._build_system_prompt(
            base=DEFAULT_SYSTEM_PROMPT,
            profile=ctx.profile,              # 控制语气/格式/深度
        )

        # 层3: 激活技能 → 注册到工具列表
        tools = self.base_tools + [
            skill.as_function_tool() for skill in ctx.active_skills
        ]

        # 层4: 情绪 → 进一步修改 system prompt
        system_prompt = self._apply_emotional_strategy(
            system_prompt, ctx.emotional_state
        )

        # 层5: 约束 → 注入注意事项 + 硬约束拦截
        system_prompt = self._apply_soft_constraints(
            system_prompt, ctx.constraints
        )
        hard_block = self._check_hard_constraints(
            user_input, ctx.constraints
        )
        if hard_block:
            return hard_block.message  # "根据之前的经验, 我不能直接修改生产配置"

        # 3. 调 LLM
        response = await self.llm.generate(
            system=system_prompt,
            messages=[{"role": "user", "content": f"{context_block}\n\n{user_input}"}],
            tools=tools,
        )

        # 4. 后处理: 如果有工具调用, 在执行前再次检查硬约束
        if response.tool_calls:
            for call in response.tool_calls:
                block = self._check_tool_constraints(call, ctx.constraints)
                if block:
                    return block.message

        return response.content
```

---

## 七、对比总结

```
维度              RAG 做法                      分层记忆做法
────────────────────────────────────────────────────────────────────────
用户偏好         搜到 "用户喜欢简洁"             编译为 UserProfile, 修改 system prompt
                 混在 top-10, 可能排第 8         每次对话始终生效, 不参与检索排序

工作流/技能      搜到 "部署流程是..."            编译为 Skill 对象, 注册为可调用工具
                 LLM 需要自己解析步骤文本         有执行状态追踪, 有成功率统计

情绪状态         搜到 "用户昨天沮丧"             聚合为 EmotionalState + 趋势
                 是孤立的历史事实                 决定回答策略 (简化/安抚/确定性)

失败经验         搜到 "X 方案失败了"             编译为 Constraint (prohibition/avoidance)
                 LLM 可能注意不到或忽略           硬约束在 plan 阶段直接拦截

权限关系         搜到 "User_B 只读"              编译为 Constraint (permission_check)
                 混在上下文里                     涉及修改操作时自动触发权限检查

返回类型         list[MemoryRecord]              MemoryContext (5个结构化字段)

LLM token 消耗   profile/emotion/constraint       profile/emotion/constraint 不进 context
                 全部作为 context 段落注入        仅 reference 注入 context
                                                 节省 30-50% token

可测试性         难以验证 (全在一条 prompt 里)   每层独立测试, 可单独验证正确性
```

---

## 八、可调参数

```python
MemoriaConfig(
    retrieval={
        # 管线开关
        "pipelines": {
            "reference":  True,    # 参考信息
            "profile":    True,    # 用户画像
            "skills":     True,    # 技能激活
            "emotion":    True,    # 情绪状态
            "constraints": True,   # 约束条件
        },

        # 技能匹配
        "skill_match": {
            "condition_kw_weight": 0.6,       # 条件关键词匹配权重
            "success_rate_weight": 0.2,       # 历史成功率权重
            "max_active_skills": 5,           # 最多激活 N 个技能
            "min_success_rate": 0.3,          # 成功率低于此值不激活
        },

        # 情绪计算
        "emotion": {
            "window_size": 10,                # 聚合最近 N 条
            "deteriorating_threshold": -0.1,  # 斜率阈值
            "update_interval": 5,             # 每 N 轮重新计算
        },

        # 缓存策略
        "cache": {
            "profile_ttl_seconds": 3600,      # 画像缓存 1 小时
            "constraint_ttl_seconds": 1800,   # 约束缓存 30 分钟
        },
    }
)
```
