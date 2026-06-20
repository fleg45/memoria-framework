# Memoria 记忆存储矩阵 — 层 × 类型 全量对照

> 版本: v0.2.0 设计参考 (修正版)
> 每个单元格 = 存储形式 + 存储格式 (content/context/专属字段/检索路径)
>
> 核心原则:
> - L0/L1/L2/L4: 类型不是存储结构的分叉，而是同一 MemoryRecord 结构下 content/context 的语义约定 + 检索策略的差异化配置
> - **L3: 按类型的检索需求分叉 —— 语义匹配型走 Qdrant, 结构化查询型走 MySQL**

---

## 〇、L3 分叉设计理由

L3 不是按"层"统一选择存储，而是按"这个类型怎么被检索"决定存储：

```
类型            核心检索方式              适合的存储       原因
─────────────────────────────────────────────────────────────────────
semantic        "Python协程" 匹配 "asyncio"   Qdrant         语义相似度是关键
episodic        "上周发生了什么"              Qdrant         语义 + 时间混合检索
affective       "用户什么时候沮丧过"          Qdrant         情绪模式语义匹配
spatial         "auth 相关代码在哪"           Qdrant         路径语义匹配
social          "这个用户喜欢什么风格"        Qdrant         用户画像语义聚合
─────────────────────────────────────────────────────────────────────
procedural      "当前在部署阶段, 下一步?"     MySQL          需要精确步骤匹配、条件过滤、成功率更新
relational      "这个模块依赖哪些模块"        MySQL + Graph  图遍历是主要检索方式, 向量没意义
meta            "我之前试过什么方法失败了"    MySQL          内部查询, 不走用户 facing 的 recall
```

**procedural 为什么不能用 Qdrant:**

```
需求                              向量库的问题                    MySQL 的解法

"当前在部署阶段, 下一步做什么"    向量相似度搜不到"下一步"       context.steps[] JSON 精确取 step
"有哪些 workflow 包含 docker"    需要在 payload 里做 JSON 遍历   JSON_CONTAINS / JSON_EXTRACT
"更新这个 workflow 的成功率"      Qdrant upsert 整条重写          UPDATE ... SET context = ...
"列出所有 success_rate < 0.5"     Qdrant payload 过滤不支持聚合   SELECT ... WHERE JSON_EXTRACT < 0.5
"CI 失败含 OOM 时怎么办"          语义搜索不一定命中这条规则       KeywordIndex 精确匹配 condition
```

**relational 为什么不能用 Qdrant:**
图遍历（"A 信任 B, B 依赖 C → A 间接依赖 C"）本质是 BFS 沿边传播，不是向量相似度计算。关系和图边是同一条数据的两种表现，存 Qdrant 意味着图操作也要跨网络调用，徒增延迟。

**meta 为什么不能用 Qdrant:**
元记忆只在 `reflect()` / `maintenance()` 时由系统内部查询，不参与用户 facing recall。不需要语义匹配，MySQL 行 + KeywordIndex 足够。

---

## 一、通用基础格式

所有层、所有类型共用一个 MemoryRecord 骨架:

```json
{
  "memory_id": "uuid",
  "layer": "short_term",
  "types": ["episodic", "semantic"],
  "type_weights": {"episodic": 1.0, "semantic": 0.8},
  "lifecycle": "recorded",
  "content": "...",
  "content_hash": "sha256hex",
  "content_size_bytes": 256,
  "summary": null,
  "importance": 0.6,
  "strength": 0.55,
  "half_life_hours": 168.0,
  "attention_weight": 0.5,
  "event_time": "2026-06-16T10:30:00+08:00",
  "created_at": "2026-06-16T10:30:01+08:00",
  "updated_at": "2026-06-16T10:30:01+08:00",
  "last_accessed_at": null,
  "access_count": 0,
  "decayed_at": null,
  "session_id": "uuid",
  "owner_id": "agent_01",
  "source": "user_input",
  "tags": [],
  "context": {},
  "related_memories": [],
  "consolidated_from": [],
  "consolidated_to": null,
  "embedding": null,
  "embedding_model": null,
  "metadata": {},
  "version": 1,
  "affective_valence": null,
  "affective_arousal": null
}
```

---

## 二、总览矩阵 (存储形式)

```
              episodic         semantic        procedural       relational       affective        spatial          social           meta

L0 感官        deque[对象]      无               无               无               无               无               无               deque[对象]
              30s TTL                                                                                                            30s TTL

L1 工作        Dict/Redis       Dict/Redis      Dict/Redis       Dict/Redis       Dict/Redis       Dict/Redis       Dict/Redis       Dict/Redis
              OrderedDict      OrderedDict     OrderedDict      OrderedDict      OrderedDict      OrderedDict      OrderedDict      OrderedDict
              JSON序列化       JSON序列化      JSON序列化       JSON序列化       JSON序列化       JSON序列化       JSON序列化       JSON序列化
              30min TTL        30min TTL       30min TTL        30min TTL        30min TTL        30min TTL        30min TTL        30min TTL

L2 短期        MySQL 行         MySQL 行        MySQL 行         MySQL 行         MySQL 行         MySQL 行         MySQL 行         MySQL 行
              InnoDB           InnoDB          InnoDB           InnoDB           InnoDB           InnoDB           InnoDB           InnoDB
              JSON列           JSON列          JSON列           JSON列           JSON列           JSON列           JSON列           JSON列
              KW+Temporal      KW+Temporal     KW+Temporal      KW+Temporal      KW+Temporal      KW+Temporal      KW+Temporal      KW+Temporal
              +图边持久化       +图边持久化     +图边持久化      +图边持久化      +图边持久化      +图边持久化      +图边持久化      +图边持久化
              24h TTL          24h TTL         24h TTL          24h TTL          24h TTL          24h TTL          24h TTL          24h TTL

L3 长期 ──── Qdrant全量 ──── Qdrant全量 ──── MySQL行+JSON列 ── MySQL行+Graph ── Qdrant全量 ──── Qdrant全量 ──── Qdrant全量 ──── MySQL行+JSON列
  (按类型     payload          payload         InnoDB           InnoDB           payload          payload          payload          InnoDB
   分叉)      向量检索         向量检索        KW+条件过滤      图遍历+KW        向量检索         向量检索         向量检索         KW
              +Keyword         +Keyword        +步骤排序        +时序索引        +valence过滤     +路径匹配        +owner聚合       仅reflect读
              +Temporal        +Temporal       +成功率更新      +关系推理        +Temporal        +Temporal        +Temporal
              半衰期衰减       半衰期衰减      半衰期衰减       半衰期衰减       半衰期衰减       半衰期衰减       半衰期衰减       半衰期衰减

L4 档案        JSONL文件        JSONL文件       JSONL文件        JSONL文件        JSONL文件        JSONL文件        JSONL文件        JSONL文件
              按日分区         按日分区        按日分区         按日分区         按日分区         按日分区         按日分区         按日分区
              追加写           追加写          追加写           追加写           追加写           追加写           追加写           追加写
              Temporal定位     Temporal定位    Temporal定位     Temporal定位     Temporal定位     Temporal定位     Temporal定位     Temporal定位
              不参与实时检索   不参与实时检索   不参与实时检索    不参与实时检索    不参与实时检索    不参与实时检索    不参与实时检索    不参与实时检索
```

### L3 配置结构

```python
MemoriaConfig(
    stores={
        "working":    DictStoreConfig(...),
        "short_term": MySQLStoreConfig(table_prefix="st_"),
        "long_term": {
            # 语义匹配型 → Qdrant (5 类共用一个 collection, payload 过滤 types)
            "vector":   QdrantStoreConfig(url="...", collection="lt_memories"),
            # 结构化查询型 → MySQL (3 类各一张表)
            "sql":      MySQLStoreConfig(table_prefix="lt_"),
        },
        "archive":    FileStoreConfig(...),
    }
)

# store() 路由: types[0] in ["procedural","relational","meta"] → MySQL, 其余 → Qdrant
# recall() 路由: 根据查询的 types 并行查 Qdrant + MySQL, 结果 RRF 融合
```

---

## 三、分类型存储格式详解

### 3.1 episodic (情景记忆 — "发生了什么")

```
L0:
  容器:     deque[MemoryRecord]  Python 对象 (不序列化)
  content:  "用户: 我想问一下... [未完成]"     ← 原始文本片段
  context:  {"stream_id": "...", "fragment_index": 2, "total_fragments": 3}
  source:   "stream_buffer"
  索引:     无
  提示:     L0 只做缓冲不做类型区分, types 字段在此层仅为 metadata

L1:
  容器:     OrderedDict[str, MemoryRecord] → JSON 字符串 或 Redis Hash
  content:  "用户询问了Python协程的实现方式"
  context:  {"participant": "user", "turn_number": 5, "task_id": "bug_fix_123"}
  source:   "user_input"
  索引:     无 (全量扫描, 最多 200 条)

L2:
  容器:     MySQL 行 → InnoDB 表 st_memories
  序列化:   content/context/types/tags/type_weights → MySQL JSON 列, 其余 → 普通列
  content:  "用户询问了Python协程的实现方式"
  context:  {"participant": "agent", "turn_number": 6, "task_id": "bug_fix_123",
             "reply_to": "mem_uuid_of_prev_turn"}
  source:   "agent_reasoning"
  索引:     KeywordIndex(倒排) + TemporalIndex(bisect)
  权重:     TemporalIndex 权重 1.5x — episodic 以时间检索为主
  TTL:      24h, 超窗口标记 inactive

L3:
  后端:     Qdrant (语义匹配型)
  容器:     Qdrant payload (全量 JSON)
  Vector:   embedding(content + summary)
  索引:     Qdrant 向量 + payload 过滤 (types=["episodic"])
  衰减:     半衰期公式, strength 惰性计算

L4:
  容器:     JSONL 文件 → {base_dir}/archive/episodic/YYYY/MM/DD.jsonl
  序列化:   每行一条完整 MemoryRecord JSON (不含 embedding)
  索引:     TemporalIndex (仅定位扫描哪些日期文件)
  生命周期: archive_after_hours 到期 L3→L4, purge_after_hours 后物理删除
```

---

### 3.2 semantic (语义记忆 — "是什么")

```
L1:
  content:  "Python 3.13 引入了 free-threaded 模式"
  context:  {"entity": "Python", "topic": "concurrency", "confidence": 0.9}
  type_weights: {"semantic": 1.0}

L2:
  content:  同上
  context:  {"entity": "Python", "topic": "concurrency",
             "source_evidence": "官方PEP 703",
             "contradicted_by": ["mem_uuid_of_contradicting_fact"]}
  索引:     KeywordIndex + TemporalIndex
  权重:     KeywordIndex 权重 1.5x — semantic 以内容匹配为主

L3:
  后端:     Qdrant (语义匹配型)
  容器:     Qdrant payload
  Vector:   embedding(content + summary)
  特殊:     同类记忆密度 > 100 条 → 触发 interference_penalty, 加速旧记忆衰减

L4:
  同 episodic L4, 目录 .../archive/semantic/YYYY/MM/DD.jsonl
```

---

### 3.3 procedural (程序记忆 — "怎么做")

```
L1:
  content:  "部署流程: docker build → push → kubectl apply"
  context:  {"steps": [
               {"index": 1, "action": "docker build", "status": "done"},
               {"index": 2, "action": "docker push",  "status": "pending"},
               {"index": 3, "action": "kubectl apply", "status": "pending"}],
             "current_step": 1, "total_steps": 3, "workflow_name": "deploy"}

L2:
  后端:     MySQL 行 → InnoDB 表 st_memories
  序列化:   content/context → JSON 列, steps[] 存为 JSON 数组
  content:  "部署流程: docker build → push → kubectl apply"
  context:  {"steps": [...],                                        ← JSON 列, 可 JSON_CONTAINS 查询
             "condition": "若CI失败且错误含OOM→增加内存限制重试",      ← 条件-动作规则, KeywordIndex 索引
             "success_rate": 0.85,                                  ← 标量列, 支持 WHERE 比较和 UPDATE
             "avg_duration_seconds": 320}
  检索:     recall 返回时按 context.current_step 排序
  特殊:     成功率 UPDATE 是高频操作, MySQL 行级更新毫秒完成

L3:
  后端:     MySQL 行 → InnoDB 表 lt_procedural (结构化查询型)
  序列化:   与 L2 相同结构, 独立表空间
  索引:     KeywordIndex (content + condition 字段)
            + context JSON 列上的虚拟索引: steps[*].action
  检索路径:
            "下一步做什么"     → 按 memory_id 精确查 → context.steps[current_step]
            "包含docker的流程" → JSON_CONTAINS(context, '"docker"', '$.steps[*].action')
            "成功率低的流程"   → SELECT ... WHERE JSON_EXTRACT(context, '$.success_rate') < 0.5
            "OOM时怎么办"      → KeywordIndex.search("OOM CI 失败") → 命中 condition 规则
  高频操作:
            UPDATE lt_procedural SET context = JSON_SET(context, '$.success_rate', 0.92)
            WHERE memory_id = '...'
            -- Qdrant 做这件事需要 get → 改 payload → upsert 全量, 慢且不原子

L4:
  同前, 目录 .../archive/procedural/YYYY/MM/DD.jsonl
  注意:    归档时 steps 完整保留, 但 JSON 查询能力丢失 (需全量扫描 JSONL)
```

---

### 3.4 relational (关系记忆 — "之间什么关系")

```
L1:
  content:  "User_A 信任 Agent_B"
  context:  {"subject": "User_A", "relation": "trusts", "object": "Agent_B",
             "strength": 0.8, "direction": "outgoing"}

L2:
  content:  同上
  存储:     MySQL 行 + MemoryGraph 有向边:
            MemoryGraph.add_edge("User_A", "Agent_B", "trusts", strength=0.8)
            memory_edges 表: (source_id, target_id, relation_type, strength, created_at)
  检索:     不走 KeywordIndex, 走 graph.get_neighbors(memory_id)
            或 graph.traverse(start_id, max_depth=3)

L3:
  后端:     MySQL 行 + MemoryGraph 边表 (结构化查询型)
  容器:     两处并存 — MySQL lt_relational 表 (完整 record) + MySQL memory_edges 表 (图边)
  关系表:   memory_edges 持久化在 MySQL, 与 L2 同一张表, 按 layer 字段区分
  索引:     KeywordIndex (content 字段) + TemporalIndex (创建时间)
  检索路径:
            邻居查询:  graph.get_neighbors(memory_id, direction="both")
                      → SELECT * FROM memory_edges WHERE source_id=? OR target_id=?
            图遍历:    graph.traverse(start_id, max_depth=3, relation_types=["trusts","depends_on"])
                      → BFS 沿边传播, 传递强度 = ∏ 各边 strength
            关系查询:  "谁信任 Agent_B"
                      → SELECT * FROM memory_edges WHERE target_id=? AND relation_type='trusts'
            语义查询:  "找出和 bug_123 相关的所有记忆"
                      → KeywordIndex.search("bug_123") → 拿 memory_id → graph.get_neighbors()
  特殊:     BFS 时实时计算传递强度, 不做预计算
            图边和 MemoryRecord 在同一 MySQL 实例, 无跨库 JOIN 开销

L4:
  同前, 目录 .../archive/relational/YYYY/MM/DD.jsonl
  注意:     L4 归档后图边从 memory_edges 表删除 (不可恢复), 只能按时间范围查原始 JSONL
            如需保留关系拓扑, 在归档前导出 Graph 快照
```

---

### 3.5 affective (情感记忆 — "感受如何")

```
L1:
  content:  "用户感到沮丧"
  context:  {"trigger_event": "第3次编译错误", "previous_emotion": "neutral",
             "valence": -0.6, "arousal": 0.7}
  专属:     affective_valence = -0.6, affective_arousal = 0.7

L2:
  content:  同上
  context:  {"trigger_event_id": "mem_uuid_of_triggering_event",
             "emotion_trajectory": [
               {"label": "neutral",    "valence":  0.0, "at": "..."},
               {"label": "frustrated", "valence": -0.6, "at": "..."}],
             "valence": -0.6, "arousal": 0.7}
  检索:     recall 时可按 valence 范围过滤
  衰减:     高 arousal → 衰减加速 (×1.3), 低 valence → recall_bonus 减少

L3:
  后端:     Qdrant (语义匹配型)
  容器:     Qdrant payload
  Vector:   embedding(content + emotion_label)
  特殊:     按 owner_id 聚合 → 长期情绪趋势分析
            不参与常规 recall, 仅在 build_system_prompt 时查询

L4:
  同前, 目录 .../archive/affective/YYYY/MM/DD.jsonl
```

---

### 3.6 spatial (空间记忆 — "在哪里")

```
L1:
  content:  "认证中间件在 src/middleware/auth.py"
  context:  {"location": "src/middleware/auth.py", "location_type": "file",
             "line_number": 42, "function_name": "authenticate"}

L2:
  content:  同上
  context:  {"location": "/var/log/app/2026/06/16/error.log",
             "location_type": "directory",
             "parent_location": "/var/log/app",
             "sibling_entries": ["access.log", "debug.log"]}
  检索:     KeywordIndex 搜 location 字段, 支持邻域查询:
            spatial_query(near="src/middleware/") → 返回该目录下所有 spatial 记忆

L3:
  后端:     Qdrant (语义匹配型)
  容器:     Qdrant payload
  Vector:   embedding(location_path + content)
  特殊:     支持层级路径匹配 ("src/" 匹配 "src/middleware/auth.py")

L4:
  同前, 目录 .../archive/spatial/YYYY/MM/DD.jsonl
```

---

### 3.7 social (社交记忆 — "谁是谁")

```
L1:
  content:  "User B 是本项目的 tech lead"
  context:  {"persona": {"role": "tech_lead", "expertise": ["Go", "K8s"],
              "communication_style": "先结论后展开"},
             "permissions": "read_write", "trust_level": 0.9}

L2:
  content:  "此人习惯先给结论再展开"
  context:  {"preference_type": "response_style", "preference_value": "concise_code_examples",
             "observed_count": 5, "confidence": 0.85}
  检索:     KeywordIndex + EmbeddingIndex, 按 owner_id 聚合构建用户画像

L3:
  后端:     Qdrant (语义匹配型)
  容器:     Qdrant payload
  特殊:     每条 social 记忆按 owner_id 分区
            同一用户的画像信息聚合为 profile
            profile 在 session 开始时一次性加载到 L1

L4:
  同前, 目录 .../archive/social/YYYY/MM/DD.jsonl
```

---

### 3.8 meta (元记忆 — "关于记忆的记忆")

```
L1:
  content:  "Agent 上次尝试用方案 X 解决 bug_123, 失败了"
  context:  {"subject_type": "past_attempt", "outcome": "failure",
             "attempts": [{"method": "方案X", "result": "失败", "reason": "死锁"}]}

L2:
  content:  "目前关于Python协程的知识最后更新于2024年, 可能已过时"
  context:  {"staleness_check": {"topic": "Python协程", "last_updated": "2024-03-15",
              "freshness_score": 0.2, "needs_update": true}}
  检索:     不参与常规 recall
            仅在 reflect() / maintenance() 时由系统内部查询

L3:
  后端:     MySQL 行 → InnoDB 表 lt_meta (结构化查询型)
  序列化:   content/context → JSON 列, 结构同 L2
  索引:     KeywordIndex (content 字段)
  检索路径:
            reflect():  SELECT * FROM lt_meta WHERE lifecycle != 'forgotten'
                        → KeywordIndex.search("失败 错误") → 分析失败模式
            无需 embedding — meta 是机器写给机器看的, 没有语义匹配需求
            无需 Qdrant — 不在用户 facing recall 路径上
  特殊:     仅在显式查询 meta 类型时返回
            reflect() 时分析元记忆 → 生成策略建议 → 存为新的 procedural 记忆 (写入 lt_procedural)
            maintenance() 时检查 staleness_check → 标记过期知识 → 建议更新

L4:
  同前, 目录 .../archive/meta/YYYY/MM/DD.jsonl
```

---

## 四、按类型汇总: 格式差异的本质

```
              content 格式     context 关键字段              专属字段             检索路径

episodic      自由文本          participant / turn_number     —                    TemporalIndex 优先 (×1.5)
semantic      事实陈述          entity / topic / confidence   —                    KeywordIndex 优先 (×1.5)
procedural    流程描述          steps[] / current_step        —                    Keyword → 按步骤排序 → 条件过滤
relational    关系陈述          subject/relation/object       —                    Graph.traverse()
affective     情感描述          valence / arousal / trigger   affective_valence    按 valence 范围过滤
spatial       位置描述          location / location_type      —                    Keyword 搜 location
social        偏好/角色         persona / preference          —                    owner_id 聚合
meta          自省内容          subject_type / outcome        —                    仅 reflect() 读取
```

---

## 五、各层检索策略对比

```
              episodic  semantic  procedural  relational  affective  spatial  social  meta

L0            无        无        无          无          无         无       无      无
L1            全量扫描  全量扫描  全量扫描    全量扫描    全量扫描   全量扫描 全量扫描 无
L2            T(×1.5)   K(×1.5)  K→按步排    图遍历      K+valence  K搜loc   K+聚合  无
L3            V+T       V+K       K+条件+步   图遍历+KW   V+valence  V+路径   V+聚合  K(仅reflect)
L4            T         T         T           T           T          T        T       T

K = KeywordIndex (BM25), T = TemporalIndex, V = EmbeddingIndex (向量)
```

### L3 按类型分叉后的检索路径对比

```
              检索入口              存储后端    延迟

semantic      Qdrant.search()       Qdrant     < 20ms   (一次网络往返)
episodic      Qdrant.search()       Qdrant     < 20ms
affective     Qdrant.search()       Qdrant     < 20ms
spatial       Qdrant.search()       Qdrant     < 20ms
social        Qdrant.search()       Qdrant     < 20ms
────────────────────────────────────────────────────────
procedural    KeywordIndex.search() MySQL      < 5ms    (本地索引)
              → MySQLStore.get_batch()
relational    Graph.get_neighbors()  MySQL      < 5ms    (图在内存, 边表在 MySQL)
              → MySQLStore.get_batch()
meta          KeywordIndex.search() MySQL      < 5ms    (仅内部调用)
```

---

## 六、L3 跨后端 recall 的 RRF 融合

当 `recall()` 的 types 参数跨越两个后端时:

```
recall(query="部署相关经验", types=["episodic", "procedural"], limit=10)

  ├─→ Qdrant.search(query, filter={"types": "episodic"})
  │     → [(id_1, 0.92), (id_2, 0.85), ...]
  │
  ├─→ KeywordIndex.search("部署") + MySQLStore 过滤 types=["procedural"]
  │     → [(id_3, 0.88), (id_4, 0.79), ...]    ← BM25 得分需归一化到 [0,1]
  │
  ├─→ RRF 融合:
  │     RRF_score(d) = Σ 1/(60 + rank_i(d))
  │     rank 按各自检索器内部的得分排序
  │
  └─→ top-10 → get_batch([ids]) → 分别从 Qdrant 和 MySQL 取完整 record → 返回
```

注意: BM25 得分和 cosine similarity 得分不在同一尺度上，不能直接加权相加。RRF 用排名而非得分做融合，天然解决了异构检索器之间的尺度问题。

---

## 七、层间迁移时各类型的特殊处理

```
L0→L1 (flush)        所有类型相同: deque popleft → DictStore.insert

L1→L2 (降级)         procedural: context 中的步骤状态快照保留
                      affective:  emotion_trajectory 从 L1 当前值扩展到 L2 完整轨迹
                      relational: 同步建立 Graph 边

L2→L1 (热数据回升)    social: 同时刷新 L1 中的用户画像缓存
                      semantic: 提升时检查是否与 L1 已有事实冲突

L2→L3 (整合) ────── 语义匹配型 (episodic/semantic/affective/spatial/social):
                       MySQL L2 → Qdrant L3, 跨后端写入
                       新记忆含 embedding (由 embedding provider 生成)
                      ─────────────────────────────────────────
                      结构化查询型 (procedural/relational/meta):
                       MySQL L2 → MySQL L3, 同实例不同表, 事务安全
                       procedural: 步骤序列合并去重, 保留最高 success_rate
                       relational: 图边保留 (同库同表, 只改 layer 字段)
                       meta: 整合时同类 meta 合并为一条趋势分析

L3→L4 (归档)         Qdrant → FileStore: 从 payload 序列化为 JSONL 行, Qdrant 中 delete
                      MySQL → FileStore: 从行序列化为 JSONL 行, MySQL 中 delete
                      所有类型统一为 JSONL 追加写
                      relational: 归档后从 memory_edges 表删除对应边 (不可恢复)
                      procedural: 步骤完整保留但 JSON 查询能力丢失
```
