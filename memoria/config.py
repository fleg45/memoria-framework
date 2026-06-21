from dataclasses import dataclass, field

from memoria.db_config import (
    MYSQL_DATABASE,
    MYSQL_HOST,
    MYSQL_PASSWORD,
    MYSQL_POOL_MAX,
    MYSQL_POOL_MIN,
    MYSQL_PORT,
    MYSQL_USER,
    POSTGRES_DATABASE,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_POOL_MAX,
    POSTGRES_POOL_MIN,
    POSTGRES_PORT,
    POSTGRES_USER,
    REDIS_DB,
    REDIS_HOST,
    REDIS_PASSWORD,
    REDIS_PORT,
)


@dataclass
class DictStoreConfig:
    """内存存储引擎配置。

    Attributes:
        max_items: 最大存储条目数，超出时按强度 × 注意力权重淘汰最弱记忆。
        ttl_seconds: 记忆过期时间（秒），默认 1800（30 分钟），≤0 表示永不过期。
    """
    max_items: int = 200
    max_size_bytes: int | None = None
    ttl_seconds: int = 1800


@dataclass
class MySQLStoreConfig:
    """MySQL 存储引擎配置。

    Attributes:
        host: MySQL 服务器地址。
        port: MySQL 端口，默认 3306。
        database: 数据库名称。
        user: 数据库用户名。
        password: 数据库密码。
        table_prefix: 表名前缀，用于区分不同层级表（如 "st_"、"lt_"）。
        pool_min_size: 连接池最小连接数。
        pool_max_size: 连接池最大连接数。
    """
    host: str = MYSQL_HOST
    port: int = MYSQL_PORT
    database: str = MYSQL_DATABASE
    user: str = MYSQL_USER
    password: str = MYSQL_PASSWORD
    table_prefix: str = ""
    pool_min_size: int = MYSQL_POOL_MIN
    pool_max_size: int = MYSQL_POOL_MAX


@dataclass
class KeywordIndexConfig:
    """关键词检索引擎配置。

    Attributes:
        bm25_k1: BM25 词频饱和参数，默认 1.5，控制词频对得分的边际贡献。
        bm25_b: BM25 文档长度归一化参数，默认 0.75，值越大长度惩罚越强。
    """
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


@dataclass
class TemporalIndexConfig:
    """时序检索引擎配置。当前无额外参数，保留以便未来扩展。"""
    pass


@dataclass
class RedisStoreConfig:
    """Redis 存储引擎配置。

    Attributes:
        host: Redis 服务器地址。
        port: Redis 端口。
        db: Redis 数据库编号。
        password: Redis 密码。
        ttl_seconds: 记忆过期时间（秒）。
        max_items: 最大存储条目数。
    """
    host: str = REDIS_HOST
    port: int = REDIS_PORT
    db: int = REDIS_DB
    password: str = REDIS_PASSWORD
    ttl_seconds: int = 1800
    max_items: int = 200


@dataclass
class FileStoreConfig:
    """文件存储引擎配置（L4 档案层）。

    Attributes:
        base_dir: JSONL 文件存储根目录。
        format: 文件格式，默认 jsonl。
    """
    base_dir: str = "./memoria_data"
    format: str = "jsonl"


@dataclass
class SensoryStoreConfig:
    """感官记忆存储配置（L0 缓冲层）。

    Attributes:
        capacity: deque 最大容量，默认 50 条。
        ttl_seconds: 记忆过期时间（秒），默认 30 秒。
    """
    capacity: int = 50
    ttl_seconds: int = 30


@dataclass
class PostgresStoreConfig:
    """PostgreSQL 存储引擎配置。

    Attributes:
        host: PostgreSQL 服务器地址。
        port: PostgreSQL 端口。
        database: 数据库名称。
        user: 数据库用户名。
        password: 数据库密码。
        table_prefix: 表名前缀。
        pool_min_size: 连接池最小连接数。
        pool_max_size: 连接池最大连接数。
    """
    host: str = POSTGRES_HOST
    port: int = POSTGRES_PORT
    database: str = POSTGRES_DATABASE
    user: str = POSTGRES_USER
    password: str = POSTGRES_PASSWORD
    table_prefix: str = ""
    pool_min_size: int = POSTGRES_POOL_MIN
    pool_max_size: int = POSTGRES_POOL_MAX


@dataclass
class EmbeddingIndexConfig:
    """向量检索引擎配置。

    Attributes:
        mode: 运行模式，"numpy"（本地）或 "qdrant"（远端）。
        qdrant_host: Qdrant 服务器地址。
        qdrant_port: Qdrant 端口。
        qdrant_api_key: Qdrant API 密钥（可选）。
        embedding_provider: 嵌入来源，"openai" 或 "local"。
        dimension: 向量维度。
    """
    mode: str = "numpy"
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str | None = None
    embedding_provider: str = ""
    dimension: int = 0


@dataclass
class LLMConfig:
    """LLM 提供者配置。模型无关 — 兼容任何 OpenAI 兼容 API。

    Attributes:
        provider: 提供者类型，"openai_compatible"（可扩展 "anthropic"、"local" 等）。
        model: 模型名称（如 "deepseek-chat"、"gpt-4o-mini"、"qwen2.5"）。
        api_key: API 密钥。None 时从 MEMORIA_LLM_API_KEY 或 OPENAI_API_KEY 环境变量读取。
        base_url: 自定义 API 地址。None 时使用提供者默认地址。
        temperature: 生成温度。
        max_tokens: 最大输出 token 数。
    """
    provider: str = "openai_compatible"
    model: str = ""
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.3
    max_tokens: int = 1024


@dataclass
class ConsolidationPolicyConfig:
    """整合策略配置，控制短期记忆合并为长期记忆的行为。

    Attributes:
        consolidation_delay_hours: 在 L2 停留多久后考虑整合。
        importance_threshold: 重要性低于此值不整合。
        max_group_size: 一次整合最多合并多少条。
        group_by: 分组维度。
        use_llm_for_summary: 是否使用 LLM 生成摘要。
        llm: LLM 配置。None 时即使 use_llm_for_summary=True 也回退到文本拼接。
    """
    consolidation_delay_hours: float = 6.0
    importance_threshold: float = 0.4
    max_group_size: int = 20
    group_by: list[str] = field(default_factory=lambda: ["session_id", "owner_id"])
    use_llm_for_summary: bool = False
    llm: LLMConfig | None = None


@dataclass
class RetentionPolicyConfig:
    """保留策略配置，控制记忆的归档和清除行为。

    Attributes:
        archive_after_hours: 多久后归档（默认 720 小时 = 30 天）。
        purge_after_hours: 多久后物理删除，None 表示不自动删除。
        max_total_records: 总记录数上限，None 表示不限制。
        max_total_size_mb: 总大小上限（MB），None 表示不限制。
    """
    archive_after_hours: float = 720.0
    purge_after_hours: float | None = None
    max_total_records: int | None = None
    max_total_size_mb: int | None = None


@dataclass
class EmbeddingConfig:
    """嵌入提供者全局配置。

    Attributes:
        provider: 嵌入来源，"openai" 或 "local"。
        model: 嵌入模型名称。
        dimension: 向量维度。
        batch_size: 单次 API 调用最大文本数。
        api_key: API 密钥。
        base_url: 自定义 API 地址（兼容 DeepSeek / 硅基流动等）。
    """
    provider: str = ""
    model: str = ""
    dimension: int = 0
    batch_size: int = 100
    api_key: str | None = None
    base_url: str | None = None


@dataclass
class DecayPolicyConfig:
    """衰减策略配置，控制记忆半衰期衰减、遗忘阈值及回忆奖励等参数。

    Attributes:
        default_half_life_hours: 默认半衰期（小时），默认 168（7 天）。
        forget_threshold: 强度低于此值标记为 forgotten。
        recall_bonus_per_access: 每次访问的回忆奖励增量。
        max_recall_bonus: 回忆奖励累计上限。
        interference_enabled: 是否启用干扰惩罚（同类型记忆过多时扣除强度）。
        interference_density_threshold: 触发干扰惩罚的同类记忆密度阈值。
    """
    default_half_life_hours: float = 168.0
    forget_threshold: float = 0.1
    recall_bonus_per_access: float = 0.05
    max_recall_bonus: float = 0.3
    interference_enabled: bool = True
    interference_density_threshold: int = 100


@dataclass
class MemoriaConfig:
    """Memoria 框架总配置，包含各层的存储、索引和策略配置。

    Attributes:
        stores: 层名 → 存储配置的映射，默认 working 用 DictStore，short_term/long_term 用 MySQLStore。
        indexes: 层名 → 索引名称列表的映射，默认 short_term/long_term 均使用 keyword + temporal。
        policies: 策略名 → 策略配置的映射，默认启用 decay 策略。
        default_layer: 默认存储层。
        default_limit: recall 默认返回结果数。
        enable_auto_maintenance: 是否启用自动维护（定时执行衰减）。
        auto_maintenance_interval_seconds: 自动维护间隔（秒）。
    """
    stores: dict[str, object] = field(default_factory=lambda: {
        "sensory": SensoryStoreConfig(),
        "working": DictStoreConfig(max_items=200, ttl_seconds=1800),
        "short_term": MySQLStoreConfig(table_prefix="st_"),
        "long_term": MySQLStoreConfig(table_prefix="lt_"),
    })

    indexes: dict[str, list[str]] = field(default_factory=lambda: {
        "sensory": [],
        "working": [],
        "short_term": ["keyword", "temporal"],
        "long_term": ["keyword", "temporal"],
    })

    policies: dict[str, object] = field(default_factory=lambda: {
        "decay": DecayPolicyConfig(),
        "consolidation": ConsolidationPolicyConfig(),
        "retention": RetentionPolicyConfig(),
    })

    embedding: EmbeddingConfig | None = None
    embedding_index: EmbeddingIndexConfig | None = None
    llm: LLMConfig | None = None

    default_layer: str = "short_term"
    default_limit: int = 10
    enable_auto_maintenance: bool = False
    auto_maintenance_interval_seconds: int = 3600
    enable_type_routing: bool = True
    l2_max_records_per_session: int | None = 10000
    l2_max_age_hours: float | None = 24.0
