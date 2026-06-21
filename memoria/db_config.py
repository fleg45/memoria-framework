"""数据库连接配置（单一来源）。

所有连接参数均从此模块读取，可通过环境变量覆盖。
避免在多个文件中重复配置，减少密码泄露风险。

MySQL 环境变量：
    MEMORIA_MYSQL_HOST       — 主机地址（默认 localhost）
    MEMORIA_MYSQL_PORT       — 端口（默认 3306）
    MEMORIA_MYSQL_USER       — 用户名（默认 root）
    MEMORIA_MYSQL_PASSWORD   — 密码（默认空）
    MEMORIA_MYSQL_DATABASE   — 生产数据库名（默认 memoria）
    MEMORIA_MYSQL_TEST_DATABASE — 测试数据库名（默认 memoria_test）
    MEMORIA_MYSQL_POOL_MIN   — 连接池最小值（默认 2）
    MEMORIA_MYSQL_POOL_MAX   — 连接池最大值（默认 10）

Redis 环境变量：
    MEMORIA_REDIS_HOST       — 主机地址（默认 localhost）
    MEMORIA_REDIS_PORT       — 端口（默认 6379）
    MEMORIA_REDIS_DB         — 数据库编号（默认 0）
    MEMORIA_REDIS_PASSWORD   — 密码（默认空）

PostgreSQL 环境变量：
    MEMORIA_POSTGRES_HOST       — 主机地址（默认 localhost）
    MEMORIA_POSTGRES_PORT       — 端口（默认 5432）
    MEMORIA_POSTGRES_DATABASE   — 数据库名（默认 memoria）
    MEMORIA_POSTGRES_USER       — 用户名（默认 postgres）
    MEMORIA_POSTGRES_PASSWORD   — 密码（默认空）
    MEMORIA_POSTGRES_POOL_MIN   — 连接池最小值（默认 2）
    MEMORIA_POSTGRES_POOL_MAX   — 连接池最大值（默认 10）
"""

import os

# ── MySQL 连接凭证 ──
MYSQL_HOST = os.getenv("MEMORIA_MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MEMORIA_MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MEMORIA_MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MEMORIA_MYSQL_PASSWORD", "")

# ── MySQL 数据库名 ──
MYSQL_DATABASE = os.getenv("MEMORIA_MYSQL_DATABASE", "memoria")
MYSQL_TEST_DATABASE = os.getenv("MEMORIA_MYSQL_TEST_DATABASE", "memoria_test")

# ── MySQL 连接池 ──
MYSQL_POOL_MIN = int(os.getenv("MEMORIA_MYSQL_POOL_MIN", "2"))
MYSQL_POOL_MAX = int(os.getenv("MEMORIA_MYSQL_POOL_MAX", "10"))

# ── Redis 连接 ──
REDIS_HOST = os.getenv("MEMORIA_REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("MEMORIA_REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("MEMORIA_REDIS_DB", "0"))
REDIS_PASSWORD = os.getenv("MEMORIA_REDIS_PASSWORD", "")

# ── PostgreSQL 连接凭证 ──
POSTGRES_HOST = os.getenv("MEMORIA_POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("MEMORIA_POSTGRES_PORT", "5432"))
POSTGRES_DATABASE = os.getenv("MEMORIA_POSTGRES_DATABASE", "memoria")
POSTGRES_USER = os.getenv("MEMORIA_POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("MEMORIA_POSTGRES_PASSWORD", "")

# ── PostgreSQL 连接池 ──
POSTGRES_POOL_MIN = int(os.getenv("MEMORIA_POSTGRES_POOL_MIN", "2"))
POSTGRES_POOL_MAX = int(os.getenv("MEMORIA_POSTGRES_POOL_MAX", "10"))
