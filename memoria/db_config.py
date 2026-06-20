"""MySQL 数据库连接配置（单一来源）。

所有 MySQL 连接参数均从此模块读取，可通过环境变量覆盖。
避免在多个文件中重复配置，减少密码泄露风险。

环境变量：
    MEMORIA_MYSQL_HOST       — 主机地址（默认 localhost）
    MEMORIA_MYSQL_PORT       — 端口（默认 3306）
    MEMORIA_MYSQL_USER       — 用户名（默认 root）
    MEMORIA_MYSQL_PASSWORD   — 密码（默认空）
    MEMORIA_MYSQL_DATABASE   — 生产数据库名（默认 memoria）
    MEMORIA_MYSQL_TEST_DATABASE — 测试数据库名（默认 memoria_test）
    MEMORIA_MYSQL_POOL_MIN   — 连接池最小值（默认 2）
    MEMORIA_MYSQL_POOL_MAX   — 连接池最大值（默认 10）
"""

import os

# ── 连接凭证 ──
MYSQL_HOST = os.getenv("MEMORIA_MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MEMORIA_MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MEMORIA_MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MEMORIA_MYSQL_PASSWORD", "")

# ── 数据库名 ──
MYSQL_DATABASE = os.getenv("MEMORIA_MYSQL_DATABASE", "memoria")
MYSQL_TEST_DATABASE = os.getenv("MEMORIA_MYSQL_TEST_DATABASE", "memoria_test")

# ── 连接池 ──
MYSQL_POOL_MIN = int(os.getenv("MEMORIA_MYSQL_POOL_MIN", "2"))
MYSQL_POOL_MAX = int(os.getenv("MEMORIA_MYSQL_POOL_MAX", "10"))
