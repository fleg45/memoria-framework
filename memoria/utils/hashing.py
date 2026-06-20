import hashlib
import json
from typing import Any


def hash_content(content: Any) -> str:
    """计算任意内容的 SHA256 哈希值，用于去重。

    对字符串直接编码，对 dict/list 先 JSON 排序序列化再编码，
    确保相同内容产生相同哈希。

    Args:
        content: 任意可序列化的值 (str / dict / list / bytes / ...)

    Returns:
        64 字符的十六进制摘要字符串。
    """
    if isinstance(content, str):
        data = content.encode("utf-8")
    elif isinstance(content, bytes):
        data = content
    elif isinstance(content, (dict, list)):
        data = json.dumps(content, sort_keys=True, ensure_ascii=False).encode("utf-8")
    else:
        data = str(content).encode("utf-8")
    return hashlib.sha256(data).hexdigest()
