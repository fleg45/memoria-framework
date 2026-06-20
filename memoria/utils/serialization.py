from datetime import datetime
from typing import Any


def _dt_to_str(dt: datetime | None) -> str | None:
    """将 datetime 对象序列化为 ISO 8601 字符串，保留时区信息。"""
    if dt is None:
        return None
    return dt.isoformat()


def _str_to_dt(s: str | None) -> datetime | None:
    """将 ISO 8601 字符串反序列化为带时区的 datetime 对象。"""
    if s is None:
        return None
    return datetime.fromisoformat(s)


def serialize_record(record: Any) -> dict:
    """将 MemoryRecord dataclass 转换为普通 dict，datetime 字段序列化为 ISO 字符串。

    Args:
        record: MemoryRecord 实例。

    Returns:
        包含所有 dataclass 字段的 dict，可直接 JSON 编码。
    """
    d = {}
    for field_name in record.__dataclass_fields__:
        value = getattr(record, field_name)
        if isinstance(value, datetime):
            value = _dt_to_str(value)
        d[field_name] = value
    return d


def deserialize_record(data: dict, record_cls: type) -> Any:
    """从 dict 重建 MemoryRecord 实例，ISO 字符串转换回 datetime 对象。

    Args:
        data: serialize_record() 产出的 dict。
        record_cls: MemoryRecord 类（用于内省字段类型）。

    Returns:
        新建的 MemoryRecord 实例。
    """
    for field_name, field_info in record_cls.__dataclass_fields__.items():
        if field_name not in data:
            continue
        value = data[field_name]
        if field_info.type in (datetime, datetime | None) and isinstance(value, str):
            data[field_name] = _str_to_dt(value)
    return record_cls(**data)
