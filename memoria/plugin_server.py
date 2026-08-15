"""Minimal stdio JSON-lines server wrapping MemoriaManager for the dsh-memoria plugin.

The TS plugin spawns ``python -m memoria.plugin_server`` once and owns that
single long-lived process, so store and recall share one in-memory Memoria
instance (the POC config uses ``DictStoreConfig`` — two processes would each
hold an empty store).

Protocol (newline-delimited JSON, one object per line):

    request  -> {"id": "<str>", "method": "store|recall|forget|status", "params": {...}}
    response <- {"id": "<str>", "ok": true, "value": ...}
             |  {"id": "<str>", "ok": false, "error": "<message>"}

Run standalone for a manual smoke test:
    python -m memoria.plugin_server
"""

from __future__ import annotations

import asyncio
import json
import sys

from memoria.config import DictStoreConfig, MemoriaConfig, SensoryStoreConfig
from memoria.manager import MemoriaManager

_MEMORY_TYPES = {
    "episodic", "semantic", "procedural", "relational",
    "affective", "spatial", "social", "meta",
}


def _poc_config() -> MemoriaConfig:
    """In-memory config matching mcp_server._poc_config() so the store is process-local."""
    return MemoriaConfig(
        stores={
            "sensory": SensoryStoreConfig(capacity=50, ttl_seconds=30),
            "working": DictStoreConfig(max_items=200, ttl_seconds=1800),
            "short_term": DictStoreConfig(max_items=5000, ttl_seconds=0),
            "long_term": DictStoreConfig(max_items=5000, ttl_seconds=0),
        },
        indexes={
            "sensory": [],
            "working": [],
            "short_term": ["keyword", "temporal"],
            "long_term": ["keyword", "temporal"],
        },
        default_layer="short_term",
        default_limit=10,
    )


async def _handle(manager: MemoriaManager, method: str, params: dict):
    if method == "store":
        types = [t for t in (params.get("types") or []) if t in _MEMORY_TYPES]
        memory_id = await manager.store(
            content=params.get("content", ""),
            types=types or ["semantic"],
            importance=params.get("importance", 0.5),
            session_id=params.get("session_id", ""),
            owner_id=params.get("owner_id", ""),
            source=params.get("source", "user_input"),
            tags=params.get("tags") or [],
        )
        return f"Stored memory {memory_id} (types: {', '.join(types or ['semantic'])})"

    if method == "recall":
        ctx = await manager.contextual_recall(
            query=params.get("query", ""),
            types=params.get("types"),
            session_id=params.get("session_id"),
            owner_id=params.get("owner_id"),
            limit=params.get("limit", 10),
        )
        text = ctx.to_prompt()
        return text.strip() if text.strip() else "[no memories recalled]"

    if method == "forget":
        ok = await manager.forget(params.get("memory_id", ""))
        return f"Forgotten {params.get('memory_id')}" if ok else f"Memory {params.get('memory_id')} not found"

    if method == "status":
        stats = await manager.stats()
        lines = []
        for layer, info in stats.items():
            by_lc = info.get("by_lifecycle", {})
            lc_str = ", ".join(f"{k}={v}" for k, v in sorted(by_lc.items()))
            lines.append(f"{layer}: total={info.get('total', 0)} ({lc_str})")
        return "\n".join(lines) if lines else "[no stores configured]"

    raise ValueError(f"unknown method {method!r}")


async def _main() -> None:
    manager = MemoriaManager(_poc_config())
    await manager.initialize()

    loop = asyncio.get_running_loop()
    stdin = sys.stdin.buffer
    stdout = sys.stdout

    def write(line: str) -> None:
        stdout.write(line)
        stdout.flush()

    try:
        while True:
            raw = await loop.run_in_executor(None, stdin.readline)
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params") or {}
            try:
                value = await _handle(manager, method, params)
                resp = {"id": req_id, "ok": True, "value": value}
            except Exception as exc:  # noqa: BLE001 — surface any failure to the TS client
                resp = {"id": req_id, "ok": False, "error": str(exc)}
            write(json.dumps(resp, ensure_ascii=False) + "\n")
    finally:
        await manager.close()


if __name__ == "__main__":
    asyncio.run(_main())
