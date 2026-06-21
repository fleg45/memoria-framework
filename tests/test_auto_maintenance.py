"""Tests for auto maintenance start/stop in MemoriaManager."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from memoria.config import DictStoreConfig, MemoriaConfig


@pytest.mark.asyncio
async def test_start_auto_maintenance_creates_task():
    """start_auto_maintenance should create a background asyncio Task."""
    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": []},
        enable_auto_maintenance=False,
        auto_maintenance_interval_seconds=3600,
    )
    from memoria.manager import MemoriaManager
    manager = MemoriaManager(config)
    await manager.initialize()

    assert manager._auto_maintenance_task is None
    await manager.start_auto_maintenance()
    assert manager._auto_maintenance_task is not None
    assert isinstance(manager._auto_maintenance_task, asyncio.Task)

    await manager.stop_auto_maintenance()
    await manager.close()


@pytest.mark.asyncio
async def test_start_auto_maintenance_idempotent():
    """calling start_auto_maintenance twice should be a no-op."""
    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": []},
        auto_maintenance_interval_seconds=3600,
    )
    from memoria.manager import MemoriaManager
    manager = MemoriaManager(config)
    await manager.initialize()

    await manager.start_auto_maintenance()
    task1 = manager._auto_maintenance_task
    await manager.start_auto_maintenance()
    task2 = manager._auto_maintenance_task

    assert task1 is task2  # Same task, no new one created

    await manager.stop_auto_maintenance()
    await manager.close()


@pytest.mark.asyncio
async def test_stop_auto_maintenance_cancels_task():
    """stop_auto_maintenance should cancel the task and clear it."""
    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": []},
        auto_maintenance_interval_seconds=3600,
    )
    from memoria.manager import MemoriaManager
    manager = MemoriaManager(config)
    await manager.initialize()

    await manager.start_auto_maintenance()
    assert manager._auto_maintenance_task is not None

    await manager.stop_auto_maintenance()
    assert manager._auto_maintenance_task is None
    await manager.close()


@pytest.mark.asyncio
async def test_stop_auto_maintenance_noop_when_not_running():
    """stop_auto_maintenance should be safe to call when no task is running."""
    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": []},
    )
    from memoria.manager import MemoriaManager
    manager = MemoriaManager(config)
    await manager.initialize()

    assert manager._auto_maintenance_task is None
    # Should not raise
    await manager.stop_auto_maintenance()
    assert manager._auto_maintenance_task is None
    await manager.close()


@pytest.mark.asyncio
async def test_start_auto_maintenance_auto_initializes():
    """start_auto_maintenance should call initialize() if not yet initialized."""
    config = MemoriaConfig(
        stores={"working": DictStoreConfig(ttl_seconds=0)},
        indexes={"working": []},
        auto_maintenance_interval_seconds=3600,
    )
    from memoria.manager import MemoriaManager
    manager = MemoriaManager(config)
    # Don't call initialize() explicitly

    assert not manager._initialized
    await manager.start_auto_maintenance()
    assert manager._initialized
    assert manager._auto_maintenance_task is not None

    await manager.stop_auto_maintenance()
    await manager.close()
