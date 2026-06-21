"""Verify that all abstract base classes cannot be directly instantiated."""
import pytest


def test_abstract_memory_store_cannot_instantiate():
    """AbstractMemoryStore should require abstract methods to be implemented."""
    from memoria.store.base import AbstractMemoryStore
    with pytest.raises(TypeError):
        AbstractMemoryStore()


def test_abstract_memory_index_cannot_instantiate():
    """AbstractMemoryIndex should require abstract methods to be implemented."""
    from memoria.index.base import AbstractMemoryIndex
    with pytest.raises(TypeError):
        AbstractMemoryIndex()


def test_abstract_memory_policy_cannot_instantiate():
    """AbstractMemoryPolicy should require abstract methods to be implemented."""
    from memoria.policy.base import AbstractMemoryPolicy
    with pytest.raises(TypeError):
        AbstractMemoryPolicy()
