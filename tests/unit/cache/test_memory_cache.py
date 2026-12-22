# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for the memory cache."""

import pytest
from graphrag_cache.memory_cache import MemoryCache


@pytest.mark.asyncio
async def test_memory_cache_child_namespaces_share_parent_store():
    cache = MemoryCache()
    first = cache.child("first")
    first_again = cache.child("first")
    second = cache.child("second")

    await cache.set("key", "root")
    await first.set("key", "first")
    await second.set("key", "second")

    assert await first_again.get("key") == "first"
    assert await second.get("key") == "second"
    assert await cache.get("key") == "root"

    await first.clear()

    assert await first_again.get("key") is None
    assert await second.get("key") == "second"
    assert await cache.get("key") == "root"
