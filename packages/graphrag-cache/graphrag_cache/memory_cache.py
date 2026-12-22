# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""MemoryCache implementation."""

from collections.abc import Sequence
from typing import Any

from graphrag_cache.cache import Cache


class MemoryCache(Cache):
    """In memory cache class definition."""

    _cache: dict[tuple[str, str], Any]
    _namespace: str

    def __init__(
        self,
        *,
        namespace: str = "",
        cache: dict[tuple[str, str], Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Init method definition."""
        self._namespace = namespace
        self._cache = {} if cache is None else cache

    def _key(self, key: str) -> tuple[str, str]:
        return (self._namespace, key)

    async def get(self, key: str) -> Any:
        """Get the value for the given key.

        Args:
            - key - The key to get the value for.
            - as_bytes - Whether or not to return the value as bytes.

        Returns
        -------
            - output - The value for the given key.
        """
        return self._cache.get(self._key(key))

    async def get_many(self, keys: Sequence[str]) -> dict[str, Any]:
        """Return existing cache values keyed by cache key."""
        return {
            key: value
            for key in dict.fromkeys(keys)
            if (value := self._cache.get(self._key(key))) is not None
        }

    async def set(self, key: str, value: Any, debug_data: dict | None = None) -> None:
        """Set the value for the given key.

        Args:
            - key - The key to set the value for.
            - value - The value to set.
        """
        self._cache[self._key(key)] = value

    async def has(self, key: str) -> bool:
        """Return True if the given key exists in the storage.

        Args:
            - key - The key to check for.

        Returns
        -------
            - output - True if the key exists in the storage, False otherwise.
        """
        return self._key(key) in self._cache

    async def delete(self, key: str) -> None:
        """Delete the given key from the storage.

        Args:
            - key - The key to delete.
        """
        del self._cache[self._key(key)]

    async def clear(self) -> None:
        """Clear the storage."""
        for key in [key for key in self._cache if key[0] == self._namespace]:
            del self._cache[key]

    def child(self, name: str) -> "Cache":
        """Create a sub cache with the given name."""
        namespace = f"{self._namespace}/{name}" if self._namespace else name
        return MemoryCache(namespace=namespace, cache=self._cache)
