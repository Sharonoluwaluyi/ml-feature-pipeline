from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Optional, Tuple

from .exceptions import CacheError


@dataclass
class CacheEntry:
    value: Any
    created_at: float = field(default_factory=time.monotonic)
    ttl: Optional[float] = None

    def is_expired(self) -> bool:
        if self.ttl is None:
            return False
        return (time.monotonic() - self.created_at) > self.ttl


class LRUCache:
    def __init__(self, max_size: int = 128, default_ttl: Optional[float] = None) -> None:
        if max_size < 1:
            raise CacheError("max_size must be at least 1.")
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = RLock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Tuple[bool, Any]:
        with self._lock:
            if key not in self._store:
                self._misses += 1
                return False, None
            entry = self._store[key]
            if entry.is_expired():
                del self._store[key]
                self._misses += 1
                return False, None
            self._store.move_to_end(key)
            self._hits += 1
            return True, entry.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        with self._lock:
            effective_ttl = ttl if ttl is not None else self._default_ttl
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = CacheEntry(value=value, ttl=effective_ttl)
                return
            if len(self._store) >= self._max_size:
                self._evict()
            self._store[key] = CacheEntry(value=value, ttl=effective_ttl)

    def _evict(self) -> None:
        now = time.monotonic()
        expired_keys = [k for k, v in self._store.items() if v.is_expired()]
        for k in expired_keys:
            del self._store[k]
        if len(self._store) >= self._max_size:
            self._store.popitem(last=False)

    def invalidate(self, key: str) -> bool:
        with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def purge_expired(self) -> int:
        with self._lock:
            expired = [k for k, v in self._store.items() if v.is_expired()]
            for k in expired:
                del self._store[k]
            return len(expired)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._store)

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        if total == 0:
            return 0.0
        return self._hits / total

    def stats(self) -> dict:
        with self._lock:
            return {
                "size": len(self._store),
                "max_size": self._max_size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self.hit_rate,
                "default_ttl": self._default_ttl,
            }

    def __contains__(self, key: str) -> bool:
        found, _ = self.get(key)
        return found

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        return (
            f"LRUCache(size={self.size}/{self._max_size}, "
            f"hit_rate={self.hit_rate:.2%})"
        )
