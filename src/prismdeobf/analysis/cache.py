from __future__ import annotations

from typing import Any, Callable, TypeVar

from prismdeobf.api.spi import AnalysisKey
from prismdeobf.api.model import FunctionUnit

V = TypeVar("V")


class AnalysisCacheImpl:
    def __init__(self) -> None:
        self._store: dict[tuple[int, int, str], Any] = {}

    def get(self, fn: FunctionUnit, key: AnalysisKey[V], compute: Callable[[], V]) -> V:
        cache_key = (fn.entry_addr, fn.revision, key.key_id)
        if cache_key in self._store:
            return self._store[cache_key]
        val = compute()
        self._store[cache_key] = val
        return val

    def invalidate(self, fn: FunctionUnit) -> None:
        stale = [k for k in self._store if k[0] == fn.entry_addr]
        for k in stale:
            del self._store[k]

    def clear(self) -> None:
        self._store.clear()
