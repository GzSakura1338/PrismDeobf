from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional

from prismdeobf.api.arch import InsnView


@dataclass(frozen=True, slots=True)
class CacheStats:
    size: int
    max_entries: int
    hits: int
    misses: int
    evictions: int


class LruDisasmCache:
    def __init__(self, max_entries: int = 100_000) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries 必须为正整数")
        self._max_entries = max_entries
        self._entries: OrderedDict[tuple[int, bytes], Optional[InsnView]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def get_or_decode(
        self,
        addr: int,
        raw_bytes: bytes,
        decoder: Callable[[bytes, int], Optional[InsnView]],
    ) -> Optional[InsnView]:
        key = (addr, raw_bytes[:15])
        if key in self._entries:
            self._hits += 1
            self._entries.move_to_end(key)
            return self._entries[key]
        self._misses += 1
        view = decoder(raw_bytes, addr)
        self._entries[key] = view
        if len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
            self._evictions += 1
        return view

    def clear(self) -> None:
        self._entries.clear()

    def stats(self) -> CacheStats:
        return CacheStats(
            size=len(self._entries),
            max_entries=self._max_entries,
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
        )
