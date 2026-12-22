from __future__ import annotations

from typing import Callable, Optional


class VirtualClockImpl:
    def __init__(
        self,
        *,
        base_epoch_seconds: int = 1748736000,
        tsc_base: int = 0x100000000,
        tsc_per_ns: float = 3.4,
        time_warp_sleep: bool = True,
        max_single_warp_ms: int = 3_600_000,
        on_warp: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        self._epoch_ns = base_epoch_seconds * 1_000_000_000
        self._tsc = tsc_base
        self._tsc_per_ns = tsc_per_ns
        self._time_warp_sleep = time_warp_sleep
        self._max_single_warp_ms = max(max_single_warp_ms, 0)
        self._on_warp = on_warp
        self.warped_ms_total = 0

    def now_epoch_ns(self) -> int:
        return self._epoch_ns

    def now_epoch_ms(self) -> int:
        return self._epoch_ns // 1_000_000

    def now_tsc(self) -> int:
        return self._tsc

    def advance_insns(self, insn_count: int) -> None:
        if insn_count <= 0:
            return
        self._epoch_ns += insn_count * 2
        self._tsc += insn_count * 7

    def sync_from_emu_tsc(self, tsc: int) -> None:
        if tsc > self._tsc:
            delta_tsc = tsc - self._tsc
            self._tsc = tsc
            self._epoch_ns += int(delta_tsc / self._tsc_per_ns)

    def warp_ms(self, millis: int, *, source: str = "sleep") -> int:
        if millis <= 0:
            return 0
        applied = min(int(millis), self._max_single_warp_ms) if self._time_warp_sleep else 0
        if applied > 0:
            delta_ns = applied * 1_000_000
            self._epoch_ns += delta_ns
            self._tsc += int(delta_ns * self._tsc_per_ns)
            self.warped_ms_total += applied
            if self._on_warp is not None:
                self._on_warp(applied, self._epoch_ns)
        return applied

    def save_tuple(self) -> tuple[int, int, int]:
        return (self._epoch_ns, self._tsc, self.warped_ms_total)

    def restore_tuple(self, state: tuple[int, int, int]) -> None:
        self._epoch_ns, self._tsc, self.warped_ms_total = state
