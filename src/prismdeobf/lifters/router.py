from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from prismdeobf.api.spi import LiftOutcome, LifterStrategy
from prismdeobf.api.model import FunctionUnit, NativeSession, NativeTag


@dataclass(frozen=True, slots=True)
class RouteRecord:
    function_name: str
    entry_addr: int
    selected_strategy: Optional[str]
    attempts: tuple[tuple[str, bool, str], ...] = field(default_factory=tuple)


class AdaptiveLifterRouter:
    def __init__(self, strategies: Sequence[LifterStrategy]) -> None:
        self._strategies = {s.strategy_id: s for s in strategies}
        self._default_order = [s.strategy_id for s in strategies]
        self.history: list[RouteRecord] = []

    def lift_function(
        self,
        session: NativeSession,
        fn: FunctionUnit,
        *,
        order: Optional[Sequence[str]] = None,
        config: Optional[Mapping[str, object]] = None,
        auto_score: bool = True,
    ) -> LiftOutcome:
        cfg = config or {}
        if order:
            candidates = [self._strategies[sid] for sid in order if sid in self._strategies]
        else:
            candidates = [self._strategies[sid] for sid in self._default_order]
        if auto_score:
            candidates = sorted(candidates, key=lambda s: s.score_suitability(session, fn), reverse=True)

        _SHARED_CFG_STRATEGIES = frozenset({"stackframe-jvalue", "ssa-sym", "regweb-unroll"})
        cfg_engine_failed = False
        attempts: list[tuple[str, bool, str]] = []
        for strat in candidates:
            if cfg_engine_failed and strat.strategy_id in _SHARED_CFG_STRATEGIES:
                attempts.append((strat.strategy_id, False, "跳过重复失败的共享 CFG 提升引擎"))
                continue
            outcome = strat.lift(session, fn, cfg)
            attempts.append((strat.strategy_id, outcome.succeeded, outcome.reason))
            if not outcome.succeeded and strat.strategy_id in _SHARED_CFG_STRATEGIES:
                cfg_engine_failed = True
            if outcome.succeeded and outcome.ir_function is not None:
                fn.ir_module = outcome.ir_function
                fn.lifted_strategy = strat.strategy_id
                fn.confidence = outcome.confidence
                fn.self_check_passed += outcome.self_check_passed
                fn.self_check_failed += outcome.self_check_failed
                fn.tags.add(NativeTag.LIFTED)
                fn.bump_revision()
                self.history.append(RouteRecord(fn.name, fn.entry_addr, strat.strategy_id, tuple(attempts)))
                session.audit.record("lift_succeeded", strat.strategy_id, f"{fn.name}@{fn.entry_addr:#x}", confidence=outcome.confidence)
                return outcome

        self.history.append(RouteRecord(fn.name, fn.entry_addr, None, tuple(attempts)))
        return LiftOutcome(False, "adaptive", reason="全部提升策略均失败", diagnostics=tuple(f"{sid}: {r}" for sid, _ok, r in attempts))
