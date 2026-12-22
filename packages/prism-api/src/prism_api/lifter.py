from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Mapping, Optional, Protocol

if TYPE_CHECKING:
    from .ir import IrFunction
    from .model import FunctionUnit, NativeSession


class LiftError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class LiftOutcome:
    succeeded: bool
    strategy_id: str
    ir_function: Optional[IrFunction] = None
    confidence: float = 0.0
    self_check_passed: int = 0
    self_check_failed: int = 0
    reason: str = ""
    diagnostics: tuple[str, ...] = field(default_factory=tuple)


class LifterStrategy(Protocol):
    strategy_id: str

    def score_suitability(self, session: NativeSession, fn: FunctionUnit) -> float: ...
    def lift(self, session: NativeSession, fn: FunctionUnit, config: Mapping[str, object]) -> LiftOutcome: ...
