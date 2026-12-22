from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, Optional, Protocol, TypeVar

if TYPE_CHECKING:
    from .arch import InsnView
    from .model import FunctionUnit

V = TypeVar("V")


@dataclass
class BasicBlock:
    addr: int
    insns: list[InsnView] = field(default_factory=list)
    succs: list[int] = field(default_factory=list)
    preds: list[int] = field(default_factory=list)
    seh_succs: list[int] = field(default_factory=list)
    is_dispatcher: bool = False


@dataclass
class NativeCfg:
    entry_addr: int
    blocks: dict[int, BasicBlock] = field(default_factory=dict)
    dominators: dict[int, frozenset[int]] = field(default_factory=dict)
    imm_dominator: dict[int, Optional[int]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SliceNode:
    trace_index: int
    insn: InsnView
    reason: str


@dataclass(frozen=True, slots=True)
class ConcolicStepCheck:
    step_index: int
    rip: int
    insn_text: str
    target_name: str
    predicted: int
    actual: int
    matched: bool


class AbstractDomain(Protocol, Generic[V]):
    domain_id: str

    def top(self, width: int) -> V: ...
    def bottom(self, width: int) -> V: ...
    def constant(self, value: int, width: int) -> V: ...
    def join(self, a: V, b: V) -> V: ...
    def unary(self, op: str, a: V) -> V: ...
    def binary(self, op: str, a: V, b: V) -> V: ...
    def as_constant(self, value: V) -> Optional[int]: ...
    def compare(self, cc: str, a: V, b: V) -> Optional[bool]: ...


@dataclass(frozen=True, slots=True)
class AnalysisKey(Generic[V]):
    key_id: str


class AnalysisCache(Protocol):
    def get(self, fn: FunctionUnit, key: AnalysisKey[V], compute: Any) -> V: ...
    def invalidate(self, fn: FunctionUnit) -> None: ...
    def clear(self) -> None: ...
