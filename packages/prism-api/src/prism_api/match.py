from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Protocol, Sequence

if TYPE_CHECKING:
    from .arch import InsnView
    from .ir import IrFunction


@dataclass(frozen=True, slots=True)
class MatchHit:
    items: tuple[Any, ...]
    captures: dict[str, Any] = field(default_factory=dict)
    node_id: Optional[int] = None

    def get(self, name: str, default: Any = None) -> Any:
        return self.captures.get(name, default)

    def const(self, name: str) -> int:
        return int(self.captures[name])


class NativeMatcher(Protocol):
    def find_all(self, insns: Sequence[InsnView]) -> list[MatchHit]: ...


class IrMatcher(Protocol):
    def find_all(self, fn_ir: IrFunction) -> list[MatchHit]: ...
