from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Optional, Protocol, Sequence

if TYPE_CHECKING:
    from .emu import EmuContext
    from .model import FunctionUnit, JniBinding


class HostMode(Enum):
    CONCRETE = "concrete"
    SYMBOLIC = "symbolic"


@dataclass(frozen=True, slots=True)
class SymbolicHostObject:
    handle: int
    kind: str
    owner: str
    name: str = ""
    desc: str = ""
    is_static: bool = False


@dataclass(frozen=True, slots=True)
class HostEvent:
    kind: str
    target: str
    args: tuple[object, ...]
    result: object = None


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    args: tuple[object, ...]
    return_value: object = None
    exception: Optional[str] = None
    events: tuple[HostEvent, ...] = field(default_factory=tuple)
    instructions_run: int = 0
    stop_reason: str = "RETURNED"


class HostAbiPlugin(Protocol):
    host_id: str

    def install(self, emu: EmuContext, mode: HostMode = HostMode.CONCRETE) -> None: ...
    def set_mode(self, mode: HostMode) -> None: ...
    def mode(self) -> HostMode: ...
    def discovered_bindings(self) -> Sequence[JniBinding]: ...
    def resolve_handle(self, handle: int) -> Optional[SymbolicHostObject]: ...
    def call_function(self, emu: EmuContext, fn: FunctionUnit, args: Sequence[object]) -> ExecutionTrace: ...
