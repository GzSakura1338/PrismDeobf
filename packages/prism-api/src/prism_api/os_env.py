from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Mapping, Optional, Protocol

if TYPE_CHECKING:
    from .arch import ArchKind
    from .emu import AbiArgs, CpuException, EmuContext
    from .model import BinaryImage

ApiHandler = Callable[["EmuContext", "AbiArgs"], int]


class OsEnvPlugin(Protocol):
    env_id: str
    supported_arches: frozenset[ArchKind]

    def initialize(self, emu: EmuContext, image: Optional[BinaryImage] = None) -> None: ...
    def register_api_handler(self, module: str, symbol: str, handler: ApiHandler) -> None: ...
    def register_syscall_handler(self, syscall_num: int, handler: ApiHandler) -> None: ...
    def dispatch_exception(self, emu: EmuContext, exc: CpuException) -> bool: ...
    def lookup_export(self, module: str, symbol: str) -> Optional[int]: ...
    def unresolved_api_calls(self) -> Mapping[str, int]: ...
