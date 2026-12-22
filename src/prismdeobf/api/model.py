from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Generic, Optional, Protocol, Sequence, TypeVar

if TYPE_CHECKING:
    from .analysis import AnalysisCache
    from .arch import ArchSpec
    from .emu import EmuContext, MemorySnapshot, VirtualMemory
    from .host_abi import ExecutionTrace
    from .ir import IrFunction, IrTransactionManager
    from .sandbox import SandboxService

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class ContextKey(Generic[T]):
    key_id: str
    value_type: type[T]


class NativeTag(Enum):
    PACKED_SECTION = auto()
    OEP_CANDIDATE = auto()
    JNI_EXPORT = auto()
    JNI_REGISTERED = auto()
    OBFUSCATED_CFF = auto()
    VIRTUALIZED_VM = auto()
    SEH_CONTROL_FLOW = auto()
    ANTI_DEBUG_GUARD = auto()
    LIFTED = auto()


class DiagnosticLevel(Enum):
    INFO = "info"
    WARN = "warn"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class Diagnostic:
    level: DiagnosticLevel
    source: str
    message: str
    address: Optional[int] = None


@dataclass(frozen=True, slots=True)
class AuditEntry:
    category: str
    source: str
    detail: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SectionInfo:
    name: str
    va: int
    vsize: int
    raw_offset: int
    raw_size: int
    characteristics: int
    readable: bool = True
    writable: bool = False
    executable: bool = False


@dataclass(frozen=True, slots=True)
class ExportInfo:
    name: str
    ordinal: int
    va: int
    rva: int


@dataclass(frozen=True, slots=True)
class ImportInfo:
    dll: str
    name: str
    iat_va: int
    ordinal: Optional[int] = None


@dataclass(frozen=True, slots=True)
class RuntimeFunctionEntry:
    begin_rva: int
    end_rva: int
    unwind_info_rva: int


@dataclass(frozen=True, slots=True)
class JniBinding:
    native_addr: int
    java_owner: str
    java_name: str
    java_desc: str
    is_static: bool
    source: str


class BinaryImage(Protocol):
    format_name: str
    arch_kind: str
    image_base: int
    entry_point: int
    size_of_image: int
    raw_bytes: bytes

    def sections(self) -> Sequence[SectionInfo]: ...
    def section(self, name: str) -> Optional[SectionInfo]: ...
    def section_containing(self, va: int) -> Optional[SectionInfo]: ...
    def exports(self) -> Sequence[ExportInfo]: ...
    def imports(self) -> Sequence[ImportInfo]: ...
    def runtime_functions(self) -> Sequence[RuntimeFunctionEntry]: ...
    def tls_callbacks(self) -> Sequence[int]: ...
    def read_va(self, va: int, size: int) -> Optional[bytes]: ...


@dataclass
class FunctionUnit:
    entry_addr: int
    name: str
    arch: ArchSpec
    binding: Optional[JniBinding] = None
    tags: set[NativeTag] = field(default_factory=set)
    revision: int = 0
    ir_module: Optional[IrFunction] = None
    lifted_strategy: Optional[str] = None
    confidence: float = 0.0
    self_check_passed: int = 0
    self_check_failed: int = 0
    golden_traces: list[ExecutionTrace] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)

    def bump_revision(self) -> None:
        self.revision += 1


class AuditLedger(Protocol):
    def record(self, category: str, source: str, detail: str, **metadata: object) -> None: ...
    def entries(self, category: Optional[str] = None) -> Sequence[AuditEntry]: ...


class NativeSession(Protocol):
    image: BinaryImage
    memory: VirtualMemory
    emulator: EmuContext
    arch: ArchSpec
    analysis: AnalysisCache
    transactions: IrTransactionManager
    audit: AuditLedger
    sandbox: Optional[SandboxService]

    def functions(self) -> Sequence[FunctionUnit]: ...
    def find_function(self, addr: int) -> Optional[FunctionUnit]: ...
    def register_function(self, fn: FunctionUnit) -> FunctionUnit: ...
    def save_snapshot(self, name: str) -> MemorySnapshot: ...
    def get_snapshot(self, name: str) -> Optional[MemorySnapshot]: ...
    def restore_snapshot(self, name: str) -> None: ...
    def get_ext(self, key: ContextKey[T]) -> Optional[T]: ...
    def put_ext(self, key: ContextKey[T], value: T) -> None: ...
    def add_diagnostic(self, level: DiagnosticLevel, source: str, message: str, address: Optional[int] = None) -> None: ...
    def diagnostics(self) -> Sequence[Diagnostic]: ...
