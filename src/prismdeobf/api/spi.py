from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Generic, Mapping, Optional, Protocol, Sequence, TypeVar

if TYPE_CHECKING:
    from .arch import ArchKind, InsnView
    from .emu import AbiArgs, CpuBackendFactory, CpuException, EmuContext
    from .ir import IrFunction
    from .model import BinaryImage, FunctionUnit, JniBinding, NativeSession
    from .sandbox import NetRouteRule

V = TypeVar("V")

ApiHandler = Callable[["EmuContext", "AbiArgs"], int]


class PipelinePhase(Enum):
    UNPACK = "unpack"
    NATIVE_DEOBF = "native_deobf"
    LIFT_AND_OPT = "lift_and_opt"
    EMIT_VERIFY = "emit_verify"


@dataclass(frozen=True, slots=True)
class PassMetadata:
    pass_id: str
    phase: PipelinePhase
    run_after: frozenset[str] = field(default_factory=frozenset)
    run_before: frozenset[str] = field(default_factory=frozenset)
    supports_fixed_point: bool = True
    max_iterations: int = 8
    description: str = ""


@dataclass(frozen=True, slots=True)
class PassConfig:
    values: Mapping[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


@dataclass(frozen=True, slots=True)
class PassResult:
    changes: int = 0
    succeeded: bool = True
    summary: str = ""
    details: dict[str, object] = field(default_factory=dict)

    @classmethod
    def changed(cls, count: int, summary: str = "", **details: object) -> PassResult:
        return cls(changes=count, succeeded=True, summary=summary, details=dict(details))

    @classmethod
    def no_op(cls, summary: str = "") -> PassResult:
        return cls(changes=0, succeeded=True, summary=summary)

    @classmethod
    def failed(cls, summary: str, **details: object) -> PassResult:
        return cls(changes=0, succeeded=False, summary=summary, details=dict(details))


class Pass(Protocol):
    def execute(self, session: NativeSession) -> PassResult: ...


class PassFactory(Protocol):
    def metadata(self) -> PassMetadata: ...
    def create(self, config: PassConfig) -> Pass: ...


class OsEnvPlugin(Protocol):
    env_id: str
    supported_arches: frozenset[ArchKind]

    def initialize(self, emu: EmuContext, image: Optional[BinaryImage] = None) -> None: ...
    def register_api_handler(self, module: str, symbol: str, handler: ApiHandler) -> None: ...
    def register_syscall_handler(self, syscall_num: int, handler: ApiHandler) -> None: ...
    def dispatch_exception(self, emu: EmuContext, exc: CpuException) -> bool: ...
    def lookup_export(self, module: str, symbol: str) -> Optional[int]: ...
    def unresolved_api_calls(self) -> Mapping[str, int]: ...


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


@dataclass(frozen=True, slots=True)
class EmitArtifact:
    emitter_id: str
    out_dir: Path
    files: tuple[Path, ...] = field(default_factory=tuple)
    summary: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


class TargetEmitter(Protocol):
    emitter_id: str

    def emit(self, session: NativeSession, functions: Sequence[FunctionUnit], out_dir: Path) -> EmitArtifact: ...


class GateStatus(Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class GateFinding:
    code: str
    message: str
    subject: str = ""
    severity: GateStatus = GateStatus.WARN


@dataclass(frozen=True, slots=True)
class GateReport:
    gate_id: str
    status: GateStatus
    summary: str
    findings: tuple[GateFinding, ...] = field(default_factory=tuple)
    metrics: dict[str, object] = field(default_factory=dict)


class VerificationGate(Protocol):
    gate_id: str

    def evaluate(self, session: NativeSession, config: Optional[Mapping[str, object]] = None) -> GateReport: ...


@dataclass(frozen=True, slots=True)
class PluginDescriptor:
    plugin_id: str
    version: str
    api_range: str
    description: str
    dependencies: tuple[str, ...] = ()


class ExtensionRegistrar(Protocol):
    def register_cpu_backend(self, backend: CpuBackendFactory) -> None: ...
    def register_os_env(self, env: OsEnvPlugin) -> None: ...
    def register_host_abi(self, host: HostAbiPlugin) -> None: ...
    def register_unpack_pass(self, factory: PassFactory) -> None: ...
    def register_native_pass(self, factory: PassFactory) -> None: ...
    def register_lifter(self, strategy: LifterStrategy) -> None: ...
    def register_ir_pass(self, factory: PassFactory) -> None: ...
    def register_abstract_domain(self, domain: AbstractDomain[object]) -> None: ...
    def register_emitter(self, emitter: TargetEmitter) -> None: ...
    def register_verifier(self, verifier: VerificationGate) -> None: ...
    def register_net_route(self, rule: NetRouteRule) -> None: ...


class PrismPlugin(Protocol):
    def descriptor(self) -> PluginDescriptor: ...
    def register(self, registrar: ExtensionRegistrar) -> None: ...
