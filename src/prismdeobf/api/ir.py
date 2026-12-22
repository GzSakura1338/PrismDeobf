from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional, Protocol, Union

if TYPE_CHECKING:
    from .model import NativeSession


@dataclass(frozen=True, slots=True)
class IrType:
    kind: str
    host_desc: Optional[str] = None

    @property
    def bit_width(self) -> int:
        return {"i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64, "f32": 32, "f64": 64, "ptr": 64, "host_ref": 64, "void": 0}.get(self.kind, 64)


I1 = IrType("i1")
I8 = IrType("i8")
I16 = IrType("i16")
I32 = IrType("i32")
I64 = IrType("i64")
F32 = IrType("f32")
F64 = IrType("f64")
PTR = IrType("ptr")
VOID = IrType("void")


@dataclass(frozen=True, slots=True)
class IrValue:
    val_id: int
    ir_type: IrType


@dataclass(frozen=True, slots=True)
class ConstValue(IrValue):
    value: int | float | str | None = 0


@dataclass(frozen=True, slots=True)
class ParamValue(IrValue):
    index: int = 0
    name: str = ""


@dataclass(frozen=True, slots=True)
class PureOp(IrValue):
    op: str = ""
    args: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class EffectResult(IrValue):
    effect_id: int = 0


@dataclass(frozen=True, slots=True)
class PhiNode(IrValue):
    incoming: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class Effect:
    effect_id: int
    kind: str
    target: object
    args: tuple[int, ...] = ()
    result_id: Optional[int] = None
    result_type: Optional[IrType] = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Jump:
    target: str


@dataclass(frozen=True, slots=True)
class CondBranch:
    cond_id: int
    true_target: str
    false_target: str


@dataclass(frozen=True, slots=True)
class Switch:
    value_id: int
    cases: tuple[tuple[int, str], ...]
    default_target: str


@dataclass(frozen=True, slots=True)
class Return:
    value_id: Optional[int] = None


@dataclass(frozen=True, slots=True)
class Throw:
    value_id: int


Terminator = Union[Jump, CondBranch, Switch, Return, Throw]


@dataclass(frozen=True, slots=True)
class TryCatchRegion:
    start_label: str
    end_label: str
    handler_label: str
    exception_type: str = "java/lang/Throwable"


@dataclass
class IrBlock:
    label: str
    phis: list[PhiNode] = field(default_factory=list)
    effects: list[Effect] = field(default_factory=list)
    terminator: Terminator = field(default_factory=Return)


@dataclass
class IrFunction:
    name: str
    params: list[ParamValue]
    return_type: IrType
    entry_label: str
    blocks: dict[str, IrBlock] = field(default_factory=dict)
    values: dict[int, IrValue] = field(default_factory=dict)
    try_catch: list[TryCatchRegion] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)
    next_val_id: int = 1
    next_effect_id: int = 1
    revision: int = 0

    def alloc_val_id(self) -> int:
        vid = self.next_val_id
        self.next_val_id += 1
        return vid

    def alloc_effect_id(self) -> int:
        eid = self.next_effect_id
        self.next_effect_id += 1
        return eid


@dataclass(frozen=True, slots=True)
class IrTransactionOptions:
    pass_id: str
    verify_ssa: bool = True
    max_estimated_code_bytes: Optional[int] = None


@dataclass(frozen=True, slots=True)
class IrTransactionOutcome:
    committed: bool
    changed: bool
    reason: str = ""
    errors: tuple[str, ...] = ()


class IrTransactionManager(Protocol):
    def mutate_ir(
        self,
        fn_ir: IrFunction,
        options: IrTransactionOptions,
        mutator: Callable[[IrFunction], None],
    ) -> IrTransactionOutcome: ...


class IrPass(Protocol):
    pass_id: str
    def transform_ir(self, session: NativeSession, fn_ir: IrFunction) -> bool: ...
