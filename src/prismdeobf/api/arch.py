from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Protocol


class ArchKind(Enum):
    X86_64 = "x86_64"
    X86_32 = "x86"
    ARM64 = "arm64"


@dataclass(frozen=True, slots=True)
class RegSlice:
    parent_id: int
    name: str
    bit_width: int
    bit_offset: int = 0
    is_vector: bool = False


class OperandKind(Enum):
    REG = auto()
    IMM = auto()
    MEM = auto()


@dataclass(frozen=True, slots=True)
class MemOperand:
    base: Optional[RegSlice]
    index: Optional[RegSlice]
    scale: int
    disp: int
    segment: Optional[str]
    bit_width: int
    addr_size_32: bool = False


@dataclass(frozen=True, slots=True)
class InsnView:
    address: int
    size: int
    mnemonic: str
    op_str: str
    operands: tuple[tuple[OperandKind, object], ...]
    regs_read: frozenset[RegSlice]
    regs_write: frozenset[RegSlice]
    flags_read: frozenset[str]
    flags_write: frozenset[str]
    is_branch: bool
    is_call: bool
    is_ret: bool
    branch_target: Optional[int] = None
    cond_code: Optional[str] = None


@dataclass(frozen=True, slots=True)
class CallingConvention:
    name: str
    int_arg_regs: tuple[str, ...]
    float_arg_regs: tuple[str, ...]
    int_ret_reg: str
    float_ret_reg: str
    stack_pointer: str
    frame_pointer: str
    callee_saved: frozenset[str]
    shadow_space: int = 0
    stack_align: int = 16


class ArchSpec(Protocol):
    kind: ArchKind
    ptr_bits: int

    def parent_reg_name(self, parent_id: int) -> str: ...
    def resolve_reg(self, name: str) -> Optional[RegSlice]: ...
    def normalize_cc(self, cc: str) -> Optional[str]: ...
    def calling_convention(self, abi: str) -> CallingConvention: ...
    def decode_one(self, code: bytes, addr: int) -> Optional[InsnView]: ...
    def decode_linear(self, code: bytes, addr: int, max_insns: int = 1024) -> list[InsnView]: ...
