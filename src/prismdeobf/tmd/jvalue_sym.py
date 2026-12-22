from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG, X86_REG_RIP

from prismdeobf.runtime.jni import jni_function_names

MASK64 = (1 << 64) - 1
MASK32 = 0xFFFFFFFF

_JNI_NAMES: tuple[str, ...] = tuple(jni_function_names())

_REG_INFO: dict[str, tuple[str, int, int]] = {}
for _name in ("rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"):
    _REG_INFO[_name] = (_name, 64, 0)
for _p, _r in (("e", "r"),):
    for _base in ("ax", "bx", "cx", "dx", "si", "di", "bp", "sp"):
        _REG_INFO[f"e{_base}"] = (f"r{_base}", 32, 0)
        _REG_INFO[_base] = (f"r{_base}", 16, 0)
for _c in ("a", "b", "c", "d"):
    _REG_INFO[f"{_c}l"] = (f"r{_c}x", 8, 0)
    _REG_INFO[f"{_c}h"] = (f"r{_c}x", 8, 8)
for _b in ("si", "di", "bp", "sp"):
    _REG_INFO[f"{_b}l"] = (f"r{_b}", 8, 0)
for _i in range(8, 16):
    _REG_INFO[f"r{_i}d"] = (f"r{_i}", 32, 0)
    _REG_INFO[f"r{_i}w"] = (f"r{_i}", 16, 0)
    _REG_INFO[f"r{_i}b"] = (f"r{_i}", 8, 0)

_JCC_MAP: dict[str, str] = {
    "je": "e", "jz": "e",
    "jne": "ne", "jnz": "ne",
    "jl": "l", "jnge": "l",
    "jle": "le", "jng": "le",
    "jg": "g", "jnle": "g",
    "jge": "ge", "jnl": "ge",
    "jb": "b", "jc": "b", "jnae": "b",
    "jbe": "be", "jna": "be",
    "ja": "a", "jnbe": "a",
    "jae": "ae", "jnc": "ae", "jnb": "ae",
    "js": "s", "jns": "ns",
}
_SETCC_MAP = {("set" + k[1:]): v for k, v in _JCC_MAP.items()}
_CMOV_MAP = {("cmov" + k[1:]): v for k, v in _JCC_MAP.items()}
_INVERT_CC = {
    "e": "ne", "ne": "e",
    "l": "ge", "ge": "l",
    "le": "g", "g": "le",
    "b": "ae", "ae": "b",
    "be": "a", "a": "be",
    "s": "ns", "ns": "s",
}


@dataclass(frozen=True, slots=True)
class SymExpr:
    pass


@dataclass(frozen=True, slots=True)
class Const(SymExpr):
    value: int
    bits: int = 64


@dataclass(frozen=True, slots=True)
class FConst(SymExpr):
    value: float
    bits: int = 64


@dataclass(frozen=True, slots=True)
class RegInit(SymExpr):
    reg: str
    bits: int = 64


@dataclass(frozen=True, slots=True)
class Slot(SymExpr):
    offset: int
    size: int = 8


@dataclass(frozen=True, slots=True)
class Global(SymExpr):
    addr: int
    size: int = 8


@dataclass(frozen=True, slots=True)
class Load(SymExpr):
    addr: SymExpr
    size: int = 8


@dataclass(frozen=True, slots=True)
class BinOp(SymExpr):
    op: str
    lhs: SymExpr
    rhs: SymExpr
    bits: int = 64


@dataclass(frozen=True, slots=True)
class FBinOp(SymExpr):
    op: str
    lhs: SymExpr
    rhs: SymExpr
    bits: int = 64


@dataclass(frozen=True, slots=True)
class UnOp(SymExpr):
    op: str
    operand: SymExpr
    bits: int = 64


@dataclass(frozen=True, slots=True)
class Cast(SymExpr):
    kind: str  # "zext" | "sext" | "trunc"
    operand: SymExpr
    bits: int


@dataclass(frozen=True, slots=True)
class FCast(SymExpr):
    kind: str  # "i2f" | "i2d" | "f2i" | "d2i" | "f2d" | "d2f"
    operand: SymExpr
    bits: int


@dataclass(frozen=True, slots=True)
class Cmp(SymExpr):
    cc: str
    lhs: SymExpr
    rhs: SymExpr
    bits: int = 64


@dataclass(frozen=True, slots=True)
class FCmp(SymExpr):
    cc: str
    lhs: SymExpr
    rhs: SymExpr
    bits: int = 64


@dataclass(frozen=True, slots=True)
class Sel(SymExpr):
    cond: SymExpr
    then_expr: SymExpr
    else_expr: SymExpr
    bits: int = 64


@dataclass(frozen=True, slots=True)
class CallResult(SymExpr):
    call_id: int
    jni_op: Optional[str]
    helper_kind: str
    target_va: Optional[int]
    args: tuple[SymExpr, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class SlotWrite:
    offset: int
    expr: SymExpr
    size: int = 8


@dataclass(frozen=True, slots=True)
class MemStore:
    addr: SymExpr
    expr: SymExpr
    size: int = 8


@dataclass(frozen=True, slots=True)
class CallEffect:
    call_id: int
    call_va: int
    target_va: Optional[int]
    jni_op: Optional[str]
    helper_kind: str
    args: tuple[SymExpr, ...]
    cache_addr: Optional[int] = None


@dataclass(frozen=True, slots=True)
class HelperInfo:
    va: int
    kind: str  # "jni_wrapper" | "excheck" | "exoccur" | "exclear" | "lazy_class" | "lazy_method" | "lazy_field" | "lazy_string" | "plumb" | "exit" | "unknown"
    jni_op: Optional[str] = None
    jni_index: Optional[int] = None
    cache_addr: Optional[int] = None


@dataclass
class CfgBlock:
    start_va: int
    insns: list[object] = field(default_factory=list)
    succs: list[int] = field(default_factory=list)
    branch_target: Optional[int] = None
    fallthrough: Optional[int] = None
    branch_cc: Optional[str] = None
    ends_with_ret: bool = False
    ends_with_indirect: bool = False


@dataclass
class BlockSymState:
    start_va: int
    regs: dict[str, SymExpr]
    xmms: dict[str, SymExpr]
    slot_writes: list[SlotWrite]
    mem_stores: list[MemStore]
    calls: list[CallEffect]
    branch_cond: Optional[SymExpr] = None
    branch_target: Optional[int] = None
    fallthrough: Optional[int] = None
    ret_expr: Optional[SymExpr] = None


MemReader = Callable[[int, int], bytes]


_CS_X64_CACHE: Optional[Cs] = None


def get_cs_x64() -> Cs:
    global _CS_X64_CACHE
    if _CS_X64_CACHE is None:
        md = Cs(CS_ARCH_X86, CS_MODE_64)
        md.detail = True
        _CS_X64_CACHE = md
    return _CS_X64_CACHE


def _disasm_one_chunk(mem_reader: MemReader, va: int, max_bytes: int = 4096) -> list[object]:
    md = get_cs_x64()
    try:
        raw = mem_reader(va, max_bytes)
    except Exception:
        return []
    if not raw:
        return []
    return list(md.disasm(raw, va))


def build_x64_cfg(
    mem_reader: MemReader,
    entry_va: int,
    *,
    max_insns: int = 4096,
    max_blocks: int = 256,
) -> dict[int, CfgBlock]:
    md = get_cs_x64()
    insns_by_addr: dict[int, object] = {}
    queue: collections.deque[int] = collections.deque([entry_va])
    block_starts: set[int] = {entry_va}
    visited_starts: set[int] = set()

    while queue and len(visited_starts) < max_blocks and len(insns_by_addr) < max_insns:
        cur = queue.popleft()
        if cur in visited_starts:
            continue
        visited_starts.add(cur)
        addr = cur
        stop_block = False
        steps = 0
        while not stop_block and steps < 512 and len(insns_by_addr) < max_insns:
            if addr in insns_by_addr:
                block_starts.add(addr)
                break
            try:
                raw = mem_reader(addr, 256)
            except Exception:
                break
            if not raw:
                break
            decoded_any = False
            for ins in md.disasm(raw, addr):
                decoded_any = True
                steps += 1
                if ins.address in insns_by_addr:
                    block_starts.add(ins.address)
                    stop_block = True
                    break
                insns_by_addr[ins.address] = ins
                mn = ins.mnemonic
                nxt = ins.address + ins.size
                if mn in ("ret", "retn", "hlt", "ud2", "int3"):
                    stop_block = True
                    break
                if mn == "jmp":
                    if ins.operands and ins.operands[0].type == X86_OP_IMM:
                        tgt = int(ins.operands[0].imm)
                        block_starts.add(tgt)
                        if tgt not in visited_starts:
                            queue.append(tgt)
                    stop_block = True
                    break
                if mn in _JCC_MAP:
                    if ins.operands and ins.operands[0].type == X86_OP_IMM:
                        tgt = int(ins.operands[0].imm)
                        block_starts.add(tgt)
                        if tgt not in visited_starts:
                            queue.append(tgt)
                    block_starts.add(nxt)
                    if nxt not in visited_starts:
                        queue.append(nxt)
                    stop_block = True
                    break
                addr = nxt
                if len(insns_by_addr) >= max_insns or steps >= 512:
                    stop_block = True
                    break
            if not decoded_any:
                break

    blocks: dict[int, CfgBlock] = {}
    for start in sorted(block_starts):
        if start not in insns_by_addr:
            continue
        blk = CfgBlock(start_va=start)
        addr = start
        while addr in insns_by_addr:
            if addr != start and addr in block_starts:
                blk.fallthrough = addr
                blk.succs.append(addr)
                break
            ins = insns_by_addr[addr]
            blk.insns.append(ins)
            mn = ins.mnemonic
            nxt = ins.address + ins.size
            if mn in ("ret", "retn"):
                blk.ends_with_ret = True
                break
            if mn in ("hlt", "ud2", "int3"):
                break
            if mn == "jmp":
                if ins.operands and ins.operands[0].type == X86_OP_IMM:
                    tgt = int(ins.operands[0].imm)
                    blk.branch_target = tgt
                    blk.succs.append(tgt)
                else:
                    blk.ends_with_indirect = True
                break
            if mn in _JCC_MAP:
                blk.branch_cc = _JCC_MAP[mn]
                if ins.operands and ins.operands[0].type == X86_OP_IMM:
                    tgt = int(ins.operands[0].imm)
                    blk.branch_target = tgt
                    blk.succs.append(tgt)
                blk.fallthrough = nxt
                blk.succs.append(nxt)
                break
            addr = nxt
        blocks[start] = blk
    return blocks


def _eval_const_bin(op: str, a: int, b: int, bits: int) -> int:
    mask = (1 << bits) - 1
    if op == "add":
        return (a + b) & mask
    if op == "sub":
        return (a - b) & mask
    if op == "mul":
        return (a * b) & mask
    if op == "and":
        return (a & b) & mask
    if op == "or":
        return (a | b) & mask
    if op == "xor":
        return (a ^ b) & mask
    if op == "shl":
        return (a << (b & (bits - 1))) & mask
    if op == "lshr":
        return ((a & mask) >> (b & (bits - 1))) & mask
    if op == "ashr":
        sa = a - (1 << bits) if a & (1 << (bits - 1)) else a
        return (sa >> (b & (bits - 1))) & mask
    raise KeyError(op)


def make_bin(op: str, lhs: SymExpr, rhs: SymExpr, bits: int = 64) -> SymExpr:
    if isinstance(lhs, Const) and isinstance(rhs, Const) and op in ("add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr"):
        return Const(_eval_const_bin(op, lhs.value, rhs.value, bits), bits)
    if op in ("add", "sub", "or", "xor") and isinstance(rhs, Const) and rhs.value == 0:
        return lhs
    if op in ("add", "or", "xor") and isinstance(lhs, Const) and lhs.value == 0:
        return rhs
    if op == "xor" and lhs == rhs:
        return Const(0, bits)
    if op == "and" and isinstance(rhs, Const) and rhs.value == 0:
        return Const(0, bits)
    return BinOp(op, lhs, rhs, bits)


def _signed_val(val: int, bits: int) -> int:
    mask = (1 << bits) - 1
    v = val & mask
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def _classify_single_helper(
    mem_reader: MemReader,
    va: int,
    jni_names: Sequence[str],
) -> HelperInfo:
    insns = _disasm_one_chunk(mem_reader, va, max_bytes=256)
    if not insns:
        return HelperInfo(va, "unknown")
    # 短链检查：纯 ret / mov rax, [rcx]; jmp [rax+off]
    if insns[0].mnemonic in ("ret", "retn"):
        return HelperInfo(va, "plumb")

    env_regs: set[str] = {"rcx", "rdi"}
    vtbl_regs: set[str] = set()
    cache_addr: Optional[int] = None
    found_jni_idx: Optional[int] = None
    has_lazy_guard = False

    for ins in insns[:40]:
        mn = ins.mnemonic
        ops = ins.operands
        if mn == "cmp" and len(ops) == 2 and ops[0].type == X86_OP_MEM and ops[0].mem.base == X86_REG_RIP:
            cache_addr = ins.address + ins.size + ops[0].mem.disp
            has_lazy_guard = True
        if mn == "mov" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG:
            dst = _REG_INFO.get(ins.reg_name(ops[0].reg), (ins.reg_name(ops[0].reg), 64, 0))[0]
            src = _REG_INFO.get(ins.reg_name(ops[1].reg), (ins.reg_name(ops[1].reg), 64, 0))[0]
            if src in env_regs:
                env_regs.add(dst)
            if src in vtbl_regs:
                vtbl_regs.add(dst)
        if mn == "mov" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM:
            dst = _REG_INFO.get(ins.reg_name(ops[0].reg), (ins.reg_name(ops[0].reg), 64, 0))[0]
            if ops[1].mem.base != 0 and ops[1].mem.disp == 0 and ops[1].mem.index == 0:
                base = _REG_INFO.get(ins.reg_name(ops[1].mem.base), (ins.reg_name(ops[1].mem.base), 64, 0))[0]
                if base in env_regs:
                    vtbl_regs.add(dst)
        if mn in ("jmp", "call") and len(ops) == 1 and ops[0].type == X86_OP_MEM and ops[0].mem.base != 0 and ops[0].mem.index == 0:
            base = _REG_INFO.get(ins.reg_name(ops[0].mem.base), (ins.reg_name(ops[0].mem.base), 64, 0))[0]
            if base in vtbl_regs and ops[0].mem.disp >= 0 and ops[0].mem.disp % 8 == 0:
                idx = ops[0].mem.disp // 8
                if 0 <= idx < len(jni_names):
                    found_jni_idx = idx
                    break
        if mn == "mov" and len(ops) == 2 and ops[0].type == X86_OP_REG and ops[1].type == X86_OP_MEM:
            if ops[1].mem.base == X86_REG_RIP and cache_addr is None:
                cache_addr = ins.address + ins.size + ops[1].mem.disp
        if mn in ("ret", "retn") and found_jni_idx is None:
            break

    if found_jni_idx is not None:
        jname = jni_names[found_jni_idx]
        if has_lazy_guard and cache_addr is not None:
            if jname == "FindClass":
                return HelperInfo(va, "lazy_class", jname, found_jni_idx, cache_addr)
            if jname in ("GetMethodID", "GetStaticMethodID"):
                return HelperInfo(va, "lazy_method", jname, found_jni_idx, cache_addr)
            if jname in ("GetFieldID", "GetStaticFieldID"):
                return HelperInfo(va, "lazy_field", jname, found_jni_idx, cache_addr)
            if jname in ("NewStringUTF", "NewString"):
                return HelperInfo(va, "lazy_string", jname, found_jni_idx, cache_addr)
        if jname == "ExceptionCheck":
            return HelperInfo(va, "excheck", jname, found_jni_idx)
        if jname == "ExceptionOccurred":
            return HelperInfo(va, "exoccur", jname, found_jni_idx)
        if jname == "ExceptionClear":
            return HelperInfo(va, "exclear", jname, found_jni_idx)
        if jname in ("DeleteLocalRef", "NewLocalRef", "EnsureLocalCapacity", "PushLocalFrame", "PopLocalFrame"):
            return HelperInfo(va, "plumb", jname, found_jni_idx)
        if jname in ("Throw", "ThrowNew", "FatalError"):
            return HelperInfo(va, "exit", jname, found_jni_idx)
        return HelperInfo(va, "jni_wrapper", jname, found_jni_idx)
    return HelperInfo(va, "unknown")


def classify_helpers(
    mem_reader: MemReader,
    helper_addrs: Sequence[int],
    jni_names: Optional[Sequence[str]] = None,
) -> dict[int, HelperInfo]:
    names = tuple(jni_names) if jni_names is not None else _JNI_NAMES
    out: dict[int, HelperInfo] = {}
    for va in sorted(set(helper_addrs)):
        if va:
            out[va] = _classify_single_helper(mem_reader, va, names)
    return out


def collect_lazy_calls(
    mem_reader: MemReader,
    helper_map: Mapping[int, HelperInfo],
    cache_map: Mapping[int, dict[str, object]],
) -> dict[int, dict[str, object]]:
    merged: dict[int, dict[str, object]] = {k: dict(v) for k, v in cache_map.items()}
    for info in helper_map.values():
        if info.cache_addr is None or not info.kind.startswith("lazy_"):
            continue
        if info.cache_addr in merged:
            continue
        entry: dict[str, object] = {"kind": info.kind[5:], "jni_op": info.jni_op or ""}
        # 静态扫取该 helper 内 RIP 相对字符串常量线索（若有）
        insns = _disasm_one_chunk(mem_reader, info.va, max_bytes=160)
        str_hints: list[str] = []
        for ins in insns[:24]:
            if ins.mnemonic == "lea" and len(ins.operands) == 2 and ins.operands[1].type == X86_OP_MEM and ins.operands[1].mem.base == X86_REG_RIP:
                s_va = ins.address + ins.size + ins.operands[1].mem.disp
                try:
                    raw = mem_reader(s_va, 128)
                    nul = raw.find(b"\x00")
                    if nul > 0:
                        txt = raw[:nul].decode("ascii", errors="strict")
                        if all(32 <= ord(ch) < 127 for ch in txt):
                            str_hints.append(txt)
                except (UnicodeDecodeError, ValueError, KeyError, IndexError):
                    pass
        if str_hints:
            if info.kind == "lazy_class":
                entry["owner"] = str_hints[0]
            elif info.kind == "lazy_string":
                entry["name"] = str_hints[0]
            elif len(str_hints) >= 2:
                entry["name"] = str_hints[0]
                entry["desc"] = str_hints[1]
            else:
                entry["name"] = str_hints[0]
        merged[info.cache_addr] = entry
    return merged


def _combine_flags(cc: str, flags: Optional[tuple[str, SymExpr, SymExpr, int]]) -> SymExpr:
    if flags is None:
        return RegInit(f"flag_{cc}", 1)
    kind, lhs, rhs, bits = flags
    if kind == "fcmp":
        return FCmp(cc, lhs, rhs, bits)
    if kind == "test":
        res = make_bin("and", lhs, rhs, bits)
        return Cmp(cc, res, Const(0, bits), bits)
    return Cmp(cc, lhs, rhs, bits)


class SymExprLifter:
    """基本块级 x86-64 表达树符号执行器（支持 GPR 切片、XMM f32/f64、栈槽、RIP 全局与 JNI 虚表调用）。"""

    def __init__(
        self,
        *,
        helper_map: Optional[Mapping[int, HelperInfo]] = None,
        jni_names: Optional[Sequence[str]] = None,
        initial_frame_base: int = 0,
    ) -> None:
        self.helper_map = dict(helper_map or {})
        self.jni_names = tuple(jni_names) if jni_names is not None else _JNI_NAMES
        self.initial_frame_base = initial_frame_base
        self._next_call_id = 1

    def lift_block(
        self,
        block: CfgBlock,
        *,
        init_regs: Optional[Mapping[str, SymExpr]] = None,
        init_slots: Optional[Mapping[int, SymExpr]] = None,
    ) -> BlockSymState:
        regs: dict[str, SymExpr] = {
            r: RegInit(r, 64)
            for r in ("rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
        }
        regs["rsp"] = Const(self.initial_frame_base, 64)
        if init_regs:
            regs.update(init_regs)
        xmms: dict[str, SymExpr] = {f"xmm{i}": RegInit(f"xmm{i}", 64) for i in range(16)}
        slots: dict[int, SymExpr] = dict(init_slots or {})
        slot_writes: list[SlotWrite] = []
        mem_stores: list[MemStore] = []
        calls: list[CallEffect] = []
        flags: Optional[tuple[str, SymExpr, SymExpr, int]] = None
        env_exprs: set[SymExpr] = {regs["rcx"]}
        vtbl_map: dict[SymExpr, str] = {}

        def _read_reg(name: str) -> tuple[SymExpr, int]:
            low = name.lower()
            if low.startswith("xmm"):
                return xmms.get(low, RegInit(low, 64)), 64
            base, bits, off = _REG_INFO.get(low, (low, 64, 0))
            val = regs.get(base, RegInit(base, 64))
            if bits == 64:
                return val, 64
            if off > 0:
                val = make_bin("lshr", val, Const(off, 64), 64)
            if isinstance(val, Const):
                return Const(val.value & ((1 << bits) - 1), bits), bits
            return Cast("trunc", val, bits), bits

        def _write_reg(name: str, expr: SymExpr, bits_hint: Optional[int] = None) -> None:
            low = name.lower()
            if low.startswith("xmm"):
                xmms[low] = expr
                return
            base, bits, off = _REG_INFO.get(low, (low, bits_hint or 64, 0))
            if bits == 64:
                regs[base] = expr
            elif bits == 32:
                # x86-64 写入 32 位寄存器自动零扩展到 64 位
                if isinstance(expr, Const):
                    regs[base] = Const(expr.value & MASK32, 64)
                else:
                    regs[base] = Cast("zext", expr, 32)
            elif bits in (8, 16):
                old = regs.get(base, RegInit(base, 64))
                mask = ((1 << bits) - 1) << off
                if isinstance(old, Const) and isinstance(expr, Const):
                    regs[base] = Const((old.value & ~mask) | ((expr.value << off) & mask), 64)
                else:
                    cleared = make_bin("and", old, Const((~mask) & MASK64, 64), 64)
                    part = Cast("zext", expr, bits)
                    if off:
                        part = make_bin("shl", part, Const(off, 64), 64)
                    regs[base] = make_bin("or", cleared, part, 64)

        def _calc_mem_addr(ins, op) -> SymExpr:
            mem = op.mem
            if mem.base == X86_REG_RIP:
                return Const((ins.address + ins.size + mem.disp) & MASK64, 64)
            addr: SymExpr = Const(0, 64)
            if mem.base != 0:
                bval, _ = _read_reg(ins.reg_name(mem.base))
                addr = bval
            if mem.index != 0:
                ival, _ = _read_reg(ins.reg_name(mem.index))
                term = make_bin("mul", ival, Const(mem.scale, 64), 64) if mem.scale > 1 else ival
                addr = make_bin("add", addr, term, 64)
            if mem.disp != 0:
                addr = make_bin("add", addr, Const(mem.disp & MASK64, 64), 64)
            return addr

        def _is_stack_offset(addr: SymExpr) -> Optional[int]:
            if isinstance(addr, Const) and abs(addr.value - self.initial_frame_base) < 0x10000:
                return addr.value - self.initial_frame_base
            if isinstance(addr, Const) and addr.value >= (1 << 63):
                signed = addr.value - (1 << 64)
                if abs(signed - self.initial_frame_base) < 0x10000:
                    return signed - self.initial_frame_base
            return None

        def _read_op(ins, op) -> tuple[SymExpr, int]:
            if op.type == X86_OP_IMM:
                bits = max(op.size * 8, 8)
                return Const(op.imm & ((1 << bits) - 1), bits), bits
            if op.type == X86_OP_REG:
                return _read_reg(ins.reg_name(op.reg))
            if op.type == X86_OP_MEM:
                bits = max(op.size * 8, 8)
                if op.mem.base == X86_REG_RIP:
                    gaddr = (ins.address + ins.size + op.mem.disp) & MASK64
                    return Global(gaddr, op.size), bits
                addr = _calc_mem_addr(ins, op)
                # 识别加载 JNIEnv* 虚表：[env]
                if op.size == 8 and op.mem.disp == 0 and op.mem.index == 0 and addr in env_exprs:
                    vt = Load(addr, 8)
                    vtbl_map[vt] = "env_vtbl"
                    return vt, 64
                soff = _is_stack_offset(addr)
                if soff is not None:
                    return slots.get(soff, Slot(soff, op.size)), bits
                return Load(addr, op.size), bits
            return Const(0, 64), 64

        def _write_op(ins, op, expr: SymExpr, bits: int) -> None:
            if op.type == X86_OP_REG:
                _write_reg(ins.reg_name(op.reg), expr, bits)
            elif op.type == X86_OP_MEM:
                addr = _calc_mem_addr(ins, op)
                soff = _is_stack_offset(addr)
                if soff is not None:
                    slots[soff] = expr
                    slot_writes.append(SlotWrite(soff, expr, op.size))
                else:
                    mem_stores.append(MemStore(addr, expr, op.size))

        branch_cond: Optional[SymExpr] = None
        for ins in block.insns:
            mn = ins.mnemonic
            ops = ins.operands
            if mn in ("nop", "endbr64", "clflush"):
                continue
            if mn in ("mov", "movabs"):
                src, sbits = _read_op(ins, ops[1])
                _write_op(ins, ops[0], src, sbits)
                if ops[0].type == X86_OP_REG and src in env_exprs:
                    env_exprs.add(_read_reg(ins.reg_name(ops[0].reg))[0])
            elif mn in ("movss", "movsd", "movaps", "movups", "movdqu", "movdqa"):
                src, sbits = _read_op(ins, ops[1])
                _write_op(ins, ops[0], src, 32 if mn == "movss" else 64)
            elif mn == "movd":
                src, _ = _read_op(ins, ops[1])
                _write_op(ins, ops[0], src, 32)
            elif mn == "movq":
                src, _ = _read_op(ins, ops[1])
                _write_op(ins, ops[0], src, 64)
            elif mn == "lea":
                addr = _calc_mem_addr(ins, ops[1])
                _write_op(ins, ops[0], addr, 64)
            elif mn == "movzx":
                src, sbits = _read_op(ins, ops[1])
                dbits = ops[0].size * 8
                val = Const(src.value & ((1 << sbits) - 1), dbits) if isinstance(src, Const) else Cast("zext", src, sbits)
                _write_op(ins, ops[0], val, dbits)
            elif mn in ("movsx", "movsxd"):
                src, sbits = _read_op(ins, ops[1])
                dbits = ops[0].size * 8
                val = Const(_signed_val(src.value, sbits) & ((1 << dbits) - 1), dbits) if isinstance(src, Const) else Cast("sext", src, dbits)
                _write_op(ins, ops[0], val, dbits)
            elif mn == "cdq":
                eax, _ = _read_reg("eax")
                _write_reg("edx", make_bin("ashr", eax, Const(31, 32), 32), 32)
            elif mn == "cqo":
                rax, _ = _read_reg("rax")
                _write_reg("rdx", make_bin("ashr", rax, Const(63, 64), 64), 64)
            elif mn == "cdqe":
                eax, _ = _read_reg("eax")
                _write_reg("rax", Cast("sext", eax, 64), 64)
            elif mn in ("push",):
                val, _ = _read_op(ins, ops[0])
                rsp_v, _ = _read_reg("rsp")
                new_rsp = make_bin("sub", rsp_v, Const(8, 64), 64)
                _write_reg("rsp", new_rsp, 64)
                soff = _is_stack_offset(new_rsp)
                if soff is not None:
                    slots[soff] = val
                    slot_writes.append(SlotWrite(soff, val, 8))
            elif mn == "pop":
                rsp_v, _ = _read_reg("rsp")
                soff = _is_stack_offset(rsp_v)
                val = slots.get(soff, Slot(soff, 8)) if soff is not None else Load(rsp_v, 8)
                _write_op(ins, ops[0], val, 64)
                _write_reg("rsp", make_bin("add", rsp_v, Const(8, 64), 64), 64)
            elif mn in ("add", "sub", "and", "or", "xor", "shl", "sal", "shr", "sar"):
                op_name = {"sal": "shl", "shr": "lshr", "sar": "ashr"}.get(mn, mn)
                lhs, lbits = _read_op(ins, ops[0])
                rhs, _ = _read_op(ins, ops[1])
                res = make_bin(op_name, lhs, rhs, lbits)
                _write_op(ins, ops[0], res, lbits)
                flags = ("cmp", res, Const(0, lbits), lbits)
            elif mn in ("xorps", "xorpd"):
                if ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg:
                    _write_op(ins, ops[0], FConst(0.0, 32 if mn == "xorps" else 64), 64)
            elif mn == "imul":
                if len(ops) == 2:
                    lhs, lbits = _read_op(ins, ops[0])
                    rhs, _ = _read_op(ins, ops[1])
                    _write_op(ins, ops[0], make_bin("mul", lhs, rhs, lbits), lbits)
                elif len(ops) == 3:
                    lhs, lbits = _read_op(ins, ops[1])
                    rhs, _ = _read_op(ins, ops[2])
                    _write_op(ins, ops[0], make_bin("mul", lhs, rhs, lbits), lbits)
            elif mn == "idiv":
                rhs, rbits = _read_op(ins, ops[0])
                num, _ = _read_reg("rax" if rbits == 64 else "eax")
                _write_reg("rax" if rbits == 64 else "eax", BinOp("sdiv", num, rhs, rbits), rbits)
                _write_reg("rdx" if rbits == 64 else "edx", BinOp("srem", num, rhs, rbits), rbits)
            elif mn == "neg":
                lhs, lbits = _read_op(ins, ops[0])
                res = UnOp("neg", lhs, lbits)
                _write_op(ins, ops[0], res, lbits)
                flags = ("cmp", res, Const(0, lbits), lbits)
            elif mn == "not":
                lhs, lbits = _read_op(ins, ops[0])
                _write_op(ins, ops[0], UnOp("not", lhs, lbits), lbits)
            elif mn in ("inc", "dec"):
                lhs, lbits = _read_op(ins, ops[0])
                res = make_bin("add" if mn == "inc" else "sub", lhs, Const(1, lbits), lbits)
                _write_op(ins, ops[0], res, lbits)
                flags = ("cmp", res, Const(0, lbits), lbits)
            elif mn in ("addss", "subss", "mulss", "divss", "addsd", "subsd", "mulsd", "divsd"):
                fop = mn[:3]
                fbits = 32 if mn.endswith("ss") else 64
                lhs, _ = _read_op(ins, ops[0])
                rhs, _ = _read_op(ins, ops[1])
                _write_op(ins, ops[0], FBinOp(fop, lhs, rhs, fbits), fbits)
            elif mn in ("cvtsi2ss", "cvtsi2sd", "cvttss2si", "cvttsd2si", "cvtss2sd", "cvtsd2ss"):
                src, _ = _read_op(ins, ops[1])
                kind_map = {
                    "cvtsi2ss": ("i2f", 32), "cvtsi2sd": ("i2d", 64),
                    "cvttss2si": ("f2i", 32), "cvttsd2si": ("d2i", 32),
                    "cvtss2sd": ("f2d", 64), "cvtsd2ss": ("d2f", 32),
                }
                k, b = kind_map[mn]
                _write_op(ins, ops[0], FCast(k, src, b), b)
            elif mn in ("ucomiss", "ucomisd"):
                lhs, _ = _read_op(ins, ops[0])
                rhs, _ = _read_op(ins, ops[1])
                flags = ("fcmp", lhs, rhs, 32 if mn.endswith("ss") else 64)
            elif mn == "cmp":
                lhs, lbits = _read_op(ins, ops[0])
                rhs, _ = _read_op(ins, ops[1])
                flags = ("cmp", lhs, rhs, lbits)
            elif mn == "test":
                lhs, lbits = _read_op(ins, ops[0])
                rhs, _ = _read_op(ins, ops[1])
                flags = ("test", lhs, rhs, lbits)
            elif mn in _SETCC_MAP:
                cond = _combine_flags(_SETCC_MAP[mn], flags)
                _write_op(ins, ops[0], cond, 8)
            elif mn in _CMOV_MAP:
                cond = _combine_flags(_CMOV_MAP[mn], flags)
                src, sbits = _read_op(ins, ops[1])
                dst, _ = _read_op(ins, ops[0])
                _write_op(ins, ops[0], Sel(cond, src, dst, sbits), sbits)
            elif mn == "call":
                call_id = self._next_call_id
                self._next_call_id += 1
                target_va: Optional[int] = None
                jni_op: Optional[str] = None
                helper_kind = "unknown"
                cache_addr: Optional[int] = None
                if ops[0].type == X86_OP_IMM:
                    target_va = int(ops[0].imm)
                    hinfo = self.helper_map.get(target_va)
                    if hinfo is not None:
                        jni_op = hinfo.jni_op
                        helper_kind = hinfo.kind
                        cache_addr = hinfo.cache_addr
                elif ops[0].type == X86_OP_MEM and ops[0].mem.base != 0 and ops[0].mem.index == 0:
                    base_expr, _ = _read_reg(ins.reg_name(ops[0].mem.base))
                    if base_expr in vtbl_map and ops[0].mem.disp >= 0 and ops[0].mem.disp % 8 == 0:
                        idx = ops[0].mem.disp // 8
                        if 0 <= idx < len(self.jni_names):
                            jni_op = self.jni_names[idx]
                            if jni_op == "ExceptionCheck":
                                helper_kind = "excheck"
                            elif jni_op == "ExceptionOccurred":
                                helper_kind = "exoccur"
                            elif jni_op == "ExceptionClear":
                                helper_kind = "exclear"
                            elif jni_op in ("DeleteLocalRef", "NewLocalRef"):
                                helper_kind = "plumb"
                            else:
                                helper_kind = "jni_direct"
                arg_exprs = (
                    regs["rcx"], regs["rdx"], regs["r8"], regs["r9"],
                    slots.get(0x20, Slot(0x20, 8)),
                )
                eff = CallEffect(call_id, ins.address, target_va, jni_op, helper_kind, arg_exprs, cache_addr)
                calls.append(eff)
                res_expr = CallResult(call_id, jni_op, helper_kind, target_va, arg_exprs)
                regs["rax"] = res_expr
                xmms["xmm0"] = res_expr
            elif mn in _JCC_MAP:
                branch_cond = _combine_flags(_JCC_MAP[mn], flags)

        ret_expr = regs["rax"] if block.ends_with_ret else None
        return BlockSymState(
            start_va=block.start_va,
            regs=regs,
            xmms=xmms,
            slot_writes=slot_writes,
            mem_stores=mem_stores,
            calls=calls,
            branch_cond=branch_cond,
            branch_target=block.branch_target,
            fallthrough=block.fallthrough,
            ret_expr=ret_expr,
        )
