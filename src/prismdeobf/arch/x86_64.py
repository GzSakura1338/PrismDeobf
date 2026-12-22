from __future__ import annotations

from typing import Optional

import capstone
from capstone import x86_const as X

from prismdeobf.api.arch import (
    ArchKind,
    CallingConvention,
    InsnView,
    MemOperand,
    OperandKind,
    RegSlice,
)

from .cache import LruDisasmCache

_PARENT_NAMES = (
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)

_REG_MAP: dict[str, RegSlice] = {}

for _idx, (_r64, _r32, _r16, _r8l, _r8h) in enumerate([
    ("rax", "eax", "ax", "al", "ah"),
    ("rcx", "ecx", "cx", "cl", "ch"),
    ("rdx", "edx", "dx", "dl", "dh"),
    ("rbx", "ebx", "bx", "bl", "bh"),
    ("rsp", "esp", "sp", "spl", None),
    ("rbp", "ebp", "bp", "bpl", None),
    ("rsi", "esi", "si", "sil", None),
    ("rdi", "edi", "di", "dil", None),
]):
    _REG_MAP[_r64] = RegSlice(_idx, _r64, 64, 0)
    _REG_MAP[_r32] = RegSlice(_idx, _r32, 32, 0)
    _REG_MAP[_r16] = RegSlice(_idx, _r16, 16, 0)
    _REG_MAP[_r8l] = RegSlice(_idx, _r8l, 8, 0)
    if _r8h is not None:
        _REG_MAP[_r8h] = RegSlice(_idx, _r8h, 8, 8)

for _idx in range(8, 16):
    _base = f"r{_idx}"
    _REG_MAP[_base] = RegSlice(_idx, _base, 64, 0)
    _REG_MAP[f"{_base}d"] = RegSlice(_idx, f"{_base}d", 32, 0)
    _REG_MAP[f"{_base}w"] = RegSlice(_idx, f"{_base}w", 16, 0)
    _REG_MAP[f"{_base}b"] = RegSlice(_idx, f"{_base}b", 8, 0)

for _xi in range(16):
    _xn = f"xmm{_xi}"
    _REG_MAP[_xn] = RegSlice(100 + _xi, _xn, 128, 0, is_vector=True)

_REG_MAP["rip"] = RegSlice(200, "rip", 64, 0)
_REG_MAP["eip"] = RegSlice(200, "eip", 32, 0)
_REG_MAP["rflags"] = RegSlice(201, "rflags", 64, 0)
_REG_MAP["eflags"] = RegSlice(201, "eflags", 32, 0)

_CC_NORM = {
    "e": "e", "z": "e", "ne": "ne", "nz": "ne",
    "b": "b", "c": "b", "nae": "b",
    "ae": "ae", "nb": "ae", "nc": "ae",
    "be": "be", "na": "be", "a": "a", "nbe": "a",
    "s": "s", "ns": "ns", "p": "p", "pe": "p",
    "np": "np", "po": "np", "o": "o", "no": "no",
    "l": "l", "nge": "l", "ge": "ge", "nl": "ge",
    "le": "le", "ng": "le", "g": "g", "nle": "g",
}

_FLAG_WRITERS: dict[str, frozenset[str]] = {
    mn: frozenset({"cf", "pf", "af", "zf", "sf", "of"})
    for mn in (
        "add", "sub", "adc", "sbb", "cmp", "test", "and", "or", "xor",
        "neg", "imul", "mul", "div", "idiv", "shl", "sal", "shr", "sar",
        "shld", "shrd", "xadd", "cmpxchg", "popfq",
    )
}
for _mn in ("inc", "dec"):
    _FLAG_WRITERS[_mn] = frozenset({"pf", "af", "zf", "sf", "of"})
for _mn in ("rol", "ror", "rcl", "rcr"):
    _FLAG_WRITERS[_mn] = frozenset({"cf", "of"})
for _mn in ("bt", "btc", "bts", "btr"):
    _FLAG_WRITERS[_mn] = frozenset({"cf"})
_FLAG_WRITERS["clc"] = frozenset({"cf"})
_FLAG_WRITERS["stc"] = frozenset({"cf"})
_FLAG_WRITERS["cmc"] = frozenset({"cf"})

_CC_FLAGS: dict[str, frozenset[str]] = {
    "e": frozenset({"zf"}),
    "ne": frozenset({"zf"}),
    "b": frozenset({"cf"}),
    "ae": frozenset({"cf"}),
    "be": frozenset({"cf", "zf"}),
    "a": frozenset({"cf", "zf"}),
    "s": frozenset({"sf"}),
    "ns": frozenset({"sf"}),
    "p": frozenset({"pf"}),
    "np": frozenset({"pf"}),
    "o": frozenset({"of"}),
    "no": frozenset({"of"}),
    "l": frozenset({"sf", "of"}),
    "ge": frozenset({"sf", "of"}),
    "le": frozenset({"zf", "sf", "of"}),
    "g": frozenset({"zf", "sf", "of"}),
}

_WIN64_CC = CallingConvention(
    name="win64",
    int_arg_regs=("rcx", "rdx", "r8", "r9"),
    float_arg_regs=("xmm0", "xmm1", "xmm2", "xmm3"),
    int_ret_reg="rax",
    float_ret_reg="xmm0",
    stack_pointer="rsp",
    frame_pointer="rbp",
    callee_saved=frozenset({"rbx", "rbp", "rdi", "rsi", "r12", "r13", "r14", "r15"}),
    shadow_space=32,
    stack_align=16,
)

_SYSV_CC = CallingConvention(
    name="sysv64",
    int_arg_regs=("rdi", "rsi", "rdx", "rcx", "r8", "r9"),
    float_arg_regs=("xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7"),
    int_ret_reg="rax",
    float_ret_reg="xmm0",
    stack_pointer="rsp",
    frame_pointer="rbp",
    callee_saved=frozenset({"rbx", "rbp", "r12", "r13", "r14", "r15"}),
    shadow_space=0,
    stack_align=16,
)

_IGN_INDEX_BASE = frozenset({"riz", "eiz"})


class X86_64ArchSpec:
    kind = ArchKind.X86_64
    ptr_bits = 64

    def __init__(self, cache_max_entries: int = 100_000) -> None:
        self._cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
        self._cs.detail = True
        self.cache = LruDisasmCache(cache_max_entries)

    def parent_reg_name(self, parent_id: int) -> str:
        if 0 <= parent_id < len(_PARENT_NAMES):
            return _PARENT_NAMES[parent_id]
        if 100 <= parent_id < 116:
            return f"xmm{parent_id - 100}"
        if parent_id == 200:
            return "rip"
        if parent_id == 201:
            return "rflags"
        raise KeyError(f"未知父寄存器编号: {parent_id}")

    def resolve_reg(self, name: str) -> Optional[RegSlice]:
        return _REG_MAP.get(name.lower())

    def normalize_cc(self, cc: str) -> Optional[str]:
        return _CC_NORM.get(cc.lower())

    def calling_convention(self, abi: str) -> CallingConvention:
        key = abi.lower()
        if key in ("win64", "ms", "microsoft", "windows"):
            return _WIN64_CC
        if key in ("sysv", "sysv64", "linux", "elf"):
            return _SYSV_CC
        raise ValueError(f"不支持的 x86_64 调用约定: {abi}")

    def _raw_decode(self, code: bytes, addr: int) -> Optional[InsnView]:
        ins = next(self._cs.disasm(code, addr, 1), None)
        if ins is None:
            return None
        mn = ins.mnemonic.lower()
        operands: list[tuple[OperandKind, object]] = []
        for op in ins.operands:
            if op.type == X.X86_OP_REG:
                rname = self._cs.reg_name(op.reg)
                rslice = self.resolve_reg(rname)
                operands.append((OperandKind.REG, rslice if rslice is not None else rname))
            elif op.type == X.X86_OP_IMM:
                operands.append((OperandKind.IMM, int(op.imm)))
            elif op.type == X.X86_OP_MEM:
                m = op.mem
                b_name = self._cs.reg_name(m.base) if m.base else None
                i_name = self._cs.reg_name(m.index) if m.index else None
                if b_name in _IGN_INDEX_BASE:
                    b_name = None
                if i_name in _IGN_INDEX_BASE:
                    i_name = None
                b_slice = self.resolve_reg(b_name) if b_name else None
                i_slice = self.resolve_reg(i_name) if i_name else None
                seg = self._cs.reg_name(m.segment) if m.segment else None
                a32 = bool(
                    (b_slice is not None and b_slice.bit_width == 32 and b_slice.parent_id < 16)
                    or (i_slice is not None and i_slice.bit_width == 32 and i_slice.parent_id < 16)
                )
                operands.append((
                    OperandKind.MEM,
                    MemOperand(
                        base=b_slice,
                        index=i_slice,
                        scale=int(m.scale),
                        disp=int(m.disp),
                        segment=seg,
                        bit_width=int(op.size * 8),
                        addr_size_32=a32,
                    ),
                ))

        try:
            rd_ids, wr_ids = ins.regs_access()
        except Exception:
            rd_ids, wr_ids = (), ()
        rd_regs = frozenset(
            rs for rid in rd_ids if (rs := self.resolve_reg(self._cs.reg_name(rid))) is not None
        )
        wr_regs = frozenset(
            rs for rid in wr_ids if (rs := self.resolve_reg(self._cs.reg_name(rid))) is not None
        )

        cond_code: Optional[str] = None
        is_branch = False
        is_call = mn == "call"
        is_ret = mn in ("ret", "retn", "retf", "iret", "iretq")
        branch_target: Optional[int] = None

        if mn == "jmp":
            is_branch = True
        elif mn.startswith("j") and (cc := self.normalize_cc(mn[1:])) is not None:
            is_branch = True
            cond_code = cc
        elif mn.startswith("cmov") and (cc := self.normalize_cc(mn[4:])) is not None:
            cond_code = cc
        elif mn.startswith("set") and (cc := self.normalize_cc(mn[3:])) is not None:
            cond_code = cc

        if (is_branch or is_call) and operands and operands[0][0] == OperandKind.IMM:
            branch_target = int(operands[0][1])

        flags_write = _FLAG_WRITERS.get(mn, frozenset())
        flags_read: frozenset[str] = frozenset()
        if cond_code is not None:
            flags_read = _CC_FLAGS.get(cond_code, frozenset())
        elif mn in ("adc", "sbb", "rcl", "rcr"):
            flags_read = frozenset({"cf"})
        elif mn == "pushfq":
            flags_read = frozenset({"cf", "pf", "af", "zf", "sf", "of"})

        return InsnView(
            address=int(ins.address),
            size=int(ins.size),
            mnemonic=mn,
            op_str=ins.op_str,
            operands=tuple(operands),
            regs_read=rd_regs,
            regs_write=wr_regs,
            flags_read=flags_read,
            flags_write=flags_write,
            is_branch=is_branch,
            is_call=is_call,
            is_ret=is_ret,
            branch_target=branch_target,
            cond_code=cond_code,
        )

    def decode_one(self, code: bytes, addr: int) -> Optional[InsnView]:
        return self.cache.get_or_decode(addr, code, self._raw_decode)

    def decode_linear(self, code: bytes, addr: int, max_insns: int = 1024) -> list[InsnView]:
        out: list[InsnView] = []
        off = 0
        total = len(code)
        while off < total and len(out) < max_insns:
            view = self.decode_one(code[off:off + 15], addr + off)
            if view is None:
                break
            out.append(view)
            off += view.size
        return out
