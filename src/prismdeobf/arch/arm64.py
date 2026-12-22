from __future__ import annotations

from typing import Optional

import capstone
from capstone import arm64_const as A64

from prismdeobf.api.arch import (
    ArchKind,
    CallingConvention,
    InsnView,
    MemOperand,
    OperandKind,
    RegSlice,
)

from .cache import LruDisasmCache

_A64_PARENTS = tuple(f"x{i}" for i in range(31)) + ("sp", "xzr", "pc", "nzcv")
_A64_REG_MAP: dict[str, RegSlice] = {}

for _i in range(31):
    _A64_REG_MAP[f"x{_i}"] = RegSlice(_i, f"x{_i}", 64, 0)
    _A64_REG_MAP[f"w{_i}"] = RegSlice(_i, f"w{_i}", 32, 0)

_A64_REG_MAP["fp"] = RegSlice(29, "x29", 64, 0)
_A64_REG_MAP["lr"] = RegSlice(30, "x30", 64, 0)
_A64_REG_MAP["sp"] = RegSlice(31, "sp", 64, 0)
_A64_REG_MAP["wsp"] = RegSlice(31, "wsp", 32, 0)
_A64_REG_MAP["xzr"] = RegSlice(32, "xzr", 64, 0)
_A64_REG_MAP["wzr"] = RegSlice(32, "wzr", 32, 0)
_A64_REG_MAP["pc"] = RegSlice(33, "pc", 64, 0)
_A64_REG_MAP["nzcv"] = RegSlice(34, "nzcv", 64, 0)

_A64_CC_NORM = {
    "eq": "e", "ne": "ne", "cs": "ae", "hs": "ae", "cc": "b", "lo": "b",
    "mi": "s", "pl": "ns", "vs": "o", "vc": "no",
    "hi": "a", "ls": "be", "ge": "ge", "lt": "l", "gt": "g", "le": "le",
}

_AAPCS64 = CallingConvention(
    name="aapcs64",
    int_arg_regs=("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"),
    float_arg_regs=("v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"),
    int_ret_reg="x0",
    float_ret_reg="v0",
    stack_pointer="sp",
    frame_pointer="x29",
    callee_saved=frozenset({f"x{i}" for i in range(19, 29)}),
    shadow_space=0,
    stack_align=16,
)


class Arm64ArchSpec:
    kind = ArchKind.ARM64
    ptr_bits = 64

    def __init__(self, cache_max_entries: int = 100_000) -> None:
        self._cs = capstone.Cs(capstone.CS_ARCH_ARM64, capstone.CS_MODE_ARM)
        self._cs.detail = True
        self.cache = LruDisasmCache(cache_max_entries)

    def parent_reg_name(self, parent_id: int) -> str:
        if 0 <= parent_id < len(_A64_PARENTS):
            return _A64_PARENTS[parent_id]
        raise KeyError(f"未知 ARM64 父寄存器编号: {parent_id}")

    def resolve_reg(self, name: str) -> Optional[RegSlice]:
        return _A64_REG_MAP.get(name.lower())

    def normalize_cc(self, cc: str) -> Optional[str]:
        return _A64_CC_NORM.get(cc.lower())

    def calling_convention(self, abi: str) -> CallingConvention:
        key = abi.lower()
        if key in ("aapcs64", "arm64", "linux", "android", "darwin"):
            return _AAPCS64
        raise ValueError(f"不支持的 ARM64 调用约定: {abi}")

    def _raw_decode(self, code: bytes, addr: int) -> Optional[InsnView]:
        ins = next(self._cs.disasm(code, addr, 1), None)
        if ins is None:
            return None
        mn = ins.mnemonic.lower()
        operands: list[tuple[OperandKind, object]] = []
        for op in ins.operands:
            if op.type == A64.ARM64_OP_REG:
                rname = self._cs.reg_name(op.reg)
                rslice = self.resolve_reg(rname)
                operands.append((OperandKind.REG, rslice if rslice is not None else rname))
            elif op.type == A64.ARM64_OP_IMM:
                operands.append((OperandKind.IMM, int(op.imm)))
            elif op.type == A64.ARM64_OP_MEM:
                m = op.mem
                b_slice = self.resolve_reg(self._cs.reg_name(m.base)) if m.base else None
                i_slice = self.resolve_reg(self._cs.reg_name(m.index)) if m.index else None
                if mn in ("ldrb", "strb", "ldrsb"):
                    mem_bw = 8
                elif mn in ("ldrh", "strh", "ldrsh"):
                    mem_bw = 16
                elif mn == "ldrsw" or (operands and operands[0][0] == OperandKind.REG and isinstance(operands[0][1], RegSlice) and operands[0][1].bit_width == 32):
                    mem_bw = 32
                else:
                    mem_bw = 64
                operands.append((
                    OperandKind.MEM,
                    MemOperand(base=b_slice, index=i_slice, scale=1, disp=int(m.disp), segment=None, bit_width=mem_bw),
                ))

        try:
            rd_ids, wr_ids = ins.regs_access()
        except Exception:
            rd_ids, wr_ids = (), ()
        rd_regs = frozenset(rs for rid in rd_ids if (rs := self.resolve_reg(self._cs.reg_name(rid))) is not None)
        wr_regs = frozenset(rs for rid in wr_ids if (rs := self.resolve_reg(self._cs.reg_name(rid))) is not None)

        cond_code: Optional[str] = None
        is_branch = mn in ("b", "br", "cbz", "cbnz", "tbz", "tbnz")
        is_call = mn in ("bl", "blr")
        is_ret = mn == "ret"
        branch_target: Optional[int] = None

        if mn.startswith("b."):
            is_branch = True
            cond_code = self.normalize_cc(mn[2:])
        elif mn in ("csel", "cset", "csinc", "csinv", "csneg"):
            parts = [p.strip() for p in ins.op_str.split(",") if p.strip()]
            if parts:
                cond_code = self.normalize_cc(parts[-1])
        if (is_branch or is_call) and operands:
            last = operands[-1]
            if last[0] == OperandKind.IMM:
                branch_target = int(last[1])

        flags_write = frozenset({"n", "z", "c", "v"}) if mn in ("cmp", "cmn", "tst", "adds", "subs", "ands") else frozenset()
        flags_read = frozenset({"n", "z", "c", "v"}) if cond_code is not None else frozenset()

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
            view = self.decode_one(code[off:off + 4], addr + off)
            if view is None:
                break
            out.append(view)
            off += view.size
        return out
