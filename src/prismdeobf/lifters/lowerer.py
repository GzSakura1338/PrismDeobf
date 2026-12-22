from __future__ import annotations

import re
from typing import Optional, Protocol

from prismdeobf.api.arch import ArchKind, ArchSpec, InsnView, MemOperand, OperandKind, RegSlice
from prismdeobf.api.ir import I1, I32, I64, IrType
from prismdeobf.api.model import FunctionUnit
from prismdeobf.ir import IrBuilder

from .x64_ir_common import (
    _coerce,
    ir_type_for_bits,
    make_branch_cond as _x64_make_branch_cond,
    read_reg_ir,
    translate_insn_into_block,
    write_reg_ir,
)

_SHIFT_RE = re.compile(r"\b(lsl|lsr|asr)\s+#(?:0x)?([0-9a-fA-F]+)\s*$", re.IGNORECASE)
_A64_ALU_MAP = {
    "add": "add", "adds": "add",
    "sub": "sub", "subs": "sub",
    "mul": "mul",
    "and": "and", "ands": "and",
    "orr": "or", "eor": "xor",
    "lsl": "shl", "lsr": "lshr", "asr": "ashr",
}


def default_abi_for_arch(arch: ArchSpec) -> str:
    if arch.kind == ArchKind.X86_64:
        return "win64"
    if arch.kind == ArchKind.X86_32:
        return "cdecl"
    return "aapcs64"


def _parse_trailing_shift(op_str: str) -> tuple[Optional[str], int]:
    m = _SHIFT_RE.search(op_str)
    if m is None:
        return None, 0
    kind = m.group(1).lower()
    raw = m.group(0).split("#", 1)[1].strip()
    return kind, int(raw, 0)


class ArchIrLowerer(Protocol):
    def bind_params(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        fn: FunctionUnit,
        abi: Optional[str] = None,
    ) -> tuple[dict[int, int], dict[tuple[int, int], int]]: ...

    def is_tracked_reg(self, rs: RegSlice) -> bool: ...
    def is_stack_base(self, rs: RegSlice) -> bool: ...
    def translate_insn(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        ins: InsnView,
        regs: dict[int, int],
        slots: dict[tuple[int, int], int],
        last_cmp: list[Optional[tuple[int, int, str]]],
    ) -> bool: ...

    def is_cond_branch(self, ins: InsnView) -> bool: ...
    def make_branch_cond(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        ins: InsnView,
        regs: dict[int, int],
        last_cmp: list[Optional[tuple[int, int, str]]],
    ) -> Optional[int]: ...

    def read_return_value(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        regs: dict[int, int],
        ret_t: IrType,
    ) -> int: ...


class X86Lowerer:
    def bind_params(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        fn: FunctionUnit,
        abi: Optional[str] = None,
    ) -> tuple[dict[int, int], dict[tuple[int, int], int]]:
        use_abi = abi or str(fn.metadata.get("abi") or default_abi_for_arch(arch))
        cc = arch.calling_convention(use_abi)
        regs: dict[int, int] = {}
        slots: dict[tuple[int, int], int] = {}
        is_jni = fn.binding is not None
        arg_offset = 2 if is_jni else 0

        if arch.kind == ArchKind.X86_32:
            esp_rs = arch.resolve_reg("esp")
            ebp_rs = arch.resolve_reg("ebp")
            stack_off = 0
            if is_jni:
                stack_off += 8
            for idx, p in enumerate(builder.fn.params):
                reg_idx = arg_offset + idx
                if reg_idx < len(cc.int_arg_regs):
                    rs = arch.resolve_reg(cc.int_arg_regs[reg_idx])
                    if rs is not None:
                        regs[rs.parent_id] = builder.param(idx)
                        continue
                vid = builder.param(idx)
                if p.ir_type.bit_width == 64:
                    lo = builder.op("trunc", I32, vid)
                    hi = builder.op("trunc", I32, builder.op("lshr", I64, vid, builder.const(32, I64)))
                    if esp_rs is not None:
                        slots[(esp_rs.parent_id, 4 + stack_off)] = lo
                        slots[(esp_rs.parent_id, 8 + stack_off)] = hi
                    if ebp_rs is not None:
                        slots[(ebp_rs.parent_id, 8 + stack_off)] = lo
                        slots[(ebp_rs.parent_id, 12 + stack_off)] = hi
                    stack_off += 8
                else:
                    if esp_rs is not None:
                        slots[(esp_rs.parent_id, 4 + stack_off)] = vid
                    if ebp_rs is not None:
                        slots[(ebp_rs.parent_id, 8 + stack_off)] = vid
                    stack_off += 4
            return regs, slots

        for idx in range(len(builder.fn.params)):
            reg_idx = arg_offset + idx
            if reg_idx < len(cc.int_arg_regs):
                rs = arch.resolve_reg(cc.int_arg_regs[reg_idx])
                if rs is not None:
                    regs[rs.parent_id] = builder.param(idx)
        return regs, slots

    def is_tracked_reg(self, rs: RegSlice) -> bool:
        return rs.parent_id < 16 and rs.name not in ("rsp", "rbp", "esp", "ebp")

    def is_stack_base(self, rs: RegSlice) -> bool:
        return rs.name in ("rbp", "rsp", "ebp", "esp")

    def translate_insn(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        ins: InsnView,
        regs: dict[int, int],
        slots: dict[tuple[int, int], int],
        last_cmp: list[Optional[tuple[int, int, str]]],
    ) -> bool:
        mn = ins.mnemonic
        if mn == "leave":
            return True
        if mn == "cdq":
            eax_rs = arch.resolve_reg("eax")
            edx_rs = arch.resolve_reg("edx")
            if eax_rs is not None and edx_rs is not None:
                eax_v = _coerce(builder, read_reg_ir(builder, arch, regs, eax_rs), I32)
                sign = builder.op("ashr", I32, eax_v, builder.const(31, I32))
                write_reg_ir(builder, regs, edx_rs, sign)
                return True
        if mn in ("sub", "add") and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice) and dv.name in ("rsp", "esp"):
                return True
        if mn == "mov" and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            sk, sv = ins.operands[1]
            if (
                dk == OperandKind.REG and isinstance(dv, RegSlice)
                and sk == OperandKind.REG and isinstance(sv, RegSlice)
                and dv.name in ("rbp", "ebp") and sv.name in ("rsp", "esp")
            ):
                return True
        return translate_insn_into_block(builder, arch, ins, regs, slots, last_cmp)

    def is_cond_branch(self, ins: InsnView) -> bool:
        return ins.is_branch and ins.cond_code is not None

    def make_branch_cond(
        self,
        builder: IrBuilder,
        _arch: ArchSpec,
        ins: InsnView,
        _regs: dict[int, int],
        last_cmp: list[Optional[tuple[int, int, str]]],
    ) -> Optional[int]:
        if ins.cond_code is None or last_cmp[0] is None:
            return None
        return _x64_make_branch_cond(builder, ins.cond_code, last_cmp[0])

    def read_return_value(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        regs: dict[int, int],
        ret_t: IrType,
    ) -> int:
        if arch.kind == ArchKind.X86_32 and ret_t.bit_width == 64:
            eax_rs = arch.resolve_reg("eax")
            edx_rs = arch.resolve_reg("edx")
            assert eax_rs is not None and edx_rs is not None
            lo = builder.op("zext", I64, _coerce(builder, read_reg_ir(builder, arch, regs, eax_rs), I32))
            hi = builder.op("zext", I64, _coerce(builder, read_reg_ir(builder, arch, regs, edx_rs), I32))
            return builder.op("or", I64, builder.op("shl", I64, hi, builder.const(32, I64)), lo)
        ret_name = "rax" if (arch.kind == ArchKind.X86_64 and ret_t.bit_width == 64) else "eax"
        ret_rs = arch.resolve_reg(ret_name)
        assert ret_rs is not None
        return _coerce(builder, read_reg_ir(builder, arch, regs, ret_rs), ret_t)


class Arm64Lowerer:
    def bind_params(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        fn: FunctionUnit,
        abi: Optional[str] = None,
    ) -> tuple[dict[int, int], dict[tuple[int, int], int]]:
        cc = arch.calling_convention(abi or "aapcs64")
        regs: dict[int, int] = {}
        arg_offset = 2 if fn.binding is not None else 0
        for idx in range(len(builder.fn.params)):
            reg_idx = arg_offset + idx
            if reg_idx < len(cc.int_arg_regs):
                rs = arch.resolve_reg(cc.int_arg_regs[reg_idx])
                if rs is not None:
                    regs[rs.parent_id] = builder.param(idx)
        return regs, {}

    def is_tracked_reg(self, rs: RegSlice) -> bool:
        return 0 <= rs.parent_id < 29

    def is_stack_base(self, rs: RegSlice) -> bool:
        return rs.name in ("sp", "x29", "fp")

    @staticmethod
    def _read_a64_reg(builder: IrBuilder, arch: ArchSpec, regs: dict[int, int], rs: RegSlice) -> int:
        if rs.parent_id == 32:
            return builder.const(0, ir_type_for_bits(rs.bit_width))
        return read_reg_ir(builder, arch, regs, rs)

    @staticmethod
    def _write_a64_reg(builder: IrBuilder, regs: dict[int, int], rs: RegSlice, vid: int) -> None:
        if rs.parent_id == 32:
            return
        write_reg_ir(builder, regs, rs, vid)

    def _read_a64_op(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        regs: dict[int, int],
        op: tuple[OperandKind, object],
        target_t: IrType,
    ) -> Optional[int]:
        kind, val = op
        if kind == OperandKind.REG and isinstance(val, RegSlice):
            return _coerce(builder, self._read_a64_reg(builder, arch, regs, val), target_t)
        if kind == OperandKind.IMM:
            return builder.const(int(val) & ((1 << target_t.bit_width) - 1), target_t)
        return None

    def translate_insn(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        ins: InsnView,
        regs: dict[int, int],
        slots: dict[tuple[int, int], int],
        last_cmp: list[Optional[tuple[int, int, str]]],
    ) -> bool:
        mn = ins.mnemonic
        if mn == "nop":
            return True
        if mn in ("stp", "ldp"):
            return True
        if mn == "mov" and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            sk, sv = ins.operands[1]
            if dk == OperandKind.REG and isinstance(dv, RegSlice) and dv.name in ("x29", "fp") and sk == OperandKind.REG and isinstance(sv, RegSlice) and sv.name == "sp":
                return True
        if mn in ("add", "sub") and len(ins.operands) == 3:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice) and dv.name == "sp":
                return True

        if mn in ("mov", "movz", "movn") and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                dst_t = ir_type_for_bits(dv.bit_width)
                mask = (1 << dst_t.bit_width) - 1
                sk, sv = ins.operands[1]
                if sk == OperandKind.IMM:
                    sh_k, sh_amt = _parse_trailing_shift(ins.op_str)
                    imm_val = (int(sv) << sh_amt) & mask if sh_k == "lsl" else (int(sv) & mask)
                    if mn == "movn":
                        imm_val = (~imm_val) & mask
                    self._write_a64_reg(builder, regs, dv, builder.const(imm_val, dst_t))
                    return True
                if sk == OperandKind.REG and isinstance(sv, RegSlice):
                    v = _coerce(builder, self._read_a64_reg(builder, arch, regs, sv), dst_t)
                    if mn == "movn":
                        v = builder.op("not", dst_t, v)
                    self._write_a64_reg(builder, regs, dv, v)
                    return True
            return False

        if mn == "movk" and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            sk, sv = ins.operands[1]
            if dk == OperandKind.REG and isinstance(dv, RegSlice) and sk == OperandKind.IMM:
                dst_t = ir_type_for_bits(dv.bit_width)
                _sh_k, sh_amt = _parse_trailing_shift(ins.op_str)
                mask = (1 << dst_t.bit_width) - 1
                clr_mask = (~(0xFFFF << sh_amt)) & mask
                cur_v = _coerce(builder, self._read_a64_reg(builder, arch, regs, dv), dst_t)
                cleared = builder.op("and", dst_t, cur_v, builder.const(clr_mask, dst_t))
                patch = builder.const(((int(sv) & 0xFFFF) << sh_amt) & mask, dst_t)
                self._write_a64_reg(builder, regs, dv, builder.op("or", dst_t, cleared, patch))
                return True
            return False

        if mn in ("mvn", "neg", "sxtw", "uxtw") and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                dst_t = ir_type_for_bits(dv.bit_width)
                src = self._read_a64_op(builder, arch, regs, ins.operands[1], I32 if mn in ("sxtw", "uxtw") else dst_t)
                if src is None:
                    return False
                if mn == "mvn":
                    res = builder.op("not", dst_t, src)
                elif mn == "neg":
                    res = builder.op("neg", dst_t, src)
                elif mn == "sxtw":
                    res = builder.op("sext", dst_t, src)
                else:
                    res = builder.op("zext", dst_t, src)
                self._write_a64_reg(builder, regs, dv, res)
                return True
            return False

        if mn == "str" and len(ins.operands) == 2:
            sk, sv = ins.operands[0]
            mk, mv = ins.operands[1]
            if sk == OperandKind.REG and isinstance(sv, RegSlice) and mk == OperandKind.MEM and isinstance(mv, MemOperand):
                if mv.base is not None and self.is_stack_base(mv.base) and mv.index is None:
                    mt = ir_type_for_bits(mv.bit_width)
                    slots[(mv.base.parent_id, mv.disp)] = _coerce(builder, self._read_a64_reg(builder, arch, regs, sv), mt)
                    return True
            return False

        if mn == "ldr" and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            mk, mv = ins.operands[1]
            if dk == OperandKind.REG and isinstance(dv, RegSlice) and mk == OperandKind.MEM and isinstance(mv, MemOperand):
                if mv.base is not None and self.is_stack_base(mv.base) and mv.index is None:
                    skey = (mv.base.parent_id, mv.disp)
                    if skey in slots:
                        self._write_a64_reg(builder, regs, dv, _coerce(builder, slots[skey], ir_type_for_bits(dv.bit_width)))
                        return True
            return False

        if mn in _A64_ALU_MAP and len(ins.operands) == 3:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                dst_t = ir_type_for_bits(dv.bit_width)
                lhs = self._read_a64_op(builder, arch, regs, ins.operands[1], dst_t)
                rhs = self._read_a64_op(builder, arch, regs, ins.operands[2], dst_t)
                if lhs is None or rhs is None:
                    return False
                sh_k, sh_amt = _parse_trailing_shift(ins.op_str)
                if sh_k is not None and sh_amt:
                    sh_op = "shl" if sh_k == "lsl" else ("lshr" if sh_k == "lsr" else "ashr")
                    rhs = builder.op(sh_op, dst_t, rhs, builder.const(sh_amt, dst_t))
                res = builder.op(_A64_ALU_MAP[mn], dst_t, lhs, rhs)
                self._write_a64_reg(builder, regs, dv, res)
                if mn == "subs":
                    last_cmp[0] = (lhs, rhs, "cmp")
                elif mn == "ands":
                    last_cmp[0] = (lhs, rhs, "test")
                elif mn == "adds":
                    last_cmp[0] = (res, builder.const(0, dst_t), "cmp")
                return True
            return False

        if mn in ("cmp", "tst") and len(ins.operands) == 2:
            lk, lv = ins.operands[0]
            bw = lv.bit_width if isinstance(lv, RegSlice) else 32
            ct = ir_type_for_bits(bw)
            lhs = self._read_a64_op(builder, arch, regs, ins.operands[0], ct)
            rhs = self._read_a64_op(builder, arch, regs, ins.operands[1], ct)
            if lhs is None or rhs is None:
                return False
            last_cmp[0] = (lhs, rhs, "test" if mn == "tst" else "cmp")
            return True

        if mn == "csel" and ins.cond_code is not None and len(ins.operands) == 3 and last_cmp[0] is not None:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                dst_t = ir_type_for_bits(dv.bit_width)
                tv = self._read_a64_op(builder, arch, regs, ins.operands[1], dst_t)
                fv = self._read_a64_op(builder, arch, regs, ins.operands[2], dst_t)
                if tv is None or fv is None:
                    return False
                cond = _x64_make_branch_cond(builder, ins.cond_code, last_cmp[0])
                self._write_a64_reg(builder, regs, dv, builder.op("select", dst_t, cond, tv, fv))
                return True
            return False

        if mn == "cset" and ins.cond_code is not None and len(ins.operands) == 1 and last_cmp[0] is not None:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                dst_t = ir_type_for_bits(dv.bit_width)
                cond = _x64_make_branch_cond(builder, ins.cond_code, last_cmp[0])
                self._write_a64_reg(builder, regs, dv, builder.op("zext", dst_t, cond))
                return True
            return False

        return False

    def is_cond_branch(self, ins: InsnView) -> bool:
        return ins.is_branch and (ins.cond_code is not None or ins.mnemonic in ("cbz", "cbnz"))

    def make_branch_cond(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        ins: InsnView,
        regs: dict[int, int],
        last_cmp: list[Optional[tuple[int, int, str]]],
    ) -> Optional[int]:
        if ins.mnemonic in ("cbz", "cbnz") and ins.operands:
            rk, rv = ins.operands[0]
            if rk == OperandKind.REG and isinstance(rv, RegSlice):
                rt = ir_type_for_bits(rv.bit_width)
                val = _coerce(builder, self._read_a64_reg(builder, arch, regs, rv), rt)
                cc = "e" if ins.mnemonic == "cbz" else "ne"
                return builder.op(f"cmp_{cc}", I1, val, builder.const(0, rt))
            return None
        if ins.cond_code is None or last_cmp[0] is None:
            return None
        return _x64_make_branch_cond(builder, ins.cond_code, last_cmp[0])

    def read_return_value(
        self,
        builder: IrBuilder,
        arch: ArchSpec,
        regs: dict[int, int],
        ret_t: IrType,
    ) -> int:
        ret_rs = arch.resolve_reg("x0" if ret_t.bit_width == 64 else "w0")
        assert ret_rs is not None
        return _coerce(builder, self._read_a64_reg(builder, arch, regs, ret_rs), ret_t)


def lowerer_for_arch(arch: ArchSpec) -> ArchIrLowerer:
    if arch.kind == ArchKind.ARM64:
        return Arm64Lowerer()
    return X86Lowerer()
