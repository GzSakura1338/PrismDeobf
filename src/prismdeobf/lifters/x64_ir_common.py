from __future__ import annotations

from typing import Optional

from prismdeobf.api.arch import ArchSpec, InsnView, MemOperand, OperandKind, RegSlice
from prismdeobf.api.ir import I1, I32, I64, IrType
from prismdeobf.api.model import FunctionUnit, NativeSession
from prismdeobf.ir import IrBuilder

_OP_MAP = {
    "add": "add", "sub": "sub", "imul": "mul",
    "and": "and", "or": "or", "xor": "xor",
    "shl": "shl", "sal": "shl", "shr": "lshr", "sar": "ashr",
}


def ir_type_for_bits(bits: int) -> IrType:
    if bits == 1:
        return I1
    if bits <= 32:
        return I32
    return I64


def infer_param_types(fn: FunctionUnit) -> tuple[list[tuple[str, IrType]], IrType, bool]:
    if fn.binding is not None:
        from prismdeobf.runtime import parse_jvm_signature
        p_descs, r_desc = parse_jvm_signature(fn.binding.java_desc)
        params: list[tuple[str, IrType]] = []
        for idx, d in enumerate(p_descs):
            if d in ("J",):
                params.append((f"p{idx}", I64))
            elif d in ("Z", "B", "C", "S", "I"):
                params.append((f"p{idx}", I32))
            else:
                params.append((f"p{idx}", IrType("host_ref", d)))
        ret_t = I64 if r_desc == "J" else (IrType("void") if r_desc == "V" else I32)
        return params, ret_t, True
    count = int(fn.metadata.get("param_count", 2))  # type: ignore[arg-type]
    ret_bits = int(fn.metadata.get("return_bits", 32))  # type: ignore[arg-type]
    params = [(f"p{i}", I32 if int(fn.metadata.get("param_bits", 32)) <= 32 else I64) for i in range(count)]  # type: ignore[arg-type]
    return params, ir_type_for_bits(ret_bits), False


def bind_initial_regs(
    builder: IrBuilder,
    arch: ArchSpec,
    fn: FunctionUnit,
    *,
    abi: str = "win64",
) -> dict[int, int]:
    cc = arch.calling_convention(abi)
    regs: dict[int, int] = {}
    is_jni = fn.binding is not None
    arg_offset = 2 if is_jni else 0
    for idx in range(len(builder.fn.params)):
        reg_idx = arg_offset + idx
        if reg_idx < len(cc.int_arg_regs):
            rs = arch.resolve_reg(cc.int_arg_regs[reg_idx])
            if rs is not None:
                regs[rs.parent_id] = builder.param(idx)
    return regs


def _coerce(builder: IrBuilder, vid: int, target_type: IrType) -> int:
    cur_t = builder.fn.values[vid].ir_type
    if cur_t == target_type:
        return vid
    if target_type.bit_width < cur_t.bit_width:
        return builder.op("trunc", target_type, vid)
    if target_type.bit_width > cur_t.bit_width:
        return builder.op("zext", target_type, vid)
    return vid


def read_reg_ir(builder: IrBuilder, arch: ArchSpec, regs: dict[int, int], rs: RegSlice) -> int:
    vid = regs.get(rs.parent_id)
    if vid is None:
        return builder.const(0, ir_type_for_bits(rs.bit_width))
    t = ir_type_for_bits(rs.bit_width)
    if rs.bit_offset > 0:
        sh = builder.const(rs.bit_offset, I64)
        shifted = builder.op("lshr", I64, _coerce(builder, vid, I64), sh)
        return builder.op("trunc", t, shifted)
    return _coerce(builder, vid, t)


def write_reg_ir(builder: IrBuilder, regs: dict[int, int], rs: RegSlice, vid: int) -> None:
    if rs.bit_width >= 32 and rs.bit_offset == 0:
        regs[rs.parent_id] = _coerce(builder, vid, ir_type_for_bits(rs.bit_width))
    else:
        old = regs.get(rs.parent_id)
        if old is None:
            old = builder.const(0, I64)
        old64 = _coerce(builder, old, I64)
        mask = ~(((1 << rs.bit_width) - 1) << rs.bit_offset) & ((1 << 64) - 1)
        clr = builder.op("and", I64, old64, builder.const(mask, I64))
        val64 = _coerce(builder, vid, I64)
        if rs.bit_offset:
            val64 = builder.op("shl", I64, val64, builder.const(rs.bit_offset, I64))
        regs[rs.parent_id] = builder.op("or", I64, clr, val64)


def slot_key_for_mem(arch: ArchSpec, m: MemOperand) -> Optional[tuple[int, int]]:
    if m.base is None or m.index is not None:
        return None
    if m.base.name in ("rbp", "rsp", "ebp", "esp"):
        return (m.base.parent_id, m.disp)
    return None


def translate_insn_into_block(
    builder: IrBuilder,
    arch: ArchSpec,
    ins: InsnView,
    regs: dict[int, int],
    slots: dict[tuple[int, int], int],
    last_cmp: list[Optional[tuple[int, int, str]]],
) -> bool:
    mn = ins.mnemonic
    if mn in ("nop", "endbr64", "push", "pop"):
        return True
    if mn == "sub" and len(ins.operands) == 2 and ins.operands[0][0] == OperandKind.REG and isinstance(ins.operands[0][1], RegSlice) and ins.operands[0][1].name == "rsp":
        return True
    if mn == "add" and len(ins.operands) == 2 and ins.operands[0][0] == OperandKind.REG and isinstance(ins.operands[0][1], RegSlice) and ins.operands[0][1].name == "rsp":
        return True
    if mn in ("mov", "movzx", "movsx", "movsxd") and len(ins.operands) == 2:
        dk, dv = ins.operands[0]
        sk, sv = ins.operands[1]
        if dk == OperandKind.REG and isinstance(dv, RegSlice) and sk == OperandKind.REG and isinstance(sv, RegSlice) and dv.name == "rbp" and sv.name == "rsp":
            return True
        if sk == OperandKind.IMM:
            src_w = dv.bit_width if isinstance(dv, (RegSlice, MemOperand)) else 32
            src_id = builder.const(int(sv) & ((1 << src_w) - 1), ir_type_for_bits(src_w))
        elif sk == OperandKind.REG and isinstance(sv, RegSlice):
            src_id = read_reg_ir(builder, arch, regs, sv)
        elif sk == OperandKind.MEM and isinstance(sv, MemOperand):
            skey = slot_key_for_mem(arch, sv)
            if skey is not None and skey in slots:
                src_id = slots[skey]
            else:
                return False
        else:
            return False

        if dk == OperandKind.REG and isinstance(dv, RegSlice):
            dst_t = ir_type_for_bits(dv.bit_width)
            if mn == "movzx":
                src_id = builder.op("zext", dst_t, src_id)
            elif mn in ("movsx", "movsxd"):
                src_id = builder.op("sext", dst_t, src_id)
            write_reg_ir(builder, regs, dv, src_id)
            return True
        if dk == OperandKind.MEM and isinstance(dv, MemOperand):
            skey = slot_key_for_mem(arch, dv)
            if skey is not None:
                slots[skey] = _coerce(builder, src_id, ir_type_for_bits(dv.bit_width))
                return True
        return False

    if mn == "imul" and len(ins.operands) == 3:
        dk, dv = ins.operands[0]
        sk1, sv1 = ins.operands[1]
        sk2, sv2 = ins.operands[2]
        if dk == OperandKind.REG and isinstance(dv, RegSlice):
            dst_t = ir_type_for_bits(dv.bit_width)
            if sk1 == OperandKind.REG and isinstance(sv1, RegSlice):
                lhs = _coerce(builder, read_reg_ir(builder, arch, regs, sv1), dst_t)
            elif sk1 == OperandKind.MEM and isinstance(sv1, MemOperand):
                skey = slot_key_for_mem(arch, sv1)
                if skey is None or skey not in slots:
                    return False
                lhs = _coerce(builder, slots[skey], dst_t)
            else:
                return False
            if sk2 == OperandKind.IMM:
                rhs = builder.const(int(sv2) & ((1 << dv.bit_width) - 1), dst_t)
            elif sk2 == OperandKind.REG and isinstance(sv2, RegSlice):
                rhs = _coerce(builder, read_reg_ir(builder, arch, regs, sv2), dst_t)
            else:
                return False
            write_reg_ir(builder, regs, dv, builder.op("mul", dst_t, lhs, rhs))
            return True
        return False

    if mn in _OP_MAP and len(ins.operands) == 2:
        dk, dv = ins.operands[0]
        sk, sv = ins.operands[1]
        if dk == OperandKind.REG and isinstance(dv, RegSlice):
            dst_t = ir_type_for_bits(dv.bit_width)
            if mn == "xor" and ins.operands[0] == ins.operands[1]:
                write_reg_ir(builder, regs, dv, builder.const(0, dst_t))
                return True
            lhs = read_reg_ir(builder, arch, regs, dv)
            if sk == OperandKind.IMM:
                rhs = builder.const(int(sv) & ((1 << dv.bit_width) - 1), dst_t)
            elif sk == OperandKind.REG and isinstance(sv, RegSlice):
                rhs = _coerce(builder, read_reg_ir(builder, arch, regs, sv), dst_t)
            elif sk == OperandKind.MEM and isinstance(sv, MemOperand):
                skey = slot_key_for_mem(arch, sv)
                if skey is None or skey not in slots:
                    return False
                rhs = _coerce(builder, slots[skey], dst_t)
            else:
                return False
            res = builder.op(_OP_MAP[mn], dst_t, lhs, rhs)
            write_reg_ir(builder, regs, dv, res)
            return True
        return False

    if mn in ("inc", "dec") and len(ins.operands) == 1:
        dk, dv = ins.operands[0]
        if dk == OperandKind.REG and isinstance(dv, RegSlice):
            dst_t = ir_type_for_bits(dv.bit_width)
            lhs = read_reg_ir(builder, arch, regs, dv)
            one = builder.const(1, dst_t)
            write_reg_ir(builder, regs, dv, builder.op("add" if mn == "inc" else "sub", dst_t, lhs, one))
            return True
        return False

    if mn in ("neg", "not") and len(ins.operands) == 1:
        dk, dv = ins.operands[0]
        if dk == OperandKind.REG and isinstance(dv, RegSlice):
            dst_t = ir_type_for_bits(dv.bit_width)
            src = read_reg_ir(builder, arch, regs, dv)
            write_reg_ir(builder, regs, dv, builder.op(mn, dst_t, src))
            return True
        return False

    if mn == "lea" and len(ins.operands) == 2:
        dk, dv = ins.operands[0]
        sk, sv = ins.operands[1]
        if dk == OperandKind.REG and isinstance(dv, RegSlice) and sk == OperandKind.MEM and isinstance(sv, MemOperand):
            dst_t = ir_type_for_bits(dv.bit_width)
            acc = builder.const(sv.disp & ((1 << dst_t.bit_width) - 1), dst_t)
            if sv.base is not None:
                bv = _coerce(builder, read_reg_ir(builder, arch, regs, sv.base), dst_t)
                acc = builder.op("add", dst_t, acc, bv)
            if sv.index is not None:
                iv = _coerce(builder, read_reg_ir(builder, arch, regs, sv.index), dst_t)
                term = builder.op("mul", dst_t, iv, builder.const(sv.scale, dst_t)) if sv.scale != 1 else iv
                acc = builder.op("add", dst_t, acc, term)
            write_reg_ir(builder, regs, dv, acc)
            return True
        return False

    if mn in ("cmp", "test") and len(ins.operands) == 2:
        lk, lv = ins.operands[0]
        rk, rv = ins.operands[1]
        bw = lv.bit_width if isinstance(lv, (RegSlice, MemOperand)) else 32
        ct = ir_type_for_bits(bw)
        if lk == OperandKind.REG and isinstance(lv, RegSlice):
            lhs = _coerce(builder, read_reg_ir(builder, arch, regs, lv), ct)
        elif lk == OperandKind.MEM and isinstance(lv, MemOperand):
            skey = slot_key_for_mem(arch, lv)
            if skey is None or skey not in slots:
                return False
            lhs = _coerce(builder, slots[skey], ct)
        else:
            return False
        if rk == OperandKind.IMM:
            rhs = builder.const(int(rv) & ((1 << bw) - 1), ct)
        elif rk == OperandKind.REG and isinstance(rv, RegSlice):
            rhs = _coerce(builder, read_reg_ir(builder, arch, regs, rv), ct)
        elif rk == OperandKind.MEM and isinstance(rv, MemOperand):
            skey = slot_key_for_mem(arch, rv)
            if skey is None or skey not in slots:
                return False
            rhs = _coerce(builder, slots[skey], ct)
        else:
            return False
        last_cmp[0] = (lhs, rhs, mn)
        return True

    if mn.startswith("cmov") and ins.cond_code is not None and len(ins.operands) == 2 and last_cmp[0] is not None:
        dk, dv = ins.operands[0]
        sk, sv = ins.operands[1]
        if dk == OperandKind.REG and isinstance(dv, RegSlice) and sk == OperandKind.REG and isinstance(sv, RegSlice):
            lhs, rhs, kind = last_cmp[0]
            dst_t = ir_type_for_bits(dv.bit_width)
            if kind == "test":
                zero = builder.const(0, builder.fn.values[lhs].ir_type)
                cond = builder.op(f"cmp_{ins.cond_code}", I1, builder.op("and", builder.fn.values[lhs].ir_type, lhs, rhs), zero)
            else:
                cond = builder.op(f"cmp_{ins.cond_code}", I1, lhs, rhs)
            old_v = read_reg_ir(builder, arch, regs, dv)
            new_v = _coerce(builder, read_reg_ir(builder, arch, regs, sv), dst_t)
            write_reg_ir(builder, regs, dv, builder.op("select", dst_t, cond, new_v, old_v))
            return True
        return False

    if mn.startswith("set") and ins.cond_code is not None and len(ins.operands) == 1 and last_cmp[0] is not None:
        dk, dv = ins.operands[0]
        if dk == OperandKind.REG and isinstance(dv, RegSlice):
            lhs, rhs, kind = last_cmp[0]
            if kind == "test":
                zero = builder.const(0, builder.fn.values[lhs].ir_type)
                cond = builder.op(f"cmp_{ins.cond_code}", I1, builder.op("and", builder.fn.values[lhs].ir_type, lhs, rhs), zero)
            else:
                cond = builder.op(f"cmp_{ins.cond_code}", I1, lhs, rhs)
            write_reg_ir(builder, regs, dv, builder.op("zext", ir_type_for_bits(dv.bit_width), cond))
            return True
        return False

    return False


def make_branch_cond(builder: IrBuilder, cc: str, cmp_info: tuple[int, int, str]) -> int:
    lhs, rhs, kind = cmp_info
    if kind == "test":
        lt = builder.fn.values[lhs].ir_type
        masked = builder.op("and", lt, lhs, rhs)
        zero = builder.const(0, lt)
        return builder.op(f"cmp_{cc}", I1, masked, zero)
    return builder.op(f"cmp_{cc}", I1, lhs, rhs)


def read_session_bytes(session: NativeSession, addr: int, size: int) -> Optional[bytes]:
    if session.memory.is_mapped(addr, 1):
        try:
            return session.memory.read(addr, size)
        except Exception:
            pass
    return session.image.read_va(addr, size)
