from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Mapping, Optional

from prismdeobf.api.spi import ConcolicStepCheck
from prismdeobf.api.arch import ArchKind, ArchSpec, InsnView, MemOperand, OperandKind, RegSlice
from prismdeobf.api.emu import EmuContext, ExecBudget, StopReason

MASK64 = (1 << 64) - 1
_A64_SHIFT_RE = re.compile(r"\b(lsl|lsr|asr)\s+#(?:0x)?([0-9a-fA-F]+)\s*$", re.IGNORECASE)


def _parse_a64_shift(op_str: str) -> tuple[Optional[str], int]:
    m = _A64_SHIFT_RE.search(op_str)
    if m is None:
        return None, 0
    return m.group(1).lower(), int(m.group(0).split("#", 1)[1].strip(), 0)


def _mask(bits: int) -> int:
    return (1 << bits) - 1 if bits > 0 else 0


def _sx(val: int, bits: int) -> int:
    v = val & _mask(bits)
    half = 1 << (bits - 1)
    return v - (1 << bits) if v & half else v


class SymExpr:
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class SymConst(SymExpr):
    value: int
    bits: int = 64


@dataclass(frozen=True, slots=True)
class SymParam(SymExpr):
    index: int
    bits: int = 64


@dataclass(frozen=True, slots=True)
class SymOp(SymExpr):
    op: str
    bits: int
    args: tuple[SymExpr, ...]


def eval_sym(expr: SymExpr, params: Mapping[int, int]) -> int:
    if isinstance(expr, SymConst):
        return expr.value & _mask(expr.bits)
    if isinstance(expr, SymParam):
        return params.get(expr.index, 0) & _mask(expr.bits)
    if isinstance(expr, SymOp):
        m = _mask(expr.bits)
        vals = [eval_sym(a, params) for a in expr.args]
        op = expr.op
        if op == "add":
            return (vals[0] + vals[1]) & m
        if op == "sub":
            return (vals[0] - vals[1]) & m
        if op == "mul":
            return (vals[0] * vals[1]) & m
        if op == "and":
            return (vals[0] & vals[1]) & m
        if op == "or":
            return (vals[0] | vals[1]) & m
        if op == "xor":
            return (vals[0] ^ vals[1]) & m
        if op == "shl":
            return (vals[0] << (vals[1] & (expr.bits - 1))) & m
        if op == "lshr":
            return (vals[0] >> (vals[1] & (expr.bits - 1))) & m
        if op == "ashr":
            src_bits = expr.args[0].bits if hasattr(expr.args[0], "bits") else expr.bits
            return (_sx(vals[0], src_bits) >> (vals[1] & (expr.bits - 1))) & m
        if op == "not":
            return (~vals[0]) & m
        if op == "neg":
            return (-vals[0]) & m
        if op == "zext":
            return vals[0] & m
        if op == "sext":
            src_bits = expr.args[0].bits if hasattr(expr.args[0], "bits") else 32
            return _sx(vals[0], src_bits) & m
        if op == "trunc":
            return vals[0] & m
        if op == "cmp_cond":
            return 1 if vals[0] else 0
    raise ValueError(f"无法求值符号表达式: {expr}")


def _is_symbolic(expr: SymExpr) -> bool:
    return not isinstance(expr, SymConst)


class ShadowMemory(dict[int, tuple[SymExpr, int]]):
    def __init__(self) -> None:
        super().__init__()
        self.touched: set[int] = set()

    def __setitem__(self, k: int, v: tuple[SymExpr, int]) -> None:
        self.touched.add(k)
        super().__setitem__(k, v)

    def clear_touched(self) -> None:
        self.touched.clear()


@dataclass(frozen=True, slots=True)
class BranchDecision:
    rip: int
    cc: str
    taken: bool
    lhs: SymExpr
    rhs: SymExpr
    op_kind: str
    bits: int


@dataclass
class ConcolicResult:
    return_value: int
    return_expr: SymExpr
    decisions: list[BranchDecision] = field(default_factory=list)
    checks: list[ConcolicStepCheck] = field(default_factory=list)
    self_check_passed: int = 0
    self_check_failed: int = 0
    instructions_run: int = 0
    truncated: bool = False
    error: str = ""


class ConcolicEngine:
    def __init__(self, arch: ArchSpec) -> None:
        self.arch = arch

    def _read_sym_reg(self, sym_regs: dict[int, SymExpr], emu: EmuContext, rs: RegSlice) -> SymExpr:
        if self.arch.kind == ArchKind.ARM64 and rs.parent_id == 32:
            return SymConst(0, rs.bit_width)
        base = sym_regs.get(rs.parent_id)
        if base is None:
            raw = emu.read_reg(rs.name)
            return SymConst(raw, rs.bit_width)
        if rs.bit_width == 64 and rs.bit_offset == 0:
            return base
        if rs.bit_width == 32 and rs.bit_offset == 0 and self.arch.kind == ArchKind.X86_32:
            return base
        if rs.bit_offset == 0:
            return SymOp("trunc", rs.bit_width, (base,))
        shifted = SymOp("lshr", 64, (base, SymConst(rs.bit_offset, 64)))
        return SymOp("trunc", rs.bit_width, (shifted,))

    def _write_sym_reg(self, sym_regs: dict[int, SymExpr], rs: RegSlice, expr: SymExpr, emu: EmuContext) -> None:
        if self.arch.kind == ArchKind.ARM64 and rs.parent_id == 32:
            return
        if rs.bit_width in (32, 64) and rs.bit_offset == 0:
            if self.arch.kind == ArchKind.X86_32 and rs.bit_width == 32:
                sym_regs[rs.parent_id] = expr if _is_symbolic(expr) else SymConst(eval_sym(expr, {}) & 0xFFFFFFFF, 32)
            elif rs.bit_width == 32 and _is_symbolic(expr):
                sym_regs[rs.parent_id] = SymOp("zext", 64, (expr,))
            elif rs.bit_width == 32:
                sym_regs[rs.parent_id] = SymConst(eval_sym(expr, {}) & 0xFFFFFFFF, 64)
            else:
                sym_regs[rs.parent_id] = expr
        else:
            parent_expr = sym_regs.get(rs.parent_id)
            if parent_expr is None:
                parent_expr = SymConst(emu.read_reg(self.arch.parent_reg_name(rs.parent_id)), 64)
            clear_mask = ~(_mask(rs.bit_width) << rs.bit_offset) & MASK64
            cleared = SymOp("and", 64, (parent_expr, SymConst(clear_mask, 64)))
            ins_val = SymOp("shl", 64, (SymOp("zext", 64, (expr,)), SymConst(rs.bit_offset, 64)))
            sym_regs[rs.parent_id] = SymOp("or", 64, (cleared, ins_val))

    def _read_sym_op(self, sym_regs: dict[int, SymExpr], shadow_mem: ShadowMemory, emu: EmuContext, ins: InsnView, idx: int) -> SymExpr:
        kind, val = ins.operands[idx]
        if kind == OperandKind.IMM:
            return SymConst(int(val) & MASK64, 64)
        if kind == OperandKind.REG and isinstance(val, RegSlice):
            return self._read_sym_reg(sym_regs, emu, val)
        if kind == OperandKind.MEM and isinstance(val, MemOperand):
            addr = self._calc_mem_addr(emu, val)
            nbytes = max(val.bit_width // 8, 1)
            entries = [shadow_mem.get(addr + b) for b in range(nbytes)]
            if all(e is None for e in entries):
                raw = int.from_bytes(emu.memory.read(addr, nbytes), "little")
                return SymConst(raw, nbytes * 8)
            if entries[0] is not None and all(e is not None and e[0] == entries[0][0] and e[1] == b for b, e in enumerate(entries)):
                return entries[0][0]
            raw = int.from_bytes(emu.memory.read(addr, nbytes), "little")
            return SymConst(raw, nbytes * 8)
        return SymConst(0, 64)

    @staticmethod
    def _calc_mem_addr(emu: EmuContext, m: MemOperand) -> int:
        addr = m.disp
        if m.base is not None:
            addr += emu.read_reg(m.base.name)
        if m.index is not None:
            addr += emu.read_reg(m.index.name) * m.scale
        return addr & MASK64

    def _eval_cc(self, cc: str, flags: int) -> bool:
        if self.arch.kind == ArchKind.ARM64:
            n = bool(flags & (1 << 31))
            z = bool(flags & (1 << 30))
            c = bool(flags & (1 << 29))
            v = bool(flags & (1 << 28))
            return {
                "e": z, "ne": not z, "ae": c, "b": not c, "s": n, "ns": not n,
                "o": v, "no": not v, "a": c and (not z), "be": (not c) or z,
                "ge": n == v, "l": n != v, "g": (not z) and (n == v), "le": z or (n != v),
            }.get(cc, False)
        cf = bool(flags & 0x001)
        pf = bool(flags & 0x004)
        zf = bool(flags & 0x040)
        sf = bool(flags & 0x080)
        of = bool(flags & 0x800)
        return {
            "e": zf, "ne": not zf, "b": cf, "ae": not cf, "be": cf or zf, "a": (not cf) and (not zf),
            "s": sf, "ns": not sf, "p": pf, "np": not pf, "o": of, "no": not of,
            "l": sf != of, "ge": sf == of, "le": zf or (sf != of), "g": (not zf) and (sf == of),
        }.get(cc, False)

    def _default_abi(self) -> str:
        if self.arch.kind == ArchKind.X86_64:
            return "win64"
        if self.arch.kind == ArchKind.X86_32:
            return "cdecl"
        return "aapcs64"

    def run_trace(
        self,
        emu: EmuContext,
        entry_addr: int,
        concrete_args: tuple[int, ...],
        *,
        abi: Optional[str] = None,
        budget: Optional[ExecBudget] = None,
        symbolic_arg_indices: Optional[frozenset[int]] = None,
    ) -> ConcolicResult:
        use_abi = abi or self._default_abi()
        b = budget or ExecBudget(max_instructions=200_000, max_wall_seconds=10.0)
        cc_info = self.arch.calling_convention(use_abi)
        sym_indices = symbolic_arg_indices if symbolic_arg_indices is not None else frozenset(range(len(concrete_args)))
        param_map = {i: v & MASK64 for i, v in enumerate(concrete_args)}

        sym_regs: dict[int, SymExpr] = {}
        for idx in sym_indices:
            if idx < len(cc_info.int_arg_regs):
                rs = self.arch.resolve_reg(cc_info.int_arg_regs[idx])
                if rs is not None:
                    sym_regs[rs.parent_id] = SymParam(idx, 32 if self.arch.kind == ArchKind.X86_32 else 64)

        shadow_mem = ShadowMemory()
        last_flags_cmp: Optional[tuple[str, SymExpr, SymExpr, int]] = None
        pending_check: Optional[tuple[int, int, str, str, int, SymExpr]] = None
        result = ConcolicResult(return_value=0, return_expr=SymConst(0, 64))
        step_idx = 0
        truncated = False
        err_msg = ""

        def _on_code(e: EmuContext, addr: int, size: int) -> None:
            nonlocal last_flags_cmp, pending_check, step_idx, truncated, err_msg
            if pending_check is not None:
                ps, prip, ptxt, reg_name, bit_w, expr = pending_check
                pending_check = None
                pred = eval_sym(expr, param_map) & _mask(bit_w)
                actual = e.read_reg(reg_name) & _mask(bit_w)
                ok = pred == actual
                result.checks.append(ConcolicStepCheck(ps, prip, ptxt, reg_name, pred, actual, ok))
                if ok:
                    result.self_check_passed += 1
                else:
                    result.self_check_failed += 1

            step_idx += 1
            if step_idx == 1 and self.arch.kind == ArchKind.X86_32:
                esp_val = e.read_reg("esp")
                for idx in sym_indices:
                    if idx >= len(cc_info.int_arg_regs):
                        slot_addr = esp_val + 4 + (idx - len(cc_info.int_arg_regs)) * 4
                        pexpr = SymParam(idx, 32)
                        for bi in range(4):
                            shadow_mem[slot_addr + bi] = (pexpr, bi)

            raw = e.memory.read(addr, min(max(size, 1), 15))
            ins = self.arch.decode_one(raw, addr)
            if ins is None:
                return
            mn = ins.mnemonic
            text = f"{mn} {ins.op_str}"

            if self.arch.kind == ArchKind.ARM64:
                self._step_arm64(e, ins, text, step_idx, sym_regs, shadow_mem, param_map, b, result)
                pending_check_box = self._pending_a64
                if pending_check_box is not None:
                    pending_check = pending_check_box
                    self._pending_a64 = None
                if self._flags_a64_updated:
                    last_flags_cmp = self._flags_a64
                    self._flags_a64_updated = False
                if self._trunc_a64:
                    truncated = True
                    err_msg = self._err_a64
                    self._trunc_a64 = False
                shadow_mem.clear_touched()
                return

            if mn == "cmp" and len(ins.operands) == 2:
                lhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 0)
                rhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1)
                bw = ins.operands[0][1].bit_width if isinstance(ins.operands[0][1], (RegSlice, MemOperand)) else 64
                if _is_symbolic(lhs) or _is_symbolic(rhs):
                    last_flags_cmp = ("cmp", lhs, rhs, bw)
                else:
                    last_flags_cmp = None
            elif mn == "test" and len(ins.operands) == 2:
                lhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 0)
                rhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1)
                bw = ins.operands[0][1].bit_width if isinstance(ins.operands[0][1], (RegSlice, MemOperand)) else 64
                if _is_symbolic(lhs) or _is_symbolic(rhs):
                    last_flags_cmp = ("test", lhs, rhs, bw)
                else:
                    last_flags_cmp = None
            elif ins.is_branch and ins.cond_code is not None and last_flags_cmp is not None:
                if len(result.decisions) >= b.max_branch_decisions:
                    truncated = True
                    err_msg = f"超出分支决策预算上限 {b.max_branch_decisions}"
                    e.request_stop(StopReason.BUDGET_DECISIONS, err_msg)
                    return
                taken = self._eval_cc(ins.cond_code, e.read_eflags())
                opk, lhs, rhs, bw = last_flags_cmp
                result.decisions.append(BranchDecision(addr, ins.cond_code, taken, lhs, rhs, opk, bw))
            elif mn in ("mov", "movzx", "movsx", "movsxd") and len(ins.operands) == 2:
                dst_kind, dst_val = ins.operands[0]
                src = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1)
                if dst_kind == OperandKind.REG and isinstance(dst_val, RegSlice):
                    if mn == "movzx":
                        src = SymOp("zext", dst_val.bit_width, (src,)) if _is_symbolic(src) else SymConst(eval_sym(src, param_map), dst_val.bit_width)
                    elif mn in ("movsx", "movsxd"):
                        src = SymOp("sext", dst_val.bit_width, (src,)) if _is_symbolic(src) else SymConst(eval_sym(src, param_map), dst_val.bit_width)
                    self._write_sym_reg(sym_regs, dst_val, src, e)
                    if _is_symbolic(src):
                        pending_check = (step_idx, addr, text, dst_val.name, dst_val.bit_width, src)
                elif dst_kind == OperandKind.MEM and isinstance(dst_val, MemOperand):
                    maddr = self._calc_mem_addr(e, dst_val)
                    nb = max(dst_val.bit_width // 8, 1)
                    if _is_symbolic(src):
                        for bi in range(nb):
                            shadow_mem[maddr + bi] = (src, bi)
                    else:
                        for bi in range(nb):
                            shadow_mem.pop(maddr + bi, None)
            elif mn == "imul" and len(ins.operands) == 3:
                dst_kind, dst_val = ins.operands[0]
                if dst_kind == OperandKind.REG and isinstance(dst_val, RegSlice):
                    lhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1)
                    rhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 2)
                    res_expr = SymOp("mul", dst_val.bit_width, (lhs, rhs)) if (_is_symbolic(lhs) or _is_symbolic(rhs)) else SymConst(eval_sym(SymOp("mul", dst_val.bit_width, (lhs, rhs)), {}), dst_val.bit_width)
                    self._write_sym_reg(sym_regs, dst_val, res_expr, e)
                    if _is_symbolic(res_expr):
                        pending_check = (step_idx, addr, text, dst_val.name, dst_val.bit_width, res_expr)
            elif mn in ("add", "sub", "imul", "and", "or", "xor", "shl", "sal", "shr", "sar") and len(ins.operands) == 2:
                dst_kind, dst_val = ins.operands[0]
                if dst_kind == OperandKind.REG and isinstance(dst_val, RegSlice):
                    op_map = {"sal": "shl", "shr": "lshr", "sar": "ashr", "imul": "mul"}
                    ir_op = op_map.get(mn, mn)
                    if mn == "xor" and ins.operands[0] == ins.operands[1]:
                        res_expr: SymExpr = SymConst(0, dst_val.bit_width)
                    else:
                        lhs = self._read_sym_reg(sym_regs, e, dst_val)
                        rhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1)
                        res_expr = SymOp(ir_op, dst_val.bit_width, (lhs, rhs)) if (_is_symbolic(lhs) or _is_symbolic(rhs)) else SymConst(eval_sym(SymOp(ir_op, dst_val.bit_width, (lhs, rhs)), {}), dst_val.bit_width)
                    self._write_sym_reg(sym_regs, dst_val, res_expr, e)
                    if _is_symbolic(res_expr):
                        pending_check = (step_idx, addr, text, dst_val.name, dst_val.bit_width, res_expr)
            elif mn in ("neg", "not") and len(ins.operands) == 1:
                dst_kind, dst_val = ins.operands[0]
                if dst_kind == OperandKind.REG and isinstance(dst_val, RegSlice):
                    src = self._read_sym_reg(sym_regs, e, dst_val)
                    res_expr = SymOp(mn, dst_val.bit_width, (src,)) if _is_symbolic(src) else SymConst(eval_sym(SymOp(mn, dst_val.bit_width, (src,)), {}), dst_val.bit_width)
                    self._write_sym_reg(sym_regs, dst_val, res_expr, e)
                    if _is_symbolic(res_expr):
                        pending_check = (step_idx, addr, text, dst_val.name, dst_val.bit_width, res_expr)
            elif mn == "lea" and len(ins.operands) == 2:
                dst_kind, dst_val = ins.operands[0]
                src_kind, src_val = ins.operands[1]
                if dst_kind == OperandKind.REG and isinstance(dst_val, RegSlice) and src_kind == OperandKind.MEM and isinstance(src_val, MemOperand):
                    acc: SymExpr = SymConst(src_val.disp & _mask(dst_val.bit_width), dst_val.bit_width)
                    if src_val.base is not None:
                        be = self._read_sym_reg(sym_regs, e, src_val.base)
                        if dst_val.bit_width != src_val.base.bit_width:
                            be = SymOp("trunc" if dst_val.bit_width < src_val.base.bit_width else "zext", dst_val.bit_width, (be,))
                        acc = SymOp("add", dst_val.bit_width, (acc, be)) if _is_symbolic(be) else SymConst((eval_sym(acc, {}) + eval_sym(be, {})) & _mask(dst_val.bit_width), dst_val.bit_width)
                    if src_val.index is not None:
                        ie = self._read_sym_reg(sym_regs, e, src_val.index)
                        if dst_val.bit_width != src_val.index.bit_width:
                            ie = SymOp("trunc" if dst_val.bit_width < src_val.index.bit_width else "zext", dst_val.bit_width, (ie,))
                        term: SymExpr = SymOp("mul", dst_val.bit_width, (ie, SymConst(src_val.scale, dst_val.bit_width))) if _is_symbolic(ie) else SymConst((eval_sym(ie, {}) * src_val.scale) & _mask(dst_val.bit_width), dst_val.bit_width)
                        acc = SymOp("add", dst_val.bit_width, (acc, term)) if (_is_symbolic(acc) or _is_symbolic(term)) else SymConst((eval_sym(acc, {}) + eval_sym(term, {})) & _mask(dst_val.bit_width), dst_val.bit_width)
                    self._write_sym_reg(sym_regs, dst_val, acc, e)
                    if _is_symbolic(acc):
                        pending_check = (step_idx, addr, text, dst_val.name, dst_val.bit_width, acc)
            shadow_mem.clear_touched()

        self._pending_a64: Optional[tuple[int, int, str, str, int, SymExpr]] = None
        self._flags_a64: Optional[tuple[str, SymExpr, SymExpr, int]] = None
        self._flags_a64_updated = False
        self._trunc_a64 = False
        self._err_a64 = ""
        hook = emu.add_code_hook(_on_code)
        try:
            stop = emu.call(entry_addr, concrete_args, abi=use_abi, budget=b)
        finally:
            emu.remove_hook(hook)

        result.return_value = stop.return_value
        ret_slice = self.arch.resolve_reg(cc_info.int_ret_reg)
        result.return_expr = sym_regs.get(ret_slice.parent_id, SymConst(stop.return_value, 64)) if ret_slice else SymConst(stop.return_value, 64)
        result.instructions_run = stop.instructions_run
        result.truncated = truncated
        result.error = err_msg
        if pending_check is not None:
            ps, prip, ptxt, reg_name, bit_w, expr = pending_check
            pred = eval_sym(expr, param_map) & _mask(bit_w)
            actual = emu.read_reg(reg_name) & _mask(bit_w)
            ok = pred == actual
            result.checks.append(ConcolicStepCheck(ps, prip, ptxt, reg_name, pred, actual, ok))
            if ok:
                result.self_check_passed += 1
            else:
                result.self_check_failed += 1
        return result

    def _step_arm64(
        self,
        e: EmuContext,
        ins: InsnView,
        text: str,
        step_idx: int,
        sym_regs: dict[int, SymExpr],
        shadow_mem: ShadowMemory,
        param_map: Mapping[int, int],
        b: ExecBudget,
        result: ConcolicResult,
    ) -> None:
        mn = ins.mnemonic
        addr = ins.address
        alu_map = {
            "add": "add", "adds": "add", "sub": "sub", "subs": "sub",
            "mul": "mul", "and": "and", "ands": "and", "orr": "or", "eor": "xor",
            "lsl": "shl", "lsr": "lshr", "asr": "ashr",
        }
        if mn in ("cmp", "tst") and len(ins.operands) == 2:
            lhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 0)
            rhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1)
            bw = ins.operands[0][1].bit_width if isinstance(ins.operands[0][1], RegSlice) else 64
            self._flags_a64 = ("tst" if mn == "tst" else "cmp", lhs, rhs, bw) if (_is_symbolic(lhs) or _is_symbolic(rhs)) else None
            self._flags_a64_updated = True
            return
        if mn in ("cbz", "cbnz") and ins.operands:
            rv = self._read_sym_op(sym_regs, shadow_mem, e, ins, 0)
            if _is_symbolic(rv):
                if len(result.decisions) >= b.max_branch_decisions:
                    self._trunc_a64 = True
                    self._err_a64 = f"超出分支决策预算上限 {b.max_branch_decisions}"
                    e.request_stop(StopReason.BUDGET_DECISIONS, self._err_a64)
                    return
                bw = ins.operands[0][1].bit_width if isinstance(ins.operands[0][1], RegSlice) else 64
                actual = e.read_reg(ins.operands[0][1].name) & _mask(bw) if isinstance(ins.operands[0][1], RegSlice) else 0
                taken = (actual == 0) if mn == "cbz" else (actual != 0)
                result.decisions.append(BranchDecision(addr, "e" if mn == "cbz" else "ne", taken, rv, SymConst(0, bw), "cmp", bw))
            return
        if ins.is_branch and ins.cond_code is not None and self._flags_a64 is not None:
            if len(result.decisions) >= b.max_branch_decisions:
                self._trunc_a64 = True
                self._err_a64 = f"超出分支决策预算上限 {b.max_branch_decisions}"
                e.request_stop(StopReason.BUDGET_DECISIONS, self._err_a64)
                return
            taken = self._eval_cc(ins.cond_code, e.read_eflags())
            opk, lhs, rhs, bw = self._flags_a64
            result.decisions.append(BranchDecision(addr, ins.cond_code, taken, lhs, rhs, "test" if opk == "tst" else opk, bw))
            return
        if mn in ("mov", "movz", "movn") and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                src = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1)
                sh_k, sh_amt = _parse_a64_shift(ins.op_str)
                if sh_k == "lsl" and sh_amt and isinstance(src, SymConst):
                    src = SymConst((src.value << sh_amt) & _mask(dv.bit_width), dv.bit_width)
                if mn == "movn":
                    src = SymOp("not", dv.bit_width, (src,)) if _is_symbolic(src) else SymConst((~eval_sym(src, {})) & _mask(dv.bit_width), dv.bit_width)
                self._write_sym_reg(sym_regs, dv, src, e)
                if _is_symbolic(src) and dv.parent_id != 32:
                    self._pending_a64 = (step_idx, addr, text, dv.name, dv.bit_width, src)
            return
        if mn == "movk" and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                _sh_k, sh_amt = _parse_a64_shift(ins.op_str)
                cur = self._read_sym_reg(sym_regs, e, dv)
                imm_v = int(ins.operands[1][1]) & 0xFFFF
                clr = (~(0xFFFF << sh_amt)) & _mask(dv.bit_width)
                patched: SymExpr
                if _is_symbolic(cur):
                    patched = SymOp("or", dv.bit_width, (SymOp("and", dv.bit_width, (cur, SymConst(clr, dv.bit_width))), SymConst(imm_v << sh_amt, dv.bit_width)))
                else:
                    patched = SymConst(((eval_sym(cur, {}) & clr) | (imm_v << sh_amt)) & _mask(dv.bit_width), dv.bit_width)
                self._write_sym_reg(sym_regs, dv, patched, e)
                if _is_symbolic(patched) and dv.parent_id != 32:
                    self._pending_a64 = (step_idx, addr, text, dv.name, dv.bit_width, patched)
            return
        if mn in ("mvn", "neg") and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                src = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1)
                op_name = "not" if mn == "mvn" else "neg"
                res = SymOp(op_name, dv.bit_width, (src,)) if _is_symbolic(src) else SymConst(eval_sym(SymOp(op_name, dv.bit_width, (src,)), {}), dv.bit_width)
                self._write_sym_reg(sym_regs, dv, res, e)
                if _is_symbolic(res) and dv.parent_id != 32:
                    self._pending_a64 = (step_idx, addr, text, dv.name, dv.bit_width, res)
            return
        if mn in alu_map and len(ins.operands) == 3:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                lhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1)
                rhs = self._read_sym_op(sym_regs, shadow_mem, e, ins, 2)
                sh_k, sh_amt = _parse_a64_shift(ins.op_str)
                if sh_k is not None and sh_amt:
                    sop = "shl" if sh_k == "lsl" else ("lshr" if sh_k == "lsr" else "ashr")
                    rhs = SymOp(sop, dv.bit_width, (rhs, SymConst(sh_amt, dv.bit_width))) if _is_symbolic(rhs) else SymConst(eval_sym(SymOp(sop, dv.bit_width, (rhs, SymConst(sh_amt, dv.bit_width))), {}), dv.bit_width)
                ir_op = alu_map[mn]
                res_expr: SymExpr = SymOp(ir_op, dv.bit_width, (lhs, rhs)) if (_is_symbolic(lhs) or _is_symbolic(rhs)) else SymConst(eval_sym(SymOp(ir_op, dv.bit_width, (lhs, rhs)), {}), dv.bit_width)
                self._write_sym_reg(sym_regs, dv, res_expr, e)
                if mn == "subs":
                    self._flags_a64 = ("cmp", lhs, rhs, dv.bit_width) if (_is_symbolic(lhs) or _is_symbolic(rhs)) else None
                    self._flags_a64_updated = True
                elif mn == "ands":
                    self._flags_a64 = ("tst", lhs, rhs, dv.bit_width) if (_is_symbolic(lhs) or _is_symbolic(rhs)) else None
                    self._flags_a64_updated = True
                elif mn == "adds":
                    self._flags_a64 = ("cmp", res_expr, SymConst(0, dv.bit_width), dv.bit_width) if _is_symbolic(res_expr) else None
                    self._flags_a64_updated = True
                if _is_symbolic(res_expr) and dv.parent_id != 32:
                    self._pending_a64 = (step_idx, addr, text, dv.name, dv.bit_width, res_expr)
            return
        if mn == "csel" and ins.cond_code is not None and len(ins.operands) == 3:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                taken = self._eval_cc(ins.cond_code, e.read_eflags())
                picked = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1 if taken else 2)
                self._write_sym_reg(sym_regs, dv, picked, e)
                if _is_symbolic(picked) and dv.parent_id != 32:
                    self._pending_a64 = (step_idx, addr, text, dv.name, dv.bit_width, picked)
            return
        if mn == "cset" and ins.cond_code is not None and len(ins.operands) == 1:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                taken = self._eval_cc(ins.cond_code, e.read_eflags())
                self._write_sym_reg(sym_regs, dv, SymConst(1 if taken else 0, dv.bit_width), e)
            return
        if mn == "str" and len(ins.operands) == 2:
            mk, mv = ins.operands[1]
            if mk == OperandKind.MEM and isinstance(mv, MemOperand):
                src = self._read_sym_op(sym_regs, shadow_mem, e, ins, 0)
                maddr = self._calc_mem_addr(e, mv)
                nb = max(mv.bit_width // 8, 1)
                if _is_symbolic(src):
                    for bi in range(nb):
                        shadow_mem[maddr + bi] = (src, bi)
                else:
                    for bi in range(nb):
                        shadow_mem.pop(maddr + bi, None)
            return
        if mn == "ldr" and len(ins.operands) == 2:
            dk, dv = ins.operands[0]
            if dk == OperandKind.REG and isinstance(dv, RegSlice):
                src = self._read_sym_op(sym_regs, shadow_mem, e, ins, 1)
                self._write_sym_reg(sym_regs, dv, src, e)
                if _is_symbolic(src) and dv.parent_id != 32:
                    self._pending_a64 = (step_idx, addr, text, dv.name, dv.bit_width, src)
