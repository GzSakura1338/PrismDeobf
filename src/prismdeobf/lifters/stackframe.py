from __future__ import annotations

from collections import deque
from typing import Mapping, Optional

from prismdeobf.analysis import NativeCfgBuilder
from prismdeobf.api.arch import MemOperand, OperandKind, RegSlice
from prismdeobf.api.ir import I32, IrFunction, PhiNode
from prismdeobf.api.spi import LiftOutcome
from prismdeobf.api.model import FunctionUnit, NativeSession
from prismdeobf.ir import IrBuilder, IrVerifier

from .lowerer import lowerer_for_arch
from .x64_ir_common import (
    _coerce,
    infer_param_types,
    read_session_bytes,
)


def _lift_cfg_to_ir(
    session: NativeSession,
    fn: FunctionUnit,
    strategy_id: str,
    *,
    confidence: float,
) -> LiftOutcome:
    arch = fn.arch
    lowerer = lowerer_for_arch(arch)
    cfg = NativeCfgBuilder().build(arch, lambda a, n: read_session_bytes(session, a, n), fn.entry_addr, max_insns=2048)
    if not cfg.blocks:
        return LiftOutcome(False, strategy_id, reason="CFG 为空")

    params, ret_t, _is_jni = infer_param_types(fn)
    entry_lbl = f"L_{fn.entry_addr:x}"
    builder = IrBuilder(fn.name, params, ret_t, entry_label=entry_lbl)

    def _lbl(addr: int) -> str:
        return f"L_{addr:x}"

    for addr in sorted(cfg.blocks):
        builder.block(_lbl(addr))

    init_regs, entry_slots = lowerer.bind_params(builder, arch, fn)

    tracked_regs: set[int] = set(init_regs)
    tracked_slots: set[tuple[int, int]] = set(entry_slots)
    for blk in cfg.blocks.values():
        for ins in blk.insns:
            if ins.mnemonic in ("push", "pop", "stp", "ldp") or ins.is_call:
                continue
            for kind, val in ins.operands:
                if kind == OperandKind.REG and isinstance(val, RegSlice) and lowerer.is_tracked_reg(val):
                    tracked_regs.add(val.parent_id)
                elif kind == OperandKind.MEM and isinstance(val, MemOperand):
                    if val.base is not None and lowerer.is_stack_base(val.base) and val.index is None:
                        tracked_slots.add((val.base.parent_id, val.disp))

    block_in_regs: dict[int, dict[int, int]] = {fn.entry_addr: dict(init_regs)}
    block_in_slots: dict[int, dict[tuple[int, int], int]] = {fn.entry_addr: dict(entry_slots)}
    block_out_regs: dict[int, dict[int, int]] = {}
    block_out_slots: dict[int, dict[tuple[int, int], int]] = {}
    phi_reg_nodes: dict[tuple[int, int], int] = {}
    phi_slot_nodes: dict[tuple[int, tuple[int, int]], int] = {}

    def _default_reg_type(rid: int):
        if rid in init_regs:
            return builder.fn.values[init_regs[rid]].ir_type
        return I32

    def _default_slot_type(sk: tuple[int, int]):
        if sk in entry_slots:
            return builder.fn.values[entry_slots[sk]].ir_type
        return I32

    for addr in sorted(cfg.blocks):
        if addr == fn.entry_addr:
            continue
        blk = cfg.blocks[addr]
        if len(blk.preds) > 1:
            r_in: dict[int, int] = {}
            for rid in sorted(tracked_regs):
                vid = builder.phi(_lbl(addr), _default_reg_type(rid), [])
                r_in[rid] = vid
                phi_reg_nodes[(addr, rid)] = vid
            s_in: dict[tuple[int, int], int] = {}
            for sk in sorted(tracked_slots):
                vid = builder.phi(_lbl(addr), _default_slot_type(sk), [])
                s_in[sk] = vid
                phi_slot_nodes[(addr, sk)] = vid
            block_in_regs[addr] = r_in
            block_in_slots[addr] = s_in

    order: list[int] = []
    q: deque[int] = deque([fn.entry_addr])
    seen: set[int] = {fn.entry_addr}
    while q:
        cur = q.popleft()
        order.append(cur)
        for s in cfg.blocks[cur].succs:
            if s in cfg.blocks and s not in seen:
                seen.add(s)
                q.append(s)

    for addr in order:
        blk = cfg.blocks[addr]
        lbl = _lbl(addr)
        if addr not in block_in_regs:
            pred_regs: dict[int, int] = {}
            pred_slots: dict[tuple[int, int], int] = {}
            for p in blk.preds:
                if p in block_out_regs:
                    pred_regs = dict(block_out_regs[p])
                    pred_slots = dict(block_out_slots[p])
                    break
            block_in_regs[addr] = pred_regs
            block_in_slots[addr] = pred_slots

        regs = dict(block_in_regs[addr])
        slots = dict(block_in_slots[addr])
        last_cmp: list[Optional[tuple[int, int, str]]] = [None]

        for ins in blk.insns:
            if ins.is_ret:
                if ret_t.kind == "void":
                    builder.ret(lbl, None)
                else:
                    builder.ret(lbl, lowerer.read_return_value(builder, arch, regs, ret_t))
                break
            if ins.is_branch:
                if ins.branch_target is None or ins.branch_target not in cfg.blocks:
                    return LiftOutcome(False, strategy_id, reason=f"遇到无法静态解析的跳转 {ins.address:#x}: {ins.mnemonic} {ins.op_str}")
                if lowerer.is_cond_branch(ins):
                    cond_id = lowerer.make_branch_cond(builder, arch, ins, regs, last_cmp)
                    if cond_id is None:
                        return LiftOutcome(False, strategy_id, reason=f"条件跳转 {ins.address:#x} 缺少对应比较指令")
                    fall = ins.address + ins.size
                    builder.branch(lbl, cond_id, _lbl(ins.branch_target), _lbl(fall))
                else:
                    builder.jump(lbl, _lbl(ins.branch_target))
                break
            if ins.is_call:
                return LiftOutcome(False, strategy_id, reason=f"遇到非内联 call 指令 {ins.address:#x}，交由后续策略处理")
            ok = lowerer.translate_insn(builder, arch, ins, regs, slots, last_cmp)
            if not ok:
                return LiftOutcome(False, strategy_id, reason=f"暂不支持指令 {ins.address:#x}: {ins.mnemonic} {ins.op_str}")
        else:
            if blk.succs:
                builder.jump(lbl, _lbl(blk.succs[0]))
            else:
                builder.ret(lbl, None if ret_t.kind == "void" else lowerer.read_return_value(builder, arch, regs, ret_t))

        block_out_regs[addr] = regs
        block_out_slots[addr] = slots

    for (addr, rid), phi_vid in phi_reg_nodes.items():
        blk = cfg.blocks[addr]
        phi_t = builder.fn.values[phi_vid].ir_type
        incoming: list[tuple[str, int]] = []
        for p in blk.preds:
            if p in block_out_regs:
                src_vid = block_out_regs[p].get(rid)
                if src_vid is None:
                    src_vid = builder.const(0, phi_t)
                elif builder.fn.values[src_vid].ir_type != phi_t:
                    src_vid = _coerce(builder, src_vid, phi_t)
                incoming.append((_lbl(p), src_vid))
        new_phi = PhiNode(phi_vid, phi_t, tuple(incoming))
        builder.fn.values[phi_vid] = new_phi
        ir_blk = builder.fn.blocks[_lbl(addr)]
        ir_blk.phis = [new_phi if ph.val_id == phi_vid else ph for ph in ir_blk.phis]

    for (addr, sk), phi_vid in phi_slot_nodes.items():
        blk = cfg.blocks[addr]
        phi_t = builder.fn.values[phi_vid].ir_type
        incoming = []
        for p in blk.preds:
            if p in block_out_slots:
                src_vid = block_out_slots[p].get(sk)
                if src_vid is None:
                    src_vid = builder.const(0, phi_t)
                elif builder.fn.values[src_vid].ir_type != phi_t:
                    src_vid = _coerce(builder, src_vid, phi_t)
                incoming.append((_lbl(p), src_vid))
        new_phi = PhiNode(phi_vid, phi_t, tuple(incoming))
        builder.fn.values[phi_vid] = new_phi
        ir_blk = builder.fn.blocks[_lbl(addr)]
        ir_blk.phis = [new_phi if ph.val_id == phi_vid else ph for ph in ir_blk.phis]

    fn_ir = builder.build()
    errs = IrVerifier().verify(fn_ir)
    if errs:
        return LiftOutcome(False, strategy_id, reason="生成 IR 未通过校验", diagnostics=tuple(errs))
    return LiftOutcome(True, strategy_id, ir_function=fn_ir, confidence=confidence)


class StackFrameJValueLifter:
    strategy_id = "stackframe-jvalue"

    def score_suitability(self, session: NativeSession, fn: FunctionUnit) -> float:
        raw = read_session_bytes(session, fn.entry_addr, 256)
        if not raw:
            return 0.0
        insns = fn.arch.decode_linear(raw, fn.entry_addr, 48)
        has_frame = any(
            (ins.mnemonic in ("push", "sub") and ("rbp" in ins.op_str or "ebp" in ins.op_str))
            or (ins.mnemonic == "stp" and ("x29" in ins.op_str or "fp" in ins.op_str))
            or any(
                k == OperandKind.MEM and isinstance(v, MemOperand) and v.base is not None and v.base.name in ("rbp", "rsp", "ebp", "esp", "sp", "x29")
                for k, v in ins.operands
            )
            for ins in insns
        )
        return 0.92 if has_frame else 0.55

    def lift(self, session: NativeSession, fn: FunctionUnit, config: Mapping[str, object]) -> LiftOutcome:
        return _lift_cfg_to_ir(session, fn, self.strategy_id, confidence=0.92)
