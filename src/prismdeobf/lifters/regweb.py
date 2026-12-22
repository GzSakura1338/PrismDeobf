from __future__ import annotations

from collections import deque
from typing import Mapping, Optional

from prismdeobf.analysis import NativeCfgBuilder
from prismdeobf.api.arch import OperandKind
from prismdeobf.api.ir import (
    CondBranch,
    ConstValue,
    Effect,
    IrFunction,
    Jump,
    PhiNode,
    PureOp,
    Return,
    Switch,
    Throw,
)
from prismdeobf.api.model import FunctionUnit, NativeSession, NativeTag
from prismdeobf.api.spi import LiftOutcome
from prismdeobf.ir import IrVerifier
from prismdeobf.ir.builder import clone_ir_function, replace_all_uses
from prismdeobf.ir.passes import _prune_unreachable

from .stackframe import _lift_cfg_to_ir
from .x64_ir_common import read_session_bytes


def _restore_ir_backup(fn_ir: IrFunction, backup: IrFunction) -> None:
    fn_ir.blocks = backup.blocks
    fn_ir.values = backup.values
    fn_ir.next_val_id = backup.next_val_id
    fn_ir.next_effect_id = backup.next_effect_id


def _block_succs(fn_ir: IrFunction, lbl: str) -> list[str]:
    blk = fn_ir.blocks.get(lbl)
    if blk is None:
        return []
    term = blk.terminator
    if isinstance(term, Jump):
        return [term.target] if term.target in fn_ir.blocks else []
    if isinstance(term, CondBranch):
        out: list[str] = []
        if term.true_target in fn_ir.blocks:
            out.append(term.true_target)
        if term.false_target in fn_ir.blocks and term.false_target not in out:
            out.append(term.false_target)
        return out
    if isinstance(term, Switch):
        out = [t for _c, t in term.cases if t in fn_ir.blocks]
        if term.default_target in fn_ir.blocks:
            out.append(term.default_target)
        return out
    return []


def _collect_preds(fn_ir: IrFunction) -> dict[str, set[str]]:
    preds: dict[str, set[str]] = {lbl: set() for lbl in fn_ir.blocks}
    for lbl in fn_ir.blocks:
        for s in _block_succs(fn_ir, lbl):
            preds[s].add(lbl)
    return preds


def _unwrap_state_vid(fn_ir: IrFunction, vid: int) -> int:
    node = fn_ir.values.get(vid)
    if isinstance(node, PureOp) and node.op in ("zext", "trunc") and len(node.args) == 1:
        return node.args[0]
    return vid


def _rebind_region_uses(
    fn_ir: IrFunction,
    region_labels: set[str],
    disp_to_local_phi: Mapping[int, int],
) -> None:
    if not disp_to_local_phi:
        return
    memo: dict[int, int] = {}

    def _clone_if_needed(vid: int) -> int:
        if vid in disp_to_local_phi:
            return disp_to_local_phi[vid]
        if vid in memo:
            return memo[vid]
        node = fn_ir.values.get(vid)
        if not isinstance(node, PureOp):
            return vid
        new_args = tuple(_clone_if_needed(a) for a in node.args)
        if new_args == node.args:
            memo[vid] = vid
            return vid
        new_vid = fn_ir.alloc_val_id()
        fn_ir.values[new_vid] = PureOp(new_vid, node.ir_type, node.op, new_args)
        memo[vid] = new_vid
        return new_vid

    for lbl in region_labels:
        blk = fn_ir.blocks.get(lbl)
        if blk is None:
            continue
        new_effects: list[Effect] = []
        for eff in blk.effects:
            new_args = tuple(_clone_if_needed(a) for a in eff.args)
            if new_args != eff.args:
                new_effects.append(
                    Effect(
                        eff.effect_id,
                        eff.kind,
                        eff.target,
                        new_args,
                        eff.result_id,
                        eff.result_type,
                        eff.metadata,
                    )
                )
            else:
                new_effects.append(eff)
        blk.effects = new_effects

        term = blk.terminator
        if isinstance(term, CondBranch):
            nc = _clone_if_needed(term.cond_id)
            if nc != term.cond_id:
                blk.terminator = CondBranch(nc, term.true_target, term.false_target)
        elif isinstance(term, Switch):
            nv = _clone_if_needed(term.value_id)
            if nv != term.value_id:
                blk.terminator = Switch(nv, term.cases, term.default_target)
        elif isinstance(term, Return) and term.value_id is not None:
            nv = _clone_if_needed(term.value_id)
            if nv != term.value_id:
                blk.terminator = Return(nv)
        elif isinstance(term, Throw):
            nv = _clone_if_needed(term.value_id)
            if nv != term.value_id:
                blk.terminator = Throw(nv)

    for blk in fn_ir.blocks.values():
        updated_phis: list[PhiNode] = []
        for phi in blk.phis:
            new_inc = tuple(
                (p, _clone_if_needed(v) if p in region_labels else v)
                for p, v in phi.incoming
            )
            if new_inc != phi.incoming:
                new_phi = PhiNode(phi.val_id, phi.ir_type, new_inc)
                fn_ir.values[phi.val_id] = new_phi
                updated_phis.append(new_phi)
            else:
                updated_phis.append(phi)
        blk.phis = updated_phis


def _unroll_cff_ir(fn_ir: IrFunction, disp_label: str) -> int:
    """将跳回分发器的常量状态前驱边直连到对应目标块，保持 SSA 严格保真并在校验失败时回滚。"""
    disp_blk = fn_ir.blocks.get(disp_label)
    if disp_blk is None or not isinstance(disp_blk.terminator, CondBranch):
        return 0
    backup = clone_ir_function(fn_ir)
    preds = _collect_preds(fn_ir)
    disp_phi_ids = {p.val_id for p in disp_blk.phis}

    state_vid: Optional[int] = None
    const_targets: dict[int, tuple[str, str]] = {}
    disp_chain: list[str] = []
    disp_chain_set: set[str] = set()
    default_edge: Optional[tuple[str, str]] = None
    cur_lbl: Optional[str] = disp_label
    while cur_lbl and cur_lbl not in disp_chain_set:
        blk = fn_ir.blocks.get(cur_lbl)
        if blk is None or blk.effects:
            break
        if cur_lbl != disp_label:
            if blk.phis:
                break
            prev_lbl = disp_chain[-1]
            if preds.get(cur_lbl) != {prev_lbl}:
                break
        if not isinstance(blk.terminator, CondBranch):
            break
        cond = fn_ir.values.get(blk.terminator.cond_id)
        if not isinstance(cond, PureOp) or cond.op not in ("cmp_e", "cmp_eq", "eq") or len(cond.args) != 2:
            break
        lhs_id, rhs_id = cond.args
        lhs_v = fn_ir.values.get(lhs_id)
        rhs_v = fn_ir.values.get(rhs_id)
        if isinstance(rhs_v, ConstValue) and isinstance(rhs_v.value, int):
            cand_raw, kval = lhs_id, int(rhs_v.value)
        elif isinstance(lhs_v, ConstValue) and isinstance(lhs_v.value, int):
            cand_raw, kval = rhs_id, int(lhs_v.value)
        else:
            break
        cand_state = _unwrap_state_vid(fn_ir, cand_raw)
        if cand_state not in disp_phi_ids:
            break
        if state_vid is None:
            state_vid = cand_state
        elif cand_state != state_vid:
            break
        disp_chain.append(cur_lbl)
        disp_chain_set.add(cur_lbl)
        const_targets.setdefault(kval, (cur_lbl, blk.terminator.true_target))
        default_edge = (cur_lbl, blk.terminator.false_target)
        cur_lbl = blk.terminator.false_target

    if state_vid is None or not const_targets or default_edge is None:
        return 0
    state_phi = fn_ir.values.get(state_vid)
    if not isinstance(state_phi, PhiNode):
        return 0

    incoming_map = dict(state_phi.incoming)
    target_to_preds: dict[str, list[tuple[str, str]]] = {}
    for pred_lbl, pred_blk in fn_ir.blocks.items():
        if not isinstance(pred_blk.terminator, Jump) or pred_blk.terminator.target != disp_label:
            continue
        src_vid = incoming_map.get(pred_lbl)
        src_val = fn_ir.values.get(src_vid) if src_vid is not None else None
        if not isinstance(src_val, ConstValue) or not isinstance(src_val.value, int):
            continue
        src_disp_lbl, target_lbl = const_targets.get(int(src_val.value), default_edge)
        if (
            target_lbl in disp_chain_set
            or target_lbl not in fn_ir.blocks
            or target_lbl == pred_lbl
            or fn_ir.blocks[target_lbl].phis
        ):
            continue
        target_to_preds.setdefault(target_lbl, []).append((pred_lbl, src_disp_lbl))

    if not target_to_preds:
        return 0

    other_phis = [p for p in disp_blk.phis if p.val_id != state_vid]
    regions: dict[str, set[str]] = {}
    for target_lbl in target_to_preds:
        reg: set[str] = set()
        q: deque[str] = deque([target_lbl])
        while q:
            u = q.popleft()
            if u in reg or u == disp_label or u not in fn_ir.blocks:
                continue
            reg.add(u)
            for s in _block_succs(fn_ir, u):
                if s != disp_label and s not in reg:
                    q.append(s)
        regions[target_lbl] = reg

    # 校验各待重写目标区域互不重叠、不侵入分发链；若存在非状态 Phi，还需保证区域内部无外部直跳
    eligible_targets: list[str] = []
    claimed_blocks: set[str] = set()
    overlap_targets: set[str] = set()
    for target_lbl, reg in regions.items():
        if reg & disp_chain_set:
            continue
        if reg & claimed_blocks:
            overlap_targets.add(target_lbl)
            for prev_t, prev_reg in regions.items():
                if prev_t != target_lbl and (prev_reg & reg):
                    overlap_targets.add(prev_t)
        claimed_blocks |= reg

    for target_lbl, reg in regions.items():
        if target_lbl in overlap_targets or (reg & disp_chain_set):
            continue
        if other_phis:
            isolated = True
            for u in reg:
                if u == target_lbl:
                    continue
                if any(p not in reg for p in preds.get(u, ())):
                    isolated = False
                    break
            if not isolated:
                continue
        eligible_targets.append(target_lbl)

    if not eligible_targets:
        return 0

    redirected_preds: set[str] = set()
    rewired = 0
    for target_lbl in eligible_targets:
        edges = target_to_preds[target_lbl]
        target_blk = fn_ir.blocks[target_lbl]
        src_disp_lbl = edges[0][1]
        if other_phis:
            disp_to_local_phi: dict[int, int] = {}
            for disp_phi in other_phis:
                cur_disp_phi = fn_ir.values[disp_phi.val_id]
                assert isinstance(cur_disp_phi, PhiNode)
                d_inc = dict(cur_disp_phi.incoming)
                new_inc: list[tuple[str, int]] = [(src_disp_lbl, cur_disp_phi.val_id)]
                for pred_lbl, _sdisp in edges:
                    new_inc.append((pred_lbl, d_inc.get(pred_lbl, cur_disp_phi.val_id)))
                new_vid = fn_ir.alloc_val_id()
                new_phi = PhiNode(new_vid, cur_disp_phi.ir_type, tuple(new_inc))
                fn_ir.values[new_vid] = new_phi
                target_blk.phis.append(new_phi)
                disp_to_local_phi[cur_disp_phi.val_id] = new_vid
            _rebind_region_uses(fn_ir, regions[target_lbl], disp_to_local_phi)

        for pred_lbl, _sdisp in edges:
            fn_ir.blocks[pred_lbl].terminator = Jump(target_lbl)
            redirected_preds.add(pred_lbl)
            rewired += 1

    if rewired == 0:
        return 0

    # 从分发器 Phi 中移除已改道的前驱来源
    updated_disp_phis: list[PhiNode] = []
    for disp_phi in disp_blk.phis:
        kept = tuple((p, v) for p, v in disp_phi.incoming if p not in redirected_preds)
        new_phi = PhiNode(disp_phi.val_id, disp_phi.ir_type, kept)
        fn_ir.values[disp_phi.val_id] = new_phi
        updated_disp_phis.append(new_phi)
    disp_blk.phis = updated_disp_phis

    _prune_unreachable(fn_ir)

    # 折叠仅剩单一 incoming 的退化 Phi 节点
    changed = True
    while changed:
        changed = False
        for blk in list(fn_ir.blocks.values()):
            to_fold: list[PhiNode] = []
            remaining_phis: list[PhiNode] = []
            for phi in blk.phis:
                if len(phi.incoming) == 1 and phi.incoming[0][1] != phi.val_id:
                    to_fold.append(phi)
                else:
                    remaining_phis.append(phi)
            if to_fold:
                blk.phis = remaining_phis
                for phi in to_fold:
                    replace_all_uses(fn_ir, phi.val_id, phi.incoming[0][1])
                    fn_ir.values.pop(phi.val_id, None)
                changed = True

    if IrVerifier().verify(fn_ir):
        _restore_ir_backup(fn_ir, backup)
        return 0
    return rewired


class RegWebUnrollLifter:
    strategy_id = "regweb-unroll"

    def _detect_dispatcher(self, session: NativeSession, fn: FunctionUnit) -> Optional[int]:
        cfg = NativeCfgBuilder().build(fn.arch, lambda a, n: read_session_bytes(session, a, n), fn.entry_addr, max_insns=512)
        best_addr: Optional[int] = None
        best_preds = 1
        for addr, blk in cfg.blocks.items():
            has_cmp_imm = any(
                ins.mnemonic == "cmp" and len(ins.operands) == 2 and ins.operands[1][0] == OperandKind.IMM
                for ins in blk.insns
            )
            if has_cmp_imm and len(blk.preds) > best_preds:
                best_preds = len(blk.preds)
                best_addr = addr
        return best_addr

    def score_suitability(self, session: NativeSession, fn: FunctionUnit) -> float:
        if NativeTag.OBFUSCATED_CFF in fn.tags:
            return 0.96
        if self._detect_dispatcher(session, fn) is not None:
            return 0.95
        return 0.65

    def lift(self, session: NativeSession, fn: FunctionUnit, config: Mapping[str, object]) -> LiftOutcome:
        outcome = _lift_cfg_to_ir(session, fn, self.strategy_id, confidence=0.84)
        if not outcome.succeeded or outcome.ir_function is None:
            return outcome
        disp = self._detect_dispatcher(session, fn)
        if disp is not None:
            outcome.ir_function.metadata["cff_dispatcher_addr"] = disp
            rewired = _unroll_cff_ir(outcome.ir_function, f"L_{disp:x}")
            if rewired > 0 and not IrVerifier().verify(outcome.ir_function):
                outcome.ir_function.metadata["cff_rewired_edges"] = rewired
            fn.tags.add(NativeTag.OBFUSCATED_CFF)
        return outcome
