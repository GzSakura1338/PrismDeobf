from __future__ import annotations

import copy
from typing import Optional

from prismdeobf.api.ir import (
    CondBranch,
    ConstValue,
    Effect,
    EffectResult,
    IrBlock,
    IrFunction,
    IrType,
    IrValue,
    Jump,
    ParamValue,
    PhiNode,
    PureOp,
    Return,
    Switch,
    Throw,
)


class IrBuilder:
    def __init__(
        self,
        name: str,
        params: list[tuple[str, IrType]],
        return_type: IrType,
        entry_label: str = "entry",
    ) -> None:
        param_vals: list[ParamValue] = []
        values: dict[int, IrValue] = {}
        self.fn = IrFunction(
            name=name,
            params=param_vals,
            return_type=return_type,
            entry_label=entry_label,
            values=values,
        )
        for idx, (pname, ptype) in enumerate(params):
            vid = self.fn.alloc_val_id()
            pv = ParamValue(vid, ptype, idx, pname)
            param_vals.append(pv)
            values[vid] = pv
        self.block(entry_label)

    def block(self, label: str) -> IrBlock:
        if label not in self.fn.blocks:
            self.fn.blocks[label] = IrBlock(label=label)
        return self.fn.blocks[label]

    def param(self, index: int) -> int:
        return self.fn.params[index].val_id

    def const(self, value: int | float | str | None, ir_type: IrType) -> int:
        vid = self.fn.alloc_val_id()
        self.fn.values[vid] = ConstValue(vid, ir_type, value)
        return vid

    def op(self, op_name: str, ir_type: IrType, *args: int) -> int:
        vid = self.fn.alloc_val_id()
        self.fn.values[vid] = PureOp(vid, ir_type, op_name, tuple(args))
        return vid

    def phi(self, block_label: str, ir_type: IrType, incoming: list[tuple[str, int]]) -> int:
        vid = self.fn.alloc_val_id()
        node = PhiNode(vid, ir_type, tuple(incoming))
        self.fn.values[vid] = node
        self.block(block_label).phis.append(node)
        return vid

    def effect(
        self,
        block_label: str,
        kind: str,
        target: object,
        args: tuple[int, ...] = (),
        result_type: Optional[IrType] = None,
        metadata: Optional[dict[str, object]] = None,
    ) -> Optional[int]:
        eid = self.fn.alloc_effect_id()
        res_id: Optional[int] = None
        if result_type is not None and result_type.kind != "void":
            res_id = self.fn.alloc_val_id()
            self.fn.values[res_id] = EffectResult(res_id, result_type, eid)
        eff = Effect(
            effect_id=eid,
            kind=kind,
            target=target,
            args=tuple(args),
            result_id=res_id,
            result_type=result_type,
            metadata=dict(metadata or {}),
        )
        self.block(block_label).effects.append(eff)
        return res_id

    def jump(self, block_label: str, target: str) -> None:
        self.block(block_label).terminator = Jump(target)

    def branch(self, block_label: str, cond_id: int, true_target: str, false_target: str) -> None:
        self.block(block_label).terminator = CondBranch(cond_id, true_target, false_target)

    def switch(self, block_label: str, value_id: int, cases: list[tuple[int, str]], default_target: str) -> None:
        self.block(block_label).terminator = Switch(value_id, tuple(cases), default_target)

    def ret(self, block_label: str, value_id: Optional[int] = None) -> None:
        self.block(block_label).terminator = Return(value_id)

    def throw(self, block_label: str, value_id: int) -> None:
        self.block(block_label).terminator = Throw(value_id)

    def build(self) -> IrFunction:
        return self.fn


def clone_ir_function(fn_ir: IrFunction) -> IrFunction:
    meta: dict[str, object] = {}
    for k, v in fn_ir.metadata.items():
        if isinstance(v, list):
            meta[k] = list(v)
        elif isinstance(v, dict):
            meta[k] = dict(v)
        else:
            meta[k] = v
    return IrFunction(
        name=fn_ir.name,
        params=list(fn_ir.params),
        return_type=fn_ir.return_type,
        entry_label=fn_ir.entry_label,
        blocks={
            lbl: IrBlock(blk.label, list(blk.phis), list(blk.effects), blk.terminator)
            for lbl, blk in fn_ir.blocks.items()
        },
        values=dict(fn_ir.values),
        try_catch=list(fn_ir.try_catch),
        metadata=meta,
        next_val_id=fn_ir.next_val_id,
        next_effect_id=fn_ir.next_effect_id,
        revision=fn_ir.revision,
    )


def value_refs_in_block(blk: IrBlock) -> list[int]:
    refs: list[int] = []
    for phi in blk.phis:
        for _pred, vid in phi.incoming:
            refs.append(vid)
    for eff in blk.effects:
        refs.extend(eff.args)
    term = blk.terminator
    if isinstance(term, CondBranch):
        refs.append(term.cond_id)
    elif isinstance(term, Switch):
        refs.append(term.value_id)
    elif isinstance(term, Return) and term.value_id is not None:
        refs.append(term.value_id)
    elif isinstance(term, Throw):
        refs.append(term.value_id)
    return refs


def replace_all_uses(fn_ir: IrFunction, old_id: int, new_id: int) -> int:
    if old_id == new_id:
        return 0
    replaced = 0

    for vid, val in list(fn_ir.values.items()):
        if isinstance(val, PureOp) and old_id in val.args:
            fn_ir.values[vid] = PureOp(
                val.val_id,
                val.ir_type,
                val.op,
                tuple(new_id if a == old_id else a for a in val.args),
            )
            replaced += 1
        elif isinstance(val, PhiNode) and any(inc_id == old_id for _p, inc_id in val.incoming):
            new_inc = tuple((p, new_id if inc_id == old_id else inc_id) for p, inc_id in val.incoming)
            fn_ir.values[vid] = PhiNode(val.val_id, val.ir_type, new_inc)
            replaced += 1

    for blk in fn_ir.blocks.values():
        blk.phis = [
            fn_ir.values[p.val_id]  # type: ignore[misc]
            for p in blk.phis
        ]
        new_effects: list[Effect] = []
        for eff in blk.effects:
            if old_id in eff.args:
                replaced += 1
                new_effects.append(
                    Effect(
                        eff.effect_id,
                        eff.kind,
                        eff.target,
                        tuple(new_id if a == old_id else a for a in eff.args),
                        eff.result_id,
                        eff.result_type,
                        eff.metadata,
                    )
                )
            else:
                new_effects.append(eff)
        blk.effects = new_effects

        term = blk.terminator
        if isinstance(term, CondBranch) and term.cond_id == old_id:
            blk.terminator = CondBranch(new_id, term.true_target, term.false_target)
            replaced += 1
        elif isinstance(term, Switch) and term.value_id == old_id:
            blk.terminator = Switch(new_id, term.cases, term.default_target)
            replaced += 1
        elif isinstance(term, Return) and term.value_id == old_id:
            blk.terminator = Return(new_id)
            replaced += 1
        elif isinstance(term, Throw) and term.value_id == old_id:
            blk.terminator = Throw(new_id)
            replaced += 1
    return replaced
