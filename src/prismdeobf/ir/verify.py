from __future__ import annotations

from prismdeobf.api.ir import (
    CondBranch,
    IrFunction,
    Jump,
    PhiNode,
    PureOp,
    Return,
    Switch,
    Throw,
)


class IrVerifier:
    def verify(self, fn_ir: IrFunction) -> list[str]:
        errors: list[str] = []
        if fn_ir.entry_label not in fn_ir.blocks:
            errors.append(f"入口块不存在: {fn_ir.entry_label}")
            return errors

        preds: dict[str, set[str]] = {lbl: set() for lbl in fn_ir.blocks}
        for lbl, blk in fn_ir.blocks.items():
            if blk.label != lbl:
                errors.append(f"块键 {lbl} 与块标签 {blk.label} 不一致")
            term = blk.terminator
            succs: list[str] = []
            if isinstance(term, Jump):
                succs.append(term.target)
            elif isinstance(term, CondBranch):
                if term.cond_id not in fn_ir.values:
                    errors.append(f"块 {lbl} CondBranch 引用未知值 {term.cond_id}")
                succs.extend((term.true_target, term.false_target))
            elif isinstance(term, Switch):
                if term.value_id not in fn_ir.values:
                    errors.append(f"块 {lbl} Switch 引用未知值 {term.value_id}")
                succs.extend(t for _c, t in term.cases)
                succs.append(term.default_target)
            elif isinstance(term, Return):
                if term.value_id is not None and term.value_id not in fn_ir.values:
                    errors.append(f"块 {lbl} Return 引用未知值 {term.value_id}")
            elif isinstance(term, Throw):
                if term.value_id not in fn_ir.values:
                    errors.append(f"块 {lbl} Throw 引用未知值 {term.value_id}")

            for s in succs:
                if s not in fn_ir.blocks:
                    errors.append(f"块 {lbl} 跳转目标不存在: {s}")
                else:
                    preds[s].add(lbl)

            for eff in blk.effects:
                for aid in eff.args:
                    if aid not in fn_ir.values:
                        errors.append(f"块 {lbl} Effect#{eff.effect_id} 引用未知值 {aid}")
                if eff.result_id is not None and eff.result_id not in fn_ir.values:
                    errors.append(f"块 {lbl} Effect#{eff.effect_id} 结果值 {eff.result_id} 未登记")

        for vid, val in fn_ir.values.items():
            if val.val_id != vid:
                errors.append(f"值键 {vid} 与 val_id {val.val_id} 不一致")
            if isinstance(val, PureOp):
                for aid in val.args:
                    if aid not in fn_ir.values:
                        errors.append(f"PureOp#{vid}({val.op}) 引用未知操作数 {aid}")
            elif isinstance(val, PhiNode):
                for pred_lbl, inc_id in val.incoming:
                    if pred_lbl not in fn_ir.blocks:
                        errors.append(f"Phi#{vid} 来源块不存在: {pred_lbl}")
                    if inc_id not in fn_ir.values:
                        errors.append(f"Phi#{vid} 引用未知值 {inc_id}")

        for tc in fn_ir.try_catch:
            for ref in (tc.start_label, tc.end_label, tc.handler_label):
                if ref not in fn_ir.blocks:
                    errors.append(f"TryCatchRegion 引用不存在的块: {ref}")
        return errors
