from __future__ import annotations

from typing import Optional

from prismdeobf.api.ir import (
    CondBranch,
    ConstValue,
    EffectResult,
    IrFunction,
    Jump,
    ParamValue,
    PhiNode,
    PureOp,
    Return,
    Switch,
    Throw,
)
from prismdeobf.api.model import FunctionUnit


def _slot_width(kind: str) -> int:
    return 2 if kind in ("i64", "f64", "ptr") else 1


def _jvm_desc_for_ir_type(kind: str, host_desc: Optional[str] = None) -> str:
    if kind == "host_ref" and host_desc:
        return host_desc
    return {
        "i1": "Z", "i8": "B", "i16": "S", "i32": "I",
        "i64": "J", "f32": "F", "f64": "D", "void": "V",
        "ptr": "J",
    }.get(kind, "I")


def _load_op(kind: str) -> str:
    if kind in ("i64", "ptr"):
        return "LLOAD"
    if kind == "f32":
        return "FLOAD"
    if kind == "f64":
        return "DLOAD"
    if kind == "host_ref":
        return "ALOAD"
    return "ILOAD"


def _store_op(kind: str) -> str:
    if kind in ("i64", "ptr"):
        return "LSTORE"
    if kind == "f32":
        return "FSTORE"
    if kind == "f64":
        return "DSTORE"
    if kind == "host_ref":
        return "ASTORE"
    return "ISTORE"


def _ldc_insn(value: int | float | str | None, kind: str) -> dict[str, object]:
    if value is None:
        return {"op": "ACONST_NULL"}
    if kind in ("i64", "ptr"):
        v = int(value) & ((1 << 64) - 1)
        if v & (1 << 63):
            v -= 1 << 64
        return {"op": "LDC_J", "value": v}
    if kind == "f32":
        return {"op": "LDC_F", "value": float(value)}
    if kind == "f64":
        return {"op": "LDC_D", "value": float(value)}
    if isinstance(value, str):
        return {"op": "LDC_S", "value": value}
    v = int(value) & 0xFFFFFFFF
    if v & (1 << 31):
        v -= 1 << 32
    return {"op": "LDC_I", "value": v}


_CC_TO_ICMP = {
    "e": "IF_ICMPEQ", "ne": "IF_ICMPNE",
    "l": "IF_ICMPLT", "le": "IF_ICMPLE",
    "g": "IF_ICMPGT", "ge": "IF_ICMPGE",
}
_CC_TO_IF = {
    "e": "IFEQ", "ne": "IFNE",
    "l": "IFLT", "le": "IFLE",
    "g": "IFGT", "ge": "IFGE",
}


def lower_ir_to_jvm_record(fn: FunctionUnit, fn_ir: IrFunction) -> dict[str, object]:
    if fn.binding is not None:
        owner = fn.binding.java_owner
        mname = fn.binding.java_name
        desc = fn.binding.java_desc
        access = 0x0009 if fn.binding.is_static else 0x0001
    else:
        owner = str(fn.metadata.get("java_owner", "com/prism/lifted/LiftedNative"))
        mname = fn.name
        p_desc = "".join(_jvm_desc_for_ir_type(p.ir_type.kind, p.ir_type.host_desc) for p in fn_ir.params)
        r_desc = _jvm_desc_for_ir_type(fn_ir.return_type.kind, fn_ir.return_type.host_desc)
        desc = f"({p_desc}){r_desc}"
        access = 0x0009

    is_static = bool(access & 0x0008)
    next_slot = 0 if is_static else 1
    slots: dict[int, int] = {}
    local_meta: list[dict[str, object]] = []

    if not is_static:
        local_meta.append({"slot": 0, "type": f"L{owner};"})

    for p in fn_ir.params:
        slots[p.val_id] = next_slot
        local_meta.append({"slot": next_slot, "type": _jvm_desc_for_ir_type(p.ir_type.kind, p.ir_type.host_desc)})
        next_slot += _slot_width(p.ir_type.kind)

    def _alloc_slot(vid: int, kind: str) -> int:
        nonlocal next_slot
        if vid not in slots:
            slots[vid] = next_slot
            local_meta.append({"slot": next_slot, "type": _jvm_desc_for_ir_type(kind)})
            next_slot += _slot_width(kind)
        return slots[vid]

    def _alloc_temp(kind: str) -> int:
        nonlocal next_slot
        s = next_slot
        local_meta.append({"slot": s, "type": _jvm_desc_for_ir_type(kind)})
        next_slot += _slot_width(kind)
        return s

    # 为全部 PhiNode 和 EffectResult 预先分配槽位
    for blk in fn_ir.blocks.values():
        for phi in blk.phis:
            _alloc_slot(phi.val_id, phi.ir_type.kind)
        for eff in blk.effects:
            if eff.result_id is not None and eff.result_type is not None:
                _alloc_slot(eff.result_id, eff.result_type.kind)

    temp_lbl_id = 0

    def _fresh_lbl(prefix: str) -> str:
        nonlocal temp_lbl_id
        temp_lbl_id += 1
        return f"__prism_{prefix}_{temp_lbl_id}"

    def _emit_val(out: list[dict[str, object]], vid: int, target_kind: Optional[str] = None) -> None:
        node = fn_ir.values[vid]
        actual_kind = node.ir_type.kind
        if isinstance(node, ConstValue):
            out.append(_ldc_insn(node.value, target_kind or actual_kind))
            return
        if isinstance(node, (ParamValue, PhiNode, EffectResult)):
            out.append({"op": _load_op(actual_kind), "var": slots[vid]})
        elif isinstance(node, PureOp):
            op = node.op
            wide = actual_kind in ("i64", "ptr")
            if op == "add":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], actual_kind)
                out.append({"op": "LADD" if wide else "IADD"})
            elif op == "sub":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], actual_kind)
                out.append({"op": "LSUB" if wide else "ISUB"})
            elif op == "mul":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], actual_kind)
                out.append({"op": "LMUL" if wide else "IMUL"})
            elif op == "sdiv":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], actual_kind)
                out.append({"op": "LDIV" if wide else "IDIV"})
            elif op == "srem":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], actual_kind)
                out.append({"op": "LREM" if wide else "IREM"})
            elif op == "and":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], actual_kind)
                out.append({"op": "LAND" if wide else "IAND"})
            elif op == "or":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], actual_kind)
                out.append({"op": "LOR" if wide else "IOR"})
            elif op == "xor":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], actual_kind)
                out.append({"op": "LXOR" if wide else "IXOR"})
            elif op == "shl":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], "i32")
                out.append({"op": "LSHL" if wide else "ISHL"})
            elif op == "lshr":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], "i32")
                out.append({"op": "LUSHR" if wide else "IUSHR"})
            elif op == "ashr":
                _emit_val(out, node.args[0], actual_kind)
                _emit_val(out, node.args[1], "i32")
                out.append({"op": "LSHR" if wide else "ISHR"})
            elif op == "neg":
                _emit_val(out, node.args[0], actual_kind)
                out.append({"op": "LNEG" if wide else "INEG"})
            elif op == "not":
                _emit_val(out, node.args[0], actual_kind)
                out.append({"op": "LDC_J", "value": -1} if wide else {"op": "LDC_I", "value": -1})
                out.append({"op": "LXOR" if wide else "IXOR"})
            elif op == "trunc":
                src_k = fn_ir.values[node.args[0]].ir_type.kind
                _emit_val(out, node.args[0], src_k)
                if src_k in ("i64", "ptr") and actual_kind not in ("i64", "ptr"):
                    out.append({"op": "L2I"})
                if actual_kind == "i8":
                    out.append({"op": "I2B"})
                elif actual_kind == "i16":
                    out.append({"op": "I2S"})
                elif actual_kind == "i1":
                    out.append({"op": "LDC_I", "value": 1})
                    out.append({"op": "IAND"})
            elif op == "zext":
                src_k = fn_ir.values[node.args[0]].ir_type.kind
                _emit_val(out, node.args[0], src_k)
                if src_k not in ("i64", "ptr") and actual_kind in ("i64", "ptr"):
                    out.append({"op": "I2L"})
                    out.append({"op": "LDC_J", "value": 0xFFFFFFFF})
                    out.append({"op": "LAND"})
            elif op == "sext":
                src_k = fn_ir.values[node.args[0]].ir_type.kind
                _emit_val(out, node.args[0], src_k)
                if src_k not in ("i64", "ptr") and actual_kind in ("i64", "ptr"):
                    out.append({"op": "I2L"})
            elif op.startswith("cmp_"):
                t_lbl = _fresh_lbl("cmp_t")
                e_lbl = _fresh_lbl("cmp_e")
                _emit_cond_jump(out, node, t_lbl)
                out.append({"op": "ICONST_0"})
                out.append({"op": "GOTO", "target": e_lbl})
                out.append({"op": "LABEL", "label": t_lbl})
                out.append({"op": "ICONST_1"})
                out.append({"op": "LABEL", "label": e_lbl})
            elif op == "select":
                t_lbl = _fresh_lbl("sel_t")
                e_lbl = _fresh_lbl("sel_e")
                _emit_val(out, node.args[0], "i32")
                out.append({"op": "IFNE", "target": t_lbl})
                _emit_val(out, node.args[2], actual_kind)
                out.append({"op": "GOTO", "target": e_lbl})
                out.append({"op": "LABEL", "label": t_lbl})
                _emit_val(out, node.args[1], actual_kind)
                out.append({"op": "LABEL", "label": e_lbl})
            else:
                raise ValueError(f"JVM 降级暂不支持操作: {op}")

        if target_kind is not None and target_kind != actual_kind:
            if actual_kind in ("i64", "ptr") and target_kind not in ("i64", "ptr"):
                out.append({"op": "L2I"})
            elif actual_kind not in ("i64", "ptr") and target_kind in ("i64", "ptr"):
                out.append({"op": "I2L"})

    def _emit_cond_jump(out: list[dict[str, object]], cmp_node: PureOp, target_lbl: str) -> None:
        cc = cmp_node.op[4:]
        lhs_k = fn_ir.values[cmp_node.args[0]].ir_type.kind
        rhs_k = fn_ir.values[cmp_node.args[1]].ir_type.kind
        use_long = lhs_k in ("i64", "ptr") or rhs_k in ("i64", "ptr")
        if use_long:
            _emit_val(out, cmp_node.args[0], "i64")
            _emit_val(out, cmp_node.args[1], "i64")
            if cc in ("b", "be", "a", "ae"):
                out.append({"op": "INVOKESTATIC", "owner": "java/lang/Long", "name": "compareUnsigned", "desc": "(JJ)I"})
                mapped = {"b": "l", "be": "le", "a": "g", "ae": "ge"}[cc]
                out.append({"op": _CC_TO_IF[mapped], "target": target_lbl})
            else:
                out.append({"op": "LCMP"})
                out.append({"op": _CC_TO_IF[cc], "target": target_lbl})
        else:
            _emit_val(out, cmp_node.args[0], "i32")
            _emit_val(out, cmp_node.args[1], "i32")
            if cc in ("b", "be", "a", "ae"):
                out.append({"op": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "compareUnsigned", "desc": "(II)I"})
                mapped = {"b": "l", "be": "le", "a": "g", "ae": "ge"}[cc]
                out.append({"op": _CC_TO_IF[mapped], "target": target_lbl})
            else:
                out.append({"op": _CC_TO_ICMP[cc], "target": target_lbl})

    def _emit_phi_assigns(out: list[dict[str, object]], from_lbl: str, to_lbl: str) -> None:
        if to_lbl not in fn_ir.blocks:
            return
        phis = fn_ir.blocks[to_lbl].phis
        copies: list[tuple[int, int, str]] = []
        for phi in phis:
            for src_lbl, src_vid in phi.incoming:
                if src_lbl == from_lbl:
                    copies.append((phi.val_id, src_vid, phi.ir_type.kind))
                    break
        if not copies:
            return
        # 先写入临时槽避免并行拷贝相互覆盖
        tmp_slots: list[tuple[int, int, str]] = []
        for phi_vid, src_vid, kind in copies:
            tmp = _alloc_temp(kind)
            _emit_val(out, src_vid, kind)
            out.append({"op": _store_op(kind), "var": tmp})
            tmp_slots.append((phi_vid, tmp, kind))
        for phi_vid, tmp, kind in tmp_slots:
            out.append({"op": _load_op(kind), "var": tmp})
            out.append({"op": _store_op(kind), "var": slots[phi_vid]})

    ordered_labels = [fn_ir.entry_label] + sorted(l for l in fn_ir.blocks if l != fn_ir.entry_label)
    blocks_json: list[dict[str, object]] = []
    for lbl in ordered_labels:
        blk = fn_ir.blocks[lbl]
        insns: list[dict[str, object]] = []
        for eff in blk.effects:
            if eff.kind == "host_call" and isinstance(eff.target, str):
                parts = eff.target.split(".", 1)
                if len(parts) == 2 and "(" in parts[1]:
                    h_owner = parts[0]
                    sig_idx = parts[1].index("(")
                    h_name = parts[1][:sig_idx]
                    h_desc = parts[1][sig_idx:]
                    for aid in eff.args:
                        _emit_val(insns, aid)
                    insns.append({"op": "INVOKESTATIC", "owner": h_owner, "name": h_name, "desc": h_desc})
                    if eff.result_id is not None and eff.result_type is not None:
                        insns.append({"op": _store_op(eff.result_type.kind), "var": slots[eff.result_id]})
        t = blk.terminator
        if isinstance(t, Jump):
            _emit_phi_assigns(insns, lbl, t.target)
            insns.append({"op": "GOTO", "target": t.target})
        elif isinstance(t, CondBranch):
            cond_val = fn_ir.values[t.cond_id]
            t_edge = _fresh_lbl("edge_t")
            f_edge = _fresh_lbl("edge_f")
            has_t_phi = bool(fn_ir.blocks.get(t.true_target) and fn_ir.blocks[t.true_target].phis)
            has_f_phi = bool(fn_ir.blocks.get(t.false_target) and fn_ir.blocks[t.false_target].phis)
            t_dest = t_edge if has_t_phi else t.true_target
            if isinstance(cond_val, PureOp) and cond_val.op.startswith("cmp_"):
                _emit_cond_jump(insns, cond_val, t_dest)
            else:
                _emit_val(insns, t.cond_id, "i32")
                insns.append({"op": "IFNE", "target": t_dest})
            if has_f_phi:
                _emit_phi_assigns(insns, lbl, t.false_target)
            insns.append({"op": "GOTO", "target": t.false_target})
            if has_t_phi:
                insns.append({"op": "LABEL", "label": t_edge})
                _emit_phi_assigns(insns, lbl, t.true_target)
                insns.append({"op": "GOTO", "target": t.true_target})
        elif isinstance(t, Switch):
            _emit_val(insns, t.value_id, "i32")
            insns.append({
                "op": "LOOKUPSWITCH",
                "keys": [k for k, _ in t.cases],
                "targets": [lbl_c for _, lbl_c in t.cases],
                "default": t.default_target,
            })
        elif isinstance(t, Return):
            if t.value_id is None or fn_ir.return_type.kind == "void":
                insns.append({"op": "RETURN"})
            else:
                rk = fn_ir.return_type.kind
                _emit_val(insns, t.value_id, rk)
                if rk in ("i64", "ptr"):
                    insns.append({"op": "LRETURN"})
                elif rk == "f32":
                    insns.append({"op": "FRETURN"})
                elif rk == "f64":
                    insns.append({"op": "DRETURN"})
                elif rk == "host_ref":
                    insns.append({"op": "ARETURN"})
                else:
                    insns.append({"op": "IRETURN"})
        elif isinstance(t, Throw):
            _emit_val(insns, t.value_id, "host_ref")
            insns.append({"op": "ATHROW"})
        blocks_json.append({"label": lbl, "insns": insns})

    return {
        "schema": "prism.lift.v1",
        "owner": owner,
        "name": mname,
        "desc": desc,
        "access": access,
        "entryAddr": f"{fn.entry_addr:#x}",
        "strategy": fn.lifted_strategy or "unknown",
        "confidence": round(fn.confidence, 4),
        "selfCheckPassed": fn.self_check_passed,
        "selfCheckFailed": fn.self_check_failed,
        "locals": local_meta,
        "blocks": blocks_json,
        "goldenTraces": [
            {
                "args": list(tr.args),
                "returnValue": tr.return_value,
                "exception": tr.exception,
                "events": [{"kind": e.kind, "target": e.target, "args": list(e.args), "result": e.result} for e in tr.events],
            }
            for tr in fn.golden_traces
        ],
    }
