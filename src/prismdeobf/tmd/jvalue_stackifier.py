from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Callable, Mapping, Optional, Sequence

from prismdeobf.api.ir import ConstValue, IrBlock, IrFunction, ParamValue, Return, VOID, I32, I64, F32, F64
from prismdeobf.api.spi import LiftOutcome
from prismdeobf.api.model import FunctionUnit, NativeSession
from prismdeobf.runtime.jni import parse_jvm_signature
from prismdeobf.runtime.mini_jvm import d2i as _mj_d2i, d2l as _mj_d2l, f32 as _mj_f32, fdiv as _mj_fdiv, i32 as _mj_i32, i64 as _mj_i64, idiv as _mj_idiv, irem as _mj_irem

from .jni_driver import (
    TMD_CACHE_MAP_KEY,
    TMD_HELPER_KINDS_KEY,
    TMD_IMAGE_VIEW_KEY,
    TMD_NATIVE_OBF_CACHE_KEY,
)
from .native_obf import lift_native_obf_method
from .jvalue_normalizer import JValueFrame, JValueNormalizer, NormBlock, TryCatchSpec, detect_frame
from .jvalue_sym import (
    BinOp,
    CallResult,
    Cast,
    Cmp,
    Const,
    FBinOp,
    FCast,
    FCmp,
    FConst,
    Global,
    RegInit,
    Sel,
    Slot,
    SymExpr,
    SymExprLifter,
    UnOp,
    build_x64_cfg,
    classify_helpers,
    collect_lazy_calls,
)

MASK32 = 0xFFFFFFFF
MASK64 = (1 << 64) - 1


def _to_i32(val: int) -> int:
    return _mj_i32(val)


def _to_i64(val: int) -> int:
    return int(_mj_i64(val))


def _jdiv(a: int, b: int) -> int:
    return _mj_idiv(a, b)


def _jrem(a: int, b: int) -> int:
    return _mj_irem(a, b)


def _load_op_for_desc(desc: str) -> str:
    if desc == "J":
        return "LLOAD"
    if desc == "F":
        return "FLOAD"
    if desc == "D":
        return "DLOAD"
    if desc.startswith(("L", "[")):
        return "ALOAD"
    return "ILOAD"


def _store_op_for_desc(desc: str) -> str:
    if desc == "J":
        return "LSTORE"
    if desc == "F":
        return "FSTORE"
    if desc == "D":
        return "DSTORE"
    if desc.startswith(("L", "[")):
        return "ASTORE"
    return "ISTORE"


def _ret_op_for_desc(desc: str) -> str:
    if desc == "V":
        return "RETURN"
    if desc == "J":
        return "LRETURN"
    if desc == "F":
        return "FRETURN"
    if desc == "D":
        return "DRETURN"
    if desc.startswith(("L", "[")):
        return "ARETURN"
    return "IRETURN"


def _ir_type_for_desc(desc: str):
    if desc == "J":
        return I64
    if desc == "F":
        return F32
    if desc == "D":
        return F64
    if desc == "V":
        return VOID
    return I32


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


class JValueStackifier:
    """将 NormBlock 与 TryCatchSpec 转换为 prism.lift.v1 JVM 指令块。"""

    def __init__(self, frame: JValueFrame, cache_map: Optional[Mapping[int, dict[str, object]]] = None) -> None:
        self.frame = frame
        self.cache_map = dict(cache_map or {})
        self._next_local = frame.nlocals
        self._slot_to_local: dict[int, int] = {}
        self._call_to_local: dict[int, int] = {}
        self._lbl_seq = 0

    def _fresh_lbl(self, prefix: str) -> str:
        self._lbl_seq += 1
        return f"__jvs_{prefix}_{self._lbl_seq}"

    def _local_for_slot(self, off: int, desc: str = "I") -> int:
        if off not in self._slot_to_local:
            self._slot_to_local[off] = self._next_local
            self._next_local += 2 if desc in ("J", "D") else 1
        return self._slot_to_local[off]

    def _local_for_call(self, call_id: int, desc: str = "I") -> int:
        if call_id not in self._call_to_local:
            self._call_to_local[call_id] = self._next_local
            self._next_local += 2 if desc in ("J", "D") else 1
        return self._call_to_local[call_id]

    def _emit_expr(self, out: list[dict[str, object]], expr: SymExpr, target_desc: str = "I") -> None:
        if isinstance(expr, Const):
            if target_desc == "J":
                out.append({"op": "LDC_J", "value": _to_i64(expr.value)})
            elif target_desc.startswith(("L", "[")):
                if expr.value == 0:
                    out.append({"op": "ACONST_NULL"})
                else:
                    out.append({"op": "LDC_I", "value": _to_i32(expr.value)})
            else:
                out.append({"op": "LDC_I", "value": _to_i32(expr.value)})
            return
        if isinstance(expr, FConst):
            out.append({"op": "LDC_F" if target_desc == "F" else "LDC_D", "value": float(expr.value)})
            return
        if isinstance(expr, Global):
            meta = self.cache_map.get(expr.addr)
            if meta and meta.get("kind") == "string":
                out.append({"op": "LDC_S", "value": str(meta.get("name", ""))})
                return
            if meta and meta.get("kind") == "class":
                out.append({"op": "LDC_CLASS", "desc": str(meta.get("owner", "java/lang/Object"))})
                return
            out.append({"op": "LDC_I", "value": 0})
            return
        if isinstance(expr, RegInit):
            loc = self.frame.param_regs.get(expr.reg, 0)
            out.append({"op": _load_op_for_desc(target_desc), "var": loc})
            return
        if isinstance(expr, Slot):
            loc = self._local_for_slot(expr.offset, target_desc)
            out.append({"op": _load_op_for_desc(target_desc), "var": loc})
            return
        if isinstance(expr, CallResult):
            loc = self._call_to_local.get(expr.call_id)
            if loc is None:
                loc = self._local_for_call(expr.call_id, target_desc)
            out.append({"op": _load_op_for_desc(target_desc), "var": loc})
            return
        if isinstance(expr, Cast):
            self._emit_expr(out, expr.operand, "J" if target_desc == "J" else "I")
            if expr.kind == "trunc" and expr.bits == 8:
                out.append({"op": "I2B"})
            elif expr.kind == "trunc" and expr.bits == 16:
                out.append({"op": "I2S"})
            return
        if isinstance(expr, FCast):
            src_d = {"i2f": "I", "i2d": "I", "f2i": "F", "d2i": "D", "f2d": "F", "d2f": "D"}[expr.kind]
            self._emit_expr(out, expr.operand, src_d)
            out.append({"op": expr.kind.upper()})
            return
        if isinstance(expr, UnOp):
            wide = target_desc == "J"
            self._emit_expr(out, expr.operand, target_desc)
            if expr.op == "neg":
                out.append({"op": "LNEG" if wide else "INEG"})
            elif expr.op == "not":
                out.append({"op": "LDC_J", "value": -1} if wide else {"op": "LDC_I", "value": -1})
                out.append({"op": "LXOR" if wide else "IXOR"})
            return
        if isinstance(expr, BinOp):
            wide = target_desc == "J" or expr.bits == 64
            op_desc = "J" if wide else "I"
            self._emit_expr(out, expr.lhs, op_desc)
            self._emit_expr(out, expr.rhs, "I" if expr.op in ("shl", "lshr", "ashr") else op_desc)
            jmap = {
                "add": "LADD" if wide else "IADD",
                "sub": "LSUB" if wide else "ISUB",
                "mul": "LMUL" if wide else "IMUL",
                "sdiv": "LDIV" if wide else "IDIV",
                "srem": "LREM" if wide else "IREM",
                "and": "LAND" if wide else "IAND",
                "or": "LOR" if wide else "IOR",
                "xor": "LXOR" if wide else "IXOR",
                "shl": "LSHL" if wide else "ISHL",
                "lshr": "LUSHR" if wide else "IUSHR",
                "ashr": "LSHR" if wide else "ISHR",
            }
            out.append({"op": jmap.get(expr.op, "IADD")})
            if wide and target_desc != "J":
                out.append({"op": "L2I"})
            elif not wide and target_desc == "J":
                out.append({"op": "I2L"})
            return
        if isinstance(expr, FBinOp):
            fd = "F" if expr.bits == 32 else "D"
            self._emit_expr(out, expr.lhs, fd)
            self._emit_expr(out, expr.rhs, fd)
            out.append({"op": f"{fd}{expr.op.upper()}"})
            return
        if isinstance(expr, Cmp):
            t_lbl = self._fresh_lbl("ct")
            e_lbl = self._fresh_lbl("ce")
            self._emit_cond_jump(out, expr, t_lbl)
            out.append({"op": "ICONST_0"})
            out.append({"op": "GOTO", "target": e_lbl})
            out.append({"op": "LABEL", "label": t_lbl})
            out.append({"op": "ICONST_1"})
            out.append({"op": "LABEL", "label": e_lbl})
            return
        if isinstance(expr, Sel):
            t_lbl = self._fresh_lbl("st")
            e_lbl = self._fresh_lbl("se")
            if isinstance(expr.cond, Cmp):
                self._emit_cond_jump(out, expr.cond, t_lbl)
            else:
                self._emit_expr(out, expr.cond, "I")
                out.append({"op": "IFNE", "target": t_lbl})
            self._emit_expr(out, expr.else_expr, target_desc)
            out.append({"op": "GOTO", "target": e_lbl})
            out.append({"op": "LABEL", "label": t_lbl})
            self._emit_expr(out, expr.then_expr, target_desc)
            out.append({"op": "LABEL", "label": e_lbl})
            return
        out.append({"op": "ACONST_NULL" if target_desc.startswith(("L", "[")) else "ICONST_0"})

    def _emit_cond_jump(self, out: list[dict[str, object]], cond: SymExpr, target_lbl: str) -> None:
        if isinstance(cond, Cmp):
            wide = cond.bits == 64 and not (isinstance(cond.rhs, Const) and _to_i32(cond.rhs.value) == cond.rhs.value)
            if wide:
                self._emit_expr(out, cond.lhs, "J")
                self._emit_expr(out, cond.rhs, "J")
                if cond.cc in ("b", "be", "a", "ae"):
                    out.append({"op": "INVOKESTATIC", "owner": "java/lang/Long", "name": "compareUnsigned", "desc": "(JJ)I"})
                    out.append({"op": _CC_TO_IF[{"b": "l", "be": "le", "a": "g", "ae": "ge"}[cond.cc]], "target": target_lbl})
                else:
                    out.append({"op": "LCMP"})
                    out.append({"op": _CC_TO_IF.get(cond.cc, "IFNE"), "target": target_lbl})
            else:
                self._emit_expr(out, cond.lhs, "I")
                self._emit_expr(out, cond.rhs, "I")
                if cond.cc in ("b", "be", "a", "ae"):
                    out.append({"op": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "compareUnsigned", "desc": "(II)I"})
                    out.append({"op": _CC_TO_IF[{"b": "l", "be": "le", "a": "g", "ae": "ge"}[cond.cc]], "target": target_lbl})
                else:
                    out.append({"op": _CC_TO_ICMP.get(cond.cc, "IF_ICMPNE"), "target": target_lbl})
        elif isinstance(cond, FCmp):
            fd = "F" if cond.bits == 32 else "D"
            self._emit_expr(out, cond.lhs, fd)
            self._emit_expr(out, cond.rhs, fd)
            out.append({"op": f"{fd}CMPL"})
            out.append({"op": _CC_TO_IF.get(cond.cc, "IFNE"), "target": target_lbl})
        else:
            self._emit_expr(out, cond, "I")
            out.append({"op": "IFNE", "target": target_lbl})

    def stackify(
        self,
        norm_blocks: Sequence[NormBlock],
        tries: Sequence[TryCatchSpec],
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        blocks_out: list[dict[str, object]] = []
        for nb in norm_blocks:
            insns: list[dict[str, object]] = []
            for act in nb.actions:
                p = act.payload
                if act.kind == "const_str":
                    cid = int(p["call_id"])  # type: ignore[arg-type]
                    insns.append({"op": "LDC_S", "value": str(p["value"])})
                    insns.append({"op": "ASTORE", "var": self._local_for_call(cid, "Ljava/lang/String;")})
                elif act.kind == "new":
                    cid = int(p["call_id"])  # type: ignore[arg-type]
                    owner = str(p["owner"])
                    insns.append({"op": "NEW", "owner": owner})
                    insns.append({"op": "ASTORE", "var": self._local_for_call(cid, f"L{owner};")})
                elif act.kind == "get_field":
                    cid = int(p["call_id"])  # type: ignore[arg-type]
                    fdesc = str(p["desc"])
                    op = "GETSTATIC" if p["kind"] == "getstatic" else "GETFIELD"
                    if op == "GETFIELD":
                        insns.append({"op": "ALOAD", "var": 0})
                    insns.append({"op": op, "owner": str(p["owner"]), "name": str(p["name"]), "desc": fdesc})
                    insns.append({"op": _store_op_for_desc(fdesc), "var": self._local_for_call(cid, fdesc)})
                elif act.kind == "put_field":
                    fdesc = str(p["desc"])
                    op = "PUTSTATIC" if p["kind"] == "putstatic" else "PUTFIELD"
                    if op == "PUTFIELD":
                        insns.append({"op": "ALOAD", "var": 0})
                    self._emit_expr(insns, p["val"], fdesc)  # type: ignore[arg-type]
                    insns.append({"op": op, "owner": str(p["owner"]), "name": str(p["name"]), "desc": fdesc})
                elif act.kind == "call":
                    cid = int(p["call_id"])  # type: ignore[arg-type]
                    desc = str(p["desc"])
                    params, rdesc = parse_jvm_signature(desc)
                    raw_args: list[SymExpr] = list(p["args"])  # type: ignore[arg-type]
                    for pd, ae in zip(params, raw_args):
                        self._emit_expr(insns, ae, pd)
                    insns.append({
                        "op": str(p["invoke_op"]),
                        "owner": str(p["owner"]),
                        "name": str(p["name"]),
                        "desc": desc,
                    })
                    if rdesc != "V":
                        insns.append({"op": _store_op_for_desc(rdesc), "var": self._local_for_call(cid, rdesc)})
                elif act.kind == "arraylength":
                    cid = int(p["call_id"])  # type: ignore[arg-type]
                    self._emit_expr(insns, p["array"], "[Ljava/lang/Object;")  # type: ignore[arg-type]
                    insns.append({"op": "ARRAYLENGTH"})
                    insns.append({"op": "ISTORE", "var": self._local_for_call(cid, "I")})
                elif act.kind == "slot_store":
                    off = int(p["offset"])  # type: ignore[arg-type]
                    sdesc = str(p["desc"])
                    self._emit_expr(insns, p["expr"], sdesc)  # type: ignore[arg-type]
                    insns.append({"op": _store_op_for_desc(sdesc), "var": self._local_for_slot(off, sdesc)})

            term = nb.terminator
            tkind = str(term.get("kind", "ret"))
            if tkind == "jump":
                insns.append({"op": "GOTO", "target": str(term["target"])})
            elif tkind == "branch":
                self._emit_cond_jump(insns, term["cond"], str(term["true_target"]))  # type: ignore[arg-type]
                insns.append({"op": "GOTO", "target": str(term["false_target"])})
            else:
                rdesc = str(term.get("desc", self.frame.ret_desc))
                rexpr = term.get("expr")
                if rdesc == "V" or rexpr is None:
                    if rdesc == "V":
                        insns.append({"op": "RETURN"})
                    else:
                        insns.append({"op": "ACONST_NULL" if rdesc.startswith(("L", "[")) else ("LDC_J" if rdesc == "J" else "ICONST_0"), **({"value": 0} if rdesc == "J" else {})})
                        insns.append({"op": _ret_op_for_desc(rdesc)})
                else:
                    self._emit_expr(insns, rexpr, rdesc)  # type: ignore[arg-type]
                    insns.append({"op": _ret_op_for_desc(rdesc)})
            blocks_out.append({"label": nb.label, "insns": insns})

        tries_out = [
            {
                "start": tc.start_label,
                "end": tc.end_label,
                "handler": tc.handler_label,
                "type": tc.catch_type,
            }
            for tc in tries
        ]
        return blocks_out, tries_out


def _fold_pair_i(op: str, a: int, b: int) -> Optional[int]:
    if op == "IADD":
        return _to_i32(a + b)
    if op == "ISUB":
        return _to_i32(a - b)
    if op == "IMUL":
        return _to_i32(a * b)
    if op == "IDIV" and b != 0:
        return _to_i32(_jdiv(a, b))
    if op == "IREM" and b != 0:
        return _to_i32(_jrem(a, b))
    if op == "IAND":
        return _to_i32(a & b)
    if op == "IOR":
        return _to_i32(a | b)
    if op == "IXOR":
        return _to_i32(a ^ b)
    if op == "ISHL":
        return _to_i32(a << (b & 0x1F))
    if op == "ISHR":
        return _to_i32(a >> (b & 0x1F))
    if op == "IUSHR":
        return _to_i32((a & MASK32) >> (b & 0x1F))
    return None


def _fold_pair_j(op: str, a: int, b: int) -> Optional[int]:
    if op == "LADD":
        return _to_i64(a + b)
    if op == "LSUB":
        return _to_i64(a - b)
    if op == "LMUL":
        return _to_i64(a * b)
    if op == "LDIV" and b != 0:
        return _to_i64(_jdiv(a, b))
    if op == "LREM" and b != 0:
        return _to_i64(_jrem(a, b))
    if op == "LAND":
        return _to_i64(a & b)
    if op == "LOR":
        return _to_i64(a | b)
    if op == "LXOR":
        return _to_i64(a ^ b)
    return None


def fold_jvm_peephole(
    blocks: Sequence[dict[str, object]],
    try_catches: Sequence[dict[str, object]] = (),
) -> tuple[list[dict[str, object]], list[dict[str, object]], int]:
    """JVM 指令窥孔常量对折叠，同时保持 try-catch 标签范围合法。"""
    folds = 0
    new_blocks: list[dict[str, object]] = []
    valid_labels = {str(b["label"]) for b in blocks}
    for idx, blk in enumerate(blocks):
        next_lbl = str(blocks[idx + 1]["label"]) if idx + 1 < len(blocks) else None
        raw_insns = list(blk["insns"])  # type: ignore[arg-type]
        out: list[dict[str, object]] = []
        changed = True
        cur = raw_insns
        while changed:
            changed = False
            out = []
            i = 0
            while i < len(cur):
                if i + 2 < len(cur):
                    a, b, c = cur[i], cur[i + 1], cur[i + 2]
                    if a["op"] == "LDC_I" and b["op"] == "LDC_I":
                        folded = _fold_pair_i(str(c["op"]), int(a["value"]), int(b["value"]))  # type: ignore[arg-type]
                        if folded is not None:
                            out.append({"op": "LDC_I", "value": folded})
                            i += 3
                            folds += 1
                            changed = True
                            continue
                    if a["op"] == "LDC_J" and b["op"] == "LDC_J":
                        folded = _fold_pair_j(str(c["op"]), int(a["value"]), int(b["value"]))  # type: ignore[arg-type]
                        if folded is not None:
                            out.append({"op": "LDC_J", "value": folded})
                            i += 3
                            folds += 1
                            changed = True
                            continue
                if i + 1 < len(cur):
                    a, b = cur[i], cur[i + 1]
                    if a["op"] == "LDC_I" and b["op"] == "INEG":
                        out.append({"op": "LDC_I", "value": _to_i32(-int(a["value"]))})  # type: ignore[arg-type]
                        i += 2
                        folds += 1
                        changed = True
                        continue
                    if a["op"] == "LDC_J" and b["op"] == "LNEG":
                        out.append({"op": "LDC_J", "value": _to_i64(-int(a["value"]))})  # type: ignore[arg-type]
                        i += 2
                        folds += 1
                        changed = True
                        continue
                out.append(cur[i])
                i += 1
            cur = out
        # 消除直接落入下一块的冗余 GOTO
        if out and out[-1]["op"] == "GOTO" and next_lbl is not None and out[-1].get("target") == next_lbl:
            out.pop()
            folds += 1
        new_blocks.append({"label": blk["label"], "insns": out})

    lbl_order = {str(b["label"]): pos for pos, b in enumerate(new_blocks)}
    remapped_tries: list[dict[str, object]] = []
    for tc in try_catches:
        s, e, h = str(tc["start"]), str(tc["end"]), str(tc["handler"])
        if s in valid_labels and e in valid_labels and h in valid_labels and lbl_order[s] < lbl_order[e]:
            remapped_tries.append({"start": s, "end": e, "handler": h, "type": tc.get("type")})
    return new_blocks, remapped_tries, folds


class MiniJvmReplayVerifier:
    """轻量级纯 Python JVM 栈机解释器，用于验证提升后的 blocks + tryCatches。"""

    def __init__(self, java_stubs: Optional[Mapping[tuple[str, str, str], Callable[[list[object]], object]]] = None) -> None:
        self.java_stubs = dict(java_stubs or {})

    def execute(
        self,
        blocks: Sequence[dict[str, object]],
        try_catches: Sequence[dict[str, object]],
        args: Sequence[object],
        *,
        is_static: bool = True,
        desc: str = "()I",
        max_steps: int = 50_000,
    ) -> tuple[object, Optional[str]]:
        flat: list[dict[str, object]] = []
        label_pc: dict[str, int] = {}
        for blk in blocks:
            label_pc[str(blk["label"])] = len(flat)
            for ins in blk["insns"]:  # type: ignore[attr-defined]
                if ins["op"] == "LABEL":
                    label_pc[str(ins["label"])] = len(flat)
                else:
                    flat.append(dict(ins))

        handlers: list[tuple[int, int, int, Optional[str]]] = []
        for tc in try_catches:
            s = label_pc.get(str(tc["start"]), -1)
            e = label_pc.get(str(tc["end"]), -1)
            h = label_pc.get(str(tc["handler"]), -1)
            if 0 <= s < e and h >= 0:
                handlers.append((s, e, h, str(tc["type"]) if tc.get("type") else None))

        params, _ = parse_jvm_signature(desc)
        locals_map: dict[int, object] = {}
        slot = 0 if is_static else 1
        for pdesc, aval in zip(params, args):
            locals_map[slot] = aval
            slot += 2 if pdesc in ("J", "D") else 1

        stack: list[object] = []
        pc = 0

        def _dispatch_exc(exc_type: str, exc_obj: object) -> bool:
            nonlocal pc
            for s, e, h, ctype in handlers:
                if s <= pc < e and (ctype is None or ctype == exc_type or ctype == "java/lang/Throwable" or ctype == "java/lang/Exception"):
                    stack.clear()
                    stack.append(exc_obj)
                    pc = h
                    return True
            return False

        for _ in range(max_steps):
            if pc < 0 or pc >= len(flat):
                return None, None
            ins = flat[pc]
            op = str(ins["op"])
            try:
                if op == "ACONST_NULL":
                    stack.append(None)
                elif op == "ICONST_0":
                    stack.append(0)
                elif op == "ICONST_1":
                    stack.append(1)
                elif op in ("LDC_I", "LDC_J", "LDC_F", "LDC_D", "LDC_S"):
                    stack.append(ins["value"])
                elif op == "LDC_F_BITS":
                    bits = int(ins["value"]) & MASK32  # type: ignore[arg-type]
                    stack.append(float(_mj_f32(struct.unpack("<f", struct.pack("<I", bits))[0])))
                elif op == "LDC_D_BITS":
                    bits = int(ins["value"]) & MASK64  # type: ignore[arg-type]
                    stack.append(struct.unpack("<d", struct.pack("<Q", bits))[0])
                elif op == "LDC_CLASS":
                    stack.append(str(ins.get("desc", "java/lang/Object")))
                elif op in ("ILOAD", "LLOAD", "FLOAD", "DLOAD", "ALOAD"):
                    stack.append(locals_map.get(int(ins["var"]), 0))  # type: ignore[arg-type]
                elif op in ("ISTORE", "LSTORE", "FSTORE", "DSTORE", "ASTORE"):
                    locals_map[int(ins["var"])] = stack.pop()  # type: ignore[arg-type]
                elif op == "IINC":
                    v_idx = int(ins["var"])  # type: ignore[arg-type]
                    locals_map[v_idx] = _to_i32(int(locals_map.get(v_idx, 0)) + int(ins["incr"]))  # type: ignore[arg-type]
                elif op == "DUP":
                    stack.append(stack[-1])
                elif op == "DUP2":
                    if len(stack) >= 2 and not isinstance(stack[-1], float):
                        stack.extend([stack[-2], stack[-1]])
                    else:
                        stack.append(stack[-1])
                elif op == "SWAP":
                    stack[-1], stack[-2] = stack[-2], stack[-1]
                elif op in ("POP", "POP2"):
                    stack.pop()
                elif op in ("FADD", "FSUB", "FMUL", "FDIV", "FREM", "DADD", "DSUB", "DMUL", "DDIV", "DREM"):
                    b = float(stack.pop())  # type: ignore[arg-type]
                    a = float(stack.pop())  # type: ignore[arg-type]
                    is_f = op.startswith("F")
                    if op.endswith("ADD"):
                        rv = a + b
                    elif op.endswith("SUB"):
                        rv = a - b
                    elif op.endswith("MUL"):
                        rv = a * b
                    elif op.endswith("DIV"):
                        rv = _mj_fdiv(a, b)
                    else:
                        rv = math.fmod(a, b) if b != 0.0 else math.nan
                    stack.append(float(_mj_f32(rv)) if is_f else rv)
                elif op in ("FNEG", "DNEG"):
                    rv = -float(stack.pop())  # type: ignore[arg-type]
                    stack.append(float(_mj_f32(rv)) if op == "FNEG" else rv)
                elif op in ("I2F", "L2F"):
                    stack.append(float(_mj_f32(float(int(stack.pop())))))  # type: ignore[arg-type]
                elif op in ("I2D", "L2D", "F2D"):
                    stack.append(float(stack.pop()))  # type: ignore[arg-type]
                elif op == "D2F":
                    stack.append(float(_mj_f32(float(stack.pop()))))  # type: ignore[arg-type]
                elif op in ("F2I", "D2I"):
                    stack.append(_mj_d2i(float(stack.pop())))  # type: ignore[arg-type]
                elif op in ("F2L", "D2L"):
                    stack.append(int(_mj_d2l(float(stack.pop()))))  # type: ignore[arg-type]
                elif op in ("FCMPL", "FCMPG", "DCMPL", "DCMPG"):
                    b = float(stack.pop())  # type: ignore[arg-type]
                    a = float(stack.pop())  # type: ignore[arg-type]
                    if math.isnan(a) or math.isnan(b):
                        stack.append(1 if op.endswith("G") else -1)
                    else:
                        stack.append(-1 if a < b else (1 if a > b else 0))
                elif op == "I2C":
                    stack.append(int(stack.pop()) & 0xFFFF)  # type: ignore[arg-type]
                elif op in ("NEWARRAY", "ANEWARRAY"):
                    length = max(0, int(stack.pop()))  # type: ignore[arg-type]
                    stack.append([0 if op == "NEWARRAY" else None] * length)
                elif op == "ARRAYLENGTH":
                    arr = stack.pop()
                    stack.append(len(arr) if isinstance(arr, list) else 0)
                elif op in ("IALOAD", "LALOAD", "FALOAD", "DALOAD", "AALOAD", "BALOAD", "CALOAD", "SALOAD"):
                    idx = int(stack.pop())  # type: ignore[arg-type]
                    arr = stack.pop()
                    stack.append(arr[idx] if isinstance(arr, list) else 0)
                elif op in ("IASTORE", "LASTORE", "FASTORE", "DASTORE", "AASTORE", "BASTORE", "CASTORE", "SASTORE"):
                    val = stack.pop()
                    idx = int(stack.pop())  # type: ignore[arg-type]
                    arr = stack.pop()
                    if isinstance(arr, list):
                        arr[idx] = val
                elif op in ("IFNULL", "IFNONNULL"):
                    a = stack.pop()
                    take = (a is None) if op == "IFNULL" else (a is not None)
                    if take:
                        pc = label_pc[str(ins["target"])]
                        continue
                elif op in ("IF_ACMPEQ", "IF_ACMPNE"):
                    b, a = stack.pop(), stack.pop()
                    take = (a is b) if op == "IF_ACMPEQ" else (a is not b)
                    if take:
                        pc = label_pc[str(ins["target"])]
                        continue
                elif op in ("IADD", "ISUB", "IMUL", "IDIV", "IREM", "IAND", "IOR", "IXOR", "ISHL", "ISHR", "IUSHR"):
                    b = int(stack.pop())  # type: ignore[arg-type]
                    a = int(stack.pop())  # type: ignore[arg-type]
                    if op in ("IDIV", "IREM") and b == 0:
                        if _dispatch_exc("java/lang/ArithmeticException", "ArithmeticException"):
                            continue
                        return None, "java/lang/ArithmeticException"
                    res = _fold_pair_i(op, a, b)
                    stack.append(res if res is not None else 0)
                elif op in ("LADD", "LSUB", "LMUL", "LDIV", "LREM", "LAND", "LOR", "LXOR"):
                    b = int(stack.pop())  # type: ignore[arg-type]
                    a = int(stack.pop())  # type: ignore[arg-type]
                    res = _fold_pair_j(op, a, b)
                    stack.append(res if res is not None else 0)
                elif op == "INEG":
                    stack.append(_to_i32(-int(stack.pop())))  # type: ignore[arg-type]
                elif op == "LNEG":
                    stack.append(_to_i64(-int(stack.pop())))  # type: ignore[arg-type]
                elif op == "I2L":
                    stack.append(_to_i64(int(stack.pop())))  # type: ignore[arg-type]
                elif op == "L2I":
                    stack.append(_to_i32(int(stack.pop())))  # type: ignore[arg-type]
                elif op == "I2B":
                    v = int(stack.pop()) & 0xFF  # type: ignore[arg-type]
                    stack.append(v - 256 if v >= 128 else v)
                elif op == "I2S":
                    v = int(stack.pop()) & 0xFFFF  # type: ignore[arg-type]
                    stack.append(v - 65536 if v >= 32768 else v)
                elif op == "LCMP":
                    b, a = int(stack.pop()), int(stack.pop())  # type: ignore[arg-type]
                    stack.append(-1 if a < b else (1 if a > b else 0))
                elif op == "GOTO":
                    pc = label_pc[str(ins["target"])]
                    continue
                elif op in ("IFEQ", "IFNE", "IFLT", "IFLE", "IFGT", "IFGE"):
                    a = int(stack.pop())  # type: ignore[arg-type]
                    take = {"IFEQ": a == 0, "IFNE": a != 0, "IFLT": a < 0, "IFLE": a <= 0, "IFGT": a > 0, "IFGE": a >= 0}[op]
                    if take:
                        pc = label_pc[str(ins["target"])]
                        continue
                elif op in ("IF_ICMPEQ", "IF_ICMPNE", "IF_ICMPLT", "IF_ICMPLE", "IF_ICMPGT", "IF_ICMPGE"):
                    b, a = int(stack.pop()), int(stack.pop())  # type: ignore[arg-type]
                    take = {
                        "IF_ICMPEQ": a == b, "IF_ICMPNE": a != b,
                        "IF_ICMPLT": a < b, "IF_ICMPLE": a <= b,
                        "IF_ICMPGT": a > b, "IF_ICMPGE": a >= b,
                    }[op]
                    if take:
                        pc = label_pc[str(ins["target"])]
                        continue
                elif op in ("INVOKESTATIC", "INVOKEVIRTUAL", "INVOKESPECIAL", "INVOKEINTERFACE"):
                    owner, name, mdesc = str(ins["owner"]), str(ins["name"]), str(ins["desc"])
                    mparams, mrdesc = parse_jvm_signature(mdesc)
                    cargs = [stack.pop() for _ in range(len(mparams))][::-1]
                    if op != "INVOKESTATIC":
                        stack.pop()
                    stub = self.java_stubs.get((owner, name, mdesc))
                    if stub is None and (owner, name, mdesc) == ("java/lang/Integer", "parseInt", "(Ljava/lang/String;)I"):
                        try:
                            val = int(str(cargs[0]))
                        except Exception:
                            if _dispatch_exc("java/lang/NumberFormatException", "NumberFormatException"):
                                continue
                            return None, "java/lang/NumberFormatException"
                    else:
                        val = stub(cargs) if stub is not None else 0
                    if mrdesc != "V":
                        stack.append(val)
                elif op == "ATHROW":
                    exc_obj = stack.pop()
                    exc_name = str(exc_obj)
                    if _dispatch_exc(exc_name, exc_obj):
                        continue
                    return None, exc_name
                elif op == "RETURN":
                    return None, None
                elif op in ("IRETURN", "LRETURN", "FRETURN", "DRETURN", "ARETURN"):
                    return stack.pop(), None
                else:
                    return None, f"unsupported:{op}"
            except Exception as exc:
                if _dispatch_exc(type(exc).__name__, exc):
                    continue
                return None, f"{type(exc).__name__}: {exc}"
            pc += 1
        return None, "step_limit"


class NativeObfJValueLifter:
    strategy_id = "tmd-jvalue-stackify"

    def score_suitability(self, session: NativeSession, fn: FunctionUnit) -> float:
        img_view = session.get_ext(TMD_IMAGE_VIEW_KEY)
        obf_kinds = session.get_ext(TMD_HELPER_KINDS_KEY)
        obf_cache = session.get_ext(TMD_NATIVE_OBF_CACHE_KEY)
        if img_view is not None and obf_kinds is not None and obf_cache is not None and fn.binding is not None:
            rva = fn.entry_addr - session.image.image_base
            if rva in img_view.funcs:  # type: ignore[attr-defined]
                return 0.98
        if fn.metadata.get("native_obf"):
            return 0.95
        if not session.emulator.memory.is_mapped(fn.entry_addr, 16):
            return 0.0
        mem = session.emulator.memory
        cfg = build_x64_cfg(lambda va, sz: mem.read(va, sz) if mem.is_mapped(va, min(sz, 1)) else b"", fn.entry_addr, max_insns=128, max_blocks=8)
        entry_blk = cfg.get(fn.entry_addr)
        if entry_blk is None:
            return 0.0
        has_call = any(getattr(ins, "mnemonic", "") == "call" for blk in cfg.values() for ins in blk.insns)
        has_zero_init = sum(
            1
            for ins in entry_blk.insns
            if getattr(ins, "mnemonic", "") == "mov"
            and len(ins.operands) == 2
            and ins.operands[0].type == 3
            and ins.operands[1].type == 2
            and int(ins.operands[1].imm) == 0
        ) >= 2
        cache_map = session.get_ext(TMD_CACHE_MAP_KEY)
        if has_call and has_zero_init:
            return 0.92
        if has_call and cache_map:
            return 0.85
        return 0.10

    def lift(self, session: NativeSession, fn: FunctionUnit, config: Mapping[str, object]) -> LiftOutcome:
        # 优先使用已由 TmdJniPhasePass 构建的完整 native-obfuscator 三段引擎（sym->normalize->stackify）
        img_view = session.get_ext(TMD_IMAGE_VIEW_KEY)
        obf_kinds = session.get_ext(TMD_HELPER_KINDS_KEY)
        obf_cache = session.get_ext(TMD_NATIVE_OBF_CACHE_KEY)
        if img_view is not None and obf_kinds is not None and obf_cache is not None and fn.binding is not None:
            rva = fn.entry_addr - session.image.image_base
            if rva in img_view.funcs:  # type: ignore[attr-defined]
                jar_idx = getattr(session.emulator.host_abi, "_jar_index", None)
                is_itf_fn = jar_idx.is_interface if (jar_idx is not None and hasattr(jar_idx, "is_interface")) else None
                try:
                    blocks_json, tries_json, errors, meta = lift_native_obf_method(
                        img_view,  # type: ignore[arg-type]
                        obf_kinds,
                        obf_cache,
                        cls_name=fn.binding.java_owner,
                        method_name=fn.binding.java_name,
                        desc=fn.binding.java_desc,
                        is_static=fn.binding.is_static,
                        rva=rva,
                        is_interface_fn=is_itf_fn,
                        pool_owner=str(fn.metadata["pool_owner"]) if fn.metadata.get("pool_owner") else None,
                        internal_helper_prefixes=tuple(fn.metadata.get("internal_helper_prefixes", ())),  # type: ignore[arg-type]
                    )
                except Exception as exc:
                    return LiftOutcome(False, self.strategy_id, reason=f"native_obf 提升异常: {exc}")
                passed = 0
                failed = 0
                diags = [f"{a:#x}: {e}" for a, e in errors[:5]]
                if fn.golden_traces and not errors:
                    stubs = config.get("java_stubs")
                    verifier = MiniJvmReplayVerifier(stubs if isinstance(stubs, Mapping) else None)
                    for tr in fn.golden_traces:
                        actual, exc = verifier.execute(blocks_json, tries_json, tr.args, is_static=fn.binding.is_static, desc=fn.binding.java_desc)
                        if actual == tr.return_value and ((exc is None) == (tr.exception is None)):
                            passed += 1
                        else:
                            failed += 1
                            diags.append(f"replay mismatch args={tr.args}: expected={tr.return_value}/{tr.exception} actual={actual}/{exc}")
                fn.metadata["lifted_jvm"] = {
                    "strategy": self.strategy_id,
                    "blocks": blocks_json,
                    "tryCatches": tries_json,
                    "errors": [[a, str(e)] for a, e in errors],
                    "frame": meta,
                    "replayPassed": passed,
                    "replayFailed": failed,
                }
                p_types = parse_jvm_signature(fn.binding.java_desc)[0]
                ret_ir_type = _ir_type_for_desc(str(meta["retDesc"]))
                ir_fn = IrFunction(
                    name=fn.name,
                    params=[],
                    return_type=ret_ir_type,
                    entry_label="entry",
                    metadata={"delegated_jvm": True, "strategy": self.strategy_id},
                )
                for idx, pd in enumerate(p_types):
                    p_val = ParamValue(ir_fn.alloc_val_id(), _ir_type_for_desc(pd), idx, f"arg{idx}")
                    ir_fn.params.append(p_val)
                    ir_fn.values[p_val.val_id] = p_val
                if ret_ir_type == VOID:
                    ir_fn.blocks["entry"] = IrBlock("entry", terminator=Return(None))
                else:
                    def_val = ConstValue(ir_fn.alloc_val_id(), ret_ir_type, 0.0 if ret_ir_type in (F32, F64) else 0)
                    ir_fn.values[def_val.val_id] = def_val
                    ir_fn.blocks["entry"] = IrBlock("entry", terminator=Return(def_val.val_id))
                succeeded = (not errors) and (failed == 0)
                ok_conf = 0.95 if succeeded else 0.55
                return LiftOutcome(
                    succeeded=succeeded,
                    strategy_id=self.strategy_id,
                    ir_function=ir_fn,
                    confidence=ok_conf,
                    self_check_passed=passed,
                    self_check_failed=failed,
                    reason=f"native_obf 提升完成: blocks={len(blocks_json)}, tries={len(tries_json)}, errors={len(errors)}, replay_failed={failed}",
                    diagnostics=tuple(diags),
                )

        mem = session.emulator.memory
        if not mem.is_mapped(fn.entry_addr, 8):
            return LiftOutcome(False, self.strategy_id, reason="入口地址未映射")

        def _reader(va: int, sz: int) -> bytes:
            return mem.read_mapped_chunk(va, sz)

        cfg = build_x64_cfg(_reader, fn.entry_addr)
        if not cfg:
            return LiftOutcome(False, self.strategy_id, reason="无法反汇编函数 CFG")

        # 收集所有直接 call 目标并自动分类 helper
        helper_addrs: list[int] = []
        for blk in cfg.values():
            for ins in blk.insns:
                if ins.mnemonic == "call" and ins.operands and ins.operands[0].type == 2:
                    helper_addrs.append(int(ins.operands[0].imm))

        helper_map = classify_helpers(_reader, helper_addrs)
        base_cache: dict[int, dict[str, object]] = {}
        ext_cache = session.get_ext(TMD_CACHE_MAP_KEY)
        if ext_cache:
            base_cache.update(ext_cache)
        if isinstance(config.get("cache_map"), Mapping):
            base_cache.update(config["cache_map"])  # type: ignore[arg-type]
        cache_map = collect_lazy_calls(_reader, helper_map, base_cache)

        entry_blk = cfg[fn.entry_addr]
        frame = detect_frame(entry_blk.insns, fn.binding)
        sym_lifter = SymExprLifter(helper_map=helper_map)
        sym_states = {va: sym_lifter.lift_block(blk) for va, blk in cfg.items()}
        normalizer = JValueNormalizer(frame, helper_map=helper_map, cache_map=cache_map)
        norm_blocks, tries = normalizer.normalize(cfg, sym_states, fn.entry_addr)
        stackifier = JValueStackifier(frame, cache_map=cache_map)
        blocks_json, tries_json = stackifier.stackify(norm_blocks, tries)
        folded_blocks, folded_tries, fold_count = fold_jvm_peephole(blocks_json, tries_json)

        passed = 0
        failed = 0
        diags: list[str] = []
        if fn.golden_traces:
            stubs = config.get("java_stubs")
            verifier = MiniJvmReplayVerifier(stubs if isinstance(stubs, Mapping) else None)
            desc = fn.binding.java_desc if fn.binding is not None else "()I"
            is_static = fn.binding.is_static if fn.binding is not None else True
            for tr in fn.golden_traces:
                actual, exc = verifier.execute(folded_blocks, folded_tries, tr.args, is_static=is_static, desc=desc)
                if actual == tr.return_value and ((exc is None) == (tr.exception is None)):
                    passed += 1
                else:
                    failed += 1
                    diags.append(f"replay mismatch args={tr.args}: expected={tr.return_value}/{tr.exception} actual={actual}/{exc}")

        fn.metadata["lifted_jvm"] = {
            "strategy": self.strategy_id,
            "blocks": folded_blocks,
            "tryCatches": folded_tries,
            "peepholeFolds": fold_count,
            "helperCount": len(helper_map),
            "cacheCount": len(cache_map),
            "frame": {
                "frameSize": frame.frame_size,
                "zmin": frame.zmin,
                "zmax": frame.zmax,
                "nlocals": frame.nlocals,
                "nstack": frame.nstack,
                "retDesc": frame.ret_desc,
            },
            "replayPassed": passed,
            "replayFailed": failed,
        }

        # 构造兼容 AdaptiveLifterRouter / IR Pass 链的合法最小 IrFunction 壳
        p_types = parse_jvm_signature(fn.binding.java_desc)[0] if fn.binding is not None else []
        ret_desc = frame.ret_desc
        ret_ir_type = _ir_type_for_desc(ret_desc)
        ir_fn = IrFunction(
            name=fn.name,
            params=[],
            return_type=ret_ir_type,
            entry_label="entry",
            metadata={"delegated_jvm": True, "strategy": self.strategy_id},
        )
        for idx, pd in enumerate(p_types):
            p_val = ParamValue(ir_fn.alloc_val_id(), _ir_type_for_desc(pd), idx, f"arg{idx}")
            ir_fn.params.append(p_val)
            ir_fn.values[p_val.val_id] = p_val
        if ret_ir_type == VOID:
            entry_ir = IrBlock("entry", terminator=Return(None))
        else:
            def_val = ConstValue(ir_fn.alloc_val_id(), ret_ir_type, 0.0 if ret_ir_type in (F32, F64) else 0)
            ir_fn.values[def_val.val_id] = def_val
            entry_ir = IrBlock("entry", terminator=Return(def_val.val_id))
        ir_fn.blocks["entry"] = entry_ir

        confidence = 0.9 if (failed == 0 and (passed > 0 or bool(blocks_json))) else 0.65
        return LiftOutcome(
            succeeded=(failed == 0),
            strategy_id=self.strategy_id,
            ir_function=ir_fn,
            confidence=confidence,
            self_check_passed=passed,
            self_check_failed=failed,
            reason=f"tmd-jvalue-stackify 完成: blocks={len(folded_blocks)}, tries={len(folded_tries)}, folds={fold_count}, replay_failed={failed}",
            diagnostics=tuple(diags),
        )
