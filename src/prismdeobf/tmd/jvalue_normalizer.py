from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from prismdeobf.api.model import JniBinding
from prismdeobf.runtime.jni import parse_jvm_signature

from .jvalue_sym import (
    BinOp,
    BlockSymState,
    CallResult,
    Cast,
    CfgBlock,
    Cmp,
    Const,
    FBinOp,
    FCast,
    FCmp,
    FConst,
    Global,
    HelperInfo,
    Load,
    RegInit,
    Sel,
    Slot,
    SymExpr,
    UnOp,
)


@dataclass(frozen=True, slots=True)
class JValueFrame:
    frame_size: int
    zmin: int
    zmax: int
    slot_stride: int
    local0_off: int
    nlocals: int
    nstack: int
    param_regs: dict[str, int]
    ret_off: Optional[int]
    ret_desc: str


@dataclass(frozen=True, slots=True)
class TryCatchSpec:
    start_label: str
    end_label: str
    handler_label: str
    catch_type: Optional[str]


@dataclass(frozen=True, slots=True)
class NormAction:
    kind: str
    payload: dict[str, object] = field(default_factory=dict)


@dataclass
class NormBlock:
    label: str
    va: int
    actions: list[NormAction] = field(default_factory=list)
    terminator: dict[str, object] = field(default_factory=dict)


def _arg_slot_count(desc: str) -> int:
    return 2 if desc in ("J", "D") else 1


def detect_frame(
    entry_insns: Sequence[object],
    binding: Optional[JniBinding] = None,
) -> JValueFrame:
    frame_size = 0
    zero_offsets: list[int] = []

    for ins in entry_insns:
        mn = getattr(ins, "mnemonic", "")
        ops = getattr(ins, "operands", ())
        if mn == "sub" and len(ops) == 2 and ops[0].type == 1 and ins.reg_name(ops[0].reg) == "rsp" and ops[1].type == 2:
            frame_size = int(ops[1].imm)
        elif mn == "mov" and len(ops) == 2 and ops[0].type == 3 and ops[1].type == 2 and int(ops[1].imm) == 0:
            base = ins.reg_name(ops[0].mem.base) if ops[0].mem.base else ""
            if base == "rsp":
                zero_offsets.append(int(ops[0].mem.disp))
        elif mn in ("movaps", "movups", "movdqu", "movdqa") and len(ops) == 2 and ops[0].type == 3:
            base = ins.reg_name(ops[0].mem.base) if ops[0].mem.base else ""
            if base == "rsp":
                disp = int(ops[0].mem.disp)
                zero_offsets.extend([disp, disp + 8])

    if zero_offsets:
        zmin = min(zero_offsets)
        zmax = max(zero_offsets) + 8
    else:
        zmin = 0x20 if frame_size >= 0x40 else 0
        zmax = max(frame_size - 0x10, zmin)

    param_regs: dict[str, int] = {}
    ret_desc = "I"
    next_local = 0
    if binding is not None:
        params, ret_desc = parse_jvm_signature(binding.java_desc)
        if not binding.is_static:
            param_regs["rdx"] = 0
            next_local = 1
        win_regs = ("r8", "r9")
        ri = 0
        for pdesc in params:
            if ri < len(win_regs):
                param_regs[win_regs[ri]] = next_local
                ri += 1
            next_local += _arg_slot_count(pdesc)
    else:
        param_regs = {"r8": 0, "r9": 1}
        next_local = 2

    n_slots = max((zmax - zmin) // 8, 0)
    nlocals = max(next_local, 1)
    nstack = max(n_slots - nlocals, 4)
    return JValueFrame(
        frame_size=frame_size,
        zmin=zmin,
        zmax=zmax,
        slot_stride=8,
        local0_off=zmin,
        nlocals=nlocals,
        nstack=nstack,
        param_regs=param_regs,
        ret_off=None,
        ret_desc=ret_desc,
    )


def _lbl(va: int) -> str:
    return f"L_{va:x}"


def _resolve_global(expr: SymExpr, cache_map: Mapping[int, dict[str, object]]) -> Optional[dict[str, object]]:
    if isinstance(expr, Global):
        return cache_map.get(expr.addr)
    if isinstance(expr, Const):
        return cache_map.get(expr.value)
    return None


def _try_parse_jni_call_target(op: str) -> tuple[str, bool, str]:
    is_static = op.startswith("CallStatic")
    is_nonvirtual = op.startswith("CallNonvirtual")
    prefix_len = 10 if is_static else (14 if is_nonvirtual else 4)
    tail = op[prefix_len:]
    if tail.endswith(("A", "V")):
        tail = tail[:-1]
    ret_type = tail[:-6] if tail.endswith("Method") else "Void"
    ret_map = {
        "Object": "Ljava/lang/Object;", "Boolean": "Z", "Byte": "B", "Char": "C",
        "Short": "S", "Int": "I", "Long": "J", "Float": "F", "Double": "D", "Void": "V",
    }
    return ret_type, is_static, ret_map.get(ret_type, "V")


class JValueNormalizer:
    """将符号基本块序列规整为含字段、方法调用、数组、try-catch 与 invokedynamic 的高层 NormBlock。"""

    def __init__(
        self,
        frame: JValueFrame,
        *,
        helper_map: Optional[Mapping[int, HelperInfo]] = None,
        cache_map: Optional[Mapping[int, dict[str, object]]] = None,
    ) -> None:
        self.frame = frame
        self.helper_map = dict(helper_map or {})
        self.cache_map = dict(cache_map or {})

    def _desc_for_reg_val(self, expr: SymExpr, sym_types: Mapping[int, str], slot_types: Mapping[int, str]) -> str:
        if isinstance(expr, CallResult):
            return sym_types.get(expr.call_id, "I")
        if isinstance(expr, Slot):
            return slot_types.get(expr.offset, "I")
        if isinstance(expr, FConst):
            return "F" if expr.bits == 32 else "D"
        if isinstance(expr, FBinOp):
            return "F" if expr.bits == 32 else "D"
        if isinstance(expr, Const):
            return "I" if expr.bits <= 32 else "J"
        return "I"

    def normalize(
        self,
        cfg: Mapping[int, CfgBlock],
        sym_states: Mapping[int, BlockSymState],
        entry_va: int,
    ) -> tuple[list[NormBlock], list[TryCatchSpec]]:
        order = [entry_va] + sorted(va for va in cfg if va != entry_va)
        norm_blocks: list[NormBlock] = []
        tries: list[TryCatchSpec] = []
        call_desc: dict[int, str] = {}
        call_meta: dict[int, dict[str, object]] = {}
        slot_types: dict[int, str] = {}

        # 第一遍：收集每个调用点的语义（含懒加载缓存、invokedynamic CallSite 识别）
        excheck_blocks: dict[int, tuple[int, int, str]] = {}
        last_protected_label: Optional[str] = None
        for va in order:
            st = sym_states.get(va)
            if st is None:
                continue
            saw_invoke = False
            saw_excheck = False
            for ce in st.calls:
                if ce.helper_kind == "plumb":
                    continue
                if ce.helper_kind == "excheck":
                    saw_excheck = True
                    continue
                if ce.helper_kind in ("exoccur", "exclear"):
                    continue
                op = ce.jni_op or ""
                target_meta = _resolve_global(ce.args[2] if len(ce.args) > 2 else Const(0), self.cache_map)
                if op == "NewStringUTF" and ce.cache_addr in self.cache_map:
                    call_meta[ce.call_id] = {"kind": "string", **self.cache_map[ce.cache_addr]}
                    call_desc[ce.call_id] = "Ljava/lang/String;"
                elif op.startswith(("CallStatic", "CallNonvirtual", "Call")) and "Method" in op:
                    saw_invoke = True
                    ret_type, is_static, rdesc = _try_parse_jni_call_target(op)
                    info = target_meta or (self.cache_map.get(ce.cache_addr) if ce.cache_addr else None) or {}
                    owner = str(info.get("owner", "java/lang/Object"))
                    name = str(info.get("name", "unknown"))
                    desc = str(info.get("desc", f"(){rdesc}"))
                    if owner == "java/lang/invoke/CallSite":
                        info = {**info, "invokedynamic": True}
                    call_meta[ce.call_id] = {
                        "kind": "invoke",
                        "invoke_op": "INVOKESTATIC" if is_static else ("INVOKESPECIAL" if op.startswith("CallNonvirtual") else "INVOKEVIRTUAL"),
                        "owner": owner,
                        "name": name,
                        "desc": desc,
                        "ret_type": ret_type,
                        "invokedynamic": bool(info.get("invokedynamic", False)),
                    }
                    _, actual_rdesc = parse_jvm_signature(desc)
                    call_desc[ce.call_id] = actual_rdesc
                elif op.startswith("GetStatic") and op.endswith("Field"):
                    info = target_meta or {}
                    fdesc = str(info.get("desc", "I"))
                    call_meta[ce.call_id] = {"kind": "getstatic", "owner": str(info.get("owner", "java/lang/Object")), "name": str(info.get("name", "f")), "desc": fdesc}
                    call_desc[ce.call_id] = fdesc
                elif op.startswith("Get") and op.endswith("Field") and op != "GetFieldID":
                    info = target_meta or {}
                    fdesc = str(info.get("desc", "I"))
                    call_meta[ce.call_id] = {"kind": "getfield", "owner": str(info.get("owner", "java/lang/Object")), "name": str(info.get("name", "f")), "desc": fdesc}
                    call_desc[ce.call_id] = fdesc
                elif op.startswith("SetStatic") and op.endswith("Field"):
                    info = target_meta or {}
                    call_meta[ce.call_id] = {"kind": "putstatic", "owner": str(info.get("owner", "java/lang/Object")), "name": str(info.get("name", "f")), "desc": str(info.get("desc", "I"))}
                elif op.startswith("Set") and op.endswith("Field"):
                    info = target_meta or {}
                    call_meta[ce.call_id] = {"kind": "putfield", "owner": str(info.get("owner", "java/lang/Object")), "name": str(info.get("name", "f")), "desc": str(info.get("desc", "I"))}
                elif op == "NewObject" or op == "NewObjectA" or op == "AllocObject":
                    cls_info = _resolve_global(ce.args[1] if len(ce.args) > 1 else Const(0), self.cache_map) or {}
                    owner = str(cls_info.get("owner", "java/lang/Object"))
                    call_meta[ce.call_id] = {"kind": "new", "owner": owner}
                    call_desc[ce.call_id] = f"L{owner};"
                elif op == "GetArrayLength":
                    call_meta[ce.call_id] = {"kind": "arraylength"}
                    call_desc[ce.call_id] = "I"
                elif op == "FindClass" and ce.cache_addr in self.cache_map:
                    call_meta[ce.call_id] = {"kind": "class", "owner": str(self.cache_map[ce.cache_addr].get("owner", "java/lang/Object"))}
                    call_desc[ce.call_id] = "Ljava/lang/Class;"

            if saw_invoke:
                last_protected_label = _lbl(va)
            if saw_excheck and st.branch_target is not None and st.fallthrough is not None:
                excheck_blocks[va] = (st.branch_target, st.fallthrough, last_protected_label or _lbl(va))

        # 第二遍：生成 NormBlock 与 TryCatchSpec
        handled_try_starts: set[str] = set()
        for va in order:
            blk = cfg[va]
            st = sym_states.get(va)
            if st is None:
                continue
            actions: list[NormAction] = []
            # 记录非 plumb 调用动作
            for ce in st.calls:
                if ce.helper_kind in ("plumb", "excheck", "exoccur", "exclear"):
                    continue
                meta = call_meta.get(ce.call_id)
                if meta is None:
                    continue
                kind = str(meta["kind"])
                if kind == "invoke":
                    params, rdesc = parse_jvm_signature(str(meta["desc"]))
                    raw_args = list(ce.args[3:3 + len(params)])
                    actions.append(NormAction("call", {
                        "call_id": ce.call_id,
                        "invoke_op": meta["invoke_op"],
                        "owner": meta["owner"],
                        "name": meta["name"],
                        "desc": meta["desc"],
                        "rdesc": rdesc,
                        "args": raw_args,
                        "invokedynamic": meta.get("invokedynamic", False),
                    }))
                elif kind in ("getstatic", "getfield"):
                    actions.append(NormAction("get_field", {"call_id": ce.call_id, **meta}))
                elif kind in ("putstatic", "putfield"):
                    actions.append(NormAction("put_field", {"call_id": ce.call_id, **meta, "val": ce.args[3] if len(ce.args) > 3 else Const(0)}))
                elif kind == "new":
                    actions.append(NormAction("new", {"call_id": ce.call_id, "owner": meta["owner"]}))
                elif kind == "string":
                    actions.append(NormAction("const_str", {"call_id": ce.call_id, "value": str(meta.get("name", ""))}))
                elif kind == "arraylength":
                    actions.append(NormAction("arraylength", {"call_id": ce.call_id, "array": ce.args[1] if len(ce.args) > 1 else Const(0)}))

            # 识别对 jvalue 槽位的非零写入
            for sw in st.slot_writes:
                if self.frame.zmin <= sw.offset < self.frame.zmax and isinstance(sw.expr, Const) and sw.expr.value == 0:
                    continue
                if isinstance(sw.expr, (Const, FConst, BinOp, FBinOp, UnOp, Cast, FCast, Cmp, FCmp, Sel, RegInit, CallResult, Slot)):
                    slot_types[sw.offset] = self._desc_for_reg_val(sw.expr, call_desc, slot_types)
                    actions.append(NormAction("slot_store", {"offset": sw.offset, "expr": sw.expr, "desc": slot_types[sw.offset]}))

            # 终结符与异常区间规整
            term: dict[str, object]
            if va in excheck_blocks:
                handler_va, cont_va, start_lbl = excheck_blocks[va]
                if start_lbl == _lbl(va):
                    end_lbl = f"{_lbl(va)}_ex"
                    if start_lbl not in handled_try_starts:
                        handled_try_starts.add(start_lbl)
                        tries.append(TryCatchSpec(
                            start_label=start_lbl,
                            end_label=end_lbl,
                            handler_label=_lbl(handler_va),
                            catch_type=None,
                        ))
                    norm_blocks.append(NormBlock(label=_lbl(va), va=va, actions=actions, terminator={"kind": "jump", "target": end_lbl}))
                    norm_blocks.append(NormBlock(label=end_lbl, va=va, actions=[], terminator={"kind": "jump", "target": _lbl(cont_va)}))
                    continue
                if start_lbl not in handled_try_starts:
                    handled_try_starts.add(start_lbl)
                    tries.append(TryCatchSpec(
                        start_label=start_lbl,
                        end_label=_lbl(va),
                        handler_label=_lbl(handler_va),
                        catch_type=None,
                    ))
                term = {"kind": "jump", "target": _lbl(cont_va)}
            elif blk.ends_with_ret:
                term = {"kind": "ret", "expr": st.ret_expr, "desc": self.frame.ret_desc}
            elif st.branch_cond is not None and st.branch_target is not None and st.fallthrough is not None:
                term = {
                    "kind": "branch",
                    "cond": st.branch_cond,
                    "true_target": _lbl(st.branch_target),
                    "false_target": _lbl(st.fallthrough),
                }
            elif st.branch_target is not None:
                term = {"kind": "jump", "target": _lbl(st.branch_target)}
            elif st.fallthrough is not None:
                term = {"kind": "jump", "target": _lbl(st.fallthrough)}
            else:
                term = {"kind": "ret", "expr": None, "desc": "V"}

            norm_blocks.append(NormBlock(label=_lbl(va), va=va, actions=actions, terminator=term))

        return norm_blocks, tries
