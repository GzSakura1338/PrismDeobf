from __future__ import annotations

import dataclasses
from typing import Optional

from ..stage2_devirt import expr_ast, state as _st
from ..stage2_devirt.vm_devirt import MASK64

class _UfProxy:
    """聚合 stage2_devirt 表达式与状态原语的只读命名空间。"""

    def __getattr__(self, name: str):
        if hasattr(expr_ast, name):
            return getattr(expr_ast, name)
        return getattr(_st, name)

uf = _UfProxy()

BOX_CLASS_TO_PRIM = {
    "java/lang/Boolean": ("Z", "booleanValue", "()Z"),
    "java/lang/Byte": ("B", "byteValue", "()B"),
    "java/lang/Character": ("C", "charValue", "()C"),
    "java/lang/Short": ("S", "shortValue", "()S"),
    "java/lang/Integer": ("I", "intValue", "()I"),
    "java/lang/Long": ("J", "longValue", "()J"),
    "java/lang/Float": ("F", "floatValue", "()F"),
    "java/lang/Double": ("D", "doubleValue", "()D"),
}
PRIM_TO_BOX = {v[0]: k for k, v in BOX_CLASS_TO_PRIM.items()}
_ENV_SYM = uf.Sym("env")
_THIS_SYM = uf.Sym("this")
_CAUGHT_SYM = uf.Sym("caught_exc")
_BOX_TYPE_TO_PRIM = {cls: prim for cls, (prim, _mn, _md) in BOX_CLASS_TO_PRIM.items()}
UNBOX_METHODS = {(cls, mname, mdesc): prim for cls, (prim, mname, mdesc) in BOX_CLASS_TO_PRIM.items()}
BOX_METHODS = {(cls, "valueOf", f"({prim})L{cls};"): prim for cls, (prim, _mn, _md) in BOX_CLASS_TO_PRIM.items()}
PRIM_JTYPES = {"Z", "B", "C", "S", "I", "J", "F", "D"}
FIND_MH_TAGS = {
    "findStatic": 6,
    "findVirtual": 5,
    "findSpecial": 7,
    "findConstructor": 8,
    "findStaticGetter": 2,
    "findGetter": 1,
    "findStaticSetter": 4,
    "findSetter": 3,
}


@dataclasses.dataclass(frozen=True, slots=True)
class ValRef(uf.Expr):
    cid: int
    jvm_type: str
    hint: str = ""

    def __str__(self) -> str:
        return f"v{self.cid}:{self.jvm_type}" + (f"({self.hint})" if self.hint else "")


@dataclasses.dataclass(frozen=True, slots=True)
class StrLit(uf.Expr):
    value: str

    def __str__(self) -> str:
        return repr(self.value)


@dataclasses.dataclass(frozen=True, slots=True)
class ClassLit(uf.Expr):
    desc: str

    def __str__(self) -> str:
        return f"cls({self.desc})"


@dataclasses.dataclass(frozen=True, slots=True)
class NewObj(uf.Expr):
    cls: str
    cid: int

    def __str__(self) -> str:
        return f"new({self.cls})#{self.cid}"


@dataclasses.dataclass(frozen=True, slots=True)
class NewArr(uf.Expr):
    elem: str
    length: uf.Expr
    cid: int

    def __str__(self) -> str:
        return f"newarr({self.elem}[{self.length}])#{self.cid}"


@dataclasses.dataclass(frozen=True, slots=True)
class BoxVal(uf.Expr):
    prim: str
    val: uf.Expr
    cid: int

    def __str__(self) -> str:
        return f"box_{self.prim}({self.val})#{self.cid}"


@dataclasses.dataclass(frozen=True, slots=True)
class MethodTypeVal(uf.Expr):
    desc: str

    def __str__(self) -> str:
        return f"MT({self.desc})"


@dataclasses.dataclass(frozen=True, slots=True)
class MethodHandleVal(uf.Expr):
    tag: int
    owner: str
    name: str
    desc: str

    def __str__(self) -> str:
        return f"MH({self.tag},{self.owner}.{self.name}{self.desc})"


@dataclasses.dataclass(frozen=True, slots=True)
class CallSiteHandle(uf.Expr):
    slot_va: int

    def __str__(self) -> str:
        return f"CS({self.slot_va:#x})"


@dataclasses.dataclass(frozen=True, slots=True)
class MhHandle(uf.Expr):
    slot_va: int

    def __str__(self) -> str:
        return f"TargetMH({self.slot_va:#x})"


_NON_NULL_TYPES = (
    uf.StackPtr, uf.Handle, uf.JniFn, StrLit, ClassLit, NewObj, NewArr,
    BoxVal, MethodTypeVal, MethodHandleVal, CallSiteHandle, MhHandle,
)
_THIS_SYM = uf.Sym("this")
_CAUGHT_EXC_SYM = uf.Sym("caught_exc")
_ENV_SYM = uf.Sym("env")


def _is_known_non_null(x: uf.Expr, non_null: frozenset[uf.Expr]) -> bool:
    if isinstance(x, _NON_NULL_TYPES) or x == _ENV_SYM or x == _THIS_SYM or x == _CAUGHT_EXC_SYM or x in non_null:
        return True
    if isinstance(x, uf.Un) and x.op in ("zext8", "zext16", "zext32"):
        return _is_known_non_null(x.a, non_null)
    return False


def compute_flags_j(
    op: str,
    a: uf.Expr,
    b: uf.Expr,
    w: int,
    res: Optional[uf.Expr] = None,
    non_null: frozenset[uf.Expr] = frozenset(),
) -> uf.FlagsState:
    if op == "test" and a == b and _is_known_non_null(a, non_null):
        return uf.FlagsState(cf=0, zf=0, sf=0, of=0)
    if op == "cmp" and _is_known_non_null(a, non_null) and b == uf.ZERO:
        return uf.FlagsState(cf=0, zf=0, sf=0, of=0)
    if op == "cmp" and _is_known_non_null(b, non_null) and a == uf.ZERO:
        return uf.FlagsState(cf=1, zf=0)
    return uf.compute_flags(op, a, b, w, res, non_null)


def _is_expr_leaf(e: uf.Expr) -> bool:
    return isinstance(
        e,
        (
            uf.Const, uf.Sym, ValRef, StrLit, ClassLit, NewObj,
            MethodTypeVal, MethodHandleVal, CallSiteHandle, MhHandle,
            uf.Handle, uf.JniFn, uf.StackPtr,
        ),
    )


def _encode_leaf(e: uf.Expr) -> dict[str, object]:
    if isinstance(e, uf.Const):
        return {"k": "const", "v": e.v}
    if isinstance(e, uf.Sym):
        return {"k": "sym", "n": e.name}
    if isinstance(e, ValRef):
        return {"k": "ref", "id": e.cid, "t": e.jvm_type}
    if isinstance(e, StrLit):
        return {"k": "str", "v": e.value}
    if isinstance(e, ClassLit):
        return {"k": "cls", "v": e.desc}
    if isinstance(e, NewObj):
        return {"k": "newobj", "cls": e.cls, "id": e.cid}
    if isinstance(e, MethodTypeVal):
        return {"k": "mt", "v": e.desc}
    if isinstance(e, MethodHandleVal):
        return {"k": "mh", "tag": e.tag, "owner": e.owner, "name": e.name, "desc": e.desc}
    if isinstance(e, CallSiteHandle):
        return {"k": "cs", "slot": hex(e.slot_va)}
    if isinstance(e, MhHandle):
        return {"k": "tmh", "slot": hex(e.slot_va)}
    if isinstance(e, uf.Handle):
        return {"k": "hdl", "hk": e.kind, "v": e.label}
    if isinstance(e, uf.JniFn):
        return {"k": "jni", "idx": e.idx, "n": e.name}
    if isinstance(e, uf.StackPtr):
        return {"k": "sp", "off": e.off}
    return {"k": "raw", "v": str(e)}


def _is_known_jvm_ref_expr(e: uf.Expr, ref_arg_names: set[str]) -> bool:
    if isinstance(
        e,
        (
            NewObj,
            NewArr,
            StrLit,
            ClassLit,
            BoxVal,
            MethodTypeVal,
            MethodHandleVal,
            CallSiteHandle,
            MhHandle,
        ),
    ):
        return True
    if isinstance(e, ValRef):
        return e.jvm_type.startswith(("L", "["))
    if isinstance(e, uf.Sym):
        return e.name in ("this", "caught_exc") or e.name in ref_arg_names
    return False


_HIGH_PARTIAL_MASKS = frozenset({0xFFFFFFFFFFFF0000, 0xFFFFFFFFFFFFFF00, 0xFFFFFFFFFFFF00FF})


def strip_ref_high_mask(e: uf.Expr, ref_arg_names: set[str]) -> uf.Expr:
    """将已知 JVM 引用上的死高位保留掩码（如 ref & 0xffffffff00000000）归约为 0，避免误拆箱为 Long。"""
    if _is_expr_leaf(e):
        return e
    if isinstance(e, uf.Un):
        na = strip_ref_high_mask(e.a, ref_arg_names)
        if e.op == "zext32" and _is_known_jvm_ref_expr(na, ref_arg_names):
            return na
        return e if na is e.a else uf.mk_un(e.op, na, e.w)
    if isinstance(e, uf.Bin):
        na = strip_ref_high_mask(e.a, ref_arg_names)
        nb = strip_ref_high_mask(e.b, ref_arg_names)
        if e.op == "and" and e.w == 64:
            if isinstance(nb, uf.Const) and _is_known_jvm_ref_expr(na, ref_arg_names):
                mv = nb.v & MASK64
                if (mv & 0xFFFFFFFF) == 0 or mv in _HIGH_PARTIAL_MASKS:
                    return uf.ZERO
            if isinstance(na, uf.Const) and _is_known_jvm_ref_expr(nb, ref_arg_names):
                mv = na.v & MASK64
                if (mv & 0xFFFFFFFF) == 0 or mv in _HIGH_PARTIAL_MASKS:
                    return uf.ZERO
        if e.op in ("shr", "sar") and e.w == 64 and isinstance(nb, uf.Const) and (nb.v & 63) >= 32:
            if _is_known_jvm_ref_expr(na, ref_arg_names):
                return uf.ZERO
        return e if (na is e.a and nb is e.b) else uf.mk_bin(e.op, na, nb, e.w)
    if isinstance(e, uf.Ternary):
        na = strip_ref_high_mask(e.a, ref_arg_names)
        nb = strip_ref_high_mask(e.b, ref_arg_names)
        nc = strip_ref_high_mask(e.c, ref_arg_names)
        return e if (na is e.a and nb is e.b and nc is e.c) else uf.Ternary(e.op, na, nb, nc, e.w)
    if isinstance(e, uf.FlagCond):
        nl = strip_ref_high_mask(e.lhs, ref_arg_names)
        nr = strip_ref_high_mask(e.rhs, ref_arg_names)
        return e if (nl is e.lhs and nr is e.rhs) else uf.FlagCond(e.cc, e.op, nl, nr, e.w)
    if isinstance(e, uf.MemLoad):
        na = strip_ref_high_mask(e.addr, ref_arg_names)
        return e if na is e.addr else uf.MemLoad(na, e.w, e.signed)
    if isinstance(e, NewArr):
        nl = strip_ref_high_mask(e.length, ref_arg_names)
        return e if nl is e.length else NewArr(e.elem, nl, e.cid)
    if isinstance(e, BoxVal):
        nv = strip_ref_high_mask(e.val, ref_arg_names)
        return e if nv is e.val else BoxVal(e.prim, nv, e.cid)
    return e


def _normalize_ref_masks_obj(obj: object, ref_arg_names: set[str], memo: Optional[dict[int, uf.Expr]] = None) -> object:
    if memo is None:
        memo = {}
    if isinstance(obj, uf.Expr):
        oid = id(obj)
        if oid in memo:
            return memo[oid]
        res = strip_ref_high_mask(obj, ref_arg_names)
        memo[oid] = res
        return res
    if isinstance(obj, dict):
        return {k: _normalize_ref_masks_obj(v, ref_arg_names, memo) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_ref_masks_obj(v, ref_arg_names, memo) for v in obj]
    return obj


class ExprPoolEncoder:
    """方法级结构化 DAG 表达式池：使用整数节点 ID 元组作为结构键，O(N) 时间与内存，零截断。"""

    def __init__(self, pool_depth_threshold: int = 5) -> None:
        self.pool_depth_threshold = pool_depth_threshold
        self._id_to_raw: dict[int, tuple[object, int]] = {}
        self._raw_nodes: list[dict[str, object]] = []
        self._raw_depth: list[int] = []
        self._raw_refs: list[int] = []
        self._skey_to_rid: dict[tuple, int] = {}
        self._rid_to_pool_id: dict[int, int] = {}
        self._resolved_inline: dict[int, dict[str, object]] = {}
        self._built = False
        self.pool: list[dict[str, object]] = []

    def _ref_key(self, v: object) -> tuple:
        if isinstance(v, tuple) and len(v) == 2 and v[0] == "__raw__":
            return ("R", v[1])
        if isinstance(v, dict):
            return ("L", tuple(sorted(v.items())))
        return ("V", v)

    def _encode_iterative(self, e: uf.Expr) -> object:
        stack: list[tuple[uf.Expr, bool]] = [(e, False)]
        while stack:
            node, ready = stack.pop()
            oid = id(node)
            if oid in self._id_to_raw:
                continue
            if _is_expr_leaf(node):
                self._id_to_raw[oid] = (_encode_leaf(node), 1)
                continue
            children: list[uf.Expr]
            if isinstance(node, NewArr):
                children = [node.length]
            elif isinstance(node, BoxVal):
                children = [node.val]
            elif isinstance(node, uf.Un):
                children = [node.a]
            elif isinstance(node, uf.Bin):
                children = [node.a, node.b]
            elif isinstance(node, uf.Ternary):
                children = [node.a, node.b, node.c]
            elif isinstance(node, uf.FlagCond):
                children = [node.lhs, node.rhs]
            elif isinstance(node, uf.MemLoad):
                children = [node.addr]
            else:
                self._id_to_raw[oid] = ({"k": "raw", "v": str(node)}, 1)
                continue
            if not ready:
                stack.append((node, True))
                for ch in children:
                    if id(ch) not in self._id_to_raw:
                        stack.append((ch, False))
                continue
            child_res = [self._id_to_raw[id(ch)] for ch in children]
            for cr, _ in child_res:
                if isinstance(cr, tuple) and len(cr) == 2 and cr[0] == "__raw__":
                    self._raw_refs[int(cr[1])] += 1
            d = max(cd for _, cd in child_res) + 1
            if isinstance(node, NewArr):
                nd: dict[str, object] = {"k": "newarr", "elem": node.elem, "id": node.cid, "len": child_res[0][0]}
                skey: tuple = ("newarr", node.elem, node.cid, self._ref_key(child_res[0][0]))
            elif isinstance(node, BoxVal):
                nd = {"k": "box", "prim": node.prim, "id": node.cid, "v": child_res[0][0]}
                skey = ("box", node.prim, node.cid, self._ref_key(child_res[0][0]))
            elif isinstance(node, uf.Un):
                nd = {"k": "un", "op": node.op, "w": node.w, "a": child_res[0][0]}
                skey = ("un", node.op, node.w, self._ref_key(child_res[0][0]))
            elif isinstance(node, uf.Bin):
                nd = {"k": "bin", "op": node.op, "w": node.w, "a": child_res[0][0], "b": child_res[1][0]}
                skey = ("bin", node.op, node.w, self._ref_key(child_res[0][0]), self._ref_key(child_res[1][0]))
            elif isinstance(node, uf.Ternary):
                nd = {"k": "ter", "op": node.op, "w": node.w, "a": child_res[0][0], "b": child_res[1][0], "c": child_res[2][0]}
                skey = ("ter", node.op, node.w, self._ref_key(child_res[0][0]), self._ref_key(child_res[1][0]), self._ref_key(child_res[2][0]))
            elif isinstance(node, uf.FlagCond):
                nd = {"k": "flag", "cc": node.cc, "op": node.op, "w": node.w, "l": child_res[0][0], "r": child_res[1][0]}
                skey = ("flag", node.cc, node.op, node.w, self._ref_key(child_res[0][0]), self._ref_key(child_res[1][0]))
            elif isinstance(node, uf.MemLoad):
                nd = {"k": "mem", "w": node.w, "s": node.signed, "a": child_res[0][0]}
                skey = ("mem", node.w, node.signed, self._ref_key(child_res[0][0]))
            else:
                raise AssertionError(type(node))
            rid = self._skey_to_rid.get(skey)
            if rid is None:
                rid = len(self._raw_nodes)
                self._skey_to_rid[skey] = rid
                self._raw_nodes.append(nd)
                self._raw_depth.append(d)
                self._raw_refs.append(0)
            self._id_to_raw[oid] = (("__raw__", rid), d)
        top_ref, _ = self._id_to_raw[id(e)]
        if isinstance(top_ref, tuple) and len(top_ref) == 2 and top_ref[0] == "__raw__":
            self._raw_refs[int(top_ref[1])] += 1
        return top_ref

    def register_obj(self, obj: object) -> object:
        if isinstance(obj, uf.Expr):
            return self._encode_iterative(obj)
        if isinstance(obj, dict):
            return {k: self.register_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.register_obj(v) for v in obj]
        return obj

    def finalize_obj(self, obj: object) -> object:
        if not self._built:
            self._build_pool()
        return self._resolve_obj(obj)

    def _build_pool(self) -> None:
        self._built = True
        for rid, nd in enumerate(self._raw_nodes):
            out_nd = {k: self._resolve_raw_ref(v) for k, v in nd.items()}
            if self._raw_refs[rid] >= 2 or self._raw_depth[rid] >= self.pool_depth_threshold:
                pid = len(self.pool)
                self._rid_to_pool_id[rid] = pid
                self.pool.append(out_nd)
            else:
                self._resolved_inline[rid] = out_nd

    def _resolve_raw_ref(self, v: object) -> object:
        if isinstance(v, tuple) and len(v) == 2 and v[0] == "__raw__":
            rid = int(v[1])
            if rid in self._rid_to_pool_id:
                return {"k": "pool", "id": self._rid_to_pool_id[rid]}
            return self._resolved_inline[rid]
        return v

    def _resolve_obj(self, obj: object) -> object:
        if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__raw__":
            return self._resolve_raw_ref(obj)
        if isinstance(obj, dict):
            return {k: self._resolve_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._resolve_obj(v) for v in obj]
        return obj


def expr_short(e: uf.Expr) -> str:
    if isinstance(e, (StrLit, ClassLit, ValRef, NewObj, NewArr, BoxVal, MethodTypeVal, MethodHandleVal, CallSiteHandle, MhHandle)):
        return str(e)
    return uf._expr_str(e, max_depth=8, max_nodes=48)


def subst_expr_full(e: uf.Expr, target: uf.Expr, repl: uf.Expr, mem: Optional[uf.StaticMemory] = None) -> uf.Expr:
    if e == target:
        return repl
    if isinstance(e, (uf.Const, uf.Sym, uf.Handle, uf.JniFn, uf.StackPtr, ValRef, StrLit, ClassLit, NewObj, MethodTypeVal, MethodHandleVal, CallSiteHandle, MhHandle)):
        return e
    if isinstance(e, NewArr):
        nl = subst_expr_full(e.length, target, repl, mem)
        return e if nl is e.length else NewArr(e.elem, nl, e.cid)
    if isinstance(e, BoxVal):
        nv = subst_expr_full(e.val, target, repl, mem)
        return e if nv is e.val else BoxVal(e.prim, nv, e.cid)
    if isinstance(e, uf.Un):
        na = subst_expr_full(e.a, target, repl, mem)
        return e if na is e.a else uf.mk_un(e.op, na, e.w)
    if isinstance(e, uf.Bin):
        na = subst_expr_full(e.a, target, repl, mem)
        nb = subst_expr_full(e.b, target, repl, mem)
        return e if (na is e.a and nb is e.b) else uf.mk_bin(e.op, na, nb, e.w)
    if isinstance(e, uf.Ternary):
        na = subst_expr_full(e.a, target, repl, mem)
        nb = subst_expr_full(e.b, target, repl, mem)
        nc = subst_expr_full(e.c, target, repl, mem)
        if na is e.a and nb is e.b and nc is e.c:
            return e
        if e.op == "cmovne" and isinstance(nc, uf.Const):
            return nb if nc.v != 0 else na
        return uf.Ternary(e.op, na, nb, nc, e.w)
    if isinstance(e, uf.MemLoad):
        na = subst_expr_full(e.addr, target, repl, mem)
        if na is e.addr:
            return e
        if mem is not None and isinstance(na, uf.Const):
            cv = mem.read_const_int(na.v, e.w // 8, e.signed)
            if cv is not None:
                if e.w == 64 and cv in mem.handle_desc:
                    return mem.handle_desc[cv]
                return uf.Const(cv)
        return uf.MemLoad(na, e.w, e.signed)
    if isinstance(e, uf.FlagCond):
        nl = subst_expr_full(e.lhs, target, repl, mem)
        nr = subst_expr_full(e.rhs, target, repl, mem)
        if nl is e.lhs and nr is e.rhs:
            return e
        if e.op == "test_flag":
            if nl == uf.ZERO:
                return uf.ONE if e.cc == "e" else (uf.ZERO if e.cc == "ne" else uf.FlagCond(e.cc, e.op, nl, nr, e.w))
            if nl == uf.ONE:
                return uf.ZERO if e.cc == "e" else (uf.ONE if e.cc == "ne" else uf.FlagCond(e.cc, e.op, nl, nr, e.w))
        nf = compute_flags_j(e.op, nl, nr, e.w)
        ev = nf.eval_cc(e.cc)
        if ev is not None:
            return uf.ONE if ev else uf.ZERO
        return uf.FlagCond(e.cc, e.op, nl, nr, e.w)
    return e


def subst_flags_j(flags: uf.FlagsState, target: uf.Expr, repl: uf.Expr, non_null: frozenset[uf.Expr], mem: Optional[uf.StaticMemory] = None) -> uf.FlagsState:
    if flags.sym is None:
        return flags
    op, lhs, rhs, w = flags.sym
    nl = subst_expr_full(lhs, target, repl, mem)
    nr = subst_expr_full(rhs, target, repl, mem)
    if nl is lhs and nr is rhs:
        return flags
    if op == "test_flag":
        if nl == uf.ZERO:
            return uf.FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
        if nl == uf.ONE:
            return uf.FlagsState(cf=0, pf=0, zf=0, sf=0, of=0)
        if isinstance(nl, uf.FlagCond):
            return uf.FlagsState(cf=0, zf=None, sf=0, of=0, sym=("test_flag", nl, nl, w))
        return compute_flags_j("test", nl, nl, w, non_null=non_null)
    return compute_flags_j(op, nl, nr, w, non_null=non_null)


@dataclasses.dataclass
class JState:
    regs: dict[str, uf.Expr]
    xmms: dict[str, uf.Expr]
    flags: uf.FlagsState
    local: uf.LocalMem
    globals_written: dict[int, uf.Expr]
    last_call_id: int = 0
    non_null: frozenset[uf.Expr] = frozenset()
    exc_known: dict[int, int] = dataclasses.field(default_factory=dict)
    arr_elems: dict[int, dict[int, uf.Expr]] = dataclasses.field(default_factory=dict)
    is_catch: bool = False
    slot_sizes: dict[int, int] = dataclasses.field(default_factory=dict)

    def copy(self) -> JState:
        return JState(
            dict(self.regs), dict(self.xmms), self.flags, self.local.copy(),
            dict(self.globals_written), self.last_call_id, self.non_null,
            dict(self.exc_known), {k: dict(v) for k, v in self.arr_elems.items()},
            self.is_catch, dict(self.slot_sizes),
        )

    def local_write(self, off: int, sz: int, val: uf.Expr) -> None:
        self.local.write(off, sz, val)
        for o in [o for o, s in self.slot_sizes.items() if uf._overlap(o, s, off, sz)]:
            del self.slot_sizes[o]
        self.slot_sizes[off] = sz

    def local_clear_range(self, off: int, sz: int) -> None:
        for o in [o for o, s in self.slot_sizes.items() if uf._overlap(o, s, off, sz)]:
            del self.slot_sizes[o]

    def read_reg(self, name: str, width: int = 64, hi: bool = False) -> uf.Expr:
        v = self.regs.get(name, uf.ZERO)
        if width == 64:
            return v
        if hi and width == 8:
            return uf.mk_bin("and", uf.mk_bin("shr", v, uf.Const(8), 64), uf.Const(0xFF), 64)
        return uf.mk_un(f"zext{width}", v, 64)

    def write_reg(self, name: str, val: uf.Expr, width: int = 64, hi: bool = False) -> None:
        if width == 64:
            self.regs[name] = val
        elif width == 32:
            self.regs[name] = uf.mk_un("zext32", val, 64)
        elif hi and width == 8:
            old = self.regs.get(name, uf.ZERO)
            self.regs[name] = uf.mk_bin("or", uf.mk_bin("and", old, uf.Const(MASK64 ^ 0xFF00), 64), uf.mk_bin("shl", uf.mk_un("zext8", val, 64), uf.Const(8), 64), 64)
        elif width == 16:
            old = self.regs.get(name, uf.ZERO)
            self.regs[name] = uf.mk_bin("or", uf.mk_bin("and", old, uf.Const(MASK64 ^ 0xFFFF), 64), uf.mk_un("zext16", val, 64), 64)
        elif width == 8:
            old = self.regs.get(name, uf.ZERO)
            self.regs[name] = uf.mk_bin("or", uf.mk_bin("and", old, uf.Const(MASK64 ^ 0xFF), 64), uf.mk_un("zext8", val, 64), 64)

    def xmm_push(self, rn: str, mode: int) -> uf.Expr:
        return self.xmms.get(f"{rn}_hi" if mode == 1 else f"{rn}_lo", uf.ZERO)

    def xmm_pop(self, rn: str, mode: int, val: uf.Expr) -> None:
        if mode == 2:
            self.xmms[f"{rn}_lo"] = val
        elif mode == 3:
            self.xmms[f"{rn}_lo"] = val
            self.xmms[f"{rn}_hi"] = uf.ZERO
        elif mode == 4:
            old_lo = self.xmms.get(f"{rn}_lo", uf.ZERO)
            self.xmms[f"{rn}_lo"] = uf.mk_bin("or", uf.mk_bin("and", old_lo, uf.Const(MASK64 ^ 0xFFFFFFFF), 64), uf.mk_un("zext32", val, 64), 64)
        elif mode == 5:
            self.xmms[f"{rn}_lo"] = uf.mk_un("zext32", val, 64)
            self.xmms[f"{rn}_hi"] = uf.ZERO
        else:
            self.xmms[f"{rn}_hi"] = val

    def concrete_key(self, include_sym_flags: bool = False) -> tuple:
        rc = tuple((r, self.regs[r].v) for r in ("rbx", "rsi", "rdi", "r12", "r13", "r14", "r15") if isinstance(self.regs.get(r), uf.Const))
        if include_sym_flags:
            return (rc, self.flags)
        return (rc, self.flags.cf, self.flags.zf, self.flags.sf, self.flags.of, self.flags.pf)


def subst_jstate(st: JState, target: uf.Expr, repl: uf.Expr, mem: Optional[uf.StaticMemory] = None) -> JState:
    ns = st.copy()
    for r, v in list(ns.regs.items()):
        nv = subst_expr_full(v, target, repl, mem)
        if nv is not v:
            ns.regs[r] = nv
    for x, v in list(ns.xmms.items()):
        nv = subst_expr_full(v, target, repl, mem)
        if nv is not v:
            ns.xmms[x] = nv
    for k, v in list(ns.local.syms.items()):
        nv = subst_expr_full(v, target, repl, mem)
        if nv is not v:
            ns.local_write(k[0], k[1], nv)
    for g, v in list(ns.globals_written.items()):
        nv = subst_expr_full(v, target, repl, mem)
        if nv is not v:
            ns.globals_written[g] = nv
    ns.flags = subst_flags_j(ns.flags, target, repl, ns.non_null, mem)
    return ns


def join_jstates(s1: JState, s2: JState, pc: int) -> tuple[JState, bool]:
    changed = False
    regs: dict[str, uf.Expr] = {}
    for r in uf.GPR_NAMES:
        a, b = s1.regs.get(r, uf.ZERO), s2.regs.get(r, uf.ZERO)
        pname = f"phi_{pc:#x}_{r}"
        if a == b:
            regs[r] = a
        elif isinstance(a, uf.Sym) and a.name == pname:
            regs[r] = a
        else:
            regs[r] = uf.Sym(pname)
            changed = True
    xmms: dict[str, uf.Expr] = {}
    for x in set(s1.xmms) | set(s2.xmms):
        a, b = s1.xmms.get(x, uf.ZERO), s2.xmms.get(x, uf.ZERO)
        pname = f"phi_{pc:#x}_{x}"
        if a == b:
            xmms[x] = a
        elif isinstance(a, uf.Sym) and a.name == pname:
            xmms[x] = a
        else:
            xmms[x] = uf.Sym(pname)
            changed = True
    flags = s1.flags if s1.flags == s2.flags else uf.FlagsState(sym=("phi_flags", uf.Sym(f"pf_{pc:#x}"), uf.ZERO, 64))
    if flags != s1.flags:
        changed = True
    new_bytes = {k: v for k, v in s1.local.bytes_.items() if s2.local.bytes_.get(k) == v}
    if len(new_bytes) != len(s1.local.bytes_):
        changed = True
    new_syms: dict[tuple[int, int], uf.Expr] = {}
    new_slot_sizes: dict[int, int] = {}
    all_slots: set[tuple[int, int]] = set(s1.local.syms) | set(s2.local.syms)
    for o, s in s1.slot_sizes.items():
        all_slots.add((o, s))
    for o, s in s2.slot_sizes.items():
        all_slots.add((o, s))
    for k in sorted(all_slots):
        off, sz = k
        c1 = s1.local.read_bytes_concrete(off, sz)
        c2 = s2.local.read_bytes_concrete(off, sz)
        if c1 is not None and c2 is not None:
            if c1 == c2:
                new_slot_sizes[off] = sz
                continue
            pname = f"phi_{pc:#x}_stk_{off:+#x}_{sz}"
            for i in range(sz):
                new_bytes.pop(off + i, None)
            new_syms[k] = uf.Sym(pname)
            new_slot_sizes[off] = sz
            changed = True
            continue
        v1 = s1.local.read(off, sz, False)
        v2 = s2.local.read(off, sz, False)
        if v1 is not None and v2 is not None:
            pname = f"phi_{pc:#x}_stk_{off:+#x}_{sz}"
            if v1 == v2:
                if not (isinstance(v1, uf.Const) and c1 == c2 and c1 is not None):
                    for i in range(sz):
                        new_bytes.pop(off + i, None)
                    new_syms[k] = v1
                new_slot_sizes[off] = sz
            elif isinstance(v1, uf.Sym) and v1.name == pname:
                for i in range(sz):
                    new_bytes.pop(off + i, None)
                new_syms[k] = v1
                new_slot_sizes[off] = sz
            else:
                for i in range(sz):
                    new_bytes.pop(off + i, None)
                new_syms[k] = uf.Sym(pname)
                new_slot_sizes[off] = sz
                changed = True
        elif k in s1.local.syms:
            changed = True
    gw = {k: v for k, v in s1.globals_written.items() if s2.globals_written.get(k) == v}
    nn = s1.non_null & s2.non_null
    ek = {k: v for k, v in s1.exc_known.items() if s2.exc_known.get(k) == v}
    ae: dict[int, dict[int, uf.Expr]] = {}
    for cid in set(s1.arr_elems) & set(s2.arr_elems):
        common = {i: v for i, v in s1.arr_elems[cid].items() if s2.arr_elems[cid].get(i) == v}
        if common:
            ae[cid] = common
    return JState(
        regs, xmms, flags, uf.LocalMem(new_bytes, new_syms), gw,
        max(s1.last_call_id, s2.last_call_id), nn, ek, ae, s1.is_catch and s2.is_catch, new_slot_sizes,
    ), changed

