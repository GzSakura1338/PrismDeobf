from __future__ import annotations

import collections
import dataclasses
import json
import math as _math
import re as _re
import struct
import time
from typing import Optional

import capstone

from prismdeobf.runtime.jni import ARRAY_ELEM, parse_jvm_signature

from . import expr as uf
from .config import DEFAULT_SEKAI_LAYOUT, SekaiImageLayout
from .vm_devirt import MASK64, VmInsn, VmSpec, decode_one_insn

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


def _u64_to_f64(v: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", v & MASK64))[0]


def _f64_to_u64(v: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", v))[0]


def _u32_to_f32(v: int) -> float:
    return struct.unpack("<f", struct.pack("<I", v & 0xFFFFFFFF))[0]


def _f32_to_u32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _eval_sse_cmp_pred(pred: str, x: float, y: float) -> bool:
    nan = _math.isnan(x) or _math.isnan(y)
    if pred == "eq":
        return (not nan) and (x == y)
    if pred == "lt":
        return (not nan) and (x < y)
    if pred == "le":
        return (not nan) and (x <= y)
    if pred == "unord":
        return nan
    if pred == "neq":
        return nan or (x != y)
    if pred == "nlt":
        return nan or (not (x < y))
    if pred == "nle":
        return nan or (not (x <= y))
    if pred == "ord":
        return not nan
    raise ValueError(pred)


def math_div_zero(x: float) -> float:
    if _math.isnan(x) or x == 0.0:
        return float("nan")
    return float("inf") if x > 0.0 else float("-inf")


def _eval_sse_bin_const(mn: str, av: int, bv: int) -> Optional[int]:
    if mn == "addsd":
        return _f64_to_u64(_u64_to_f64(av) + _u64_to_f64(bv))
    if mn == "subsd":
        return _f64_to_u64(_u64_to_f64(av) - _u64_to_f64(bv))
    if mn == "mulsd":
        return _f64_to_u64(_u64_to_f64(av) * _u64_to_f64(bv))
    if mn == "divsd":
        x, y = _u64_to_f64(av), _u64_to_f64(bv)
        return _f64_to_u64(math_div_zero(x) if y == 0.0 else x / y)
    if mn == "maxsd":
        x, y = _u64_to_f64(av), _u64_to_f64(bv)
        return _f64_to_u64(x if (not _math.isnan(x) and not _math.isnan(y) and x > y) else y)
    if mn == "minsd":
        x, y = _u64_to_f64(av), _u64_to_f64(bv)
        return _f64_to_u64(x if (not _math.isnan(x) and not _math.isnan(y) and x < y) else y)
    if mn == "addss":
        return _f32_to_u32(_u32_to_f32(av) + _u32_to_f32(bv))
    if mn == "subss":
        return _f32_to_u32(_u32_to_f32(av) - _u32_to_f32(bv))
    if mn == "mulss":
        return _f32_to_u32(_u32_to_f32(av) * _u32_to_f32(bv))
    if mn == "divss":
        x, y = _u32_to_f32(av), _u32_to_f32(bv)
        return _f32_to_u32(math_div_zero(x) if y == 0.0 else x / y)
    if mn == "xorpd":
        return (av ^ bv) & MASK64
    if mn == "andpd":
        return (av & bv) & MASK64
    if mn == "orpd":
        return (av | bv) & MASK64
    if mn == "xorps":
        return (av ^ bv) & 0xFFFFFFFF
    if mn == "andps":
        return (av & bv) & 0xFFFFFFFF
    if mn == "orps":
        return (av | bv) & 0xFFFFFFFF
    return None


def _eval_sse_un_const(mn: str, av: int) -> Optional[int]:
    if mn == "sqrtsd":
        x = _u64_to_f64(av)
        return _f64_to_u64(float("nan") if x < 0.0 else _math.sqrt(x))
    if mn == "sqrtss":
        x = _u32_to_f32(av)
        return _f32_to_u32(float("nan") if x < 0.0 else _math.sqrt(x))
    if mn == "cvtsi2sd":
        return _f64_to_u64(float(uf._sval(av, 32)))
    if mn == "cvtsi2ss":
        return _f32_to_u32(float(uf._sval(av, 32)))
    if mn == "cvtsd2ss":
        return _f32_to_u32(_u64_to_f64(av))
    if mn == "cvtss2sd":
        return _f64_to_u64(_u32_to_f32(av))
    if mn == "cvttsd2si":
        x = _u64_to_f64(av)
        return 0x80000000 if (_math.isnan(x) or _math.isinf(x)) else (int(x) & 0xFFFFFFFF)
    if mn == "cvttss2si":
        x = _u32_to_f32(av)
        return 0x80000000 if (_math.isnan(x) or _math.isinf(x)) else (int(x) & 0xFFFFFFFF)
    return None


def _eval_sse_ucomi_const(_mn: str, av: int, bv: int) -> uf.FlagsState:
    if _mn.endswith("ss"):
        x, y = _u32_to_f32(av), _u32_to_f32(bv)
    else:
        x, y = _u64_to_f64(av), _u64_to_f64(bv)
    if _math.isnan(x) or _math.isnan(y):
        return uf.FlagsState(cf=1, pf=1, zf=1, sf=0, of=0)
    if x < y:
        return uf.FlagsState(cf=1, pf=0, zf=0, sf=0, of=0)
    if x == y:
        return uf.FlagsState(cf=0, pf=0, zf=1, sf=0, of=0)
    return uf.FlagsState(cf=0, pf=0, zf=0, sf=0, of=0)


_SSE_CMP_RE = _re.compile(r"^cmp(eq|lt|le|unord|neq|nlt|nle|ord)(sd|ss)$")
_RIP_DISP_RE = _re.compile(r"\[rip ([+-]) (0x[0-9a-fA-F]+|[0-9]+)\]")


_ONE_INSN_CACHE: dict[tuple[int, bytes], object] = {}


def _cached_disasm_one(cs: capstone.Cs, dump: bytes, va: int, image_base: int) -> object:
    off = va - image_base
    if not (0 <= off < len(dump) - 15):
        return None
    raw = dump[off : off + 15]
    key = (va, raw)
    if key in _ONE_INSN_CACHE:
        return _ONE_INSN_CACHE[key]
    if len(_ONE_INSN_CACHE) > 8192:
        _ONE_INSN_CACHE.clear()
    ins = next(cs.disasm(raw, va), None)
    _ONE_INSN_CACHE[key] = ins
    return ins


def _decode_uvt_sse_cmp(
    cs: capstone.Cs,
    dump: bytes,
    va: int,
    *,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
) -> Optional[tuple[str, str, str, str, str]]:
    lo, hi = layout.uvt_trampoline_range
    if not (lo <= va < hi):
        return None
    ins = _cached_disasm_one(cs, dump, va, layout.image_base)
    if ins is None:
        return None
    m = _SSE_CMP_RE.match(ins.mnemonic)
    if not m:
        return None
    parts = [p.strip() for p in ins.op_str.split(",")]
    if len(parts) == 2 and parts[0].startswith("xmm") and parts[1].startswith("xmm"):
        return (ins.mnemonic, m.group(1), m.group(2), parts[0], parts[1])
    return None


def _unwrap_zext_all(e: uf.Expr) -> uf.Expr:
    while isinstance(e, uf.Un) and e.op in ("zext8", "zext16", "zext32"):
        e = e.a
    return e


def _find_innermost_mem_bool_idx(e: uf.Expr, mem: uf.StaticMemory) -> Optional[tuple[uf.Expr, uf.Expr]]:
    if isinstance(e, (uf.Const, uf.Sym, uf.Handle, uf.JniFn, uf.StackPtr, ValRef, StrLit, ClassLit, NewObj, MethodTypeVal, MethodHandleVal, CallSiteHandle, MhHandle)):
        return None
    if isinstance(e, uf.Un):
        return _find_innermost_mem_bool_idx(e.a, mem)
    if isinstance(e, uf.Bin):
        return _find_innermost_mem_bool_idx(e.a, mem) or _find_innermost_mem_bool_idx(e.b, mem)
    if isinstance(e, uf.Ternary):
        return _find_innermost_mem_bool_idx(e.c, mem) or _find_innermost_mem_bool_idx(e.a, mem) or _find_innermost_mem_bool_idx(e.b, mem)
    if isinstance(e, uf.FlagCond):
        return _find_innermost_mem_bool_idx(e.lhs, mem) or _find_innermost_mem_bool_idx(e.rhs, mem)
    if isinstance(e, uf.MemLoad):
        inner_hit = _find_innermost_mem_bool_idx(e.addr, mem)
        if inner_hit is not None:
            return inner_hit
        if e.w in (32, 64) and not e.signed and isinstance(e.addr, uf.Bin) and e.addr.op == "add":
            shift_want = 2 if e.w == 32 else 3
            esz = e.w // 8
            for scaled, base_e in ((e.addr.a, e.addr.b), (e.addr.b, e.addr.a)):
                if not isinstance(base_e, uf.Const):
                    continue
                if mem.read_const_int(base_e.v, esz, False) is None or mem.read_const_int(base_e.v + esz, esz, False) is None:
                    continue
                if isinstance(scaled, uf.Bin) and scaled.op == "shl" and isinstance(scaled.b, uf.Const) and scaled.b.v == shift_want:
                    idx_node = _unwrap_zext_all(scaled.a)
                    if isinstance(idx_node, uf.FlagCond):
                        return (idx_node, idx_node)
                    if isinstance(idx_node, uf.Bin) and idx_node.op == "shr" and isinstance(idx_node.b, uf.Const):
                        sh = idx_node.b.v & (63 if idx_node.w == 64 else 31)
                        if idx_node.w == 32 and sh == 31:
                            inner_v = _unwrap_zext_all(idx_node.a)
                            if isinstance(inner_v, uf.Bin) and inner_v.op == "sar" and inner_v.w == 32 and isinstance(inner_v.b, uf.Const) and (inner_v.b.v & 31) == 31:
                                inner_v = _unwrap_zext_all(inner_v.a)
                            return (idx_node, uf.FlagCond("l", "cmp", inner_v, uf.ZERO, 32))
                        if idx_node.w == 64 and sh == 63:
                            inner_v = _unwrap_zext_all(idx_node.a)
                            return (idx_node, uf.FlagCond("l", "cmp", inner_v, uf.ZERO, 64))
                    if isinstance(idx_node, uf.Bin) and idx_node.op == "and" and isinstance(idx_node.b, uf.Const) and idx_node.b.v == 1:
                        return (idx_node, uf.FlagCond("ne", "test", idx_node.a, uf.ONE, idx_node.w))
    return None


def _decode_cmpxchg_store(
    cs: capstone.Cs,
    dump: bytes,
    va: int,
    *,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
) -> Optional[tuple[int, str]]:
    lo, hi = layout.uvt_trampoline_range
    if not (lo <= va < hi):
        return None
    ins = _cached_disasm_one(cs, dump, va, layout.image_base)
    if ins is None or ins.mnemonic != "lock cmpxchg":
        return None
    parts = ins.op_str.split(",")
    if len(parts) != 2:
        return None
    src_reg = parts[1].strip()
    m = _RIP_DISP_RE.search(parts[0])
    if not m:
        return None
    disp = int(m.group(2), 0)
    slot_va = ins.address + ins.size + (disp if m.group(1) == "+" else -disp)
    return (slot_va, src_reg)


def _extract_jargs(st: JState, sig: str, first_slot: int) -> list[uf.Expr]:
    try:
        params, _ = parse_jvm_signature(sig)
    except Exception:
        return []
    out: list[uf.Expr] = []
    cur_slot = first_slot
    rsp_off = st.regs["rsp"].off if isinstance(st.regs.get("rsp"), uf.StackPtr) else None
    for p in params:
        if cur_slot == 2:
            out.append(st.xmms.get("xmm2_lo", st.regs.get("r8", uf.ZERO)) if p in ("F", "D") else st.regs.get("r8", uf.ZERO))
        elif cur_slot == 3:
            out.append(st.xmms.get("xmm3_lo", st.regs.get("r9", uf.ZERO)) if p in ("F", "D") else st.regs.get("r9", uf.ZERO))
        elif cur_slot >= 4 and rsp_off is not None:
            off = rsp_off + 0x20 + (cur_slot - 4) * 8
            v = st.local.read(off, 8, False)
            if v is None and p in ("Z", "B", "C", "S", "I", "F"):
                v = st.local.read(off, 4, False)
            out.append(v if v is not None else uf.Sym(f"arg_slot_{cur_slot}"))
        else:
            out.append(uf.Sym(f"arg_slot_{cur_slot}"))
        cur_slot += 1
    return out


def _encode_bsm_arg(pdesc: str, e: uf.Expr) -> dict[str, object]:
    if pdesc in ("I", "S", "B", "C", "Z"):
        return {"t": "I", "v": uf._sval(e.v, 32)} if isinstance(e, uf.Const) else {"t": "I", "expr": e}
    if pdesc == "J":
        return {"t": "J", "v": uf._sval(e.v, 64)} if isinstance(e, uf.Const) else {"t": "J", "expr": e}
    if pdesc == "F":
        return {"t": "F", "v": e.v & 0xFFFFFFFF} if isinstance(e, uf.Const) else {"t": "F", "expr": e}
    if pdesc == "D":
        return {"t": "D", "v": e.v & MASK64} if isinstance(e, uf.Const) else {"t": "D", "expr": e}
    if pdesc == "Ljava/lang/String;":
        return {"t": "S", "v": e.value} if isinstance(e, StrLit) else {"t": "S", "expr": e}
    if pdesc == "Ljava/lang/invoke/MethodType;":
        return {"t": "MT", "v": e.desc} if isinstance(e, MethodTypeVal) else {"t": "MT", "expr": e}
    if pdesc == "Ljava/lang/invoke/MethodHandle;":
        if isinstance(e, MethodHandleVal):
            return {"t": "MH", "tag": e.tag, "owner": e.owner, "name": e.name, "desc": e.desc}
        return {"t": "MH", "expr": e}
    return {"t": "UNKNOWN", "desc": pdesc, "expr": e}


def _extract_global_slot_cond(
    cond: uf.Expr,
    *,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
) -> Optional[tuple[int, bool]]:
    if not isinstance(cond, uf.FlagCond):
        return None
    if not ((cond.op == "test" and cond.lhs == cond.rhs) or (cond.op == "cmp" and cond.rhs == uf.ZERO)):
        return None
    x = cond.lhs
    while isinstance(x, uf.Un) and x.op in ("zext8", "zext16", "zext32"):
        x = x.a
    if isinstance(x, uf.Sym) and x.name.startswith("global_0x"):
        va = int(x.name[7:], 16)
        cs_lo, cs_hi = layout.callsite_slot_range
        if cs_lo <= va < cs_hi:
            if cond.cc == "e":
                return (va, True)
            if cond.cc == "ne":
                return (va, False)
    return None


def _parse_member_label(lbl: str, is_method: bool) -> tuple[str, str, str]:
    dot = lbl.index(".")
    owner = lbl[:dot]
    rest = lbl[dot + 1:]
    sep = "(" if is_method else ":"
    idx = rest.index(sep)
    return owner, rest[:idx], rest[idx:] if is_method else rest[idx + 1:]


def extract_method_ir(mem: uf.StaticMemory, cs: capstone.Cs, vm: VmSpec, binding: dict[str, object]) -> dict[str, object]:
    t0 = time.perf_counter()
    lay = mem.layout
    sig = f"{binding['owner']}.{binding['name']}{binding['desc']}"
    is_static = bool(binding["is_static"])
    r13_0 = int(str(binding["r13_init"]), 16)
    r14_0 = int(str(binding["r14_init"]), 16)

    params, ret_desc = parse_jvm_signature(str(binding["desc"]))
    init_regs: dict[str, uf.Expr] = {r: uf.Sym(f"callee_{r}") for r in uf.GPR_NAMES}
    init_regs["rsp"] = uf.StackPtr(0)
    init_regs["rcx"] = _ENV_SYM
    init_regs["rdx"] = ClassLit(str(binding["owner"])) if is_static else _THIS_SYM
    init_xmms: dict[str, uf.Expr] = {}
    init_local = uf.LocalMem()
    init_slot_sizes: dict[int, int] = {}
    for pi, pdesc in enumerate(params):
        slot = 2 + pi
        aname = f"arg{pi}"
        if slot == 2:
            if pdesc in ("F", "D"):
                init_xmms["xmm2_lo"] = uf.Sym(aname)
                init_regs["r8"] = uf.Sym(aname)
            else:
                init_regs["r8"] = uf.Sym(aname)
        elif slot == 3:
            if pdesc in ("F", "D"):
                init_xmms["xmm3_lo"] = uf.Sym(aname)
                init_regs["r9"] = uf.Sym(aname)
            else:
                init_regs["r9"] = uf.Sym(aname)
        else:
            init_local.write(0x28 + (slot - 4) * 8, 8, uf.Sym(aname))
            init_slot_sizes[0x28 + (slot - 4) * 8] = 8

    init_state = JState(init_regs, init_xmms, uf.FlagsState(), init_local, {}, slot_sizes=init_slot_sizes)
    blk_cache: dict[tuple[int, int], list[VmInsn]] = {}
    rff_cache: dict[tuple[int, int], bool] = {}

    def get_vm_block(pc: int, r14: int) -> list[VmInsn]:
        key = (pc, r14)
        if key in blk_cache:
            return blk_cache[key]
        cur_pc, cur_r14 = pc, r14
        out: list[VmInsn] = []
        for _ in range(2000):
            ins = decode_one_insn(mem.dump, vm, cur_pc, cur_r14)
            out.append(ins)
            if ins.kind in ("JMP", "JCC", "VM_RET_STACK", "VM_RET_IMM16"):
                break
            cur_pc, cur_r14 = ins.end_pc, ins.r14_out
        blk_cache[key] = out
        return out

    def reads_flags_first(pc: int, r14: int) -> bool:
        key = (pc, r14)
        if key in rff_cache:
            return rff_cache[key]
        res = False
        try:
            for ins in get_vm_block(pc, r14):
                k = ins.kind
                if k in ("JCC", "SETCC"):
                    res = True
                    break
                if k in ("ALU_BIN", "ALU_CMP", "ALU_UN", "ALU_SHIFT_1", "ALU_SHIFT_2", "IMUL_OP", "DIV_MOD", "VM_CALL_STACK", "VM_CALL_VA", "VM_RET_STACK", "VM_RET_IMM16"):
                    res = False
                    break
                if k == "SSE_OP" and int(ins.args[0]) >= 28:
                    res = False
                    break
        except Exception:
            res = False
        rff_cache[key] = res
        return res

    callsite_specs: dict[int, dict[str, object]] = {}
    callsite_fail_slots: set[int] = set()
    used_indy_slots: list[dict[str, object]] = []
    consumed_arr_cids: set[int] = set()
    unboxed_box_cids: set[int] = set()
    all_indy_ret_types: dict[int, str] = {}

    def load_mem(st: JState, addr: uf.Expr, sz: int, signed: bool) -> uf.Expr:
        if sz == 8:
            if isinstance(addr, uf.MemLoad) and addr.w == 64 and addr.addr == _ENV_SYM:
                return uf.JniFn(0, uf.JNI_NAMES[0])
            if isinstance(addr, uf.Bin) and addr.op == "add" and isinstance(addr.b, uf.Const):
                if isinstance(addr.a, uf.MemLoad) and addr.a.w == 64 and addr.a.addr == _ENV_SYM:
                    off = addr.b.v
                    if off % 8 == 0 and 0 <= off // 8 < len(uf.JNI_NAMES):
                        return uf.JniFn(off // 8, uf.JNI_NAMES[off // 8])
        if isinstance(addr, uf.StackPtr):
            v = st.local.read(addr.off, sz, signed)
            return v if v is not None else uf.Sym(f"stack[{addr.off:+#x}:{sz}]")
        if isinstance(addr, uf.Const):
            if addr.v in st.globals_written and sz == 8:
                return st.globals_written[addr.v]
            cv = mem.read_const_int(addr.v, sz, signed)
            if cv is not None:
                if sz == 8 and cv in mem.handle_desc:
                    return mem.handle_desc[cv]
                return uf.Const(cv)
            if addr.v in callsite_specs and sz == 8:
                return CallSiteHandle(addr.v)
            if lay.data_base <= addr.v < lay.data_base + lay.data_size:
                return uf.Sym(f"global_{addr.v:#x}")
        return uf.MemLoad(addr, sz * 8, signed)

    def _exec_step_insn(st: JState, ins: VmInsn, vstack: list[uf.Expr]) -> Optional[str]:
        def pop1() -> uf.Expr:
            return vstack.pop() if vstack else uf.Sym("stk_underflow")

        k = ins.kind
        if k in ("NOP", "RESEED_R14"):
            return None
        if k == "PUSH_REG64":
            vstack.append(st.read_reg(str(ins.args[0]), 64))
        elif k == "PUSH_REG32":
            vstack.append(st.read_reg(str(ins.args[0]), 32))
        elif k == "PUSH_REG16":
            vstack.append(st.read_reg(str(ins.args[0]), 16))
        elif k == "PUSH_REG8":
            vstack.append(st.read_reg(str(ins.args[0]), 8))
        elif k == "PUSH_REG8_HI":
            vstack.append(st.read_reg(str(ins.args[0]), 8, hi=True))
        elif k == "POP_REG64":
            st.write_reg(str(ins.args[0]), pop1(), 64)
        elif k == "POP_REG32":
            st.write_reg(str(ins.args[0]), pop1(), 32)
        elif k == "POP_REG16":
            st.write_reg(str(ins.args[0]), pop1(), 16)
        elif k == "POP_REG8":
            st.write_reg(str(ins.args[0]), pop1(), 8)
        elif k == "POP_REG8_HI":
            st.write_reg(str(ins.args[0]), pop1(), 8, hi=True)
        elif k == "PUSH_XMM":
            vstack.append(st.xmm_push(str(ins.args[0]), int(ins.args[1])))
        elif k == "POP_XMM":
            st.xmm_pop(str(ins.args[0]), int(ins.args[1]), pop1())
        elif k in ("PUSH_IMM8", "PUSH_IMM16", "PUSH_IMM32", "PUSH_IMM64", "PUSH_VA"):
            vstack.append(uf.Const(int(ins.args[0]) & MASK64))
        elif k == "DUP":
            vstack.append(vstack[-1] if vstack else uf.ZERO)
        elif k == "SWAP":
            a, b = pop1(), pop1()
            vstack.extend([a, b])
        elif k == "DROP":
            pop1()
        elif k == "ADD64":
            b, a = pop1(), pop1()
            vstack.append(uf.mk_bin("add", a, b, 64))
        elif k == "SHL_IMM":
            a = pop1()
            vstack.append(uf.mk_bin("shl", a, uf.Const(int(ins.args[0])), 64))
        elif k == "NAND":
            b, a = pop1(), pop1()
            vstack.append(uf.mk_un("not", uf.mk_bin("and", a, b, 64), 64))
        elif k == "NOR":
            b, a = pop1(), pop1()
            vstack.append(uf.mk_un("not", uf.mk_bin("or", a, b, 64), 64))
        elif k == "CMOVNE":
            c, d, a = pop1(), pop1(), pop1()
            if a == d:
                vstack.append(a)
            elif isinstance(c, uf.Const):
                vstack.append(d if c.v != 0 else a)
            else:
                vstack.append(uf.Ternary("cmovne", a, d, c, 64))
        elif k.startswith("LOAD"):
            addr = pop1()
            sz = {"8": 1, "16": 2, "32": 4, "64": 8}[k[4:6] if k[4:6] in ("16", "32", "64") else k[4:5]]
            vstack.append(load_mem(st, addr, sz, k.endswith("S")))
        elif k == "SETCC":
            vstack.append(uf._flag_to_expr(st.flags, str(ins.args[0])))
        elif k == "BSWAP_OP":
            a = pop1()
            opm = {0: "bswap32", 1: "bswap64", 2: "sext8", 3: "sext16", 4: "sext32", 5: "cdq", 6: "cqo"}.get(int(ins.args[0]), "cwd")
            vstack.append(uf.mk_un(opm, a, 64))
        elif k == "IMUL_OP":
            b, a = pop1(), pop1()
            sub = int(ins.args[0])
            w = 16 if sub == 2 else (32 if sub == 4 else 64)
            r = uf.mk_bin("imul", a, b, w)
            st.flags = compute_flags_j("imul", a, b, w, r, st.non_null)
            vstack.append(r if w >= 32 else uf.mk_bin("or", uf.mk_bin("and", a, uf.Const(MASK64 ^ 0xFFFF), 64), r, 64))
        elif k == "ALU_BIN":
            b, a = pop1(), pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            aw = uf.mk_un(f"zext{w}", a, 64) if w < 64 else a
            bw = uf.mk_un(f"zext{w}", b, 64) if w < 64 else b
            if mn in ("cmp", "test"):
                st.flags = compute_flags_j(mn, aw, bw, w, non_null=st.non_null)
            else:
                res = uf.mk_bin(mn, aw, bw, w)
                st.flags = compute_flags_j(mn, aw, bw, w, res, st.non_null)
                if w in (8, 16):
                    res = uf.mk_bin("or", uf.mk_bin("and", a, uf.Const(MASK64 ^ uf.WIDTH_MASK[w]), 64), res, 64)
                vstack.append(res)
        elif k == "ALU_CMP":
            b, a = pop1(), pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            aw = uf.mk_un(f"zext{w}", a, 64) if w < 64 else a
            bw = uf.mk_un("zext8", b, 64)
            res = uf.mk_bin(mn, aw, bw, w)
            st.flags = compute_flags_j(mn, aw, bw, w, res, st.non_null)
            if w in (8, 16):
                res = uf.mk_bin("or", uf.mk_bin("and", a, uf.Const(MASK64 ^ uf.WIDTH_MASK[w]), 64), res, 64)
            vstack.append(res)
        elif k == "ALU_UN":
            a = pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            aw = uf.mk_un(f"zext{w}", a, 64) if w < 64 else a
            res = uf.mk_un(mn, aw, w)
            st.flags = compute_flags_j(mn, aw, uf.ZERO, w, res, st.non_null)
            if w in (8, 16):
                res = uf.mk_bin("or", uf.mk_bin("and", a, uf.Const(MASK64 ^ uf.WIDTH_MASK[w]), 64), res, 64)
            vstack.append(res)
        elif k == "ALU_SHIFT_1":
            b, a = pop1(), pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            aw = uf.mk_un(f"zext{w}", a, 64) if w < 64 else a
            st.flags = compute_flags_j(mn, aw, b, w, non_null=st.non_null)
            if mn != "bt":
                if isinstance(a, uf.Const) and isinstance(b, uf.Const):
                    bit = 1 << (b.v % w)
                    xv = a.v & uf.WIDTH_MASK[w]
                    nv = (xv | bit) if mn == "bts" else ((xv & ~bit) if mn == "btr" else (xv ^ bit))
                    vstack.append(uf.Const(nv))
                else:
                    vstack.append(uf.Bin(mn, aw, b, w))
        elif k == "ALU_SHIFT_2":
            b, a = pop1(), pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            bw = uf.mk_un(f"zext{w}", b, 64) if w < 64 else b
            res = uf.mk_bin(mn, a, bw, w) if mn != "popcnt" else uf.mk_un("popcnt", bw, w)
            st.flags = compute_flags_j(mn, a, bw, w, res, st.non_null)
            vstack.append(res)
        elif k == "ALU_3ARG":
            c, b, a = pop1(), pop1(), pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            if isinstance(a, uf.Const) and isinstance(b, uf.Const) and isinstance(c, uf.Const):
                sh = c.v & (63 if w == 64 else 31)
                if sh == 0:
                    r_v = a.v & uf.WIDTH_MASK[w]
                elif mn == "shld":
                    r_v = (((a.v & uf.WIDTH_MASK[w]) << sh) | ((b.v & uf.WIDTH_MASK[w]) >> (w - sh))) & uf.WIDTH_MASK[w]
                else:
                    r_v = (((a.v & uf.WIDTH_MASK[w]) >> sh) | ((b.v & uf.WIDTH_MASK[w]) << (w - sh))) & uf.WIDTH_MASK[w]
                vstack.append(uf.Const(r_v))
            else:
                vstack.append(uf.Ternary(mn, a, b, c, w))
        elif k == "DIV_MOD":
            d = pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            ax = st.read_reg("rax", 64)
            dx = st.read_reg("rdx", 64)
            if isinstance(d, uf.Const) and isinstance(ax, uf.Const) and (w == 8 or isinstance(dx, uf.Const)) and (mn in ("mul", "imul") or (d.v & uf.WIDTH_MASK[w]) != 0):
                m = uf.WIDTH_MASK[w]
                dv, av = d.v & m, ax.v & m
                if mn == "mul":
                    prod = av * dv
                    st.write_reg("rax", uf.Const(prod & m), max(w, 16) if w == 8 else w)
                    if w > 8:
                        st.write_reg("rdx", uf.Const((prod >> w) & m), w)
                elif mn == "imul":
                    prod = uf._sval(av, w) * uf._sval(dv, w)
                    st.write_reg("rax", uf.Const(prod & m), max(w, 16) if w == 8 else w)
                    if w > 8:
                        st.write_reg("rdx", uf.Const((prod >> w) & m), w)
                elif mn == "div":
                    if w == 8:
                        q, r = divmod(ax.v & 0xFFFF, dv)
                        st.write_reg("rax", uf.Const((q & 0xFF) | ((r & 0xFF) << 8)), 16)
                    else:
                        q, r = divmod(((dx.v & m) << w) | av, dv)
                        st.write_reg("rax", uf.Const(q & m), w)
                        st.write_reg("rdx", uf.Const(r & m), w)
                else:
                    if w == 8:
                        num, sdv = uf._sval(ax.v, 16), uf._sval(dv, 8)
                        q = int(num / sdv)
                        r = num - q * sdv
                        st.write_reg("rax", uf.Const((q & 0xFF) | ((r & 0xFF) << 8)), 16)
                    else:
                        num, sdv = uf._sval(((dx.v & m) << w) | av, w * 2), uf._sval(dv, w)
                        q = int(num / sdv)
                        r = num - q * sdv
                        st.write_reg("rax", uf.Const(q & m), w)
                        st.write_reg("rdx", uf.Const(r & m), w)
            else:
                if mn in ("mul", "imul"):
                    st.write_reg("rax", uf.mk_bin(mn, ax, d, w), w)
                    if w > 8:
                        st.write_reg("rdx", uf.Sym(f"{mn}_hi({ax},{d})"), w)
                else:
                    st.write_reg("rax", uf.Bin(f"{mn}_q", ax, d, w), w)
                    st.write_reg("rdx", uf.Bin(f"{mn}_r", ax, d, w), w)
            st.flags = uf.FlagsState(sym=(mn, ax, d, w))
        elif k == "SSE_OP":
            sub = int(ins.args[0])
            mn = str(ins.args[1]).split()[0]
            if sub < 12:
                b, a = pop1(), pop1()
                if isinstance(a, uf.Const) and isinstance(b, uf.Const):
                    cv = _eval_sse_bin_const(mn, a.v, b.v)
                    if cv is not None:
                        vstack.append(uf.Const(cv))
                        return None
                vstack.append(uf.Bin(mn, a, b, 64))
            elif sub < 28:
                a = pop1()
                if isinstance(a, uf.Const):
                    cv = _eval_sse_un_const(mn, a.v)
                    if cv is not None:
                        vstack.append(uf.Const(cv))
                        return None
                vstack.append(uf.Un(mn, a, 64))
            else:
                b, a = pop1(), pop1()
                if isinstance(a, uf.Const) and isinstance(b, uf.Const):
                    st.flags = _eval_sse_ucomi_const(mn, a.v, b.v)
                else:
                    st.flags = uf.FlagsState(sym=(mn, a, b, 64))
        else:
            return k
        return None

    def _resolve_exc_entry(pc: int, r14: int, st_in: JState) -> Optional[tuple[int, int, JState]]:
        st_p = st_in.copy()
        cp, cr = pc, r14
        for _ in range(450):
            try:
                insns = get_vm_block(cp, cr)
            except Exception:
                return (cp, cr, st_p)
            st_block_start = st_p.copy()
            vstack: list[uf.Expr] = []
            nxt: Optional[tuple[int, int]] = None
            for ins in insns:
                rem = _exec_step_insn(st_p, ins, vstack)
                if rem is None:
                    continue
                if rem.startswith("STORE"):
                    val = vstack.pop() if vstack else uf.ZERO
                    addr = vstack.pop() if vstack else uf.ZERO
                    sz = {"8": 1, "16": 2, "32": 4, "64": 8}[rem[5:]]
                    if isinstance(addr, uf.StackPtr):
                        st_p.local_write(addr.off, sz, val)
                elif rem in ("VM_CALL_STACK", "VM_CALL_VA"):
                    tgt = (vstack.pop() if vstack else uf.ZERO) if rem == "VM_CALL_STACK" else uf.Const(int(ins.args[0]))
                    if isinstance(tgt, uf.Const) and tgt.v == lay.anti_tamper_va:
                        continue
                    jf = uf._check_jni_const(tgt.v, lay.jni_stub_base) if isinstance(tgt, uf.Const) else (tgt if isinstance(tgt, uf.JniFn) else None)
                    if jf is not None and jf.name == "ExceptionCheck":
                        cid = st_p.last_call_id
                        st_p.regs["rax"] = uf.Const(st_p.exc_known.get(cid, 1))
                        continue
                    if jf is not None and jf.name in ("PopLocalFrame", "DeleteLocalRef", "DeleteGlobalRef", "PushLocalFrame", "EnsureLocalCapacity"):
                        st_p.regs["rax"] = uf.ZERO
                        continue
                    return (cp, cr, st_block_start)
                elif rem in ("VM_RET_STACK", "VM_RET_IMM16"):
                    return None
                elif rem == "JMP":
                    nxt = ins.targets[0]
                    break
                elif rem == "JCC":
                    cc = str(ins.args[0])
                    ft, tk = ins.targets
                    ev = st_p.flags.eval_cc(cc)
                    if ev is True:
                        nxt = tk
                        break
                    if ev is False:
                        nxt = ft
                        break
                    return (cp, cr, st_block_start)
            if nxt is None:
                return (cp, cr, st_block_start)
            cp, cr = nxt
        return (cp, cr, st_p)

    def _probe_callsite_init(init_pc: int, init_r14: int, slot_va: int, st_in: JState) -> Optional[dict[str, object]]:
        st_p = subst_jstate(st_in, uf.Sym(f"global_{slot_va:#x}"), uf.ZERO, mem)
        cp, cr = init_pc, init_r14
        pending_cs: Optional[dict[str, object]] = None
        for _step in range(1500):
            try:
                insns = get_vm_block(cp, cr)
            except Exception:
                return None
            vstack: list[uf.Expr] = []
            nxt: Optional[tuple[int, int]] = None
            for ins in insns:
                rem = _exec_step_insn(st_p, ins, vstack)
                if rem is None:
                    continue
                if rem.startswith("STORE"):
                    val = vstack.pop() if vstack else uf.ZERO
                    addr = vstack.pop() if vstack else uf.ZERO
                    sz = {"8": 1, "16": 2, "32": 4, "64": 8}[rem[5:]]
                    if isinstance(addr, uf.StackPtr):
                        st_p.local_write(addr.off, sz, val)
                    elif isinstance(addr, uf.Const) and addr.v == slot_va and sz == 8 and pending_cs is not None:
                        return pending_cs
                elif rem in ("VM_CALL_STACK", "VM_CALL_VA"):
                    tgt = (vstack.pop() if vstack else uf.ZERO) if rem == "VM_CALL_STACK" else uf.Const(int(ins.args[0]))
                    if isinstance(tgt, uf.Const) and tgt.v == lay.anti_tamper_va:
                        continue
                    if isinstance(tgt, uf.Const) and tgt.v == lay.memcpy_helper_va:
                        rcx, rdx, r8 = st_p.regs.get("rcx", uf.ZERO), st_p.regs.get("rdx", uf.ZERO), st_p.regs.get("r8", uf.ZERO)
                        if isinstance(r8, uf.Const) and isinstance(rcx, uf.StackPtr):
                            raw = mem.read_const_bytes(rdx.v, r8.v) if isinstance(rdx, uf.Const) else (st_p.local.read_bytes_concrete(rdx.off, r8.v) if isinstance(rdx, uf.StackPtr) else None)
                            if raw is not None:
                                for bi, bv in enumerate(raw):
                                    st_p.local.bytes_[rcx.off + bi] = bv
                                    for sk in [sk for sk in st_p.local.syms if uf._overlap(sk[0], sk[1], rcx.off + bi, 1)]:
                                        del st_p.local.syms[sk]
                                st_p.local_clear_range(rcx.off, r8.v)
                        st_p.regs["rax"] = rcx
                        continue
                    if isinstance(tgt, uf.Const):
                        cx = _decode_cmpxchg_store(cs, mem.dump, tgt.v, layout=lay)
                        if cx is not None:
                            cslot, _src = cx
                            if cslot == slot_va and pending_cs is not None:
                                return pending_cs
                            st_p.regs["rax"] = uf.ZERO
                            continue
                        if hex(tgt.v) in mem.rh:
                            h = uf._helper_handle(mem.rh[hex(tgt.v)])
                            st_p.regs["rax"] = h if h is not None else uf.Sym("h_unk")
                            continue
                    jf = uf._check_jni_const(tgt.v, lay.jni_stub_base) if isinstance(tgt, uf.Const) else (tgt if isinstance(tgt, uf.JniFn) else None)
                    if jf is not None:
                        jn = jf.name
                        rdx = st_p.regs.get("rdx", uf.ZERO)
                        r8 = st_p.regs.get("r8", uf.ZERO)
                        r9 = st_p.regs.get("r9", uf.ZERO)
                        if jn in ("ExceptionCheck", "PushLocalFrame", "PopLocalFrame", "DeleteLocalRef", "DeleteGlobalRef"):
                            st_p.regs["rax"] = uf.ZERO
                        elif jn in ("NewGlobalRef", "NewLocalRef"):
                            st_p.regs["rax"] = rdx
                        elif jn == "FindClass":
                            s = uf._read_mutf8_expr(mem, st_p.local, rdx)
                            st_p.regs["rax"] = uf.Handle("class", s) if s is not None else uf.Sym("cls_p")
                        elif jn == "NewString":
                            s = uf._read_utf16_expr(mem, st_p.local, rdx, r8)
                            st_p.regs["rax"] = StrLit(s) if s is not None else uf.Sym("str_p")
                        elif jn == "NewStringUTF":
                            s = uf._read_mutf8_expr(mem, st_p.local, rdx)
                            st_p.regs["rax"] = StrLit(s) if s is not None else uf.Sym("str_p")
                        elif jn == "NewObjectArray":
                            cid_p = 100000 + _step
                            cls = r8.desc if isinstance(r8, ClassLit) else (r8.label if isinstance(r8, uf.Handle) else str(r8))
                            elem = cls if cls.startswith("[") else f"L{cls};"
                            st_p.arr_elems[cid_p] = {}
                            st_p.regs["rax"] = NewArr(elem, rdx, cid_p)
                        elif jn == "SetObjectArrayElement":
                            if isinstance(rdx, NewArr) and isinstance(r8, uf.Const):
                                st_p.arr_elems.setdefault(rdx.cid, {})[r8.v] = r9
                        elif jn in ("GetMethodID", "GetStaticMethodID", "GetFieldID", "GetStaticFieldID"):
                            nm = uf._read_mutf8_expr(mem, st_p.local, r8)
                            sg = uf._read_mutf8_expr(mem, st_p.local, r9)
                            if nm is not None and sg is not None and isinstance(rdx, (uf.Handle, ClassLit)):
                                own = rdx.desc if isinstance(rdx, ClassLit) else rdx.label
                                hk = "smethod" if jn == "GetStaticMethodID" else ("method" if jn == "GetMethodID" else ("sfield" if jn == "GetStaticFieldID" else "field"))
                                sep = "" if "Method" in jn else ":"
                                st_p.regs["rax"] = uf.Handle(hk, f"{own}.{nm}{sep}{sg}")
                            else:
                                st_p.regs["rax"] = uf.Sym("mid_p")
                        elif jn.startswith(("CallStaticObjectMethod", "CallObjectMethod")) and not jn.endswith(("V", "A")):
                            if isinstance(r8, uf.Handle) and r8.kind in ("smethod", "method"):
                                owner, mname, mdesc = _parse_member_label(r8.label, True)
                                margs = _extract_jargs(st_p, mdesc, 3)
                                if owner == "java/lang/Class" and mname == "getClassLoader":
                                    st_p.regs["rax"] = uf.Handle("classloader", "cl")
                                    continue
                                if owner == "java/lang/invoke/MethodType" and mname == "fromMethodDescriptorString":
                                    if margs and isinstance(margs[0], StrLit):
                                        st_p.regs["rax"] = MethodTypeVal(margs[0].value)
                                        continue
                                if owner == "java/lang/invoke/MethodHandles$Lookup" and mname in FIND_MH_TAGS:
                                    tag = FIND_MH_TAGS[mname]
                                    if len(margs) >= 3 and isinstance(margs[0], (uf.Handle, ClassLit)) and isinstance(margs[1], StrLit) and isinstance(margs[2], MethodTypeVal):
                                        cls_l = margs[0].desc if isinstance(margs[0], ClassLit) else margs[0].label
                                        st_p.regs["rax"] = MethodHandleVal(tag, cls_l, margs[1].value, margs[2].desc)
                                        continue
                                    if mname == "findConstructor" and len(margs) >= 2 and isinstance(margs[0], (uf.Handle, ClassLit)) and isinstance(margs[1], MethodTypeVal):
                                        cls_l = margs[0].desc if isinstance(margs[0], ClassLit) else margs[0].label
                                        st_p.regs["rax"] = MethodHandleVal(tag, cls_l, "<init>", margs[1].desc)
                                        continue
                                if mdesc.endswith(")Ljava/lang/invoke/CallSite;"):
                                    bparams, _ = parse_jvm_signature(mdesc)
                                    indy_name = margs[1].value if len(margs) > 1 and isinstance(margs[1], StrLit) else ""
                                    indy_desc = margs[2].desc if len(margs) > 2 and isinstance(margs[2], MethodTypeVal) else ""
                                    bsm_args = []
                                    for ai in range(3, min(len(bparams), len(margs))):
                                        bp = bparams[ai]
                                        ma = margs[ai]
                                        if bp == "[Ljava/lang/Object;" and isinstance(ma, NewArr):
                                            elems = st_p.arr_elems.get(ma.cid, {})
                                            for ei in sorted(elems):
                                                ev = elems[ei]
                                                if isinstance(ev, StrLit):
                                                    bsm_args.append({"t": "S", "v": ev.value})
                                                elif isinstance(ev, MethodTypeVal):
                                                    bsm_args.append({"t": "MT", "v": ev.desc})
                                                elif isinstance(ev, MethodHandleVal):
                                                    bsm_args.append({"t": "MH", "tag": ev.tag, "owner": ev.owner, "name": ev.name, "desc": ev.desc})
                                                else:
                                                    bsm_args.append({"t": "UNKNOWN", "desc": "Ljava/lang/Object;", "expr": ev})
                                        else:
                                            bsm_args.append(_encode_bsm_arg(bp, ma))
                                    pending_cs = {
                                        "slot_va": hex(slot_va),
                                        "bsmOwner": owner,
                                        "bsmName": mname,
                                        "bsmDesc": mdesc,
                                        "name": indy_name,
                                        "desc": indy_desc,
                                        "bsmArgs": bsm_args,
                                    }
                                    st_p.regs["rax"] = CallSiteHandle(slot_va)
                                    continue
                            st_p.regs["rax"] = uf.Sym("cs_obj")
                        else:
                            st_p.regs["rax"] = uf.Sym("cs_tmp")
                        continue
                    return None
                elif rem in ("VM_RET_STACK", "VM_RET_IMM16"):
                    return pending_cs
                elif rem == "JMP":
                    nxt = ins.targets[0]
                    break
                elif rem == "JCC":
                    cc = str(ins.args[0])
                    ft, tk = ins.targets
                    ev = st_p.flags.eval_cc(cc)
                    if ev is True:
                        nxt = tk
                        break
                    if ev is False:
                        nxt = ft
                        break
                    cond = uf._flag_to_expr(st_p.flags, cc)
                    if isinstance(cond, uf.FlagCond) and ((cond.op == "test" and cond.lhs == cond.rhs) or (cond.op == "cmp" and cond.rhs == uf.ZERO)):
                        nxt = tk if cond.cc == "ne" else ft
                        break
                    cmov = uf._find_innermost_cmovne(cond)
                    if cmov is not None:
                        st_p = subst_jstate(st_p, cmov, cmov.a, mem)
                        nxt = ft
                        break
                    mb = _find_innermost_mem_bool_idx(cond, mem)
                    if mb is not None:
                        st_p = subst_jstate(st_p, mb[0], uf.ZERO, mem)
                        nxt = ft
                        break
                    return None
            if nxt is None:
                return pending_cs
            cp, cr = nxt
        return pending_cs

    sem_blocks: list[dict[str, object]] = []
    seen_entries: dict[tuple[int, int, bool], list[tuple[tuple, int, JState]]] = {}
    worklist: collections.deque[int] = collections.deque()
    call_seq = 0
    errors: list[str] = []
    truncated = False
    jni_counts: collections.Counter[str] = collections.Counter()
    unknown_jni: list[str] = []
    array_region_count = 0
    try_catch_count = 0
    strings_seen: list[str] = []
    class_refs: set[str] = set()
    method_refs: set[str] = set()
    field_refs: set[str] = set()
    ret_exprs: list[dict[str, object]] = []

    max_sem_blocks = 2000
    max_thread_steps = 12000
    max_pc_loops = 2048
    max_states_per_pc = 3
    max_wall_sec = 45.0

    def register_entry(pc: int, r14: int, st: JState, keep_exact: bool = False, is_catch: bool = False) -> int:
        nonlocal truncated
        key = (pc, r14, is_catch)
        use_exact = keep_exact or ((not is_catch) and reads_flags_first(pc, r14))
        st_in = st.copy()
        st_in.is_catch = False
        if is_catch:
            st_in.flags = uf.FlagsState()
        ck = st_in.concrete_key(include_sym_flags=use_exact)
        lst = seen_entries.setdefault(key, [])
        if is_catch:
            if lst:
                _, bid, existing_st = lst[0]
                joined, changed = join_jstates(existing_st, st_in, pc)
                joined.is_catch = False
                joined.flags = uf.FlagsState()
                if changed:
                    lst[0] = (joined.concrete_key(include_sym_flags=False), bid, joined)
                    sem_blocks[bid]["entry_state"] = joined
                    sem_blocks[bid]["stmts"] = []
                    sem_blocks[bid]["succs"] = []
                    sem_blocks[bid]["exc_edges"] = []
                    sem_blocks[bid]["term"] = None
                    sem_blocks[bid]["exit_state"] = None
                    if bid not in worklist:
                        worklist.append(bid)
                return bid
        else:
            for existing_ck, bid, _est in lst:
                if existing_ck == ck:
                    return bid
            if use_exact:
                same_flag = [(i, bid, est) for i, (_eck, bid, est) in enumerate(lst) if est.flags == st_in.flags]
                if len(same_flag) >= 3:
                    i, bid, existing_st = same_flag[0]
                    joined, changed = join_jstates(existing_st, st_in, pc)
                    joined.flags = st_in.flags
                    if changed:
                        lst[i] = (joined.concrete_key(include_sym_flags=True), bid, joined)
                        sem_blocks[bid]["entry_state"] = joined
                        sem_blocks[bid]["stmts"] = []
                        sem_blocks[bid]["succs"] = []
                        sem_blocks[bid]["exc_edges"] = []
                        sem_blocks[bid]["term"] = None
                        sem_blocks[bid]["exit_state"] = None
                        if bid not in worklist:
                            worklist.append(bid)
                    return bid
            elif len(lst) >= max_states_per_pc:
                _, bid, existing_st = lst[0]
                joined, changed = join_jstates(existing_st, st_in, pc)
                if changed:
                    lst[0] = (joined.concrete_key(include_sym_flags=False), bid, joined)
                    sem_blocks[bid]["entry_state"] = joined
                    sem_blocks[bid]["stmts"] = []
                    sem_blocks[bid]["succs"] = []
                    sem_blocks[bid]["exc_edges"] = []
                    sem_blocks[bid]["term"] = None
                    sem_blocks[bid]["exit_state"] = None
                    if bid not in worklist:
                        worklist.append(bid)
                return bid
        if len(sem_blocks) >= max_sem_blocks:
            truncated = True
            return -1
        bid = len(sem_blocks)
        sem_blocks.append({
            "id": bid, "pc": hex(pc), "r14": hex(r14),
            "is_catch_handler": is_catch, "entry_state": st_in,
            "exit_state": None, "stmts": [], "exc_edges": [],
            "term": None, "succs": [], "preds": [],
        })
        lst.append((ck, bid, st_in))
        worklist.append(bid)
        return bid

    def _next_id(st: JState) -> int:
        nonlocal call_seq
        call_seq += 1
        st.last_call_id = call_seq
        return call_seq

    def _exec_call_stmt(st: JState, tgt: uf.Expr, stmts: list[dict[str, object]]) -> None:
        nonlocal array_region_count
        if isinstance(tgt, uf.Const):
            jf0 = uf._check_jni_const(tgt.v, lay.jni_stub_base)
            if jf0 is not None:
                tgt = jf0
        rcx = st.regs.get("rcx", uf.ZERO)
        rdx = st.regs.get("rdx", uf.ZERO)
        r8 = st.regs.get("r8", uf.ZERO)
        r9 = st.regs.get("r9", uf.ZERO)

        if isinstance(tgt, uf.Const) and tgt.v == lay.anti_tamper_va:
            return
        if isinstance(tgt, uf.Const) and tgt.v == lay.memcpy_helper_va:
            if isinstance(r8, uf.Const) and isinstance(rcx, uf.StackPtr):
                raw = mem.read_const_bytes(rdx.v, r8.v) if isinstance(rdx, uf.Const) else (st.local.read_bytes_concrete(rdx.off, r8.v) if isinstance(rdx, uf.StackPtr) else None)
                if raw is not None:
                    for bi, bv in enumerate(raw):
                        st.local.bytes_[rcx.off + bi] = bv
                        for sk in [sk for sk in st.local.syms if uf._overlap(sk[0], sk[1], rcx.off + bi, 1)]:
                            del st.local.syms[sk]
                    st.local_clear_range(rcx.off, r8.v)
                    st.regs["rax"] = rcx
                    return
            stmts.append({"op": "memcpy", "id": _next_id(st), "dst": rcx, "src": rdx, "n": r8})
            st.regs["rax"] = rcx
            return

        if isinstance(tgt, uf.Const):
            sc = _decode_uvt_sse_cmp(cs, mem.dump, tgt.v, layout=lay)
            if sc is not None:
                mn, pred, sz_sfx, xa, xb = sc
                ea = st.xmms.get(f"{xa}_lo", uf.ZERO)
                eb = st.xmms.get(f"{xb}_lo", uf.ZERO)
                if isinstance(ea, uf.Const) and isinstance(eb, uf.Const):
                    if sz_sfx == "sd":
                        hit = _eval_sse_cmp_pred(pred, _u64_to_f64(ea.v), _u64_to_f64(eb.v))
                        st.xmms[f"{xa}_lo"] = uf.Const(MASK64 if hit else 0)
                    else:
                        hit = _eval_sse_cmp_pred(pred, _u32_to_f32(ea.v), _u32_to_f32(eb.v))
                        old_lo = st.xmms.get(f"{xa}_lo", uf.ZERO)
                        res32 = uf.Const(0xFFFFFFFF if hit else 0)
                        st.xmms[f"{xa}_lo"] = uf.mk_bin("or", uf.mk_bin("and", old_lo, uf.Const(MASK64 ^ 0xFFFFFFFF), 64), res32, 64)
                else:
                    st.xmms[f"{xa}_lo"] = uf.Bin(mn, ea, eb, 64 if sz_sfx == "sd" else 32)
                return
            cx = _decode_cmpxchg_store(cs, mem.dump, tgt.v, layout=lay)
            if cx is not None:
                cslot, src_reg = cx
                val = st.regs.get(src_reg, uf.ZERO)
                st.globals_written[cslot] = val
                stmts.append({"op": "cmpxchg_store", "id": _next_id(st), "slot": hex(cslot), "val": val})
                st.regs["rax"] = uf.ZERO
                return
            if hex(tgt.v) in mem.rh:
                h = uf._helper_handle(mem.rh[hex(tgt.v)])
                if h is not None:
                    if h.kind == "class":
                        class_refs.add(h.label)
                    elif h.kind in ("method", "smethod"):
                        method_refs.add(h.label)
                    elif h.kind in ("field", "sfield"):
                        field_refs.add(h.label)
                    st.regs["rax"] = ClassLit(h.label) if h.kind == "class" else h
                    return
            if tgt.v in mem.method_by_va:
                cid = _next_id(st)
                msig = mem.method_by_va[tgt.v]
                method_refs.add(msig)
                _mown, _mnm, mdesc = _parse_member_label(msig, True)
                nargs = _extract_jargs(st, mdesc, 2)
                stmts.append({"op": "invoke_native", "id": cid, "sig": msig, "args": [rcx, rdx, *nargs]})
                _, nrdt = parse_jvm_signature(mdesc)
                if nrdt != "V":
                    st.regs["rax"] = ValRef(cid, nrdt)
                return
            if tgt.v in mem.crt_exports:
                cname = mem.crt_exports[tgt.v]
                if cname.endswith("!memset") and isinstance(rcx, uf.StackPtr) and isinstance(rdx, uf.Const) and isinstance(r8, uf.Const) and r8.v <= 4096:
                    b = rdx.v & 0xFF
                    for bi in range(r8.v):
                        st.local.bytes_[rcx.off + bi] = b
                        for sk in [sk for sk in st.local.syms if uf._overlap(sk[0], sk[1], rcx.off + bi, 1)]:
                            del st.local.syms[sk]
                    st.local_clear_range(rcx.off, r8.v)
                    st.regs["rax"] = rcx
                    return
                if cname.endswith(("!memcpy", "!memmove")) and isinstance(r8, uf.Const) and r8.v <= 4096 and isinstance(rcx, uf.StackPtr):
                    raw = mem.read_const_bytes(rdx.v, r8.v) if isinstance(rdx, uf.Const) else (st.local.read_bytes_concrete(rdx.off, r8.v) if isinstance(rdx, uf.StackPtr) else None)
                    if raw is not None:
                        for bi, bv in enumerate(raw):
                            st.local.bytes_[rcx.off + bi] = bv
                            for sk in [sk for sk in st.local.syms if uf._overlap(sk[0], sk[1], rcx.off + bi, 1)]:
                                del st.local.syms[sk]
                        st.local_clear_range(rcx.off, r8.v)
                        st.regs["rax"] = rcx
                        return
                cid = _next_id(st)
                stmts.append({"op": "crt_call", "id": cid, "name": cname, "args": [rcx, rdx, r8, r9]})
                st.regs["rax"] = ValRef(cid, "J")
                return

        if isinstance(tgt, uf.JniFn):
            jn = tgt.name
            jni_counts[jn] += 1
            if jn == "ExceptionCheck":
                cid = st.last_call_id
                st.regs["rax"] = uf.Const(st.exc_known[cid]) if cid in st.exc_known else uf.Sym(f"exc_{cid}")
                return
            if jn in ("PushLocalFrame", "PopLocalFrame", "EnsureLocalCapacity", "DeleteLocalRef", "DeleteGlobalRef"):
                st.regs["rax"] = uf.ZERO if jn != "PopLocalFrame" else rdx
                return
            if jn in ("NewGlobalRef", "NewLocalRef"):
                st.regs["rax"] = rdx
                return
            if jn == "ExceptionOccurred":
                st.regs["rax"] = _CAUGHT_EXC_SYM
                return
            if jn == "ExceptionClear":
                stmts.append({"op": "exc_clear", "id": _next_id(st)})
                st.regs["rax"] = uf.ZERO
                return
            if jn == "FindClass":
                s = uf._read_mutf8_expr(mem, st.local, rdx)
                if s is not None:
                    class_refs.add(s)
                    st.regs["rax"] = ClassLit(s)
                    return
                cid = _next_id(st)
                stmts.append({"op": "find_class", "id": cid, "name": rdx})
                st.regs["rax"] = ValRef(cid, "Ljava/lang/Class;")
                return
            if jn == "NewString":
                s = uf._read_utf16_expr(mem, st.local, rdx, r8)
                if s is not None:
                    strings_seen.append(s)
                    st.regs["rax"] = StrLit(s)
                    return
                cid = _next_id(st)
                stmts.append({"op": "new_string", "id": cid, "ptr": rdx, "len": r8})
                st.regs["rax"] = ValRef(cid, "Ljava/lang/String;")
                return
            if jn == "NewStringUTF":
                s = uf._read_mutf8_expr(mem, st.local, rdx)
                if s is not None:
                    strings_seen.append(s)
                    st.regs["rax"] = StrLit(s)
                    return
                cid = _next_id(st)
                stmts.append({"op": "new_string_utf", "id": cid, "ptr": rdx})
                st.regs["rax"] = ValRef(cid, "Ljava/lang/String;")
                return
            if jn in ("GetMethodID", "GetStaticMethodID", "GetFieldID", "GetStaticFieldID"):
                nm = uf._read_mutf8_expr(mem, st.local, r8)
                sg = uf._read_mutf8_expr(mem, st.local, r9)
                if nm is not None and sg is not None:
                    own = rdx.desc if isinstance(rdx, ClassLit) else (rdx.label if isinstance(rdx, uf.Handle) else str(rdx))
                    hk = "smethod" if jn == "GetStaticMethodID" else ("method" if jn == "GetMethodID" else ("sfield" if jn == "GetStaticFieldID" else "field"))
                    lbl = f"{own}.{nm}{sg}" if "Method" in jn else f"{own}.{nm}:{sg}"
                    (method_refs if "Method" in jn else field_refs).add(lbl)
                    st.regs["rax"] = uf.Handle(hk, lbl)
                    return
                cid = _next_id(st)
                stmts.append({"op": "lookup_member", "id": cid, "jni": jn, "cls": rdx, "name": r8, "sig": r9})
                st.regs["rax"] = uf.Sym(f"mid_{cid}")
                return
            if jn == "AllocObject":
                cid = _next_id(st)
                cls = rdx.desc if isinstance(rdx, ClassLit) else (rdx.label if isinstance(rdx, uf.Handle) else str(rdx))
                class_refs.add(cls)
                stmts.append({"op": "new_obj", "id": cid, "cls": cls})
                st.regs["rax"] = NewObj(cls, cid)
                return
            if jn == "NewObjectArray":
                cid = _next_id(st)
                cls = r8.desc if isinstance(r8, ClassLit) else (r8.label if isinstance(r8, uf.Handle) else str(r8))
                elem = cls if cls.startswith("[") else f"L{cls};"
                stmts.append({"op": "new_array", "id": cid, "elem": elem, "len": rdx})
                st.arr_elems[cid] = {}
                st.regs["rax"] = NewArr(elem, rdx, cid)
                return
            if jn.startswith("New") and jn.endswith("Array") and jn[3:-5] in ARRAY_ELEM:
                cid = _next_id(st)
                elem_desc = ARRAY_ELEM[jn[3:-5]][0]
                stmts.append({"op": "new_array", "id": cid, "elem": elem_desc, "len": rdx})
                st.arr_elems[cid] = {}
                st.regs["rax"] = NewArr(elem_desc, rdx, cid)
                return
            if jn == "GetArrayLength":
                cid = _next_id(st)
                stmts.append({"op": "array_len", "id": cid, "arr": rdx})
                st.regs["rax"] = ValRef(cid, "I")
                return
            if jn == "GetObjectArrayElement":
                cid = _next_id(st)
                stmts.append({"op": "array_load", "id": cid, "elem": "Ljava/lang/Object;", "arr": rdx, "idx": r8})
                st.regs["rax"] = ValRef(cid, "Ljava/lang/Object;")
                return
            if jn == "SetObjectArrayElement":
                cid = _next_id(st)
                if isinstance(rdx, NewArr) and isinstance(r8, uf.Const):
                    st.arr_elems.setdefault(rdx.cid, {})[r8.v] = r9
                stmts.append({"op": "array_store", "id": cid, "elem": "Ljava/lang/Object;", "arr": rdx, "idx": r8, "val": r9})
                return
            if jn.startswith("Get") and jn.endswith("ArrayRegion") and jn[3:-11] in ARRAY_ELEM:
                elem_desc, elem_sz, _ = ARRAY_ELEM[jn[3:-11]]
                rsp_off = st.regs["rsp"].off if isinstance(st.regs.get("rsp"), uf.StackPtr) else None
                buf = st.local.read(rsp_off + 0x20, 8, False) if rsp_off is not None else None
                cid = _next_id(st)
                if isinstance(r9, uf.Const) and r9.v == 1 and isinstance(buf, uf.StackPtr):
                    stmts.append({"op": "array_load", "id": cid, "elem": elem_desc, "arr": rdx, "idx": r8})
                    st.local_write(buf.off, elem_sz, ValRef(cid, elem_desc))
                else:
                    array_region_count += 1
                    stmts.append({"op": "array_region_get", "id": cid, "elem": elem_desc, "arr": rdx, "start": r8, "len": r9, "buf": buf if buf else uf.Sym("?")})
                return
            if jn.startswith("Set") and jn.endswith("ArrayRegion") and jn[3:-11] in ARRAY_ELEM:
                elem_desc, elem_sz, _ = ARRAY_ELEM[jn[3:-11]]
                rsp_off = st.regs["rsp"].off if isinstance(st.regs.get("rsp"), uf.StackPtr) else None
                buf = st.local.read(rsp_off + 0x20, 8, False) if rsp_off is not None else None
                cid = _next_id(st)
                if isinstance(r9, uf.Const) and r9.v == 1 and isinstance(buf, uf.StackPtr):
                    v = st.local.read(buf.off, elem_sz, elem_desc in ("B", "S", "I", "J"))
                    stmts.append({"op": "array_store", "id": cid, "elem": elem_desc, "arr": rdx, "idx": r8, "val": v if v is not None else uf.ZERO})
                else:
                    array_region_count += 1
                    stmts.append({"op": "array_region_set", "id": cid, "elem": elem_desc, "arr": rdx, "start": r8, "len": r9, "buf": buf if buf else uf.Sym("?")})
                return
            if jn == "IsInstanceOf":
                tcls = r8.desc if isinstance(r8, ClassLit) else (r8.label if isinstance(r8, uf.Handle) else "")
                if isinstance(rdx, ValRef) and rdx.cid in all_indy_ret_types:
                    ir_t = all_indy_ret_types[rdx.cid]
                    if PRIM_TO_BOX.get(ir_t) == tcls or ir_t == f"L{tcls};" or tcls == "java/lang/Object":
                        st.regs["rax"] = uf.ONE
                        return
                if isinstance(rdx, BoxVal) and (PRIM_TO_BOX.get(rdx.prim) == tcls or tcls == "java/lang/Object"):
                    st.regs["rax"] = uf.ONE
                    return
                if isinstance(rdx, NewObj) and rdx.cls == tcls:
                    st.regs["rax"] = uf.ONE
                    return
                cid = _next_id(st)
                stmts.append({"op": "instanceof", "id": cid, "obj": rdx, "cls": tcls or expr_short(r8)})
                st.regs["rax"] = ValRef(cid, "Z")
                return
            if jn == "ThrowNew":
                cid = _next_id(st)
                cls = rdx.desc if isinstance(rdx, ClassLit) else (rdx.label if isinstance(rdx, uf.Handle) else str(rdx))
                msg = uf._read_mutf8_expr(mem, st.local, r8)
                if msg is not None:
                    strings_seen.append(msg)
                stmts.append({"op": "throw_new", "id": cid, "cls": cls, "msg": msg})
                st.regs["rax"] = uf.ZERO
                st.exc_known[cid] = 1
                return
            if jn == "Throw":
                cid = _next_id(st)
                stmts.append({"op": "throw", "id": cid, "obj": rdx})
                st.regs["rax"] = uf.ZERO
                st.exc_known[cid] = 1
                return
            if jn.startswith("GetStatic") and "Field" in jn:
                cid = _next_id(st)
                owner, fname, fdesc = _parse_member_label(r8.label, False) if isinstance(r8, uf.Handle) else ("?", "?", "Ljava/lang/Object;")
                stmts.append({"op": "get_static", "id": cid, "owner": owner, "name": fname, "desc": fdesc})
                st.regs["rax"] = ValRef(cid, fdesc)
                return
            if jn.startswith("SetStatic") and "Field" in jn:
                cid = _next_id(st)
                owner, fname, fdesc = _parse_member_label(r8.label, False) if isinstance(r8, uf.Handle) else ("?", "?", "Ljava/lang/Object;")
                val = st.xmms.get("xmm3_lo", r9) if fdesc in ("F", "D") else r9
                stmts.append({"op": "put_static", "id": cid, "owner": owner, "name": fname, "desc": fdesc, "val": val})
                return
            if jn.startswith("Get") and "Field" in jn:
                cid = _next_id(st)
                owner, fname, fdesc = _parse_member_label(r8.label, False) if isinstance(r8, uf.Handle) else ("?", "?", "Ljava/lang/Object;")
                stmts.append({"op": "get_field", "id": cid, "obj": rdx, "owner": owner, "name": fname, "desc": fdesc})
                st.regs["rax"] = ValRef(cid, fdesc)
                return
            if jn.startswith("Set") and "Field" in jn:
                cid = _next_id(st)
                owner, fname, fdesc = _parse_member_label(r8.label, False) if isinstance(r8, uf.Handle) else ("?", "?", "Ljava/lang/Object;")
                val = st.xmms.get("xmm3_lo", r9) if fdesc in ("F", "D") else r9
                stmts.append({"op": "put_field", "id": cid, "obj": rdx, "owner": owner, "name": fname, "desc": fdesc, "val": val})
                return
            if jn.startswith("CallNonvirtual") and "Method" in jn and not jn.endswith(("V", "A")):
                cid = _next_id(st)
                cls = r8.desc if isinstance(r8, ClassLit) else (r8.label if isinstance(r8, uf.Handle) else str(r8))
                if isinstance(r9, uf.Handle):
                    owner, mname, mdesc = _parse_member_label(r9.label, True)
                else:
                    owner, mname, mdesc = cls, "?", "()V"
                margs = _extract_jargs(st, mdesc, 4)
                _, rdt = parse_jvm_signature(mdesc)
                stmts.append({"op": "invoke_special", "id": cid, "owner": owner, "name": mname, "desc": mdesc, "obj": rdx, "args": list(margs)})
                if rdt != "V":
                    st.regs["rax"] = ValRef(cid, rdt)
                return
            if jn.startswith(("CallStatic", "Call")) and "Method" in jn and not jn.endswith(("V", "A")):
                is_st = jn.startswith("CallStatic")
                owner, mname, mdesc = _parse_member_label(r8.label, True) if isinstance(r8, uf.Handle) else ("?", "?", "()Ljava/lang/Object;")
                margs = _extract_jargs(st, mdesc, 3)
                _, rdt = parse_jvm_signature(mdesc)
                if not is_st and isinstance(rdx, CallSiteHandle) and owner == "java/lang/invoke/CallSite" and mname == "getTarget":
                    st.regs["rax"] = MhHandle(rdx.slot_va)
                    return
                if not is_st and isinstance(rdx, MhHandle) and owner == "java/lang/invoke/MethodHandle" and mname == "invokeWithArguments":
                    cs_spec = callsite_specs.get(rdx.slot_va)
                    if cs_spec is not None:
                        cid = _next_id(st)
                        indy_desc = str(cs_spec["desc"])
                        iparams, irdt = parse_jvm_signature(indy_desc)
                        unrolled: list[uf.Expr] = []
                        arr_expr = margs[0] if margs else uf.ZERO
                        if isinstance(arr_expr, NewArr):
                            consumed_arr_cids.add(arr_expr.cid)
                            elems = st.arr_elems.get(arr_expr.cid, {})
                            for pi, pd in enumerate(iparams):
                                ev = elems.get(pi, uf.Sym(f"indy_arg_{pi}"))
                                if pd in PRIM_JTYPES and isinstance(ev, BoxVal):
                                    if ev.cid > 0:
                                        unboxed_box_cids.add(ev.cid)
                                    ev = ev.val
                                unrolled.append(ev)
                        else:
                            unrolled.append(arr_expr)
                        stmts.append({
                            "op": "invokedynamic", "id": cid, "slot": hex(rdx.slot_va),
                            "bsmOwner": cs_spec["bsmOwner"], "bsmName": cs_spec["bsmName"],
                            "bsmDesc": cs_spec["bsmDesc"], "bsmArgs": cs_spec["bsmArgs"],
                            "name": cs_spec["name"], "desc": indy_desc, "args": unrolled,
                        })
                        if irdt != "V":
                            all_indy_ret_types[cid] = irdt
                            st.regs["rax"] = BoxVal(irdt, ValRef(cid, irdt), -cid) if irdt in PRIM_JTYPES else ValRef(cid, irdt)
                        return
                if is_st and (owner, mname, mdesc) in BOX_METHODS:
                    cid = _next_id(st)
                    prim = BOX_METHODS[(owner, mname, mdesc)]
                    xv = margs[0] if margs else uf.ZERO
                    stmts.append({"op": "invoke_static", "id": cid, "owner": owner, "name": mname, "desc": mdesc, "args": [xv], "is_box": True})
                    st.regs["rax"] = BoxVal(prim, xv, cid)
                    return
                if not is_st and (owner, mname, mdesc) in UNBOX_METHODS:
                    prim = UNBOX_METHODS[(owner, mname, mdesc)]
                    if isinstance(rdx, ValRef) and rdx.cid in all_indy_ret_types and all_indy_ret_types[rdx.cid] == prim:
                        st.regs["rax"] = rdx
                        return
                    if isinstance(rdx, BoxVal) and rdx.prim == prim:
                        if rdx.cid > 0:
                            unboxed_box_cids.add(rdx.cid)
                        st.regs["rax"] = rdx.val
                        return
                cid = _next_id(st)
                if is_st:
                    stmts.append({"op": "invoke_static", "id": cid, "owner": owner, "name": mname, "desc": mdesc, "args": list(margs)})
                else:
                    stmts.append({"op": "invoke_virtual", "id": cid, "owner": owner, "name": mname, "desc": mdesc, "obj": rdx, "args": list(margs)})
                if rdt != "V":
                    st.regs["rax"] = ValRef(cid, rdt)
                return
            unknown_jni.append(jn)
            cid = _next_id(st)
            stmts.append({"op": "jni_other", "id": cid, "jni": jn, "args": [rdx, r8, r9]})
            st.regs["rax"] = ValRef(cid, "Ljava/lang/Object;")
            return

        cid = _next_id(st)
        stmts.append({"op": "raw_call", "id": cid, "tgt": tgt, "args": [rcx, rdx, r8, r9]})
        st.regs["rax"] = ValRef(cid, "J")

    register_entry(r13_0, r14_0, init_state)
    while worklist:
        if time.perf_counter() - t0 > max_wall_sec:
            truncated = True
            errors.append("wall_timeout")
            break
        bid = worklist.popleft()
        blk = sem_blocks[bid]
        st = blk["entry_state"].copy()  # type: ignore[union-attr]
        cur_pc = int(str(blk["pc"]), 16)
        cur_r14 = int(str(blk["r14"]), 16)
        stmts: list[dict[str, object]] = []
        exc_edges: list[dict[str, object]] = []
        succs: list[tuple[str, int]] = []
        term: Optional[dict[str, object]] = None
        path_visits: dict[tuple[int, int], int] = collections.Counter()
        steps = 0

        while steps < max_thread_steps:
            steps += 1
            path_visits[(cur_pc, cur_r14)] += 1
            if path_visits[(cur_pc, cur_r14)] > max_pc_loops:
                stmts.append({"op": "comment", "text": f"LOOP_CUTOFF@{cur_pc:#x}"})
                truncated = True
                break
            try:
                insns = get_vm_block(cur_pc, cur_r14)
            except Exception as exc:
                errors.append(f"decode@{cur_pc:#x}: {exc}")
                break

            vstack: list[uf.Expr] = []
            next_hop: Optional[tuple[int, int]] = None
            done_block = False

            for ins in insns:
                rem = _exec_step_insn(st, ins, vstack)
                if rem is None:
                    continue
                if rem.startswith("STORE"):
                    val = vstack.pop() if vstack else uf.ZERO
                    addr = vstack.pop() if vstack else uf.ZERO
                    sz = {"8": 1, "16": 2, "32": 4, "64": 8}[rem[5:]]
                    if isinstance(addr, uf.StackPtr):
                        st.local_write(addr.off, sz, val)
                    elif isinstance(addr, uf.Const) and lay.data_base <= addr.v < lay.data_base + lay.data_size and sz == 8:
                        st.globals_written[addr.v] = val
                        stmts.append({"op": "global_store", "slot": hex(addr.v), "val": val})
                    else:
                        stmts.append({"op": "mem_store", "w": sz * 8, "addr": addr, "val": val})
                elif rem == "VM_CALL_STACK":
                    _exec_call_stmt(st, vstack.pop() if vstack else uf.ZERO, stmts)
                elif rem == "VM_CALL_VA":
                    _exec_call_stmt(st, uf.Const(int(ins.args[0])), stmts)
                elif rem in ("VM_RET_STACK", "VM_RET_IMM16"):
                    rv = st.regs.get("rax", uf.ZERO)
                    if ret_desc == "V":
                        term = {"op": "return"}
                    else:
                        term = {"op": "return", "val": rv}
                        ret_exprs.append(rv)  # type: ignore[arg-type]
                    done_block = True
                    break
                elif rem == "JMP":
                    next_hop = ins.targets[0]
                    break
                elif rem == "JCC":
                    cc = str(ins.args[0])
                    ft, tk = ins.targets
                    ev = st.flags.eval_cc(cc)
                    if ev is True:
                        next_hop = tk
                        break
                    if ev is False:
                        next_hop = ft
                        break
                    cond = uf._flag_to_expr(st.flags, cc)

                    gc = _extract_global_slot_cond(cond, layout=lay)
                    if gc is not None:
                        slot_va, is_eq_zero = gc
                        init_tgt = tk if is_eq_zero else ft
                        use_tgt = ft if is_eq_zero else tk
                        if slot_va in callsite_specs:
                            st = subst_jstate(st, uf.Sym(f"global_{slot_va:#x}"), CallSiteHandle(slot_va), mem)
                            next_hop = use_tgt
                            break
                        if slot_va not in callsite_fail_slots:
                            cs_spec = _probe_callsite_init(init_tgt[0], init_tgt[1], slot_va, st)
                            if cs_spec is not None:
                                callsite_specs[slot_va] = cs_spec
                                used_indy_slots.append(cs_spec)
                                st = subst_jstate(st, uf.Sym(f"global_{slot_va:#x}"), CallSiteHandle(slot_va), mem)
                                next_hop = use_tgt
                                break
                            callsite_fail_slots.add(slot_va)

                    exc_hit = None
                    if isinstance(cond, uf.FlagCond) and ((cond.op == "test" and cond.lhs == cond.rhs) or (cond.op == "cmp" and cond.rhs == uf.ZERO)):
                        inner = cond.lhs
                        while isinstance(inner, uf.Un) and inner.op in ("zext8", "zext16", "zext32"):
                            inner = inner.a
                        if isinstance(inner, uf.Sym) and inner.name.startswith("exc_"):
                            if cond.cc == "ne":
                                exc_hit = (inner, True)
                            elif cond.cc == "e":
                                exc_hit = (inner, False)
                    if exc_hit is not None:
                        exc_sym, exc_is_tk = exc_hit
                        exc_cid = int(exc_sym.name[4:]) if exc_sym.name[4:].isdigit() else -1
                        exc_tgt = tk if exc_is_tk else ft
                        norm_tgt = ft if exc_is_tk else tk
                        exc_st = subst_jstate(st, exc_sym, uf.ONE, mem)
                        if exc_cid >= 0:
                            exc_st.exc_known[exc_cid] = 1
                        resolved = _resolve_exc_entry(exc_tgt[0], exc_tgt[1], exc_st)
                        if resolved is None:
                            st = subst_jstate(st, exc_sym, uf.ZERO, mem)
                            if exc_cid >= 0:
                                st.exc_known[exc_cid] = 0
                            next_hop = norm_tgt
                            break
                        emitted_ids = {int(s["id"]) for s in stmts if "id" in s}
                        if exc_cid in emitted_ids or (exc_cid < 0 and stmts):
                            r_pc, r_r14, r_st = resolved
                            h_bid = register_entry(r_pc, r_r14, r_st, is_catch=True)
                            if h_bid >= 0:
                                try_catch_count += 1
                                exc_edges.append({"stmt_idx": max(len(stmts) - 1, 0), "call_id": exc_cid, "handler": h_bid, "exc_state": r_st.copy()})
                        st = subst_jstate(st, exc_sym, uf.ZERO, mem)
                        if exc_cid >= 0:
                            st.exc_known[exc_cid] = 0
                        next_hop = norm_tgt
                        break

                    cmov = uf._find_innermost_cmovne(cond)
                    if cmov is not None:
                        ct = subst_expr_full(cond, cmov, cmov.b, mem)
                        cf = subst_expr_full(cond, cmov, cmov.a, mem)
                        if ct != cond and cf != cond:
                            st_t = subst_jstate(st, cmov, cmov.b, mem)
                            st_f = subst_jstate(st, cmov, cmov.a, mem)
                            ev_t = st_t.flags.eval_cc(cc)
                            ev_f = st_f.flags.eval_cc(cc)
                            if ev_t is not None and ev_f is not None:
                                dst_t = tk if ev_t else ft
                                dst_f = tk if ev_f else ft
                                tk_bid = register_entry(dst_t[0], dst_t[1], st_t)
                                ft_bid = register_entry(dst_f[0], dst_f[1], st_f)
                            else:
                                tk_bid = register_entry(ins.pc, ins.r14_in, st_t, keep_exact=True)
                                ft_bid = register_entry(ins.pc, ins.r14_in, st_f, keep_exact=True)
                            if tk_bid == ft_bid and tk_bid >= 0:
                                term = {"op": "goto", "target": tk_bid}
                                succs.append(("fall", tk_bid))
                            else:
                                term = {"op": "branch", "cond": cmov.c, "true": tk_bid, "false": ft_bid}
                                if tk_bid >= 0:
                                    succs.append(("true", tk_bid))
                                if ft_bid >= 0:
                                    succs.append(("false", ft_bid))
                            done_block = True
                            break

                    mb = _find_innermost_mem_bool_idx(cond, mem)
                    if mb is not None:
                        idx_node, br_cond = mb
                        ct = subst_expr_full(cond, idx_node, uf.ONE, mem)
                        cf = subst_expr_full(cond, idx_node, uf.ZERO, mem)
                        if ct != cond and cf != cond:
                            st_t = subst_jstate(st, idx_node, uf.ONE, mem)
                            st_f = subst_jstate(st, idx_node, uf.ZERO, mem)
                            ev_t = st_t.flags.eval_cc(cc)
                            ev_f = st_f.flags.eval_cc(cc)
                            if ev_t is not None and ev_f is not None:
                                dst_t = tk if ev_t else ft
                                dst_f = tk if ev_f else ft
                                tk_bid = register_entry(dst_t[0], dst_t[1], st_t)
                                ft_bid = register_entry(dst_f[0], dst_f[1], st_f)
                            else:
                                tk_bid = register_entry(ins.pc, ins.r14_in, st_t, keep_exact=True)
                                ft_bid = register_entry(ins.pc, ins.r14_in, st_f, keep_exact=True)
                            if tk_bid == ft_bid and tk_bid >= 0:
                                term = {"op": "goto", "target": tk_bid}
                                succs.append(("fall", tk_bid))
                            else:
                                term = {"op": "branch", "cond": br_cond, "true": tk_bid, "false": ft_bid}
                                if tk_bid >= 0:
                                    succs.append(("true", tk_bid))
                                if ft_bid >= 0:
                                    succs.append(("false", ft_bid))
                            done_block = True
                            break

                    tk_st, ft_st = st, st
                    if isinstance(cond, uf.FlagCond) and ((cond.op == "test" and cond.lhs == cond.rhs) or (cond.op == "cmp" and cond.rhs == uf.ZERO)):
                        x = cond.lhs
                        while isinstance(x, uf.Un) and x.op in ("zext8", "zext16", "zext32"):
                            x = x.a
                        if isinstance(x, (uf.Sym, ValRef)):
                            if cond.cc == "e":
                                tk_st = subst_jstate(st, x, uf.ZERO, mem)
                                ft_st = st.copy()
                                ft_st.non_null = st.non_null | {x}
                            elif cond.cc == "ne":
                                tk_st = st.copy()
                                tk_st.non_null = st.non_null | {x}
                                ft_st = subst_jstate(st, x, uf.ZERO, mem)
                    ft_bid = register_entry(ft[0], ft[1], ft_st)
                    tk_bid = register_entry(tk[0], tk[1], tk_st)
                    if tk_bid == ft_bid and tk_bid >= 0:
                        term = {"op": "goto", "target": tk_bid}
                        succs.append(("fall", tk_bid))
                    else:
                        term = {"op": "branch", "cond": cond, "true": tk_bid, "false": ft_bid}
                        if tk_bid >= 0:
                            succs.append(("true", tk_bid))
                        if ft_bid >= 0:
                            succs.append(("false", ft_bid))
                    done_block = True
                    break

            if done_block or next_hop is None:
                break
            cur_pc, cur_r14 = next_hop
            hk = (cur_pc, cur_r14, False)
            if hk in seen_entries:
                use_ex = reads_flags_first(cur_pc, cur_r14)
                ck = st.concrete_key(include_sym_flags=use_ex)
                hit = next((ebid for eck, ebid, _ in seen_entries[hk] if eck == ck), None)
                if hit is not None and hit != bid:
                    term = {"op": "goto", "target": hit}
                    succs.append(("fall", hit))
                    break

        blk["stmts"] = stmts
        blk["exc_edges"] = exc_edges
        blk["term"] = term
        blk["succs"] = succs
        blk["exit_state"] = st
        for _, dst in succs:
            if 0 <= dst < len(sem_blocks):
                pl: list[int] = sem_blocks[dst]["preds"]  # type: ignore[assignment]
                if bid not in pl:
                    pl.append(bid)

    edge_moves_raw: dict[str, dict[str, uf.Expr]] = {}
    for b in sem_blocks:
        src_id = int(b["id"])
        src_exit: Optional[JState] = b["exit_state"]  # type: ignore[assignment]
        if src_exit is None:
            continue
        for _lbl, dst_id in b["succs"]:  # type: ignore[index]
            if not (0 <= dst_id < len(sem_blocks)):
                continue
            dst_entry: JState = sem_blocks[dst_id]["entry_state"]  # type: ignore[assignment]
            moves: dict[str, uf.Expr] = {}
            for r, dv in dst_entry.regs.items():
                if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                    sv = src_exit.regs.get(r, uf.ZERO)
                    if sv != dv:
                        moves[dv.name] = sv
            for x, dv in dst_entry.xmms.items():
                if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                    sv = src_exit.xmms.get(x, uf.ZERO)
                    if sv != dv:
                        moves[dv.name] = sv
            for (off, sz), dv in dst_entry.local.syms.items():
                if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                    sv = src_exit.local.read(off, sz, False)
                    if sv is not None and sv != dv:
                        moves[dv.name] = sv
            if moves:
                edge_moves_raw[f"{src_id}->{dst_id}"] = moves

    raw_blocks: list[dict[str, object]] = []
    exc_edge_moves_raw: dict[str, dict[str, uf.Expr]] = {}
    indy_count = 0
    unresolved_bsm_args = 0
    lambda_calls = 0
    for b in sem_blocks:
        src_id = int(b["id"])
        orig_stmts: list[dict[str, object]] = b["stmts"]  # type: ignore[assignment]
        clean_stmts: list[dict[str, object]] = []
        old_to_new: list[Optional[int]] = []
        for s in orig_stmts:
            op = s.get("op")
            el = False
            if op == "invokedynamic":
                indy_count += 1
                if s.get("bsmOwner") == "java/lang/invoke/LambdaMetafactory":
                    lambda_calls += 1
                for ba in s.get("bsmArgs", []):  # type: ignore[union-attr]
                    if ba.get("t") == "UNKNOWN" or "expr" in ba:
                        unresolved_bsm_args += 1
            elif op == "new_array" and s.get("id") in consumed_arr_cids:
                el = True
            elif op == "array_store":
                arr_e = s.get("arr")
                if isinstance(arr_e, NewArr) and arr_e.cid in consumed_arr_cids:
                    el = True
            elif op == "invoke_static" and s.get("is_box") and s.get("id") in unboxed_box_cids:
                el = True
            if el:
                old_to_new.append(None)
            else:
                old_to_new.append(len(clean_stmts))
                clean_stmts.append(s)

        next_kept: list[Optional[int]] = [None] * len(orig_stmts)
        cur_next: Optional[int] = None
        for idx in range(len(orig_stmts) - 1, -1, -1):
            if old_to_new[idx] is not None:
                cur_next = old_to_new[idx]
            next_kept[idx] = cur_next

        by_ni: dict[int, dict[str, object]] = {}
        for ee in b["exc_edges"]:  # type: ignore[index]
            oi = int(ee["stmt_idx"])
            h_bid = int(ee["handler"])
            if not (0 <= oi < len(orig_stmts)) or not (0 <= h_bid < len(sem_blocks)):
                continue
            ni = next_kept[oi]
            if ni is None:
                continue
            exact = int(ee["call_id"]) == int(clean_stmts[ni].get("id", -999))
            prev = by_ni.get(ni)
            if prev is None or (exact and not bool(prev.get("_exact"))):
                by_ni[ni] = {**ee, "_ni": ni, "_exact": exact}

        remapped_exc: list[dict[str, object]] = []
        for ni in sorted(by_ni):
            ee = by_ni[ni]
            h_bid = int(ee["handler"])
            remapped_exc.append({"stmt_idx": ni, "call_id": ee["call_id"], "handler": h_bid})
            exc_st: Optional[JState] = ee.get("exc_state")  # type: ignore[assignment]
            if exc_st is not None:
                dst_entry = sem_blocks[h_bid]["entry_state"]  # type: ignore[assignment]
                emoves: dict[str, uf.Expr] = {}
                for r, dv in dst_entry.regs.items():
                    if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                        sv = exc_st.regs.get(r, uf.ZERO)
                        if sv != dv:
                            emoves[dv.name] = sv
                for x, dv in dst_entry.xmms.items():
                    if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                        sv = exc_st.xmms.get(x, uf.ZERO)
                        if sv != dv:
                            emoves[dv.name] = sv
                for (off, sz), dv in dst_entry.local.syms.items():
                    if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                        sv = exc_st.local.read(off, sz, False)
                        if sv is not None and sv != dv:
                            emoves[dv.name] = sv
                if emoves:
                    exc_edge_moves_raw[f"{src_id}:{ni}->{h_bid}"] = emoves

        raw_blocks.append({
            "id": src_id, "pc": b["pc"], "is_catch": b["is_catch_handler"],
            "stmts": clean_stmts, "exc_edges": remapped_exc,
            "term": b["term"], "succs": b["succs"], "preds": b["preds"],
        })

    raw_by_id: dict[int, dict[str, object]] = {int(b["id"]): b for b in raw_blocks}
    reachable_ids: set[int] = set()
    bfs: collections.deque[int] = collections.deque([0] if 0 in raw_by_id else [])
    while bfs:
        cur = bfs.popleft()
        if cur in reachable_ids or cur not in raw_by_id:
            continue
        reachable_ids.add(cur)
        cb = raw_by_id[cur]
        for _, dst in cb["succs"]:  # type: ignore[index]
            if int(dst) not in reachable_ids:
                bfs.append(int(dst))
        for ee in cb["exc_edges"]:  # type: ignore[index]
            if int(ee["handler"]) not in reachable_ids:
                bfs.append(int(ee["handler"]))

    raw_blocks = [b for b in raw_blocks if int(b["id"]) in reachable_ids]
    for b in raw_blocks:
        b["preds"] = [p for p in b["preds"] if int(p) in reachable_ids]  # type: ignore[index]

    edge_moves_raw = {
        k: v for k, v in edge_moves_raw.items()
        if int(k.split("->")[0]) in reachable_ids and int(k.split("->")[1]) in reachable_ids
    }
    exc_edge_moves_raw = {
        k: v for k, v in exc_edge_moves_raw.items()
        if int(k.split(":")[0]) in reachable_ids and int(k.split("->")[1]) in reachable_ids
    }

    def _collect_phi_names(obj: object, out: set[str]) -> None:
        stack: list[object] = [obj]
        seen_ids: set[int] = set()
        while stack:
            cur = stack.pop()
            if isinstance(cur, uf.Sym):
                if cur.name.startswith("phi_"):
                    out.add(cur.name)
                continue
            if isinstance(cur, uf.Expr):
                oid = id(cur)
                if oid in seen_ids:
                    continue
                seen_ids.add(oid)
                if isinstance(cur, NewArr):
                    stack.append(cur.length)
                elif isinstance(cur, BoxVal):
                    stack.append(cur.val)
                elif isinstance(cur, uf.Un):
                    stack.append(cur.a)
                elif isinstance(cur, uf.Bin):
                    stack.extend((cur.a, cur.b))
                elif isinstance(cur, uf.Ternary):
                    stack.extend((cur.a, cur.b, cur.c))
                elif isinstance(cur, uf.FlagCond):
                    stack.extend((cur.lhs, cur.rhs))
                elif isinstance(cur, uf.MemLoad):
                    stack.append(cur.addr)
            elif isinstance(cur, dict):
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)

    live_phis: set[str] = set()
    for b in raw_blocks:
        _collect_phi_names(b["stmts"], live_phis)
        _collect_phi_names(b["term"], live_phis)
    while True:
        added = 0
        for mv_map in (edge_moves_raw, exc_edge_moves_raw):
            for mvs in mv_map.values():
                for pname, rhs in mvs.items():
                    if pname in live_phis:
                        before = len(live_phis)
                        _collect_phi_names(rhs, live_phis)
                        added += len(live_phis) - before
        if added == 0:
            break
    edge_moves_raw = {k: v for k, v in ((k, {p: v for p, v in mvs.items() if p in live_phis}) for k, mvs in edge_moves_raw.items()) if v}
    exc_edge_moves_raw = {k: v for k, v in ((k, {p: v for p, v in mvs.items() if p in live_phis}) for k, mvs in exc_edge_moves_raw.items()) if v}

    indy_count = sum(1 for b in raw_blocks for s in b["stmts"] if s.get("op") == "invokedynamic")  # type: ignore[union-attr]
    lambda_calls = sum(
        1 for b in raw_blocks for s in b["stmts"]  # type: ignore[union-attr]
        if s.get("op") == "invokedynamic" and s.get("bsmOwner") == "java/lang/invoke/LambdaMetafactory"
    )
    unresolved_bsm_args = sum(
        1 for b in raw_blocks for s in b["stmts"] if s.get("op") == "invokedynamic"  # type: ignore[union-attr]
        for ba in s.get("bsmArgs", []) if ba.get("t") == "UNKNOWN" or "expr" in ba
    )

    enc = ExprPoolEncoder()
    reg_blocks = enc.register_obj(raw_blocks)
    reg_edge_moves = enc.register_obj(edge_moves_raw)
    reg_exc_edge_moves = enc.register_obj(exc_edge_moves_raw)
    reg_cs_specs = enc.register_obj({hex(k): v for k, v in callsite_specs.items()})
    out_blocks = enc.finalize_obj(reg_blocks)
    edge_moves = enc.finalize_obj(reg_edge_moves)
    exc_edge_moves = enc.finalize_obj(reg_exc_edge_moves)
    cs_specs_json = enc.finalize_obj(reg_cs_specs)

    return {
        "sig": sig,
        "owner": binding["owner"],
        "name": binding["name"],
        "desc": binding["desc"],
        "is_static": is_static,
        "kind": binding["kind"],
        "vm_index": int(binding["vm_index"]),
        "sem_blocks": len(out_blocks),
        "indy_count": indy_count,
        "lambda_calls": lambda_calls,
        "unresolved_bsm_args": unresolved_bsm_args,
        "array_region_count": array_region_count,
        "try_catch_count": try_catch_count,
        "jni_calls": dict(jni_counts.most_common()),
        "unknown_jni": sorted(set(unknown_jni)),
        "strings": list(dict.fromkeys(strings_seen)),
        "class_refs": sorted(class_refs),
        "method_refs": sorted(method_refs),
        "field_refs": sorted(field_refs),
        "errors": errors,
        "truncated": truncated,
        "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        "expr_pool": enc.pool,
        "blocks": out_blocks,
        "edge_moves": edge_moves,
        "exc_edge_moves": exc_edge_moves,
        "callsite_specs": cs_specs_json,
    }


def extract_all_methods_ir(
    mem: uf.StaticMemory,
    specs: dict[int, VmSpec],
    bindings: list[dict[str, object]],
) -> dict[str, object]:
    cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    methods_out: list[dict[str, object]] = []
    tot_blk = tot_indy = tot_lam = tot_unres_bsm = tot_err = tot_trunc = tot_reg = tot_tc = 0
    all_unk_jni: set[str] = set()
    arg_slot_cnt = 0
    stk_uf_cnt = 0

    for b in bindings:
        m = extract_method_ir(mem, cs, specs[int(b["vm_index"])], b)
        methods_out.append(m)
        tot_blk += int(m["sem_blocks"])
        tot_indy += int(m["indy_count"])
        tot_lam += int(m["lambda_calls"])
        tot_unres_bsm += int(m["unresolved_bsm_args"])
        tot_err += len(m["errors"])  # type: ignore[arg-type]
        tot_trunc += int(m["truncated"])
        tot_reg += int(m["array_region_count"])
        tot_tc += int(m["try_catch_count"])
        all_unk_jni.update(m["unknown_jni"])  # type: ignore[arg-type]
        js = json.dumps(m["blocks"], ensure_ascii=False)
        arg_slot_cnt += js.count("arg_slot_")
        stk_uf_cnt += js.count("stk_underflow")

    summary = {
        "method_count": len(methods_out),
        "total_sem_blocks": tot_blk,
        "total_indy": tot_indy,
        "total_lambda": tot_lam,
        "total_unresolved_bsm_args": tot_unres_bsm,
        "total_errors": tot_err,
        "total_truncated": tot_trunc,
        "total_array_region_non1": tot_reg,
        "total_try_catch": tot_tc,
        "unknown_jni": sorted(all_unk_jni),
        "arg_slot_count": arg_slot_cnt,
        "stk_underflow_count": stk_uf_cnt,
    }
    return {"summary": summary, "methods": methods_out}


def format_method_report(m: dict[str, object]) -> str:
    lines = [
        f"==================== {m['sig']} (VM#{m['vm_index']}, blk={m['sem_blocks']}, indy={m['indy_count']}, "
        f"lambda={m['lambda_calls']}, try={m['try_catch_count']}, trunc={m['truncated']}, err={len(m['errors'])}) ===================="
    ]
    lines.append(f"  strings ({len(m['strings'])}): {m['strings'][:12]}")
    if m["unknown_jni"]:
        lines.append(f"  unknown_jni: {m['unknown_jni']}")
    for b in m["blocks"]:  # type: ignore[union-attr]
        tag = " [CATCH]" if b["is_catch"] else ""
        lines.append(f"  B{b['id']} ({b['pc']}){tag}:")
        for s in b["stmts"]:
            if s.get("elided"):
                continue
            if s["op"] == "invokedynamic":
                lines.append(f"    v{s['id']} = INDY {s['bsmOwner']}.{s['bsmName']}({s['bsmArgs']}) :: {s['name']}{s['desc']} args={s['args']}")
            else:
                lines.append(f"    {s}")
        if b["exc_edges"]:
            lines.append(f"    EXC_EDGES: {b['exc_edges']}")
        if b["term"]:
            lines.append(f"    TERM: {b['term']}")
    if m["edge_moves"]:
        lines.append(f"  EDGE_MOVES keys: {list(m['edge_moves'].keys())[:10]} (total={len(m['edge_moves'])})")
    return "\n".join(lines) + "\n"
