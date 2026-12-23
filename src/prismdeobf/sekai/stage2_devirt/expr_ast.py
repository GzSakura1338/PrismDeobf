from __future__ import annotations

import dataclasses
from typing import Optional

from prismdeobf.runtime import jni_function_names

from ..config import DEFAULT_SEKAI_LAYOUT
from .vm_devirt import MASK64

HEAP_BASE = DEFAULT_SEKAI_LAYOUT.heap_base
DATA_BASE = DEFAULT_SEKAI_LAYOUT.data_base
DATA_SIZE = DEFAULT_SEKAI_LAYOUT.data_size
JNI_STUB_BASE = DEFAULT_SEKAI_LAYOUT.jni_stub_base
ANTI_TAMPER_VA = DEFAULT_SEKAI_LAYOUT.anti_tamper_va
MEMCPY_HELPER_VA = DEFAULT_SEKAI_LAYOUT.memcpy_helper_va

JNI_NAMES = jni_function_names()
WIDTH_MASK = {8: 0xFF, 16: 0xFFFF, 32: 0xFFFFFFFF, 64: MASK64}


def _sval(v: int, w: int) -> int:
    m = WIDTH_MASK[w]
    v &= m
    sign = 1 << (w - 1)
    return v - (1 << w) if (v & sign) else v


def _mask(v: int, w: int) -> int:
    return v & WIDTH_MASK[w]


class Expr:
    __slots__ = ()


@dataclasses.dataclass(frozen=True, slots=True)
class Const(Expr):
    v: int

    def __str__(self) -> str:
        sv = _sval(self.v, 64)
        if -16 < sv < 16:
            return str(sv)
        return hex(self.v)


@dataclasses.dataclass(frozen=True, slots=True)
class Sym(Expr):
    name: str

    def __str__(self) -> str:
        return self.name


@dataclasses.dataclass(frozen=True, slots=True)
class Handle(Expr):
    kind: str
    label: str

    def __str__(self) -> str:
        return f"<{self.kind}:{self.label}>"


@dataclasses.dataclass(frozen=True, slots=True)
class JniFn(Expr):
    idx: int
    name: str

    def __str__(self) -> str:
        return f"JNI::{self.name}"


@dataclasses.dataclass(frozen=True, slots=True)
class StackPtr(Expr):
    off: int

    def __str__(self) -> str:
        return f"sp{self.off:+#x}" if self.off else "sp"


@dataclasses.dataclass(frozen=True, slots=True)
class Un(Expr):
    op: str
    a: Expr
    w: int = 64

    def __str__(self) -> str:
        if self.op == "not":
            return f"~({self.a})"
        if self.op == "neg":
            return f"-({self.a})"
        return f"{self.op}{'' if self.w == 64 else self.w}({self.a})"


@dataclasses.dataclass(frozen=True, slots=True)
class Bin(Expr):
    op: str
    a: Expr
    b: Expr
    w: int = 64

    def __str__(self) -> str:
        sym = {
            "add": "+", "sub": "-", "and": "&", "or": "|", "xor": "^",
            "shl": "<<", "shr": ">>u", "sar": ">>s", "imul": "*", "mul": "*u",
        }.get(self.op)
        if sym:
            return f"({self.a} {sym} {self.b})"
        return f"{self.op}{'' if self.w == 64 else self.w}({self.a}, {self.b})"


@dataclasses.dataclass(frozen=True, slots=True)
class FlagCond(Expr):
    cc: str
    op: str
    lhs: Expr
    rhs: Expr
    w: int = 64

    def __str__(self) -> str:
        if self.op == "test" and self.lhs == self.rhs:
            if self.cc == "e":
                return f"({self.lhs} == 0)"
            if self.cc == "ne":
                return f"({self.lhs} != 0)"
        if self.op == "cmp":
            cmp_s = {
                "e": "==", "ne": "!=", "l": "<s", "ge": ">=s", "le": "<=s", "g": ">s",
                "b": "<u", "ae": ">=u", "be": "<=u", "a": ">u",
            }.get(self.cc)
            if cmp_s:
                return f"({self.lhs} {cmp_s} {self.rhs})"
        return f"flag_{self.cc}({self.op}{self.w}({self.lhs}, {self.rhs}))"


@dataclasses.dataclass(frozen=True, slots=True)
class Ternary(Expr):
    op: str
    a: Expr
    b: Expr
    c: Expr
    w: int = 64

    def __str__(self) -> str:
        if self.op == "cmovne":
            return f"({self.c} ? {self.b} : {self.a})"
        return f"{self.op}({self.a}, {self.b}, {self.c})"


@dataclasses.dataclass(frozen=True, slots=True)
class MemLoad(Expr):
    addr: Expr
    w: int
    signed: bool = False

    def __str__(self) -> str:
        tag = f"{self.w}{'s' if self.signed else 'z' if self.w < 64 else ''}"
        return f"mem{tag}[{self.addr}]"


ZERO = Const(0)
ONE = Const(1)


def _expr_str(e: Expr, max_depth: int = 10, max_nodes: int = 80) -> str:
    budget = [max_nodes]

    def go(x: Expr, d: int) -> str:
        budget[0] -= 1
        if budget[0] <= 0 or d <= 0:
            return "..."
        if isinstance(x, (Const, Sym, Handle, JniFn, StackPtr)):
            return str(x)
        if isinstance(x, Un):
            if x.op == "not":
                return f"~({go(x.a, d - 1)})"
            if x.op == "neg":
                return f"-({go(x.a, d - 1)})"
            return f"{x.op}{'' if x.w == 64 else x.w}({go(x.a, d - 1)})"
        if isinstance(x, Bin):
            sym = {
                "add": "+", "sub": "-", "and": "&", "or": "|", "xor": "^",
                "shl": "<<", "shr": ">>u", "sar": ">>s", "imul": "*", "mul": "*u",
            }.get(x.op)
            if sym:
                return f"({go(x.a, d - 1)} {sym} {go(x.b, d - 1)})"
            return f"{x.op}{'' if x.w == 64 else x.w}({go(x.a, d - 1)}, {go(x.b, d - 1)})"
        if isinstance(x, FlagCond):
            if x.op == "test" and x.lhs == x.rhs:
                if x.cc == "e":
                    return f"({go(x.lhs, d - 1)} == 0)"
                if x.cc == "ne":
                    return f"({go(x.lhs, d - 1)} != 0)"
            if x.op == "cmp":
                cmp_s = {
                    "e": "==", "ne": "!=", "l": "<s", "ge": ">=s", "le": "<=s", "g": ">s",
                    "b": "<u", "ae": ">=u", "be": "<=u", "a": ">u",
                }.get(x.cc)
                if cmp_s:
                    return f"({go(x.lhs, d - 1)} {cmp_s} {go(x.rhs, d - 1)})"
            return f"flag_{x.cc}({x.op}{x.w}({go(x.lhs, d - 1)}, {go(x.rhs, d - 1)}))"
        if isinstance(x, Ternary):
            if x.op == "cmovne":
                return f"({go(x.c, d - 1)} ? {go(x.b, d - 1)} : {go(x.a, d - 1)})"
            return f"{x.op}({go(x.a, d - 1)}, {go(x.b, d - 1)}, {go(x.c, d - 1)})"
        if isinstance(x, MemLoad):
            tag = f"{x.w}{'s' if x.signed else 'z' if x.w < 64 else ''}"
            return f"mem{tag}[{go(x.addr, d - 1)}]"
        return str(x)

    return go(e, max_depth)


def _node_count(e: Expr, limit: int = 40) -> int:
    if isinstance(e, (Const, Sym, Handle, JniFn, StackPtr)):
        return 1
    if isinstance(e, Un) and e.op == "not":
        return 1 + _node_count(e.a, limit - 1)
    if isinstance(e, Bin) and e.op in ("and", "or", "xor"):
        l = _node_count(e.a, limit - 1)
        if l >= limit:
            return limit + 1
        return 1 + l + _node_count(e.b, limit - 1 - l)
    return 1


def _collect_bool_leaves(e: Expr, leaves: list[Expr]) -> bool:
    if isinstance(e, Const):
        return True
    if isinstance(e, Un) and e.op == "not":
        return _collect_bool_leaves(e.a, leaves)
    if isinstance(e, Bin) and e.op in ("and", "or", "xor"):
        return _collect_bool_leaves(e.a, leaves) and _collect_bool_leaves(e.b, leaves)
    if e in leaves:
        return True
    if len(leaves) >= 2:
        return False
    leaves.append(e)
    return True


def _eval_bool_tt(e: Expr, x: Expr, y: Optional[Expr], m: int) -> tuple[int, int, int, int]:
    if isinstance(e, Const):
        c = e.v & m
        return (c, c, c, c)
    if e == x:
        return (0, 0, m, m)
    if y is not None and e == y:
        return (0, m, 0, m)
    if isinstance(e, Un) and e.op == "not":
        t = _eval_bool_tt(e.a, x, y, m)
        return ((~t[0]) & m, (~t[1]) & m, (~t[2]) & m, (~t[3]) & m)
    assert isinstance(e, Bin)
    a = _eval_bool_tt(e.a, x, y, m)
    b = _eval_bool_tt(e.b, x, y, m)
    if e.op == "and":
        return (a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3])
    if e.op == "or":
        return (a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3])
    return (a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3])


def _check_jni_const(v: int, jni_stub_base: int = JNI_STUB_BASE) -> Optional[JniFn]:
    if jni_stub_base <= v < jni_stub_base + len(JNI_NAMES) * 16 and (v - jni_stub_base) % 16 == 0:
        idx = (v - jni_stub_base) // 16
        return JniFn(idx, JNI_NAMES[idx])
    return None


def _try_bool_canon(e: Expr, w: int, jni_stub_base: int = JNI_STUB_BASE) -> Optional[Expr]:
    if not ((isinstance(e, Un) and e.op == "not") or (isinstance(e, Bin) and e.op in ("and", "or", "xor"))):
        return None
    if _node_count(e, 48) > 48:
        return None
    leaves: list[Expr] = []
    if not _collect_bool_leaves(e, leaves) or not leaves:
        return None
    m = WIDTH_MASK[w]
    x = leaves[0]
    y = leaves[1] if len(leaves) == 2 else None
    t = _eval_bool_tt(e, x, y, m)
    if t[0] == t[1] == t[2] == t[3]:
        cv = t[0] & MASK64
        if w == 64:
            jf = _check_jni_const(cv, jni_stub_base)
            if jf is not None:
                return jf
        return Const(cv)
    if t == (0, 0, m, m):
        return x
    if t == (m, m, 0, 0):
        return Un("not", x, w)
    if y is None:
        return None
    if t == (0, m, 0, m):
        return y
    if t == (m, 0, m, 0):
        return Un("not", y, w)
    if t == (0, m, m, 0):
        return Bin("xor", x, y, w)
    if t == (m, 0, 0, m):
        return Un("not", Bin("xor", x, y, w), w)
    if t == (0, 0, 0, m):
        return Bin("and", x, y, w)
    if t == (m, m, m, 0):
        return Un("not", Bin("and", x, y, w), w)
    if t == (0, m, m, m):
        return Bin("or", x, y, w)
    if t == (m, 0, 0, 0):
        return Un("not", Bin("or", x, y, w), w)
    if t == (0, 0, m, 0):
        return Bin("and", x, Un("not", y, w), w)
    if t == (0, m, 0, 0):
        return Bin("and", Un("not", x, w), y, w)
    if t == (m, 0, m, m):
        return Bin("or", x, Un("not", y, w), w)
    if t == (m, m, 0, m):
        return Bin("or", Un("not", x, w), y, w)
    return None


def _unwrap_zext(e: Expr, w: int) -> Expr:
    while isinstance(e, Un) and e.op in ("zext32", "zext16", "zext8"):
        ew = int(e.op[4:])
        if ew >= w:
            e = e.a
        else:
            break
    return e


def _unwrap_any_zext32(e: Expr) -> Expr:
    while isinstance(e, Un) and e.op == "zext32":
        e = e.a
    return e


def _match_two_times_and(e: Expr) -> Optional[tuple[Expr, Expr]]:
    e = _unwrap_any_zext32(e)
    inner: Optional[Expr] = None
    if isinstance(e, Bin) and e.op == "shl" and isinstance(e.b, Const) and e.b.v == 1:
        inner = e.a
    elif isinstance(e, Bin) and e.op == "add":
        ea = _unwrap_any_zext32(e.a)
        eb = _unwrap_any_zext32(e.b)
        if ea == eb:
            inner = ea
    elif isinstance(e, Bin) and e.op in ("mul", "imul"):
        if isinstance(e.b, Const) and e.b.v == 2:
            inner = e.a
        elif isinstance(e.a, Const) and e.a.v == 2:
            inner = e.b
    if inner is None:
        return None
    inner = _unwrap_any_zext32(inner)
    if isinstance(inner, Bin) and inner.op == "and":
        return (_unwrap_any_zext32(inner.a), _unwrap_any_zext32(inner.b))
    return None


def _is_two_times(e: Expr, target: Expr) -> bool:
    e = _unwrap_any_zext32(e)
    target = _unwrap_any_zext32(target)
    if isinstance(e, Bin) and e.op == "shl" and isinstance(e.b, Const) and e.b.v == 1:
        if _unwrap_any_zext32(e.a) == target:
            return True
    if isinstance(e, Bin) and e.op == "add":
        ea = _unwrap_any_zext32(e.a)
        eb = _unwrap_any_zext32(e.b)
        if ea == target and eb == target:
            return True
    if isinstance(e, Bin) and e.op in ("mul", "imul"):
        if isinstance(e.b, Const) and e.b.v == 2 and _unwrap_any_zext32(e.a) == target:
            return True
        if isinstance(e.a, Const) and e.a.v == 2 and _unwrap_any_zext32(e.b) == target:
            return True
    return False


def _match_nand_xor(lhs: Expr, rhs: Expr, w: int) -> Optional[Expr]:
    if not (isinstance(lhs, Un) and lhs.op == "not" and isinstance(lhs.a, Bin) and lhs.a.op == "and"):
        return None
    if not (isinstance(rhs, Un) and rhs.op == "not" and isinstance(rhs.a, Bin) and rhs.a.op == "and"):
        return None
    la, lb = lhs.a.a, lhs.a.b
    ra, rb = rhs.a.a, rhs.a.b
    for x1, n1 in ((la, lb), (lb, la)):
        if isinstance(n1, Un) and n1.op == "not" and isinstance(n1.a, Bin) and n1.a.op == "and":
            for x2, n2 in ((ra, rb), (rb, ra)):
                if n2 == n1 and {x1, x2} == {n1.a.a, n1.a.b}:
                    return mk_bin("xor", x1, x2, w)
    return None


def _match_mba_add_or(lhs: Expr, rhs: Expr, w: int) -> Optional[Expr]:
    for xo, an in ((lhs, rhs), (rhs, lhs)):
        x = _unwrap_any_zext32(xo) if w <= 32 else xo
        n = _unwrap_any_zext32(an) if w <= 32 else an
        if isinstance(x, Bin) and x.op == "xor" and isinstance(n, Bin) and n.op == "and":
            if {_unwrap_any_zext32(x.a), _unwrap_any_zext32(x.b)} == {_unwrap_any_zext32(n.a), _unwrap_any_zext32(n.b)}:
                return mk_bin("or", _unwrap_zext(x.a, w), _unwrap_zext(x.b, w), w)
    return None


def _match_mba_sub_and(lhs: Expr, rhs: Expr, w: int) -> Optional[Expr]:
    l = _unwrap_any_zext32(lhs) if w <= 32 else lhs
    r = _unwrap_any_zext32(rhs) if w <= 32 else rhs
    if isinstance(l, Bin) and l.op == "add" and isinstance(r, Bin) and r.op == "or":
        if {_unwrap_any_zext32(l.a), _unwrap_any_zext32(l.b)} == {_unwrap_any_zext32(r.a), _unwrap_any_zext32(r.b)}:
            return mk_bin("and", _unwrap_zext(l.a, w), _unwrap_zext(l.b, w), w)
    return None


def _known_zero_under_mask(e: Expr, mask: int) -> bool:
    if mask == 0:
        return True
    if isinstance(e, Const):
        return (e.v & mask) == 0
    if isinstance(e, Un):
        if e.op == "zext8":
            return (mask & 0xFF) == 0
        if e.op == "zext16":
            return (mask & 0xFFFF) == 0
        if e.op == "zext32":
            return (mask & 0xFFFFFFFF) == 0
    if isinstance(e, Bin):
        if e.w == 32 and (mask & 0xFFFFFFFF) == 0:
            return True
        if e.op == "and":
            if isinstance(e.b, Const) and (e.b.v & mask) == 0:
                return True
            if isinstance(e.a, Const) and (e.a.v & mask) == 0:
                return True
        if e.op == "shl" and isinstance(e.b, Const):
            sh = e.b.v & (63 if e.w == 64 else 31)
            if sh >= 64 or (mask & (~((1 << sh) - 1) & MASK64)) == 0:
                return True
    return False


def _match_mba_sub_masked(lhs: Expr, rhs: Expr, w: int) -> Optional[Expr]:
    l = _unwrap_any_zext32(lhs) if w <= 32 else lhs
    r = _unwrap_any_zext32(rhs) if w <= 32 else rhs
    if not (isinstance(l, Bin) and l.op == "and" and isinstance(r, Bin) and r.op == "and"):
        return None
    for la, lb in ((_unwrap_any_zext32(l.a), _unwrap_any_zext32(l.b)), (_unwrap_any_zext32(l.b), _unwrap_any_zext32(l.a))):
        if not (isinstance(lb, Un) and lb.op == "not"):
            continue
        b_inner = _unwrap_any_zext32(lb.a)
        for ra, rb in ((_unwrap_any_zext32(r.a), _unwrap_any_zext32(r.b)), (_unwrap_any_zext32(r.b), _unwrap_any_zext32(r.a))):
            if isinstance(ra, Un) and ra.op == "not" and _unwrap_any_zext32(ra.a) == la and rb == b_inner:
                return mk_bin("sub", _unwrap_zext(la, w), _unwrap_zext(b_inner, w), w)
    return None


def mk_un(op: str, a: Expr, w: int = 64, *, jni_stub_base: int = JNI_STUB_BASE) -> Expr:
    m = WIDTH_MASK[w]
    if isinstance(a, Const):
        v = a.v & m
        if op == "not":
            return Const((~v) & m)
        if op == "neg":
            return Const((-v) & m)
        if op == "inc":
            return Const((v + 1) & m)
        if op == "dec":
            return Const((v - 1) & m)
        if op == "zext8":
            return Const(v & 0xFF)
        if op == "zext16":
            return Const(v & 0xFFFF)
        if op == "zext32":
            return Const(v & 0xFFFFFFFF)
        if op == "sext8":
            return Const(_sval(v, 8) & MASK64)
        if op == "sext16":
            return Const(_sval(v, 16) & MASK64)
        if op == "sext32":
            return Const(_sval(v, 32) & MASK64)
        if op == "bswap32":
            return Const(int.from_bytes((v & 0xFFFFFFFF).to_bytes(4, "little"), "big"))
        if op == "bswap64":
            return Const(int.from_bytes((v & MASK64).to_bytes(8, "little"), "big"))
        if op == "popcnt":
            return Const(bin(v).count("1"))
        if op == "cdq":
            return Const(0xFFFFFFFF if (v & 0x80000000) else 0)
        if op == "cqo":
            return Const(MASK64 if (v & (1 << 63)) else 0)
        if op == "cwd":
            return Const(0xFFFF if (v & 0x8000) else 0)
    if op == "not":
        if isinstance(a, Un) and a.op == "not" and a.w == w:
            return a.a
        if isinstance(a, Bin) and a.op == "and":
            nx = _match_nand_xor(a.a, a.b, w)
            if nx is not None:
                return nx
        cand = _try_bool_canon(Un("not", a, w), w, jni_stub_base)
        if cand is not None:
            return cand
    if op == "neg" and isinstance(a, Un) and a.op == "neg" and a.w == w:
        return a.a
    if op in ("zext8", "zext16", "zext32"):
        zw = int(op[4:])
        zm = WIDTH_MASK[zw]
        if isinstance(a, Un) and a.op == op:
            return a
        if isinstance(a, FlagCond):
            return a
        if isinstance(a, MemLoad) and not a.signed:
            if (zw == 8 and a.w == 8) or (zw == 16 and a.w <= 16) or (zw == 32 and a.w <= 32):
                return a
        if zw == 32 and isinstance(a, Un) and a.op in ("zext8", "zext16"):
            return a
        if zw == 16 and isinstance(a, Un) and a.op == "zext8":
            return a
        if zw == 32 and isinstance(a, Bin) and a.w == 32:
            return a
        if isinstance(a, Bin) and a.op == "and":
            if isinstance(a.b, Const):
                cm = a.b.v & zm
                if cm == 0:
                    return ZERO
                if cm == zm:
                    return mk_un(op, a.a, 64)
            elif isinstance(a.a, Const):
                cm = a.a.v & zm
                if cm == 0:
                    return ZERO
                if cm == zm:
                    return mk_un(op, a.b, 64)
        if isinstance(a, Bin) and a.op == "or":
            if zw == 32:
                if isinstance(a.b, Bin) and a.b.op == "shl" and isinstance(a.b.b, Const) and a.b.b.v >= 32:
                    return mk_un("zext32", a.a, 64)
                if isinstance(a.a, Bin) and a.a.op == "shl" and isinstance(a.a.b, Const) and a.a.b.v >= 32:
                    return mk_un("zext32", a.b, 64)
            return mk_bin("or", mk_un(op, a.a, 64), mk_un(op, a.b, 64), zw)
        if zw == 32 and isinstance(a, Bin) and a.op == "add":
            folded32 = mk_bin("add", mk_un("zext32", a.a, 64), mk_un("zext32", a.b, 64), 32)
            if not (isinstance(folded32, Bin) and folded32.op == "add"):
                return mk_un("zext32", folded32, 64)
            aa32 = _unwrap_any_zext32(a.a)
            bb32 = _unwrap_any_zext32(a.b)
            if isinstance(aa32, Bin) and aa32.op == "xor":
                pq = _match_two_times_and(bb32)
                if pq is not None and {pq[0], pq[1]} == {_unwrap_any_zext32(aa32.a), _unwrap_any_zext32(aa32.b)}:
                    return mk_un("zext32", mk_bin("add", _unwrap_zext(aa32.a, 32), _unwrap_zext(aa32.b, 32), 32), 64)
            if isinstance(bb32, Bin) and bb32.op == "xor":
                pq = _match_two_times_and(aa32)
                if pq is not None and {pq[0], pq[1]} == {_unwrap_any_zext32(bb32.a), _unwrap_any_zext32(bb32.b)}:
                    return mk_un("zext32", mk_bin("add", _unwrap_zext(bb32.a, 32), _unwrap_zext(bb32.b, 32), 32), 64)
            mba_or = _match_mba_add_or(aa32, bb32, 32)
            if mba_or is not None:
                return mk_un("zext32", mba_or, 64)
            if isinstance(bb32, Const) and (bb32.v & 0xFFFFFFFF) == 1 and isinstance(aa32, Un) and aa32.op == "not":
                return mk_un("zext32", mk_un("neg", _unwrap_zext(aa32.a, 32), 32), 64)
            if isinstance(aa32, Const) and (aa32.v & 0xFFFFFFFF) == 1 and isinstance(bb32, Un) and bb32.op == "not":
                return mk_un("zext32", mk_un("neg", _unwrap_zext(bb32.a, 32), 32), 64)
        if zw == 32 and isinstance(a, Bin) and a.op == "sub":
            aa32 = _unwrap_any_zext32(a.a)
            bb32 = _unwrap_any_zext32(a.b)
            mba_and = _match_mba_sub_and(aa32, bb32, 32)
            if mba_and is not None:
                return mk_un("zext32", mba_and, 64)
            mba_sub = _match_mba_sub_masked(aa32, bb32, 32)
            if mba_sub is not None:
                return mk_un("zext32", mba_sub, 64)
            if isinstance(aa32, Bin) and aa32.op == "xor":
                pq = _match_two_times_and(bb32)
                if pq is not None:
                    xa, xb = _unwrap_any_zext32(aa32.a), _unwrap_any_zext32(aa32.b)
                    p, q = pq
                    for not_op, oth_op in ((p, q), (q, p)):
                        if isinstance(not_op, Un) and not_op.op == "not":
                            inner = _unwrap_any_zext32(not_op.a)
                            if inner == xa and oth_op == xb:
                                return mk_un("zext32", mk_bin("sub", _unwrap_zext(aa32.a, 32), _unwrap_zext(aa32.b, 32), 32), 64)
                            if inner == xb and oth_op == xa:
                                return mk_un("zext32", mk_bin("sub", _unwrap_zext(aa32.b, 32), _unwrap_zext(aa32.a, 32), 32), 64)
        if zw == 32 and isinstance(a, Bin) and a.op == "shl" and isinstance(a.b, Const) and a.b.v >= 32:
            return ZERO
        if zw == 32 and isinstance(a, Bin) and a.op == "shr" and isinstance(a.b, Const) and isinstance(a.a, Bin) and a.a.op == "shl" and isinstance(a.a.b, Const):
            sh_l, sh_r = a.a.b.v, a.b.v
            if sh_l > sh_r and sh_l == 32:
                return mk_bin("shl", mk_un("zext32", a.a.a, 64), Const(sh_l - sh_r), 32)
            if sh_l == sh_r and sh_l in (32, 48, 56):
                return mk_un(f"zext{64 - sh_l}", a.a.a, 64)
    if op == "sext32" and isinstance(a, Bin) and a.op == "or" and a.w == 64:
        if _known_zero_under_mask(a.a, 0xFFFFFFFF):
            return mk_un("sext32", a.b, 64)
        if _known_zero_under_mask(a.b, 0xFFFFFFFF):
            return mk_un("sext32", a.a, 64)
    if op == "inc":
        return mk_bin("add", a, ONE, w)
    if op == "dec":
        return mk_bin("sub", a, ONE, w)
    return Un(op, a, w)


def mk_bin(op: str, a: Expr, b: Expr, w: int = 64, *, jni_stub_base: int = JNI_STUB_BASE) -> Expr:
    m = WIDTH_MASK[w]
    if isinstance(a, Const) and isinstance(b, Const):
        x, y = a.v & m, b.v & m
        res: Optional[int] = None
        if op == "add":
            res = (x + y) & m
        elif op == "sub":
            res = (x - y) & m
        elif op == "and":
            res = x & y
        elif op == "or":
            res = x | y
        elif op == "xor":
            res = x ^ y
            jf = _check_jni_const(res, jni_stub_base)
            if jf is not None and w == 64:
                return jf
        elif op == "shl":
            sh = y & (63 if w == 64 else 31)
            res = (x << sh) & m
        elif op == "shr":
            sh = y & (63 if w == 64 else 31)
            res = x >> sh
        elif op == "sar":
            sh = y & (63 if w == 64 else 31)
            res = (_sval(x, w) >> sh) & m
        elif op == "rol":
            sh = y & (w - 1)
            res = ((x << sh) | (x >> (w - sh))) & m if sh else x
        elif op == "ror":
            sh = y & (w - 1)
            res = ((x >> sh) | (x << (w - sh))) & m if sh else x
        elif op in ("mul", "imul"):
            res = (x * y) & m
        elif op == "bsf":
            res = ((y & -y).bit_length() - 1) if y else x
        elif op == "bsr":
            res = (y.bit_length() - 1) if y else x
        if res is not None:
            return Const(res)

    if op == "add":
        if isinstance(a, StackPtr) and isinstance(b, Const):
            return StackPtr(a.off + _sval(b.v, 64))
        if isinstance(b, StackPtr) and isinstance(a, Const):
            return StackPtr(b.off + _sval(a.v, 64))
        if isinstance(b, Const) and _mask(b.v, w) == 0:
            return a
        if isinstance(a, Const) and _mask(a.v, w) == 0:
            return b
        if isinstance(a, Bin) and a.op == "add" and a.w == w and isinstance(a.b, Const) and isinstance(b, Const):
            return mk_bin("add", a.a, Const((a.b.v + b.v) & m), w)
        if isinstance(a, Bin) and a.op == "sub" and a.w == w and isinstance(a.b, Const) and isinstance(b, Const):
            return mk_bin("add", a.a, Const((b.v - a.b.v) & m), w)
        aa = _unwrap_any_zext32(a) if w <= 32 else a
        bb = _unwrap_any_zext32(b) if w <= 32 else b
        if isinstance(aa, Bin) and aa.op == "xor":
            pq = _match_two_times_and(bb)
            if pq is not None and {pq[0], pq[1]} == {_unwrap_any_zext32(aa.a), _unwrap_any_zext32(aa.b)}:
                return mk_bin("add", _unwrap_zext(aa.a, w), _unwrap_zext(aa.b, w), w)
        if isinstance(bb, Bin) and bb.op == "xor":
            pq = _match_two_times_and(aa)
            if pq is not None and {pq[0], pq[1]} == {_unwrap_any_zext32(bb.a), _unwrap_any_zext32(bb.b)}:
                return mk_bin("add", _unwrap_zext(bb.a, w), _unwrap_zext(bb.b, w), w)
        if isinstance(aa, Bin) and aa.op == "or" and isinstance(bb, Bin) and bb.op == "and" and {_unwrap_any_zext32(aa.a), _unwrap_any_zext32(aa.b)} == {_unwrap_any_zext32(bb.a), _unwrap_any_zext32(bb.b)}:
            return mk_bin("add", _unwrap_zext(aa.a, w), _unwrap_zext(aa.b, w), w)
        if isinstance(bb, Bin) and bb.op == "or" and isinstance(aa, Bin) and aa.op == "and" and {_unwrap_any_zext32(aa.a), _unwrap_any_zext32(aa.b)} == {_unwrap_any_zext32(bb.a), _unwrap_any_zext32(bb.b)}:
            return mk_bin("add", _unwrap_zext(aa.a, w), _unwrap_zext(aa.b, w), w)
        mba_or = _match_mba_add_or(aa, bb, w)
        if mba_or is not None:
            return mba_or
        if isinstance(b, Const) and (b.v & m) == 1 and isinstance(aa, Un) and aa.op == "not":
            return mk_un("neg", _unwrap_zext(aa.a, w), w)
        if isinstance(a, Const) and (a.v & m) == 1 and isinstance(bb, Un) and bb.op == "not":
            return mk_un("neg", _unwrap_zext(bb.a, w), w)
        if isinstance(b, Const) and b.v == 1 and isinstance(a, Bin) and a.op == "add" and isinstance(a.b, Un) and a.b.op == "not":
            return mk_bin("sub", a.a, a.b.a, w)
        if isinstance(a, Un) and a.op == "neg":
            return mk_bin("sub", b, a.a, w)
        if isinstance(b, Un) and b.op == "neg":
            return mk_bin("sub", a, b.a, w)
        if isinstance(a, Const) and not isinstance(b, Const):
            return Bin("add", b, a, w)
    elif op == "sub":
        if isinstance(a, StackPtr) and isinstance(b, Const):
            return StackPtr(a.off - _sval(b.v, 64))
        if isinstance(a, StackPtr) and isinstance(b, StackPtr):
            return Const((a.off - b.off) & MASK64)
        if isinstance(b, Const) and _mask(b.v, w) == 0:
            return a
        if a == b:
            return ZERO
        if isinstance(a, Bin) and a.op == "sub" and a.w == w and isinstance(a.b, Const) and isinstance(b, Const):
            return mk_bin("sub", a.a, Const((a.b.v + b.v) & m), w)
        if isinstance(a, Bin) and a.op == "add" and a.w == w and isinstance(a.b, Const) and isinstance(b, Const):
            return mk_bin("add", a.a, Const((a.b.v - b.v) & m), w)
        aa = _unwrap_any_zext32(a) if w <= 32 else a
        bb = _unwrap_any_zext32(b) if w <= 32 else b
        mba_and = _match_mba_sub_and(aa, bb, w)
        if mba_and is not None:
            return mba_and
        mba_sub = _match_mba_sub_masked(aa, bb, w)
        if mba_sub is not None:
            return mba_sub
        if isinstance(aa, Bin) and aa.op == "or" and isinstance(bb, Bin) and bb.op == "and" and {_unwrap_any_zext32(aa.a), _unwrap_any_zext32(aa.b)} == {_unwrap_any_zext32(bb.a), _unwrap_any_zext32(bb.b)}:
            return mk_bin("xor", _unwrap_zext(aa.a, w), _unwrap_zext(aa.b, w), w)
        if isinstance(bb, Bin) and bb.op == "xor" and _is_two_times(aa, Bin("or", bb.a, bb.b, bb.w)):
            return mk_bin("add", _unwrap_zext(bb.a, w), _unwrap_zext(bb.b, w), w)
        if isinstance(aa, Bin) and aa.op == "xor":
            pq = _match_two_times_and(bb)
            if pq is not None:
                xa, xb = _unwrap_any_zext32(aa.a), _unwrap_any_zext32(aa.b)
                p, q = pq
                for not_op, oth_op in ((p, q), (q, p)):
                    if isinstance(not_op, Un) and not_op.op == "not":
                        inner = _unwrap_any_zext32(not_op.a)
                        if inner == xa and oth_op == xb:
                            return mk_bin("sub", _unwrap_zext(aa.a, w), _unwrap_zext(aa.b, w), w)
                        if inner == xb and oth_op == xa:
                            return mk_bin("sub", _unwrap_zext(aa.b, w), _unwrap_zext(aa.a, w), w)
    elif op == "xor":
        if isinstance(b, Const) and _mask(b.v, w) == 0:
            return a
        if isinstance(a, Const) and _mask(a.v, w) == 0:
            return b
        if a == b:
            return ZERO
        if isinstance(a, Bin) and a.op == "xor" and a.w == w and isinstance(a.b, Const) and isinstance(b, Const):
            return mk_bin("xor", a.a, Const((a.b.v ^ b.v) & m), w)
        cand = _try_bool_canon(Bin(op, a, b, w), w, jni_stub_base)
        if cand is not None:
            return cand
    elif op == "and":
        if isinstance(b, Const) and _mask(b.v, w) == 0:
            return ZERO
        if isinstance(a, Const) and _mask(a.v, w) == 0:
            return ZERO
        if isinstance(b, Const) and _mask(b.v, w) == m:
            return a
        if isinstance(a, Const) and _mask(a.v, w) == m:
            return b
        if a == b:
            return a
        if (isinstance(b, Un) and b.op == "not" and b.a == a) or (isinstance(a, Un) and a.op == "not" and a.a == b):
            return ZERO
        if isinstance(a, Bin) and a.op == "and" and a.w == w and isinstance(a.b, Const) and isinstance(b, Const):
            return mk_bin("and", a.a, Const(a.b.v & b.v & m), w)
        if isinstance(b, Bin) and b.op == "and" and b.w == w and isinstance(b.b, Const) and isinstance(a, Const):
            return mk_bin("and", b.a, Const(b.b.v & a.v & m), w)
        if isinstance(a, Const) and not isinstance(b, Const):
            return mk_bin("and", b, a, w, jni_stub_base=jni_stub_base)
        if w == 64 and isinstance(b, Const):
            mask_val = b.v & MASK64
            if _known_zero_under_mask(a, mask_val):
                return ZERO
            if isinstance(a, Bin) and a.op == "or" and a.w == 64:
                if _known_zero_under_mask(a.a, mask_val):
                    return mk_bin("and", a.b, b, 64, jni_stub_base=jni_stub_base)
                if _known_zero_under_mask(a.b, mask_val):
                    return mk_bin("and", a.a, b, 64, jni_stub_base=jni_stub_base)
        cand = _try_bool_canon(Bin(op, a, b, w), w, jni_stub_base)
        if cand is not None:
            return cand
    elif op == "or":
        if isinstance(b, Const) and _mask(b.v, w) == 0:
            return a
        if isinstance(a, Const) and _mask(a.v, w) == 0:
            return b
        if isinstance(b, Const) and _mask(b.v, w) == m:
            return Const(m)
        if isinstance(a, Const) and _mask(a.v, w) == m:
            return Const(m)
        if a == b:
            return a
        if (isinstance(b, Un) and b.op == "not" and b.a == a) or (isinstance(a, Un) and a.op == "not" and a.a == b):
            return Const(m)
        cand = _try_bool_canon(Bin(op, a, b, w), w, jni_stub_base)
        if cand is not None:
            return cand
    elif op == "shr":
        if isinstance(b, Const):
            sh = b.v & (63 if w == 64 else 31)
            if sh == 0:
                return a
            b = Const(sh)
        if w == 64 and isinstance(b, Const) and isinstance(a, Bin) and a.op == "shl" and isinstance(a.b, Const):
            sh_l = a.b.v & 63
            if sh_l == b.v and b.v in (32, 48, 56):
                return mk_un(f"zext{64 - b.v}", a.a, 64)
            if sh_l > b.v and sh_l == 32:
                return mk_bin("shl", mk_un("zext32", a.a, 64), Const(sh_l - b.v), 64)
    elif op in ("shl", "sar", "rol", "ror"):
        if isinstance(b, Const):
            sh = b.v & (63 if w == 64 else 31)
            if sh == 0:
                return a
            b = Const(sh)
    elif op in ("mul", "imul"):
        if isinstance(b, Const) and _mask(b.v, w) == 0:
            return ZERO
        if isinstance(a, Const) and _mask(a.v, w) == 0:
            return ZERO
        if isinstance(b, Const) and _mask(b.v, w) == 1:
            return a
        if isinstance(a, Const) and _mask(a.v, w) == 1:
            return b
    return Bin(op, a, b, w)

