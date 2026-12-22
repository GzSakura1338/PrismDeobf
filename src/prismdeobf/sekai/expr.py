from __future__ import annotations

import collections
import dataclasses
import json
from pathlib import Path
import time
from typing import Optional

from prismdeobf.runtime import jni_function_names, parse_jvm_signature

from .config import DEFAULT_SEKAI_LAYOUT, SekaiImageLayout
from .vm_devirt import MASK64, VmInsn, VmSpec, decode_one_insn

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


def _try_bool_canon(e: Expr, w: int) -> Optional[Expr]:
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
            jf = _check_jni_const(cv)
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


def mk_un(op: str, a: Expr, w: int = 64) -> Expr:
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
        cand = _try_bool_canon(Un("not", a, w), w)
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
        if zw == 32 and isinstance(a, Bin) and a.op == "sub":
            aa32 = _unwrap_any_zext32(a.a)
            bb32 = _unwrap_any_zext32(a.b)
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
    if op == "inc":
        return mk_bin("add", a, ONE, w)
    if op == "dec":
        return mk_bin("sub", a, ONE, w)
    return Un(op, a, w)


def mk_bin(op: str, a: Expr, b: Expr, w: int = 64) -> Expr:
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
            jf = _check_jni_const(res)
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
        cand = _try_bool_canon(Bin(op, a, b, w), w)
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
            return Bin("and", b, a, w)
        cand = _try_bool_canon(Bin(op, a, b, w), w)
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
        cand = _try_bool_canon(Bin(op, a, b, w), w)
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


def _parity8(v: int) -> int:
    return 1 if (bin(v & 0xFF).count("1") % 2 == 0) else 0


@dataclasses.dataclass(frozen=True, slots=True)
class FlagsState:
    cf: Optional[int] = None
    pf: Optional[int] = None
    zf: Optional[int] = None
    sf: Optional[int] = None
    of: Optional[int] = None
    sym: Optional[tuple[str, Expr, Expr, int]] = None

    def eval_cc(self, cc: str) -> Optional[bool]:
        if cc == "e":
            return bool(self.zf) if self.zf is not None else None
        if cc == "ne":
            return (not self.zf) if self.zf is not None else None
        if cc == "b":
            return bool(self.cf) if self.cf is not None else None
        if cc == "ae":
            return (not self.cf) if self.cf is not None else None
        if cc == "s":
            return bool(self.sf) if self.sf is not None else None
        if cc == "ns":
            return (not self.sf) if self.sf is not None else None
        if cc == "o":
            return bool(self.of) if self.of is not None else None
        if cc == "no":
            return (not self.of) if self.of is not None else None
        if cc == "p":
            return bool(self.pf) if self.pf is not None else None
        if cc == "np":
            return (not self.pf) if self.pf is not None else None
        if cc == "be":
            if self.cf is not None and self.zf is not None:
                return bool(self.cf or self.zf)
            return None
        if cc == "a":
            if self.cf is not None and self.zf is not None:
                return not (self.cf or self.zf)
            return None
        if cc == "l":
            if self.sf is not None and self.of is not None:
                return self.sf != self.of
            return None
        if cc == "ge":
            if self.sf is not None and self.of is not None:
                return self.sf == self.of
            return None
        if cc == "le":
            if self.zf is not None and self.sf is not None and self.of is not None:
                return bool(self.zf or (self.sf != self.of))
            return None
        if cc == "g":
            if self.zf is not None and self.sf is not None and self.of is not None:
                return (not self.zf) and (self.sf == self.of)
            return None
        return None


STACK_BASE = 0x7FF000000000
_ENV_SYM = Sym("env")


def _as_virt_const(e: Expr) -> Optional[Const]:
    if isinstance(e, StackPtr):
        return Const((STACK_BASE + e.off) & MASK64)
    if isinstance(e, Const) and 0 < e.v < 0x100000000000:
        return e
    return None


def compute_flags(
    op: str,
    a: Expr,
    b: Expr,
    w: int,
    res: Optional[Expr] = None,
    non_null: frozenset[Expr] = frozenset(),
) -> FlagsState:
    if op in ("cmp", "sub") and (isinstance(a, StackPtr) or isinstance(b, StackPtr)):
        va = _as_virt_const(a)
        vb = _as_virt_const(b)
        if va is not None and vb is not None:
            a, b = va, vb
    m = WIDTH_MASK[w]
    sign = 1 << (w - 1)
    if isinstance(a, Const) and isinstance(b, Const):
        x, y = a.v & m, b.v & m
        if op in ("cmp", "sub", "sbb"):
            r = (x - y) & m
            cf = 1 if x < y else 0
            of = 1 if ((x ^ y) & (x ^ r) & sign) else 0
            return FlagsState(cf=cf, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=of)
        if op in ("add", "adc"):
            r = (x + y) & m
            cf = 1 if (x + y) > m else 0
            of = 1 if ((~(x ^ y)) & (x ^ r) & sign) else 0
            return FlagsState(cf=cf, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=of)
        if op in ("test", "and"):
            r = x & y
            return FlagsState(cf=0, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op == "or":
            r = x | y
            return FlagsState(cf=0, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op == "xor":
            r = x ^ y
            return FlagsState(cf=0, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op == "neg":
            r = (-x) & m
            return FlagsState(cf=int(x != 0), pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=int(x == sign))
        if op == "inc":
            r = (x + 1) & m
            return FlagsState(pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=int(x == (sign - 1)))
        if op == "dec":
            r = (x - 1) & m
            return FlagsState(pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=int(x == sign))
        if op == "shl":
            sh = y & (63 if w == 64 else 31)
            r = (x << sh) & m
            cf = ((x >> (w - sh)) & 1) if 0 < sh <= w else 0
            return FlagsState(cf=cf, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op == "shr":
            sh = y & (63 if w == 64 else 31)
            r = x >> sh
            cf = ((x >> (sh - 1)) & 1) if 0 < sh <= w else 0
            return FlagsState(cf=cf, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op == "sar":
            sh = y & (63 if w == 64 else 31)
            r = (_sval(x, w) >> sh) & m
            cf = ((_sval(x, w) >> (sh - 1)) & 1) if 0 < sh <= w else 0
            return FlagsState(cf=cf, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op in ("bt", "bts", "btr", "btc"):
            bit = (x >> (y % w)) & 1
            return FlagsState(cf=bit)
        if op in ("bsf", "bsr"):
            return FlagsState(zf=int(y == 0))
        if op == "popcnt":
            return FlagsState(cf=0, pf=0, zf=int(y == 0), sf=0, of=0)

    def _known_non_null(x: Expr) -> bool:
        if isinstance(x, (StackPtr, Handle, JniFn)) or x == _ENV_SYM or x in non_null:
            return True
        if isinstance(x, Un) and x.op in ("zext8", "zext16", "zext32"):
            return x.a in non_null or x.a == _ENV_SYM
        return False

    if op == "test" and a == b:
        if _known_non_null(a):
            return FlagsState(cf=0, zf=0, sf=0, of=0)
        if isinstance(a, FlagCond):
            return FlagsState(cf=0, zf=None, sf=0, of=0, sym=("test_flag", a, a, w))
        if a == ZERO:
            return FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
    if op == "cmp" and a == b:
        return FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
    if op == "cmp" and _known_non_null(a) and b == ZERO:
        return FlagsState(cf=0, zf=0, sf=0, of=0)
    if op == "cmp" and _known_non_null(b) and a == ZERO:
        return FlagsState(cf=1, zf=0)
    if op == "sub" and a == b:
        return FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
    if op in ("test", "and", "or", "xor") and res is not None and res == ZERO:
        return FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
    return FlagsState(sym=(op, a, b, w))


def _flag_to_expr(flags: FlagsState, cc: str) -> Expr:
    ev = flags.eval_cc(cc)
    if ev is not None:
        return ONE if ev else ZERO
    if flags.sym is not None:
        op, a, b, w = flags.sym
        if op == "test_flag" and isinstance(a, FlagCond):
            if cc == "ne":
                return a
            if cc == "e":
                return _invert_flag_cond(a)
        return FlagCond(cc, op, a, b, w)
    return Sym(f"flag_{cc}")


_INV_CC = {
    "e": "ne", "ne": "e", "l": "ge", "ge": "l", "le": "g", "g": "le",
    "b": "ae", "ae": "b", "be": "a", "a": "be", "s": "ns", "ns": "s",
    "o": "no", "no": "o", "p": "np", "np": "p",
}


def _invert_flag_cond(fc: FlagCond) -> Expr:
    inv = _INV_CC.get(fc.cc)
    if inv:
        return FlagCond(inv, fc.op, fc.lhs, fc.rhs, fc.w)
    return Un("not", fc, 8)


class StaticMemory:
    def __init__(
        self,
        *,
        dump: bytes = b"",
        heap: bytes = b"",
        post_data: bytes = b"",
        global_slots: Optional[dict[str, object]] = None,
        resolved_helpers: Optional[dict[str, object]] = None,
        bindings: Optional[dict[str, object]] = None,
        crt_exports: Optional[dict[int, str]] = None,
        layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
    ) -> None:
        self.layout = layout
        self.dump = dump
        self.heap = heap
        self.post_data = post_data
        self.gs: dict[str, object] = global_slots if global_slots is not None else {}
        rh_raw = resolved_helpers if resolved_helpers is not None else {}
        self.rh: dict[str, dict[str, object]] = rh_raw.get("helpers", rh_raw) if isinstance(rh_raw, dict) else {}  # type: ignore[assignment]
        self.all_b: dict[str, object] = bindings if bindings is not None else {}
        bind_list = self.all_b.get("bindings", [])
        self.method_by_va: dict[int, str] = {
            int(str(b["entry_va"]), 16): f"{b['owner']}.{b['name']}{b['desc']}"
            for b in bind_list  # type: ignore[union-attr]
        }
        self.handle_desc: dict[int, Handle] = {}
        self.const_data_slots: set[int] = set(layout.const_data_extra_slots)
        self.cache_slot_labels: dict[int, str] = {}

        jni_slots = self.gs.get("jni_slots", {})
        if isinstance(jni_slots, dict):
            for slot_s in jni_slots:
                self.const_data_slots.add(int(str(slot_s), 16))
        mod_list = self.gs.get("modified_after_loaders", [])
        if isinstance(mod_list, list):
            for m in mod_list:
                sva = int(str(m["slot_va"]), 16)
                hval = int(str(m["new"]), 16)
                self.const_data_slots.add(sva)
                d = m.get("desc") or {}
                if d.get("cls") == "java/lang/invoke/MethodHandles$Lookup":
                    self.handle_desc[hval] = Handle("lookup", str(d.get("value", "")).strip("'"))
                else:
                    self.handle_desc[hval] = Handle(str(d.get("kind", "obj")), str(d.get("cls", "")))
        for _h_va, info in self.rh.items():
            if not isinstance(info, dict):
                continue
            rd = info.get("return_desc")
            lbl = ""
            if isinstance(rd, dict):
                if rd.get("kind") == "class":
                    lbl = f"class:{rd['owner']}"
                elif rd.get("kind") == "method":
                    lbl = f"{'smethod' if rd.get('static') else 'method'}:{rd['owner']}.{rd['name']}{rd['desc']}"
                elif rd.get("kind") == "field":
                    lbl = f"{'sfield' if rd.get('static') else 'field'}:{rd['owner']}.{rd['name']}:{rd['desc']}"
            for ws in info.get("written_slots", []):  # type: ignore[union-attr]
                if lbl:
                    self.cache_slot_labels[int(str(ws["slot_va"]), 16)] = lbl
        self.crt_exports: dict[int, str] = dict(crt_exports) if crt_exports is not None else {}

    @classmethod
    def empty(cls, *, layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT) -> StaticMemory:
        return cls(layout=layout)

    @classmethod
    def from_workspace(
        cls,
        work_dir: Path | str,
        *,
        manifest_path: Optional[Path | str] = None,
        layout: Optional[SekaiImageLayout] = None,
    ) -> StaticMemory:
        wd = Path(work_dir)
        dump = (wd / "seeded_dump.bin").read_bytes()
        heap = (wd / "seeded_heap.bin").read_bytes()
        post_data = (wd / "post_loaders_data.bin").read_bytes()
        gs = json.loads((wd / "global_slots.json").read_text(encoding="utf-8"))
        rh = json.loads((wd / "resolved_helpers.json").read_text(encoding="utf-8"))
        all_b = json.loads((wd / "all_bindings.json").read_text(encoding="utf-8"))
        eff_layout = layout if layout is not None else DEFAULT_SEKAI_LAYOUT

        crt_exports: dict[int, str] = {}
        mp = Path(manifest_path) if manifest_path is not None else None
        if mp is not None and mp.exists():
            man = json.loads(mp.read_text(encoding="utf-8"))
            mods = man.get("modules", {})
            for dll_name, base_s in all_b.get("crt_modules", {}).items():
                base = int(str(base_s), 16)
                exp_map = mods.get(dll_name, {})
                if isinstance(exp_map, dict):
                    exps = exp_map.get("exports", exp_map)
                    if isinstance(exps, dict):
                        for ename, rva in exps.items():
                            if isinstance(rva, int):
                                crt_exports[base + rva] = f"{dll_name}!{ename}"
                            elif isinstance(rva, str) and rva.startswith("0x"):
                                crt_exports[base + int(rva, 16)] = f"{dll_name}!{ename}"
        return cls(
            dump=dump,
            heap=heap,
            post_data=post_data,
            global_slots=gs,
            resolved_helpers=rh,
            bindings=all_b,
            crt_exports=crt_exports,
            layout=eff_layout,
        )

    def _is_const_data_range(self, va: int, size: int) -> bool:
        hdr_lo, hdr_hi = self.layout.const_data_header_range
        for b in range(va & ~7, ((va + size - 1) & ~7) + 8, 8):
            if b in self.const_data_slots:
                continue
            if hdr_lo <= b < hdr_hi:
                continue
            return False
        return True

    def read_const_bytes(self, va: int, size: int) -> Optional[bytes]:
        lay = self.layout
        if lay.heap_base <= va and va + size <= lay.heap_base + len(self.heap):
            off = va - lay.heap_base
            return self.heap[off : off + size]
        if lay.data_base <= va and va + size <= lay.data_base + lay.data_size and self.post_data:
            if not self._is_const_data_range(va, size):
                return None
            off = va - lay.data_base
            if off + size <= len(self.post_data):
                return self.post_data[off : off + size]
        if self.dump:
            for lo, hi in lay.const_ro_ranges:
                if lo <= va and va + size <= hi:
                    off = va - lay.image_base
                    if 0 <= off and off + size <= len(self.dump):
                        return self.dump[off : off + size]
        return None

    def read_const_int(self, va: int, size: int, signed: bool) -> Optional[int]:
        raw = self.read_const_bytes(va, size)
        if raw is None:
            return None
        return int.from_bytes(raw, "little", signed=signed) & MASK64


def _overlap(a_off: int, a_sz: int, b_off: int, b_sz: int) -> bool:
    return a_off < b_off + b_sz and b_off < a_off + a_sz


class LocalMem:
    def __init__(self, bytes_: Optional[dict[int, int]] = None, syms: Optional[dict[tuple[int, int], Expr]] = None) -> None:
        self.bytes_: dict[int, int] = dict(bytes_) if bytes_ else {}
        self.syms: dict[tuple[int, int], Expr] = dict(syms) if syms else {}

    def copy(self) -> LocalMem:
        return LocalMem(self.bytes_, self.syms)

    def write(self, off: int, size: int, val: Expr) -> None:
        for i in range(size):
            self.bytes_.pop(off + i, None)
        for k in [k for k in self.syms if _overlap(k[0], k[1], off, size)]:
            del self.syms[k]
        if isinstance(val, Const):
            bs = (val.v & WIDTH_MASK[size * 8]).to_bytes(size, "little")
            for i, b in enumerate(bs):
                self.bytes_[off + i] = b
        else:
            self.syms[(off, size)] = val

    def read(self, off: int, size: int, signed: bool) -> Optional[Expr]:
        if (off, size) in self.syms:
            e = self.syms[(off, size)]
            if size < 8:
                return mk_un(f"{'s' if signed else 'z'}ext{size * 8}", e, 64)
            return e
        if all((off + i) in self.bytes_ for i in range(size)):
            raw = bytes(self.bytes_[off + i] for i in range(size))
            return Const(int.from_bytes(raw, "little", signed=signed) & MASK64)
        for (k_off, k_sz), e in self.syms.items():
            if k_off <= off and off + size <= k_off + k_sz:
                shift = (off - k_off) * 8
                shifted = mk_bin("shr", e, Const(shift), 64) if shift else e
                return mk_un(f"{'s' if signed else 'z'}ext{size * 8}", shifted, 64)
        return None

    def read_bytes_concrete(self, off: int, n: int) -> Optional[bytes]:
        if all((off + i) in self.bytes_ for i in range(n)):
            return bytes(self.bytes_[off + i] for i in range(n))
        return None

    def read_cstr_concrete(self, off: int, max_len: int = 256) -> Optional[str]:
        out = bytearray()
        for i in range(max_len):
            b = self.bytes_.get(off + i)
            if b is None:
                return None
            if b == 0:
                return out.decode("utf-8", errors="replace")
            out.append(b)
        return out.decode("utf-8", errors="replace")


GPR_NAMES = (
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)


@dataclasses.dataclass
class SymState:
    regs: dict[str, Expr]
    xmms: dict[str, Expr]
    flags: FlagsState
    local: LocalMem
    globals_written: dict[int, Expr]
    last_call_id: int = 0
    non_null: frozenset[Expr] = frozenset()
    exc_known: dict[int, int] = dataclasses.field(default_factory=dict)

    def copy(self) -> SymState:
        return SymState(
            dict(self.regs),
            dict(self.xmms),
            self.flags,
            self.local.copy(),
            dict(self.globals_written),
            self.last_call_id,
            self.non_null,
            dict(self.exc_known),
        )

    def read_reg(self, name: str, width: int = 64, hi: bool = False) -> Expr:
        v = self.regs.get(name, ZERO)
        if width == 64:
            return v
        if hi and width == 8:
            return mk_bin("and", mk_bin("shr", v, Const(8), 64), Const(0xFF), 64)
        return mk_un(f"zext{width}", v, 64)

    def write_reg(self, name: str, val: Expr, width: int = 64, hi: bool = False) -> None:
        if width == 64:
            self.regs[name] = val
        elif width == 32:
            self.regs[name] = mk_un("zext32", val, 64)
        elif hi and width == 8:
            old = self.regs.get(name, ZERO)
            self.regs[name] = mk_bin("or", mk_bin("and", old, Const(MASK64 ^ 0xFF00), 64), mk_bin("shl", mk_un("zext8", val, 64), Const(8), 64), 64)
        elif width == 16:
            old = self.regs.get(name, ZERO)
            self.regs[name] = mk_bin("or", mk_bin("and", old, Const(MASK64 ^ 0xFFFF), 64), mk_un("zext16", val, 64), 64)
        elif width == 8:
            old = self.regs.get(name, ZERO)
            self.regs[name] = mk_bin("or", mk_bin("and", old, Const(MASK64 ^ 0xFF), 64), mk_un("zext8", val, 64), 64)

    def concrete_key(self) -> tuple:
        rc = tuple((r, self.regs[r].v) for r in ("rbx", "rsi", "rdi", "r12", "r13", "r14", "r15") if isinstance(self.regs.get(r), Const))
        return (rc, self.flags.cf, self.flags.zf, self.flags.sf, self.flags.of, self.flags.pf)


def subst_expr(e: Expr, target: Expr, repl: Expr, mem: Optional[StaticMemory] = None) -> Expr:
    if e == target:
        return repl
    if isinstance(e, (Const, Sym, Handle, JniFn, StackPtr)):
        return e
    if isinstance(e, Un):
        na = subst_expr(e.a, target, repl, mem)
        return e if na is e.a else mk_un(e.op, na, e.w)
    if isinstance(e, Bin):
        na = subst_expr(e.a, target, repl, mem)
        nb = subst_expr(e.b, target, repl, mem)
        return e if (na is e.a and nb is e.b) else mk_bin(e.op, na, nb, e.w)
    if isinstance(e, Ternary):
        na = subst_expr(e.a, target, repl, mem)
        nb = subst_expr(e.b, target, repl, mem)
        nc = subst_expr(e.c, target, repl, mem)
        if na is e.a and nb is e.b and nc is e.c:
            return e
        if e.op == "cmovne" and isinstance(nc, Const):
            return nb if nc.v != 0 else na
        return Ternary(e.op, na, nb, nc, e.w)
    if isinstance(e, MemLoad):
        na = subst_expr(e.addr, target, repl, mem)
        if na is e.addr:
            return e
        if mem is not None and isinstance(na, Const):
            cv = mem.read_const_int(na.v, e.w // 8, e.signed)
            if cv is not None:
                if e.w == 64 and cv in mem.handle_desc:
                    return mem.handle_desc[cv]
                return Const(cv)
        return MemLoad(na, e.w, e.signed)
    if isinstance(e, FlagCond):
        nl = subst_expr(e.lhs, target, repl, mem)
        nr = subst_expr(e.rhs, target, repl, mem)
        if nl is e.lhs and nr is e.rhs:
            return e
        if e.op == "test_flag":
            if nl == ZERO:
                return ONE if e.cc == "e" else (ZERO if e.cc == "ne" else FlagCond(e.cc, e.op, nl, nr, e.w))
            if nl == ONE:
                return ZERO if e.cc == "e" else (ONE if e.cc == "ne" else FlagCond(e.cc, e.op, nl, nr, e.w))
        nf = compute_flags(e.op, nl, nr, e.w)
        ev = nf.eval_cc(e.cc)
        if ev is not None:
            return ONE if ev else ZERO
        return FlagCond(e.cc, e.op, nl, nr, e.w)
    return e


def subst_flags(flags: FlagsState, target: Expr, repl: Expr, non_null: frozenset[Expr], mem: Optional[StaticMemory] = None) -> FlagsState:
    if flags.sym is None:
        return flags
    op, lhs, rhs, w = flags.sym
    nl = subst_expr(lhs, target, repl, mem)
    nr = subst_expr(rhs, target, repl, mem)
    if nl is lhs and nr is rhs:
        return flags
    if op == "test_flag":
        if nl == ZERO:
            return FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
        if nl == ONE:
            return FlagsState(cf=0, pf=0, zf=0, sf=0, of=0)
        if isinstance(nl, FlagCond):
            return FlagsState(cf=0, zf=None, sf=0, of=0, sym=("test_flag", nl, nl, w))
        return compute_flags("test", nl, nl, w, non_null=non_null)
    return compute_flags(op, nl, nr, w, non_null=non_null)


def subst_state(st: SymState, target: Expr, repl: Expr, mem: Optional[StaticMemory] = None) -> SymState:
    ns = st.copy()
    for r, v in list(ns.regs.items()):
        nv = subst_expr(v, target, repl, mem)
        if nv is not v:
            ns.regs[r] = nv
    for x, v in list(ns.xmms.items()):
        nv = subst_expr(v, target, repl, mem)
        if nv is not v:
            ns.xmms[x] = nv
    for k, v in list(ns.local.syms.items()):
        nv = subst_expr(v, target, repl, mem)
        if nv is not v:
            ns.local.write(k[0], k[1], nv)
    for g, v in list(ns.globals_written.items()):
        nv = subst_expr(v, target, repl, mem)
        if nv is not v:
            ns.globals_written[g] = nv
    ns.flags = subst_flags(ns.flags, target, repl, ns.non_null, mem)
    return ns


def _find_innermost_mem_flag(e: Expr, in_mem: bool = False) -> Optional[FlagCond]:
    if isinstance(e, (Const, Sym, Handle, JniFn, StackPtr)):
        return None
    if isinstance(e, MemLoad):
        return _find_innermost_mem_flag(e.addr, True)
    if isinstance(e, FlagCond):
        hit = _find_innermost_mem_flag(e.lhs, in_mem) or _find_innermost_mem_flag(e.rhs, in_mem)
        if hit is not None:
            return hit
        return e if in_mem else None
    if isinstance(e, Un):
        return _find_innermost_mem_flag(e.a, in_mem)
    if isinstance(e, Bin):
        return _find_innermost_mem_flag(e.a, in_mem) or _find_innermost_mem_flag(e.b, in_mem)
    if isinstance(e, Ternary):
        return _find_innermost_mem_flag(e.c, in_mem) or _find_innermost_mem_flag(e.a, in_mem) or _find_innermost_mem_flag(e.b, in_mem)
    return None


def _find_innermost_cmovne(e: Expr) -> Optional[Ternary]:
    if isinstance(e, (Const, Sym, Handle, JniFn, StackPtr)):
        return None
    if isinstance(e, Un):
        return _find_innermost_cmovne(e.a)
    if isinstance(e, Bin):
        return _find_innermost_cmovne(e.a) or _find_innermost_cmovne(e.b)
    if isinstance(e, FlagCond):
        return _find_innermost_cmovne(e.lhs) or _find_innermost_cmovne(e.rhs)
    if isinstance(e, MemLoad):
        return _find_innermost_cmovne(e.addr)
    if isinstance(e, Ternary):
        inner = _find_innermost_cmovne(e.c) or _find_innermost_cmovne(e.a) or _find_innermost_cmovne(e.b)
        if inner is not None:
            return inner
        if e.op == "cmovne" and not isinstance(e.c, Const):
            return e
    return None


def join_states(s1: SymState, s2: SymState, pc: int) -> tuple[SymState, bool]:
    changed = False
    regs = {}
    for r in GPR_NAMES:
        a, b = s1.regs.get(r, ZERO), s2.regs.get(r, ZERO)
        if a == b:
            regs[r] = a
        elif isinstance(a, Sym) and a.name == f"phi_{pc:#x}_{r}":
            regs[r] = a
        else:
            regs[r] = Sym(f"phi_{pc:#x}_{r}")
            changed = True
    xmms = {}
    for x in set(s1.xmms) | set(s2.xmms):
        a, b = s1.xmms.get(x, ZERO), s2.xmms.get(x, ZERO)
        if a == b:
            xmms[x] = a
        elif isinstance(a, Sym) and a.name == f"phi_{pc:#x}_{x}":
            xmms[x] = a
        else:
            xmms[x] = Sym(f"phi_{pc:#x}_{x}")
            changed = True
    flags = s1.flags if s1.flags == s2.flags else FlagsState(sym=("phi_flags", Sym(f"pf_{pc:#x}"), ZERO, 64))
    if flags != s1.flags:
        changed = True
    new_bytes = {k: v for k, v in s1.local.bytes_.items() if s2.local.bytes_.get(k) == v}
    if len(new_bytes) != len(s1.local.bytes_):
        changed = True
    new_syms = {k: v for k, v in s1.local.syms.items() if s2.local.syms.get(k) == v}
    if len(new_syms) != len(s1.local.syms):
        changed = True
    gw = {k: v for k, v in s1.globals_written.items() if s2.globals_written.get(k) == v}
    nn = s1.non_null & s2.non_null
    ek = {k: v for k, v in s1.exc_known.items() if s2.exc_known.get(k) == v}
    return SymState(regs, xmms, flags, LocalMem(new_bytes, new_syms), gw, max(s1.last_call_id, s2.last_call_id), nn, ek), changed


def _read_mutf8_expr(mem: StaticMemory, local: LocalMem, ptr: Expr, max_len: int = 256) -> Optional[str]:
    if isinstance(ptr, StackPtr):
        return local.read_cstr_concrete(ptr.off, max_len)
    if isinstance(ptr, Const):
        bs = mem.read_const_bytes(ptr.v, 1)
        if bs is None:
            return None
        out = bytearray()
        for i in range(max_len):
            b = mem.read_const_bytes(ptr.v + i, 1)
            if not b:
                break
            if b[0] == 0:
                return out.decode("utf-8", errors="replace")
            out.append(b[0])
        return out.decode("utf-8", errors="replace")
    return None


def _read_utf16_expr(mem: StaticMemory, local: LocalMem, ptr: Expr, length: Expr) -> Optional[str]:
    if not isinstance(length, Const):
        return None
    n = length.v
    if n > 4096:
        return None
    if isinstance(ptr, StackPtr):
        raw = local.read_bytes_concrete(ptr.off, n * 2)
    elif isinstance(ptr, Const):
        raw = mem.read_const_bytes(ptr.v, n * 2)
    else:
        return None
    if raw is None:
        return None
    return raw.decode("utf-16-le", errors="replace")


def _extract_varargs(state: SymState, sig: str, first_arg_idx: int) -> list[Expr]:
    try:
        params, _ = parse_jvm_signature(sig)
    except Exception:
        return []
    out: list[Expr] = []
    cur_slot = first_arg_idx
    rsp_off = state.regs["rsp"].off if isinstance(state.regs.get("rsp"), StackPtr) else None
    for p in params:
        if cur_slot == 2:
            out.append(state.xmms.get("xmm2", state.regs.get("r8", ZERO)) if p in ("F", "D") else state.regs.get("r8", ZERO))
        elif cur_slot == 3:
            out.append(state.xmms.get("xmm3", state.regs.get("r9", ZERO)) if p in ("F", "D") else state.regs.get("r9", ZERO))
        elif cur_slot >= 4 and rsp_off is not None:
            off = rsp_off + 0x20 + (cur_slot - 4) * 8
            v = state.local.read(off, 8, False)
            if v is None and p in ("Z", "B", "C", "S", "I", "F"):
                v = state.local.read(off, 4, False)
            out.append(v if v is not None else Sym(f"arg_slot_{cur_slot}"))
        else:
            out.append(Sym(f"arg_slot_{cur_slot}"))
        cur_slot += 1
    return out


def _width_from_mn(desc: str, default: int = 64) -> int:
    if " " not in desc:
        return default
    op1 = desc.split(" ", 1)[1].split(",")[0].strip()
    if op1 in ("al", "bl", "cl", "dl", "r8b", "r9b"):
        return 8
    if op1 in ("ax", "bx", "cx", "dx", "r8w", "r9w"):
        return 16
    if op1 in ("eax", "ebx", "ecx", "edx", "r8d", "r9d"):
        return 32
    return 64


def _helper_handle(info: dict[str, object]) -> Optional[Handle]:
    rd = info.get("return_desc")
    if isinstance(rd, dict):
        k = rd.get("kind")
        if k == "class":
            return Handle("class", str(rd["owner"]))
        if k == "method":
            return Handle("smethod" if rd.get("static") else "method", f"{rd['owner']}.{rd['name']}{rd['desc']}")
        if k == "field":
            return Handle("sfield" if rd.get("static") else "field", f"{rd['owner']}.{rd['name']}:{rd['desc']}")
    return None


def unflatten_method(mem: StaticMemory, vm: VmSpec, binding: dict[str, object]) -> dict[str, object]:
    t0 = time.perf_counter()
    lay = mem.layout
    sig = f"{binding['owner']}.{binding['name']}{binding['desc']}"
    is_static = bool(binding["is_static"])
    r13_0 = int(str(binding["r13_init"]), 16)
    r14_0 = int(str(binding["r14_init"]), 16)

    params, ret_desc = parse_jvm_signature(str(binding["desc"]))
    init_regs: dict[str, Expr] = {r: Sym(f"callee_{r}") for r in GPR_NAMES}
    init_regs["rsp"] = StackPtr(0)
    init_regs["rcx"] = Sym("env")
    init_regs["rdx"] = Handle("class", str(binding["owner"])) if is_static else Sym("this")
    init_xmms: dict[str, Expr] = {}
    init_local = LocalMem()
    for pi, pdesc in enumerate(params):
        slot = 2 + pi
        aname = f"arg{pi}"
        if slot == 2:
            if pdesc in ("F", "D"):
                init_xmms["xmm2"] = Sym(aname)
                init_regs["r8"] = Sym(aname)
            else:
                init_regs["r8"] = Sym(aname)
        elif slot == 3:
            if pdesc in ("F", "D"):
                init_xmms["xmm3"] = Sym(aname)
                init_regs["r9"] = Sym(aname)
            else:
                init_regs["r9"] = Sym(aname)
        else:
            init_local.write(0x28 + (slot - 4) * 8, 8, Sym(aname))

    init_state = SymState(init_regs, init_xmms, FlagsState(), init_local, {})
    blk_cache: dict[tuple[int, int], list[VmInsn]] = {}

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

    sem_blocks: list[dict[str, object]] = []
    seen_entries: dict[tuple[int, int], list[tuple[tuple, int, SymState]]] = {}
    worklist: collections.deque[int] = collections.deque()
    call_seq = 0
    errors: list[str] = []
    truncated = False

    jni_calls: collections.Counter[str] = collections.Counter()
    helpers_used: set[str] = set()
    strings_found: list[str] = []
    class_refs: set[str] = set()
    method_refs: set[str] = set()
    field_refs: set[str] = set()
    ret_exprs: list[str] = []

    max_sem_blocks = 400
    max_thread_steps = 12000
    max_pc_loops = 2048
    max_states_per_pc = 3
    max_wall_sec = 10.0

    def _xmm_push(st_x: SymState, rn: str, mode: int) -> Expr:
        return st_x.xmms.get(f"{rn}_hi" if mode == 1 else f"{rn}_lo", ZERO)

    def _xmm_pop(st_x: SymState, rn: str, mode: int, val: Expr) -> None:
        if mode == 2:
            st_x.xmms[f"{rn}_lo"] = val
        elif mode == 3:
            st_x.xmms[f"{rn}_lo"] = val
            st_x.xmms[f"{rn}_hi"] = ZERO
        elif mode == 4:
            old_lo = st_x.xmms.get(f"{rn}_lo", ZERO)
            st_x.xmms[f"{rn}_lo"] = mk_bin("or", mk_bin("and", old_lo, Const(MASK64 ^ 0xFFFFFFFF), 64), mk_un("zext32", val, 64), 64)
        elif mode == 5:
            st_x.xmms[f"{rn}_lo"] = mk_un("zext32", val, 64)
            st_x.xmms[f"{rn}_hi"] = ZERO
        else:
            st_x.xmms[f"{rn}_hi"] = val

    def _is_exc_sym(e: Expr) -> Optional[tuple[Sym, bool]]:
        if isinstance(e, FlagCond):
            if (e.op == "test" and e.lhs == e.rhs) or (e.op == "cmp" and e.rhs == ZERO):
                inner = e.lhs
                while isinstance(inner, Un) and inner.op in ("zext8", "zext16", "zext32"):
                    inner = inner.a
                if isinstance(inner, Sym) and inner.name.startswith("exc_"):
                    if e.cc == "ne":
                        return (inner, True)
                    if e.cc == "e":
                        return (inner, False)
        return None

    def _exec_mem_load(st: SymState, addr: Expr, sz: int, signed: bool) -> Expr:
        if sz == 8:
            if isinstance(addr, MemLoad) and addr.w == 64 and addr.addr == _ENV_SYM:
                return JniFn(0, JNI_NAMES[0])
            if isinstance(addr, Bin) and addr.op == "add" and isinstance(addr.b, Const):
                if isinstance(addr.a, MemLoad) and addr.a.w == 64 and addr.a.addr == _ENV_SYM:
                    off = addr.b.v
                    if off % 8 == 0 and 0 <= off // 8 < len(JNI_NAMES):
                        return JniFn(off // 8, JNI_NAMES[off // 8])
        if isinstance(addr, StackPtr):
            v = st.local.read(addr.off, sz, signed)
            if v is not None:
                return v
            return Sym(f"stack[{addr.off:+#x}:{sz}]")
        if isinstance(addr, Const):
            if addr.v in st.globals_written and sz == 8:
                return st.globals_written[addr.v]
            cv = mem.read_const_int(addr.v, sz, signed)
            if cv is not None:
                if sz == 8 and cv in mem.handle_desc:
                    return mem.handle_desc[cv]
                return Const(cv)
            if addr.v in mem.cache_slot_labels:
                return Sym(f"cache[{mem.cache_slot_labels[addr.v]}]")
            if lay.data_base <= addr.v < lay.data_base + lay.data_size:
                return Sym(f"global_{addr.v:#x}")
        return MemLoad(addr, sz * 8, signed)

    def _probe_exc_is_trivial(pc: int, r14: int, st_in: SymState) -> bool:
        st_p = st_in.copy()
        cp, cr = pc, r14
        for _ in range(400):
            try:
                insns = get_vm_block(cp, cr)
            except Exception:
                return False
            vstack: list[Expr] = []
            nxt: Optional[tuple[int, int]] = None
            for ins in insns:
                k = ins.kind
                if k in ("NOP", "RESEED_R14"):
                    continue
                if k == "PUSH_REG64":
                    vstack.append(st_p.read_reg(str(ins.args[0]), 64))
                elif k == "PUSH_REG32":
                    vstack.append(st_p.read_reg(str(ins.args[0]), 32))
                elif k == "PUSH_REG16":
                    vstack.append(st_p.read_reg(str(ins.args[0]), 16))
                elif k == "PUSH_REG8":
                    vstack.append(st_p.read_reg(str(ins.args[0]), 8))
                elif k == "PUSH_REG8_HI":
                    vstack.append(st_p.read_reg(str(ins.args[0]), 8, hi=True))
                elif k == "POP_REG64":
                    st_p.write_reg(str(ins.args[0]), vstack.pop() if vstack else ZERO, 64)
                elif k == "POP_REG32":
                    st_p.write_reg(str(ins.args[0]), vstack.pop() if vstack else ZERO, 32)
                elif k == "POP_REG16":
                    st_p.write_reg(str(ins.args[0]), vstack.pop() if vstack else ZERO, 16)
                elif k == "POP_REG8":
                    st_p.write_reg(str(ins.args[0]), vstack.pop() if vstack else ZERO, 8)
                elif k == "POP_REG8_HI":
                    st_p.write_reg(str(ins.args[0]), vstack.pop() if vstack else ZERO, 8, hi=True)
                elif k == "PUSH_XMM":
                    vstack.append(_xmm_push(st_p, str(ins.args[0]), int(ins.args[1])))
                elif k == "POP_XMM":
                    _xmm_pop(st_p, str(ins.args[0]), int(ins.args[1]), vstack.pop() if vstack else ZERO)
                elif k in ("PUSH_IMM8", "PUSH_IMM16", "PUSH_IMM32", "PUSH_IMM64", "PUSH_VA"):
                    vstack.append(Const(int(ins.args[0]) & MASK64))
                elif k == "DUP":
                    vstack.append(vstack[-1] if vstack else ZERO)
                elif k == "SWAP":
                    a = vstack.pop() if vstack else ZERO
                    b = vstack.pop() if vstack else ZERO
                    vstack.extend([a, b])
                elif k == "DROP":
                    if vstack:
                        vstack.pop()
                elif k == "ADD64":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    vstack.append(mk_bin("add", a, b, 64))
                elif k == "SHL_IMM":
                    a = vstack.pop() if vstack else ZERO
                    vstack.append(mk_bin("shl", a, Const(int(ins.args[0])), 64))
                elif k == "NAND":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    vstack.append(mk_un("not", mk_bin("and", a, b, 64), 64))
                elif k == "NOR":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    vstack.append(mk_un("not", mk_bin("or", a, b, 64), 64))
                elif k == "CMOVNE":
                    c = vstack.pop() if vstack else ZERO
                    d = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    if a == d:
                        vstack.append(a)
                    else:
                        vstack.append((d if c.v != 0 else a) if isinstance(c, Const) else Ternary("cmovne", a, d, c, 64))
                elif k.startswith("LOAD"):
                    addr = vstack.pop() if vstack else ZERO
                    sz = {"8": 1, "16": 2, "32": 4, "64": 8}[k[4:6] if k[4:6] in ("16", "32", "64") else k[4:5]]
                    vstack.append(_exec_mem_load(st_p, addr, sz, k.endswith("S")))
                elif k.startswith("STORE"):
                    val = vstack.pop() if vstack else ZERO
                    addr = vstack.pop() if vstack else ZERO
                    if isinstance(addr, StackPtr):
                        st_p.local.write(addr.off, {"8": 1, "16": 2, "32": 4, "64": 8}[k[5:]], val)
                elif k == "SETCC":
                    vstack.append(_flag_to_expr(st_p.flags, str(ins.args[0])))
                elif k == "BSWAP_OP":
                    a = vstack.pop() if vstack else ZERO
                    sub = int(ins.args[0])
                    opm = {0: "bswap32", 1: "bswap64", 2: "sext8", 3: "sext16", 4: "sext32", 5: "cdq", 6: "cqo"}.get(sub, "cwd")
                    vstack.append(mk_un(opm, a, 64))
                elif k == "IMUL_OP":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    sub = int(ins.args[0])
                    w = 16 if sub == 2 else (32 if sub == 4 else 64)
                    r = mk_bin("imul", a, b, w)
                    st_p.flags = compute_flags("imul", a, b, w, r, st_p.non_null)
                    vstack.append(r if w >= 32 else mk_bin("or", mk_bin("and", a, Const(MASK64 ^ 0xFFFF), 64), r, 64))
                elif k == "ALU_BIN":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    bw = mk_un(f"zext{w}", b, 64) if w < 64 else b
                    if mn in ("cmp", "test"):
                        st_p.flags = compute_flags(mn, aw, bw, w, non_null=st_p.non_null)
                    else:
                        res = mk_bin(mn, aw, bw, w)
                        st_p.flags = compute_flags(mn, aw, bw, w, res, st_p.non_null)
                        if w in (8, 16):
                            res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                        vstack.append(res)
                elif k == "ALU_CMP":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    bw = mk_un("zext8", b, 64)
                    res = mk_bin(mn, aw, bw, w)
                    st_p.flags = compute_flags(mn, aw, bw, w, res, st_p.non_null)
                    if w in (8, 16):
                        res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                    vstack.append(res)
                elif k == "ALU_UN":
                    a = vstack.pop() if vstack else ZERO
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    res = mk_un(mn, aw, w)
                    st_p.flags = compute_flags(mn, aw, ZERO, w, res, st_p.non_null)
                    if w in (8, 16):
                        res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                    vstack.append(res)
                elif k in ("VM_CALL_STACK", "VM_CALL_VA"):
                    tgt = (vstack.pop() if vstack else ZERO) if k == "VM_CALL_STACK" else Const(int(ins.args[0]))
                    jf = _check_jni_const(tgt.v, lay.jni_stub_base) if isinstance(tgt, Const) else (tgt if isinstance(tgt, JniFn) else None)
                    if isinstance(tgt, Const) and tgt.v == lay.anti_tamper_va:
                        continue
                    if jf is not None and jf.name == "ExceptionCheck":
                        cid = st_p.last_call_id
                        st_p.regs["rax"] = Const(st_p.exc_known[cid]) if cid in st_p.exc_known else ONE
                        continue
                    if jf is not None and jf.name in ("PopLocalFrame", "DeleteLocalRef", "DeleteGlobalRef"):
                        st_p.regs["rax"] = ZERO
                        continue
                    return False
                elif k in ("VM_RET_STACK", "VM_RET_IMM16"):
                    return True
                elif k == "JMP":
                    nxt = ins.targets[0]
                    break
                elif k == "JCC":
                    cc = str(ins.args[0])
                    ft, tk = ins.targets
                    ev = st_p.flags.eval_cc(cc)
                    if ev is True:
                        nxt = tk
                        break
                    if ev is False:
                        nxt = ft
                        break
                    return False
            if nxt is None:
                return False
            cp, cr = nxt
        return False

    def register_entry(pc: int, r14: int, st: SymState, keep_exact: bool = False) -> int:
        nonlocal truncated
        key = (pc, r14)
        ck = st.concrete_key()
        lst = seen_entries.setdefault(key, [])
        for existing_ck, bid, _existing_st in lst:
            if existing_ck == ck:
                return bid
        cap = 12 if keep_exact else max_states_per_pc
        if len(lst) >= cap:
            _, bid, existing_st = lst[0]
            joined, changed = join_states(existing_st, st, pc)
            if changed:
                lst[0] = (joined.concrete_key(), bid, joined)
                sem_blocks[bid]["entry_state"] = joined
                sem_blocks[bid]["stmts"] = []
                sem_blocks[bid]["succs"] = []
                if bid not in worklist:
                    worklist.append(bid)
            return bid
        if len(sem_blocks) >= max_sem_blocks:
            truncated = True
            return -1
        bid = len(sem_blocks)
        st_copy = st.copy()
        sem_blocks.append({
            "id": bid, "pc": hex(pc), "r14": hex(r14),
            "entry_state": st_copy, "stmts": [], "succs": [], "preds": [],
        })
        lst.append((ck, bid, st_copy))
        worklist.append(bid)
        return bid

    def _record_handle(h: Handle) -> None:
        if h.kind == "class":
            class_refs.add(h.label)
        elif h.kind in ("method", "smethod"):
            method_refs.add(h.label)
        elif h.kind in ("field", "sfield"):
            field_refs.add(h.label)

    def _exec_call(st: SymState, tgt: Expr, stmts: list[str]) -> None:
        nonlocal call_seq
        if isinstance(tgt, Const):
            jf = _check_jni_const(tgt.v, lay.jni_stub_base)
            if jf is not None:
                tgt = jf
        rcx = st.regs.get("rcx", ZERO)
        rdx = st.regs.get("rdx", ZERO)
        r8 = st.regs.get("r8", ZERO)
        r9 = st.regs.get("r9", ZERO)

        if isinstance(tgt, Const) and tgt.v == lay.anti_tamper_va:
            stmts.append("ANTI_TAMPER_TRAP()")
            return
        if isinstance(tgt, Const) and tgt.v == lay.memcpy_helper_va:
            if isinstance(r8, Const):
                n = r8.v
                raw = mem.read_const_bytes(rdx.v, n) if isinstance(rdx, Const) else (st.local.read_bytes_concrete(rdx.off, n) if isinstance(rdx, StackPtr) else None)
                if raw is not None and isinstance(rcx, StackPtr):
                    for bi, bv in enumerate(raw):
                        st.local.bytes_[rcx.off + bi] = bv
                        for k in [k for k in st.local.syms if _overlap(k[0], k[1], rcx.off + bi, 1)]:
                            del st.local.syms[k]
                    st.regs["rax"] = rcx
                    return
            stmts.append(f"memcpy({rcx}, {rdx}, {r8})")
            st.regs["rax"] = rcx
            return
        if isinstance(tgt, Const) and hex(tgt.v) in mem.rh:
            hhex = hex(tgt.v)
            info = mem.rh[hhex]
            helpers_used.add(hhex)
            h = _helper_handle(info)
            if h is not None:
                _record_handle(h)
                call_seq += 1
                st.last_call_id = call_seq
                st.regs["rax"] = h
                stmts.append(f"r{call_seq} = HELPER::{info['kind']} -> {h}")
                return
        if isinstance(tgt, Const) and tgt.v in mem.method_by_va:
            call_seq += 1
            st.last_call_id = call_seq
            msig = mem.method_by_va[tgt.v]
            method_refs.add(msig)
            stmts.append(f"r{call_seq} = JAVA_NATIVE::{msig}({rcx}, {rdx}, {r8}, {r9})")
            st.regs["rax"] = Sym(f"ret_{call_seq}")
            return
        if isinstance(tgt, Const) and tgt.v in mem.crt_exports:
            cname = mem.crt_exports[tgt.v]
            if cname.endswith("!memset") and isinstance(rcx, StackPtr) and isinstance(rdx, Const) and isinstance(r8, Const) and r8.v <= 4096:
                b = rdx.v & 0xFF
                for bi in range(r8.v):
                    st.local.bytes_[rcx.off + bi] = b
                st.regs["rax"] = rcx
                return
            if cname.endswith(("!memcpy", "!memmove")) and isinstance(r8, Const) and r8.v <= 4096:
                raw = mem.read_const_bytes(rdx.v, r8.v) if isinstance(rdx, Const) else (st.local.read_bytes_concrete(rdx.off, r8.v) if isinstance(rdx, StackPtr) else None)
                if raw is not None and isinstance(rcx, StackPtr):
                    for bi, bv in enumerate(raw):
                        st.local.bytes_[rcx.off + bi] = bv
                    st.regs["rax"] = rcx
                    return
            call_seq += 1
            st.last_call_id = call_seq
            stmts.append(f"r{call_seq} = CRT::{cname}({rcx}, {rdx}, {r8}, {r9})")
            st.regs["rax"] = Sym(f"ret_{call_seq}")
            return
        if isinstance(tgt, JniFn):
            jn = tgt.name
            jni_calls[jn] += 1
            if jn == "ExceptionCheck":
                cid = st.last_call_id
                st.regs["rax"] = Const(st.exc_known[cid]) if cid in st.exc_known else Sym(f"exc_{cid}")
                return
            call_seq += 1
            st.last_call_id = call_seq
            if jn in ("PushLocalFrame", "PopLocalFrame", "NewGlobalRef"):
                stmts.append(f"r{call_seq} = JNI::{jn}({rdx})")
                st.regs["rax"] = ZERO if jn == "PushLocalFrame" else rdx
                return
            if jn in ("DeleteLocalRef", "DeleteGlobalRef"):
                stmts.append(f"JNI::{jn}({rdx})")
                return
            if jn == "FindClass":
                s = _read_mutf8_expr(mem, st.local, rdx)
                if s is not None:
                    class_refs.add(s)
                    st.regs["rax"] = Handle("class", s)
                    stmts.append(f'r{call_seq} = JNI::FindClass("{s}")')
                    return
                stmts.append(f"r{call_seq} = JNI::FindClass({rdx})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn == "NewStringUTF":
                s = _read_mutf8_expr(mem, st.local, rdx)
                if s is not None:
                    strings_found.append(s)
                    st.regs["rax"] = Handle("jstr", repr(s))
                    stmts.append(f"r{call_seq} = JNI::NewStringUTF({s!r})")
                    return
                stmts.append(f"r{call_seq} = JNI::NewStringUTF({rdx})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn == "NewString":
                s = _read_utf16_expr(mem, st.local, rdx, r8)
                if s is not None:
                    strings_found.append(s)
                    st.regs["rax"] = Handle("jstr", repr(s))
                    stmts.append(f"r{call_seq} = JNI::NewString({s!r})")
                    return
                stmts.append(f"r{call_seq} = JNI::NewString({rdx}, {r8})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn in ("GetMethodID", "GetStaticMethodID", "GetFieldID", "GetStaticFieldID"):
                nm = _read_mutf8_expr(mem, st.local, r8)
                sg = _read_mutf8_expr(mem, st.local, r9)
                if nm is not None and sg is not None:
                    own = rdx.label if isinstance(rdx, Handle) and rdx.kind == "class" else str(rdx)
                    kind = "smethod" if jn == "GetStaticMethodID" else ("method" if jn == "GetMethodID" else ("sfield" if jn == "GetStaticFieldID" else "field"))
                    lbl = f"{own}.{nm}{sg}" if "Method" in jn else f"{own}.{nm}:{sg}"
                    h = Handle(kind, lbl)
                    _record_handle(h)
                    st.regs["rax"] = h
                    stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {nm!r}, {sg!r})")
                    return
                stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8}, {r9})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn == "ThrowNew":
                msg = _read_mutf8_expr(mem, st.local, r8)
                if msg is not None:
                    strings_found.append(msg)
                    stmts.append(f"JNI::ThrowNew({rdx}, {msg!r})")
                else:
                    stmts.append(f"JNI::ThrowNew({rdx}, {r8})")
                st.regs["rax"] = ZERO
                st.exc_known[call_seq] = 1
                return
            if jn == "Throw":
                stmts.append(f"JNI::Throw({rdx})")
                st.regs["rax"] = ZERO
                st.exc_known[call_seq] = 1
                return
            if jn.startswith(("CallStatic", "CallNonvirtual", "Call")) and "Method" in jn and not jn.endswith(("V", "A")):
                extra_s = ""
                if isinstance(r8, Handle) and "." in r8.label and "(" in r8.label:
                    msig = r8.label[r8.label.index("("):]
                    va = _extract_varargs(st, msig, 3)
                    extra_s = ", " + ", ".join(str(x) for x in va) if va else ""
                stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8}{extra_s})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn.startswith(("CallStatic", "Call")) and jn.endswith("MethodA"):
                stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8}, jval={r9})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn.startswith(("GetStatic", "SetStatic")) and "Field" in jn:
                if jn.startswith("GetStatic"):
                    stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8})")
                    st.regs["rax"] = Sym(f"ret_{call_seq}")
                else:
                    stmts.append(f"JNI::{jn}({rdx}, {r8}, {r9})")
                return
            if jn.startswith(("Get", "Set")) and "Field" in jn:
                if jn.startswith("Get"):
                    stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8})")
                    st.regs["rax"] = Sym(f"ret_{call_seq}")
                else:
                    stmts.append(f"JNI::{jn}({rdx}, {r8}, {r9})")
                return
            stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8}, {r9})")
            st.regs["rax"] = Sym(f"ret_{call_seq}")
            return
        call_seq += 1
        st.last_call_id = call_seq
        stmts.append(f"r{call_seq} = CALL {tgt}({rcx}, {rdx}, {r8}, {r9})")
        st.regs["rax"] = Sym(f"ret_{call_seq}")

    def _exec_mem_store(st: SymState, addr: Expr, sz: int, val: Expr, stmts: list[str]) -> None:
        if isinstance(addr, StackPtr):
            st.local.write(addr.off, sz, val)
            return
        if isinstance(addr, Const) and lay.data_base <= addr.v < lay.data_base + lay.data_size and sz == 8:
            st.globals_written[addr.v] = val
            lbl = mem.cache_slot_labels.get(addr.v, f"{addr.v:#x}")
            stmts.append(f"global[{lbl}] = {_expr_str(val)}")
            return
        stmts.append(f"mem{sz * 8}[{_expr_str(addr)}] = {_expr_str(val)}")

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
        stmts: list[str] = []
        succs: list[tuple[str, int]] = []
        path_visits: dict[tuple[int, int], int] = collections.Counter()
        steps = 0

        while steps < max_thread_steps:
            steps += 1
            path_visits[(cur_pc, cur_r14)] += 1
            if path_visits[(cur_pc, cur_r14)] > max_pc_loops:
                stmts.append(f"// LOOP_CUTOFF @ {cur_pc:#x}")
                truncated = True
                break
            try:
                insns = get_vm_block(cur_pc, cur_r14)
            except Exception as exc:
                errors.append(f"decode@{cur_pc:#x}: {exc}")
                stmts.append(f"// DECODE_ERR @ {cur_pc:#x}: {exc}")
                break

            vstack: list[Expr] = []

            def pop1() -> Expr:
                return vstack.pop() if vstack else Sym("stk_underflow")

            next_hop: Optional[tuple[int, int]] = None
            done_block = False

            for ins in insns:
                k = ins.kind
                if k in ("NOP", "RESEED_R14"):
                    continue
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
                    vstack.append(_xmm_push(st, str(ins.args[0]), int(ins.args[1])))
                elif k == "POP_XMM":
                    _xmm_pop(st, str(ins.args[0]), int(ins.args[1]), pop1())
                elif k in ("PUSH_IMM8", "PUSH_IMM16", "PUSH_IMM32", "PUSH_IMM64", "PUSH_VA"):
                    vstack.append(Const(int(ins.args[0]) & MASK64))
                elif k == "DUP":
                    vstack.append(vstack[-1] if vstack else ZERO)
                elif k == "SWAP":
                    a, b = pop1(), pop1()
                    vstack.extend([a, b])
                elif k == "DROP":
                    pop1()
                elif k == "ADD64":
                    b, a = pop1(), pop1()
                    vstack.append(mk_bin("add", a, b, 64))
                elif k == "SHL_IMM":
                    a = pop1()
                    vstack.append(mk_bin("shl", a, Const(int(ins.args[0])), 64))
                elif k == "NAND":
                    b, a = pop1(), pop1()
                    vstack.append(mk_un("not", mk_bin("and", a, b, 64), 64))
                elif k == "NOR":
                    b, a = pop1(), pop1()
                    vstack.append(mk_un("not", mk_bin("or", a, b, 64), 64))
                elif k == "CMOVNE":
                    c, d, a = pop1(), pop1(), pop1()
                    if a == d:
                        vstack.append(a)
                    elif isinstance(c, Const):
                        vstack.append(d if c.v != 0 else a)
                    else:
                        vstack.append(Ternary("cmovne", a, d, c, 64))
                elif k.startswith("LOAD"):
                    addr = pop1()
                    sz = {"8": 1, "16": 2, "32": 4, "64": 8}[k[4:6] if k[4:6] in ("16", "32", "64") else k[4:5]]
                    vstack.append(_exec_mem_load(st, addr, sz, k.endswith("S")))
                elif k.startswith("STORE"):
                    val, addr = pop1(), pop1()
                    _exec_mem_store(st, addr, {"8": 1, "16": 2, "32": 4, "64": 8}[k[5:]], val, stmts)
                elif k == "SETCC":
                    vstack.append(_flag_to_expr(st.flags, str(ins.args[0])))
                elif k == "BSWAP_OP":
                    a = pop1()
                    opm = {0: "bswap32", 1: "bswap64", 2: "sext8", 3: "sext16", 4: "sext32", 5: "cdq", 6: "cqo"}.get(int(ins.args[0]), "cwd")
                    vstack.append(mk_un(opm, a, 64))
                elif k == "IMUL_OP":
                    b, a = pop1(), pop1()
                    sub = int(ins.args[0])
                    w = 16 if sub == 2 else (32 if sub == 4 else 64)
                    r = mk_bin("imul", a, b, w)
                    st.flags = compute_flags("imul", a, b, w, r, st.non_null)
                    vstack.append(r if w >= 32 else mk_bin("or", mk_bin("and", a, Const(MASK64 ^ 0xFFFF), 64), r, 64))
                elif k == "ALU_BIN":
                    b, a = pop1(), pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    bw = mk_un(f"zext{w}", b, 64) if w < 64 else b
                    if mn in ("cmp", "test"):
                        st.flags = compute_flags(mn, aw, bw, w, non_null=st.non_null)
                    else:
                        res = mk_bin(mn, aw, bw, w)
                        st.flags = compute_flags(mn, aw, bw, w, res, st.non_null)
                        if w in (8, 16):
                            res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                        vstack.append(res)
                elif k == "ALU_CMP":
                    b, a = pop1(), pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    bw = mk_un("zext8", b, 64)
                    res = mk_bin(mn, aw, bw, w)
                    st.flags = compute_flags(mn, aw, bw, w, res, st.non_null)
                    if w in (8, 16):
                        res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                    vstack.append(res)
                elif k == "ALU_UN":
                    a = pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    res = mk_un(mn, aw, w)
                    st.flags = compute_flags(mn, aw, ZERO, w, res, st.non_null)
                    if w in (8, 16):
                        res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                    vstack.append(res)
                elif k == "ALU_SHIFT_1":
                    b, a = pop1(), pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    st.flags = compute_flags(mn, aw, b, w)
                    if mn != "bt":
                        if isinstance(a, Const) and isinstance(b, Const):
                            bit = 1 << (b.v % w)
                            xv = a.v & WIDTH_MASK[w]
                            nv = (xv | bit) if mn == "bts" else ((xv & ~bit) if mn == "btr" else (xv ^ bit))
                            res_e: Expr = Const(nv)
                        else:
                            res_e = Bin(mn, aw, b, w)
                        vstack.append(res_e)
                elif k == "ALU_SHIFT_2":
                    b, a = pop1(), pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    bw = mk_un(f"zext{w}", b, 64) if w < 64 else b
                    res = mk_bin(mn, a, bw, w) if mn != "popcnt" else mk_un("popcnt", bw, w)
                    st.flags = compute_flags(mn, a, bw, w, res)
                    vstack.append(res)
                elif k == "ALU_3ARG":
                    c, b, a = pop1(), pop1(), pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    if isinstance(a, Const) and isinstance(b, Const) and isinstance(c, Const):
                        sh = c.v & (63 if w == 64 else 31)
                        if sh == 0:
                            r_v = a.v & WIDTH_MASK[w]
                        elif mn == "shld":
                            r_v = (((a.v & WIDTH_MASK[w]) << sh) | ((b.v & WIDTH_MASK[w]) >> (w - sh))) & WIDTH_MASK[w]
                        else:
                            r_v = (((a.v & WIDTH_MASK[w]) >> sh) | ((b.v & WIDTH_MASK[w]) << (w - sh))) & WIDTH_MASK[w]
                        vstack.append(Const(r_v))
                    else:
                        vstack.append(Ternary(mn, a, b, c, w))
                elif k == "DIV_MOD":
                    d = pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    ax = st.read_reg("rax", 64)
                    dx = st.read_reg("rdx", 64)
                    if isinstance(d, Const) and isinstance(ax, Const) and (w == 8 or isinstance(dx, Const)) and (mn in ("mul", "imul") or (d.v & WIDTH_MASK[w]) != 0):
                        m = WIDTH_MASK[w]
                        dv, av = d.v & m, ax.v & m
                        if mn == "mul":
                            prod = av * dv
                            st.write_reg("rax", Const(prod & m), max(w, 16) if w == 8 else w)
                            if w > 8:
                                st.write_reg("rdx", Const((prod >> w) & m), w)
                        elif mn == "imul":
                            prod = _sval(av, w) * _sval(dv, w)
                            st.write_reg("rax", Const(prod & m), max(w, 16) if w == 8 else w)
                            if w > 8:
                                st.write_reg("rdx", Const((prod >> w) & m), w)
                        elif mn == "div":
                            if w == 8:
                                q, r = divmod(ax.v & 0xFFFF, dv)
                                st.write_reg("rax", Const((q & 0xFF) | ((r & 0xFF) << 8)), 16)
                            else:
                                q, r = divmod(((dx.v & m) << w) | av, dv)
                                st.write_reg("rax", Const(q & m), w)
                                st.write_reg("rdx", Const(r & m), w)
                        elif mn == "idiv":
                            if w == 8:
                                num, sdv = _sval(ax.v, 16), _sval(dv, 8)
                                q = int(num / sdv)
                                r = num - q * sdv
                                st.write_reg("rax", Const((q & 0xFF) | ((r & 0xFF) << 8)), 16)
                            else:
                                num, sdv = _sval(((dx.v & m) << w) | av, w * 2), _sval(dv, w)
                                q = int(num / sdv)
                                r = num - q * sdv
                                st.write_reg("rax", Const(q & m), w)
                                st.write_reg("rdx", Const(r & m), w)
                    else:
                        if mn in ("mul", "imul"):
                            st.write_reg("rax", mk_bin(mn, ax, d, w), w)
                            if w > 8:
                                st.write_reg("rdx", Sym(f"{mn}_hi({ax},{d})"), w)
                        else:
                            st.write_reg("rax", Bin(f"{mn}_q", ax, d, w), w)
                            st.write_reg("rdx", Bin(f"{mn}_r", ax, d, w), w)
                    st.flags = FlagsState(sym=(mn, ax, d, w))
                elif k == "SSE_OP":
                    sub = int(ins.args[0])
                    mn = str(ins.args[1]).split()[0]
                    if sub < 12:
                        b, a = pop1(), pop1()
                        vstack.append(Bin(mn, a, b, 64))
                    elif sub < 28:
                        a = pop1()
                        vstack.append(Un(mn, a, 64))
                    else:
                        b, a = pop1(), pop1()
                        st.flags = FlagsState(sym=(mn, a, b, 64))
                elif k == "VM_CALL_STACK":
                    _exec_call(st, pop1(), stmts)
                elif k == "VM_CALL_VA":
                    _exec_call(st, Const(int(ins.args[0])), stmts)
                elif k in ("VM_RET_STACK", "VM_RET_IMM16"):
                    rv = st.regs.get("rax", ZERO)
                    if ret_desc == "V":
                        stmts.append("RETURN")
                        ret_exprs.append("V")
                    else:
                        rs = _expr_str(rv)
                        stmts.append(f"RETURN {rs}")
                        ret_exprs.append(rs)
                    done_block = True
                    break
                elif k == "JMP":
                    next_hop = ins.targets[0]
                    break
                elif k == "JCC":
                    cc = str(ins.args[0])
                    ft, tk = ins.targets
                    ev = st.flags.eval_cc(cc)
                    if ev is True:
                        next_hop = tk
                        break
                    if ev is False:
                        next_hop = ft
                        break
                    cond = _flag_to_expr(st.flags, cc)
                    exc_hit = _is_exc_sym(cond)
                    if exc_hit is not None:
                        exc_sym, exc_is_tk = exc_hit
                        exc_cid = int(exc_sym.name[4:]) if exc_sym.name[4:].isdigit() else -1
                        exc_tgt = tk if exc_is_tk else ft
                        norm_tgt = ft if exc_is_tk else tk
                        exc_st = subst_state(st, exc_sym, ONE)
                        if exc_cid >= 0:
                            exc_st.exc_known[exc_cid] = 1
                        if _probe_exc_is_trivial(exc_tgt[0], exc_tgt[1], exc_st):
                            st = subst_state(st, exc_sym, ZERO)
                            if exc_cid >= 0:
                                st.exc_known[exc_cid] = 0
                            next_hop = norm_tgt
                            break
                        norm_st = subst_state(st, exc_sym, ZERO)
                        if exc_cid >= 0:
                            norm_st.exc_known[exc_cid] = 0
                        tk_st = exc_st if exc_is_tk else norm_st
                        ft_st = norm_st if exc_is_tk else exc_st
                        ft_bid = register_entry(ft[0], ft[1], ft_st)
                        tk_bid = register_entry(tk[0], tk[1], tk_st)
                        stmts.append(f"IF {_expr_str(cond)} GOTO B{tk_bid} ELSE B{ft_bid}")
                        if tk_bid >= 0:
                            succs.append(("true", tk_bid))
                        if ft_bid >= 0:
                            succs.append(("false", ft_bid))
                        done_block = True
                        break
                    cmov = _find_innermost_cmovne(cond)
                    if cmov is not None:
                        ct = subst_expr(cond, cmov, cmov.b, mem)
                        cf = subst_expr(cond, cmov, cmov.a, mem)
                        if ct != cond and cf != cond:
                            st_t = subst_state(st, cmov, cmov.b, mem)
                            st_f = subst_state(st, cmov, cmov.a, mem)
                            tk_bid = register_entry(ins.pc, ins.r14_in, st_t, keep_exact=True)
                            ft_bid = register_entry(ins.pc, ins.r14_in, st_f, keep_exact=True)
                            stmts.append(f"IF {_expr_str(cmov.c)} GOTO B{tk_bid} ELSE B{ft_bid}")
                            if tk_bid >= 0:
                                succs.append(("true", tk_bid))
                            if ft_bid >= 0:
                                succs.append(("false", ft_bid))
                            done_block = True
                            break
                    mflag = _find_innermost_mem_flag(cond)
                    if mflag is not None:
                        ct = subst_expr(cond, mflag, ONE, mem)
                        cf = subst_expr(cond, mflag, ZERO, mem)
                        if ct != cond and cf != cond:
                            st_t = subst_state(st, mflag, ONE, mem)
                            st_f = subst_state(st, mflag, ZERO, mem)
                            tk_bid = register_entry(ins.pc, ins.r14_in, st_t, keep_exact=True)
                            ft_bid = register_entry(ins.pc, ins.r14_in, st_f, keep_exact=True)
                            stmts.append(f"IF {_expr_str(mflag)} GOTO B{tk_bid} ELSE B{ft_bid}")
                            if tk_bid >= 0:
                                succs.append(("true", tk_bid))
                            if ft_bid >= 0:
                                succs.append(("false", ft_bid))
                            done_block = True
                            break
                    tk_st, ft_st = st, st
                    if isinstance(cond, FlagCond) and ((cond.op == "test" and cond.lhs == cond.rhs) or (cond.op == "cmp" and cond.rhs == ZERO)):
                        x = cond.lhs
                        while isinstance(x, Un) and x.op in ("zext8", "zext16", "zext32"):
                            x = x.a
                        if isinstance(x, Sym):
                            if cond.cc == "e":
                                tk_st = subst_state(st, x, ZERO)
                                ft_st = st.copy()
                                ft_st.non_null = st.non_null | {x}
                            elif cond.cc == "ne":
                                tk_st = st.copy()
                                tk_st.non_null = st.non_null | {x}
                                ft_st = subst_state(st, x, ZERO)
                    ft_bid = register_entry(ft[0], ft[1], ft_st)
                    tk_bid = register_entry(tk[0], tk[1], tk_st)
                    stmts.append(f"IF {_expr_str(cond)} GOTO B{tk_bid} ELSE B{ft_bid}")
                    if tk_bid >= 0:
                        succs.append(("true", tk_bid))
                    if ft_bid >= 0:
                        succs.append(("false", ft_bid))
                    done_block = True
                    break

            if done_block or next_hop is None:
                break
            cur_pc, cur_r14 = next_hop
            if (cur_pc, cur_r14) in seen_entries:
                ck = st.concrete_key()
                hit = next((ebid for eck, ebid, _ in seen_entries[(cur_pc, cur_r14)] if eck == ck), None)
                if hit is not None and hit != bid:
                    stmts.append(f"GOTO B{hit}")
                    succs.append(("fall", hit))
                    break

        blk["stmts"] = stmts
        blk["succs"] = succs
        for _, dst in succs:
            sem_blocks[dst]["preds"].append(bid)  # type: ignore[union-attr]

    text_lines: list[str] = []
    for b in sem_blocks:
        s_str = ", ".join(f"{lbl}:B{dst}" for lbl, dst in b["succs"])  # type: ignore[index]
        text_lines.append(f"  B{b['id']} ({b['pc']}) -> [{s_str}]:")
        for s in b["stmts"]:  # type: ignore[index]
            text_lines.append(f"    {s}")

    return {
        "sig": sig,
        "kind": binding["kind"],
        "is_static": is_static,
        "vm_index": int(binding["vm_index"]),
        "sem_blocks": len(sem_blocks),
        "total_stmts": sum(len(b["stmts"]) for b in sem_blocks),  # type: ignore[arg-type]
        "jni_calls": dict(jni_calls.most_common()),
        "helpers_used": sorted(helpers_used),
        "strings": list(dict.fromkeys(strings_found)),
        "class_refs": sorted(class_refs),
        "method_refs": sorted(method_refs),
        "field_refs": sorted(field_refs),
        "ret_exprs": list(dict.fromkeys(ret_exprs))[:10],
        "errors": errors,
        "truncated": truncated,
        "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        "ir_text": "\n".join(text_lines),
    }
