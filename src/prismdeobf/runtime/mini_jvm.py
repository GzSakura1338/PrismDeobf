from __future__ import annotations

import collections
import io
import math
import re
import struct
from pathlib import Path
from typing import Callable, Optional, Sequence
import zipfile


class UnsupportedOpcodeError(Exception):
    pass


Unsupported = UnsupportedOpcodeError


class JavaThrow(Exception):
    def __init__(self, cls: str, obj: Optional[JObj] = None, message: str = "") -> None:
        super().__init__(f"{cls}: {message}" if message else cls)
        self.cls = cls
        self.obj = obj
        self.message = message


class L(int):
    pass


class D(float):
    pass


class F(float):
    pass


def i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x & 0x80000000 else x


def i64(x: int) -> L:
    x &= (1 << 64) - 1
    return L(x - (1 << 64) if x >> 63 else x)


def f32(x: float) -> F:
    try:
        return F(struct.unpack("<f", struct.pack("<f", x))[0])
    except OverflowError:
        return F(math.copysign(math.inf, x))


def d2i(x: float) -> int:
    if x != x:
        return 0
    if x >= 2147483647:
        return 2147483647
    if x <= -2147483648:
        return -2147483648
    return int(x)


def d2l(x: float) -> L:
    if x != x:
        return L(0)
    if x >= 9.223372036854775807e18:
        return L(9223372036854775807)
    if x <= -9.223372036854775808e18:
        return L(-9223372036854775808)
    return L(int(x))


def idiv(a: int, b: int) -> int:
    if b == 0:
        raise JavaThrow("java/lang/ArithmeticException", message="/ by zero")
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def irem(a: int, b: int) -> int:
    if b == 0:
        raise JavaThrow("java/lang/ArithmeticException", message="/ by zero")
    return a - idiv(a, b) * b


def fdiv(a: float, b: float) -> float:
    try:
        return a / b
    except ZeroDivisionError:
        if a == 0 or a != a:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)


class JObj:
    def __init__(self, cls: str) -> None:
        self.cls = cls
        self.fields: dict[str, object] = {}
        self.items: list[object] = []


class JArr:
    def __init__(self, et: str, n: int) -> None:
        self.et = et
        d: object = {
            "I": 0,
            "J": L(0),
            "F": F(0.0),
            "D": D(0.0),
            "Z": 0,
            "B": 0,
            "S": 0,
            "C": 0,
        }.get(et)
        self.data: list[object] = [d] * n


class ParsedClass:
    def __init__(self) -> None:
        self.cp: list[object] = []
        self.access: int = 0
        self.name: str = ""
        self.super: Optional[str] = None
        self.ifaces: list[str] = []
        self.fields: list[dict[str, object]] = []
        self.methods: dict[tuple[str, str], dict[str, object]] = {}
        self.bsm: list[tuple[int, tuple[int, ...]]] = []
        self.annotations: dict[str, dict[str, object]] = {}
        self.indy_cache: dict[int, tuple[str, str, str, str]] = {}


Cls = ParsedClass

DEFAULT_PRIMITIVES: dict[str, object] = {
    "I": 0,
    "Z": 0,
    "B": 0,
    "S": 0,
    "C": 0,
    "J": L(0),
    "F": F(0.0),
    "D": D(0.0),
}

MethodHandler = Callable[["MiniJvm", Optional[object], list[object]], object]


def mutf8_decode(b: bytes) -> str:
    out: list[str] = []
    i = 0
    n = len(b)
    while i < n:
        c = b[i]
        if c < 0x80:
            out.append(chr(c))
            i += 1
        elif (c & 0xE0) == 0xC0 and i + 1 < n:
            out.append(chr(((c & 0x1F) << 6) | (b[i + 1] & 0x3F)))
            i += 2
        elif (c & 0xF0) == 0xE0 and i + 2 < n:
            out.append(chr(((c & 0x0F) << 12) | ((b[i + 1] & 0x3F) << 6) | (b[i + 2] & 0x3F)))
            i += 3
        else:
            out.append(chr(c))
            i += 1
    return "".join(out)


def _read_element_value(data: bytes, p: int, cp: list[object]) -> tuple[object, int]:
    tag = chr(data[p])
    p += 1
    if tag == "s":
        idx = struct.unpack_from(">H", data, p)[0]
        entry = cp[idx]
        return (entry[1] if isinstance(entry, tuple) else entry), p + 2
    if tag in ("B", "C", "D", "F", "I", "J", "S", "Z"):
        idx = struct.unpack_from(">H", data, p)[0]
        entry = cp[idx]
        val = entry[1] if isinstance(entry, tuple) else entry
        if tag == "Z":
            return bool(val), p + 2
        return val, p + 2
    if tag == "c":
        idx = struct.unpack_from(">H", data, p)[0]
        entry = cp[idx]
        desc = entry[1] if isinstance(entry, tuple) else str(entry)
        return desc, p + 2
    if tag == "e":
        type_idx, const_idx = struct.unpack_from(">HH", data, p)
        te = cp[type_idx]
        ce = cp[const_idx]
        t_str = te[1] if isinstance(te, tuple) else str(te)
        c_str = ce[1] if isinstance(ce, tuple) else str(ce)
        return (t_str, c_str), p + 4
    if tag == "[":
        n = struct.unpack_from(">H", data, p)[0]
        p += 2
        arr: list[object] = []
        for _ in range(n):
            v, p = _read_element_value(data, p, cp)
            arr.append(v)
        return arr, p
    if tag == "@":
        type_idx, np_ = struct.unpack_from(">HH", data, p)
        p += 4
        te = cp[type_idx]
        t_str = te[1] if isinstance(te, tuple) else str(te)
        sub: dict[str, object] = {}
        for _ in range(np_):
            ni = struct.unpack_from(">H", data, p)[0]
            p += 2
            v, p = _read_element_value(data, p, cp)
            ne = cp[ni]
            sub[ne[1] if isinstance(ne, tuple) else str(ne)] = v
        return {"type": t_str, "values": sub}, p
    raise ValueError(f"不支持的注解元素标签: {tag!r}")


def _parse_runtime_visible_annotations(data: bytes, p: int, cp: list[object]) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    q = p
    na = struct.unpack_from(">H", data, q)[0]
    q += 2
    for _ in range(na):
        ti, np_ = struct.unpack_from(">HH", data, q)
        q += 4
        vals: dict[str, object] = {}
        for _ in range(np_):
            ni = struct.unpack_from(">H", data, q)[0]
            q += 2
            v, q = _read_element_value(data, q, cp)
            ne = cp[ni]
            vals[ne[1] if isinstance(ne, tuple) else str(ne)] = v
        te = cp[ti]
        desc = te[1] if isinstance(te, tuple) else str(te)
        if desc.startswith("L") and desc.endswith(";"):
            out[desc[1:-1]] = vals
        else:
            out[desc] = vals
    return out


def parse_class(data: bytes) -> ParsedClass:
    (cpn,) = struct.unpack_from(">H", data, 8)
    p = 10
    cp: list[object] = [None] * cpn
    i = 1
    while i < cpn:
        t = data[p]
        p += 1
        if t == 1:
            (ln,) = struct.unpack_from(">H", data, p)
            p += 2
            cp[i] = (1, mutf8_decode(data[p:p + ln]))
            p += ln
        elif t == 3:
            cp[i] = (3, struct.unpack_from(">i", data, p)[0])
            p += 4
        elif t == 4:
            cp[i] = (4, F(struct.unpack_from(">f", data, p)[0]))
            p += 4
        elif t == 5:
            cp[i] = (5, L(struct.unpack_from(">q", data, p)[0]))
            p += 8
            i += 1
        elif t == 6:
            cp[i] = (6, D(struct.unpack_from(">d", data, p)[0]))
            p += 8
            i += 1
        elif t in (7, 8, 16, 19, 20):
            cp[i] = (t, struct.unpack_from(">H", data, p)[0])
            p += 2
        elif t in (9, 10, 11, 12, 17, 18):
            a, b = struct.unpack_from(">HH", data, p)
            cp[i] = (t, a, b)
            p += 4
        elif t == 15:
            cp[i] = (15, data[p], struct.unpack_from(">H", data, p + 1)[0])
            p += 3
        else:
            raise ValueError(f"未知常量池标签: {t}")
        i += 1

    c = ParsedClass()
    c.cp = cp
    acc, this, sup, ic = struct.unpack_from(">HHHH", data, p)
    p += 8
    c.access = acc
    c.name = str(cp[cp[this][1]][1])  # type: ignore[index]
    c.super = str(cp[cp[sup][1]][1]) if sup else None  # type: ignore[index]
    c.ifaces = [str(cp[cp[struct.unpack_from(">H", data, p + 2 * k)[0]][1]][1]) for k in range(ic)]  # type: ignore[index]
    p += 2 * ic

    for kind in ("f", "m"):
        (n,) = struct.unpack_from(">H", data, p)
        p += 2
        for _ in range(n):
            a, ni, di, ac = struct.unpack_from(">HHHH", data, p)
            p += 8
            m: dict[str, object] = {
                "acc": a,
                "name": str(cp[ni][1]),  # type: ignore[index]
                "desc": str(cp[di][1]),  # type: ignore[index]
                "code": None,
                "exc": [],
                "cv": None,
                "maxl": 0,
            }
            for _ in range(ac):
                an, al = struct.unpack_from(">HI", data, p)
                p += 6
                aname = str(cp[an][1])  # type: ignore[index]
                if aname == "Code" and kind == "m":
                    _ms, ml, cl = struct.unpack_from(">HHI", data, p)
                    m["code"] = data[p + 8:p + 8 + cl]
                    m["maxl"] = ml
                    q = p + 8 + cl
                    (el,) = struct.unpack_from(">H", data, q)
                    q += 2
                    exc_list: list[tuple[int, int, int, int]] = m["exc"]  # type: ignore[assignment]
                    for _ in range(el):
                        exc_list.append(struct.unpack_from(">HHHH", data, q))
                        q += 8
                elif aname == "ConstantValue" and kind == "f":
                    m["cv"] = struct.unpack_from(">H", data, p)[0]
                p += al
            if kind == "f":
                c.fields.append(m)
            else:
                c.methods[(str(m["name"]), str(m["desc"]))] = m

    (ac,) = struct.unpack_from(">H", data, p)
    p += 2
    for _ in range(ac):
        an, al = struct.unpack_from(">HI", data, p)
        p += 6
        aname = str(cp[an][1])  # type: ignore[index]
        if aname == "BootstrapMethods":
            (nb,) = struct.unpack_from(">H", data, p)
            q = p + 2
            for _ in range(nb):
                mref, na = struct.unpack_from(">HH", data, q)
                q += 4
                c.bsm.append((mref, struct.unpack_from(f">{na}H", data, q)))
                q += 2 * na
        elif aname == "RuntimeVisibleAnnotations":
            c.annotations.update(_parse_runtime_visible_annotations(data, p, cp))
        p += al
    return c


def parse_annotations(data: bytes) -> dict[str, dict[str, object]]:
    return parse_class(data).annotations


def decode_bytecode(code: bytes) -> dict[int, tuple[int, tuple[object, ...], int]]:
    out: dict[int, tuple[int, tuple[object, ...], int]] = {}
    p = 0
    n = len(code)
    while p < n:
        op = code[p]
        s = p
        arg: tuple[object, ...]
        if op == 0x10:
            arg = (struct.unpack_from(">b", code, p + 1)[0],)
            p += 2
        elif op == 0x11:
            arg = (struct.unpack_from(">h", code, p + 1)[0],)
            p += 3
        elif op == 0x12:
            arg = (code[p + 1],)
            p += 2
        elif op in (0x13, 0x14):
            arg = (struct.unpack_from(">H", code, p + 1)[0],)
            p += 3
        elif 0x15 <= op <= 0x19 or 0x36 <= op <= 0x3A or op in (0xA9, 0xBC):
            arg = (code[p + 1],)
            p += 2
        elif op == 0x84:
            arg = (code[p + 1], struct.unpack_from(">b", code, p + 2)[0])
            p += 3
        elif 0x99 <= op <= 0xA8 or op in (0xC6, 0xC7):
            arg = (s + struct.unpack_from(">h", code, p + 1)[0],)
            p += 3
        elif op in (0xC8, 0xC9):
            arg = (s + struct.unpack_from(">i", code, p + 1)[0],)
            p += 5
        elif op in (0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xBB, 0xBD, 0xC0, 0xC1):
            arg = (struct.unpack_from(">H", code, p + 1)[0],)
            p += 3
        elif op in (0xB9, 0xBA):
            arg = (struct.unpack_from(">H", code, p + 1)[0],)
            p += 5
        elif op == 0xC5:
            arg = (struct.unpack_from(">H", code, p + 1)[0], code[p + 3])
            p += 4
        elif op == 0xAA:
            q = (p + 4) & ~3
            dflt, lo, hi = struct.unpack_from(">iii", code, q)
            offs = struct.unpack_from(f">{hi - lo + 1}i", code, q + 12)
            arg = (s + dflt, lo, [s + o for o in offs])
            p = q + 12 + 4 * (hi - lo + 1)
        elif op == 0xAB:
            q = (p + 4) & ~3
            dflt, np_ = struct.unpack_from(">ii", code, q)
            pairs: dict[int, int] = {}
            for k in range(np_):
                kk, oo = struct.unpack_from(">ii", code, q + 8 + 8 * k)
                pairs[kk] = s + oo
            arg = (s + dflt, pairs)
            p = q + 8 + 8 * np_
        elif op == 0xC4:
            op2 = code[p + 1]
            if op2 == 0x84:
                arg = (struct.unpack_from(">H", code, p + 2)[0], struct.unpack_from(">h", code, p + 4)[0])
                p += 6
                op = 0x84
            else:
                arg = (struct.unpack_from(">H", code, p + 2)[0],)
                p += 4
                op = op2
        else:
            arg = ()
            p += 1
        out[s] = (op, arg, p)
    return out


decode = decode_bytecode


def arg_types(desc: str) -> tuple[list[str], str]:
    i = 1
    res: list[str] = []
    while desc[i] != ")":
        c = desc[i]
        if c in "BCDFIJSZ":
            res.append(c)
            i += 1
        elif c == "L":
            j = desc.index(";", i)
            res.append("L")
            i = j + 1
        else:
            j = i
            while desc[j] == "[":
                j += 1
            if desc[j] == "L":
                j = desc.index(";", j)
            res.append("L")
            i = j + 1
    return res, desc[desc.index(")") + 1:]


class MiniJvm:
    """轻量纯 Python JVM 字节码解释器，用于在零宿主机类加载前提下静态解释 JAR 方法。"""

    def __init__(
        self,
        jar_path: Optional[Path | str] = None,
        *,
        jar_bytes: Optional[bytes] = None,
        class_map: Optional[dict[str, bytes]] = None,
        max_steps: int = 50_000_000,
    ) -> None:
        self._zf: Optional[zipfile.ZipFile] = None
        self._class_bytes: dict[str, bytes] = {}
        self.raw: dict[str, str] = {}
        if jar_path is not None:
            self._zf = zipfile.ZipFile(jar_path, "r")
            self.raw = {i.filename[:-6]: i.filename for i in self._zf.infolist() if i.filename.endswith(".class")}
        elif jar_bytes is not None:
            self._zf = zipfile.ZipFile(io.BytesIO(jar_bytes), "r")
            self.raw = {i.filename[:-6]: i.filename for i in self._zf.infolist() if i.filename.endswith(".class")}
        if class_map is not None:
            for k, v in class_map.items():
                norm = k[:-6] if k.endswith(".class") else k.replace(".", "/")
                self._class_bytes[norm] = bytes(v)
                self.raw.setdefault(norm, f"{norm}.class")
        self.classes: dict[str, ParsedClass] = {}
        self.statics: dict[tuple[str, str], object] = {}
        self.init_state: dict[str, str] = {}
        self.errors: dict[str, str] = {}
        self.decoded: dict[tuple[str, str, str], dict[int, tuple[int, tuple[object, ...], int]]] = {}
        self.max_steps = max_steps
        self.steps = 0
        self.intern: dict[str, str] = {}
        self._static_handlers: dict[tuple[str, str, str], MethodHandler] = {}
        self._virtual_handlers: dict[tuple[str, str, str], MethodHandler] = {}

    @classmethod
    def from_jar_path(cls, jar_path: Path | str, *, max_steps: int = 50_000_000) -> MiniJvm:
        return cls(jar_path=jar_path, max_steps=max_steps)

    @classmethod
    def from_jar_bytes(cls, data: bytes, *, max_steps: int = 50_000_000) -> MiniJvm:
        return cls(jar_bytes=data, max_steps=max_steps)

    @classmethod
    def from_class_map(cls, class_map: dict[str, bytes], *, max_steps: int = 50_000_000) -> MiniJvm:
        return cls(class_map=class_map, max_steps=max_steps)

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    def __enter__(self) -> MiniJvm:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def register_static_handler(self, owner: str, name: str, desc: str, fn: MethodHandler) -> None:
        self._static_handlers[(owner.replace(".", "/"), name, desc)] = fn

    def register_virtual_handler(self, owner: str, name: str, desc: str, fn: MethodHandler) -> None:
        self._virtual_handlers[(owner.replace(".", "/"), name, desc)] = fn

    def _read_class_bytes(self, name: str) -> Optional[bytes]:
        if name in self._class_bytes:
            return self._class_bytes[name]
        if self._zf is not None and name in self.raw:
            return self._zf.read(self.raw[name])
        return None

    def cls(self, name: str) -> Optional[ParsedClass]:
        norm = name.replace(".", "/")
        c = self.classes.get(norm)
        if c is None:
            raw = self._read_class_bytes(norm)
            if raw is not None:
                c = parse_class(raw)
                self.classes[norm] = c
        return c

    def annotations(self, cname: str) -> dict[str, dict[str, object]]:
        c = self.cls(cname)
        return dict(c.annotations) if c is not None else {}

    def find_method(self, cname: Optional[str], name: str, desc: str) -> tuple[Optional[ParsedClass], Optional[dict[str, object]]]:
        cur = cname
        while cur:
            c = self.cls(cur)
            if not c:
                return None, None
            m = c.methods.get((name, desc))
            if m:
                return c, m
            for iface in c.ifaces:
                r = self.find_method(iface, name, desc)
                if r[1]:
                    return r
            cur = c.super
        return None, None

    def has_method(self, cname: str, name: str, desc: str) -> bool:
        norm = cname.replace(".", "/")
        if (norm, name, desc) in self._static_handlers or (norm, name, desc) in self._virtual_handlers:
            return True
        _c, m = self.find_method(norm, name, desc)
        return bool(m and m.get("code"))

    def is_assignable(self, target_cls: str, sub_cls: str) -> bool:
        target = target_cls.replace(".", "/")
        sub = sub_cls.replace(".", "/")
        if target == sub or target == "java/lang/Object":
            return True
        if target == "java/lang/Throwable" and sub.endswith(("Exception", "Error", "Throwable")):
            return True
        if target == "java/lang/Exception" and sub.endswith("Exception"):
            return True
        if target == "java/lang/RuntimeException" and sub in (
            "java/lang/NullPointerException",
            "java/lang/ArithmeticException",
            "java/lang/ArrayIndexOutOfBoundsException",
            "java/lang/NegativeArraySizeException",
            "java/lang/NumberFormatException",
            "java/lang/IllegalArgumentException",
            "java/lang/IllegalStateException",
            "java/lang/ClassCastException",
            "java/lang/IndexOutOfBoundsException",
            "java/lang/UnsupportedOperationException",
        ):
            return True
        seen: set[str] = set()
        queue = collections.deque([sub])
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            if cur == target:
                return True
            c = self.cls(cur)
            if c is None:
                continue
            if c.super:
                queue.append(c.super)
            queue.extend(c.ifaces)
        return False

    def ensure_init(self, cname: str) -> None:
        norm = cname.replace(".", "/")
        if norm in self.init_state:
            return
        c = self.cls(norm)
        self.init_state[norm] = "busy"
        if not c:
            return
        if c.super:
            self.ensure_init(c.super)
        for f in c.fields:
            if int(f["acc"]) & 8:
                v: object = DEFAULT_PRIMITIVES.get(str(f["desc"]), None)
                if f["cv"] is not None:
                    e = c.cp[int(f["cv"])]  # type: ignore[arg-type]
                    v = e[1] if e[0] != 8 else c.cp[e[1]][1]  # type: ignore[index]
                self.statics[(norm, str(f["name"]))] = v
        m = c.methods.get(("<clinit>", "()V"))
        if m and m["code"]:
            try:
                self.run(c, m, [])
            except (UnsupportedOpcodeError, JavaThrow, RecursionError) as exc:
                self.errors[norm] = f"{type(exc).__name__}: {getattr(exc, 'cls', exc)}"
        self.init_state[norm] = "done"

    def get_static(self, cname: str, fname: str) -> object:
        k: Optional[str] = cname.replace(".", "/")
        while k:
            self.ensure_init(k)
            if (k, fname) in self.statics:
                return self.statics[(k, fname)]
            c = self.cls(k)
            if not c:
                break
            k = c.super
        return None

    def set_static(self, cname: str, fname: str, v: object) -> None:
        k: Optional[str] = cname.replace(".", "/")
        while k:
            if (k, fname) in self.statics:
                self.statics[(k, fname)] = v
                return
            c = self.cls(k)
            if not c:
                break
            k = c.super
        self.statics[(cname.replace(".", "/"), fname)] = v

    def memberref(self, c: ParsedClass, idx: int) -> tuple[str, str, str]:
        e = c.cp[idx]  # type: ignore[index]
        owner = str(c.cp[c.cp[e[1]][1]][1])  # type: ignore[index]
        nt = c.cp[e[2]]  # type: ignore[index]
        return owner, str(c.cp[nt[1]][1]), str(c.cp[nt[2]][1])  # type: ignore[index]

    def ldc(self, c: ParsedClass, idx: int) -> object:
        e = c.cp[idx]  # type: ignore[index]
        tag = e[0]
        if tag in (3, 4, 5, 6):
            return e[1]
        if tag == 8:
            return c.cp[e[1]][1]  # type: ignore[index]
        if tag == 7:
            o = JObj("java/lang/Class")
            o.fields["name"] = str(c.cp[e[1]][1])  # type: ignore[index]
            return o
        if tag == 16:
            o = JObj("java/lang/invoke/MethodType")
            o.fields["desc"] = str(c.cp[e[1]][1])  # type: ignore[index]
            return o
        if tag == 15:
            ref_kind = int(e[1])
            ref_owner, ref_name, ref_desc = self.memberref(c, int(e[2]))
            mh = JObj("java/lang/invoke/MethodHandle")
            mh.fields.update(
                mh_tag=ref_kind,
                mh_kind="static" if ref_kind == 6 else "virtual",
                mh_owner=ref_owner,
                mh_name=ref_name,
                mh_desc=ref_desc,
            )
            return mh
        raise UnsupportedOpcodeError(f"ldc tag {tag}")

    @staticmethod
    def _coerce_arg(desc_t: str, val: object) -> object:
        if val is None:
            return None
        if desc_t == "J" and not isinstance(val, L):
            return L(int(val))
        if desc_t == "D" and not isinstance(val, D):
            return D(float(val))
        if desc_t == "F" and not isinstance(val, F):
            return F(float(val))
        return val

    def invoke(
        self,
        cname: str,
        name: str,
        desc: str,
        args: Sequence[object] = (),
        recv: Optional[object] = None,
    ) -> object:
        owner = cname.replace(".", "/")
        atypes, _ = arg_types(desc)
        arg_list = [
            self._coerce_arg(atypes[i], v) if i < len(atypes) else v
            for i, v in enumerate(args)
        ]
        if recv is None:
            handler = self._static_handlers.get((owner, name, desc))
            if handler is not None:
                return handler(self, None, arg_list)
            self.ensure_init(owner)
            return self.call(owner, name, desc, arg_list)
        if isinstance(recv, JObj):
            target = recv.cls
        else:
            target = owner
        v_handler = self._virtual_handlers.get((target, name, desc)) or self._virtual_handlers.get((owner, name, desc))
        if v_handler is not None:
            return v_handler(self, recv, arg_list)
        c, m = self.find_method(target, name, desc)
        if c is not None and m is not None and m["code"]:
            return self.run(c, m, [recv] + arg_list)
        return self.jdk_method(recv, owner, name, desc, arg_list)

    def invoke_static_builtin(self, owner: str, name: str, desc: str, args: list[object]) -> object:
        handler = self._static_handlers.get((owner, name, desc))
        if handler is not None:
            return handler(self, None, args)
        if owner == "java/lang/Class" and name == "forName":
            o = JObj("java/lang/Class")
            o.fields["name"] = str(args[0]).replace(".", "/")
            return o
        if owner == "java/lang/invoke/MethodType" and name == "fromMethodDescriptorString":
            o = JObj("java/lang/invoke/MethodType")
            o.fields["desc"] = str(args[0])
            return o
        if owner == "java/lang/Integer" and name == "parseInt":
            try:
                radix = int(args[1]) if len(args) > 1 else 10
                return i32(int(str(args[0]), radix))
            except ValueError:
                raise JavaThrow("java/lang/NumberFormatException", message=str(args[0]))
        if owner == "java/lang/Long" and name == "parseLong":
            try:
                radix = int(args[1]) if len(args) > 1 else 10
                return i64(int(str(args[0]), radix))
            except ValueError:
                raise JavaThrow("java/lang/NumberFormatException", message=str(args[0]))
        if owner == "java/lang/Double":
            if name == "longBitsToDouble":
                return D(struct.unpack("<d", struct.pack("<q", int(args[0])))[0])
            if name in ("doubleToRawLongBits", "doubleToLongBits"):
                return L(struct.unpack("<q", struct.pack("<d", float(args[0])))[0])
            if name == "valueOf":
                return D(float(args[0]))
        if owner == "java/lang/Float":
            if name == "intBitsToFloat":
                return F(struct.unpack("<f", struct.pack("<i", int(args[0])))[0])
            if name in ("floatToRawIntBits", "floatToIntBits"):
                return struct.unpack("<i", struct.pack("<f", float(args[0])))[0]
            if name == "valueOf":
                return F(float(args[0]))
        if owner == "java/lang/Math":
            fn = {
                "abs": abs,
                "sqrt": math.sqrt,
                "floor": math.floor,
                "ceil": math.ceil,
                "sin": math.sin,
                "cos": math.cos,
            }.get(name)
            if name in ("max", "min"):
                v = (max if name == "max" else min)(args[0], args[1])  # type: ignore[arg-type]
                return type(args[0])(v)
            if fn is not None:
                v = fn(args[0])  # type: ignore[arg-type]
                return D(v) if desc.endswith("D") else type(args[0])(v)
        if owner == "java/lang/String" and name == "valueOf":
            v0 = args[0]
            if desc.startswith("(C)"):
                return chr(int(v0))
            if desc.startswith("(Z)"):
                return "true" if v0 else "false"
            if v0 is None:
                return "null"
            return str(v0)
        if owner in ("java/lang/Integer", "java/lang/Long", "java/lang/Short", "java/lang/Byte", "java/lang/Character", "java/lang/Boolean") and name == "valueOf":
            return args[0]
        raise UnsupportedOpcodeError(f"static {owner}.{name}{desc}")

    def call(self, c_owner: str, name: str, desc: str, args: list[object], virtual_recv: Optional[object] = None) -> object:
        handler = self._static_handlers.get((c_owner, name, desc))
        if handler is not None:
            return handler(self, virtual_recv, args)
        c, m = self.find_method(c_owner, name, desc)
        if not m or not m["code"] or c is None:
            return self.invoke_static_builtin(c_owner, name, desc, args)
        return self.run(c, m, args)

    def run(self, c: ParsedClass, m: dict[str, object], args: list[object]) -> object:
        key = (c.name, str(m["name"]), str(m["desc"]))
        dec = self.decoded.get(key)
        if dec is None:
            code = m["code"]
            assert isinstance(code, (bytes, bytearray))
            dec = decode_bytecode(bytes(code))
            self.decoded[key] = dec
        loc: list[object] = [None] * (int(m["maxl"]) + 2)
        i = 0
        for arg in args:
            loc[i] = arg
            i += 2 if isinstance(arg, (L, D)) else 1
        stack: list[object] = []
        pc = 0
        push = stack.append
        pop = stack.pop
        cp = c.cp
        while True:
            self.steps += 1
            if self.steps > self.max_steps:
                raise UnsupportedOpcodeError("step budget")
            try:
                op, a, nxt = dec[pc]
            except KeyError:
                raise UnsupportedOpcodeError(f"bad pc {pc}")
            try:
                npc = nxt
                if op == 0x00:
                    pass
                elif op == 0x01:
                    push(None)
                elif 0x02 <= op <= 0x08:
                    push(op - 3)
                elif op in (0x09, 0x0A):
                    push(L(op - 9))
                elif 0x0B <= op <= 0x0D:
                    push(F(float(op - 0x0B)))
                elif op in (0x0E, 0x0F):
                    push(D(float(op - 0x0E)))
                elif op in (0x10, 0x11):
                    push(a[0])
                elif op in (0x12, 0x13, 0x14):
                    push(self.ldc(c, int(a[0])))
                elif 0x15 <= op <= 0x19:
                    push(loc[int(a[0])])
                elif 0x1A <= op <= 0x2D:
                    push(loc[(op - 0x1A) % 4])
                elif op in (0x2E, 0x2F, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35):
                    idx = int(pop())
                    arr = pop()
                    if arr is None:
                        raise JavaThrow("java/lang/NullPointerException")
                    if not isinstance(arr, JArr) or not (0 <= idx < len(arr.data)):
                        raise JavaThrow("java/lang/ArrayIndexOutOfBoundsException")
                    push(arr.data[idx])
                elif 0x36 <= op <= 0x3A:
                    loc[int(a[0])] = pop()
                elif 0x3B <= op <= 0x4E:
                    loc[(op - 0x3B) % 4] = pop()
                elif 0x4F <= op <= 0x56:
                    v = pop()
                    idx = int(pop())
                    arr = pop()
                    if arr is None:
                        raise JavaThrow("java/lang/NullPointerException")
                    if not isinstance(arr, JArr) or not (0 <= idx < len(arr.data)):
                        raise JavaThrow("java/lang/ArrayIndexOutOfBoundsException")
                    if op == 0x54:
                        v = ((int(v) + 128) & 0xFF) - 128
                    elif op == 0x55:
                        v = int(v) & 0xFFFF
                    elif op == 0x56:
                        v = ((int(v) + 32768) & 0xFFFF) - 32768
                    arr.data[idx] = v
                elif op == 0x57:
                    pop()
                elif op == 0x58:
                    v = pop()
                    if not isinstance(v, (L, D)):
                        pop()
                elif op == 0x59:
                    push(stack[-1])
                elif op == 0x5A:
                    v1 = pop()
                    v2 = pop()
                    push(v1)
                    push(v2)
                    push(v1)
                elif op == 0x5B:
                    v1 = pop()
                    v2 = pop()
                    if isinstance(v2, (L, D)):
                        push(v1)
                        push(v2)
                        push(v1)
                    else:
                        v3 = pop()
                        push(v1)
                        push(v3)
                        push(v2)
                        push(v1)
                elif op == 0x5C:
                    v1 = stack[-1]
                    if isinstance(v1, (L, D)):
                        push(v1)
                    else:
                        v2 = stack[-2]
                        push(v2)
                        push(v1)
                elif op == 0x5D:
                    v1 = pop()
                    if isinstance(v1, (L, D)):
                        v2 = pop()
                        push(v1)
                        push(v2)
                        push(v1)
                    else:
                        v2 = pop()
                        v3 = pop()
                        push(v2)
                        push(v1)
                        push(v3)
                        push(v2)
                        push(v1)
                elif op == 0x5E:
                    v1 = pop()
                    if isinstance(v1, (L, D)):
                        v2 = pop()
                        if isinstance(v2, (L, D)):
                            push(v1)
                            push(v2)
                            push(v1)
                        else:
                            v3 = pop()
                            push(v1)
                            push(v3)
                            push(v2)
                            push(v1)
                    else:
                        v2 = pop()
                        v3 = pop()
                        if isinstance(v3, (L, D)):
                            push(v2)
                            push(v1)
                            push(v3)
                            push(v2)
                            push(v1)
                        else:
                            v4 = pop()
                            push(v2)
                            push(v1)
                            push(v4)
                            push(v3)
                            push(v2)
                            push(v1)
                elif op == 0x5F:
                    v1 = pop()
                    v2 = pop()
                    push(v1)
                    push(v2)
                elif op == 0x60:
                    b = pop(); x = pop(); push(i32(int(x) + int(b)))
                elif op == 0x61:
                    b = pop(); x = pop(); push(i64(int(x) + int(b)))
                elif op == 0x62:
                    b = pop(); x = pop(); push(f32(float(x) + float(b)))
                elif op == 0x63:
                    b = pop(); x = pop(); push(D(float(x) + float(b)))
                elif op == 0x64:
                    b = pop(); x = pop(); push(i32(int(x) - int(b)))
                elif op == 0x65:
                    b = pop(); x = pop(); push(i64(int(x) - int(b)))
                elif op == 0x66:
                    b = pop(); x = pop(); push(f32(float(x) - float(b)))
                elif op == 0x67:
                    b = pop(); x = pop(); push(D(float(x) - float(b)))
                elif op == 0x68:
                    b = pop(); x = pop(); push(i32(int(x) * int(b)))
                elif op == 0x69:
                    b = pop(); x = pop(); push(i64(int(x) * int(b)))
                elif op == 0x6A:
                    b = pop(); x = pop(); push(f32(float(x) * float(b)))
                elif op == 0x6B:
                    b = pop(); x = pop(); push(D(float(x) * float(b)))
                elif op == 0x6C:
                    b = pop(); x = pop(); push(i32(idiv(int(x), int(b))))
                elif op == 0x6D:
                    b = pop(); x = pop(); push(i64(idiv(int(x), int(b))))
                elif op == 0x6E:
                    b = pop(); x = pop(); push(f32(fdiv(float(x), float(b))))
                elif op == 0x6F:
                    b = pop(); x = pop(); push(D(fdiv(float(x), float(b))))
                elif op == 0x70:
                    b = pop(); x = pop(); push(i32(irem(int(x), int(b))))
                elif op == 0x71:
                    b = pop(); x = pop(); push(i64(irem(int(x), int(b))))
                elif op in (0x72, 0x73):
                    b = pop(); x = pop()
                    fb = float(b)
                    push((F if op == 0x72 else D)(math.fmod(float(x), fb) if fb else math.nan))
                elif op == 0x74:
                    push(i32(-int(pop())))
                elif op == 0x75:
                    push(i64(-int(pop())))
                elif op == 0x76:
                    push(F(-float(pop())))
                elif op == 0x77:
                    push(D(-float(pop())))
                elif op == 0x78:
                    b = pop(); x = pop(); push(i32(int(x) << (int(b) & 31)))
                elif op == 0x79:
                    b = pop(); x = pop(); push(i64(int(x) << (int(b) & 63)))
                elif op == 0x7A:
                    b = pop(); x = pop(); push(i32(int(x) >> (int(b) & 31)))
                elif op == 0x7B:
                    b = pop(); x = pop(); push(i64(int(x) >> (int(b) & 63)))
                elif op == 0x7C:
                    b = pop(); x = pop(); push(i32((int(x) & 0xFFFFFFFF) >> (int(b) & 31)))
                elif op == 0x7D:
                    b = pop(); x = pop(); push(i64((int(x) & 0xFFFFFFFFFFFFFFFF) >> (int(b) & 63)))
                elif op == 0x7E:
                    b = pop(); x = pop(); push(i32(int(x) & int(b)))
                elif op == 0x7F:
                    b = pop(); x = pop(); push(i64(int(x) & int(b)))
                elif op == 0x80:
                    b = pop(); x = pop(); push(i32(int(x) | int(b)))
                elif op == 0x81:
                    b = pop(); x = pop(); push(i64(int(x) | int(b)))
                elif op == 0x82:
                    b = pop(); x = pop(); push(i32(int(x) ^ int(b)))
                elif op == 0x83:
                    b = pop(); x = pop(); push(i64(int(x) ^ int(b)))
                elif op == 0x84:
                    li = int(a[0])
                    loc[li] = i32(int(loc[li]) + int(a[1]))
                elif op == 0x85:
                    push(L(int(pop())))
                elif op == 0x86:
                    push(f32(float(pop())))
                elif op == 0x87:
                    push(D(float(pop())))
                elif op == 0x88:
                    push(i32(int(pop())))
                elif op == 0x89:
                    push(f32(float(pop())))
                elif op == 0x8A:
                    push(D(float(pop())))
                elif op == 0x8B:
                    push(d2i(float(pop())))
                elif op == 0x8C:
                    push(d2l(float(pop())))
                elif op == 0x8D:
                    push(D(float(pop())))
                elif op == 0x8E:
                    push(d2i(float(pop())))
                elif op == 0x8F:
                    push(d2l(float(pop())))
                elif op == 0x90:
                    push(f32(float(pop())))
                elif op == 0x91:
                    push(((int(pop()) + 128) & 0xFF) - 128)
                elif op == 0x92:
                    push(int(pop()) & 0xFFFF)
                elif op == 0x93:
                    push(((int(pop()) + 32768) & 0xFFFF) - 32768)
                elif op == 0x94:
                    b = int(pop()); x = int(pop()); push((x > b) - (x < b))
                elif 0x95 <= op <= 0x98:
                    b = float(pop()); x = float(pop())
                    if x != x or b != b:
                        push(-1 if op in (0x95, 0x97) else 1)
                    else:
                        push((x > b) - (x < b))
                elif 0x99 <= op <= 0x9E:
                    v = int(pop())
                    if (
                        (op == 0x99 and v == 0)
                        or (op == 0x9A and v != 0)
                        or (op == 0x9B and v < 0)
                        or (op == 0x9C and v >= 0)
                        or (op == 0x9D and v > 0)
                        or (op == 0x9E and v <= 0)
                    ):
                        npc = int(a[0])
                elif 0x9F <= op <= 0xA4:
                    b = int(pop()); x = int(pop())
                    if (
                        (op == 0x9F and x == b)
                        or (op == 0xA0 and x != b)
                        or (op == 0xA1 and x < b)
                        or (op == 0xA2 and x >= b)
                        or (op == 0xA3 and x > b)
                        or (op == 0xA4 and x <= b)
                    ):
                        npc = int(a[0])
                elif op in (0xA5, 0xA6):
                    b = pop(); x = pop()
                    if (x is b) == (op == 0xA5):
                        npc = int(a[0])
                elif op in (0xA7, 0xC8):
                    npc = int(a[0])
                elif op == 0xAA:
                    v = int(pop())
                    lo = int(a[1])
                    offs: list[int] = a[2]  # type: ignore[assignment]
                    npc = offs[v - lo] if lo <= v < lo + len(offs) else int(a[0])
                elif op == 0xAB:
                    v = int(pop())
                    pairs_map: dict[int, int] = a[1]  # type: ignore[assignment]
                    npc = pairs_map.get(v, int(a[0]))
                elif 0xAC <= op <= 0xB0:
                    return pop()
                elif op == 0xB1:
                    return None
                elif op == 0xB2:
                    ow, nm, _ds = self.memberref(c, int(a[0]))
                    push(self.get_static(ow, nm))
                elif op == 0xB3:
                    ow, nm, _ds = self.memberref(c, int(a[0]))
                    v = pop()
                    self.ensure_init(ow)
                    self.set_static(ow, nm, v)
                elif op == 0xB4:
                    _ow, nm, ds = self.memberref(c, int(a[0]))
                    o = pop()
                    if o is None:
                        raise JavaThrow("java/lang/NullPointerException")
                    push(o.fields.get(nm, DEFAULT_PRIMITIVES.get(ds, None)))
                elif op == 0xB5:
                    _ow, nm, _ds = self.memberref(c, int(a[0]))
                    v = pop()
                    o = pop()
                    if o is None:
                        raise JavaThrow("java/lang/NullPointerException")
                    o.fields[nm] = v
                elif op in (0xB6, 0xB7, 0xB8, 0xB9):
                    ow, nm, ds = self.memberref(c, int(a[0]))
                    ats, ret = arg_types(ds)
                    args_ = [pop() for _ in range(len(ats))][::-1]
                    if op == 0xB8:
                        self.ensure_init(ow)
                        r = self.call(ow, nm, ds, args_)
                    else:
                        recv = pop()
                        if recv is None:
                            raise JavaThrow("java/lang/NullPointerException")
                        target = recv.cls if isinstance(recv, JObj) and op != 0xB7 else ow
                        vh = self._virtual_handlers.get((target, nm, ds)) or self._virtual_handlers.get((ow, nm, ds))
                        if vh is not None:
                            r = vh(self, recv, args_)
                        else:
                            cc, mm = self.find_method(target, nm, ds)
                            if cc is not None and mm is not None and mm["code"]:
                                r = self.run(cc, mm, [recv] + args_)
                            else:
                                r = self.jdk_method(recv, ow, nm, ds, args_)
                    if ret != "V":
                        push(r)
                elif op == 0xBA:
                    ats, ret = arg_types(str(cp[cp[cp[int(a[0])][2]][2]][1]))  # type: ignore[index]
                    args_ = [pop() for _ in range(len(ats))][::-1]
                    concat_res = self._try_string_concat_indy(c, int(a[0]), args_, ats)
                    if concat_res is not None:
                        push(concat_res)
                        pc = npc
                        continue
                    kind_, owner_, name_, desc_ = self.link_indy(c, int(a[0]))
                    if kind_ == "virtual":
                        recv_ = args_[0]
                        if recv_ is None:
                            raise JavaThrow("java/lang/NullPointerException")
                        tgt_ = recv_.cls if isinstance(recv_, JObj) else owner_
                        vh_ = self._virtual_handlers.get((tgt_, name_, desc_)) or self._virtual_handlers.get((owner_, name_, desc_))
                        if vh_ is not None:
                            r = vh_(self, recv_, args_[1:])
                        else:
                            cc_, mm_ = self.find_method(tgt_, name_, desc_)
                            if cc_ is not None and mm_ is not None and mm_["code"]:
                                r = self.run(cc_, mm_, [recv_] + args_[1:])
                            else:
                                r = self.jdk_method(recv_, owner_, name_, desc_, args_[1:])
                    else:
                        self.ensure_init(owner_)
                        r = self.call(owner_, name_, desc_, args_)
                    if ret != "V":
                        push(r)
                elif op == 0xBB:
                    name = str(cp[cp[int(a[0])][1]][1])  # type: ignore[index]
                    self.ensure_init(name)
                    push(JObj(name))
                elif op == 0xBC:
                    et = {4: "Z", 5: "C", 6: "F", 7: "D", 8: "B", 9: "S", 10: "I", 11: "J"}[int(a[0])]
                    n = int(pop())
                    if n < 0:
                        raise JavaThrow("java/lang/NegativeArraySizeException")
                    push(JArr(et, n))
                elif op == 0xBD:
                    n = int(pop())
                    if n < 0:
                        raise JavaThrow("java/lang/NegativeArraySizeException")
                    push(JArr("L", n))
                elif op == 0xBE:
                    arr = pop()
                    if arr is None:
                        raise JavaThrow("java/lang/NullPointerException")
                    push(len(arr.data))
                elif op == 0xBF:
                    ex = pop()
                    if isinstance(ex, JObj):
                        msg = str(ex.fields.get("detailMessage", "")) if ex.fields.get("detailMessage") is not None else ""
                        raise JavaThrow(ex.cls, obj=ex, message=msg)
                    raise JavaThrow("java/lang/Throwable")
                elif op == 0xC0:
                    pass
                elif op == 0xC1:
                    tname = str(cp[cp[int(a[0])][1]][1])  # type: ignore[index]
                    v = pop()
                    if v is None:
                        push(0)
                    elif isinstance(v, JObj):
                        push(1 if self.is_assignable(tname, v.cls) else 0)
                    elif isinstance(v, str):
                        push(1 if tname in ("java/lang/String", "java/lang/Object", "java/lang/CharSequence") else 0)
                    elif isinstance(v, JArr):
                        push(1 if tname in ("java/lang/Object", f"[{v.et}") else 0)
                    else:
                        push(1)
                elif op in (0xC2, 0xC3):
                    pop()
                elif op == 0xC6:
                    if pop() is None:
                        npc = int(a[0])
                elif op == 0xC7:
                    if pop() is not None:
                        npc = int(a[0])
                elif op == 0xC5:
                    raise UnsupportedOpcodeError("multianewarray")
                else:
                    raise UnsupportedOpcodeError(f"opcode 0x{op:x}")
                pc = npc
            except JavaThrow as jt:
                handler = None
                exc_table: list[tuple[int, int, int, int]] = m["exc"]  # type: ignore[assignment]
                for s, e, h, t in exc_table:
                    if s <= pc < e:
                        if t == 0:
                            handler = h
                            break
                        catch_cls = str(cp[cp[t][1]][1])  # type: ignore[index]
                        if self.is_assignable(catch_cls, jt.cls):
                            handler = h
                            break
                if handler is None:
                    raise
                stack.clear()
                exc_obj = jt.obj if jt.obj is not None else JObj(jt.cls)
                if jt.message and "detailMessage" not in exc_obj.fields:
                    exc_obj.fields["detailMessage"] = jt.message
                push(exc_obj)
                pc = handler

    def _try_string_concat_indy(
        self,
        c: ParsedClass,
        idx: int,
        args: list[object],
        ats: list[str],
    ) -> Optional[str]:
        e = c.cp[idx]  # type: ignore[index]
        mref, bargs = c.bsm[int(e[1])]
        ref = c.cp[c.cp[mref][2]]  # type: ignore[index]
        owner = str(c.cp[c.cp[ref[1]][1]][1])  # type: ignore[index]
        mname = str(c.cp[c.cp[ref[2]][1]][1])  # type: ignore[index]
        if owner != "java/lang/invoke/StringConcatFactory" or mname != "makeConcatWithConstants":
            return None
        recipe = str(self.ldc(c, int(bargs[0])))
        consts = [self.ldc(c, int(x)) for x in bargs[1:]]
        parts: list[str] = []
        ai = 0
        ci = 0
        for ch in recipe:
            if ch == "\x01":
                val = args[ai]
                dt = ats[ai] if ai < len(ats) else "L"
                ai += 1
                if val is None:
                    parts.append("null")
                elif dt == "Z":
                    parts.append("true" if val else "false")
                elif dt == "C":
                    parts.append(chr(int(val)))
                else:
                    parts.append(str(val))
            elif ch == "\x02":
                cv = consts[ci]
                ci += 1
                parts.append("null" if cv is None else str(cv))
            else:
                parts.append(ch)
        return "".join(parts)

    def link_indy(self, c: ParsedClass, idx: int) -> tuple[str, str, str, str]:
        if idx in c.indy_cache:
            return c.indy_cache[idx]
        e = c.cp[idx]  # type: ignore[index]
        bi = int(e[1])
        nt = c.cp[e[2]]  # type: ignore[index]
        cs_name = str(c.cp[nt[1]][1])  # type: ignore[index]
        cs_desc = str(c.cp[nt[2]][1])  # type: ignore[index]
        mref, bargs = c.bsm[bi]
        ref = c.cp[c.cp[mref][2]]  # type: ignore[index]
        owner = str(c.cp[c.cp[ref[1]][1]][1])  # type: ignore[index]
        mname = str(c.cp[c.cp[ref[2]][1]][1])  # type: ignore[index]
        mdesc = str(c.cp[c.cp[ref[2]][2]][1])  # type: ignore[index]
        if owner.startswith("java/"):
            raise UnsupportedOpcodeError(f"indy via {owner}.{mname}")
        sargs: list[object] = []
        for x in bargs:
            ce = c.cp[x]  # type: ignore[index]
            tag = ce[0]
            if tag in (3, 4, 5, 6):
                sargs.append(ce[1])
            elif tag == 8:
                sargs.append(c.cp[ce[1]][1])  # type: ignore[index]
            elif tag == 7:
                o = JObj("java/lang/Class")
                o.fields["name"] = str(c.cp[ce[1]][1])  # type: ignore[index]
                sargs.append(o)
            elif tag == 16:
                o = JObj("java/lang/invoke/MethodType")
                o.fields["desc"] = str(c.cp[ce[1]][1])  # type: ignore[index]
                sargs.append(o)
            elif tag == 15:
                ref_kind = int(ce[1])
                ref_owner, ref_name, ref_desc = self.memberref(c, int(ce[2]))
                mh = JObj("java/lang/invoke/MethodHandle")
                mh.fields.update(
                    mh_tag=ref_kind,
                    mh_kind="static" if ref_kind == 6 else "virtual",
                    mh_owner=ref_owner,
                    mh_name=ref_name,
                    mh_desc=ref_desc,
                )
                sargs.append(mh)
            else:
                raise UnsupportedOpcodeError(f"bootstrap static arg tag {tag}")
        lookup = JObj("java/lang/invoke/MethodHandles$Lookup")
        mt = JObj("java/lang/invoke/MethodType")
        mt.fields["desc"] = cs_desc
        bc, bm = self.find_method(owner, mname, mdesc)
        if bc is None or bm is None or not bm["code"]:
            raise UnsupportedOpcodeError(f"bootstrap method {owner}.{mname} not found")
        cs = self.run(bc, bm, [lookup, cs_name, mt] + sargs)
        if not isinstance(cs, JObj) or not cs.items or not isinstance(cs.items[0], JObj) or "mh_kind" not in cs.items[0].fields:
            raise UnsupportedOpcodeError("bootstrap did not return a ConstantCallSite")
        mh = cs.items[0]
        res = (str(mh.fields["mh_kind"]), str(mh.fields["mh_owner"]), str(mh.fields["mh_name"]), str(mh.fields["mh_desc"]))
        c.indy_cache[idx] = res
        return res

    def jdk_method(self, recv: object, owner: str, name: str, desc: str, args: list[object]) -> object:
        vh = self._virtual_handlers.get((owner, name, desc))
        if vh is not None:
            return vh(self, recv, args)
        if isinstance(recv, int) and name in ("intValue", "longValue", "shortValue", "byteValue", "booleanValue", "charValue"):
            return recv
        if isinstance(recv, float) and name in ("floatValue", "doubleValue"):
            return recv
        if isinstance(recv, JObj):
            rc = recv.cls
            if rc == "java/lang/Class":
                cls_name = str(recv.fields.get("name", ""))
                if name == "getClassLoader":
                    return JObj("java/lang/ClassLoader")
                if name == "getName":
                    return cls_name.replace("/", ".")
                if name == "getAnnotation":
                    if args and isinstance(args[0], JObj):
                        ann_name = str(args[0].fields.get("name", "")).replace(".", "/")
                        anns = self.annotations(cls_name)
                        if ann_name in anns:
                            o = JObj(ann_name)
                            o.fields.update(anns[ann_name])
                            return o
                    return None
            elif rc == "java/lang/invoke/MethodHandles$Lookup" and name in ("findVirtual", "findStatic"):
                mh = JObj("java/lang/invoke/MethodHandle")
                mh.fields.update(
                    mh_kind="virtual" if name == "findVirtual" else "static",
                    mh_owner=args[0].fields["name"],  # type: ignore[attr-defined]
                    mh_name=args[1],
                    mh_desc=args[2].fields["desc"],  # type: ignore[attr-defined]
                )
                return mh
            elif rc == "java/lang/invoke/MethodHandle" and name == "asType":
                return recv
            elif name == "getMessage" and self.is_assignable("java/lang/Throwable", rc):
                return recv.fields.get("detailMessage")
            elif rc in self.classes and rc in self.raw:
                anns = self.cls(rc)
                if anns is not None and (name in recv.fields):
                    v = recv.fields[name]
                    if isinstance(v, list):
                        arr = JArr("L", len(v))
                        arr.data = list(v)
                        return arr
                    return v
        if isinstance(recv, str) and name == "split":
            parts = re.split(str(args[0]), recv)
            while parts and parts[-1] == "":
                parts.pop()
            arr = JArr("L", len(parts))
            arr.data = parts
            return arr
        if isinstance(recv, str) or owner in ("java/lang/String", "java/lang/CharSequence"):
            s = str(recv)
            if name == "length":
                return len(s)
            if name == "charAt":
                return ord(s[int(args[0])])
            if name == "toString":
                return s
            if name == "isEmpty":
                return 1 if not s else 0
            if name == "equals":
                return 1 if s == args[0] else 0
            if name == "hashCode":
                h = 0
                for ch in s:
                    h = (31 * h + ord(ch)) & 0xFFFFFFFF
                return i32(h)
            if name == "substring":
                return s[int(args[0]):int(args[1])] if len(args) > 1 else s[int(args[0]):]
            if name == "concat":
                return s + str(args[0])
            if name == "intern":
                return self.intern.setdefault(s, s)
        if owner == "java/lang/StringBuilder" and isinstance(recv, JObj):
            if name == "append":
                v = args[0]
                if desc.startswith("(C)"):
                    recv.items.append(chr(int(v)))
                elif desc.startswith("(Z)"):
                    recv.items.append("true" if v else "false")
                else:
                    recv.items.append("null" if v is None else str(v))
                return recv
            if name == "toString":
                return "".join(str(x) for x in recv.items)
            if name == "length":
                return len("".join(str(x) for x in recv.items))
        if name == "<init>":
            if isinstance(recv, JObj):
                if owner == "java/lang/StringBuilder":
                    recv.items = [ch for ch in args[0]] if (args and isinstance(args[0], str)) else []
                elif self.is_assignable("java/lang/Throwable", owner):
                    if args and isinstance(args[0], str):
                        recv.fields["detailMessage"] = args[0]
                elif owner == "java/lang/Object":
                    pass
                else:
                    recv.items = list(args)
            return None
        if owner in ("java/util/Set", "java/util/HashSet", "java/util/List", "java/util/ArrayList", "java/util/Collection") and isinstance(recv, JObj):
            if name == "add":
                recv.items.append(args[0])
                return 1
            if name == "size":
                return len(recv.items)
            if name == "get":
                idx = int(args[0])
                if not (0 <= idx < len(recv.items)):
                    raise JavaThrow("java/lang/IndexOutOfBoundsException")
                return recv.items[idx]
        if owner == "java/lang/Object":
            if name == "equals":
                return 1 if recv is args[0] else 0
            if name == "hashCode":
                return i32(id(recv))
            if name == "toString":
                return f"{recv.cls}@{id(recv):x}" if isinstance(recv, JObj) else str(recv)
        if name == "ordinal":
            return 0
        raise UnsupportedOpcodeError(f"virtual {owner}.{name}{desc}")


VM = MiniJvm
