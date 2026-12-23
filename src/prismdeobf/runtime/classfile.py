from __future__ import annotations

from bisect import bisect_left
import math
import struct
from typing import Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .mini_jvm import MiniJvm

_DES_IP = (
    58, 50, 42, 34, 26, 18, 10, 2, 60, 52, 44, 36, 28, 20, 12, 4,
    62, 54, 46, 38, 30, 22, 14, 6, 64, 56, 48, 40, 32, 24, 16, 8,
    57, 49, 41, 33, 25, 17, 9, 1, 59, 51, 43, 35, 27, 19, 11, 3,
    61, 53, 45, 37, 29, 21, 13, 5, 63, 55, 47, 39, 31, 23, 15, 7,
)
_DES_FP = (
    40, 8, 48, 16, 56, 24, 64, 32, 39, 7, 47, 15, 55, 23, 63, 31,
    38, 6, 46, 14, 54, 22, 62, 30, 37, 5, 45, 13, 53, 21, 61, 29,
    36, 4, 44, 12, 52, 20, 60, 28, 35, 3, 43, 11, 51, 19, 59, 27,
    34, 2, 42, 10, 50, 18, 58, 26, 33, 1, 41, 9, 49, 17, 57, 25,
)
_DES_E = (
    32, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8, 9,
    8, 9, 10, 11, 12, 13, 12, 13, 14, 15, 16, 17,
    16, 17, 18, 19, 20, 21, 20, 21, 22, 23, 24, 25,
    24, 25, 26, 27, 28, 29, 28, 29, 30, 31, 32, 1,
)
_DES_P = (
    16, 7, 20, 21, 29, 12, 28, 17, 1, 15, 23, 26, 5, 18, 31, 10,
    2, 8, 24, 14, 32, 27, 3, 9, 19, 13, 30, 6, 22, 11, 4, 25,
)
_DES_PC1 = (
    57, 49, 41, 33, 25, 17, 9, 1, 58, 50, 42, 34, 26, 18,
    10, 2, 59, 51, 43, 35, 27, 19, 11, 3, 60, 52, 44, 36,
    63, 55, 47, 39, 31, 23, 15, 7, 62, 54, 46, 38, 30, 22,
    14, 6, 61, 53, 45, 37, 29, 21, 13, 5, 28, 20, 12, 4,
)
_DES_PC2 = (
    14, 17, 11, 24, 1, 5, 3, 28, 15, 6, 21, 10,
    23, 19, 12, 4, 26, 8, 16, 7, 27, 20, 13, 2,
    41, 52, 31, 37, 47, 55, 30, 40, 51, 45, 33, 48,
    44, 49, 39, 56, 34, 53, 46, 42, 50, 36, 29, 32,
)
_DES_SHIFTS = (1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1)
_DES_SBOX = (
    (14, 4, 13, 1, 2, 15, 11, 8, 3, 10, 6, 12, 5, 9, 0, 7,
     0, 15, 7, 4, 14, 2, 13, 1, 10, 6, 12, 11, 9, 5, 3, 8,
     4, 1, 14, 8, 13, 6, 2, 11, 15, 12, 9, 7, 3, 10, 5, 0,
     15, 12, 8, 2, 4, 9, 1, 7, 5, 11, 3, 14, 10, 0, 6, 13),
    (15, 1, 8, 14, 6, 11, 3, 4, 9, 7, 2, 13, 12, 0, 5, 10,
     3, 13, 4, 7, 15, 2, 8, 14, 12, 0, 1, 10, 6, 9, 11, 5,
     0, 14, 7, 11, 10, 4, 13, 1, 5, 8, 12, 6, 9, 3, 2, 15,
     13, 8, 10, 1, 3, 15, 4, 2, 11, 6, 7, 12, 0, 5, 14, 9),
    (10, 0, 9, 14, 6, 3, 15, 5, 1, 13, 12, 7, 11, 4, 2, 8,
     13, 7, 0, 9, 3, 4, 6, 10, 2, 8, 5, 14, 12, 11, 15, 1,
     13, 6, 4, 9, 8, 15, 3, 0, 11, 1, 2, 12, 5, 10, 14, 7,
     1, 10, 13, 0, 6, 9, 8, 7, 4, 15, 14, 3, 11, 5, 2, 12),
    (7, 13, 14, 3, 0, 6, 9, 10, 1, 2, 8, 5, 11, 12, 4, 15,
     13, 8, 11, 5, 6, 15, 0, 3, 4, 7, 2, 12, 1, 10, 14, 9,
     10, 6, 9, 0, 12, 11, 7, 13, 15, 1, 3, 14, 5, 2, 8, 4,
     3, 15, 0, 6, 10, 1, 13, 8, 9, 4, 5, 11, 12, 7, 2, 14),
    (2, 12, 4, 1, 7, 10, 11, 6, 8, 5, 3, 15, 13, 0, 14, 9,
     14, 11, 2, 12, 4, 7, 13, 1, 5, 0, 15, 10, 3, 9, 8, 6,
     4, 2, 1, 11, 10, 13, 7, 8, 15, 9, 12, 5, 6, 3, 0, 14,
     11, 8, 12, 7, 1, 14, 2, 13, 6, 15, 0, 9, 10, 4, 5, 3),
    (12, 1, 10, 15, 9, 2, 6, 8, 0, 13, 3, 4, 14, 7, 5, 11,
     10, 15, 4, 2, 7, 12, 9, 5, 6, 1, 13, 14, 0, 11, 3, 8,
     9, 14, 15, 5, 2, 8, 12, 3, 7, 0, 4, 10, 1, 13, 11, 6,
     4, 3, 2, 12, 9, 5, 15, 10, 11, 14, 1, 7, 6, 0, 8, 13),
    (4, 11, 2, 14, 15, 0, 8, 13, 3, 12, 9, 7, 5, 10, 6, 1,
     13, 0, 11, 7, 4, 9, 1, 10, 14, 3, 5, 12, 2, 15, 8, 6,
     1, 4, 11, 13, 12, 3, 7, 14, 10, 15, 6, 8, 0, 5, 9, 2,
     6, 11, 13, 8, 1, 4, 10, 7, 9, 5, 0, 15, 14, 2, 3, 12),
    (13, 2, 8, 4, 6, 15, 11, 1, 10, 9, 3, 14, 5, 0, 12, 7,
     1, 15, 13, 8, 10, 3, 7, 4, 12, 5, 6, 11, 0, 14, 9, 2,
     7, 11, 4, 1, 9, 12, 14, 2, 0, 6, 10, 13, 15, 3, 5, 8,
     2, 1, 14, 7, 4, 10, 8, 13, 15, 12, 9, 0, 3, 5, 6, 11),
)


def _des_permute(val: int, table: tuple[int, ...], in_bits: int) -> int:
    out = 0
    for pos in table:
        out = (out << 1) | ((val >> (in_bits - pos)) & 1)
    return out


def _des_subkeys(key8: bytes) -> list[int]:
    k64 = int.from_bytes(key8[:8].ljust(8, b"\x00"), "big")
    k56 = _des_permute(k64, _DES_PC1, 64)
    c = (k56 >> 28) & 0xFFFFFFF
    d = k56 & 0xFFFFFFF
    keys: list[int] = []
    for sh in _DES_SHIFTS:
        c = ((c << sh) | (c >> (28 - sh))) & 0xFFFFFFF
        d = ((d << sh) | (d >> (28 - sh))) & 0xFFFFFFF
        keys.append(_des_permute((c << 28) | d, _DES_PC2, 56))
    return keys


def _des_block(block8: int, subkeys: list[int]) -> int:
    b = _des_permute(block8, _DES_IP, 64)
    l = (b >> 32) & 0xFFFFFFFF
    r = b & 0xFFFFFFFF
    for sk in subkeys:
        exp = _des_permute(r, _DES_E, 32) ^ sk
        s_out = 0
        for i in range(8):
            chunk = (exp >> (42 - 6 * i)) & 0x3F
            row = ((chunk >> 4) & 2) | (chunk & 1)
            col = (chunk >> 1) & 0xF
            s_out = (s_out << 4) | _DES_SBOX[i][(row << 4) | col]
        f_val = _des_permute(s_out, _DES_P, 32)
        l, r = r, l ^ f_val
    return _des_permute((r << 32) | l, _DES_FP, 64)


def _des_cbc_encrypt(key8: bytes, iv8: bytes, data: bytes) -> bytes:
    sk = _des_subkeys(key8)
    pad = 8 - (len(data) % 8)
    padded = data + bytes([pad]) * pad
    prev = int.from_bytes(iv8[:8].ljust(8, b"\x00"), "big")
    out = bytearray()
    for off in range(0, len(padded), 8):
        blk = int.from_bytes(padded[off:off + 8], "big") ^ prev
        enc = _des_block(blk, sk)
        out.extend(enc.to_bytes(8, "big"))
        prev = enc
    return bytes(out)


def _des_cbc_decrypt(key8: bytes, iv8: bytes, data: bytes) -> bytes:
    if len(data) % 8 != 0 or not data:
        return b""
    sk = _des_subkeys(key8)[::-1]
    prev = int.from_bytes(iv8[:8].ljust(8, b"\x00"), "big")
    out = bytearray()
    for off in range(0, len(data), 8):
        cur = int.from_bytes(data[off:off + 8], "big")
        dec = _des_block(cur, sk) ^ prev
        out.extend(dec.to_bytes(8, "big"))
        prev = cur
    pad = out[-1]
    if 1 <= pad <= 8 and all(b == pad for b in out[-pad:]):
        return bytes(out[:-pad])
    return bytes(out)


def _as_py_str(obj: object) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, JObj) and obj.cls == "java/lang/String":
        return str(obj.fields.get("str_val", ""))
    return "null" if obj is None else str(obj)


def _norm_map_key(obj: object) -> object:
    if isinstance(obj, JObj) and obj.cls == "java/lang/String":
        return str(obj.fields.get("str_val", ""))
    if isinstance(obj, (str, int, float)):
        return obj
    return id(obj)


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

_SIGNED_BYTE_LUT = tuple(((b + 128) & 0xFF) - 128 for b in range(256))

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


def compile_bytecode(
    code: bytes,
    exc_table: list[tuple[int, int, int, int]],
) -> tuple[tuple[tuple[int, object, int, int], ...], tuple[tuple[int, int, int, int], ...]]:
    """将字节码及异常表预编译为以整型 ip 下标寻址的扁平元组，消除解释循环中的字典查表。"""
    dec = decode_bytecode(code)
    pcs = sorted(dec)
    pc_to_ip = {pc: ip for ip, pc in enumerate(pcs)}
    insns: list[tuple[int, object, int, int]] = []
    for pc in pcs:
        op, arg, nxt_pc = dec[pc]
        nxt_ip = pc_to_ip.get(nxt_pc, -1)
        if 0x99 <= op <= 0xA8 or op in (0xC6, 0xC7, 0xC8, 0xC9):
            a0: object = pc_to_ip.get(int(arg[0]), -1)  # type: ignore[arg-type]
            a1 = 0
        elif op == 0xAA:
            dflt_ip = pc_to_ip.get(int(arg[0]), -1)  # type: ignore[arg-type]
            lo = int(arg[1])  # type: ignore[arg-type]
            offs_ips = [pc_to_ip.get(int(t), -1) for t in arg[2]]  # type: ignore[union-attr]
            a0 = (dflt_ip, lo, offs_ips)
            a1 = lo + len(offs_ips)
        elif op == 0xAB:
            dflt_ip = pc_to_ip.get(int(arg[0]), -1)  # type: ignore[arg-type]
            pairs_ips = {int(k): pc_to_ip.get(int(v), -1) for k, v in arg[1].items()}  # type: ignore[union-attr]
            a0 = (dflt_ip, pairs_ips)
            a1 = 0
        elif not arg:
            a0 = 0
            a1 = 0
        elif len(arg) == 1:
            a0 = arg[0]
            a1 = 0
        else:
            a0 = arg[0]
            a1 = int(arg[1])  # type: ignore[arg-type]
        insns.append((op, a0, a1, nxt_ip))
    compiled_exc = tuple(
        (bisect_left(pcs, s), bisect_left(pcs, e), pc_to_ip.get(h, -1), t)
        for s, e, h, t in exc_table
    )
    return tuple(insns), compiled_exc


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
