from __future__ import annotations

import io
from pathlib import Path
import struct
from typing import Optional
import zipfile

MASK64 = (1 << 64) - 1
MASK32 = 0xFFFFFFFF

PRIM_TO_BOX = {
    "Z": "java/lang/Boolean",
    "B": "java/lang/Byte",
    "C": "java/lang/Character",
    "S": "java/lang/Short",
    "I": "java/lang/Integer",
    "J": "java/lang/Long",
    "F": "java/lang/Float",
    "D": "java/lang/Double",
}
NEWARRAY_CODES = {
    "Z": 4, "C": 5, "F": 6, "D": 7, "B": 8, "S": 9, "I": 10, "J": 11,
}
INT_TYPES = {"Z", "B", "C", "S", "I"}


def _is_ref(t: str) -> bool:
    return t.startswith(("L", "[")) or t == "NULL"


def _is_wide(t: str) -> bool:
    return t in ("J", "D")


def _norm_type(t: str) -> str:
    return "I" if t in INT_TYPES else t


def _s32(v: int) -> int:
    v &= MASK32
    return v - 0x100000000 if v >= 0x80000000 else v


def _s64(v: int) -> int:
    v &= MASK64
    return v - (1 << 64) if v >= (1 << 63) else v


def _parse_sig(lbl: str) -> tuple[str, str, str]:
    dot = lbl.index(".")
    owner = lbl[:dot]
    rest = lbl[dot + 1:]
    p = rest.index("(")
    return owner, rest[:p], rest[p:]


def _class_to_desc(cls: str) -> str:
    if cls.startswith("[") or (cls.startswith("L") and cls.endswith(";")):
        return cls
    return f"L{cls};"


def _desc_to_internal(desc: str) -> str:
    if desc.startswith("L") and desc.endswith(";"):
        return desc[1:-1]
    return desc


def _merge_types(t1: Optional[str], t2: Optional[str]) -> Optional[str]:
    if t1 is None or t1 == "NULL":
        return t2
    if t2 is None or t2 == "NULL":
        return t1
    n1, n2 = _norm_type(t1), _norm_type(t2)
    if n1 == n2:
        return n1
    if _is_ref(n1) and _is_ref(n2):
        return "Ljava/lang/Object;"
    if {n1, n2} == {"I", "J"}:
        return "J"
    if {n1, n2} == {"I", "F"}:
        return "I"
    if {n1, n2} == {"J", "D"}:
        return "J"
    if {n1, n2} in ({"I", "D"}, {"J", "F"}, {"F", "D"}):
        return "J"
    return "CONFLICT:" + n1 + "|" + n2


def load_jar_method_static_flags(jar_source: Path | str | bytes) -> dict[tuple[str, str, str], bool]:
    flags: dict[tuple[str, str, str], bool] = {}
    zf = zipfile.ZipFile(io.BytesIO(jar_source), "r") if isinstance(jar_source, (bytes, bytearray)) else zipfile.ZipFile(jar_source, "r")
    with zf:
        for name in zf.namelist():
            if not name.endswith(".class"):
                continue
            data = zf.read(name)
            pos = 8
            cp_count = struct.unpack_from(">H", data, pos)[0]
            pos += 2
            cp: list[object] = [None] * cp_count
            i = 1
            while i < cp_count:
                tag = data[pos]
                pos += 1
                if tag == 1:
                    ln = struct.unpack_from(">H", data, pos)[0]
                    pos += 2
                    cp[i] = data[pos : pos + ln].decode("utf-8", errors="replace")
                    pos += ln
                elif tag in (3, 4, 9, 10, 11, 12, 17, 18):
                    if tag in (3, 4):
                        pos += 4
                    else:
                        a, b = struct.unpack_from(">HH", data, pos)
                        cp[i] = (tag, a, b)
                        pos += 4
                elif tag in (5, 6):
                    pos += 8
                    i += 1
                elif tag in (7, 8, 16, 19, 20):
                    a = struct.unpack_from(">H", data, pos)[0]
                    cp[i] = (tag, a)
                    pos += 2
                elif tag == 15:
                    pos += 3
                else:
                    raise ValueError(f"Unknown CP tag {tag} in {name}")
                i += 1
            _acc, this_idx, _sup_idx, if_cnt = struct.unpack_from(">HHHH", data, pos)
            pos += 8 + if_cnt * 2
            owner = str(cp[cp[this_idx][1]])  # type: ignore[index]
            f_cnt = struct.unpack_from(">H", data, pos)[0]
            pos += 2
            for _ in range(f_cnt):
                _fa, _fn, _fd, ac = struct.unpack_from(">HHHH", data, pos)
                pos += 8
                for _ in range(ac):
                    _an, al = struct.unpack_from(">HI", data, pos)
                    pos += 6 + al
            m_cnt = struct.unpack_from(">H", data, pos)[0]
            pos += 2
            for _ in range(m_cnt):
                ma, mn, md, ac = struct.unpack_from(">HHHH", data, pos)
                pos += 8
                flags[(owner, str(cp[mn]), str(cp[md]))] = bool(ma & 0x0008)
                for _ in range(ac):
                    _an, al = struct.unpack_from(">HI", data, pos)
                    pos += 6 + al
    return flags


def _iconst(insns: list[dict[str, object]], val: int) -> None:
    sv = _s32(val)
    if -1 <= sv <= 5:
        name = "ICONST_M1" if sv == -1 else f"ICONST_{sv}"
        insns.append({"op": "INSN", "opcode": name})
    elif -128 <= sv <= 127:
        insns.append({"op": "INT", "opcode": "BIPUSH", "operand": sv})
    elif -32768 <= sv <= 32767:
        insns.append({"op": "INT", "opcode": "SIPUSH", "operand": sv})
    else:
        insns.append({"op": "LDC", "t": "I", "v": sv})


def _lconst(insns: list[dict[str, object]], val: int) -> None:
    sv = _s64(val)
    if sv == 0:
        insns.append({"op": "INSN", "opcode": "LCONST_0"})
    elif sv == 1:
        insns.append({"op": "INSN", "opcode": "LCONST_1"})
    else:
        insns.append({"op": "LDC", "t": "J", "v": sv})


def _fconst(insns: list[dict[str, object]], bits: int) -> None:
    bits &= MASK32
    if bits == 0:
        insns.append({"op": "INSN", "opcode": "FCONST_0"})
    elif bits == 0x3F800000:
        insns.append({"op": "INSN", "opcode": "FCONST_1"})
    elif bits == 0x40000000:
        insns.append({"op": "INSN", "opcode": "FCONST_2"})
    else:
        insns.append({"op": "LDC", "t": "F", "v": bits})


def _dconst(insns: list[dict[str, object]], bits: int) -> None:
    bits &= MASK64
    if bits == 0:
        insns.append({"op": "INSN", "opcode": "DCONST_0"})
    elif bits == 0x3FF0000000000000:
        insns.append({"op": "INSN", "opcode": "DCONST_1"})
    else:
        insns.append({"op": "LDC", "t": "D", "v": bits})


def _load_op(t: str) -> str:
    if _is_ref(t):
        return "ALOAD"
    return {"J": "LLOAD", "F": "FLOAD", "D": "DLOAD"}.get(t, "ILOAD")


def _store_op(t: str) -> str:
    if _is_ref(t):
        return "ASTORE"
    return {"J": "LSTORE", "F": "FSTORE", "D": "DSTORE"}.get(t, "ISTORE")


def _ret_op(t: str) -> str:
    if t == "V":
        return "RETURN"
    if _is_ref(t):
        return "ARETURN"
    return {"J": "LRETURN", "F": "FRETURN", "D": "DRETURN"}.get(t, "IRETURN")


def _arr_load_op(elem: str) -> str:
    return {
        "Z": "BALOAD", "B": "BALOAD", "C": "CALOAD", "S": "SALOAD",
        "I": "IALOAD", "J": "LALOAD", "F": "FALOAD", "D": "DALOAD",
    }.get(elem, "AALOAD")


def _arr_store_op(elem: str) -> str:
    return {
        "Z": "BASTORE", "B": "BASTORE", "C": "CASTORE", "S": "SASTORE",
        "I": "IASTORE", "J": "LASTORE", "F": "FASTORE", "D": "DASTORE",
    }.get(elem, "AASTORE")


