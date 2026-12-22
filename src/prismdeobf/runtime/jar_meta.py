from __future__ import annotations

from dataclasses import dataclass, field
import io
from pathlib import Path
import struct
from typing import Optional
import zipfile

_ACC_NATIVE = 0x0100
_ACC_INTERFACE = 0x0200


@dataclass(frozen=True, slots=True)
class ClassMetadata:
    internal_name: str
    super_name: Optional[str]
    interfaces: tuple[str, ...]
    access_flags: int = 0
    fields: dict[tuple[str, str], int] = field(default_factory=dict)
    methods: dict[tuple[str, str], int] = field(default_factory=dict)


def _parse_class_cp(data: bytes) -> Optional[tuple[list[object], int]]:
    if len(data) < 10 or struct.unpack_from(">I", data, 0)[0] != 0xCAFEBABE:
        return None
    pos = 8
    cp_count = struct.unpack_from(">H", data, pos)[0]
    pos += 2
    cp: list[object] = [None] * cp_count
    idx = 1
    while idx < cp_count:
        tag = data[pos]
        pos += 1
        if tag == 1:
            ln = struct.unpack_from(">H", data, pos)[0]
            pos += 2
            cp[idx] = data[pos:pos + ln].decode("utf-8", errors="replace")
            pos += ln
        elif tag in (3, 4):
            cp[idx] = struct.unpack_from(">i", data, pos)[0] if tag == 3 else data[pos:pos + 4]
            pos += 4
        elif tag in (5, 6):
            pos += 8
            idx += 1
        elif tag in (7, 8, 16, 19, 20):
            cp[idx] = (tag, struct.unpack_from(">H", data, pos)[0])
            pos += 2
        elif tag in (9, 10, 11, 12, 17, 18):
            cp[idx] = (tag, struct.unpack_from(">H", data, pos)[0], struct.unpack_from(">H", data, pos + 2)[0])
            pos += 4
        elif tag == 15:
            pos += 3
        else:
            return None
        idx += 1
    return cp, pos


def _cp_utf8(cp: list[object], idx: int) -> str:
    if 0 < idx < len(cp) and isinstance(cp[idx], str):
        return cp[idx]
    return ""


def _cp_class_name(cp: list[object], idx: int) -> Optional[str]:
    if 0 < idx < len(cp):
        item = cp[idx]
        if isinstance(item, tuple) and item[0] == 7:
            return _cp_utf8(cp, item[1]) or None
    return None


def _cp_method_ref(cp: list[object], idx: int) -> Optional[tuple[str, str, str]]:
    if 0 < idx < len(cp):
        item = cp[idx]
        if isinstance(item, tuple) and item[0] in (10, 11):
            owner = _cp_class_name(cp, item[1])
            nat = cp[item[2]] if 0 < item[2] < len(cp) else None
            if owner and isinstance(nat, tuple) and nat[0] == 12:
                return owner, _cp_utf8(cp, nat[1]), _cp_utf8(cp, nat[2])
    return None


def _parse_class_header(data: bytes) -> Optional[ClassMetadata]:
    parsed = _parse_class_cp(data)
    if parsed is None:
        return None
    cp, pos = parsed

    acc, this_idx, super_idx, iface_count = struct.unpack_from(">HHHH", data, pos)
    pos += 8
    this_name = _cp_class_name(cp, this_idx)
    if not this_name:
        return None
    super_name = _cp_class_name(cp, super_idx)
    interfaces: list[str] = []
    for _ in range(iface_count):
        if_idx = struct.unpack_from(">H", data, pos)[0]
        pos += 2
        if_name = _cp_class_name(cp, if_idx)
        if if_name:
            interfaces.append(if_name)

    def _skip_attrs(cur: int) -> int:
        attr_count = struct.unpack_from(">H", data, cur)[0]
        cur += 2
        for _ in range(attr_count):
            attr_len = struct.unpack_from(">I", data, cur + 2)[0]
            cur += 6 + attr_len
        return cur

    field_count = struct.unpack_from(">H", data, pos)[0]
    pos += 2
    fields: dict[tuple[str, str], int] = {}
    for _ in range(field_count):
        f_acc, f_name, f_desc = struct.unpack_from(">HHH", data, pos)
        pos += 6
        fields[(_cp_utf8(cp, f_name), _cp_utf8(cp, f_desc))] = f_acc
        pos = _skip_attrs(pos)

    method_count = struct.unpack_from(">H", data, pos)[0]
    pos += 2
    methods: dict[tuple[str, str], int] = {}
    for _ in range(method_count):
        m_acc, m_name, m_desc = struct.unpack_from(">HHH", data, pos)
        pos += 6
        methods[(_cp_utf8(cp, m_name), _cp_utf8(cp, m_desc))] = m_acc
        pos = _skip_attrs(pos)

    return ClassMetadata(
        internal_name=this_name,
        super_name=super_name,
        interfaces=tuple(interfaces),
        access_flags=acc,
        fields=fields,
        methods=methods,
    )


def _decode_clinit_native_obf(data: bytes) -> Optional[tuple[str, str, int, str, str, list[dict[str, object]]]]:
    """纯静态解析类字节码的 <clinit>，识别 native-obfuscator 注册模式（零类加载/初始化）。"""
    parsed = _parse_class_cp(data)
    if parsed is None:
        return None
    cp, pos = parsed
    _acc, this_idx, _super_idx, iface_count = struct.unpack_from(">HHHH", data, pos)
    pos += 8 + iface_count * 2
    this_name = _cp_class_name(cp, this_idx)
    if not this_name:
        return None

    field_count = struct.unpack_from(">H", data, pos)[0]
    pos += 2
    for _ in range(field_count):
        pos += 6
        ac = struct.unpack_from(">H", data, pos)[0]
        pos += 2
        for _ in range(ac):
            alen = struct.unpack_from(">I", data, pos + 2)[0]
            pos += 6 + alen

    method_count = struct.unpack_from(">H", data, pos)[0]
    pos += 2
    natives: list[dict[str, object]] = []
    clinit_code: Optional[bytes] = None
    for _ in range(method_count):
        m_acc, m_name_i, m_desc_i = struct.unpack_from(">HHH", data, pos)
        pos += 6
        m_name = _cp_utf8(cp, m_name_i)
        m_desc = _cp_utf8(cp, m_desc_i)
        if m_acc & _ACC_NATIVE:
            natives.append({"name": m_name, "desc": m_desc, "acc": m_acc})
        ac = struct.unpack_from(">H", data, pos)[0]
        pos += 2
        for _ in range(ac):
            aname_i, alen = struct.unpack_from(">HI", data, pos)
            apos = pos + 6
            if m_name == "<clinit>" and m_desc == "()V" and _cp_utf8(cp, aname_i) == "Code" and alen >= 8:
                clen = struct.unpack_from(">I", data, apos + 4)[0]
                clinit_code = data[apos + 8:apos + 8 + clen]
            pos = apos + alen

    if clinit_code is None:
        return None

    # 扫描极简字节码模式：iconst/bipush/sipush/ldc <id> ; ldc <Class> ; invokestatic loader(ILjava/lang/Class;)V
    # 可选紧随：ldc <Class> ; invokestatic hidden_owner.hidden_method(Ljava/lang/Class;)V
    invokes: list[tuple[int, str, str, str]] = []
    ints: list[tuple[int, int]] = []
    i = 0
    n = len(clinit_code)
    while i < n:
        op = clinit_code[i]
        if 0x02 <= op <= 0x08:  # iconst_m1..iconst_5
            ints.append((i, op - 3))
            i += 1
        elif op == 0x10 and i + 1 < n:  # bipush
            ints.append((i, struct.unpack_from(">b", clinit_code, i + 1)[0]))
            i += 2
        elif op == 0x11 and i + 2 < n:  # sipush
            ints.append((i, struct.unpack_from(">h", clinit_code, i + 1)[0]))
            i += 3
        elif op == 0x12 and i + 1 < n:  # ldc
            ci = clinit_code[i + 1]
            if 0 < ci < len(cp) and isinstance(cp[ci], int):
                ints.append((i, cp[ci]))
            i += 2
        elif op == 0x13 and i + 2 < n:  # ldc_w
            ci = struct.unpack_from(">H", clinit_code, i + 1)[0]
            if 0 < ci < len(cp) and isinstance(cp[ci], int):
                ints.append((i, cp[ci]))
            i += 3
        elif op == 0xB8 and i + 2 < n:  # invokestatic
            mr = _cp_method_ref(cp, struct.unpack_from(">H", clinit_code, i + 1)[0])
            if mr is not None:
                invokes.append((i, mr[0], mr[1], mr[2]))
            i += 3
        elif op in (0x14, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xBB, 0xBD, 0xC0, 0xC1, 0xC7, 0xC6, 0x99, 0x9A, 0x9B, 0x9C, 0x9D, 0x9E, 0x9F, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9):
            i += 3
        elif op in (0xB9, 0xBA):  # invokeinterface / invokedynamic
            i += 5
        elif op == 0xC5:  # multianewarray
            i += 4
        elif op in (0xC8, 0xC9):  # goto_w / jsr_w
            i += 5
        elif op in (0x15, 0x16, 0x17, 0x18, 0x19, 0x36, 0x37, 0x38, 0x39, 0x3A, 0xBC):
            i += 2
        elif op == 0x84:  # iinc
            i += 3
        elif op == 0xAA:  # tableswitch
            pad = (4 - ((i + 1) & 3)) & 3
            base = i + 1 + pad
            if base + 12 > n:
                break
            lo, hi = struct.unpack_from(">ii", clinit_code, base + 4)
            i = base + 12 + max(hi - lo + 1, 0) * 4
        elif op == 0xAB:  # lookupswitch
            pad = (4 - ((i + 1) & 3)) & 3
            base = i + 1 + pad
            if base + 8 > n:
                break
            npairs = struct.unpack_from(">i", clinit_code, base + 4)[0]
            i = base + 8 + max(npairs, 0) * 8
        elif op == 0xC4 and i + 1 < n:  # wide
            i += 6 if clinit_code[i + 1] == 0x84 else 4
        else:
            i += 1

    loader_pos = -1
    loader_cls = ""
    reg_id = -1
    for inv_i, owner, mname, mdesc in invokes:
        if mdesc == "(ILjava/lang/Class;)V":
            prior_ints = [val for off, val in ints if off < inv_i]
            if prior_ints:
                loader_pos = inv_i
                loader_cls = f"{owner}|{mname}|{mdesc}"
                reg_id = prior_ints[-1]
                break
    if loader_pos < 0:
        return None

    hidden_owner = ""
    hidden_method = ""
    for inv_i, owner, mname, mdesc in invokes:
        if inv_i > loader_pos and mdesc == "(Ljava/lang/Class;)V":
            hidden_owner = owner
            hidden_method = mname
            break
    return this_name, loader_cls, reg_id, hidden_owner, hidden_method, natives


class JarMetadataIndex:
    def __init__(self) -> None:
        self._classes: dict[str, ClassMetadata] = {}
        self._jar_bytes: Optional[bytes] = None

    @classmethod
    def from_jar_bytes(cls, data: bytes) -> JarMetadataIndex:
        index = cls()
        index._jar_bytes = data
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            for name in sorted(zf.namelist()):
                if name.endswith(".class"):
                    meta = _parse_class_header(zf.read(name))
                    if meta is not None:
                        index._classes[meta.internal_name] = meta
        return index

    @classmethod
    def from_jar_path(cls, path: Path | str) -> JarMetadataIndex:
        return cls.from_jar_bytes(Path(path).read_bytes())

    def scan_native_obf_classes(self) -> tuple[Optional[tuple[str, str, str]], dict[str, dict[str, object]]]:
        """纯静态扫描 JAR 内全部 native-obfuscator 注册类与隐藏 <clinit> 映射。"""
        if self._jar_bytes is None:
            return None, {}
        result: dict[str, dict[str, object]] = {}
        loader_votes: dict[str, int] = {}
        with zipfile.ZipFile(io.BytesIO(self._jar_bytes), "r") as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith(".class"):
                    continue
                found = _decode_clinit_native_obf(zf.read(name))
                if found is None:
                    continue
                this_name, loader_key, reg_id, hidden_owner, hidden_method, natives = found
                loader_votes[loader_key] = loader_votes.get(loader_key, 0) + 1
                result[this_name] = {
                    "id": reg_id,
                    "hidden_owner": hidden_owner,
                    "hidden_method": hidden_method,
                    "natives": natives,
                }
        loader_triple: Optional[tuple[str, str, str]] = None
        if loader_votes:
            top_key = max(loader_votes.items(), key=lambda kv: kv[1])[0]
            o, n, d = top_key.split("|", 2)
            loader_triple = (o, n, d)
        return loader_triple, result

    def is_interface(self, internal_name: str) -> Optional[bool]:
        meta = self._classes.get(internal_name)
        if meta is None:
            return None
        return bool(meta.access_flags & _ACC_INTERFACE)

    def get_class(self, internal_name: str) -> Optional[ClassMetadata]:
        return self._classes.get(internal_name)

    def has_method(self, owner: str, name: str, desc: str) -> bool:
        meta = self._classes.get(owner)
        return meta is not None and (name, desc) in meta.methods

    def has_field(self, owner: str, name: str, desc: str) -> bool:
        meta = self._classes.get(owner)
        return meta is not None and (name, desc) in meta.fields

    def all_classes(self) -> tuple[str, ...]:
        return tuple(sorted(self._classes))
