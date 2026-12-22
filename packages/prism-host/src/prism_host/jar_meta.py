from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Optional
import zipfile


@dataclass(frozen=True, slots=True)
class ClassMetadata:
    internal_name: str
    super_name: Optional[str]
    interfaces: tuple[str, ...]
    fields: dict[tuple[str, str], int] = field(default_factory=dict)
    methods: dict[tuple[str, str], int] = field(default_factory=dict)


def _parse_class_header(data: bytes) -> Optional[ClassMetadata]:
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
            pos += 4
        elif tag in (5, 6):
            pos += 8
            idx += 1
        elif tag in (7, 8, 16, 19, 20):
            cp[idx] = struct.unpack_from(">H", data, pos)[0]
            pos += 2
        elif tag in (9, 10, 11, 12, 17, 18):
            pos += 4
        elif tag == 15:
            pos += 3
        else:
            return None
        idx += 1

    def _cls_name(ci: int) -> Optional[str]:
        if ci == 0 or ci >= cp_count:
            return None
        ni = cp[ci]
        if isinstance(ni, int) and 0 < ni < cp_count and isinstance(cp[ni], str):
            return cp[ni]
        return None

    def _utf8(ui: int) -> str:
        if 0 < ui < cp_count and isinstance(cp[ui], str):
            return cp[ui]
        return ""

    _acc, this_idx, super_idx, iface_count = struct.unpack_from(">HHHH", data, pos)
    pos += 8
    this_name = _cls_name(this_idx)
    if not this_name:
        return None
    super_name = _cls_name(super_idx)
    interfaces: list[str] = []
    for _ in range(iface_count):
        if_idx = struct.unpack_from(">H", data, pos)[0]
        pos += 2
        if_name = _cls_name(if_idx)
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
        fields[(_utf8(f_name), _utf8(f_desc))] = f_acc
        pos = _skip_attrs(pos)

    method_count = struct.unpack_from(">H", data, pos)[0]
    pos += 2
    methods: dict[tuple[str, str], int] = {}
    for _ in range(method_count):
        m_acc, m_name, m_desc = struct.unpack_from(">HHH", data, pos)
        pos += 6
        methods[(_utf8(m_name), _utf8(m_desc))] = m_acc
        pos = _skip_attrs(pos)

    return ClassMetadata(
        internal_name=this_name,
        super_name=super_name,
        interfaces=tuple(interfaces),
        fields=fields,
        methods=methods,
    )


class JarMetadataIndex:
    def __init__(self) -> None:
        self._classes: dict[str, ClassMetadata] = {}

    @classmethod
    def from_jar_bytes(cls, data: bytes) -> JarMetadataIndex:
        import io
        index = cls()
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
