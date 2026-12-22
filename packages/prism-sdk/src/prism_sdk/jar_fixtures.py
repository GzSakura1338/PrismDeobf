from __future__ import annotations

from dataclasses import dataclass, field
import io
import struct
from typing import Sequence
import zipfile


@dataclass(frozen=True, slots=True)
class ClassSpec:
    internal_name: str
    super_name: str = "java/lang/Object"
    fields: Sequence[tuple[str, str, int]] = field(default_factory=tuple)
    methods: Sequence[tuple[str, str, int]] = field(default_factory=tuple)


class _CpBuilder:
    def __init__(self) -> None:
        self._items: list[bytes] = []
        self._utf8: dict[str, int] = {}
        self._cls: dict[str, int] = {}

    def utf8(self, text: str) -> int:
        if text in self._utf8:
            return self._utf8[text]
        raw = text.encode("utf-8")
        self._items.append(struct.pack(">BH", 1, len(raw)) + raw)
        idx = len(self._items)
        self._utf8[text] = idx
        return idx

    def cls(self, internal_name: str) -> int:
        if internal_name in self._cls:
            return self._cls[internal_name]
        name_idx = self.utf8(internal_name)
        self._items.append(struct.pack(">BH", 7, name_idx))
        idx = len(self._items)
        self._cls[internal_name] = idx
        return idx

    def to_bytes(self) -> bytes:
        return struct.pack(">H", len(self._items) + 1) + b"".join(self._items)


def build_minimal_class_bytes(spec: ClassSpec, major_version: int = 61) -> bytes:
    cp = _CpBuilder()
    this_cls = cp.cls(spec.internal_name)
    super_cls = cp.cls(spec.super_name)
    field_entries = [(acc, cp.utf8(name), cp.utf8(desc)) for name, desc, acc in spec.fields]
    method_entries = [(acc, cp.utf8(name), cp.utf8(desc)) for name, desc, acc in spec.methods]

    out = bytearray()
    out.extend(struct.pack(">IHH", 0xCAFEBABE, 0, major_version))
    out.extend(cp.to_bytes())
    out.extend(struct.pack(">HHHH", 0x0021, this_cls, super_cls, 0))
    out.extend(struct.pack(">H", len(field_entries)))
    for acc, n_idx, d_idx in field_entries:
        out.extend(struct.pack(">HHHH", acc, n_idx, d_idx, 0))
    out.extend(struct.pack(">H", len(method_entries)))
    for acc, n_idx, d_idx in method_entries:
        out.extend(struct.pack(">HHHH", acc, n_idx, d_idx, 0))
    out.extend(struct.pack(">H", 0))
    return bytes(out)


def build_minimal_jar(classes: Sequence[ClassSpec]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for spec in sorted(classes, key=lambda c: c.internal_name):
            info = zipfile.ZipInfo(f"{spec.internal_name}.class", date_time=(1980, 1, 1, 0, 0, 0))
            zf.writestr(info, build_minimal_class_bytes(spec))
    return buf.getvalue()
