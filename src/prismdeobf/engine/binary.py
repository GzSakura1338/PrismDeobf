from __future__ import annotations

from pathlib import Path
import struct
from typing import Optional, Sequence

import pefile

from prismdeobf.api.model import (
    ExportInfo,
    ImportInfo,
    RuntimeFunctionEntry,
    SectionInfo,
)


class PeBinaryImage:
    format_name = "pe64"

    def __init__(self, data: bytes) -> None:
        self.raw_bytes = data
        pe = pefile.PE(data=data)
        is_pe32 = int(pe.OPTIONAL_HEADER.Magic) == 0x10B
        self.format_name = "pe32" if is_pe32 else "pe64"
        if is_pe32:
            self.arch_kind = "x86"
        elif pe.FILE_HEADER.Machine == 0x8664:
            self.arch_kind = "x86_64"
        elif pe.FILE_HEADER.Machine == 0xAA64:
            self.arch_kind = "arm64"
        else:
            self.arch_kind = "x86"
        self.image_base = int(pe.OPTIONAL_HEADER.ImageBase)
        self.entry_point = self.image_base + int(pe.OPTIONAL_HEADER.AddressOfEntryPoint)
        self.size_of_image = int(pe.OPTIONAL_HEADER.SizeOfImage)
        self._sections: list[SectionInfo] = []
        for s in pe.sections:
            name = s.Name.rstrip(b"\x00").decode("ascii", errors="replace")
            chars = int(s.Characteristics)
            self._sections.append(
                SectionInfo(
                    name=name,
                    va=self.image_base + int(s.VirtualAddress),
                    vsize=max(int(s.Misc_VirtualSize), int(s.SizeOfRawData)),
                    raw_offset=int(s.PointerToRawData),
                    raw_size=int(s.SizeOfRawData),
                    characteristics=chars,
                    readable=bool(chars & 0x40000000),
                    writable=bool(chars & 0x80000000),
                    executable=bool(chars & 0x20000000),
                )
            )

        self._exports: list[ExportInfo] = []
        if hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
            for sym in pe.DIRECTORY_ENTRY_EXPORT.symbols:
                ename = sym.name.decode("ascii", errors="replace") if sym.name else f"ord_{sym.ordinal}"
                rva = int(sym.address)
                self._exports.append(ExportInfo(name=ename, ordinal=int(sym.ordinal), va=self.image_base + rva, rva=rva))

        self._imports: list[ImportInfo] = []
        if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                dll = entry.dll.decode("ascii", errors="replace") if entry.dll else ""
                for imp in entry.imports:
                    iname = imp.name.decode("ascii", errors="replace") if imp.name else f"ord_{imp.ordinal}"
                    self._imports.append(ImportInfo(dll=dll, name=iname, iat_va=int(imp.address), ordinal=imp.ordinal))

        self._runtime_funcs: list[RuntimeFunctionEntry] = []
        exc_dir = pe.OPTIONAL_HEADER.DATA_DIRECTORY[3] if len(pe.OPTIONAL_HEADER.DATA_DIRECTORY) > 3 else None
        if exc_dir and exc_dir.VirtualAddress and exc_dir.Size >= 12:
            raw_pdata = pe.get_data(exc_dir.VirtualAddress, exc_dir.Size)
            count = len(raw_pdata) // 12
            for i in range(count):
                b, e, u = struct.unpack_from("<III", raw_pdata, i * 12)
                if b < e:
                    self._runtime_funcs.append(RuntimeFunctionEntry(begin_rva=b, end_rva=e, unwind_info_rva=u))

        self._tls_callbacks: list[int] = []
        if hasattr(pe, "DIRECTORY_ENTRY_TLS") and pe.DIRECTORY_ENTRY_TLS.struct.AddressOfCallBacks:
            cb_va = int(pe.DIRECTORY_ENTRY_TLS.struct.AddressOfCallBacks)
            cb_rva = cb_va - self.image_base
            if 0 <= cb_rva < self.size_of_image:
                ptr_sz = 4 if is_pe32 else 8
                ptr_fmt = "<I" if is_pe32 else "<Q"
                while True:
                    raw_ptr = pe.get_data(cb_rva, ptr_sz)
                    if len(raw_ptr) < ptr_sz:
                        break
                    fn_va = struct.unpack(ptr_fmt, raw_ptr)[0]
                    if fn_va == 0:
                        break
                    self._tls_callbacks.append(fn_va)
                    cb_rva += ptr_sz
        pe.close()

    @classmethod
    def from_path(cls, path: Path | str) -> PeBinaryImage:
        return cls(Path(path).read_bytes())

    def sections(self) -> Sequence[SectionInfo]:
        return tuple(self._sections)

    def section(self, name: str) -> Optional[SectionInfo]:
        for s in self._sections:
            if s.name == name:
                return s
        return None

    def section_containing(self, va: int) -> Optional[SectionInfo]:
        for s in self._sections:
            span = max(s.vsize, 0x1000)
            if s.va <= va < s.va + span:
                return s
        return None

    def exports(self) -> Sequence[ExportInfo]:
        return tuple(self._exports)

    def imports(self) -> Sequence[ImportInfo]:
        return tuple(self._imports)

    def runtime_functions(self) -> Sequence[RuntimeFunctionEntry]:
        return tuple(self._runtime_funcs)

    def tls_callbacks(self) -> Sequence[int]:
        return tuple(self._tls_callbacks)

    def read_va(self, va: int, size: int) -> Optional[bytes]:
        sec = self.section_containing(va)
        if sec is None:
            return None
        off = sec.raw_offset + (va - sec.va)
        if off < 0 or off >= len(self.raw_bytes):
            return None
        return self.raw_bytes[off:off + size]


class RawBinaryImage:
    format_name = "raw"

    def __init__(self, code: bytes, *, image_base: int = 0x180001000, arch_kind: str = "x86_64", entry_offset: int = 0) -> None:
        self.raw_bytes = code
        self.arch_kind = arch_kind
        self.image_base = image_base
        self.entry_point = image_base + entry_offset
        self.size_of_image = max(len(code), 0x1000)
        self._sec = SectionInfo(
            name=".text",
            va=image_base,
            vsize=max(len(code), 0x1000),
            raw_offset=0,
            raw_size=len(code),
            characteristics=0x60000020,
            readable=True,
            writable=False,
            executable=True,
        )

    def sections(self) -> Sequence[SectionInfo]:
        return (self._sec,)

    def section(self, name: str) -> Optional[SectionInfo]:
        return self._sec if name == ".text" else None

    def section_containing(self, va: int) -> Optional[SectionInfo]:
        if self._sec.va <= va < self._sec.va + self._sec.vsize:
            return self._sec
        return None

    def exports(self) -> Sequence[ExportInfo]:
        return ()

    def imports(self) -> Sequence[ImportInfo]:
        return ()

    def runtime_functions(self) -> Sequence[RuntimeFunctionEntry]:
        return ()

    def tls_callbacks(self) -> Sequence[int]:
        return ()

    def read_va(self, va: int, size: int) -> Optional[bytes]:
        off = va - self.image_base
        if off < 0 or off >= len(self.raw_bytes):
            return None
        return self.raw_bytes[off:off + size]
