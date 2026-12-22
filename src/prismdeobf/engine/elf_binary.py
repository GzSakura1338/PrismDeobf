from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Optional, Sequence

from prismdeobf.api.model import (
    ExportInfo,
    ImportInfo,
    RuntimeFunctionEntry,
    SectionInfo,
)

PT_LOAD = 1
PT_DYNAMIC = 2

PF_X = 1
PF_W = 2
PF_R = 4

ET_DYN = 3
EM_386 = 3
EM_X86_64 = 62
EM_AARCH64 = 183

DT_NULL = 0
DT_HASH = 4
DT_STRTAB = 5
DT_SYMTAB = 6
DT_RELA = 7
DT_RELASZ = 8
DT_RELAENT = 9
DT_STRSZ = 10
DT_SYMENT = 11
DT_INIT = 12
DT_JMPREL = 23
DT_PLTRELSZ = 2
DT_INIT_ARRAY = 25
DT_INIT_ARRAYSZ = 27
DT_GNU_HASH = 0x6FFFFEF5


@dataclass(frozen=True, slots=True)
class ElfProgramHeader:
    p_type: int
    p_flags: int
    p_offset: int
    p_vaddr: int
    p_filesz: int
    p_memsz: int
    p_align: int


@dataclass(frozen=True, slots=True)
class ElfReloc:
    va: int
    reloc_type: int
    sym_name: str
    addend: int


class ElfBinaryImage:
    format_name = "elf64"

    def __init__(self, data: bytes, *, load_base: int = 0x400000) -> None:
        if len(data) < 64 or data[0:4] != b"\x7fELF":
            raise ValueError("不是有效的 ELF 文件")
        if data[4] != 2 or data[5] != 1:
            raise ValueError("当前仅支持 64 位小端 ELF64")
        self.raw_bytes = data
        (
            e_type,
            e_machine,
            _e_version,
            e_entry,
            e_phoff,
            _e_shoff,
            _e_flags,
            _e_ehsize,
            e_phentsize,
            e_phnum,
        ) = struct.unpack_from("<HHIQQQIHHH", data, 16)

        if e_machine == EM_AARCH64:
            self.arch_kind = "arm64"
        elif e_machine == EM_X86_64:
            self.arch_kind = "x86_64"
        elif e_machine == EM_386:
            self.arch_kind = "x86"
        else:
            raise ValueError(f"暂不支持的 ELF 架构 machine={e_machine}")

        self._phdrs: list[ElfProgramHeader] = []
        dyn_phdr: Optional[ElfProgramHeader] = None
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from("<IIQQQQQQ", data, off)
            ph = ElfProgramHeader(p_type, p_flags, p_offset, p_vaddr, p_filesz, p_memsz, p_align)
            self._phdrs.append(ph)
            if p_type == PT_DYNAMIC:
                dyn_phdr = ph

        loads = [p for p in self._phdrs if p.p_type == PT_LOAD]
        if not loads:
            raise ValueError("ELF64 缺少 PT_LOAD 段")
        min_vaddr = min(p.p_vaddr for p in loads)
        self.load_bias = load_base - min_vaddr if e_type == ET_DYN else 0
        self.image_base = self.load_bias + min_vaddr
        max_end = max(self.load_bias + p.p_vaddr + max(p.p_memsz, p.p_filesz) for p in loads)
        self.size_of_image = max(max_end - self.image_base, 0x1000)
        self.entry_point = self.load_bias + e_entry if e_entry else self.image_base

        self._sections: list[SectionInfo] = []
        for idx, p in enumerate(loads):
            chars = 0
            if p.p_flags & PF_R:
                chars |= 0x40000000
            if p.p_flags & PF_W:
                chars |= 0x80000000
            if p.p_flags & PF_X:
                chars |= 0x20000000
            self._sections.append(
                SectionInfo(
                    name=f".load{idx}",
                    va=self.load_bias + p.p_vaddr,
                    vsize=max(p.p_memsz, p.p_filesz),
                    raw_offset=p.p_offset,
                    raw_size=p.p_filesz,
                    characteristics=chars,
                    readable=bool(p.p_flags & PF_R),
                    writable=bool(p.p_flags & PF_W),
                    executable=bool(p.p_flags & PF_X),
                )
            )

        self._exports: list[ExportInfo] = []
        self._imports: list[ImportInfo] = []
        self._relocs: list[ElfReloc] = []
        self.init_va = 0
        self._init_array: list[int] = []
        if dyn_phdr is not None:
            self._parse_dynamic(dyn_phdr, loads)

    @staticmethod
    def _vaddr_to_offset(loads: Sequence[ElfProgramHeader], vaddr: int) -> Optional[int]:
        for p in loads:
            if p.p_vaddr <= vaddr < p.p_vaddr + p.p_filesz:
                return p.p_offset + (vaddr - p.p_vaddr)
        return None

    def _read_cstr_at_off(self, off: int) -> str:
        end = self.raw_bytes.find(b"\x00", off)
        if end < 0:
            end = len(self.raw_bytes)
        return self.raw_bytes[off:end].decode("utf-8", errors="replace")

    def _parse_dynamic(self, dyn_phdr: ElfProgramHeader, loads: Sequence[ElfProgramHeader]) -> None:
        tags: dict[int, int] = {}
        pos = dyn_phdr.p_offset
        end = min(pos + dyn_phdr.p_filesz, len(self.raw_bytes))
        while pos + 16 <= end:
            tag, val = struct.unpack_from("<Qq", self.raw_bytes, pos)
            pos += 16
            if tag == DT_NULL:
                break
            tags[tag] = val

        if DT_INIT in tags and tags[DT_INIT]:
            self.init_va = self.load_bias + tags[DT_INIT]

        strtab_off = self._vaddr_to_offset(loads, tags[DT_STRTAB]) if DT_STRTAB in tags else None
        symtab_off = self._vaddr_to_offset(loads, tags[DT_SYMTAB]) if DT_SYMTAB in tags else None
        syment = tags.get(DT_SYMENT, 24)
        sym_count = 0
        if DT_HASH in tags:
            h_off = self._vaddr_to_offset(loads, tags[DT_HASH])
            if h_off is not None and h_off + 8 <= len(self.raw_bytes):
                _nb, nchain = struct.unpack_from("<II", self.raw_bytes, h_off)
                sym_count = nchain

        sym_names: dict[int, str] = {}
        if strtab_off is not None and symtab_off is not None and sym_count > 0:
            for idx in range(sym_count):
                off = symtab_off + idx * syment
                if off + 24 > len(self.raw_bytes):
                    break
                st_name, st_info, _st_other, st_shndx, st_val, _st_size = struct.unpack_from("<IBBHQQ", self.raw_bytes, off)
                name = self._read_cstr_at_off(strtab_off + st_name) if st_name else ""
                sym_names[idx] = name
                if not name:
                    continue
                if st_shndx != 0 and st_val != 0 and (st_info & 0x0F) in (1, 2):
                    self._exports.append(ExportInfo(name=name, ordinal=idx, va=self.load_bias + st_val, rva=st_val))

        for va_tag, sz_tag in ((DT_RELA, DT_RELASZ), (DT_JMPREL, DT_PLTRELSZ)):
            if va_tag not in tags or sz_tag not in tags:
                continue
            r_off = self._vaddr_to_offset(loads, tags[va_tag])
            if r_off is None:
                continue
            r_size = tags[sz_tag]
            r_ent = tags.get(DT_RELAENT, 24)
            pos = r_off
            r_end = min(r_off + r_size, len(self.raw_bytes))
            while pos + r_ent <= r_end:
                rel_vaddr, r_info, r_addend = struct.unpack_from("<QQq", self.raw_bytes, pos)
                pos += r_ent
                rtype = r_info & 0xFFFFFFFF
                sym_idx = r_info >> 32
                sname = sym_names.get(sym_idx, "")
                rel_va = self.load_bias + rel_vaddr
                self._relocs.append(ElfReloc(va=rel_va, reloc_type=rtype, sym_name=sname, addend=r_addend))
                if sname and rtype in (1025, 1026):
                    self._imports.append(ImportInfo(dll="libc.so", name=sname, iat_va=rel_va))

        if DT_INIT_ARRAY in tags and DT_INIT_ARRAYSZ in tags:
            ia_off = self._vaddr_to_offset(loads, tags[DT_INIT_ARRAY])
            ia_sz = tags[DT_INIT_ARRAYSZ]
            if ia_off is not None:
                count = ia_sz // 8
                for i in range(count):
                    if ia_off + (i + 1) * 8 <= len(self.raw_bytes):
                        raw_fn = struct.unpack_from("<Q", self.raw_bytes, ia_off + i * 8)[0]
                        if raw_fn:
                            self._init_array.append(self.load_bias + raw_fn)
                if not self._init_array:
                    # 某些 DT_INIT_ARRAY 项靠 R_AARCH64_RELATIVE 在重定位后填入
                    ia_va_start = self.load_bias + tags[DT_INIT_ARRAY]
                    ia_va_end = ia_va_start + ia_sz
                    for rel in self._relocs:
                        if ia_va_start <= rel.va < ia_va_end and rel.reloc_type == 1027:
                            self._init_array.append(self.load_bias + rel.addend)

    @classmethod
    def from_path(cls, path: Path | str, *, load_base: int = 0x400000) -> ElfBinaryImage:
        return cls(Path(path).read_bytes(), load_base=load_base)

    @property
    def phdrs(self) -> tuple[ElfProgramHeader, ...]:
        return tuple(self._phdrs)

    @property
    def relocations(self) -> tuple[ElfReloc, ...]:
        return tuple(self._relocs)

    @property
    def init_array(self) -> tuple[int, ...]:
        return tuple(self._init_array)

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
        return ()

    def tls_callbacks(self) -> Sequence[int]:
        return ()

    def read_va(self, va: int, size: int) -> Optional[bytes]:
        sec = self.section_containing(va)
        if sec is None:
            return None
        off = sec.raw_offset + (va - sec.va)
        if off < 0 or off >= len(self.raw_bytes):
            return None
        return self.raw_bytes[off:off + size]
