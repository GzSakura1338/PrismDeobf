from __future__ import annotations

from dataclasses import dataclass, field
import struct
from typing import Mapping, Optional, Sequence

PAGE = 0x1000
EM_AARCH64 = 183
ET_DYN = 3
PT_LOAD = 1
PT_DYNAMIC = 2

PF_X = 1
PF_W = 2
PF_R = 4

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
DT_INIT_ARRAY = 25
DT_INIT_ARRAYSZ = 27

R_AARCH64_ABS64 = 257
R_AARCH64_GLOB_DAT = 1025
R_AARCH64_JUMP_SLOT = 1026
R_AARCH64_RELATIVE = 1027


def _align_up(val: int, align: int = PAGE) -> int:
    return (val + align - 1) & ~(align - 1)


@dataclass(frozen=True, slots=True)
class Elf64BuildResult:
    data: bytes
    load_base: int
    entry_va: int
    exports: dict[str, int] = field(default_factory=dict)
    init_array_vas: tuple[int, ...] = ()
    got_vas: dict[str, int] = field(default_factory=dict)


def build_minimal_elf64_arm64(
    text_bytes: bytes,
    *,
    load_base: int = 0x400000,
    entry_offset: int = 0,
    data_bytes: bytes = b"",
    exports: Optional[Mapping[str, int]] = None,
    init_code: Optional[bytes] = None,
    external_syms: Sequence[str] = (),
) -> Elf64BuildResult:
    code_off = 0x1000
    text_part = text_bytes if text_bytes else b"\xC0\x03\x5F\xD6"
    init_off = 0
    rx_buf = bytearray(text_part)
    if init_code:
        while len(rx_buf) % 16 != 0:
            rx_buf.append(0)
        init_off = code_off + len(rx_buf)
        rx_buf.extend(init_code)

    rx_size = code_off + len(rx_buf)
    rw_vaddr = _align_up(rx_size, PAGE)
    rw_file_off = rw_vaddr

    rw_buf = bytearray()
    got_rel_offs: dict[str, int] = {}
    for sym in external_syms:
        got_rel_offs[sym] = len(rw_buf)
        rw_buf.extend(b"\x00" * 8)

    init_array_rel_off = 0
    init_array_size = 0
    rela_entries: list[tuple[int, int, int]] = []
    if init_code:
        while len(rw_buf) % 8 != 0:
            rw_buf.append(0)
        init_array_rel_off = len(rw_buf)
        rw_buf.extend(struct.pack("<Q", 0))
        init_array_size = 8
        rela_entries.append((rw_vaddr + init_array_rel_off, R_AARCH64_RELATIVE, init_off))

    if data_bytes:
        while len(rw_buf) % 16 != 0:
            rw_buf.append(0)
        rw_buf.extend(data_bytes)

    while len(rw_buf) % 8 != 0:
        rw_buf.append(0)

    dynstr = bytearray(b"\x00")
    sym_entries: list[tuple[int, int, int, int, int, int]] = [(0, 0, 0, 0, 0, 0)]
    resolved_exports: dict[str, int] = {}

    for name, off in sorted((exports or {}).items()):
        name_idx = len(dynstr)
        dynstr.extend(name.encode("ascii") + b"\x00")
        sym_rva = off if off >= code_off else code_off + off
        sym_entries.append((name_idx, 0x12, 0, 1, sym_rva, 0))
        resolved_exports[name] = load_base + sym_rva

    ext_sym_indices: dict[str, int] = {}
    for name in external_syms:
        name_idx = len(dynstr)
        dynstr.extend(name.encode("ascii") + b"\x00")
        ext_idx = len(sym_entries)
        ext_sym_indices[name] = ext_idx
        sym_entries.append((name_idx, 0x12, 0, 0, 0, 0))
        info = (ext_idx << 32) | R_AARCH64_GLOB_DAT
        rela_entries.append((rw_vaddr + got_rel_offs[name], info, 0))

    dynstr_rel_off = len(rw_buf)
    rw_buf.extend(dynstr)
    while len(rw_buf) % 8 != 0:
        rw_buf.append(0)

    dynsym_rel_off = len(rw_buf)
    for st_name, st_info, st_other, st_shndx, st_val, st_size in sym_entries:
        rw_buf.extend(struct.pack("<IBBHQQ", st_name, st_info, st_other, st_shndx, st_val, st_size))

    hash_rel_off = len(rw_buf)
    nchain = len(sym_entries)
    buckets = [1 if nchain > 1 else 0]
    chains = [0] + [(i + 1) if i + 1 < nchain else 0 for i in range(1, nchain)]
    rw_buf.extend(struct.pack("<II", 1, nchain))
    rw_buf.extend(struct.pack(f"<{len(buckets)}I", *buckets))
    rw_buf.extend(struct.pack(f"<{len(chains)}I", *chains))
    while len(rw_buf) % 8 != 0:
        rw_buf.append(0)

    rela_rel_off = len(rw_buf)
    for r_off, r_info, r_add in rela_entries:
        rw_buf.extend(struct.pack("<QQq", r_off, r_info, r_add))
    rela_size = len(rela_entries) * 24

    dyn_rel_off = len(rw_buf)
    dyn_tags: list[tuple[int, int]] = [
        (DT_HASH, rw_vaddr + hash_rel_off),
        (DT_STRTAB, rw_vaddr + dynstr_rel_off),
        (DT_STRSZ, len(dynstr)),
        (DT_SYMTAB, rw_vaddr + dynsym_rel_off),
        (DT_SYMENT, 24),
        (DT_RELA, rw_vaddr + rela_rel_off),
        (DT_RELASZ, rela_size),
        (DT_RELAENT, 24),
    ]
    if init_array_size:
        dyn_tags.append((DT_INIT_ARRAY, rw_vaddr + init_array_rel_off))
        dyn_tags.append((DT_INIT_ARRAYSZ, init_array_size))
    dyn_tags.append((DT_NULL, 0))
    for tag, val in dyn_tags:
        rw_buf.extend(struct.pack("<Qq", tag, val))
    dyn_size = len(dyn_tags) * 16

    rw_vaddr_full_size = max(len(rw_buf), 1)
    total_size = rw_file_off + len(rw_buf)
    out = bytearray(total_size)

    entry_rva = code_off + entry_offset
    phnum = 3
    out[0:4] = b"\x7fELF"
    struct.pack_into(
        "<BBBBB7xHHIQQQIHHHHHH",
        out,
        4,
        2, 1, 1, 0, 0,
        ET_DYN, EM_AARCH64, 1,
        entry_rva, 64, 0,
        0, 64, 56, phnum,
        64, 0, 0,
    )

    phdrs = [
        (PT_LOAD, PF_R | PF_X, 0, 0, 0, rx_size, rx_size, PAGE),
        (PT_LOAD, PF_R | PF_W, rw_file_off, rw_vaddr, rw_vaddr, rw_vaddr_full_size, rw_vaddr_full_size, PAGE),
        (PT_DYNAMIC, PF_R | PF_W, rw_file_off + dyn_rel_off, rw_vaddr + dyn_rel_off, rw_vaddr + dyn_rel_off, dyn_size, dyn_size, 8),
    ]
    for idx, ph in enumerate(phdrs):
        struct.pack_into("<IIQQQQQQ", out, 64 + idx * 56, *ph)

    out[code_off:code_off + len(rx_buf)] = rx_buf
    out[rw_file_off:rw_file_off + len(rw_buf)] = rw_buf

    init_vas = (load_base + init_off,) if init_code else ()
    got_vas = {sym: load_base + rw_vaddr + off for sym, off in got_rel_offs.items()}
    return Elf64BuildResult(
        data=bytes(out),
        load_base=load_base,
        entry_va=load_base + entry_rva,
        exports=resolved_exports,
        init_array_vas=init_vas,
        got_vas=got_vas,
    )
