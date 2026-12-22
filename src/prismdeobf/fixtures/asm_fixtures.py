from __future__ import annotations

from dataclasses import dataclass, field
import struct
from typing import Mapping, Optional, Sequence

import keystone


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


_KS_CACHE: dict[str, keystone.Ks] = {}


def _get_ks(arch: str) -> keystone.Ks:
    ks = _KS_CACHE.get(arch)
    if ks is None:
        if arch == "x64":
            ks = keystone.Ks(keystone.KS_ARCH_X86, keystone.KS_MODE_64)
        elif arch == "x86":
            ks = keystone.Ks(keystone.KS_ARCH_X86, keystone.KS_MODE_32)
        else:
            ks = keystone.Ks(keystone.KS_ARCH_ARM64, keystone.KS_MODE_LITTLE_ENDIAN)
        _KS_CACHE[arch] = ks
    return ks


def assemble_x64(source: str, base_addr: int = 0) -> bytes:
    encoding, _ = _get_ks("x64").asm(source, base_addr)
    if encoding is None:
        raise ValueError("x86-64 汇编失败")
    return bytes(encoding)


def assemble_x86(source: str, base_addr: int = 0) -> bytes:
    encoding, _ = _get_ks("x86").asm(source, base_addr)
    if encoding is None:
        raise ValueError("x86-32 汇编失败")
    return bytes(encoding)


def assemble_arm64(source: str, base_addr: int = 0) -> bytes:
    encoding, _ = _get_ks("arm64").asm(source, base_addr)
    if encoding is None:
        raise ValueError("ARM64 汇编失败")
    return bytes(encoding)


@dataclass(frozen=True, slots=True)
class ExtraSection:
    name: str
    data: bytes
    characteristics: int = 0x40000040


@dataclass(frozen=True, slots=True)
class Pe64BuildResult:
    data: bytes
    image_base: int
    entry_rva: int
    section_rvas: dict[str, int]
    export_rvas: dict[str, int] = field(default_factory=dict)


def _build_export_section(dll_name: str, exports: Mapping[str, int], edata_rva: int) -> bytes:
    sorted_items = sorted(exports.items(), key=lambda kv: kv[0])
    count = len(sorted_items)
    dir_size = 40
    func_off = dir_size
    name_ptr_off = func_off + count * 4
    ord_off = name_ptr_off + count * 4
    strings_off = ord_off + count * 2

    buf = bytearray(strings_off)
    dll_name_rva = edata_rva + len(buf)
    buf.extend(dll_name.encode("ascii") + b"\x00")

    name_rvas: list[int] = []
    for idx, (sym, fn_rva) in enumerate(sorted_items):
        struct.pack_into("<I", buf, func_off + idx * 4, fn_rva)
        name_rvas.append(edata_rva + len(buf))
        buf.extend(sym.encode("ascii") + b"\x00")
        struct.pack_into("<I", buf, name_ptr_off + idx * 4, name_rvas[-1])
        struct.pack_into("<H", buf, ord_off + idx * 2, idx)

    struct.pack_into(
        "<IIHHIIIIIII",
        buf,
        0,
        0,
        0,
        0,
        0,
        dll_name_rva,
        1,
        count,
        count,
        edata_rva + func_off,
        edata_rva + name_ptr_off,
        edata_rva + ord_off,
    )
    return bytes(buf)


def build_minimal_pe64(
    text_bytes: bytes,
    *,
    image_base: int = 0x180000000,
    entry_offset: int = 0,
    entry_section: str = ".text",
    rdata_bytes: bytes = b"",
    pdata_bytes: bytes = b"",
    exports: Optional[Mapping[str, int]] = None,
    dll_name: str = "sample.dll",
    extra_sections: Sequence[ExtraSection] = (),
) -> Pe64BuildResult:
    file_align = 0x200
    sec_align = 0x1000
    header_size = 0x400

    sections: list[tuple[str, bytes, int]] = [
        (".text", text_bytes if text_bytes else b"\xC3", 0x60000020),
    ]
    if rdata_bytes:
        sections.append((".rdata", rdata_bytes, 0x40000040))
    for ex in extra_sections:
        sections.append((ex.name, ex.data, ex.characteristics))
    if pdata_bytes:
        sections.append((".pdata", pdata_bytes, 0x40000040))

    section_rvas: dict[str, int] = {}
    cur_rva = sec_align
    for name, content, _ in sections:
        section_rvas[name] = cur_rva
        cur_rva += _align_up(max(len(content), 1), sec_align)

    export_rva = 0
    export_size = 0
    resolved_exports: dict[str, int] = {}
    if exports:
        edata_rva = cur_rva
        for sym, target_rva in exports.items():
            resolved_exports[sym] = target_rva if target_rva >= sec_align else section_rvas[".text"] + target_rva
        edata_bytes = _build_export_section(dll_name, resolved_exports, edata_rva)
        sections.append((".edata", edata_bytes, 0x40000040))
        section_rvas[".edata"] = edata_rva
        export_rva = edata_rva
        export_size = len(edata_bytes)
        cur_rva += _align_up(len(edata_bytes), sec_align)

    size_of_image = cur_rva
    entry_rva = section_rvas[entry_section] + entry_offset

    out = bytearray(header_size)
    out[0:2] = b"MZ"
    pe_off = 0x80
    struct.pack_into("<I", out, 0x3C, pe_off)
    out[pe_off:pe_off + 4] = b"PE\x00\x00"

    num_secs = len(sections)
    struct.pack_into("<HHIIIHH", out, pe_off + 4, 0x8664, num_secs, 0, 0, 0, 240, 0x2022)

    opt_off = pe_off + 24
    struct.pack_into("<HBB", out, opt_off, 0x20B, 14, 0)
    struct.pack_into("<IIIII", out, opt_off + 4, _align_up(len(text_bytes), file_align), 0, 0, entry_rva, section_rvas[".text"])
    struct.pack_into("<QIIHHHHHHIIIIHHQQQQII", out, opt_off + 24,
                     image_base, sec_align, file_align,
                     6, 0, 0, 0, 6, 0,
                     0, size_of_image, header_size, 0,
                     2, 0x0160,
                     0x100000, 0x1000, 0x100000, 0x1000,
                     0, 16)

    dd_off = opt_off + 112
    if export_rva:
        struct.pack_into("<II", out, dd_off, export_rva, export_size)
    if pdata_bytes:
        struct.pack_into("<II", out, dd_off + 3 * 8, section_rvas[".pdata"], len(pdata_bytes))

    sec_table_off = opt_off + 240
    cur_raw = header_size
    body = bytearray()
    for idx, (name, content, chars) in enumerate(sections):
        raw_padded_len = _align_up(max(len(content), 1), file_align)
        raw_padded = content.ljust(raw_padded_len, b"\x00")
        name_bytes = name.encode("ascii")[:8].ljust(8, b"\x00")
        struct.pack_into(
            "<8sIIIIIIHHI",
            out,
            sec_table_off + idx * 40,
            name_bytes,
            len(content),
            section_rvas[name],
            raw_padded_len,
            cur_raw,
            0, 0, 0, 0,
            chars,
        )
        body.extend(raw_padded)
        cur_raw += raw_padded_len

    out.extend(body)
    return Pe64BuildResult(
        data=bytes(out),
        image_base=image_base,
        entry_rva=entry_rva,
        section_rvas=section_rvas,
        export_rvas=resolved_exports,
    )


def build_xor_packed_pe64(
    oep_code: bytes,
    *,
    xor_key: int = 0x5A,
    image_base: int = 0x180000000,
    dll_name: str = "packed.dll",
) -> Pe64BuildResult:
    enc_text = bytes(b ^ xor_key for b in oep_code)
    text_va = image_base + 0x1000
    pack_va = image_base + 0x2000
    stub_asm = f"""
        lea rsi, [rip + 0]
        mov rdi, {text_va}
        mov rcx, {len(enc_text)}
    decode_loop:
        xor byte ptr [rdi], {xor_key}
        inc rdi
        dec rcx
        jnz decode_loop
        mov rax, {text_va}
        jmp rax
    """
    stub_bytes = assemble_x64(stub_asm, pack_va)
    return build_minimal_pe64(
        enc_text,
        image_base=image_base,
        entry_section=".pack",
        entry_offset=0,
        dll_name=dll_name,
        extra_sections=[ExtraSection(".pack", stub_bytes, 0xE0000020)],
        exports={"ExportedTarget": 0x1000},
    )


def build_minimal_pe32(
    text_bytes: bytes,
    *,
    image_base: int = 0x10000000,
    entry_offset: int = 0,
    entry_section: str = ".text",
    rdata_bytes: bytes = b"",
    exports: Optional[Mapping[str, int]] = None,
    dll_name: str = "sample32.dll",
    extra_sections: Sequence[ExtraSection] = (),
) -> Pe64BuildResult:
    file_align = 0x200
    sec_align = 0x1000
    header_size = 0x400

    sections: list[tuple[str, bytes, int]] = [
        (".text", text_bytes if text_bytes else b"\xC3", 0x60000020),
    ]
    if rdata_bytes:
        sections.append((".rdata", rdata_bytes, 0x40000040))
    for ex in extra_sections:
        sections.append((ex.name, ex.data, ex.characteristics))

    section_rvas: dict[str, int] = {}
    cur_rva = sec_align
    for name, content, _ in sections:
        section_rvas[name] = cur_rva
        cur_rva += _align_up(max(len(content), 1), sec_align)

    export_rva = 0
    export_size = 0
    resolved_exports: dict[str, int] = {}
    if exports:
        edata_rva = cur_rva
        for sym, target_rva in exports.items():
            resolved_exports[sym] = target_rva if target_rva >= sec_align else section_rvas[".text"] + target_rva
        edata_bytes = _build_export_section(dll_name, resolved_exports, edata_rva)
        sections.append((".edata", edata_bytes, 0x40000040))
        section_rvas[".edata"] = edata_rva
        export_rva = edata_rva
        export_size = len(edata_bytes)
        cur_rva += _align_up(len(edata_bytes), sec_align)

    size_of_image = cur_rva
    entry_rva = section_rvas[entry_section] + entry_offset

    out = bytearray(header_size)
    out[0:2] = b"MZ"
    pe_off = 0x80
    struct.pack_into("<I", out, 0x3C, pe_off)
    out[pe_off:pe_off + 4] = b"PE\x00\x00"

    num_secs = len(sections)
    struct.pack_into("<HHIIIHH", out, pe_off + 4, 0x014C, num_secs, 0, 0, 0, 224, 0x2102)

    opt_off = pe_off + 24
    struct.pack_into("<HBB", out, opt_off, 0x10B, 14, 0)
    data_rva = section_rvas.get(".rdata", section_rvas[".text"])
    struct.pack_into("<IIIIII", out, opt_off + 4, _align_up(len(text_bytes), file_align), 0, 0, entry_rva, section_rvas[".text"], data_rva)
    struct.pack_into(
        "<IIIHHHHHHIIIIHHIIIIII",
        out,
        opt_off + 28,
        image_base & 0xFFFFFFFF, sec_align, file_align,
        6, 0, 0, 0, 6, 0,
        0, size_of_image, header_size, 0,
        2, 0x0140,
        0x100000, 0x1000, 0x100000, 0x1000,
        0, 16,
    )

    dd_off = opt_off + 96
    if export_rva:
        struct.pack_into("<II", out, dd_off, export_rva, export_size)

    sec_table_off = opt_off + 224
    cur_raw = header_size
    body = bytearray()
    for idx, (name, content, chars) in enumerate(sections):
        raw_padded_len = _align_up(max(len(content), 1), file_align)
        raw_padded = content.ljust(raw_padded_len, b"\x00")
        name_bytes = name.encode("ascii")[:8].ljust(8, b"\x00")
        struct.pack_into(
            "<8sIIIIIIHHI",
            out,
            sec_table_off + idx * 40,
            name_bytes,
            len(content),
            section_rvas[name],
            raw_padded_len,
            cur_raw,
            0, 0, 0, 0,
            chars,
        )
        body.extend(raw_padded)
        cur_raw += raw_padded_len

    out.extend(body)
    return Pe64BuildResult(
        data=bytes(out),
        image_base=image_base,
        entry_rva=entry_rva,
        section_rvas=section_rvas,
        export_rvas=resolved_exports,
    )


def build_xor_packed_pe32(
    oep_code: bytes,
    *,
    xor_key: int = 0x5A,
    image_base: int = 0x10000000,
    dll_name: str = "packed32.dll",
) -> Pe64BuildResult:
    enc_text = bytes(b ^ xor_key for b in oep_code)
    text_va = image_base + 0x1000
    pack_va = image_base + 0x2000
    stub_asm = f"""
        mov edi, {text_va}
        mov ecx, {len(enc_text)}
    decode_loop:
        xor byte ptr [edi], {xor_key}
        inc edi
        dec ecx
        jnz decode_loop
        mov eax, {text_va}
        jmp eax
    """
    stub_bytes = assemble_x86(stub_asm, pack_va)
    return build_minimal_pe32(
        enc_text,
        image_base=image_base,
        entry_section=".pack",
        entry_offset=0,
        dll_name=dll_name,
        extra_sections=[ExtraSection(".pack", stub_bytes, 0xE0000020)],
        exports={"ExportedTarget": 0x1000},
    )
