from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Callable, Optional, Sequence

import pefile

from prismdeobf.api.spi import EmitArtifact
from prismdeobf.api.model import FunctionUnit, NativeSession, RuntimeFunctionEntry

from .jni_driver import TMD_CACHE_MAP_KEY
from .opaque_fold import TMD_OPAQUE_KEY
from .unpack_pass import TMD_UNPACK_KEY, scan_iat_map


def _align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return (val + align - 1) & ~(align - 1)


def read_runtime_functions_from_memory(
    mem_reader: Callable[[int, int], bytes],
    image_base: int,
) -> list[RuntimeFunctionEntry]:
    hdr = mem_reader(image_base, 0x400)
    if len(hdr) < 0x100:
        return []
    lfanew = struct.unpack_from("<I", hdr, 0x3C)[0]
    dd3 = lfanew + 24 + 112 + 3 * 8
    if dd3 + 8 > len(hdr):
        return []
    exc_rva, exc_size = struct.unpack_from("<II", hdr, dd3)
    if not exc_rva or exc_size < 12:
        return []
    raw = mem_reader(image_base + exc_rva, exc_size)
    out: list[RuntimeFunctionEntry] = []
    for off in range(0, (len(raw) // 12) * 12, 12):
        b, e, u = struct.unpack_from("<III", raw, off)
        if b < e:
            out.append(RuntimeFunctionEntry(b, e, u))
    return out


def rebuild_clean_pe64(
    raw_pe: bytes,
    mem_reader: Callable[[int, int], bytes],
    image_base: int,
    *,
    strip_sections: Sequence[str] = (".themida", ".boot", ".reloc", ".vmp0", ".vmp1"),
    new_oep_rva: Optional[int] = None,
    keep_rvas: Optional[set[int]] = None,
    code_section_name: str = ".text",
    runtime_functions: Optional[Sequence[RuntimeFunctionEntry]] = None,
) -> tuple[bytes, dict[str, object]]:
    pe = pefile.PE(data=raw_pe, fast_load=False)
    try:
        opt = pe.OPTIONAL_HEADER
        sec_align = int(opt.SectionAlignment)
        file_align = int(opt.FileAlignment)
        size_of_headers = int(opt.SizeOfHeaders)
        strip_low = {s.lower() for s in strip_sections}

        kept_secs: list[tuple[bytes, int, int, int, bytes]] = []
        stripped: list[str] = []
        code_lo = 0
        code_hi = 0

        for idx, sec in enumerate(pe.sections):
            raw_name = sec.Name.rstrip(b"\x00").decode("ascii", errors="ignore")
            name = raw_name.strip()
            vaddr = int(sec.VirtualAddress)
            vsize = int(sec.Misc_VirtualSize) or int(sec.SizeOfRawData)
            if name.lower() == code_section_name.lower() or (code_hi == 0 and idx == 0 and name.lower() not in strip_low):
                code_lo = vaddr
                code_hi = vaddr + max(vsize, int(sec.SizeOfRawData))
            if name.lower() in strip_low:
                stripped.append(name)
                continue
            read_len = max(vsize, int(sec.SizeOfRawData))
            data = mem_reader(image_base + vaddr, read_len) if read_len > 0 else b""
            clean_name = (name.encode("ascii", errors="ignore") if name else (b".text" if idx == 0 else f"sec{idx}".encode("ascii"))).ljust(8, b"\x00")[:8]
            kept_secs.append((clean_name, vaddr, max(vsize, len(data)), int(sec.Characteristics), data))

        # 优先从脱壳后内存读取实时 DataDirectory[3]，回退到入参或磁盘 PE
        src_rfs: list[RuntimeFunctionEntry] = list(runtime_functions) if runtime_functions is not None else []
        if not src_rfs:
            try:
                src_rfs = read_runtime_functions_from_memory(mem_reader, image_base)
            except Exception:
                src_rfs = []
        if not src_rfs and hasattr(pe, "DIRECTORY_ENTRY_EXCEPTION") and pe.DIRECTORY_ENTRY_EXCEPTION:
            for item in pe.DIRECTORY_ENTRY_EXCEPTION:
                st = item.struct
                src_rfs.append(RuntimeFunctionEntry(int(st.BeginAddress), int(st.EndAddress), int(st.UnwindData)))

        filtered_rfs: list[RuntimeFunctionEntry] = []
        for rf in src_rfs:
            if code_hi > code_lo and not (code_lo <= rf.begin_rva < code_hi):
                continue
            if keep_rvas is not None and rf.begin_rva not in keep_rvas:
                continue
            filtered_rfs.append(rf)
        filtered_rfs.sort(key=lambda r: r.begin_rva)

        max_end_va = max((va + _align_up(vs, sec_align) for _, va, vs, _, _ in kept_secs), default=sec_align)
        pdatax_rva = 0
        pdatax_size = 0
        if filtered_rfs:
            pdatax_blob = b"".join(struct.pack("<III", r.begin_rva, r.end_rva, r.unwind_info_rva) for r in filtered_rfs)
            pdatax_rva = _align_up(max_end_va, sec_align)
            pdatax_size = len(pdatax_blob)
            kept_secs.append((b".pdatax\x00", pdatax_rva, pdatax_size, 0x40000040, pdatax_blob))
            max_end_va = pdatax_rva + _align_up(pdatax_size, sec_align)

        # 计算各节文件偏移并拼接输出缓冲
        e_lfanew = int(pe.DOS_HEADER.e_lfanew)
        sec_tbl_off = e_lfanew + 4 + 20 + int(pe.FILE_HEADER.SizeOfOptionalHeader)
        needed_hdr = _align_up(sec_tbl_off + len(kept_secs) * 40, file_align)
        header_len = max(size_of_headers, needed_hdr)

        out = bytearray(raw_pe[:min(len(raw_pe), header_len)])
        if len(out) < header_len:
            out.extend(b"\x00" * (header_len - len(out)))

        cur_raw = header_len
        body = bytearray()
        new_sec_headers = bytearray()
        for name8, vaddr, vsize, chars, data in kept_secs:
            padded = data + b"\x00" * (_align_up(len(data), file_align) - len(data)) if data else b""
            raw_ptr = cur_raw if padded else 0
            raw_size = len(padded)
            cur_raw += raw_size
            body.extend(padded)
            new_sec_headers.extend(
                struct.pack("<8sIIIIIIHHI", name8, vsize, vaddr, raw_size, raw_ptr, 0, 0, 0, 0, chars)
            )

        out[sec_tbl_off:sec_tbl_off + len(new_sec_headers)] = new_sec_headers
        # 清理多余旧节表项
        old_end = sec_tbl_off + len(pe.sections) * 40
        if old_end > sec_tbl_off + len(new_sec_headers):
            out[sec_tbl_off + len(new_sec_headers):old_end] = b"\x00" * (old_end - (sec_tbl_off + len(new_sec_headers)))

        # 更新 PE Header / Optional Header 字段
        struct.pack_into("<H", out, e_lfanew + 6, len(kept_secs))  # NumberOfSections
        opt_off = e_lfanew + 24
        if new_oep_rva is not None:
            struct.pack_into("<I", out, opt_off + 16, new_oep_rva)  # AddressOfEntryPoint
        struct.pack_into("<I", out, opt_off + 56, _align_up(max_end_va, sec_align))  # SizeOfImage
        struct.pack_into("<I", out, opt_off + 60, header_len)  # SizeOfHeaders
        struct.pack_into("<I", out, opt_off + 64, 0)  # CheckSum
        dll_chars = struct.unpack_from("<H", out, opt_off + 70)[0]
        struct.pack_into("<H", out, opt_off + 70, dll_chars & ~0x0040)  # 清除 DYNAMIC_BASE

        dd_off = opt_off + 112  # PE32+ DataDirectory 起点
        for clear_idx in (1, 5, 9, 11, 12, 13, 14):
            struct.pack_into("<II", out, dd_off + clear_idx * 8, 0, 0)
        if pdatax_rva and pdatax_size:
            struct.pack_into("<II", out, dd_off + 3 * 8, pdatax_rva, pdatax_size)

        out.extend(body)
        meta: dict[str, object] = {
            "image_base": image_base,
            "oep_rva": new_oep_rva if new_oep_rva is not None else int(opt.AddressOfEntryPoint),
            "stripped_sections": stripped,
            "section_count": len(kept_secs),
            "pdatax_count": len(filtered_rfs),
            "pdatax_rva": pdatax_rva,
            "size_of_image": _align_up(max_end_va, sec_align),
        }
        return bytes(out), meta
    finally:
        pe.close()


class TmdCleanPeEmitter:
    emitter_id = "emitter.tmd-clean-pe"

    def emit(self, session: NativeSession, functions: Sequence[FunctionUnit], out_dir: Path) -> EmitArtifact:
        out_dir.mkdir(parents=True, exist_ok=True)
        unpack = session.get_ext(TMD_UNPACK_KEY)
        opaque = session.get_ext(TMD_OPAQUE_KEY)
        cache_map = session.get_ext(TMD_CACHE_MAP_KEY) or {}

        oep_rva = unpack.oep_rva if unpack is not None else (session.image.entry_point - session.image.image_base)
        live_rfs = read_runtime_functions_from_memory(
            lambda va, size: session.emulator.memory.read(va, size),
            session.image.image_base,
        ) or list(session.image.runtime_functions())
        clean_bytes, meta = rebuild_clean_pe64(
            session.image.raw_bytes,
            lambda va, size: session.emulator.memory.read(va, size),
            session.image.image_base,
            new_oep_rva=oep_rva,
            runtime_functions=live_rfs,
        )
        pe_path = out_dir / "unpacked_clean.dll"
        pe_path.write_bytes(clean_bytes)

        iat_map = unpack.iat_map if unpack is not None else scan_iat_map(session)
        iat_lines = ["slot_va\trva\tdll\tsymbol\n"]
        for slot_va in sorted(iat_map):
            dll, sym = iat_map[slot_va]
            iat_lines.append(f"{slot_va:#x}\t{slot_va - session.image.image_base:#x}\t{dll}\t{sym}\n")
        iat_path = out_dir / "iat_map.tsv"
        iat_path.write_text("".join(iat_lines), encoding="utf-8")

        emu_json = {
            **meta,
            "oep_va": session.image.image_base + int(meta["oep_rva"]),  # type: ignore[arg-type]
            "iat_count": len(iat_map),
            "opaque": {
                "table_ptr_va": opaque.table_ptr_va,
                "recovered_entries": opaque.recovered_entries,
                "patched_sites": opaque.patched_sites,
                "source": opaque.source,
            } if opaque is not None else None,
            "cache_map": {f"{k:#x}": v for k, v in sorted(cache_map.items())},
            "bindings": [
                {
                    "native_addr": f"{f.binding.native_addr:#x}",
                    "owner": f.binding.java_owner,
                    "name": f.binding.java_name,
                    "desc": f.binding.java_desc,
                    "static": f.binding.is_static,
                }
                for f in functions
                if f.binding is not None
            ],
        }
        emu_path = out_dir / "emu.json"
        emu_path.write_text(json.dumps(emu_json, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        return EmitArtifact(
            emitter_id=self.emitter_id,
            out_dir=out_dir,
            files=(pe_path, iat_path, emu_path),
            summary=f"导出干净 PE64（剥离 {len(meta['stripped_sections'])} 节，.pdatax={meta['pdatax_count']} 项，IAT={len(iat_map)} 项）",  # type: ignore[arg-type]
            metadata={"iat_count": len(iat_map), "pdatax_count": meta["pdatax_count"]},
        )
