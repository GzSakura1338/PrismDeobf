from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pefile


@dataclass(frozen=True)
class SekaiImageLayout:
    image_base: int = 0x180000000
    heap_base: int = 0x15000000000
    data_base: int = 0x1805CA000
    data_size: int = 0x3000
    jni_table_base: int = 0x1805CA120
    jni_stub_base: int = 0x000000CA00004000
    anti_tamper_va: int = 0x180001000
    memcpy_helper_va: int = 0x1805B0DB0
    vm_bases: tuple[int, ...] = (
        0x180686000,
        0x1807B5950,
        0x1808E3630,
        0x180A12300,
        0x180B42040,
        0x180C72CC0,
        0x180DA2E50,
        0x180ED2A60,
    )
    vm_region_bases: tuple[int, ...] = (
        0x1805D1000,
        0x1805F9000,
        0x180686000,
        0x1807B5950,
        0x1808E3630,
        0x180A12300,
        0x180B42040,
        0x180C72CC0,
        0x180DA2E50,
        0x180ED2A60,
        0x1810012A0,
    )
    const_ro_ranges: tuple[tuple[int, int], ...] = (
        (0x1805B2000, 0x1805C8200),
        (0x1805C9000, 0x1805C9200),
        (0x1805D1000, 0x182034800),
    )
    const_data_header_range: tuple[int, int] = (0x1805CA000, 0x1805CA120)
    const_data_extra_slots: tuple[int, ...] = (
        0x1805CA110,
        0x1805CB370,
        0x1805CC7D8,
    )
    uvt_trampoline_range: tuple[int, int] = (0x181100000, 0x181173000)
    callsite_slot_range: tuple[int, int] = (0x1805CA880, 0x1805CC980)
    stub_scan_range: tuple[int, int] = (0x5D1000, 0x1173000)
    text_helper_scan_range: tuple[int, int] = (0x1000, 0x5B1800)
    text_helper_va_limit: int = 0x1805C5000
    text_helper_target_range: tuple[int, int] = (0x181120000, 0x181173000)

    @classmethod
    def from_pe(cls, raw_pe: bytes, **overrides: object) -> SekaiImageLayout:
        pe = pefile.PE(data=raw_pe, fast_load=True)
        try:
            image_base = int(pe.OPTIONAL_HEADER.ImageBase)
            ro_ranges: list[tuple[int, int]] = []
            data_base: Optional[int] = None
            data_size: Optional[int] = None
            text_range: Optional[tuple[int, int]] = None
            uvt_range: Optional[tuple[int, int]] = None
            stub_scan: Optional[tuple[int, int]] = None
            for sec in pe.sections:
                sname = sec.Name.rstrip(b"\x00").decode("ascii", errors="ignore").strip().lower()
                rva = int(sec.VirtualAddress)
                vsize = max(int(sec.Misc_VirtualSize), int(sec.SizeOfRawData))
                va_lo = image_base + rva
                va_hi = va_lo + vsize
                if sname == ".text":
                    text_range = (rva, rva + vsize)
                elif sname == ".data":
                    data_base = va_lo
                    data_size = vsize
                elif sname in (".rdata", ".pdata"):
                    ro_ranges.append((va_lo, va_hi))
                elif sname == ".uvt":
                    uvt_range = (va_lo, va_hi)
                    stub_scan = (rva, rva + vsize)
                    ro_ranges.append((va_lo, va_hi))
                elif sname.startswith(".vmp") or sname.startswith(".sek"):
                    ro_ranges.append((va_lo, va_hi))

            kwargs: dict[str, object] = {"image_base": image_base}
            if data_base is not None and data_size is not None:
                kwargs["data_base"] = data_base
                kwargs["data_size"] = data_size
                kwargs["jni_table_base"] = data_base + 0x120
                kwargs["const_data_header_range"] = (data_base, data_base + 0x120)
                kwargs["callsite_slot_range"] = (data_base + 0x880, data_base + max(data_size - 0x680, 0x880))
            if ro_ranges:
                kwargs["const_ro_ranges"] = tuple(ro_ranges)
            if text_range is not None:
                kwargs["text_helper_scan_range"] = text_range
                kwargs["text_helper_va_limit"] = image_base + text_range[1]
                kwargs["anti_tamper_va"] = image_base + text_range[0]
            if uvt_range is not None:
                kwargs["uvt_trampoline_range"] = uvt_range
                kwargs["text_helper_target_range"] = (max(uvt_range[0], uvt_range[1] - 0x53000), uvt_range[1])
            if stub_scan is not None:
                kwargs["stub_scan_range"] = stub_scan
            kwargs.update(overrides)
            return cls(**kwargs)  # type: ignore[arg-type]
        finally:
            pe.close()


DEFAULT_SEKAI_LAYOUT = SekaiImageLayout()
