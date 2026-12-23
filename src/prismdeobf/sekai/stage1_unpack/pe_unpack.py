from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Optional

import capstone
import pefile

from ..config import SekaiImageLayout
from .crypto import build_crc32_slicing4_tables, crc32_slicing4, dec_viat_ascii, feistel_crypt_inplace
from .helpers import MASK64, parse_rip_target

_BSS_BOOT_IAT_OFF = 0x0310
_BSS_FNV_CACHE_OFF = 0x0360
_BSS_VIAT_SLOTS_OFF = 0x0500
_FETCH_U8_SIG = bytes.fromhex(
    "410fb64d0049ffc54c89f04c89f248c1ea134831d04831c825ff0000004931ce49c1c60d"
)

_PAYLOAD_STAGE0_REG_OFF = 0x1000
_PAYLOAD_COUNTS_OFF = 0x1028
_PAYLOAD_PRE_CRC_OFF = 0x1038
_PAYLOAD_STAGE1_REG_OFF = 0x1078
_PAYLOAD_POST_CRC_OFF = 0x1118
_PAYLOAD_VIAT_HDR_OFF = 0x1138


_THUNK_EPI_SIG = bytes.fromhex("488905")
_THUNK_EPI_RSP_SIG = bytes.fromhex("488925")



@dataclass(frozen=True)
class ViatEntry:
    dll_name: str
    api_name: str
    by_ordinal: bool
    ordinal: int
    orig_iat_slot_rva: int
    thunk_rva: int


@dataclass(frozen=True)
class SekaiUnpackResult:
    image_base: int
    size_of_image: int
    unpacked_image: bytes
    active_layers: int
    payload_rva: int
    orig_entry_rva: int
    boot_iat_rva: int
    viat_bss_rva: int
    viat_xor_key: int
    vmp2_rva_base: int
    pre_crc_ok: bool
    post_crc_ok: bool
    viat_entries: tuple[ViatEntry, ...] = ()
    decrypted_regions: tuple[tuple[int, int], ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutorInfo:
    vm_index: int
    base_va: int
    u16_va: int
    u32_va: int
    u64_va: int
    disp_va: int
    disp_hi: int
    thunk_epilogue_va: int
    tbl_va: int
    key_va: int
    runtime_locked: bool
    u8_mul: int
    u8_add: int
    rol_c: int
    sub_c: int
    ror_c: int
    mul_c: int
    xor_c: int
    handler_region_start_rva: int = 0
    handler_region_end_rva: int = 0




def _find_boot_header_runtime(
    pe: pefile.PE,
    img: bytes | bytearray,
    payload_rva: int,
) -> tuple[int, int, int, int]:
    for sec in pe.sections:
        chars = int(sec.Characteristics)
        if not (chars & 0x80000000) or (chars & 0x20000000):
            continue
        va = int(sec.VirtualAddress)
        vs = max(int(sec.Misc_VirtualSize), int(sec.SizeOfRawData))
        end = min(va + vs, len(img) - 24)
        for off in range(va, end, 4):
            orig_ep, layers, pay_rva, biat_rva, viat_rva, flags = struct.unpack_from("<IIIIII", img, off)
            if pay_rva == payload_rva and layers in (1, 2) and 0x1000 <= biat_rva < len(img) and flags <= 0xFF:
                if orig_ep < len(img):
                    return orig_ep, layers, biat_rva, viat_rva
    return 0, 1, 0, 0


def static_unpack_sekai_pe64(raw_dll_bytes: bytes) -> SekaiUnpackResult:
    pe = pefile.PE(data=raw_dll_bytes, fast_load=True)
    try:
        image_base = int(pe.OPTIONAL_HEADER.ImageBase)
        size_of_image = int(pe.OPTIONAL_HEADER.SizeOfImage)
        img = bytearray(size_of_image)
        hdr_end = min(int(pe.OPTIONAL_HEADER.SizeOfHeaders), len(raw_dll_bytes), size_of_image)
        img[:hdr_end] = raw_dll_bytes[:hdr_end]
        for sec in pe.sections:
            rva = int(sec.VirtualAddress)
            rptr = int(sec.PointerToRawData)
            rsz = int(sec.SizeOfRawData)
            if rsz > 0 and rptr < len(raw_dll_bytes) and rva < size_of_image:
                take = min(rsz, len(raw_dll_bytes) - rptr, size_of_image - rva)
                img[rva:rva + take] = raw_dll_bytes[rptr:rptr + take]

        tables = build_crc32_slicing4_tables()
        crc_blob = struct.pack("<1024I", *tables)
        crc_head = crc_blob[:64]

        payload_rva = -1
        pos = 0
        while True:
            idx = img.find(crc_head, pos)
            if idx < 0:
                break
            if idx + 4096 <= len(img) and img[idx:idx + 4096] == crc_blob:
                payload_rva = idx
                break
            pos = idx + 1

        if payload_rva < 0:
            return SekaiUnpackResult(
                image_base=image_base,
                size_of_image=size_of_image,
                unpacked_image=bytes(img),
                active_layers=0,
                payload_rva=0,
                orig_entry_rva=int(pe.OPTIONAL_HEADER.AddressOfEntryPoint),
                boot_iat_rva=0,
                viat_bss_rva=0,
                viat_xor_key=0,
                vmp2_rva_base=0,
                pre_crc_ok=True,
                post_crc_ok=True,
            )

        warnings: list[str] = []
        decrypted: list[tuple[int, int]] = []
        orig_ep, detected_layers, boot_iat_rva, viat_bss_rva = _find_boot_header_runtime(pe, img, payload_rva)

        # Stage-0: 解密 Stage-1 代码区
        s0_rva, s0_len, _s0_prot = struct.unpack_from("<III", img, payload_rva + _PAYLOAD_STAGE0_REG_OFF)
        s0_k0, s0_k1, s0_nonce = struct.unpack_from("<QQQ", img, payload_rva + _PAYLOAD_STAGE0_REG_OFF + 16)
        if s0_rva and s0_len and s0_rva + s0_len <= len(img):
            feistel_crypt_inplace(img, s0_rva, s0_len, s0_k0, s0_k1, s0_nonce)
            decrypted.append((s0_rva, s0_len))
            active_layers = 2
        else:
            active_layers = detected_layers

        pre_cnt, reg_cnt, post_cnt, viat_cnt = struct.unpack_from("<IIII", img, payload_rva + _PAYLOAD_COUNTS_OFF)
        pre_crc_ok = True
        for i in range(min(pre_cnt, 4)):
            c_rva, c_len, c_exp = struct.unpack_from("<III", img, payload_rva + _PAYLOAD_PRE_CRC_OFF + i * 16)
            if c_len > 0 and c_rva + c_len <= len(img):
                got = crc32_slicing4(img, c_rva, c_len, tables)
                if got != c_exp:
                    pre_crc_ok = False
                    warnings.append(f"pre_crc[{i}] 不匹配: rva={c_rva:#x} got={got:#x} exp={c_exp:#x}")

        # Stage-1: 解密 Stage-2 vmp0/vmp1 区域
        for i in range(min(reg_cnt, 4)):
            base_off = payload_rva + _PAYLOAD_STAGE1_REG_OFF + i * 40
            r_rva, r_len, _r_prot = struct.unpack_from("<III", img, base_off)
            r_k0, r_k1, r_nonce = struct.unpack_from("<QQQ", img, base_off + 16)
            if r_rva and r_len and r_rva + r_len <= len(img):
                feistel_crypt_inplace(img, r_rva, r_len, r_k0, r_k1, r_nonce)
                decrypted.append((r_rva, r_len))

        post_crc_ok = True
        for i in range(min(post_cnt, 2)):
            c_rva, c_len, c_exp = struct.unpack_from("<III", img, payload_rva + _PAYLOAD_POST_CRC_OFF + i * 16)
            if c_len > 0 and c_rva + c_len <= len(img):
                got = crc32_slicing4(img, c_rva, c_len, tables)
                if got != c_exp:
                    post_crc_ok = False
                    warnings.append(f"post_crc[{i}] 不匹配: rva={c_rva:#x} got={got:#x} exp={c_exp:#x}")

        viat_xor_key, ent_off, str_off = struct.unpack_from("<QII", img, payload_rva + _PAYLOAD_VIAT_HDR_OFF)
        viat_list: list[ViatEntry] = []
        for i in range(viat_cnt):
            eoff = payload_rva + ent_off + i * 32
            if eoff + 32 > len(img):
                break
            dll_rel, api_rel, dll_key, api_key, iat_rva, thunk_rva, by_ord, ordinal = struct.unpack_from(
                "<IIIIIIII", img, eoff
            )
            dll_name = dec_viat_ascii(img, payload_rva + str_off + dll_rel, dll_key)
            api_name = "" if by_ord else dec_viat_ascii(img, payload_rva + str_off + api_rel, api_key)
            viat_list.append(
                ViatEntry(
                    dll_name=dll_name,
                    api_name=api_name,
                    by_ordinal=bool(by_ord),
                    ordinal=ordinal,
                    orig_iat_slot_rva=iat_rva,
                    thunk_rva=thunk_rva,
                )
            )

        vmp2_rva_base = (boot_iat_rva - _BSS_BOOT_IAT_OFF) if boot_iat_rva >= _BSS_BOOT_IAT_OFF else 0
        return SekaiUnpackResult(
            image_base=image_base,
            size_of_image=size_of_image,
            unpacked_image=bytes(img),
            active_layers=active_layers,
            payload_rva=payload_rva,
            orig_entry_rva=orig_ep,
            boot_iat_rva=boot_iat_rva,
            viat_bss_rva=viat_bss_rva,
            viat_xor_key=viat_xor_key,
            vmp2_rva_base=vmp2_rva_base,
            pre_crc_ok=pre_crc_ok,
            post_crc_ok=post_crc_ok,
            viat_entries=tuple(viat_list),
            decrypted_regions=tuple(decrypted),
            warnings=tuple(warnings),
        )
    finally:
        pe.close()


def _parse_executor_at(
    cs: capstone.Cs,
    img: bytes,
    image_base: int,
    fetch_u8_rva: int,
    vm_index: int,
) -> Optional[ExecutorInfo]:
    vb = image_base + fetch_u8_rva
    u8_ins = list(cs.disasm(img[fetch_u8_rva:fetch_u8_rva + 0x50], vb))
    if len(u8_ins) < 10:
        return None
    u8_mul = u8_add = 0
    u16_va = 0
    for idx, ins in enumerate(u8_ins):
        if ins.mnemonic == "movabs" and idx + 1 < len(u8_ins):
            if u8_ins[idx + 1].mnemonic == "imul":
                u8_mul = int(ins.op_str.split(", ")[1], 0)
            elif u8_ins[idx + 1].mnemonic == "add":
                u8_add = int(ins.op_str.split(", ")[1], 0)
        if ins.mnemonic == "ret":
            u16_va = ins.address + ins.size
            break
    if not u16_va or not u8_mul:
        return None

    def _find_next_ret_after(start_va: int) -> int:
        off = start_va - image_base
        for ins in cs.disasm(img[off:off + 0x40], start_va):
            if ins.mnemonic == "ret":
                return ins.address + ins.size
        return 0

    u32_va = _find_next_ret_after(u16_va)
    u64_va = _find_next_ret_after(u32_va) if u32_va else 0
    disp_va = _find_next_ret_after(u64_va) if u64_va else 0
    if not (u32_va and u64_va and disp_va):
        return None

    d_off = disp_va - image_base
    d_ins = list(cs.disasm(img[d_off:d_off + 0x90], disp_va))
    tbl_va = key_va = rol_c = sub_c = ror_c = mul_c = xor_c = 0
    for idx, ins in enumerate(d_ins):
        if ins.mnemonic == "lea" and ins.op_str.startswith("r10, [rip"):
            tbl_va = parse_rip_target(ins) or 0
        elif ins.mnemonic == "mov" and ins.op_str.startswith("rdx, qword ptr [rip"):
            key_va = parse_rip_target(ins) or 0
        elif ins.mnemonic == "rol" and ins.op_str.startswith("r10, "):
            rol_c = int(ins.op_str.split(", ")[1], 0)
        elif ins.mnemonic == "movabs" and ins.op_str.startswith("r10, ") and idx + 1 < len(d_ins):
            v = int(ins.op_str.split(", ")[1], 0)
            nxt = d_ins[idx + 1]
            if nxt.mnemonic == "sub":
                sub_c = v
            elif nxt.mnemonic == "imul" and nxt.op_str.startswith("rax,"):
                mul_c = v
            elif nxt.mnemonic == "xor" and nxt.op_str.startswith("rax,"):
                xor_c = v
        elif ins.mnemonic == "ror" and ins.op_str.startswith("rax, "):
            ror_c = int(ins.op_str.split(", ")[1], 0)
        elif ins.mnemonic == "jmp" and ins.op_str == "rax":
            break

    if not tbl_va or not mul_c:
        return None

    # 定位 thunkEpilogue（以 mov [rip+...], rax; mov [rip+...], rsp; lea rsp, [rip+...]; pushfq 为特征）
    search_start = disp_va - image_base
    search_end = min(len(img) - 32, search_start + 0x4000)
    thunk_epi_va = 0
    pos = search_start
    while pos < search_end:
        idx = img.find(_THUNK_EPI_SIG, pos, search_end)
        if idx < 0:
            break
        if idx + 22 <= len(img) and img[idx + 7:idx + 10] == _THUNK_EPI_RSP_SIG and img[idx + 14:idx + 17] == b"\x48\x8d\x25" and img[idx + 21] == 0x9C:
            thunk_epi_va = image_base + idx
            break
        pos = idx + 1

    disp_hi = thunk_epi_va if thunk_epi_va else (disp_va + 0x800)
    return ExecutorInfo(
        vm_index=vm_index,
        base_va=vb,
        u16_va=u16_va,
        u32_va=u32_va,
        u64_va=u64_va,
        disp_va=disp_va,
        disp_hi=disp_hi,
        thunk_epilogue_va=thunk_epi_va,
        tbl_va=tbl_va,
        key_va=key_va,
        runtime_locked=bool(key_va != 0),
        u8_mul=u8_mul,
        u8_add=u8_add,
        rol_c=rol_c,
        sub_c=sub_c,
        ror_c=ror_c,
        mul_c=mul_c,
        xor_c=xor_c,
        handler_region_start_rva=fetch_u8_rva,
    )


def discover_sekai_layout(
    raw_pe: bytes,
    unpacked_img: bytes,
    unpack_res: Optional[SekaiUnpackResult] = None,
) -> tuple[SekaiImageLayout, list[ExecutorInfo]]:
    pe = pefile.PE(data=raw_pe, fast_load=True)
    try:
        image_base = int(pe.OPTIONAL_HEADER.ImageBase)
        cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
        exec_secs: list[tuple[str, int, int]] = []
        ro_secs: list[tuple[str, int, int]] = []
        data_sec: Optional[tuple[int, int]] = None
        text_sec: Optional[tuple[int, int]] = None

        for sec in pe.sections:
            sname = sec.Name.rstrip(b"\x00").decode("ascii", errors="ignore").strip().lower()
            rva = int(sec.VirtualAddress)
            vsize = max(int(sec.Misc_VirtualSize), int(sec.SizeOfRawData))
            chars = int(sec.Characteristics)
            if sname == ".text":
                text_sec = (rva, vsize)
            elif sname == ".data":
                data_sec = (rva, vsize)
            if chars & 0x20000000:
                exec_secs.append((sname, rva, vsize))
            elif (chars & 0x40000000) and not (chars & 0x80000000):
                ro_secs.append((sname, rva, vsize))

        exec_hits: list[tuple[int, str]] = []
        for sname, rva, vsize in exec_secs:
            end = min(rva + vsize, len(unpacked_img))
            pos = rva
            while pos < end:
                idx = unpacked_img.find(_FETCH_U8_SIG, pos, end)
                if idx < 0:
                    break
                exec_hits.append((idx, sname))
                pos = idx + len(_FETCH_U8_SIG)

        executors: list[ExecutorInfo] = []
        vmp0_sec_name = ""
        vmp0_range: tuple[int, int] = (0, 0)
        for vm_idx, (er, sname) in enumerate(sorted(exec_hits, key=lambda x: x[0])):
            info = _parse_executor_at(cs, unpacked_img, image_base, er, vm_idx)
            if info is not None:
                executors.append(info)
                if not vmp0_sec_name:
                    vmp0_sec_name = sname

        for sname, rva, vsize in exec_secs:
            if sname == vmp0_sec_name:
                vmp0_range = (image_base + rva, image_base + rva + vsize)
                break

        # 根据 vmp0 范围修正每个执行器的 handler_region_end_rva（供 FNV 校验与边界判断）
        if vmp0_range != (0, 0):
            vmp0_end_rva = vmp0_range[1] - image_base
            fixed: list[ExecutorInfo] = []
            for i, ex in enumerate(executors):
                next_rva = executors[i + 1].handler_region_start_rva if i + 1 < len(executors) else vmp0_end_rva
                fixed.append(
                    ExecutorInfo(
                        **{**ex.__dict__, "handler_region_end_rva": next_rva}
                    )
                )
            executors = fixed

        ro_ranges: list[tuple[int, int]] = []
        for _sname, rva, vsize in ro_secs:
            ro_ranges.append((image_base + rva, image_base + rva + vsize))
        if vmp0_range != (0, 0):
            ro_ranges.append(vmp0_range)

        # 确定 data_base / data_size 与 .text 中的内联 memcpy 辅助函数
        data_base = (image_base + data_sec[0]) if data_sec else 0
        data_size = data_sec[1] if data_sec else 0
        text_scan = (text_sec[0], text_sec[0] + text_sec[1]) if text_sec else (0, 0)
        text_limit = (image_base + text_sec[0] + text_sec[1]) if text_sec else 0
        stub_scan = (vmp0_range[0] - image_base, vmp0_range[1] - image_base) if vmp0_range != (0, 0) else (0, 0)
        memcpy_helper_va = 0
        if text_sec:
            t_lo, t_hi = text_sec[0], min(len(unpacked_img), text_sec[0] + text_sec[1])
            mc_sigs = (
                bytes.fromhex("55564889e54889c84983f80f"),  # Clang/LLVM 内联分块 memcpy
                bytes.fromhex("4889c84889cf4889d64c89c1f3a4c3"),  # rep movsb (mov rax,rcx; mov rdi,rcx; mov rsi,rdx; mov rcx,r8; rep movsb; ret)
                bytes.fromhex("4889c84889d64889cf4c89c1f3a4c3"),  # rep movsb 交换顺序
                bytes.fromhex("4889c84d85c074"),  # 简单 8B/1B 循环 memcpy 入口 (mov rax, rcx; test r8, r8; je ...)
                bytes.fromhex("57564889cf4889d64c89c1f3a45e5fc3"),  # push rdi; push rsi; ...; rep movsb; pop rsi; pop rdi; ret
            )
            for mc_sig in mc_sigs:
                mc_idx = unpacked_img.find(mc_sig, t_lo, t_hi)
                if mc_idx >= 0:
                    if mc_sig == bytes.fromhex("4889c84d85c074"):
                        tail = unpacked_img[mc_idx : min(t_hi, mc_idx + 48)]
                        if b"\x0f\x10" not in tail and b"\xf3\xa4" not in tail and b"\x48\x8b" not in tail:
                            continue
                    memcpy_helper_va = image_base + mc_idx
                    break

        vm_bases = tuple(ex.base_va for ex in executors)
        layout = SekaiImageLayout(
            image_base=image_base,
            heap_base=0x15000000000,
            data_base=data_base,
            data_size=data_size,
            jni_table_base=0,
            jni_stub_base=0x000000CA00004000,
            anti_tamper_va=0,
            memcpy_helper_va=memcpy_helper_va,
            vm_bases=vm_bases,
            vm_region_bases=vm_bases,
            const_ro_ranges=tuple(ro_ranges),
            const_data_header_range=(0, 0),
            const_data_extra_slots=(),
            uvt_trampoline_range=vmp0_range,
            callsite_slot_range=(data_base, data_base + data_size) if data_base else (0, 0),
            stub_scan_range=stub_scan,
            text_helper_scan_range=text_scan,
            text_helper_va_limit=text_limit,
            text_helper_target_range=vmp0_range,
        )
        return layout, executors
    finally:
        pe.close()


def _detect_sekai_vtbl_base(
    data_bytes: bytes,
    data_base: int,
    stub_base: int,
    num_slots: int = 232,
) -> int:
    # sekai_vtbl[i] = stub_ptr(i) ^ (A * (i + 1) + B) for i in 4..231
    if len(data_bytes) < num_slots * 8:
        return 0
    best_base = 0
    max_off = len(data_bytes) - (num_slots - 4) * 8
    for off in range(0, max_off + 1, 8):
        # Quick reject on zero entries
        s0 = struct.unpack_from("<Q", data_bytes, off)[0]
        s1 = struct.unpack_from("<Q", data_bytes, off + 8)[0]
        s2 = struct.unpack_from("<Q", data_bytes, off + 16)[0]
        if s0 == 0 or s1 == 0 or s2 == 0:
            continue
        k4 = s0 ^ (stub_base + 4 * 16)
        k5 = s1 ^ (stub_base + 5 * 16)
        delta = (k5 - k4) & MASK64
        if delta == 0:
            continue
        k6 = s2 ^ (stub_base + 6 * 16)
        if ((k6 - k5) & MASK64) != delta:
            continue
        # Verify 24 consecutive slots
        ok = True
        prev = k6
        for i in range(7, 28):
            si = struct.unpack_from("<Q", data_bytes, off + (i - 4) * 8)[0]
            if si == 0:
                ok = False
                break
            ki = si ^ (stub_base + i * 16)
            if ((ki - prev) & MASK64) != delta:
                ok = False
                break
            prev = ki
        if ok:
            best_base = data_base + off - 4 * 8
            break
    return best_base

