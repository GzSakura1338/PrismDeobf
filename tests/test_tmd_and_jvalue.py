from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from keystone import KS_ARCH_X86, KS_MODE_64, Ks
import pefile

from prismdeobf.analysis import AnalysisCacheImpl
from prismdeobf.api import (
    ExecutionTrace,
    FunctionUnit,
    HostMode,
    JniBinding,
    MemProt,
    PassConfig,
    StopReason,
)
from prismdeobf.api.emu import ExecBudget
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.cli.dsl import build_default_registry
from prismdeobf.runtime import UnicornCpuBackend
from prismdeobf.emitters import JvmLiftBundleEmitter
from prismdeobf.engine import NativeSessionImpl, PeBinaryImage
from prismdeobf.runtime import JniHostAbi
from prismdeobf.ir import IrTransactionManagerImpl
from prismdeobf.runtime.os import Win64PeOsEnv
from prismdeobf.tmd import (
    DirectedScriptGenerator,
    JValueNormalizer,
    JValueStackifier,
    MiniJvmReplayVerifier,
    NativeObfJValueLifter,
    SiteMockController,
    SymExprLifter,
    TMD_CACHE_MAP_KEY,
    TMD_OPAQUE_KEY,
    TMD_UNPACK_KEY,
    TmdCleanPeEmitter,
    TmdJniPhaseDriver,
    TmdOpaqueFoldPass,
    TmdUnpackPass,
    build_x64_cfg,
    classify_helpers,
    detect_frame,
    fold_jvm_peephole,
    infer_opaque_table,
)


def _asm(src: str, addr: int = 0) -> bytes:
    ks = Ks(KS_ARCH_X86, KS_MODE_64)
    raw, _ = ks.asm(src, addr=addr)
    return bytes(raw)


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _build_synthetic_tmd_pe64(
    *,
    image_base: int = 0x180000000,
    xor_key: int = 0x5A,
) -> tuple[bytes, int, int, int]:
    """构造带 .text（初始加密）、.rdata（含 IAT 槽）、.pdata 与 .themida（解密并跳 OEP）的合成 PE64 DLL。"""
    text_rva = 0x1000
    rdata_rva = 0x2000
    pdata_rva = 0x3000
    themida_rva = 0x4000
    size_of_image = 0x5000
    header_size = 0x400

    # .text：真实函数 mov eax, 42; ret（6 字节）
    plain_text = _asm("mov eax, 42; ret", image_base + text_rva)
    enc_text = bytes(b ^ xor_key for b in plain_text).ljust(0x200, b"\x00")

    # .rdata：IMAGE_IMPORT_DESCRIPTOR + INT + IAT + DLL name + Hint/Name
    # +0x00: import descriptor (20B) + null terminator (20B)
    # +0x40: INT (16B), +0x50: IAT (16B)
    # +0x60: "kernel32.dll\0", +0x80: Hint(0) + "IsDebuggerPresent\0"
    int_rva = rdata_rva + 0x40
    iat_rva = rdata_rva + 0x50
    dll_rva = rdata_rva + 0x60
    hn_rva = rdata_rva + 0x80
    rdata = bytearray(0x200)
    struct.pack_into("<IIIII", rdata, 0x00, int_rva, 0, 0, dll_rva, iat_rva)
    struct.pack_into("<Q", rdata, 0x40, hn_rva)
    struct.pack_into("<Q", rdata, 0x50, hn_rva)
    dll_b = b"kernel32.dll\x00"
    rdata[0x60:0x60 + len(dll_b)] = dll_b
    hn_b = b"\x00\x00IsDebuggerPresent\x00"
    rdata[0x80:0x80 + len(hn_b)] = hn_b

    # .pdata：1 条 RUNTIME_FUNCTION 指向 .text
    pdata = struct.pack("<III", text_rva, text_rva + len(plain_text), rdata_rva + 0x100).ljust(0x200, b"\x00")

    # .themida：入口函数将 .text 前 len(plain_text) 字节 XOR 解密并跳转到 .text OEP
    themida_va = image_base + themida_rva
    oep_va = image_base + text_rva
    stub_src = f"""
        lea rsi, [rip + 0]
        mov rdi, {oep_va}
        mov ecx, {len(plain_text)}
    L_DEC:
        xor byte ptr [rdi], {xor_key}
        inc rdi
        dec ecx
        jnz L_DEC
        mov rax, {oep_va}
        jmp rax
    """
    themida_code = _asm(stub_src, themida_va).ljust(0x200, b"\x90")

    out = bytearray(header_size + 0x800)
    out[0:2] = b"MZ"
    e_lfanew = 0x80
    struct.pack_into("<I", out, 0x3C, e_lfanew)
    out[e_lfanew:e_lfanew + 4] = b"PE\x00\x00"
    # FILE_HEADER
    struct.pack_into("<HHIIIHH", out, e_lfanew + 4, 0x8664, 4, 0, 0, 0, 0xF0, 0x2022)
    opt = e_lfanew + 24
    # OPTIONAL_HEADER PE32+
    struct.pack_into("<H", out, opt + 0, 0x20B)
    struct.pack_into("<I", out, opt + 16, themida_rva)  # AddressOfEntryPoint
    struct.pack_into("<Q", out, opt + 24, image_base)   # ImageBase
    struct.pack_into("<I", out, opt + 32, 0x1000)       # SectionAlignment
    struct.pack_into("<I", out, opt + 36, 0x200)        # FileAlignment
    struct.pack_into("<I", out, opt + 56, size_of_image)
    struct.pack_into("<I", out, opt + 60, header_size)
    struct.pack_into("<H", out, opt + 70, 0x0040)       # DYNAMIC_BASE（待重建清除）
    struct.pack_into("<I", out, opt + 108, 16)          # NumberOfRvaAndSizes
    dd = opt + 112
    struct.pack_into("<II", out, dd + 1 * 8, rdata_rva, 40)   # Import Directory
    struct.pack_into("<II", out, dd + 3 * 8, pdata_rva, 12)   # Exception Directory

    sec_off = opt + 0xF0
    secs = [
        (b".text\x00\x00\x00", len(plain_text), text_rva, 0x200, 0x400, 0xE0000020, enc_text),
        (b".rdata\x00\x00", 0x200, rdata_rva, 0x200, 0x600, 0x40000040, bytes(rdata)),
        (b".pdata\x00\x00", 12, pdata_rva, 0x200, 0x800, 0x40000040, pdata),
        (b".themida", 0x200, themida_rva, 0x200, 0xA00, 0x60000020, themida_code),
    ]
    for idx, (nm, vs, va, rsz, rptr, ch, blob) in enumerate(secs):
        struct.pack_into("<8sIIIIIIHHI", out, sec_off + idx * 40, nm, vs, va, rsz, rptr, 0, 0, 0, 0, ch)
        out[rptr:rptr + rsz] = blob

    return bytes(out), text_rva, iat_rva, len(plain_text)


def _new_x64_session(image=None):
    arch = X86_64ArchSpec()
    emu = UnicornCpuBackend().create_emulator(arch)
    os_env = Win64PeOsEnv(probe_host_ntdll=False)
    os_env.initialize(emu, image)
    if image is None:
        from prismdeobf.engine import RawBinaryImage
        image = RawBinaryImage(b"\xC3", image_base=0x180001000, arch_kind="x86_64")
    session = NativeSessionImpl(image, emu, arch, AnalysisCacheImpl(), IrTransactionManagerImpl())
    return session, emu, os_env


class TestTmdAndJValue(unittest.TestCase):
    def test_peb_ldr_export_walk_xgetbv_syscall_and_veh_raise_exception(self) -> None:
        session, emu, os_env = _new_x64_session()
        code_va = 0x180010000
        emu.memory.map(code_va, 0x2000, MemProt.RWX, label="test_code")

        k32_base = os_env.module_base("kernel32.dll")
        assert k32_base is not None
        exp_raise = os_env.lookup_export("kernel32.dll", "RaiseException")
        exp_isdbg = os_env.lookup_export("kernel32.dll", "IsDebuggerPresent")
        exp_addveh = os_env.lookup_export("kernel32.dll", "AddVectoredExceptionHandler")
        assert exp_raise and exp_isdbg and exp_addveh

        # 验证真实 PEB.Ldr 链表中可以遍历找到 kernel32.dll，并能解析其 PE32+ 导出表
        peb_va = emu.memory.read_u64(0x000000C990000000 + 0x60)
        ldr_va = emu.memory.read_u64(peb_va + 0x18)
        head = ldr_va + 0x10
        cur = emu.memory.read_u64(head)
        found_k32 = 0
        for _ in range(32):
            if cur == head or cur == 0:
                break
            dll_base = emu.memory.read_u64(cur + 0x30)
            name_len = emu.memory.read_u16(cur + 0x58)
            name_buf = emu.memory.read_u64(cur + 0x60)
            bname = emu.memory.read(name_buf, name_len).decode("utf-16le").lower()
            if bname == "kernel32.dll":
                found_k32 = dll_base
                break
            cur = emu.memory.read_u64(cur)
        self.assertEqual(found_k32, k32_base)

        # 解析内存中的 kernel32.dll PE32+ 导出目录
        e_lfanew = emu.memory.read_u32(found_k32 + 0x3C)
        exp_rva = emu.memory.read_u32(found_k32 + e_lfanew + 24 + 112)
        exp_va = found_k32 + exp_rva
        num_names = emu.memory.read_u32(exp_va + 24)
        funcs_va = found_k32 + emu.memory.read_u32(exp_va + 28)
        names_va = found_k32 + emu.memory.read_u32(exp_va + 32)
        ords_va = found_k32 + emu.memory.read_u32(exp_va + 36)
        resolved: dict[str, int] = {}
        for i in range(num_names):
            n_rva = emu.memory.read_u32(names_va + i * 4)
            s = emu.memory.read_cstr(found_k32 + n_rva)
            ord_idx = emu.memory.read_u16(ords_va + i * 2)
            fn_rva = emu.memory.read_u32(funcs_va + ord_idx * 4)
            resolved[s] = found_k32 + fn_rva
        self.assertEqual(resolved["RaiseException"], exp_raise)
        self.assertEqual(resolved["IsDebuggerPresent"], exp_isdbg)

        # 构造测试代码：xgetbv + direct syscall 0x19 + AddVectoredExceptionHandler + RaiseException -> VEH 改 RIP
        resume_va = code_va + 0x300
        veh_va = code_va + 0x400
        veh_code = _asm(f"""
            mov rdx, qword ptr [rcx + 8]
            mov rax, {resume_va}
            mov qword ptr [rdx + 0xF8], rax
            mov qword ptr [rdx + 0x78], 0x1337
            mov eax, 0xFFFFFFFF
            ret
        """, veh_va)
        resume_code = _asm("ret", resume_va)
        buf_va = code_va + 0x600
        main_code = _asm(f"""
            sub rsp, 0x38
            xor ecx, ecx
            xgetbv
            cmp eax, 7
            jne L_ERR1
            test edx, edx
            jne L_ERR1
            mov eax, 0x19
            mov rcx, -1
            mov edx, 31
            mov r8, {buf_va}
            mov r9d, 4
            mov qword ptr [rsp + 0x20], 0
            syscall
            test eax, eax
            jne L_ERR2
            cmp dword ptr [r8], 1
            jne L_ERR2
            mov rcx, 1
            mov rdx, {veh_va}
            mov rax, {exp_addveh}
            call rax
            mov ecx, 0xE0001234
            xor edx, edx
            xor r8d, r8d
            xor r9d, r9d
            mov rax, {exp_raise}
            call rax
            mov eax, 0xDEAD
            add rsp, 0x38
            ret
        L_ERR1:
            mov eax, 0xE1
            add rsp, 0x38
            ret
        L_ERR2:
            mov eax, 0xE2
            add rsp, 0x38
            ret
        """, code_va)
        # VEH 恢复时直接回到 resume_va（含原始 rsp，因此在 veh 里还原 rsp 更稳，直接设测试返回）
        # 更简洁：将 resume 放到 main 的 add rsp, 0x38; ret 处
        add_rsp_off = main_code.index(b"\xB8\xAD\xDE\x00\x00") + 5
        resume_va_actual = code_va + add_rsp_off
        veh_code = _asm(f"""
            mov rdx, qword ptr [rcx + 8]
            mov rax, {resume_va_actual}
            mov qword ptr [rdx + 0xF8], rax
            mov qword ptr [rdx + 0x78], 0x1337
            mov eax, 0xFFFFFFFF
            ret
        """, veh_va)
        emu.memory.write(code_va, main_code)
        emu.memory.write(veh_va, veh_code)
        emu.memory.write(resume_va, resume_code)

        res = emu.call(code_va, (), budget=ExecBudget(max_instructions=200_000, max_wall_seconds=5.0))
        self.assertEqual(res.reason, StopReason.RETURNED)
        self.assertEqual(res.return_value, 0x1337)

    def test_tmd_unpack_oep_iat_map_and_clean_pe_rebuild(self) -> None:
        raw_pe, text_rva, iat_rva, plain_len = _build_synthetic_tmd_pe64()
        with tempfile.TemporaryDirectory() as td:
            pe_path = Path(td) / "packed.dll"
            pe_path.write_bytes(raw_pe)
            image = PeBinaryImage.from_path(pe_path)
            session, emu, os_env = _new_x64_session(image)

            # 校验自动 IAT 绑定已生效
            bound_va = emu.memory.read_u64(image.image_base + iat_rva)
            self.assertEqual(os_env.stub_target_for_addr(bound_va), ("kernel32.dll", "IsDebuggerPresent"))

            unpack_pass = TmdUnpackPass(PassConfig({"require_write_before_exec": True}))
            res = unpack_pass.execute(session)
            self.assertTrue(res.succeeded)
            rep = session.get_ext(TMD_UNPACK_KEY)
            self.assertIsNotNone(rep)
            assert rep is not None
            self.assertEqual(rep.oep_rva, text_rva)
            self.assertIn(image.image_base + iat_rva, rep.iat_map)
            self.assertEqual(rep.iat_map[image.image_base + iat_rva], ("kernel32.dll", "IsDebuggerPresent"))
            self.assertIsNotNone(session.get_snapshot("tmd_oep"))

            out_dir = Path(td) / "out"
            art = TmdCleanPeEmitter().emit(session, session.functions(), out_dir)
            self.assertTrue((out_dir / "unpacked_clean.dll").is_file())
            self.assertTrue((out_dir / "iat_map.tsv").is_file())
            self.assertTrue((out_dir / "emu.json").is_file())

            pe = pefile.PE(str(out_dir / "unpacked_clean.dll"))
            try:
                sec_names = [s.Name.rstrip(b"\x00").decode("ascii") for s in pe.sections]
                self.assertNotIn(".themida", sec_names)
                self.assertIn(".pdatax", sec_names)
                self.assertEqual(pe.OPTIONAL_HEADER.AddressOfEntryPoint, text_rva)
                self.assertEqual(pe.OPTIONAL_HEADER.DllCharacteristics & 0x0040, 0)
                dec_bytes = pe.get_data(text_rva, plain_len)
                self.assertEqual(dec_bytes, _asm("mov eax, 42; ret", image.image_base + text_rva))
            finally:
                pe.close()

            emu_meta = json.loads((out_dir / "emu.json").read_text(encoding="utf-8"))
            self.assertEqual(emu_meta["pdatax_count"], 1)
            self.assertGreaterEqual(len(art.files), 3)

    def test_opaque_table_infer_and_fold(self) -> None:
        from prismdeobf.engine import RawBinaryImage
        code_va = 0x180001000
        data_va = 0x180002000
        cell_va = data_va + 0x00
        ptr1_va = data_va + 0x20
        table_va = data_va + 0x100
        tbl = bytes([(i * 37 + 13) & 0xFF for i in range(256)])
        idx_a, idx_b = 5, 19

        # 两条 3 级指针追逐链 + xor imm8 统计证据（预期 xor 结果为 0）
        src = f"""
            mov r10, qword ptr [rip + {cell_va} - ($ + 7)]
        """
        # 用固定偏移计算避免 Keystone 表达式限制
        code = bytearray()
        def _emit_chain(cur_va: int, idx: int, dst: str) -> bytes:
            # mov r10, [rip + disp] (7 bytes)
            disp = cell_va - (cur_va + 7)
            b0 = b"\x4C\x8B\x15" + struct.pack("<i", disp)
            # mov r10, [r10]; mov r10, [r10]; movzx dst, byte ptr [r10 + idx]
            b1 = _asm(f"mov r10, qword ptr [r10]; mov r10, qword ptr [r10]; movzx {dst}, byte ptr [r10 + {idx}]")
            return b0 + b1

        code.extend(_emit_chain(code_va, idx_a, "eax"))
        code.extend(_asm(f"xor eax, {tbl[idx_a]}; mov r8d, eax"))
        code.extend(_emit_chain(code_va + len(code), idx_b, "ecx"))
        code.extend(_asm(f"xor ecx, {tbl[idx_b]}; add r8d, ecx; mov eax, r8d; ret"))

        # 1) 静态统计推断（不依赖内存）
        stat = infer_opaque_table(bytes(code), code_va)
        self.assertEqual(stat.source, "statistical")
        self.assertEqual(stat.table_ptr_va, cell_va)
        self.assertEqual(stat.table[idx_a], tbl[idx_a])
        self.assertEqual(stat.table[idx_b], tbl[idx_b])
        self.assertAlmostEqual(stat.consistent_ratio, 1.0)

        # 2) 放入模拟器，先运行未折叠版本，再运行 TmdOpaqueFoldPass，验证行为完全一致且原地变为立即数
        image = RawBinaryImage(bytes(code), image_base=code_va, arch_kind="x86_64")
        session, emu, _ = _new_x64_session(image)
        emu.memory.map(code_va, 0x1000, MemProt.RWX, label="opaque_text")
        emu.memory.write(code_va, bytes(code))
        emu.memory.map(data_va, 0x1000, MemProt.RW, label="opaque_data")
        emu.memory.write_u64(cell_va, ptr1_va)
        emu.memory.write_u64(ptr1_va, table_va)
        emu.memory.write(table_va, tbl)
        # 构造伪 .text 节图像供 Pass 使用
        class _WrapImg:
            format_name = "raw"
            arch_kind = "x86_64"
            image_base = code_va
            entry_point = code_va
            size_of_image = 0x1000
            raw_bytes = bytes(code)
            def sections(self):
                from prismdeobf.api import SectionInfo
                return (SectionInfo(".text", code_va, len(code), 0, len(code), 0xE0000020, True, True, True),)
            def section(self, name: str):
                return self.sections()[0] if name == ".text" else None
            def section_containing(self, va: int):
                return self.sections()[0] if code_va <= va < code_va + len(code) else None
            def exports(self): return ()
            def imports(self): return ()
            def runtime_functions(self): return ()
            def tls_callbacks(self): return ()
            def read_va(self, va, sz): return bytes(code)[va - code_va:va - code_va + sz]

        session.image = _WrapImg()  # type: ignore[assignment]
        before = emu.call(code_va, ())
        self.assertEqual(before.return_value, 0)

        p = TmdOpaqueFoldPass(PassConfig({"code_section": ".text"}))
        pr = p.execute(session)
        self.assertTrue(pr.succeeded)
        self.assertEqual(pr.changes, 2)
        rep = session.get_ext(TMD_OPAQUE_KEY)
        assert rep is not None
        self.assertEqual(rep.patched_sites, 2)
        self.assertEqual(rep.source, "memory")

        after = emu.call(code_va, ())
        self.assertEqual(after.return_value, before.return_value)

    def test_jni_phase_driver_cache_scan_site_mock_inject_and_directed(self) -> None:
        session, emu, _ = _new_x64_session()
        jni = JniHostAbi()
        jni.install(emu, HostMode.CONCRETE)

        base = 0x180020000
        data_va = 0x180022000
        emu.memory.map(base, 0x2000, MemProt.RWX, label="jni_code")
        emu.memory.map(data_va, 0x1000, MemProt.RW, label="jni_data")

        cls_str = data_va + 0x00
        mname_str = data_va + 0x20
        msig_str = data_va + 0x40
        cache_cls = data_va + 0x100
        cache_mid = data_va + 0x108
        reg_tab = data_va + 0x120
        probe_va = base + 0x400
        clinit_va = base + 0x200
        onload_va = base + 0x000

        emu.memory.write_cstr(cls_str, "com/demo/Auth")
        emu.memory.write_cstr(mname_str, "probe")
        emu.memory.write_cstr(msig_str, "()I")
        # JNINativeMethod { name, sig, fnPtr }
        emu.memory.write_u64(reg_tab + 0, mname_str)
        emu.memory.write_u64(reg_tab + 8, msig_str)
        emu.memory.write_u64(reg_tab + 16, probe_va)

        off_find = jni.vtable_offset("FindClass")
        off_reg = jni.vtable_offset("RegisterNatives")
        off_getmid = jni.vtable_offset("GetStaticMethodID")
        off_call = jni.vtable_offset("CallStaticIntMethod")
        off_exchk = jni.vtable_offset("ExceptionCheck")
        off_exclr = jni.vtable_offset("ExceptionClear")

        onload_code = _asm(f"""
            sub rsp, 0x38
            mov rax, qword ptr [rcx]
            lea rdx, [rsp + 0x20]
            mov r8d, 0x00010008
            call qword ptr [rax + 0x30]
            mov rcx, qword ptr [rsp + 0x20]
            mov rax, qword ptr [rcx]
            mov rdx, {cls_str}
            call qword ptr [rax + {off_find}]
            mov rdx, rax
            mov rcx, qword ptr [rsp + 0x20]
            mov rax, qword ptr [rcx]
            mov r8, {reg_tab}
            mov r9d, 1
            call qword ptr [rax + {off_reg}]
            mov eax, 0x00010008
            add rsp, 0x38
            ret
        """, onload_va)
        clinit_code = _asm(f"""
            sub rsp, 0x28
            mov rbx, rcx
            mov rax, qword ptr [rbx]
            mov rdx, {cls_str}
            call qword ptr [rax + {off_find}]
            mov rdx, {cache_cls}
            mov qword ptr [rdx], rax
            mov rdx, rax
            mov rcx, rbx
            mov rax, qword ptr [rbx]
            mov r8, {mname_str}
            mov r9, {msig_str}
            call qword ptr [rax + {off_getmid}]
            mov rdx, {cache_mid}
            mov qword ptr [rdx], rax
            add rsp, 0x28
            ret
        """, clinit_va)
        probe_code = _asm(f"""
            sub rsp, 0x28
            mov rbx, rcx
            mov rax, qword ptr [rbx]
            mov rdx, qword ptr [{cache_cls}]
            mov r8, qword ptr [{cache_mid}]
            call qword ptr [rax + {off_call}]
            mov esi, eax
            mov rcx, rbx
            mov rax, qword ptr [rbx]
            call qword ptr [rax + {off_exchk}]
            test eax, eax
            jne L_EXC
            cmp esi, 77
            je L_VIP
            mov eax, 10
            add rsp, 0x28
            ret
        L_EXC:
            mov rcx, rbx
            mov rax, qword ptr [rbx]
            call qword ptr [rax + {off_exclr}]
            mov eax, -42
            add rsp, 0x28
            ret
        L_VIP:
            mov eax, 999
            add rsp, 0x28
            ret
        """, probe_va)
        # 修正 probe_code：让定向脚本直接匹配 cmp eax, 77 形式（CallStaticIntMethod 后紧接 cmp eax, 77）
        probe_code = _asm(f"""
            sub rsp, 0x28
            mov rbx, rcx
            mov rax, qword ptr [rbx]
            mov rdx, {cache_cls}
            mov rdx, qword ptr [rdx]
            mov r8, {cache_mid}
            mov r8, qword ptr [r8]
            call qword ptr [rax + {off_call}]
            cmp eax, 77
            je L_VIP
            mov rcx, rbx
            mov rax, qword ptr [rbx]
            call qword ptr [rax + {off_exchk}]
            test eax, eax
            jne L_EXC
            mov eax, 10
            add rsp, 0x28
            ret
        L_EXC:
            mov rcx, rbx
            mov rax, qword ptr [rbx]
            call qword ptr [rax + {off_exclr}]
            mov eax, -42
            add rsp, 0x28
            ret
        L_VIP:
            mov eax, 999
            add rsp, 0x28
            ret
        """, probe_va)

        emu.memory.write(onload_va, onload_code)
        emu.memory.write(clinit_va, clinit_code)
        emu.memory.write(probe_va, probe_code)

        driver = TmdJniPhaseDriver()
        self.assertEqual(driver.run_jni_onload(session, onload_va), 0x00010008)
        self.assertEqual(len(jni.discovered_bindings()), 1)
        cache_map = driver.run_clinit_and_scan_cache(session, [clinit_va], data_ranges=[(data_va, data_va + 0x200)])
        self.assertIn(cache_cls, cache_map)
        self.assertIn(cache_mid, cache_map)
        self.assertEqual(cache_map[cache_cls]["owner"], "com/demo/Auth")
        self.assertEqual(cache_map[cache_mid]["name"], "probe")

        fn = session.find_function(probe_va)
        assert fn is not None
        session.save_snapshot("post_init")

        # 基线返回 10
        base_res = driver.run_native_probe(session, fn, (), snapshot_name="post_init")
        self.assertEqual(base_res.trace.return_value, 10)

        # 异常注入扫描覆盖 L_EXC (-42)
        sweep = driver.run_exception_sweep(session, fn, (), snapshot_name="post_init", max_calls=4)
        self.assertTrue(any(s["return_value"] == -42 for s in sweep["sweeps"]))

        # 定向脚本自动求解 cmp eax, 77; je L_VIP 并覆盖 999 分支
        explorer = DirectedScriptGenerator().explore(session, fn, (), snapshot_name="post_init", max_rounds=3)
        self.assertTrue(any(p.trace.return_value == 999 for p in explorer.probes))
        self.assertGreater(len(explorer.covered_addrs), len(base_res.visited_addrs))

    def test_jvalue_sym_normalize_stackify_peephole_replay_and_java_bridge_e2e(self) -> None:
        session, emu, _ = _new_x64_session()
        jni = JniHostAbi()
        jni.install(emu, HostMode.CONCRETE)

        code_va = 0x180030000
        emu.memory.map(code_va, 0x2000, MemProt.RWX, label="jval_code")
        helper_call_va = code_va + 0x300
        helper_exchk_va = code_va + 0x340
        helper_plumb_va = code_va + 0x380
        cache_mid = code_va + 0x800
        fn_va = code_va + 0x000

        off_call = jni.vtable_offset("CallStaticIntMethodA")
        off_exchk = jni.vtable_offset("ExceptionCheck")
        off_del = jni.vtable_offset("DeleteLocalRef")

        emu.memory.write(helper_call_va, _asm(f"mov rax, qword ptr [rcx]; jmp qword ptr [rax + {off_call}]", helper_call_va))
        emu.memory.write(helper_exchk_va, _asm(f"mov rax, qword ptr [rcx]; jmp qword ptr [rax + {off_exchk}]", helper_exchk_va))
        emu.memory.write(helper_plumb_va, _asm(f"mov rax, qword ptr [rcx]; jmp qword ptr [rax + {off_del}]", helper_plumb_va))

        # native-obfuscator 风格：sub rsp + jvalue 零初始化 + helper 调用 parseInt + excheck + handler + plumb
        fn_code = _asm(f"""
            sub rsp, 0x68
            mov qword ptr [rsp + 0x20], 0
            mov qword ptr [rsp + 0x28], 0
            mov qword ptr [rsp + 0x30], 0
            mov qword ptr [rsp + 0x38], 0
            mov r9, r8
            mov r8, {cache_mid}
            call {helper_call_va}
            mov esi, eax
            call {helper_exchk_va}
            test eax, eax
            jne L_CATCH
            call {helper_plumb_va}
            mov eax, esi
            add eax, 10
            add rsp, 0x68
            ret
        L_CATCH:
            mov eax, -1
            add rsp, 0x68
            ret
        """, fn_va)
        emu.memory.write(fn_va, fn_code)

        # 验证 helper 自动分类
        hmap = classify_helpers(lambda va, sz: emu.memory.read(va, sz), [helper_call_va, helper_exchk_va, helper_plumb_va])
        self.assertEqual(hmap[helper_call_va].kind, "jni_wrapper")
        self.assertEqual(hmap[helper_call_va].jni_op, "CallStaticIntMethodA")
        self.assertEqual(hmap[helper_exchk_va].kind, "excheck")
        self.assertEqual(hmap[helper_plumb_va].kind, "plumb")

        # 注入缓存元信息 + 黄金 Trace，运行 NativeObfJValueLifter
        session.put_ext(TMD_CACHE_MAP_KEY, {
            cache_mid: {"kind": "method", "owner": "java/lang/Integer", "name": "parseInt", "desc": "(Ljava/lang/String;)I", "static": True}
        })
        fn = session.register_function(
            FunctionUnit(
                fn_va,
                "parsePlusTen",
                session.arch,
                binding=JniBinding(fn_va, "com/prism/tmd/Demo", "parsePlusTen", "(Ljava/lang/String;)I", True, "RegisterNatives"),
                metadata={"native_obf": True},
                golden_traces=[
                    ExecutionTrace(("32",), 42, None),
                    ExecutionTrace(("bad",), -1, None),
                ],
            )
        )

        # 也直接校验窥孔折叠保留 try-catch
        sample_blocks = [
            {"label": "b0", "insns": [{"op": "LDC_I", "value": 3}, {"op": "LDC_I", "value": 7}, {"op": "IADD"}, {"op": "GOTO", "target": "b1"}]},
            {"label": "b1", "insns": [{"op": "IRETURN"}]},
            {"label": "h0", "insns": [{"op": "POP"}, {"op": "LDC_I", "value": -1}, {"op": "IRETURN"}]},
        ]
        fb, ft, folds = fold_jvm_peephole(sample_blocks, [{"start": "b0", "end": "b1", "handler": "h0", "type": "java/lang/Exception"}])
        self.assertEqual(folds, 2)
        self.assertEqual(fb[0]["insns"], [{"op": "LDC_I", "value": 10}])
        self.assertEqual(len(ft), 1)

        # 运行默认注册表中的 tmd-jvalue-stackify 策略
        reg = build_default_registry()
        lifter = reg.lifters["tmd-jvalue-stackify"]
        self.assertGreaterEqual(lifter.score_suitability(session, fn), 0.9)
        outcome = lifter.lift(session, fn, {})
        self.assertTrue(outcome.succeeded, outcome.reason)
        self.assertIn("lifted_jvm", fn.metadata)
        lj = fn.metadata["lifted_jvm"]
        assert isinstance(lj, dict)
        # 校验包含 INVOKESTATIC parseInt 与 tryCatches
        all_insns = [ins for blk in lj["blocks"] for ins in blk["insns"]]  # type: ignore[index]
        self.assertTrue(any(i.get("op") == "INVOKESTATIC" and i.get("name") == "parseInt" for i in all_insns))
        self.assertGreaterEqual(len(lj["tryCatches"]), 1)  # type: ignore[arg-type]

        # 单独用 MiniJvmReplayVerifier 跑一条带清晰 try-catch + parseInt 的 JVM 块并在真实 JVM 中用 -Xverify:all 验证
        e2e_blocks = [
            {"label": "try_start", "insns": [
                {"op": "ALOAD", "var": 0},
                {"op": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "parseInt", "desc": "(Ljava/lang/String;)I"},
                {"op": "LDC_I", "value": 4},
                {"op": "LDC_I", "value": 6},
                {"op": "IADD"},
                {"op": "IADD"},
                {"op": "IRETURN"},
            ]},
            {"label": "try_end", "insns": [{"op": "ICONST_0"}, {"op": "IRETURN"}]},
            {"label": "catch_lbl", "insns": [{"op": "POP"}, {"op": "LDC_I", "value": -1}, {"op": "IRETURN"}]},
        ]
        e2e_tries = [{"start": "try_start", "end": "try_end", "handler": "catch_lbl", "type": "java/lang/NumberFormatException"}]
        eb, et, efolds = fold_jvm_peephole(e2e_blocks, e2e_tries)
        self.assertGreaterEqual(efolds, 1)
        mv = MiniJvmReplayVerifier()
        self.assertEqual(mv.execute(eb, et, ("32",), desc="(Ljava/lang/String;)I"), (42, None))
        self.assertEqual(mv.execute(eb, et, ("bad",), desc="(Ljava/lang/String;)I"), (-1, None))

        fn.metadata["lifted_jvm"] = {"strategy": "tmd-jvalue-stackify", "blocks": eb, "tryCatches": et}
        fn.ir_module = outcome.ir_function
        fn.lifted_strategy = "tmd-jvalue-stackify"
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "bundle"
            JvmLiftBundleEmitter().emit(session, [fn], out_dir)
            bundle_jsonl = out_dir / "lift_bundle.jsonl"
            text = bundle_jsonl.read_text(encoding="utf-8")
            self.assertIn("tryCatches", text)
            self.assertIn("NumberFormatException", text)

            # 若宿主机有 javac + OW2 ASM 9.10.1，则真实编译并 -Xverify:all 实跑对照
            m2 = Path.home() / ".m2" / "repository" / "org" / "ow2" / "asm"
            asm_jars = [
                m2 / mod / "9.10.1" / f"{mod}-9.10.1.jar"
                for mod in ("asm", "asm-tree", "asm-analysis", "asm-commons", "asm-util")
            ]
            if shutil.which("javac") and shutil.which("java") and all(p.is_file() for p in asm_jars):
                cp = ";".join(str(p) for p in asm_jars)
                bridge_src = Path(__file__).resolve().parent.parent / "bridge" / "io" / "prismdeobf" / "bridge"
                cls_dir = Path(td) / "bridge_classes"
                out_cls = Path(td) / "lifted_classes"
                cls_dir.mkdir()
                out_cls.mkdir()
                java_files = [str(p) for p in sorted(bridge_src.glob("*.java"))]
                subprocess.run(["javac", "-cp", cp, "-d", str(cls_dir), *java_files], check=True)
                run = subprocess.run(
                    ["java", "-Xverify:all", "-cp", f"{cls_dir};{cp}", "io.prismdeobf.bridge.DeobfuscatorMasterBridgeCli", "--bundle", str(bundle_jsonl), "--out-classes", str(out_cls), "--verify-exec"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertIn("BRIDGE_OK", run.stdout)
                self.assertIn("verifiedTraces=2", run.stdout)


if __name__ == "__main__":
    unittest.main()
