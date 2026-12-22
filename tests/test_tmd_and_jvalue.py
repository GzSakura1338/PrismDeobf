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

        # 回归测试：VEH 不修改 CONTEXT.Rip 直接返回 EXCEPTION_CONTINUE_EXECUTION 时，
        # 应精确回到 call RaiseException 返回地址，而非被 syscall 指令长度 (+2) 推入内嵌 0xCC 字节。
        _sess2, emu2, os_env2 = _new_x64_session()
        code2_va = 0x180020000
        emu2.memory.map(code2_va, 0x2000, MemProt.RWX, label="test_raise_rip")
        exp_raise2 = os_env2.lookup_export("kernel32.dll", "RaiseException")
        exp_addveh2 = os_env2.lookup_export("kernel32.dll", "AddVectoredExceptionHandler")
        assert exp_raise2 and exp_addveh2
        veh2_va = code2_va + 0x400
        veh2_code = _asm("mov eax, 0xFFFFFFFF; ret", veh2_va)
        main2_code = _asm(f"""
            sub rsp, 0x38
            mov rcx, 1
            mov rdx, {veh2_va}
            mov rax, {exp_addveh2}
            call rax
            mov ecx, 0xC000008E
            xor edx, edx
            xor r8d, r8d
            xor r9d, r9d
            mov rax, {exp_raise2}
            call rax
            mov eax, 0x1122CC33
            add rsp, 0x38
            ret
        """, code2_va)
        emu2.memory.write(code2_va, main2_code)
        emu2.memory.write(veh2_va, veh2_code)
        res2 = emu2.call(code2_va, (), budget=ExecBudget(max_instructions=200_000, max_wall_seconds=5.0))
        self.assertEqual(res2.reason, StopReason.RETURNED)
        self.assertEqual(res2.return_value, 0x1122CC33)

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

    def test_stackifier_amb_local_upgrades_and_reuse_safety(self) -> None:
        from prismdeobf.tmd.native_obf.normalize_core import Frame
        from prismdeobf.tmd.native_obf.stackify_core import Ident, Stackifier
        from prismdeobf.tmd.native_obf.sym_core import Block

        def _make_st(desc: str, static: bool = True) -> Stackifier:
            fr = Frame()
            fr.zmin = 0x10
            fr.zmax = 0x40
            fr.local0 = 0x20
            fr.ret_off = 0x08 if not desc.endswith(")V") else None
            method = {"cls": "com/demo/T", "name": "f", "desc": desc, "static": static, "rva": 0x1000}
            return Stackifier({}, 0x1000, fr, method, Ident({}), {})

        # 1) int 常量存入局部后再用于 FMUL 和 FRETURN，应联动升级 LDC/ISTORE/ILOAD
        b0 = Block(0x1000)
        b0.effects = [
            ("set", ("slot", 0x20, 32), ("t", ("c", 0x3F800000), 32)),
            ("set", ("slot", 0x40, 32), ("slot", 0x20, 32)),
            ("set", ("slot", 0x38, 32), ("c", 0x40000000)),
            ("set", ("slot", 0x40, 32), ("fop", "mul", 32, ("slot", 0x40, 32), ("slot", 0x38, 32))),
            ("set", ("slot", 0x08, 32), ("slot", 0x20, 32)),
        ]
        b0.term = ("ret", ("slot", 0x08, 32))
        st_f = _make_st("()F")
        st_f.blocks = {0x1000: b0}
        ops, errs = st_f.run()
        self.assertEqual(errs, [])
        self.assertEqual(ops[1][0], "LDC")
        self.assertEqual(ops[1][1], "float")
        self.assertAlmostEqual(ops[1][2], 1.0)
        self.assertEqual(ops[2], ["FSTORE", 0])
        self.assertEqual(ops[3], ["FLOAD", 0])
        self.assertIn(["FLOAD", 0], ops)
        self.assertIn(["FRETURN"], ops)

        # 2) long 常量 (Double.MAX_VALUE bits) 存入局部后与 double 做 DCMPG，应联动升级
        b1 = Block(0x1000)
        dmax_bits = 0x7FEFFFFFFFFFFFFF
        b1.effects = [
            ("set", ("slot", 0x20, 64), ("t", ("c", dmax_bits), 64)),
            ("set", ("slot", 0x40, 64), ("slot", 0x20, 64)),
            ("set", ("slot", 0x30, 64), ("c", 0x4000000000000000, "f64")),
            ("set", ("slot", 0x40, 32), ("fcmp3", "G", 64, ("slot", 0x40, 64), ("slot", 0x30, 64))),
            ("set", ("slot", 0x08, 32), ("slot", 0x40, 32)),
        ]
        b1.term = ("ret", ("slot", 0x08, 32))
        st_d = _make_st("()I")
        st_d.blocks = {0x1000: b1}
        ops_d, errs_d = st_d.run()
        self.assertEqual(errs_d, [])
        self.assertEqual(ops_d[1][1], "double")
        self.assertEqual(ops_d[2], ["DSTORE", 0])
        self.assertEqual(ops_d[3], ["DLOAD", 0])
        self.assertIn(["DCMPG"], ops_d)

        # 3) null(0) 宽化为 long 0 后再在 DCMPG 中升级为 double 0.0
        st_n = _make_st("()I")
        st_n.new_stack([])
        st_n.do_store(0, ("t", ("c", 0), 64), 64)
        st_n.push_load(0, 0, 64)
        st_n.widen_null(2)
        self.assertEqual(st_n.ops[0], ["LDC", "long", 0])
        self.assertEqual(st_n.ops[1], ["LSTORE", 0])
        self.assertEqual(st_n.ops[2], ["LLOAD", 0])
        st_n.patch(st_n.stk[-1], "D")
        self.assertEqual(st_n.ops[0], ["LDC", "double", 0.0])
        self.assertEqual(st_n.ops[1], ["DSTORE", 0])
        self.assertEqual(st_n.ops[2], ["DLOAD", 0])

        # 4) 不相交分支复用局部槽时，do_store 覆盖不得反向修改前一分支类型
        st_r = _make_st("()V")
        st_r.new_stack([])
        st_r.do_store(1, ("t", ("c", 0), 32), 32)
        self.assertEqual(st_r.ops[0][:2], ["LDC", "int"])
        self.assertEqual(st_r.ops[1], ["ISTORE", 1])
        st_r.push_load(0, 1, 32)
        st_r.pop1()
        st_r.stk.append(type(st_r.stk[0])("F") if st_r.stk else __import__("prismdeobf.tmd.native_obf.stackify_core", fromlist=["Entry"]).Entry("F"))
        st_r.do_store(1, ("slot", 0x40, 32), 32)
        self.assertEqual(st_r.ops[0][:2], ["LDC", "int"])
        self.assertEqual(st_r.ops[1], ["ISTORE", 1])
        self.assertEqual(st_r.ops[2], ["ILOAD", 1])
        self.assertEqual(st_r.ops[3], ["FSTORE", 1])

    def test_stackifier_narrowing_fx_pop_throw_and_dup2x1_widen(self) -> None:
        from prismdeobf.tmd.native_obf.normalize_core import Frame
        from prismdeobf.tmd.native_obf.stackify_core import Entry, Ident, Stackifier
        from prismdeobf.tmd.native_obf.sym_core import Block

        fr = Frame()
        fr.zmin = 0x10
        fr.zmax = 0x40
        fr.local0 = 0x20
        fr.ret_off = 0x08
        cache = {
            "100": {"kind": "mid", "cls": "com/demo/A", "name": "m", "sig": "(I)V", "static": True},
        }
        kinds = {0x900: ["jni", "Throw"], 0x901: ["jni", "CallStaticVoidMethodV"]}
        method = {"cls": "com/demo/A", "name": "f", "desc": "()V", "static": True, "rva": 0x1000}

        # 1) do_conv: J 窄化到 byte 需先 L2I 再 I2B
        st = Stackifier({}, 0x1000, fr, method, Ident(cache), kinds)
        st.new_stack([Entry("J")])
        st.do_conv(0, ("t", ("slot", 0x40, 64), 8))
        self.assertEqual(st.ops, [["L2I"], ["I2B"]])
        self.assertEqual(st.stk[0].t, "I")

        # 2) do_fx: J 转 I2D 需先 L2I 再 I2D
        st2 = Stackifier({}, 0x1000, fr, method, Ident(cache), kinds)
        st2.new_stack([Entry("J")])
        st2.do_fx(0, ("fx", "i2f", ("slot", 0x40, 64), 32, 64))
        self.assertEqual(st2.ops, [["L2I"], ["I2D"]])
        self.assertEqual(st2.stk[0].t, "D")

        # 3) pop_operands: 栈顶非 amb 的 J 传给 I 参数需先 L2I
        st3 = Stackifier({}, 0x1000, fr, method, Ident(cache), kinds)
        st3.new_stack([Entry("J")])
        st3.pop_operands(0, ["I"], [("slot", 0x40, 64)])
        self.assertEqual(st3.ops, [["L2I"]])
        self.assertEqual(st3.stk, [])

        # 4) j_Throw: 发射 ATHROW 后置 block_returned=True，抑制死出边但保留紧邻 exc
        b0 = Block(0x1000)
        b0.effects = [
            ("set", ("slot", 0x40, 64), ("c", 0)),
            ("call", 0x900, [("in", "rcx"), ("slot", 0x40, 64)], "r1"),
            ("exc", 0),
            ("set", ("slot", 0x40, 32), ("c", 123)),
        ]
        b0.term = ("jmp", 0x2000)
        b_dead = Block(0x2000)
        b_dead.effects = []
        b_dead.term = ("ret", None)
        b_h = Block(0x3000)
        b_h.effects = []
        b_h.term = ("ret", None)
        st4 = Stackifier({0x1000: b0, 0x2000: b_dead, 0x3000: b_h}, 0x1000, fr, method, Ident(cache), kinds)
        st4.dispatches = [[("java/lang/Throwable", 0x3000)]]
        ops4, errs4 = st4.run()
        self.assertEqual(errs4, [])
        self.assertIn(["ATHROW"], ops4)
        self.assertNotIn(["LDC", "int", 123], ops4)
        self.assertNotIn(["GOTO", 0x2000], ops4)
        self.assertEqual(len(st4.try_table), 1)
        self.assertEqual(st4.try_table[0][2], 0x3000)

        # 5) amb null 宽化识别 DUP2_X1（模拟 obj.a = obj.b = 0.0）
        fr5 = Frame()
        fr5.zmin = 0x08
        fr5.zmax = 0x40
        fr5.local0 = 0x08
        fr5.ret_off = None
        b5 = Block(0x1000)
        b5.effects = [
            ("set", ("slot", 0x40, 64), ("slot", 0x08, 64)),
            ("set", ("slot", 0x38, 64), ("slot", 0x08, 64)),
            ("set", ("slot", 0x30, 64), ("c", 0)),
            # 5 步 DUP2_X1: depth 4<-2, 5<-3, 3<-1, 2<-5, 1<-4
            ("set", ("slot", 0x20, 64), ("slot", 0x30, 64)),
            ("set", ("slot", 0x18, 64), ("slot", 0x28, 64)),
            ("set", ("slot", 0x28, 64), ("slot", 0x38, 64)),
            ("set", ("slot", 0x30, 64), ("slot", 0x18, 64)),
            ("set", ("slot", 0x38, 64), ("slot", 0x20, 64)),
        ]
        b5.term = ("ret", None)
        st5 = Stackifier({0x1000: b5}, 0x1000, fr5, {"cls": "com/demo/A", "name": "f", "desc": "(Ljava/lang/Object;)V", "static": True, "rva": 0x1000}, Ident({}), {})
        ops5, errs5 = st5.run()
        self.assertEqual(errs5, [])
        self.assertIn(["LDC", "long", 0], ops5)
        self.assertIn(["DUP2_X1"], ops5)
        # 第一次 patch 为 D 时，DUP2_X1 共享的 amb 条目同步升级
        st5.patch(st5.stk[-1], "D")
        self.assertIn(["LDC", "double", 0.0], ops5)
        self.assertEqual(st5.stk[-1].t, "D")
        self.assertEqual(st5.stk[-3].t, "D")

    def test_native_obf_helpers_and_normalizer_extensions(self) -> None:
        from prismdeobf.tmd.native_obf.helpers import NativeImageView, classify_helpers_structural
        from prismdeobf.tmd.native_obf.normalize_core import Normalizer, detect_frame
        from prismdeobf.tmd.native_obf.sym_core import Block

        jni = JniHostAbi()
        off_del_g = jni.vtable_offset("DeleteGlobalRef")
        blobs: dict[int, bytes] = {}
        funcs: dict[int, int] = {}

        def _put(rva: int, code: bytes) -> None:
            blobs[rva] = code
            funcs[rva] = rva + len(code)

        # DeleteGlobalRef -> plumb
        _put(0x1000, _asm(f"mov rax, qword ptr [rcx]; jmp qword ptr [rax + {off_del_g}]", 0x1000))
        # deref helper: 栈槽保存 rcx 后解引用返回（避开 <= 8 字节 stackcheck 判定）
        _put(0x1100, _asm("mov qword ptr [rbp + 0x10], rcx; mov rax, qword ptr [rbp + 0x10]; mov rax, qword ptr [rax]; ret", 0x1100))
        # CurrentTimeMillis: wrapper 调用含 idiv + 0x3e8 的子函数
        _put(0x1200, _asm("call 0x1240; ret", 0x1200))
        _put(0x1240, _asm("mov eax, 0x3e8; mov rcx, rax; cqo; idiv rcx; ret", 0x1240))
        # DRem (fmod): 无 callee, 120..600 字节, 含 ucomisd 与 0x7ff 常量
        drem_core = _asm("ucomisd xmm0, xmm1; mov rax, 0x7ff0000000000000; ret", 0x1300)
        _put(0x1300, drem_core + b"\x90" * (140 - len(drem_core)))

        def _reader(rva: int, sz: int) -> bytes:
            for base, data in blobs.items():
                if base <= rva < base + len(data):
                    return data[rva - base:rva - base + sz]
            return b"\x00" * sz

        img = NativeImageView(_reader, funcs)
        kinds = classify_helpers_structural(img, [0x1000, 0x1100, 0x1200, 0x1300])
        self.assertEqual(kinds[0x1000], ["plumb"])
        self.assertEqual(kinds[0x1100], ["deref"])
        self.assertEqual(kinds[0x1200], ["jni", "CurrentTimeMillis"])
        self.assertEqual(kinds[0x1300], ["jni", "DRem"])

        # detect_frame: 支持 < 0x20 清零段、.rdata 全零 64 位常量与 xmm0 返回槽
        class _DummyLifter:
            rodata_ranges = ((0x5000, 0x5100),)
            @staticmethod
            def static_reader(addr: int, n: int) -> int:
                return 0 if addr == 0x5010 else 1

        bf = Block(0x2000)
        bf.effects = [
            ("set", ("slot", 0x18, 64), ("glob", 0x5010, 64)),
            ("set", ("slot", 0x10, 64), ("c", 0)),
        ]
        bf.term = ("ret", ("c", 0), ("slot", 0x08, 64))
        fr = detect_frame({0x2000: bf}, 0x2000, 0, False, lifter=_DummyLifter())
        self.assertEqual(fr.ret_off, 0x08)
        self.assertEqual((fr.zmin, fr.zmax), (0x10, 0x18))

        # fold_long_compares
        b0, beq, bne, bm = Block(0x10), Block(0x20), Block(0x30), Block(0x40)
        lhs, rhs, tmp, dst = ("slot", 0x40, 64), ("slot", 0x30, 64), ("slot", 0x08, 32), ("slot", 0x40, 32)
        b0.term = ("br", ("cond", "e", ("cmp", 64, lhs, rhs)), 0x20, 0x30)
        beq.effects = [("set", tmp, ("c", 0))]
        beq.term = ("jmp", 0x40)
        bne.effects = [("set", tmp, ("sel", ("cond", "g", ("cmp", 64, lhs, rhs)), ("c", 1), ("c", -1)))]
        bne.term = ("jmp", 0x40)
        bm.effects = [("set", dst, tmp)]
        bm.term = ("ret", None)
        norm = Normalizer(_DummyLifter(), {0x10: b0, 0x20: beq, 0x30: bne, 0x40: bm}, 0x10, {}, fr)
        norm.fold_long_compares()
        self.assertEqual(b0.effects[-1], ("set", dst, ("lcmp", lhs, rhs)))
        self.assertEqual(b0.term, ("jmp", 0x40))

        # fold_idiv_guards
        g0, g1, g2, g3 = Block(0x100), Block(0x110), Block(0x120), Block(0x130)
        a_s, b_s = ("slot", 0x40, 32), ("slot", 0x38, 32)
        g0.term = ("br", ("cond", "ne", ("cmp", 32, b_s, ("c", -1))), 0x120, 0x110)
        g1.term = ("br", ("cond", "ne", ("cmp", 32, a_s, ("c", 0x80000000))), 0x120, 0x130)
        g2.effects = [("set", a_s, ("op", "sdiv", 32, a_s, b_s))]
        g2.term = ("jmp", 0x130)
        g3.term = ("ret", None)
        norm_div = Normalizer(_DummyLifter(), {0x100: g0, 0x110: g1, 0x120: g2, 0x130: g3}, 0x100, {}, fr)
        norm_div.fold_idiv_guards()
        self.assertEqual(g0.term, ("jmp", 0x120))

        # 32 位 switch_key（add32/sub32）
        sw_expr = ("op", "sub", 32, ("slot", 0x40, 32), ("c", 5))
        sw_b = Block(0x200)
        sw_b.term = ("ret", None)
        norm_sw = Normalizer(_DummyLifter(), {0x200: sw_b}, 0x200, {}, fr)
        self.assertEqual(norm_sw.switch_key(sw_expr), (5, ("slot", 0x40, 32)))
        self.assertEqual(norm_sw.switch_key(("op", "add", 32, ("slot", 0x40, 32), ("c", -3))), (3, ("slot", 0x40, 32)))

    def test_win64_srwlock_and_crt_exit_handlers(self) -> None:
        from prismdeobf.runtime.os import Win64PeOsEnv
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        for mod in ("kernel32.dll", "ntdll.dll"):
            for sym_name in (
                "RtlInitializeSRWLock",
                "RtlAcquireSRWLockExclusive",
                "RtlReleaseSRWLockExclusive",
                "RtlAcquireSRWLockShared",
                "RtlReleaseSRWLockShared",
            ):
                self.assertIn((mod, sym_name), os_env._api_handlers)
        for crt_exit in ("exit", "_exit"):
            self.assertIn(("msvcrt.dll", crt_exit), os_env._api_handlers)

    def test_stackify_core_fixes_ret_exact_match_const_store_and_pool_owner(self) -> None:
        from prismdeobf.tmd.native_obf.normalize_core import Frame
        from prismdeobf.tmd.native_obf.stackify_core import Ident, Stackifier

        # rid_used_later 精确匹配 ("ret", rid)，不再将 r1 误命中 r10
        self.assertFalse(Stackifier._expr_has_ret(("call", ("ret", "r10")), "r1"))
        self.assertTrue(Stackifier._expr_has_ret(("call", ("ret", "r1")), "r1"))
        self.assertTrue(Stackifier._expr_has_ret([("set", ("slot", 0, 32), ("ret", "r1"))], "r1"))

        fr = Frame()
        fr.local0 = 0x100
        fr.zmin = 0x100
        fr.zmax = 0x108
        st_default = Stackifier({}, 0x1000, fr, {"cls": "com/demo/Foo", "name": "m", "desc": "()V", "static": True}, Ident({}), {}, False)
        self.assertEqual(st_default.pool_owner, "com/demo/Foo")
        st_custom = Stackifier(
            {},
            0x1000,
            fr,
            {"cls": "com/demo/Foo", "name": "m", "desc": "()V", "static": True, "pool_owner": "com/demo/Pool"},
            Ident({}),
            {},
            False,
        )
        self.assertEqual(st_custom.pool_owner, "com/demo/Pool")

        # do_store 裸常量 ("c", 42) 不应再被 inner is expr 分支误清为 None
        st_custom.stk = []
        st_custom.slots = {}
        st_custom.ops = []
        st_custom.do_store(0, ("c", 42), 32)
        self.assertTrue(any(op[0] == "LDC" and op[1] == "int" and op[2] == 42 for op in st_custom.ops), msg=str(st_custom.ops))
        self.assertTrue(any(op == ["ISTORE", 0] for op in st_custom.ops), msg=str(st_custom.ops))

    def test_native_image_view_disasm_cache_hits(self) -> None:
        from prismdeobf.tmd.native_obf import NativeImageView

        code_rva = 0x1000
        blob = _asm("mov eax, 7; add eax, 3; ret", code_rva)
        reads: list[tuple[int, int]] = []

        def _reader(rva: int, sz: int) -> bytes:
            reads.append((rva, sz))
            if rva == code_rva:
                return blob[:sz].ljust(sz, b"\x00")
            return b"\x00" * sz

        view = NativeImageView(_reader, {code_rva: code_rva + len(blob)})
        first = view.disasm_func(code_rva)
        second = view.disasm_func(code_rva)
        self.assertEqual(len(reads), 1)
        self.assertEqual(first, second)
        self.assertGreaterEqual(len(first), 3)

    def test_replay_verifier_uses_mini_jvm_for_lifted_jvm(self) -> None:
        from prismdeobf.api import GateStatus
        from prismdeobf.api.ir import ConstValue, I32, IrBlock, IrFunction, ParamValue, Return
        from prismdeobf.emitters import ReplayVerifier
        from prismdeobf.engine import RawBinaryImage

        base = 0x180001000
        code = _asm("lea eax, [rcx + rdx]; ret", base)
        image = RawBinaryImage(code, image_base=base, arch_kind="x86_64")
        session, emu, _ = _new_x64_session(image)
        emu.memory.map(base, 0x1000, MemProt.RWX, label="rv_text")
        emu.memory.write(base, code)
        session.save_snapshot("rv_ready")

        fn = session.register_function(FunctionUnit(base, "add_fn", session.arch))
        # ir_module 刻意保持返回 0 的空壳，若 ReplayVerifier 走错路径会报 REPLAY_MISMATCH
        shell_ir = IrFunction("add_fn", [], I32, "entry", metadata={"delegated_jvm": True})
        for idx in range(2):
            pv = ParamValue(shell_ir.alloc_val_id(), I32, idx, f"p{idx}")
            shell_ir.params.append(pv)
            shell_ir.values[pv.val_id] = pv
        z = ConstValue(shell_ir.alloc_val_id(), I32, 0)
        shell_ir.values[z.val_id] = z
        shell_ir.blocks["entry"] = IrBlock("entry", terminator=Return(z.val_id))
        fn.ir_module = shell_ir
        fn.metadata["java_desc"] = "(II)I"
        fn.metadata["lifted_jvm"] = {
            "blocks": [{
                "label": "L_0",
                "insns": [
                    {"op": "ILOAD", "var": 0},
                    {"op": "ILOAD", "var": 1},
                    {"op": "IADD"},
                    {"op": "IRETURN"},
                ],
            }],
            "tryCatches": [],
        }
        report = ReplayVerifier().evaluate(session, {"snapshot": "rv_ready", "samples": [(3, 4), (10, -2), (100, 23)]})
        self.assertEqual(report.status, GateStatus.PASS, msg=str(report))
        self.assertEqual(report.metrics["passed"], 3)

        # 同时核验 LDC_F_BITS 与 LDC_D_BITS 回放精度
        f1 = struct.unpack("<i", struct.pack("<f", 1.5))[0]
        f2 = struct.unpack("<i", struct.pack("<f", 2.25))[0]
        mv = MiniJvmReplayVerifier()
        f_ret, f_exc = mv.execute(
            [{"label": "L_f", "insns": [{"op": "LDC_F_BITS", "value": f1}, {"op": "LDC_F_BITS", "value": f2}, {"op": "FADD"}, {"op": "FRETURN"}]}],
            [],
            (),
            is_static=True,
            desc="()F",
        )
        self.assertIsNone(f_exc)
        self.assertEqual(f_ret, 3.75)
        d1 = struct.unpack("<q", struct.pack("<d", 3.5))[0]
        d2 = struct.unpack("<q", struct.pack("<d", 4.25))[0]
        d_ret, d_exc = mv.execute(
            [{"label": "L_d", "insns": [{"op": "LDC_D_BITS", "value": d1}, {"op": "LDC_D_BITS", "value": d2}, {"op": "DADD"}, {"op": "DRETURN"}]}],
            [],
            (),
            is_static=True,
            desc="()D",
        )
        self.assertIsNone(d_exc)
        self.assertEqual(d_ret, 7.75)


if __name__ == "__main__":
    unittest.main()
