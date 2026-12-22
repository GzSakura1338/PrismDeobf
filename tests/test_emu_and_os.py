from __future__ import annotations

import struct
import unittest

from prismdeobf.api import ExecBudget, MemProt, RuntimeFunctionEntry, StopReason
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.runtime import EmuContextImpl
from prismdeobf.runtime.os import LinuxX64OsEnv, Win64PeOsEnv
from prismdeobf.fixtures import ExtraSection, assemble_x64, build_minimal_pe64, build_xor_packed_pe64


class _SimplePeView:
    def __init__(self, pe_res, rts=()) -> None:
        import pefile
        pe = pefile.PE(data=pe_res.data)
        self.format_name = "pe64"
        self.arch_kind = "x86_64"
        self.image_base = pe_res.image_base
        self.entry_point = pe_res.image_base + pe_res.entry_rva
        self.size_of_image = pe.OPTIONAL_HEADER.SizeOfImage
        self.raw_bytes = pe_res.data
        from prismdeobf.api import SectionInfo
        self._secs = [
            SectionInfo(
                name=s.Name.rstrip(b"\x00").decode(),
                va=self.image_base + s.VirtualAddress,
                vsize=max(s.Misc_VirtualSize, s.SizeOfRawData),
                raw_offset=s.PointerToRawData,
                raw_size=s.SizeOfRawData,
                characteristics=s.Characteristics,
                readable=bool(s.Characteristics & 0x40000000),
                writable=bool(s.Characteristics & 0x80000000),
                executable=bool(s.Characteristics & 0x20000000),
            )
            for s in pe.sections
        ]
        self._rts = list(rts)
        pe.close()

    def sections(self):
        return self._secs

    def section(self, name: str):
        for s in self._secs:
            if s.name == name:
                return s
        return None

    def section_containing(self, va: int):
        for s in self._secs:
            if s.va <= va < s.va + max(s.vsize, 0x1000):
                return s
        return None

    def exports(self):
        return ()

    def imports(self):
        return ()

    def runtime_functions(self):
        return self._rts

    def tls_callbacks(self):
        return ()

    def read_va(self, va: int, size: int):
        s = self.section_containing(va)
        if not s:
            return None
        off = s.raw_offset + (va - s.va)
        return self.raw_bytes[off:off + size]


class EmuAndOsTest(unittest.TestCase):
    def test_xor_unpack_oep_trap_and_snapshot_isolation(self) -> None:
        arch = X86_64ArchSpec()
        oep_code = assemble_x64("lea eax, [ecx + edx*2]; ret", 0x180001000)
        pe_res = build_xor_packed_pe64(oep_code, xor_key=0x5A)
        img = _SimplePeView(pe_res)

        emu = EmuContextImpl(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu, img)

        text_sec = img.section(".text")
        assert text_sec is not None
        emu.memory.protect(text_sec.va, text_sec.vsize, read=True, write=True, execute=False)

        stop = emu.call(img.entry_point, budget=ExecBudget(max_instructions=100_000))
        self.assertEqual(stop.reason, StopReason.HIT_NX)
        self.assertEqual(stop.hit_nx_section, ".text")
        self.assertEqual(stop.rip, text_sec.va)
        self.assertEqual(emu.memory.read(text_sec.va, len(oep_code)), oep_code)

        emu.memory.protect(text_sec.va, text_sec.vsize, MemProt.RX)
        snap = emu.memory.save_snapshot("oep", emu.dump_regs())

        emu.memory.write_u32(text_sec.va + 0x100, 0xDEADBEEF)
        self.assertEqual(emu.memory.read_u32(text_sec.va + 0x100), 0xDEADBEEF)
        restored_regs = emu.memory.restore_snapshot(snap)
        emu.load_regs(restored_regs)
        self.assertEqual(emu.memory.read_u32(text_sec.va + 0x100), 0)

        res = emu.call(text_sec.va, (7, 5))
        self.assertEqual(res.reason, StopReason.RETURNED)
        self.assertEqual(res.return_value, 17)

    def test_win64_veh_and_pdata_seh_dispatch(self) -> None:
        arch = X86_64ArchSpec()
        # main: 0x00 int3; 0x01 mov eax, 0x1111; 0x06 ret
        # veh: 修改 CONTEXT.Rip += 1,返回 -1 (EXCEPTION_CONTINUE_EXECUTION)
        main_code = assemble_x64("int3; mov eax, 0x4242; ret", 0x180001000)
        veh_code = assemble_x64(
            "mov rax, [rcx + 8]; add qword ptr [rax + 0xF8], 1; mov eax, 0xFFFFFFFF; ret",
            0x180001020,
        )
        text = main_code.ljust(0x20, b"\x90") + veh_code
        pe_res = build_minimal_pe64(text)
        img = _SimplePeView(pe_res)
        emu = EmuContextImpl(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu, img)
        add_veh_va = os_env.lookup_export("kernel32.dll", "AddVectoredExceptionHandler")
        assert add_veh_va is not None
        emu.call(add_veh_va, (1, 0x180001020))
        res = emu.call(0x180001000)
        self.assertEqual(res.reason, StopReason.RETURNED)
        self.assertEqual(res.return_value, 0x4242)

        # SEH .pdata 展开测试：构造 UNWIND_INFO (UNW_FLAG_EHANDLER=1, filter=1, target=0x1040)
        # 函数 [0x1000, 0x1050) 在 0x1000 触发 int3，跳至 0x1040 返回 0x7777
        seh_text = (
            assemble_x64("int3; mov eax, 0x9999; ret", 0x180001000).ljust(0x40, b"\x90")
            + assemble_x64("mov eax, 0x7777; ret", 0x180001040)
        )
        unwind_info = struct.pack(
            "<BBBBIIIII",
            (1 << 3) | 1, 0, 0, 0,  # flags=UNW_FLAG_EHANDLER
            0x1040,                  # handler rva (placeholder)
            1,                       # scope count
            0x1000, 0x1030,          # begin, end
            1,                       # filter=1 (EXCEPTION_EXECUTE_HANDLER)
        ) + struct.pack("<I", 0x1040)
        pdata = struct.pack("<III", 0x1000, 0x1050, 0x2000)
        pe_seh = build_minimal_pe64(seh_text, rdata_bytes=unwind_info, pdata_bytes=pdata)
        img2 = _SimplePeView(pe_seh, rts=[RuntimeFunctionEntry(0x1000, 0x1050, 0x2000)])
        emu2 = EmuContextImpl(arch)
        os_env2 = Win64PeOsEnv(probe_host_ntdll=False)
        os_env2.initialize(emu2, img2)
        res2 = emu2.call(0x180001000)
        self.assertEqual(res2.reason, StopReason.RETURNED)
        self.assertEqual(res2.return_value, 0x7777)

    def test_cpuid_virtual_clock_api_override_and_budget(self) -> None:
        arch = X86_64ArchSpec()
        code = assemble_x64("mov eax, 0x40000000; cpuid; ret", 0x180001000)
        pe_res = build_minimal_pe64(code)
        img = _SimplePeView(pe_res)
        emu = EmuContextImpl(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu, img)
        res = emu.call(0x180001000)
        self.assertEqual(res.return_value, 0)

        # 未模拟 API 审计 + 热插拔覆盖
        fg_va = os_env.lookup_export("user32.dll", "GetForegroundWindow")
        assert fg_va is not None
        self.assertEqual(emu.call(fg_va).return_value, 0)
        self.assertEqual(os_env.unresolved_api_calls().get("user32.dll!GetForegroundWindow"), 1)
        os_env.register_api_handler("user32.dll", "GetForegroundWindow", lambda _e, _a: 0x1234)
        self.assertEqual(emu.call(fg_va).return_value, 0x1234)

        # 死循环预算中止
        loop_code = assemble_x64("L: jmp L", 0x180001020)
        emu.memory.write(0x180001020, loop_code)
        lres = emu.call(0x180001020, budget=ExecBudget(max_instructions=500))
        self.assertEqual(lres.reason, StopReason.BUDGET_INSNS)

    def test_linux_x64_syscall_env(self) -> None:
        arch = X86_64ArchSpec()
        emu = EmuContextImpl(arch)
        env = LinuxX64OsEnv()
        env.initialize(emu)
        code_va = 0x400000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        # getpid (39)
        code = assemble_x64("mov eax, 39; syscall; ret", code_va)
        emu.memory.write(code_va, code)
        res = emu.call(code_va, abi="sysv64")
        self.assertEqual(res.return_value, 1000)

    def test_memory_batch_ops_and_snapshot_release_unhooks_dirty_tracker(self) -> None:
        arch = X86_64ArchSpec()
        emu = EmuContextImpl(arch)
        base = 0x500000
        emu.memory.map(base, 0x4000, MemProt.RW, label="batch_rw")
        payload = bytes((i * 13 + 7) & 0xFF for i in range(0x4000))
        emu.memory.write(base, payload)
        # 在第 3 页埋入 xgetbv 签名 (0f 01 d0) 并验证连续页 protect(RX) 触发 _on_exec_bytes
        emu.memory.write(base + 0x2010, b"\x0f\x01\xd0")
        seen_exec: list[tuple[int, bytes]] = []
        emu.memory._on_exec_bytes = lambda addr, raw: seen_exec.append((addr, raw))
        emu.memory.protect(base, 0x3000, MemProt.RX)
        self.assertEqual(len(seen_exec), 1)
        self.assertIn(b"\x0f\x01\xd0", seen_exec[0][1])
        self.assertEqual(emu.memory.prot_of(base + 0x1000), MemProt.RX)
        self.assertEqual(emu.memory.prot_of(base + 0x3000), MemProt.RW)

        snap = emu.memory.save_snapshot("s0", emu.dump_regs())
        self.assertIsNotNone(emu._dirty_hook_handle)

        # 改写多页、取消映射第 4 页并新映射第 6 页，然后恢复快照核对一致性
        emu.memory.protect(base, 0x1000, MemProt.RW)
        emu.memory.write(base, b"\xAA" * 0x1000)
        emu.memory.write(base + 0x3000, b"\xBB" * 0x1000)
        emu.memory.unmap(base + 0x3000, 0x1000)
        emu.memory.map(base + 0x6000, 0x2000, MemProt.RW, label="extra")

        emu.memory.restore_snapshot(snap)
        self.assertFalse(emu.memory.is_mapped(base + 0x6000, 0x1000))
        self.assertTrue(emu.memory.is_mapped(base + 0x3000, 0x1000))
        self.assertEqual(emu.memory.prot_of(base), MemProt.RX)
        self.assertEqual(emu.memory.read(base, 0x1000), payload[:0x1000])
        self.assertEqual(emu.memory.read(base + 0x3000, 0x1000), payload[0x3000:])

        emu.memory.release_snapshot()
        self.assertIsNone(emu._dirty_hook_handle)


if __name__ == "__main__":
    unittest.main()
