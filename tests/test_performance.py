from __future__ import annotations

import time
import unittest

from prismdeobf.api import (
    ExecBudget,
    HostMode,
    I32,
    IrTransactionOptions,
    MemProt,
    StopReason,
)
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.fixtures import assemble_x64
from prismdeobf.ir import IrBuilder, IrTransactionManagerImpl, clone_ir_function
from prismdeobf.runtime import JniHostAbi, UnicornCpuBackend
from prismdeobf.runtime.os import Win64PeOsEnv
from prismdeobf.runtime.os.win64 import STACK_TOP


class PerformanceAndResourceTest(unittest.TestCase):
    def test_guest_memory_footprint_is_compact_and_lazy_stack_grows(self) -> None:
        arch = X86_64ArchSpec()
        emu = UnicornCpuBackend().create_emulator(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu)
        jni = JniHostAbi()
        jni.install(emu, HostMode.CONCRETE)

        mapped_mb = emu.memory.mapped_bytes() / 1048576.0
        self.assertLessEqual(mapped_mb, 3.0, f"Win64+JNI 初始映射过高: {mapped_mb:.2f} MB")

        # 验证懒增长虚拟栈：深栈位置最初未映射，访问时自动扩栈且不崩溃
        deep_va = STACK_TOP - 0x80000
        self.assertFalse(emu.memory.is_mapped(deep_va, 8))
        code_va = 0x180001000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        emu.memory.write(code_va, assemble_x64(f"mov rax, {deep_va}; mov qword ptr [rax], 0x42; mov rax, qword ptr [rax]; ret", code_va))
        res = emu.call(code_va, ())
        self.assertEqual(res.reason, StopReason.RETURNED)
        self.assertEqual(res.return_value, 0x42)
        self.assertTrue(emu.memory.is_mapped(deep_va, 8))

    def test_incremental_snapshot_speed_and_cow_sharing(self) -> None:
        arch = X86_64ArchSpec()
        emu = UnicornCpuBackend().create_emulator(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu)
        jni = JniHostAbi()
        jni.install(emu, HostMode.CONCRETE)

        t0 = time.perf_counter()
        snap1 = emu.memory.save_snapshot("s1", emu.dump_regs())
        t1 = time.perf_counter()
        self.assertLess(t1 - t0, 0.25)

        dirty_va = STACK_TOP - 0x1000
        emu.memory.write_u64(dirty_va, 0xCAFEBABE)
        t2 = time.perf_counter()
        snap2 = emu.memory.save_snapshot("s2", emu.dump_regs())
        t3 = time.perf_counter()
        self.assertLess(t3 - t2, 0.05)

        # 未改脏页共享同一 bytes 对象（CoW 零复制）
        shared_pages = [p for p in snap1.page_data if p != (dirty_va & ~0xFFF)]
        self.assertGreater(len(shared_pages), 0)
        for p in shared_pages:
            self.assertIs(snap1.page_data[p], snap2.page_data[p])

        emu.memory.restore_snapshot(snap1)
        self.assertNotEqual(emu.memory.read_u64(dirty_va), 0xCAFEBABE)

    def test_unicorn_emulation_throughput_no_per_insn_hooks(self) -> None:
        arch = X86_64ArchSpec()
        emu = UnicornCpuBackend().create_emulator(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu)

        code_va = 0x180001000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        code_alu = assemble_x64("mov ecx, 100000; xor eax, eax; L: add eax, ecx; dec ecx; jnz L; ret")
        code_stk = assemble_x64("mov ecx, 50000; L: push rcx; pop rax; dec ecx; jnz L; ret")
        emu.memory.write(code_va, code_alu)
        emu.memory.write(code_va + 0x100, code_stk)

        t0 = time.perf_counter()
        r1 = emu.call(code_va, (), budget=ExecBudget(max_instructions=500_000, slice_insns=500_000))
        dt1 = time.perf_counter() - t0
        self.assertEqual(r1.reason, StopReason.RETURNED)
        self.assertEqual(r1.return_value, (100000 * 100001 // 2) & 0xFFFFFFFF)
        self.assertGreater(300_003 / max(dt1, 1e-6) / 1e6, 5.0)

        t1 = time.perf_counter()
        r2 = emu.call(code_va + 0x100, (), budget=ExecBudget(max_instructions=500_000, slice_insns=500_000))
        dt2 = time.perf_counter() - t1
        self.assertEqual(r2.reason, StopReason.RETURNED)
        self.assertEqual(r2.return_value, 1)
        self.assertGreater(200_002 / max(dt2, 1e-6) / 1e6, 5.0)

    def test_fast_ir_clone_and_single_clone_transaction(self) -> None:
        b = IrBuilder("perf_fn", [("x", I32)], I32)
        cur = b.param(0)
        for i in range(40):
            k = b.const(i + 1, I32)
            cur = b.op("add", I32, cur, k)
        b.ret("entry", cur)
        fn_ir = b.build()

        t0 = time.perf_counter()
        for _ in range(500):
            clone_ir_function(fn_ir)
        dt = time.perf_counter() - t0
        self.assertLess(dt, 0.5)

        mgr = IrTransactionManagerImpl()
        noop = mgr.mutate_ir(fn_ir, IrTransactionOptions("noop", True), lambda _ir: None)
        self.assertTrue(noop.committed)
        self.assertFalse(noop.changed)

        bad = mgr.mutate_ir(fn_ir, IrTransactionOptions("bad", True), lambda ir: ir.blocks.clear())
        self.assertFalse(bad.committed)
        self.assertIn("entry", fn_ir.blocks)


if __name__ == "__main__":
    unittest.main()
