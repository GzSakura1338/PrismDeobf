from __future__ import annotations

import ctypes
import pathlib
import sys
import tempfile
import unittest

from prismdeobf.api import ExecBudget, GateStatus, MemProt, ResourceQuota, StopReason
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.cli import PrismPipelineBuilder
from prismdeobf.runtime import EmuContextImpl
from prismdeobf.runtime.os import Win64PeOsEnv
from prismdeobf.sandbox import IsolatedWorkerRunner, ResourceLimiter
from prismdeobf.fixtures import assemble_x64


class ResourceLimitsTest(unittest.TestCase):
    def test_guest_memory_cap_stops_oom_bomb(self) -> None:
        arch = X86_64ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu)

        code_va = 0x180010000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        p_va = os_env.lookup_export("kernel32.dll", "VirtualAlloc")
        asm = f"""
            sub rsp, 0x28
            xor ecx, ecx
            mov edx, 0x01000000
            mov r8d, 0x3000
            mov r9d, 0x04
            mov rax, {p_va}
            call rax
            add rsp, 0x28
            ret
        """
        emu.memory.write(code_va, assemble_x64(asm, code_va))

        limiter = ResourceLimiter(ResourceQuota(max_guest_memory_mb=4, max_process_memory_mb=4096, max_system_memory_pct=99.0))
        emu.set_resource_limiter(limiter)
        stop = emu.call(code_va, (), abi="win64", budget=ExecBudget(max_guest_memory_mb=4))
        self.assertEqual(stop.reason, StopReason.BUDGET_MEMORY)
        self.assertIn("Guest 内存映射超限", stop.message)

    def test_cpu_time_budget_stops_infinite_loop(self) -> None:
        arch = X86_64ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu)

        code_va = 0x180010000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        emu.memory.write(code_va, b"\xEB\xFE")

        stop = emu.call(
            code_va,
            (),
            abi="win64",
            budget=ExecBudget(max_instructions=500_000_000, max_wall_seconds=5.0, max_cpu_seconds=0.05, slice_insns=5000),
        )
        self.assertEqual(stop.reason, StopReason.BUDGET_CPU)
        self.assertLess(stop.elapsed_seconds, 2.0)

    def test_cpu_percent_throttling_and_affinity_restore(self) -> None:
        k32 = ctypes.windll.kernel32 if sys.platform == "win32" else None
        orig_mask = 0
        orig_prio = 0
        if k32 is not None:
            hproc = ctypes.c_void_p(k32.GetCurrentProcess())
            pm = ctypes.c_size_t(0)
            sm = ctypes.c_size_t(0)
            k32.GetProcessAffinityMask(hproc, ctypes.byref(pm), ctypes.byref(sm))
            orig_mask = int(pm.value)
            orig_prio = int(k32.GetPriorityClass(hproc))

        limiter = ResourceLimiter(ResourceQuota(max_cpu_percent=35, max_cpu_cores=2, low_priority=True))
        with limiter:
            err = limiter.throttle_and_check_cpu(0.05, 0.05, remaining_wall=2.0)
            self.assertIsNone(err)
            self.assertGreaterEqual(limiter.throttle_count, 1)
            self.assertGreater(limiter.throttled_seconds, 0.0)
            if k32 is not None:
                hproc = ctypes.c_void_p(k32.GetCurrentProcess())
                pm_in = ctypes.c_size_t(0)
                sm_in = ctypes.c_size_t(0)
                k32.GetProcessAffinityMask(hproc, ctypes.byref(pm_in), ctypes.byref(sm_in))
                self.assertLessEqual(bin(int(pm_in.value)).count("1"), 2)
                self.assertEqual(int(k32.GetPriorityClass(hproc)), 0x4000)

        if k32 is not None:
            hproc = ctypes.c_void_p(k32.GetCurrentProcess())
            pm_out = ctypes.c_size_t(0)
            sm_out = ctypes.c_size_t(0)
            k32.GetProcessAffinityMask(hproc, ctypes.byref(pm_out), ctypes.byref(sm_out))
            self.assertEqual(int(pm_out.value), orig_mask)
            self.assertEqual(int(k32.GetPriorityClass(hproc)), orig_prio)

    def test_win32_job_object_cpu_rate_and_memory_cap(self) -> None:
        quota = ResourceQuota(max_process_memory_mb=128, max_cpu_percent=50, max_cpu_cores=2, low_priority=True)
        runner = IsolatedWorkerRunner(quota=quota, timeout_seconds=10.0)
        ok_res = runner.run_python_code('import json; print(json.dumps({"ok": True}))')
        self.assertTrue(ok_res.ok, msg=ok_res.stderr)
        self.assertEqual(ok_res.payload, {"ok": True})

        oom_res = runner.run_python_code("buf = bytearray(256 * 1024 * 1024)\nprint(len(buf))")
        self.assertFalse(oom_res.ok)

    def test_yaml_and_cli_resource_limit_integration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            yaml_path = pathlib.Path(td) / "res.yaml"
            yaml_path.write_text(
                """
input:
  arch: x86_64
runtime:
  os_env: win64-pe
sandbox:
  offline_strict: true
resources:
  max_guest_memory_mb: 128
  max_process_memory_mb: 2048
  max_system_memory_pct: 99.0
  max_cpu_percent: 70
  max_cpu_cores: 4
  low_priority: true
pipeline:
  verify:
    gates:
      - id: verify.sandbox-containment
""",
                encoding="utf-8",
            )
            builder = PrismPipelineBuilder.from_yaml(yaml_path)
            builder.input_raw(assemble_x64("mov eax, 7\nret", 0x180001000), image_base=0x180001000)
            builder.add_function("ret7", 0x180001000)
            summary = builder.run()
            self.assertTrue(summary.succeeded, msg=str(summary.gate_reports))
            gate = summary.gate_reports[0]
            self.assertEqual(gate.status, GateStatus.PASS)
            self.assertEqual(gate.metrics["max_guest_memory_mb"], 128)
            self.assertEqual(gate.metrics["max_cpu_percent"], 70)
            self.assertEqual(gate.metrics["max_cpu_cores"], 4)
            self.assertTrue(gate.metrics["low_priority"])


if __name__ == "__main__":
    unittest.main()
