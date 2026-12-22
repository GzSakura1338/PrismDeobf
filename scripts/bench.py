from __future__ import annotations

import pathlib
import sys
import time


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    src_dir = str(root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from prismdeobf.analysis import AnalysisCacheImpl
    from prismdeobf.api import ExecBudget, HostMode, I32, MemProt
    from prismdeobf.arch import X86_64ArchSpec
    from prismdeobf.engine import NativeSessionImpl, RawBinaryImage
    from prismdeobf.fixtures import assemble_x64
    from prismdeobf.ir import IrBuilder, IrTransactionManagerImpl, clone_ir_function
    from prismdeobf.runtime import JniHostAbi, UnicornCpuBackend
    from prismdeobf.runtime.os import Win64PeOsEnv
    from prismdeobf.sandbox import sample_host_resources
    from prismdeobf.tmd import scan_iat_map

    r0 = sample_host_resources()
    t0 = time.perf_counter()
    arch = X86_64ArchSpec()
    emu = UnicornCpuBackend().create_emulator(arch)
    os_env = Win64PeOsEnv(probe_host_ntdll=False)
    os_env.initialize(emu)
    jni = JniHostAbi()
    jni.install(emu, HostMode.CONCRETE)
    t1 = time.perf_counter()
    r1 = sample_host_resources()

    mapped_mb = emu.memory.mapped_bytes() / 1048576.0
    pages = len(emu.memory._page_prot)
    rss_delta = (r1.process_rss_bytes - r0.process_rss_bytes) / 1048576.0
    print(f"Init Win64+JNI       : {(t1 - t0) * 1000:7.2f} ms | guest_mapped={mapped_mb:.2f} MB ({pages} pages) | rss_delta={rss_delta:.2f} MB")

    t2 = time.perf_counter()
    snap1 = emu.memory.save_snapshot("s1", emu.dump_regs())
    t3 = time.perf_counter()
    emu.memory.write_u64(0x000000C87FFFF000, 0x12345678)
    t4 = time.perf_counter()
    snap2 = emu.memory.save_snapshot("s2", emu.dump_regs())
    t5 = time.perf_counter()
    emu.memory.restore_snapshot(snap1)
    t6 = time.perf_counter()
    shared = sum(1 for p, b in snap1.page_data.items() if snap2.page_data.get(p) is b)
    print(
        f"Snapshot save (1st)  : {(t3 - t2) * 1000:7.2f} ms | non_zero_pages={len(snap1.page_data)}/{len(snap1.page_prot)}"
    )
    print(
        f"Snapshot save (CoW)  : {(t5 - t4) * 1000:7.2f} ms | shared_pages={shared}/{len(snap1.page_data)} | restore={(t6 - t5) * 1000:.2f} ms"
    )

    code_alu = assemble_x64("mov ecx, 100000; xor eax, eax; L: add eax, ecx; dec ecx; jnz L; ret")
    code_stk = assemble_x64("mov ecx, 50000; L: push rcx; pop rax; dec ecx; jnz L; ret")
    emu.memory.map(0x180001000, 0x1000, MemProt.RWX, "bench")
    emu.memory.write(0x180001000, code_alu)
    emu.memory.write(0x180001100, code_stk)

    # 300k ALU (mov/xor + 100k * 3 + ret = 300,003 insns)
    emu.enable_dirty_tracking(False)
    t7 = time.perf_counter()
    res1 = emu.call(0x180001000, (), budget=ExecBudget(max_instructions=500_000, slice_insns=500_000))
    dt1 = time.perf_counter() - t7
    print(f"300k ALU insns       : {dt1 * 1000:7.2f} ms | {300003 / max(dt1, 1e-6) / 1e6:6.2f} MIPS | stop={res1.reason.name} ret={res1.return_value}")

    # 200k Stack-write (mov + 50k * 4 + ret = 200,002 insns)
    t8 = time.perf_counter()
    res2 = emu.call(0x180001100, (), budget=ExecBudget(max_instructions=500_000, slice_insns=500_000))
    dt2 = time.perf_counter() - t8
    print(f"200k Stack-write     : {dt2 * 1000:7.2f} ms | {200002 / max(dt2, 1e-6) / 1e6:6.2f} MIPS | stop={res2.reason.name} ret={res2.return_value}")

    # 1MB 块级 IAT 扫描
    blob_va = 0x181000000
    emu.memory.map(blob_va, 0x100000, MemProt.READ, "iat_bench")
    exp_va = os_env.lookup_export("kernel32.dll", "IsDebuggerPresent")
    assert exp_va is not None
    emu.memory.write_u64(blob_va + 0x100, exp_va)

    class _BenchImg:
        format_name = "raw"
        arch_kind = "x86_64"
        image_base = blob_va
        entry_point = blob_va
        size_of_image = 0x100000
        raw_bytes = b""

        def sections(self):
            from prismdeobf.api import SectionInfo
            return (SectionInfo(".rdata", blob_va, 0x100000, 0, 0x100000, 0x40000040, True, False, False),)

        def section(self, _n):
            return None

        def section_containing(self, _v):
            return None

        def exports(self):
            return ()

        def imports(self):
            return ()

        def runtime_functions(self):
            return ()

        def tls_callbacks(self):
            return ()

        def read_va(self, _v, _s):
            return None

    sess = NativeSessionImpl(_BenchImg(), emu, arch, AnalysisCacheImpl(), IrTransactionManagerImpl())  # type: ignore[arg-type]
    t9 = time.perf_counter()
    iat = scan_iat_map(sess)
    t10 = time.perf_counter()
    print(f"IAT scan (1 MB)      : {(t10 - t9) * 1000:7.2f} ms | hits={len(iat)}")

    # 1000 次 IR 克隆
    b = IrBuilder("bench_fn", [("x", I32), ("y", I32)], I32)
    cur_v = b.param(0)
    for i in range(40):
        k = b.const(i + 1, I32)
        cur_v = b.op("add" if i % 2 == 0 else "xor", I32, cur_v, k)
    b.ret("entry", cur_v)
    fn_ir = b.build()
    t11 = time.perf_counter()
    for _ in range(1000):
        clone_ir_function(fn_ir)
    t12 = time.perf_counter()
    print(f"IR clone (1000x 40op): {(t12 - t11) * 1000:7.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
