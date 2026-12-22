from __future__ import annotations

import pathlib
import subprocess
import tempfile
import time
import unittest

from prismdeobf.api import (
    FunctionUnit,
    HostMode,
    MemProt,
    NetPolicyMode,
    SandboxPolicy,
    StopReason,
)
from prismdeobf.arch import X86_32ArchSpec
from prismdeobf.cli import PrismPipelineBuilder
from prismdeobf.runtime import EmuContextImpl
from prismdeobf.engine import PeBinaryImage
from prismdeobf.runtime import JarMetadataIndex, JniHostAbi
from prismdeobf.runtime.os import Win32PeOsEnv
from prismdeobf.sandbox import OfflineSandboxServiceImpl, make_persona
from prismdeobf.fixtures import ClassSpec, assemble_x86, build_minimal_jar, build_xor_packed_pe32


def _compile_and_verify_java_bundle(test: unittest.TestCase, bundle_path: pathlib.Path, out_root: pathlib.Path, expected_token: str) -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    bridge_src = root / "bridge"
    asm_root = pathlib.Path(r"C:\Users\13366\.m2\repository\org\ow2\asm")
    asm_jars = [
        asm_root / "asm" / "9.10.1" / "asm-9.10.1.jar",
        asm_root / "asm-tree" / "9.10.1" / "asm-tree-9.10.1.jar",
        asm_root / "asm-analysis" / "9.10.1" / "asm-analysis-9.10.1.jar",
        asm_root / "asm-commons" / "9.10.1" / "asm-commons-9.10.1.jar",
        asm_root / "asm-util" / "9.10.1" / "asm-util-9.10.1.jar",
    ]
    out_bridge = out_root / "bridge_classes"
    out_gen = out_root / "gen_classes"
    out_bridge.mkdir(exist_ok=True)
    out_gen.mkdir(exist_ok=True)

    java_files = sorted(str(p) for p in bridge_src.rglob("*.java"))
    cp = ";".join(str(j) for j in asm_jars)
    comp = subprocess.run(["javac", "-encoding", "UTF-8", "-cp", cp, "-d", str(out_bridge), *java_files], capture_output=True, text=True)
    test.assertEqual(comp.returncode, 0, msg=comp.stderr + comp.stdout)

    run_cp = ";".join([str(out_bridge), *(str(j) for j in asm_jars)])
    exec_res = subprocess.run(
        [
            "java", "-Xverify:all", "-cp", run_cp,
            "io.prismdeobf.bridge.DeobfuscatorMasterBridgeCli",
            "--bundle", str(bundle_path),
            "--out-classes", str(out_gen),
            "--verify-exec",
        ],
        capture_output=True,
        text=True,
    )
    test.assertEqual(exec_res.returncode, 0, msg=exec_res.stderr + exec_res.stdout)
    test.assertIn(expected_token, exec_res.stdout)


class Win32X86Test(unittest.TestCase):
    def test_pe32_parse_and_xor_unpack_oep(self) -> None:
        oep_code = assemble_x86("mov eax, 0x1337\nret", 0x10001000)
        pe32 = build_xor_packed_pe32(oep_code, xor_key=0x5A, image_base=0x10000000)
        img = PeBinaryImage(pe32.data)
        self.assertEqual(img.format_name, "pe32")
        self.assertEqual(img.arch_kind, "x86")
        self.assertEqual(img.image_base, 0x10000000)

        arch = X86_32ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = Win32PeOsEnv()
        os_env.initialize(emu, img)

        oep_va = img.image_base + 0x1000
        emu.memory.protect(oep_va, 0x1000, MemProt.RW)
        stop = emu.run(img.entry_point, emu.exit_addr)
        self.assertEqual(stop.reason, StopReason.HIT_NX)
        self.assertEqual(stop.rip, oep_va)
        self.assertEqual(emu.memory.read(oep_va, len(oep_code)), oep_code)

        emu.memory.protect(oep_va, 0x1000, MemProt.RX)
        call_res = emu.call(oep_va, (), abi="cdecl")
        self.assertEqual(call_res.reason, StopReason.RETURNED)
        self.assertEqual(call_res.return_value, 0x1337)

    def test_win32_stdcall_cdecl_and_wow64_sandbox(self) -> None:
        persona = make_persona(seed=777)
        sb = OfflineSandboxServiceImpl(
            SandboxPolicy(offline_strict=True, net_mode=NetPolicyMode.MOCK_ROUTER, platform="win32-pe", persona=persona)
        )
        sb.vfs.mount_readonly(r"C:\Windows\SysWOW64\marker.txt", b"WOW64_OK")
        sb.vreg.set_value(r"HKLM\SOFTWARE\WOW6432Node\Prism", "Tag", 1, b"X86_NODE\x00")

        arch = X86_32ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = Win32PeOsEnv(sandbox=sb)
        os_env.initialize(emu)

        code_va = 0x10010000
        data_va = 0x10020000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        emu.memory.map(data_va, 0x1000, MemProt.RW)
        emu.memory.write_cstr(data_va + 0x00, "prism32")
        emu.memory.write_cstr(data_va + 0x20, r"C:\Windows\System32\marker.txt")
        emu.memory.write_cstr(data_va + 0x60, r"SOFTWARE\Prism")
        emu.memory.write_cstr(data_va + 0x80, "Tag")
        emu.memory.write_u32(data_va + 0xC8, 32)

        p_sleep = os_env.lookup_export("kernel32.dll", "Sleep")
        p_tick64 = os_env.lookup_export("kernel32.dll", "GetTickCount64")
        p_strlen = os_env.lookup_export("msvcrt.dll", "strlen")
        p_cfile = os_env.lookup_export("kernel32.dll", "CreateFileA")
        p_rfile = os_env.lookup_export("kernel32.dll", "ReadFile")
        p_close = os_env.lookup_export("kernel32.dll", "CloseHandle")
        p_ropen = os_env.lookup_export("advapi32.dll", "RegOpenKeyExA")
        p_rquery = os_env.lookup_export("advapi32.dll", "RegQueryValueExA")
        p_rclose = os_env.lookup_export("advapi32.dll", "RegCloseKey")

        asm = f"""
            push ebp
            mov ebp, esp
            push ebx
            push esi
            push edi

            mov ebx, esp

            push {data_va + 0x00}
            mov eax, {p_strlen}
            call eax
            add esp, 4
            mov esi, eax

            push 90000
            mov eax, {p_sleep}
            call eax

            mov eax, {p_tick64}
            call eax
            mov dword ptr [{data_va + 0x100}], eax
            mov dword ptr [{data_va + 0x104}], edx

            push 0
            push 0x80
            push 3
            push 0
            push 0
            push 0x80000000
            push {data_va + 0x20}
            mov eax, {p_cfile}
            call eax
            mov edi, eax

            push 0
            push {data_va + 0x110}
            push 16
            push {data_va + 0x120}
            push edi
            mov eax, {p_rfile}
            call eax

            push edi
            mov eax, {p_close}
            call eax

            push {data_va + 0xC0}
            push 0x20019
            push 0
            push {data_va + 0x60}
            push 0x80000002
            mov eax, {p_ropen}
            call eax

            push {data_va + 0xC8}
            push {data_va + 0x140}
            push {data_va + 0xC4}
            push 0
            push {data_va + 0x80}
            push dword ptr [{data_va + 0xC0}]
            mov eax, {p_rquery}
            call eax

            push dword ptr [{data_va + 0xC0}]
            mov eax, {p_rclose}
            call eax

            sub ebx, esp
            mov dword ptr [{data_va + 0x180}], ebx
            mov eax, esi
            pop edi
            pop esi
            pop ebx
            pop ebp
            ret
        """
        emu.memory.write(code_va, assemble_x86(asm, code_va))
        t0 = time.monotonic()
        stop = emu.call(code_va, (), abi="cdecl")
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(stop.reason, StopReason.RETURNED)
        self.assertEqual(stop.return_value, 7)
        self.assertEqual(emu.memory.read_u32(data_va + 0x180), 0)
        t64 = emu.memory.read_u32(data_va + 0x100) | (emu.memory.read_u32(data_va + 0x104) << 32)
        self.assertGreaterEqual(t64, persona.base_epoch_seconds * 1000 + 90000)
        n_read = emu.memory.read_u32(data_va + 0x110)
        self.assertEqual(emu.memory.read(data_va + 0x120, n_read), b"WOW64_OK")
        self.assertEqual(emu.memory.read_cstr(data_va + 0x140), "X86_NODE")

    def test_win32_fs0_seh_chain_and_veh(self) -> None:
        arch = X86_32ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = Win32PeOsEnv()
        os_env.initialize(emu)

        code_va = 0x10030000
        handler_va = 0x10030200
        emu.memory.map(code_va, 0x1000, MemProt.RWX)

        main_asm = f"""
            push {handler_va}
            push dword ptr fs:[0]
            mov dword ptr fs:[0], esp
            xor eax, eax
            int3
            add eax, 0x20
            pop dword ptr fs:[0]
            add esp, 4
            ret
        """
        handler_asm = """
            mov eax, dword ptr [esp + 12]
            inc dword ptr [eax + 0xB8]
            mov dword ptr [eax + 0xB0], 0x55
            xor eax, eax
            ret
        """
        emu.memory.write(code_va, assemble_x86(main_asm, code_va))
        emu.memory.write(handler_va, assemble_x86(handler_asm, handler_va))

        stop = emu.call(code_va, (), abi="cdecl")
        self.assertEqual(stop.reason, StopReason.RETURNED)
        self.assertEqual(stop.return_value, 0x75)

    def test_win32_jni_register_natives_12b(self) -> None:
        jar_bytes = build_minimal_jar([
            ClassSpec("com/demo/Auth32", methods=[("getTs", "()J", 0x0109), ("addOne", "(I)I", 0x0109)])
        ])
        idx = JarMetadataIndex.from_jar_bytes(jar_bytes)
        sb = OfflineSandboxServiceImpl(SandboxPolicy(offline_strict=True, platform="win32-pe", persona=make_persona(88)))
        arch = X86_32ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = Win32PeOsEnv(sandbox=sb)
        os_env.initialize(emu)
        jni = JniHostAbi(jar_index=idx, sandbox=sb)
        jni.install(emu, HostMode.CONCRETE)

        code_va = 0x10040000
        data_va = 0x10041000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        emu.memory.map(data_va, 0x1000, MemProt.RW)
        emu.memory.write_cstr(data_va + 0x00, "com/demo/Auth32")
        emu.memory.write_cstr(data_va + 0x20, "addOne")
        emu.memory.write_cstr(data_va + 0x30, "(I)I")
        emu.memory.write_cstr(data_va + 0x40, "java/lang/System")
        emu.memory.write_cstr(data_va + 0x60, "currentTimeMillis")
        emu.memory.write_cstr(data_va + 0x80, "()J")
        emu.memory.write_u32(data_va + 0x100, data_va + 0x20)
        emu.memory.write_u32(data_va + 0x104, data_va + 0x30)
        emu.memory.write_u32(data_va + 0x108, code_va + 0x200)

        off_find = jni.vtable_offset("FindClass")
        off_reg = jni.vtable_offset("RegisterNatives")
        off_gsmid = jni.vtable_offset("GetStaticMethodID")
        off_call_j = jni.vtable_offset("CallStaticLongMethod")

        asm = f"""
            push ebx
            push esi
            push edi
            mov ebx, dword ptr [esp + 16]
            mov eax, dword ptr [ebx]

            push {data_va + 0x00}
            push ebx
            call dword ptr [eax + {off_find}]
            mov esi, eax

            push 1
            push {data_va + 0x100}
            push esi
            push ebx
            mov eax, dword ptr [ebx]
            call dword ptr [eax + {off_reg}]

            push {data_va + 0x40}
            push ebx
            mov eax, dword ptr [ebx]
            call dword ptr [eax + {off_find}]
            mov esi, eax

            push {data_va + 0x80}
            push {data_va + 0x60}
            push esi
            push ebx
            mov eax, dword ptr [ebx]
            call dword ptr [eax + {off_gsmid}]
            mov edi, eax

            push edi
            push esi
            push ebx
            mov eax, dword ptr [ebx]
            call dword ptr [eax + {off_call_j}]
            add esp, 12

            pop edi
            pop esi
            pop ebx
            ret
        """
        emu.memory.write(code_va, assemble_x86(asm, code_va))
        stop = emu.call(code_va, (jni.env_ptr,), abi="cdecl")
        self.assertEqual(stop.reason, StopReason.RETURNED)
        got_ts = (stop.return_value & 0xFFFFFFFF) | ((emu.read_reg("edx") & 0xFFFFFFFF) << 32)
        self.assertEqual(got_ts, sb.persona.base_epoch_seconds * 1000)
        bindings = jni.discovered_bindings()
        self.assertEqual(len(bindings), 1)
        self.assertEqual(bindings[0].java_owner, "com/demo/Auth32")
        self.assertEqual(bindings[0].java_name, "addOne")
        self.assertEqual(bindings[0].native_addr, code_va + 0x200)

    def test_win32_lift_replay_and_java_asm_e2e(self) -> None:
        base = 0x10001000
        fn1 = assemble_x86(
            """
            push ebp
            mov ebp, esp
            mov eax, dword ptr [ebp + 8]
            shl eax, 1
            add eax, dword ptr [ebp + 12]
            cmp eax, 20
            jg L_BIG
            xor eax, 0x33
            leave
            ret
        L_BIG:
            sub eax, 7
            leave
            ret
            """,
            base,
        )
        fn2_addr = base + 0x80
        fn2 = assemble_x86(
            """
            xor eax, eax
            xor ecx, ecx
        L_LOOP:
            cmp ecx, dword ptr [esp + 4]
            jge L_EXIT
            add eax, dword ptr [esp + 8]
            xor eax, ecx
            add ecx, 1
            jmp L_LOOP
        L_EXIT:
            ret
            """,
            fn2_addr,
        )
        blob = fn1.ljust(0x80, b"\x90") + fn2
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            out_bundle = tdir / "bundle32"
            summary = (
                PrismPipelineBuilder()
                .input_raw(blob, image_base=base)
                .arch("x86")
                .os_env("win32-pe")
                .host_abi("jni")
                .add_function("computeBranch32", base, param_count=2, java_owner="com/prism/e2e/LiftedWin32")
                .add_function("computeLoop32", fn2_addr, param_count=2, java_owner="com/prism/e2e/LiftedWin32")
                .ir_pass("ir.const-and-knownbits-fold")
                .ir_pass("ir.peephole")
                .ir_pass("ir.stack-forwarding")
                .ir_pass("ir.liveness-coloring")
                .verify("verify.replay-golden-traces")
                .emit("emitter.jvm-lift-bundle")
                .out_dir(out_bundle)
                .run()
            )
            self.assertTrue(summary.succeeded, msg=str(summary.gate_reports))
            _compile_and_verify_java_bundle(self, out_bundle / "lift_bundle.jsonl", tdir, "BRIDGE_OK classes=1 methods=2 verifiedTraces=20")


if __name__ == "__main__":
    unittest.main()
