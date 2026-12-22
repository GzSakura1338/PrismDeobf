from __future__ import annotations

import pathlib
import struct
import subprocess
import tempfile
import time
import unittest

from prismdeobf.analysis import ConcolicEngine
from prismdeobf.api import HostMode, MemProt, NetPolicyMode, NetResponse, NetRouteRule, SandboxPolicy, StopReason
from prismdeobf.arch import Arm64ArchSpec
from prismdeobf.cli import PrismPipelineBuilder
from prismdeobf.runtime import EmuContextImpl
from prismdeobf.engine import ElfBinaryImage
from prismdeobf.runtime import JarMetadataIndex, JniHostAbi
from prismdeobf.runtime.os import LinuxArm64OsEnv
from prismdeobf.sandbox import OfflineSandboxServiceImpl, make_persona
from prismdeobf.fixtures import ClassSpec, assemble_arm64, build_minimal_elf64_arm64, build_minimal_jar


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


class LinuxArm64Test(unittest.TestCase):
    def test_elf64_load_reloc_and_init_array_decrypt(self) -> None:
        load_base = 0x400000
        plain_text = assemble_arm64("mov w0, #0x42\nret", load_base + 0x1000)
        xor_key = 0x5A
        enc_text = bytes(b ^ xor_key for b in plain_text)
        init_va = load_base + 0x1010
        text_va = load_base + 0x1000

        init_asm = f"""
            movz x0, #{text_va & 0xFFFF}
            movk x0, #{(text_va >> 16) & 0xFFFF}, lsl #16
            movz x1, #{len(enc_text)}
            movz w2, #{xor_key}
        L_DEC:
            ldrb w3, [x0]
            eor w3, w3, w2
            strb w3, [x0], #1
            subs x1, x1, #1
            b.ne L_DEC
            ret
        """
        init_code = assemble_arm64(init_asm, init_va)
        elf = build_minimal_elf64_arm64(
            enc_text,
            load_base=load_base,
            init_code=init_code,
            exports={"targetFn": 0},
            external_syms=("strlen",),
        )
        img = ElfBinaryImage(elf.data, load_base=load_base)
        self.assertEqual(img.format_name, "elf64")
        self.assertEqual(img.arch_kind, "arm64")
        self.assertEqual(len(img.init_array), 1)
        self.assertEqual(len(img.exports()), 1)

        arch = Arm64ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = LinuxArm64OsEnv()
        os_env.initialize(emu, img)

        got_strlen = emu.memory.read_u64(elf.got_vas["strlen"])
        self.assertNotEqual(got_strlen, 0)
        s_va = 0x500000
        emu.memory.map(s_va, 0x1000, MemProt.RW)
        emu.memory.write_cstr(s_va, "arm64-elf")
        slen_res = emu.call(got_strlen, (s_va,), abi="aapcs64")
        self.assertEqual(slen_res.return_value, 9)

        ran = os_env.run_init_array(emu, img)
        self.assertEqual(ran, 1)
        self.assertEqual(emu.memory.read(text_va, len(plain_text)), plain_text)
        res = emu.call(img.exports()[0].va, (), abi="aapcs64")
        self.assertEqual(res.reason, StopReason.RETURNED)
        self.assertEqual(res.return_value, 0x42)

    def test_linux_arm64_syscalls_and_offline_sandbox(self) -> None:
        persona = make_persona(seed=2026)
        sb = OfflineSandboxServiceImpl(
            SandboxPolicy(
                offline_strict=True,
                net_mode=NetPolicyMode.MOCK_ROUTER,
                platform="linux-arm64",
                dns_hosts={"api.arm.local": "10.0.0.77"},
                persona=persona,
            )
        )
        sb.net.add_route(
            NetRouteRule(
                rule_id="arm_http",
                host_pattern="api.arm.local",
                path_pattern="/",
                method="SEND",
                static_response=NetResponse(status_code=200, body=b"ARM64_PONG"),
            )
        )
        arch = Arm64ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = LinuxArm64OsEnv(sandbox=sb)
        os_env.initialize(emu)

        code_va = 0x410000
        data_va = 0x420000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        emu.memory.map(data_va, 0x2000, MemProt.RW)
        emu.memory.write_cstr(data_va + 0x00, "/proc/self/status")
        emu.memory.write_cstr(data_va + 0x40, "/proc/self/maps")
        emu.memory.write_u64(data_va + 0x80, 30)
        emu.memory.write_u64(data_va + 0x88, 0)
        sockaddr = struct.pack(">HH4B8x", 0x0200, 80, 10, 0, 0, 77)
        emu.memory.write(data_va + 0x100, sockaddr)
        http_req = b"GET /ping HTTP/1.1\r\nHost: api.arm.local\r\n\r\n"
        emu.memory.write(data_va + 0x140, http_req)

        asm = f"""
            movz x0, #0xFF9C
            sxtw x0, w0
            movz x1, #{data_va & 0xFFFF}
            movk x1, #{(data_va >> 16) & 0xFFFF}, lsl #16
            movz x2, #0
            movz x8, #56
            svc #0
            mov x19, x0

            mov x0, x19
            movz x1, #{(data_va + 0x200) & 0xFFFF}
            movk x1, #{((data_va + 0x200) >> 16) & 0xFFFF}, lsl #16
            movz x2, #256
            movz x8, #63
            svc #0

            mov x0, x19
            movz x8, #57
            svc #0

            movz x0, #0xFF9C
            sxtw x0, w0
            movz x1, #{(data_va + 0x40) & 0xFFFF}
            movk x1, #{((data_va + 0x40) >> 16) & 0xFFFF}, lsl #16
            movz x2, #0
            movz x8, #56
            svc #0
            mov x19, x0

            mov x0, x19
            movz x1, #{(data_va + 0x400) & 0xFFFF}
            movk x1, #{((data_va + 0x400) >> 16) & 0xFFFF}, lsl #16
            movz x2, #512
            movz x8, #63
            svc #0

            mov x0, x19
            movz x8, #57
            svc #0

            movz x0, #{(data_va + 0x80) & 0xFFFF}
            movk x0, #{((data_va + 0x80) >> 16) & 0xFFFF}, lsl #16
            movz x1, #0
            movz x8, #101
            svc #0

            movz x0, #1
            movz x1, #{(data_va + 0x90) & 0xFFFF}
            movk x1, #{((data_va + 0x90) >> 16) & 0xFFFF}, lsl #16
            movz x8, #113
            svc #0

            movz x0, #2
            movz x1, #1
            movz x2, #0
            movz x8, #198
            svc #0
            mov x20, x0

            mov x0, x20
            movz x1, #{(data_va + 0x100) & 0xFFFF}
            movk x1, #{((data_va + 0x100) >> 16) & 0xFFFF}, lsl #16
            movz x2, #16
            movz x8, #203
            svc #0

            mov x0, x20
            movz x1, #{(data_va + 0x140) & 0xFFFF}
            movk x1, #{((data_va + 0x140) >> 16) & 0xFFFF}, lsl #16
            movz x2, #{len(http_req)}
            movz x3, #0
            movz x4, #0
            movz x5, #0
            movz x8, #206
            svc #0

            mov x0, x20
            movz x1, #{(data_va + 0x700) & 0xFFFF}
            movk x1, #{((data_va + 0x700) >> 16) & 0xFFFF}, lsl #16
            movz x2, #256
            movz x3, #0
            movz x4, #0
            movz x5, #0
            movz x8, #207
            svc #0

            mov x0, x20
            movz x8, #57
            svc #0

            movz x0, #{(data_va + 0x900) & 0xFFFF}
            movk x0, #{((data_va + 0x900) >> 16) & 0xFFFF}, lsl #16
            movz x1, #16
            movz x2, #0
            movz x8, #278
            svc #0

            mrs x1, tpidr_el0
            ldr x0, [x1, #0x28]
            ret
        """
        emu.memory.write(code_va, assemble_arm64(asm, code_va))
        t0 = time.monotonic()
        stop = emu.call(code_va, (), abi="aapcs64")
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(stop.reason, StopReason.RETURNED)
        self.assertEqual(stop.return_value, 0x505249534D43414E)
        self.assertIn("TracerPid:\t0", emu.memory.read_cstr(data_va + 0x200))
        self.assertIn("linux_arm64_stack", emu.memory.read_cstr(data_va + 0x400))
        self.assertGreaterEqual(emu.memory.read_u64(data_va + 0x90), persona.base_epoch_seconds + 30)
        self.assertIn(b"ARM64_PONG", emu.memory.read(data_va + 0x700, 256))
        self.assertNotEqual(emu.memory.read(data_va + 0x900, 16), b"\x00" * 16)

    def test_linux_arm64_jni_register_natives(self) -> None:
        jar_bytes = build_minimal_jar([
            ClassSpec("com/demo/AuthArm", methods=[("verify", "(I)I", 0x0109), ("helper", "(I)I", 0x0009)])
        ])
        idx = JarMetadataIndex.from_jar_bytes(jar_bytes)
        arch = Arm64ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = LinuxArm64OsEnv()
        os_env.initialize(emu)
        jni = JniHostAbi(jar_index=idx)
        jni.install(emu, HostMode.CONCRETE)
        jni.register_java_stub("com/demo/AuthArm", "helper", "(I)I", lambda a: int(a[0]) * 4 + 3)

        code_va = 0x430000
        data_va = 0x431000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        emu.memory.map(data_va, 0x1000, MemProt.RW)
        emu.memory.write_cstr(data_va + 0x00, "com/demo/AuthArm")
        emu.memory.write_cstr(data_va + 0x20, "verify")
        emu.memory.write_cstr(data_va + 0x40, "(I)I")
        emu.memory.write_cstr(data_va + 0x60, "helper")
        emu.memory.write_u64(data_va + 0x100, data_va + 0x20)
        emu.memory.write_u64(data_va + 0x108, data_va + 0x40)
        emu.memory.write_u64(data_va + 0x110, code_va + 0x200)

        off_find = jni.vtable_offset("FindClass")
        off_reg = jni.vtable_offset("RegisterNatives")
        off_gsmid = jni.vtable_offset("GetStaticMethodID")
        off_call = jni.vtable_offset("CallStaticIntMethod")

        asm = f"""
            stp x29, x30, [sp, #-32]!
            stp x19, x20, [sp, #16]
            mov x19, x0

            ldr x8, [x19]
            ldr x9, [x8, #{off_find}]
            movz x1, #{data_va & 0xFFFF}
            movk x1, #{(data_va >> 16) & 0xFFFF}, lsl #16
            blr x9
            mov x20, x0

            mov x0, x19
            mov x1, x20
            movz x2, #{(data_va + 0x100) & 0xFFFF}
            movk x2, #{((data_va + 0x100) >> 16) & 0xFFFF}, lsl #16
            movz x3, #1
            ldr x8, [x19]
            ldr x9, [x8, #{off_reg}]
            blr x9

            mov x0, x19
            mov x1, x20
            movz x2, #{(data_va + 0x60) & 0xFFFF}
            movk x2, #{((data_va + 0x60) >> 16) & 0xFFFF}, lsl #16
            movz x3, #{(data_va + 0x40) & 0xFFFF}
            movk x3, #{((data_va + 0x40) >> 16) & 0xFFFF}, lsl #16
            ldr x8, [x19]
            ldr x9, [x8, #{off_gsmid}]
            blr x9

            mov x2, x0
            mov x0, x19
            mov x1, x20
            movz x3, #5
            ldr x8, [x19]
            ldr x9, [x8, #{off_call}]
            blr x9

            ldp x19, x20, [sp, #16]
            ldp x29, x30, [sp], #32
            ret
        """
        emu.memory.write(code_va, assemble_arm64(asm, code_va))
        stop = emu.call(code_va, (jni.env_ptr,), abi="aapcs64")
        self.assertEqual(stop.reason, StopReason.RETURNED)
        self.assertEqual(stop.return_value, 23)
        self.assertEqual(len(jni.discovered_bindings()), 1)
        self.assertEqual(jni.discovered_bindings()[0].java_owner, "com/demo/AuthArm")
        self.assertEqual(jni.discovered_bindings()[0].native_addr, code_va + 0x200)

    def test_linux_arm64_concolic_lift_replay_and_java_asm_e2e(self) -> None:
        base = 0x440000
        fn1 = assemble_arm64(
            """
            stp x29, x30, [sp, #-16]!
            mov x29, sp
            lsl w0, w0, #1
            add w0, w0, w1
            cmp w0, #20
            b.gt L_BIG
            mov w2, #0x33
            eor w0, w0, w2
            ldp x29, x30, [sp], #16
            ret
        L_BIG:
            sub w0, w0, #7
            ldp x29, x30, [sp], #16
            ret
            """,
            base,
        )
        fn2_addr = base + 0x80
        fn2 = assemble_arm64(
            """
            mov w2, w0
            mov w0, wzr
            mov w3, wzr
        L_LOOP:
            cmp w3, w2
            b.ge L_EXIT
            add w0, w0, w1
            eor w0, w0, w3
            add w3, w3, #1
            b L_LOOP
        L_EXIT:
            ret
            """,
            fn2_addr,
        )
        pad = struct.pack("<I", 0xD503201F) * ((0x80 - len(fn1)) // 4)
        blob = fn1 + pad + fn2

        arch = Arm64ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = LinuxArm64OsEnv()
        os_env.initialize(emu)
        emu.memory.map(base, 0x1000, MemProt.RWX)
        emu.memory.write(base, blob)

        concolic = ConcolicEngine(arch)
        cres = concolic.run_trace(emu, base, (12, 5))
        self.assertEqual(cres.return_value, 22)
        self.assertGreater(cres.self_check_passed, 0)
        self.assertEqual(cres.self_check_failed, 0)
        self.assertEqual(len(cres.decisions), 1)
        self.assertTrue(cres.decisions[0].taken)

        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            out_bundle = tdir / "bundle_arm64"
            summary = (
                PrismPipelineBuilder()
                .input_raw(blob, image_base=base)
                .arch("arm64")
                .os_env("linux-arm64")
                .host_abi("jni")
                .add_function("computeBranchArm64", base, param_count=2, java_owner="com/prism/e2e/LiftedArm64")
                .add_function("computeLoopArm64", fn2_addr, param_count=2, java_owner="com/prism/e2e/LiftedArm64")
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
