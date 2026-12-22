from __future__ import annotations

import pathlib
import subprocess
import tempfile
import unittest

from prism_cli import PrismPipelineBuilder
from prism_sdk import assemble_x64


class JavaBridgeEndToEndTest(unittest.TestCase):
    def test_native_x64_to_prism_ir_to_jvm_class_verify_exec(self) -> None:
        root = pathlib.Path(__file__).resolve().parent.parent
        bridge_src = root / "bridges" / "deobfuscator-master-bridge" / "src"
        asm_root = pathlib.Path(r"C:\Users\13366\.m2\repository\org\ow2\asm")
        asm_jars = [
            asm_root / "asm" / "9.10.1" / "asm-9.10.1.jar",
            asm_root / "asm-tree" / "9.10.1" / "asm-tree-9.10.1.jar",
            asm_root / "asm-analysis" / "9.10.1" / "asm-analysis-9.10.1.jar",
            asm_root / "asm-commons" / "9.10.1" / "asm-commons-9.10.1.jar",
            asm_root / "asm-util" / "9.10.1" / "asm-util-9.10.1.jar",
        ]
        for jar in asm_jars:
            self.assertTrue(jar.is_file(), msg=f"缺少本地 ASM 依赖: {jar}")

        base = 0x180001000
        fn1_code = assemble_x64(
            """
            push rbp
            mov rbp, rsp
            mov eax, ecx
            shl eax, 1
            add eax, edx
            cmp eax, 20
            jg L_BIG
            xor eax, 0x33
            pop rbp
            ret
        L_BIG:
            sub eax, 7
            pop rbp
            ret
            """,
            base,
        )
        fn2_addr = base + 0x80
        fn2_code = assemble_x64(
            """
            mov eax, ecx
            imul eax, 5
            xor eax, edx
            shl eax, 2
            and eax, 3
            test eax, eax
            jz L_REAL
            mov eax, 9999
            ret
        L_REAL:
            mov eax, ecx
            add eax, edx
            xor eax, 0x19
            ret
            """,
            fn2_addr,
        )
        fn3_addr = base + 0x100
        fn3_code = assemble_x64(
            """
            xor eax, eax
            mov r8d, 0
        L_LOOP:
            cmp r8d, ecx
            jge L_EXIT
            add eax, edx
            xor eax, r8d
            add r8d, 1
            jmp L_LOOP
        L_EXIT:
            ret
            """,
            fn3_addr,
        )
        blob = fn1_code.ljust(0x80, b"\x90") + fn2_code.ljust(0x80, b"\x90") + fn3_code

        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            out_bundle = tdir / "bundle"
            out_bridge_bin = tdir / "bridge_classes"
            out_gen_classes = tdir / "gen_classes"
            out_bridge_bin.mkdir()
            out_gen_classes.mkdir()

            summary = (
                PrismPipelineBuilder()
                .input_raw(blob, image_base=base)
                .os_env("win64-pe")
                .host_abi("jni")
                .add_function("computeBranch", base, param_count=2, java_owner="com/prism/e2e/LiftedDemo")
                .add_function("computeOpaque", fn2_addr, param_count=2, java_owner="com/prism/e2e/LiftedDemo")
                .add_function("computeLoop", fn3_addr, param_count=2, java_owner="com/prism/e2e/LiftedDemo")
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

            java_files = sorted(str(p) for p in bridge_src.rglob("*.java"))
            cp = ";".join(str(j) for j in asm_jars)
            comp = subprocess.run(
                ["javac", "-encoding", "UTF-8", "-cp", cp, "-d", str(out_bridge_bin), *java_files],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, msg=comp.stderr + comp.stdout)

            run_cp = ";".join([str(out_bridge_bin), *(str(j) for j in asm_jars)])
            exec_res = subprocess.run(
                [
                    "java", "-Xverify:all", "-cp", run_cp,
                    "io.prismdeobf.bridge.DeobfuscatorMasterBridgeCli",
                    "--bundle", str(out_bundle / "lift_bundle.jsonl"),
                    "--out-classes", str(out_gen_classes),
                    "--verify-exec",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(exec_res.returncode, 0, msg=exec_res.stderr + exec_res.stdout)
            self.assertIn("BRIDGE_OK classes=1 methods=3 verifiedTraces=30", exec_res.stdout)
            self.assertTrue((out_gen_classes / "com" / "prism" / "e2e" / "LiftedDemo.class").is_file())


if __name__ == "__main__":
    unittest.main()
