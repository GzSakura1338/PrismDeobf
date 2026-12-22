from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock
import zipfile

from prismdeobf.cli import PrismPipelineBuilder
from prismdeobf.emitters.java_bridge import compile_bridge_classes, find_asm_jars, patch_native_obf_jar
from prismdeobf.fixtures import assemble_x64


class JavaBridgeEndToEndTest(unittest.TestCase):
    def test_native_x64_to_prism_ir_to_jvm_class_verify_exec(self) -> None:
        try:
            asm_jars = find_asm_jars(include_commons=True)
        except FileNotFoundError as exc:
            self.skipTest(str(exc))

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

            out_bridge_bin, asm_jars = compile_bridge_classes(asm_jars=asm_jars)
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

    def test_java_bridge_cache_and_native_obf_jar_patcher_e2e(self) -> None:
        try:
            asm_jars = find_asm_jars()
        except FileNotFoundError as exc:
            self.skipTest(str(exc))
        self.assertGreaterEqual(len(asm_jars), 4)

        # 验证 compile_bridge_classes 第二次调用命中缓存，不重复调用 javac
        cls_dir_1, _ = compile_bridge_classes(asm_jars=asm_jars)
        with mock.patch("subprocess.run", side_effect=AssertionError("命中缓存时不应重复调用 javac")):
            cls_dir_2, _ = compile_bridge_classes(asm_jars=asm_jars)
        self.assertEqual(cls_dir_1, cls_dir_2)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src_dir = root / "src"
            bin_dir = root / "bin"
            (src_dir / "my" / "loader").mkdir(parents=True)
            (src_dir / "com" / "demo").mkdir(parents=True)
            bin_dir.mkdir(parents=True)

            loader_java = src_dir / "my" / "loader" / "L.java"
            loader_java.write_text(
                "package my.loader;\n"
                "public final class L {\n"
                "    public static void ___(int id, Class<?> cls) {\n"
                "        throw new AssertionError(\"loader hook should be stripped\");\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            target_java = src_dir / "com" / "demo" / "Target.java"
            target_java.write_text(
                "package com.demo;\n"
                "public final class Target {\n"
                "    static { my.loader.L.___(0, Target.class); }\n"
                "    public static native int add(int a, int b);\n"
                "    public static void main(String[] args) { System.out.println(add(17, 25)); }\n"
                "}\n",
                encoding="utf-8",
            )
            javac_res = subprocess.run(
                ["javac", "-encoding", "UTF-8", "-d", str(bin_dir), str(loader_java), str(target_java)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(javac_res.returncode, 0, msg=javac_res.stderr + javac_res.stdout)

            src_jar = root / "src.jar"
            with zipfile.ZipFile(src_jar, "w") as zf:
                for cf in sorted(bin_dir.rglob("*.class")):
                    zf.write(cf, cf.relative_to(bin_dir).as_posix())

            bundle_path = root / "lift_bundle.jsonl"
            rec = {
                "schema": "prism.lift.v1",
                "owner": "com/demo/Target",
                "name": "add",
                "desc": "(II)I",
                "access": 9,
                "strategy": "tmd-jvalue-stackify",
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
                "goldenTraces": [],
            }
            bundle_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

            out_jar = root / "out.jar"
            patch_res = patch_native_obf_jar(
                src_jar,
                bundle_path,
                out_jar,
                loader_class="my/loader/L",
                remove_entries=("my/loader/L.class",),
                asm_jars=asm_jars,
            )
            self.assertTrue(patch_res.succeeded, msg=patch_res.stdout + patch_res.stderr)
            self.assertTrue(out_jar.is_file())
            self.assertIn("清理<clinit>=1", patch_res.stdout)
            self.assertIn("剩余native=0", patch_res.stdout)
            self.assertIn("BasicVerifier失败=0", patch_res.stdout)

            run_res = subprocess.run(
                ["java", "-Xverify:all", "-cp", str(out_jar), "com.demo.Target"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(run_res.returncode, 0, msg=run_res.stderr + run_res.stdout)
            self.assertEqual(run_res.stdout.strip(), "42")


if __name__ == "__main__":
    unittest.main()
