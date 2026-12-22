from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
import zipfile

from capstone import CS_ARCH_X86, CS_MODE_64, Cs

from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.cli.dsl import PrismPipelineBuilder
from prismdeobf.runtime import JarMetadataIndex, UnicornCpuBackend
from prismdeobf.runtime.os.win64 import Win64PeOsEnv
from prismdeobf.tmd.native_obf import ops_to_prism_v1
from prismdeobf.tmd.opaque_fold import encode_mov_imm_x64


def _build_synthetic_native_obf_jar() -> bytes:
    """用 javac 编译最小合法合成类，构造包含 native-obfuscator 注册模式的内存 JAR。"""
    import io

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "loader").mkdir()
        (root / "demo").mkdir()
        (root / "loader" / "Reg.java").write_text(
            "package loader;\n"
            "public final class Reg {\n"
            "    public static void reg(int id, Class<?> cls) {}\n"
            "}\n",
            encoding="utf-8",
        )
        (root / "loader" / "Hidden.java").write_text(
            "package loader;\n"
            "public final class Hidden {\n"
            "    public static void ___7_10(Class<?> cls) {}\n"
            "}\n",
            encoding="utf-8",
        )
        (root / "demo" / "Target.java").write_text(
            "package demo;\n"
            "public final class Target {\n"
            "    static {\n"
            "        loader.Reg.reg(7, Target.class);\n"
            "        loader.Hidden.___7_10(Target.class);\n"
            "    }\n"
            "    public static native int calc(int x);\n"
            "}\n",
            encoding="utf-8",
        )
        out_dir = root / "classes"
        out_dir.mkdir()
        srcs = [
            str(root / "loader" / "Reg.java"),
            str(root / "loader" / "Hidden.java"),
            str(root / "demo" / "Target.java"),
        ]
        res = subprocess.run(["javac", "-d", str(out_dir), *srcs], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"javac 失败: {res.stderr}")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for cls_file in sorted(out_dir.rglob("*.class")):
                zf.write(cls_file, cls_file.relative_to(out_dir).as_posix())
        return buf.getvalue()


class TestCrossPlatformReadiness(unittest.TestCase):
    def test_pure_python_mov_imm_encoder(self) -> None:
        cs = Cs(CS_ARCH_X86, CS_MODE_64)
        cases = [
            ("al", 0xAB, False, "mov al, 0xab"),
            ("r12b", 0x7F, False, "mov r12b, 0x7f"),
            ("sil", 0x12, False, "mov sil, 0x12"),
            ("eax", 0x80, True, "mov eax, -0x80"),
            ("r9d", 0xFF, False, "mov r9d, 0xff"),
            ("rax", 0x80, True, "mov rax, -0x80"),
            ("r15", 0x80, True, "mov r15, -0x80"),
            ("rdx", 0x33, False, "mov edx, 0x33"),
        ]
        for reg, val, signed, expected_prefix in cases:
            code = encode_mov_imm_x64(reg, val, signed=signed)
            insns = list(cs.disasm(code, 0x1000))
            self.assertEqual(len(insns), 1, f"failed for {reg} {val}")
            text = f"{insns[0].mnemonic} {insns[0].op_str}".lower()
            self.assertTrue(text.startswith(expected_prefix.split(",")[0]), f"{text} vs {expected_prefix}")

    def test_export_manifest_and_guest_initterm_thunk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "exports.json"
            manifest = {
                "schema": "prism.win64-exports.v1",
                "exports": {
                    "ntdll.dll": [["NtQueryInformationProcess", None], ["RtlAllocateHeap", None]],
                    "kernel32.dll": [["GetModuleHandleA", None], ["LoadLibraryA", None], ["GetProcAddress", None]],
                    "ucrtbase.dll": [["_initterm", None], ["_initterm_e", None], ["malloc", None]],
                },
                "syscalls": {"NtQueryInformationProcess": 0x19},
            }
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            emu = UnicornCpuBackend().create_emulator(X86_64ArchSpec())
            os_env = Win64PeOsEnv(probe_host_ntdll=False, export_manifest=mpath, keep_rwx_on_protect=True)
            os_env.initialize(emu)

            initterm_va = os_env.lookup_export("ucrtbase.dll", "_initterm")
            self.assertIsNotNone(initterm_va)
            assert initterm_va is not None

            code_va = os_env.alloc_guest_memory(emu, 0x100)
            emu.memory.protect(code_va, 0x1000, emu.memory.prot_of(code_va) | 4)  # type: ignore[operator]
            flag_va = os_env.alloc_guest_memory(emu, 16, zero=True)
            table_va = os_env.alloc_guest_memory(emu, 32, zero=True)
            fn_bytes = b"\x48\xB8" + struct.pack("<Q", flag_va) + b"\xC7\x00\x34\x12\x00\x00\xC3"
            emu.memory.write(code_va, fn_bytes)
            emu.memory.write_u64(table_va, code_va)
            res = emu.call(initterm_va, (table_va, table_va + 8))
            self.assertEqual(res.reason.name, "RETURNED")
            self.assertEqual(emu.memory.read_u32(flag_va), 0x1234)

    def test_heap_grows_beyond_initial_mapping(self) -> None:
        emu = UnicornCpuBackend().create_emulator(X86_64ArchSpec())
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu)
        ptr = os_env.alloc_guest_memory(emu, 512 * 1024, zero=False)
        emu.memory.write(ptr + 500_000, b"OKAY")
        self.assertEqual(emu.memory.read(ptr + 500_000, 4), b"OKAY")

    def test_ops_to_prism_v1_signed_float_bits_and_indy(self) -> None:
        neg_one_bits = struct.unpack("<Q", struct.pack("<d", -1.0))[0]
        ops = [
            ["LABEL", 0x1000],
            ["LDC", "double", neg_one_bits],
            ["INVOKEDYNAMIC", "foo", "()V", "pkg/Bsm", "bsm", "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/CallSite;", []],
            ["DRETURN"],
        ]
        blocks, tries = ops_to_prism_v1(ops, [[0, 3, 0x1000, "java/io/IOException"]], 0x1000)
        self.assertTrue(any(i.get("op") == "LDC_D_BITS" and int(i["value"]) < 0 for b in blocks for i in b["insns"]))  # type: ignore[arg-type,index]
        self.assertTrue(any(i.get("op") == "INVOKEDYNAMIC" for b in blocks for i in b["insns"]))  # type: ignore[index]
        self.assertEqual(len(tries), 1)

    def test_java_bridge_out_jar_with_nul_class_and_neg_double(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        bridge_dir = repo_root / "bridge" / "io" / "prismdeobf" / "bridge"
        m2 = Path.home() / ".m2" / "repository" / "org" / "ow2" / "asm"
        jars = [
            m2 / "asm" / "9.10.1" / "asm-9.10.1.jar",
            m2 / "asm-tree" / "9.10.1" / "asm-tree-9.10.1.jar",
            m2 / "asm-analysis" / "9.10.1" / "asm-analysis-9.10.1.jar",
            m2 / "asm-commons" / "9.10.1" / "asm-commons-9.10.1.jar",
            m2 / "asm-util" / "9.10.1" / "asm-util-9.10.1.jar",
        ]
        if not all(j.is_file() for j in jars):
            self.skipTest("ASM 9.10.1 jars not installed")
        cp = ";".join(str(j) for j in jars)
        with tempfile.TemporaryDirectory() as td:
            out_cls = Path(td) / "classes"
            out_cls.mkdir()
            srcs = [str(p) for p in sorted(bridge_dir.glob("*.java"))]
            r = subprocess.run(["javac", "-cp", cp, "-d", str(out_cls), *srcs], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

            neg_bits = struct.unpack("<q", struct.pack("<d", -3.25))[0]
            rec = {
                "schema": "prism.lift.v1",
                "owner": "pkg/\u0000Demo\u200e",
                "name": "negD",
                "desc": "()D",
                "access": 9,
                "strategy": "tmd-jvalue-stackify",
                "blocks": [{"label": "L_1000", "insns": [{"op": "LDC_D_BITS", "value": neg_bits}, {"op": "DRETURN"}]}],
                "tryCatches": [],
                "goldenTraces": [],
            }
            bundle = Path(td) / "lift_bundle.jsonl"
            bundle.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            out_jar = Path(td) / "out.jar"
            r2 = subprocess.run(
                ["java", "-cp", f"{out_cls};{cp}", "io.prismdeobf.bridge.DeobfuscatorMasterBridgeCli", "--bundle", str(bundle), "--out-jar", str(out_jar)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertIn("BRIDGE_OK classes=1 methods=1 verifiedTraces=0", r2.stdout)
            self.assertIn("JAR_VERIFY verifiedMethods=1 failedMethods=0", r2.stdout)
            with zipfile.ZipFile(out_jar) as zf:
                self.assertEqual(len(zf.namelist()), 1)

    def test_scan_native_obf_classes_synthetic_jar(self) -> None:
        jar_bytes = _build_synthetic_native_obf_jar()
        idx = JarMetadataIndex.from_jar_bytes(jar_bytes)
        loader, cmap = idx.scan_native_obf_classes()
        self.assertEqual(loader, ("loader/Reg", "reg", "(ILjava/lang/Class;)V"))
        self.assertIn("demo/Target", cmap)
        info = cmap["demo/Target"]
        self.assertEqual(info["id"], 7)
        self.assertEqual(info["hidden_owner"], "loader/Hidden")
        self.assertEqual(info["hidden_method"], "___7_10")
        self.assertEqual(len(info["natives"]), 1)  # type: ignore[arg-type]
        self.assertEqual(info["natives"][0]["name"], "calc")  # type: ignore[index]
        self.assertEqual(info["natives"][0]["desc"], "(I)I")  # type: ignore[index]

    def test_json_pipeline_config_without_pyyaml(self) -> None:
        from prismdeobf.fixtures import build_minimal_pe64

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pe_path = root / "mini.dll"
            out_dir = root / "out"
            # mov eax, ecx ; add eax, 5 ; ret
            code = b"\x89\xC8\x83\xC0\x05\xC3"
            built = build_minimal_pe64(code, exports={"AddFive": 0})
            pe_path.write_bytes(built.data)
            cfg = {
                "input": {
                    "binary": str(pe_path),
                    "functions": [
                        {"name": "AddFive", "entry_addr": hex(built.image_base + 0x1000), "metadata": {"java_owner": "demo/MathLib", "java_desc": "(I)I"}},
                    ],
                },
                "runtime": {"os_env": "win64-pe", "host_abi": None},
                "pipeline": {
                    "lift": {"order": ["stackframe-jvalue", "ssa-sym", "concolic-derive"], "router": "adaptive"},
                    "emit": {"out_dir": str(out_dir), "targets": [{"id": "emitter.jvm-lift-bundle"}]},
                },
            }
            cfg_path = root / "pipe.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            summary = PrismPipelineBuilder.from_config(cfg_path).run()
            self.assertTrue(summary.succeeded)
            self.assertTrue((out_dir / "lift_bundle.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
