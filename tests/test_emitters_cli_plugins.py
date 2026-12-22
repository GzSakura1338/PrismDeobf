from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import pefile

from prismdeobf.cli import PrismPipelineBuilder, main as cli_main, write_reports
from prismdeobf.fixtures import assemble_x64, build_xor_packed_pe64


class EmittersCliAndPluginsTest(unittest.TestCase):
    def test_yaml_pipeline_with_demo_plugin_and_all_emitters(self) -> None:
        root = pathlib.Path(__file__).resolve().parent.parent
        demo_dir = root / "examples" / "demo-plugin"
        oep_code = assemble_x64(
            """
            mov eax, ecx
            shl eax, 1
            add eax, edx
            xor eax, 0x2A
            ret
            """,
            0x180001000,
        )
        pe_res = build_xor_packed_pe64(oep_code, xor_key=0x44)

        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            dll_path = tdir / "packed.dll"
            dll_path.write_bytes(pe_res.data)
            out_dir = tdir / "out"
            cfg_path = tdir / "pipeline.yaml"
            cfg_path.write_text(
                f"""
schema_version: 1
input:
  binary: "{dll_path.as_posix()}"
  arch: "x86_64"
  functions:
    - name: "calcSecret"
      entry_addr: "0x180001000"
      metadata:
        param_count: 2
        java_owner: "com/demo/NativeCalc"
runtime:
  os_env: "win64-pe"
  host_abi: "jni"
plugins:
  directories:
    - "{demo_dir.as_posix()}"
pipeline:
  unpack:
    - id: "demo.xor-unpack"
  lift:
    router: "adaptive"
    order: ["stackframe-jvalue", "ssa-sym", "regweb-unroll", "concolic-derive"]
    ir_passes:
      - id: "ir.const-and-knownbits-fold"
      - id: "ir.peephole"
      - id: "ir.stack-forwarding"
      - id: "ir.liveness-coloring"
  emit:
    out_dir: "{out_dir.as_posix()}"
    targets:
      - id: "emitter.jvm-lift-bundle"
      - id: "emitter.unpacked-pe"
      - id: "emitter.ida-sync"
      - id: "emitter.pseudo-c"
  verify:
    gates:
      - id: "verify.replay-golden-traces"
      - id: "verify.unresolved-api-audit"
""",
                encoding="utf-8",
            )

            rc = cli_main(["run", "--config", str(cfg_path)])
            self.assertEqual(rc, 0)

            for fname in ("lift_bundle.jsonl", "golden_traces.jsonl", "manifest.json", "unpacked.dll", "ida_sync.json", "apply_ida.py", "lifted.c", "report.json", "report.md"):
                self.assertTrue((out_dir / fname).is_file(), msg=f"缺少输出文件: {fname}")

            unpacked_pe = pefile.PE(str(out_dir / "unpacked.dll"))
            self.assertEqual(unpacked_pe.OPTIONAL_HEADER.AddressOfEntryPoint, 0x1000)
            unpacked_pe.close()

            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], "prism.lift.v1")
            self.assertEqual(manifest["functionCount"], 1)

            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["succeeded"])
            self.assertEqual(report["gates"][0]["status"], "PASS")

            # 测试 verify-bundle / inspect / plugins 子命令
            self.assertEqual(cli_main(["verify-bundle", str(out_dir)]), 0)
            self.assertEqual(cli_main(["inspect", str(dll_path)]), 0)
            self.assertEqual(cli_main(["plugins", "--plugins-dir", str(demo_dir)]), 0)


if __name__ == "__main__":
    unittest.main()
