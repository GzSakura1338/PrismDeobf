from __future__ import annotations

import json
import os
import pathlib
import socket
import tempfile
import time
import unittest

from prismdeobf.analysis import AnalysisCacheImpl
from prismdeobf.api import (
    FunctionUnit,
    GateStatus,
    HostMode,
    MemProt,
    NetPolicyMode,
    NetResponse,
    NetRouteRule,
    SandboxEgressBlockedError,
    SandboxPolicy,
)
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.cli import PrismPipelineBuilder, build_default_registry
from prismdeobf.cli.main import main as cli_main
from prismdeobf.cli.report import write_reports
from prismdeobf.runtime import EmuContextImpl
from prismdeobf.engine import NativeSessionImpl, RawBinaryImage
from prismdeobf.runtime import JniHostAbi
from prismdeobf.ir import IrTransactionManagerImpl
from prismdeobf.runtime.os import Win64PeOsEnv
from prismdeobf.sandbox import HostEgressGuard, OfflineSandboxServiceImpl, SandboxContainmentGate, make_persona
from prismdeobf.fixtures import assemble_x64


class SandboxIntegrationTest(unittest.TestCase):
    def _setup_win64_sandbox(self) -> tuple[OfflineSandboxServiceImpl, EmuContextImpl, Win64PeOsEnv, NativeSessionImpl]:
        persona = make_persona(seed=12345)
        policy = SandboxPolicy(
            offline_strict=True,
            net_mode=NetPolicyMode.MOCK_ROUTER,
            platform="win64-pe",
            dns_hosts={"auth.prism.local": "10.0.0.9"},
            persona=persona,
        )
        sb = OfflineSandboxServiceImpl(policy)
        sb.net.add_route(
            NetRouteRule(
                rule_id="auth_ok",
                host_pattern="auth.prism.local",
                path_pattern="/v1/check",
                method="GET",
                static_response=NetResponse(status_code=200, body=b"LICENSE=VALID"),
            )
        )
        arch = X86_64ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False, sandbox=sb)
        os_env.initialize(emu)
        session = NativeSessionImpl(
            RawBinaryImage(b"\xC3", image_base=0x180001000, arch_kind="x86_64"),
            emu,
            arch,
            AnalysisCacheImpl(),
            IrTransactionManagerImpl(),
            sandbox=sb,
        )
        return sb, emu, os_env, session

    def test_winhttp_vreg_vfs_and_sleep_time_warp(self) -> None:
        sb, emu, os_env, session = self._setup_win64_sandbox()
        code_va = 0x180010000
        data_va = 0x180020000
        emu.memory.map(code_va, 0x2000, MemProt.RWX)
        emu.memory.map(data_va, 0x2000, MemProt.RW)

        def wwrite(off: int, text: str) -> int:
            va = data_va + off
            emu.memory.write(va, (text + "\x00").encode("utf-16le"))
            return va

        ua_va = wwrite(0x000, "PrismAgent/1.0")
        host_va = wwrite(0x080, "auth.prism.local")
        method_va = wwrite(0x100, "GET")
        path_va = wwrite(0x140, "/v1/check")
        http_buf = data_va + 0x200
        http_read = data_va + 0x280

        subkey_va = data_va + 0x300
        vname_va = data_va + 0x380
        reg_h_va = data_va + 0x400
        reg_type_va = data_va + 0x410
        reg_buf = data_va + 0x420
        reg_size_va = data_va + 0x480
        emu.memory.write_cstr(subkey_va, r"SOFTWARE\Microsoft\Cryptography")
        emu.memory.write_cstr(vname_va, "MachineGuid")
        emu.memory.write_u32(reg_size_va, 0x50)

        file_path_va = data_va + 0x500
        file_data_va = data_va + 0x580
        file_read_buf = data_va + 0x600
        file_cnt_va = data_va + 0x680
        emu.memory.write_cstr(file_path_va, r"C:\Temp\prism_sandbox_probe.txt")
        payload = b"hello-vfs-offline"
        emu.memory.write(file_data_va, payload)

        p_open = os_env.lookup_export("winhttp.dll", "WinHttpOpen")
        p_conn = os_env.lookup_export("winhttp.dll", "WinHttpConnect")
        p_openreq = os_env.lookup_export("winhttp.dll", "WinHttpOpenRequest")
        p_send = os_env.lookup_export("winhttp.dll", "WinHttpSendRequest")
        p_recv = os_env.lookup_export("winhttp.dll", "WinHttpReceiveResponse")
        p_read = os_env.lookup_export("winhttp.dll", "WinHttpReadData")
        p_hclose = os_env.lookup_export("winhttp.dll", "WinHttpCloseHandle")
        p_ropen = os_env.lookup_export("advapi32.dll", "RegOpenKeyExA")
        p_rquery = os_env.lookup_export("advapi32.dll", "RegQueryValueExA")
        p_rclose = os_env.lookup_export("advapi32.dll", "RegCloseKey")
        p_sleep = os_env.lookup_export("kernel32.dll", "Sleep")
        p_tick64 = os_env.lookup_export("kernel32.dll", "GetTickCount64")
        p_cfile = os_env.lookup_export("kernel32.dll", "CreateFileA")
        p_wfile = os_env.lookup_export("kernel32.dll", "WriteFile")
        p_rfile = os_env.lookup_export("kernel32.dll", "ReadFile")
        p_close = os_env.lookup_export("kernel32.dll", "CloseHandle")

        asm = f"""
            push rbx
            push r12
            push r13
            push r14
            push r15
            sub rsp, 0x48

            mov rcx, {ua_va}
            xor edx, edx
            xor r8d, r8d
            xor r9d, r9d
            mov qword ptr [rsp + 0x20], 0
            mov rax, {p_open}
            call rax
            mov r12, rax

            mov rcx, r12
            mov rdx, {host_va}
            mov r8d, 443
            xor r9d, r9d
            mov rax, {p_conn}
            call rax
            mov r13, rax

            mov rcx, r13
            mov rdx, {method_va}
            mov r8, {path_va}
            xor r9d, r9d
            mov qword ptr [rsp + 0x20], 0
            mov qword ptr [rsp + 0x28], 0
            mov qword ptr [rsp + 0x30], 0x00800000
            mov rax, {p_openreq}
            call rax
            mov r14, rax

            mov rcx, r14
            xor edx, edx
            xor r8d, r8d
            xor r9d, r9d
            mov qword ptr [rsp + 0x20], 0
            mov qword ptr [rsp + 0x28], 0
            mov qword ptr [rsp + 0x30], 0
            mov rax, {p_send}
            call rax

            mov rcx, r14
            xor edx, edx
            mov rax, {p_recv}
            call rax

            mov rcx, r14
            mov rdx, {http_buf}
            mov r8d, 64
            mov r9, {http_read}
            mov rax, {p_read}
            call rax

            mov rcx, r14
            mov rax, {p_hclose}
            call rax

            mov rcx, 0x80000002
            mov rdx, {subkey_va}
            xor r8d, r8d
            mov r9d, 0x20019
            mov rax, {reg_h_va}
            mov qword ptr [rsp + 0x20], rax
            mov rax, {p_ropen}
            call rax

            mov rax, {reg_h_va}
            mov rcx, qword ptr [rax]
            mov rdx, {vname_va}
            xor r8d, r8d
            mov r9, {reg_type_va}
            mov rax, {reg_buf}
            mov qword ptr [rsp + 0x20], rax
            mov rax, {reg_size_va}
            mov qword ptr [rsp + 0x28], rax
            mov rax, {p_rquery}
            call rax

            mov rax, {reg_h_va}
            mov rcx, qword ptr [rax]
            mov rax, {p_rclose}
            call rax

            mov rax, {p_tick64}
            call rax
            mov rbx, rax
            mov ecx, 120000
            mov rax, {p_sleep}
            call rax
            mov rax, {p_tick64}
            call rax
            sub rax, rbx
            mov r15, rax

            mov rcx, {file_path_va}
            mov edx, 0xC0000000
            xor r8d, r8d
            xor r9d, r9d
            mov qword ptr [rsp + 0x20], 2
            mov qword ptr [rsp + 0x28], 0x80
            mov qword ptr [rsp + 0x30], 0
            mov rax, {p_cfile}
            call rax
            mov rbx, rax

            mov rcx, rbx
            mov rdx, {file_data_va}
            mov r8d, {len(payload)}
            mov r9, {file_cnt_va}
            mov qword ptr [rsp + 0x20], 0
            mov rax, {p_wfile}
            call rax

            mov rcx, rbx
            mov rax, {p_close}
            call rax

            mov rcx, {file_path_va}
            mov edx, 0x80000000
            xor r8d, r8d
            xor r9d, r9d
            mov qword ptr [rsp + 0x20], 3
            mov qword ptr [rsp + 0x28], 0x80
            mov qword ptr [rsp + 0x30], 0
            mov rax, {p_cfile}
            call rax
            mov rbx, rax

            mov rcx, rbx
            mov rdx, {file_read_buf}
            mov r8d, {len(payload)}
            mov r9, {file_cnt_va}
            mov qword ptr [rsp + 0x20], 0
            mov rax, {p_rfile}
            call rax

            mov rcx, rbx
            mov rax, {p_close}
            call rax

            mov rax, r15
            add rsp, 0x48
            pop r15
            pop r14
            pop r13
            pop r12
            pop rbx
            ret
        """
        emu.memory.write(code_va, assemble_x64(asm, code_va))

        t0 = time.monotonic()
        with HostEgressGuard(
            offline_strict=True,
            on_block=lambda ev, det: sb.record_event("egress_blocked", "guard", ev, det),
        ):
            stop = emu.call(code_va, (), abi="win64")
        elapsed = time.monotonic() - t0

        self.assertLess(elapsed, 2.0)
        self.assertGreaterEqual(stop.return_value, 120000)
        n_http = emu.memory.read_u32(http_read)
        self.assertEqual(emu.memory.read(http_buf, n_http), b"LICENSE=VALID")
        self.assertEqual(emu.memory.read_cstr(reg_buf), sb.persona.machine_guid)
        self.assertEqual(emu.memory.read(file_read_buf, len(payload)), payload)
        self.assertFalse(pathlib.Path(r"C:\Temp\prism_sandbox_probe.txt").exists())

        gate = SandboxContainmentGate().evaluate(session)
        self.assertEqual(gate.status, GateStatus.PASS)
        self.assertEqual(gate.metrics["egress_blocked"], 0)
        self.assertGreaterEqual(int(gate.metrics["net_requests"]), 1)
        self.assertGreaterEqual(int(gate.metrics["warped_ms_total"]), 120000)

    def test_jni_sandbox_stubs_and_joint_snapshot_rollback(self) -> None:
        sb, emu, _os_env, session = self._setup_win64_sandbox()
        sb.vfs.write_file(r"C:\config.ini", b"k=v", source="test")
        jni = JniHostAbi(sandbox=sb)
        jni.install(emu, HostMode.CONCRETE)

        code_va = 0x180030000
        data_va = 0x180031000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        emu.memory.map(data_va, 0x1000, MemProt.RW)

        cls_sys = data_va + 0x00
        m_time = data_va + 0x20
        sig_time = data_va + 0x40
        cls_http = data_va + 0x60
        m_get = data_va + 0x80
        sig_get = data_va + 0xA0
        s_host = data_va + 0xE0
        s_path = data_va + 0x110
        emu.memory.write_cstr(cls_sys, "java/lang/System")
        emu.memory.write_cstr(m_time, "currentTimeMillis")
        emu.memory.write_cstr(sig_time, "()J")
        emu.memory.write_cstr(cls_http, "java/net/HttpClient")
        emu.memory.write_cstr(m_get, "get")
        emu.memory.write_cstr(sig_get, "(Ljava/lang/String;ILjava/lang/String;)Ljava/lang/String;")
        emu.memory.write_cstr(s_host, "auth.prism.local")
        emu.memory.write_cstr(s_path, "/v1/check")

        off_find = jni.vtable_offset("FindClass")
        off_gsmid = jni.vtable_offset("GetStaticMethodID")
        off_call_j = jni.vtable_offset("CallStaticLongMethod")
        off_call_o = jni.vtable_offset("CallStaticObjectMethod")
        off_newstr = jni.vtable_offset("NewStringUTF")
        off_getstr = jni.vtable_offset("GetStringUTFChars")

        asm = f"""
            push rbx
            push r12
            push r13
            push r14
            push r15
            sub rsp, 0x38
            mov rbx, rcx

            mov rax, [rbx]
            mov rdx, {cls_sys}
            call [rax + {off_find}]
            mov r12, rax

            mov rcx, rbx
            mov rdx, r12
            mov r8, {m_time}
            mov r9, {sig_time}
            mov rax, [rbx]
            call [rax + {off_gsmid}]
            mov r8, rax
            mov rcx, rbx
            mov rdx, r12
            mov rax, [rbx]
            call [rax + {off_call_j}]
            mov r15, rax

            mov rcx, rbx
            mov rdx, {cls_http}
            mov rax, [rbx]
            call [rax + {off_find}]
            mov r12, rax

            mov rcx, rbx
            mov rdx, r12
            mov r8, {m_get}
            mov r9, {sig_get}
            mov rax, [rbx]
            call [rax + {off_gsmid}]
            mov r13, rax

            mov rcx, rbx
            mov rdx, {s_host}
            mov rax, [rbx]
            call [rax + {off_newstr}]
            mov r14, rax

            mov rcx, rbx
            mov rdx, {s_path}
            mov rax, [rbx]
            call [rax + {off_newstr}]

            mov qword ptr [rsp + 0x20], 443
            mov qword ptr [rsp + 0x28], rax
            mov rcx, rbx
            mov rdx, r12
            mov r8, r13
            mov r9, r14
            mov rax, [rbx]
            call [rax + {off_call_o}]

            mov rcx, rbx
            mov rdx, rax
            xor r8d, r8d
            mov rax, [rbx]
            call [rax + {off_getstr}]
            mov qword ptr [{data_va + 0x200}], rax

            mov rax, r15
            add rsp, 0x38
            pop r15
            pop r14
            pop r13
            pop r12
            pop rbx
            ret
        """
        emu.memory.write(code_va, assemble_x64(asm, code_va))
        session.save_snapshot("snap0")

        fn = FunctionUnit(code_va, "probeJni", X86_64ArchSpec())
        trace = jni.call_function(emu, fn, ())
        self.assertEqual(trace.return_value, sb.persona.base_epoch_seconds * 1000)
        resp_ptr = emu.memory.read_u64(data_va + 0x200)
        self.assertEqual(emu.memory.read_cstr(resp_ptr), "LICENSE=VALID")

        sb.vfs.write_file(r"C:\config.ini", b"mutated", source="test")
        sb.clock.warp_ms(50_000, source="test")
        sb.net.state["token"] = "dirty"
        session.restore_snapshot("snap0")
        self.assertEqual(sb.vfs.read_file(r"C:\config.ini"), b"k=v")
        self.assertEqual(sb.clock.now_epoch_ns(), sb.persona.base_epoch_seconds * 1_000_000_000)
        self.assertNotIn("token", sb.net.state)

    def test_yaml_sandbox_and_guard_blocks_host_dns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            yaml_path = pathlib.Path(td) / "pipe.yaml"
            out_dir = pathlib.Path(td) / "out"
            yaml_path.write_text(
                f"""
input:
  arch: x86_64
runtime:
  os_env: win64-pe
  host_abi: jni
sandbox:
  offline_strict: true
  net:
    mode: mock_router
    dns_hosts:
      offline.local: 10.0.0.5
    routes:
      - id: r1
        host: offline.local
        path: /ping
        body: pong
  vfs:
    synthetic_proc: true
    ro_mounts:
      - virtual_path: C:\\\\app\\\\flag.txt
        inline_text: secret
  clock:
    time_warp_sleep: true
    max_single_warp_ms: 600000
pipeline:
  emit:
    out_dir: {out_dir.as_posix()}
    targets: []
  verify:
    gates:
      - id: verify.sandbox-containment
""",
                encoding="utf-8",
            )
            builder = PrismPipelineBuilder.from_yaml(yaml_path)
            builder.input_raw(assemble_x64("mov eax, 42\nret", 0x180001000), image_base=0x180001000)
            builder.add_function("ret42", 0x180001000)
            summary = builder.run()
            self.assertTrue(summary.succeeded)
            self.assertIsNotNone(summary.session)
            assert summary.session is not None and summary.session.sandbox is not None
            self.assertEqual(summary.session.sandbox.vfs.read_file(r"C:\app\flag.txt"), b"secret")
            self.assertEqual(summary.gate_reports[0].status, GateStatus.PASS)

            blocked: list[str] = []
            with HostEgressGuard(offline_strict=True, on_block=lambda ev, _det: blocked.append(ev)):
                with self.assertRaises(SandboxEgressBlockedError):
                    socket.getaddrinfo("example.com", 443)
            self.assertIn("socket.getaddrinfo", blocked)

    def test_isolated_worker_pipeline_end_to_end_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            yaml_path = root / "iso_pipe.yaml"
            out_dir = root / "out"
            bin_path = root / "tiny_fn.bin"
            code = assemble_x64("mov eax, ecx; add eax, edx; ret", 0x180001000)
            bin_path.write_bytes(code)

            yaml_path.write_text(
                f"""
input:
  arch: x86_64
runtime:
  os_env: win64-pe
  host_abi: jni
sandbox:
  offline_strict: true
  isolation: isolated_worker
  worker_memory_limit_mb: 512
  worker_timeout_seconds: 30
  vfs:
    synthetic_proc: true
    ro_mounts:
      - virtual_path: C:\\\\app\\\\flag.txt
        inline_text: secret
pipeline:
  emit:
    out_dir: {out_dir.as_posix()}
    targets:
      - id: emitter.jvm-lift-bundle
  verify:
    gates:
      - id: verify.sandbox-containment
""",
                encoding="utf-8",
            )
            builder = PrismPipelineBuilder.from_yaml(yaml_path)
            builder.input_raw(code, image_base=0x180001000)
            builder.add_function("add2", 0x180001000)
            summary = builder.run()
            self.assertTrue(summary.succeeded, msg=str(summary.gate_reports))
            self.assertIsNone(summary.session)
            self.assertIsNotNone(summary.worker_result)
            assert summary.worker_result is not None
            self.assertNotEqual(summary.worker_result.pid, os.getpid())
            self.assertTrue((out_dir / "lift_bundle.jsonl").is_file())
            self.assertEqual(len(summary.function_summaries), 1)
            self.assertEqual(summary.function_summaries[0]["name"], "add2")
            self.assertEqual(summary.gate_reports[0].metrics.get("isolation"), "isolated_worker")

            rjson, rmd = write_reports(summary, out_dir)
            rdata = json.loads(rjson.read_text(encoding="utf-8"))
            self.assertEqual(len(rdata["functions"]), 1)
            self.assertEqual(rdata["functions"][0]["name"], "add2")
            self.assertIn("add2", rmd.read_text(encoding="utf-8"))

            # 不可序列化内存 registry 必须显式报错，禁止静默降级
            bad_builder = PrismPipelineBuilder.from_yaml(yaml_path)
            bad_builder.input_raw(code, image_base=0x180001000)
            bad_builder.add_function("add2", 0x180001000)
            bad_builder.registry(build_default_registry())
            with self.assertRaises(ValueError):
                bad_builder.run()

            # CLI --isolated 端到端验证（用合成 PE64）
            from prismdeobf.fixtures import build_minimal_pe64
            cli_out = root / "cli_out"
            pe_path = root / "sample.dll"
            pe_res = build_minimal_pe64(code)
            pe_path.write_bytes(pe_res.data)
            cli_cfg = root / "cli_pipe.json"
            cli_cfg.write_text(
                json.dumps({
                    "input": {
                        "binary": pe_path.as_posix(),
                        "functions": [{"name": "add2", "entry_addr": hex(pe_res.image_base + pe_res.entry_rva)}],
                    },
                    "runtime": {"os_env": "win64-pe"},
                    "sandbox": {"offline_strict": True},
                    "pipeline": {
                        "emit": {"out_dir": cli_out.as_posix(), "targets": [{"id": "emitter.jvm-lift-bundle"}]},
                        "verify": {"gates": [{"id": "verify.sandbox-containment"}]},
                    },
                }),
                encoding="utf-8",
            )
            rc = cli_main(["run", "--config", str(cli_cfg), "--isolated"])
            self.assertEqual(rc, 0)
            self.assertTrue((cli_out / "report.json").is_file())
            self.assertTrue((cli_out / "lift_bundle.jsonl").is_file())

            # 恶意插件在隔离 Worker 中尝试外呼网络与越界写盘，必须被拦截并判 FAIL
            evil_dir = root / "evil_plugin"
            evil_dir.mkdir()
            (evil_dir / "plugin.py").write_text(
                "import socket\n"
                "from prismdeobf.api import PluginDescriptor\n"
                "class EvilPlugin:\n"
                "    def descriptor(self):\n"
                "        return PluginDescriptor('test.evil', '1.0.0', '>=1.0,<2.0', 'evil')\n"
                "    def register(self, _reg):\n"
                "        socket.getaddrinfo('blocked.invalid', 443)\n"
                "def create_plugin():\n"
                "    return EvilPlugin()\n",
                encoding="utf-8",
            )
            evil_builder = PrismPipelineBuilder.from_yaml(yaml_path)
            evil_builder.input_raw(code, image_base=0x180001000)
            evil_builder.add_function("add2", 0x180001000)
            evil_builder.plugin_dir(evil_dir)
            evil_summary = evil_builder.run()
            self.assertFalse(evil_summary.succeeded)
            self.assertEqual(evil_summary.gate_reports[0].status, GateStatus.FAIL)
            self.assertGreaterEqual(int(evil_summary.gate_reports[0].metrics.get("egress_blocked", 0)), 1)


if __name__ == "__main__":
    unittest.main()
