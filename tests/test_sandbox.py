from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

from prismdeobf.api import (
    NetPolicyMode,
    NetRequest,
    NetResponse,
    NetRouteRule,
    SandboxEgressBlockedError,
    SandboxPolicy,
    VfsMount,
)
from prismdeobf.sandbox import (
    HostEgressGuard,
    IsolatedWorkerRunner,
    OfflineSandboxServiceImpl,
    REG_SZ,
    make_persona,
)


class SandboxUnitTest(unittest.TestCase):
    def test_persona_determinism_and_clock_warp(self) -> None:
        p1 = make_persona(12345)
        p2 = make_persona(12345)
        self.assertEqual(p1, p2)
        sb = OfflineSandboxServiceImpl(SandboxPolicy(persona=p1, max_single_warp_ms=600_000))
        t0 = sb.clock.now_epoch_ns()
        tsc0 = sb.clock.now_tsc()
        applied = sb.clock.warp_ms(300_000)
        self.assertEqual(applied, 300_000)
        self.assertEqual(sb.clock.now_epoch_ns() - t0, 300_000 * 1_000_000)
        self.assertGreater(sb.clock.now_tsc(), tsc0)

    def test_vfs_cow_traversal_and_linux_proc(self) -> None:
        sb = OfflineSandboxServiceImpl(
            SandboxPolicy(
                platform="windows",
                ro_mounts=(VfsMount(r"C:\App\sample.bin", inline_bytes=b"ORIGINAL"),),
            )
        )
        self.assertEqual(sb.vfs.read_file(r"C:\App\sample.bin"), b"ORIGINAL")
        sb.vfs.write_file(r"C:\App\sample.bin", b"MODIFIED")
        self.assertEqual(sb.vfs.read_file(r"C:\App\sample.bin"), b"MODIFIED")
        self.assertIsNone(sb.vfs.read_file(r"C:\App\..\..\Windows\win.ini"))
        self.assertTrue(sb.vfs.delete_file(r"C:\App\sample.bin"))
        self.assertFalse(sb.vfs.exists(r"C:\App\sample.bin"))
        self.assertTrue(len(sb.events("fs_denied")) >= 1)

        lsb = OfflineSandboxServiceImpl(SandboxPolicy(platform="linux", synthetic_proc=True))
        status = lsb.vfs.read_file("/proc/self/status")
        assert status is not None
        self.assertIn(b"TracerPid:\t0", status)
        r1 = lsb.vfs.read_file("/dev/urandom")
        r2 = lsb.vfs.read_file("/dev/urandom")
        self.assertEqual(len(r1 or b""), 32)
        self.assertNotEqual(r1, r2)

    def test_vreg_wow64_and_missing_audit(self) -> None:
        sb = OfflineSandboxServiceImpl(SandboxPolicy(platform="win32-pe"))
        guid = sb.vreg.query_value(r"HKLM\SOFTWARE\Microsoft\Cryptography", "MachineGuid")
        self.assertIsNotNone(guid)
        self.assertEqual(guid[0], REG_SZ)
        self.assertIsNone(sb.vreg.query_value(r"HKLM\SOFTWARE\Oracle\VirtualBox", "InstallDir"))
        self.assertEqual(len(sb.vreg.queried_missing_keys()), 1)

    def test_virtual_net_modes_and_snapshot_rollback(self) -> None:
        sb = OfflineSandboxServiceImpl(SandboxPolicy(net_mode=NetPolicyMode.MOCK_ROUTER))
        ip1 = sb.net.resolve_dns("auth.test.invalid")
        ip2 = sb.net.resolve_dns("auth.test.invalid")
        self.assertEqual(ip1, ip2)
        self.assertEqual(sb.net.host_for_ip(ip1), "auth.test.invalid")
        self.assertTrue(ip1.startswith("10.255."))

        sb.net.add_route(
            NetRouteRule(
                rule_id="auth-ok",
                host_pattern="*.test.invalid",
                path_pattern="/api/*",
                method="POST",
                handler=lambda req, svc: NetResponse(200, {"Content-Type": "application/json"}, b'{"ok":true}'),
            )
        )
        resp = sb.net.handle_request(NetRequest("winhttp", "https", ip1, 443, "POST", "/api/auth", body=b"{}"))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.body, b'{"ok":true}')

        snap = sb.save_state("clean")
        sb.vfs.write_file(r"C:\Temp\drop.bin", b"abc")
        sb.vreg.set_value(r"HKCU\Test", "K", REG_SZ, b"V\x00")
        sb.net.state["token"] = "xyz"
        sb.clock.warp_ms(50_000)

        sb.restore_state(snap)
        self.assertFalse(sb.vfs.exists(r"C:\Temp\drop.bin"))
        self.assertIsNone(sb.vreg.query_value(r"HKCU\Test", "K"))
        self.assertNotIn("token", sb.net.state)
        self.assertEqual(sb.clock.now_epoch_ns(), snap.clock_ns)

        with tempfile.TemporaryDirectory() as td:
            jpath = sb.net.export_jsonl(Path(td) / "sandbox_network.jsonl")
            self.assertTrue(jpath.is_file())
            record = json.loads(jpath.read_text(encoding="utf-8").strip())
            self.assertEqual(record["host"], "auth.test.invalid")

        # DROP_ALL 模式
        sb_drop = OfflineSandboxServiceImpl(SandboxPolicy(net_mode=NetPolicyMode.DROP_ALL))
        dresp = sb_drop.net.handle_request(NetRequest("ws2_32", "tcp", "1.2.3.4", 80, "GET"))
        self.assertEqual(dresp.drop_error, "CONNREFUSED")

    def test_host_egress_guard_blocks_network_and_dlopen(self) -> None:
        blocked: list[str] = []
        with HostEgressGuard(offline_strict=True, on_block=lambda ev, _d: blocked.append(ev)):
            with self.assertRaises(SandboxEgressBlockedError):
                socket.getaddrinfo("example.com", 443)
            with self.assertRaises(SandboxEgressBlockedError):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    s.connect(("1.1.1.1", 80))
                finally:
                    s.close()
            with self.assertRaises(SandboxEgressBlockedError):
                ctypes.CDLL("kernel32.dll")
        self.assertGreaterEqual(len(blocked), 3)

    def test_isolated_worker_job_object(self) -> None:
        runner = IsolatedWorkerRunner(memory_limit_mb=512, timeout_seconds=15.0)
        res = runner.run_python_code('import json; print(json.dumps({"isolated": True, "val": 42}))')
        self.assertTrue(res.ok, msg=res.stderr)
        self.assertEqual(res.payload, {"isolated": True, "val": 42})

    def test_host_egress_guard_strict_write_fs_and_proc_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            allowed = root / "allowed"
            denied = root / "denied"
            allowed.mkdir()
            denied.mkdir()
            blocked: list[str] = []

            # 未配置白名单 + deny_all_writes_when_empty=True：阻断写盘、文件系统变更、gethostbyname 与未授权进程
            with HostEgressGuard(
                offline_strict=True,
                deny_all_writes_when_empty=True,
                on_block=lambda ev, _d: blocked.append(ev),
            ):
                with self.assertRaises(SandboxEgressBlockedError):
                    (denied / "nope.txt").write_text("x", encoding="utf-8")
                with self.assertRaises(SandboxEgressBlockedError):
                    os.mkdir(denied / "sub")
                with self.assertRaises(SandboxEgressBlockedError):
                    os.remove(denied / "missing.txt")
                with self.assertRaises(SandboxEgressBlockedError):
                    socket.gethostbyname("example.com")
                with self.assertRaises(SandboxEgressBlockedError):
                    subprocess.Popen([sys.executable, "-c", "pass"])

            # 配置白名单：允许白名单目录写盘，阻断白名单外目录写盘
            with HostEgressGuard(
                offline_strict=True,
                allowed_write_dirs=(allowed,),
                deny_all_writes_when_empty=True,
                on_block=lambda ev, _d: blocked.append(ev),
            ):
                ok_file = allowed / "ok.txt"
                ok_file.write_text("allowed", encoding="utf-8")
                self.assertEqual(ok_file.read_text(encoding="utf-8"), "allowed")
                with self.assertRaises(SandboxEgressBlockedError):
                    (denied / "escape.txt").write_text("bad", encoding="utf-8")
                with self.assertRaises(SandboxEgressBlockedError):
                    os.mkdir(denied / "escape_dir")

            self.assertIn("open", blocked)
            self.assertIn("os.mkdir", blocked)
            self.assertIn("socket.gethostbyname", blocked)
            self.assertIn("subprocess.Popen", blocked)

    def test_isolated_worker_blocks_child_process_and_enforces_timeout(self) -> None:
        runner = IsolatedWorkerRunner(memory_limit_mb=512, timeout_seconds=10.0, max_active_processes=1)
        if sys.platform == "win32":
            spawn_res = runner.run_python_code(
                "import json, subprocess, sys\n"
                "try:\n"
                "    p = subprocess.Popen([sys.executable, '-I', '-c', 'pass'])\n"
                "    p.wait(timeout=5)\n"
                "    print(json.dumps({'spawned': True}))\n"
                "except Exception as exc:\n"
                "    print(json.dumps({'spawned': False, 'err': type(exc).__name__}))\n"
            )
            self.assertTrue(spawn_res.ok, msg=spawn_res.stderr)
            self.assertNotEqual(spawn_res.pid, os.getpid())
            self.assertEqual(spawn_res.payload and spawn_res.payload.get("spawned"), False)
            self.assertTrue(spawn_res.isolation_details.get("suspended_assign"))
            self.assertTrue(spawn_res.isolation_details.get("ui_restricted"))

        timeout_runner = IsolatedWorkerRunner(memory_limit_mb=512, timeout_seconds=0.8)
        t_res = timeout_runner.run_python_code("while True: pass")
        self.assertFalse(t_res.ok)
        self.assertTrue(t_res.timed_out)
        self.assertNotEqual(t_res.pid, os.getpid())


if __name__ == "__main__":
    unittest.main()
