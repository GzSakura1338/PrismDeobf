from __future__ import annotations

from dataclasses import dataclass, field
import struct
from typing import Optional

from prismdeobf.api.emu import AbiArgs, EmuContext
from prismdeobf.api.sandbox import NetRequest, SandboxService


@dataclass
class _HttpHandle:
    kind: str  # "session" | "conn" | "req"
    host: str = ""
    port: int = 80
    method: str = "GET"
    path: str = "/"
    secure: bool = False
    response_body: bytes = b""
    response_offset: int = 0
    response_status: int = 0
    headers: dict[str, str] = field(default_factory=dict)


class WinSandboxApiBridge:
    """Win32/Win64 共享的离线沙盒 API 处理器（WinHTTP / ws2_32 / 文件 / 注册表 / 时间 / 环境变量）。"""

    def __init__(self, sandbox: SandboxService, *, ptr_size: int = 8) -> None:
        self.sb = sandbox
        self.ptr_size = ptr_size
        self._http_handles: dict[int, _HttpHandle] = {}
        self._next_http = 0x50000
        self._reg_handles: dict[int, str] = {
            0x80000000: "HKCR",
            0x80000001: "HKCU",
            0x80000002: "HKLM",
            0x80000003: "HKU",
        }
        self._next_reg = 0x60000

    def _read_ptr(self, emu: EmuContext, addr: int) -> int:
        return emu.memory.read_u64(addr) if self.ptr_size == 8 else emu.memory.read_u32(addr)

    def _write_ptr(self, emu: EmuContext, addr: int, val: int) -> None:
        if self.ptr_size == 8:
            emu.memory.write_u64(addr, val)
        else:
            emu.memory.write_u32(addr, val)

    def _read_text(self, emu: EmuContext, ptr: int, wide: bool) -> str:
        if ptr == 0:
            return ""
        return emu.memory.read_wstr(ptr) if wide else emu.memory.read_cstr(ptr)

    # ---- 时间与 Sleep ----
    def sleep(self, emu: EmuContext, args: AbiArgs) -> int:
        ms = args.u32(0)
        self.sb.clock.warp_ms(ms, source="win_sleep")
        emu.virtual_tsc = self.sb.clock.now_tsc()
        return 0

    def tick_count(self, emu: EmuContext, _args: AbiArgs) -> int:
        self.sb.clock.sync_from_emu_tsc(emu.virtual_tsc)
        return (self.sb.clock.now_epoch_ns() // 1_000_000) & 0xFFFFFFFF

    def tick_count64(self, emu: EmuContext, _args: AbiArgs) -> int:
        self.sb.clock.sync_from_emu_tsc(emu.virtual_tsc)
        return self.sb.clock.now_epoch_ns() // 1_000_000

    def qpc(self, emu: EmuContext, args: AbiArgs) -> int:
        self.sb.clock.sync_from_emu_tsc(emu.virtual_tsc)
        out = args.u64(0)
        if out:
            emu.memory.write_u64(out, self.sb.clock.now_tsc())
        return 1

    # ---- 文件 VFS ----
    def create_file(self, emu: EmuContext, args: AbiArgs, *, wide: bool = False) -> int:
        path = self._read_text(emu, args.u64(0), wide)
        access = args.u32(1)
        creation = args.u32(4)
        writable = bool(access & 0x40000000) or creation in (1, 2, 4)
        h = self.sb.vfs.open_handle(path, writable=writable, source="win_file")  # type: ignore[attr-defined]
        return h if h > 0 else (0xFFFFFFFFFFFFFFFF if self.ptr_size == 8 else 0xFFFFFFFF)

    def read_file(self, emu: EmuContext, args: AbiArgs) -> int:
        h = args.u32(0)
        buf = args.u64(1)
        to_read = args.u32(2)
        out_read = args.u64(3)
        data = self.sb.vfs.read_handle(h, to_read, source="win_file")  # type: ignore[attr-defined]
        if data and buf:
            emu.memory.write(buf, data)
        if out_read:
            emu.memory.write_u32(out_read, len(data))
        return 1 if self.sb.vfs.get_handle(h) is not None else 0  # type: ignore[attr-defined]

    def write_file(self, emu: EmuContext, args: AbiArgs) -> int:
        h = args.u32(0)
        buf = args.u64(1)
        size = args.u32(2)
        out_written = args.u64(3)
        data = emu.memory.read(buf, size) if size > 0 and buf else b""
        n = self.sb.vfs.write_handle(h, data, source="win_file")  # type: ignore[attr-defined]
        if out_written:
            emu.memory.write_u32(out_written, n)
        return 1 if n > 0 or size == 0 else 0

    def close_handle(self, _emu: EmuContext, args: AbiArgs) -> int:
        h = args.u32(0)
        if h in self._http_handles:
            del self._http_handles[h]
            return 1
        return 1 if self.sb.vfs.close_handle(h) else 1  # type: ignore[attr-defined]

    # ---- 注册表与环境变量 ----
    def reg_open_key(self, emu: EmuContext, args: AbiArgs, *, wide: bool = False) -> int:
        root = args.u32(0)
        sub = self._read_text(emu, args.u64(1), wide)
        out_ptr = args.u64(4)
        base_name = self._reg_handles.get(root, "HKLM")
        full = f"{base_name}\\{sub}" if sub else base_name
        h = self._next_reg
        self._next_reg += 1
        self._reg_handles[h] = full
        if out_ptr:
            self._write_ptr(emu, out_ptr, h)
        return 0

    def reg_query_value(self, emu: EmuContext, args: AbiArgs, *, wide: bool = False) -> int:
        h = args.u32(0)
        vname = self._read_text(emu, args.u64(1), wide)
        type_ptr = args.u64(3)
        data_ptr = args.u64(4)
        size_ptr = args.u64(5)
        key_path = self._reg_handles.get(h, "HKLM")
        found = self.sb.vreg.query_value(key_path, vname)
        if found is None:
            return 2  # ERROR_FILE_NOT_FOUND
        rtype, raw = found
        if wide and rtype == 1:
            txt = raw.rstrip(b"\x00").decode("utf-8", errors="replace")
            raw = (txt + "\x00").encode("utf-16le")
        if type_ptr:
            emu.memory.write_u32(type_ptr, rtype)
        if size_ptr:
            cap = emu.memory.read_u32(size_ptr)
            emu.memory.write_u32(size_ptr, len(raw))
            if data_ptr and cap >= len(raw):
                emu.memory.write(data_ptr, raw)
        elif data_ptr:
            emu.memory.write(data_ptr, raw)
        return 0

    def reg_set_value(self, emu: EmuContext, args: AbiArgs, *, wide: bool = False) -> int:
        h = args.u32(0)
        vname = self._read_text(emu, args.u64(1), wide)
        rtype = args.u32(3)
        data_ptr = args.u64(4)
        size = args.u32(5)
        raw = emu.memory.read(data_ptr, size) if data_ptr and size > 0 else b""
        self.sb.vreg.set_value(self._reg_handles.get(h, "HKLM"), vname, rtype, raw)
        return 0

    def reg_close_key(self, _emu: EmuContext, args: AbiArgs) -> int:
        h = args.u32(0)
        if h >= 0x60000:
            self._reg_handles.pop(h, None)
        return 0

    def get_env_var(self, emu: EmuContext, args: AbiArgs, *, wide: bool = False) -> int:
        name = self._read_text(emu, args.u64(0), wide)
        buf = args.u64(1)
        cap = args.u32(2)
        val = self.sb.venv.get(name) if hasattr(self.sb, "venv") else None  # type: ignore[attr-defined]
        if val is None:
            return 0
        encoded = (val + "\x00").encode("utf-16le" if wide else "utf-8")
        if buf and cap >= len(val) + 1:
            emu.memory.write(buf, encoded)
            return len(val)
        return len(val) + 1

    # ---- WinHTTP 离线网络栈 ----
    def winhttp_open(self, _emu: EmuContext, _args: AbiArgs) -> int:
        h = self._next_http
        self._next_http += 1
        self._http_handles[h] = _HttpHandle(kind="session")
        return h

    def winhttp_connect(self, emu: EmuContext, args: AbiArgs) -> int:
        host = emu.memory.read_wstr(args.u64(1))
        port = args.u32(2)
        self.sb.net.resolve_dns(host, source="winhttp", caller_rip=emu.read_reg("rip" if self.ptr_size == 8 else "eip"))
        h = self._next_http
        self._next_http += 1
        self._http_handles[h] = _HttpHandle(kind="conn", host=host, port=port, secure=(port == 443))
        return h

    def winhttp_open_request(self, emu: EmuContext, args: AbiArgs) -> int:
        conn = self._http_handles.get(args.u32(0))
        if conn is None:
            return 0
        method = emu.memory.read_wstr(args.u64(1)) or "GET"
        path = emu.memory.read_wstr(args.u64(2)) or "/"
        flags = args.u32(6)
        secure = conn.secure or bool(flags & 0x00800000)
        h = self._next_http
        self._next_http += 1
        self._http_handles[h] = _HttpHandle(kind="req", host=conn.host, port=conn.port, method=method, path=path, secure=secure)
        return h

    def winhttp_send_request(self, emu: EmuContext, args: AbiArgs) -> int:
        req_h = self._http_handles.get(args.u32(0))
        if req_h is None:
            return 0
        body_ptr = args.u64(3)
        body_len = args.u32(4)
        body = emu.memory.read(body_ptr, body_len) if body_ptr and body_len > 0 else b""
        resp = self.sb.net.handle_request(
            NetRequest(
                layer="winhttp",
                protocol="https" if req_h.secure else "http",
                host=req_h.host,
                port=req_h.port,
                method=req_h.method,
                path=req_h.path,
                body=body,
            )
        )
        if resp.drop_error is not None:
            return 0
        req_h.response_body = resp.body
        req_h.response_offset = 0
        req_h.response_status = resp.status_code
        return 1

    def winhttp_receive_response(self, _emu: EmuContext, args: AbiArgs) -> int:
        return 1 if args.u32(0) in self._http_handles else 0

    def winhttp_read_data(self, emu: EmuContext, args: AbiArgs) -> int:
        req_h = self._http_handles.get(args.u32(0))
        buf = args.u64(1)
        to_read = args.u32(2)
        out_read = args.u64(3)
        if req_h is None:
            return 0
        chunk = req_h.response_body[req_h.response_offset:req_h.response_offset + to_read]
        req_h.response_offset += len(chunk)
        if chunk and buf:
            emu.memory.write(buf, chunk)
        if out_read:
            emu.memory.write_u32(out_read, len(chunk))
        return 1

    def winhttp_close_handle(self, _emu: EmuContext, args: AbiArgs) -> int:
        self._http_handles.pop(args.u32(0), None)
        return 1

    # ---- ws2_32 离线 socket ----
    def wsa_startup(self, _emu: EmuContext, _args: AbiArgs) -> int:
        return 0

    def ws_socket(self, _emu: EmuContext, args: AbiArgs) -> int:
        return self.sb.net.create_socket(args.i32(0), args.i32(1))  # type: ignore[attr-defined]

    def ws_connect(self, emu: EmuContext, args: AbiArgs) -> int:
        fd = args.u32(0)
        sockaddr = args.u64(1)
        if sockaddr == 0:
            return -1
        port = struct.unpack(">H", emu.memory.read(sockaddr + 2, 2))[0]
        ip_bytes = emu.memory.read(sockaddr + 4, 4)
        ip = ".".join(str(b) for b in ip_bytes)
        return self.sb.net.connect_socket(fd, ip, port, layer="ws2_32")  # type: ignore[attr-defined]

    def ws_send(self, emu: EmuContext, args: AbiArgs) -> int:
        fd = args.u32(0)
        buf = args.u64(1)
        length = args.i32(2)
        data = emu.memory.read(buf, max(length, 0)) if buf and length > 0 else b""
        return self.sb.net.send_socket(fd, data, layer="ws2_32")  # type: ignore[attr-defined]

    def ws_recv(self, emu: EmuContext, args: AbiArgs) -> int:
        fd = args.u32(0)
        buf = args.u64(1)
        length = args.i32(2)
        data = self.sb.net.recv_socket(fd, max(length, 0))  # type: ignore[attr-defined]
        if data and buf:
            emu.memory.write(buf, data)
        return len(data)

    def ws_closesocket(self, _emu: EmuContext, args: AbiArgs) -> int:
        return 0 if self.sb.net.close_socket(args.u32(0)) else -1  # type: ignore[attr-defined]

    def install_win64(self, register_api) -> None:
        register_api("kernel32.dll", "Sleep", self.sleep)
        register_api("kernel32.dll", "GetTickCount", self.tick_count)
        register_api("kernel32.dll", "GetTickCount64", self.tick_count64)
        register_api("kernel32.dll", "QueryPerformanceCounter", self.qpc)
        register_api("kernel32.dll", "CreateFileA", lambda e, a: self.create_file(e, a, wide=False))
        register_api("kernel32.dll", "CreateFileW", lambda e, a: self.create_file(e, a, wide=True))
        register_api("kernel32.dll", "ReadFile", self.read_file)
        register_api("kernel32.dll", "WriteFile", self.write_file)
        register_api("kernel32.dll", "CloseHandle", self.close_handle)
        register_api("kernel32.dll", "GetEnvironmentVariableA", lambda e, a: self.get_env_var(e, a, wide=False))
        register_api("kernel32.dll", "GetEnvironmentVariableW", lambda e, a: self.get_env_var(e, a, wide=True))
        register_api("advapi32.dll", "RegOpenKeyExA", lambda e, a: self.reg_open_key(e, a, wide=False))
        register_api("advapi32.dll", "RegOpenKeyExW", lambda e, a: self.reg_open_key(e, a, wide=True))
        register_api("advapi32.dll", "RegQueryValueExA", lambda e, a: self.reg_query_value(e, a, wide=False))
        register_api("advapi32.dll", "RegQueryValueExW", lambda e, a: self.reg_query_value(e, a, wide=True))
        register_api("advapi32.dll", "RegSetValueExA", lambda e, a: self.reg_set_value(e, a, wide=False))
        register_api("advapi32.dll", "RegSetValueExW", lambda e, a: self.reg_set_value(e, a, wide=True))
        register_api("advapi32.dll", "RegCloseKey", self.reg_close_key)
        register_api("winhttp.dll", "WinHttpOpen", self.winhttp_open)
        register_api("winhttp.dll", "WinHttpConnect", self.winhttp_connect)
        register_api("winhttp.dll", "WinHttpOpenRequest", self.winhttp_open_request)
        register_api("winhttp.dll", "WinHttpSendRequest", self.winhttp_send_request)
        register_api("winhttp.dll", "WinHttpReceiveResponse", self.winhttp_receive_response)
        register_api("winhttp.dll", "WinHttpReadData", self.winhttp_read_data)
        register_api("winhttp.dll", "WinHttpCloseHandle", self.winhttp_close_handle)
        register_api("ws2_32.dll", "WSAStartup", self.wsa_startup)
        register_api("ws2_32.dll", "socket", self.ws_socket)
        register_api("ws2_32.dll", "connect", self.ws_connect)
        register_api("ws2_32.dll", "send", self.ws_send)
        register_api("ws2_32.dll", "recv", self.ws_recv)
        register_api("ws2_32.dll", "closesocket", self.ws_closesocket)

    def install_win32(self, register_api) -> None:
        register_api("kernel32.dll", "Sleep", self.sleep, stack_cleanup=4)
        register_api("kernel32.dll", "GetTickCount", self.tick_count, stack_cleanup=0)
        register_api("kernel32.dll", "GetTickCount64", self.tick_count64, stack_cleanup=0, returns_u64=True)
        register_api("kernel32.dll", "QueryPerformanceCounter", self.qpc, stack_cleanup=4)
        register_api("kernel32.dll", "CreateFileA", lambda e, a: self.create_file(e, a, wide=False), stack_cleanup=28)
        register_api("kernel32.dll", "CreateFileW", lambda e, a: self.create_file(e, a, wide=True), stack_cleanup=28)
        register_api("kernel32.dll", "ReadFile", self.read_file, stack_cleanup=20)
        register_api("kernel32.dll", "WriteFile", self.write_file, stack_cleanup=20)
        register_api("kernel32.dll", "CloseHandle", self.close_handle, stack_cleanup=4)
        register_api("kernel32.dll", "GetEnvironmentVariableA", lambda e, a: self.get_env_var(e, a, wide=False), stack_cleanup=12)
        register_api("kernel32.dll", "GetEnvironmentVariableW", lambda e, a: self.get_env_var(e, a, wide=True), stack_cleanup=12)
        register_api("advapi32.dll", "RegOpenKeyExA", lambda e, a: self.reg_open_key(e, a, wide=False), stack_cleanup=20)
        register_api("advapi32.dll", "RegOpenKeyExW", lambda e, a: self.reg_open_key(e, a, wide=True), stack_cleanup=20)
        register_api("advapi32.dll", "RegQueryValueExA", lambda e, a: self.reg_query_value(e, a, wide=False), stack_cleanup=24)
        register_api("advapi32.dll", "RegQueryValueExW", lambda e, a: self.reg_query_value(e, a, wide=True), stack_cleanup=24)
        register_api("advapi32.dll", "RegSetValueExA", lambda e, a: self.reg_set_value(e, a, wide=False), stack_cleanup=24)
        register_api("advapi32.dll", "RegSetValueExW", lambda e, a: self.reg_set_value(e, a, wide=True), stack_cleanup=24)
        register_api("advapi32.dll", "RegCloseKey", self.reg_close_key, stack_cleanup=4)
        register_api("winhttp.dll", "WinHttpOpen", self.winhttp_open, stack_cleanup=20)
        register_api("winhttp.dll", "WinHttpConnect", self.winhttp_connect, stack_cleanup=16)
        register_api("winhttp.dll", "WinHttpOpenRequest", self.winhttp_open_request, stack_cleanup=28)
        register_api("winhttp.dll", "WinHttpSendRequest", self.winhttp_send_request, stack_cleanup=28)
        register_api("winhttp.dll", "WinHttpReceiveResponse", self.winhttp_receive_response, stack_cleanup=8)
        register_api("winhttp.dll", "WinHttpReadData", self.winhttp_read_data, stack_cleanup=16)
        register_api("winhttp.dll", "WinHttpCloseHandle", self.winhttp_close_handle, stack_cleanup=4)
        register_api("ws2_32.dll", "WSAStartup", self.wsa_startup, stack_cleanup=8)
        register_api("ws2_32.dll", "socket", self.ws_socket, stack_cleanup=12)
        register_api("ws2_32.dll", "connect", self.ws_connect, stack_cleanup=12)
        register_api("ws2_32.dll", "send", self.ws_send, stack_cleanup=16)
        register_api("ws2_32.dll", "recv", self.ws_recv, stack_cleanup=16)
        register_api("ws2_32.dll", "closesocket", self.ws_closesocket, stack_cleanup=4)
