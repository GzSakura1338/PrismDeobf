from __future__ import annotations

import collections
import os
import struct
from typing import Mapping, Optional

import pefile

from prism_api.arch import ArchKind
from prism_api.emu import AbiArgs, CpuException, EmuContext, MemProt
from prism_api.model import BinaryImage
from prism_api.os_env import ApiHandler
from prism_api.sandbox import SandboxService

from .sandbox_apis import WinSandboxApiBridge
from .win_exceptions import Win64ExceptionDispatcher

PAGE = 0x1000
MASK64 = (1 << 64) - 1

STACK_TOP = 0x000000C880000000
STACK_SIZE = 0x400000
TEB_ADDR = 0x000000C990000000
PEB_ADDR = 0x000000C990010000
SYS_AREA = 0x000000C990100000
SYS_SIZE = 0x100000
KUSER_ADDR = 0x7FFE0000
MODULE_BASE = 0x00007FFAF0000000
MODULE_STRIDE = 0x100000
HEAP_BASE = 0x0000015000000000
HEAP_SIZE = 0x10000000
VA_BASE = 0x0000020000000000
VA_SIZE = 0x20000000
EXIT_ADDR = MODULE_BASE + 0xE0000

_DEFAULT_EXPORTS: dict[str, tuple[str, ...]] = {
    "ntdll.dll": (
        "NtQueryInformationProcess", "NtProtectVirtualMemory", "NtAllocateVirtualMemory",
        "NtFreeVirtualMemory", "NtQuerySystemTime", "RtlAddVectoredExceptionHandler",
        "RtlRemoveVectoredExceptionHandler", "RtlGetVersion", "NtClose",
    ),
    "kernel32.dll": (
        "GetModuleHandleA", "GetModuleHandleW", "LoadLibraryA", "LoadLibraryW",
        "GetProcAddress", "VirtualAlloc", "VirtualProtect", "VirtualFree",
        "GetProcessHeap", "HeapAlloc", "HeapFree", "HeapReAlloc",
        "IsDebuggerPresent", "CheckRemoteDebuggerPresent",
        "GetTickCount", "GetTickCount64", "QueryPerformanceCounter", "QueryPerformanceFrequency",
        "GetCurrentProcess", "GetCurrentProcessId", "GetCurrentThreadId",
        "TlsAlloc", "TlsGetValue", "TlsSetValue", "GetLastError", "SetLastError",
        "AddVectoredExceptionHandler", "RemoveVectoredExceptionHandler",
        "GetSystemTimeAsFileTime", "ExitProcess",
        "Sleep", "CreateFileA", "CreateFileW", "ReadFile", "WriteFile", "CloseHandle",
        "GetEnvironmentVariableA", "GetEnvironmentVariableW",
    ),
    "msvcrt.dll": ("malloc", "free", "calloc", "memcpy", "memset", "strlen"),
    "user32.dll": ("GetForegroundWindow", "GetDesktopWindow"),
    "advapi32.dll": (
        "RegOpenKeyExA", "RegOpenKeyExW", "RegQueryValueExA", "RegQueryValueExW",
        "RegSetValueExA", "RegSetValueExW", "RegCloseKey",
    ),
    "winhttp.dll": (
        "WinHttpOpen", "WinHttpConnect", "WinHttpOpenRequest",
        "WinHttpSendRequest", "WinHttpReceiveResponse", "WinHttpReadData", "WinHttpCloseHandle",
    ),
    "ws2_32.dll": ("WSAStartup", "socket", "connect", "send", "recv", "closesocket"),
    "jvm.dll": ("JNI_GetCreatedJavaVMs",),
}


def _align_up(val: int, align: int = PAGE) -> int:
    return (val + align - 1) & ~(align - 1)


def _vendor_words(text: str) -> tuple[int, int, int]:
    return struct.unpack("<III", text.encode("ascii").ljust(12, b"\x00"))


def _read_ntdll_syscalls_from_host(system32_dir: Optional[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    if not system32_dir:
        return result
    ntdll_path = os.path.join(system32_dir, "ntdll.dll")
    if not os.path.isfile(ntdll_path):
        return result
    try:
        pe = pefile.PE(ntdll_path, fast_load=True)
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
        for sym in pe.DIRECTORY_ENTRY_EXPORT.symbols:
            if not sym.name:
                continue
            name = sym.name.decode("ascii", errors="ignore")
            if not (name.startswith("Nt") or name.startswith("Zw")):
                continue
            raw = pe.get_data(sym.address, 8)
            if len(raw) == 8 and raw[0:4] == b"\x4C\x8B\xD1\xB8":
                result[name] = struct.unpack_from("<I", raw, 4)[0]
        pe.close()
    except Exception:
        return {}
    return result


class Win64PeOsEnv:
    env_id = "win64-pe"
    supported_arches = frozenset({ArchKind.X86_64})

    def __init__(
        self,
        *,
        probe_host_ntdll: bool = True,
        system32_dir: str = r"C:\Windows\System32",
        sandbox: Optional[SandboxService] = None,
    ) -> None:
        self._probe_host_ntdll = probe_host_ntdll
        self._system32_dir = system32_dir
        self.sandbox = sandbox
        self._sandbox_bridge: Optional[WinSandboxApiBridge] = None
        self._api_handlers: dict[tuple[str, str], ApiHandler] = {}
        self._syscall_handlers: dict[int, ApiHandler] = {}
        self._stub_id_to_target: dict[int, tuple[str, str]] = {}
        self._module_bases: dict[str, int] = {}
        self._module_exports: dict[str, dict[str, int]] = {}
        self._unresolved: collections.Counter[str] = collections.Counter()
        self._tls_slots: dict[int, int] = {}
        self._next_tls = 1
        self._last_error = 0
        self._heap_ptr = HEAP_BASE
        self._va_ptr = VA_BASE
        self._sys_ptr = SYS_AREA
        self._next_stub_id = 0x10000
        self._exc = Win64ExceptionDispatcher()
        self._emu: Optional[EmuContext] = None
        self._cpuid_leaves = self._build_cpuid_leaves()
        self._install_builtin_handlers()

    @staticmethod
    def _build_cpuid_leaves() -> dict[tuple[int, int], tuple[int, int, int, int]]:
        vebx, vedx, vecx = _vendor_words("GenuineIntel")
        brand = struct.unpack("<12I", b"Intel(R) Core(TM) i7-4770 CPU @ 3.40GHz".ljust(48, b"\x00"))
        return {
            (0x0, 0): (0xD, vebx, vecx, vedx),
            (0x1, 0): (0x000306C3, 0x00040800, 1 << 0 | 1 << 13, 1 << 23 | 1 << 24 | 1 << 25 | 1 << 26),
            (0x80000000, 0): (0x80000004, 0, 0, 0),
            (0x80000002, 0): brand[0:4],
            (0x80000003, 0): brand[4:8],
            (0x80000004, 0): brand[8:12],
        }

    def _alloc_sys(self, size: int) -> int:
        aligned = (size + 15) & ~15
        addr = self._sys_ptr
        self._sys_ptr += aligned
        return addr

    def _install_builtin_handlers(self) -> None:
        # 通用内存/堆/反调试/时间/TLS/异常桩
        self.register_api_handler("kernel32.dll", "IsDebuggerPresent", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "CheckRemoteDebuggerPresent", self._api_check_remote_dbg)
        self.register_api_handler("kernel32.dll", "GetCurrentProcess", lambda _e, _a: MASK64)
        self.register_api_handler("kernel32.dll", "GetCurrentProcessId", lambda _e, _a: 4242)
        self.register_api_handler("kernel32.dll", "GetCurrentThreadId", lambda _e, _a: 1001)
        self.register_api_handler("kernel32.dll", "GetProcessHeap", lambda _e, _a: HEAP_BASE)
        self.register_api_handler("kernel32.dll", "HeapAlloc", self._api_heap_alloc)
        self.register_api_handler("kernel32.dll", "HeapFree", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "VirtualAlloc", self._api_virtual_alloc)
        self.register_api_handler("kernel32.dll", "VirtualProtect", self._api_virtual_protect)
        self.register_api_handler("kernel32.dll", "VirtualFree", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "GetModuleHandleA", self._api_get_module_a)
        self.register_api_handler("kernel32.dll", "GetModuleHandleW", self._api_get_module_w)
        self.register_api_handler("kernel32.dll", "LoadLibraryA", self._api_get_module_a)
        self.register_api_handler("kernel32.dll", "LoadLibraryW", self._api_get_module_w)
        self.register_api_handler("kernel32.dll", "GetProcAddress", self._api_get_proc_address)
        self.register_api_handler("kernel32.dll", "GetTickCount", lambda e, _a: (e.virtual_tsc // 1_000_000) & 0xFFFFFFFF)
        self.register_api_handler("kernel32.dll", "GetTickCount64", lambda e, _a: e.virtual_tsc // 1_000_000)
        self.register_api_handler("kernel32.dll", "QueryPerformanceCounter", self._api_qpc)
        self.register_api_handler("kernel32.dll", "QueryPerformanceFrequency", self._api_qpf)
        self.register_api_handler("kernel32.dll", "TlsAlloc", self._api_tls_alloc)
        self.register_api_handler("kernel32.dll", "TlsGetValue", self._api_tls_get)
        self.register_api_handler("kernel32.dll", "TlsSetValue", self._api_tls_set)
        self.register_api_handler("kernel32.dll", "GetLastError", lambda _e, _a: self._last_error)
        self.register_api_handler("kernel32.dll", "SetLastError", self._api_set_last_error)
        self.register_api_handler("kernel32.dll", "AddVectoredExceptionHandler", lambda _e, a: self._exc.add_veh(a.u64(1), a.u32(0)))
        self.register_api_handler("kernel32.dll", "RemoveVectoredExceptionHandler", lambda _e, a: self._exc.remove_veh(a.u64(0)))
        self.register_api_handler("ntdll.dll", "RtlAddVectoredExceptionHandler", lambda _e, a: self._exc.add_veh(a.u64(1), a.u32(0)))
        self.register_api_handler("ntdll.dll", "RtlRemoveVectoredExceptionHandler", lambda _e, a: self._exc.remove_veh(a.u64(0)))
        self.register_api_handler("ntdll.dll", "NtQueryInformationProcess", self._api_nt_query_info_process)
        self.register_api_handler("ntdll.dll", "NtProtectVirtualMemory", self._api_nt_protect_vm)
        self.register_api_handler("msvcrt.dll", "malloc", self._api_malloc)
        self.register_api_handler("msvcrt.dll", "calloc", self._api_calloc)
        self.register_api_handler("msvcrt.dll", "free", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "memcpy", self._api_memcpy)
        self.register_api_handler("msvcrt.dll", "memset", self._api_memset)
        self.register_api_handler("msvcrt.dll", "strlen", self._api_strlen)
        if self.sandbox is not None:
            self._sandbox_bridge = WinSandboxApiBridge(self.sandbox, ptr_size=8)
            self._sandbox_bridge.install_win64(self.register_api_handler)

    def attach_sandbox(self, sandbox: SandboxService) -> None:
        self.sandbox = sandbox
        self._sandbox_bridge = WinSandboxApiBridge(sandbox, ptr_size=8)
        self._sandbox_bridge.install_win64(self.register_api_handler)

    def _api_check_remote_dbg(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(1)
        if out:
            emu.memory.write_u32(out, 0)
        return 1

    def _api_heap_alloc(self, emu: EmuContext, args: AbiArgs) -> int:
        flags = args.u32(1)
        size = max(args.u64(2), 1)
        aligned = (size + 15) & ~15
        addr = self._heap_ptr
        self._heap_ptr += aligned
        if flags & 0x8:
            emu.memory.write(addr, b"\x00" * size)
        return addr

    def _api_malloc(self, _emu: EmuContext, args: AbiArgs) -> int:
        size = max(args.u64(0), 1)
        addr = self._heap_ptr
        self._heap_ptr += (size + 15) & ~15
        return addr

    def _api_calloc(self, emu: EmuContext, args: AbiArgs) -> int:
        total = max(args.u64(0) * args.u64(1), 1)
        addr = self._heap_ptr
        self._heap_ptr += (total + 15) & ~15
        emu.memory.write(addr, b"\x00" * total)
        return addr

    def _api_memcpy(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, src, size = args.u64(0), args.u64(1), args.u64(2)
        if size > 0:
            emu.memory.write(dst, emu.memory.read(src, size))
        return dst

    def _api_memset(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, val, size = args.u64(0), args.u8(1) if hasattr(args, "u8") else args.u32(1) & 0xFF, args.u64(2)
        if size > 0:
            emu.memory.write(dst, bytes((val,)) * size)
        return dst

    def _api_strlen(self, emu: EmuContext, args: AbiArgs) -> int:
        return len(emu.memory.read_cstr(args.u64(0)).encode("utf-8"))

    def _api_virtual_alloc(self, emu: EmuContext, args: AbiArgs) -> int:
        req_addr = args.u64(0)
        size = _align_up(max(args.u64(1), 1))
        prot = self._win_prot(args.u32(3))
        if req_addr:
            emu.memory.map(req_addr, size, prot, label="va_alloc")
            return req_addr
        addr = self._va_ptr
        self._va_ptr += size
        emu.memory.map(addr, size, prot, label="va_alloc")
        return addr

    def _api_virtual_protect(self, emu: EmuContext, args: AbiArgs) -> int:
        addr, size, new_prot, old_ptr = args.u64(0), args.u64(1), args.u32(2), args.u64(3)
        old = emu.memory.prot_of(addr)
        if old_ptr:
            emu.memory.write_u32(old_ptr, self._prot_to_win(old or MemProt.RW))
        emu.memory.protect(addr, max(size, 1), self._win_prot(new_prot))
        return 1

    def _api_nt_protect_vm(self, emu: EmuContext, args: AbiArgs) -> int:
        base_ptr, size_ptr, new_prot, old_ptr = args.u64(1), args.u64(2), args.u32(3), args.u64(4)
        base = emu.memory.read_u64(base_ptr)
        size = emu.memory.read_u64(size_ptr)
        if old_ptr:
            emu.memory.write_u32(old_ptr, self._prot_to_win(emu.memory.prot_of(base) or MemProt.RW))
        emu.memory.protect(base, max(size, 1), self._win_prot(new_prot))
        return 0

    def _api_get_module_a(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u64(0)
        if ptr == 0:
            return self._module_bases.get("ntdll.dll", MODULE_BASE)
        name = emu.memory.read_cstr(ptr).lower()
        if not name.endswith(".dll"):
            name += ".dll"
        return self._module_bases.get(name, 0)

    def _api_get_module_w(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u64(0)
        if ptr == 0:
            return self._module_bases.get("ntdll.dll", MODULE_BASE)
        name = emu.memory.read_wstr(ptr).lower()
        if not name.endswith(".dll"):
            name += ".dll"
        return self._module_bases.get(name, 0)

    def _api_get_proc_address(self, emu: EmuContext, args: AbiArgs) -> int:
        mod_base = args.u64(0)
        sym_ptr = args.u64(1)
        sym = emu.memory.read_cstr(sym_ptr)
        for mod_name, base in self._module_bases.items():
            if base == mod_base:
                ex = self._module_exports.get(mod_name, {})
                if sym in ex:
                    return ex[sym]
                return self._register_dynamic_export(emu, mod_name, sym)
        return 0

    def _api_qpc(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(0)
        if out:
            emu.memory.write_u64(out, emu.virtual_tsc)
        return 1

    def _api_qpf(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(0)
        if out:
            emu.memory.write_u64(out, 10_000_000)
        return 1

    def _api_tls_alloc(self, _emu: EmuContext, _args: AbiArgs) -> int:
        idx = self._next_tls
        self._next_tls += 1
        self._tls_slots[idx] = 0
        return idx

    def _api_tls_get(self, _emu: EmuContext, args: AbiArgs) -> int:
        return self._tls_slots.get(args.u32(0), 0)

    def _api_tls_set(self, _emu: EmuContext, args: AbiArgs) -> int:
        self._tls_slots[args.u32(0)] = args.u64(1)
        return 1

    def _api_set_last_error(self, _emu: EmuContext, args: AbiArgs) -> int:
        self._last_error = args.u32(0)
        return 0

    def _api_nt_query_info_process(self, emu: EmuContext, args: AbiArgs) -> int:
        info_class = args.u32(1)
        out_buf = args.u64(2)
        if info_class in (7, 30, 31) and out_buf:
            emu.memory.write_u64(out_buf, 1 if info_class == 31 else 0)
            return 0
        return 0xC0000003

    @staticmethod
    def _win_prot(prot: int) -> MemProt:
        return {
            0x01: MemProt.NONE,
            0x02: MemProt.READ,
            0x04: MemProt.RW,
            0x08: MemProt.RW,
            0x10: MemProt.RX,
            0x20: MemProt.RX,
            0x40: MemProt.RWX,
            0x80: MemProt.RWX,
        }.get(prot, MemProt.RWX)

    @staticmethod
    def _prot_to_win(prot: MemProt) -> int:
        if prot == MemProt.RWX:
            return 0x40
        if prot == MemProt.RX:
            return 0x20
        if prot == MemProt.RW:
            return 0x04
        if prot == MemProt.READ:
            return 0x02
        return 0x01

    def _alloc_stub(self, emu: EmuContext, va: int, stub_id: int) -> None:
        # mov eax, <stub_id>; syscall; ret
        stub = b"\xB8" + struct.pack("<I", stub_id & 0xFFFFFFFF) + b"\x0F\x05\xC3"
        emu.memory.write(va, stub)

    def _register_dynamic_export(self, emu: EmuContext, module: str, symbol: str) -> int:
        key = module.lower()
        base = self._module_bases[key]
        ex = self._module_exports[key]
        if symbol in ex:
            return ex[symbol]
        offset = 0x1000 + len(ex) * 16
        va = base + offset
        sid = self._next_stub_id
        self._next_stub_id += 1
        self._alloc_stub(emu, va, sid)
        self._stub_id_to_target[sid] = (key, symbol)
        ex[symbol] = va
        return va

    def _build_fake_module(self, emu: EmuContext, name: str, base: int, symbols: list[str], syscalls: dict[str, int]) -> None:
        emu.memory.map(base, MODULE_STRIDE, MemProt.RWX, label=f"fake:{name}")
        exports: dict[str, int] = {}
        stub_off = 0x1000
        for sym in symbols:
            va = base + stub_off
            stub_off += 16
            sid = syscalls.get(sym)
            if sid is None:
                sid = self._next_stub_id
                self._next_stub_id += 1
            self._alloc_stub(emu, va, sid)
            self._stub_id_to_target[sid] = (name, sym)
            exports[sym] = va
        # 在模块头部写最小 PE64 头与导出表描述，便于按内存镜像扫描导出表的壳解析
        emu.memory.write(base, b"MZ")
        emu.memory.write_u32(base + 0x3C, 0x80)
        emu.memory.write(base + 0x80, b"PE\x00\x00")
        emu.memory.write_u16(base + 0x84, 0x8664)
        emu.memory.write_u16(base + 0x98, 0x20B)
        self._module_bases[name] = base
        self._module_exports[name] = exports

    def _on_syscall(self, emu: EmuContext) -> None:
        eax = emu.read_reg("eax")
        if eax in self._syscall_handlers:
            ret = self._syscall_handlers[eax](emu, emu.abi_args("win64"))
            emu.write_reg("rax", ret & MASK64)
            return
        target = self._stub_id_to_target.get(eax)
        if target is None:
            self._unresolved[f"syscall:{eax:#x}"] += 1
            emu.write_reg("rax", 0)
            return
        mod, sym = target
        handler = self._api_handlers.get((mod, sym))
        if handler is None:
            self._unresolved[f"{mod}!{sym}"] += 1
            emu.write_reg("rax", 0)
            return
        ret = handler(emu, emu.abi_args("win64"))
        emu.write_reg("rax", ret & MASK64)

    def _on_cpuid(self, _emu: EmuContext, leaf: int, subleaf: int) -> tuple[int, int, int, int]:
        if leaf in (0x40000000, 0x40000001):
            return (0, 0, 0, 0)
        return self._cpuid_leaves.get((leaf, subleaf), self._cpuid_leaves.get((leaf, 0), (0, 0, 0, 0)))

    def initialize(self, emu: EmuContext, image: Optional[BinaryImage] = None) -> None:
        self._emu = emu
        emu.os_env = self
        emu.exit_addr = EXIT_ADDR
        emu.memory.map(STACK_TOP - STACK_SIZE, STACK_SIZE, MemProt.RW, label="stack")
        emu.memory.map(TEB_ADDR, PAGE * 2, MemProt.RW, label="teb")
        emu.memory.map(PEB_ADDR, PAGE * 2, MemProt.RW, label="peb")
        emu.memory.map(SYS_AREA, SYS_SIZE, MemProt.RW, label="sys_area")
        emu.memory.map(KUSER_ADDR, PAGE, MemProt.READ, label="kuser_shared_data")
        emu.memory.map(HEAP_BASE, 0x100000, MemProt.RW, label="heap")

        # 最小 TEB/PEB 链接
        emu.memory.write_u64(TEB_ADDR + 0x08, STACK_TOP)
        emu.memory.write_u64(TEB_ADDR + 0x10, STACK_TOP - STACK_SIZE)
        emu.memory.write_u64(TEB_ADDR + 0x30, TEB_ADDR)
        emu.memory.write_u64(TEB_ADDR + 0x60, PEB_ADDR)
        emu.memory.write_u8(PEB_ADDR + 0x02, 0)  # BeingDebugged = 0
        emu.memory.write_u32(PEB_ADDR + 0xBC, 0)  # NtGlobalFlag = 0
        emu.write_reg("gs_base", TEB_ADDR)
        emu.write_reg("rsp", STACK_TOP - 0x2000)

        nt_syscalls = _read_ntdll_syscalls_from_host(self._system32_dir) if self._probe_host_ntdll else {}
        base = MODULE_BASE
        for mod_name, syms in _DEFAULT_EXPORTS.items():
            self._build_fake_module(emu, mod_name, base, list(syms), nt_syscalls if mod_name == "ntdll.dll" else {})
            base += MODULE_STRIDE

        # EXIT_ADDR 哨兵落在 ntdll 假模块预留段内
        emu.memory.write(EXIT_ADDR, b"\xC3")

        emu.set_syscall_dispatcher(self._on_syscall)
        emu.set_cpuid_handler(self._on_cpuid)
        emu.set_exception_dispatcher(self.dispatch_exception)

        if image is not None:
            emu.memory.map(image.image_base, _align_up(image.size_of_image), MemProt.RWX, label="image")
            hdr_end = min(len(image.raw_bytes), image.sections()[0].raw_offset if image.sections() else 0x400)
            emu.memory.write(image.image_base, image.raw_bytes[:hdr_end])
            for sec in image.sections():
                if sec.raw_size > 0 and sec.raw_offset < len(image.raw_bytes):
                    take = min(sec.raw_size, len(image.raw_bytes) - sec.raw_offset)
                    emu.memory.write(sec.va, image.raw_bytes[sec.raw_offset:sec.raw_offset + take])
            emu.memory.write_u64(PEB_ADDR + 0x10, image.image_base)
            self._exc.initialize(emu, image.image_base, list(image.runtime_functions()))
            emu.set_nx_resolver(lambda addr: sec.name if (sec := image.section_containing(addr)) is not None else None)

    def register_api_handler(self, module: str, symbol: str, handler: ApiHandler) -> None:
        key = (module.lower(), symbol)
        self._api_handlers[key] = handler
        if self._emu is not None and module.lower() in self._module_bases:
            self._register_dynamic_export(self._emu, module.lower(), symbol)

    def register_syscall_handler(self, syscall_num: int, handler: ApiHandler) -> None:
        self._syscall_handlers[syscall_num] = handler

    def dispatch_exception(self, emu: EmuContext, exc: CpuException) -> bool:
        return self._exc.dispatch(emu, exc)

    def lookup_export(self, module: str, symbol: str) -> Optional[int]:
        return self._module_exports.get(module.lower(), {}).get(symbol)

    def unresolved_api_calls(self) -> Mapping[str, int]:
        return dict(self._unresolved)
