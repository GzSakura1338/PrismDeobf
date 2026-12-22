from __future__ import annotations

import collections
import struct
from typing import Mapping, Optional

from prismdeobf.api.arch import ArchKind
from prismdeobf.api.emu import AbiArgs, CpuException, EmuContext, MemProt
from prismdeobf.api.model import BinaryImage
from prismdeobf.api.spi import ApiHandler
from prismdeobf.api.sandbox import SandboxService

from .sandbox_apis import WinSandboxApiBridge
from .win32_exceptions import Win32ExceptionDispatcher

PAGE = 0x1000
MASK32 = 0xFFFFFFFF

STACK_TOP = 0x02000000
STACK_SIZE = 0x00200000
TEB32_ADDR = 0x7EFDD000
PEB32_ADDR = 0x7EFDE000
GDT_ADDR = 0x7EFDF000
KUSER_ADDR = 0x7FFE0000
SYS_AREA = 0x50000000
SYS_SIZE = 0x10000
MODULE_BASE = 0x70000000
MODULE_STRIDE = 0x00100000
MODULE_MAP_SIZE = 0x10000
HEAP_BASE = 0x04000000
HEAP_INIT_SIZE = 0x20000
STACK_INIT_SIZE = 0x20000
VA_BASE = 0x20000000
EXIT_ADDR = MODULE_BASE + 0xE0000

_DEFAULT_WIN32_EXPORTS: dict[str, tuple[tuple[str, int], ...]] = {
    "ntdll.dll": (
        ("NtQueryInformationProcess", 20),
        ("NtProtectVirtualMemory", 20),
        ("RtlAddVectoredExceptionHandler", 8),
        ("RtlRemoveVectoredExceptionHandler", 4),
        ("NtClose", 4),
    ),
    "kernel32.dll": (
        ("GetModuleHandleA", 4),
        ("GetModuleHandleW", 4),
        ("LoadLibraryA", 4),
        ("LoadLibraryW", 4),
        ("GetProcAddress", 8),
        ("VirtualAlloc", 16),
        ("VirtualProtect", 16),
        ("VirtualFree", 12),
        ("GetProcessHeap", 0),
        ("HeapAlloc", 12),
        ("HeapFree", 12),
        ("IsDebuggerPresent", 0),
        ("CheckRemoteDebuggerPresent", 8),
        ("GetTickCount", 0),
        ("GetTickCount64", 0),
        ("QueryPerformanceCounter", 4),
        ("QueryPerformanceFrequency", 4),
        ("GetCurrentProcess", 0),
        ("GetCurrentProcessId", 0),
        ("GetCurrentThreadId", 0),
        ("TlsAlloc", 0),
        ("TlsGetValue", 4),
        ("TlsSetValue", 8),
        ("GetLastError", 0),
        ("SetLastError", 4),
        ("AddVectoredExceptionHandler", 8),
        ("RemoveVectoredExceptionHandler", 4),
        ("ExitProcess", 4),
        ("Sleep", 4),
        ("CreateFileA", 28),
        ("CreateFileW", 28),
        ("ReadFile", 20),
        ("WriteFile", 20),
        ("CloseHandle", 4),
        ("GetEnvironmentVariableA", 12),
        ("GetEnvironmentVariableW", 12),
    ),
    "msvcrt.dll": (
        ("malloc", 0),
        ("free", 0),
        ("calloc", 0),
        ("memcpy", 0),
        ("memset", 0),
        ("strlen", 0),
    ),
    "user32.dll": (("GetForegroundWindow", 0), ("GetDesktopWindow", 0)),
    "advapi32.dll": (
        ("RegOpenKeyExA", 20),
        ("RegOpenKeyExW", 20),
        ("RegQueryValueExA", 24),
        ("RegQueryValueExW", 24),
        ("RegSetValueExA", 24),
        ("RegSetValueExW", 24),
        ("RegCloseKey", 4),
    ),
    "winhttp.dll": (
        ("WinHttpOpen", 20),
        ("WinHttpConnect", 16),
        ("WinHttpOpenRequest", 28),
        ("WinHttpSendRequest", 28),
        ("WinHttpReceiveResponse", 8),
        ("WinHttpReadData", 16),
        ("WinHttpCloseHandle", 4),
    ),
    "ws2_32.dll": (
        ("WSAStartup", 8),
        ("socket", 12),
        ("connect", 12),
        ("send", 16),
        ("recv", 16),
        ("closesocket", 4),
    ),
    "jvm.dll": (("JNI_GetCreatedJavaVMs", 12),),
}


def _align_up(val: int, align: int = PAGE) -> int:
    return (val + align - 1) & ~(align - 1)


def _gdt_entry(base: int, limit: int, access: int, flags: int) -> bytes:
    return struct.pack(
        "<HHBBBB",
        limit & 0xFFFF,
        base & 0xFFFF,
        (base >> 16) & 0xFF,
        access & 0xFF,
        ((limit >> 16) & 0x0F) | ((flags & 0x0F) << 4),
        (base >> 24) & 0xFF,
    )


def _encode_win32_stub(stub_id: int, stack_cleanup: int) -> bytes:
    head = b"\xB8" + struct.pack("<I", stub_id & MASK32) + b"\xCD\x81"
    if stack_cleanup > 0:
        return head + b"\xC2" + struct.pack("<H", stack_cleanup & 0xFFFF)
    return head + b"\xC3"


class Win32PeOsEnv:
    env_id = "win32-pe"
    supported_arches = frozenset({ArchKind.X86_32})

    def __init__(self, *, sandbox: Optional[SandboxService] = None) -> None:
        self.sandbox = sandbox
        self._sandbox_bridge: Optional[WinSandboxApiBridge] = None
        self._api_handlers: dict[tuple[str, str], ApiHandler] = {}
        self._api_cleanups: dict[tuple[str, str], int] = {}
        self._api_u64_ret: set[tuple[str, str]] = set()
        self._syscall_handlers: dict[int, ApiHandler] = {}
        self._stub_id_to_target: dict[int, tuple[str, str]] = {}
        self._target_to_stub_id: dict[tuple[str, str], int] = {}
        self._module_bases: dict[str, int] = {}
        self._module_exports: dict[str, dict[str, int]] = {}
        self._unresolved: collections.Counter[str] = collections.Counter()
        self._tls_slots: dict[int, int] = {}
        self._next_tls = 1
        self._last_error = 0
        self._heap_ptr = HEAP_BASE
        self._va_ptr = VA_BASE
        self._next_stub_id = 0x10000
        self._exc = Win32ExceptionDispatcher()
        self._emu: Optional[EmuContext] = None
        self._install_builtin_handlers()

    def _install_builtin_handlers(self) -> None:
        self.register_api_handler("kernel32.dll", "IsDebuggerPresent", lambda _e, _a: 0, stack_cleanup=0)
        self.register_api_handler("kernel32.dll", "CheckRemoteDebuggerPresent", self._api_check_remote_dbg, stack_cleanup=8)
        self.register_api_handler("kernel32.dll", "GetCurrentProcess", lambda _e, _a: MASK32, stack_cleanup=0)
        self.register_api_handler("kernel32.dll", "GetCurrentProcessId", lambda _e, _a: 4242, stack_cleanup=0)
        self.register_api_handler("kernel32.dll", "GetCurrentThreadId", lambda _e, _a: 1001, stack_cleanup=0)
        self.register_api_handler("kernel32.dll", "GetProcessHeap", lambda _e, _a: HEAP_BASE, stack_cleanup=0)
        self.register_api_handler("kernel32.dll", "HeapAlloc", self._api_heap_alloc, stack_cleanup=12)
        self.register_api_handler("kernel32.dll", "HeapFree", lambda _e, _a: 1, stack_cleanup=12)
        self.register_api_handler("kernel32.dll", "VirtualAlloc", self._api_virtual_alloc, stack_cleanup=16)
        self.register_api_handler("kernel32.dll", "VirtualProtect", self._api_virtual_protect, stack_cleanup=16)
        self.register_api_handler("kernel32.dll", "VirtualFree", lambda _e, _a: 1, stack_cleanup=12)
        self.register_api_handler("kernel32.dll", "GetModuleHandleA", self._api_get_module_a, stack_cleanup=4)
        self.register_api_handler("kernel32.dll", "GetModuleHandleW", self._api_get_module_w, stack_cleanup=4)
        self.register_api_handler("kernel32.dll", "LoadLibraryA", self._api_get_module_a, stack_cleanup=4)
        self.register_api_handler("kernel32.dll", "LoadLibraryW", self._api_get_module_w, stack_cleanup=4)
        self.register_api_handler("kernel32.dll", "GetProcAddress", self._api_get_proc_address, stack_cleanup=8)
        self.register_api_handler("kernel32.dll", "GetTickCount", lambda e, _a: (e.virtual_tsc // 1_000_000) & MASK32, stack_cleanup=0)
        self.register_api_handler("kernel32.dll", "GetTickCount64", lambda e, _a: e.virtual_tsc // 1_000_000, stack_cleanup=0, returns_u64=True)
        self.register_api_handler("kernel32.dll", "QueryPerformanceCounter", self._api_qpc, stack_cleanup=4)
        self.register_api_handler("kernel32.dll", "QueryPerformanceFrequency", self._api_qpf, stack_cleanup=4)
        self.register_api_handler("kernel32.dll", "TlsAlloc", self._api_tls_alloc, stack_cleanup=0)
        self.register_api_handler("kernel32.dll", "TlsGetValue", self._api_tls_get, stack_cleanup=4)
        self.register_api_handler("kernel32.dll", "TlsSetValue", self._api_tls_set, stack_cleanup=8)
        self.register_api_handler("kernel32.dll", "GetLastError", lambda _e, _a: self._last_error, stack_cleanup=0)
        self.register_api_handler("kernel32.dll", "SetLastError", self._api_set_last_error, stack_cleanup=4)
        self.register_api_handler("kernel32.dll", "AddVectoredExceptionHandler", lambda _e, a: self._exc.add_veh(a.u32(1), a.u32(0)), stack_cleanup=8)
        self.register_api_handler("kernel32.dll", "RemoveVectoredExceptionHandler", lambda _e, a: self._exc.remove_veh(a.u32(0)), stack_cleanup=4)
        self.register_api_handler("ntdll.dll", "RtlAddVectoredExceptionHandler", lambda _e, a: self._exc.add_veh(a.u32(1), a.u32(0)), stack_cleanup=8)
        self.register_api_handler("ntdll.dll", "RtlRemoveVectoredExceptionHandler", lambda _e, a: self._exc.remove_veh(a.u32(0)), stack_cleanup=4)
        self.register_api_handler("ntdll.dll", "NtQueryInformationProcess", self._api_nt_query_info_process, stack_cleanup=20)
        self.register_api_handler("msvcrt.dll", "malloc", self._api_malloc, stack_cleanup=0)
        self.register_api_handler("msvcrt.dll", "calloc", self._api_calloc, stack_cleanup=0)
        self.register_api_handler("msvcrt.dll", "free", lambda _e, _a: 0, stack_cleanup=0)
        self.register_api_handler("msvcrt.dll", "memcpy", self._api_memcpy, stack_cleanup=0)
        self.register_api_handler("msvcrt.dll", "memset", self._api_memset, stack_cleanup=0)
        self.register_api_handler("msvcrt.dll", "strlen", self._api_strlen, stack_cleanup=0)
        if self.sandbox is not None:
            self.attach_sandbox(self.sandbox)

    def attach_sandbox(self, sandbox: SandboxService) -> None:
        self.sandbox = sandbox
        self._sandbox_bridge = WinSandboxApiBridge(sandbox, ptr_size=4)
        self._sandbox_bridge.install_win32(self.register_api_handler)

    def _api_check_remote_dbg(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u32(1)
        if out:
            emu.memory.write_u32(out, 0)
        return 1

    def _api_heap_alloc(self, emu: EmuContext, args: AbiArgs) -> int:
        flags = args.u32(1)
        size = max(args.u32(2), 1)
        addr = self._heap_ptr
        self._heap_ptr += (size + 15) & ~15
        if flags & 0x8:
            emu.memory.write(addr, b"\x00" * size)
        return addr

    def _api_malloc(self, _emu: EmuContext, args: AbiArgs) -> int:
        size = max(args.u32(0), 1)
        addr = self._heap_ptr
        self._heap_ptr += (size + 15) & ~15
        return addr

    def _api_calloc(self, emu: EmuContext, args: AbiArgs) -> int:
        total = max(args.u32(0) * args.u32(1), 1)
        addr = self._heap_ptr
        self._heap_ptr += (total + 15) & ~15
        emu.memory.write(addr, b"\x00" * total)
        return addr

    def _api_memcpy(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, src, size = args.u32(0), args.u32(1), args.u32(2)
        if size > 0:
            emu.memory.write(dst, emu.memory.read(src, size))
        return dst

    def _api_memset(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, val, size = args.u32(0), args.u32(1) & 0xFF, args.u32(2)
        if size > 0:
            emu.memory.write(dst, bytes((val,)) * size)
        return dst

    def _api_strlen(self, emu: EmuContext, args: AbiArgs) -> int:
        return len(emu.memory.read_cstr(args.u32(0)).encode("utf-8"))

    def _api_virtual_alloc(self, emu: EmuContext, args: AbiArgs) -> int:
        req = args.u32(0)
        size = _align_up(max(args.u32(1), 1))
        prot = self._win_prot(args.u32(3))
        if req:
            emu.memory.map(req, size, prot, label="va32_alloc")
            return req
        addr = self._va_ptr
        self._va_ptr += size
        emu.memory.map(addr, size, prot, label="va32_alloc")
        return addr

    def _api_virtual_protect(self, emu: EmuContext, args: AbiArgs) -> int:
        addr, size, new_prot, old_ptr = args.u32(0), args.u32(1), args.u32(2), args.u32(3)
        if old_ptr:
            emu.memory.write_u32(old_ptr, self._prot_to_win(emu.memory.prot_of(addr) or MemProt.RW))
        emu.memory.protect(addr, max(size, 1), self._win_prot(new_prot))
        return 1

    def _api_get_module_a(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u32(0)
        if ptr == 0:
            return self._module_bases.get("ntdll.dll", MODULE_BASE)
        name = emu.memory.read_cstr(ptr).lower()
        return self._module_bases.get(name if name.endswith(".dll") else name + ".dll", 0)

    def _api_get_module_w(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u32(0)
        if ptr == 0:
            return self._module_bases.get("ntdll.dll", MODULE_BASE)
        name = emu.memory.read_wstr(ptr).lower()
        return self._module_bases.get(name if name.endswith(".dll") else name + ".dll", 0)

    def _api_get_proc_address(self, emu: EmuContext, args: AbiArgs) -> int:
        mod_base = args.u32(0)
        sym = emu.memory.read_cstr(args.u32(1))
        for mod_name, base in self._module_bases.items():
            if base == mod_base:
                ex = self._module_exports.get(mod_name, {})
                if sym in ex:
                    return ex[sym]
                return self._register_dynamic_export(emu, mod_name, sym, 0)
        return 0

    def _api_qpc(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u32(0)
        if out:
            emu.memory.write_u64(out, emu.virtual_tsc)
        return 1

    def _api_qpf(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u32(0)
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
        self._tls_slots[args.u32(0)] = args.u32(1)
        return 1

    def _api_set_last_error(self, _emu: EmuContext, args: AbiArgs) -> int:
        self._last_error = args.u32(0)
        return 0

    def _api_nt_query_info_process(self, emu: EmuContext, args: AbiArgs) -> int:
        info_class = args.u32(1)
        out_buf = args.u32(2)
        if info_class in (7, 30, 31) and out_buf:
            emu.memory.write_u32(out_buf, 1 if info_class == 31 else 0)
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

    def _register_dynamic_export(self, emu: EmuContext, module: str, symbol: str, cleanup: int) -> int:
        key = module.lower()
        base = self._module_bases[key]
        ex = self._module_exports[key]
        if symbol in ex:
            va = ex[symbol]
            sid = self._target_to_stub_id[(key, symbol)]
            emu.memory.write(va, _encode_win32_stub(sid, cleanup))
            return va
        va = base + 0x1000 + len(ex) * 16
        sid = self._next_stub_id
        self._next_stub_id += 1
        emu.memory.write(va, _encode_win32_stub(sid, cleanup))
        self._stub_id_to_target[sid] = (key, symbol)
        self._target_to_stub_id[(key, symbol)] = sid
        ex[symbol] = va
        return va

    def _build_fake_module(self, emu: EmuContext, name: str, base: int, syms: tuple[tuple[str, int], ...]) -> None:
        emu.memory.map(base, MODULE_MAP_SIZE, MemProt.RWX, label=f"fake32:{name}")
        exports: dict[str, int] = {}
        stub_off = 0x1000
        for sym, default_cleanup in syms:
            va = base + stub_off
            stub_off += 16
            sid = self._next_stub_id
            self._next_stub_id += 1
            cleanup = self._api_cleanups.get((name, sym), default_cleanup)
            emu.memory.write(va, _encode_win32_stub(sid, cleanup))
            self._stub_id_to_target[sid] = (name, sym)
            self._target_to_stub_id[(name, sym)] = sid
            exports[sym] = va
        emu.memory.write(base, b"MZ")
        emu.memory.write_u32(base + 0x3C, 0x80)
        emu.memory.write(base + 0x80, b"PE\x00\x00")
        emu.memory.write_u16(base + 0x84, 0x014C)
        emu.memory.write_u16(base + 0x98, 0x010B)
        self._module_bases[name] = base
        self._module_exports[name] = exports

    def _on_syscall(self, emu: EmuContext) -> None:
        eax = emu.read_reg("eax")
        if eax in self._syscall_handlers:
            ret = self._syscall_handlers[eax](emu, emu.abi_args("stdcall"))
            emu.write_reg("eax", ret & MASK32)
            return
        target = self._stub_id_to_target.get(eax)
        if target is None:
            self._unresolved[f"int81:{eax:#x}"] += 1
            emu.write_reg("eax", 0)
            return
        mod, sym = target
        handler = self._api_handlers.get(target)
        if handler is None:
            self._unresolved[f"{mod}!{sym}"] += 1
            emu.write_reg("eax", 0)
            return
        ret = handler(emu, emu.abi_args("stdcall"))
        emu.write_reg("eax", ret & MASK32)
        if target in self._api_u64_ret:
            emu.write_reg("edx", (ret >> 32) & MASK32)

    def _on_cpuid(self, _emu: EmuContext, leaf: int, _subleaf: int) -> tuple[int, int, int, int]:
        if leaf == 0:
            vebx, vedx, vecx = struct.unpack("<III", b"GenuineIntel")
            return (0xD, vebx, vecx, vedx)
        if leaf == 1:
            return (0x000306C3, 0x00040800, 1, 0x0F800000)
        return (0, 0, 0, 0)

    def _setup_gdt_and_teb(self, emu: EmuContext) -> None:
        emu.memory.map(GDT_ADDR, PAGE, MemProt.RW, label="gdt32")
        gdt = b"".join([
            b"\x00" * 8,
            _gdt_entry(0, 0xFFFFF, 0x9A, 0xC),
            _gdt_entry(0, 0xFFFFF, 0x92, 0xC),
            _gdt_entry(TEB32_ADDR, 0x0FFF, 0x92, 0x4),
        ])
        emu.memory.write(GDT_ADDR, gdt)
        emu.write_gdtr(GDT_ADDR, len(gdt) - 1)  # type: ignore[attr-defined]
        emu.write_reg("cs", 0x08)
        emu.write_reg("ds", 0x10)
        emu.write_reg("es", 0x10)
        emu.write_reg("ss", 0x10)
        emu.write_reg("fs", 0x18)

        emu.memory.write_u32(TEB32_ADDR + 0x00, 0xFFFFFFFF)
        emu.memory.write_u32(TEB32_ADDR + 0x04, STACK_TOP)
        emu.memory.write_u32(TEB32_ADDR + 0x08, STACK_TOP - STACK_SIZE)
        emu.memory.write_u32(TEB32_ADDR + 0x18, TEB32_ADDR)
        emu.memory.write_u32(TEB32_ADDR + 0x30, PEB32_ADDR)
        emu.memory.write_u8(PEB32_ADDR + 0x02, 0)
        emu.memory.write_u32(PEB32_ADDR + 0x68, 0)

    def initialize(self, emu: EmuContext, image: Optional[BinaryImage] = None) -> None:
        self._emu = emu
        emu.os_env = self
        emu.exit_addr = EXIT_ADDR
        emu.memory.map(STACK_TOP - STACK_INIT_SIZE, STACK_INIT_SIZE, MemProt.RW, label="stack32")
        if hasattr(emu, "register_lazy_stack"):
            emu.register_lazy_stack(STACK_TOP - STACK_SIZE, STACK_TOP, MemProt.RW)  # type: ignore[attr-defined]
        emu.memory.map(TEB32_ADDR, PAGE, MemProt.RW, label="teb32")
        emu.memory.map(PEB32_ADDR, PAGE, MemProt.RW, label="peb32")
        emu.memory.map(SYS_AREA, SYS_SIZE, MemProt.RW, label="sys32_area")
        emu.memory.map(KUSER_ADDR, PAGE, MemProt.READ, label="kuser_shared_data")
        emu.memory.map(HEAP_BASE, HEAP_INIT_SIZE, MemProt.RW, label="heap32")

        self._setup_gdt_and_teb(emu)
        emu.write_reg("esp", STACK_TOP - 0x2000)
        self._exc.initialize(emu, TEB32_ADDR)

        base = MODULE_BASE
        for mod_name, syms in _DEFAULT_WIN32_EXPORTS.items():
            self._build_fake_module(emu, mod_name, base, syms)
            base += MODULE_STRIDE
        emu.memory.map(EXIT_ADDR, PAGE, MemProt.RX, label="exit32_sentinel")
        emu.memory.write(EXIT_ADDR, b"\xC3")

        emu.set_syscall_dispatcher(self._on_syscall)
        emu.set_cpuid_handler(self._on_cpuid)
        emu.set_exception_dispatcher(self.dispatch_exception)

        if image is not None:
            emu.memory.map(image.image_base, _align_up(image.size_of_image), MemProt.RWX, label="image32")
            hdr_end = min(len(image.raw_bytes), image.sections()[0].raw_offset if image.sections() else 0x400)
            emu.memory.write(image.image_base, image.raw_bytes[:hdr_end])
            for sec in image.sections():
                if sec.raw_size > 0 and sec.raw_offset < len(image.raw_bytes):
                    take = min(sec.raw_size, len(image.raw_bytes) - sec.raw_offset)
                    emu.memory.write(sec.va, image.raw_bytes[sec.raw_offset:sec.raw_offset + take])
            emu.memory.write_u32(PEB32_ADDR + 0x08, image.image_base & MASK32)
            emu.set_nx_resolver(lambda addr: sec.name if (sec := image.section_containing(addr)) is not None else None)

    def register_api_handler(
        self,
        module: str,
        symbol: str,
        handler: ApiHandler,
        *,
        stack_cleanup: int = 0,
        returns_u64: bool = False,
    ) -> None:
        key = (module.lower(), symbol)
        self._api_handlers[key] = handler
        self._api_cleanups[key] = stack_cleanup
        if returns_u64:
            self._api_u64_ret.add(key)
        if self._emu is not None and module.lower() in self._module_bases:
            self._register_dynamic_export(self._emu, module.lower(), symbol, stack_cleanup)

    def register_syscall_handler(self, syscall_num: int, handler: ApiHandler) -> None:
        self._syscall_handlers[syscall_num] = handler

    def dispatch_exception(self, emu: EmuContext, exc: CpuException) -> bool:
        return self._exc.dispatch(emu, exc)

    def lookup_export(self, module: str, symbol: str) -> Optional[int]:
        return self._module_exports.get(module.lower(), {}).get(symbol)

    def unresolved_api_calls(self) -> Mapping[str, int]:
        return dict(self._unresolved)
