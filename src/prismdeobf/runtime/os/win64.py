from __future__ import annotations

import collections
import json
import math
import os
from pathlib import Path
import re
import struct
from typing import Mapping, Optional

import pefile

from prismdeobf.api.arch import ArchKind
from prismdeobf.api.emu import AbiArgs, CpuException, EmuContext, MemProt, StopReason
from prismdeobf.api.model import BinaryImage
from prismdeobf.api.sandbox import SandboxService
from prismdeobf.api.spi import ApiHandler

from .common import CrtMemoryMixin
from .sandbox_apis import WinSandboxApiBridge
from .win_exceptions import Win64ExceptionDispatcher

PAGE = 0x1000
MASK64 = (1 << 64) - 1
MASK32 = 0xFFFFFFFF

STACK_TOP = 0x000000C880000000
STACK_SIZE = 0x400000
TEB_ADDR = 0x000000C990000000
PEB_ADDR = 0x000000C990010000
SYS_AREA = 0x000000C990100000
SYS_SIZE = 0x10000
KUSER_ADDR = 0x7FFE0000
MODULE_BASE = 0x00007FFAF0000000
MODULE_STRIDE = 0x400000
EXPORT_DIR_RVA = 0x1000
HEAP_BASE = 0x0000015000000000
HEAP_INIT_SIZE = 0x40000
HEAP_GROW_CHUNK = 0x100000
STACK_INIT_SIZE = 0x40000
HEAP_MAX_DEFAULT = 0x30000000
VA_BASE = 0x0000020000000000
EXIT_ADDR = 0x00007FFAF0000000 - 0x20000
THUNK_AREA = EXIT_ADDR + 0x1000

_INITTERM_THUNK = bytes.fromhex(
    "53564883EC284889CB4889D6"
    "4839F37310488B034885C07402FFD04883C308EBEB"
    "31C04883C4285E5BC3"
)
_INITTERM_E_THUNK = bytes.fromhex(
    "53564883EC284889CB4889D6"
    "4839F37314488B034885C07406FFD085C075084883C308EBE7"
    "31C04883C4285E5BC3"
)

_DEFAULT_EXPORTS: dict[str, tuple[str, ...]] = {
    "ntdll.dll": (
        "NtQueryInformationProcess", "NtProtectVirtualMemory", "NtAllocateVirtualMemory",
        "NtFreeVirtualMemory", "NtQuerySystemTime", "NtQuerySystemInformation",
        "NtSetInformationThread", "NtQueryVirtualMemory", "NtRaiseHardError",
        "NtClose", "NtTerminateProcess", "ZwQueryInformationProcess", "ZwProtectVirtualMemory",
        "ZwAllocateVirtualMemory", "ZwFreeVirtualMemory", "ZwQuerySystemInformation",
        "ZwSetInformationThread", "ZwQueryVirtualMemory", "ZwClose", "ZwRaiseHardError",
        "ZwTerminateProcess",
        "RtlAddVectoredExceptionHandler", "RtlRemoveVectoredExceptionHandler",
        "RtlAddVectoredContinueHandler", "RtlGetVersion", "RtlCaptureContext",
        "RtlLookupFunctionEntry", "RtlVirtualUnwind", "RtlUnwindEx",
        "RtlInitializeCriticalSection", "RtlEnterCriticalSection",
        "RtlLeaveCriticalSection", "RtlDeleteCriticalSection",
        "RtlAllocateHeap", "RtlFreeHeap", "RtlReAllocateHeap", "RtlSizeHeap",
        "RtlExitUserProcess", "LdrLoadDll", "LdrGetProcedureAddress",
    ),
    "kernel32.dll": (
        "GetModuleHandleA", "GetModuleHandleW", "GetModuleHandleExA", "GetModuleHandleExW",
        "LoadLibraryA", "LoadLibraryW", "LoadLibraryExA", "LoadLibraryExW", "FreeLibrary",
        "GetProcAddress", "GetModuleFileNameA", "GetModuleFileNameW",
        "VirtualAlloc", "VirtualAllocEx", "VirtualProtect", "VirtualFree",
        "VirtualQuery", "VirtualQueryEx", "FlushInstructionCache",
        "GetProcessHeap", "HeapCreate", "HeapDestroy", "HeapAlloc", "HeapFree", "HeapReAlloc", "HeapSize",
        "LocalAlloc", "LocalFree", "GlobalAlloc", "GlobalFree", "GlobalMemoryStatusEx",
        "IsDebuggerPresent", "CheckRemoteDebuggerPresent",
        "GetTickCount", "GetTickCount64", "QueryPerformanceCounter", "QueryPerformanceFrequency",
        "GetCurrentProcess", "GetCurrentProcessId", "GetCurrentThread", "GetCurrentThreadId",
        "OpenProcess", "OpenThread", "GetThreadContext", "SetThreadContext", "RaiseException",
        "OutputDebugStringA", "OutputDebugStringW",
        "InitializeCriticalSection", "InitializeCriticalSectionAndSpinCount",
        "InitializeCriticalSectionEx", "EnterCriticalSection", "LeaveCriticalSection", "DeleteCriticalSection",
        "InitializeSListHead", "InitializeSRWLock",
        "AcquireSRWLockExclusive", "ReleaseSRWLockExclusive",
        "AcquireSRWLockShared", "ReleaseSRWLockShared",
        "TlsAlloc", "TlsGetValue", "TlsSetValue", "TlsFree",
        "FlsAlloc", "FlsGetValue", "FlsSetValue", "FlsFree",
        "GetLastError", "SetLastError", "SetErrorMode", "SetThreadPriority", "IsWow64Process",
        "AddVectoredExceptionHandler", "RemoveVectoredExceptionHandler",
        "AddVectoredContinueHandler", "SetUnhandledExceptionFilter", "UnhandledExceptionFilter", "RtlUnwindEx",
        "GetSystemTimeAsFileTime", "GetSystemTimePreciseAsFileTime", "GetSystemInfo", "GetNativeSystemInfo",
        "GetVersion", "GetVersionExA", "GetVersionExW",
        "GetSystemDirectoryA", "GetSystemDirectoryW",
        "GetWindowsDirectoryA", "GetWindowsDirectoryW",
        "GetCurrentDirectoryA", "GetCurrentDirectoryW", "SetCurrentDirectoryA", "SetCurrentDirectoryW",
        "GetTempPathA", "GetTempPathW",
        "GetUserDefaultUILanguage", "GetUserDefaultLangID", "GetSystemDefaultUILanguage", "GetSystemDefaultLangID",
        "GetUserDefaultLCID", "GetSystemDefaultLCID", "GetThreadLocale",
        "GetCommandLineA", "GetCommandLineW", "GetStartupInfoA", "GetStartupInfoW",
        "GetEnvironmentVariableA", "GetEnvironmentVariableW", "GetEnvironmentStringsA", "GetEnvironmentStringsW",
        "GetStdHandle", "GetFileType", "GetCPInfo", "GetACP", "GetOEMCP",
        "MultiByteToWideChar", "WideCharToMultiByte",
        "EncodePointer", "DecodePointer", "IsProcessorFeaturePresent", "GetProcessAffinityMask",
        "Sleep", "SleepEx", "SwitchToThread", "CreateThread", "GetExitCodeThread",
        "DisableThreadLibraryCalls", "SetConsoleCtrlHandler",
        "CreateEventA", "CreateEventW", "CreateEventExW", "SetEvent", "ResetEvent",
        "CreateMutexA", "CreateMutexW", "CreateMutexExW", "ReleaseMutex",
        "CreateSemaphoreA", "CreateSemaphoreW",
        "WaitForSingleObject", "WaitForSingleObjectEx", "WaitForMultipleObjects",
        "CreateFileA", "CreateFileW", "ReadFile", "WriteFile", "GetFileSize", "CloseHandle",
        "CreateFileMappingA", "CreateFileMappingW", "MapViewOfFile", "UnmapViewOfFile",
        "FindFirstFileA", "FindFirstFileW",
        "IsBadReadPtr", "IsBadWritePtr", "IsBadCodePtr", "IsBadHugeReadPtr",
        "GetSystemFirmwareTable", "lstrlenA", "lstrcpyW", "lstrcatW",
        "ExitProcess", "TerminateProcess", "FatalAppExitA", "FatalAppExitW",
    ),
    "kernelbase.dll": (
        "GetModuleHandleA", "GetModuleHandleW", "GetModuleHandleExA", "GetModuleHandleExW",
        "LoadLibraryA", "LoadLibraryW", "LoadLibraryExA", "LoadLibraryExW", "FreeLibrary",
        "GetProcAddress", "VirtualAlloc", "VirtualProtect", "VirtualFree", "VirtualQuery",
        "IsDebuggerPresent", "CheckRemoteDebuggerPresent", "GetLastError", "SetLastError",
        "GetThreadContext", "SetThreadContext", "RaiseException",
        "OutputDebugStringA", "OutputDebugStringW",
        "GetSystemInfo", "GetNativeSystemInfo", "GetCurrentProcessId", "GetCurrentThreadId",
        "Sleep", "SleepEx", "TlsAlloc", "TlsGetValue", "TlsSetValue",
        "FlsAlloc", "FlsGetValue", "FlsSetValue", "FlsFree",
        "MultiByteToWideChar", "WideCharToMultiByte",
        "TerminateProcess", "ExitProcess",
    ),
    "ucrtbase.dll": (
        "malloc", "free", "calloc", "realloc", "_aligned_malloc", "_aligned_free",
        "memcpy", "memmove", "memset", "memcmp", "memchr",
        "strlen", "strcmp", "strncmp", "strcpy", "strncpy", "wcslen",
        "strtol", "strtoul", "strtoll", "strtoull", "fwrite",
        "fmod", "fmodf", "sqrt", "sqrtf", "floor", "ceil",
        "strchr", "strstr", "strcat", "strncat", "wcscmp", "wcsncmp",
        "atoi", "atof", "_chkstk", "__chkstk", "__C_specific_handler",
        "_initterm", "_initterm_e", "_crt_atexit",
        "_configure_narrow_argv", "_initialize_narrow_environment",
        "_initialize_onexit_table", "_register_onexit_function", "_execute_onexit_table",
        "_cexit", "_c_exit", "_set_new_mode", "_beginthreadex", "abort", "_errno",
        "__p___argc", "__p___argv", "__p__environ", "__acrt_iob_func",
        "___lc_codepage_func", "__daylight", "__stdio_common_vfprintf",
    ),
    "msvcrt.dll": (
        "malloc", "free", "calloc", "realloc", "_aligned_malloc", "_aligned_free",
        "memcpy", "memmove", "memset", "memcmp", "memchr",
        "strlen", "strcmp", "strncmp", "strcpy", "strncpy", "wcslen",
        "strtol", "strtoul", "strtoll", "strtoull", "fwrite",
        "fmod", "fmodf", "sqrt", "sqrtf", "floor", "ceil",
        "strchr", "strstr", "strcat", "strncat", "wcscmp", "wcsncmp",
        "atoi", "atof", "_chkstk", "__chkstk", "__C_specific_handler",
        "_initterm", "_initterm_e", "_crt_atexit",
        "_initialize_onexit_table", "_register_onexit_function", "_execute_onexit_table",
        "_configure_narrow_argv", "_initialize_narrow_environment",
        "_cexit", "_c_exit", "_set_new_mode", "_beginthreadex", "abort", "_errno",
        "__p___argc", "__p___argv", "__p__environ", "__acrt_iob_func",
        "___lc_codepage_func", "__daylight",
    ),
    "user32.dll": (
        "MessageBoxA", "MessageBoxW", "MessageBoxExA", "MessageBoxExW",
        "wsprintfA", "wsprintfW", "FindWindowA", "FindWindowW", "FindWindowExA", "FindWindowExW",
        "EnumWindows", "GetForegroundWindow", "GetDesktopWindow", "GetSystemMetrics",
    ),
    "advapi32.dll": (
        "RegOpenKeyA", "RegOpenKeyW", "RegOpenKeyExA", "RegOpenKeyExW",
        "RegQueryValueExA", "RegQueryValueExW", "RegSetValueExA", "RegSetValueExW",
        "RegCloseKey", "OpenProcessToken", "OpenThreadToken",
    ),
    "shell32.dll": ("IsUserAnAdmin",),
    "shlwapi.dll": ("PathFindFileNameA", "PathFindFileNameW"),
    "winhttp.dll": (
        "WinHttpOpen", "WinHttpConnect", "WinHttpOpenRequest",
        "WinHttpSendRequest", "WinHttpReceiveResponse", "WinHttpReadData", "WinHttpCloseHandle",
    ),
    "ws2_32.dll": ("WSAStartup", "socket", "connect", "send", "recv", "closesocket"),
    "jvm.dll": ("JNI_GetCreatedJavaVMs",),
    "java.exe": ("main",),
}

_KNOWN_SYSTEM_MODULES = frozenset({
    "ntdll.dll", "kernel32.dll", "kernelbase.dll", "user32.dll", "advapi32.dll",
    "shell32.dll", "shlwapi.dll", "ucrtbase.dll", "msvcrt.dll", "gdi32.dll",
    "ole32.dll", "winhttp.dll", "ws2_32.dll", "jvm.dll", "java.exe",
})

_INVALID_HANDLE_VALS = frozenset({0, 0xFFFFFFFF, MASK64})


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


def _load_export_manifest(manifest_path: str | Path) -> tuple[dict[str, list[tuple[str, Optional[str]]]], dict[str, int]]:
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    raw_ex = data.get("exports", {})
    exports: dict[str, list[tuple[str, Optional[str]]]] = {}
    for dll, rows in raw_ex.items():
        parsed: list[tuple[str, Optional[str]]] = []
        for item in rows:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                parsed.append((str(item[0]), str(item[1]) if item[1] is not None else None))
            elif isinstance(item, str):
                parsed.append((item, None))
        exports[str(dll).lower()] = parsed
    syscalls = {str(k): int(v) for k, v in data.get("syscalls", {}).items()}
    return exports, syscalls


class Win64PeOsEnv(CrtMemoryMixin):
    env_id = "win64-pe"
    supported_arches = frozenset({ArchKind.X86_64})
    _crt_is_64 = True

    def _crt_alloc(self, emu: EmuContext, size: int, *, zero: bool) -> int:
        return self._alloc_heap_mem(emu, size, zero=zero)

    def __init__(
        self,
        *,
        probe_host_ntdll: bool = True,
        system32_dir: str = r"C:\Windows\System32",
        export_manifest: Optional[str | Path] = None,
        sandbox: Optional[SandboxService] = None,
        stop_on_hard_error: bool = True,
        keep_rwx_on_protect: bool = False,
        heap_size_mb: int = 0,
    ) -> None:
        self._probe_host_ntdll = probe_host_ntdll
        self._system32_dir = system32_dir
        self._export_manifest_path = str(export_manifest) if export_manifest else None
        self._manifest_exports: dict[str, list[tuple[str, Optional[str]]]] = {}
        self._manifest_syscalls: dict[str, int] = {}
        if self._export_manifest_path and os.path.isfile(self._export_manifest_path):
            self._manifest_exports, self._manifest_syscalls = _load_export_manifest(self._export_manifest_path)

        self.sandbox = sandbox
        self.stop_on_hard_error = stop_on_hard_error
        self.keep_rwx_on_protect = keep_rwx_on_protect
        self._heap_max_bytes = max(heap_size_mb * 1024 * 1024, HEAP_MAX_DEFAULT) if heap_size_mb > 0 else HEAP_MAX_DEFAULT
        self.hard_errors: list[tuple[str, str]] = []
        self._sandbox_bridge: Optional[WinSandboxApiBridge] = None
        self._api_handlers: dict[tuple[str, str], ApiHandler] = {}
        self._syscall_handlers: dict[int, ApiHandler] = {}
        self._stub_id_to_target: dict[int, tuple[str, str]] = {}
        self._addr_to_target: dict[int, tuple[str, str]] = {}
        self._module_bases: dict[str, int] = {}
        self._module_sizes: dict[str, int] = {}
        self._module_exports: dict[str, dict[str, int]] = {}
        self._module_ordinals: dict[str, dict[int, int]] = {}
        self._module_next_stub_rva: dict[str, int] = {}
        self._module_stub_limit_rva: dict[str, int] = {}
        self._next_module_base = MODULE_BASE
        self._unresolved: collections.Counter[str] = collections.Counter()
        self._tls_slots: dict[int, int] = {}
        self._fls_slots: dict[int, int] = {}
        self._fls_callbacks: dict[int, int] = {}
        self._next_tls = 1
        self._next_fls = 1
        self._next_handle = 0x600
        self._last_error = 0
        self._heap_ptr = HEAP_BASE
        self._heap_mapped_end = HEAP_BASE
        self._heap_sizes: dict[int, int] = {}
        self._va_ptr = VA_BASE
        self._sys_ptr = SYS_AREA
        self._next_stub_id = 0x10000
        self._initterm_va = 0
        self._initterm_e_va = 0
        self._exc = Win64ExceptionDispatcher()
        self._emu: Optional[EmuContext] = None
        self._cmdline_a = 0
        self._cmdline_w = 0
        self._envstr_a = 0
        self._envstr_w = 0
        self._crt_bufs: dict[str, int] = {}
        self._cpuid_leaves = self._build_cpuid_leaves()
        self._install_builtin_handlers()

    @staticmethod
    def _build_cpuid_leaves() -> dict[tuple[int, int], tuple[int, int, int, int]]:
        vebx, vedx, vecx = _vendor_words("GenuineIntel")
        brand = struct.unpack("<12I", b"Intel(R) Core(TM) i7-6700K CPU @ 4.00GHz".ljust(48, b"\x00"))
        return {
            (0x0, 0): (0x16, vebx, vecx, vedx),
            (0x1, 0): (0x000906EA, 0x00100800, 0x7FFAFBFF, 0xBFEBFBFF),
            (0x7, 0): (0, 0x029C6FBF, 0, 0),
            (0x80000000, 0): (0x80000008, 0, 0, 0),
            (0x80000001, 0): (0, 0, 0, 0x2C100800),
            (0x80000002, 0): brand[0:4],
            (0x80000003, 0): brand[4:8],
            (0x80000004, 0): brand[8:12],
        }

    @staticmethod
    def _normalize_dll_name(name: str) -> str:
        low = name.lower().replace("/", "\\").rsplit("\\", 1)[-1]
        if not low.endswith((".dll", ".exe")):
            low += ".dll"
        return low

    @staticmethod
    def _resolve_module_alias(name: str) -> str:
        low = Win64PeOsEnv._normalize_dll_name(name)
        if low.startswith("api-ms-win-crt-"):
            return "ucrtbase.dll"
        if low.startswith("api-ms-win-core-"):
            return "kernelbase.dll"
        if low.startswith("ext-ms-win-"):
            return "kernel32.dll"
        return low

    def _module_fallback_chain(self, mod: str) -> tuple[str, ...]:
        m = self._resolve_module_alias(mod)
        if m == "kernelbase.dll":
            return ("kernelbase.dll", "kernel32.dll", "ntdll.dll")
        if m == "ucrtbase.dll":
            return ("ucrtbase.dll", "msvcrt.dll")
        if m == "msvcrt.dll":
            return ("msvcrt.dll", "ucrtbase.dll")
        if m == "kernel32.dll":
            return ("kernel32.dll", "kernelbase.dll", "ntdll.dll")
        if m == "shell32.dll":
            return ("shell32.dll", "kernel32.dll")
        return (m,)

    def _symbols_for_module(self, name: str) -> list[tuple[str, Optional[str]]]:
        alias = self._resolve_module_alias(name)
        if name in self._manifest_exports:
            return self._manifest_exports[name]
        if alias in self._manifest_exports:
            return self._manifest_exports[alias]
        defaults = _DEFAULT_EXPORTS.get(name) or _DEFAULT_EXPORTS.get(alias) or ()
        return [(s, None) for s in defaults]

    def _alloc_sys(self, size: int) -> int:
        aligned = (size + 15) & ~15
        addr = self._sys_ptr
        end = addr + aligned
        if self._emu is not None and not self._emu.memory.is_mapped(addr, aligned):
            g_base = addr & ~0xFFF
            g_end = _align_up(end, 0x10000)
            self._emu.memory.map(g_base, g_end - g_base, MemProt.RW, label="sys_area_grow")
        self._sys_ptr = end
        return addr

    def alloc_guest_memory(self, emu: EmuContext, size: int, *, align: int = 16, zero: bool = False) -> int:
        actual = max(size, 1)
        aligned_addr = (self._heap_ptr + align - 1) & ~(align - 1)
        end = aligned_addr + actual + 16
        if end > HEAP_BASE + self._heap_max_bytes:
            raise RuntimeError(f"Win64 guest heap exhausted: {end - HEAP_BASE:#x} > {self._heap_max_bytes:#x}")
        if end > self._heap_mapped_end:
            grow_end = _align_up(end, HEAP_GROW_CHUNK)
            grow_end = min(grow_end, HEAP_BASE + self._heap_max_bytes)
            emu.memory.map(self._heap_mapped_end, grow_end - self._heap_mapped_end, MemProt.RW, label="heap_grow")
            self._heap_mapped_end = grow_end
        if zero:
            emu.memory.write(aligned_addr, b"\x00" * actual)
        self._heap_sizes[aligned_addr] = actual
        self._heap_ptr = end
        return aligned_addr

    def _alloc_heap_mem(self, emu: EmuContext, size: int, zero: bool = False) -> int:
        return self.alloc_guest_memory(emu, size, align=16, zero=zero)

    def _record_hard_error(self, emu: EmuContext, api: str, msg: str) -> None:
        self.hard_errors.append((api, msg))
        if self.stop_on_hard_error:
            emu.request_stop(StopReason.USER_STOP, f"hard_error:{api}:{msg}")

    def _new_handle(self) -> int:
        self._next_handle += 4
        return self._next_handle

    def refresh_exception_table(self, emu: EmuContext) -> int:
        return self._exc.refresh_from_image_memory(emu)

    def _install_builtin_handlers(self) -> None:
        # 通用内存/堆/反调试/时间/TLS/FLS/异常/CRT 桩
        self.register_api_handler("kernel32.dll", "IsDebuggerPresent", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "CheckRemoteDebuggerPresent", self._api_check_remote_dbg)
        self.register_api_handler("kernel32.dll", "GetCurrentProcess", lambda _e, _a: MASK64)
        self.register_api_handler("kernel32.dll", "GetCurrentProcessId", lambda _e, _a: 4242)
        self.register_api_handler("kernel32.dll", "GetCurrentThread", lambda _e, _a: MASK64 - 1)
        self.register_api_handler("kernel32.dll", "GetCurrentThreadId", lambda _e, _a: 4343)
        self.register_api_handler("kernel32.dll", "OpenThread", lambda _e, _a: 0x500)
        self.register_api_handler("kernel32.dll", "OpenProcess", lambda _e, _a: self._new_handle())
        self.register_api_handler("kernel32.dll", "GetProcessHeap", lambda _e, _a: HEAP_BASE)
        self.register_api_handler("kernel32.dll", "HeapCreate", lambda _e, _a: HEAP_BASE)
        self.register_api_handler("kernel32.dll", "HeapDestroy", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "HeapAlloc", self._api_heap_alloc)
        self.register_api_handler("kernel32.dll", "HeapReAlloc", self._api_heap_realloc)
        self.register_api_handler("kernel32.dll", "HeapSize", lambda _e, a: self._heap_sizes.get(a.u64(2), 0))
        self.register_api_handler("kernel32.dll", "HeapFree", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "LocalAlloc", self._api_local_alloc)
        self.register_api_handler("kernel32.dll", "LocalFree", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "GlobalAlloc", self._api_local_alloc)
        self.register_api_handler("kernel32.dll", "GlobalFree", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "GlobalMemoryStatusEx", self._api_global_mem_status)
        self.register_api_handler("kernel32.dll", "VirtualAlloc", self._api_virtual_alloc)
        self.register_api_handler("kernel32.dll", "VirtualAllocEx", self._api_virtual_alloc_ex)
        self.register_api_handler("kernel32.dll", "VirtualProtect", self._api_virtual_protect)
        self.register_api_handler("kernel32.dll", "VirtualFree", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "VirtualQuery", self._api_virtual_query)
        self.register_api_handler("kernel32.dll", "VirtualQueryEx", self._api_virtual_query_ex)
        self.register_api_handler("kernel32.dll", "FlushInstructionCache", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "GetModuleHandleA", self._api_get_module_a)
        self.register_api_handler("kernel32.dll", "GetModuleHandleW", self._api_get_module_w)
        self.register_api_handler("kernel32.dll", "GetModuleHandleExA", self._api_get_module_ex_a)
        self.register_api_handler("kernel32.dll", "GetModuleHandleExW", self._api_get_module_ex_w)
        self.register_api_handler("kernel32.dll", "LoadLibraryA", self._api_load_library_a)
        self.register_api_handler("kernel32.dll", "LoadLibraryW", self._api_load_library_w)
        self.register_api_handler("kernel32.dll", "LoadLibraryExA", self._api_load_library_a)
        self.register_api_handler("kernel32.dll", "LoadLibraryExW", self._api_load_library_w)
        self.register_api_handler("kernel32.dll", "FreeLibrary", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "GetProcAddress", self._api_get_proc_address)
        self.register_api_handler("kernel32.dll", "GetModuleFileNameA", self._api_get_mod_filename_a)
        self.register_api_handler("kernel32.dll", "GetModuleFileNameW", self._api_get_mod_filename_w)
        self.register_api_handler("kernel32.dll", "GetTickCount", lambda e, _a: (e.virtual_tsc // 1_000_000) & 0xFFFFFFFF)
        self.register_api_handler("kernel32.dll", "GetTickCount64", lambda e, _a: e.virtual_tsc // 1_000_000)
        self.register_api_handler("kernel32.dll", "QueryPerformanceCounter", self._api_qpc)
        self.register_api_handler("kernel32.dll", "QueryPerformanceFrequency", self._api_qpf)
        self.register_api_handler("kernel32.dll", "GetSystemTimeAsFileTime", self._api_get_sys_time_ft)
        self.register_api_handler("kernel32.dll", "GetSystemTimePreciseAsFileTime", self._api_get_sys_time_ft)
        self.register_api_handler("kernel32.dll", "GetSystemInfo", self._api_get_system_info)
        self.register_api_handler("kernel32.dll", "GetNativeSystemInfo", self._api_get_system_info)
        self.register_api_handler("kernel32.dll", "GetVersion", lambda _e, _a: 0x4A610A00)
        self.register_api_handler("kernel32.dll", "GetVersionExA", self._api_get_version_ex)
        self.register_api_handler("kernel32.dll", "GetVersionExW", self._api_get_version_ex)
        self.register_api_handler("kernel32.dll", "GetThreadContext", self._api_get_thread_context)
        self.register_api_handler("kernel32.dll", "SetThreadContext", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "RaiseException", self._api_raise_exception)
        self.register_api_handler("kernel32.dll", "OutputDebugStringA", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "OutputDebugStringW", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "InitializeCriticalSection", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "InitializeCriticalSectionAndSpinCount", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "InitializeCriticalSectionEx", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "EnterCriticalSection", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "LeaveCriticalSection", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "DeleteCriticalSection", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "InitializeSListHead", self._api_init_slist_head)
        self.register_api_handler("kernel32.dll", "InitializeSRWLock", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "AcquireSRWLockExclusive", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "ReleaseSRWLockExclusive", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "AcquireSRWLockShared", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "ReleaseSRWLockShared", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "RtlInitializeSRWLock", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "RtlAcquireSRWLockExclusive", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "RtlReleaseSRWLockExclusive", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "RtlAcquireSRWLockShared", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "RtlReleaseSRWLockShared", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "TlsAlloc", self._api_tls_alloc)
        self.register_api_handler("kernel32.dll", "TlsGetValue", self._api_tls_get)
        self.register_api_handler("kernel32.dll", "TlsSetValue", self._api_tls_set)
        self.register_api_handler("kernel32.dll", "TlsFree", lambda _e, a: 1 if self._tls_slots.pop(a.u32(0), None) is not None else 0)
        self.register_api_handler("kernel32.dll", "FlsAlloc", self._api_fls_alloc)
        self.register_api_handler("kernel32.dll", "FlsGetValue", lambda _e, a: self._fls_slots.get(a.u32(0), 0))
        self.register_api_handler("kernel32.dll", "FlsSetValue", self._api_fls_set)
        self.register_api_handler("kernel32.dll", "FlsFree", lambda _e, a: 1 if self._fls_slots.pop(a.u32(0), None) is not None else 0)
        self.register_api_handler("kernel32.dll", "GetLastError", lambda _e, _a: self._last_error)
        self.register_api_handler("kernel32.dll", "SetLastError", self._api_set_last_error)
        self.register_api_handler("kernel32.dll", "SetErrorMode", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "SetThreadPriority", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "IsWow64Process", self._api_is_wow64)
        self.register_api_handler("kernel32.dll", "AddVectoredExceptionHandler", lambda _e, a: self._exc.add_veh(a.u64(1), a.u32(0)))
        self.register_api_handler("kernel32.dll", "AddVectoredContinueHandler", lambda _e, a: self._exc.add_veh(a.u64(1), a.u32(0)))
        self.register_api_handler("kernel32.dll", "RemoveVectoredExceptionHandler", lambda _e, a: self._exc.remove_veh(a.u64(0)))
        self.register_api_handler("kernel32.dll", "SetUnhandledExceptionFilter", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "UnhandledExceptionFilter", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "EncodePointer", lambda _e, a: a.u64(0))
        self.register_api_handler("kernel32.dll", "DecodePointer", lambda _e, a: a.u64(0))
        self.register_api_handler("kernel32.dll", "IsProcessorFeaturePresent", self._api_is_proc_feature)
        self.register_api_handler("kernel32.dll", "GetProcessAffinityMask", self._api_get_affinity)
        self.register_api_handler("kernel32.dll", "GetSystemDirectoryA", lambda e, a: self._write_dir_str(e, a, r"C:\Windows\System32", wide=False))
        self.register_api_handler("kernel32.dll", "GetSystemDirectoryW", lambda e, a: self._write_dir_str(e, a, r"C:\Windows\System32", wide=True))
        self.register_api_handler("kernel32.dll", "GetWindowsDirectoryA", lambda e, a: self._write_dir_str(e, a, r"C:\Windows", wide=False))
        self.register_api_handler("kernel32.dll", "GetWindowsDirectoryW", lambda e, a: self._write_dir_str(e, a, r"C:\Windows", wide=True))
        self.register_api_handler("kernel32.dll", "GetCurrentDirectoryA", lambda e, a: self._write_curdir_str(e, a, r"C:\Games\Minecraft", wide=False))
        self.register_api_handler("kernel32.dll", "GetCurrentDirectoryW", lambda e, a: self._write_curdir_str(e, a, r"C:\Games\Minecraft", wide=True))
        self.register_api_handler("kernel32.dll", "GetTempPathA", lambda e, a: self._write_curdir_str(e, a, "C:\\Games\\Minecraft\\tmp\\", wide=False))
        self.register_api_handler("kernel32.dll", "GetTempPathW", lambda e, a: self._write_curdir_str(e, a, "C:\\Games\\Minecraft\\tmp\\", wide=True))
        self.register_api_handler("kernel32.dll", "SetCurrentDirectoryA", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "SetCurrentDirectoryW", lambda _e, _a: 1)
        for lang_api in (
            "GetUserDefaultUILanguage", "GetUserDefaultLangID", "GetSystemDefaultUILanguage",
            "GetSystemDefaultLangID", "GetUserDefaultLCID", "GetSystemDefaultLCID", "GetThreadLocale",
        ):
            self.register_api_handler("kernel32.dll", lang_api, lambda _e, _a: 0x409)
        self.register_api_handler("kernel32.dll", "GetCommandLineA", lambda _e, _a: self._cmdline_a)
        self.register_api_handler("kernel32.dll", "GetCommandLineW", lambda _e, _a: self._cmdline_w)
        self.register_api_handler("kernel32.dll", "GetStartupInfoA", self._api_get_startup_info_w)
        self.register_api_handler("kernel32.dll", "GetStartupInfoW", self._api_get_startup_info_w)
        self.register_api_handler("kernel32.dll", "GetEnvironmentStringsA", lambda _e, _a: self._envstr_a)
        self.register_api_handler("kernel32.dll", "GetEnvironmentStringsW", lambda _e, _a: self._envstr_w)
        self.register_api_handler("kernel32.dll", "GetEnvironmentVariableA", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "GetEnvironmentVariableW", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "GetStdHandle", lambda _e, a: 0x100 + (a.u32(0) & 0xF))
        self.register_api_handler("kernel32.dll", "GetFileType", lambda _e, _a: 2)
        self.register_api_handler("kernel32.dll", "GetACP", lambda _e, _a: 65001)
        self.register_api_handler("kernel32.dll", "GetOEMCP", lambda _e, _a: 65001)
        self.register_api_handler("kernel32.dll", "GetCPInfo", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "MultiByteToWideChar", self._api_mb_to_wc)
        self.register_api_handler("kernel32.dll", "WideCharToMultiByte", self._api_wc_to_mb)
        self.register_api_handler("kernel32.dll", "Sleep", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "SleepEx", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "SwitchToThread", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "CreateThread", lambda _e, _a: self._new_handle())
        self.register_api_handler("kernel32.dll", "GetExitCodeThread", self._api_get_exit_code)
        self.register_api_handler("kernel32.dll", "DisableThreadLibraryCalls", lambda _e, _a: 1)
        self.register_api_handler("kernel32.dll", "SetConsoleCtrlHandler", lambda _e, _a: 1)
        for sync_api in (
            "CreateEventA", "CreateEventW", "CreateEventExW",
            "CreateMutexA", "CreateMutexW", "CreateMutexExW",
            "CreateSemaphoreA", "CreateSemaphoreW", "FindFirstFileA", "FindFirstFileW",
        ):
            self.register_api_handler("kernel32.dll", sync_api, lambda _e, _a: self._new_handle())
        for ok_api in ("SetEvent", "ResetEvent", "ReleaseMutex", "CloseHandle"):
            self.register_api_handler("kernel32.dll", ok_api, lambda _e, _a: 1)
        for wait_api in ("WaitForSingleObject", "WaitForSingleObjectEx", "WaitForMultipleObjects"):
            self.register_api_handler("kernel32.dll", wait_api, lambda _e, _a: 0)
        for zero_api in (
            "IsBadReadPtr", "IsBadWritePtr", "IsBadCodePtr", "IsBadHugeReadPtr",
            "GetSystemFirmwareTable", "CreateFileA", "CreateFileW",
            "CreateFileMappingA", "CreateFileMappingW", "MapViewOfFile",
            "UnmapViewOfFile", "GetFileSize",
        ):
            self.register_api_handler("kernel32.dll", zero_api, lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "lstrlenA", self._api_strlen)
        self.register_api_handler("kernel32.dll", "lstrcpyW", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "lstrcatW", lambda _e, _a: 0)
        self.register_api_handler("kernel32.dll", "ExitProcess", self._api_exit_process)
        self.register_api_handler("kernel32.dll", "TerminateProcess", self._api_terminate_process)
        self.register_api_handler("kernel32.dll", "FatalAppExitA", self._api_fatal_exit_a)
        self.register_api_handler("kernel32.dll", "FatalAppExitW", self._api_fatal_exit_w)

        # ntdll.dll 与 Zw* 别名
        self.register_api_handler("ntdll.dll", "RtlAddVectoredExceptionHandler", lambda _e, a: self._exc.add_veh(a.u64(1), a.u32(0)))
        self.register_api_handler("ntdll.dll", "RtlAddVectoredContinueHandler", lambda _e, a: self._exc.add_veh(a.u64(1), a.u32(0)))
        self.register_api_handler("ntdll.dll", "RtlRemoveVectoredExceptionHandler", lambda _e, a: self._exc.remove_veh(a.u64(0)))
        self.register_api_handler("ntdll.dll", "RtlGetVersion", self._api_get_version_ex)
        self.register_api_handler("ntdll.dll", "RtlCaptureContext", self._api_rtl_capture_context)
        self.register_api_handler("ntdll.dll", "RtlLookupFunctionEntry", self._api_rtl_lookup_function_entry)
        self.register_api_handler("ntdll.dll", "RtlUnwindEx", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "RtlInitializeCriticalSection", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "RtlEnterCriticalSection", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "RtlLeaveCriticalSection", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "RtlDeleteCriticalSection", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "RtlInitializeSRWLock", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "RtlAcquireSRWLockExclusive", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "RtlReleaseSRWLockExclusive", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "RtlAcquireSRWLockShared", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "RtlReleaseSRWLockShared", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "RtlAllocateHeap", self._api_heap_alloc)
        self.register_api_handler("ntdll.dll", "RtlReAllocateHeap", self._api_heap_realloc)
        self.register_api_handler("ntdll.dll", "RtlSizeHeap", lambda _e, a: self._heap_sizes.get(a.u64(2), 0))
        self.register_api_handler("ntdll.dll", "RtlFreeHeap", lambda _e, _a: 1)
        self.register_api_handler("ntdll.dll", "RtlExitUserProcess", self._api_exit_process)
        self.register_api_handler("ntdll.dll", "NtTerminateProcess", self._api_terminate_process)
        self.register_api_handler("ntdll.dll", "ZwTerminateProcess", self._api_terminate_process)
        self.register_api_handler("ntdll.dll", "NtQueryInformationProcess", self._api_nt_query_info_process)
        self.register_api_handler("ntdll.dll", "ZwQueryInformationProcess", self._api_nt_query_info_process)
        self.register_api_handler("ntdll.dll", "NtQuerySystemInformation", self._api_nt_query_system_info)
        self.register_api_handler("ntdll.dll", "ZwQuerySystemInformation", self._api_nt_query_system_info)
        self.register_api_handler("ntdll.dll", "NtSetInformationThread", self._api_nt_set_info_thread)
        self.register_api_handler("ntdll.dll", "ZwSetInformationThread", self._api_nt_set_info_thread)
        self.register_api_handler("ntdll.dll", "NtProtectVirtualMemory", self._api_nt_protect_vm)
        self.register_api_handler("ntdll.dll", "ZwProtectVirtualMemory", self._api_nt_protect_vm)
        self.register_api_handler("ntdll.dll", "NtAllocateVirtualMemory", self._api_nt_alloc_vm)
        self.register_api_handler("ntdll.dll", "ZwAllocateVirtualMemory", self._api_nt_alloc_vm)
        self.register_api_handler("ntdll.dll", "NtFreeVirtualMemory", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "ZwFreeVirtualMemory", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "NtQueryVirtualMemory", self._api_nt_query_vm)
        self.register_api_handler("ntdll.dll", "ZwQueryVirtualMemory", self._api_nt_query_vm)
        self.register_api_handler("ntdll.dll", "NtQuerySystemTime", self._api_get_sys_time_ft)
        self.register_api_handler("ntdll.dll", "NtRaiseHardError", self._api_nt_raise_hard_error)
        self.register_api_handler("ntdll.dll", "ZwRaiseHardError", self._api_nt_raise_hard_error)
        self.register_api_handler("ntdll.dll", "NtClose", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "ZwClose", lambda _e, _a: 0)
        self.register_api_handler("ntdll.dll", "LdrLoadDll", self._api_ldr_load_dll)
        self.register_api_handler("ntdll.dll", "LdrGetProcedureAddress", self._api_ldr_get_proc)

        # 直接 syscall SSN 0x19 -> NtQueryInformationProcess（Win10/11 常见反调试直调）
        self.register_syscall_handler(0x19, self._api_nt_query_info_process)

        # CRT 桩（msvcrt / ucrtbase）
        self.register_api_handler("msvcrt.dll", "malloc", self._api_malloc)
        self.register_api_handler("msvcrt.dll", "calloc", self._api_calloc)
        self.register_api_handler("msvcrt.dll", "realloc", self._api_realloc)
        self.register_api_handler("msvcrt.dll", "free", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "_aligned_malloc", self._api_aligned_malloc)
        self.register_api_handler("msvcrt.dll", "_aligned_free", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "memcpy", self._api_memcpy)
        self.register_api_handler("msvcrt.dll", "memmove", self._api_memcpy)
        self.register_api_handler("msvcrt.dll", "memset", self._api_memset)
        self.register_api_handler("msvcrt.dll", "memcmp", self._api_memcmp)
        self.register_api_handler("msvcrt.dll", "memchr", self._api_memchr)
        self.register_api_handler("msvcrt.dll", "strlen", self._api_strlen)
        self.register_api_handler("msvcrt.dll", "strcmp", self._api_strcmp)
        self.register_api_handler("msvcrt.dll", "strncmp", self._api_strncmp)
        self.register_api_handler("msvcrt.dll", "strcpy", self._api_strcpy)
        self.register_api_handler("msvcrt.dll", "strncpy", self._api_strncpy)
        self.register_api_handler("msvcrt.dll", "wcslen", self._api_wcslen)
        self.register_api_handler("msvcrt.dll", "strtol", self._api_strtol)
        self.register_api_handler("msvcrt.dll", "strtoul", self._api_strtol)
        self.register_api_handler("msvcrt.dll", "strtoll", self._api_strtol)
        self.register_api_handler("msvcrt.dll", "strtoull", self._api_strtol)
        self.register_api_handler("msvcrt.dll", "fmod", self._api_fmod)
        self.register_api_handler("msvcrt.dll", "fmodf", self._api_fmodf)
        self.register_api_handler("msvcrt.dll", "sqrt", self._api_sqrt)
        self.register_api_handler("msvcrt.dll", "sqrtf", self._api_sqrtf)
        self.register_api_handler("msvcrt.dll", "floor", self._api_floor)
        self.register_api_handler("msvcrt.dll", "ceil", self._api_ceil)
        self.register_api_handler("msvcrt.dll", "strchr", self._api_strchr)
        self.register_api_handler("msvcrt.dll", "strstr", self._api_strstr)
        self.register_api_handler("msvcrt.dll", "strcat", self._api_strcat)
        self.register_api_handler("msvcrt.dll", "strncat", self._api_strncat)
        self.register_api_handler("msvcrt.dll", "wcscmp", self._api_wcscmp)
        self.register_api_handler("msvcrt.dll", "wcsncmp", self._api_wcsncmp)
        self.register_api_handler("msvcrt.dll", "atoi", self._api_atoi)
        self.register_api_handler("msvcrt.dll", "atof", self._api_atof)
        self.register_api_handler("msvcrt.dll", "_chkstk", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "__chkstk", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "__C_specific_handler", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "fwrite", lambda _e, a: a.u64(2))
        self.register_api_handler("msvcrt.dll", "_crt_atexit", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "_initialize_onexit_table", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "_register_onexit_function", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "_execute_onexit_table", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "_configure_narrow_argv", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "_initialize_narrow_environment", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "_cexit", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "_c_exit", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "_set_new_mode", lambda _e, _a: 0)
        self.register_api_handler("msvcrt.dll", "abort", self._api_abort)
        self.register_api_handler("msvcrt.dll", "exit", self._api_exit_process)
        self.register_api_handler("msvcrt.dll", "_exit", self._api_exit_process)
        for crt_ptr in ("_errno", "__p___argc", "__p__environ", "__p___argv", "__acrt_iob_func", "___lc_codepage_func", "__daylight"):
            self.register_api_handler("msvcrt.dll", crt_ptr, self._make_crt_buf_handler(crt_ptr))

        # user32.dll（保留 GetForegroundWindow 为未模拟导出以供审计与按需覆盖）
        self.register_api_handler("user32.dll", "MessageBoxA", self._api_message_box_a)
        self.register_api_handler("user32.dll", "MessageBoxW", self._api_message_box_w)
        self.register_api_handler("user32.dll", "MessageBoxExA", self._api_message_box_a)
        self.register_api_handler("user32.dll", "MessageBoxExW", self._api_message_box_w)
        self.register_api_handler("user32.dll", "wsprintfW", self._api_wsprintf_w)
        self.register_api_handler("user32.dll", "wsprintfA", lambda _e, _a: 0)
        for u32_zero in ("FindWindowA", "FindWindowW", "FindWindowExA", "FindWindowExW", "EnumWindows"):
            self.register_api_handler("user32.dll", u32_zero, lambda _e, _a: 0)
        self.register_api_handler("user32.dll", "GetDesktopWindow", lambda _e, _a: 0x10000)
        self.register_api_handler("user32.dll", "GetSystemMetrics", lambda _e, a: 1920 if a.u32(0) == 0 else (1080 if a.u32(0) == 1 else 0))

        # advapi32.dll / shell32.dll
        for adv_zero in ("RegOpenKeyA", "RegOpenKeyW", "RegOpenKeyExA", "RegOpenKeyExW", "RegQueryValueExA", "RegQueryValueExW", "RegCloseKey", "OpenProcessToken", "OpenThreadToken"):
            self.register_api_handler("advapi32.dll", adv_zero, lambda _e, _a: 0)
        self.register_api_handler("shell32.dll", "IsUserAnAdmin", lambda _e, _a: 0)

        # 沙盒桥接最后安装，确保离线虚拟文件/网络/注册表/时钟优先级高于默认空桩
        if self.sandbox is not None:
            self._sandbox_bridge = WinSandboxApiBridge(self.sandbox, ptr_size=8)
            self._sandbox_bridge.install_win64(self.register_api_handler)

    def _make_crt_buf_handler(self, name: str) -> ApiHandler:
        def _h(emu: EmuContext, _a: AbiArgs) -> int:
            if name not in self._crt_bufs:
                p = self._alloc_heap_mem(emu, 0x200, zero=True)
                if name == "__p___argc":
                    emu.memory.write_u32(p, 1)
                self._crt_bufs[name] = p
            return self._crt_bufs[name]
        return _h

    def attach_sandbox(self, sandbox: SandboxService) -> None:
        self.sandbox = sandbox
        self._sandbox_bridge = WinSandboxApiBridge(sandbox, ptr_size=8)
        self._sandbox_bridge.install_win64(self.register_api_handler)

    def _api_check_remote_dbg(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(1)
        if out:
            emu.memory.write_u32(out, 0)
        return 1

    def _api_is_wow64(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(1)
        if out:
            emu.memory.write_u32(out, 0)
        return 1

    def _api_global_mem_status(self, emu: EmuContext, args: AbiArgs) -> int:
        buf = args.u64(0)
        if buf:
            emu.memory.write(buf, struct.pack("<IIQQQQQQQ", 64, 40, 16 << 30, 8 << 30, 40 << 30, 20 << 30, 1 << 47, 1 << 46, 0))
        return 1

    def _api_heap_alloc(self, emu: EmuContext, args: AbiArgs) -> int:
        return self._alloc_heap_mem(emu, args.u64(2), zero=bool(args.u32(1) & 0x8))

    def _api_heap_realloc(self, emu: EmuContext, args: AbiArgs) -> int:
        old_ptr = args.u64(2)
        new_size = max(args.u64(3), 1)
        addr = self._alloc_heap_mem(emu, new_size, zero=bool(args.u32(1) & 0x8))
        if old_ptr:
            copy_len = min(self._heap_sizes.get(old_ptr, new_size), new_size)
            if copy_len > 0:
                emu.memory.write(addr, emu.memory.read(old_ptr, copy_len))
        return addr

    def _api_local_alloc(self, emu: EmuContext, args: AbiArgs) -> int:
        return self._alloc_heap_mem(emu, args.u64(1), zero=bool(args.u32(0) & 0x40))

    def _api_aligned_malloc(self, emu: EmuContext, args: AbiArgs) -> int:
        return self.alloc_guest_memory(emu, args.u64(0), align=max(args.u64(1), 16), zero=False)

    def _api_realloc(self, emu: EmuContext, args: AbiArgs) -> int:
        old_ptr = args.u64(0)
        new_size = max(args.u64(1), 1)
        addr = self._alloc_heap_mem(emu, new_size, zero=False)
        if old_ptr:
            copy_len = min(self._heap_sizes.get(old_ptr, new_size), new_size)
            if copy_len > 0:
                emu.memory.write(addr, emu.memory.read(old_ptr, copy_len))
        return addr

    def _api_memcmp(self, emu: EmuContext, args: AbiArgs) -> int:
        a = emu.memory.read(args.u64(0), args.u64(2))
        b = emu.memory.read(args.u64(1), args.u64(2))
        return 0 if a == b else (-1 if a < b else 1)

    def _api_memchr(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr, ch, n = args.u64(0), args.u32(1) & 0xFF, args.u64(2)
        if not ptr or n == 0:
            return 0
        raw = emu.memory.read(ptr, n)
        idx = raw.find(bytes((ch,)))
        return ptr + idx if idx >= 0 else 0

    def _api_strcmp(self, emu: EmuContext, args: AbiArgs) -> int:
        a = emu.memory.read_cstr(args.u64(0))
        b = emu.memory.read_cstr(args.u64(1))
        return 0 if a == b else (-1 if a < b else 1)

    def _api_strncmp(self, emu: EmuContext, args: AbiArgs) -> int:
        n = args.u64(2)
        a = emu.memory.read_cstr(args.u64(0))[:n]
        b = emu.memory.read_cstr(args.u64(1))[:n]
        return 0 if a == b else (-1 if a < b else 1)

    def _api_strcpy(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, src = args.u64(0), args.u64(1)
        emu.memory.write_cstr(dst, emu.memory.read_cstr(src))
        return dst

    def _api_strncpy(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, src, n = args.u64(0), args.u64(1), args.u64(2)
        raw = emu.memory.read_cstr(src).encode("utf-8")[:n]
        emu.memory.write(dst, raw.ljust(n, b"\x00"))
        return dst

    def _api_wcslen(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u64(0)
        return len(emu.memory.read_wstr(ptr)) if ptr else 0

    def _api_strtol(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr, end_ptr, base = args.u64(0), args.u64(1), args.i32(2)
        txt = emu.memory.read_cstr(ptr, 64) if ptr else ""
        m = re.match(r"\s*([+-]?(?:0[xX][0-9a-fA-F]+|\d+))", txt)
        val = int(m.group(1), 0 if base in (0, 16) else base) if m else 0
        if end_ptr:
            emu.memory.write_u64(end_ptr, ptr + (m.end(1) if m else 0))
        return val & MASK64

    @staticmethod
    def _ret_f64(emu: EmuContext, val: float) -> int:
        bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
        if hasattr(emu, "write_xmm_u128"):
            emu.write_xmm_u128(0, bits)
        return bits

    @staticmethod
    def _ret_f32(emu: EmuContext, val: float) -> int:
        bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
        if hasattr(emu, "write_xmm_u128"):
            emu.write_xmm_u128(0, bits)
        return bits

    def _api_fmod(self, emu: EmuContext, args: AbiArgs) -> int:
        x, y = args.f64(0), args.f64(1)
        val = float("nan") if (y == 0.0 or math.isnan(x) or math.isnan(y) or math.isinf(x)) else math.fmod(x, y)
        return self._ret_f64(emu, val)

    def _api_fmodf(self, emu: EmuContext, args: AbiArgs) -> int:
        x, y = args.f32(0), args.f32(1)
        val = float("nan") if (y == 0.0 or math.isnan(x) or math.isnan(y) or math.isinf(x)) else math.fmod(x, y)
        return self._ret_f32(emu, val)

    def _api_sqrt(self, emu: EmuContext, args: AbiArgs) -> int:
        x = args.f64(0)
        return self._ret_f64(emu, float("nan") if x < 0.0 else math.sqrt(x))

    def _api_sqrtf(self, emu: EmuContext, args: AbiArgs) -> int:
        x = args.f32(0)
        return self._ret_f32(emu, float("nan") if x < 0.0 else math.sqrt(x))

    def _api_floor(self, emu: EmuContext, args: AbiArgs) -> int:
        x = args.f64(0)
        return self._ret_f64(emu, x if (math.isnan(x) or math.isinf(x)) else float(math.floor(x)))

    def _api_ceil(self, emu: EmuContext, args: AbiArgs) -> int:
        x = args.f64(0)
        return self._ret_f64(emu, x if (math.isnan(x) or math.isinf(x)) else float(math.ceil(x)))

    def _api_strchr(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr, ch = args.u64(0), args.u32(1) & 0xFF
        if not ptr:
            return 0
        raw = emu.memory.read_cstr(ptr, 65536).encode("utf-8", errors="replace") + b"\x00"
        idx = raw.find(bytes((ch,)))
        return ptr + idx if idx >= 0 else 0

    def _api_strstr(self, emu: EmuContext, args: AbiArgs) -> int:
        hptr, nptr = args.u64(0), args.u64(1)
        if not hptr or not nptr:
            return 0
        hay = emu.memory.read_cstr(hptr, 65536).encode("utf-8", errors="replace")
        ndl = emu.memory.read_cstr(nptr, 65536).encode("utf-8", errors="replace")
        if not ndl:
            return hptr
        idx = hay.find(ndl)
        return hptr + idx if idx >= 0 else 0

    def _api_strcat(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, src = args.u64(0), args.u64(1)
        if dst and src:
            cur = emu.memory.read_cstr(dst, 65536)
            add = emu.memory.read_cstr(src, 65536)
            emu.memory.write_cstr(dst, cur + add)
        return dst

    def _api_strncat(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, src, n = args.u64(0), args.u64(1), args.u64(2)
        if dst and src:
            cur = emu.memory.read_cstr(dst, 65536)
            add = emu.memory.read_cstr(src, 65536)[:n]
            emu.memory.write_cstr(dst, cur + add)
        return dst

    def _api_wcscmp(self, emu: EmuContext, args: AbiArgs) -> int:
        a = emu.memory.read_wstr(args.u64(0)) if args.u64(0) else ""
        b = emu.memory.read_wstr(args.u64(1)) if args.u64(1) else ""
        return 0 if a == b else (-1 if a < b else 1)

    def _api_wcsncmp(self, emu: EmuContext, args: AbiArgs) -> int:
        n = args.u64(2)
        a = (emu.memory.read_wstr(args.u64(0)) if args.u64(0) else "")[:n]
        b = (emu.memory.read_wstr(args.u64(1)) if args.u64(1) else "")[:n]
        return 0 if a == b else (-1 if a < b else 1)

    def _api_atoi(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u64(0)
        txt = emu.memory.read_cstr(ptr, 64) if ptr else ""
        m = re.match(r"\s*([+-]?\d+)", txt)
        return (int(m.group(1), 10) & 0xFFFFFFFF) if m else 0

    def _api_atof(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u64(0)
        txt = emu.memory.read_cstr(ptr, 64) if ptr else ""
        m = re.match(r"\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)", txt)
        val = float(m.group(1)) if m else 0.0
        return self._ret_f64(emu, val)

    def _api_rtl_lookup_function_entry(self, emu: EmuContext, args: AbiArgs) -> int:
        pc = args.u64(0)
        img_base_out = args.u64(1)
        entry = self._exc.lookup_function(pc)
        if entry is None:
            if img_base_out:
                emu.memory.write_u64(img_base_out, 0)
            return 0
        if img_base_out:
            emu.memory.write_u64(img_base_out, self._exc.image_base)
        buf = self._alloc_sys(12)
        emu.memory.write(buf, struct.pack("<III", entry.begin_rva, entry.end_rva, entry.unwind_info_rva))
        return buf

    def _api_wsprintf_w(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, fmt_ptr = args.u64(0), args.u64(1)
        fmt = emu.memory.read_wstr(fmt_ptr, 300) if fmt_ptr else ""
        if dst:
            emu.memory.write(dst, (fmt[:200] + "\x00").encode("utf-16le"))
        return len(fmt)

    def _api_virtual_alloc(self, emu: EmuContext, args: AbiArgs) -> int:
        req_addr = args.u64(0)
        size = _align_up(max(args.u64(1), 1))
        prot = MemProt.RWX if self.keep_rwx_on_protect else self._win_prot(args.u32(3))
        if req_addr:
            base = req_addr & ~0xFFF
            if not emu.memory.is_mapped(base, size):
                emu.memory.map(base, size, prot, label="va_alloc")
            return req_addr
        addr = self._va_ptr
        self._va_ptr += size
        emu.memory.map(addr, size, prot, label="va_alloc")
        return addr

    def _api_virtual_alloc_ex(self, emu: EmuContext, args: AbiArgs) -> int:
        req_addr = args.u64(1)
        size = _align_up(max(args.u64(2), 1))
        prot = MemProt.RWX if self.keep_rwx_on_protect else self._win_prot(args.u32(4))
        if req_addr:
            base = req_addr & ~0xFFF
            if not emu.memory.is_mapped(base, size):
                emu.memory.map(base, size, prot, label="va_alloc")
            return req_addr
        addr = self._va_ptr
        self._va_ptr += size
        emu.memory.map(addr, size, prot, label="va_alloc")
        return addr

    def _api_nt_alloc_vm(self, emu: EmuContext, args: AbiArgs) -> int:
        base_ptr, size_ptr, prot = args.u64(1), args.u64(3), args.u32(5)
        req_base = emu.memory.read_u64(base_ptr) if base_ptr else 0
        req_size = _align_up(max(emu.memory.read_u64(size_ptr) if size_ptr else PAGE, 1))
        mprot = MemProt.RWX if self.keep_rwx_on_protect else self._win_prot(prot)
        if req_base:
            base = req_base & ~0xFFF
            if not emu.memory.is_mapped(base, req_size):
                emu.memory.map(base, req_size, mprot, label="nt_va_alloc")
        else:
            base = self._va_ptr
            self._va_ptr += req_size
            emu.memory.map(base, req_size, mprot, label="nt_va_alloc")
        if base_ptr:
            emu.memory.write_u64(base_ptr, base)
        if size_ptr:
            emu.memory.write_u64(size_ptr, req_size)
        return 0

    def _api_virtual_protect(self, emu: EmuContext, args: AbiArgs) -> int:
        addr, size, new_prot, old_ptr = args.u64(0), args.u64(1), args.u32(2), args.u64(3)
        old = emu.memory.prot_of(addr)
        if old_ptr:
            emu.memory.write_u32(old_ptr, 0x40 if self.keep_rwx_on_protect else self._prot_to_win(old or MemProt.RW))
        if not self.keep_rwx_on_protect:
            emu.memory.protect(addr, max(size, 1), self._win_prot(new_prot))
        return 1

    def _api_nt_protect_vm(self, emu: EmuContext, args: AbiArgs) -> int:
        base_ptr, size_ptr, new_prot, old_ptr = args.u64(1), args.u64(2), args.u32(3), args.u64(4)
        base = emu.memory.read_u64(base_ptr)
        size = emu.memory.read_u64(size_ptr)
        if old_ptr:
            emu.memory.write_u32(old_ptr, 0x40 if self.keep_rwx_on_protect else self._prot_to_win(emu.memory.prot_of(base) or MemProt.RW))
        if not self.keep_rwx_on_protect:
            emu.memory.protect(base, max(size, 1), self._win_prot(new_prot))
        return 0

    def _fill_mbi(self, emu: EmuContext, query_addr: int, buf: int, length: int) -> int:
        if not buf or length < 48:
            return 0
        base = query_addr & ~0xFFF
        prot = emu.memory.prot_of(base)
        if prot is None:
            mbi = struct.pack("<QQIIQIIII", base, 0, 0, 0, 0x1000, 0x10000, 0x01, 0, 0)
        else:
            win_p = self._prot_to_win(prot)
            reg_size = PAGE
            while reg_size < 0x100000 and emu.memory.prot_of(base + reg_size) == prot:
                reg_size += PAGE
            mbi = struct.pack("<QQIIQIIII", base, base, win_p, 0, reg_size, 0x1000, win_p, 0x20000, 0)
        emu.memory.write(buf, mbi[:length])
        return min(len(mbi), length)

    def _api_virtual_query(self, emu: EmuContext, args: AbiArgs) -> int:
        return self._fill_mbi(emu, args.u64(0), args.u64(1), args.u64(2))

    def _api_virtual_query_ex(self, emu: EmuContext, args: AbiArgs) -> int:
        return self._fill_mbi(emu, args.u64(1), args.u64(2), args.u64(3))

    def _api_nt_query_vm(self, emu: EmuContext, args: AbiArgs) -> int:
        info_cls = args.u32(2)
        if info_cls != 0:
            return 0xC0000003
        written = self._fill_mbi(emu, args.u64(1), args.u64(3), args.u64(4))
        ret_len_ptr = args.u64(5)
        if ret_len_ptr:
            emu.memory.write_u64(ret_len_ptr, written)
        return 0 if written else 0xC0000004

    def _ensure_module_loaded(self, emu: EmuContext, raw_name: str, *, allow_unknown: bool) -> int:
        short = self._normalize_dll_name(raw_name)
        if short in self._module_bases:
            return self._module_bases[short]
        alias = self._resolve_module_alias(short)
        if not allow_unknown:
            if short not in _KNOWN_SYSTEM_MODULES and alias not in _KNOWN_SYSTEM_MODULES and not short.startswith("api-ms-win-"):
                return 0
            if alias in self._module_bases and not short.startswith("api-ms-win-"):
                return self._module_bases[alias]
        syms = self._symbols_for_module(short)
        base = self._next_module_base
        self._next_module_base += MODULE_STRIDE
        nt_syscalls = self._active_nt_syscalls() if short == "ntdll.dll" else {}
        self._build_fake_module(emu, short, base, syms, nt_syscalls)
        return base

    def _api_get_module_a(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u64(0)
        if ptr == 0:
            return emu.memory.read_u64(PEB_ADDR + 0x10) or self._module_bases.get("ntdll.dll", MODULE_BASE)
        return self._ensure_module_loaded(emu, emu.memory.read_cstr(ptr), allow_unknown=False)

    def _api_get_module_w(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u64(0)
        if ptr == 0:
            return emu.memory.read_u64(PEB_ADDR + 0x10) or self._module_bases.get("ntdll.dll", MODULE_BASE)
        return self._ensure_module_loaded(emu, emu.memory.read_wstr(ptr), allow_unknown=False)

    def _api_load_library_a(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u64(0)
        if ptr == 0:
            return emu.memory.read_u64(PEB_ADDR + 0x10) or self._module_bases.get("ntdll.dll", MODULE_BASE)
        return self._ensure_module_loaded(emu, emu.memory.read_cstr(ptr), allow_unknown=True)

    def _api_load_library_w(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u64(0)
        if ptr == 0:
            return emu.memory.read_u64(PEB_ADDR + 0x10) or self._module_bases.get("ntdll.dll", MODULE_BASE)
        return self._ensure_module_loaded(emu, emu.memory.read_wstr(ptr), allow_unknown=True)

    def _api_get_module_ex_a(self, emu: EmuContext, args: AbiArgs) -> int:
        flags, name_ptr, out_ptr = args.u32(0), args.u64(1), args.u64(2)
        if flags & 0x4 or name_ptr == 0:
            base = emu.memory.read_u64(PEB_ADDR + 0x10) or MODULE_BASE
        else:
            base = self._ensure_module_loaded(emu, emu.memory.read_cstr(name_ptr), allow_unknown=False)
        if out_ptr:
            emu.memory.write_u64(out_ptr, base)
        return 1 if base else 0

    def _api_get_module_ex_w(self, emu: EmuContext, args: AbiArgs) -> int:
        flags, name_ptr, out_ptr = args.u32(0), args.u64(1), args.u64(2)
        if flags & 0x4 or name_ptr == 0:
            base = emu.memory.read_u64(PEB_ADDR + 0x10) or MODULE_BASE
        else:
            base = self._ensure_module_loaded(emu, emu.memory.read_wstr(name_ptr), allow_unknown=False)
        if out_ptr:
            emu.memory.write_u64(out_ptr, base)
        return 1 if base else 0

    def _api_get_mod_filename_a(self, emu: EmuContext, args: AbiArgs) -> int:
        buf, size = args.u64(1), args.u32(2)
        path = r"C:\Games\Minecraft\tmp\target.dll"
        raw = (path + "\x00").encode("ascii")[:size]
        if buf and size:
            emu.memory.write(buf, raw)
        return min(len(path), max(size - 1, 0))

    def _api_get_mod_filename_w(self, emu: EmuContext, args: AbiArgs) -> int:
        buf, size = args.u64(1), args.u32(2)
        path = r"C:\Games\Minecraft\tmp\target.dll"
        raw = (path[: max(size - 1, 0)] + "\x00").encode("utf-16le")
        if buf and size:
            emu.memory.write(buf, raw)
        return min(len(path), max(size - 1, 0))

    def _resolve_export_or_register(self, emu: EmuContext, mod_name: str, sym: str) -> int:
        short = self._normalize_dll_name(mod_name)
        target_mod = short if short in self._module_bases else self._resolve_module_alias(short)
        if target_mod not in self._module_bases:
            self._ensure_module_loaded(emu, short, allow_unknown=True)
            target_mod = short
        ex = self._module_exports.get(target_mod, {})
        if sym in ex:
            return ex[sym]
        return self._register_dynamic_export(emu, target_mod, sym)

    def _api_get_proc_address(self, emu: EmuContext, args: AbiArgs) -> int:
        mod_base = args.u64(0)
        sym_ptr = args.u64(1)
        for mod_name, base in self._module_bases.items():
            if base == mod_base:
                if sym_ptr < 0x10000:
                    return self._module_ordinals.get(mod_name, {}).get(int(sym_ptr), 0)
                sym = emu.memory.read_cstr(sym_ptr)
                if not sym:
                    return 0
                return self._resolve_export_or_register(emu, mod_name, sym)
        return 0

    def _api_ldr_load_dll(self, emu: EmuContext, args: AbiArgs) -> int:
        ustr_ptr, out_ptr = args.u64(2), args.u64(3)
        if not ustr_ptr:
            return 0xC0000135
        length = emu.memory.read_u16(ustr_ptr)
        buf = emu.memory.read_u64(ustr_ptr + 8)
        name = emu.memory.read(buf, length).decode("utf-16le", errors="ignore") if buf and length else ""
        base = self._ensure_module_loaded(emu, name, allow_unknown=True)
        if out_ptr and base:
            emu.memory.write_u64(out_ptr, base)
        return 0 if base else 0xC0000135

    def _api_ldr_get_proc(self, emu: EmuContext, args: AbiArgs) -> int:
        mod_base, astr_ptr, ordinal, out_ptr = args.u64(0), args.u64(1), args.u32(2), args.u64(3)
        va = 0
        for mod_name, base in self._module_bases.items():
            if base == mod_base:
                if astr_ptr:
                    length = emu.memory.read_u16(astr_ptr)
                    buf = emu.memory.read_u64(astr_ptr + 8)
                    sym = emu.memory.read(buf, length).decode("ascii", errors="ignore") if buf and length else ""
                    va = self._resolve_export_or_register(emu, mod_name, sym)
                elif ordinal:
                    va = self._module_ordinals.get(mod_name, {}).get(ordinal, 0)
                break
        if out_ptr and va:
            emu.memory.write_u64(out_ptr, va)
        return 0 if va else 0xC0000139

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

    def _api_get_sys_time_ft(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(0)
        if out:
            emu.memory.write_u64(out, 134_000_000_000_000_000 + (emu.virtual_tsc // 10))
        return 0

    def _api_get_system_info(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(0)
        if out:
            info = struct.pack("<HHIQQQIIHH", 9, 0, 0x1000, 0x10000, 0x00007FFFFFFEFFFF, 0xFF, 8, 8664, 6, 0x9E09)
            emu.memory.write(out, info.ljust(48, b"\x00"))
        return 0

    def _api_get_version_ex(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(0)
        if out:
            emu.memory.write_u32(out + 4, 10)
            emu.memory.write_u32(out + 8, 0)
            emu.memory.write_u32(out + 12, 19045)
            emu.memory.write_u32(out + 16, 2)
        return 1

    def _api_get_thread_context(self, emu: EmuContext, args: AbiArgs) -> int:
        ctx = args.u64(1)
        if ctx:
            emu.memory.write(ctx + 0x48, b"\x00" * 48)
        return 1

    def _api_raise_exception(self, emu: EmuContext, args: AbiArgs) -> int:
        code = args.u32(0)
        flags = args.u32(1)
        nargs = min(args.u32(2), 15)
        args_ptr = args.u64(3)
        info_items = [str(flags)]
        if args_ptr and nargs > 0:
            for i in range(nargs):
                info_items.append(hex(emu.memory.read_u64(args_ptr + i * 8)))
        rsp = emu.read_reg("rsp")
        ret_addr = emu.memory.read_u64(rsp)
        emu.write_reg("rsp", (rsp + 8) & MASK64)
        emu.write_reg("rip", ret_addr)
        exc = CpuException(
            vector=0,
            win_code=code,
            fault_addr=ret_addr,
            rip=ret_addr,
            detail="raise_exc:" + ",".join(info_items),
        )
        if hasattr(emu, "raise_software_exception"):
            emu.raise_software_exception(exc)  # type: ignore[attr-defined]
        else:
            emu.request_stop(StopReason.UNHANDLED_EXCEPTION, f"RaiseException {code:#x}")
        return 0

    def _api_rtl_capture_context(self, emu: EmuContext, args: AbiArgs) -> int:
        ctx = args.u64(0)
        if ctx:
            regs = emu.dump_regs()
            emu.memory.write(ctx, b"\x00" * 0x100)
            emu.memory.write_u32(ctx + 0x30, 0x10001F)
            emu.memory.write_u32(ctx + 0x44, emu.read_eflags())
            for name, off in (
                ("rax", 0x78), ("rcx", 0x80), ("rdx", 0x88), ("rbx", 0x90),
                ("rsp", 0x98), ("rbp", 0xA0), ("rsi", 0xA8), ("rdi", 0xB0),
                ("r8", 0xB8), ("r9", 0xC0), ("r10", 0xC8), ("r11", 0xD0),
                ("r12", 0xD8), ("r13", 0xE0), ("r14", 0xE8), ("r15", 0xF0), ("rip", 0xF8),
            ):
                if name in regs:
                    emu.memory.write_u64(ctx + off, regs[name] & MASK64)
        return 0

    def _api_init_slist_head(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = args.u64(0)
        if ptr:
            emu.memory.write(ptr, b"\x00" * 16)
        return 0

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

    def _api_fls_alloc(self, _emu: EmuContext, args: AbiArgs) -> int:
        idx = self._next_fls
        self._next_fls += 1
        self._fls_slots[idx] = 0
        self._fls_callbacks[idx] = args.u64(0)
        return idx

    def _api_fls_set(self, _emu: EmuContext, args: AbiArgs) -> int:
        self._fls_slots[args.u32(0)] = args.u64(1)
        return 1

    def _api_set_last_error(self, _emu: EmuContext, args: AbiArgs) -> int:
        self._last_error = args.u32(0)
        return 0

    def _api_is_proc_feature(self, _emu: EmuContext, args: AbiArgs) -> int:
        return 1 if args.u32(0) in (2, 3, 6, 8, 9, 10, 12, 13, 14, 17, 23, 28, 39, 40) else 0

    def _api_get_affinity(self, emu: EmuContext, args: AbiArgs) -> int:
        if args.u64(1):
            emu.memory.write_u64(args.u64(1), 0xFF)
        if args.u64(2):
            emu.memory.write_u64(args.u64(2), 0xFF)
        return 1

    def _write_dir_str(self, emu: EmuContext, args: AbiArgs, text: str, *, wide: bool) -> int:
        buf, size = args.u64(0), args.u32(1)
        if not buf or size <= len(text):
            return len(text) + 1
        enc = (text + "\x00").encode("utf-16le" if wide else "ascii")
        emu.memory.write(buf, enc)
        return len(text)

    def _write_curdir_str(self, emu: EmuContext, args: AbiArgs, text: str, *, wide: bool) -> int:
        size, buf = args.u32(0), args.u64(1)
        if not buf or size <= len(text):
            return len(text) + 1
        enc = (text + "\x00").encode("utf-16le" if wide else "ascii")
        emu.memory.write(buf, enc)
        return len(text)

    def _api_get_startup_info_w(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(0)
        if out:
            emu.memory.write(out, b"\x00" * 104)
            emu.memory.write_u32(out, 104)
        return 0

    def _api_mb_to_wc(self, emu: EmuContext, args: AbiArgs) -> int:
        src, srclen, dst, dstlen = args.u64(2), args.i32(3), args.u64(4), args.i32(5)
        if not src:
            return 0
        raw = emu.memory.read_cstr(src).encode("utf-8") + b"\x00" if srclen < 0 else emu.memory.read(src, srclen)
        text = raw.decode("utf-8", errors="replace")
        enc = text.encode("utf-16le")
        need = len(text)
        if dst == 0 or dstlen == 0:
            return need
        take = min(dstlen * 2, len(enc))
        emu.memory.write(dst, enc[:take])
        return take // 2

    def _api_wc_to_mb(self, emu: EmuContext, args: AbiArgs) -> int:
        src, srclen, dst, dstlen = args.u64(2), args.i32(3), args.u64(4), args.i32(5)
        if not src:
            return 0
        text = emu.memory.read_wstr(src) + "\x00" if srclen < 0 else emu.memory.read(src, srclen * 2).decode("utf-16le", errors="replace")
        enc = text.encode("utf-8")
        if dst == 0 or dstlen == 0:
            return len(enc)
        take = min(dstlen, len(enc))
        emu.memory.write(dst, enc[:take])
        return take

    def _api_get_exit_code(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(1)
        if out:
            emu.memory.write_u32(out, 0)
        return 1

    def _api_nt_query_info_process(self, emu: EmuContext, args: AbiArgs) -> int:
        info_class = args.u32(1)
        out_buf = args.u64(2)
        out_len = args.u32(3)
        ret_len_ptr = args.u64(4)
        if info_class == 0 and out_buf:
            pbi = struct.pack("<QQQQQQ", 0, PEB_ADDR, 0xFF, 0, 4242, 4)
            emu.memory.write(out_buf, pbi[: min(out_len or len(pbi), len(pbi))])
            if ret_len_ptr:
                emu.memory.write_u32(ret_len_ptr, len(pbi))
            return 0
        if info_class == 7 and out_buf:
            emu.memory.write_u64(out_buf, 0)
            if ret_len_ptr:
                emu.memory.write_u32(ret_len_ptr, 8)
            return 0
        if info_class == 30:
            if out_buf:
                emu.memory.write_u64(out_buf, 0)
            if ret_len_ptr:
                emu.memory.write_u32(ret_len_ptr, 4)
            return 0xC0000353
        if info_class == 31 and out_buf:
            emu.memory.write_u32(out_buf, 1)
            if ret_len_ptr:
                emu.memory.write_u32(ret_len_ptr, 4)
            return 0
        return 0xC0000003

    def _api_nt_query_system_info(self, emu: EmuContext, args: AbiArgs) -> int:
        info_class, buf, length, ret_len = args.u32(0), args.u64(1), args.u32(2), args.u64(3)
        need = {0x0: 0x40, 0x23: 2, 0xB: 4 + 4 + 0x128, 0x5: 0x2000}.get(info_class, 0x100)
        if length < need:
            if ret_len > 0x10000:
                emu.memory.write_u32(ret_len, need)
            return 0xC0000004
        if buf:
            emu.memory.write(buf, b"\x00" * need)
            if info_class == 0x0:
                emu.memory.write(buf, struct.pack("<IIIIIII", 0, 156250, 0x1000, 0x3E0000, 1, 0x3DFFFF, 0x10000))
                emu.memory.write(buf + 0x20, struct.pack("<QQQB", 0x10000, 0x7FFFFFFEFFFF, 0xFF, 8))
            elif info_class == 0x23:
                emu.memory.write(buf, b"\x00\x01")
            elif info_class == 0xB:
                emu.memory.write_u32(buf, 1)
                entry = buf + 8
                emu.memory.write_u64(entry + 0x10, 0xFFFFF80000000000)
                emu.memory.write(entry + 0x18, struct.pack("<II", 0x900000, 0x8000))
                emu.memory.write(entry + 0x2A, b"\\SystemRoot\\system32\\ntoskrnl.exe\x00")
        if ret_len > 0x10000:
            emu.memory.write_u32(ret_len, need)
        return 0

    def _api_nt_set_info_thread(self, _emu: EmuContext, _args: AbiArgs) -> int:
        return 0

    def _api_message_box_a(self, emu: EmuContext, args: AbiArgs) -> int:
        text = emu.memory.read_cstr(args.u64(1)) if args.u64(1) else ""
        self._record_hard_error(emu, "MessageBoxA", text)
        return 1

    def _api_message_box_w(self, emu: EmuContext, args: AbiArgs) -> int:
        text = emu.memory.read_wstr(args.u64(1)) if args.u64(1) else ""
        self._record_hard_error(emu, "MessageBoxW", text)
        return 1

    def _api_nt_raise_hard_error(self, emu: EmuContext, args: AbiArgs) -> int:
        msg = f"status={args.u32(0):#x}"
        try:
            arr_ptr = args.u64(3)
            if arr_ptr and emu.memory.is_mapped(arr_ptr, 16):
                texts: list[str] = []
                for idx in range(2):
                    us = emu.memory.read_u64(arr_ptr + idx * 8)
                    if us and emu.memory.is_mapped(us, 16):
                        ln = emu.memory.read_u16(us)
                        pbuf = emu.memory.read_u64(us + 8)
                        if ln and pbuf and emu.memory.is_mapped(pbuf, ln):
                            texts.append(emu.memory.read(pbuf, ln).decode("utf-16le", errors="replace"))
                if texts:
                    msg += " " + " | ".join(texts)
        except (ValueError, UnicodeDecodeError, OSError):
            pass
        self._record_hard_error(emu, "NtRaiseHardError", msg)
        return 0

    def _api_exit_process(self, emu: EmuContext, args: AbiArgs) -> int:
        self._record_hard_error(emu, "ExitProcess", f"code={args.u32(0):#x}")
        return 0

    def _api_terminate_process(self, emu: EmuContext, args: AbiArgs) -> int:
        self._record_hard_error(emu, "TerminateProcess", f"code={args.u32(1):#x}")
        return 1

    def _api_fatal_exit_a(self, emu: EmuContext, args: AbiArgs) -> int:
        text = emu.memory.read_cstr(args.u64(1)) if args.u64(1) else ""
        self._record_hard_error(emu, "FatalAppExitA", text)
        return 0

    def _api_fatal_exit_w(self, emu: EmuContext, args: AbiArgs) -> int:
        text = emu.memory.read_wstr(args.u64(1)) if args.u64(1) else ""
        self._record_hard_error(emu, "FatalAppExitW", text)
        return 0

    def _api_abort(self, emu: EmuContext, _args: AbiArgs) -> int:
        self._record_hard_error(emu, "abort", "abort()")
        return 0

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

    def _alloc_stub(self, emu: EmuContext, va: int, stub_id: int, symbol: str = "") -> None:
        if symbol == "_initterm" and self._initterm_va:
            emu.memory.write(va, b"\xFF\x25\x00\x00\x00\x00" + struct.pack("<Q", self._initterm_va))
            return
        if symbol == "_initterm_e" and self._initterm_e_va:
            emu.memory.write(va, b"\xFF\x25\x00\x00\x00\x00" + struct.pack("<Q", self._initterm_e_va))
            return
        stub = b"\xB8" + struct.pack("<I", stub_id & MASK32) + b"\x0F\x05\xC3"
        emu.memory.write(va, stub)

    def _register_dynamic_export(self, emu: EmuContext, module: str, symbol: str) -> int:
        key = self._normalize_dll_name(module)
        if key not in self._module_bases:
            return 0
        base = self._module_bases[key]
        ex = self._module_exports[key]
        if symbol in ex:
            return ex[symbol]
        rva = self._module_next_stub_rva.get(key, EXPORT_DIR_RVA + 0x1000)
        limit = self._module_stub_limit_rva.get(key, self._module_sizes.get(key, 0x20000))
        if rva + 16 >= limit:
            new_limit = _align_up(limit + 0x10000, PAGE)
            if new_limit > MODULE_STRIDE:
                return 0
            emu.memory.map(base + limit, new_limit - limit, MemProt.RWX, label=f"fake_grow:{key}")
            limit = new_limit
            self._module_stub_limit_rva[key] = limit
            self._module_sizes[key] = limit
        va = base + rva
        self._module_next_stub_rva[key] = rva + 16
        sid = self._next_stub_id
        self._next_stub_id += 1
        self._alloc_stub(emu, va, sid, symbol)
        self._stub_id_to_target[sid] = (key, symbol)
        self._addr_to_target[va] = (key, symbol)
        ex[symbol] = va
        return va

    def _active_nt_syscalls(self) -> dict[str, int]:
        if self._manifest_syscalls:
            return self._manifest_syscalls
        if self._probe_host_ntdll:
            return _read_ntdll_syscalls_from_host(self._system32_dir)
        return {}

    def _build_fake_module(
        self,
        emu: EmuContext,
        name: str,
        base: int,
        sym_entries: list[tuple[str, Optional[str]]],
        syscalls: dict[str, int],
    ) -> None:
        dedup: dict[str, Optional[str]] = {}
        for s, fw in sym_entries:
            if s and s not in dedup:
                dedup[s] = fw
        sorted_items = sorted(dedup.items(), key=lambda kv: kv[0])
        n = len(sorted_items)

        dll_name_bytes = name.encode("ascii", errors="ignore") + b"\x00"
        str_blob = bytearray(dll_name_bytes)
        funcs_off = EXPORT_DIR_RVA + 40
        names_off = funcs_off + n * 4
        ords_off = names_off + n * 4
        str_off = ords_off + n * 2
        dll_name_rva = str_off
        name_rvas: list[int] = []
        for sym, _fw in sorted_items:
            name_rvas.append(str_off + len(str_blob))
            str_blob.extend(sym.encode("ascii", errors="ignore") + b"\x00")
        exp_size = (str_off + len(str_blob)) - EXPORT_DIR_RVA
        stub_pool_rva = _align_up(EXPORT_DIR_RVA + exp_size + 0x100, PAGE)
        extra_room = 0x4000
        map_size = _align_up(stub_pool_rva + n * 16 + extra_room, PAGE)
        emu.memory.map(base, map_size, MemProt.RWX, label=f"fake:{name}")

        exports: dict[str, int] = {}
        ordinals: dict[int, int] = {}
        func_rvas: list[int] = []
        stub_rva = stub_pool_rva
        for idx, (sym, fw) in enumerate(sorted_items):
            va = base + stub_rva
            final_sym = fw.split(".", 1)[1] if (fw and "." in fw) else sym
            sid = syscalls.get(final_sym) or syscalls.get(sym)
            if sid is None:
                sid = self._next_stub_id
                self._next_stub_id += 1
            self._alloc_stub(emu, va, sid, final_sym)
            self._stub_id_to_target[sid] = (name, final_sym)
            self._addr_to_target[va] = (name, final_sym)
            exports[sym] = va
            ordinals[idx + 1] = va
            func_rvas.append(stub_rva)
            stub_rva += 16

        exp_header = struct.pack(
            "<IIHHIIIIIII",
            0, 0, 0, 0,
            dll_name_rva,
            1,
            n,
            n,
            funcs_off,
            names_off,
            ords_off,
        )
        emu.memory.write(base + EXPORT_DIR_RVA, exp_header)
        if n > 0:
            emu.memory.write(base + funcs_off, struct.pack(f"<{n}I", *func_rvas))
            emu.memory.write(base + names_off, struct.pack(f"<{n}I", *name_rvas))
            emu.memory.write(base + ords_off, struct.pack(f"<{n}H", *range(n)))
        emu.memory.write(base + str_off, bytes(str_blob))

        emu.memory.write(base, b"MZ")
        emu.memory.write_u32(base + 0x3C, 0x80)
        emu.memory.write(base + 0x80, b"PE\x00\x00")
        emu.memory.write_u16(base + 0x84, 0x8664)
        emu.memory.write_u16(base + 0x94, 0xF0)
        emu.memory.write_u16(base + 0x98, 0x20B)
        emu.memory.write_u64(base + 0xB0, base)
        emu.memory.write_u32(base + 0xD0, map_size)
        emu.memory.write_u32(base + 0x104, 16)
        emu.memory.write_u32(base + 0x108, EXPORT_DIR_RVA)
        emu.memory.write_u32(base + 0x10C, exp_size)

        self._module_bases[name] = base
        self._module_sizes[name] = map_size
        self._module_exports[name] = exports
        self._module_ordinals[name] = ordinals
        self._module_next_stub_rva[name] = stub_rva
        self._module_stub_limit_rva[name] = map_size

    def _init_kuser_shared_data(self, emu: EmuContext) -> None:
        emu.memory.write_u32(KUSER_ADDR + 0x00, KUSER_ADDR & 0xFFFFFFFF)
        emu.memory.write_u32(KUSER_ADDR + 0x04, 0x0FA00000)
        emu.memory.write(KUSER_ADDR + 0x08, struct.pack("<III", 0x20000000, 0x31, 0x20000000))
        emu.memory.write(KUSER_ADDR + 0x14, struct.pack("<III", 0xC0000000, 0x1DA0000, 0xC0000000))
        emu.memory.write(KUSER_ADDR + 0x20, struct.pack("<III", 0x30000000, 0x10, 0x30000000))
        emu.memory.write_u32(KUSER_ADDR + 0x2C, 10)
        emu.memory.write_u32(KUSER_ADDR + 0x260, 19045)
        emu.memory.write_u32(KUSER_ADDR + 0x264, 0)
        emu.memory.write_u32(KUSER_ADDR + 0x26C, 10)
        emu.memory.write_u32(KUSER_ADDR + 0x270, 0)
        emu.memory.write_u32(KUSER_ADDR + 0x2D0, 0)
        emu.memory.write(KUSER_ADDR + 0x320, struct.pack("<III", 0x500000, 0, 0x500000))
        emu.memory.write_u32(KUSER_ADDR + 0x330, 0x500000)

    def _write_unicode_str(self, emu: EmuContext, dst_va: int, text: str) -> None:
        enc = text.encode("utf-16le")
        buf = self._alloc_sys(len(enc) + 2)
        emu.memory.write(buf, enc + b"\x00\x00")
        emu.memory.write_u16(dst_va + 0, len(enc))
        emu.memory.write_u16(dst_va + 2, len(enc) + 2)
        emu.memory.write_u32(dst_va + 4, 0)
        emu.memory.write_u64(dst_va + 8, buf)

    def _build_peb_ldr(self, emu: EmuContext, image: Optional[BinaryImage]) -> None:
        ldr = self._alloc_sys(0x60)
        emu.memory.write(ldr, b"\x00" * 0x60)
        emu.memory.write_u32(ldr + 0x00, 0x58)
        emu.memory.write_u32(ldr + 0x04, 1)
        emu.memory.write_u64(PEB_ADDR + 0x18, ldr)

        modules: list[tuple[str, str, int, int, int]] = []
        if image is not None:
            modules.append((r"C:\Games\Minecraft\tmp\target.dll", "target.dll", image.image_base, image.entry_point, _align_up(image.size_of_image)))
        for mod_name, base in self._module_bases.items():
            full = f"C:\\Windows\\System32\\{mod_name}"
            modules.append((full, mod_name, base, base + 0x1000, self._module_sizes.get(mod_name, 0x20000)))

        entries: list[int] = []
        for full, short, base, entry, size_img in modules:
            ent = self._alloc_sys(0x120)
            emu.memory.write(ent, b"\x00" * 0x120)
            emu.memory.write_u64(ent + 0x30, base)
            emu.memory.write_u64(ent + 0x38, entry)
            emu.memory.write_u32(ent + 0x40, size_img)
            self._write_unicode_str(emu, ent + 0x48, full)
            self._write_unicode_str(emu, ent + 0x58, short)
            entries.append(ent)

        for head_off, link_off in ((0x10, 0x00), (0x20, 0x10), (0x30, 0x20)):
            head = ldr + head_off
            if not entries:
                emu.memory.write_u64(head + 0, head)
                emu.memory.write_u64(head + 8, head)
                continue
            nodes = [e + link_off for e in entries]
            emu.memory.write_u64(head + 0, nodes[0])
            emu.memory.write_u64(head + 8, nodes[-1])
            for i, node in enumerate(nodes):
                nxt = nodes[i + 1] if i + 1 < len(nodes) else head
                prv = nodes[i - 1] if i > 0 else head
                emu.memory.write_u64(node + 0, nxt)
                emu.memory.write_u64(node + 8, prv)

    def _find_handler(self, mod: str, sym: str) -> Optional[ApiHandler]:
        for cand in self._module_fallback_chain(mod):
            h = self._api_handlers.get((cand, sym))
            if h is not None:
                return h
        return None

    def _on_syscall(self, emu: EmuContext) -> None:
        eax = emu.read_reg("eax")
        if eax in self._syscall_handlers:
            ret = self._syscall_handlers[eax](emu, emu.abi_args("win64"))
            if hasattr(emu, "has_pending_exception") and emu.has_pending_exception():  # type: ignore[attr-defined]
                return
            emu.write_reg("rax", ret & MASK64)
            return
        target = self._stub_id_to_target.get(eax)
        if target is None:
            self._unresolved[f"syscall:{eax:#x}"] += 1
            emu.write_reg("rax", 0)
            return
        mod, sym = target
        handler = self._find_handler(mod, sym)
        if handler is None:
            self._unresolved[f"{mod}!{sym}"] += 1
            emu.write_reg("rax", 0)
            return
        ret = handler(emu, emu.abi_args("win64"))
        if hasattr(emu, "has_pending_exception") and emu.has_pending_exception():  # type: ignore[attr-defined]
            return
        emu.write_reg("rax", ret & MASK64)

    def _on_cpuid(self, _emu: EmuContext, leaf: int, subleaf: int) -> tuple[int, int, int, int]:
        if leaf in (0x40000000, 0x40000001):
            return (0, 0, 0, 0)
        return self._cpuid_leaves.get((leaf, subleaf), self._cpuid_leaves.get((leaf, 0), (0, 0, 0, 0)))

    def initialize(self, emu: EmuContext, image: Optional[BinaryImage] = None) -> None:
        self._emu = emu
        emu.os_env = self
        emu.exit_addr = EXIT_ADDR
        self._sys_ptr = SYS_AREA
        self._heap_ptr = HEAP_BASE
        self._next_module_base = MODULE_BASE
        self.hard_errors.clear()

        emu.memory.map(STACK_TOP - STACK_INIT_SIZE, STACK_INIT_SIZE, MemProt.RW, label="stack")
        if hasattr(emu, "register_lazy_stack"):
            emu.register_lazy_stack(STACK_TOP - STACK_SIZE, STACK_TOP, MemProt.RW)  # type: ignore[attr-defined]
        emu.memory.map(TEB_ADDR, PAGE * 2, MemProt.RW, label="teb")
        emu.memory.map(PEB_ADDR, PAGE * 2, MemProt.RW, label="peb")
        emu.memory.map(SYS_AREA, SYS_SIZE, MemProt.RW, label="sys_area")
        emu.memory.map(KUSER_ADDR, PAGE, MemProt.READ, label="kuser_shared_data")
        emu.memory.map(HEAP_BASE, HEAP_INIT_SIZE, MemProt.RW, label="heap")
        self._heap_mapped_end = HEAP_BASE + HEAP_INIT_SIZE

        emu.memory.map(EXIT_ADDR, PAGE * 2, MemProt.RX, label="exit_and_thunks")
        emu.memory.write(EXIT_ADDR, b"\xC3")
        self._initterm_va = THUNK_AREA
        self._initterm_e_va = THUNK_AREA + 0x40
        emu.memory.write(self._initterm_va, _INITTERM_THUNK)
        emu.memory.write(self._initterm_e_va, _INITTERM_E_THUNK)

        cmdline = r"C:\Games\Minecraft\runtime\bin\java.exe -Xmx2G -jar client.jar"
        self._cmdline_a = self._alloc_sys(len(cmdline) + 8)
        self._cmdline_w = self._alloc_sys((len(cmdline) + 2) * 2)
        emu.memory.write_cstr(self._cmdline_a, cmdline)
        emu.memory.write(self._cmdline_w, (cmdline + "\x00").encode("utf-16le"))
        self._envstr_a = self._alloc_sys(0x40)
        self._envstr_w = self._alloc_sys(0x40)

        emu.memory.write_u64(TEB_ADDR + 0x08, STACK_TOP)
        emu.memory.write_u64(TEB_ADDR + 0x10, STACK_TOP - STACK_SIZE)
        emu.memory.write_u64(TEB_ADDR + 0x30, TEB_ADDR)
        emu.memory.write_u64(TEB_ADDR + 0x40, 4242)
        emu.memory.write_u64(TEB_ADDR + 0x48, 4343)
        emu.memory.write_u64(TEB_ADDR + 0x60, PEB_ADDR)
        emu.memory.write_u8(PEB_ADDR + 0x02, 0)
        emu.memory.write_u64(PEB_ADDR + 0x30, HEAP_BASE)
        emu.memory.write_u32(PEB_ADDR + 0xBC, 0)
        emu.memory.write(PEB_ADDR + 0x118, struct.pack("<II", 10, 0))
        emu.memory.write(PEB_ADDR + 0x120, struct.pack("<HH", 19045, 0))
        self._init_kuser_shared_data(emu)
        emu.write_reg("gs_base", TEB_ADDR)
        emu.write_reg("rsp", STACK_TOP - 0x2000)

        nt_syscalls = self._active_nt_syscalls()
        for mod_name in _DEFAULT_EXPORTS:
            if mod_name in ("ntdll.dll", "kernel32.dll", "kernelbase.dll", "ucrtbase.dll", "msvcrt.dll", "user32.dll", "advapi32.dll", "winhttp.dll", "ws2_32.dll", "jvm.dll", "java.exe"):
                syms = self._symbols_for_module(mod_name)
                base = self._next_module_base
                self._next_module_base += MODULE_STRIDE
                self._build_fake_module(emu, mod_name, base, syms, nt_syscalls if mod_name == "ntdll.dll" else {})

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
            for imp in image.imports():
                if not imp.name or imp.iat_va == 0:
                    continue
                if not emu.memory.is_mapped(imp.iat_va, 8):
                    continue
                target_va = self._resolve_export_or_register(emu, imp.dll, imp.name)
                if target_va:
                    emu.memory.write_u64(imp.iat_va, target_va)
            self._exc.initialize(emu, image.image_base, list(image.runtime_functions()))
            emu.set_nx_resolver(lambda addr: sec.name if (sec := image.section_containing(addr)) is not None else None)
        else:
            self._exc.initialize(emu, 0, [])

        self._build_peb_ldr(emu, image)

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
        short = self._normalize_dll_name(module)
        if short in self._module_exports and symbol in self._module_exports[short]:
            return self._module_exports[short][symbol]
        resolved = self._resolve_module_alias(module)
        return self._module_exports.get(resolved, {}).get(symbol)

    def module_base(self, name: str) -> Optional[int]:
        short = self._normalize_dll_name(name)
        if short in self._module_bases:
            return self._module_bases[short]
        return self._module_bases.get(self._resolve_module_alias(name))

    def stub_target_for_addr(self, va: int) -> Optional[tuple[str, str]]:
        return self._addr_to_target.get(va)

    def all_stub_targets(self) -> Mapping[int, tuple[str, str]]:
        return dict(self._addr_to_target)

    def unresolved_api_calls(self) -> Mapping[str, int]:
        return dict(self._unresolved)
