from __future__ import annotations

import collections
import random
import struct
from typing import Mapping, Optional

from prismdeobf.api.arch import ArchKind
from prismdeobf.api.emu import AbiArgs, CpuException, EmuContext, ExecBudget, MemProt, StopReason
from prismdeobf.api.model import BinaryImage
from prismdeobf.api.spi import ApiHandler
from prismdeobf.api.sandbox import SandboxService

PAGE = 0x1000
MASK64 = (1 << 64) - 1

STACK_TOP = 0x00007FFFFFFFE000
STACK_SIZE = 0x200000
MMAP_BASE = 0x00007F0000000000
TLS_BASE = 0x00007F1000000000
STUB_BASE = 0x00007F2000000000
STUB_SIZE = 0x00010000
EXIT_ADDR = STUB_BASE + 0xE0000
HEAP_BASE = 0x0000000002000000
HEAP_INIT_SIZE = 0x20000
STACK_INIT_SIZE = 0x20000

R_AARCH64_ABS64 = 257
R_AARCH64_GLOB_DAT = 1025
R_AARCH64_JUMP_SLOT = 1026
R_AARCH64_RELATIVE = 1027

AT_FDCWD = -100


def _align_up(val: int, align: int = PAGE) -> int:
    return (val + align - 1) & ~(align - 1)


def _encode_arm64_svc_stub(stub_id: int) -> bytes:
    lo = stub_id & 0xFFFF
    hi = (stub_id >> 16) & 0xFFFF
    movz_x8 = 0xD2800008 | (lo << 5)
    movk_x8 = 0xF2A00008 | (hi << 5)
    svc_0 = 0xD4000001
    ret = 0xD65F03C0
    return struct.pack("<IIII", movz_x8, movk_x8, svc_0, ret)


class LinuxArm64OsEnv:
    env_id = "linux-arm64"
    supported_arches = frozenset({ArchKind.ARM64})

    def __init__(self, *, sandbox: Optional[SandboxService] = None) -> None:
        self.sandbox = sandbox
        self._syscall_handlers: dict[int, ApiHandler] = {}
        self._api_handlers: dict[tuple[str, str], ApiHandler] = {}
        self._stub_id_to_target: dict[int, tuple[str, str]] = {}
        self._exports: dict[str, int] = {}
        self._unresolved: collections.Counter[str] = collections.Counter()
        self._sigactions: dict[int, int] = {}
        self._mmap_ptr = MMAP_BASE
        self._brk_ptr = HEAP_BASE
        self._next_stub_id = 0x20000
        self._stub_ptr = STUB_BASE
        self._emu: Optional[EmuContext] = None
        seed = sandbox.persona.seed if sandbox is not None else 20250601
        self._rng = random.Random(seed ^ 0xA641234)
        self._install_builtins()

    def attach_sandbox(self, sandbox: SandboxService) -> None:
        self.sandbox = sandbox
        self._rng = random.Random(sandbox.persona.seed ^ 0xA641234)
        self._register_dynamic_proc()

    def _register_dynamic_proc(self) -> None:
        if self.sandbox is None:
            return
        self.sandbox.vfs.register_dynamic("/proc/self/maps", self._render_proc_maps)

    def _render_proc_maps(self) -> bytes:
        if self._emu is None:
            return b""
        lines: list[str] = []
        for reg in self._emu.memory.regions():
            r = "r" if (reg.prot & MemProt.READ) else "-"
            w = "w" if (reg.prot & MemProt.WRITE) else "-"
            x = "x" if (reg.prot & MemProt.EXEC) else "-"
            end = reg.base + reg.size
            name = reg.label or "[anon]"
            lines.append(f"{reg.base:012x}-{end:012x} {r}{w}{x}p 00000000 00:00 0 {name}")
        return ("\n".join(lines) + "\n").encode("utf-8")

    def _install_builtins(self) -> None:
        self.register_syscall_handler(56, self._sys_openat)
        self.register_syscall_handler(57, self._sys_close)
        self.register_syscall_handler(62, self._sys_lseek)
        self.register_syscall_handler(63, self._sys_read)
        self.register_syscall_handler(64, self._sys_write)
        self.register_syscall_handler(80, self._sys_fstat)
        self.register_syscall_handler(93, self._sys_exit_group)
        self.register_syscall_handler(94, self._sys_exit_group)
        self.register_syscall_handler(101, self._sys_nanosleep)
        self.register_syscall_handler(113, self._sys_clock_gettime)
        self.register_syscall_handler(134, self._sys_rt_sigaction)
        self.register_syscall_handler(139, lambda _e, _a: 0)
        self.register_syscall_handler(160, self._sys_uname)
        self.register_syscall_handler(169, self._sys_gettimeofday)
        self.register_syscall_handler(172, lambda _e, _a: 4242)
        self.register_syscall_handler(174, lambda _e, _a: 1000)
        self.register_syscall_handler(178, lambda _e, _a: 4242)
        self.register_syscall_handler(198, self._sys_socket)
        self.register_syscall_handler(203, self._sys_connect)
        self.register_syscall_handler(206, self._sys_sendto)
        self.register_syscall_handler(207, self._sys_recvfrom)
        self.register_syscall_handler(214, self._sys_brk)
        self.register_syscall_handler(215, lambda _e, _a: 0)
        self.register_syscall_handler(222, self._sys_mmap)
        self.register_syscall_handler(226, self._sys_mprotect)
        self.register_syscall_handler(278, self._sys_getrandom)

        self.register_api_handler("libc.so", "malloc", self._api_malloc)
        self.register_api_handler("libc.so", "free", lambda _e, _a: 0)
        self.register_api_handler("libc.so", "memcpy", self._api_memcpy)
        self.register_api_handler("libc.so", "memset", self._api_memset)
        self.register_api_handler("libc.so", "strlen", self._api_strlen)

    def _api_malloc(self, _emu: EmuContext, args: AbiArgs) -> int:
        size = max(args.u64(0), 1)
        addr = self._brk_ptr
        self._brk_ptr += (size + 15) & ~15
        return addr

    def _api_memcpy(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, src, size = args.u64(0), args.u64(1), args.u64(2)
        if size > 0:
            emu.memory.write(dst, emu.memory.read(src, size))
        return dst

    def _api_memset(self, emu: EmuContext, args: AbiArgs) -> int:
        dst, val, size = args.u64(0), args.u32(1) & 0xFF, args.u64(2)
        if size > 0:
            emu.memory.write(dst, bytes((val,)) * size)
        return dst

    def _api_strlen(self, emu: EmuContext, args: AbiArgs) -> int:
        return len(emu.memory.read_cstr(args.u64(0)).encode("utf-8"))

    def _sys_openat(self, emu: EmuContext, args: AbiArgs) -> int:
        if self.sandbox is None:
            return -2
        path = emu.memory.read_cstr(args.u64(1))
        flags = args.u32(2)
        writable = bool(flags & 0x3) or bool(flags & 0x40)
        h = self.sandbox.vfs.open_handle(path, writable=writable, source="linux_openat")  # type: ignore[attr-defined]
        return h if h > 0 else -2

    def _sys_close(self, _emu: EmuContext, args: AbiArgs) -> int:
        fd = args.u32(0)
        if self.sandbox is None:
            return 0
        if self.sandbox.net.close_socket(fd):  # type: ignore[attr-defined]
            return 0
        return 0 if self.sandbox.vfs.close_handle(fd) else -9  # type: ignore[attr-defined]

    def _sys_lseek(self, _emu: EmuContext, args: AbiArgs) -> int:
        if self.sandbox is None:
            return -9
        h = self.sandbox.vfs.get_handle(args.u32(0))  # type: ignore[attr-defined]
        if h is None:
            return -9
        off = args.i64(1)
        whence = args.u32(2)
        if whence == 0:
            h.offset = max(off, 0)
        elif whence == 1:
            h.offset = max(h.offset + off, 0)
        elif whence == 2:
            raw = self.sandbox.vfs.read_file(h.path) or b""
            h.offset = max(len(raw) + off, 0)
        return h.offset

    def _sys_read(self, emu: EmuContext, args: AbiArgs) -> int:
        fd = args.u32(0)
        buf = args.u64(1)
        count = args.u64(2)
        if self.sandbox is None:
            return -9
        if self.sandbox.vfs.get_handle(fd) is not None:  # type: ignore[attr-defined]
            data = self.sandbox.vfs.read_handle(fd, count, source="linux_read")  # type: ignore[attr-defined]
            if data and buf:
                emu.memory.write(buf, data)
            return len(data)
        data = self.sandbox.net.recv_socket(fd, count)  # type: ignore[attr-defined]
        if data and buf:
            emu.memory.write(buf, data)
        return len(data)

    def _sys_write(self, emu: EmuContext, args: AbiArgs) -> int:
        fd = args.u32(0)
        buf = args.u64(1)
        count = args.u64(2)
        if self.sandbox is None:
            return count
        data = emu.memory.read(buf, count) if buf and count > 0 else b""
        if self.sandbox.vfs.get_handle(fd) is not None:  # type: ignore[attr-defined]
            return self.sandbox.vfs.write_handle(fd, data, source="linux_write")  # type: ignore[attr-defined]
        return self.sandbox.net.send_socket(fd, data, layer="linux_sock")  # type: ignore[attr-defined]

    def _sys_fstat(self, emu: EmuContext, args: AbiArgs) -> int:
        fd = args.u32(0)
        stat_ptr = args.u64(1)
        if self.sandbox is None or not stat_ptr:
            return -9
        h = self.sandbox.vfs.get_handle(fd)  # type: ignore[attr-defined]
        if h is None:
            return -9
        raw = self.sandbox.vfs.read_file(h.path) or b""
        emu.memory.write(stat_ptr, b"\x00" * 128)
        emu.memory.write_u32(stat_ptr + 16, 0o100644)
        emu.memory.write_u64(stat_ptr + 48, len(raw))
        return 0

    def _sys_nanosleep(self, emu: EmuContext, args: AbiArgs) -> int:
        req = args.u64(0)
        if req and self.sandbox is not None:
            sec = emu.memory.read_u64(req)
            nsec = emu.memory.read_u64(req + 8)
            ms = sec * 1000 + nsec // 1_000_000
            self.sandbox.clock.warp_ms(ms, source="linux_nanosleep")
            emu.virtual_tsc = self.sandbox.clock.now_tsc()
        return 0

    def _sys_clock_gettime(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(1)
        if out:
            if self.sandbox is not None:
                self.sandbox.clock.sync_from_emu_tsc(emu.virtual_tsc)
                ns = self.sandbox.clock.now_epoch_ns()
            else:
                ns = emu.virtual_tsc
            emu.memory.write_u64(out, ns // 1_000_000_000)
            emu.memory.write_u64(out + 8, ns % 1_000_000_000)
        return 0

    def _sys_gettimeofday(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(0)
        if out:
            if self.sandbox is not None:
                self.sandbox.clock.sync_from_emu_tsc(emu.virtual_tsc)
                ns = self.sandbox.clock.now_epoch_ns()
            else:
                ns = emu.virtual_tsc
            emu.memory.write_u64(out, ns // 1_000_000_000)
            emu.memory.write_u64(out + 8, (ns % 1_000_000_000) // 1000)
        return 0

    def _sys_rt_sigaction(self, emu: EmuContext, args: AbiArgs) -> int:
        signum = args.u32(0)
        act_ptr = args.u64(1)
        if act_ptr:
            self._sigactions[signum] = emu.memory.read_u64(act_ptr)
        return 0

    def _sys_uname(self, emu: EmuContext, args: AbiArgs) -> int:
        buf = args.u64(0)
        if not buf:
            return -14
        fields = ("Linux", self.sandbox.persona.hostname if self.sandbox else "prism-arm64", "6.1.0-prism", "#1 SMP PREEMPT", "aarch64", "")
        emu.memory.write(buf, b"\x00" * (65 * 6))
        for idx, text in enumerate(fields):
            emu.memory.write(buf + idx * 65, text.encode("ascii")[:64])
        return 0

    def _sys_socket(self, _emu: EmuContext, args: AbiArgs) -> int:
        if self.sandbox is None:
            return -13
        return self.sandbox.net.create_socket(args.i32(0), args.i32(1))  # type: ignore[attr-defined]

    def _sys_connect(self, emu: EmuContext, args: AbiArgs) -> int:
        if self.sandbox is None:
            return -13
        fd = args.u32(0)
        sockaddr = args.u64(1)
        if not sockaddr:
            return -14
        port = struct.unpack(">H", emu.memory.read(sockaddr + 2, 2))[0]
        ip = ".".join(str(b) for b in emu.memory.read(sockaddr + 4, 4))
        rc = self.sandbox.net.connect_socket(fd, ip, port, layer="linux_sock")  # type: ignore[attr-defined]
        return 0 if rc == 0 else -111

    def _sys_sendto(self, emu: EmuContext, args: AbiArgs) -> int:
        if self.sandbox is None:
            return -13
        fd = args.u32(0)
        buf = args.u64(1)
        length = args.u64(2)
        data = emu.memory.read(buf, length) if buf and length > 0 else b""
        return self.sandbox.net.send_socket(fd, data, layer="linux_sock")  # type: ignore[attr-defined]

    def _sys_recvfrom(self, emu: EmuContext, args: AbiArgs) -> int:
        if self.sandbox is None:
            return -13
        fd = args.u32(0)
        buf = args.u64(1)
        length = args.u64(2)
        data = self.sandbox.net.recv_socket(fd, length)  # type: ignore[attr-defined]
        if data and buf:
            emu.memory.write(buf, data)
        return len(data)

    def _sys_brk(self, _emu: EmuContext, args: AbiArgs) -> int:
        req = args.u64(0)
        if req > self._brk_ptr:
            self._brk_ptr = _align_up(req)
        return self._brk_ptr

    def _sys_mmap(self, emu: EmuContext, args: AbiArgs) -> int:
        addr, size, prot = args.u64(0), _align_up(max(args.u64(1), 1)), args.u32(2)
        mprot = MemProt.NONE
        if prot & 1:
            mprot |= MemProt.READ
        if prot & 2:
            mprot |= MemProt.WRITE
        if prot & 4:
            mprot |= MemProt.EXEC
        if addr == 0:
            addr = self._mmap_ptr
            self._mmap_ptr += size
        emu.memory.map(addr, size, mprot or MemProt.RW, label="mmap_arm64")
        return addr

    def _sys_mprotect(self, emu: EmuContext, args: AbiArgs) -> int:
        emu.memory.protect(args.u64(0), max(args.u64(1), 1), MemProt.RWX if (args.u32(2) & 4) else MemProt.RW)
        return 0

    def _sys_getrandom(self, emu: EmuContext, args: AbiArgs) -> int:
        buf = args.u64(0)
        count = args.u64(1)
        if buf and count > 0:
            raw = bytes(self._rng.getrandbits(8) for _ in range(count))
            emu.memory.write(buf, raw)
        return count

    def _sys_exit_group(self, emu: EmuContext, args: AbiArgs) -> int:
        emu.request_stop(StopReason.RETURNED, f"exit_group({args.i32(0)})")
        return 0

    def _alloc_ext_stub(self, emu: EmuContext, mod: str, sym: str) -> int:
        key = (mod.lower(), sym)
        if sym in self._exports:
            return self._exports[sym]
        va = self._stub_ptr
        if not emu.memory.is_mapped(va, 16):
            emu.memory.map(va & ~0xFFF, 0x10000, MemProt.RWX, label="arm64_stubs_grow")
        self._stub_ptr += 16
        sid = self._next_stub_id
        self._next_stub_id += 1
        emu.memory.write(va, _encode_arm64_svc_stub(sid))
        self._stub_id_to_target[sid] = key
        self._exports[sym] = va
        return va

    def _on_syscall(self, emu: EmuContext) -> None:
        num = emu.read_reg("x8")
        if num in self._syscall_handlers:
            ret = self._syscall_handlers[num](emu, emu.abi_args("aapcs64"))
            emu.write_reg("x0", ret & MASK64)
            return
        target = self._stub_id_to_target.get(num)
        if target is None:
            self._unresolved[f"aarch64_svc:{num}"] += 1
            emu.write_reg("x0", (-38) & MASK64)
            return
        mod, sym = target
        handler = self._api_handlers.get(target)
        if handler is None:
            self._unresolved[f"{mod}!{sym}"] += 1
            emu.write_reg("x0", 0)
            return
        ret = handler(emu, emu.abi_args("aapcs64"))
        emu.write_reg("x0", ret & MASK64)

    def _load_elf_and_relocate(self, emu: EmuContext, image: BinaryImage) -> None:
        for sec in image.sections():
            base = sec.va & ~(PAGE - 1)
            end = _align_up(sec.va + max(sec.vsize, 1))
            if not emu.memory.is_mapped(base, end - base):
                emu.memory.map(base, end - base, MemProt.RWX, label=f"elf:{sec.name}")
            if sec.raw_size > 0 and sec.raw_offset < len(image.raw_bytes):
                take = min(sec.raw_size, len(image.raw_bytes) - sec.raw_offset)
                emu.memory.write(sec.va, image.raw_bytes[sec.raw_offset:sec.raw_offset + take])

        for exp in image.exports():
            self._exports[exp.name] = exp.va

        load_bias = int(getattr(image, "load_bias", image.image_base))
        for rel in getattr(image, "relocations", ()):
            if rel.reloc_type == R_AARCH64_RELATIVE:
                emu.memory.write_u64(rel.va, (load_bias + rel.addend) & MASK64)
            elif rel.reloc_type in (R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT):
                target = self._exports.get(rel.sym_name)
                if target is None:
                    target = self._alloc_ext_stub(emu, "libc.so", rel.sym_name)
                emu.memory.write_u64(rel.va, target & MASK64)
            elif rel.reloc_type == R_AARCH64_ABS64:
                target = self._exports.get(rel.sym_name, load_bias)
                emu.memory.write_u64(rel.va, (target + rel.addend) & MASK64)

    def initialize(self, emu: EmuContext, image: Optional[BinaryImage] = None) -> None:
        self._emu = emu
        emu.os_env = self
        emu.exit_addr = EXIT_ADDR
        emu.memory.map(STACK_TOP - STACK_INIT_SIZE, STACK_INIT_SIZE, MemProt.RW, label="linux_arm64_stack")
        if hasattr(emu, "register_lazy_stack"):
            emu.register_lazy_stack(STACK_TOP - STACK_SIZE, STACK_TOP, MemProt.RW)  # type: ignore[attr-defined]
        emu.memory.map(TLS_BASE, PAGE * 2, MemProt.RW, label="tpidr_el0_tls")
        emu.memory.map(STUB_BASE, STUB_SIZE, MemProt.RWX, label="arm64_stubs")
        emu.memory.map(HEAP_BASE, HEAP_INIT_SIZE, MemProt.RW, label="arm64_heap")

        canary = 0x505249534D43414E
        emu.memory.write_u64(TLS_BASE + 0x28, canary)
        emu.write_reg("tpidr_el0", TLS_BASE)
        emu.write_reg("sp", STACK_TOP - 0x2000)
        emu.memory.map(EXIT_ADDR, PAGE, MemProt.RX, label="arm64_exit_sentinel")
        emu.memory.write(EXIT_ADDR, struct.pack("<I", 0xD65F03C0))

        emu.set_syscall_dispatcher(self._on_syscall)
        self._register_dynamic_proc()

        if image is not None:
            if getattr(image, "format_name", "") == "elf64":
                self._load_elf_and_relocate(emu, image)
            else:
                emu.memory.map(image.image_base, _align_up(image.size_of_image), MemProt.RWX, label="raw_arm64")
                emu.memory.write(image.image_base, image.raw_bytes)

    def run_init_array(self, emu: EmuContext, image: BinaryImage) -> int:
        executed = 0
        init_va = int(getattr(image, "init_va", 0))
        if init_va:
            emu.call(init_va, (), abi="aapcs64", budget=ExecBudget(max_instructions=500_000, max_wall_seconds=5.0))
            executed += 1
        for va in getattr(image, "init_array", ()):
            emu.call(va, (), abi="aapcs64", budget=ExecBudget(max_instructions=500_000, max_wall_seconds=5.0))
            executed += 1
        return executed

    def register_api_handler(self, module: str, symbol: str, handler: ApiHandler) -> None:
        self._api_handlers[(module.lower(), symbol)] = handler

    def register_syscall_handler(self, syscall_num: int, handler: ApiHandler) -> None:
        self._syscall_handlers[syscall_num] = handler

    def dispatch_exception(self, _emu: EmuContext, _exc: CpuException) -> bool:
        return False

    def lookup_export(self, _module: str, symbol: str) -> Optional[int]:
        return self._exports.get(symbol)

    def unresolved_api_calls(self) -> Mapping[str, int]:
        return dict(self._unresolved)
