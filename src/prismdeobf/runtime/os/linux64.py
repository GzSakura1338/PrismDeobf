from __future__ import annotations

import collections
from typing import Mapping, Optional

from prismdeobf.api.arch import ArchKind
from prismdeobf.api.emu import CpuException, EmuContext, MemProt, StopReason
from prismdeobf.api.model import BinaryImage
from prismdeobf.api.spi import ApiHandler

PAGE = 0x1000
MASK64 = (1 << 64) - 1
LINUX_STACK_TOP = 0x00007FFFFFFFE000
LINUX_STACK_SIZE = 0x200000
LINUX_MMAP_BASE = 0x00007F0000000000


def _align_up(val: int, align: int = PAGE) -> int:
    return (val + align - 1) & ~(align - 1)


class LinuxX64OsEnv:
    env_id = "linux-x64"
    supported_arches = frozenset({ArchKind.X86_64})

    def __init__(self) -> None:
        self._syscall_handlers: dict[int, ApiHandler] = {}
        self._api_handlers: dict[tuple[str, str], ApiHandler] = {}
        self._unresolved: collections.Counter[str] = collections.Counter()
        self._mmap_ptr = LINUX_MMAP_BASE
        self._brk_ptr = 0x0000000002000000
        self._install_builtins()

    def _install_builtins(self) -> None:
        self.register_syscall_handler(9, self._sys_mmap)
        self.register_syscall_handler(10, self._sys_mprotect)
        self.register_syscall_handler(12, self._sys_brk)
        self.register_syscall_handler(39, lambda _e, _a: 1000)
        self.register_syscall_handler(228, self._sys_clock_gettime)
        self.register_syscall_handler(231, self._sys_exit_group)

    def _sys_mmap(self, emu: EmuContext, args) -> int:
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
        emu.memory.map(addr, size, mprot or MemProt.RW, label="mmap")
        return addr

    def _sys_mprotect(self, emu: EmuContext, args) -> int:
        addr, size, prot = args.u64(0), max(args.u64(1), 1), args.u32(2)
        mprot = MemProt.NONE
        if prot & 1:
            mprot |= MemProt.READ
        if prot & 2:
            mprot |= MemProt.WRITE
        if prot & 4:
            mprot |= MemProt.EXEC
        emu.memory.protect(addr, size, mprot)
        return 0

    def _sys_brk(self, _emu: EmuContext, args) -> int:
        req = args.u64(0)
        if req > self._brk_ptr:
            self._brk_ptr = _align_up(req)
        return self._brk_ptr

    def _sys_clock_gettime(self, emu: EmuContext, args) -> int:
        out = args.u64(1)
        if out:
            ns = emu.virtual_tsc
            emu.memory.write_u64(out, ns // 1_000_000_000)
            emu.memory.write_u64(out + 8, ns % 1_000_000_000)
        return 0

    def _sys_exit_group(self, emu: EmuContext, args) -> int:
        emu.request_stop(StopReason.RETURNED, f"exit_group({args.i32(0)})")
        return 0

    def _on_syscall(self, emu: EmuContext) -> None:
        num = emu.read_reg("rax")
        handler = self._syscall_handlers.get(num)
        if handler is None:
            self._unresolved[f"linux_syscall:{num}"] += 1
            emu.write_reg("rax", (-38) & MASK64)
            return
        ret = handler(emu, emu.abi_args("sysv64"))
        emu.write_reg("rax", ret & MASK64)

    def initialize(self, emu: EmuContext, image: Optional[BinaryImage] = None) -> None:
        emu.os_env = self
        emu.memory.map(LINUX_STACK_TOP - 0x20000, 0x20000, MemProt.RW, label="linux_stack")
        if hasattr(emu, "register_lazy_stack"):
            emu.register_lazy_stack(LINUX_STACK_TOP - LINUX_STACK_SIZE, LINUX_STACK_TOP, MemProt.RW)  # type: ignore[attr-defined]
        emu.write_reg("rsp", LINUX_STACK_TOP - 0x1000)
        emu.set_syscall_dispatcher(self._on_syscall)
        if image is not None:
            emu.memory.map(image.image_base, _align_up(image.size_of_image), MemProt.RWX, label="image")
            emu.memory.write(image.image_base, image.raw_bytes)

    def register_api_handler(self, module: str, symbol: str, handler: ApiHandler) -> None:
        self._api_handlers[(module.lower(), symbol)] = handler

    def register_syscall_handler(self, syscall_num: int, handler: ApiHandler) -> None:
        self._syscall_handlers[syscall_num] = handler

    def dispatch_exception(self, _emu: EmuContext, _exc: CpuException) -> bool:
        return False

    def lookup_export(self, _module: str, _symbol: str) -> Optional[int]:
        return None

    def unresolved_api_calls(self) -> Mapping[str, int]:
        return dict(self._unresolved)
