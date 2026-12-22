from __future__ import annotations

from prismdeobf.api.emu import AbiArgs, EmuContext, MemProt, StopReason

PAGE = 0x1000


def align_up(val: int, align: int = PAGE) -> int:
    return (val + align - 1) & ~(align - 1)


class CrtMemoryMixin:
    """共享 CRT 内存与字符串辅助实现，供 win64 / win32 / linux_arm64 复用。"""

    _crt_is_64: bool = True

    def _crt_arg_addr(self, args: AbiArgs, idx: int) -> int:
        return args.u64(idx) if self._crt_is_64 else args.u32(idx)

    def _crt_alloc(self, emu: EmuContext, size: int, *, zero: bool) -> int:
        raise NotImplementedError

    def _api_malloc(self, emu: EmuContext, args: AbiArgs) -> int:
        return self._crt_alloc(emu, self._crt_arg_addr(args, 0), zero=False)

    def _api_calloc(self, emu: EmuContext, args: AbiArgs) -> int:
        total = self._crt_arg_addr(args, 0) * self._crt_arg_addr(args, 1)
        return self._crt_alloc(emu, total, zero=True)

    def _api_memcpy(self, emu: EmuContext, args: AbiArgs) -> int:
        dst = self._crt_arg_addr(args, 0)
        src = self._crt_arg_addr(args, 1)
        size = self._crt_arg_addr(args, 2)
        if size > 0:
            emu.memory.write(dst, emu.memory.read(src, size))
        return dst

    def _api_memset(self, emu: EmuContext, args: AbiArgs) -> int:
        dst = self._crt_arg_addr(args, 0)
        val = args.u32(1) & 0xFF
        size = self._crt_arg_addr(args, 2)
        if size > 0:
            emu.memory.write(dst, bytes((val,)) * size)
        return dst

    def _api_strlen(self, emu: EmuContext, args: AbiArgs) -> int:
        ptr = self._crt_arg_addr(args, 0)
        return len(emu.memory.read_cstr(ptr).encode("utf-8")) if ptr else 0


class PosixSyscallMixin:
    """共享 POSIX 内存与时间/退出系统调用实现，供 linux64 / linux_arm64 复用。"""

    _mmap_label: str = "mmap"
    _mmap_ptr: int
    _brk_ptr: int

    @staticmethod
    def _posix_prot_to_memprot(prot: int) -> MemProt:
        mprot = MemProt.NONE
        if prot & 1:
            mprot |= MemProt.READ
        if prot & 2:
            mprot |= MemProt.WRITE
        if prot & 4:
            mprot |= MemProt.EXEC
        return mprot

    def _sys_mmap(self, emu: EmuContext, args: AbiArgs) -> int:
        addr = args.u64(0)
        size = align_up(max(args.u64(1), 1))
        mprot = self._posix_prot_to_memprot(args.u32(2))
        if addr == 0:
            addr = self._mmap_ptr
            self._mmap_ptr += size
        emu.memory.map(addr, size, mprot or MemProt.RW, label=self._mmap_label)
        return addr

    def _sys_mprotect(self, emu: EmuContext, args: AbiArgs) -> int:
        addr = args.u64(0)
        size = max(args.u64(1), 1)
        mprot = self._posix_prot_to_memprot(args.u32(2))
        emu.memory.protect(addr, size, mprot)
        return 0

    def _sys_brk(self, _emu: EmuContext, args: AbiArgs) -> int:
        req = args.u64(0)
        if req > self._brk_ptr:
            self._brk_ptr = align_up(req)
        return self._brk_ptr

    def _sys_clock_gettime(self, emu: EmuContext, args: AbiArgs) -> int:
        out = args.u64(1)
        if out:
            ns = emu.virtual_tsc
            emu.memory.write_u64(out, ns // 1_000_000_000)
            emu.memory.write_u64(out + 8, ns % 1_000_000_000)
        return 0

    def _sys_exit_group(self, emu: EmuContext, args: AbiArgs) -> int:
        emu.request_stop(StopReason.RETURNED, f"exit_group({args.i32(0)})")
        return 0
