from __future__ import annotations

import struct
import time
from typing import Callable, Mapping, Optional

from unicorn import (
    UC_ARCH_ARM64,
    UC_ARCH_X86,
    UC_ERR_EXCEPTION,
    UC_ERR_FETCH_PROT,
    UC_ERR_FETCH_UNMAPPED,
    UC_ERR_INSN_INVALID,
    UC_ERR_READ_PROT,
    UC_ERR_READ_UNMAPPED,
    UC_ERR_WRITE_PROT,
    UC_ERR_WRITE_UNMAPPED,
    UC_HOOK_CODE,
    UC_HOOK_INSN,
    UC_HOOK_INTR,
    UC_HOOK_MEM_INVALID,
    UC_HOOK_MEM_WRITE,
    UC_MEM_FETCH_PROT,
    UC_MEM_FETCH_UNMAPPED,
    UC_MEM_WRITE_PROT,
    UC_MEM_WRITE_UNMAPPED,
    UC_MODE_32,
    UC_MODE_64,
    UC_MODE_ARM,
    Uc,
    UcError,
)
from unicorn.arm64_const import (
    UC_ARM64_REG_NZCV,
    UC_ARM64_REG_PC,
    UC_ARM64_REG_SP,
    UC_ARM64_REG_TPIDR_EL0,
    UC_ARM64_REG_X0,
    UC_ARM64_REG_X30,
)
from unicorn.x86_const import (
    UC_X86_INS_CPUID,
    UC_X86_INS_IN,
    UC_X86_INS_OUT,
    UC_X86_INS_RDTSC,
    UC_X86_INS_SYSCALL,
    UC_X86_REG_CS,
    UC_X86_REG_DS,
    UC_X86_REG_EAX,
    UC_X86_REG_EBP,
    UC_X86_REG_EBX,
    UC_X86_REG_ECX,
    UC_X86_REG_EDI,
    UC_X86_REG_EDX,
    UC_X86_REG_EFLAGS,
    UC_X86_REG_EIP,
    UC_X86_REG_ES,
    UC_X86_REG_ESI,
    UC_X86_REG_ESP,
    UC_X86_REG_FS,
    UC_X86_REG_GDTR,
    UC_X86_REG_GS,
    UC_X86_REG_GS_BASE,
    UC_X86_REG_SS,
    UC_X86_REG_R8,
    UC_X86_REG_R9,
    UC_X86_REG_R10,
    UC_X86_REG_R11,
    UC_X86_REG_R12,
    UC_X86_REG_R13,
    UC_X86_REG_R14,
    UC_X86_REG_R15,
    UC_X86_REG_RAX,
    UC_X86_REG_RBP,
    UC_X86_REG_RBX,
    UC_X86_REG_RCX,
    UC_X86_REG_RDI,
    UC_X86_REG_RDX,
    UC_X86_REG_RIP,
    UC_X86_REG_RSI,
    UC_X86_REG_RSP,
    UC_X86_REG_XMM0,
)

from prism_api.arch import ArchKind, ArchSpec
from prism_api.emu import (
    CpuException,
    EmuContext,
    ExecBudget,
    StopInfo,
    StopReason,
)
from prism_api.host_abi import HostAbiPlugin
from prism_api.os_env import OsEnvPlugin

from .memory import VirtualMemoryImpl

MASK64 = (1 << 64) - 1
MASK32 = 0xFFFFFFFF

_X64_REG_IDS: dict[str, int] = {
    "rax": UC_X86_REG_RAX, "rbx": UC_X86_REG_RBX, "rcx": UC_X86_REG_RCX, "rdx": UC_X86_REG_RDX,
    "rsi": UC_X86_REG_RSI, "rdi": UC_X86_REG_RDI, "rbp": UC_X86_REG_RBP, "rsp": UC_X86_REG_RSP,
    "r8": UC_X86_REG_R8, "r9": UC_X86_REG_R9, "r10": UC_X86_REG_R10, "r11": UC_X86_REG_R11,
    "r12": UC_X86_REG_R12, "r13": UC_X86_REG_R13, "r14": UC_X86_REG_R14, "r15": UC_X86_REG_R15,
    "rip": UC_X86_REG_RIP, "eflags": UC_X86_REG_EFLAGS, "rflags": UC_X86_REG_EFLAGS,
    "gs_base": UC_X86_REG_GS_BASE,
}

_X86_REG_IDS: dict[str, int] = {
    "eax": UC_X86_REG_EAX, "ebx": UC_X86_REG_EBX, "ecx": UC_X86_REG_ECX, "edx": UC_X86_REG_EDX,
    "esi": UC_X86_REG_ESI, "edi": UC_X86_REG_EDI, "ebp": UC_X86_REG_EBP, "esp": UC_X86_REG_ESP,
    "eip": UC_X86_REG_EIP, "eflags": UC_X86_REG_EFLAGS,
    "cs": UC_X86_REG_CS, "ds": UC_X86_REG_DS, "es": UC_X86_REG_ES,
    "ss": UC_X86_REG_SS, "fs": UC_X86_REG_FS, "gs": UC_X86_REG_GS,
}

_A64_REG_IDS: dict[str, int] = {f"x{i}": UC_ARM64_REG_X0 + i for i in range(29)}
_A64_REG_IDS["x29"] = UC_ARM64_REG_X0 + 29
_A64_REG_IDS["x30"] = UC_ARM64_REG_X30
_A64_REG_IDS["lr"] = UC_ARM64_REG_X30
_A64_REG_IDS["sp"] = UC_ARM64_REG_SP
_A64_REG_IDS["pc"] = UC_ARM64_REG_PC
_A64_REG_IDS["nzcv"] = UC_ARM64_REG_NZCV
_A64_REG_IDS["tpidr_el0"] = UC_ARM64_REG_TPIDR_EL0

_VECTOR_TO_WIN_CODE: dict[int, int] = {
    0: 0xC0000094,
    1: 0x80000004,
    3: 0x80000003,
    4: 0xC0000095,
    5: 0xC000008C,
    6: 0xC000001D,
    13: 0xC0000005,
    14: 0xC0000005,
}


class _AbiArgsImpl:
    def __init__(self, emu: EmuContextImpl, abi: str) -> None:
        self._emu = emu
        self._cc = emu.arch.calling_convention(abi)
        self._sp = emu.read_reg(self._cc.stack_pointer)

    def u64(self, index: int) -> int:
        if index < len(self._cc.int_arg_regs):
            return self._emu.read_reg(self._cc.int_arg_regs[index]) & MASK64
        stack_idx = index - len(self._cc.int_arg_regs)
        if self._emu.arch.kind == ArchKind.X86_32:
            offset = 4 + self._cc.shadow_space + stack_idx * 4
            return self._emu.memory.read_u32(self._sp + offset)
        offset = (0 if self._emu.arch.kind == ArchKind.ARM64 else 8) + self._cc.shadow_space + stack_idx * 8
        return self._emu.memory.read_u64(self._sp + offset)

    def i64(self, index: int) -> int:
        v = self.u64(index)
        return v - (1 << 64) if v & (1 << 63) else v

    def u32(self, index: int) -> int:
        return self.u64(index) & 0xFFFFFFFF

    def i32(self, index: int) -> int:
        v = self.u32(index)
        return v - (1 << 32) if v & (1 << 31) else v

    def f64(self, index: int) -> float:
        if index < len(self._cc.float_arg_regs):
            raw = self._emu.read_xmm_u128(index) & MASK64
            return struct.unpack("<d", struct.pack("<Q", raw))[0]
        raw = self.u64(index)
        return struct.unpack("<d", struct.pack("<Q", raw))[0]

    def f32(self, index: int) -> float:
        if index < len(self._cc.float_arg_regs):
            raw = self._emu.read_xmm_u128(index) & 0xFFFFFFFF
            return struct.unpack("<f", struct.pack("<I", raw))[0]
        raw = self.u32(index)
        return struct.unpack("<f", struct.pack("<I", raw))[0]

    def cstr(self, index: int, max_len: int = 4096) -> str:
        return self._emu.memory.read_cstr(self.u64(index), max_len)


class EmuContextImpl:
    def __init__(self, arch: ArchSpec) -> None:
        self.arch = arch
        if arch.kind == ArchKind.X86_64:
            self._uc = Uc(UC_ARCH_X86, UC_MODE_64)
            self._reg_ids = _X64_REG_IDS
            self._pc_reg = "rip"
            self._sp_reg = "rsp"
        elif arch.kind == ArchKind.X86_32:
            self._uc = Uc(UC_ARCH_X86, UC_MODE_32)
            self._reg_ids = _X86_REG_IDS
            self._pc_reg = "eip"
            self._sp_reg = "esp"
        elif arch.kind == ArchKind.ARM64:
            self._uc = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
            self._reg_ids = _A64_REG_IDS
            self._pc_reg = "pc"
            self._sp_reg = "sp"
        else:
            raise ValueError(f"暂不支持的模拟架构: {arch.kind}")

        self.memory = VirtualMemoryImpl(self._uc)
        self.os_env: Optional[OsEnvPlugin] = None
        self.host_abi: Optional[HostAbiPlugin] = None
        self.virtual_tsc = 0x100000000
        self.exit_addr = 0x00007FFAE0000000

        self._syscall_dispatcher: Optional[Callable[[EmuContext], None]] = None
        self._exception_dispatcher: Optional[Callable[[EmuContext, CpuException], bool]] = None
        self._cpuid_handler: Optional[Callable[[EmuContext, int, int], tuple[int, int, int, int]]] = None
        self._nx_resolver: Optional[Callable[[int], Optional[str]]] = None

        self._stop_requested = False
        self._stop_reason = StopReason.USER_STOP
        self._stop_message = ""
        self._pending_exception: Optional[CpuException] = None
        self._hook_handles: dict[int, int] = {}
        self._next_hook_handle = 1
        self._internal_insns = 0

        self._install_core_hooks()

    def _install_core_hooks(self) -> None:
        self._uc.hook_add(UC_HOOK_MEM_WRITE, self._on_mem_write)
        self._uc.hook_add(UC_HOOK_MEM_INVALID, self._on_mem_invalid)
        self._uc.hook_add(UC_HOOK_INTR, self._on_intr)
        if self.arch.kind in (ArchKind.X86_64, ArchKind.X86_32):
            if self.arch.kind == ArchKind.X86_64:
                self._uc.hook_add(UC_HOOK_INSN, self._on_syscall, None, 1, 0, UC_X86_INS_SYSCALL)
            self._uc.hook_add(UC_HOOK_INSN, self._on_cpuid, None, 1, 0, UC_X86_INS_CPUID)
            self._uc.hook_add(UC_HOOK_INSN, self._on_io_in, None, 1, 0, UC_X86_INS_IN)
            self._uc.hook_add(UC_HOOK_INSN, self._on_io_out, None, 1, 0, UC_X86_INS_OUT)
            try:
                self._uc.hook_add(UC_HOOK_INSN, self._on_rdtsc, None, 1, 0, UC_X86_INS_RDTSC)
            except UcError:
                pass

    def _on_mem_write(self, _uc: Uc, _access: int, address: int, size: int, _value: int, _user: object) -> None:
        self.memory.mark_dirty_range(address, max(size, 1))

    def _on_mem_invalid(self, _uc: Uc, access: int, address: int, _size: int, _value: int, _user: object) -> bool:
        rip = self.read_reg(self._pc_reg)
        is_fetch = access in (UC_MEM_FETCH_UNMAPPED, UC_MEM_FETCH_PROT)
        is_write = access in (UC_MEM_WRITE_UNMAPPED, UC_MEM_WRITE_PROT)
        self._pending_exception = CpuException(
            vector=14,
            win_code=0xC0000005,
            fault_addr=address,
            rip=rip,
            is_write=is_write,
            is_fetch=is_fetch,
            detail=f"mem_invalid access={access}",
        )
        return False

    def _on_intr(self, _uc: Uc, intno: int, _user: object) -> None:
        if self.arch.kind == ArchKind.X86_32 and intno == 0x81:
            self.virtual_tsc += 500
            if self._syscall_dispatcher is not None:
                self._syscall_dispatcher(self)
            return
        if self.arch.kind == ArchKind.ARM64 and intno == 2:
            self.virtual_tsc += 500
            if self._syscall_dispatcher is not None:
                self._syscall_dispatcher(self)
            return
        rip = self.read_reg(self._pc_reg)
        if self.arch.kind in (ArchKind.X86_64, ArchKind.X86_32) and intno == 3 and rip > 0 and self.memory.is_mapped(rip - 1, 1):
            if self.memory.read_u8(rip - 1) == 0xCC:
                rip -= 1
                self.write_reg(self._pc_reg, rip)
        self._pending_exception = CpuException(
            vector=intno,
            win_code=_VECTOR_TO_WIN_CODE.get(intno, 0xC0000001),
            fault_addr=rip,
            rip=rip,
            detail=f"interrupt {intno}",
        )
        self._uc.emu_stop()

    def _on_syscall(self, _uc: Uc, _user: object) -> None:
        self.virtual_tsc += 500
        if self._syscall_dispatcher is not None:
            self._syscall_dispatcher(self)

    def _on_cpuid(self, _uc: Uc, _user: object) -> int:
        leaf = self._uc.reg_read(UC_X86_REG_EAX)
        subleaf = self._uc.reg_read(UC_X86_REG_ECX)
        if self._cpuid_handler is not None:
            a, b, c, d = self._cpuid_handler(self, leaf, subleaf)
        else:
            a, b, c, d = 0, 0, 0, 0
        self._uc.reg_write(UC_X86_REG_EAX, a & 0xFFFFFFFF)
        self._uc.reg_write(UC_X86_REG_EBX, b & 0xFFFFFFFF)
        self._uc.reg_write(UC_X86_REG_ECX, c & 0xFFFFFFFF)
        self._uc.reg_write(UC_X86_REG_EDX, d & 0xFFFFFFFF)
        return 1

    def _on_rdtsc(self, _uc: Uc, _user: object) -> int:
        self.virtual_tsc += 1000
        self._uc.reg_write(UC_X86_REG_EAX, self.virtual_tsc & 0xFFFFFFFF)
        self._uc.reg_write(UC_X86_REG_EDX, (self.virtual_tsc >> 32) & 0xFFFFFFFF)
        return 1

    def _on_io_in(self, _uc: Uc, _port: int, _size: int, _user: object) -> int:
        return 0

    def _on_io_out(self, _uc: Uc, _port: int, _size: int, _value: int, _user: object) -> None:
        return

    def write_gdtr(self, base: int, limit: int) -> None:
        if self.arch.kind != ArchKind.X86_32:
            raise NotImplementedError("仅 x86_32 支持写入 GDTR")
        self._uc.reg_write(UC_X86_REG_GDTR, (0, base & MASK32, limit & 0xFFFF, 0))

    def read_reg(self, name: str) -> int:
        key = name.lower()
        if key in self._reg_ids:
            return int(self._uc.reg_read(self._reg_ids[key]))
        sl = self.arch.resolve_reg(key)
        if sl is not None and not sl.is_vector:
            pname = self.arch.parent_reg_name(sl.parent_id)
            if pname in self._reg_ids:
                val = int(self._uc.reg_read(self._reg_ids[pname]))
                mask = (1 << sl.bit_width) - 1
                return (val >> sl.bit_offset) & mask
        raise KeyError(f"未知寄存器: {name}")

    def write_reg(self, name: str, value: int) -> None:
        key = name.lower()
        reg_mask = MASK32 if self.arch.kind == ArchKind.X86_32 else MASK64
        if key in self._reg_ids:
            self._uc.reg_write(self._reg_ids[key], value & reg_mask)
            return
        sl = self.arch.resolve_reg(key)
        if sl is not None and not sl.is_vector:
            pname = self.arch.parent_reg_name(sl.parent_id)
            if pname in self._reg_ids:
                if self.arch.kind in (ArchKind.X86_64, ArchKind.ARM64) and sl.bit_width == 32:
                    self._uc.reg_write(self._reg_ids[pname], value & MASK32)
                else:
                    old = int(self._uc.reg_read(self._reg_ids[pname]))
                    mask = ((1 << sl.bit_width) - 1) << sl.bit_offset
                    updated = (old & ~mask) | ((value << sl.bit_offset) & mask)
                    self._uc.reg_write(self._reg_ids[pname], updated & reg_mask)
                return
        raise KeyError(f"未知寄存器: {name}")

    def read_xmm_u128(self, index: int) -> int:
        if self.arch.kind not in (ArchKind.X86_64, ArchKind.X86_32):
            raise NotImplementedError("仅 x86/x86_64 支持 XMM 寄存器")
        return int(self._uc.reg_read(UC_X86_REG_XMM0 + index))

    def write_xmm_u128(self, index: int, value: int) -> None:
        if self.arch.kind not in (ArchKind.X86_64, ArchKind.X86_32):
            raise NotImplementedError("仅 x86/x86_64 支持 XMM 寄存器")
        self._uc.reg_write(UC_X86_REG_XMM0 + index, value & ((1 << 128) - 1))

    def dump_regs(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name, rid in self._reg_ids.items():
            if name in ("rflags", "lr"):
                continue
            out[name] = int(self._uc.reg_read(rid))
        if self.arch.kind == ArchKind.X86_64:
            for xi in range(16):
                out[f"xmm{xi}"] = self.read_xmm_u128(xi)
        elif self.arch.kind == ArchKind.X86_32:
            for xi in range(8):
                out[f"xmm{xi}"] = self.read_xmm_u128(xi)
        return out

    def load_regs(self, regs: Mapping[str, int]) -> None:
        reg_mask = MASK32 if self.arch.kind == ArchKind.X86_32 else MASK64
        for name, val in regs.items():
            if name.startswith("xmm") and self.arch.kind in (ArchKind.X86_64, ArchKind.X86_32):
                self.write_xmm_u128(int(name[3:]), val)
            elif name in self._reg_ids:
                self._uc.reg_write(self._reg_ids[name], val & reg_mask)

    def read_eflags(self) -> int:
        if self.arch.kind in (ArchKind.X86_64, ArchKind.X86_32):
            return int(self._uc.reg_read(UC_X86_REG_EFLAGS))
        return int(self._uc.reg_read(UC_ARM64_REG_NZCV))

    def write_eflags(self, value: int) -> None:
        if self.arch.kind in (ArchKind.X86_64, ArchKind.X86_32):
            self._uc.reg_write(UC_X86_REG_EFLAGS, value & MASK32)
        else:
            self._uc.reg_write(UC_ARM64_REG_NZCV, value & MASK64)

    def abi_args(self, abi: str = "win64") -> _AbiArgsImpl:
        return _AbiArgsImpl(self, abi)

    def request_stop(self, reason: StopReason = StopReason.USER_STOP, message: str = "") -> None:
        self._stop_requested = True
        self._stop_reason = reason
        self._stop_message = message
        self._uc.emu_stop()

    def add_code_hook(self, callback: Callable[[EmuContext, int, int], None], begin: int = 1, end: int = 0) -> int:
        def _wrap(_uc: Uc, addr: int, size: int, _user: object) -> None:
            callback(self, addr, size)

        hh = self._uc.hook_add(UC_HOOK_CODE, _wrap, None, begin, end)
        handle = self._next_hook_handle
        self._next_hook_handle += 1
        self._hook_handles[handle] = hh
        return handle

    def add_mem_write_hook(self, callback: Callable[[EmuContext, int, int, int], None], begin: int = 1, end: int = 0) -> int:
        def _wrap(_uc: Uc, _access: int, addr: int, size: int, value: int, _user: object) -> None:
            callback(self, addr, size, value)

        hh = self._uc.hook_add(UC_HOOK_MEM_WRITE, _wrap, None, begin, end)
        handle = self._next_hook_handle
        self._next_hook_handle += 1
        self._hook_handles[handle] = hh
        return handle

    def remove_hook(self, handle: int) -> None:
        hh = self._hook_handles.pop(handle, None)
        if hh is not None:
            self._uc.hook_del(hh)

    def set_syscall_dispatcher(self, dispatcher: Callable[[EmuContext], None]) -> None:
        self._syscall_dispatcher = dispatcher

    def set_exception_dispatcher(self, dispatcher: Callable[[EmuContext, CpuException], bool]) -> None:
        self._exception_dispatcher = dispatcher

    def set_cpuid_handler(self, handler: Callable[[EmuContext, int, int], tuple[int, int, int, int]]) -> None:
        self._cpuid_handler = handler

    def set_nx_resolver(self, resolver: Callable[[int], Optional[str]]) -> None:
        self._nx_resolver = resolver

    def _default_ret_reg(self) -> str:
        if self.arch.kind == ArchKind.X86_64:
            return self.arch.calling_convention("win64").int_ret_reg
        if self.arch.kind == ArchKind.X86_32:
            return self.arch.calling_convention("cdecl").int_ret_reg
        return self.arch.calling_convention("aapcs64").int_ret_reg

    def run(self, start: int, until: int, budget: Optional[ExecBudget] = None) -> StopInfo:
        b = budget or ExecBudget()
        self._stop_requested = False
        self._pending_exception = None
        cur = start
        total_insns = 0
        t0 = time.monotonic()

        while True:
            elapsed = time.monotonic() - t0
            if elapsed >= b.max_wall_seconds:
                return StopInfo(StopReason.BUDGET_TIME, cur, total_insns, elapsed, message="达到墙钟时间预算")
            rem = b.max_instructions - total_insns
            if rem <= 0:
                return StopInfo(StopReason.BUDGET_INSNS, cur, total_insns, elapsed, message="达到指令数预算")
            if cur == until:
                return StopInfo(StopReason.RETURNED, cur, total_insns, elapsed, return_value=self.read_reg(self._default_ret_reg()))

            step_budget = min(rem, b.slice_insns)
            slice_count = 0

            def _counter(_uc: Uc, _addr: int, _size: int, _user: object) -> None:
                nonlocal slice_count
                slice_count += 1
                self.virtual_tsc += 7

            ch = self._uc.hook_add(UC_HOOK_CODE, _counter)
            err: Optional[UcError] = None
            try:
                self._uc.emu_start(cur, until, count=step_budget)
            except UcError as exc:
                err = exc
            finally:
                self._uc.hook_del(ch)

            total_insns += slice_count
            cur = self.read_reg(self._pc_reg)
            elapsed = time.monotonic() - t0

            if self._stop_requested:
                return StopInfo(self._stop_reason, cur, total_insns, elapsed, message=self._stop_message)

            if self._pending_exception is not None:
                cpu_exc = self._pending_exception
                self._pending_exception = None
                if cpu_exc.is_fetch and err is not None and err.errno == UC_ERR_FETCH_PROT:
                    sec_name = self._nx_resolver(cpu_exc.fault_addr) if self._nx_resolver else None
                    if sec_name is not None:
                        return StopInfo(StopReason.HIT_NX, cpu_exc.fault_addr, total_insns, elapsed, hit_nx_section=sec_name, exception=cpu_exc)
                if self._exception_dispatcher is not None and self._exception_dispatcher(self, cpu_exc):
                    cur = self.read_reg(self._pc_reg)
                    continue
                if err is not None and err.errno in (UC_ERR_READ_UNMAPPED, UC_ERR_WRITE_UNMAPPED, UC_ERR_FETCH_UNMAPPED):
                    return StopInfo(StopReason.UNMAPPED_MEM, cur, total_insns, elapsed, exception=cpu_exc, message=str(err))
                return StopInfo(StopReason.UNHANDLED_EXCEPTION, cur, total_insns, elapsed, exception=cpu_exc, message=cpu_exc.detail)

            if err is not None:
                if err.errno == UC_ERR_FETCH_PROT:
                    sec_name = self._nx_resolver(cur) if self._nx_resolver else None
                    return StopInfo(StopReason.HIT_NX, cur, total_insns, elapsed, hit_nx_section=sec_name or "unknown", message=str(err))
                if err.errno in (UC_ERR_INSN_INVALID, UC_ERR_EXCEPTION):
                    cpu_exc = CpuException(vector=6 if err.errno == UC_ERR_INSN_INVALID else 13, win_code=0xC000001D if err.errno == UC_ERR_INSN_INVALID else 0xC0000005, fault_addr=cur, rip=cur, detail=str(err))
                    if self._exception_dispatcher is not None and self._exception_dispatcher(self, cpu_exc):
                        cur = self.read_reg(self._pc_reg)
                        continue
                    return StopInfo(StopReason.UNHANDLED_EXCEPTION, cur, total_insns, elapsed, exception=cpu_exc, message=str(err))
                if err.errno in (UC_ERR_READ_UNMAPPED, UC_ERR_WRITE_UNMAPPED, UC_ERR_FETCH_UNMAPPED):
                    return StopInfo(StopReason.UNMAPPED_MEM, cur, total_insns, elapsed, message=str(err))
                return StopInfo(StopReason.UNHANDLED_EXCEPTION, cur, total_insns, elapsed, message=str(err))

            if cur == until:
                return StopInfo(StopReason.RETURNED, cur, total_insns, elapsed, return_value=self.read_reg(self._default_ret_reg()))

            if slice_count == 0:
                return StopInfo(StopReason.HIT_STOP_ADDR, cur, total_insns, elapsed, message="执行停滞于当前地址")

    def call(
        self,
        target: int,
        args: tuple[int, ...] = (),
        *,
        abi: str = "win64",
        budget: Optional[ExecBudget] = None,
        exit_addr: Optional[int] = None,
    ) -> StopInfo:
        cc = self.arch.calling_convention(abi)
        sentinel = self.exit_addr if exit_addr is None else exit_addr
        saved_sp = self.read_reg(cc.stack_pointer)
        sp = saved_sp & ~0xF
        if self.arch.kind == ArchKind.X86_64:
            stack_args = args[len(cc.int_arg_regs):]
            frame = cc.shadow_space + max(len(stack_args), 0) * 8
            frame = (frame + 15) & ~15
            sp -= frame
            for i, val in enumerate(stack_args):
                self.memory.write_u64(sp + cc.shadow_space + i * 8, val & MASK64)
            sp -= 8
            self.memory.write_u64(sp, sentinel)
            self.write_reg(cc.stack_pointer, sp)
            for i, val in enumerate(args[:len(cc.int_arg_regs)]):
                self.write_reg(cc.int_arg_regs[i], val & MASK64)
        elif self.arch.kind == ArchKind.X86_32:
            stack_args = args[len(cc.int_arg_regs):]
            frame = (len(stack_args) * 4 + 15) & ~15
            sp -= frame
            for i, val in enumerate(stack_args):
                self.memory.write_u32(sp + i * 4, val & MASK32)
            sp -= 4
            self.memory.write_u32(sp, sentinel & MASK32)
            self.write_reg(cc.stack_pointer, sp)
            for i, val in enumerate(args[:len(cc.int_arg_regs)]):
                self.write_reg(cc.int_arg_regs[i], val & MASK32)
        else:
            stack_args = args[len(cc.int_arg_regs):]
            if stack_args:
                frame = (len(stack_args) * 8 + 15) & ~15
                sp -= frame
                for i, val in enumerate(stack_args):
                    self.memory.write_u64(sp + i * 8, val & MASK64)
            self.write_reg("lr", sentinel)
            for i, val in enumerate(args[:len(cc.int_arg_regs)]):
                self.write_reg(cc.int_arg_regs[i], val & MASK64)
            self.write_reg(cc.stack_pointer, sp)
        try:
            return self.run(target, sentinel, budget=budget)
        finally:
            self.write_reg(cc.stack_pointer, saved_sp)


class UnicornCpuBackend:
    backend_id = "unicorn"

    def create_emulator(self, arch: ArchSpec) -> EmuContext:
        return EmuContextImpl(arch)


class UnicornCpuBackendFactory:
    backend_id = "unicorn"
    supported_arches = frozenset({ArchKind.X86_64, ArchKind.X86_32, ArchKind.ARM64})

    def create(self) -> UnicornCpuBackend:
        return UnicornCpuBackend()
