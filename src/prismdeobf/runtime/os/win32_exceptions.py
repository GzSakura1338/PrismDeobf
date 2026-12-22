from __future__ import annotations

from prismdeobf.api.emu import CpuException, EmuContext, ExecBudget, MemProt, StopReason

CONTEXT32_SIZE = 0x2CC
CONTEXT32_FULL = 0x10007
CONTEXT32_OFFSETS = {
    "edi": 0x9C,
    "esi": 0xA0,
    "ebx": 0xA4,
    "edx": 0xA8,
    "ecx": 0xAC,
    "eax": 0xB0,
    "ebp": 0xB4,
    "eip": 0xB8,
    "cs": 0xBC,
    "eflags": 0xC0,
    "esp": 0xC4,
    "ss": 0xC8,
}
EXCEPTION_RECORD32_SIZE = 0x50
EXCEPTION_CONTINUE_EXECUTION = 0xFFFFFFFF
SEH_CONTINUE_EXECUTION = 0
SEH_END_CHAIN = 0xFFFFFFFF
MASK32 = 0xFFFFFFFF


class Win32ExceptionDispatcher:
    def __init__(self, scratch_base: int = 0x52000000, scratch_size: int = 0x20000) -> None:
        self.scratch_base = scratch_base
        self.scratch_size = scratch_size
        self.teb_addr = 0
        self.veh_handlers: list[int] = []
        self.dispatch_log: list[str] = []
        self._scratch_ptr = scratch_base

    def initialize(self, emu: EmuContext, teb_addr: int) -> None:
        self.teb_addr = teb_addr
        emu.memory.map(self.scratch_base, self.scratch_size, MemProt.RW, label="exc32_scratch")
        self._scratch_ptr = self.scratch_base

    def add_veh(self, handler_va: int, first: int = 1) -> int:
        if first:
            self.veh_handlers.insert(0, handler_va & MASK32)
        else:
            self.veh_handlers.append(handler_va & MASK32)
        return handler_va & MASK32

    def remove_veh(self, handle: int) -> int:
        h = handle & MASK32
        if h in self.veh_handlers:
            self.veh_handlers.remove(h)
            return 1
        return 0

    def _alloc_scratch(self, size: int) -> int:
        aligned = (size + 15) & ~15
        if self._scratch_ptr + aligned > self.scratch_base + self.scratch_size:
            self._scratch_ptr = self.scratch_base
        addr = self._scratch_ptr
        self._scratch_ptr += aligned
        return addr

    def _write_exception_record(self, emu: EmuContext, exc: CpuException) -> int:
        addr = self._alloc_scratch(EXCEPTION_RECORD32_SIZE)
        emu.memory.write(addr, b"\x00" * EXCEPTION_RECORD32_SIZE)
        emu.memory.write_u32(addr + 0x00, exc.win_code & MASK32)
        emu.memory.write_u32(addr + 0x0C, exc.rip & MASK32)
        if exc.win_code == 0xC0000005:
            emu.memory.write_u32(addr + 0x10, 2)
            rw = 8 if exc.is_fetch else (1 if exc.is_write else 0)
            emu.memory.write_u32(addr + 0x14, rw)
            emu.memory.write_u32(addr + 0x18, exc.fault_addr & MASK32)
        return addr

    def _write_context(self, emu: EmuContext, regs: dict[str, int], eflags: int) -> int:
        addr = self._alloc_scratch(CONTEXT32_SIZE)
        emu.memory.write(addr, b"\x00" * CONTEXT32_SIZE)
        emu.memory.write_u32(addr + 0x00, CONTEXT32_FULL)
        for name, off in CONTEXT32_OFFSETS.items():
            if name == "eflags":
                emu.memory.write_u32(addr + off, eflags & MASK32)
            elif name in regs:
                emu.memory.write_u32(addr + off, regs[name] & MASK32)
        return addr

    def _read_context(self, emu: EmuContext, ctx_addr: int) -> tuple[dict[str, int], int]:
        regs: dict[str, int] = {}
        for name, off in CONTEXT32_OFFSETS.items():
            if name != "eflags":
                regs[name] = emu.memory.read_u32(ctx_addr + off)
        eflags = emu.memory.read_u32(ctx_addr + CONTEXT32_OFFSETS["eflags"])
        return regs, eflags

    def dispatch(self, emu: EmuContext, exc: CpuException) -> bool:
        saved_regs = emu.dump_regs()
        saved_eflags = emu.read_eflags()
        saved_ptr = self._scratch_ptr
        rec_addr = self._write_exception_record(emu, exc)
        ctx_addr = self._write_context(emu, saved_regs, saved_eflags)

        for handler_va in list(self.veh_handlers):
            ptrs_addr = self._alloc_scratch(8)
            emu.memory.write_u32(ptrs_addr, rec_addr)
            emu.memory.write_u32(ptrs_addr + 4, ctx_addr)
            res = emu.call(
                handler_va,
                (ptrs_addr,),
                abi="stdcall",
                budget=ExecBudget(max_instructions=500_000, max_wall_seconds=5.0),
            )
            if res.reason == StopReason.RETURNED and (res.return_value & MASK32) == EXCEPTION_CONTINUE_EXECUTION:
                new_regs, new_flags = self._read_context(emu, ctx_addr)
                emu.load_regs(new_regs)
                emu.write_eflags(new_flags)
                self.dispatch_log.append(f"VEH32({handler_va:#x}) CONTINUE -> {new_regs['eip']:#x}")
                self._scratch_ptr = saved_ptr
                return True

        if self.teb_addr:
            node = emu.memory.read_u32(self.teb_addr)
            for _ in range(32):
                if node in (0, SEH_END_CHAIN) or not emu.memory.is_mapped(node, 8):
                    break
                next_node = emu.memory.read_u32(node)
                handler_va = emu.memory.read_u32(node + 4)
                if handler_va == 0:
                    break
                disp_ctx = self._alloc_scratch(4)
                emu.memory.write_u32(disp_ctx, 0)
                res = emu.call(
                    handler_va,
                    (rec_addr, node, ctx_addr, disp_ctx),
                    abi="cdecl",
                    budget=ExecBudget(max_instructions=500_000, max_wall_seconds=5.0),
                )
                if res.reason == StopReason.RETURNED and (res.return_value & MASK32) == SEH_CONTINUE_EXECUTION:
                    new_regs, new_flags = self._read_context(emu, ctx_addr)
                    emu.load_regs(new_regs)
                    emu.write_eflags(new_flags)
                    self.dispatch_log.append(f"SEH32({handler_va:#x}) CONTINUE -> {new_regs['eip']:#x}")
                    self._scratch_ptr = saved_ptr
                    return True
                node = next_node

        emu.load_regs(saved_regs)
        emu.write_eflags(saved_eflags)
        self._scratch_ptr = saved_ptr
        return False
