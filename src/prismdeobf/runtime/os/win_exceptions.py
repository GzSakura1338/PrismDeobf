from __future__ import annotations

import bisect
import struct
from typing import Optional

from prismdeobf.api.emu import CpuException, EmuContext, ExecBudget, MemProt, StopReason
from prismdeobf.api.model import RuntimeFunctionEntry

UNWIND_REG_ORDER = (
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)
CONTEXT_OFFSETS = {
    "rax": 0x78, "rcx": 0x80, "rdx": 0x88, "rbx": 0x90, "rsp": 0x98, "rbp": 0xA0,
    "rsi": 0xA8, "rdi": 0xB0, "r8": 0xB8, "r9": 0xC0, "r10": 0xC8, "r11": 0xD0,
    "r12": 0xD8, "r13": 0xE0, "r14": 0xE8, "r15": 0xF0, "rip": 0xF8,
}
CONTEXT_SIZE = 0x4D0
CONTEXT_FULL = 0x10001F
EXCEPTION_RECORD_SIZE = 0x98
MASK64 = (1 << 64) - 1

UWOP_PUSH_NONVOL = 0
UWOP_ALLOC_LARGE = 1
UWOP_ALLOC_SMALL = 2
UWOP_SET_FPREG = 3
UWOP_SAVE_NONVOL = 4
UWOP_SAVE_NONVOL_FAR = 5
UWOP_SAVE_XMM128 = 8
UWOP_SAVE_XMM128_FAR = 9
UWOP_PUSH_MACHFRAME = 10

UNW_FLAG_EHANDLER = 1
UNW_FLAG_UHANDLER = 2
UNW_FLAG_CHAININFO = 4

EXCEPTION_CONTINUE_EXECUTION = 0xFFFFFFFF
EXCEPTION_EXECUTE_HANDLER = 1
EXCEPTION_CONTINUE_SEARCH = 0


class Win64ExceptionDispatcher:
    def __init__(self, scratch_base: int = 0x000000CD00000000, scratch_size: int = 0x10000) -> None:
        self.scratch_base = scratch_base
        self.scratch_size = scratch_size
        self.image_base = 0
        self.func_entries: list[RuntimeFunctionEntry] = []
        self.func_starts: list[int] = []
        self.veh_handlers: list[int] = []
        self.dispatch_log: list[str] = []
        self._scratch_ptr = scratch_base

    def initialize(self, emu: EmuContext, image_base: int, entries: list[RuntimeFunctionEntry]) -> None:
        self.image_base = image_base
        self.func_entries = sorted(entries, key=lambda e: e.begin_rva)
        self.func_starts = [e.begin_rva for e in self.func_entries]
        if not emu.memory.is_mapped(self.scratch_base, self.scratch_size):
            emu.memory.map(self.scratch_base, self.scratch_size, MemProt.RW, label="exc_scratch")
        self._scratch_ptr = self.scratch_base

    def update_runtime_functions(self, entries: list[RuntimeFunctionEntry]) -> None:
        self.func_entries = sorted(entries, key=lambda e: e.begin_rva)
        self.func_starts = [e.begin_rva for e in self.func_entries]

    def refresh_from_image_memory(self, emu: EmuContext) -> int:
        if not self.image_base or not emu.memory.is_mapped(self.image_base, 0x400):
            return len(self.func_entries)
        lfanew = emu.memory.read_u32(self.image_base + 0x3C)
        dd3 = self.image_base + lfanew + 24 + 112 + 3 * 8
        if not emu.memory.is_mapped(dd3, 8):
            return len(self.func_entries)
        exc_rva = emu.memory.read_u32(dd3)
        exc_size = emu.memory.read_u32(dd3 + 4)
        if not exc_rva or exc_size < 12 or not emu.memory.is_mapped(self.image_base + exc_rva, min(exc_size, 12)):
            return len(self.func_entries)
        raw = emu.memory.read_mapped_chunk(self.image_base + exc_rva, exc_size)
        entries: list[RuntimeFunctionEntry] = []
        for off in range(0, (len(raw) // 12) * 12, 12):
            b, e, u = struct.unpack_from("<III", raw, off)
            if b < e:
                entries.append(RuntimeFunctionEntry(begin_rva=b, end_rva=e, unwind_info_rva=u))
        if entries:
            self.update_runtime_functions(entries)
        return len(self.func_entries)

    def add_veh(self, handler_va: int, first: int = 1) -> int:
        if first:
            self.veh_handlers.insert(0, handler_va)
        else:
            self.veh_handlers.append(handler_va)
        return handler_va

    def remove_veh(self, handle: int) -> int:
        if handle in self.veh_handlers:
            self.veh_handlers.remove(handle)
            return 1
        return 0

    def lookup_function(self, pc: int) -> Optional[RuntimeFunctionEntry]:
        if not self.func_starts or self.image_base == 0:
            return None
        rva = pc - self.image_base
        idx = bisect.bisect_right(self.func_starts, rva) - 1
        if idx >= 0:
            entry = self.func_entries[idx]
            if entry.begin_rva <= rva < entry.end_rva:
                return entry
        return None

    def parse_unwind(self, emu: EmuContext, unwind_rva: int) -> dict[str, object]:
        base = self.image_base + unwind_rva
        head, prolog, count, frame = struct.unpack("<BBBB", emu.memory.read(base, 4))
        slots = struct.unpack(f"<{count}H", emu.memory.read(base + 4, 2 * count)) if count else ()
        tail = base + 4 + ((count + 1) & ~1) * 2
        return {
            "flags": head >> 3,
            "prolog": prolog,
            "frame_reg": frame & 15,
            "frame_off": (frame >> 4) * 16,
            "slots": slots,
            "tail": tail,
        }

    def apply_unwind_codes(self, emu: EmuContext, regs: dict[str, int], info: dict[str, object], rel: int) -> None:
        slots = info["slots"]
        assert isinstance(slots, tuple)
        prolog = int(info["prolog"])
        frame_reg = int(info["frame_reg"])
        frame_off = int(info["frame_off"])
        i = 0
        while i < len(slots):
            code = slots[i]
            offset, op, op_info = code & 0xFF, (code >> 8) & 15, code >> 12
            if op == UWOP_ALLOC_LARGE:
                used = 2 if op_info == 0 else 3
            elif op in (UWOP_PUSH_NONVOL, UWOP_ALLOC_SMALL, UWOP_SET_FPREG, UWOP_PUSH_MACHFRAME):
                used = 1
            elif op in (UWOP_SAVE_NONVOL, UWOP_SAVE_XMM128):
                used = 2
            elif op in (UWOP_SAVE_NONVOL_FAR, UWOP_SAVE_XMM128_FAR):
                used = 3
            else:
                raise ValueError(f"未知 unwind code: {op}")
            if offset <= rel or rel >= prolog:
                if op == UWOP_PUSH_NONVOL:
                    regs[UNWIND_REG_ORDER[op_info]] = emu.memory.read_u64(regs["rsp"])
                    regs["rsp"] = (regs["rsp"] + 8) & MASK64
                elif op == UWOP_ALLOC_LARGE:
                    size = slots[i + 1] * 8 if op_info == 0 else slots[i + 1] | (slots[i + 2] << 16)
                    regs["rsp"] = (regs["rsp"] + size) & MASK64
                elif op == UWOP_ALLOC_SMALL:
                    regs["rsp"] = (regs["rsp"] + op_info * 8 + 8) & MASK64
                elif op == UWOP_SET_FPREG:
                    regs["rsp"] = (regs[UNWIND_REG_ORDER[frame_reg]] - frame_off) & MASK64
                elif op == UWOP_SAVE_NONVOL:
                    regs[UNWIND_REG_ORDER[op_info]] = emu.memory.read_u64(regs["rsp"] + slots[i + 1] * 8)
                elif op == UWOP_SAVE_NONVOL_FAR:
                    regs[UNWIND_REG_ORDER[op_info]] = emu.memory.read_u64(
                        regs["rsp"] + (slots[i + 1] | (slots[i + 2] << 16))
                    )
                elif op == UWOP_PUSH_MACHFRAME:
                    raise ValueError("不支持 PUSH_MACHFRAME 展开")
            i += used

    def virtual_unwind(
        self, emu: EmuContext, regs: dict[str, int], entry: RuntimeFunctionEntry
    ) -> tuple[int, dict[str, int], dict[str, object]]:
        cur = dict(regs)
        rel = cur["rip"] - self.image_base - entry.begin_rva
        info = self.parse_unwind(emu, entry.unwind_info_rva)
        frame_reg = int(info["frame_reg"])
        frame_off = int(info["frame_off"])
        if frame_reg and rel >= int(info["prolog"]):
            establisher = (cur[UNWIND_REG_ORDER[frame_reg]] - frame_off) & MASK64
        else:
            establisher = cur["rsp"]
        while True:
            self.apply_unwind_codes(emu, cur, info, rel)
            if not (int(info["flags"]) & UNW_FLAG_CHAININFO):
                break
            _, _, parent_rva = struct.unpack("<III", emu.memory.read(int(info["tail"]), 12))
            info = self.parse_unwind(emu, parent_rva)
            rel = 0xFFFFFFFF
        cur["rip"] = emu.memory.read_u64(cur["rsp"])
        cur["rsp"] = (cur["rsp"] + 8) & MASK64
        return establisher, cur, info

    def _alloc_scratch(self, size: int) -> int:
        aligned = (size + 15) & ~15
        if self._scratch_ptr + aligned > self.scratch_base + self.scratch_size:
            self._scratch_ptr = self.scratch_base
        addr = self._scratch_ptr
        self._scratch_ptr += aligned
        return addr

    def _write_exception_record(self, emu: EmuContext, exc: CpuException) -> int:
        addr = self._alloc_scratch(EXCEPTION_RECORD_SIZE)
        emu.memory.write(addr, b"\x00" * EXCEPTION_RECORD_SIZE)
        emu.memory.write_u32(addr + 0x00, exc.win_code)
        emu.memory.write_u64(addr + 0x10, exc.rip)
        if exc.win_code == 0xC0000005:
            emu.memory.write_u32(addr + 0x18, 2)
            rw = 8 if exc.is_fetch else (1 if exc.is_write else 0)
            emu.memory.write_u64(addr + 0x20, rw)
            emu.memory.write_u64(addr + 0x28, exc.fault_addr)
        elif exc.detail.startswith("raise_exc:"):
            parts = exc.detail[len("raise_exc:"):].split(",")
            vals = [int(p, 0) for p in parts if p][:15]
            if vals:
                flags = vals[0]
                info = vals[1:]
                emu.memory.write_u32(addr + 0x04, flags & 0xFFFFFFFF)
                emu.memory.write_u32(addr + 0x18, len(info))
                for idx, val in enumerate(info):
                    emu.memory.write_u64(addr + 0x20 + idx * 8, val & MASK64)
        return addr

    def _write_context(self, emu: EmuContext, regs: dict[str, int], eflags: int) -> int:
        addr = self._alloc_scratch(CONTEXT_SIZE)
        emu.memory.write(addr, b"\x00" * CONTEXT_SIZE)
        emu.memory.write_u32(addr + 0x30, CONTEXT_FULL)
        emu.memory.write(addr + 0x38, struct.pack("<HHHHHH", 0x33, 0x2B, 0x2B, 0x53, 0x2B, 0x2B))
        emu.memory.write_u32(addr + 0x44, eflags)
        for name, off in CONTEXT_OFFSETS.items():
            if name in regs:
                emu.memory.write_u64(addr + off, regs[name] & MASK64)
        return addr

    def _read_context(self, emu: EmuContext, ctx_addr: int) -> tuple[dict[str, int], int]:
        regs: dict[str, int] = {}
        for name, off in CONTEXT_OFFSETS.items():
            regs[name] = emu.memory.read_u64(ctx_addr + off)
        eflags = emu.memory.read_u32(ctx_addr + 0x44)
        return regs, eflags

    def dispatch(self, emu: EmuContext, exc: CpuException) -> bool:
        saved_regs = emu.dump_regs()
        saved_eflags = emu.read_eflags()
        ctx_eflags = saved_eflags & ~0x100 if exc.win_code == 0x80000004 else saved_eflags
        saved_exc_ptr = self._scratch_ptr
        rec_addr = self._write_exception_record(emu, exc)
        ctx_addr = self._write_context(emu, saved_regs, ctx_eflags)

        emu.write_eflags(saved_eflags & ~0x100)

        veh_sp = (saved_regs["rsp"] - 0x2000) & ~0xF
        for handler_va in list(self.veh_handlers):
            ptrs_addr = self._alloc_scratch(16)
            emu.memory.write_u64(ptrs_addr, rec_addr)
            emu.memory.write_u64(ptrs_addr + 8, ctx_addr)
            emu.write_reg("rsp", veh_sp)
            res = emu.call(handler_va, (ptrs_addr,), budget=ExecBudget(max_instructions=500_000, max_wall_seconds=5.0))
            if res.reason == StopReason.RETURNED and (res.return_value & 0xFFFFFFFF) == EXCEPTION_CONTINUE_EXECUTION:
                new_regs, new_flags = self._read_context(emu, ctx_addr)
                emu.load_regs(new_regs)
                emu.write_eflags(new_flags & ~0x100)
                self.dispatch_log.append(f"VEH({handler_va:#x}) CONTINUE_EXECUTION -> {new_regs['rip']:#x}")
                self._scratch_ptr = saved_exc_ptr
                return True

        # 2. SEH 沿 .pdata 展开
        walk_regs = dict(saved_regs)
        for _ in range(32):
            entry = self.lookup_function(walk_regs["rip"])
            if entry is None:
                break
            establisher, caller_regs, info = self.virtual_unwind(emu, walk_regs, entry)
            flags = int(info["flags"])
            if flags & UNW_FLAG_EHANDLER:
                tail = int(info["tail"])
                handler_rva = emu.memory.read_u32(tail)
                scope_base = tail + 4
                scope_count = emu.memory.read_u32(scope_base)
                fault_rva = walk_regs["rip"] - self.image_base
                for idx in range(min(scope_count, 64)):
                    rec_off = scope_base + 4 + idx * 16
                    begin_a, end_a, filter_rva, target_rva = struct.unpack("<IIII", emu.memory.read(rec_off, 16))
                    if begin_a <= fault_rva < end_a:
                        if filter_rva == 1:
                            decision = EXCEPTION_EXECUTE_HANDLER
                        elif filter_rva == 0:
                            decision = EXCEPTION_CONTINUE_SEARCH
                        else:
                            ptrs_addr = self._alloc_scratch(16)
                            emu.memory.write_u64(ptrs_addr, rec_addr)
                            emu.memory.write_u64(ptrs_addr + 8, ctx_addr)
                            emu.write_eflags(saved_eflags & ~0x100)
                            fres = emu.call(
                                self.image_base + filter_rva,
                                (ptrs_addr, establisher),
                                budget=ExecBudget(max_instructions=500_000, max_wall_seconds=5.0),
                            )
                            decision = fres.return_value & 0xFFFFFFFF if fres.reason == StopReason.RETURNED else 0
                        if decision == EXCEPTION_CONTINUE_EXECUTION:
                            new_regs, new_flags = self._read_context(emu, ctx_addr)
                            emu.load_regs(new_regs)
                            emu.write_eflags(new_flags)
                            self.dispatch_log.append(f"SEH filter({self.image_base + filter_rva:#x}) CONTINUE -> {new_regs['rip']:#x}")
                            self._scratch_ptr = saved_exc_ptr
                            return True
                        if decision == EXCEPTION_EXECUTE_HANDLER and target_rva != 0:
                            emu.load_regs(walk_regs)
                            emu.write_reg("rsp", establisher)
                            emu.write_reg("rax", exc.win_code)
                            emu.write_reg("rip", self.image_base + target_rva)
                            self.dispatch_log.append(f"SEH({self.image_base + handler_rva:#x}) EXECUTE -> {self.image_base + target_rva:#x}")
                            self._scratch_ptr = saved_exc_ptr
                            return True
            walk_regs = caller_regs
            if walk_regs["rip"] == emu.exit_addr:
                break

        emu.load_regs(saved_regs)
        emu.write_eflags(saved_eflags)
        self._scratch_ptr = saved_exc_ptr
        return False
