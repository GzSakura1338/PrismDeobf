from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Optional, Sequence

from prismdeobf.api import (
    ContextKey,
    DiagnosticLevel,
    NativeSession,
    NativeTag,
    PassConfig,
    PassMetadata,
    PassResult,
    PipelinePhase,
    StopReason,
)
from prismdeobf.api.emu import ExecBudget
from prismdeobf.api.model import FunctionUnit


@dataclass(frozen=True)
class TmdUnpackReport:
    oep_va: int
    oep_rva: int
    entry_va: int
    instructions_run: int
    written_code_pages: tuple[int, ...] = field(default_factory=tuple)
    iat_map: dict[int, tuple[str, str]] = field(default_factory=dict)
    ring_tail: tuple[tuple[int, int], ...] = field(default_factory=tuple)
    hard_errors: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    snapshot_name: str = "tmd_oep"
    stop_reason: str = ""


TMD_UNPACK_KEY = ContextKey("tmd.unpack.report", TmdUnpackReport)


def scan_iat_map(
    session: NativeSession,
    *,
    packer_sections: Sequence[str] = (".themida", ".boot", ".vmp0", ".vmp1"),
    max_section_bytes: int = 0,
) -> dict[int, tuple[str, str]]:
    os_env = session.emulator.os_env
    if os_env is None or not hasattr(os_env, "stub_target_for_addr"):
        return {}
    packer_low = {s.lower() for s in packer_sections}
    result: dict[int, tuple[str, str]] = {}
    ptr_size = session.arch.ptr_bits // 8
    fmt = "Q" if ptr_size == 8 else "I"
    mem = session.emulator.memory
    lookup_stub = os_env.stub_target_for_addr  # type: ignore[attr-defined]
    chunk_max = 0x10000
    for sec in session.image.sections():
        if sec.name.strip().lower() in packer_low or not sec.readable:
            continue
        size = max(sec.vsize, sec.raw_size)
        if size <= 0:
            continue
        limit = min(size, max_section_bytes) if max_section_bytes > 0 else size
        cur = sec.va
        end = sec.va + limit
        while cur + ptr_size <= end:
            rem = end - cur
            chunk = mem.read_mapped_chunk(cur, chunk_max if rem > chunk_max else rem)
            if not chunk:
                cur = (cur + 0x1000) & ~0xFFF
                continue
            usable = (len(chunk) // ptr_size) * ptr_size
            if usable >= ptr_size:
                words = memoryview(chunk)[:usable].cast(fmt)
                for i, val in enumerate(words):
                    if not val:
                        continue
                    target = lookup_stub(val)
                    if target is not None:
                        result[cur + i * ptr_size] = target
            cur += max(len(chunk), ptr_size)
    return result


class TmdUnpackPass:
    def __init__(self, config: PassConfig) -> None:
        self._code_sections = tuple(str(s).lower() for s in config.get("code_sections", (".text",)))
        self._packer_sections = tuple(str(s).lower() for s in config.get("packer_sections", (".themida", ".boot", ".reloc", ".vmp0", ".vmp1")))
        self._call_dll_main = bool(config.get("call_dll_main", True))
        self._run_tls = bool(config.get("run_tls_callbacks", True))
        explicit_oep = config.get("oep_va")
        explicit_rva = config.get("oep_rva")
        self._explicit_oep_va: Optional[int] = int(str(explicit_oep), 0) if explicit_oep is not None else None
        self._explicit_oep_rva: Optional[int] = int(str(explicit_rva), 0) if explicit_rva is not None else None
        self._require_write = bool(config.get("require_write_before_exec", True))
        self._max_insns = int(config.get("max_instructions", 5_000_000))
        self._max_wall = float(config.get("max_wall_seconds", 60.0))
        default_slice = 20_000_000 if self._max_insns > 50_000_000 else 50_000
        self._slice_insns = int(config.get("slice_insns", default_slice))
        self._fast_write_latch = bool(config.get("fast_write_latch", False))
        self._skip_snapshot = bool(config.get("skip_snapshot", False))
        self._ring_size = int(config.get("ring_size", 240))
        self._trace_ring = bool(config.get("trace_ring", False))
        self._snapshot_name = str(config.get("snapshot_name", "tmd_oep"))
        self._stop_on_hard_error = bool(config.get("stop_on_hard_error", True))
        self._progress_log = bool(config.get("progress_log", False))

    def execute(self, session: NativeSession) -> PassResult:
        import time

        emu = session.emulator
        image = session.image
        os_env = emu.os_env
        if os_env is not None and hasattr(os_env, "stop_on_hard_error"):
            os_env.stop_on_hard_error = self._stop_on_hard_error  # type: ignore[attr-defined]

        code_ranges: list[tuple[int, int]] = []
        packer_ranges: list[tuple[int, int]] = []
        for sec in image.sections():
            span = (sec.va, sec.va + max(sec.vsize, sec.raw_size, 0x1000))
            low = sec.name.strip().lower()
            if low in self._code_sections:
                code_ranges.append(span)
            if low in self._packer_sections:
                packer_ranges.append(span)
        # 空白节名回退（如 Themida 抹除节名后取首个非壳且可执行节）
        if not code_ranges:
            for sec in image.sections():
                if sec.name.strip().lower() not in self._packer_sections and sec.executable:
                    code_ranges.append((sec.va, sec.va + max(sec.vsize, sec.raw_size, 0x1000)))
                    break
        if not code_ranges:
            for sec in image.sections():
                if sec.name.strip().lower() not in self._packer_sections:
                    code_ranges.append((sec.va, sec.va + max(sec.vsize, sec.raw_size, 0x1000)))
                    break

        target_oep = self._explicit_oep_va
        if target_oep is None and self._explicit_oep_rva is not None:
            target_oep = image.image_base + self._explicit_oep_rva

        def _in_ranges(addr: int, ranges: list[tuple[int, int]]) -> bool:
            return any(lo <= addr < hi for lo, hi in ranges)

        written_pages: set[int] = set()
        wrote_any = [False]
        write_hook_handles: list[int] = []
        ring: collections.deque[tuple[int, int]] = collections.deque(maxlen=max(self._ring_size, 1))
        hit_oep: list[int] = []
        prev_addr = [0]

        def _on_write(_e, addr: int, size: int, _val: int) -> None:
            if _in_ranges(addr, code_ranges):
                p0 = addr & ~0xFFF
                p1 = (addr + max(size, 1) - 1) & ~0xFFF
                cur = p0
                while cur <= p1:
                    written_pages.add(cur)
                    cur += 0x1000
                wrote_any[0] = True
                if self._fast_write_latch and write_hook_handles:
                    for wh in list(write_hook_handles):
                        try:
                            emu.remove_hook(wh)
                        except (KeyError, ValueError, RuntimeError):
                            pass
                    write_hook_handles.clear()

        def _on_code(e, addr: int, size: int) -> None:
            if self._trace_ring:
                ring.append((addr, size))
            if hit_oep:
                return
            if target_oep is not None:
                if addr == target_oep:
                    hit_oep.append(addr)
                    e.request_stop(StopReason.HIT_STOP_ADDR, "hit_tmd_oep")
                return
            if _in_ranges(addr, code_ranges):
                page_written = wrote_any[0] if self._fast_write_latch else ((addr & ~0xFFF) in written_pages)
                if not self._trace_ring:
                    if (not self._require_write) or page_written:
                        hit_oep.append(addr)
                        e.request_stop(StopReason.HIT_STOP_ADDR, "hit_tmd_oep")
                        return
                else:
                    came_from_packer = _in_ranges(prev_addr[0], packer_ranges)
                    if ((not self._require_write and came_from_packer) or (page_written and (came_from_packer or (prev_addr[0] != 0 and not _in_ranges(prev_addr[0], code_ranges))))):
                        hit_oep.append(addr)
                        e.request_stop(StopReason.HIT_STOP_ADDR, "hit_tmd_oep")
                        return
            prev_addr[0] = addr

        # 使用 Unicorn C 层精确地址区间过滤，壳在栈/堆/壳节内运行时零 Python 回调开销
        hooks: list[int] = []
        for lo, hi in code_ranges:
            wh = emu.add_mem_write_hook(_on_write, begin=lo, end=hi - 1)
            write_hook_handles.append(wh)
            hooks.append(wh)
        if target_oep is not None and not self._trace_ring:
            hooks.append(emu.add_code_hook(_on_code, begin=target_oep, end=target_oep))
        elif not self._trace_ring and code_ranges:
            for lo, hi in code_ranges:
                hooks.append(emu.add_code_hook(_on_code, begin=lo, end=hi - 1))
        else:
            hooks.append(emu.add_code_hook(_on_code))
        total_insns = 0
        stop_reason = ""
        t0 = time.monotonic()
        try:
            budget = ExecBudget(
                max_instructions=self._max_insns,
                max_wall_seconds=self._max_wall,
                slice_insns=self._slice_insns,
            )
            if self._run_tls:
                for cb in image.tls_callbacks():
                    if cb and emu.memory.is_mapped(cb, 1):
                        res = emu.call(cb, (image.image_base, 1, 0), budget=budget)
                        total_insns += res.instructions_run
                        if hit_oep:
                            stop_reason = res.reason.name
                            break
            if not hit_oep:
                entry = image.entry_point
                if self._progress_log:
                    print(f"[tmd.unpack] 开始脱壳: EP={entry:#x} base={image.image_base:#x} code_ranges={[(hex(a), hex(b)) for a, b in code_ranges]}", flush=True)
                if self._call_dll_main:
                    res = emu.call(entry, (image.image_base, 1, 0), budget=budget)
                else:
                    res = emu.run(entry, emu.exit_addr, budget=budget)
                total_insns += res.instructions_run
                stop_reason = res.reason.name
        finally:
            for hh in hooks:
                emu.remove_hook(hh)

        if hit_oep and os_env is not None and hasattr(os_env, "refresh_exception_table"):
            os_env.refresh_exception_table(emu)  # type: ignore[attr-defined]
        if hit_oep and hasattr(emu, "scan_xgetbv_in_range"):
            for lo, hi in code_ranges:
                emu.scan_xgetbv_in_range(lo, hi - lo)  # type: ignore[attr-defined]

        oep_va = hit_oep[0] if hit_oep else (target_oep or image.entry_point)
        oep_rva = oep_va - image.image_base
        elapsed = time.monotonic() - t0
        iat_map = scan_iat_map(session, packer_sections=self._packer_sections)
        hard_errors = tuple(getattr(os_env, "hard_errors", ())) if os_env is not None else ()
        if self._progress_log:
            print(f"[tmd.unpack] 结束: hit_oep={bool(hit_oep)} oep={oep_va:#x} (rva={oep_rva:#x}) insns={total_insns} elapsed={elapsed:.1f}s iat={len(iat_map)} stop={stop_reason} hard_errors={len(hard_errors)}", flush=True)

        if not self._skip_snapshot:
            session.save_snapshot(self._snapshot_name)
        report = TmdUnpackReport(
            oep_va=oep_va,
            oep_rva=oep_rva,
            entry_va=image.entry_point,
            instructions_run=total_insns,
            written_code_pages=tuple(sorted(written_pages)),
            iat_map=iat_map,
            ring_tail=tuple(ring),
            hard_errors=hard_errors,
            snapshot_name=self._snapshot_name,
            stop_reason=stop_reason,
        )
        session.put_ext(TMD_UNPACK_KEY, report)

        if hit_oep:
            fn = session.find_function(oep_va)
            if fn is None:
                fn = session.register_function(FunctionUnit(oep_va, f"oep_{oep_rva:x}", session.arch))
            fn.tags.add(NativeTag.OEP_CANDIDATE)
            session.audit.record("tmd_unpack", "tmd.unpack", f"命中 OEP {oep_va:#x} (rva={oep_rva:#x}), iat={len(iat_map)}", insns=total_insns)
            return PassResult.changed(
                1 + len(iat_map),
                f"Themida 脱壳完成: OEP={oep_va:#x}, 写入代码页={len(written_pages)}, IAT={len(iat_map)}",
                oep_va=oep_va,
                oep_rva=oep_rva,
                iat_count=len(iat_map),
            )

        if hard_errors:
            session.add_diagnostic(DiagnosticLevel.WARN, "tmd.unpack", f"脱壳中断于硬错误: {hard_errors[-1]}", oep_va)
            return PassResult.failed(f"脱壳中断于硬错误: {hard_errors[-1]}", hard_errors=list(hard_errors))

        session.add_diagnostic(DiagnosticLevel.WARN, "tmd.unpack", f"未触发 OEP 写后执行陷阱，停止原因={stop_reason}", oep_va)
        return PassResult.no_op(f"未捕获到新的 OEP（stop={stop_reason}，iat={len(iat_map)}）")


class TmdUnpackPassFactory:
    def metadata(self) -> PassMetadata:
        return PassMetadata(
            pass_id="tmd.unpack",
            phase=PipelinePhase.UNPACK,
            supports_fixed_point=False,
            description="Themida/TMD 写后执行 OEP 捕获、TLS/DllMain 驱动、环形日志与 IAT 槽位映射",
        )

    def create(self, config: PassConfig) -> TmdUnpackPass:
        return TmdUnpackPass(config)
