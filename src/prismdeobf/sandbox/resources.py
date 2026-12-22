from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import sys
import time
from typing import Callable, Optional

from prismdeobf.api.sandbox import ResourceQuota

_K32 = ctypes.windll.kernel32 if sys.platform == "win32" else None
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
_NORMAL_PRIORITY_CLASS = 0x00000020

if _K32 is not None:
    _K32.GetCurrentProcess.restype = ctypes.c_void_p
    _K32.GetPriorityClass.argtypes = [ctypes.c_void_p]
    _K32.GetPriorityClass.restype = ctypes.c_uint32
    _K32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _K32.SetPriorityClass.restype = ctypes.c_int
    _K32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    _K32.GetProcessAffinityMask.restype = ctypes.c_int
    _K32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _K32.SetProcessAffinityMask.restype = ctypes.c_int
    _HPROC: Optional[ctypes.c_void_p] = ctypes.c_void_p(_K32.GetCurrentProcess())
else:
    _HPROC = None


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    process_rss_bytes: int
    process_private_bytes: int
    system_memory_pct: float
    system_total_bytes: int
    system_avail_bytes: int
    cpu_seconds: float


def sample_host_resources() -> ResourceSnapshot:
    cpu_sec = time.process_time()
    if _K32 is not None and _HPROC is not None:
        hproc = _HPROC
        pmc = _PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(pmc)
        rss = 0
        priv = 0
        if _K32.K32GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
            rss = int(pmc.WorkingSetSize)
            priv = int(pmc.PrivateUsage)
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        sys_pct = 0.0
        total_phys = 0
        avail_phys = 0
        if _K32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            sys_pct = float(ms.dwMemoryLoad)
            total_phys = int(ms.ullTotalPhys)
            avail_phys = int(ms.ullAvailPhys)
        return ResourceSnapshot(rss, priv, sys_pct, total_phys, avail_phys, cpu_sec)

    rss = 0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    total_phys = 0
    avail_phys = 0
    sys_pct = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total_phys = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail_phys = int(line.split()[1]) * 1024
        if total_phys > 0:
            sys_pct = (total_phys - avail_phys) * 100.0 / total_phys
    except OSError:
        pass
    return ResourceSnapshot(rss, rss, sys_pct, total_phys, avail_phys, cpu_sec)


class ResourceLimiter:
    def __init__(
        self,
        quota: Optional[ResourceQuota] = None,
        *,
        on_event: Optional[Callable[[str, str, str, str], None]] = None,
    ) -> None:
        self.quota = quota or ResourceQuota()
        self._on_event = on_event
        self.peak_guest_bytes = 0
        self.peak_process_bytes = 0
        self.peak_system_memory_pct = 0.0
        self.cpu_seconds_used = 0.0
        self.throttle_count = 0
        self.throttled_seconds = 0.0
        self.limit_hits: list[str] = []
        self._orig_priority: Optional[int] = None
        self._orig_win_affinity: Optional[int] = None
        self._orig_posix_affinity: Optional[set[int]] = None
        self._active_affinity_applied = False
        self._active_priority_applied = False
        self._last_sample_time = 0.0
        self._sample_interval_s = 0.05

    def _emit(self, target: str, detail: str) -> None:
        self.limit_hits.append(f"{target}: {detail}")
        if self._on_event is not None:
            self._on_event("resource_limit", "resources", target, detail)

    def __enter__(self) -> ResourceLimiter:
        if _K32 is not None:
            hproc = ctypes.c_void_p(_K32.GetCurrentProcess())
            if self.quota.low_priority:
                orig_p = int(_K32.GetPriorityClass(hproc))
                if orig_p:
                    self._orig_priority = orig_p
                    if _K32.SetPriorityClass(hproc, _BELOW_NORMAL_PRIORITY_CLASS):
                        self._active_priority_applied = True
            if self.quota.max_cpu_cores is not None and self.quota.max_cpu_cores > 0:
                proc_mask = ctypes.c_size_t(0)
                sys_mask = ctypes.c_size_t(0)
                if _K32.GetProcessAffinityMask(hproc, ctypes.byref(proc_mask), ctypes.byref(sys_mask)):
                    orig_m = int(proc_mask.value)
                    available = [bit for bit in range(ctypes.sizeof(ctypes.c_size_t) * 8) if (sys_mask.value >> bit) & 1]
                    chosen = available[: max(1, self.quota.max_cpu_cores)]
                    target_mask = 0
                    for bit in chosen:
                        target_mask |= 1 << bit
                    if target_mask and target_mask != orig_m:
                        self._orig_win_affinity = orig_m
                        if _K32.SetProcessAffinityMask(hproc, target_mask):
                            self._active_affinity_applied = True
        else:
            if self.quota.max_cpu_cores is not None and self.quota.max_cpu_cores > 0 and hasattr(os, "sched_getaffinity"):
                try:
                    orig_aff = set(os.sched_getaffinity(0))
                    chosen = sorted(orig_aff)[: max(1, self.quota.max_cpu_cores)]
                    if chosen and set(chosen) != orig_aff:
                        self._orig_posix_affinity = orig_aff
                        os.sched_setaffinity(0, set(chosen))
                        self._active_affinity_applied = True
                except OSError:
                    pass
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        if _K32 is not None:
            hproc = ctypes.c_void_p(_K32.GetCurrentProcess())
            if self._active_affinity_applied and self._orig_win_affinity is not None:
                _K32.SetProcessAffinityMask(hproc, self._orig_win_affinity)
            if self._active_priority_applied and self._orig_priority is not None:
                _K32.SetPriorityClass(hproc, self._orig_priority)
        else:
            if self._active_affinity_applied and self._orig_posix_affinity is not None and hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(0, self._orig_posix_affinity)
                except OSError:
                    pass
        self._active_affinity_applied = False
        self._active_priority_applied = False
        self._orig_win_affinity = None
        self._orig_posix_affinity = None
        self._orig_priority = None

    def check_memory(
        self,
        guest_mapped_bytes: int = 0,
        *,
        max_guest_memory_mb: Optional[int] = None,
        max_process_memory_mb: Optional[int] = None,
        max_system_memory_pct: Optional[float] = None,
    ) -> Optional[str]:
        if guest_mapped_bytes > self.peak_guest_bytes:
            self.peak_guest_bytes = guest_mapped_bytes
        g_lim = self.quota.max_guest_memory_mb if max_guest_memory_mb is None else max_guest_memory_mb
        if g_lim is not None and g_lim > 0 and guest_mapped_bytes > g_lim * 1024 * 1024:
            msg = f"Guest 内存映射超限: {guest_mapped_bytes / 1048576:.1f} MB > {g_lim} MB"
            self._emit("guest_memory", msg)
            return msg

        p_lim = self.quota.max_process_memory_mb if max_process_memory_mb is None else max_process_memory_mb
        s_lim = self.quota.max_system_memory_pct if max_system_memory_pct is None else max_system_memory_pct
        need_process_check = p_lim is not None and p_lim > 0
        need_system_check = s_lim is not None and s_lim > 0
        if not need_process_check and not need_system_check:
            return None

        now = time.monotonic()
        if self._last_sample_time > 0.0 and (now - self._last_sample_time) < self._sample_interval_s:
            return None
        self._last_sample_time = now

        snap = sample_host_resources()
        if snap.process_rss_bytes > self.peak_process_bytes:
            self.peak_process_bytes = snap.process_rss_bytes
        if snap.system_memory_pct > self.peak_system_memory_pct:
            self.peak_system_memory_pct = snap.system_memory_pct

        if need_process_check and snap.process_rss_bytes > p_lim * 1024 * 1024:
            msg = f"进程 RSS 内存超限: {snap.process_rss_bytes / 1048576:.1f} MB > {p_lim} MB"
            self._emit("process_memory", msg)
            return msg

        if need_system_check and snap.system_memory_pct > s_lim:
            msg = f"宿主机物理内存占用超限: {snap.system_memory_pct:.1f}% > {s_lim:.1f}%"
            self._emit("system_memory", msg)
            return msg
        return None

    def throttle_and_check_cpu(
        self,
        slice_cpu_delta: float,
        slice_wall_delta: float,
        *,
        remaining_wall: Optional[float] = None,
        max_cpu_seconds: Optional[float] = None,
        max_cpu_percent: Optional[int] = None,
    ) -> Optional[str]:
        if slice_cpu_delta > 0:
            self.cpu_seconds_used += slice_cpu_delta

        sec_lim = self.quota.max_cpu_seconds if max_cpu_seconds is None else max_cpu_seconds
        if sec_lim is not None and sec_lim > 0 and self.cpu_seconds_used >= sec_lim:
            msg = f"CPU 时间超限: {self.cpu_seconds_used:.3f}s >= {sec_lim:.3f}s"
            self._emit("cpu_seconds", msg)
            return msg

        pct_lim = self.quota.max_cpu_percent if max_cpu_percent is None else max_cpu_percent
        if pct_lim is not None and 0 < pct_lim < 100 and slice_cpu_delta >= 0.002:
            target = pct_lim / 100.0
            ideal_wall = slice_cpu_delta / target
            sleep_s = ideal_wall - max(slice_wall_delta, 0.0)
            if sleep_s > 0.001:
                sleep_s = min(sleep_s, 0.2)
                if remaining_wall is not None:
                    sleep_s = min(sleep_s, max(remaining_wall, 0.0))
                if sleep_s > 0:
                    time.sleep(sleep_s)
                    self.throttle_count += 1
                    self.throttled_seconds += sleep_s
        return None

    def metrics(self) -> dict[str, object]:
        return {
            "peak_guest_memory_mb": round(self.peak_guest_bytes / 1048576.0, 2),
            "peak_process_memory_mb": round(self.peak_process_bytes / 1048576.0, 2),
            "peak_system_memory_pct": round(self.peak_system_memory_pct, 1),
            "cpu_seconds_used": round(self.cpu_seconds_used, 4),
            "throttle_count": self.throttle_count,
            "throttled_seconds": round(self.throttled_seconds, 4),
            "limit_hits": len(self.limit_hits),
            "max_guest_memory_mb": self.quota.max_guest_memory_mb,
            "max_process_memory_mb": self.quota.max_process_memory_mb,
            "max_system_memory_pct": self.quota.max_system_memory_pct,
            "max_cpu_percent": self.quota.max_cpu_percent,
            "max_cpu_cores": self.quota.max_cpu_cores,
            "max_cpu_seconds": self.quota.max_cpu_seconds,
            "low_priority": self.quota.low_priority,
        }
