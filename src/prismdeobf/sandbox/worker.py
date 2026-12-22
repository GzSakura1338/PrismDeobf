from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
import subprocess
import sys
from typing import Mapping, Optional

from prismdeobf.api.sandbox import ResourceQuota

_K32 = ctypes.windll.kernel32 if sys.platform == "win32" else None


@dataclass(frozen=True, slots=True)
class WorkerResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    payload: Optional[dict[str, object]] = None


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("ControlFlags", ctypes.c_uint32),
        ("CpuRate", ctypes.c_uint32),
    ]


_JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_AFFINITY = 0x00000010
_JOB_OBJECT_LIMIT_PRIORITY_CLASS = 0x00000020
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
_JobObjectExtendedLimitInformation = 9
_JobObjectCpuRateControlInformation = 15
_JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x1
_JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x4


class IsolatedWorkerRunner:
    def __init__(
        self,
        *,
        memory_limit_mb: int = 1536,
        timeout_seconds: float = 120.0,
        quota: Optional[ResourceQuota] = None,
        cpu_percent: Optional[int] = None,
        cpu_cores: Optional[int] = None,
        cpu_seconds: Optional[float] = None,
        low_priority: bool = False,
    ) -> None:
        if quota is not None:
            self.memory_limit_mb = quota.max_process_memory_mb
            self.cpu_percent = quota.max_cpu_percent if cpu_percent is None else cpu_percent
            self.cpu_cores = quota.max_cpu_cores if cpu_cores is None else cpu_cores
            self.cpu_seconds = quota.max_cpu_seconds if cpu_seconds is None else cpu_seconds
            self.low_priority = quota.low_priority or low_priority
        else:
            self.memory_limit_mb = memory_limit_mb
            self.cpu_percent = cpu_percent
            self.cpu_cores = cpu_cores
            self.cpu_seconds = cpu_seconds
            self.low_priority = low_priority
        self.timeout_seconds = timeout_seconds

    def run_python_code(
        self,
        code: str,
        *,
        env_overrides: Optional[Mapping[str, str]] = None,
        python_exe: Optional[str] = None,
    ) -> WorkerResult:
        exe = python_exe or sys.executable
        env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"), "PATH": ""}
        if env_overrides:
            env.update(env_overrides)

        if sys.platform == "win32":
            return self._run_win32_job(exe, code, env)
        return self._run_posix(exe, code, env)

    def _run_win32_job(self, exe: str, code: str, env: dict[str, str]) -> WorkerResult:
        assert _K32 is not None
        job = _K32.CreateJobObjectW(None, None)
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        flags = (
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.ProcessMemoryLimit = self.memory_limit_mb * 1024 * 1024

        if self.cpu_seconds is not None and self.cpu_seconds > 0:
            flags |= _JOB_OBJECT_LIMIT_PROCESS_TIME
            info.BasicLimitInformation.PerProcessUserTimeLimit = int(self.cpu_seconds * 10_000_000)

        if self.cpu_cores is not None and self.cpu_cores > 0:
            total = os.cpu_count() or 1
            count = min(max(1, self.cpu_cores), total)
            flags |= _JOB_OBJECT_LIMIT_AFFINITY
            info.BasicLimitInformation.Affinity = (1 << count) - 1

        if self.low_priority:
            flags |= _JOB_OBJECT_LIMIT_PRIORITY_CLASS
            info.BasicLimitInformation.PriorityClass = _BELOW_NORMAL_PRIORITY_CLASS

        info.BasicLimitInformation.LimitFlags = flags
        if job:
            _K32.SetInformationJobObject(job, _JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info))
            if self.cpu_percent is not None and 0 < self.cpu_percent < 100:
                ci = _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(
                    _JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | _JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP,
                    min(max(1, int(self.cpu_percent)), 100) * 100,
                )
                _K32.SetInformationJobObject(job, _JobObjectCpuRateControlInformation, ctypes.byref(ci), ctypes.sizeof(ci))

        proc = subprocess.Popen(
            [exe, "-I", "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            if job:
                _K32.AssignProcessToJobObject(job, int(proc._handle))
            stdout, stderr = proc.communicate(timeout=self.timeout_seconds)
            payload = self._try_parse_json(stdout)
            return WorkerResult(proc.returncode == 0, proc.returncode, stdout, stderr, payload)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            return WorkerResult(False, -1, stdout, stderr + "\nWorker timeout")
        finally:
            if job:
                _K32.CloseHandle(job)

    def _run_posix(self, exe: str, code: str, env: dict[str, str]) -> WorkerResult:
        limit_bytes = self.memory_limit_mb * 1024 * 1024
        preamble = [
            "import os, resource",
            f"resource.setrlimit(resource.RLIMIT_AS, ({limit_bytes}, {limit_bytes}))",
        ]
        if self.cpu_seconds is not None and self.cpu_seconds > 0:
            lim_s = max(1, int(self.cpu_seconds))
            preamble.append(f"resource.setrlimit(resource.RLIMIT_CPU, ({lim_s}, {lim_s}))")
        if self.cpu_cores is not None and self.cpu_cores > 0:
            preamble.append(
                f"if hasattr(os, 'sched_setaffinity'): os.sched_setaffinity(0, set(range(min({int(self.cpu_cores)}, os.cpu_count() or 1))))"
            )
        if self.low_priority:
            preamble.append("os.nice(10)")
        wrapped = "\n".join(preamble) + "\n" + code
        try:
            res = subprocess.run(
                [exe, "-I", "-c", wrapped],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=env,
            )
            return WorkerResult(res.returncode == 0, res.returncode, res.stdout, res.stderr, self._try_parse_json(res.stdout))
        except subprocess.TimeoutExpired:
            return WorkerResult(False, -1, "", "Worker timeout")

    @staticmethod
    def _try_parse_json(text: str) -> Optional[dict[str, object]]:
        for line in reversed(text.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    val = json.loads(s)
                    if isinstance(val, dict):
                        return val
                except Exception:
                    return None
        return None
