from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
import subprocess
import sys
from typing import Mapping, Optional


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


_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JobObjectExtendedLimitInformation = 9


class IsolatedWorkerRunner:
    def __init__(self, *, memory_limit_mb: int = 1536, timeout_seconds: float = 120.0) -> None:
        self.memory_limit_mb = memory_limit_mb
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
        k32 = ctypes.windll.kernel32
        job = k32.CreateJobObjectW(None, None)
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.ProcessMemoryLimit = self.memory_limit_mb * 1024 * 1024
        k32.SetInformationJobObject(job, _JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info))

        proc = subprocess.Popen(
            [exe, "-I", "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            if job:
                k32.AssignProcessToJobObject(job, int(proc._handle))
            stdout, stderr = proc.communicate(timeout=self.timeout_seconds)
            payload = self._try_parse_json(stdout)
            return WorkerResult(proc.returncode == 0, proc.returncode, stdout, stderr, payload)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            return WorkerResult(False, -1, stdout, stderr + "\nWorker timeout")
        finally:
            if job:
                k32.CloseHandle(job)

    def _run_posix(self, exe: str, code: str, env: dict[str, str]) -> WorkerResult:
        limit_bytes = self.memory_limit_mb * 1024 * 1024
        wrapped = (
            f"import resource; resource.setrlimit(resource.RLIMIT_AS, ({limit_bytes}, {limit_bytes}))\n"
            + code
        )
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
