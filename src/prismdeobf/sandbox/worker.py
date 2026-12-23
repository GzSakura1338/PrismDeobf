from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Mapping, Optional, Sequence

from prismdeobf.api.sandbox import ResourceQuota


@dataclass(frozen=True, slots=True)
class WorkerResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    payload: Optional[dict[str, object]] = None
    pid: int = 0
    timed_out: bool = False
    isolation_details: dict[str, object] = field(default_factory=dict)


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


class _JOBOBJECT_BASIC_UI_RESTRICTIONS(ctypes.Structure):
    _fields_ = [("UIRestrictionsClass", ctypes.c_uint32)]


class _THREADENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ThreadID", ctypes.c_uint32),
        ("th32OwnerProcessID", ctypes.c_uint32),
        ("tpBasePri", ctypes.c_long),
        ("tpDeltaPri", ctypes.c_long),
        ("dwFlags", ctypes.c_uint32),
    ]


_JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_AFFINITY = 0x00000010
_JOB_OBJECT_LIMIT_PRIORITY_CLASS = 0x00000020
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
_JobObjectBasicUIRestrictions = 4
_JobObjectExtendedLimitInformation = 9
_JobObjectCpuRateControlInformation = 15
_JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x1
_JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x4
_JOB_OBJECT_UILIMIT_ALL = 0x000000FF

_CREATE_SUSPENDED = 0x00000004
_CREATE_NO_WINDOW = 0x08000000
_TH32CS_SNAPTHREAD = 0x00000004
_THREAD_SUSPEND_RESUME = 0x0002

if sys.platform == "win32":
    _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _K32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    _K32.CreateJobObjectW.restype = ctypes.c_void_p
    _K32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    _K32.SetInformationJobObject.restype = ctypes.c_int
    _K32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _K32.AssignProcessToJobObject.restype = ctypes.c_int
    _K32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _K32.TerminateJobObject.restype = ctypes.c_int
    _K32.CloseHandle.argtypes = [ctypes.c_void_p]
    _K32.CloseHandle.restype = ctypes.c_int
    _K32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    _K32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    _K32.Thread32First.argtypes = [ctypes.c_void_p, ctypes.POINTER(_THREADENTRY32)]
    _K32.Thread32First.restype = ctypes.c_int
    _K32.Thread32Next.argtypes = [ctypes.c_void_p, ctypes.POINTER(_THREADENTRY32)]
    _K32.Thread32Next.restype = ctypes.c_int
    _K32.OpenThread.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    _K32.OpenThread.restype = ctypes.c_void_p
    _K32.ResumeThread.argtypes = [ctypes.c_void_p]
    _K32.ResumeThread.restype = ctypes.c_uint32
else:
    _K32 = None


def _resume_process_threads(pid: int) -> int:
    assert _K32 is not None
    snap = _K32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return 0
    resumed = 0
    try:
        te = _THREADENTRY32()
        te.dwSize = ctypes.sizeof(te)
        if _K32.Thread32First(snap, ctypes.byref(te)):
            while True:
                if te.th32OwnerProcessID == pid:
                    ht = _K32.OpenThread(_THREAD_SUSPEND_RESUME, 0, te.th32ThreadID)
                    if ht:
                        try:
                            if _K32.ResumeThread(ht) != 0xFFFFFFFF:
                                resumed += 1
                        finally:
                            _K32.CloseHandle(ht)
                if not _K32.Thread32Next(snap, ctypes.byref(te)):
                    break
    finally:
        _K32.CloseHandle(snap)
    return resumed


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
        max_active_processes: int = 1,
        restrict_ui: bool = True,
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
        self.max_active_processes = max(1, int(max_active_processes))
        self.restrict_ui = bool(restrict_ui)

    def _build_env(self, workdir: str, env_overrides: Optional[Mapping[str, str]]) -> dict[str, str]:
        env: dict[str, str] = {
            "PATH": "",
            "TEMP": workdir,
            "TMP": workdir,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
        }
        if sys.platform == "win32":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        if env_overrides:
            env.update(env_overrides)
        return env

    def _run_cmd_args(
        self,
        cmd_args: Sequence[str],
        *,
        env_overrides: Optional[Mapping[str, str]] = None,
        python_exe: Optional[str] = None,
    ) -> WorkerResult:
        exe = python_exe or sys.executable
        with tempfile.TemporaryDirectory(prefix="prism_worker_") as workdir:
            env = self._build_env(workdir, env_overrides)
            if sys.platform == "win32":
                return self._run_win32_job(exe, cmd_args, env, workdir)
            return self._run_posix(exe, cmd_args, env, workdir)

    def run_python_code(
        self,
        code: str,
        *,
        env_overrides: Optional[Mapping[str, str]] = None,
        python_exe: Optional[str] = None,
    ) -> WorkerResult:
        if sys.platform != "win32":
            code = self._build_posix_preamble() + code
        return self._run_cmd_args(["-c", code], env_overrides=env_overrides, python_exe=python_exe)

    def run_module_job(
        self,
        spec_path: Path | str,
        result_path: Path | str,
        *,
        src_root: Path | str,
        env_overrides: Optional[Mapping[str, str]] = None,
        python_exe: Optional[str] = None,
    ) -> WorkerResult:
        sp = str(Path(spec_path).resolve())
        rp = str(Path(result_path).resolve())
        sr = str(Path(src_root).resolve())
        bootstrap = (
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {sr!r})\n"
            "from prismdeobf.sandbox.worker_entry import run_job_file\n"
            f"raise SystemExit(run_job_file(Path({sp!r}), Path({rp!r})))\n"
        )
        return self.run_python_code(bootstrap, env_overrides=env_overrides, python_exe=python_exe)

    def _run_win32_job(
        self,
        exe: str,
        cmd_args: Sequence[str],
        env: dict[str, str],
        workdir: str,
    ) -> WorkerResult:
        assert _K32 is not None
        job = _K32.CreateJobObjectW(None, None)
        if not job:
            raise RuntimeError(f"创建 Windows Job Object 失败，错误码={ctypes.get_last_error()}")

        mem_bytes = max(1, int(self.memory_limit_mb)) * 1024 * 1024
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        flags = (
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | _JOB_OBJECT_LIMIT_JOB_MEMORY
            | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | _JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
        )
        info.BasicLimitInformation.ActiveProcessLimit = self.max_active_processes
        info.ProcessMemoryLimit = mem_bytes
        info.JobMemoryLimit = mem_bytes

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
        details: dict[str, object] = {
            "backend": "win32_job_object",
            "suspended_assign": True,
            "memory_limit_mb": self.memory_limit_mb,
            "max_active_processes": self.max_active_processes,
            "ui_restricted": False,
            "cpu_rate_capped": False,
        }
        proc: Optional[subprocess.Popen[str]] = None
        try:
            if not _K32.SetInformationJobObject(
                job,
                _JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            ):
                raise RuntimeError(f"设置 JobObject 扩展限制失败，错误码={ctypes.get_last_error()}")

            if self.restrict_ui:
                ui = _JOBOBJECT_BASIC_UI_RESTRICTIONS(_JOB_OBJECT_UILIMIT_ALL)
                if not _K32.SetInformationJobObject(
                    job,
                    _JobObjectBasicUIRestrictions,
                    ctypes.byref(ui),
                    ctypes.sizeof(ui),
                ):
                    raise RuntimeError(f"设置 JobObject UI 限制失败，错误码={ctypes.get_last_error()}")
                details["ui_restricted"] = True

            if self.cpu_percent is not None and 0 < self.cpu_percent < 100:
                ci = _JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(
                    _JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | _JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP,
                    min(max(1, int(self.cpu_percent)), 100) * 100,
                )
                if not _K32.SetInformationJobObject(
                    job,
                    _JobObjectCpuRateControlInformation,
                    ctypes.byref(ci),
                    ctypes.sizeof(ci),
                ):
                    raise RuntimeError(f"设置 JobObject CPU 限流失败，错误码={ctypes.get_last_error()}")
                details["cpu_rate_capped"] = True

            proc = subprocess.Popen(
                [exe, "-I", "-B", *cmd_args],
                cwd=workdir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=_CREATE_SUSPENDED | _CREATE_NO_WINDOW,
                close_fds=True,
            )
            if not _K32.AssignProcessToJobObject(job, ctypes.c_void_p(int(proc._handle))):
                err_code = ctypes.get_last_error()
                proc.kill()
                proc.wait(timeout=5)
                raise RuntimeError(f"将挂起子进程绑定至 Job Object 失败，错误码={err_code}")

            resumed = _resume_process_threads(proc.pid)
            if resumed == 0:
                proc.kill()
                _K32.TerminateJobObject(job, 1)
                proc.wait(timeout=5)
                raise RuntimeError(f"未能恢复挂起子进程主线程: pid={proc.pid}")

            try:
                stdout, stderr = proc.communicate(timeout=self.timeout_seconds)
                payload = self._try_parse_json(stdout)
                return WorkerResult(
                    ok=proc.returncode == 0,
                    returncode=proc.returncode,
                    stdout=stdout,
                    stderr=stderr,
                    payload=payload,
                    pid=proc.pid,
                    timed_out=False,
                    isolation_details=details,
                )
            except subprocess.TimeoutExpired:
                _K32.TerminateJobObject(job, 1)
                proc.kill()
                stdout, stderr = proc.communicate(timeout=5)
                return WorkerResult(
                    ok=False,
                    returncode=-1,
                    stdout=stdout,
                    stderr=stderr + "\nWorker timeout",
                    pid=proc.pid,
                    timed_out=True,
                    isolation_details=details,
                )
        finally:
            if proc is not None and proc.poll() is None:
                _K32.TerminateJobObject(job, 1)
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            _K32.CloseHandle(job)

    def _build_posix_preamble(self) -> str:
        limit_bytes = max(1, int(self.memory_limit_mb)) * 1024 * 1024
        fsize_bytes = 256 * 1024 * 1024
        lines = [
            "import os, resource",
            "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))",
            f"resource.setrlimit(resource.RLIMIT_AS, ({limit_bytes}, {limit_bytes}))",
            "resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))",
            f"resource.setrlimit(resource.RLIMIT_FSIZE, ({fsize_bytes}, {fsize_bytes}))",
        ]
        if self.cpu_seconds is not None and self.cpu_seconds > 0:
            lim_s = max(1, int(self.cpu_seconds))
            lines.append(f"resource.setrlimit(resource.RLIMIT_CPU, ({lim_s}, {lim_s}))")
        if self.cpu_cores is not None and self.cpu_cores > 0:
            lines.append(
                f"if hasattr(os, 'sched_setaffinity'): os.sched_setaffinity(0, set(range(min({int(self.cpu_cores)}, os.cpu_count() or 1))))"
            )
        if self.low_priority:
            lines.append("os.nice(10)")
        if self.max_active_processes <= 1:
            lines.append(
                "if hasattr(resource, 'RLIMIT_NPROC'):\n"
                "    try: resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))\n"
                "    except OSError: pass"
            )
        return "\n".join(lines) + "\n"

    def _run_posix(
        self,
        exe: str,
        cmd_args: Sequence[str],
        env: dict[str, str],
        workdir: str,
    ) -> WorkerResult:
        details: dict[str, object] = {
            "backend": "posix_rlimit",
            "memory_limit_mb": self.memory_limit_mb,
            "max_active_processes": self.max_active_processes,
        }
        proc = subprocess.Popen(
            [exe, "-I", "-B", *cmd_args],
            cwd=workdir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            close_fds=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout_seconds)
            return WorkerResult(
                ok=proc.returncode == 0,
                returncode=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                payload=self._try_parse_json(stdout),
                pid=proc.pid,
                timed_out=False,
                isolation_details=details,
            )
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate(timeout=5)
            return WorkerResult(
                ok=False,
                returncode=-1,
                stdout=stdout,
                stderr=stderr + "\nWorker timeout",
                pid=proc.pid,
                timed_out=True,
                isolation_details=details,
            )

    @staticmethod
    def _try_parse_json(text: str) -> Optional[dict[str, object]]:
        for line in reversed(text.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    val = json.loads(s)
                    if isinstance(val, dict):
                        return val
                except (ValueError, TypeError):
                    return None
        return None
