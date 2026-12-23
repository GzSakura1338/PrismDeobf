from __future__ import annotations

from .clock import VirtualClockImpl
from .gate import SandboxContainmentGate
from .guard import HostEgressGuard
from .net import VirtualNetPlaneImpl, VirtualSocket
from .persona import make_persona
from .resources import ResourceLimiter, ResourceSnapshot, sample_host_resources
from .service import OfflineSandboxServiceImpl
from .vfs import OverlayVfsImpl, VirtualFileHandle
from .vreg import REG_DWORD, REG_SZ, VirtualEnvImpl, VirtualRegistryImpl
from .worker import IsolatedWorkerRunner, WorkerResult
from .worker_entry import deserialize_run_summary, run_job_file, serialize_pipeline_spec

__all__ = [
    "HostEgressGuard",
    "IsolatedWorkerRunner",
    "OfflineSandboxServiceImpl",
    "OverlayVfsImpl",
    "REG_DWORD",
    "REG_SZ",
    "ResourceLimiter",
    "ResourceSnapshot",
    "SandboxContainmentGate",
    "VirtualClockImpl",
    "VirtualEnvImpl",
    "VirtualFileHandle",
    "VirtualNetPlaneImpl",
    "VirtualRegistryImpl",
    "VirtualSocket",
    "WorkerResult",
    "deserialize_run_summary",
    "make_persona",
    "run_job_file",
    "sample_host_resources",
    "serialize_pipeline_spec",
]
