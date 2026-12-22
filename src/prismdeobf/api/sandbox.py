from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Mapping, Optional, Protocol, Sequence


class SandboxEgressBlockedError(PermissionError):
    pass


class ResourceLimitExceededError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ResourceQuota:
    max_guest_memory_mb: int = 256
    max_process_memory_mb: int = 1536
    max_system_memory_pct: float = 95.0
    max_cpu_percent: int = 80
    max_cpu_cores: Optional[int] = None
    max_cpu_seconds: Optional[float] = None
    low_priority: bool = False


class NetPolicyMode(Enum):
    DROP_ALL = "drop_all"
    MOCK_ROUTER = "mock_router"
    RECORD_REPLAY = "record_replay"


class FsPolicyMode(Enum):
    STRICT_VIRTUAL = "strict_virtual"


class IsolationLevel(Enum):
    IN_PROCESS = "in_process"
    ISOLATED_WORKER = "isolated_worker"


@dataclass(frozen=True, slots=True)
class SandboxPersona:
    seed: int = 20250601
    hostname: str = "DESKTOP-7K4M9Q2"
    username: str = "PrismUser"
    os_build: str = "19045"
    machine_guid: str = "6b29fc40-ca47-1067-b31d-00dd010662da"
    volume_serial: int = 0x4A7C91E3
    mac_address: str = "00:1B:44:11:3A:B7"
    local_ip: str = "192.168.1.42"
    cpu_brand: str = "Intel(R) Core(TM) i7-4770 CPU @ 3.40GHz"
    processes: tuple[str, ...] = ("System", "smss.exe", "svchost.exe", "explorer.exe", "javaw.exe")
    base_epoch_seconds: int = 1748736000


@dataclass(frozen=True, slots=True)
class VfsMount:
    virtual_path: str
    host_path: Optional[Path] = None
    inline_bytes: Optional[bytes] = None
    read_only: bool = True


@dataclass(frozen=True, slots=True)
class SandboxPolicy:
    offline_strict: bool = True
    isolation: IsolationLevel = IsolationLevel.IN_PROCESS
    net_mode: NetPolicyMode = NetPolicyMode.MOCK_ROUTER
    fs_mode: FsPolicyMode = FsPolicyMode.STRICT_VIRTUAL
    platform: str = "windows"
    unmatched_http_status: int = 404
    time_warp_sleep: bool = True
    max_single_warp_ms: int = 3_600_000
    worker_memory_limit_mb: int = 1536
    worker_timeout_seconds: float = 120.0
    allowed_host_write_dirs: tuple[Path, ...] = ()
    allowed_subprocesses: tuple[str, ...] = ()
    ro_mounts: tuple[VfsMount, ...] = ()
    dns_hosts: Mapping[str, str] = field(default_factory=dict)
    replay_bundle_path: Optional[Path] = None
    synthetic_proc: bool = True
    persona: SandboxPersona = field(default_factory=SandboxPersona)
    resources: ResourceQuota = field(default_factory=ResourceQuota)


@dataclass(frozen=True, slots=True)
class NetRequest:
    layer: str
    protocol: str
    host: str
    port: int
    method: str = ""
    path: str = ""
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes = b""
    caller_rip: int = 0


@dataclass(frozen=True, slots=True)
class NetResponse:
    status_code: int = 200
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes = b""
    drop_error: Optional[str] = None


NetRouteHandler = Callable[[NetRequest, "SandboxService"], NetResponse]


@dataclass(frozen=True, slots=True)
class NetRouteRule:
    rule_id: str
    host_pattern: str = "*"
    path_pattern: str = "*"
    method: str = "*"
    port: Optional[int] = None
    handler: Optional[NetRouteHandler] = None
    static_response: Optional[NetResponse] = None


@dataclass(frozen=True, slots=True)
class SandboxEvent:
    timestamp_ns: int
    category: str
    source: str
    target: str
    detail: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SandboxSnapshot:
    name: str
    clock_ns: int
    clock_tsc: int
    vfs_write_layer: dict[str, Optional[bytes]]
    vreg_state: dict[tuple[str, str], tuple[int, bytes]]
    net_state: dict[str, object]
    open_handles: dict[int, dict[str, object]]
    net_dns_map: dict[str, str] = field(default_factory=dict)
    missing_reg_keys: tuple[tuple[str, str], ...] = ()
    warped_ms_total: int = 0


class VirtualNetPlane(Protocol):
    state: dict[str, object]

    def resolve_dns(self, host: str, *, source: str = "dns", caller_rip: int = 0) -> str: ...
    def host_for_ip(self, ip: str) -> Optional[str]: ...
    def add_route(self, rule: NetRouteRule) -> None: ...
    def handle_request(self, req: NetRequest) -> NetResponse: ...
    def captured_requests(self) -> Sequence[tuple[NetRequest, NetResponse]]: ...


class OverlayVfs(Protocol):
    def mount_readonly(self, virtual_path: str, data: bytes) -> None: ...
    def register_dynamic(self, virtual_path: str, provider: Callable[[], bytes]) -> None: ...
    def normalize_path(self, raw_path: str) -> str: ...
    def exists(self, raw_path: str) -> bool: ...
    def read_file(self, raw_path: str, *, source: str = "os") -> Optional[bytes]: ...
    def write_file(self, raw_path: str, data: bytes, *, source: str = "os") -> None: ...
    def delete_file(self, raw_path: str, *, source: str = "os") -> bool: ...
    def list_dir(self, raw_path: str) -> Sequence[str]: ...


class VirtualRegistry(Protocol):
    def query_value(self, key_path: str, value_name: str) -> Optional[tuple[int, bytes]]: ...
    def set_value(self, key_path: str, value_name: str, reg_type: int, data: bytes) -> None: ...
    def queried_missing_keys(self) -> Sequence[tuple[str, str]]: ...


class VirtualClock(Protocol):
    def now_epoch_ns(self) -> int: ...
    def now_tsc(self) -> int: ...
    def advance_insns(self, insn_count: int) -> None: ...
    def warp_ms(self, millis: int, *, source: str = "sleep") -> int: ...


class SandboxService(Protocol):
    policy: SandboxPolicy
    persona: SandboxPersona
    net: VirtualNetPlane
    vfs: OverlayVfs
    vreg: VirtualRegistry
    clock: VirtualClock

    def record_event(self, category: str, source: str, target: str, detail: str, **metadata: object) -> None: ...
    def events(self, category: Optional[str] = None) -> Sequence[SandboxEvent]: ...
    def save_state(self, name: str) -> SandboxSnapshot: ...
    def restore_state(self, snapshot: SandboxSnapshot) -> None: ...
