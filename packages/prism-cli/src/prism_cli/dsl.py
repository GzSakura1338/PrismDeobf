from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import yaml

from prism_analysis import AnalysisCacheImpl, KnownBitsDomain
from prism_api import FunctionUnit, GateReport, HostMode, PluginDescriptor
from prism_api.emitter import EmitArtifact
from prism_api.sandbox import (
    FsPolicyMode,
    IsolationLevel,
    NetPolicyMode,
    NetResponse,
    NetRouteRule,
    SandboxPersona,
    SandboxPolicy,
    VfsMount,
)
from prism_arch import Arm64ArchSpec, X86_32ArchSpec, X86_64ArchSpec
from prism_emu import UnicornCpuBackendFactory
from prism_emitters import (
    IdaGhidraSyncEmitter,
    JvmLiftBundleEmitter,
    PseudoCEmitter,
    ReplayVerifier,
    UnpackedBinaryEmitter,
    UnresolvedApiAuditGate,
)
from prism_engine import ElfBinaryImage, NativeSessionImpl, PeBinaryImage, PipelineConfig, PipelineReport, PipelineRunner, PluginRegistry, RawBinaryImage
from prism_engine.pipeline import PassInvocation
from prism_host import JarMetadataIndex, JniHostAbi
from prism_ir import IrTransactionManagerImpl, make_ir_pass_factories
from prism_lifters import AdaptiveLifterRouter, ConcolicDeriveLifter, RegWebUnrollLifter, SsaSymLifter, StackFrameJValueLifter
from prism_os import LinuxArm64OsEnv, LinuxX64OsEnv, Win32PeOsEnv, Win64PeOsEnv
from prism_sandbox import HostEgressGuard, OfflineSandboxServiceImpl, SandboxContainmentGate, make_persona


class _CoreBuiltinsPlugin:
    def descriptor(self) -> PluginDescriptor:
        return PluginDescriptor("prism.core", "1.0.0", ">=1.0,<2.0", "PrismDeobf 内置模拟、IR、提升器、发射器与门禁插件")

    def register(self, registrar) -> None:
        registrar.register_cpu_backend(UnicornCpuBackendFactory())
        registrar.register_os_env(Win64PeOsEnv(probe_host_ntdll=False))
        registrar.register_os_env(Win32PeOsEnv())
        registrar.register_os_env(LinuxX64OsEnv())
        registrar.register_os_env(LinuxArm64OsEnv())
        registrar.register_host_abi(JniHostAbi())
        registrar.register_abstract_domain(KnownBitsDomain())
        for fac in make_ir_pass_factories():
            registrar.register_ir_pass(fac)
        registrar.register_lifter(StackFrameJValueLifter())
        registrar.register_lifter(SsaSymLifter())
        registrar.register_lifter(RegWebUnrollLifter())
        registrar.register_lifter(ConcolicDeriveLifter())
        registrar.register_emitter(JvmLiftBundleEmitter())
        registrar.register_emitter(UnpackedBinaryEmitter())
        registrar.register_emitter(IdaGhidraSyncEmitter())
        registrar.register_emitter(PseudoCEmitter())
        registrar.register_verifier(ReplayVerifier())
        registrar.register_verifier(UnresolvedApiAuditGate())
        registrar.register_verifier(SandboxContainmentGate())


def build_default_registry(plugin_dirs: Sequence[Path | str] = ()) -> PluginRegistry:
    reg = PluginRegistry()
    reg.register_plugin(_CoreBuiltinsPlugin())
    reg.load_entry_points()
    for pdir in plugin_dirs:
        reg.load_from_directory(pdir)
    return reg


@dataclass(frozen=True)
class RunSummary:
    succeeded: bool
    pipeline_report: PipelineReport
    artifacts: tuple[EmitArtifact, ...] = field(default_factory=tuple)
    gate_reports: tuple[GateReport, ...] = field(default_factory=tuple)
    session: Optional[NativeSessionImpl] = None


def load_yaml_config(path: Path | str) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("YAML 配置文件根节点必须是映射对象")
    return data


class PrismPipelineBuilder:
    def __init__(self) -> None:
        self._binary_path: Optional[Path] = None
        self._raw_code: Optional[bytes] = None
        self._image_base = 0x180001000
        self._arch_name = "x86_64"
        self._arch_explicit = False
        self._os_env_id = "win64-pe"
        self._os_env_explicit = False
        self._host_abi_id: Optional[str] = "jni"
        self._companion_jar: Optional[Path] = None
        self._plugin_dirs: list[Path] = []
        self._unpack_passes: list[PassInvocation] = []
        self._native_passes: list[PassInvocation] = []
        self._ir_passes: list[PassInvocation] = []
        self._lift_order: list[str] = ["stackframe-jvalue", "ssa-sym", "regweb-unroll", "concolic-derive"]
        self._auto_score = True
        self._lift_config: dict[str, object] = {}
        self._emitters: list[str] = []
        self._gates: list[tuple[str, Mapping[str, object]]] = []
        self._out_dir: Optional[Path] = None
        self._functions_spec: list[tuple[str, int, Mapping[str, object]]] = []
        self._registry: Optional[PluginRegistry] = None
        self._sandbox_policy: Optional[SandboxPolicy] = None
        self._yaml_net_routes: list[NetRouteRule] = []
        self._offline_strict_override: Optional[bool] = None

    def input_binary(self, path: Path | str) -> PrismPipelineBuilder:
        self._binary_path = Path(path)
        return self

    def input_raw(self, code: bytes, *, image_base: int = 0x180001000) -> PrismPipelineBuilder:
        self._raw_code = code
        self._image_base = image_base
        return self

    def arch(self, name: str) -> PrismPipelineBuilder:
        self._arch_name = name
        self._arch_explicit = True
        return self

    def os_env(self, env_id: str) -> PrismPipelineBuilder:
        self._os_env_id = env_id
        self._os_env_explicit = True
        return self

    def host_abi(self, host_id: Optional[str]) -> PrismPipelineBuilder:
        self._host_abi_id = host_id
        return self

    def companion_jar(self, path: Path | str) -> PrismPipelineBuilder:
        self._companion_jar = Path(path)
        return self

    def plugin_dir(self, path: Path | str) -> PrismPipelineBuilder:
        self._plugin_dirs.append(Path(path))
        return self

    def registry(self, reg: PluginRegistry) -> PrismPipelineBuilder:
        self._registry = reg
        return self

    def sandbox(self, policy: SandboxPolicy) -> PrismPipelineBuilder:
        self._sandbox_policy = policy
        return self

    def offline_strict(self, enabled: bool = True) -> PrismPipelineBuilder:
        self._offline_strict_override = enabled
        return self

    def add_function(self, name: str, entry_addr: int, **metadata: object) -> PrismPipelineBuilder:
        self._functions_spec.append((name, entry_addr, metadata))
        return self

    def unpack_pass(self, pass_id: str, **cfg: Any) -> PrismPipelineBuilder:
        self._unpack_passes.append(PassInvocation(pass_id, cfg))
        return self

    def native_pass(self, pass_id: str, **cfg: Any) -> PrismPipelineBuilder:
        self._native_passes.append(PassInvocation(pass_id, cfg))
        return self

    def ir_pass(self, pass_id: str, **cfg: Any) -> PrismPipelineBuilder:
        self._ir_passes.append(PassInvocation(pass_id, cfg))
        return self

    def lift_order(self, strategies: Sequence[str], *, auto_score: bool = True, **cfg: object) -> PrismPipelineBuilder:
        self._lift_order = list(strategies)
        self._auto_score = auto_score
        self._lift_config = dict(cfg)
        return self

    def emit(self, emitter_id: str) -> PrismPipelineBuilder:
        self._emitters.append(emitter_id)
        return self

    def verify(self, gate_id: str, **cfg: object) -> PrismPipelineBuilder:
        self._gates.append((gate_id, cfg))
        return self

    def out_dir(self, path: Path | str) -> PrismPipelineBuilder:
        self._out_dir = Path(path)
        return self

    @classmethod
    def from_yaml(cls, path: Path | str) -> PrismPipelineBuilder:
        cfg = load_yaml_config(path)
        base = Path(path).resolve().parent
        b = cls()
        inp = cfg.get("input", {})
        if "binary" in inp:
            bp = Path(inp["binary"])
            b.input_binary(bp if bp.is_absolute() else base / bp)
        if "arch" in inp:
            b.arch(str(inp["arch"]))
        if "companion_jar" in inp:
            jp = Path(inp["companion_jar"])
            b.companion_jar(jp if jp.is_absolute() else base / jp)
        for fn in inp.get("functions", []):
            meta = dict(fn.get("metadata", {}))
            addr = int(str(fn["entry_addr"]), 0)
            b.add_function(str(fn["name"]), addr, **meta)

        rt = cfg.get("runtime", {})
        if "os_env" in rt:
            b.os_env(str(rt["os_env"]))
        if "host_abi" in rt:
            b.host_abi(rt["host_abi"])

        for pdir in cfg.get("plugins", {}).get("directories", []):
            pd = Path(pdir)
            b.plugin_dir(pd if pd.is_absolute() else base / pd)

        pipe = cfg.get("pipeline", {})
        for item in pipe.get("unpack", []):
            b.unpack_pass(item["id"], **item.get("config", {}))
        for item in pipe.get("native_deobf", {}).get("passes", []):
            b.native_pass(item["id"], **item.get("config", {}))
        lift = pipe.get("lift", {})
        if lift:
            b.lift_order(lift.get("order", b._lift_order), auto_score=lift.get("router", "adaptive") == "adaptive")
            for item in lift.get("ir_passes", []):
                b.ir_pass(item["id"], **item.get("config", {}))
        em = pipe.get("emit", {})
        if "out_dir" in em:
            od = Path(em["out_dir"])
            b.out_dir(od if od.is_absolute() else base / od)
        for t in em.get("targets", []):
            b.emit(t["id"])
        for g in pipe.get("verify", {}).get("gates", []):
            b.verify(g["id"], **g.get("config", {}))

        sb_cfg = cfg.get("sandbox")
        if isinstance(sb_cfg, dict):
            policy, routes = _parse_sandbox_yaml(sb_cfg, base, b._os_env_id)
            b.sandbox(policy)
            b._yaml_net_routes.extend(routes)
        return b

    def _effective_sandbox_policy(self) -> Optional[SandboxPolicy]:
        pol = self._sandbox_policy
        if pol is None and self._offline_strict_override is not None:
            pol = SandboxPolicy(offline_strict=self._offline_strict_override, platform=self._os_env_id)
        elif pol is not None and self._offline_strict_override is not None:
            pol = SandboxPolicy(
                offline_strict=self._offline_strict_override,
                isolation=pol.isolation,
                net_mode=pol.net_mode,
                fs_mode=pol.fs_mode,
                platform=pol.platform,
                unmatched_http_status=pol.unmatched_http_status,
                time_warp_sleep=pol.time_warp_sleep,
                max_single_warp_ms=pol.max_single_warp_ms,
                worker_memory_limit_mb=pol.worker_memory_limit_mb,
                worker_timeout_seconds=pol.worker_timeout_seconds,
                allowed_host_write_dirs=pol.allowed_host_write_dirs,
                allowed_subprocesses=pol.allowed_subprocesses,
                ro_mounts=pol.ro_mounts,
                dns_hosts=pol.dns_hosts,
                replay_bundle_path=pol.replay_bundle_path,
                synthetic_proc=pol.synthetic_proc,
                persona=pol.persona,
            )
        return pol

    def run(self) -> RunSummary:
        reg = self._registry if self._registry is not None else build_default_registry(self._plugin_dirs)

        arch_name = self._arch_name
        os_env_id = self._os_env_id
        if self._raw_code is not None:
            image = RawBinaryImage(self._raw_code, image_base=self._image_base, arch_kind=arch_name)
        elif self._binary_path is not None:
            raw_hdr = self._binary_path.read_bytes()[:4]
            if raw_hdr == b"\x7fELF":
                image = ElfBinaryImage.from_path(self._binary_path)
                if not self._arch_explicit:
                    arch_name = image.arch_kind
                if not self._os_env_explicit:
                    os_env_id = "linux-arm64" if image.arch_kind == "arm64" else "linux-x64"
            else:
                image = PeBinaryImage.from_path(self._binary_path)
                if not self._arch_explicit:
                    arch_name = image.arch_kind
                if not self._os_env_explicit:
                    os_env_id = "win32-pe" if image.format_name == "pe32" else "win64-pe"
        else:
            raise ValueError("必须指定 input_binary 或 input_raw")

        norm_arch = arch_name.lower()
        if norm_arch == "arm64":
            arch = Arm64ArchSpec()
        elif norm_arch in ("x86", "x86_32", "i386"):
            arch = X86_32ArchSpec()
        else:
            arch = X86_64ArchSpec()
        cpu = reg.cpu_backends["unicorn"].create()
        emu = cpu.create_emulator(arch)

        policy = self._effective_sandbox_policy()
        sandbox = OfflineSandboxServiceImpl(policy) if policy is not None else None
        if sandbox is not None:
            for rule in reg.net_routes:
                sandbox.net.add_route(rule)
            for rule in self._yaml_net_routes:
                sandbox.net.add_route(rule)

        def _execute() -> RunSummary:
            os_env = reg.os_envs[os_env_id]
            if sandbox is not None and hasattr(os_env, "attach_sandbox"):
                os_env.attach_sandbox(sandbox)
            os_env.initialize(emu, image)
            if self._host_abi_id is not None and self._host_abi_id in reg.host_abis:
                jar_idx = JarMetadataIndex.from_jar_path(self._companion_jar) if self._companion_jar is not None else None
                host = (
                    JniHostAbi(jar_index=jar_idx, sandbox=sandbox)
                    if self._host_abi_id == "jni"
                    else reg.host_abis[self._host_abi_id]
                )
                host.install(emu, HostMode.CONCRETE)

            session = NativeSessionImpl(image, emu, arch, AnalysisCacheImpl(), IrTransactionManagerImpl(), sandbox=sandbox)
            for fname, faddr, fmeta in self._functions_spec:
                fn = FunctionUnit(faddr, fname, arch, metadata=dict(fmeta))
                session.register_function(fn)
            if not self._functions_spec:
                for exp in image.exports():
                    session.register_function(FunctionUnit(exp.va, exp.name, arch))

            runner = PipelineRunner(reg)
            pre_report = runner.run(session, PipelineConfig(unpack=tuple(self._unpack_passes), native_deobf=tuple(self._native_passes)))
            if not pre_report.succeeded:
                return RunSummary(False, pre_report, session=session)

            session.save_snapshot("pre_lift")

            router = AdaptiveLifterRouter([reg.lifters[k] for k in self._lift_order if k in reg.lifters])
            lift_cfg = {"snapshot": "pre_lift", **self._lift_config}
            for fn in session.functions():
                router.lift_function(session, fn, order=self._lift_order, config=lift_cfg, auto_score=self._auto_score)

            ir_report = runner.run(session, PipelineConfig(ir_passes=tuple(self._ir_passes)))
            combined_report = PipelineReport(
                pre_report.succeeded and ir_report.succeeded,
                pre_report.phase_reports + ir_report.phase_reports,
            )

            gate_reports: list[GateReport] = []
            for gid, gcfg in self._gates:
                if gid in reg.verifiers:
                    merged_cfg = {"snapshot": "pre_lift", **gcfg}
                    gate_reports.append(reg.verifiers[gid].evaluate(session, merged_cfg))

            artifacts: list[EmitArtifact] = []
            if self._out_dir is not None:
                for eid in self._emitters:
                    if eid in reg.emitters:
                        artifacts.append(reg.emitters[eid].emit(session, session.functions(), self._out_dir))

            all_ok = combined_report.succeeded and all(g.status.value != "FAIL" for g in gate_reports)
            return RunSummary(all_ok, combined_report, tuple(artifacts), tuple(gate_reports), session)

        if sandbox is not None and sandbox.policy.offline_strict:
            allowed_dirs = list(sandbox.policy.allowed_host_write_dirs)
            if self._out_dir is not None:
                allowed_dirs.append(self._out_dir)
            with HostEgressGuard(
                offline_strict=True,
                allowed_write_dirs=tuple(allowed_dirs),
                allowed_subprocesses=sandbox.policy.allowed_subprocesses,
                on_block=lambda ev, det: sandbox.record_event("egress_blocked", "guard", ev, det),
            ):
                return _execute()
        return _execute()


def _parse_sandbox_yaml(sb_cfg: Mapping[str, Any], base_dir: Path, os_env_id: str) -> tuple[SandboxPolicy, list[NetRouteRule]]:
    net_cfg = sb_cfg.get("net") or {}
    vfs_cfg = sb_cfg.get("vfs") or {}
    clock_cfg = sb_cfg.get("clock") or {}
    persona_cfg = sb_cfg.get("persona") or {}

    persona: SandboxPersona
    if isinstance(persona_cfg, dict) and persona_cfg:
        seed = int(persona_cfg.get("seed", 20250601))
        base_persona = make_persona(seed)
        overrides: dict[str, Any] = {}
        for fld in ("hostname", "username", "os_build", "machine_guid", "volume_serial", "mac_address", "local_ip", "cpu_brand", "base_epoch_seconds"):
            if fld in persona_cfg:
                overrides[fld] = persona_cfg[fld]
        if "processes" in persona_cfg:
            overrides["processes"] = tuple(str(p) for p in persona_cfg["processes"])
        persona = replace(base_persona, **overrides)
    else:
        persona = make_persona()

    ro_mounts: list[VfsMount] = []
    for item in vfs_cfg.get("ro_mounts", []):
        vpath = str(item["virtual_path"])
        hpath = None
        if "host_path" in item:
            hp = Path(str(item["host_path"]))
            hpath = hp if hp.is_absolute() else base_dir / hp
        inline = item.get("inline_text")
        inline_bytes = str(inline).encode("utf-8") if inline is not None else None
        ro_mounts.append(VfsMount(virtual_path=vpath, host_path=hpath, inline_bytes=inline_bytes, read_only=True))

    routes: list[NetRouteRule] = []
    for idx, r in enumerate(net_cfg.get("routes", [])):
        body_raw = r.get("body", "")
        body_bytes = body_raw.encode("utf-8") if isinstance(body_raw, str) else bytes(body_raw)
        resp = NetResponse(
            status_code=int(r.get("status_code", 200)),
            headers={str(k): str(v) for k, v in (r.get("headers") or {}).items()},
            body=body_bytes,
        )
        routes.append(
            NetRouteRule(
                rule_id=str(r.get("id", f"yaml_route_{idx}")),
                host_pattern=str(r.get("host", "*")),
                path_pattern=str(r.get("path", "*")),
                method=str(r.get("method", "*")),
                port=int(r["port"]) if "port" in r and r["port"] is not None else None,
                static_response=resp,
            )
        )

    replay_path = None
    if net_cfg.get("replay_bundle_path"):
        rp = Path(str(net_cfg["replay_bundle_path"]))
        replay_path = rp if rp.is_absolute() else base_dir / rp

    allowed_dirs = tuple(
        (Path(str(d)) if Path(str(d)).is_absolute() else base_dir / str(d))
        for d in sb_cfg.get("allowed_host_write_dirs", [])
    )
    policy = SandboxPolicy(
        offline_strict=bool(sb_cfg.get("offline_strict", True)),
        isolation=IsolationLevel(str(sb_cfg.get("isolation", "in_process"))),
        net_mode=NetPolicyMode(str(net_cfg.get("mode", "mock_router"))),
        fs_mode=FsPolicyMode(str(vfs_cfg.get("mode", "strict_virtual"))),
        platform=str(sb_cfg.get("platform", os_env_id)),
        unmatched_http_status=int(net_cfg.get("unmatched_http_status", 404)),
        time_warp_sleep=bool(clock_cfg.get("time_warp_sleep", True)),
        max_single_warp_ms=int(clock_cfg.get("max_single_warp_ms", 3_600_000)),
        allowed_host_write_dirs=allowed_dirs,
        allowed_subprocesses=tuple(str(s) for s in sb_cfg.get("allowed_subprocesses", ())),
        ro_mounts=tuple(ro_mounts),
        dns_hosts={str(k): str(v) for k, v in (net_cfg.get("dns_hosts") or {}).items()},
        replay_bundle_path=replay_path,
        synthetic_proc=bool(vfs_cfg.get("synthetic_proc", True)),
        persona=persona,
    )
    return policy, routes
