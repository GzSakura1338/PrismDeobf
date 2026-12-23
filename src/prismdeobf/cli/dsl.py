from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
import tempfile
from typing import Any, Mapping, Optional, Sequence
import zipfile

from prismdeobf.analysis import AnalysisCacheImpl, KnownBitsDomain
from prismdeobf.api import FunctionUnit, GateReport, GateStatus, HostMode, PluginDescriptor
from prismdeobf.api.spi import EmitArtifact
from prismdeobf.api.sandbox import (
    FsPolicyMode,
    IsolationLevel,
    NetPolicyMode,
    NetResponse,
    NetRouteRule,
    ResourceQuota,
    SandboxPersona,
    SandboxPolicy,
    VfsMount,
)
from prismdeobf.arch import Arm64ArchSpec, X86_32ArchSpec, X86_64ArchSpec
from prismdeobf.runtime import UnicornCpuBackendFactory
from prismdeobf.emitters import (
    IdaGhidraSyncEmitter,
    JvmLiftBundleEmitter,
    PseudoCEmitter,
    ReplayVerifier,
    UnpackedBinaryEmitter,
    UnresolvedApiAuditGate,
    patch_native_obf_jar,
)
from prismdeobf.engine import ElfBinaryImage, NativeSessionImpl, PeBinaryImage, PipelineConfig, PipelineReport, PipelineRunner, PluginRegistry, RawBinaryImage
from prismdeobf.engine.pipeline import PassInvocation
from prismdeobf.runtime import JarMetadataIndex, JniHostAbi
from prismdeobf.ir import IrTransactionManagerImpl, make_ir_pass_factories
from prismdeobf.lifters import AdaptiveLifterRouter, ConcolicDeriveLifter, RegWebUnrollLifter, SsaSymLifter, StackFrameJValueLifter
from prismdeobf.runtime.os import LinuxArm64OsEnv, LinuxX64OsEnv, Win32PeOsEnv, Win64PeOsEnv
from prismdeobf.sandbox import (
    HostEgressGuard,
    IsolatedWorkerRunner,
    OfflineSandboxServiceImpl,
    ResourceLimiter,
    SandboxContainmentGate,
    WorkerResult,
    deserialize_run_summary,
    make_persona,
    serialize_pipeline_spec,
)
from prismdeobf.sekai import SekaiVmpPlugin
from prismdeobf.tmd import TmdNativeObfPlugin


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
    reg.register_plugin(TmdNativeObfPlugin())
    reg.register_plugin(SekaiVmpPlugin())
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
    worker_result: Optional[WorkerResult] = None
    function_summaries: tuple[dict[str, object], ...] = field(default_factory=tuple)


def _collect_function_summaries(session: NativeSessionImpl) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "name": fn.name,
            "entryAddr": f"{fn.entry_addr:#x}",
            "lifted": fn.ir_module is not None,
            "strategy": fn.lifted_strategy,
            "confidence": round(fn.confidence, 4),
            "selfCheckPassed": fn.self_check_passed,
            "selfCheckFailed": fn.self_check_failed,
            "goldenTraces": len(fn.golden_traces),
        }
        for fn in session.functions()
    )


def load_config(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        import yaml

        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("配置文件根节点必须是映射对象")
    return data


def load_yaml_config(path: Path | str) -> dict[str, Any]:
    return load_config(path)


class PrismPipelineBuilder:
    def __init__(self) -> None:
        self._binary_path: Optional[Path] = None
        self._raw_code: Optional[bytes] = None
        self._jar_resource: Optional[tuple[Path, str, int, int]] = None
        self._image_base = 0x180001000
        self._arch_name = "x86_64"
        self._arch_explicit = False
        self._os_env_id = "win64-pe"
        self._os_env_explicit = False
        self._runtime_options: dict[str, Any] = {}
        self._host_abi_id: Optional[str] = "jni"
        self._companion_jar: Optional[Path] = None
        self._plugin_dirs: list[Path] = []
        self._unpack_passes: list[PassInvocation] = []
        self._native_passes: list[PassInvocation] = []
        self._ir_passes: list[PassInvocation] = []
        self._lift_order: list[str] = ["tmd-jvalue-stackify", "stackframe-jvalue", "ssa-sym", "regweb-unroll", "concolic-derive"]
        self._auto_score = True
        self._lift_config: dict[str, object] = {}
        self._emitters: list[str] = []
        self._gates: list[tuple[str, Mapping[str, object]]] = []
        self._out_dir: Optional[Path] = None
        self._functions_spec: list[tuple[str, int, Mapping[str, object]]] = []
        self._registry: Optional[PluginRegistry] = None
        self._sandbox_policy: Optional[SandboxPolicy] = None
        self._resource_quota: Optional[ResourceQuota] = None
        self._yaml_net_routes: list[NetRouteRule] = []
        self._offline_strict_override: Optional[bool] = None
        self._isolation_override: Optional[IsolationLevel] = None
        self._worker_timeout_override: Optional[float] = None
        self._patch_jar_cfg: Optional[dict[str, Any]] = None

    def input_binary(self, path: Path | str) -> PrismPipelineBuilder:
        self._binary_path = Path(path)
        return self

    def input_raw(self, code: bytes, *, image_base: int = 0x180001000) -> PrismPipelineBuilder:
        self._raw_code = code
        self._image_base = image_base
        return self

    def input_jar_resource(
        self,
        jar_path: Path | str,
        resource: str,
        *,
        xor_prefix_bytes: int = 0,
        xor_key: int = 0,
    ) -> PrismPipelineBuilder:
        self._jar_resource = (Path(jar_path), resource, int(xor_prefix_bytes), int(xor_key) & 0xFF)
        return self

    def runtime_options(self, **opts: Any) -> PrismPipelineBuilder:
        self._runtime_options.update(opts)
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

    def isolation(self, level: IsolationLevel | str) -> PrismPipelineBuilder:
        self._isolation_override = level if isinstance(level, IsolationLevel) else IsolationLevel(str(level))
        return self

    def worker_timeout(self, seconds: float) -> PrismPipelineBuilder:
        self._worker_timeout_override = float(seconds)
        return self

    def resource_limits(self, quota: ResourceQuota) -> PrismPipelineBuilder:
        self._resource_quota = quota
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
        return cls.from_config(path)

    @classmethod
    def from_config(cls, path: Path | str) -> PrismPipelineBuilder:
        cfg = load_config(path)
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
        if "jar_resource" in inp:
            src_jar = b._companion_jar or (Path(inp["binary"]) if "binary" in inp else None)
            if src_jar is None:
                raise ValueError("使用 input.jar_resource 时必须提供 companion_jar 或 binary")
            b.input_jar_resource(
                src_jar,
                str(inp["jar_resource"]),
                xor_prefix_bytes=int(inp.get("xor_prefix_bytes", 0)),
                xor_key=int(str(inp.get("xor_key", 0)), 0),
            )
        for fn in inp.get("functions", []):
            meta = dict(fn.get("metadata", {}))
            addr = int(str(fn["entry_addr"]), 0)
            b.add_function(str(fn["name"]), addr, **meta)

        rt = cfg.get("runtime", {})
        if "os_env" in rt:
            b.os_env(str(rt["os_env"]))
        if "host_abi" in rt:
            b.host_abi(rt["host_abi"])
        rt_opts: dict[str, Any] = {}
        for k in ("export_manifest", "keep_rwx_on_protect", "heap_size_mb", "probe_host_ntdll", "system32_dir", "stop_on_hard_error"):
            if k in rt and rt[k] is not None:
                val = rt[k]
                if k == "export_manifest":
                    mp = Path(str(val))
                    val = str(mp if mp.is_absolute() else base / mp)
                rt_opts[k] = val
        if rt_opts:
            b.runtime_options(**rt_opts)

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
        pj = em.get("patch_jar")
        if isinstance(pj, dict):
            b._patch_jar_cfg = dict(pj)

        sb_cfg = cfg.get("sandbox")
        if isinstance(sb_cfg, dict):
            policy, routes = _parse_sandbox_yaml(sb_cfg, base, b._os_env_id)
            b.sandbox(policy)
            b._yaml_net_routes.extend(routes)
        top_res = cfg.get("resources")
        if isinstance(top_res, dict):
            base_q = b._sandbox_policy.resources if b._sandbox_policy is not None else ResourceQuota()
            b.resource_limits(_parse_resources_yaml(top_res, base_q))
        return b

    def _effective_sandbox_policy(self) -> Optional[SandboxPolicy]:
        pol = self._sandbox_policy
        if pol is None and (self._offline_strict_override is not None or self._isolation_override is not None or self._worker_timeout_override is not None):
            pol = SandboxPolicy(
                offline_strict=True if self._offline_strict_override is None else self._offline_strict_override,
                isolation=self._isolation_override or IsolationLevel.IN_PROCESS,
                platform=self._os_env_id,
                worker_timeout_seconds=120.0 if self._worker_timeout_override is None else self._worker_timeout_override,
                resources=self._resource_quota or ResourceQuota(),
            )
        elif pol is not None:
            updates: dict[str, object] = {}
            if self._offline_strict_override is not None:
                updates["offline_strict"] = self._offline_strict_override
            if self._isolation_override is not None:
                updates["isolation"] = self._isolation_override
            if self._worker_timeout_override is not None:
                updates["worker_timeout_seconds"] = self._worker_timeout_override
            if self._resource_quota is not None:
                updates["resources"] = self._resource_quota
            if updates:
                pol = replace(pol, **updates)
        return pol

    def _run_isolated_worker(self, policy: SandboxPolicy) -> RunSummary:
        base_quota = self._resource_quota or policy.resources
        if self._resource_quota is None and policy.worker_memory_limit_mb > 0:
            eff_quota = replace(base_quota, max_process_memory_mb=policy.worker_memory_limit_mb)
        else:
            eff_quota = base_quota
        src_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="prism_ipc_") as ipc_dir:
            ipc_root = Path(ipc_dir)
            spec_path = ipc_root / "job_spec.json"
            result_path = ipc_root / "job_result.json"
            spec = serialize_pipeline_spec(self, policy, result_path)
            spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
            runner = IsolatedWorkerRunner(
                quota=eff_quota,
                timeout_seconds=policy.worker_timeout_seconds,
                max_active_processes=1 if not policy.allowed_subprocesses else 4,
            )
            worker_res = runner.run_module_job(spec_path, result_path, src_root=src_root)
            if result_path.is_file():
                data = json.loads(result_path.read_text(encoding="utf-8"))
                summary = deserialize_run_summary(data, worker_res)
                if self._patch_jar_cfg and self._patch_jar_cfg.get("out_jar") and summary.succeeded and self._out_dir is not None:
                    src_jar = self._patch_jar_cfg.get("src_jar") or self._companion_jar
                    bundle_path = Path(self._patch_jar_cfg.get("bundle") or (self._out_dir / "lift_bundle.jsonl"))
                    if src_jar and bundle_path.is_file():
                        pr = patch_native_obf_jar(
                            src_jar,
                            bundle_path,
                            self._patch_jar_cfg["out_jar"],
                            loader_class=str(self._patch_jar_cfg.get("loader_class", "")),
                            hidden_class=str(self._patch_jar_cfg.get("hidden_class", "")),
                            remove_entries=tuple(self._patch_jar_cfg.get("remove_entries", ())),
                            allow_remaining_native=bool(self._patch_jar_cfg.get("allow_remaining_native", False)),
                        )
                        patched_art = EmitArtifact("emitter.native-obf-jar-patcher", Path(pr.out_jar).parent, (pr.out_jar,), pr.stdout.strip())
                        summary = replace(
                            summary,
                            succeeded=summary.succeeded and pr.succeeded,
                            artifacts=summary.artifacts + (patched_art,),
                        )
                return summary

            reason = "隔离 Worker 执行超时并已终止" if worker_res.timed_out else f"隔离 Worker 异常退出 (rc={worker_res.returncode}): {worker_res.stderr.strip()}"
            fail_gate = GateReport(
                "verify.sandbox-containment",
                GateStatus.FAIL,
                reason,
                (),
                {
                    "enabled": True,
                    "isolation": IsolationLevel.ISOLATED_WORKER.value,
                    "worker_pid": worker_res.pid,
                    "timed_out": worker_res.timed_out,
                    "returncode": worker_res.returncode,
                },
            )
            return RunSummary(
                succeeded=False,
                pipeline_report=PipelineReport(False),
                artifacts=(),
                gate_reports=(fail_gate,),
                session=None,
                worker_result=worker_res,
                function_summaries=(),
            )

    def run(self) -> RunSummary:
        policy = self._effective_sandbox_policy()
        if policy is not None and policy.isolation == IsolationLevel.ISOLATED_WORKER:
            return self._run_isolated_worker(policy)

        reg = self._registry if self._registry is not None else build_default_registry(self._plugin_dirs)

        arch_name = self._arch_name
        os_env_id = self._os_env_id
        if self._raw_code is not None:
            image = RawBinaryImage(self._raw_code, image_base=self._image_base, arch_kind=arch_name)
        elif self._jar_resource is not None:
            jar_path, res_name, xor_prefix, xor_key = self._jar_resource
            with zipfile.ZipFile(jar_path, "r") as zf:
                raw_bin = zf.read(res_name)
            if xor_prefix > 0 and xor_key != 0:
                prefix = bytes(b ^ xor_key for b in raw_bin[:xor_prefix])
                raw_bin = prefix + raw_bin[xor_prefix:]
            if raw_bin[:4] == b"\x7fELF":
                image = ElfBinaryImage(raw_bin)
                if not self._arch_explicit:
                    arch_name = image.arch_kind
                if not self._os_env_explicit:
                    os_env_id = "linux-arm64" if image.arch_kind == "arm64" else "linux-x64"
            else:
                image = PeBinaryImage(raw_bin)
                if not self._arch_explicit:
                    arch_name = image.arch_kind
                if not self._os_env_explicit:
                    os_env_id = "win32-pe" if image.format_name == "pe32" else "win64-pe"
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

        sandbox = OfflineSandboxServiceImpl(policy) if policy is not None else None
        if sandbox is not None:
            for rule in reg.net_routes:
                sandbox.net.add_route(rule)
            for rule in self._yaml_net_routes:
                sandbox.net.add_route(rule)
        limiter: Optional[ResourceLimiter]
        if sandbox is not None:
            limiter = sandbox.resources
        elif self._resource_quota is not None:
            limiter = ResourceLimiter(self._resource_quota)
        else:
            limiter = None

        def _execute() -> RunSummary:
            if os_env_id == "win64-pe" and self._runtime_options:
                os_env = Win64PeOsEnv(
                    probe_host_ntdll=bool(self._runtime_options.get("probe_host_ntdll", False)),
                    system32_dir=str(self._runtime_options.get("system32_dir", r"C:\Windows\System32")),
                    export_manifest=self._runtime_options.get("export_manifest"),
                    keep_rwx_on_protect=bool(self._runtime_options.get("keep_rwx_on_protect", False)),
                    heap_size_mb=int(self._runtime_options.get("heap_size_mb", 0)),
                    stop_on_hard_error=bool(self._runtime_options.get("stop_on_hard_error", True)),
                )
            else:
                os_env = reg.os_envs[os_env_id]
            if sandbox is not None and hasattr(os_env, "attach_sandbox"):
                os_env.attach_sandbox(sandbox)
            os_env.initialize(emu, image)
            if limiter is not None:
                if hasattr(emu, "set_resource_limiter"):
                    emu.set_resource_limiter(limiter)
                if limiter.quota.max_guest_memory_mb > 0 and hasattr(emu.memory, "set_memory_limit"):
                    emu.memory.set_memory_limit(limiter.quota.max_guest_memory_mb * 1024 * 1024)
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
                return RunSummary(False, pre_report, session=session, function_summaries=_collect_function_summaries(session))

            session.save_snapshot("pre_lift")

            router = AdaptiveLifterRouter([reg.lifters[k] for k in self._lift_order if k in reg.lifters])
            lift_cfg = {"snapshot": "pre_lift", **self._lift_config}
            for fn in list(session.functions()):
                if fn.metadata.get("skip_lift"):
                    continue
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
                if self._patch_jar_cfg and self._patch_jar_cfg.get("out_jar"):
                    src_jar = self._patch_jar_cfg.get("src_jar") or self._companion_jar
                    bundle_path = Path(self._patch_jar_cfg.get("bundle") or (self._out_dir / "lift_bundle.jsonl"))
                    if src_jar and bundle_path.is_file():
                        pr = patch_native_obf_jar(
                            src_jar,
                            bundle_path,
                            self._patch_jar_cfg["out_jar"],
                            loader_class=str(self._patch_jar_cfg.get("loader_class", "")),
                            hidden_class=str(self._patch_jar_cfg.get("hidden_class", "")),
                            remove_entries=tuple(self._patch_jar_cfg.get("remove_entries", ())),
                            allow_remaining_native=bool(self._patch_jar_cfg.get("allow_remaining_native", False)),
                        )
                        artifacts.append(EmitArtifact("emitter.native-obf-jar-patcher", Path(pr.out_jar).parent, (pr.out_jar,), pr.stdout.strip()))

            all_ok = combined_report.succeeded and all(g.status.value != "FAIL" for g in gate_reports)
            return RunSummary(
                all_ok,
                combined_report,
                tuple(artifacts),
                tuple(gate_reports),
                session,
                function_summaries=_collect_function_summaries(session),
            )

        def _run_with_guard() -> RunSummary:
            if sandbox is not None and sandbox.policy.offline_strict:
                allowed_dirs = list(sandbox.policy.allowed_host_write_dirs)
                if self._out_dir is not None:
                    allowed_dirs.append(self._out_dir)
                with HostEgressGuard(
                    offline_strict=True,
                    allowed_write_dirs=tuple(allowed_dirs),
                    allowed_subprocesses=sandbox.policy.allowed_subprocesses,
                    deny_all_writes_when_empty=True,
                    on_block=lambda ev, det: sandbox.record_event("egress_blocked", "guard", ev, det),
                ):
                    return _execute()
            return _execute()

        if limiter is not None:
            with limiter:
                return _run_with_guard()
        return _run_with_guard()


def _parse_resources_yaml(res_cfg: Mapping[str, Any], base: Optional[ResourceQuota] = None) -> ResourceQuota:
    q = base or ResourceQuota()
    return ResourceQuota(
        max_guest_memory_mb=int(res_cfg.get("max_guest_memory_mb", q.max_guest_memory_mb)),
        max_process_memory_mb=int(res_cfg.get("max_process_memory_mb", q.max_process_memory_mb)),
        max_system_memory_pct=float(res_cfg.get("max_system_memory_pct", q.max_system_memory_pct)),
        max_cpu_percent=int(res_cfg.get("max_cpu_percent", q.max_cpu_percent)),
        max_cpu_cores=int(res_cfg["max_cpu_cores"]) if res_cfg.get("max_cpu_cores") is not None else q.max_cpu_cores,
        max_cpu_seconds=float(res_cfg["max_cpu_seconds"]) if res_cfg.get("max_cpu_seconds") is not None else q.max_cpu_seconds,
        low_priority=bool(res_cfg.get("low_priority", q.low_priority)),
    )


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
    res_cfg = sb_cfg.get("resources")
    resources = _parse_resources_yaml(res_cfg) if isinstance(res_cfg, dict) else ResourceQuota()
    policy = SandboxPolicy(
        offline_strict=bool(sb_cfg.get("offline_strict", True)),
        isolation=IsolationLevel(str(sb_cfg.get("isolation", "in_process"))),
        net_mode=NetPolicyMode(str(net_cfg.get("mode", "mock_router"))),
        fs_mode=FsPolicyMode(str(vfs_cfg.get("mode", "strict_virtual"))),
        platform=str(sb_cfg.get("platform", os_env_id)),
        unmatched_http_status=int(net_cfg.get("unmatched_http_status", 404)),
        time_warp_sleep=bool(clock_cfg.get("time_warp_sleep", True)),
        max_single_warp_ms=int(clock_cfg.get("max_single_warp_ms", 3_600_000)),
        worker_memory_limit_mb=int(sb_cfg.get("worker_memory_limit_mb", 1536)),
        worker_timeout_seconds=float(sb_cfg.get("worker_timeout_seconds", 120.0)),
        allowed_host_write_dirs=allowed_dirs,
        allowed_subprocesses=tuple(str(s) for s in sb_cfg.get("allowed_subprocesses", ())),
        ro_mounts=tuple(ro_mounts),
        dns_hosts={str(k): str(v) for k, v in (net_cfg.get("dns_hosts") or {}).items()},
        replay_bundle_path=replay_path,
        synthetic_proc=bool(vfs_cfg.get("synthetic_proc", True)),
        persona=persona,
        resources=resources,
    )
    return policy, routes
