from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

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
from prismdeobf.api.spi import (
    EmitArtifact,
    GateFinding,
    GateReport,
    GateStatus,
    PassResult,
    PipelinePhase,
)
from prismdeobf.engine.pipeline import PassInvocation, PhaseReport, PipelineReport

from .guard import HostEgressGuard
from .worker import WorkerResult


def _b64_enc(data: Optional[bytes]) -> Optional[str]:
    return base64.b64encode(data).decode("ascii") if data is not None else None


def _b64_dec(text: Optional[str]) -> Optional[bytes]:
    return base64.b64decode(text.encode("ascii")) if text is not None else None


def _serialize_policy(policy: SandboxPolicy) -> dict[str, Any]:
    p = policy.persona
    q = policy.resources
    return {
        "offline_strict": policy.offline_strict,
        "isolation": policy.isolation.value,
        "net_mode": policy.net_mode.value,
        "fs_mode": policy.fs_mode.value,
        "platform": policy.platform,
        "unmatched_http_status": policy.unmatched_http_status,
        "time_warp_sleep": policy.time_warp_sleep,
        "max_single_warp_ms": policy.max_single_warp_ms,
        "worker_memory_limit_mb": policy.worker_memory_limit_mb,
        "worker_timeout_seconds": policy.worker_timeout_seconds,
        "allowed_host_write_dirs": [str(Path(d).resolve()) for d in policy.allowed_host_write_dirs],
        "allowed_subprocesses": list(policy.allowed_subprocesses),
        "ro_mounts": [
            {
                "virtual_path": m.virtual_path,
                "host_path": str(m.host_path.resolve()) if m.host_path is not None else None,
                "inline_bytes_b64": _b64_enc(m.inline_bytes),
                "read_only": m.read_only,
            }
            for m in policy.ro_mounts
        ],
        "dns_hosts": dict(policy.dns_hosts),
        "replay_bundle_path": str(policy.replay_bundle_path.resolve()) if policy.replay_bundle_path is not None else None,
        "synthetic_proc": policy.synthetic_proc,
        "persona": {
            "seed": p.seed,
            "hostname": p.hostname,
            "username": p.username,
            "os_build": p.os_build,
            "machine_guid": p.machine_guid,
            "volume_serial": p.volume_serial,
            "mac_address": p.mac_address,
            "local_ip": p.local_ip,
            "cpu_brand": p.cpu_brand,
            "processes": list(p.processes),
            "base_epoch_seconds": p.base_epoch_seconds,
        },
        "resources": {
            "max_guest_memory_mb": q.max_guest_memory_mb,
            "max_process_memory_mb": q.max_process_memory_mb,
            "max_system_memory_pct": q.max_system_memory_pct,
            "max_cpu_percent": q.max_cpu_percent,
            "max_cpu_cores": q.max_cpu_cores,
            "max_cpu_seconds": q.max_cpu_seconds,
            "low_priority": q.low_priority,
        },
    }


def _deserialize_policy(raw: Mapping[str, Any]) -> SandboxPolicy:
    pr = raw["persona"]
    qr = raw["resources"]
    persona = SandboxPersona(
        seed=int(pr["seed"]),
        hostname=str(pr["hostname"]),
        username=str(pr["username"]),
        os_build=str(pr["os_build"]),
        machine_guid=str(pr["machine_guid"]),
        volume_serial=int(pr["volume_serial"]),
        mac_address=str(pr["mac_address"]),
        local_ip=str(pr["local_ip"]),
        cpu_brand=str(pr["cpu_brand"]),
        processes=tuple(str(x) for x in pr.get("processes", ())),
        base_epoch_seconds=int(pr["base_epoch_seconds"]),
    )
    resources = ResourceQuota(
        max_guest_memory_mb=int(qr["max_guest_memory_mb"]),
        max_process_memory_mb=int(qr["max_process_memory_mb"]),
        max_system_memory_pct=float(qr["max_system_memory_pct"]),
        max_cpu_percent=int(qr["max_cpu_percent"]),
        max_cpu_cores=int(qr["max_cpu_cores"]) if qr.get("max_cpu_cores") is not None else None,
        max_cpu_seconds=float(qr["max_cpu_seconds"]) if qr.get("max_cpu_seconds") is not None else None,
        low_priority=bool(qr["low_priority"]),
    )
    ro_mounts = tuple(
        VfsMount(
            virtual_path=str(m["virtual_path"]),
            host_path=Path(str(m["host_path"])) if m.get("host_path") else None,
            inline_bytes=_b64_dec(m.get("inline_bytes_b64")),
            read_only=bool(m.get("read_only", True)),
        )
        for m in raw.get("ro_mounts", ())
    )
    return SandboxPolicy(
        offline_strict=bool(raw["offline_strict"]),
        isolation=IsolationLevel.IN_PROCESS,
        net_mode=NetPolicyMode(str(raw["net_mode"])),
        fs_mode=FsPolicyMode(str(raw["fs_mode"])),
        platform=str(raw["platform"]),
        unmatched_http_status=int(raw["unmatched_http_status"]),
        time_warp_sleep=bool(raw["time_warp_sleep"]),
        max_single_warp_ms=int(raw["max_single_warp_ms"]),
        worker_memory_limit_mb=int(raw["worker_memory_limit_mb"]),
        worker_timeout_seconds=float(raw["worker_timeout_seconds"]),
        allowed_host_write_dirs=tuple(Path(str(d)) for d in raw.get("allowed_host_write_dirs", ())),
        allowed_subprocesses=tuple(str(s) for s in raw.get("allowed_subprocesses", ())),
        ro_mounts=ro_mounts,
        dns_hosts={str(k): str(v) for k, v in raw.get("dns_hosts", {}).items()},
        replay_bundle_path=Path(str(raw["replay_bundle_path"])) if raw.get("replay_bundle_path") else None,
        synthetic_proc=bool(raw["synthetic_proc"]),
        persona=persona,
        resources=resources,
    )


def serialize_pipeline_spec(builder: Any, policy: SandboxPolicy, result_path: Path) -> dict[str, Any]:
    if builder._registry is not None:
        raise ValueError("隔离 Worker 模式不支持传入内存 PluginRegistry 对象，请改用 plugin_dir 目录加载插件")
    for route in builder._yaml_net_routes:
        if route.handler is not None:
            raise ValueError(f"隔离 Worker 模式不支持 NetRouteRule.handler 回调（规则={route.rule_id}），请改用 static_response")

    jar_res = None
    if builder._jar_resource is not None:
        jp, rname, xp, xk = builder._jar_resource
        jar_res = {
            "jar_path": str(Path(jp).resolve()),
            "resource": str(rname),
            "xor_prefix_bytes": int(xp),
            "xor_key": int(xk),
        }

    routes_data: list[dict[str, Any]] = []
    for route in builder._yaml_net_routes:
        sr = route.static_response
        routes_data.append({
            "rule_id": route.rule_id,
            "host_pattern": route.host_pattern,
            "path_pattern": route.path_pattern,
            "method": route.method,
            "port": route.port,
            "static_response": (
                {
                    "status_code": sr.status_code,
                    "headers": dict(sr.headers),
                    "body_b64": _b64_enc(sr.body),
                    "drop_error": sr.drop_error,
                }
                if sr is not None
                else None
            ),
        })

    spec: dict[str, Any] = {
        "schema": "prism.worker.job.v1",
        "result_path": str(Path(result_path).resolve()),
        "binary_path": str(Path(builder._binary_path).resolve()) if builder._binary_path is not None else None,
        "raw_code_b64": _b64_enc(builder._raw_code),
        "image_base": int(builder._image_base),
        "jar_resource": jar_res,
        "arch_name": str(builder._arch_name),
        "arch_explicit": bool(builder._arch_explicit),
        "os_env_id": str(builder._os_env_id),
        "os_env_explicit": bool(builder._os_env_explicit),
        "runtime_options": dict(builder._runtime_options),
        "host_abi_id": builder._host_abi_id,
        "companion_jar": str(Path(builder._companion_jar).resolve()) if builder._companion_jar is not None else None,
        "plugin_dirs": [str(Path(p).resolve()) for p in builder._plugin_dirs],
        "unpack_passes": [{"pass_id": p.pass_id, "config": dict(p.config)} for p in builder._unpack_passes],
        "native_passes": [{"pass_id": p.pass_id, "config": dict(p.config)} for p in builder._native_passes],
        "ir_passes": [{"pass_id": p.pass_id, "config": dict(p.config)} for p in builder._ir_passes],
        "lift_order": list(builder._lift_order),
        "auto_score": bool(builder._auto_score),
        "lift_config": dict(builder._lift_config),
        "emitters": list(builder._emitters),
        "gates": [{"gate_id": gid, "config": dict(gcfg)} for gid, gcfg in builder._gates],
        "out_dir": str(Path(builder._out_dir).resolve()) if builder._out_dir is not None else None,
        "functions_spec": [
            {"name": fname, "entry_addr": int(faddr), "metadata": dict(fmeta)}
            for fname, faddr, fmeta in builder._functions_spec
        ],
        "policy": _serialize_policy(policy),
        "yaml_net_routes": routes_data,
    }
    try:
        json.dumps(spec)
    except TypeError as exc:
        raise ValueError(f"隔离 Worker 作业配置包含无法 JSON 序列化的对象: {exc}") from exc
    return spec


def _serialize_summary(
    summary: Any,
    *,
    worker_pid: int,
    egress_blocks: list[tuple[str, str]],
    error_message: Optional[str] = None,
) -> dict[str, Any]:
    phases = [
        {
            "phase": pr.phase.value,
            "rounds": pr.rounds,
            "total_changes": pr.total_changes,
            "succeeded": pr.succeeded,
            "results": [
                {
                    "pass_id": pid,
                    "changes": res.changes,
                    "succeeded": res.succeeded,
                    "summary": res.summary,
                    "details": res.details,
                }
                for pid, res in pr.results
            ],
        }
        for pr in summary.pipeline_report.phase_reports
    ]
    artifacts = [
        {
            "emitter_id": a.emitter_id,
            "out_dir": str(a.out_dir),
            "files": [str(f) for f in a.files],
            "summary": a.summary,
            "metadata": a.metadata,
        }
        for a in summary.artifacts
    ]
    gates = [
        {
            "gate_id": g.gate_id,
            "status": g.status.value,
            "summary": g.summary,
            "metrics": dict(g.metrics),
            "findings": [
                {
                    "code": f.code,
                    "message": f.message,
                    "subject": f.subject,
                    "severity": f.severity.value,
                }
                for f in g.findings
            ],
        }
        for g in summary.gate_reports
    ]
    succeeded = bool(summary.succeeded) and not egress_blocks and error_message is None
    return {
        "schema": "prism.worker.result.v1",
        "succeeded": succeeded,
        "worker_pid": worker_pid,
        "error": error_message,
        "egress_blocks": [{"event": ev, "detail": det} for ev, det in egress_blocks],
        "pipeline_report": {
            "succeeded": bool(summary.pipeline_report.succeeded),
            "phase_reports": phases,
        },
        "artifacts": artifacts,
        "gate_reports": gates,
        "function_summaries": list(summary.function_summaries),
    }


def _make_failure_payload(
    *,
    worker_pid: int,
    error_message: str,
    egress_blocks: list[tuple[str, str]],
) -> dict[str, Any]:
    findings = [
        {
            "code": "HOST_EGRESS_BLOCKED",
            "message": f"隔离 Worker 已阻断越界访问: {ev} ({det})",
            "subject": ev,
            "severity": GateStatus.FAIL.value,
        }
        for ev, det in egress_blocks
    ]
    if not findings:
        findings.append({
            "code": "WORKER_ERROR",
            "message": error_message,
            "subject": "isolated_worker",
            "severity": GateStatus.FAIL.value,
        })
    return {
        "schema": "prism.worker.result.v1",
        "succeeded": False,
        "worker_pid": worker_pid,
        "error": error_message,
        "egress_blocks": [{"event": ev, "detail": det} for ev, det in egress_blocks],
        "pipeline_report": {"succeeded": False, "phase_reports": []},
        "artifacts": [],
        "gate_reports": [{
            "gate_id": "verify.sandbox-containment",
            "status": GateStatus.FAIL.value,
            "summary": f"隔离 Worker 执行失败: {error_message}",
            "metrics": {
                "enabled": True,
                "isolation": IsolationLevel.ISOLATED_WORKER.value,
                "worker_pid": worker_pid,
                "egress_blocked": len(egress_blocks),
            },
            "findings": findings,
        }],
        "function_summaries": [],
    }


def _build_worker_pipeline(spec: Mapping[str, Any], policy: SandboxPolicy):
    from prismdeobf.cli.dsl import PrismPipelineBuilder

    b = PrismPipelineBuilder()
    if spec.get("raw_code_b64") is not None:
        raw_bytes = _b64_dec(str(spec["raw_code_b64"])) or b""
        b.input_raw(raw_bytes, image_base=int(spec.get("image_base", 0x180001000)))
    elif spec.get("jar_resource") is not None:
        jr = spec["jar_resource"]
        b.input_jar_resource(
            Path(str(jr["jar_path"])),
            str(jr["resource"]),
            xor_prefix_bytes=int(jr.get("xor_prefix_bytes", 0)),
            xor_key=int(jr.get("xor_key", 0)),
        )
    elif spec.get("binary_path"):
        b.input_binary(Path(str(spec["binary_path"])))

    if spec.get("arch_explicit"):
        b.arch(str(spec["arch_name"]))
    else:
        b._arch_name = str(spec["arch_name"])
    if spec.get("os_env_explicit"):
        b.os_env(str(spec["os_env_id"]))
    else:
        b._os_env_id = str(spec["os_env_id"])
    if spec.get("runtime_options"):
        b.runtime_options(**dict(spec["runtime_options"]))
    b.host_abi(spec.get("host_abi_id"))
    if spec.get("companion_jar"):
        b.companion_jar(Path(str(spec["companion_jar"])))
    for pdir in spec.get("plugin_dirs", ()):
        b.plugin_dir(Path(str(pdir)))
    for item in spec.get("unpack_passes", ()):
        b.unpack_pass(str(item["pass_id"]), **dict(item.get("config", {})))
    for item in spec.get("native_passes", ()):
        b.native_pass(str(item["pass_id"]), **dict(item.get("config", {})))
    for item in spec.get("ir_passes", ()):
        b.ir_pass(str(item["pass_id"]), **dict(item.get("config", {})))
    b.lift_order(
        list(spec.get("lift_order", ())),
        auto_score=bool(spec.get("auto_score", True)),
        **dict(spec.get("lift_config", {})),
    )
    for eid in spec.get("emitters", ()):
        b.emit(str(eid))
    for g in spec.get("gates", ()):
        b.verify(str(g["gate_id"]), **dict(g.get("config", {})))
    if spec.get("out_dir"):
        b.out_dir(Path(str(spec["out_dir"])))
    for fn in spec.get("functions_spec", ()):
        b.add_function(str(fn["name"]), int(fn["entry_addr"]), **dict(fn.get("metadata", {})))

    for r in spec.get("yaml_net_routes", ()):
        sr_raw = r.get("static_response")
        sr = (
            NetResponse(
                status_code=int(sr_raw["status_code"]),
                headers={str(k): str(v) for k, v in sr_raw.get("headers", {}).items()},
                body=_b64_dec(sr_raw.get("body_b64")) or b"",
                drop_error=sr_raw.get("drop_error"),
            )
            if sr_raw is not None
            else None
        )
        b._yaml_net_routes.append(
            NetRouteRule(
                rule_id=str(r["rule_id"]),
                host_pattern=str(r.get("host_pattern", "*")),
                path_pattern=str(r.get("path_pattern", "*")),
                method=str(r.get("method", "*")),
                port=int(r["port"]) if r.get("port") is not None else None,
                static_response=sr,
            )
        )

    b.sandbox(policy)
    b._patch_jar_cfg = None
    return b


def run_job_file(spec_path: Path, result_path: Path) -> int:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    policy = _deserialize_policy(spec["policy"])
    worker_pid = os.getpid()
    egress_blocks: list[tuple[str, str]] = []

    allowed_dirs = list(policy.allowed_host_write_dirs)
    if spec.get("out_dir"):
        allowed_dirs.append(Path(str(spec["out_dir"])))
    allowed_dirs.append(Path(result_path).resolve().parent)

    def _run() -> dict[str, Any]:
        builder = _build_worker_pipeline(spec, policy)
        summary = builder.run()
        return _serialize_summary(summary, worker_pid=worker_pid, egress_blocks=egress_blocks)

    try:
        if policy.offline_strict:
            with HostEgressGuard(
                offline_strict=True,
                allowed_write_dirs=tuple(allowed_dirs),
                allowed_subprocesses=policy.allowed_subprocesses,
                deny_all_writes_when_empty=True,
                on_block=lambda ev, det: egress_blocks.append((ev, det)),
            ):
                payload = _run()
        else:
            payload = _run()
    except Exception as exc:
        payload = _make_failure_payload(
            worker_pid=worker_pid,
            error_message=f"{type(exc).__name__}: {exc}",
            egress_blocks=egress_blocks,
        )

    out_path = Path(result_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    return 0 if payload.get("succeeded") else 1


def deserialize_run_summary(data: Mapping[str, Any], worker_res: WorkerResult):
    from prismdeobf.cli.dsl import RunSummary

    pr_raw = data.get("pipeline_report", {})
    phase_reports: list[PhaseReport] = []
    for ph in pr_raw.get("phase_reports", ()):
        results = tuple(
            (
                str(item["pass_id"]),
                PassResult(
                    changes=int(item.get("changes", 0)),
                    succeeded=bool(item.get("succeeded", False)),
                    summary=str(item.get("summary", "")),
                    details=dict(item.get("details", {})),
                ),
            )
            for item in ph.get("results", ())
        )
        phase_reports.append(
            PhaseReport(
                phase=PipelinePhase(str(ph["phase"])),
                rounds=int(ph.get("rounds", 0)),
                total_changes=int(ph.get("total_changes", 0)),
                succeeded=bool(ph.get("succeeded", False)),
                results=results,
            )
        )
    pipeline_report = PipelineReport(bool(pr_raw.get("succeeded", False)), tuple(phase_reports))

    artifacts = tuple(
        EmitArtifact(
            emitter_id=str(a["emitter_id"]),
            out_dir=Path(str(a["out_dir"])),
            files=tuple(Path(str(f)) for f in a.get("files", ())),
            summary=str(a.get("summary", "")),
            metadata=dict(a.get("metadata", {})),
        )
        for a in data.get("artifacts", ())
    )

    egress_blocks = list(data.get("egress_blocks", ()))
    worker_pid = int(data.get("worker_pid", worker_res.pid or 0))
    gates: list[GateReport] = []
    saw_containment = False
    for g in data.get("gate_reports", ()):
        gid = str(g["gate_id"])
        metrics = dict(g.get("metrics", {}))
        findings = [
            GateFinding(
                code=str(f["code"]),
                message=str(f["message"]),
                subject=str(f.get("subject", "")),
                severity=GateStatus(str(f.get("severity", "WARN"))),
            )
            for f in g.get("findings", ())
        ]
        status = GateStatus(str(g.get("status", "WARN")))
        summary_text = str(g.get("summary", ""))
        if gid == "verify.sandbox-containment":
            saw_containment = True
            metrics["isolation"] = IsolationLevel.ISOLATED_WORKER.value
            metrics["worker_pid"] = worker_pid
            if egress_blocks:
                status = GateStatus.FAIL
                metrics["egress_blocked"] = max(int(metrics.get("egress_blocked", 0)), len(egress_blocks))
                for blk in egress_blocks:
                    findings.append(
                        GateFinding(
                            "HOST_EGRESS_BLOCKED",
                            f"隔离 Worker 已阻断越界访问: {blk.get('event')} ({blk.get('detail')})",
                            str(blk.get("event", "guard")),
                            GateStatus.FAIL,
                        )
                    )
        gates.append(GateReport(gid, status, summary_text, tuple(findings), metrics))

    if egress_blocks and not saw_containment:
        gates.append(
            GateReport(
                "verify.sandbox-containment",
                GateStatus.FAIL,
                f"隔离 Worker 阻断了 {len(egress_blocks)} 次越界操作",
                tuple(
                    GateFinding(
                        "HOST_EGRESS_BLOCKED",
                        f"隔离 Worker 已阻断越界访问: {blk.get('event')} ({blk.get('detail')})",
                        str(blk.get("event", "guard")),
                        GateStatus.FAIL,
                    )
                    for blk in egress_blocks
                ),
                {
                    "enabled": True,
                    "isolation": IsolationLevel.ISOLATED_WORKER.value,
                    "worker_pid": worker_pid,
                    "egress_blocked": len(egress_blocks),
                },
            )
        )

    fn_summaries = tuple(dict(item) for item in data.get("function_summaries", ()))
    succeeded = bool(data.get("succeeded", False)) and worker_res.ok and not egress_blocks
    return RunSummary(
        succeeded=succeeded,
        pipeline_report=pipeline_report,
        artifacts=artifacts,
        gate_reports=tuple(gates),
        session=None,
        worker_result=worker_res,
        function_summaries=fn_summaries,
    )
