from __future__ import annotations

from typing import Mapping, Optional

from prismdeobf.api.model import NativeSession
from prismdeobf.api.spi import GateFinding, GateReport, GateStatus


class SandboxContainmentGate:
    gate_id = "verify.sandbox-containment"

    def evaluate(self, session: NativeSession, config: Optional[Mapping[str, object]] = None) -> GateReport:
        sb = session.sandbox
        if sb is None:
            return GateReport(self.gate_id, GateStatus.WARN, "当前会话未启用离线沙盒", metrics={"enabled": False})

        egress = sb.events("egress_blocked")
        net_hits = sb.events("net_http")
        net_drops = sb.events("net_drop")
        fs_denied = sb.events("fs_denied")
        warps = sb.events("clock_warp")
        res_hits = sb.events("resource_limit")

        findings: list[GateFinding] = []
        for ev in egress:
            findings.append(GateFinding("HOST_EGRESS_BLOCKED", f"已阻断宿主越界访问: {ev.target} ({ev.detail})", ev.source, GateStatus.FAIL))
        for ev in net_drops:
            findings.append(GateFinding("NET_DROP", f"已阻断模拟外连: {ev.target}", ev.source, GateStatus.INFO if hasattr(GateStatus, "INFO") else GateStatus.WARN))
        for ev in fs_denied:
            findings.append(GateFinding("FS_DENIED", f"已拦截未挂载文件探测: {ev.target} ({ev.detail})", ev.source, GateStatus.WARN))
        for ev in res_hits:
            findings.append(GateFinding("RESOURCE_LIMIT", f"已触发资源限制: {ev.target} ({ev.detail})", ev.source, GateStatus.WARN))

        metrics: dict[str, object] = {
            "enabled": True,
            "egress_blocked": len(egress),
            "net_requests": len(net_hits),
            "net_dropped": len(net_drops),
            "fs_denied": len(fs_denied),
            "clock_warps": len(warps),
            "warped_ms_total": getattr(sb.clock, "warped_ms_total", 0),
        }
        res_limiter = getattr(sb, "resources", None)
        if res_limiter is not None and hasattr(res_limiter, "metrics"):
            metrics.update(res_limiter.metrics())
        status = GateStatus.FAIL if egress else GateStatus.PASS
        summary = (
            f"离线隔离{'失败' if egress else '通过'}: "
            f"逃逸拦截={len(egress)}, 虚拟网络请求={len(net_hits) + len(net_drops)}, "
            f"文件拦截={len(fs_denied)}, 时钟快进={metrics['warped_ms_total']}ms"
        )
        return GateReport(self.gate_id, status, summary, tuple(findings), metrics)
