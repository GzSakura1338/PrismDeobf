from __future__ import annotations

from typing import Optional, Sequence

from prismdeobf.api.sandbox import (
    SandboxEvent,
    SandboxPersona,
    SandboxPolicy,
    SandboxSnapshot,
)

from .clock import VirtualClockImpl
from .net import VirtualNetPlaneImpl
from .resources import ResourceLimiter
from .vfs import OverlayVfsImpl
from .vreg import VirtualEnvImpl, VirtualRegistryImpl


class OfflineSandboxServiceImpl:
    def __init__(self, policy: Optional[SandboxPolicy] = None) -> None:
        self.policy = policy or SandboxPolicy()
        self.persona: SandboxPersona = self.policy.persona
        self._events: list[SandboxEvent] = []

        self.clock = VirtualClockImpl(
            base_epoch_seconds=self.persona.base_epoch_seconds,
            time_warp_sleep=self.policy.time_warp_sleep,
            max_single_warp_ms=self.policy.max_single_warp_ms,
            on_warp=lambda ms, ns: self.record_event("clock_warp", "clock", "sleep", f"warped_ms={ms}", ns=ns),
        )
        self.vfs = OverlayVfsImpl(
            platform=self.policy.platform,
            persona=self.persona,
            synthetic_proc=self.policy.synthetic_proc,
            on_event=lambda cat, src, tgt, det: self.record_event(cat, src, tgt, det),
        )
        for m in self.policy.ro_mounts:
            if m.inline_bytes is not None:
                self.vfs.mount_readonly(m.virtual_path, m.inline_bytes)
            elif m.host_path is not None and m.host_path.is_file():
                self.vfs.mount_readonly(m.virtual_path, m.host_path.read_bytes())

        self.vreg = VirtualRegistryImpl(
            persona=self.persona,
            wow64_view=self.policy.platform.lower() in ("win32", "win32-pe"),
            on_event=lambda cat, src, tgt, det: self.record_event(cat, src, tgt, det),
        )
        self.venv = VirtualEnvImpl(persona=self.persona, platform=self.policy.platform)
        self.net = VirtualNetPlaneImpl(
            mode=self.policy.net_mode,
            unmatched_http_status=self.policy.unmatched_http_status,
            dns_hosts=self.policy.dns_hosts,
            replay_bundle_path=self.policy.replay_bundle_path,
            owner_service=self,
            on_event=lambda cat, src, tgt, det, meta: self.record_event(cat, src, tgt, det, **meta),
        )
        self.resources = ResourceLimiter(
            self.policy.resources,
            on_event=lambda cat, src, tgt, det: self.record_event(cat, src, tgt, det),
        )

    def record_event(self, category: str, source: str, target: str, detail: str, **metadata: object) -> None:
        self._events.append(
            SandboxEvent(
                timestamp_ns=self.clock.now_epoch_ns(),
                category=category,
                source=source,
                target=target,
                detail=detail,
                metadata=dict(metadata),
            )
        )

    def events(self, category: Optional[str] = None) -> Sequence[SandboxEvent]:
        if category is None:
            return tuple(self._events)
        return tuple(e for e in self._events if e.category == category)

    def save_state(self, name: str) -> SandboxSnapshot:
        c_ns, c_tsc, warped = self.clock.save_tuple()
        wl, handles = self.vfs.export_state()
        reg_vals, reg_miss = self.vreg.export_state()
        net_state, dns_map = self.net.export_state()
        return SandboxSnapshot(
            name=name,
            clock_ns=c_ns,
            clock_tsc=c_tsc,
            vfs_write_layer=wl,
            vreg_state=reg_vals,
            net_state=net_state,
            open_handles=handles,
            net_dns_map=dns_map,
            missing_reg_keys=reg_miss,
            warped_ms_total=warped,
        )

    def restore_state(self, snapshot: SandboxSnapshot) -> None:
        self.clock.restore_tuple((snapshot.clock_ns, snapshot.clock_tsc, snapshot.warped_ms_total))
        self.vfs.restore_state(snapshot.vfs_write_layer, snapshot.open_handles)
        self.vreg.restore_state(snapshot.vreg_state, snapshot.missing_reg_keys)
        self.net.restore_state(snapshot.net_state, snapshot.net_dns_map)
