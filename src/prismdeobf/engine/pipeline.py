from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from prismdeobf.api.model import NativeSession
from prismdeobf.api.spi import PassConfig, PassFactory, PassResult, PipelinePhase

from .registry import PluginRegistry


@dataclass(frozen=True, slots=True)
class PassInvocation:
    pass_id: str
    config: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    unpack: tuple[PassInvocation, ...] = ()
    native_deobf: tuple[PassInvocation, ...] = ()
    ir_passes: tuple[PassInvocation, ...] = ()
    native_fixed_point_max_rounds: int = 5
    ir_fixed_point_max_rounds: int = 6


@dataclass(frozen=True, slots=True)
class PhaseReport:
    phase: PipelinePhase
    rounds: int
    total_changes: int
    succeeded: bool
    results: tuple[tuple[str, PassResult], ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class PipelineReport:
    succeeded: bool
    phase_reports: tuple[PhaseReport, ...] = field(default_factory=tuple)


def _topo_sort(factories: Sequence[PassFactory]) -> list[PassFactory]:
    by_id = {f.metadata().pass_id: f for f in factories}
    indeg: dict[str, int] = {pid: 0 for pid in by_id}
    edges: dict[str, list[str]] = {pid: [] for pid in by_id}

    for f in factories:
        meta = f.metadata()
        for dep in meta.run_after:
            if dep in by_id and dep != meta.pass_id:
                edges[dep].append(meta.pass_id)
                indeg[meta.pass_id] += 1
        for nxt in meta.run_before:
            if nxt in by_id and nxt != meta.pass_id:
                edges[meta.pass_id].append(nxt)
                indeg[nxt] += 1

    queue = deque(sorted(pid for pid, deg in indeg.items() if deg == 0))
    ordered: list[str] = []
    while queue:
        cur = queue.popleft()
        ordered.append(cur)
        for nxt in sorted(edges[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    if len(ordered) != len(by_id):
        raise ValueError(f"Pass 依赖存在循环: {sorted(set(by_id) - set(ordered))}")
    return [by_id[pid] for pid in ordered]


class PipelineRunner:
    def __init__(self, registry: PluginRegistry) -> None:
        self._registry = registry

    def _resolve(self, items: Sequence[PassInvocation]) -> list[tuple[PassFactory, PassConfig]]:
        factories: list[PassFactory] = []
        cfg_map: dict[str, PassConfig] = {}
        for item in items:
            fac = self._registry.find_pass_factory(item.pass_id)
            if fac is None:
                raise KeyError(f"未注册的 Pass: {item.pass_id}")
            factories.append(fac)
            cfg_map[item.pass_id] = PassConfig(dict(item.config))
        ordered = _topo_sort(factories)
        return [(f, cfg_map[f.metadata().pass_id]) for f in ordered]

    def run_phase(
        self,
        session: NativeSession,
        phase: PipelinePhase,
        items: Sequence[PassInvocation],
        *,
        fixed_point: bool = False,
        max_rounds: int = 1,
    ) -> PhaseReport:
        resolved = self._resolve(items)
        results: list[tuple[str, PassResult]] = []
        total_changes = 0
        rounds = 0
        succeeded = True

        for _ in range(max(max_rounds, 1)):
            rounds += 1
            round_changes = 0
            for factory, cfg in resolved:
                meta = factory.metadata()
                pass_inst = factory.create(cfg)
                res = pass_inst.execute(session)
                results.append((meta.pass_id, res))
                session.audit.record("pass_run", meta.pass_id, res.summary, phase=phase.value, changes=res.changes, ok=res.succeeded)
                if not res.succeeded:
                    succeeded = False
                    return PhaseReport(phase, rounds, total_changes, False, tuple(results))
                round_changes += res.changes
                total_changes += res.changes
            if not fixed_point or round_changes == 0:
                break
        return PhaseReport(phase, rounds, total_changes, succeeded, tuple(results))

    def run(self, session: NativeSession, config: PipelineConfig) -> PipelineReport:
        reports: list[PhaseReport] = []
        if config.unpack:
            r = self.run_phase(session, PipelinePhase.UNPACK, config.unpack, fixed_point=False, max_rounds=1)
            reports.append(r)
            if not r.succeeded:
                return PipelineReport(False, tuple(reports))
        if config.native_deobf:
            r = self.run_phase(
                session,
                PipelinePhase.NATIVE_DEOBF,
                config.native_deobf,
                fixed_point=True,
                max_rounds=config.native_fixed_point_max_rounds,
            )
            reports.append(r)
            if not r.succeeded:
                return PipelineReport(False, tuple(reports))
        if config.ir_passes:
            r = self.run_phase(
                session,
                PipelinePhase.LIFT_AND_OPT,
                config.ir_passes,
                fixed_point=True,
                max_rounds=config.ir_fixed_point_max_rounds,
            )
            reports.append(r)
            if not r.succeeded:
                return PipelineReport(False, tuple(reports))
        return PipelineReport(True, tuple(reports))
