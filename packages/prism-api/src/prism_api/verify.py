from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Mapping, Optional, Protocol

if TYPE_CHECKING:
    from .model import NativeSession


class GateStatus(Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class GateFinding:
    code: str
    message: str
    subject: str = ""
    severity: GateStatus = GateStatus.WARN


@dataclass(frozen=True, slots=True)
class GateReport:
    gate_id: str
    status: GateStatus
    summary: str
    findings: tuple[GateFinding, ...] = field(default_factory=tuple)
    metrics: dict[str, object] = field(default_factory=dict)


class VerificationGate(Protocol):
    gate_id: str

    def evaluate(self, session: NativeSession, config: Optional[Mapping[str, object]] = None) -> GateReport: ...
