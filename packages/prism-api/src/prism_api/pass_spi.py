from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Protocol

if TYPE_CHECKING:
    from .model import NativeSession


class PipelinePhase(Enum):
    UNPACK = "unpack"
    NATIVE_DEOBF = "native_deobf"
    LIFT_AND_OPT = "lift_and_opt"
    EMIT_VERIFY = "emit_verify"


@dataclass(frozen=True, slots=True)
class PassMetadata:
    pass_id: str
    phase: PipelinePhase
    run_after: frozenset[str] = field(default_factory=frozenset)
    run_before: frozenset[str] = field(default_factory=frozenset)
    supports_fixed_point: bool = True
    max_iterations: int = 8
    description: str = ""


@dataclass(frozen=True, slots=True)
class PassConfig:
    values: Mapping[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


@dataclass(frozen=True, slots=True)
class PassResult:
    changes: int = 0
    succeeded: bool = True
    summary: str = ""
    details: dict[str, object] = field(default_factory=dict)

    @classmethod
    def changed(cls, count: int, summary: str = "", **details: object) -> PassResult:
        return cls(changes=count, succeeded=True, summary=summary, details=dict(details))

    @classmethod
    def no_op(cls, summary: str = "") -> PassResult:
        return cls(changes=0, succeeded=True, summary=summary)

    @classmethod
    def failed(cls, summary: str, **details: object) -> PassResult:
        return cls(changes=0, succeeded=False, summary=summary, details=dict(details))


class Pass(Protocol):
    def execute(self, session: NativeSession) -> PassResult: ...


class PassFactory(Protocol):
    def metadata(self) -> PassMetadata: ...
    def create(self, config: PassConfig) -> Pass: ...
