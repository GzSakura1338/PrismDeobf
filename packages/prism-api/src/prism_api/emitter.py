from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Sequence

if TYPE_CHECKING:
    from .model import FunctionUnit, NativeSession


@dataclass(frozen=True, slots=True)
class EmitArtifact:
    emitter_id: str
    out_dir: Path
    files: tuple[Path, ...] = field(default_factory=tuple)
    summary: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


class TargetEmitter(Protocol):
    emitter_id: str

    def emit(self, session: NativeSession, functions: Sequence[FunctionUnit], out_dir: Path) -> EmitArtifact: ...
