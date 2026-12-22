from __future__ import annotations

from typing import Any, Optional, Sequence, TypeVar

from prismdeobf.api.spi import AnalysisCache
from prismdeobf.api.arch import ArchSpec
from prismdeobf.api.emu import EmuContext, MemorySnapshot, VirtualMemory
from prismdeobf.api.ir import IrTransactionManager
from prismdeobf.api.model import (
    AuditEntry,
    BinaryImage,
    ContextKey,
    Diagnostic,
    DiagnosticLevel,
    FunctionUnit,
)
from prismdeobf.api.sandbox import SandboxService, SandboxSnapshot

T = TypeVar("T")


class AuditLedgerImpl:
    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []

    def record(self, category: str, source: str, detail: str, **metadata: object) -> None:
        self._entries.append(AuditEntry(category=category, source=source, detail=detail, metadata=dict(metadata)))

    def entries(self, category: Optional[str] = None) -> Sequence[AuditEntry]:
        if category is None:
            return tuple(self._entries)
        return tuple(e for e in self._entries if e.category == category)


class NativeSessionImpl:
    def __init__(
        self,
        image: BinaryImage,
        emulator: EmuContext,
        arch: ArchSpec,
        analysis: AnalysisCache,
        transactions: IrTransactionManager,
        sandbox: Optional[SandboxService] = None,
    ) -> None:
        self.image = image
        self.emulator = emulator
        self.memory: VirtualMemory = emulator.memory
        self.arch = arch
        self.analysis = analysis
        self.transactions = transactions
        self.audit = AuditLedgerImpl()
        self.sandbox = sandbox
        self._functions: dict[int, FunctionUnit] = {}
        self._snapshots: dict[str, MemorySnapshot] = {}
        self._sandbox_snapshots: dict[str, SandboxSnapshot] = {}
        self._exts: dict[str, Any] = {}
        self._diagnostics: list[Diagnostic] = []

    def functions(self) -> Sequence[FunctionUnit]:
        return tuple(sorted(self._functions.values(), key=lambda f: f.entry_addr))

    def find_function(self, addr: int) -> Optional[FunctionUnit]:
        return self._functions.get(addr)

    def register_function(self, fn: FunctionUnit) -> FunctionUnit:
        self._functions[fn.entry_addr] = fn
        self.audit.record("function_registered", "session", f"{fn.name}@{fn.entry_addr:#x}", addr=fn.entry_addr)
        return fn

    def save_snapshot(self, name: str) -> MemorySnapshot:
        snap = self.memory.save_snapshot(name, self.emulator.dump_regs(), metadata={"tsc": self.emulator.virtual_tsc})
        self._snapshots[name] = snap
        if self.sandbox is not None:
            self._sandbox_snapshots[name] = self.sandbox.save_state(name)
        self.audit.record("snapshot_saved", "session", name, pages=len(snap.page_data))
        return snap

    def get_snapshot(self, name: str) -> Optional[MemorySnapshot]:
        return self._snapshots.get(name)

    def restore_snapshot(self, name: str) -> None:
        snap = self._snapshots.get(name)
        if snap is None:
            raise KeyError(f"快照不存在: {name}")
        regs = self.memory.restore_snapshot(snap)
        self.emulator.load_regs(regs)
        if "tsc" in snap.metadata:
            self.emulator.virtual_tsc = int(snap.metadata["tsc"])
        if self.sandbox is not None and name in self._sandbox_snapshots:
            self.sandbox.restore_state(self._sandbox_snapshots[name])

    def get_ext(self, key: ContextKey[T]) -> Optional[T]:
        return self._exts.get(key.key_id)

    def put_ext(self, key: ContextKey[T], value: T) -> None:
        self._exts[key.key_id] = value

    def add_diagnostic(self, level: DiagnosticLevel, source: str, message: str, address: Optional[int] = None) -> None:
        self._diagnostics.append(Diagnostic(level=level, source=source, message=message, address=address))

    def diagnostics(self) -> Sequence[Diagnostic]:
        return tuple(self._diagnostics)
