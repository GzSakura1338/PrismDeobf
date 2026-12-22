from __future__ import annotations

from typing import Mapping

from prismdeobf.analysis import NativeCfgBuilder
from prismdeobf.api.spi import LiftOutcome
from prismdeobf.api.model import FunctionUnit, NativeSession
from prismdeobf.ir import IrConstAndKnownBitsFoldPass

from .stackframe import _lift_cfg_to_ir
from .x64_ir_common import read_session_bytes


class SsaSymLifter:
    strategy_id = "ssa-sym"

    def score_suitability(self, session: NativeSession, fn: FunctionUnit) -> float:
        raw = read_session_bytes(session, fn.entry_addr, 256)
        if not raw:
            return 0.0
        cfg = NativeCfgBuilder().build(fn.arch, lambda a, n: read_session_bytes(session, a, n), fn.entry_addr, max_insns=256)
        if not cfg.blocks:
            return 0.0
        has_indirect = any(
            ins.is_branch and ins.branch_target is None
            for blk in cfg.blocks.values()
            for ins in blk.insns
        )
        return 0.35 if has_indirect else 0.86

    def lift(self, session: NativeSession, fn: FunctionUnit, config: Mapping[str, object]) -> LiftOutcome:
        outcome = _lift_cfg_to_ir(session, fn, self.strategy_id, confidence=0.88)
        if outcome.succeeded and outcome.ir_function is not None:
            folded = IrConstAndKnownBitsFoldPass().transform_ir(session, outcome.ir_function)
            outcome.ir_function.metadata["ssa_sym_folded"] = bool(folded)
        return outcome
