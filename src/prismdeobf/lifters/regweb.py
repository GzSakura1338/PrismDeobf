from __future__ import annotations

from typing import Mapping, Optional

from prismdeobf.analysis import NativeCfgBuilder
from prismdeobf.api.arch import OperandKind, RegSlice
from prismdeobf.api.ir import I32, Switch
from prismdeobf.api.spi import LiftOutcome
from prismdeobf.api.model import FunctionUnit, NativeSession, NativeTag

from .stackframe import _lift_cfg_to_ir
from .x64_ir_common import read_session_bytes


class RegWebUnrollLifter:
    strategy_id = "regweb-unroll"

    def _detect_dispatcher(self, session: NativeSession, fn: FunctionUnit) -> Optional[int]:
        cfg = NativeCfgBuilder().build(fn.arch, lambda a, n: read_session_bytes(session, a, n), fn.entry_addr, max_insns=512)
        best_addr: Optional[int] = None
        best_preds = 1
        for addr, blk in cfg.blocks.items():
            has_cmp_imm = any(
                ins.mnemonic == "cmp" and len(ins.operands) == 2 and ins.operands[1][0] == OperandKind.IMM
                for ins in blk.insns
            )
            if has_cmp_imm and len(blk.preds) > best_preds:
                best_preds = len(blk.preds)
                best_addr = addr
        return best_addr

    def score_suitability(self, session: NativeSession, fn: FunctionUnit) -> float:
        if NativeTag.OBFUSCATED_CFF in fn.tags:
            return 0.96
        if self._detect_dispatcher(session, fn) is not None:
            return 0.95
        return 0.65

    def lift(self, session: NativeSession, fn: FunctionUnit, config: Mapping[str, object]) -> LiftOutcome:
        outcome = _lift_cfg_to_ir(session, fn, self.strategy_id, confidence=0.84)
        if not outcome.succeeded or outcome.ir_function is None:
            return outcome
        disp = self._detect_dispatcher(session, fn)
        if disp is not None:
            outcome.ir_function.metadata["cff_dispatcher_addr"] = disp
            fn.tags.add(NativeTag.OBFUSCATED_CFF)
        return outcome
