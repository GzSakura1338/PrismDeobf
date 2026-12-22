from __future__ import annotations

from .builder import (
    IrBuilder,
    clone_ir_function,
    replace_all_uses,
    value_refs_in_block,
)
from .interpreter import HostEffectHandler, IrInterpreter, IrRunResult
from .passes import (
    IrConstAndKnownBitsFoldPass,
    IrHostNormalizePass,
    IrLivenessColoringPass,
    IrOpSplitPass,
    IrPeepholePass,
    IrStackForwardingPass,
    estimate_jvm_code_bytes,
    make_ir_pass_factories,
)
from .transaction import IrTransactionManagerImpl
from .verify import IrVerifier

__all__ = [
    "HostEffectHandler",
    "IrBuilder",
    "IrConstAndKnownBitsFoldPass",
    "IrHostNormalizePass",
    "IrInterpreter",
    "IrLivenessColoringPass",
    "IrOpSplitPass",
    "IrPeepholePass",
    "IrRunResult",
    "IrStackForwardingPass",
    "IrTransactionManagerImpl",
    "IrVerifier",
    "clone_ir_function",
    "estimate_jvm_code_bytes",
    "make_ir_pass_factories",
    "replace_all_uses",
    "value_refs_in_block",
]
