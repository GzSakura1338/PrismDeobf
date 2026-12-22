from __future__ import annotations

from typing import Callable

from prism_api.ir import IrFunction, IrTransactionOptions, IrTransactionOutcome

from .builder import clone_ir_function
from .verify import IrVerifier


class IrTransactionManagerImpl:
    def __init__(self, verifier: IrVerifier | None = None) -> None:
        self._verifier = verifier or IrVerifier()

    def mutate_ir(
        self,
        fn_ir: IrFunction,
        options: IrTransactionOptions,
        mutator: Callable[[IrFunction], None],
    ) -> IrTransactionOutcome:
        snapshot = clone_ir_function(fn_ir)
        candidate = clone_ir_function(fn_ir)
        try:
            mutator(candidate)
        except Exception as exc:
            return IrTransactionOutcome(
                committed=False,
                changed=False,
                reason=f"[{options.pass_id}] 变换异常，已回滚: {exc}",
                errors=(str(exc),),
            )

        if options.verify_ssa:
            errs = self._verifier.verify(candidate)
            if errs:
                return IrTransactionOutcome(
                    committed=False,
                    changed=False,
                    reason=f"[{options.pass_id}] IR 校验失败，已回滚",
                    errors=tuple(errs),
                )

        if options.max_estimated_code_bytes is not None:
            from .passes import estimate_jvm_code_bytes
            est = estimate_jvm_code_bytes(candidate)
            if est > options.max_estimated_code_bytes:
                return IrTransactionOutcome(
                    committed=False,
                    changed=False,
                    reason=f"[{options.pass_id}] 估算体积 {est} 超出上限 {options.max_estimated_code_bytes}",
                    errors=(f"code_size={est}",),
                )

        changed = (
            candidate.blocks != snapshot.blocks
            or candidate.values != snapshot.values
            or candidate.metadata != snapshot.metadata
            or candidate.entry_label != snapshot.entry_label
        )
        fn_ir.params = candidate.params
        fn_ir.return_type = candidate.return_type
        fn_ir.entry_label = candidate.entry_label
        fn_ir.blocks = candidate.blocks
        fn_ir.values = candidate.values
        fn_ir.try_catch = candidate.try_catch
        fn_ir.metadata = candidate.metadata
        fn_ir.next_val_id = candidate.next_val_id
        fn_ir.next_effect_id = candidate.next_effect_id
        if changed:
            fn_ir.revision += 1
        return IrTransactionOutcome(committed=True, changed=changed, reason="ok")
