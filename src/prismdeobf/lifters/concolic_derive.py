from __future__ import annotations

from typing import Mapping, Optional

from prismdeobf.analysis import BranchDecision, ConcolicEngine, SymConst, SymExpr, SymOp, SymParam
from prismdeobf.api.ir import I1, I32, I64, IrType
from prismdeobf.api.spi import LiftOutcome
from prismdeobf.api.model import FunctionUnit, NativeSession, NativeTag
from prismdeobf.ir import IrBuilder, IrVerifier

from .lowerer import default_abi_for_arch
from .x64_ir_common import infer_param_types


def _emit_sym_expr(builder: IrBuilder, expr: SymExpr, target_type: IrType) -> int:
    if isinstance(expr, SymConst):
        return builder.const(expr.value & ((1 << target_type.bit_width) - 1), target_type)
    if isinstance(expr, SymParam):
        vid = builder.param(expr.index) if expr.index < len(builder.fn.params) else builder.const(0, target_type)
        cur_t = builder.fn.values[vid].ir_type
        if cur_t.bit_width < target_type.bit_width:
            return builder.op("zext", target_type, vid)
        if cur_t.bit_width > target_type.bit_width:
            return builder.op("trunc", target_type, vid)
        return vid
    if isinstance(expr, SymOp):
        op_t = I32 if expr.bits <= 32 else I64
        args = [_emit_sym_expr(builder, a, I32 if getattr(a, "bits", 32) <= 32 else I64) for a in expr.args]
        if expr.op in ("zext", "sext", "trunc"):
            vid = builder.op(expr.op, op_t, args[0])
        else:
            norm_args = [
                builder.op("zext", op_t, aid) if builder.fn.values[aid].ir_type.bit_width < op_t.bit_width
                else (builder.op("trunc", op_t, aid) if builder.fn.values[aid].ir_type.bit_width > op_t.bit_width else aid)
                for aid in args
            ]
            vid = builder.op(expr.op, op_t, *norm_args)
        if op_t.bit_width < target_type.bit_width:
            return builder.op("zext", target_type, vid)
        if op_t.bit_width > target_type.bit_width:
            return builder.op("trunc", target_type, vid)
        return vid
    return builder.const(0, target_type)


def _emit_cond(builder: IrBuilder, dec: BranchDecision) -> int:
    ct = I32 if dec.bits <= 32 else I64
    lhs = _emit_sym_expr(builder, dec.lhs, ct)
    rhs = _emit_sym_expr(builder, dec.rhs, ct)
    if dec.op_kind == "test":
        lhs = builder.op("and", ct, lhs, rhs)
        rhs = builder.const(0, ct)
    return builder.op(f"cmp_{dec.cc}", I1, lhs, rhs)


class _TreeNode:
    __slots__ = ("decision", "true_child", "false_child", "ret_expr")

    def __init__(self) -> None:
        self.decision: Optional[BranchDecision] = None
        self.true_child: Optional[_TreeNode] = None
        self.false_child: Optional[_TreeNode] = None
        self.ret_expr: Optional[SymExpr] = None


class ConcolicDeriveLifter:
    strategy_id = "concolic-derive"

    def score_suitability(self, session: NativeSession, fn: FunctionUnit) -> float:
        if NativeTag.VIRTUALIZED_VM in fn.tags:
            return 0.98
        return 0.72

    def lift(self, session: NativeSession, fn: FunctionUnit, config: Mapping[str, object]) -> LiftOutcome:
        engine = ConcolicEngine(fn.arch)
        params, ret_t, is_jni = infer_param_types(fn)
        n_params = len(params)
        seed_inputs = config.get("seed_inputs")
        if isinstance(seed_inputs, (list, tuple)) and seed_inputs:
            queue = [tuple(int(x) for x in s) for s in seed_inputs]
        else:
            queue = [tuple([i] * n_params) for i in (0, 1, 5, 10, 25, 100)]
            if n_params == 2:
                queue.extend([(10, 2), (2, 10), (8, 6), (1, 1), (0, 20), (20, 0)])

        snap_name = str(config.get("snapshot", "")) if config.get("snapshot") else ""
        root = _TreeNode()
        total_pass = 0
        total_fail = 0
        seen_paths: set[tuple[tuple[int, bool], ...]] = set()
        sym_indices = frozenset(range(2, 2 + n_params)) if is_jni else frozenset(range(n_params))

        for sample in queue:
            if snap_name and session.get_snapshot(snap_name) is not None:
                session.restore_snapshot(snap_name)
            run_args = (0, 0) + sample if is_jni else sample
            res = engine.run_trace(
                session.emulator,
                fn.entry_addr,
                run_args,
                abi=default_abi_for_arch(fn.arch),
                symbolic_arg_indices=sym_indices,
            )
            total_pass += res.self_check_passed
            total_fail += res.self_check_failed
            if res.truncated or res.self_check_failed > 0:
                return LiftOutcome(
                    False,
                    self.strategy_id,
                    self_check_passed=total_pass,
                    self_check_failed=total_fail,
                    reason=res.error or f"Concolic 自检失败: {res.self_check_failed} 处不匹配",
                )
            sig = tuple((d.rip, d.taken) for d in res.decisions)
            if sig in seen_paths:
                continue
            seen_paths.add(sig)
            node = root
            for d in res.decisions:
                if node.decision is None:
                    node.decision = d
                if d.taken:
                    if node.true_child is None:
                        node.true_child = _TreeNode()
                    node = node.true_child
                else:
                    if node.false_child is None:
                        node.false_child = _TreeNode()
                    node = node.false_child
            node.ret_expr = res.return_expr

        builder = IrBuilder(fn.name, params, ret_t, entry_label="L_root")
        lbl_counter = 0

        def _new_lbl(prefix: str) -> str:
            nonlocal lbl_counter
            lbl_counter += 1
            return f"L_{prefix}_{lbl_counter}"

        def _emit_tree(node: _TreeNode, lbl: str) -> None:
            builder.block(lbl)
            if node.decision is None:
                expr = node.ret_expr if node.ret_expr is not None else SymConst(0, ret_t.bit_width or 32)
                rv = _emit_sym_expr(builder, expr, ret_t if ret_t.kind != "void" else I32)
                builder.ret(lbl, None if ret_t.kind == "void" else rv)
                return
            cond_id = _emit_cond(builder, node.decision)
            if node.true_child is not None and node.false_child is not None:
                t_lbl = _new_lbl("t")
                f_lbl = _new_lbl("f")
                builder.branch(lbl, cond_id, t_lbl, f_lbl)
                _emit_tree(node.true_child, t_lbl)
                _emit_tree(node.false_child, f_lbl)
            elif node.true_child is not None:
                _emit_tree(node.true_child, lbl)
            elif node.false_child is not None:
                _emit_tree(node.false_child, lbl)
            else:
                builder.ret(lbl, builder.const(0, ret_t if ret_t.kind != "void" else I32))

        _emit_tree(root, "L_root")
        fn_ir = builder.build()
        errs = IrVerifier().verify(fn_ir)
        if errs:
            return LiftOutcome(False, self.strategy_id, reason="Concolic 合成 IR 校验失败", diagnostics=tuple(errs))
        return LiftOutcome(
            True,
            self.strategy_id,
            ir_function=fn_ir,
            confidence=0.80 if len(seen_paths) >= 1 else 0.5,
            self_check_passed=total_pass,
            self_check_failed=total_fail,
        )
