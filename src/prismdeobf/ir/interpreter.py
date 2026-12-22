from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

from prismdeobf.api.spi import HostEvent
from prismdeobf.api.ir import (
    CondBranch,
    ConstValue,
    EffectResult,
    IrFunction,
    Jump,
    ParamValue,
    PhiNode,
    PureOp,
    Return,
    Switch,
    Throw,
)

HostEffectHandler = Callable[[str, object, list[object]], object]


def _mask(bits: int) -> int:
    return (1 << bits) - 1 if bits > 0 else (1 << 64) - 1


def _sx(val: int, bits: int) -> int:
    if bits <= 0:
        return val
    v = val & _mask(bits)
    half = 1 << (bits - 1)
    return v - (1 << bits) if v & half else v


@dataclass(frozen=True, slots=True)
class IrRunResult:
    return_value: object = None
    exception: Optional[str] = None
    events: tuple[HostEvent, ...] = field(default_factory=tuple)
    steps: int = 0


class IrInterpreter:
    def __init__(
        self,
        host_handler: Optional[HostEffectHandler] = None,
        *,
        max_steps: int = 100_000,
    ) -> None:
        self._host_handler = host_handler
        self._max_steps = max_steps

    def execute(
        self,
        fn_ir: IrFunction,
        args: Sequence[object],
        *,
        split_parts: Optional[Mapping[str, IrFunction]] = None,
    ) -> IrRunResult:
        # 若函数已被 IrOpSplitPass 拆分，按状态机驱动调用各 part$N
        parts = split_parts if split_parts is not None else fn_ir.metadata.get("split_parts")
        if fn_ir.metadata.get("is_split_driver") and isinstance(parts, Mapping):
            return self._execute_split_driver(fn_ir, parts, args)
        return self._exec_single(fn_ir, args)

    def _execute_split_driver(
        self,
        driver: IrFunction,
        parts: Mapping[str, IrFunction],
        args: Sequence[object],
    ) -> IrRunResult:
        carrier: dict[int, object] = {}
        for p in driver.params:
            if p.index < len(args):
                carrier[p.val_id] = args[p.index]
        part_order = list(driver.metadata.get("part_order", []))  # type: ignore[arg-type]
        cur_part = str(driver.metadata.get("entry_part", part_order[0] if part_order else ""))
        events: list[HostEvent] = []
        total_steps = 0

        while cur_part and total_steps < self._max_steps:
            part_fn = parts[cur_part]
            entry_lbl = str(carrier.get(-2, part_fn.entry_label))
            part_args: list[object] = []
            part_state_ids = list(part_fn.metadata.get("state_in_ids", []))  # type: ignore[arg-type]
            for sid in part_state_ids:
                part_args.append(carrier.get(sid, 0))
            in_pred_idx = int(part_fn.metadata.get("pred_slot_index", len(part_args) - 1)) if part_fn.metadata.get("uses_pred") else -1
            if 0 <= in_pred_idx < len(part_args):
                part_args[in_pred_idx] = carrier.get(-1, 0)
            prev_lbl = carrier.get(-3)
            res = self._exec_single(part_fn, part_args, shared_carrier=carrier, start_label=entry_lbl, init_prev_label=str(prev_lbl) if prev_lbl is not None else None)
            events.extend(res.events)
            total_steps += res.steps
            if res.exception is not None:
                return IrRunResult(exception=res.exception, events=tuple(events), steps=total_steps)
            nxt = res.return_value
            if isinstance(nxt, dict):
                carrier.update(nxt.get("out", {}))
                if nxt.get("done"):
                    return IrRunResult(return_value=nxt.get("value"), events=tuple(events), steps=total_steps)
                carrier[-3] = nxt.get("from_label")
                carrier[-2] = nxt.get("target_label")
                carrier[-1] = nxt.get("from_block", 0)
                cur_part = str(nxt.get("next_part", ""))
            else:
                return IrRunResult(return_value=nxt, events=tuple(events), steps=total_steps)
        return IrRunResult(exception="SplitDriverExceededMaxSteps", events=tuple(events), steps=total_steps)

    def _exec_single(
        self,
        fn_ir: IrFunction,
        args: Sequence[object],
        *,
        shared_carrier: Optional[dict[int, object]] = None,
        start_label: Optional[str] = None,
        init_prev_label: Optional[str] = None,
    ) -> IrRunResult:
        env: dict[int, object] = dict(shared_carrier) if shared_carrier is not None else {}
        events: list[HostEvent] = []
        steps = 0

        for p in fn_ir.params:
            if shared_carrier is not None and p.val_id in shared_carrier:
                continue
            if p.index < len(args):
                env[p.val_id] = args[p.index]
            else:
                env[p.val_id] = 0

        def _eval_val(vid: int, prev_label: Optional[str], step_memo: dict[int, object], depth: int = 0) -> object:
            if depth > 512:
                raise RuntimeError("IR 表达式求值深度超限")
            node = fn_ir.values[vid]
            if isinstance(node, ConstValue):
                return node.value
            if isinstance(node, (ParamValue, EffectResult)):
                return env.get(vid, 0)
            if isinstance(node, PhiNode):
                if vid in env:
                    return env[vid]
                if prev_label is not None:
                    for src_lbl, src_vid in node.incoming:
                        if src_lbl == prev_label:
                            return _eval_val(src_vid, prev_label, step_memo, depth + 1)
                if node.incoming:
                    return _eval_val(node.incoming[0][1], prev_label, step_memo, depth + 1)
                return 0
            if isinstance(node, PureOp):
                if vid in step_memo:
                    return step_memo[vid]
                res = _eval_pure(node, prev_label, step_memo, depth + 1)
                step_memo[vid] = res
                return res
            return 0

        def _eval_pure(node: PureOp, prev_label: Optional[str], step_memo: dict[int, object], depth: int) -> object:
            bw = max(node.ir_type.bit_width, 1)
            m = _mask(bw)
            op = node.op
            vals = [_eval_val(a, prev_label, step_memo, depth) for a in node.args]
            if op == "add":
                return (int(vals[0]) + int(vals[1])) & m
            if op == "sub":
                return (int(vals[0]) - int(vals[1])) & m
            if op == "mul":
                return (int(vals[0]) * int(vals[1])) & m
            if op == "sdiv":
                b = _sx(int(vals[1]), bw)
                if b == 0:
                    raise ZeroDivisionError("division by zero")
                return int(_sx(int(vals[0]), bw) / b) & m
            if op == "srem":
                a, b = _sx(int(vals[0]), bw), _sx(int(vals[1]), bw)
                if b == 0:
                    raise ZeroDivisionError("rem by zero")
                q = int(a / b)
                return (a - q * b) & m
            if op == "and":
                return (int(vals[0]) & int(vals[1])) & m
            if op == "or":
                return (int(vals[0]) | int(vals[1])) & m
            if op == "xor":
                return (int(vals[0]) ^ int(vals[1])) & m
            if op == "shl":
                return (int(vals[0]) << (int(vals[1]) & (bw - 1))) & m
            if op == "lshr":
                return ((int(vals[0]) & m) >> (int(vals[1]) & (bw - 1))) & m
            if op == "ashr":
                src_bw = max(fn_ir.values[node.args[0]].ir_type.bit_width, 1)
                return (_sx(int(vals[0]), src_bw) >> (int(vals[1]) & (bw - 1))) & m
            if op == "neg":
                return (-int(vals[0])) & m
            if op == "not":
                return (~int(vals[0])) & m
            if op == "trunc":
                return int(vals[0]) & m
            if op == "zext":
                src_bw = max(fn_ir.values[node.args[0]].ir_type.bit_width, 1)
                return (int(vals[0]) & _mask(src_bw)) & m
            if op == "sext":
                src_bw = max(fn_ir.values[node.args[0]].ir_type.bit_width, 1)
                return _sx(int(vals[0]), src_bw) & m
            if op == "select":
                return vals[1] if bool(vals[0]) else vals[2]
            if op.startswith("cmp_"):
                cc = op[4:]
                cmp_bw = max(fn_ir.values[node.args[0]].ir_type.bit_width, 1)
                cm = _mask(cmp_bw)
                ua, ub = int(vals[0]) & cm, int(vals[1]) & cm
                sa, sb = _sx(ua, cmp_bw), _sx(ub, cmp_bw)
                flag = {
                    "e": ua == ub, "ne": ua != ub,
                    "b": ua < ub, "be": ua <= ub, "a": ua > ub, "ae": ua >= ub,
                    "l": sa < sb, "le": sa <= sb, "g": sa > sb, "ge": sa >= sb,
                }[cc]
                return 1 if flag else 0
            raise ValueError(f"不支持的 IR 操作: {op}")

        cur_label = start_label if start_label is not None else fn_ir.entry_label
        prev_label: Optional[str] = init_prev_label
        exit_jumps = fn_ir.metadata.get("exit_jumps", {}) if shared_carrier is not None else {}

        while steps < self._max_steps:
            steps += 1
            if cur_label not in fn_ir.blocks and shared_carrier is not None:
                for info in exit_jumps.values() if isinstance(exit_jumps, dict) else ():
                    if isinstance(info, dict) and info.get("target_label") == cur_label:
                        return IrRunResult(
                            return_value={
                                "done": False,
                                "next_part": info["next_part"],
                                "target_label": cur_label,
                                "from_label": prev_label,
                                "from_block": info.get("from_block", 0),
                                "out": {k: v for k, v in env.items() if isinstance(k, int) and k > 0},
                            },
                            events=tuple(events),
                            steps=steps,
                        )
            blk = fn_ir.blocks[cur_label]
            phi_memo: dict[int, object] = {}
            phi_updates: list[tuple[int, object]] = []
            for phi in blk.phis:
                chosen: object = 0
                if prev_label is not None:
                    for src_lbl, src_vid in phi.incoming:
                        if src_lbl == prev_label:
                            chosen = _eval_val(src_vid, prev_label, phi_memo)
                            break
                elif phi.incoming:
                    chosen = _eval_val(phi.incoming[0][1], prev_label, phi_memo)
                phi_updates.append((phi.val_id, chosen))
            for vid, val in phi_updates:
                env[vid] = val

            blk_memo: dict[int, object] = {}
            for eff in blk.effects:
                eargs = [_eval_val(aid, prev_label, blk_memo) for aid in eff.args]
                if eff.kind == "carrier_write" and shared_carrier is not None:
                    target_id = int(eff.target)
                    shared_carrier[target_id] = eargs[0]
                    continue
                if eff.kind == "carrier_read" and shared_carrier is not None:
                    res = shared_carrier.get(int(eff.target), 0)
                    if eff.result_id is not None:
                        env[eff.result_id] = res
                    continue
                if eff.kind == "nop":
                    continue
                if self._host_handler is not None:
                    res = self._host_handler(eff.kind, eff.target, eargs)
                else:
                    res = 0
                events.append(HostEvent(kind=eff.kind, target=str(eff.target), args=tuple(eargs), result=res))
                if eff.result_id is not None:
                    env[eff.result_id] = res

            term = blk.terminator
            if isinstance(term, Jump):
                prev_label, cur_label = cur_label, term.target
            elif isinstance(term, CondBranch):
                cond = bool(_eval_val(term.cond_id, prev_label, blk_memo))
                prev_label, cur_label = cur_label, (term.true_target if cond else term.false_target)
            elif isinstance(term, Switch):
                val = int(_eval_val(term.value_id, prev_label, blk_memo))
                target = term.default_target
                for case_val, case_lbl in term.cases:
                    if val == case_val:
                        target = case_lbl
                        break
                prev_label, cur_label = cur_label, target
            elif isinstance(term, Return):
                rv = None if term.value_id is None else _eval_val(term.value_id, prev_label, blk_memo)
                if rv is not None and fn_ir.return_type.kind in ("i1", "i8", "i16", "i32", "i64") and not isinstance(rv, dict):
                    rv = _sx(int(rv), fn_ir.return_type.bit_width)
                if shared_carrier is not None:
                    return IrRunResult(return_value={"done": True, "value": rv, "out": {k: v for k, v in env.items() if isinstance(k, int) and k > 0}}, events=tuple(events), steps=steps)
                return IrRunResult(return_value=rv, events=tuple(events), steps=steps)
            elif isinstance(term, Throw):
                ev = _eval_val(term.value_id, prev_label, blk_memo)
                return IrRunResult(exception=str(ev), events=tuple(events), steps=steps)
            else:
                return IrRunResult(exception=f"UnknownTerminator:{term}", events=tuple(events), steps=steps)

        return IrRunResult(exception="MaxStepsExceeded", events=tuple(events), steps=steps)
