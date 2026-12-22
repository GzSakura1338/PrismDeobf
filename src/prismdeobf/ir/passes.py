from __future__ import annotations

from collections import Counter
from typing import Mapping, Optional

from prismdeobf.analysis import KnownBitsDomain, KnownBitsValue
from prismdeobf.api.ir import (
    CondBranch,
    ConstValue,
    Effect,
    IrBlock,
    IrFunction,
    IrTransactionOptions,
    Jump,
    ParamValue,
    PhiNode,
    PureOp,
    Return,
    Switch,
    Throw,
)
from prismdeobf.api.model import NativeSession
from prismdeobf.api.spi import PassConfig, PassMetadata, PassResult, PipelinePhase

from .builder import clone_ir_function, replace_all_uses, value_refs_in_block


def estimate_jvm_code_bytes(fn_ir: IrFunction) -> int:
    total = 0
    for val in fn_ir.values.values():
        if isinstance(val, ConstValue):
            total += 3
        elif isinstance(val, PureOp):
            total += 4 + len(val.args) * 2
    for blk in fn_ir.blocks.values():
        total += len(blk.effects) * 6
        term = blk.terminator
        if isinstance(term, Switch):
            total += 12 + len(term.cases) * 8
        else:
            total += 4
    return total


def _reachable_blocks(fn_ir: IrFunction) -> set[str]:
    seen: set[str] = set()
    stack = [fn_ir.entry_label]
    while stack:
        lbl = stack.pop()
        if lbl in seen or lbl not in fn_ir.blocks:
            continue
        seen.add(lbl)
        term = fn_ir.blocks[lbl].terminator
        if isinstance(term, Jump):
            stack.append(term.target)
        elif isinstance(term, CondBranch):
            stack.extend((term.true_target, term.false_target))
        elif isinstance(term, Switch):
            stack.extend(t for _c, t in term.cases)
            stack.append(term.default_target)
    return seen


def _prune_unreachable(fn_ir: IrFunction) -> int:
    reach = _reachable_blocks(fn_ir)
    dead = [lbl for lbl in fn_ir.blocks if lbl not in reach]
    for lbl in dead:
        del fn_ir.blocks[lbl]
    for blk in fn_ir.blocks.values():
        new_phis: list[PhiNode] = []
        for phi in blk.phis:
            kept = tuple((p, v) for p, v in phi.incoming if p in reach)
            if kept != phi.incoming:
                updated = PhiNode(phi.val_id, phi.ir_type, kept)
                fn_ir.values[phi.val_id] = updated
                new_phis.append(updated)
            else:
                new_phis.append(phi)
        blk.phis = new_phis
    return len(dead)


def _use_counts(fn_ir: IrFunction) -> Counter[int]:
    uses: Counter[int] = Counter()
    for val in fn_ir.values.values():
        if isinstance(val, PureOp):
            for aid in val.args:
                uses[aid] += 1
        elif isinstance(val, PhiNode):
            for _p, aid in val.incoming:
                uses[aid] += 1
    for blk in fn_ir.blocks.values():
        for eff in blk.effects:
            for aid in eff.args:
                uses[aid] += 1
        term = blk.terminator
        if isinstance(term, CondBranch):
            uses[term.cond_id] += 1
        elif isinstance(term, Switch):
            uses[term.value_id] += 1
        elif isinstance(term, Return) and term.value_id is not None:
            uses[term.value_id] += 1
        elif isinstance(term, Throw):
            uses[term.value_id] += 1
    return uses


class IrConstAndKnownBitsFoldPass:
    pass_id = "ir.const-and-knownbits-fold"

    def transform_ir(self, session: NativeSession, fn_ir: IrFunction) -> bool:
        dom = KnownBitsDomain()

        def _mutate(ir: IrFunction) -> None:
            kb: dict[int, KnownBitsValue] = {}
            for vid, val in sorted(ir.values.items()):
                bw = max(val.ir_type.bit_width, 1)
                if isinstance(val, ConstValue) and isinstance(val.value, int):
                    kb[vid] = dom.constant(val.value, bw)
                elif isinstance(val, ParamValue):
                    kb[vid] = dom.top(bw)
                elif isinstance(val, PureOp):
                    args_kb = [kb.get(a, dom.top(max(ir.values[a].ir_type.bit_width, 1))) for a in val.args]
                    if val.op in ("add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr") and len(args_kb) == 2:
                        res_kb = dom.binary(val.op, args_kb[0], args_kb[1])
                    elif val.op in ("neg", "not") and len(args_kb) == 1:
                        res_kb = dom.unary(val.op, args_kb[0])
                    elif val.op == "trunc" and len(args_kb) == 1:
                        res_kb = dom.trunc(args_kb[0], bw)
                    elif val.op == "zext" and len(args_kb) == 1:
                        res_kb = dom.zext(args_kb[0], bw)
                    elif val.op == "sext" and len(args_kb) == 1:
                        res_kb = dom.sext(args_kb[0], bw)
                    elif val.op.startswith("cmp_") and len(args_kb) == 2:
                        cmp_res = dom.compare(val.op[4:], args_kb[0], args_kb[1])
                        res_kb = dom.constant(1 if cmp_res else 0, 1) if cmp_res is not None else dom.top(1)
                    else:
                        res_kb = dom.top(bw)
                    kb[vid] = res_kb
                    c = res_kb.as_constant()
                    if c is not None:
                        ir.values[vid] = ConstValue(vid, val.ir_type, c)
                else:
                    kb[vid] = dom.top(bw)

            for lbl in list(ir.blocks):
                blk = ir.blocks[lbl]
                if isinstance(blk.terminator, CondBranch):
                    cv = kb.get(blk.terminator.cond_id)
                    if cv is not None and cv.is_constant():
                        take = bool(cv.as_constant())
                        blk.terminator = Jump(blk.terminator.true_target if take else blk.terminator.false_target)
                elif isinstance(blk.terminator, Switch):
                    sv = kb.get(blk.terminator.value_id)
                    if sv is not None and sv.is_constant():
                        val_c = sv.as_constant()
                        tgt = blk.terminator.default_target
                        for case_v, case_l in blk.terminator.cases:
                            if val_c == case_v:
                                tgt = case_l
                                break
                        blk.terminator = Jump(tgt)

            _prune_unreachable(ir)

        return session.transactions.mutate_ir(fn_ir, IrTransactionOptions(self.pass_id, True), _mutate).changed


class IrHostNormalizePass:
    pass_id = "ir.host-jni-normalize"

    def transform_ir(self, session: NativeSession, fn_ir: IrFunction) -> bool:
        def _mutate(ir: IrFunction) -> None:
            uses = _use_counts(ir)
            for blk in ir.blocks.values():
                cleaned: list[Effect] = []
                for eff in blk.effects:
                    if eff.kind == "nop":
                        continue
                    if eff.kind == "host_resolve" and eff.result_id is not None and uses[eff.result_id] == 0:
                        continue
                    cleaned.append(eff)
                blk.effects = cleaned

        return session.transactions.mutate_ir(fn_ir, IrTransactionOptions(self.pass_id, True), _mutate).changed


class IrStackForwardingPass:
    pass_id = "ir.stack-forwarding"

    def transform_ir(self, session: NativeSession, fn_ir: IrFunction) -> bool:
        def _mutate(ir: IrFunction) -> None:
            uses = _use_counts(ir)
            forwarded = sorted(
                vid for vid, val in ir.values.items()
                if isinstance(val, PureOp) and uses[vid] == 1
            )
            if ir.metadata.get("stack_forwarded_ids") != forwarded:
                ir.metadata["stack_forwarded_ids"] = forwarded

        return session.transactions.mutate_ir(fn_ir, IrTransactionOptions(self.pass_id, True), _mutate).changed


class IrLivenessColoringPass:
    pass_id = "ir.liveness-coloring"

    def transform_ir(self, session: NativeSession, fn_ir: IrFunction) -> bool:
        def _mutate(ir: IrFunction) -> None:
            forwarded = set(ir.metadata.get("stack_forwarded_ids", []))  # type: ignore[arg-type]
            block_uses: dict[str, set[int]] = {}
            block_defs: dict[str, set[int]] = {}
            succs: dict[str, list[str]] = {}

            for lbl, blk in ir.blocks.items():
                refs = set(value_refs_in_block(blk))
                defs = {p.val_id for p in blk.phis} | {e.result_id for e in blk.effects if e.result_id is not None}
                block_uses[lbl] = refs - defs
                block_defs[lbl] = defs
                term = blk.terminator
                if isinstance(term, Jump):
                    succs[lbl] = [term.target]
                elif isinstance(term, CondBranch):
                    succs[lbl] = [term.true_target, term.false_target]
                elif isinstance(term, Switch):
                    succs[lbl] = [t for _c, t in term.cases] + [term.default_target]
                else:
                    succs[lbl] = []

            live_in: dict[str, set[int]] = {lbl: set() for lbl in ir.blocks}
            live_out: dict[str, set[int]] = {lbl: set() for lbl in ir.blocks}
            changed = True
            while changed:
                changed = False
                for lbl in ir.blocks:
                    new_out: set[int] = set()
                    for s in succs[lbl]:
                        if s in live_in:
                            new_out.update(live_in[s])
                    new_in = block_uses[lbl] | (new_out - block_defs[lbl])
                    if new_out != live_out[lbl] or new_in != live_in[lbl]:
                        live_out[lbl] = new_out
                        live_in[lbl] = new_in
                        changed = True

            # 构建干涉图并着色（保留参数槽位）
            alloc: dict[int, int] = {}
            param_slots = len(ir.params)
            for p in ir.params:
                alloc[p.val_id] = p.index

            interference: dict[int, set[int]] = {}
            for lbl in ir.blocks:
                live = sorted(live_in[lbl] | live_out[lbl] | block_defs[lbl])
                for a in live:
                    interference.setdefault(a, set()).update(b for b in live if b != a)

            candidates = sorted(
                vid for vid, val in ir.values.items()
                if vid not in alloc and vid not in forwarded and not isinstance(val, ConstValue)
            )
            for vid in candidates:
                used_slots = {alloc[n] for n in interference.get(vid, set()) if n in alloc}
                slot = param_slots
                while slot in used_slots:
                    slot += 1
                alloc[vid] = slot

            if ir.metadata.get("slot_allocation") != alloc:
                ir.metadata["slot_allocation"] = alloc

        return session.transactions.mutate_ir(fn_ir, IrTransactionOptions(self.pass_id, True), _mutate).changed


class IrPeepholePass:
    pass_id = "ir.peephole"

    def transform_ir(self, session: NativeSession, fn_ir: IrFunction) -> bool:
        def _mutate(ir: IrFunction) -> None:
            for vid in sorted(list(ir.values)):
                val = ir.values[vid]
                if not isinstance(val, PureOp):
                    continue
                bw = max(val.ir_type.bit_width, 1)
                full_mask = (1 << bw) - 1
                if len(val.args) == 2:
                    a_id, b_id = val.args
                    av, bv = ir.values.get(a_id), ir.values.get(b_id)
                    if val.op in ("xor", "or", "add", "sub", "shl", "lshr", "ashr") and isinstance(bv, ConstValue) and bv.value == 0:
                        replace_all_uses(ir, vid, a_id)
                        continue
                    if val.op in ("xor", "or", "add") and isinstance(av, ConstValue) and av.value == 0:
                        replace_all_uses(ir, vid, b_id)
                        continue
                    if val.op == "mul" and isinstance(bv, ConstValue) and bv.value == 1:
                        replace_all_uses(ir, vid, a_id)
                        continue
                    if val.op == "and" and isinstance(bv, ConstValue) and isinstance(bv.value, int) and (bv.value & full_mask) == full_mask:
                        replace_all_uses(ir, vid, a_id)
                        continue
                    # (x ^ k) ^ k -> x
                    if val.op == "xor" and isinstance(av, PureOp) and av.op == "xor" and len(av.args) == 2:
                        k1 = ir.values.get(av.args[1])
                        if isinstance(k1, ConstValue) and isinstance(bv, ConstValue) and k1.value == bv.value:
                            replace_all_uses(ir, vid, av.args[0])
                            continue
                elif len(val.args) == 1 and val.op in ("sext", "zext", "trunc"):
                    src = ir.values.get(val.args[0])
                    if src is not None and src.ir_type == val.ir_type:
                        replace_all_uses(ir, vid, src.val_id)

            # 单跳转空块折叠（不得折叠被任何 PhiNode 引用的前驱块，以免丢失 SSA 回边/汇合值）
            phi_preds = {
                src_lbl
                for blk in ir.blocks.values()
                for phi in blk.phis
                for src_lbl, _vid in phi.incoming
            }
            forward: dict[str, str] = {}
            for lbl, blk in ir.blocks.items():
                if (
                    lbl != ir.entry_label
                    and lbl not in phi_preds
                    and not blk.phis
                    and not blk.effects
                    and isinstance(blk.terminator, Jump)
                    and blk.terminator.target != lbl
                ):
                    forward[lbl] = blk.terminator.target
            if forward:
                def _chase(target: str) -> str:
                    seen: set[str] = set()
                    while target in forward and target not in seen:
                        seen.add(target)
                        target = forward[target]
                    return target

                for blk in ir.blocks.values():
                    t = blk.terminator
                    if isinstance(t, Jump):
                        blk.terminator = Jump(_chase(t.target))
                    elif isinstance(t, CondBranch):
                        blk.terminator = CondBranch(t.cond_id, _chase(t.true_target), _chase(t.false_target))
                    elif isinstance(t, Switch):
                        blk.terminator = Switch(t.value_id, tuple((c, _chase(x)) for c, x in t.cases), _chase(t.default_target))
                _prune_unreachable(ir)

        return session.transactions.mutate_ir(fn_ir, IrTransactionOptions(self.pass_id, True), _mutate).changed


class IrOpSplitPass:
    pass_id = "ir.opsplit-64kb"

    def __init__(self, max_code_bytes: int = 60_000, blocks_per_part: int = 2) -> None:
        self.max_code_bytes = max_code_bytes
        self.blocks_per_part = max(blocks_per_part, 1)

    def transform_ir(self, session: NativeSession, fn_ir: IrFunction) -> bool:
        if fn_ir.metadata.get("is_split_driver"):
            return False
        est = estimate_jvm_code_bytes(fn_ir)
        if est <= self.max_code_bytes or len(fn_ir.blocks) <= 1:
            return False

        def _mutate(ir: IrFunction) -> None:
            ordered_labels = [ir.entry_label] + sorted(lbl for lbl in ir.blocks if lbl != ir.entry_label)
            groups: list[list[str]] = [
                ordered_labels[i:i + self.blocks_per_part]
                for i in range(0, len(ordered_labels), self.blocks_per_part)
            ]
            if len(groups) <= 1:
                return
            lbl_to_part: dict[str, str] = {}
            part_names: list[str] = []
            for idx, grp in enumerate(groups):
                pname = f"{ir.name}$part${idx}"
                part_names.append(pname)
                for lbl in grp:
                    lbl_to_part[lbl] = pname

            lbl_to_id = {lbl: idx for idx, lbl in enumerate(ordered_labels)}
            parts: dict[str, IrFunction] = {}
            for idx, grp in enumerate(groups):
                pname = part_names[idx]
                p_ir = clone_ir_function(ir)
                p_ir.name = pname
                p_ir.entry_label = grp[0]
                grp_set = set(grp)
                # 收集所有跨组边，转换为返回 dict 交由驱动调度
                new_blocks: dict[str, IrBlock] = {}
                for lbl in grp:
                    blk = p_ir.blocks[lbl]
                    new_blocks[lbl] = blk
                    t = blk.terminator
                    targets: list[str] = []
                    if isinstance(t, Jump):
                        targets.append(t.target)
                    elif isinstance(t, CondBranch):
                        targets.extend((t.true_target, t.false_target))
                    elif isinstance(t, Switch):
                        targets.extend(x for _c, x in t.cases)
                        targets.append(t.default_target)
                    for tgt in targets:
                        if tgt not in grp_set and tgt in lbl_to_part:
                            p_ir.metadata.setdefault("exit_jumps", {})[f"{lbl}->{tgt}"] = {
                                "target_label": tgt,
                                "next_part": lbl_to_part[tgt],
                                "from_block": lbl_to_id[lbl],
                            }
                p_ir.blocks = new_blocks
                p_ir.metadata["part_labels"] = list(grp)
                p_ir.metadata["part_index"] = idx
                parts[pname] = p_ir

            ir.metadata["is_split_driver"] = True
            ir.metadata["part_order"] = part_names
            ir.metadata["entry_part"] = part_names[0]
            ir.metadata["split_plan"] = {
                "estimated_bytes": est,
                "threshold": self.max_code_bytes,
                "part_order": part_names,
                "entry_part": part_names[0],
                "block_to_part": lbl_to_part,
            }
            ir.metadata["split_parts"] = parts

        return session.transactions.mutate_ir(fn_ir, IrTransactionOptions(self.pass_id, True), _mutate).changed


class _IrPassAdapterFactory:
    def __init__(self, pass_id: str, maker, *, run_after: tuple[str, ...] = (), description: str = "") -> None:
        self._meta = PassMetadata(
            pass_id=pass_id,
            phase=PipelinePhase.LIFT_AND_OPT,
            run_after=frozenset(run_after),
            description=description,
        )
        self._maker = maker

    def metadata(self) -> PassMetadata:
        return self._meta

    def create(self, config: PassConfig):
        ir_pass = self._maker(config)

        class _Runner:
            def execute(self, session: NativeSession) -> PassResult:
                changed = 0
                for fn in session.functions():
                    if fn.ir_module is not None and ir_pass.transform_ir(session, fn.ir_module):
                        fn.bump_revision()
                        changed += 1
                return PassResult.changed(changed, f"{ir_pass.pass_id} 更新 {changed} 个函数")

        return _Runner()


def make_ir_pass_factories() -> list[_IrPassAdapterFactory]:
    return [
        _IrPassAdapterFactory("ir.const-and-knownbits-fold", lambda _c: IrConstAndKnownBitsFoldPass(), description="常量与 KnownBits 位掩码折叠"),
        _IrPassAdapterFactory("ir.host-jni-normalize", lambda _c: IrHostNormalizePass(), run_after=("ir.const-and-knownbits-fold",), description="JNI 宿主调用规整"),
        _IrPassAdapterFactory("ir.peephole", lambda _c: IrPeepholePass(), run_after=("ir.const-and-knownbits-fold",), description="IR 窥孔化简与空块折叠"),
        _IrPassAdapterFactory("ir.stack-forwarding", lambda _c: IrStackForwardingPass(), run_after=("ir.peephole",), description="单用纯值操作数栈直传"),
        _IrPassAdapterFactory("ir.liveness-coloring", lambda _c: IrLivenessColoringPass(), run_after=("ir.stack-forwarding",), description="活跃变量图着色槽位压缩"),
        _IrPassAdapterFactory(
            "ir.opsplit-64kb",
            lambda c: IrOpSplitPass(
                max_code_bytes=int(c.get("max_code_bytes", 60_000)),
                blocks_per_part=int(c.get("blocks_per_part", 2)),
            ),
            run_after=("ir.liveness-coloring",),
            description="64KB 方法体积超限拆分规划",
        ),
    ]
