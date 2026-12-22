from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

from prismdeobf.api.arch import InsnView, MemOperand, OperandKind, RegSlice
from prismdeobf.api.ir import ConstValue, Effect, IrFunction, IrValue, ParamValue, PureOp
from prismdeobf.api.spi import MatchHit


class NativeMatch:
    def __init__(self, predicate: Callable[[InsnView, dict[str, Any]], bool]) -> None:
        self._pred = predicate
        self._capture_name: Optional[str] = None
        self._extra_preds: list[Callable[[MatchHit], bool]] = []

    def _match_one(self, insn: InsnView, caps: dict[str, Any]) -> bool:
        ok = self._pred(insn, caps)
        if ok and self._capture_name is not None:
            caps[self._capture_name] = insn
        return ok

    def capture(self, name: str) -> NativeMatch:
        self._capture_name = name
        return self

    def where(self, pred: Callable[[MatchHit], bool]) -> NativeMatch:
        self._extra_preds.append(pred)
        return self

    @classmethod
    def any(cls) -> NativeMatch:
        return cls(lambda _ins, _caps: True)

    @classmethod
    def insn(cls, *mnemonics: str) -> NativeMatch:
        wanted = {m.lower() for m in mnemonics}
        return cls(lambda ins, _caps: ins.mnemonic in wanted)

    def dst_reg(self, name_or_capture: str, *, exact: Optional[str] = None) -> NativeMatch:
        prev = self._pred

        def _check(ins: InsnView, caps: dict[str, Any]) -> bool:
            if not prev(ins, caps) or not ins.operands:
                return False
            kind, val = ins.operands[0]
            if kind != OperandKind.REG or not isinstance(val, RegSlice):
                return False
            if exact is not None and val.name != exact:
                return False
            if name_or_capture in caps:
                prev_reg = caps[name_or_capture]
                return isinstance(prev_reg, RegSlice) and prev_reg.parent_id == val.parent_id
            caps[name_or_capture] = val
            return True

        return NativeMatch(_check)

    def src_mem(
        self,
        *,
        base_reg: Optional[str] = None,
        disp: Optional[int] = None,
        disp_capture: Optional[str] = None,
        op_index: int = 1,
    ) -> NativeMatch:
        prev = self._pred

        def _check(ins: InsnView, caps: dict[str, Any]) -> bool:
            if not prev(ins, caps) or len(ins.operands) <= op_index:
                return False
            kind, val = ins.operands[op_index]
            if kind != OperandKind.MEM or not isinstance(val, MemOperand):
                return False
            if disp is not None and val.disp != disp:
                return False
            if base_reg is not None:
                if val.base is None:
                    return False
                if base_reg in caps:
                    prev_reg = caps[base_reg]
                    if not (isinstance(prev_reg, RegSlice) and prev_reg.parent_id == val.base.parent_id):
                        return False
                else:
                    caps[base_reg] = val.base
            if disp_capture is not None:
                caps[disp_capture] = val.disp
            return True

        return NativeMatch(_check)

    def op0_mem(self, *, base_reg: Optional[str] = None, disp: Optional[int] = None, disp_capture: Optional[str] = None) -> NativeMatch:
        return self.src_mem(base_reg=base_reg, disp=disp, disp_capture=disp_capture, op_index=0)

    def op_imm(self, value: Optional[int] = None, *, op_index: int = 1, capture: Optional[str] = None) -> NativeMatch:
        prev = self._pred

        def _check(ins: InsnView, caps: dict[str, Any]) -> bool:
            if not prev(ins, caps) or len(ins.operands) <= op_index:
                return False
            kind, val = ins.operands[op_index]
            if kind != OperandKind.IMM:
                return False
            ival = int(val)
            if value is not None and ival != value:
                return False
            if capture is not None:
                caps[capture] = ival
            return True

        return NativeMatch(_check)

    @classmethod
    def seq(cls, *steps: NativeMatch) -> _NativeSeqMatch:
        return _NativeSeqMatch(steps)

    def find_all(self, insns: Sequence[InsnView]) -> list[MatchHit]:
        hits: list[MatchHit] = []
        for ins in insns:
            caps: dict[str, Any] = {}
            if self._match_one(ins, caps):
                hit = MatchHit(items=(ins,), captures=caps)
                if all(p(hit) for p in self._extra_preds):
                    hits.append(hit)
        return hits


class _NativeSeqMatch:
    def __init__(self, steps: tuple[NativeMatch, ...]) -> None:
        self._steps = steps
        self._max_gap = 0
        self._skip_nops = False
        self._capture_name: Optional[str] = None
        self._extra_preds: list[Callable[[MatchHit], bool]] = []

    def allow_interleaved(self, max_gap: int = 4) -> _NativeSeqMatch:
        self._max_gap = max_gap
        return self

    def skip_nops(self) -> _NativeSeqMatch:
        self._skip_nops = True
        return self

    def capture(self, name: str) -> _NativeSeqMatch:
        self._capture_name = name
        return self

    def where(self, pred: Callable[[MatchHit], bool]) -> _NativeSeqMatch:
        self._extra_preds.append(pred)
        return self

    def find_all(self, insns: Sequence[InsnView]) -> list[MatchHit]:
        hits: list[MatchHit] = []
        if not self._steps:
            return hits
        n = len(insns)
        for i in range(n):
            caps: dict[str, Any] = {}
            matched_items: list[InsnView] = []
            if not self._steps[0]._match_one(insns[i], caps):
                continue
            matched_items.append(insns[i])
            pos = i
            ok = True
            for step in self._steps[1:]:
                found = False
                gap_used = 0
                cur = pos + 1
                while cur < n and gap_used <= self._max_gap:
                    cand = insns[cur]
                    if self._skip_nops and cand.mnemonic == "nop":
                        cur += 1
                        continue
                    trial = dict(caps)
                    if step._match_one(cand, trial):
                        caps = trial
                        matched_items.append(cand)
                        pos = cur
                        found = True
                        break
                    gap_used += 1
                    cur += 1
                if not found:
                    ok = False
                    break
            if ok:
                if self._capture_name is not None:
                    caps[self._capture_name] = tuple(matched_items)
                hit = MatchHit(items=tuple(matched_items), captures=caps)
                if all(p(hit) for p in self._extra_preds):
                    hits.append(hit)
        return hits


class IrMatch:
    def __init__(self, predicate: Callable[[IrFunction, IrValue, dict[str, Any]], bool]) -> None:
        self._pred = predicate
        self._capture_name: Optional[str] = None
        self._extra_preds: list[Callable[[MatchHit], bool]] = []

    def capture(self, name: str) -> IrMatch:
        self._capture_name = name
        return self

    def where(self, pred: Callable[[MatchHit], bool]) -> IrMatch:
        self._extra_preds.append(pred)
        return self

    def _match_val(self, fn_ir: IrFunction, val: IrValue, caps: dict[str, Any]) -> bool:
        ok = self._pred(fn_ir, val, caps)
        if ok and self._capture_name is not None:
            if isinstance(val, ConstValue) and isinstance(val.value, int):
                caps[self._capture_name] = val.value
            else:
                caps[self._capture_name] = val
            caps[f"__id__{self._capture_name}"] = val.val_id
        return ok

    @classmethod
    def any(cls) -> IrMatch:
        return cls(lambda _fn, _v, _c: True)

    @classmethod
    def const(cls, value: Optional[int] = None) -> IrMatch:
        def _p(_fn: IrFunction, v: IrValue, _c: dict[str, Any]) -> bool:
            if not isinstance(v, ConstValue):
                return False
            return value is None or v.value == value
        return cls(_p)

    @classmethod
    def param(cls, index: Optional[int] = None) -> IrMatch:
        def _p(_fn: IrFunction, v: IrValue, _c: dict[str, Any]) -> bool:
            return isinstance(v, ParamValue) and (index is None or v.index == index)
        return cls(_p)

    @classmethod
    def op(cls, op_name: str, *, args: Optional[Sequence[IrMatch]] = None, left: Optional[IrMatch] = None, right: Optional[IrMatch] = None, src: Optional[IrMatch] = None) -> IrMatch:
        def _p(fn_ir: IrFunction, v: IrValue, caps: dict[str, Any]) -> bool:
            if not isinstance(v, PureOp) or v.op != op_name:
                return False
            if src is not None:
                if len(v.args) != 1 or v.args[0] not in fn_ir.values:
                    return False
                return src._match_val(fn_ir, fn_ir.values[v.args[0]], caps)
            if left is not None and right is not None:
                if len(v.args) != 2:
                    return False
                if v.args[0] not in fn_ir.values or v.args[1] not in fn_ir.values:
                    return False
                return (
                    left._match_val(fn_ir, fn_ir.values[v.args[0]], caps)
                    and right._match_val(fn_ir, fn_ir.values[v.args[1]], caps)
                )
            if args is not None:
                if len(v.args) != len(args):
                    return False
                return all(
                    aid in fn_ir.values and m._match_val(fn_ir, fn_ir.values[aid], caps)
                    for aid, m in zip(v.args, args)
                )
            return True

        return cls(_p)

    def find_all(self, fn_ir: IrFunction) -> list[MatchHit]:
        hits: list[MatchHit] = []
        for vid in sorted(fn_ir.values):
            val = fn_ir.values[vid]
            caps: dict[str, Any] = {}
            if self._match_val(fn_ir, val, caps):
                hit = MatchHit(items=(val,), captures=caps, node_id=vid)
                if all(p(hit) for p in self._extra_preds):
                    hits.append(hit)
        return hits

    @staticmethod
    def find_effects(fn_ir: IrFunction, kind: str) -> list[Effect]:
        out: list[Effect] = []
        for label in sorted(fn_ir.blocks):
            for eff in fn_ir.blocks[label].effects:
                if eff.kind == kind:
                    out.append(eff)
        return out
