from __future__ import annotations

from typing import Optional

from .types import (
    MASK32,
    MASK64,
    PRIM_TO_BOX,
    _class_to_desc,
    _dconst,
    _desc_to_internal,
    _fconst,
    _iconst,
    _is_ref,
    _is_wide,
    _lconst,
    _load_op,
    _merge_types,
    _norm_type,
    _store_op,
)


class ExprEmitMixin:
    """负责 MethodLifter 的常量、类型强转、表达式求值与条件分支字节码发射。"""

    def _emit_default_val(self, t: str) -> None:
        if _is_ref(t):
            self.insns.append({"op": "INSN", "opcode": "ACONST_NULL"})
        elif t == "J":
            self.insns.append({"op": "INSN", "opcode": "LCONST_0"})
        elif t == "F":
            self.insns.append({"op": "INSN", "opcode": "FCONST_0"})
        elif t == "D":
            self.insns.append({"op": "INSN", "opcode": "DCONST_0"})
        else:
            self.insns.append({"op": "INSN", "opcode": "ICONST_0"})

    def _emit_prologue_inits(self) -> None:
        if self.caught_slot is not None:
            self.insns.append({"op": "INSN", "opcode": "ACONST_NULL"})
            self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": self.caught_slot})
        for p, slot in self.phi_slots.items():
            t = self.phi_types[p]
            self._emit_default_val(t)
            self.insns.append({"op": "VAR", "opcode": _store_op(t), "var": slot})
        for p in sorted(self.dual_phis):
            rt, pt = self.dual_phis[p]
            self.insns.append({"op": "INSN", "opcode": "ACONST_NULL"})
            self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": self.phi_ref_slots[p]})
            self._emit_default_val(pt)
            self.insns.append({"op": "VAR", "opcode": _store_op(pt), "var": self.phi_prim_slots[p]})
        for cid, slot in self.val_slots.items():
            t = self.ref_types.get(cid, "Ljava/lang/Object;")
            self._emit_default_val(t)
            self.insns.append({"op": "VAR", "opcode": _store_op(t), "var": slot})
        for slot in (*self.obj_slots.values(), *self.arr_slots.values(), *self.box_slots.values()):
            self.insns.append({"op": "INSN", "opcode": "ACONST_NULL"})
            self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": slot})

    def _coerce(self, have: str, want: str) -> None:
        if want == "ANY":
            return
        hn = _norm_type(have)
        wn = _norm_type(want)
        if hn == wn:
            return
        if _is_ref(wn):
            if hn == "NULL":
                return
            if _is_ref(hn):
                if wn != "Ljava/lang/Object;":
                    self.insns.append({"op": "TYPE", "opcode": "CHECKCAST", "desc": _desc_to_internal(wn)})
                return
            if hn in PRIM_TO_BOX:
                box = PRIM_TO_BOX[hn]
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": box, "name": "valueOf", "desc": f"({hn})L{box};"})
                if wn not in ("Ljava/lang/Object;", f"L{box};"):
                    self.insns.append({"op": "TYPE", "opcode": "CHECKCAST", "desc": _desc_to_internal(wn)})
                return
        if wn == "I":
            if hn == "J":
                self.insns.append({"op": "INSN", "opcode": "L2I"})
            elif hn == "F":
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Float", "name": "floatToRawIntBits", "desc": "(F)I"})
            elif hn == "D":
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Double", "name": "doubleToRawLongBits", "desc": "(D)J"})
                self.insns.append({"op": "INSN", "opcode": "L2I"})
            elif _is_ref(hn):
                self.insns.append({"op": "TYPE", "opcode": "CHECKCAST", "desc": "java/lang/Integer"})
                self.insns.append({"op": "METHOD", "opcode": "INVOKEVIRTUAL", "owner": "java/lang/Integer", "name": "intValue", "desc": "()I"})
            if want == "Z":
                self.insns.append({"op": "INSN", "opcode": "ICONST_1"})
                self.insns.append({"op": "INSN", "opcode": "IAND"})
            elif want == "B":
                self.insns.append({"op": "INSN", "opcode": "I2B"})
            elif want == "C":
                self.insns.append({"op": "INSN", "opcode": "I2C"})
            elif want == "S":
                self.insns.append({"op": "INSN", "opcode": "I2S"})
            return
        if wn == "J":
            if hn == "I":
                self.insns.append({"op": "INSN", "opcode": "I2L"})
            elif hn == "F":
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Float", "name": "floatToRawIntBits", "desc": "(F)I"})
                self.insns.append({"op": "INSN", "opcode": "I2L"})
                self.insns.append({"op": "LDC", "t": "J", "v": 0xFFFFFFFF})
                self.insns.append({"op": "INSN", "opcode": "LAND"})
            elif hn == "D":
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Double", "name": "doubleToRawLongBits", "desc": "(D)J"})
            elif _is_ref(hn):
                self.insns.append({"op": "TYPE", "opcode": "CHECKCAST", "desc": "java/lang/Long"})
                self.insns.append({"op": "METHOD", "opcode": "INVOKEVIRTUAL", "owner": "java/lang/Long", "name": "longValue", "desc": "()J"})
            return
        if wn == "F":
            if hn == "I":
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Float", "name": "intBitsToFloat", "desc": "(I)F"})
            elif hn == "J":
                self.insns.append({"op": "INSN", "opcode": "L2I"})
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Float", "name": "intBitsToFloat", "desc": "(I)F"})
            elif hn == "D":
                self.insns.append({"op": "INSN", "opcode": "D2F"})
            elif _is_ref(hn):
                self.insns.append({"op": "TYPE", "opcode": "CHECKCAST", "desc": "java/lang/Float"})
                self.insns.append({"op": "METHOD", "opcode": "INVOKEVIRTUAL", "owner": "java/lang/Float", "name": "floatValue", "desc": "()F"})
            return
        if wn == "D":
            if hn == "J":
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Double", "name": "longBitsToDouble", "desc": "(J)D"})
            elif hn == "I":
                self.insns.append({"op": "INSN", "opcode": "I2L"})
                self.insns.append({"op": "LDC", "t": "J", "v": 0xFFFFFFFF})
                self.insns.append({"op": "INSN", "opcode": "LAND"})
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Double", "name": "longBitsToDouble", "desc": "(J)D"})
            elif hn == "F":
                self.insns.append({"op": "INSN", "opcode": "F2D"})
            elif _is_ref(hn):
                self.insns.append({"op": "TYPE", "opcode": "CHECKCAST", "desc": "java/lang/Double"})
                self.insns.append({"op": "METHOD", "opcode": "INVOKEVIRTUAL", "owner": "java/lang/Double", "name": "doubleValue", "desc": "()D"})
            return
        raise RuntimeError(f"无法转换类型 {have} -> {want}")

    def _emit_const(self, v: int, want: str) -> str:
        wn = _norm_type(want)
        if _is_ref(wn):
            if (v & MASK64) == 0:
                self.insns.append({"op": "INSN", "opcode": "ACONST_NULL"})
                return "NULL"
            _lconst(self.insns, v)
            self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "valueOf", "desc": "(J)Ljava/lang/Long;"})
            if wn not in ("Ljava/lang/Object;", "Ljava/lang/Long;"):
                self.insns.append({"op": "TYPE", "opcode": "CHECKCAST", "desc": _desc_to_internal(wn)})
            return "Ljava/lang/Long;"
        if wn == "J":
            _lconst(self.insns, v)
            return "J"
        if wn == "F":
            _fconst(self.insns, v)
            return "F"
        if wn == "D":
            _dconst(self.insns, v)
            return "D"
        _iconst(self.insns, v)
        return "I"

    def _emit_zext_to_j_if_needed(self, have: str, want: str) -> str:
        if _norm_type(want) == "J" and have == "I":
            self.insns.append({"op": "INSN", "opcode": "I2L"})
            self.insns.append({"op": "LDC", "t": "J", "v": 0xFFFFFFFF})
            self.insns.append({"op": "INSN", "opcode": "LAND"})
            return "J"
        return have

    def _reset_block_cache(self, blk_obj: object) -> None:
        self.block_pool_cache = {}
        for k in self.reusable_used:
            self.reusable_used[k] = 0
        refs: dict[int, int] = {}

        def count(o: object) -> None:
            if isinstance(o, dict):
                if o.get("k") == "pool":
                    pid = int(o["id"])
                    refs[pid] = refs.get(pid, 0) + 1
                    if refs[pid] == 1:
                        count(self.pool[pid])
                    return
                for kk, vv in o.items():
                    if kk != "k":
                        count(vv)
            elif isinstance(o, list):
                for it in o:
                    count(it)

        count(blk_obj)
        self.block_pool_refs = refs

    def _alloc_block_tmp(self, t: str) -> int:
        nt = _norm_type(t)
        bucket = "A" if _is_ref(nt) else nt
        used = self.reusable_used[bucket]
        lst = self.reusable_tmps[bucket]
        if used < len(lst):
            slot = lst[used]
            self.reusable_used[bucket] = used + 1
            return slot
        slot = self.alloc_slot(nt)
        lst.append(slot)
        self.reusable_used[bucket] = used + 1
        return slot

    def emit_expr(self, e_obj: object, want: str, use_pool_cache: bool = True) -> str:
        if use_pool_cache and isinstance(e_obj, dict) and e_obj.get("k") == "pool":
            pid = int(e_obj["id"])
            if pid in self.block_pool_cache:
                slot, cached_t = self.block_pool_cache[pid]
                self.insns.append({"op": "VAR", "opcode": _load_op(cached_t), "var": slot})
                self._coerce(cached_t, want)
                return _norm_type(want) if want != "ANY" else cached_t
            node = self.pool[pid]
            if node.get("k") in ("un", "bin") and self.block_pool_refs.get(pid, 0) >= 2 and self.pool_node_size(pid) >= 3:
                nat_t = self._infer_expr_type(node, allow_null=False)
                if nat_t in ("I", "J", "F", "D"):
                    have = self._emit_expr_inner(node, nat_t)
                    if _norm_type(have) == nat_t:
                        slot = self._alloc_block_tmp(nat_t)
                        self.insns.append({"op": "INSN", "opcode": "DUP2" if _is_wide(nat_t) else "DUP"})
                        self.insns.append({"op": "VAR", "opcode": _store_op(nat_t), "var": slot})
                        self.block_pool_cache[pid] = (slot, nat_t)
                        if want != "ANY":
                            self._coerce(nat_t, want)
                            return _norm_type(want)
                        return nat_t
                    self._coerce(have, want)
                    return _norm_type(want) if want != "ANY" else have
        e = self.deref(e_obj)
        have = self._emit_expr_inner(e, want)
        if want != "ANY":
            self._coerce(have, want)
            return _norm_type(want) if not (have == "NULL" and _is_ref(want)) else "NULL"
        return have

    def _emit_expr_inner(self, e: dict[str, object], want: str) -> str:
        k = e.get("k")
        if k == "const":
            return self._emit_const(int(e["v"]), want if want != "ANY" else ("I" if (int(e["v"]) & MASK64) <= 0xFFFFFFFF else "J"))
        if k == "sym":
            n = str(e["n"])
            if n == "this":
                assert self.this_slot is not None
                self.insns.append({"op": "VAR", "opcode": "ALOAD", "var": self.this_slot})
                return _class_to_desc(self.owner)
            if n == "caught_exc":
                assert self.caught_slot is not None
                self.insns.append({"op": "VAR", "opcode": "ALOAD", "var": self.caught_slot})
                return "Ljava/lang/Throwable;"
            if n in self.arg_slots:
                slot, t = self.arg_slots[n]
                self.insns.append({"op": "VAR", "opcode": _load_op(t), "var": slot})
                return t
            if n in self.dual_phis:
                rt, pt = self.dual_phis[n]
                if want == "ANY":
                    use_ref = (n in self.phi_ref_hints) and (n not in self.phi_prim_hints)
                else:
                    use_ref = _is_ref(want)
                if use_ref:
                    self.insns.append({"op": "VAR", "opcode": "ALOAD", "var": self.phi_ref_slots[n]})
                    return rt
                self.insns.append({"op": "VAR", "opcode": _load_op(pt), "var": self.phi_prim_slots[n]})
                return pt
            if n in self.phi_slots:
                slot = self.phi_slots[n]
                t = self.phi_types[n]
                self.insns.append({"op": "VAR", "opcode": _load_op(t), "var": slot})
                return t
            if n.startswith("exc_"):
                self.insns.append({"op": "INSN", "opcode": "ICONST_0"})
                return "I"
            raise RuntimeError(f"{self.sig}: 未处理的符号 {n!r}")
        if k == "ref":
            cid = int(e["id"])
            t = self.ref_types[cid]
            slot = self._slot_of_val(cid)
            assert slot is not None, f"{self.sig}: ref({cid}) 未分配槽"
            self.insns.append({"op": "VAR", "opcode": _load_op(t), "var": slot})
            return t
        if k == "str":
            self.insns.append({"op": "LDC", "t": "S", "v": str(e["v"])})
            return "Ljava/lang/String;"
        if k == "cls":
            desc = str(e["v"])
            if desc in PRIM_TO_BOX:
                self.insns.append({"op": "FIELD", "opcode": "GETSTATIC", "owner": PRIM_TO_BOX[desc], "name": "TYPE", "desc": "Ljava/lang/Class;"})
            else:
                self.insns.append({"op": "LDC", "t": "T", "v": desc})
            return "Ljava/lang/Class;"
        if k == "newobj":
            self.insns.append({"op": "VAR", "opcode": "ALOAD", "var": self.obj_slots[int(e["id"])]})
            return _class_to_desc(str(e["cls"]))
        if k == "newarr":
            self.insns.append({"op": "VAR", "opcode": "ALOAD", "var": self.arr_slots[int(e["id"])]})
            return f"[{e['elem']}"
        if k == "box":
            cid = int(e["id"])
            prim = str(e["prim"])
            box = PRIM_TO_BOX[prim]
            if cid > 0 and cid in self.box_slots:
                self.insns.append({"op": "VAR", "opcode": "ALOAD", "var": self.box_slots[cid]})
            else:
                self.emit_expr(e["v"], prim)
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": box, "name": "valueOf", "desc": f"({prim})L{box};"})
            return _class_to_desc(box)
        if k == "mt":
            self.insns.append({"op": "LDC", "t": "MT", "v": str(e["v"])})
            return "Ljava/lang/invoke/MethodType;"
        if k == "mh":
            self.insns.append({"op": "LDC", "t": "MH", "tag": int(e["tag"]), "owner": str(e["owner"]), "name": str(e["name"]), "desc": str(e["desc"])})
            return "Ljava/lang/invoke/MethodHandle;"
        if k == "hdl":
            hk = str(e["hk"])
            if hk == "lookup":
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/invoke/MethodHandles", "name": "lookup", "desc": "()Ljava/lang/invoke/MethodHandles$Lookup;"})
                return "Ljava/lang/invoke/MethodHandles$Lookup;"
            if hk == "class":
                self.insns.append({"op": "LDC", "t": "T", "v": str(e["v"])})
                return "Ljava/lang/Class;"
            raise RuntimeError(f"{self.sig}: 未处理的句柄 {e}")
        if k == "flag":
            l_false = self.new_label("FL_F")
            l_end = self.new_label("FL_E")
            self.emit_branch_if_false(e, l_false)
            self.insns.append({"op": "INSN", "opcode": "ICONST_1"})
            self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": l_end})
            self.insns.append({"op": "LABEL", "name": l_false})
            self.insns.append({"op": "INSN", "opcode": "ICONST_0"})
            self.insns.append({"op": "LABEL", "name": l_end})
            return "I"
        if k == "un":
            op = str(e["op"])
            w = int(e["w"])
            if op == "zext8":
                self.emit_expr(e["a"], "I")
                self.insns.append({"op": "INT", "opcode": "SIPUSH", "operand": 0xFF})
                self.insns.append({"op": "INSN", "opcode": "IAND"})
                return "I"
            if op == "zext16":
                self.emit_expr(e["a"], "I")
                self.insns.append({"op": "LDC", "t": "I", "v": 0xFFFF})
                self.insns.append({"op": "INSN", "opcode": "IAND"})
                return "I"
            if op == "zext32":
                if _is_ref(want) or want == "ANY":
                    ad = self.deref(e["a"])
                    if not (ad.get("k") == "sym" and str(ad["n"]) in self.dual_phis):
                        ot = self._infer_expr_type(ad, allow_null=True)
                        if ot is not None and _is_ref(ot) and ot != "NULL":
                            return self.emit_expr(e["a"], want)
                self.emit_expr(e["a"], "I")
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "sext8":
                self.emit_expr(e["a"], "I")
                self.insns.append({"op": "INSN", "opcode": "I2B"})
                return "I"
            if op == "sext16":
                self.emit_expr(e["a"], "I")
                self.insns.append({"op": "INSN", "opcode": "I2S"})
                return "I"
            if op == "sext32":
                self.emit_expr(e["a"], "I")
                if _norm_type(want) == "J":
                    self.insns.append({"op": "INSN", "opcode": "I2L"})
                    return "J"
                return "I"
            if op == "not":
                if w <= 32:
                    self.emit_expr(e["a"], "I")
                    self.insns.append({"op": "INSN", "opcode": "ICONST_M1"})
                    self.insns.append({"op": "INSN", "opcode": "IXOR"})
                    return self._emit_zext_to_j_if_needed("I", want)
                self.emit_expr(e["a"], "J")
                self.insns.append({"op": "LDC", "t": "J", "v": -1})
                self.insns.append({"op": "INSN", "opcode": "LXOR"})
                return "J"
            if op == "neg":
                if w <= 32:
                    self.emit_expr(e["a"], "I")
                    self.insns.append({"op": "INSN", "opcode": "INEG"})
                    return self._emit_zext_to_j_if_needed("I", want)
                self.emit_expr(e["a"], "J")
                self.insns.append({"op": "INSN", "opcode": "LNEG"})
                return "J"
            if op == "cvtsd2ss":
                self.emit_expr(e["a"], "D")
                self.insns.append({"op": "INSN", "opcode": "D2F"})
                return "F"
            if op == "cvtss2sd":
                self.emit_expr(e["a"], "F")
                self.insns.append({"op": "INSN", "opcode": "F2D"})
                return "D"
            if op == "sqrtsd":
                self.emit_expr(e["a"], "D")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Math", "name": "sqrt", "desc": "(D)D"})
                return "D"
            if op == "sqrtss":
                self.emit_expr(e["a"], "F")
                self.insns.append({"op": "INSN", "opcode": "F2D"})
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Math", "name": "sqrt", "desc": "(D)D"})
                self.insns.append({"op": "INSN", "opcode": "D2F"})
                return "F"
            if op == "floor_d":
                self.emit_expr(e["a"], "D")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Math", "name": "floor", "desc": "(D)D"})
                return "D"
            if op == "ceil_d":
                self.emit_expr(e["a"], "D")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Math", "name": "ceil", "desc": "(D)D"})
                return "D"
            if op in ("cvtsi2sd", "cvtsi2sd32"):
                self.emit_expr(e["a"], "I")
                self.insns.append({"op": "INSN", "opcode": "I2D"})
                return "D"
            if op == "cvtsi2sd64":
                self.emit_expr(e["a"], "J")
                self.insns.append({"op": "INSN", "opcode": "L2D"})
                return "D"
            if op in ("cvtsi2ss", "cvtsi2ss32"):
                self.emit_expr(e["a"], "I")
                self.insns.append({"op": "INSN", "opcode": "I2F"})
                return "F"
            if op == "cvtsi2ss64":
                self.emit_expr(e["a"], "J")
                self.insns.append({"op": "INSN", "opcode": "L2F"})
                return "F"
            if op in ("cvttsd2si", "cvttsd2si32"):
                self.emit_expr(e["a"], "D")
                self.insns.append({"op": "INSN", "opcode": "D2I"})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "cvttsd2si64":
                self.emit_expr(e["a"], "D")
                self.insns.append({"op": "INSN", "opcode": "D2L"})
                return "J"
            if op in ("cvttss2si", "cvttss2si32"):
                self.emit_expr(e["a"], "F")
                self.insns.append({"op": "INSN", "opcode": "F2I"})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "cvttss2si64":
                self.emit_expr(e["a"], "F")
                self.insns.append({"op": "INSN", "opcode": "F2L"})
                return "J"
            if op in ("cvtsd2si", "cvtsd2si32"):
                self.emit_expr(e["a"], "D")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Math", "name": "rint", "desc": "(D)D"})
                self.insns.append({"op": "INSN", "opcode": "D2I"})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "cvtsd2si64":
                self.emit_expr(e["a"], "D")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Math", "name": "rint", "desc": "(D)D"})
                self.insns.append({"op": "INSN", "opcode": "D2L"})
                return "J"
            if op in ("cvtss2si", "cvtss2si32"):
                self.emit_expr(e["a"], "F")
                self.insns.append({"op": "INSN", "opcode": "F2D"})
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Math", "name": "rint", "desc": "(D)D"})
                self.insns.append({"op": "INSN", "opcode": "D2I"})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "cvtss2si64":
                self.emit_expr(e["a"], "F")
                self.insns.append({"op": "INSN", "opcode": "F2D"})
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Math", "name": "rint", "desc": "(D)D"})
                self.insns.append({"op": "INSN", "opcode": "D2L"})
                return "J"
            if op == "fneg":
                self.emit_expr(e["a"], "F")
                self.insns.append({"op": "INSN", "opcode": "FNEG"})
                return "F"
            if op == "dneg":
                self.emit_expr(e["a"], "D")
                self.insns.append({"op": "INSN", "opcode": "DNEG"})
                return "D"
            if op == "bswap32":
                self.emit_expr(e["a"], "I")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "reverseBytes", "desc": "(I)I"})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "bswap64":
                self.emit_expr(e["a"], "J")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "reverseBytes", "desc": "(J)J"})
                return "J"
            if op == "popcnt":
                if w <= 32:
                    self.emit_expr(e["a"], "I")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "bitCount", "desc": "(I)I"})
                else:
                    self.emit_expr(e["a"], "J")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "bitCount", "desc": "(J)I"})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "bsf":
                if w <= 32:
                    self.emit_expr(e["a"], "I")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "numberOfTrailingZeros", "desc": "(I)I"})
                else:
                    self.emit_expr(e["a"], "J")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "numberOfTrailingZeros", "desc": "(J)I"})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "bsr":
                if w <= 32:
                    self.insns.append({"op": "INT", "opcode": "BIPUSH", "operand": 31})
                    self.emit_expr(e["a"], "I")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "numberOfLeadingZeros", "desc": "(I)I"})
                    self.insns.append({"op": "INSN", "opcode": "ISUB"})
                else:
                    self.insns.append({"op": "INT", "opcode": "BIPUSH", "operand": 63})
                    self.emit_expr(e["a"], "J")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "numberOfLeadingZeros", "desc": "(J)I"})
                    self.insns.append({"op": "INSN", "opcode": "ISUB"})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "inc":
                if w <= 32:
                    self.emit_expr(e["a"], "I")
                    self.insns.append({"op": "INSN", "opcode": "ICONST_1"})
                    self.insns.append({"op": "INSN", "opcode": "IADD"})
                    return self._emit_zext_to_j_if_needed("I", want)
                self.emit_expr(e["a"], "J")
                self.insns.append({"op": "INSN", "opcode": "LCONST_1"})
                self.insns.append({"op": "INSN", "opcode": "LADD"})
                return "J"
            if op == "dec":
                if w <= 32:
                    self.emit_expr(e["a"], "I")
                    self.insns.append({"op": "INSN", "opcode": "ICONST_1"})
                    self.insns.append({"op": "INSN", "opcode": "ISUB"})
                    return self._emit_zext_to_j_if_needed("I", want)
                self.emit_expr(e["a"], "J")
                self.insns.append({"op": "INSN", "opcode": "LCONST_1"})
                self.insns.append({"op": "INSN", "opcode": "LSUB"})
                return "J"
            if op == "cdq":
                self.emit_expr(e["a"], "I")
                self.insns.append({"op": "INT", "opcode": "BIPUSH", "operand": 31})
                self.insns.append({"op": "INSN", "opcode": "ISHR"})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "cqo":
                self.emit_expr(e["a"], "J")
                self.insns.append({"op": "INT", "opcode": "BIPUSH", "operand": 63})
                self.insns.append({"op": "INSN", "opcode": "LSHR"})
                return "J"
            if op == "cwd":
                self.emit_expr(e["a"], "I")
                self.insns.append({"op": "INT", "opcode": "BIPUSH", "operand": 15})
                self.insns.append({"op": "INSN", "opcode": "ISHR"})
                self.insns.append({"op": "LDC", "t": "I", "v": 0xFFFF})
                self.insns.append({"op": "INSN", "opcode": "IAND"})
                return self._emit_zext_to_j_if_needed("I", want)
            raise RuntimeError(f"{self.sig}: 未知一元操作 {op} w={w}")
        if k == "bin":
            op = str(e["op"])
            w = int(e["w"])
            if op in ("addsd", "subsd", "mulsd", "divsd", "drem"):
                self.emit_expr(e["a"], "D")
                self.emit_expr(e["b"], "D")
                d_opc = {"addsd": "DADD", "subsd": "DSUB", "mulsd": "DMUL", "divsd": "DDIV", "drem": "DREM"}[op]
                self.insns.append({"op": "INSN", "opcode": d_opc})
                return "D"
            if op in ("addss", "subss", "mulss", "divss", "frem"):
                self.emit_expr(e["a"], "F")
                self.emit_expr(e["b"], "F")
                f_opc = {"addss": "FADD", "subss": "FSUB", "mulss": "FMUL", "divss": "FDIV", "frem": "FREM"}[op]
                self.insns.append({"op": "INSN", "opcode": f_opc})
                return "F"
            if op in ("minsd", "maxsd"):
                self.emit_expr(e["a"], "D")
                self.emit_expr(e["b"], "D")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Math", "name": op[:3], "desc": "(DD)D"})
                return "D"
            if op in ("minss", "maxss"):
                self.emit_expr(e["a"], "F")
                self.emit_expr(e["b"], "F")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Math", "name": op[:3], "desc": "(FF)F"})
                return "F"
            if op in ("xorpd", "andpd", "orpd"):
                bd = self.deref(e["b"])
                if op == "xorpd" and bd.get("k") == "const" and (int(bd["v"]) & MASK64) == 0x8000000000000000:
                    self.emit_expr(e["a"], "D")
                    self.insns.append({"op": "INSN", "opcode": "DNEG"})
                    return "D"
                self.emit_expr(e["a"], "D")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Double", "name": "doubleToRawLongBits", "desc": "(D)J"})
                self.emit_expr(e["b"], "D")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Double", "name": "doubleToRawLongBits", "desc": "(D)J"})
                self.insns.append({"op": "INSN", "opcode": {"xorpd": "LXOR", "andpd": "LAND", "orpd": "LOR"}[op]})
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Double", "name": "longBitsToDouble", "desc": "(J)D"})
                return "D"
            if op in ("xorps", "andps", "orps"):
                bd = self.deref(e["b"])
                if op == "xorps" and bd.get("k") == "const" and (int(bd["v"]) & MASK32) == 0x80000000:
                    self.emit_expr(e["a"], "F")
                    self.insns.append({"op": "INSN", "opcode": "FNEG"})
                    return "F"
                self.emit_expr(e["a"], "F")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Float", "name": "floatToRawIntBits", "desc": "(F)I"})
                self.emit_expr(e["b"], "F")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Float", "name": "floatToRawIntBits", "desc": "(F)I"})
                self.insns.append({"op": "INSN", "opcode": {"xorps": "IXOR", "andps": "IAND", "orps": "IOR"}[op]})
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Float", "name": "intBitsToFloat", "desc": "(I)F"})
                return "F"
            if op.startswith("cmp") and op.endswith(("sd", "ss")):
                pred = op[3:-2]
                is_d = op.endswith("sd")
                ft = "D" if is_d else "F"
                cmpl = "DCMPL" if is_d else "FCMPL"
                cmpg = "DCMPG" if is_d else "FCMPG"
                l_true = self.new_label("SCMP_T")
                l_false = self.new_label("SCMP_F")
                l_end = self.new_label("SCMP_E")
                if pred in ("unord", "ord"):
                    box_o = "java/lang/Double" if is_d else "java/lang/Float"
                    self.emit_expr(e["a"], ft)
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": box_o, "name": "isNaN", "desc": f"({ft})Z"})
                    self.emit_expr(e["b"], ft)
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": box_o, "name": "isNaN", "desc": f"({ft})Z"})
                    self.insns.append({"op": "INSN", "opcode": "IOR"})
                    self.insns.append({"op": "JUMP", "opcode": "IFNE" if pred == "unord" else "IFEQ", "target": l_true})
                else:
                    self.emit_expr(e["a"], ft)
                    self.emit_expr(e["b"], ft)
                    if pred == "eq":
                        self.insns.append({"op": "INSN", "opcode": cmpl})
                        self.insns.append({"op": "JUMP", "opcode": "IFEQ", "target": l_true})
                    elif pred == "neq":
                        self.insns.append({"op": "INSN", "opcode": cmpl})
                        self.insns.append({"op": "JUMP", "opcode": "IFNE", "target": l_true})
                    elif pred == "lt":
                        self.insns.append({"op": "INSN", "opcode": cmpg})
                        self.insns.append({"op": "JUMP", "opcode": "IFLT", "target": l_true})
                    elif pred == "le":
                        self.insns.append({"op": "INSN", "opcode": cmpg})
                        self.insns.append({"op": "JUMP", "opcode": "IFLE", "target": l_true})
                    elif pred == "nlt":
                        self.insns.append({"op": "INSN", "opcode": cmpg})
                        self.insns.append({"op": "JUMP", "opcode": "IFGE", "target": l_true})
                    elif pred == "nle":
                        self.insns.append({"op": "INSN", "opcode": cmpg})
                        self.insns.append({"op": "JUMP", "opcode": "IFGT", "target": l_true})
                    else:
                        raise RuntimeError(f"{self.sig}: 未知 SSE 比较谓词 {op}")
                self.insns.append({"op": "LABEL", "name": l_false})
                self.insns.append({"op": "INSN", "opcode": "ICONST_0"})
                self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": l_end})
                self.insns.append({"op": "LABEL", "name": l_true})
                self.insns.append({"op": "INSN", "opcode": "ICONST_M1"})
                self.insns.append({"op": "LABEL", "name": l_end})
                return "I"
            if op == "bsf":
                if w <= 32:
                    self.emit_expr(e["b"], "I")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "numberOfTrailingZeros", "desc": "(I)I"})
                else:
                    self.emit_expr(e["b"], "J")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "numberOfTrailingZeros", "desc": "(J)I"})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "bsr":
                if w <= 32:
                    self.insns.append({"op": "INT", "opcode": "BIPUSH", "operand": 31})
                    self.emit_expr(e["b"], "I")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "numberOfLeadingZeros", "desc": "(I)I"})
                    self.insns.append({"op": "INSN", "opcode": "ISUB"})
                else:
                    self.insns.append({"op": "INT", "opcode": "BIPUSH", "operand": 63})
                    self.emit_expr(e["b"], "J")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "numberOfLeadingZeros", "desc": "(J)I"})
                    self.insns.append({"op": "INSN", "opcode": "ISUB"})
                return self._emit_zext_to_j_if_needed("I", want)
            if w <= 32:
                self.emit_expr(e["a"], "I")
                self.emit_expr(e["b"], "I")
                if op == "div_q":
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "divideUnsigned", "desc": "(II)I"})
                    return self._emit_zext_to_j_if_needed("I", want)
                if op == "div_r":
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "remainderUnsigned", "desc": "(II)I"})
                    return self._emit_zext_to_j_if_needed("I", want)
                if op == "rol":
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "rotateLeft", "desc": "(II)I"})
                    return self._emit_zext_to_j_if_needed("I", want)
                if op == "ror":
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "rotateRight", "desc": "(II)I"})
                    return self._emit_zext_to_j_if_needed("I", want)
                opc = {
                    "add": "IADD", "sub": "ISUB", "xor": "IXOR", "and": "IAND", "or": "IOR",
                    "shl": "ISHL", "shr": "IUSHR", "sar": "ISHR", "imul": "IMUL", "mul": "IMUL",
                    "idiv_q": "IDIV", "idiv_r": "IREM",
                }.get(op)
                if opc is None:
                    raise RuntimeError(f"{self.sig}: 未知 32 位二元操作 {op}")
                self.insns.append({"op": "INSN", "opcode": opc})
                return self._emit_zext_to_j_if_needed("I", want)
            if op == "or" and _norm_type(want) in ("I", "Z", "B", "C", "S"):
                ad = self.deref(e["a"])
                bd = self.deref(e["b"])
                for dead, live in ((ad, bd), (bd, ad)):
                    if dead.get("k") == "bin" and dead.get("op") == "and" and int(dead.get("w", 64)) == 64:
                        dc1 = self.deref(dead["b"])
                        dc0 = self.deref(dead["a"])
                        if (dc1.get("k") == "const" and (int(dc1["v"]) & 0xFFFFFFFF) == 0) or (
                            dc0.get("k") == "const" and (int(dc0["v"]) & 0xFFFFFFFF) == 0
                        ):
                            return self.emit_expr(live, want)
            if op == "and" and w == 64:
                ad = self.deref(e["a"])
                bd = self.deref(e["b"])
                for other, cv in ((ad, bd), (bd, ad)):
                    if cv.get("k") == "const" and (int(cv["v"]) & 0xFFFFFFFF) == 0:
                        if not (other.get("k") == "sym" and str(other["n"]) in self.dual_phis):
                            ot = self._infer_expr_type(other, allow_null=True)
                            if ot is not None and _is_ref(ot) and ot != "NULL":
                                self.insns.append({"op": "INSN", "opcode": "LCONST_0"})
                                return "J"
            if op in ("shr", "sar") and w == 64:
                ad = self.deref(e["a"])
                bd = self.deref(e["b"])
                if bd.get("k") == "const" and (int(bd["v"]) & 63) >= 32:
                    if not (ad.get("k") == "sym" and str(ad["n"]) in self.dual_phis):
                        ot = self._infer_expr_type(ad, allow_null=True)
                        if ot is not None and _is_ref(ot) and ot != "NULL":
                            self.insns.append({"op": "INSN", "opcode": "LCONST_0"})
                            return "J"
            self.emit_expr(e["a"], "J")
            if op in ("shl", "shr", "sar", "rol", "ror"):
                self.emit_expr(e["b"], "I")
                if op == "rol":
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "rotateLeft", "desc": "(JI)J"})
                    return "J"
                if op == "ror":
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "rotateRight", "desc": "(JI)J"})
                    return "J"
                opc = {"shl": "LSHL", "shr": "LUSHR", "sar": "LSHR"}[op]
            else:
                self.emit_expr(e["b"], "J")
                if op == "div_q":
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "divideUnsigned", "desc": "(JJ)J"})
                    return "J"
                if op == "div_r":
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "remainderUnsigned", "desc": "(JJ)J"})
                    return "J"
                opc = {
                    "add": "LADD", "sub": "LSUB", "xor": "LXOR", "and": "LAND", "or": "LOR",
                    "imul": "LMUL", "mul": "LMUL", "idiv_q": "LDIV", "idiv_r": "LREM",
                }.get(op)
                if opc is None:
                    raise RuntimeError(f"{self.sig}: 未知 64 位二元操作 {op}")
            self.insns.append({"op": "INSN", "opcode": opc})
            return "J"
        if k == "ter" and e.get("op") == "cmovne":
            tw = want if want != "ANY" else (_merge_types(self._infer_expr_type(e["a"]), self._infer_expr_type(e["b"])) or "J")
            if tw.startswith("CONFLICT:"):
                tw = "J"
            l_false = self.new_label("CMOV_F")
            l_end = self.new_label("CMOV_E")
            self.emit_branch_if_false(e["c"], l_false)
            self.emit_expr(e["b"], tw)
            self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": l_end})
            self.insns.append({"op": "LABEL", "name": l_false})
            self.emit_expr(e["a"], tw)
            self.insns.append({"op": "LABEL", "name": l_end})
            return _norm_type(tw)
        if k == "mem":
            kind, payload, mw, _ = self._resolve_mem_table(e)
            mt = "J" if mw == 64 else "I"
            if kind == "const":
                return self._emit_const(int(payload), mt)
            cond_e, val_t, val_f = payload  # type: ignore[misc]
            l_false = self.new_label("MEM_F")
            l_end = self.new_label("MEM_E")
            self.emit_branch_if_false(cond_e, l_false)
            self._emit_const(int(val_t), mt)
            self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": l_end})
            self.insns.append({"op": "LABEL", "name": l_false})
            self._emit_const(int(val_f), mt)
            self.insns.append({"op": "LABEL", "name": l_end})
            return mt
        raise RuntimeError(f"{self.sig}: 未知表达式节点 {e}")

    def _invert_cc(self, cc: str) -> str:
        return {
            "e": "ne", "ne": "e", "l": "ge", "ge": "l", "le": "g", "g": "le",
            "s": "ns", "ns": "s", "b": "ae", "ae": "b", "be": "a", "a": "be",
            "o": "no", "no": "o", "p": "np", "np": "p",
        }[cc]

    def emit_branch_if_false(self, cond_obj: object, target: str) -> None:
        self._emit_branch(cond_obj, target, invert=True)

    def emit_branch_if_true(self, cond_obj: object, target: str) -> None:
        self._emit_branch(cond_obj, target, invert=False)

    def _emit_branch(self, cond_obj: object, target: str, invert: bool) -> None:
        c = self.deref(cond_obj)
        if c.get("k") != "flag":
            self.emit_expr(c, "I")
            self.insns.append({"op": "JUMP", "opcode": "IFEQ" if invert else "IFNE", "target": target})
            return
        op = str(c["op"])
        cc = self._invert_cc(str(c["cc"])) if invert else str(c["cc"])
        w = int(c["w"])
        lhs = self.deref(c["l"])
        rhs = self.deref(c["r"])

        if op in ("ucomiss", "ucomisd", "comiss", "comisd"):
            is_d = op.endswith("sd")
            ft = "D" if is_d else "F"
            box_o = "java/lang/Double" if is_d else "java/lang/Float"
            cmpl = "DCMPL" if is_d else "FCMPL"
            if cc in ("p", "np"):
                self.emit_expr(lhs, ft)
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": box_o, "name": "isNaN", "desc": f"({ft})Z"})
                self.emit_expr(rhs, ft)
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": box_o, "name": "isNaN", "desc": f"({ft})Z"})
                self.insns.append({"op": "INSN", "opcode": "IOR"})
                self.insns.append({"op": "JUMP", "opcode": "IFNE" if cc == "p" else "IFEQ", "target": target})
                return
            if cc in ("e", "ne"):
                l_fall = self.new_label("UCMP_F")
                self.emit_expr(lhs, ft)
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": box_o, "name": "isNaN", "desc": f"({ft})Z"})
                self.emit_expr(rhs, ft)
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": box_o, "name": "isNaN", "desc": f"({ft})Z"})
                self.insns.append({"op": "INSN", "opcode": "IOR"})
                self.insns.append({"op": "JUMP", "opcode": "IFNE", "target": target if cc == "e" else l_fall})
                self.emit_expr(lhs, ft)
                self.emit_expr(rhs, ft)
                self.insns.append({"op": "INSN", "opcode": cmpl})
                self.insns.append({"op": "JUMP", "opcode": "IFEQ" if cc == "e" else "IFNE", "target": target})
                self.insns.append({"op": "LABEL", "name": l_fall})
                return
            self.emit_expr(lhs, ft)
            self.emit_expr(rhs, ft)
            self.insns.append({"op": "INSN", "opcode": cmpl})
            jmp_map = {"a": "IFGT", "ae": "IFGE", "b": "IFLT", "be": "IFLE", "g": "IFGT", "ge": "IFGE", "l": "IFLT", "le": "IFLE"}
            self.insns.append({"op": "JUMP", "opcode": jmp_map[cc], "target": target})
            return

        if op in ("sub", "add", "and", "or", "xor"):
            lt = self._infer_expr_type(lhs, allow_null=True)
            rt = self._infer_expr_type(rhs, allow_null=True)
            if w == 64 and (lt == "J" or rt == "J"):
                self.emit_expr(lhs, "J")
                self.emit_expr(rhs, "J")
                self.insns.append({"op": "INSN", "opcode": {"sub": "LSUB", "add": "LADD", "and": "LAND", "or": "LOR", "xor": "LXOR"}[op]})
                self.insns.append({"op": "INSN", "opcode": "LCONST_0"})
                self.insns.append({"op": "INSN", "opcode": "LCMP"})
            else:
                self.emit_expr(lhs, "I")
                self.emit_expr(rhs, "I")
                self.insns.append({"op": "INSN", "opcode": {"sub": "ISUB", "add": "IADD", "and": "IAND", "or": "IOR", "xor": "IXOR"}[op]})
            jmp = {"e": "IFEQ", "ne": "IFNE", "l": "IFLT", "s": "IFLT", "ge": "IFGE", "ns": "IFGE", "le": "IFLE", "g": "IFGT", "b": "IFLT", "ae": "IFGE", "be": "IFLE", "a": "IFGT"}.get(cc, "IFNE")
            self.insns.append({"op": "JUMP", "opcode": jmp, "target": target})
            return

        def _is_strict_ref(node: dict[str, object], t_hint: Optional[str]) -> bool:
            if node.get("k") == "sym" and str(node["n"]) in self.dual_phis:
                return False
            return bool(t_hint and _is_ref(t_hint) and t_hint != "NULL")

        lt = self._infer_expr_type(lhs, allow_null=True)
        rt = self._infer_expr_type(rhs, allow_null=True)
        l_dual_ref_only = (
            lhs.get("k") == "sym"
            and str(lhs["n"]) in self.dual_phis
            and str(lhs["n"]) in self.phi_ref_hints
            and str(lhs["n"]) not in self.phi_prim_hints
        )
        r_dual_ref_only = (
            rhs.get("k") == "sym"
            and str(rhs["n"]) in self.dual_phis
            and str(rhs["n"]) in self.phi_ref_hints
            and str(rhs["n"]) not in self.phi_prim_hints
        )
        is_ref_cmp = _is_strict_ref(lhs, lt) or _is_strict_ref(rhs, rt) or l_dual_ref_only or r_dual_ref_only

        if op == "test" and lhs == rhs:
            if is_ref_cmp:
                self.emit_expr(lhs, "Ljava/lang/Object;")
                if cc == "e":
                    self.insns.append({"op": "JUMP", "opcode": "IFNULL", "target": target})
                elif cc == "ne":
                    self.insns.append({"op": "JUMP", "opcode": "IFNONNULL", "target": target})
                else:
                    raise RuntimeError(f"{self.sig}: 引用 test 不支持 cc={cc}")
                return
            if w == 64 and lt == "J":
                self.emit_expr(lhs, "J")
                self.insns.append({"op": "INSN", "opcode": "LCONST_0"})
                self.insns.append({"op": "INSN", "opcode": "LCMP"})
            else:
                self.emit_expr(lhs, "I")
            jmp = {"e": "IFEQ", "ne": "IFNE", "l": "IFLT", "s": "IFLT", "ge": "IFGE", "ns": "IFGE", "le": "IFLE", "g": "IFGT"}[cc]
            self.insns.append({"op": "JUMP", "opcode": jmp, "target": target})
            return

        if op == "test":
            if w == 64 and (lt == "J" or rt == "J"):
                self.emit_expr(lhs, "J")
                self.emit_expr(rhs, "J")
                self.insns.append({"op": "INSN", "opcode": "LAND"})
                self.insns.append({"op": "INSN", "opcode": "LCONST_0"})
                self.insns.append({"op": "INSN", "opcode": "LCMP"})
            else:
                self.emit_expr(lhs, "I")
                self.emit_expr(rhs, "I")
                self.insns.append({"op": "INSN", "opcode": "IAND"})
            jmp = {"e": "IFEQ", "ne": "IFNE", "l": "IFLT", "s": "IFLT", "ge": "IFGE", "ns": "IFGE", "le": "IFLE", "g": "IFGT"}[cc]
            self.insns.append({"op": "JUMP", "opcode": jmp, "target": target})
            return

        if op == "cmp":
            if is_ref_cmp:
                if rhs.get("k") == "const" and int(rhs["v"]) == 0:
                    self.emit_expr(lhs, "Ljava/lang/Object;")
                    self.insns.append({"op": "JUMP", "opcode": "IFNULL" if cc == "e" else "IFNONNULL", "target": target})
                    return
                if lhs.get("k") == "const" and int(lhs["v"]) == 0:
                    self.emit_expr(rhs, "Ljava/lang/Object;")
                    self.insns.append({"op": "JUMP", "opcode": "IFNULL" if cc == "e" else "IFNONNULL", "target": target})
                    return
                self.emit_expr(lhs, "Ljava/lang/Object;")
                self.emit_expr(rhs, "Ljava/lang/Object;")
                self.insns.append({"op": "JUMP", "opcode": "IF_ACMPEQ" if cc == "e" else "IF_ACMPNE", "target": target})
                return
            is_unsigned = cc in ("b", "be", "a", "ae")
            if w == 64:
                self.emit_expr(lhs, "J")
                self.emit_expr(rhs, "J")
                if is_unsigned:
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Long", "name": "compareUnsigned", "desc": "(JJ)I"})
                else:
                    self.insns.append({"op": "INSN", "opcode": "LCMP"})
                jmp = {"e": "IFEQ", "ne": "IFNE", "l": "IFLT", "s": "IFLT", "ge": "IFGE", "ns": "IFGE", "le": "IFLE", "g": "IFGT", "b": "IFLT", "be": "IFLE", "a": "IFGT", "ae": "IFGE"}[cc]
                self.insns.append({"op": "JUMP", "opcode": jmp, "target": target})
                return
            self.emit_expr(lhs, "I")
            self.emit_expr(rhs, "I")
            if is_unsigned:
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Integer", "name": "compareUnsigned", "desc": "(II)I"})
                jmp = {"b": "IFLT", "be": "IFLE", "a": "IFGT", "ae": "IFGE"}[cc]
                self.insns.append({"op": "JUMP", "opcode": jmp, "target": target})
                return
            if cc in ("s", "ns"):
                self.insns.append({"op": "INSN", "opcode": "ISUB"})
                self.insns.append({"op": "JUMP", "opcode": "IFLT" if cc == "s" else "IFGE", "target": target})
                return
            jmp_icmp = {"e": "IF_ICMPEQ", "ne": "IF_ICMPNE", "l": "IF_ICMPLT", "ge": "IF_ICMPGE", "le": "IF_ICMPLE", "g": "IF_ICMPGT"}[cc]
            self.insns.append({"op": "JUMP", "opcode": jmp_icmp, "target": target})
            return

        raise RuntimeError(f"{self.sig}: 未知分支条件 op={op} cc={cc}")

