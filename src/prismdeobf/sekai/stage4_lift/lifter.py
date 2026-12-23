from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from prismdeobf.runtime.jni import parse_jvm_signature

from ..stage2_devirt.state import StaticMemory
from .expr_emit import ExprEmitMixin
from .types import (
    _arr_load_op,
    _arr_store_op,
    _load_op,
    _ret_op,
    _store_op,
    INT_TYPES,
    MASK32,
    MASK64,
    NEWARRAY_CODES,
    PRIM_TO_BOX,
    _class_to_desc,
    _desc_to_internal,
    _is_ref,
    _is_wide,
    _merge_types,
    _norm_type,
    _parse_sig,
    _s32,
    _s64,
    load_jar_method_static_flags,
)

class MethodLifter(ExprEmitMixin):
    def __init__(
        self,
        m: dict[str, object],
        mem: Optional[StaticMemory] = None,
        static_flags: Optional[dict[tuple[str, str, str], bool]] = None,
    ) -> None:
        self.m = m
        self.mem = mem if mem is not None else StaticMemory.empty()
        self.static_flags = static_flags if static_flags is not None else {}
        self.owner = str(m["owner"])
        self.name = str(m["name"])
        self.desc = str(m["desc"])
        self.sig = str(m.get("sig", f"{self.owner}.{self.name}{self.desc}"))
        self.is_static = bool(m["is_static"])
        self.params, self.ret_desc = parse_jvm_signature(self.desc)
        self.pool: list[dict[str, object]] = m.get("expr_pool", [])  # type: ignore[assignment]
        self.blocks: list[dict[str, object]] = m["blocks"]  # type: ignore[assignment]
        self.blk_by_id: dict[int, dict[str, object]] = {int(b["id"]): b for b in self.blocks}
        self.edge_moves: dict[str, dict[str, object]] = m.get("edge_moves", {})  # type: ignore[assignment]
        self.exc_edge_moves: dict[str, dict[str, object]] = m.get("exc_edge_moves", {})  # type: ignore[assignment]

        self.insns: list[dict[str, object]] = []
        self.try_catches: list[dict[str, object]] = []
        self.label_seq = 0
        self.next_local = 0
        self.arg_slots: dict[str, tuple[int, str]] = {}
        self.this_slot: Optional[int] = None
        if not self.is_static:
            self.this_slot = self.next_local
            self.next_local += 1
        for pi, pd in enumerate(self.params):
            self.arg_slots[f"arg{pi}"] = (self.next_local, _norm_type(pd))
            self.next_local += 2 if _is_wide(pd) else 1

        self.ref_types: dict[int, str] = {}
        self.stmt_by_id: dict[int, dict[str, object]] = {}
        self.phi_types: dict[str, str] = {}
        self.phi_slots: dict[str, int] = {}
        self.dual_phis: dict[str, tuple[str, str]] = {}
        self.phi_ref_slots: dict[str, int] = {}
        self.phi_prim_slots: dict[str, int] = {}
        self.phi_ref_hints: set[str] = set()
        self.phi_prim_hints: set[str] = set()
        self.val_slots: dict[int, int] = {}
        self.obj_slots: dict[int, int] = {}
        self.arr_slots: dict[int, int] = {}
        self.box_slots: dict[int, int] = {}
        self.caught_slot: Optional[int] = None
        self.has_catch = any(bool(b["is_catch"]) for b in self.blocks)
        self.pool_size_cache: dict[int, int] = {}
        self.block_pool_cache: dict[int, tuple[int, str]] = {}
        self.block_pool_refs: dict[int, int] = {}
        self.reusable_tmps: dict[str, list[int]] = {"I": [], "J": [], "F": [], "D": [], "A": []}
        self.reusable_used: dict[str, int] = {"I": 0, "J": 0, "F": 0, "D": 0, "A": 0}
        self.move_tmps: dict[str, list[int]] = {"I": [], "J": [], "F": [], "D": [], "A": []}
        self.move_used: dict[str, int] = {"I": 0, "J": 0, "F": 0, "D": 0, "A": 0}
        self.cross_block_vals: set[int] = set()
        self.local_val_slots: dict[int, int] = {}
        self.local_val_pool_free: dict[str, list[int]] = {"I": [], "J": [], "F": [], "D": [], "A": []}
        self.local_val_pool_all: dict[str, list[int]] = {"I": [], "J": [], "F": [], "D": [], "A": []}
        self.used_val_ids: set[int] = set()
        self.used_obj_ids: set[int] = set()
        self.used_arr_ids: set[int] = set()
        self.used_box_ids: set[int] = set()
        self.paired_newobjs: set[int] = set()
        self.unknown_syms: set[str] = set()
        self.conflicts: list[str] = []

    def new_label(self, prefix: str = "L") -> str:
        self.label_seq += 1
        return f"{prefix}_{self.label_seq}"

    def alloc_slot(self, t: str) -> int:
        s = self.next_local
        self.next_local += 2 if _is_wide(t) else 1
        return s

    def deref(self, e: object) -> dict[str, object]:
        while isinstance(e, dict) and e.get("k") == "pool":
            e = self.pool[int(e["id"])]
        assert isinstance(e, dict), f"期望表达式字典，收到 {type(e)}: {e!r}"
        return e

    def pool_node_size(self, pid: int) -> int:
        if pid in self.pool_size_cache:
            return self.pool_size_cache[pid]
        node = self.pool[pid]
        sz = 1
        for k, v in node.items():
            if k == "k":
                continue
            if isinstance(v, dict):
                sz += self.pool_node_size(int(v["id"])) if v.get("k") == "pool" else self._expr_size(v)
        self.pool_size_cache[pid] = sz
        return sz

    def _expr_size(self, e: dict[str, object]) -> int:
        if e.get("k") == "pool":
            return self.pool_node_size(int(e["id"]))
        sz = 1
        for k, v in e.items():
            if k != "k" and isinstance(v, dict):
                sz += self._expr_size(v)
        return sz

    def _resolve_mem_table(self, e: dict[str, object]) -> tuple[str, object, int, int]:
        w = int(e["w"])
        signed = bool(e.get("s", False))
        esz = w // 8
        addr = self.deref(e["a"])
        ak = addr.get("k")
        if ak == "const":
            va = int(addr["v"])
            cv = self.mem.read_const_int(va, esz, signed)
            if cv is None:
                raise ValueError(f"无法读取常量内存 {va:#x} ({esz}B)")
            return ("const", cv, w, 0)
        if ak == "ter" and addr.get("op") == "cmovne":
            af = self.deref(addr["a"])
            at = self.deref(addr["b"])
            if af.get("k") == "const" and at.get("k") == "const":
                cf = self.mem.read_const_int(int(af["v"]), esz, signed)
                ct = self.mem.read_const_int(int(at["v"]), esz, signed)
                if cf is not None and ct is not None:
                    return ("const", cf, w, 0) if cf == ct else ("ite", (addr["c"], ct, cf), w, 0)
        if ak == "bin" and addr.get("op") == "add":
            shift_want = 2 if w == 32 else (3 if w == 64 else -1)
            for scaled_r, base_r in ((addr["a"], addr["b"]), (addr["b"], addr["a"])):
                base_d = self.deref(base_r)
                scaled_d = self.deref(scaled_r)
                if base_d.get("k") != "const":
                    continue
                if scaled_d.get("k") == "bin" and scaled_d.get("op") == "shl":
                    sh_d = self.deref(scaled_d["b"])
                    if sh_d.get("k") == "const" and int(sh_d["v"]) == shift_want:
                        base = int(base_d["v"])
                        c0 = self.mem.read_const_int(base, esz, signed)
                        c1 = self.mem.read_const_int(base + esz, esz, signed)
                        if c0 is not None and c1 is not None:
                            return ("const", c0, w, 0) if c0 == c1 else ("ite", (scaled_d["a"], c1, c0), w, 0)
        raise ValueError(f"无法解析的内存加载表达式: {e}")

    def _prescan_uses_and_pairs(self) -> None:
        for b in self.blocks:
            for st in b["stmts"]:  # type: ignore[index]
                if "id" in st:
                    self.stmt_by_id[int(st["id"])] = st
                if st["op"] == "invoke_special" and st.get("name") == "<init>":
                    obj = self.deref(st["obj"])
                    if obj.get("k") == "newobj":
                        cid = int(obj["id"])
                        if cid in self.stmt_by_id and self.stmt_by_id[cid].get("op") == "new_obj":
                            self.paired_newobjs.add(cid)

        self.used_obj_ids = set()
        val_def_bid: dict[int, int] = {}
        for b in self.blocks:
            bid = int(b["id"])
            for st in b["stmts"]:  # type: ignore[index]
                if "id" in st:
                    val_def_bid[int(st["id"])] = bid
        val_use_bids: dict[int, set[int]] = {}
        seen_pool_by_bid: dict[int, set[int]] = {}

        def scan(obj: object, use_bid: int) -> None:
            sp = seen_pool_by_bid.setdefault(use_bid, set())
            if isinstance(obj, dict):
                k = obj.get("k")
                if k == "pool":
                    pid = int(obj["id"])
                    if pid not in sp:
                        sp.add(pid)
                        scan(self.pool[pid], use_bid)
                    return
                if k == "ref":
                    rid = int(obj["id"])
                    self.used_val_ids.add(rid)
                    self.ref_types[rid] = _norm_type(str(obj["t"]))
                    val_use_bids.setdefault(rid, set()).add(use_bid)
                    return
                if k == "newobj":
                    self.used_obj_ids.add(int(obj["id"]))
                    return
                if k == "newarr":
                    self.used_arr_ids.add(int(obj["id"]))
                    scan(obj["len"], use_bid)
                    return
                if k == "box":
                    self.used_box_ids.add(int(obj["id"]))
                    scan(obj["v"], use_bid)
                    return
                if k == "sym":
                    n = str(obj["n"])
                    if not (n.startswith("arg") or n.startswith("phi_") or n.startswith("exc_") or n in ("this", "caught_exc", "env")):
                        self.unknown_syms.add(n)
                for kk, vv in obj.items():
                    if kk != "k":
                        scan(vv, use_bid)
            elif isinstance(obj, list):
                for it in obj:
                    scan(it, use_bid)

        for b in self.blocks:
            bid = int(b["id"])
            for st in b["stmts"]:  # type: ignore[index]
                for kk, vv in st.items():
                    if kk not in ("op", "id", "owner", "name", "desc", "bsmOwner", "bsmName", "bsmDesc", "bsmArgs", "cls", "elem", "msg", "sig", "slot"):
                        scan(vv, bid)
            if b.get("term"):
                scan(b["term"], bid)
        for ek, mvs in self.edge_moves.items():
            sbid = int(ek.split("->")[0])
            for v in mvs.values():
                scan(v, sbid)
        for _ek, mvs in self.exc_edge_moves.items():
            for v in mvs.values():
                scan(v, -1)

        for rid in self.used_val_ids:
            db = val_def_bid.get(rid, -999)
            ubs = val_use_bids.get(rid, set())
            if db == -999 or any(u != db for u in ubs):
                self.cross_block_vals.add(rid)

    def _infer_expr_type(self, e_obj: object, allow_null: bool = True) -> Optional[str]:
        e = self.deref(e_obj)
        k = e.get("k")
        if k == "const":
            v = int(e["v"]) & MASK64
            if v == 0 and allow_null:
                return "NULL"
            return "I" if v <= 0xFFFFFFFF else "J"
        if k == "sym":
            n = str(e["n"])
            if n == "this":
                return _class_to_desc(self.owner)
            if n == "caught_exc":
                return "Ljava/lang/Throwable;"
            if n in self.arg_slots:
                return self.arg_slots[n][1]
            if n in self.dual_phis:
                return self.dual_phis[n][1]
            if n in self.phi_types:
                return self.phi_types[n]
            return None
        if k == "ref":
            return _norm_type(str(e["t"]))
        if k == "str":
            return "Ljava/lang/String;"
        if k == "cls":
            return "Ljava/lang/Class;"
        if k == "newobj":
            return _class_to_desc(str(e["cls"]))
        if k == "newarr":
            return f"[{e['elem']}"
        if k == "box":
            return _class_to_desc(PRIM_TO_BOX[str(e["prim"])])
        if k == "hdl":
            hk = str(e["hk"])
            if hk == "lookup":
                return "Ljava/lang/invoke/MethodHandles$Lookup;"
            if hk == "class":
                return "Ljava/lang/Class;"
            return "Ljava/lang/Object;"
        if k == "mt":
            return "Ljava/lang/invoke/MethodType;"
        if k == "mh":
            return "Ljava/lang/invoke/MethodHandle;"
        if k == "flag":
            return "I"
        if k == "un":
            op = str(e["op"])
            if op in ("cvtsd2ss", "sqrtss", "cvtsi2ss", "cvtsi2ss32", "cvtsi2ss64"):
                return "F"
            if op in ("cvtss2sd", "sqrtsd", "cvtsi2sd", "cvtsi2sd32", "cvtsi2sd64", "floor_d", "ceil_d"):
                return "D"
            if op == "zext32":
                ad = self.deref(e["a"])
                if not (ad.get("k") == "sym" and str(ad["n"]) in self.dual_phis):
                    at = self._infer_expr_type(ad, allow_null=False)
                    if at is not None and _is_ref(at) and at != "NULL":
                        return at
            if op in (
                "zext8", "zext16", "zext32", "sext8", "sext16", "sext32",
                "cvttsd2si", "cvttsd2si32", "cvttss2si", "cvttss2si32",
                "cvtsd2si", "cvtsd2si32", "cvtss2si", "cvtss2si32",
                "bswap32", "popcnt", "bsf", "bsr", "cdq", "cwd",
            ):
                return "I"
            if op in ("cvttsd2si64", "cvttss2si64", "cvtsd2si64", "cvtss2si64", "bswap64", "cqo"):
                return "J"
            return "J" if int(e["w"]) == 64 else "I"
        if k == "bin":
            op = str(e["op"])
            if op in ("addsd", "subsd", "mulsd", "divsd", "minsd", "maxsd", "drem", "xorpd", "andpd", "orpd"):
                return "D"
            if op in ("addss", "subss", "mulss", "divss", "minss", "maxss", "frem", "xorps", "andps", "orps"):
                return "F"
            if op.startswith("cmp") and op.endswith(("sd", "ss")):
                return "I"
            return "J" if int(e["w"]) == 64 else "I"
        if k == "ter":
            return _merge_types(self._infer_expr_type(e["a"], allow_null=True), self._infer_expr_type(e["b"], allow_null=True))
        if k == "mem":
            return "J" if int(e["w"]) == 64 else "I"
        return None

    def _infer_phi_types(self) -> None:
        ref_hints: dict[str, str] = {}
        prim_hints: dict[str, str] = {}

        def _is_dead_high_mask(node: dict[str, object]) -> bool:
            if node.get("k") != "bin" or node.get("op") != "and" or int(node.get("w", 64)) != 64:
                return False
            a_d = self.deref(node["a"])
            b_d = self.deref(node["b"])
            for c_d in (b_d, a_d):
                if c_d.get("k") == "const" and (int(c_d["v"]) & 0xFFFFFFFF) == 0:
                    return True
            return False

        def add_hint(e_obj: object, want: str) -> None:
            e = self.deref(e_obj)
            k = e.get("k")
            nw = _norm_type(want)
            if k == "sym":
                n = str(e["n"])
                if n.startswith("phi_"):
                    if _is_ref(nw) and nw != "NULL":
                        self.phi_ref_hints.add(n)
                        prev = ref_hints.get(n)
                        ref_hints[n] = nw if prev is None else (_merge_types(prev, nw) or "Ljava/lang/Object;")
                    elif nw != "NULL":
                        self.phi_prim_hints.add(n)
                        prev = prim_hints.get(n)
                        if prev is None:
                            prim_hints[n] = nw
                        elif nw in ("D", "F"):
                            prim_hints[n] = nw
                        elif prev not in ("D", "F"):
                            prim_hints[n] = _merge_types(prev, nw) or "J"
            elif k == "ter" and e.get("op") == "cmovne":
                add_hint(e["a"], nw)
                add_hint(e["b"], nw)

        for b in self.blocks:
            for st in b["stmts"]:  # type: ignore[index]
                op = st["op"]
                if op in ("invokedynamic", "invoke_static"):
                    ps, _ = parse_jvm_signature(str(st["desc"]))
                    for a, pd in zip(st["args"], ps):
                        add_hint(a, pd)
                elif op in ("invoke_virtual", "invoke_special"):
                    add_hint(st["obj"], _class_to_desc(str(st["owner"])))
                    ps, _ = parse_jvm_signature(str(st["desc"]))
                    for a, pd in zip(st["args"], ps):
                        add_hint(a, pd)
                elif op == "invoke_native":
                    _own, _mnm, mdesc = _parse_sig(str(st["sig"]))
                    ps, _ = parse_jvm_signature(mdesc)
                    for a, pd in zip(st["args"][2:], ps):
                        add_hint(a, pd)
                elif op == "put_static":
                    add_hint(st["val"], str(st["desc"]))
                elif op == "get_field":
                    add_hint(st["obj"], _class_to_desc(str(st["owner"])))
                elif op == "put_field":
                    add_hint(st["obj"], _class_to_desc(str(st["owner"])))
                    add_hint(st["val"], str(st["desc"]))
                elif op == "new_array":
                    add_hint(st["len"], "I")
                elif op == "array_len":
                    cur_t = self._infer_expr_type(st["arr"], allow_null=False)
                    if not (cur_t and cur_t.startswith("[")):
                        add_hint(st["arr"], "[Ljava/lang/Object;")
                elif op == "array_load":
                    add_hint(st["arr"], f"[{st['elem']}")
                    add_hint(st["idx"], "I")
                elif op == "array_store":
                    add_hint(st["arr"], f"[{st['elem']}")
                    add_hint(st["idx"], "I")
                    add_hint(st["val"], str(st["elem"]))
                elif op == "instanceof":
                    add_hint(st["obj"], "Ljava/lang/Object;")
                elif op == "throw":
                    add_hint(st["obj"], "Ljava/lang/Throwable;")
                elif op == "get_string_chars":
                    add_hint(st["str"], "Ljava/lang/String;")
                elif op in ("array_region_get", "array_region_set"):
                    add_hint(st["arr"], f"[{st['elem']}")
                    add_hint(st["start"], "I")
                    add_hint(st["len"], "I")
                elif op == "multi_new_array":
                    for d_expr in st.get("dims", []):
                        add_hint(d_expr, "I")
            term = b.get("term") or {}
            if term.get("op") == "return" and "val" in term and self.ret_desc != "V":
                add_hint(term["val"], self.ret_desc)
            elif term.get("op") == "switch":
                add_hint(term["key"], "I")

        all_phis: set[str] = set(ref_hints) | set(prim_hints)
        for mv_map in (self.edge_moves, self.exc_edge_moves):
            for mvs in mv_map.values():
                all_phis.update(mvs.keys())

        ref_t: dict[str, str] = dict(ref_hints)
        prim_t: dict[str, str] = dict(prim_hints)

        def _merge_ref(p: str, t: str) -> bool:
            prev = ref_t.get(p)
            nxt = t if prev is None else (_merge_types(prev, t) or "Ljava/lang/Object;")
            if nxt.startswith("CONFLICT:"):
                nxt = "Ljava/lang/Object;"
            if nxt != prev:
                ref_t[p] = nxt
                return True
            return False

        def _merge_prim(p: str, t: str) -> bool:
            nt = _norm_type(t)
            prev = prim_t.get(p)
            nxt = nt if prev is None else (_merge_types(prev, nt) or "J")
            if nxt.startswith("CONFLICT:"):
                nxt = "J"
            if nxt != prev:
                prim_t[p] = nxt
                return True
            return False

        def _collect_rhs_kinds(e_obj: object, allow_null: bool = True) -> tuple[Optional[str], Optional[str]]:
            e = self.deref(e_obj)
            k = e.get("k")
            if k == "sym":
                n = str(e["n"])
                if n.startswith("phi_"):
                    return (ref_t.get(n), prim_t.get(n))
            if k == "ter" and e.get("op") == "cmovne":
                ra, pa = _collect_rhs_kinds(e["a"], allow_null=True)
                rb, pb = _collect_rhs_kinds(e["b"], allow_null=True)
                mr = ra if rb is None else (rb if ra is None else (_merge_types(ra, rb) or "Ljava/lang/Object;"))
                mp = pa if pb is None else (pb if pa is None else (_merge_types(pa, pb) or "J"))
                if mr and mr.startswith("CONFLICT:"):
                    mr = "Ljava/lang/Object;"
                if mp and mp.startswith("CONFLICT:"):
                    mp = "J"
                return (mr, mp)
            if k == "bin" and e.get("op") == "or" and int(e.get("w", 64)) == 64:
                ad = self.deref(e["a"])
                bd = self.deref(e["b"])
                if _is_dead_high_mask(ad) or _is_dead_high_mask(bd):
                    return (None, "J")
            rt = self._infer_expr_type(e, allow_null=allow_null)
            if rt is None or rt == "NULL":
                return (None, None)
            if _is_ref(rt):
                return (rt, None)
            return (None, rt)

        for _ in range(16):
            changed = False
            for mv_map in (self.edge_moves, self.exc_edge_moves):
                for mvs in mv_map.values():
                    for pname, rhs in mvs.items():
                        r_part, p_part = _collect_rhs_kinds(rhs, allow_null=True)
                        if r_part is not None and _merge_ref(pname, r_part):
                            changed = True
                        if p_part is not None and _merge_prim(pname, p_part):
                            changed = True
            if not changed:
                break

        for p in sorted(all_phis):
            rt = ref_t.get(p)
            pt = prim_t.get(p)
            if rt is not None and pt is not None:
                self.dual_phis[p] = (rt, pt)
            elif rt is not None:
                self.phi_types[p] = rt
            elif pt is not None:
                self.phi_types[p] = pt
            else:
                self.phi_types[p] = "I"

    def _alloc_all_locals(self) -> None:
        if self.has_catch:
            self.caught_slot = self.alloc_slot("Ljava/lang/Throwable;")
        for p in sorted(self.phi_types):
            self.phi_slots[p] = self.alloc_slot(self.phi_types[p])
        for p in sorted(self.dual_phis):
            rt, pt = self.dual_phis[p]
            self.phi_ref_slots[p] = self.alloc_slot(rt)
            self.phi_prim_slots[p] = self.alloc_slot(pt)
        for cid in sorted(self.cross_block_vals):
            t = self.ref_types.get(cid, "Ljava/lang/Object;")
            self.val_slots[cid] = self.alloc_slot(t)
        for cid in sorted(self.used_obj_ids):
            self.obj_slots[cid] = self.alloc_slot("Ljava/lang/Object;")
        for cid in sorted(self.used_arr_ids):
            self.arr_slots[cid] = self.alloc_slot("Ljava/lang/Object;")
        for cid in sorted(self.used_box_ids):
            self.box_slots[cid] = self.alloc_slot("Ljava/lang/Object;")

    def _slot_of_val(self, cid: int) -> Optional[int]:
        return self.val_slots[cid] if cid in self.val_slots else self.local_val_slots.get(cid)

    def _acquire_local_val_slot(self, cid: int, t: str) -> int:
        if cid in self.val_slots:
            return self.val_slots[cid]
        if cid in self.local_val_slots:
            return self.local_val_slots[cid]
        nt = _norm_type(t)
        bucket = "A" if _is_ref(nt) else nt
        free = self.local_val_pool_free[bucket]
        if free:
            slot = free.pop()
        else:
            slot = self.alloc_slot(nt)
            self.local_val_pool_all[bucket].append(slot)
        self.local_val_slots[cid] = slot
        return slot

    def _alloc_move_tmp(self, t: str) -> int:
        nt = _norm_type(t)
        bucket = "A" if _is_ref(nt) else nt
        used = self.move_used[bucket]
        lst = self.move_tmps[bucket]
        if used < len(lst):
            slot = lst[used]
            self.move_used[bucket] = used + 1
            return slot
        slot = self.alloc_slot(nt)
        lst.append(slot)
        self.move_used[bucket] = used + 1
        return slot

    def _compute_block_val_last_use(self, b: dict[str, object]) -> dict[int, int]:
        bid = int(b["id"])
        stmts: list[dict[str, object]] = b["stmts"]  # type: ignore[assignment]
        last: dict[int, int] = {}

        def mark(obj: object, pos: int, seen: set[int]) -> None:
            if isinstance(obj, dict):
                k = obj.get("k")
                if k == "pool":
                    pid = int(obj["id"])
                    if pid not in seen:
                        seen.add(pid)
                        mark(self.pool[pid], pos, seen)
                    return
                if k == "ref":
                    rid = int(obj["id"])
                    if rid in self.used_val_ids and rid not in self.cross_block_vals and pos > last.get(rid, -1):
                        last[rid] = pos
                    return
                for kk, vv in obj.items():
                    if kk != "k":
                        mark(vv, pos, seen)
            elif isinstance(obj, list):
                for it in obj:
                    mark(it, pos, seen)

        for si, st in enumerate(stmts):
            mark(st, si, set())
        for ee in b.get("exc_edges", []):  # type: ignore[index]
            si_e = int(ee["stmt_idx"])
            ek_e = f"{bid}:{si_e}->{int(ee['handler'])}"
            if ek_e in self.exc_edge_moves:
                mark(self.exc_edge_moves[ek_e], si_e, set())
        if b.get("term"):
            mark(b["term"], 999999, set())
        for _, dst in b.get("succs", []):  # type: ignore[index]
            mk = f"{bid}->{dst}"
            if mk in self.edge_moves:
                mark(self.edge_moves[mk], 999999, set())
        return last

    def _emit_moves(self, moves: dict[str, object]) -> None:
        if not moves:
            return
        ops: list[tuple[int, str, object]] = []
        for p, e in moves.items():
            if p in self.dual_phis:
                rt_p, pt_p = self.dual_phis[p]
                ed = self.deref(e)
                if ed.get("k") == "sym" and str(ed["n"]) in self.dual_phis:
                    qn = str(ed["n"])
                    ops.append((self.phi_ref_slots[p], rt_p, ("dual_ref", qn)))
                    ops.append((self.phi_prim_slots[p], pt_p, ("dual_prim", qn)))
                elif ed.get("k") == "const" and (int(ed["v"]) & MASK64) == 0:
                    ops.append((self.phi_ref_slots[p], rt_p, ("default", rt_p)))
                    ops.append((self.phi_prim_slots[p], pt_p, ("default", pt_p)))
                else:
                    src_t = self._infer_expr_type(ed, allow_null=True)
                    if src_t is not None and _is_ref(src_t) and src_t != "NULL":
                        ops.append((self.phi_ref_slots[p], rt_p, ("expr", e)))
                    elif ed.get("k") == "ter" and ed.get("op") == "cmovne":
                        ta = self._infer_expr_type(ed["a"], allow_null=True)
                        tb = self._infer_expr_type(ed["b"], allow_null=True)
                        has_r = any(t is not None and _is_ref(t) and t != "NULL" for t in (ta, tb))
                        has_p = any(t is not None and not _is_ref(t) and t != "NULL" for t in (ta, tb))
                        if has_r and has_p:
                            ops.append((self.phi_ref_slots[p], rt_p, ("cmov_ref", ed)))
                            ops.append((self.phi_prim_slots[p], pt_p, ("cmov_prim", ed)))
                        elif has_r:
                            ops.append((self.phi_ref_slots[p], rt_p, ("expr", e)))
                        else:
                            ops.append((self.phi_prim_slots[p], pt_p, ("expr", e)))
                    else:
                        ops.append((self.phi_prim_slots[p], pt_p, ("expr", e)))
            elif p in self.phi_slots:
                ops.append((self.phi_slots[p], self.phi_types[p], ("expr", e)))
        if not ops:
            return

        def _emit_src(spec: object, want_t: str) -> None:
            kind, payload = spec  # type: ignore[misc]
            if kind == "dual_ref":
                qn = str(payload)
                self.insns.append({"op": "VAR", "opcode": "ALOAD", "var": self.phi_ref_slots[qn]})
                self._coerce(self.dual_phis[qn][0], want_t)
            elif kind == "dual_prim":
                qn = str(payload)
                qt = self.dual_phis[qn][1]
                self.insns.append({"op": "VAR", "opcode": _load_op(qt), "var": self.phi_prim_slots[qn]})
                self._coerce(qt, want_t)
            elif kind == "default":
                self._emit_default_val(str(payload))
            elif kind == "cmov_ref":
                ce = payload  # type: ignore[assignment]
                l_f = self.new_label("DCMOV_F")
                l_e = self.new_label("DCMOV_E")
                self.emit_branch_if_false(ce["c"], l_f)
                bt = self._infer_expr_type(ce["b"], allow_null=True)
                if bt is not None and _is_ref(bt):
                    self.emit_expr(ce["b"], want_t)
                else:
                    self.insns.append({"op": "INSN", "opcode": "ACONST_NULL"})
                self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": l_e})
                self.insns.append({"op": "LABEL", "name": l_f})
                at = self._infer_expr_type(ce["a"], allow_null=True)
                if at is not None and _is_ref(at):
                    self.emit_expr(ce["a"], want_t)
                else:
                    self.insns.append({"op": "INSN", "opcode": "ACONST_NULL"})
                self.insns.append({"op": "LABEL", "name": l_e})
            elif kind == "cmov_prim":
                ce = payload  # type: ignore[assignment]
                l_f = self.new_label("DCMOV_F")
                l_e = self.new_label("DCMOV_E")
                self.emit_branch_if_false(ce["c"], l_f)
                bt = self._infer_expr_type(ce["b"], allow_null=True)
                if bt is not None and not _is_ref(bt):
                    self.emit_expr(ce["b"], want_t)
                else:
                    self._emit_default_val(want_t)
                self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": l_e})
                self.insns.append({"op": "LABEL", "name": l_f})
                at = self._infer_expr_type(ce["a"], allow_null=True)
                if at is not None and not _is_ref(at):
                    self.emit_expr(ce["a"], want_t)
                else:
                    self._emit_default_val(want_t)
                self.insns.append({"op": "LABEL", "name": l_e})
            else:
                self.emit_expr(payload, want_t)

        if len(ops) == 1:
            dst_slot, t, spec = ops[0]
            _emit_src(spec, t)
            self.insns.append({"op": "VAR", "opcode": _store_op(t), "var": dst_slot})
            return
        for k in self.move_used:
            self.move_used[k] = 0
        tmps: list[tuple[int, int, str]] = []
        for dst_slot, t, spec in ops:
            _emit_src(spec, t)
            tmp = self._alloc_move_tmp(t)
            self.insns.append({"op": "VAR", "opcode": _store_op(t), "var": tmp})
            tmps.append((dst_slot, tmp, t))
        for dst_slot, tmp, t in tmps:
            self.insns.append({"op": "VAR", "opcode": _load_op(t), "var": tmp})
            self.insns.append({"op": "VAR", "opcode": _store_op(t), "var": dst_slot})

    def _store_stmt_result(self, cid: int, desc: str) -> None:
        if cid in self.used_val_ids:
            slot = self._acquire_local_val_slot(cid, desc)
            self.insns.append({"op": "VAR", "opcode": _store_op(desc), "var": slot})
        else:
            self.insns.append({"op": "INSN", "opcode": "POP2" if _is_wide(desc) else "POP"})

    def _emit_stmt(self, st: dict[str, object]) -> bool:
        op = str(st["op"])
        cid = int(st.get("id", -1))

        if op in ("exc_clear", "new_obj", "comment", "cmpxchg_store", "global_store"):
            return False
        if op == "monitor_enter":
            self.emit_expr(st["obj"], "Ljava/lang/Object;")
            self.insns.append({"op": "INSN", "opcode": "MONITORENTER"})
            return False
        if op == "monitor_exit":
            self.emit_expr(st["obj"], "Ljava/lang/Object;")
            self.insns.append({"op": "INSN", "opcode": "MONITOREXIT"})
            return False
        if op == "is_same_obj":
            l_eq = self.new_label("SAME_T")
            l_end = self.new_label("SAME_E")
            self.emit_expr(st["a"], "Ljava/lang/Object;")
            self.emit_expr(st["b"], "Ljava/lang/Object;")
            self.insns.append({"op": "JUMP", "opcode": "IF_ACMPEQ", "target": l_eq})
            self.insns.append({"op": "INSN", "opcode": "ICONST_0"})
            self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": l_end})
            self.insns.append({"op": "LABEL", "name": l_eq})
            self.insns.append({"op": "INSN", "opcode": "ICONST_1"})
            self.insns.append({"op": "LABEL", "name": l_end})
            self._store_stmt_result(cid, "I")
            return False
        if op == "get_static":
            desc = str(st["desc"])
            self.insns.append({"op": "FIELD", "opcode": "GETSTATIC", "owner": str(st["owner"]), "name": str(st["name"]), "desc": desc})
            self._store_stmt_result(cid, desc)
            return False
        if op == "put_static":
            desc = str(st["desc"])
            self.emit_expr(st["val"], desc)
            self.insns.append({"op": "FIELD", "opcode": "PUTSTATIC", "owner": str(st["owner"]), "name": str(st["name"]), "desc": desc})
            return False
        if op == "get_field":
            desc = str(st["desc"])
            self.emit_expr(st["obj"], _class_to_desc(str(st["owner"])))
            self.insns.append({"op": "FIELD", "opcode": "GETFIELD", "owner": str(st["owner"]), "name": str(st["name"]), "desc": desc})
            self._store_stmt_result(cid, desc)
            return False
        if op == "put_field":
            desc = str(st["desc"])
            self.emit_expr(st["obj"], _class_to_desc(str(st["owner"])))
            self.emit_expr(st["val"], desc)
            self.insns.append({"op": "FIELD", "opcode": "PUTFIELD", "owner": str(st["owner"]), "name": str(st["name"]), "desc": desc})
            return False
        if op == "new_array":
            elem = str(st["elem"])
            self.emit_expr(st["len"], "I")
            if elem in NEWARRAY_CODES:
                self.insns.append({"op": "INT", "opcode": "NEWARRAY", "operand": NEWARRAY_CODES[elem]})
            else:
                self.insns.append({"op": "TYPE", "opcode": "ANEWARRAY", "desc": _desc_to_internal(elem)})
            if cid in self.arr_slots:
                self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": self.arr_slots[cid]})
            else:
                self.insns.append({"op": "INSN", "opcode": "POP"})
            return False
        if op == "array_len":
            arr_t = self._infer_expr_type(st["arr"], allow_null=False)
            want_arr = arr_t if (arr_t and arr_t.startswith("[")) else "[Ljava/lang/Object;"
            self.emit_expr(st["arr"], want_arr)
            self.insns.append({"op": "INSN", "opcode": "ARRAYLENGTH"})
            self._store_stmt_result(cid, "I")
            return False
        if op == "array_load":
            elem = str(st["elem"])
            self.emit_expr(st["arr"], f"[{elem}")
            self.emit_expr(st["idx"], "I")
            self.insns.append({"op": "INSN", "opcode": _arr_load_op(elem)})
            self._store_stmt_result(cid, elem)
            return False
        if op == "array_store":
            elem = str(st["elem"])
            self.emit_expr(st["arr"], f"[{elem}")
            self.emit_expr(st["idx"], "I")
            self.emit_expr(st["val"], elem)
            self.insns.append({"op": "INSN", "opcode": _arr_store_op(elem)})
            return False
        if op == "multi_new_array":
            dims = list(st.get("dims", []))  # type: ignore[arg-type]
            for d_expr in dims:
                self.emit_expr(d_expr, "I")
            self.insns.append({"op": "MULTIANEWARRAY", "desc": str(st["desc"]), "dims": len(dims)})
            if cid in self.arr_slots:
                self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": self.arr_slots[cid]})
            else:
                self._store_stmt_result(cid, str(st["desc"]))
            return False
        if op == "get_string_chars":
            self.emit_expr(st["str"], "Ljava/lang/String;")
            self.insns.append({"op": "METHOD", "opcode": "INVOKEVIRTUAL", "owner": "java/lang/String", "name": "toCharArray", "desc": "()[C"})
            self._store_stmt_result(cid, "[C")
            return False
        if op == "array_region_get":
            elem = str(st["elem"])
            arr_desc = f"[{elem}"
            self.emit_expr(st["len"], "I")
            if elem in NEWARRAY_CODES:
                self.insns.append({"op": "INT", "opcode": "NEWARRAY", "operand": NEWARRAY_CODES[elem]})
            else:
                self.insns.append({"op": "TYPE", "opcode": "ANEWARRAY", "desc": _desc_to_internal(elem)})
            dst_tmp = self._alloc_block_tmp(arr_desc)
            self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": dst_tmp})
            self.emit_expr(st["arr"], arr_desc)
            self.emit_expr(st["start"], "I")
            self.insns.append({"op": "VAR", "opcode": "ALOAD", "var": dst_tmp})
            self.insns.append({"op": "INSN", "opcode": "ICONST_0"})
            self.emit_expr(st["len"], "I")
            self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/System", "name": "arraycopy", "desc": "(Ljava/lang/Object;ILjava/lang/Object;II)V"})
            self.insns.append({"op": "VAR", "opcode": "ALOAD", "var": dst_tmp})
            self._store_stmt_result(cid, arr_desc)
            return False
        if op == "array_region_set":
            buf_obj = st.get("buf")
            if isinstance(buf_obj, dict):
                bt = self._infer_expr_type(buf_obj, allow_null=False)
                if bt and bt.startswith("["):
                    elem = str(st["elem"])
                    self.emit_expr(buf_obj, f"[{elem}")
                    self.insns.append({"op": "INSN", "opcode": "ICONST_0"})
                    self.emit_expr(st["arr"], f"[{elem}")
                    self.emit_expr(st["start"], "I")
                    self.emit_expr(st["len"], "I")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/System", "name": "arraycopy", "desc": "(Ljava/lang/Object;ILjava/lang/Object;II)V"})
            return False
        if op == "memcpy":
            dst_obj = st.get("dst")
            src_obj = st.get("src")
            if isinstance(dst_obj, dict) and isinstance(src_obj, dict):
                dt = self._infer_expr_type(dst_obj, allow_null=False)
                st_t = self._infer_expr_type(src_obj, allow_null=False)
                if dt and dt.startswith("[") and st_t and st_t.startswith("["):
                    self.emit_expr(src_obj, st_t)
                    self.insns.append({"op": "INSN", "opcode": "ICONST_0"})
                    self.emit_expr(dst_obj, dt)
                    self.insns.append({"op": "INSN", "opcode": "ICONST_0"})
                    self.emit_expr(st["n"], "I")
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/System", "name": "arraycopy", "desc": "(Ljava/lang/Object;ILjava/lang/Object;II)V"})
            return False
        if op in ("new_string_utf", "new_string"):
            val = st.get("val", st.get("str"))
            if isinstance(val, str):
                self.insns.append({"op": "LDC", "t": "S", "v": val})
                self._store_stmt_result(cid, "Ljava/lang/String;")
            return False
        if op == "find_class":
            cls = st.get("cls")
            if isinstance(cls, str) and cls:
                if cls in PRIM_TO_BOX:
                    self.insns.append({"op": "FIELD", "opcode": "GETSTATIC", "owner": PRIM_TO_BOX[cls], "name": "TYPE", "desc": "Ljava/lang/Class;"})
                else:
                    self.insns.append({"op": "LDC", "t": "T", "v": cls})
                self._store_stmt_result(cid, "Ljava/lang/Class;")
            return False
        if op == "instanceof":
            self.emit_expr(st["obj"], "Ljava/lang/Object;")
            self.insns.append({"op": "TYPE", "opcode": "INSTANCEOF", "desc": str(st["cls"])})
            self._store_stmt_result(cid, "I")
            return False
        if op == "invoke_static":
            owner, mname, mdesc = str(st["owner"]), str(st["name"]), str(st["desc"])
            ps, rdt = parse_jvm_signature(mdesc)
            for a, pd in zip(st["args"], ps):
                self.emit_expr(a, pd)
            self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": owner, "name": mname, "desc": mdesc})
            if rdt != "V":
                if cid in self.box_slots:
                    self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": self.box_slots[cid]})
                else:
                    self._store_stmt_result(cid, rdt)
            return False
        if op == "invoke_virtual":
            owner, mname, mdesc = str(st["owner"]), str(st["name"]), str(st["desc"])
            ps, rdt = parse_jvm_signature(mdesc)
            self.emit_expr(st["obj"], _class_to_desc(owner))
            for a, pd in zip(st["args"], ps):
                self.emit_expr(a, pd)
            self.insns.append({"op": "METHOD", "opcode": "INVOKEVIRTUAL", "owner": owner, "name": mname, "desc": mdesc})
            if rdt != "V":
                self._store_stmt_result(cid, rdt)
            return False
        if op == "invoke_special":
            owner, mname, mdesc = str(st["owner"]), str(st["name"]), str(st["desc"])
            ps, rdt = parse_jvm_signature(mdesc)
            obj_d = self.deref(st["obj"])
            if mname == "<init>" and not (obj_d.get("k") == "sym" and obj_d.get("n") == "this"):
                if obj_d.get("k") == "newobj":
                    ncid = int(obj_d["id"])
                    cls = str(obj_d["cls"])
                    self.insns.append({"op": "TYPE", "opcode": "NEW", "desc": cls})
                    if ncid in self.obj_slots:
                        self.insns.append({"op": "INSN", "opcode": "DUP"})
                    for a, pd in zip(st["args"], ps):
                        self.emit_expr(a, pd)
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESPECIAL", "owner": owner, "name": mname, "desc": mdesc})
                    if ncid in self.obj_slots:
                        self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": self.obj_slots[ncid]})
                    return False
                if obj_d.get("k") == "sym" and (str(obj_d["n"]) in self.phi_slots or str(obj_d["n"]) in self.phi_ref_slots):
                    pn = str(obj_d["n"])
                    self.insns.append({"op": "TYPE", "opcode": "NEW", "desc": owner})
                    self.insns.append({"op": "INSN", "opcode": "DUP"})
                    for a, pd in zip(st["args"], ps):
                        self.emit_expr(a, pd)
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESPECIAL", "owner": owner, "name": mname, "desc": mdesc})
                    target_slot = self.phi_ref_slots[pn] if pn in self.phi_ref_slots else self.phi_slots[pn]
                    self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": target_slot})
                    return False
            want_recv = _class_to_desc(self.owner) if (mname != "<init>" and obj_d.get("k") == "sym" and obj_d.get("n") == "this") else _class_to_desc(owner)
            self.emit_expr(st["obj"], want_recv)
            for a, pd in zip(st["args"], ps):
                self.emit_expr(a, pd)
            self.insns.append({"op": "METHOD", "opcode": "INVOKESPECIAL", "owner": owner, "name": mname, "desc": mdesc})
            if rdt != "V":
                self._store_stmt_result(cid, rdt)
            return False
        if op == "invoke_native":
            owner, mname, mdesc = _parse_sig(str(st["sig"]))
            is_st = self.static_flags.get((owner, mname, mdesc), True)
            ps, rdt = parse_jvm_signature(mdesc)
            if not is_st:
                self.emit_expr(st["args"][1], _class_to_desc(owner))
            for a, pd in zip(st["args"][2:], ps):
                self.emit_expr(a, pd)
            self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC" if is_st else "INVOKEVIRTUAL", "owner": owner, "name": mname, "desc": mdesc})
            if rdt != "V":
                self._store_stmt_result(cid, rdt)
            return False
        if op == "invokedynamic":
            mdesc = str(st["desc"])
            ps, rdt = parse_jvm_signature(mdesc)
            for a, pd in zip(st["args"], ps):
                self.emit_expr(a, pd)
            self.insns.append({
                "op": "INDY",
                "name": str(st["name"]),
                "desc": mdesc,
                "bsmOwner": str(st["bsmOwner"]),
                "bsmName": str(st["bsmName"]),
                "bsmDesc": str(st["bsmDesc"]),
                "bsmArgs": st["bsmArgs"],
            })
            if rdt != "V":
                self._store_stmt_result(cid, rdt)
            return False
        if op == "throw_new":
            cls = str(st["cls"])
            msg = st.get("msg")
            self.insns.append({"op": "TYPE", "opcode": "NEW", "desc": cls})
            self.insns.append({"op": "INSN", "opcode": "DUP"})
            if msg is not None:
                self.insns.append({"op": "LDC", "t": "S", "v": str(msg)})
                self.insns.append({"op": "METHOD", "opcode": "INVOKESPECIAL", "owner": cls, "name": "<init>", "desc": "(Ljava/lang/String;)V"})
            else:
                self.insns.append({"op": "METHOD", "opcode": "INVOKESPECIAL", "owner": cls, "name": "<init>", "desc": "()V"})
            self.insns.append({"op": "INSN", "opcode": "ATHROW"})
            return True
        if op == "throw":
            self.emit_expr(st["obj"], "Ljava/lang/Throwable;")
            self.insns.append({"op": "INSN", "opcode": "ATHROW"})
            return True
        raise RuntimeError(f"{self.sig}: 未知语句操作 {op}")

    def lift(self) -> dict[str, object]:
        self._prescan_uses_and_pairs()
        self._infer_phi_types()
        self._alloc_all_locals()

        for b in self.blocks:
            bid = int(b["id"])
            stmts: list[dict[str, object]] = b["stmts"]  # type: ignore[assignment]
            exc_edges: list[dict[str, object]] = b.get("exc_edges", [])  # type: ignore[assignment]
            exc_by_si: dict[int, int] = {int(ee["stmt_idx"]): int(ee["handler"]) for ee in exc_edges}
            b_mvs: list[object] = []
            for si_m, h_m in exc_by_si.items():
                ek_m = f"{bid}:{si_m}->{h_m}"
                if ek_m in self.exc_edge_moves:
                    b_mvs.append(self.exc_edge_moves[ek_m])
            for _, dst_m in b.get("succs", []):  # type: ignore[index]
                mk = f"{bid}->{dst_m}"
                if mk in self.edge_moves:
                    b_mvs.append(self.edge_moves[mk])
            self._reset_block_cache([stmts, b.get("term"), b_mvs])
            self.local_val_slots = {}
            self.local_val_pool_free = {bk: list(bl) for bk, bl in self.local_val_pool_all.items()}
            local_last_use = self._compute_block_val_last_use(b)
            self.insns.append({"op": "LABEL", "name": f"B{bid}"})
            if bid == 0:
                self._emit_prologue_inits()
            if b["is_catch"]:
                assert self.caught_slot is not None
                self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": self.caught_slot})

            thrown = False
            open_handler: Optional[int] = None
            open_start: Optional[str] = None
            last_end: Optional[str] = None

            for si, st in enumerate(stmts):
                h_bid = exc_by_si.get(si)
                if h_bid is not None:
                    ek = f"{bid}:{si}->{h_bid}"
                    if ek in self.exc_edge_moves:
                        self._emit_moves(self.exc_edge_moves[ek])
                        self.block_pool_cache = {}
                if st["op"] in ("exc_clear", "new_obj"):
                    if h_bid is not None and open_handler != h_bid and open_handler is not None and open_start is not None and last_end is not None:
                        self.try_catches.append({"start": open_start, "end": last_end, "handler": f"B{open_handler}", "type": None})
                        open_handler = None
                        open_start = None
                    continue

                l_s = f"L_b{bid}_s{si}"
                l_e = f"L_b{bid}_s{si}_e"
                self.insns.append({"op": "LABEL", "name": l_s})
                thrown = self._emit_stmt(st)
                self.insns.append({"op": "LABEL", "name": l_e})
                for lcid, lslot in list(self.local_val_slots.items()):
                    if local_last_use.get(lcid, -1) <= si:
                        lt = self.ref_types.get(lcid, "Ljava/lang/Object;")
                        lbucket = "A" if _is_ref(lt) else lt
                        self.local_val_pool_free[lbucket].append(lslot)
                        del self.local_val_slots[lcid]

                if h_bid is not None:
                    if open_handler == h_bid:
                        last_end = l_e
                    else:
                        if open_handler is not None and open_start is not None and last_end is not None:
                            self.try_catches.append({"start": open_start, "end": last_end, "handler": f"B{open_handler}", "type": None})
                        open_handler = h_bid
                        open_start = l_s
                        last_end = l_e
                elif open_handler is not None and open_start is not None and last_end is not None:
                    self.try_catches.append({"start": open_start, "end": last_end, "handler": f"B{open_handler}", "type": None})
                    open_handler = None
                    open_start = None
                    last_end = None

                if thrown:
                    break

            if open_handler is not None and open_start is not None and last_end is not None:
                self.try_catches.append({"start": open_start, "end": last_end, "handler": f"B{open_handler}", "type": None})

            if thrown:
                continue

            term = b.get("term") or {}
            top = term.get("op")
            if top == "return":
                if self.ret_desc == "V":
                    self.insns.append({"op": "INSN", "opcode": "RETURN"})
                else:
                    self.emit_expr(term["val"], self.ret_desc)
                    self.insns.append({"op": "INSN", "opcode": _ret_op(self.ret_desc)})
            elif top == "goto":
                dst = int(term["target"])
                mv = self.edge_moves.get(f"{bid}->{dst}")
                if mv:
                    self._emit_moves(mv)
                self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": f"B{dst}"})
            elif top == "branch":
                tk = int(term["true"])
                ft = int(term["false"])
                mv_t = self.edge_moves.get(f"{bid}->{tk}")
                mv_f = self.edge_moves.get(f"{bid}->{ft}")
                if mv_t:
                    l_t = f"L_edge_{bid}_{tk}_T"
                    self.emit_branch_if_true(term["cond"], l_t)
                    self.block_pool_cache = {}
                    if mv_f:
                        self._emit_moves(mv_f)
                    self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": f"B{ft}"})
                    self.insns.append({"op": "LABEL", "name": l_t})
                    self.block_pool_cache = {}
                    self._emit_moves(mv_t)
                    self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": f"B{tk}"})
                else:
                    self.emit_branch_if_true(term["cond"], f"B{tk}")
                    self.block_pool_cache = {}
                    if mv_f:
                        self._emit_moves(mv_f)
                    self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": f"B{ft}"})
            elif top == "switch":
                self.emit_expr(term["key"], "I")
                raw_cases = sorted(((int(k), int(t)) for k, t in term["cases"]), key=lambda x: x[0])
                dflt_bid = int(term["default"])
                all_targets = [dflt_bid] + [t for _, t in raw_cases]
                trampolines: dict[int, str] = {}
                target_lbl: dict[int, str] = {}
                for dst_s in dict.fromkeys(all_targets):
                    mv_s = self.edge_moves.get(f"{bid}->{dst_s}")
                    if mv_s:
                        tl = f"L_sw_{bid}_{dst_s}"
                        trampolines[dst_s] = tl
                        target_lbl[dst_s] = tl
                    else:
                        target_lbl[dst_s] = f"B{dst_s}"
                if raw_cases:
                    min_k = raw_cases[0][0]
                    max_k = raw_cases[-1][0]
                    span = max_k - min_k + 1
                    if span <= max(16, 2 * len(raw_cases) + 4) and (max_k - min_k) <= 4096:
                        case_map = {k: t for k, t in raw_cases}
                        labels_arr = [target_lbl[case_map.get(kv, dflt_bid)] for kv in range(min_k, max_k + 1)]
                        self.insns.append({
                            "op": "TABLESWITCH",
                            "min": min_k,
                            "max": max_k,
                            "default": target_lbl[dflt_bid],
                            "labels": labels_arr,
                        })
                    else:
                        keys_arr = [k for k, _ in raw_cases]
                        labels_arr = [target_lbl[t] for _, t in raw_cases]
                        self.insns.append({
                            "op": "LOOKUPSWITCH",
                            "default": target_lbl[dflt_bid],
                            "keys": keys_arr,
                            "labels": labels_arr,
                        })
                else:
                    self.insns.append({"op": "INSN", "opcode": "POP"})
                    self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": target_lbl[dflt_bid]})
                for dst_s, tl in trampolines.items():
                    self.insns.append({"op": "LABEL", "name": tl})
                    self.block_pool_cache = {}
                    self._emit_moves(self.edge_moves[f"{bid}->{dst_s}"])
                    self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": f"B{dst_s}"})
            else:
                raise RuntimeError(f"{self.sig} B{bid}: 未知终结符 {term}")

        return {
            "owner": self.owner,
            "name": self.name,
            "desc": self.desc,
            "is_static": self.is_static,
            "max_locals_hint": self.next_local,
            "try_catches": self.try_catches,
            "insns": self.insns,
        }


def lift_method_ir(
    ir_method: dict[str, object],
    mem: Optional[StaticMemory] = None,
    static_flags: Optional[dict[tuple[str, str, str], bool]] = None,
) -> tuple[dict[str, object], list[str], list[str]]:
    lifter = MethodLifter(ir_method, mem=mem, static_flags=static_flags)
    res = lifter.lift()
    return res, sorted(lifter.unknown_syms), list(lifter.conflicts)


def lift_ir_bundle(
    methods: list[dict[str, object]],
    mem: Optional[StaticMemory] = None,
    static_flags: Optional[dict[tuple[str, str, str], bool]] = None,
    out_bundle_path: Optional[Path | str] = None,
) -> dict[str, object]:
    eff_mem = mem if mem is not None else StaticMemory.empty()
    eff_flags = static_flags if static_flags is not None else {}
    records: list[dict[str, object]] = []
    out_lines: list[str] = []
    tot_insns = 0
    tot_tc = 0
    unknown_syms: dict[str, list[str]] = {}
    conflicts: dict[str, list[str]] = {}

    for m in methods:
        res, unk, cf = lift_method_ir(m, mem=eff_mem, static_flags=eff_flags)
        records.append(res)
        tot_insns += len(res["insns"])  # type: ignore[arg-type]
        tot_tc += len(res["try_catches"])  # type: ignore[arg-type]
        sig = str(m.get("sig", f"{m['owner']}.{m['name']}{m['desc']}"))
        if unk:
            unknown_syms[sig] = unk
        if cf:
            conflicts[sig] = cf[:5]
        out_lines.append(json.dumps(res, ensure_ascii=False, separators=(",", ":")))

    if out_bundle_path is not None:
        bp = Path(out_bundle_path)
        bp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

    return {
        "method_count": len(records),
        "total_insns": tot_insns,
        "total_try_catches": tot_tc,
        "unknown_syms": unknown_syms,
        "conflicts": conflicts,
        "records": records,
    }
