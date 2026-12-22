from __future__ import annotations

import io
import json
from pathlib import Path
import struct
from typing import Optional
import zipfile

from prismdeobf.runtime.jni import parse_jvm_signature

from . import expr as uf

MASK64 = (1 << 64) - 1
MASK32 = 0xFFFFFFFF

PRIM_TO_BOX = {
    "Z": "java/lang/Boolean",
    "B": "java/lang/Byte",
    "C": "java/lang/Character",
    "S": "java/lang/Short",
    "I": "java/lang/Integer",
    "J": "java/lang/Long",
    "F": "java/lang/Float",
    "D": "java/lang/Double",
}
NEWARRAY_CODES = {
    "Z": 4, "C": 5, "F": 6, "D": 7, "B": 8, "S": 9, "I": 10, "J": 11,
}
INT_TYPES = {"Z", "B", "C", "S", "I"}


def _is_ref(t: str) -> bool:
    return t.startswith(("L", "[")) or t == "NULL"


def _is_wide(t: str) -> bool:
    return t in ("J", "D")


def _norm_type(t: str) -> str:
    return "I" if t in INT_TYPES else t


def _s32(v: int) -> int:
    v &= MASK32
    return v - 0x100000000 if v >= 0x80000000 else v


def _s64(v: int) -> int:
    v &= MASK64
    return v - (1 << 64) if v >= (1 << 63) else v


def _parse_sig(lbl: str) -> tuple[str, str, str]:
    dot = lbl.index(".")
    owner = lbl[:dot]
    rest = lbl[dot + 1:]
    p = rest.index("(")
    return owner, rest[:p], rest[p:]


def _class_to_desc(cls: str) -> str:
    if cls.startswith("[") or (cls.startswith("L") and cls.endswith(";")):
        return cls
    return f"L{cls};"


def _desc_to_internal(desc: str) -> str:
    if desc.startswith("L") and desc.endswith(";"):
        return desc[1:-1]
    return desc


def _merge_types(t1: Optional[str], t2: Optional[str]) -> Optional[str]:
    if t1 is None or t1 == "NULL":
        return t2
    if t2 is None or t2 == "NULL":
        return t1
    n1, n2 = _norm_type(t1), _norm_type(t2)
    if n1 == n2:
        return n1
    if _is_ref(n1) and _is_ref(n2):
        return "Ljava/lang/Object;"
    if {n1, n2} == {"I", "J"}:
        return "J"
    if {n1, n2} == {"I", "F"}:
        return "I"
    if {n1, n2} == {"J", "D"}:
        return "J"
    if {n1, n2} in ({"I", "D"}, {"J", "F"}, {"F", "D"}):
        return "J"
    return "CONFLICT:" + n1 + "|" + n2


def load_jar_method_static_flags(jar_source: Path | str | bytes) -> dict[tuple[str, str, str], bool]:
    flags: dict[tuple[str, str, str], bool] = {}
    zf = zipfile.ZipFile(io.BytesIO(jar_source), "r") if isinstance(jar_source, (bytes, bytearray)) else zipfile.ZipFile(jar_source, "r")
    with zf:
        for name in zf.namelist():
            if not name.endswith(".class"):
                continue
            data = zf.read(name)
            pos = 8
            cp_count = struct.unpack_from(">H", data, pos)[0]
            pos += 2
            cp: list[object] = [None] * cp_count
            i = 1
            while i < cp_count:
                tag = data[pos]
                pos += 1
                if tag == 1:
                    ln = struct.unpack_from(">H", data, pos)[0]
                    pos += 2
                    cp[i] = data[pos : pos + ln].decode("utf-8", errors="replace")
                    pos += ln
                elif tag in (3, 4, 9, 10, 11, 12, 17, 18):
                    if tag in (3, 4):
                        pos += 4
                    else:
                        a, b = struct.unpack_from(">HH", data, pos)
                        cp[i] = (tag, a, b)
                        pos += 4
                elif tag in (5, 6):
                    pos += 8
                    i += 1
                elif tag in (7, 8, 16, 19, 20):
                    a = struct.unpack_from(">H", data, pos)[0]
                    cp[i] = (tag, a)
                    pos += 2
                elif tag == 15:
                    pos += 3
                else:
                    raise ValueError(f"Unknown CP tag {tag} in {name}")
                i += 1
            _acc, this_idx, _sup_idx, if_cnt = struct.unpack_from(">HHHH", data, pos)
            pos += 8 + if_cnt * 2
            owner = str(cp[cp[this_idx][1]])  # type: ignore[index]
            f_cnt = struct.unpack_from(">H", data, pos)[0]
            pos += 2
            for _ in range(f_cnt):
                _fa, _fn, _fd, ac = struct.unpack_from(">HHHH", data, pos)
                pos += 8
                for _ in range(ac):
                    _an, al = struct.unpack_from(">HI", data, pos)
                    pos += 6 + al
            m_cnt = struct.unpack_from(">H", data, pos)[0]
            pos += 2
            for _ in range(m_cnt):
                ma, mn, md, ac = struct.unpack_from(">HHHH", data, pos)
                pos += 8
                flags[(owner, str(cp[mn]), str(cp[md]))] = bool(ma & 0x0008)
                for _ in range(ac):
                    _an, al = struct.unpack_from(">HI", data, pos)
                    pos += 6 + al
    return flags


def _iconst(insns: list[dict[str, object]], val: int) -> None:
    sv = _s32(val)
    if -1 <= sv <= 5:
        name = "ICONST_M1" if sv == -1 else f"ICONST_{sv}"
        insns.append({"op": "INSN", "opcode": name})
    elif -128 <= sv <= 127:
        insns.append({"op": "INT", "opcode": "BIPUSH", "operand": sv})
    elif -32768 <= sv <= 32767:
        insns.append({"op": "INT", "opcode": "SIPUSH", "operand": sv})
    else:
        insns.append({"op": "LDC", "t": "I", "v": sv})


def _lconst(insns: list[dict[str, object]], val: int) -> None:
    sv = _s64(val)
    if sv == 0:
        insns.append({"op": "INSN", "opcode": "LCONST_0"})
    elif sv == 1:
        insns.append({"op": "INSN", "opcode": "LCONST_1"})
    else:
        insns.append({"op": "LDC", "t": "J", "v": sv})


def _fconst(insns: list[dict[str, object]], bits: int) -> None:
    bits &= MASK32
    if bits == 0:
        insns.append({"op": "INSN", "opcode": "FCONST_0"})
    elif bits == 0x3F800000:
        insns.append({"op": "INSN", "opcode": "FCONST_1"})
    elif bits == 0x40000000:
        insns.append({"op": "INSN", "opcode": "FCONST_2"})
    else:
        insns.append({"op": "LDC", "t": "F", "v": bits})


def _dconst(insns: list[dict[str, object]], bits: int) -> None:
    bits &= MASK64
    if bits == 0:
        insns.append({"op": "INSN", "opcode": "DCONST_0"})
    elif bits == 0x3FF0000000000000:
        insns.append({"op": "INSN", "opcode": "DCONST_1"})
    else:
        insns.append({"op": "LDC", "t": "D", "v": bits})


def _load_op(t: str) -> str:
    if _is_ref(t):
        return "ALOAD"
    return {"J": "LLOAD", "F": "FLOAD", "D": "DLOAD"}.get(t, "ILOAD")


def _store_op(t: str) -> str:
    if _is_ref(t):
        return "ASTORE"
    return {"J": "LSTORE", "F": "FSTORE", "D": "DSTORE"}.get(t, "ISTORE")


def _ret_op(t: str) -> str:
    if t == "V":
        return "RETURN"
    if _is_ref(t):
        return "ARETURN"
    return {"J": "LRETURN", "F": "FRETURN", "D": "DRETURN"}.get(t, "IRETURN")


def _arr_load_op(elem: str) -> str:
    return {
        "Z": "BALOAD", "B": "BALOAD", "C": "CALOAD", "S": "SALOAD",
        "I": "IALOAD", "J": "LALOAD", "F": "FALOAD", "D": "DALOAD",
    }.get(elem, "AALOAD")


def _arr_store_op(elem: str) -> str:
    return {
        "Z": "BASTORE", "B": "BASTORE", "C": "CASTORE", "S": "SASTORE",
        "I": "IASTORE", "J": "LASTORE", "F": "FASTORE", "D": "DASTORE",
    }.get(elem, "AASTORE")


class MethodLifter:
    def __init__(
        self,
        m: dict[str, object],
        mem: Optional[uf.StaticMemory] = None,
        static_flags: Optional[dict[tuple[str, str, str], bool]] = None,
    ) -> None:
        self.m = m
        self.mem = mem if mem is not None else uf.StaticMemory.empty()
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
            if op == "cvtsd2ss":
                return "F"
            if op in ("zext8", "zext16", "zext32", "sext8", "sext16", "sext32"):
                return "I"
            return "J" if int(e["w"]) == 64 else "I"
        if k == "bin":
            op = str(e["op"])
            if op == "addsd":
                return "D"
            if op == "addss":
                return "F"
            if op == "cmpneqss":
                return "I"
            return "J" if int(e["w"]) == 64 else "I"
        if k == "ter":
            return _merge_types(self._infer_expr_type(e["a"], allow_null=True), self._infer_expr_type(e["b"], allow_null=True))
        if k == "mem":
            return "J" if int(e["w"]) == 64 else "I"
        return None

    def _infer_phi_types(self) -> None:
        hints: dict[str, str] = {}

        def add_hint(e_obj: object, want: str) -> None:
            e = self.deref(e_obj)
            k = e.get("k")
            nw = _norm_type(want)
            if k == "sym":
                n = str(e["n"])
                if n.startswith("phi_"):
                    prev = hints.get(n)
                    if prev is None:
                        hints[n] = nw
                    elif _is_ref(prev) and _is_ref(nw):
                        hints[n] = _merge_types(prev, nw) or "Ljava/lang/Object;"
                    elif nw in ("D", "F") or _is_ref(nw):
                        hints[n] = nw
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
            term = b.get("term") or {}
            if term.get("op") == "return" and "val" in term and self.ret_desc != "V":
                add_hint(term["val"], self.ret_desc)

        all_phis: set[str] = set(hints)
        for mv_map in (self.edge_moves, self.exc_edge_moves):
            for mvs in mv_map.values():
                all_phis.update(mvs.keys())
        for p, t in hints.items():
            self.phi_types[p] = t

        for _ in range(16):
            changed = False
            for mv_map in (self.edge_moves, self.exc_edge_moves):
                for mvs in mv_map.values():
                    for pname, rhs in mvs.items():
                        rt = self._infer_expr_type(rhs, allow_null=True)
                        if rt is None or rt == "NULL":
                            continue
                        prev = self.phi_types.get(pname)
                        merged = _merge_types(prev, rt)
                        if merged is None:
                            continue
                        if merged.startswith("CONFLICT:"):
                            self.conflicts.append(f"{pname}: prev={prev} rhs_t={rt} rhs={str(rhs)[:100]}")
                            merged = "Ljava/lang/Object;"
                        if merged != prev:
                            self.phi_types[pname] = merged
                            changed = True
            if not changed:
                break

        for p in sorted(all_phis):
            if p not in self.phi_types:
                self.phi_types[p] = "I"

    def _alloc_all_locals(self) -> None:
        if self.has_catch:
            self.caught_slot = self.alloc_slot("Ljava/lang/Throwable;")
        for p in sorted(self.phi_types):
            self.phi_slots[p] = self.alloc_slot(self.phi_types[p])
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
            raise RuntimeError(f"{self.sig}: 未知一元操作 {op} w={w}")
        if k == "bin":
            op = str(e["op"])
            w = int(e["w"])
            if op == "addsd":
                self.emit_expr(e["a"], "D")
                self.emit_expr(e["b"], "D")
                self.insns.append({"op": "INSN", "opcode": "DADD"})
                return "D"
            if op == "addss":
                self.emit_expr(e["a"], "F")
                self.emit_expr(e["b"], "F")
                self.insns.append({"op": "INSN", "opcode": "FADD"})
                return "F"
            if op == "cmpneqss":
                l_eq = self.new_label("CNQ_EQ")
                l_end = self.new_label("CNQ_E")
                self.emit_expr(e["a"], "F")
                self.emit_expr(e["b"], "F")
                self.insns.append({"op": "INSN", "opcode": "FCMPG"})
                self.insns.append({"op": "JUMP", "opcode": "IFEQ", "target": l_eq})
                self.insns.append({"op": "INSN", "opcode": "ICONST_M1"})
                self.insns.append({"op": "JUMP", "opcode": "GOTO", "target": l_end})
                self.insns.append({"op": "LABEL", "name": l_eq})
                self.insns.append({"op": "INSN", "opcode": "ICONST_0"})
                self.insns.append({"op": "LABEL", "name": l_end})
                return "I"
            if w <= 32:
                self.emit_expr(e["a"], "I")
                self.emit_expr(e["b"], "I")
                opc = {
                    "add": "IADD", "sub": "ISUB", "xor": "IXOR", "and": "IAND", "or": "IOR",
                    "shl": "ISHL", "shr": "IUSHR", "sar": "ISHR", "imul": "IMUL",
                }.get(op)
                if opc is None:
                    raise RuntimeError(f"{self.sig}: 未知 32 位二元操作 {op}")
                self.insns.append({"op": "INSN", "opcode": opc})
                return self._emit_zext_to_j_if_needed("I", want)
            self.emit_expr(e["a"], "J")
            if op in ("shl", "shr", "sar"):
                self.emit_expr(e["b"], "I")
                opc = {"shl": "LSHL", "shr": "LUSHR", "sar": "LSHR"}[op]
            else:
                self.emit_expr(e["b"], "J")
                opc = {"add": "LADD", "sub": "LSUB", "xor": "LXOR", "and": "LAND", "or": "LOR", "imul": "LMUL"}.get(op)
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

        if op == "ucomiss":
            if str(c["cc"]) == "p":
                self.emit_expr(lhs, "F")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Float", "name": "isNaN", "desc": "(F)Z"})
                self.emit_expr(rhs, "F")
                self.insns.append({"op": "METHOD", "opcode": "INVOKESTATIC", "owner": "java/lang/Float", "name": "isNaN", "desc": "(F)Z"})
                self.insns.append({"op": "INSN", "opcode": "IOR"})
                self.insns.append({"op": "JUMP", "opcode": "IFEQ" if invert else "IFNE", "target": target})
                return
            self.emit_expr(lhs, "F")
            self.emit_expr(rhs, "F")
            raw_cc = str(c["cc"])
            self.insns.append({"op": "INSN", "opcode": "FCMPL" if raw_cc in ("a", "ae", "e", "ne") else "FCMPG"})
            jmp_map = {"a": "IFGT", "ae": "IFGE", "b": "IFLT", "be": "IFLE", "e": "IFEQ", "ne": "IFNE", "g": "IFGT", "ge": "IFGE", "l": "IFLT", "le": "IFLE"}
            self.insns.append({"op": "JUMP", "opcode": jmp_map[cc], "target": target})
            return

        lt = self._infer_expr_type(lhs, allow_null=True)
        rt = self._infer_expr_type(rhs, allow_null=True)
        is_ref_cmp = (_is_ref(lt or "") and lt != "NULL") or (_is_ref(rt or "") and rt != "NULL")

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

    def _emit_moves(self, moves: dict[str, object]) -> None:
        if not moves:
            return
        items = [(p, e) for p, e in moves.items() if p in self.phi_slots]
        if not items:
            return
        if len(items) == 1:
            p, e = items[0]
            t = self.phi_types[p]
            self.emit_expr(e, t)
            self.insns.append({"op": "VAR", "opcode": _store_op(t), "var": self.phi_slots[p]})
            return
        for k in self.move_used:
            self.move_used[k] = 0
        tmps: list[tuple[str, int, str]] = []
        for p, e in items:
            t = self.phi_types[p]
            self.emit_expr(e, t)
            tmp = self._alloc_move_tmp(t)
            self.insns.append({"op": "VAR", "opcode": _store_op(t), "var": tmp})
            tmps.append((p, tmp, t))
        for p, tmp, t in tmps:
            self.insns.append({"op": "VAR", "opcode": _load_op(t), "var": tmp})
            self.insns.append({"op": "VAR", "opcode": _store_op(t), "var": self.phi_slots[p]})

    def _store_stmt_result(self, cid: int, desc: str) -> None:
        if cid in self.used_val_ids:
            slot = self._acquire_local_val_slot(cid, desc)
            self.insns.append({"op": "VAR", "opcode": _store_op(desc), "var": slot})
        else:
            self.insns.append({"op": "INSN", "opcode": "POP2" if _is_wide(desc) else "POP"})

    def _emit_stmt(self, st: dict[str, object]) -> bool:
        op = str(st["op"])
        cid = int(st.get("id", -1))

        if op in ("exc_clear", "new_obj"):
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
            self.emit_expr(st["arr"], "[Ljava/lang/Object;")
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
                if obj_d.get("k") == "sym" and str(obj_d["n"]) in self.phi_slots:
                    pn = str(obj_d["n"])
                    self.insns.append({"op": "TYPE", "opcode": "NEW", "desc": owner})
                    self.insns.append({"op": "INSN", "opcode": "DUP"})
                    for a, pd in zip(st["args"], ps):
                        self.emit_expr(a, pd)
                    self.insns.append({"op": "METHOD", "opcode": "INVOKESPECIAL", "owner": owner, "name": mname, "desc": mdesc})
                    self.insns.append({"op": "VAR", "opcode": "ASTORE", "var": self.phi_slots[pn]})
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
    mem: Optional[uf.StaticMemory] = None,
    static_flags: Optional[dict[tuple[str, str, str], bool]] = None,
) -> tuple[dict[str, object], list[str], list[str]]:
    lifter = MethodLifter(ir_method, mem=mem, static_flags=static_flags)
    res = lifter.lift()
    return res, sorted(lifter.unknown_syms), list(lifter.conflicts)


def lift_ir_bundle(
    methods: list[dict[str, object]],
    mem: Optional[uf.StaticMemory] = None,
    static_flags: Optional[dict[tuple[str, str, str], bool]] = None,
    out_bundle_path: Optional[Path | str] = None,
) -> dict[str, object]:
    eff_mem = mem if mem is not None else uf.StaticMemory.empty()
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
