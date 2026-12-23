from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Optional

from prismdeobf.runtime import parse_jvm_signature

from ..config import DEFAULT_SEKAI_LAYOUT, SekaiImageLayout
from .expr_ast import (
    ANTI_TAMPER_VA,
    Bin,
    Const,
    DATA_BASE,
    DATA_SIZE,
    Expr,
    FlagCond,
    Handle,
    HEAP_BASE,
    JNI_NAMES,
    JNI_STUB_BASE,
    JniFn,
    MEMCPY_HELPER_VA,
    MemLoad,
    ONE,
    StackPtr,
    Sym,
    Ternary,
    Un,
    WIDTH_MASK,
    ZERO,
    _check_jni_const,
    _mask,
    _sval,
    mk_bin,
    mk_un,
)
from .vm_devirt import MASK64

def _parity8(v: int) -> int:
    return 1 if (bin(v & 0xFF).count("1") % 2 == 0) else 0


@dataclasses.dataclass(frozen=True, slots=True)
class FlagsState:
    cf: Optional[int] = None
    pf: Optional[int] = None
    zf: Optional[int] = None
    sf: Optional[int] = None
    of: Optional[int] = None
    sym: Optional[tuple[str, Expr, Expr, int]] = None

    def eval_cc(self, cc: str) -> Optional[bool]:
        if cc == "e":
            return bool(self.zf) if self.zf is not None else None
        if cc == "ne":
            return (not self.zf) if self.zf is not None else None
        if cc == "b":
            return bool(self.cf) if self.cf is not None else None
        if cc == "ae":
            return (not self.cf) if self.cf is not None else None
        if cc == "s":
            return bool(self.sf) if self.sf is not None else None
        if cc == "ns":
            return (not self.sf) if self.sf is not None else None
        if cc == "o":
            return bool(self.of) if self.of is not None else None
        if cc == "no":
            return (not self.of) if self.of is not None else None
        if cc == "p":
            return bool(self.pf) if self.pf is not None else None
        if cc == "np":
            return (not self.pf) if self.pf is not None else None
        if cc == "be":
            if self.cf is not None and self.zf is not None:
                return bool(self.cf or self.zf)
            return None
        if cc == "a":
            if self.cf is not None and self.zf is not None:
                return not (self.cf or self.zf)
            return None
        if cc == "l":
            if self.sf is not None and self.of is not None:
                return self.sf != self.of
            return None
        if cc == "ge":
            if self.sf is not None and self.of is not None:
                return self.sf == self.of
            return None
        if cc == "le":
            if self.zf is not None and self.sf is not None and self.of is not None:
                return bool(self.zf or (self.sf != self.of))
            return None
        if cc == "g":
            if self.zf is not None and self.sf is not None and self.of is not None:
                return (not self.zf) and (self.sf == self.of)
            return None
        return None


STACK_BASE = 0x7FF000000000
_ENV_SYM = Sym("env")


def _as_virt_const(e: Expr) -> Optional[Const]:
    if isinstance(e, StackPtr):
        return Const((STACK_BASE + e.off) & MASK64)
    if isinstance(e, Const) and 0 < e.v < 0x100000000000:
        return e
    return None


def compute_flags(
    op: str,
    a: Expr,
    b: Expr,
    w: int,
    res: Optional[Expr] = None,
    non_null: frozenset[Expr] = frozenset(),
) -> FlagsState:
    if op in ("cmp", "sub") and (isinstance(a, StackPtr) or isinstance(b, StackPtr)):
        va = _as_virt_const(a)
        vb = _as_virt_const(b)
        if va is not None and vb is not None:
            a, b = va, vb
    m = WIDTH_MASK[w]
    sign = 1 << (w - 1)
    if isinstance(a, Const) and isinstance(b, Const):
        x, y = a.v & m, b.v & m
        if op in ("cmp", "sub", "sbb"):
            r = (x - y) & m
            cf = 1 if x < y else 0
            of = 1 if ((x ^ y) & (x ^ r) & sign) else 0
            return FlagsState(cf=cf, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=of)
        if op in ("add", "adc"):
            r = (x + y) & m
            cf = 1 if (x + y) > m else 0
            of = 1 if ((~(x ^ y)) & (x ^ r) & sign) else 0
            return FlagsState(cf=cf, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=of)
        if op in ("test", "and"):
            r = x & y
            return FlagsState(cf=0, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op == "or":
            r = x | y
            return FlagsState(cf=0, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op == "xor":
            r = x ^ y
            return FlagsState(cf=0, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op == "neg":
            r = (-x) & m
            return FlagsState(cf=int(x != 0), pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=int(x == sign))
        if op == "inc":
            r = (x + 1) & m
            return FlagsState(pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=int(x == (sign - 1)))
        if op == "dec":
            r = (x - 1) & m
            return FlagsState(pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=int(x == sign))
        if op == "shl":
            sh = y & (63 if w == 64 else 31)
            r = (x << sh) & m
            cf = ((x >> (w - sh)) & 1) if 0 < sh <= w else 0
            return FlagsState(cf=cf, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op == "shr":
            sh = y & (63 if w == 64 else 31)
            r = x >> sh
            cf = ((x >> (sh - 1)) & 1) if 0 < sh <= w else 0
            return FlagsState(cf=cf, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op == "sar":
            sh = y & (63 if w == 64 else 31)
            r = (_sval(x, w) >> sh) & m
            cf = ((_sval(x, w) >> (sh - 1)) & 1) if 0 < sh <= w else 0
            return FlagsState(cf=cf, pf=_parity8(r), zf=int(r == 0), sf=int(bool(r & sign)), of=0)
        if op in ("bt", "bts", "btr", "btc"):
            bit = (x >> (y % w)) & 1
            return FlagsState(cf=bit)
        if op in ("bsf", "bsr"):
            return FlagsState(zf=int(y == 0))
        if op == "popcnt":
            return FlagsState(cf=0, pf=0, zf=int(y == 0), sf=0, of=0)

    def _known_non_null(x: Expr) -> bool:
        if isinstance(x, (StackPtr, Handle, JniFn)) or x == _ENV_SYM or x in non_null:
            return True
        if isinstance(x, Un) and x.op in ("zext8", "zext16", "zext32"):
            return x.a in non_null or x.a == _ENV_SYM
        return False

    if op == "test" and a == b:
        if _known_non_null(a):
            return FlagsState(cf=0, zf=0, sf=0, of=0)
        if isinstance(a, FlagCond):
            return FlagsState(cf=0, zf=None, sf=0, of=0, sym=("test_flag", a, a, w))
        if a == ZERO:
            return FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
    if op == "cmp" and a == b:
        return FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
    if op == "cmp" and _known_non_null(a) and b == ZERO:
        return FlagsState(cf=0, zf=0, sf=0, of=0)
    if op == "cmp" and _known_non_null(b) and a == ZERO:
        return FlagsState(cf=1, zf=0)
    if op == "sub" and a == b:
        return FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
    if op in ("test", "and", "or", "xor") and res is not None and res == ZERO:
        return FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
    return FlagsState(sym=(op, a, b, w))


def _flag_to_expr(flags: FlagsState, cc: str) -> Expr:
    ev = flags.eval_cc(cc)
    if ev is not None:
        return ONE if ev else ZERO
    if flags.sym is not None:
        op, a, b, w = flags.sym
        if op == "test_flag" and isinstance(a, FlagCond):
            if cc == "ne":
                return a
            if cc == "e":
                return _invert_flag_cond(a)
        return FlagCond(cc, op, a, b, w)
    return Sym(f"flag_{cc}")


_INV_CC = {
    "e": "ne", "ne": "e", "l": "ge", "ge": "l", "le": "g", "g": "le",
    "b": "ae", "ae": "b", "be": "a", "a": "be", "s": "ns", "ns": "s",
    "o": "no", "no": "o", "p": "np", "np": "p",
}


def _invert_flag_cond(fc: FlagCond) -> Expr:
    inv = _INV_CC.get(fc.cc)
    if inv:
        return FlagCond(inv, fc.op, fc.lhs, fc.rhs, fc.w)
    return Un("not", fc, 8)


class StaticMemory:
    def __init__(
        self,
        *,
        dump: bytes = b"",
        heap: bytes = b"",
        post_data: bytes = b"",
        global_slots: Optional[dict[str, object]] = None,
        resolved_helpers: Optional[dict[str, object]] = None,
        bindings: Optional[dict[str, object]] = None,
        crt_exports: Optional[dict[int, str]] = None,
        layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
    ) -> None:
        self.layout = layout
        self.dump = dump
        self.heap = heap
        self.post_data = post_data
        self.gs: dict[str, object] = global_slots if global_slots is not None else {}
        rh_raw = resolved_helpers if resolved_helpers is not None else {}
        self.rh: dict[str, dict[str, object]] = rh_raw.get("helpers", rh_raw) if isinstance(rh_raw, dict) else {}  # type: ignore[assignment]
        self.all_b: dict[str, object] = bindings if bindings is not None else {}
        bind_list = self.all_b.get("bindings", [])
        self.method_by_va: dict[int, str] = {
            int(str(b["entry_va"]), 16): f"{b['owner']}.{b['name']}{b['desc']}"
            for b in bind_list  # type: ignore[union-attr]
        }
        self.handle_desc: dict[int, Handle] = {}
        self.const_data_slots: set[int] = set(layout.const_data_extra_slots)
        self.cache_slot_labels: dict[int, str] = {}

        jni_slots = self.gs.get("jni_slots", {})
        if isinstance(jni_slots, dict):
            for slot_s in jni_slots:
                self.const_data_slots.add(int(str(slot_s), 16))
        extra_slots = self.gs.get("const_data_extra_slots", [])
        if isinstance(extra_slots, list):
            for slot_s in extra_slots:
                self.const_data_slots.add(int(str(slot_s), 16))
        mod_list = self.gs.get("modified_after_loaders", [])
        if isinstance(mod_list, list):
            for m in mod_list:
                sva = int(str(m["slot_va"]), 16)
                hval = int(str(m["new"]), 16)
                self.const_data_slots.add(sva)
                d = m.get("desc") or {}
                if d.get("cls") == "java/lang/invoke/MethodHandles$Lookup":
                    self.handle_desc[hval] = Handle("lookup", str(d.get("value", "")).strip("'"))
                else:
                    self.handle_desc[hval] = Handle(str(d.get("kind", "obj")), str(d.get("cls", "")))
        for _h_va, info in self.rh.items():
            if not isinstance(info, dict):
                continue
            rd = info.get("return_desc")
            lbl = ""
            if isinstance(rd, dict):
                if rd.get("kind") == "class":
                    lbl = f"class:{rd['owner']}"
                elif rd.get("kind") == "method":
                    lbl = f"{'smethod' if rd.get('static') else 'method'}:{rd['owner']}.{rd['name']}{rd['desc']}"
                elif rd.get("kind") == "field":
                    lbl = f"{'sfield' if rd.get('static') else 'field'}:{rd['owner']}.{rd['name']}:{rd['desc']}"
            for ws in info.get("written_slots", []):  # type: ignore[union-attr]
                if lbl:
                    self.cache_slot_labels[int(str(ws["slot_va"]), 16)] = lbl
        self.crt_exports: dict[int, str] = dict(crt_exports) if crt_exports is not None else {}

    @classmethod
    def empty(cls, *, layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT) -> StaticMemory:
        return cls(layout=layout)

    @classmethod
    def from_workspace(
        cls,
        work_dir: Path | str,
        *,
        manifest_path: Optional[Path | str] = None,
        layout: Optional[SekaiImageLayout] = None,
    ) -> StaticMemory:
        wd = Path(work_dir)
        dump = (wd / "seeded_dump.bin").read_bytes()
        heap = (wd / "seeded_heap.bin").read_bytes()
        post_data = (wd / "post_loaders_data.bin").read_bytes()
        gs = json.loads((wd / "global_slots.json").read_text(encoding="utf-8"))
        rh = json.loads((wd / "resolved_helpers.json").read_text(encoding="utf-8"))
        all_b = json.loads((wd / "all_bindings.json").read_text(encoding="utf-8"))
        eff_layout = layout if layout is not None else DEFAULT_SEKAI_LAYOUT
        if isinstance(gs, dict):
            lay_updates: dict[str, object] = {}
            jt = gs.get("jni_table_base")
            if isinstance(jt, str) and jt.startswith("0x"):
                lay_updates["jni_table_base"] = int(jt, 16)
            elif isinstance(jt, int) and jt > 0:
                lay_updates["jni_table_base"] = jt
            ex_s = gs.get("const_data_extra_slots")
            if isinstance(ex_s, list) and ex_s:
                merged_extra = set(eff_layout.const_data_extra_slots)
                for s in ex_s:
                    merged_extra.add(int(str(s), 16) if isinstance(s, str) else int(s))
                lay_updates["const_data_extra_slots"] = tuple(sorted(merged_extra))
            if lay_updates:
                eff_layout = dataclasses.replace(eff_layout, **lay_updates)

        crt_exports: dict[int, str] = {}
        mp = Path(manifest_path) if manifest_path is not None else None
        if mp is not None and mp.exists():
            man = json.loads(mp.read_text(encoding="utf-8"))
            mods = man.get("modules", {})
            for dll_name, base_s in all_b.get("crt_modules", {}).items():
                base = int(str(base_s), 16)
                exp_map = mods.get(dll_name, {})
                if isinstance(exp_map, dict):
                    exps = exp_map.get("exports", exp_map)
                    if isinstance(exps, dict):
                        for ename, rva in exps.items():
                            if isinstance(rva, int):
                                crt_exports[base + rva] = f"{dll_name}!{ename}"
                            elif isinstance(rva, str) and rva.startswith("0x"):
                                crt_exports[base + int(rva, 16)] = f"{dll_name}!{ename}"
        return cls(
            dump=dump,
            heap=heap,
            post_data=post_data,
            global_slots=gs,
            resolved_helpers=rh,
            bindings=all_b,
            crt_exports=crt_exports,
            layout=eff_layout,
        )

    def _is_const_data_range(self, va: int, size: int) -> bool:
        hdr_lo, hdr_hi = self.layout.const_data_header_range
        for b in range(va & ~7, ((va + size - 1) & ~7) + 8, 8):
            if b in self.const_data_slots:
                continue
            if hdr_lo <= b < hdr_hi:
                continue
            return False
        return True

    def read_const_bytes(self, va: int, size: int) -> Optional[bytes]:
        lay = self.layout
        if lay.heap_base <= va and va + size <= lay.heap_base + len(self.heap):
            off = va - lay.heap_base
            return self.heap[off : off + size]
        if lay.data_base <= va and va + size <= lay.data_base + lay.data_size and self.post_data:
            if not self._is_const_data_range(va, size):
                return None
            off = va - lay.data_base
            if off + size <= len(self.post_data):
                return self.post_data[off : off + size]
        if self.dump:
            for lo, hi in lay.const_ro_ranges:
                if lo <= va and va + size <= hi:
                    off = va - lay.image_base
                    if 0 <= off and off + size <= len(self.dump):
                        return self.dump[off : off + size]
        return None

    def read_const_int(self, va: int, size: int, signed: bool) -> Optional[int]:
        raw = self.read_const_bytes(va, size)
        if raw is None:
            return None
        return int.from_bytes(raw, "little", signed=signed) & MASK64


def _overlap(a_off: int, a_sz: int, b_off: int, b_sz: int) -> bool:
    return a_off < b_off + b_sz and b_off < a_off + a_sz


class LocalMem:
    def __init__(self, bytes_: Optional[dict[int, int]] = None, syms: Optional[dict[tuple[int, int], Expr]] = None) -> None:
        self.bytes_: dict[int, int] = dict(bytes_) if bytes_ else {}
        self.syms: dict[tuple[int, int], Expr] = dict(syms) if syms else {}

    def copy(self) -> LocalMem:
        return LocalMem(self.bytes_, self.syms)

    def write(self, off: int, size: int, val: Expr) -> None:
        for i in range(size):
            self.bytes_.pop(off + i, None)
        for k in [k for k in self.syms if _overlap(k[0], k[1], off, size)]:
            del self.syms[k]
        if isinstance(val, Const):
            bs = (val.v & WIDTH_MASK[size * 8]).to_bytes(size, "little")
            for i, b in enumerate(bs):
                self.bytes_[off + i] = b
        else:
            self.syms[(off, size)] = val

    def read(self, off: int, size: int, signed: bool) -> Optional[Expr]:
        if (off, size) in self.syms:
            e = self.syms[(off, size)]
            if size < 8:
                return mk_un(f"{'s' if signed else 'z'}ext{size * 8}", e, 64)
            return e
        if all((off + i) in self.bytes_ for i in range(size)):
            raw = bytes(self.bytes_[off + i] for i in range(size))
            return Const(int.from_bytes(raw, "little", signed=signed) & MASK64)
        for (k_off, k_sz), e in self.syms.items():
            if k_off <= off and off + size <= k_off + k_sz:
                shift = (off - k_off) * 8
                shifted = mk_bin("shr", e, Const(shift), 64) if shift else e
                return mk_un(f"{'s' if signed else 'z'}ext{size * 8}", shifted, 64)
        return None

    def read_bytes_concrete(self, off: int, n: int) -> Optional[bytes]:
        if all((off + i) in self.bytes_ for i in range(n)):
            return bytes(self.bytes_[off + i] for i in range(n))
        return None

    def read_cstr_concrete(self, off: int, max_len: int = 256) -> Optional[str]:
        out = bytearray()
        for i in range(max_len):
            b = self.bytes_.get(off + i)
            if b is None:
                return None
            if b == 0:
                return out.decode("utf-8", errors="replace")
            out.append(b)
        return out.decode("utf-8", errors="replace")


GPR_NAMES = (
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
)


@dataclasses.dataclass
class SymState:
    regs: dict[str, Expr]
    xmms: dict[str, Expr]
    flags: FlagsState
    local: LocalMem
    globals_written: dict[int, Expr]
    last_call_id: int = 0
    non_null: frozenset[Expr] = frozenset()
    exc_known: dict[int, int] = dataclasses.field(default_factory=dict)

    def copy(self) -> SymState:
        return SymState(
            dict(self.regs),
            dict(self.xmms),
            self.flags,
            self.local.copy(),
            dict(self.globals_written),
            self.last_call_id,
            self.non_null,
            dict(self.exc_known),
        )

    def read_reg(self, name: str, width: int = 64, hi: bool = False) -> Expr:
        v = self.regs.get(name, ZERO)
        if width == 64:
            return v
        if hi and width == 8:
            return mk_bin("and", mk_bin("shr", v, Const(8), 64), Const(0xFF), 64)
        return mk_un(f"zext{width}", v, 64)

    def write_reg(self, name: str, val: Expr, width: int = 64, hi: bool = False) -> None:
        if width == 64:
            self.regs[name] = val
        elif width == 32:
            self.regs[name] = mk_un("zext32", val, 64)
        elif hi and width == 8:
            old = self.regs.get(name, ZERO)
            self.regs[name] = mk_bin("or", mk_bin("and", old, Const(MASK64 ^ 0xFF00), 64), mk_bin("shl", mk_un("zext8", val, 64), Const(8), 64), 64)
        elif width == 16:
            old = self.regs.get(name, ZERO)
            self.regs[name] = mk_bin("or", mk_bin("and", old, Const(MASK64 ^ 0xFFFF), 64), mk_un("zext16", val, 64), 64)
        elif width == 8:
            old = self.regs.get(name, ZERO)
            self.regs[name] = mk_bin("or", mk_bin("and", old, Const(MASK64 ^ 0xFF), 64), mk_un("zext8", val, 64), 64)

    def concrete_key(self) -> tuple:
        rc = tuple((r, self.regs[r].v) for r in ("rbx", "rsi", "rdi", "r12", "r13", "r14", "r15") if isinstance(self.regs.get(r), Const))
        return (rc, self.flags.cf, self.flags.zf, self.flags.sf, self.flags.of, self.flags.pf)


def subst_expr(e: Expr, target: Expr, repl: Expr, mem: Optional[StaticMemory] = None) -> Expr:
    if e == target:
        return repl
    if isinstance(e, (Const, Sym, Handle, JniFn, StackPtr)):
        return e
    if isinstance(e, Un):
        na = subst_expr(e.a, target, repl, mem)
        return e if na is e.a else mk_un(e.op, na, e.w)
    if isinstance(e, Bin):
        na = subst_expr(e.a, target, repl, mem)
        nb = subst_expr(e.b, target, repl, mem)
        return e if (na is e.a and nb is e.b) else mk_bin(e.op, na, nb, e.w)
    if isinstance(e, Ternary):
        na = subst_expr(e.a, target, repl, mem)
        nb = subst_expr(e.b, target, repl, mem)
        nc = subst_expr(e.c, target, repl, mem)
        if na is e.a and nb is e.b and nc is e.c:
            return e
        if e.op == "cmovne" and isinstance(nc, Const):
            return nb if nc.v != 0 else na
        return Ternary(e.op, na, nb, nc, e.w)
    if isinstance(e, MemLoad):
        na = subst_expr(e.addr, target, repl, mem)
        if na is e.addr:
            return e
        if mem is not None and isinstance(na, Const):
            cv = mem.read_const_int(na.v, e.w // 8, e.signed)
            if cv is not None:
                if e.w == 64 and cv in mem.handle_desc:
                    return mem.handle_desc[cv]
                return Const(cv)
        return MemLoad(na, e.w, e.signed)
    if isinstance(e, FlagCond):
        nl = subst_expr(e.lhs, target, repl, mem)
        nr = subst_expr(e.rhs, target, repl, mem)
        if nl is e.lhs and nr is e.rhs:
            return e
        if e.op == "test_flag":
            if nl == ZERO:
                return ONE if e.cc == "e" else (ZERO if e.cc == "ne" else FlagCond(e.cc, e.op, nl, nr, e.w))
            if nl == ONE:
                return ZERO if e.cc == "e" else (ONE if e.cc == "ne" else FlagCond(e.cc, e.op, nl, nr, e.w))
        nf = compute_flags(e.op, nl, nr, e.w)
        ev = nf.eval_cc(e.cc)
        if ev is not None:
            return ONE if ev else ZERO
        return FlagCond(e.cc, e.op, nl, nr, e.w)
    return e


def subst_flags(flags: FlagsState, target: Expr, repl: Expr, non_null: frozenset[Expr], mem: Optional[StaticMemory] = None) -> FlagsState:
    if flags.sym is None:
        return flags
    op, lhs, rhs, w = flags.sym
    nl = subst_expr(lhs, target, repl, mem)
    nr = subst_expr(rhs, target, repl, mem)
    if nl is lhs and nr is rhs:
        return flags
    if op == "test_flag":
        if nl == ZERO:
            return FlagsState(cf=0, pf=1, zf=1, sf=0, of=0)
        if nl == ONE:
            return FlagsState(cf=0, pf=0, zf=0, sf=0, of=0)
        if isinstance(nl, FlagCond):
            return FlagsState(cf=0, zf=None, sf=0, of=0, sym=("test_flag", nl, nl, w))
        return compute_flags("test", nl, nl, w, non_null=non_null)
    return compute_flags(op, nl, nr, w, non_null=non_null)


def subst_state(st: SymState, target: Expr, repl: Expr, mem: Optional[StaticMemory] = None) -> SymState:
    ns = st.copy()
    for r, v in list(ns.regs.items()):
        nv = subst_expr(v, target, repl, mem)
        if nv is not v:
            ns.regs[r] = nv
    for x, v in list(ns.xmms.items()):
        nv = subst_expr(v, target, repl, mem)
        if nv is not v:
            ns.xmms[x] = nv
    for k, v in list(ns.local.syms.items()):
        nv = subst_expr(v, target, repl, mem)
        if nv is not v:
            ns.local.write(k[0], k[1], nv)
    for g, v in list(ns.globals_written.items()):
        nv = subst_expr(v, target, repl, mem)
        if nv is not v:
            ns.globals_written[g] = nv
    ns.flags = subst_flags(ns.flags, target, repl, ns.non_null, mem)
    return ns


def _find_innermost_mem_flag(e: Expr, in_mem: bool = False) -> Optional[FlagCond]:
    if isinstance(e, (Const, Sym, Handle, JniFn, StackPtr)):
        return None
    if isinstance(e, MemLoad):
        return _find_innermost_mem_flag(e.addr, True)
    if isinstance(e, FlagCond):
        hit = _find_innermost_mem_flag(e.lhs, in_mem) or _find_innermost_mem_flag(e.rhs, in_mem)
        if hit is not None:
            return hit
        return e if in_mem else None
    if isinstance(e, Un):
        return _find_innermost_mem_flag(e.a, in_mem)
    if isinstance(e, Bin):
        return _find_innermost_mem_flag(e.a, in_mem) or _find_innermost_mem_flag(e.b, in_mem)
    if isinstance(e, Ternary):
        return _find_innermost_mem_flag(e.c, in_mem) or _find_innermost_mem_flag(e.a, in_mem) or _find_innermost_mem_flag(e.b, in_mem)
    return None


def _find_innermost_cmovne(e: Expr) -> Optional[Ternary]:
    if isinstance(e, (Const, Sym, Handle, JniFn, StackPtr)):
        return None
    if isinstance(e, Un):
        return _find_innermost_cmovne(e.a)
    if isinstance(e, Bin):
        return _find_innermost_cmovne(e.a) or _find_innermost_cmovne(e.b)
    if isinstance(e, FlagCond):
        return _find_innermost_cmovne(e.lhs) or _find_innermost_cmovne(e.rhs)
    if isinstance(e, MemLoad):
        return _find_innermost_cmovne(e.addr)
    if isinstance(e, Ternary):
        inner = _find_innermost_cmovne(e.c) or _find_innermost_cmovne(e.a) or _find_innermost_cmovne(e.b)
        if inner is not None:
            return inner
        if e.op == "cmovne" and not isinstance(e.c, Const):
            return e
    return None


def join_states(s1: SymState, s2: SymState, pc: int) -> tuple[SymState, bool]:
    changed = False
    regs = {}
    for r in GPR_NAMES:
        a, b = s1.regs.get(r, ZERO), s2.regs.get(r, ZERO)
        if a == b:
            regs[r] = a
        elif isinstance(a, Sym) and a.name == f"phi_{pc:#x}_{r}":
            regs[r] = a
        else:
            regs[r] = Sym(f"phi_{pc:#x}_{r}")
            changed = True
    xmms = {}
    for x in set(s1.xmms) | set(s2.xmms):
        a, b = s1.xmms.get(x, ZERO), s2.xmms.get(x, ZERO)
        if a == b:
            xmms[x] = a
        elif isinstance(a, Sym) and a.name == f"phi_{pc:#x}_{x}":
            xmms[x] = a
        else:
            xmms[x] = Sym(f"phi_{pc:#x}_{x}")
            changed = True
    flags = s1.flags if s1.flags == s2.flags else FlagsState(sym=("phi_flags", Sym(f"pf_{pc:#x}"), ZERO, 64))
    if flags != s1.flags:
        changed = True
    new_bytes = {k: v for k, v in s1.local.bytes_.items() if s2.local.bytes_.get(k) == v}
    if len(new_bytes) != len(s1.local.bytes_):
        changed = True
    new_syms = {k: v for k, v in s1.local.syms.items() if s2.local.syms.get(k) == v}
    if len(new_syms) != len(s1.local.syms):
        changed = True
    gw = {k: v for k, v in s1.globals_written.items() if s2.globals_written.get(k) == v}
    nn = s1.non_null & s2.non_null
    ek = {k: v for k, v in s1.exc_known.items() if s2.exc_known.get(k) == v}
    return SymState(regs, xmms, flags, LocalMem(new_bytes, new_syms), gw, max(s1.last_call_id, s2.last_call_id), nn, ek), changed


def _read_mutf8_expr(mem: StaticMemory, local: LocalMem, ptr: Expr, max_len: int = 256) -> Optional[str]:
    if isinstance(ptr, StackPtr):
        return local.read_cstr_concrete(ptr.off, max_len)
    if isinstance(ptr, Const):
        bs = mem.read_const_bytes(ptr.v, 1)
        if bs is None:
            return None
        out = bytearray()
        for i in range(max_len):
            b = mem.read_const_bytes(ptr.v + i, 1)
            if not b:
                break
            if b[0] == 0:
                return out.decode("utf-8", errors="replace")
            out.append(b[0])
        return out.decode("utf-8", errors="replace")
    return None


def _read_utf16_expr(mem: StaticMemory, local: LocalMem, ptr: Expr, length: Expr) -> Optional[str]:
    if not isinstance(length, Const):
        return None
    n = length.v
    if n > 4096:
        return None
    if isinstance(ptr, StackPtr):
        raw = local.read_bytes_concrete(ptr.off, n * 2)
    elif isinstance(ptr, Const):
        raw = mem.read_const_bytes(ptr.v, n * 2)
    else:
        return None
    if raw is None:
        return None
    return raw.decode("utf-16-le", errors="replace")


def _extract_varargs(state: SymState, sig: str, first_arg_idx: int) -> list[Expr]:
    try:
        params, _ = parse_jvm_signature(sig)
    except Exception:
        return []
    out: list[Expr] = []
    cur_slot = first_arg_idx
    rsp_off = state.regs["rsp"].off if isinstance(state.regs.get("rsp"), StackPtr) else None
    for p in params:
        if cur_slot == 2:
            out.append(state.xmms.get("xmm2_lo", state.regs.get("r8", ZERO)) if p in ("F", "D") else state.regs.get("r8", ZERO))
        elif cur_slot == 3:
            out.append(state.xmms.get("xmm3_lo", state.regs.get("r9", ZERO)) if p in ("F", "D") else state.regs.get("r9", ZERO))
        elif cur_slot >= 4 and rsp_off is not None:
            off = rsp_off + 0x20 + (cur_slot - 4) * 8
            v = state.local.read(off, 8, False)
            if v is None and p in ("Z", "B", "C", "S", "I", "F"):
                v = state.local.read(off, 4, False)
            out.append(v if v is not None else Sym(f"arg_slot_{cur_slot}"))
        else:
            out.append(Sym(f"arg_slot_{cur_slot}"))
        cur_slot += 1
    return out


def _width_from_mn(desc: str, default: int = 64) -> int:
    if " " not in desc:
        return default
    op1 = desc.split(" ", 1)[1].split(",")[0].strip()
    if op1 in ("al", "bl", "cl", "dl", "r8b", "r9b"):
        return 8
    if op1 in ("ax", "bx", "cx", "dx", "r8w", "r9w"):
        return 16
    if op1 in ("eax", "ebx", "ecx", "edx", "r8d", "r9d"):
        return 32
    return 64


def _helper_handle(info: dict[str, object]) -> Optional[Handle]:
    rd = info.get("return_desc")
    if isinstance(rd, dict):
        k = rd.get("kind")
        if k == "class":
            return Handle("class", str(rd["owner"]))
        if k == "method":
            return Handle("smethod" if rd.get("static") else "method", f"{rd['owner']}.{rd['name']}{rd['desc']}")
        if k == "field":
            return Handle("sfield" if rd.get("static") else "field", f"{rd['owner']}.{rd['name']}:{rd['desc']}")
    return None

