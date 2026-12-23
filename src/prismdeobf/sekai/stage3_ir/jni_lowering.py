from __future__ import annotations

import collections
import math as _math
from typing import Optional

import capstone

from prismdeobf.runtime.jni import ARRAY_ELEM, parse_jvm_signature

from ..config import DEFAULT_SEKAI_LAYOUT, SekaiImageLayout
from ..stage2_devirt.vm_devirt import MASK64
from .model import (
    BOX_METHODS,
    BoxVal,
    CallSiteHandle,
    ClassLit,
    FIND_MH_TAGS,
    JState,
    MethodHandleVal,
    MethodTypeVal,
    MhHandle,
    NewArr,
    NewObj,
    PRIM_JTYPES,
    PRIM_TO_BOX,
    StrLit,
    UNBOX_METHODS,
    ValRef,
    _BOX_TYPE_TO_PRIM,
    _CAUGHT_SYM as _CAUGHT_EXC_SYM,
    expr_short,
    uf,
)
from .sse_eval import (
    _decode_cmpxchg_store,
    _decode_thunk_sse_bin,
    _decode_uvt_sse_cmp,
    _eval_sse_bin_const,
    _eval_sse_cmp_pred,
    _eval_sse_un_const,
    _f32_to_u32,
    _f64_to_u64,
    _u32_to_f32,
    _u64_to_f64,
)


def extract_jargs(st: JState, sig: str, first_slot: int) -> list[uf.Expr]:
    try:
        params, _ = parse_jvm_signature(sig)
    except Exception:
        return []
    out: list[uf.Expr] = []
    cur_slot = first_slot
    rsp_off = st.regs["rsp"].off if isinstance(st.regs.get("rsp"), uf.StackPtr) else None
    for p in params:
        if cur_slot == 2:
            out.append(st.xmms.get("xmm2_lo", st.regs.get("r8", uf.ZERO)) if p in ("F", "D") else st.regs.get("r8", uf.ZERO))
        elif cur_slot == 3:
            out.append(st.xmms.get("xmm3_lo", st.regs.get("r9", uf.ZERO)) if p in ("F", "D") else st.regs.get("r9", uf.ZERO))
        elif cur_slot >= 4 and rsp_off is not None:
            off = rsp_off + 0x20 + (cur_slot - 4) * 8
            v = st.local.read(off, 8, False)
            if v is None and p in ("Z", "B", "C", "S", "I", "F"):
                v = st.local.read(off, 4, False)
            out.append(v if v is not None else uf.Sym(f"arg_slot_{cur_slot}"))
        else:
            out.append(uf.Sym(f"arg_slot_{cur_slot}"))
        cur_slot += 1
    return out


def _encode_bsm_any(e: uf.Expr) -> dict[str, object]:
    if isinstance(e, BoxVal):
        return _encode_bsm_arg(e.prim, e.val)
    if isinstance(e, StrLit):
        return {"t": "S", "v": e.value}
    if isinstance(e, MethodTypeVal):
        return {"t": "MT", "v": e.desc}
    if isinstance(e, MethodHandleVal):
        return {"t": "MH", "tag": e.tag, "owner": e.owner, "name": e.name, "desc": e.desc}
    if isinstance(e, ClassLit):
        return {"t": "T", "v": e.desc}
    if isinstance(e, uf.Handle) and e.kind == "class":
        return {"t": "T", "v": e.label}
    return {"t": "UNKNOWN", "desc": "Ljava/lang/Object;", "expr": e}


def _encode_bsm_arg(pdesc: str, e: uf.Expr) -> dict[str, object]:
    if pdesc in ("I", "S", "B", "C", "Z"):
        return {"t": "I", "v": uf._sval(e.v, 32)} if isinstance(e, uf.Const) else {"t": "I", "expr": e}
    if pdesc == "J":
        return {"t": "J", "v": uf._sval(e.v, 64)} if isinstance(e, uf.Const) else {"t": "J", "expr": e}
    if pdesc == "F":
        return {"t": "F", "v": e.v & 0xFFFFFFFF} if isinstance(e, uf.Const) else {"t": "F", "expr": e}
    if pdesc == "D":
        return {"t": "D", "v": e.v & MASK64} if isinstance(e, uf.Const) else {"t": "D", "expr": e}
    if pdesc == "Ljava/lang/String;":
        return {"t": "S", "v": e.value} if isinstance(e, StrLit) else {"t": "S", "expr": e}
    if pdesc == "Ljava/lang/invoke/MethodType;":
        return {"t": "MT", "v": e.desc} if isinstance(e, MethodTypeVal) else {"t": "MT", "expr": e}
    if pdesc == "Ljava/lang/invoke/MethodHandle;":
        if isinstance(e, MethodHandleVal):
            return {"t": "MH", "tag": e.tag, "owner": e.owner, "name": e.name, "desc": e.desc}
        return {"t": "MH", "expr": e}
    if pdesc in ("Ljava/lang/Class;", "Ljava/lang/Object;"):
        return _encode_bsm_any(e)
    return {"t": "UNKNOWN", "desc": pdesc, "expr": e}


def _extract_global_slot_cond(
    cond: uf.Expr,
    *,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
) -> Optional[tuple[int, bool]]:
    if not isinstance(cond, uf.FlagCond):
        return None
    if not ((cond.op == "test" and cond.lhs == cond.rhs) or (cond.op == "cmp" and cond.rhs == uf.ZERO)):
        return None
    x = cond.lhs
    while isinstance(x, uf.Un) and x.op in ("zext8", "zext16", "zext32"):
        x = x.a
    if isinstance(x, uf.Sym) and x.name.startswith("global_0x"):
        va = int(x.name[7:], 16)
        cs_lo, cs_hi = layout.callsite_slot_range
        if cs_lo == 0 and cs_hi == 0:
            cs_lo, cs_hi = layout.data_base, layout.data_base + layout.data_size
        if cs_lo <= va < cs_hi:
            if cond.cc == "e":
                return (va, True)
            if cond.cc == "ne":
                return (va, False)
    return None


def _parse_member_label(lbl: str, is_method: bool) -> tuple[str, str, str]:
    dot = lbl.index(".")
    owner = lbl[:dot]
    rest = lbl[dot + 1:]
    sep = "(" if is_method else ":"
    idx = rest.index(sep)
    return owner, rest[:idx], rest[idx:] if is_method else rest[idx + 1:]

_extract_jargs = extract_jargs


class JniLoweringContext:
    """跨 VMP 与原生 x86-64 IR 提取器复用的 JNI / Helper / CallSite 语义化上下文。"""

    def __init__(self, mem: uf.StaticMemory, cs: capstone.Cs, layout: Optional[SekaiImageLayout] = None) -> None:
        self.mem = mem
        self.cs = cs
        self.lay = layout if layout is not None else mem.layout
        self.call_seq = 0
        self.jni_counts: collections.Counter[str] = collections.Counter()
        self.unknown_jni: list[str] = []
        self.array_region_count = 0
        self.strings_seen: list[str] = []
        self.class_refs: set[str] = set()
        self.method_refs: set[str] = set()
        self.field_refs: set[str] = set()
        self.callsite_specs: dict[int, dict[str, object]] = {}
        self.consumed_arr_cids: set[int] = set()
        self.unboxed_box_cids: set[int] = set()
        self.all_indy_ret_types: dict[int, str] = {}

    def next_id(self, st: JState) -> int:
        self.call_seq += 1
        st.last_call_id = self.call_seq
        return self.call_seq


    def exec_vm_thunk(self, st: JState, va: int, stmts: list[dict[str, object]]) -> bool:
        sc = _decode_uvt_sse_cmp(self.cs, self.mem.dump, va, layout=self.lay, allow_any_range=True)
        if sc is not None:
            mn, pred, sz_sfx, xa, xb = sc
            ea = st.xmms.get(f"{xa}_lo", uf.ZERO)
            eb = st.xmms.get(f"{xb}_lo", uf.ZERO)
            if isinstance(ea, uf.Const) and isinstance(eb, uf.Const):
                if sz_sfx == "sd":
                    hit = _eval_sse_cmp_pred(pred, _u64_to_f64(ea.v), _u64_to_f64(eb.v))
                    st.xmms[f"{xa}_lo"] = uf.Const(MASK64 if hit else 0)
                else:
                    hit = _eval_sse_cmp_pred(pred, _u32_to_f32(ea.v), _u32_to_f32(eb.v))
                    old_lo = st.xmms.get(f"{xa}_lo", uf.ZERO)
                    res32 = uf.Const(0xFFFFFFFF if hit else 0)
                    st.xmms[f"{xa}_lo"] = uf.mk_bin("or", uf.mk_bin("and", old_lo, uf.Const(MASK64 ^ 0xFFFFFFFF), 64), res32, 64)
            else:
                st.xmms[f"{xa}_lo"] = uf.Bin(mn, ea, eb, 64 if sz_sfx == "sd" else 32)
            return True
        cx = _decode_cmpxchg_store(self.cs, self.mem.dump, va, layout=self.lay, allow_any_range=True)
        if cx is not None:
            cslot, src_reg = cx
            val = st.regs.get(src_reg, uf.ZERO)
            st.globals_written[cslot] = val
            stmts.append({"op": "cmpxchg_store", "id": self.next_id(st), "slot": hex(cslot), "val": val})
            st.regs["rax"] = uf.ZERO
            st.flags = uf.FlagsState(zf=1)
            return True
        sb = _decode_thunk_sse_bin(self.cs, self.mem.dump, va, layout=self.lay)
        if sb is not None:
            mn, xa, xb = sb
            ea = st.xmms.get(f"{xa}_lo", uf.ZERO)
            eb = st.xmms.get(f"{xb}_lo", uf.ZERO)
            if mn in ("xorps", "xorpd") and xa == xb:
                st.xmms[f"{xa}_lo"] = uf.ZERO
                if mn == "xorps":
                    st.xmms[f"{xa}_hi"] = uf.ZERO
                return True
            if mn in ("movaps", "movups", "movdqa", "movdqu"):
                st.xmms[f"{xa}_lo"] = eb
                st.xmms[f"{xa}_hi"] = st.xmms.get(f"{xb}_hi", uf.ZERO)
                return True
            if mn in ("movsd", "movss"):
                if mn == "movsd":
                    st.xmms[f"{xa}_lo"] = eb
                else:
                    old_lo = st.xmms.get(f"{xa}_lo", uf.ZERO)
                    st.xmms[f"{xa}_lo"] = uf.mk_bin("or", uf.mk_bin("and", old_lo, uf.Const(MASK64 ^ 0xFFFFFFFF), 64), uf.mk_un("zext32", eb, 64), 64)
                return True
            if isinstance(ea, uf.Const) and isinstance(eb, uf.Const):
                cv = _eval_sse_bin_const(mn, ea.v, eb.v)
                if cv is not None:
                    st.xmms[f"{xa}_lo"] = uf.Const(cv)
                    return True
            st.xmms[f"{xa}_lo"] = uf.Bin(mn, ea, eb, 64 if mn.endswith("pd") else 32)
            return True
        return False

    @staticmethod
    def set_ret_val(st: JState, val: uf.Expr, desc: str) -> None:
        if desc in ("F", "D"):
            st.xmms["xmm0_lo"] = val
            st.xmms["xmm0_hi"] = uf.ZERO
        else:
            st.regs["rax"] = val

    @staticmethod
    def extract_jvalue_args(st: JState, mdesc: str, ptr: uf.Expr) -> list[uf.Expr]:
        try:
            params, _ = parse_jvm_signature(mdesc)
        except Exception:
            return []
        if not isinstance(ptr, uf.StackPtr):
            return [uf.Sym(f"jval_arg_{i}") for i in range(len(params))]
        out: list[uf.Expr] = []
        for i, pd in enumerate(params):
            off = ptr.off + i * 8
            sz = 8 if pd in ("J", "D") or pd.startswith(("L", "[")) else 4
            v = st.local.read(off, sz, pd in ("B", "S", "I", "J"))
            if v is None and sz == 4:
                v = st.local.read(off, 8, False)
            out.append(v if v is not None else uf.Sym(f"jval_arg_{i}"))
        return out

    def exec_call_stmt(self, st: JState, tgt: uf.Expr, stmts: list[dict[str, object]]) -> None:
        if isinstance(tgt, uf.Const):
            jf0 = uf._check_jni_const(tgt.v, self.lay.jni_stub_base)
            if jf0 is not None:
                tgt = jf0
        rcx = st.regs.get("rcx", uf.ZERO)
        rdx = st.regs.get("rdx", uf.ZERO)
        r8 = st.regs.get("r8", uf.ZERO)
        r9 = st.regs.get("r9", uf.ZERO)

        if isinstance(tgt, uf.Const) and self.lay.anti_tamper_va and tgt.v == self.lay.anti_tamper_va:
            return
        if isinstance(tgt, uf.Const) and (
            (self.lay.memcpy_helper_va and tgt.v == self.lay.memcpy_helper_va)
            or self.mem.crt_exports.get(tgt.v, "").lower().endswith("!memcpy")
        ):
            if isinstance(r8, uf.Const) and isinstance(rcx, uf.StackPtr):
                raw = self.mem.read_const_bytes(rdx.v, r8.v) if isinstance(rdx, uf.Const) else (st.local.read_bytes_concrete(rdx.off, r8.v) if isinstance(rdx, uf.StackPtr) else None)
                if raw is not None:
                    for bi, bv in enumerate(raw):
                        st.local.bytes_[rcx.off + bi] = bv
                        for sk in [sk for sk in st.local.syms if uf._overlap(sk[0], sk[1], rcx.off + bi, 1)]:
                            del st.local.syms[sk]
                    st.local_clear_range(rcx.off, r8.v)
                    st.regs["rax"] = rcx
                    return
                if isinstance(rdx, uf.StackPtr) and 0 <= r8.v <= 1024:
                    n_len = r8.v
                    src_off, dst_off = rdx.off, rcx.off
                    delta = dst_off - src_off
                    snap_bytes = {off: st.local.bytes_[off] for off in range(src_off, src_off + n_len) if off in st.local.bytes_}
                    snap_syms = [(sk[0], sk[1], val) for sk, val in st.local.syms.items() if sk[0] >= src_off and sk[0] + sk[1] <= src_off + n_len]
                    for bi in range(n_len):
                        st.local.bytes_.pop(dst_off + bi, None)
                    for sk in [sk for sk in st.local.syms if uf._overlap(sk[0], sk[1], dst_off, n_len)]:
                        del st.local.syms[sk]
                    st.local_clear_range(dst_off, n_len)
                    for off, bv in snap_bytes.items():
                        st.local.bytes_[off + delta] = bv
                    for soff, ssz, sval in snap_syms:
                        st.local.syms[(soff + delta, ssz)] = sval
                        st.slot_sizes[soff + delta] = ssz
                    st.regs["rax"] = rcx
                    return
            stmts.append({"op": "memcpy", "id": self.next_id(st), "dst": rcx, "src": rdx, "n": r8})
            st.regs["rax"] = rcx
            return

        if isinstance(tgt, uf.Const):
            sc = _decode_uvt_sse_cmp(self.cs, self.mem.dump, tgt.v, layout=self.lay)
            if sc is not None:
                mn, pred, sz_sfx, xa, xb = sc
                ea = st.xmms.get(f"{xa}_lo", uf.ZERO)
                eb = st.xmms.get(f"{xb}_lo", uf.ZERO)
                if isinstance(ea, uf.Const) and isinstance(eb, uf.Const):
                    if sz_sfx == "sd":
                        hit = _eval_sse_cmp_pred(pred, _u64_to_f64(ea.v), _u64_to_f64(eb.v))
                        st.xmms[f"{xa}_lo"] = uf.Const(MASK64 if hit else 0)
                    else:
                        hit = _eval_sse_cmp_pred(pred, _u32_to_f32(ea.v), _u32_to_f32(eb.v))
                        old_lo = st.xmms.get(f"{xa}_lo", uf.ZERO)
                        res32 = uf.Const(0xFFFFFFFF if hit else 0)
                        st.xmms[f"{xa}_lo"] = uf.mk_bin("or", uf.mk_bin("and", old_lo, uf.Const(MASK64 ^ 0xFFFFFFFF), 64), res32, 64)
                else:
                    st.xmms[f"{xa}_lo"] = uf.Bin(mn, ea, eb, 64 if sz_sfx == "sd" else 32)
                return
            cx = _decode_cmpxchg_store(self.cs, self.mem.dump, tgt.v, layout=self.lay)
            if cx is not None:
                cslot, src_reg = cx
                val = st.regs.get(src_reg, uf.ZERO)
                st.globals_written[cslot] = val
                stmts.append({"op": "cmpxchg_store", "id": self.next_id(st), "slot": hex(cslot), "val": val})
                st.regs["rax"] = uf.ZERO
                st.flags = uf.FlagsState(zf=1)
                return
            if hex(tgt.v) in self.mem.rh:
                h = uf._helper_handle(self.mem.rh[hex(tgt.v)])
                if h is not None:
                    if h.kind == "class":
                        self.class_refs.add(h.label)
                    elif h.kind in ("method", "smethod"):
                        self.method_refs.add(h.label)
                    elif h.kind in ("field", "sfield"):
                        self.field_refs.add(h.label)
                    st.regs["rax"] = ClassLit(h.label) if h.kind == "class" else h
                    return
            if tgt.v in self.mem.method_by_va:
                cid = self.next_id(st)
                msig = self.mem.method_by_va[tgt.v]
                self.method_refs.add(msig)
                _mown, _mnm, mdesc = _parse_member_label(msig, True)
                nargs = extract_jargs(st, mdesc, 2)
                stmts.append({"op": "invoke_native", "id": cid, "sig": msig, "args": [rcx, rdx, *nargs]})
                _, nrdt = parse_jvm_signature(mdesc)
                if nrdt != "V":
                    self.set_ret_val(st, ValRef(cid, nrdt), nrdt)
                return
            if tgt.v in self.mem.crt_exports:
                cname = self.mem.crt_exports[tgt.v]
                fn_short = cname.split("!")[-1].lower()
                if fn_short == "fmod":
                    xa = st.xmms.get("xmm0_lo", uf.ZERO)
                    xb = st.xmms.get("xmm1_lo", uf.ZERO)
                    if isinstance(xa, uf.Const) and isinstance(xb, uf.Const):
                        x, y = _u64_to_f64(xa.v), _u64_to_f64(xb.v)
                        rv_f = float("nan") if (y == 0.0 or _math.isnan(x) or _math.isnan(y) or _math.isinf(x)) else _math.fmod(x, y)
                        self.set_ret_val(st, uf.Const(_f64_to_u64(rv_f)), "D")
                    else:
                        self.set_ret_val(st, uf.Bin("drem", xa, xb, 64), "D")
                    return
                if fn_short == "fmodf":
                    xa = st.xmms.get("xmm0_lo", uf.ZERO)
                    xb = st.xmms.get("xmm1_lo", uf.ZERO)
                    if isinstance(xa, uf.Const) and isinstance(xb, uf.Const):
                        x, y = _u32_to_f32(xa.v), _u32_to_f32(xb.v)
                        rv_f = float("nan") if (y == 0.0 or _math.isnan(x) or _math.isnan(y) or _math.isinf(x)) else _math.fmod(x, y)
                        self.set_ret_val(st, uf.Const(_f32_to_u32(rv_f)), "F")
                    else:
                        self.set_ret_val(st, uf.Bin("frem", xa, xb, 32), "F")
                    return
                if fn_short in ("sqrt", "sqrtf", "floor", "ceil"):
                    op_map = {"sqrt": ("sqrtsd", "D", 64), "sqrtf": ("sqrtss", "F", 32), "floor": ("floor_d", "D", 64), "ceil": ("ceil_d", "D", 64)}
                    uop, rdesc, uw = op_map[fn_short]
                    xa = st.xmms.get("xmm0_lo", uf.ZERO)
                    if isinstance(xa, uf.Const):
                        cv = _eval_sse_un_const(uop, xa.v)
                        if cv is not None:
                            self.set_ret_val(st, uf.Const(cv), rdesc)
                            return
                    self.set_ret_val(st, uf.Un(uop, xa, uw), rdesc)
                    return
                if cname.endswith("!memset") and isinstance(rcx, uf.StackPtr) and isinstance(rdx, uf.Const) and isinstance(r8, uf.Const) and r8.v <= 4096:
                    b = rdx.v & 0xFF
                    for bi in range(r8.v):
                        st.local.bytes_[rcx.off + bi] = b
                        for sk in [sk for sk in st.local.syms if uf._overlap(sk[0], sk[1], rcx.off + bi, 1)]:
                            del st.local.syms[sk]
                    st.local_clear_range(rcx.off, r8.v)
                    st.regs["rax"] = rcx
                    return
                if cname.endswith(("!memcpy", "!memmove")) and isinstance(r8, uf.Const) and r8.v <= 4096 and isinstance(rcx, uf.StackPtr):
                    raw = self.mem.read_const_bytes(rdx.v, r8.v) if isinstance(rdx, uf.Const) else (st.local.read_bytes_concrete(rdx.off, r8.v) if isinstance(rdx, uf.StackPtr) else None)
                    if raw is not None:
                        for bi, bv in enumerate(raw):
                            st.local.bytes_[rcx.off + bi] = bv
                            for sk in [sk for sk in st.local.syms if uf._overlap(sk[0], sk[1], rcx.off + bi, 1)]:
                                del st.local.syms[sk]
                        st.local_clear_range(rcx.off, r8.v)
                        st.regs["rax"] = rcx
                        return
                cid = self.next_id(st)
                stmts.append({"op": "crt_call", "id": cid, "name": cname, "args": [rcx, rdx, r8, r9]})
                st.regs["rax"] = ValRef(cid, "J")
                return

        if isinstance(tgt, uf.JniFn):
            jn = tgt.name
            self.jni_counts[jn] += 1
            if jn == "ExceptionCheck":
                cid = st.last_call_id
                st.regs["rax"] = uf.Const(st.exc_known[cid]) if cid in st.exc_known else uf.Sym(f"exc_{cid}")
                return
            if jn in ("PushLocalFrame", "PopLocalFrame", "EnsureLocalCapacity", "DeleteLocalRef", "DeleteGlobalRef"):
                st.regs["rax"] = uf.ZERO if jn != "PopLocalFrame" else rdx
                return
            if jn in ("NewGlobalRef", "NewLocalRef"):
                st.regs["rax"] = rdx
                return
            if jn == "ExceptionOccurred":
                st.regs["rax"] = _CAUGHT_EXC_SYM
                return
            if jn == "ExceptionClear":
                stmts.append({"op": "exc_clear", "id": self.next_id(st)})
                st.regs["rax"] = uf.ZERO
                return
            if jn == "FindClass":
                s = uf._read_mutf8_expr(self.mem, st.local, rdx)
                if s is not None:
                    self.class_refs.add(s)
                    st.regs["rax"] = ClassLit(s)
                    return
                cid = self.next_id(st)
                stmts.append({"op": "find_class", "id": cid, "name": rdx})
                st.regs["rax"] = ValRef(cid, "Ljava/lang/Class;")
                return
            if jn == "NewString":
                s = uf._read_utf16_expr(self.mem, st.local, rdx, r8)
                if s is not None:
                    self.strings_seen.append(s)
                    st.regs["rax"] = StrLit(s)
                    return
                cid = self.next_id(st)
                stmts.append({"op": "new_string", "id": cid, "ptr": rdx, "len": r8})
                st.regs["rax"] = ValRef(cid, "Ljava/lang/String;")
                return
            if jn == "NewStringUTF":
                s = uf._read_mutf8_expr(self.mem, st.local, rdx)
                if s is not None:
                    self.strings_seen.append(s)
                    st.regs["rax"] = StrLit(s)
                    return
                cid = self.next_id(st)
                stmts.append({"op": "new_string_utf", "id": cid, "ptr": rdx})
                st.regs["rax"] = ValRef(cid, "Ljava/lang/String;")
                return
            if jn in ("GetMethodID", "GetStaticMethodID", "GetFieldID", "GetStaticFieldID"):
                nm = uf._read_mutf8_expr(self.mem, st.local, r8)
                sg = uf._read_mutf8_expr(self.mem, st.local, r9)
                if nm is not None and sg is not None:
                    own = rdx.desc if isinstance(rdx, ClassLit) else (rdx.label if isinstance(rdx, uf.Handle) else str(rdx))
                    hk = "smethod" if jn == "GetStaticMethodID" else ("method" if jn == "GetMethodID" else ("sfield" if jn == "GetStaticFieldID" else "field"))
                    lbl = f"{own}.{nm}{sg}" if "Method" in jn else f"{own}.{nm}:{sg}"
                    (self.method_refs if "Method" in jn else self.field_refs).add(lbl)
                    st.regs["rax"] = uf.Handle(hk, lbl)
                    return
                cid = self.next_id(st)
                stmts.append({"op": "lookup_member", "id": cid, "jni": jn, "cls": rdx, "name": r8, "sig": r9})
                st.regs["rax"] = uf.Sym(f"mid_{cid}")
                return
            if jn == "AllocObject":
                cid = self.next_id(st)
                cls = rdx.desc if isinstance(rdx, ClassLit) else (rdx.label if isinstance(rdx, uf.Handle) else str(rdx))
                self.class_refs.add(cls)
                stmts.append({"op": "new_obj", "id": cid, "cls": cls})
                st.regs["rax"] = NewObj(cls, cid)
                return
            if jn == "NewObjectArray":
                cid = self.next_id(st)
                cls = r8.desc if isinstance(r8, ClassLit) else (r8.label if isinstance(r8, uf.Handle) else str(r8))
                elem = cls if cls.startswith("[") else f"L{cls};"
                stmts.append({"op": "new_array", "id": cid, "elem": elem, "len": rdx})
                st.arr_elems[cid] = {}
                st.regs["rax"] = NewArr(elem, rdx, cid)
                return
            if jn.startswith("New") and jn.endswith("Array") and jn[3:-5] in ARRAY_ELEM:
                cid = self.next_id(st)
                elem_desc = ARRAY_ELEM[jn[3:-5]][0]
                stmts.append({"op": "new_array", "id": cid, "elem": elem_desc, "len": rdx})
                st.arr_elems[cid] = {}
                st.regs["rax"] = NewArr(elem_desc, rdx, cid)
                return
            if jn == "GetArrayLength":
                cid = self.next_id(st)
                stmts.append({"op": "array_len", "id": cid, "arr": rdx})
                st.regs["rax"] = ValRef(cid, "I")
                return
            if jn == "GetObjectArrayElement":
                cid = self.next_id(st)
                stmts.append({"op": "array_load", "id": cid, "elem": "Ljava/lang/Object;", "arr": rdx, "idx": r8})
                st.regs["rax"] = ValRef(cid, "Ljava/lang/Object;")
                return
            if jn == "SetObjectArrayElement":
                cid = self.next_id(st)
                if isinstance(rdx, NewArr) and isinstance(r8, uf.Const):
                    st.arr_elems.setdefault(rdx.cid, {})[r8.v] = r9
                stmts.append({"op": "array_store", "id": cid, "elem": "Ljava/lang/Object;", "arr": rdx, "idx": r8, "val": r9})
                return
            if jn.startswith("Get") and jn.endswith("ArrayRegion") and jn[3:-11] in ARRAY_ELEM:
                elem_desc, elem_sz, _ = ARRAY_ELEM[jn[3:-11]]
                rsp_off = st.regs["rsp"].off if isinstance(st.regs.get("rsp"), uf.StackPtr) else None
                buf = st.local.read(rsp_off + 0x20, 8, False) if rsp_off is not None else None
                if isinstance(r9, uf.Const) and 1 <= r9.v <= 64 and isinstance(buf, uf.StackPtr):
                    for ri in range(r9.v):
                        cid = self.next_id(st)
                        ridx = r8 if ri == 0 else uf.mk_bin("add", r8, uf.Const(ri), 32)
                        stmts.append({"op": "array_load", "id": cid, "elem": elem_desc, "arr": rdx, "idx": ridx})
                        st.local_write(buf.off + ri * elem_sz, elem_sz, ValRef(cid, elem_desc))
                else:
                    cid = self.next_id(st)
                    self.array_region_count += 1
                    stmts.append({"op": "array_region_get", "id": cid, "elem": elem_desc, "arr": rdx, "start": r8, "len": r9, "buf": buf if buf else uf.Sym("?")})
                return
            if jn.startswith("Set") and jn.endswith("ArrayRegion") and jn[3:-11] in ARRAY_ELEM:
                elem_desc, elem_sz, _ = ARRAY_ELEM[jn[3:-11]]
                rsp_off = st.regs["rsp"].off if isinstance(st.regs.get("rsp"), uf.StackPtr) else None
                buf = st.local.read(rsp_off + 0x20, 8, False) if rsp_off is not None else None
                if isinstance(r9, uf.Const) and 1 <= r9.v <= 64 and isinstance(buf, uf.StackPtr):
                    for ri in range(r9.v):
                        cid = self.next_id(st)
                        ridx = r8 if ri == 0 else uf.mk_bin("add", r8, uf.Const(ri), 32)
                        v = st.local.read(buf.off + ri * elem_sz, elem_sz, elem_desc in ("B", "S", "I", "J"))
                        stmts.append({"op": "array_store", "id": cid, "elem": elem_desc, "arr": rdx, "idx": ridx, "val": v if v is not None else uf.ZERO})
                else:
                    cid = self.next_id(st)
                    self.array_region_count += 1
                    stmts.append({"op": "array_region_set", "id": cid, "elem": elem_desc, "arr": rdx, "start": r8, "len": r9, "buf": buf if buf else uf.Sym("?")})
                return
            if jn == "IsInstanceOf":
                tcls = r8.desc if isinstance(r8, ClassLit) else (r8.label if isinstance(r8, uf.Handle) else "")
                if isinstance(rdx, ValRef) and rdx.cid in self.all_indy_ret_types:
                    ir_t = self.all_indy_ret_types[rdx.cid]
                    if PRIM_TO_BOX.get(ir_t) == tcls or ir_t == f"L{tcls};" or tcls == "java/lang/Object":
                        st.regs["rax"] = uf.ONE
                        return
                if isinstance(rdx, BoxVal) and (PRIM_TO_BOX.get(rdx.prim) == tcls or tcls == "java/lang/Object"):
                    st.regs["rax"] = uf.ONE
                    return
                if isinstance(rdx, NewObj) and rdx.cls == tcls:
                    st.regs["rax"] = uf.ONE
                    return
                cid = self.next_id(st)
                stmts.append({"op": "instanceof", "id": cid, "obj": rdx, "cls": tcls or expr_short(r8)})
                st.regs["rax"] = ValRef(cid, "Z")
                return
            if jn == "ThrowNew":
                cid = self.next_id(st)
                cls = rdx.desc if isinstance(rdx, ClassLit) else (rdx.label if isinstance(rdx, uf.Handle) else str(rdx))
                msg = uf._read_mutf8_expr(self.mem, st.local, r8)
                if msg is not None:
                    self.strings_seen.append(msg)
                stmts.append({"op": "throw_new", "id": cid, "cls": cls, "msg": msg})
                st.regs["rax"] = uf.ZERO
                st.exc_known[cid] = 1
                return
            if jn == "Throw":
                cid = self.next_id(st)
                stmts.append({"op": "throw", "id": cid, "obj": rdx})
                st.regs["rax"] = uf.ZERO
                st.exc_known[cid] = 1
                return
            if jn == "MonitorEnter":
                cid = self.next_id(st)
                stmts.append({"op": "monitor_enter", "id": cid, "obj": rdx})
                st.regs["rax"] = uf.ZERO
                return
            if jn == "MonitorExit":
                cid = self.next_id(st)
                stmts.append({"op": "monitor_exit", "id": cid, "obj": rdx})
                st.regs["rax"] = uf.ZERO
                return
            if jn == "GetObjectClass":
                cid = self.next_id(st)
                stmts.append({"op": "invoke_virtual", "id": cid, "owner": "java/lang/Object", "name": "getClass", "desc": "()Ljava/lang/Class;", "obj": rdx, "args": []})
                st.regs["rax"] = ValRef(cid, "Ljava/lang/Class;")
                return
            if jn == "IsSameObject":
                if rdx == r8:
                    st.regs["rax"] = uf.ONE
                    return
                cid = self.next_id(st)
                stmts.append({"op": "is_same_obj", "id": cid, "a": rdx, "b": r8})
                st.regs["rax"] = ValRef(cid, "Z")
                return
            if jn == "GetStringLength":
                cid = self.next_id(st)
                stmts.append({"op": "invoke_virtual", "id": cid, "owner": "java/lang/String", "name": "length", "desc": "()I", "obj": rdx, "args": []})
                st.regs["rax"] = ValRef(cid, "I")
                return
            if jn == "GetStringChars":
                cid = self.next_id(st)
                stmts.append({"op": "get_string_chars", "id": cid, "str": rdx})
                st.regs["rax"] = ValRef(cid, "[C")
                return
            if jn == "ReleaseStringChars":
                st.regs["rax"] = uf.ZERO
                return
            if jn in ("NewObject", "NewObjectA", "NewObjectV"):
                cid_obj = self.next_id(st)
                cls = rdx.desc if isinstance(rdx, ClassLit) else (rdx.label if isinstance(rdx, uf.Handle) else str(rdx))
                self.class_refs.add(cls)
                stmts.append({"op": "new_obj", "id": cid_obj, "cls": cls})
                obj = NewObj(cls, cid_obj)
                if isinstance(r8, uf.Handle):
                    owner, mname, mdesc = _parse_member_label(r8.label, True)
                    margs = self.extract_jvalue_args(st, mdesc, r9) if jn == "NewObjectA" else extract_jargs(st, mdesc, 3)
                    cid_init = self.next_id(st)
                    stmts.append({"op": "invoke_special", "id": cid_init, "owner": owner, "name": mname, "desc": mdesc, "obj": obj, "args": list(margs)})
                st.regs["rax"] = obj
                return
            if jn.startswith("GetStatic") and "Field" in jn:
                cid = self.next_id(st)
                owner, fname, fdesc = _parse_member_label(r8.label, False) if isinstance(r8, uf.Handle) else ("?", "?", "Ljava/lang/Object;")
                stmts.append({"op": "get_static", "id": cid, "owner": owner, "name": fname, "desc": fdesc})
                self.set_ret_val(st, ValRef(cid, fdesc), fdesc)
                return
            if jn.startswith("SetStatic") and "Field" in jn:
                cid = self.next_id(st)
                owner, fname, fdesc = _parse_member_label(r8.label, False) if isinstance(r8, uf.Handle) else ("?", "?", "Ljava/lang/Object;")
                val = st.xmms.get("xmm3_lo", r9) if fdesc in ("F", "D") else r9
                stmts.append({"op": "put_static", "id": cid, "owner": owner, "name": fname, "desc": fdesc, "val": val})
                return
            if jn.startswith("Get") and "Field" in jn:
                cid = self.next_id(st)
                owner, fname, fdesc = _parse_member_label(r8.label, False) if isinstance(r8, uf.Handle) else ("?", "?", "Ljava/lang/Object;")
                stmts.append({"op": "get_field", "id": cid, "obj": rdx, "owner": owner, "name": fname, "desc": fdesc})
                self.set_ret_val(st, ValRef(cid, fdesc), fdesc)
                return
            if jn.startswith("Set") and "Field" in jn:
                cid = self.next_id(st)
                owner, fname, fdesc = _parse_member_label(r8.label, False) if isinstance(r8, uf.Handle) else ("?", "?", "Ljava/lang/Object;")
                val = st.xmms.get("xmm3_lo", r9) if fdesc in ("F", "D") else r9
                stmts.append({"op": "put_field", "id": cid, "obj": rdx, "owner": owner, "name": fname, "desc": fdesc, "val": val})
                return
            if jn.startswith("CallNonvirtual") and "Method" in jn and not jn.endswith("V"):
                cid = self.next_id(st)
                cls = r8.desc if isinstance(r8, ClassLit) else (r8.label if isinstance(r8, uf.Handle) else str(r8))
                if isinstance(r9, uf.Handle):
                    owner, mname, mdesc = _parse_member_label(r9.label, True)
                else:
                    owner, mname, mdesc = cls, "?", "()V"
                if jn.endswith("MethodA"):
                    rsp_off = st.regs["rsp"].off if isinstance(st.regs.get("rsp"), uf.StackPtr) else None
                    jptr = st.local.read(rsp_off + 0x20, 8, False) if rsp_off is not None else None
                    margs = self.extract_jvalue_args(st, mdesc, jptr if jptr is not None else uf.ZERO)
                else:
                    margs = extract_jargs(st, mdesc, 4)
                _, rdt = parse_jvm_signature(mdesc)
                stmts.append({"op": "invoke_special", "id": cid, "owner": owner, "name": mname, "desc": mdesc, "obj": rdx, "args": list(margs)})
                if rdt != "V":
                    self.set_ret_val(st, ValRef(cid, rdt), rdt)
                return
            if jn.startswith(("CallStatic", "Call")) and "Method" in jn and not jn.endswith("V"):
                is_st = jn.startswith("CallStatic")
                owner, mname, mdesc = _parse_member_label(r8.label, True) if isinstance(r8, uf.Handle) else ("?", "?", "()Ljava/lang/Object;")
                margs = self.extract_jvalue_args(st, mdesc, r9) if jn.endswith("MethodA") else extract_jargs(st, mdesc, 3)
                _, rdt = parse_jvm_signature(mdesc)
                if not is_st and isinstance(rdx, CallSiteHandle) and owner == "java/lang/invoke/CallSite" and mname == "getTarget":
                    st.regs["rax"] = MhHandle(rdx.slot_va)
                    return
                if not is_st and isinstance(rdx, MhHandle) and owner == "java/lang/invoke/MethodHandle" and mname == "invokeWithArguments":
                    cs_spec = self.callsite_specs.get(rdx.slot_va)
                    if cs_spec is not None:
                        cid = self.next_id(st)
                        indy_desc = str(cs_spec["desc"])
                        iparams, irdt = parse_jvm_signature(indy_desc)
                        unrolled: list[uf.Expr] = []
                        arr_expr = margs[0] if margs else uf.ZERO
                        if iparams:
                            if isinstance(arr_expr, NewArr):
                                self.consumed_arr_cids.add(arr_expr.cid)
                                elems = st.arr_elems.get(arr_expr.cid, {})
                                for pi, pd in enumerate(iparams):
                                    ev = elems.get(pi, uf.Sym(f"indy_arg_{pi}"))
                                    if pd in PRIM_JTYPES and isinstance(ev, BoxVal):
                                        if ev.cid > 0:
                                            self.unboxed_box_cids.add(ev.cid)
                                        ev = ev.val
                                    unrolled.append(ev)
                            else:
                                unrolled.append(arr_expr)
                        stmts.append({
                            "op": "invokedynamic", "id": cid, "slot": hex(rdx.slot_va),
                            "bsmOwner": cs_spec["bsmOwner"], "bsmName": cs_spec["bsmName"],
                            "bsmDesc": cs_spec["bsmDesc"], "bsmArgs": cs_spec["bsmArgs"],
                            "name": cs_spec["name"], "desc": indy_desc, "args": unrolled,
                        })
                        if irdt != "V":
                            self.all_indy_ret_types[cid] = irdt
                            if irdt in PRIM_JTYPES:
                                self.set_ret_val(st, BoxVal(irdt, ValRef(cid, irdt), -cid), "Ljava/lang/Object;")
                            else:
                                self.set_ret_val(st, ValRef(cid, irdt), irdt)
                        return
                if is_st and (owner, mname, mdesc) in BOX_METHODS:
                    cid = self.next_id(st)
                    prim = BOX_METHODS[(owner, mname, mdesc)]
                    xv = margs[0] if margs else uf.ZERO
                    stmts.append({"op": "invoke_static", "id": cid, "owner": owner, "name": mname, "desc": mdesc, "args": [xv], "is_box": True})
                    st.regs["rax"] = BoxVal(prim, xv, cid)
                    return
                if not is_st and (owner, mname, mdesc) in UNBOX_METHODS:
                    prim = UNBOX_METHODS[(owner, mname, mdesc)]
                    if isinstance(rdx, ValRef) and rdx.cid in self.all_indy_ret_types and self.all_indy_ret_types[rdx.cid] == prim:
                        self.set_ret_val(st, rdx, prim)
                        return
                    if isinstance(rdx, BoxVal) and rdx.prim == prim:
                        if rdx.cid > 0:
                            self.unboxed_box_cids.add(rdx.cid)
                        self.set_ret_val(st, rdx.val, prim)
                        return
                cid = self.next_id(st)
                if is_st:
                    stmts.append({"op": "invoke_static", "id": cid, "owner": owner, "name": mname, "desc": mdesc, "args": list(margs)})
                else:
                    stmts.append({"op": "invoke_virtual", "id": cid, "owner": owner, "name": mname, "desc": mdesc, "obj": rdx, "args": list(margs)})
                if rdt != "V":
                    self.set_ret_val(st, ValRef(cid, rdt), rdt)
                return
            self.unknown_jni.append(jn)
            cid = self.next_id(st)
            stmts.append({"op": "jni_other", "id": cid, "jni": jn, "args": [rdx, r8, r9]})
            st.regs["rax"] = ValRef(cid, "Ljava/lang/Object;")
            return

        cid = self.next_id(st)
        stmts.append({"op": "raw_call", "id": cid, "tgt": tgt, "args": [rcx, rdx, r8, r9]})
        st.regs["rax"] = ValRef(cid, "J")
