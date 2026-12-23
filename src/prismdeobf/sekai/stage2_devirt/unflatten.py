from __future__ import annotations

import collections
import time
from typing import Optional

from prismdeobf.runtime import parse_jvm_signature

from ..config import DEFAULT_SEKAI_LAYOUT, SekaiImageLayout
from .expr_ast import (
    Bin,
    Const,
    Expr,
    FlagCond,
    Handle,
    JNI_NAMES,
    JniFn,
    MemLoad,
    ONE,
    StackPtr,
    Sym,
    Ternary,
    Un,
    WIDTH_MASK,
    ZERO,
    _check_jni_const,
    _expr_str,
    _mask,
    _sval,
    mk_bin,
    mk_un,
)
from .state import (
    FlagsState,
    GPR_NAMES,
    LocalMem,
    StaticMemory,
    SymState,
    _ENV_SYM,
    _extract_varargs,
    _find_innermost_cmovne,
    _find_innermost_mem_flag,
    _flag_to_expr,
    _helper_handle,
    _overlap,
    _read_mutf8_expr,
    _read_utf16_expr,
    _width_from_mn,
    compute_flags,
    join_states,
    subst_expr,
    subst_state,
)
from .vm_devirt import MASK64, VmInsn, VmSpec, decode_one_insn

def unflatten_method(mem: StaticMemory, vm: VmSpec, binding: dict[str, object]) -> dict[str, object]:
    t0 = time.perf_counter()
    lay = mem.layout
    sig = f"{binding['owner']}.{binding['name']}{binding['desc']}"
    is_static = bool(binding["is_static"])
    r13_0 = int(str(binding["r13_init"]), 16)
    r14_0 = int(str(binding["r14_init"]), 16)

    params, ret_desc = parse_jvm_signature(str(binding["desc"]))
    init_regs: dict[str, Expr] = {r: Sym(f"callee_{r}") for r in GPR_NAMES}
    init_regs["rsp"] = StackPtr(0)
    init_regs["rcx"] = Sym("env")
    init_regs["rdx"] = Handle("class", str(binding["owner"])) if is_static else Sym("this")
    init_xmms: dict[str, Expr] = {}
    init_local = LocalMem()
    for pi, pdesc in enumerate(params):
        slot = 2 + pi
        aname = f"arg{pi}"
        if slot == 2:
            if pdesc in ("F", "D"):
                init_xmms["xmm2_lo"] = Sym(aname)
                init_regs["r8"] = Sym(aname)
            else:
                init_regs["r8"] = Sym(aname)
        elif slot == 3:
            if pdesc in ("F", "D"):
                init_xmms["xmm3_lo"] = Sym(aname)
                init_regs["r9"] = Sym(aname)
            else:
                init_regs["r9"] = Sym(aname)
        else:
            init_local.write(0x28 + (slot - 4) * 8, 8, Sym(aname))

    init_state = SymState(init_regs, init_xmms, FlagsState(), init_local, {})
    blk_cache: dict[tuple[int, int], list[VmInsn]] = {}

    def get_vm_block(pc: int, r14: int) -> list[VmInsn]:
        key = (pc, r14)
        if key in blk_cache:
            return blk_cache[key]
        cur_pc, cur_r14 = pc, r14
        out: list[VmInsn] = []
        for _ in range(2000):
            ins = decode_one_insn(mem.dump, vm, cur_pc, cur_r14)
            out.append(ins)
            if ins.kind in ("JMP", "JCC", "VM_RET_STACK", "VM_RET_IMM16", "VM_TAIL_JMP", "TRAP_DECOY"):
                break
            cur_pc, cur_r14 = ins.end_pc, ins.r14_out
        blk_cache[key] = out
        return out

    sem_blocks: list[dict[str, object]] = []
    seen_entries: dict[tuple[int, int], list[tuple[tuple, int, SymState]]] = {}
    worklist: collections.deque[int] = collections.deque()
    call_seq = 0
    errors: list[str] = []
    truncated = False

    jni_calls: collections.Counter[str] = collections.Counter()
    helpers_used: set[str] = set()
    strings_found: list[str] = []
    class_refs: set[str] = set()
    method_refs: set[str] = set()
    field_refs: set[str] = set()
    ret_exprs: list[str] = []

    max_sem_blocks = 400
    max_thread_steps = 12000
    max_pc_loops = 2048
    max_states_per_pc = 3
    max_wall_sec = 10.0

    def _xmm_push(st_x: SymState, rn: str, mode: int) -> Expr:
        return st_x.xmms.get(f"{rn}_hi" if mode == 1 else f"{rn}_lo", ZERO)

    def _xmm_pop(st_x: SymState, rn: str, mode: int, val: Expr) -> None:
        if mode == 2:
            st_x.xmms[f"{rn}_lo"] = val
        elif mode == 3:
            st_x.xmms[f"{rn}_lo"] = val
            st_x.xmms[f"{rn}_hi"] = ZERO
        elif mode == 4:
            old_lo = st_x.xmms.get(f"{rn}_lo", ZERO)
            st_x.xmms[f"{rn}_lo"] = mk_bin("or", mk_bin("and", old_lo, Const(MASK64 ^ 0xFFFFFFFF), 64), mk_un("zext32", val, 64), 64)
        elif mode == 5:
            st_x.xmms[f"{rn}_lo"] = mk_un("zext32", val, 64)
            st_x.xmms[f"{rn}_hi"] = ZERO
        else:
            st_x.xmms[f"{rn}_hi"] = val

    def _is_exc_sym(e: Expr) -> Optional[tuple[Sym, bool]]:
        if isinstance(e, FlagCond):
            if (e.op == "test" and e.lhs == e.rhs) or (e.op == "cmp" and e.rhs == ZERO):
                inner = e.lhs
                while isinstance(inner, Un) and inner.op in ("zext8", "zext16", "zext32"):
                    inner = inner.a
                if isinstance(inner, Sym) and inner.name.startswith("exc_"):
                    if e.cc == "ne":
                        return (inner, True)
                    if e.cc == "e":
                        return (inner, False)
        return None

    def _exec_mem_load(st: SymState, addr: Expr, sz: int, signed: bool) -> Expr:
        if sz == 8:
            if isinstance(addr, MemLoad) and addr.w == 64 and addr.addr == _ENV_SYM:
                return JniFn(0, JNI_NAMES[0])
            if isinstance(addr, Bin) and addr.op == "add" and isinstance(addr.b, Const):
                if isinstance(addr.a, MemLoad) and addr.a.w == 64 and addr.a.addr == _ENV_SYM:
                    off = addr.b.v
                    if off % 8 == 0 and 0 <= off // 8 < len(JNI_NAMES):
                        return JniFn(off // 8, JNI_NAMES[off // 8])
        if isinstance(addr, StackPtr):
            v = st.local.read(addr.off, sz, signed)
            if v is not None:
                return v
            return Sym(f"stack[{addr.off:+#x}:{sz}]")
        if isinstance(addr, Const):
            if addr.v in st.globals_written and sz == 8:
                return st.globals_written[addr.v]
            cv = mem.read_const_int(addr.v, sz, signed)
            if cv is not None:
                if sz == 8 and cv in mem.handle_desc:
                    return mem.handle_desc[cv]
                return Const(cv)
            if addr.v in mem.cache_slot_labels:
                return Sym(f"cache[{mem.cache_slot_labels[addr.v]}]")
            if lay.data_base <= addr.v < lay.data_base + lay.data_size:
                return Sym(f"global_{addr.v:#x}")
        return MemLoad(addr, sz * 8, signed)

    def _probe_exc_is_trivial(pc: int, r14: int, st_in: SymState) -> bool:
        st_p = st_in.copy()
        cp, cr = pc, r14
        for _ in range(400):
            try:
                insns = get_vm_block(cp, cr)
            except Exception:
                return False
            vstack: list[Expr] = []
            nxt: Optional[tuple[int, int]] = None
            for ins in insns:
                k = ins.kind
                if k in ("NOP", "RESEED_R14"):
                    continue
                if k == "PUSH_REG64":
                    vstack.append(st_p.read_reg(str(ins.args[0]), 64))
                elif k == "PUSH_REG32":
                    vstack.append(st_p.read_reg(str(ins.args[0]), 32))
                elif k == "PUSH_REG16":
                    vstack.append(st_p.read_reg(str(ins.args[0]), 16))
                elif k == "PUSH_REG8":
                    vstack.append(st_p.read_reg(str(ins.args[0]), 8))
                elif k == "PUSH_REG8_HI":
                    vstack.append(st_p.read_reg(str(ins.args[0]), 8, hi=True))
                elif k == "POP_REG64":
                    st_p.write_reg(str(ins.args[0]), vstack.pop() if vstack else ZERO, 64)
                elif k == "POP_REG32":
                    st_p.write_reg(str(ins.args[0]), vstack.pop() if vstack else ZERO, 32)
                elif k == "POP_REG16":
                    st_p.write_reg(str(ins.args[0]), vstack.pop() if vstack else ZERO, 16)
                elif k == "POP_REG8":
                    st_p.write_reg(str(ins.args[0]), vstack.pop() if vstack else ZERO, 8)
                elif k == "POP_REG8_HI":
                    st_p.write_reg(str(ins.args[0]), vstack.pop() if vstack else ZERO, 8, hi=True)
                elif k == "PUSH_XMM":
                    vstack.append(_xmm_push(st_p, str(ins.args[0]), int(ins.args[1])))
                elif k == "POP_XMM":
                    _xmm_pop(st_p, str(ins.args[0]), int(ins.args[1]), vstack.pop() if vstack else ZERO)
                elif k in ("PUSH_IMM8", "PUSH_IMM16", "PUSH_IMM32", "PUSH_IMM64", "PUSH_VA"):
                    vstack.append(Const(int(ins.args[0]) & MASK64))
                elif k == "DUP":
                    vstack.append(vstack[-1] if vstack else ZERO)
                elif k == "SWAP":
                    a = vstack.pop() if vstack else ZERO
                    b = vstack.pop() if vstack else ZERO
                    vstack.extend([a, b])
                elif k == "DROP":
                    if vstack:
                        vstack.pop()
                elif k == "ADD64":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    vstack.append(mk_bin("add", a, b, 64))
                elif k == "SHL_IMM":
                    a = vstack.pop() if vstack else ZERO
                    vstack.append(mk_bin("shl", a, Const(int(ins.args[0])), 64))
                elif k == "NAND":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    vstack.append(mk_un("not", mk_bin("and", a, b, 64), 64))
                elif k == "NOR":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    vstack.append(mk_un("not", mk_bin("or", a, b, 64), 64))
                elif k == "CMOVNE":
                    c = vstack.pop() if vstack else ZERO
                    d = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    if a == d:
                        vstack.append(a)
                    else:
                        vstack.append((d if c.v != 0 else a) if isinstance(c, Const) else Ternary("cmovne", a, d, c, 64))
                elif k.startswith("LOAD"):
                    addr = vstack.pop() if vstack else ZERO
                    sz = {"8": 1, "16": 2, "32": 4, "64": 8}[k[4:6] if k[4:6] in ("16", "32", "64") else k[4:5]]
                    vstack.append(_exec_mem_load(st_p, addr, sz, k.endswith("S")))
                elif k.startswith("STORE"):
                    val = vstack.pop() if vstack else ZERO
                    addr = vstack.pop() if vstack else ZERO
                    if isinstance(addr, StackPtr):
                        st_p.local.write(addr.off, {"8": 1, "16": 2, "32": 4, "64": 8}[k[5:]], val)
                elif k == "SETCC":
                    vstack.append(_flag_to_expr(st_p.flags, str(ins.args[0])))
                elif k == "BSWAP_OP":
                    a = vstack.pop() if vstack else ZERO
                    sub = int(ins.args[0])
                    opm = {0: "bswap32", 1: "bswap64", 2: "sext8", 3: "sext16", 4: "sext32", 5: "cdq", 6: "cqo"}.get(sub, "cwd")
                    vstack.append(mk_un(opm, a, 64))
                elif k == "IMUL_OP":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    sub = int(ins.args[0])
                    w = 16 if sub == 2 else (32 if sub == 4 else 64)
                    r = mk_bin("imul", a, b, w)
                    st_p.flags = compute_flags("imul", a, b, w, r, st_p.non_null)
                    vstack.append(r if w >= 32 else mk_bin("or", mk_bin("and", a, Const(MASK64 ^ 0xFFFF), 64), r, 64))
                elif k == "ALU_BIN":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    bw = mk_un(f"zext{w}", b, 64) if w < 64 else b
                    if mn in ("cmp", "test"):
                        st_p.flags = compute_flags(mn, aw, bw, w, non_null=st_p.non_null)
                    else:
                        res = mk_bin(mn, aw, bw, w)
                        st_p.flags = compute_flags(mn, aw, bw, w, res, st_p.non_null)
                        if w in (8, 16):
                            res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                        vstack.append(res)
                elif k == "ALU_CMP":
                    b = vstack.pop() if vstack else ZERO
                    a = vstack.pop() if vstack else ZERO
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    bw = mk_un("zext8", b, 64)
                    res = mk_bin(mn, aw, bw, w)
                    st_p.flags = compute_flags(mn, aw, bw, w, res, st_p.non_null)
                    if w in (8, 16):
                        res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                    vstack.append(res)
                elif k == "ALU_UN":
                    a = vstack.pop() if vstack else ZERO
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    res = mk_un(mn, aw, w)
                    st_p.flags = compute_flags(mn, aw, ZERO, w, res, st_p.non_null)
                    if w in (8, 16):
                        res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                    vstack.append(res)
                elif k in ("VM_CALL_STACK", "VM_CALL_VA"):
                    tgt = (vstack.pop() if vstack else ZERO) if k == "VM_CALL_STACK" else Const(int(ins.args[0]))
                    jf = _check_jni_const(tgt.v, lay.jni_stub_base) if isinstance(tgt, Const) else (tgt if isinstance(tgt, JniFn) else None)
                    if isinstance(tgt, Const) and tgt.v == lay.anti_tamper_va:
                        continue
                    if jf is not None and jf.name == "ExceptionCheck":
                        cid = st_p.last_call_id
                        st_p.regs["rax"] = Const(st_p.exc_known[cid]) if cid in st_p.exc_known else ONE
                        continue
                    if jf is not None and jf.name in ("PopLocalFrame", "DeleteLocalRef", "DeleteGlobalRef"):
                        st_p.regs["rax"] = ZERO
                        continue
                    return False
                elif k in ("VM_RET_STACK", "VM_RET_IMM16"):
                    return True
                elif k == "JMP":
                    nxt = ins.targets[0]
                    break
                elif k == "JCC":
                    cc = str(ins.args[0])
                    ft, tk = ins.targets
                    ev = st_p.flags.eval_cc(cc)
                    if ev is True:
                        nxt = tk
                        break
                    if ev is False:
                        nxt = ft
                        break
                    return False
            if nxt is None:
                return False
            cp, cr = nxt
        return False

    def register_entry(pc: int, r14: int, st: SymState, keep_exact: bool = False) -> int:
        nonlocal truncated
        key = (pc, r14)
        ck = st.concrete_key()
        lst = seen_entries.setdefault(key, [])
        for existing_ck, bid, _existing_st in lst:
            if existing_ck == ck:
                return bid
        cap = 12 if keep_exact else max_states_per_pc
        if len(lst) >= cap:
            _, bid, existing_st = lst[0]
            joined, changed = join_states(existing_st, st, pc)
            if changed:
                lst[0] = (joined.concrete_key(), bid, joined)
                sem_blocks[bid]["entry_state"] = joined
                sem_blocks[bid]["stmts"] = []
                sem_blocks[bid]["succs"] = []
                if bid not in worklist:
                    worklist.append(bid)
            return bid
        if len(sem_blocks) >= max_sem_blocks:
            truncated = True
            return -1
        bid = len(sem_blocks)
        st_copy = st.copy()
        sem_blocks.append({
            "id": bid, "pc": hex(pc), "r14": hex(r14),
            "entry_state": st_copy, "stmts": [], "succs": [], "preds": [],
        })
        lst.append((ck, bid, st_copy))
        worklist.append(bid)
        return bid

    def _record_handle(h: Handle) -> None:
        if h.kind == "class":
            class_refs.add(h.label)
        elif h.kind in ("method", "smethod"):
            method_refs.add(h.label)
        elif h.kind in ("field", "sfield"):
            field_refs.add(h.label)

    def _exec_call(st: SymState, tgt: Expr, stmts: list[str]) -> None:
        nonlocal call_seq
        if isinstance(tgt, Const):
            jf = _check_jni_const(tgt.v, lay.jni_stub_base)
            if jf is not None:
                tgt = jf
        rcx = st.regs.get("rcx", ZERO)
        rdx = st.regs.get("rdx", ZERO)
        r8 = st.regs.get("r8", ZERO)
        r9 = st.regs.get("r9", ZERO)

        if isinstance(tgt, Const) and tgt.v == lay.anti_tamper_va:
            stmts.append("ANTI_TAMPER_TRAP()")
            return
        if isinstance(tgt, Const) and tgt.v == lay.memcpy_helper_va:
            if isinstance(r8, Const):
                n = r8.v
                raw = mem.read_const_bytes(rdx.v, n) if isinstance(rdx, Const) else (st.local.read_bytes_concrete(rdx.off, n) if isinstance(rdx, StackPtr) else None)
                if raw is not None and isinstance(rcx, StackPtr):
                    for bi, bv in enumerate(raw):
                        st.local.bytes_[rcx.off + bi] = bv
                        for k in [k for k in st.local.syms if _overlap(k[0], k[1], rcx.off + bi, 1)]:
                            del st.local.syms[k]
                    st.regs["rax"] = rcx
                    return
            stmts.append(f"memcpy({rcx}, {rdx}, {r8})")
            st.regs["rax"] = rcx
            return
        if isinstance(tgt, Const) and hex(tgt.v) in mem.rh:
            hhex = hex(tgt.v)
            info = mem.rh[hhex]
            helpers_used.add(hhex)
            h = _helper_handle(info)
            if h is not None:
                _record_handle(h)
                call_seq += 1
                st.last_call_id = call_seq
                st.regs["rax"] = h
                stmts.append(f"r{call_seq} = HELPER::{info['kind']} -> {h}")
                return
        if isinstance(tgt, Const) and tgt.v in mem.method_by_va:
            call_seq += 1
            st.last_call_id = call_seq
            msig = mem.method_by_va[tgt.v]
            method_refs.add(msig)
            stmts.append(f"r{call_seq} = JAVA_NATIVE::{msig}({rcx}, {rdx}, {r8}, {r9})")
            st.regs["rax"] = Sym(f"ret_{call_seq}")
            return
        if isinstance(tgt, Const) and tgt.v in mem.crt_exports:
            cname = mem.crt_exports[tgt.v]
            if cname.endswith("!memset") and isinstance(rcx, StackPtr) and isinstance(rdx, Const) and isinstance(r8, Const) and r8.v <= 4096:
                b = rdx.v & 0xFF
                for bi in range(r8.v):
                    st.local.bytes_[rcx.off + bi] = b
                st.regs["rax"] = rcx
                return
            if cname.endswith(("!memcpy", "!memmove")) and isinstance(r8, Const) and r8.v <= 4096:
                raw = mem.read_const_bytes(rdx.v, r8.v) if isinstance(rdx, Const) else (st.local.read_bytes_concrete(rdx.off, r8.v) if isinstance(rdx, StackPtr) else None)
                if raw is not None and isinstance(rcx, StackPtr):
                    for bi, bv in enumerate(raw):
                        st.local.bytes_[rcx.off + bi] = bv
                    st.regs["rax"] = rcx
                    return
            call_seq += 1
            st.last_call_id = call_seq
            stmts.append(f"r{call_seq} = CRT::{cname}({rcx}, {rdx}, {r8}, {r9})")
            st.regs["rax"] = Sym(f"ret_{call_seq}")
            return
        if isinstance(tgt, JniFn):
            jn = tgt.name
            jni_calls[jn] += 1
            if jn == "ExceptionCheck":
                cid = st.last_call_id
                st.regs["rax"] = Const(st.exc_known[cid]) if cid in st.exc_known else Sym(f"exc_{cid}")
                return
            call_seq += 1
            st.last_call_id = call_seq
            if jn in ("PushLocalFrame", "PopLocalFrame", "NewGlobalRef"):
                stmts.append(f"r{call_seq} = JNI::{jn}({rdx})")
                st.regs["rax"] = ZERO if jn == "PushLocalFrame" else rdx
                return
            if jn in ("DeleteLocalRef", "DeleteGlobalRef"):
                stmts.append(f"JNI::{jn}({rdx})")
                return
            if jn == "FindClass":
                s = _read_mutf8_expr(mem, st.local, rdx)
                if s is not None:
                    class_refs.add(s)
                    st.regs["rax"] = Handle("class", s)
                    stmts.append(f'r{call_seq} = JNI::FindClass("{s}")')
                    return
                stmts.append(f"r{call_seq} = JNI::FindClass({rdx})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn == "NewStringUTF":
                s = _read_mutf8_expr(mem, st.local, rdx)
                if s is not None:
                    strings_found.append(s)
                    st.regs["rax"] = Handle("jstr", repr(s))
                    stmts.append(f"r{call_seq} = JNI::NewStringUTF({s!r})")
                    return
                stmts.append(f"r{call_seq} = JNI::NewStringUTF({rdx})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn == "NewString":
                s = _read_utf16_expr(mem, st.local, rdx, r8)
                if s is not None:
                    strings_found.append(s)
                    st.regs["rax"] = Handle("jstr", repr(s))
                    stmts.append(f"r{call_seq} = JNI::NewString({s!r})")
                    return
                stmts.append(f"r{call_seq} = JNI::NewString({rdx}, {r8})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn in ("GetMethodID", "GetStaticMethodID", "GetFieldID", "GetStaticFieldID"):
                nm = _read_mutf8_expr(mem, st.local, r8)
                sg = _read_mutf8_expr(mem, st.local, r9)
                if nm is not None and sg is not None:
                    own = rdx.label if isinstance(rdx, Handle) and rdx.kind == "class" else str(rdx)
                    kind = "smethod" if jn == "GetStaticMethodID" else ("method" if jn == "GetMethodID" else ("sfield" if jn == "GetStaticFieldID" else "field"))
                    lbl = f"{own}.{nm}{sg}" if "Method" in jn else f"{own}.{nm}:{sg}"
                    h = Handle(kind, lbl)
                    _record_handle(h)
                    st.regs["rax"] = h
                    stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {nm!r}, {sg!r})")
                    return
                stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8}, {r9})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn == "ThrowNew":
                msg = _read_mutf8_expr(mem, st.local, r8)
                if msg is not None:
                    strings_found.append(msg)
                    stmts.append(f"JNI::ThrowNew({rdx}, {msg!r})")
                else:
                    stmts.append(f"JNI::ThrowNew({rdx}, {r8})")
                st.regs["rax"] = ZERO
                st.exc_known[call_seq] = 1
                return
            if jn == "Throw":
                stmts.append(f"JNI::Throw({rdx})")
                st.regs["rax"] = ZERO
                st.exc_known[call_seq] = 1
                return
            if jn.startswith("CallNonvirtual") and "Method" in jn and not jn.endswith(("V", "A")):
                extra_s = ""
                if isinstance(r9, Handle) and "." in r9.label and "(" in r9.label:
                    msig = r9.label[r9.label.index("("):]
                    va = _extract_varargs(st, msig, 4)
                    extra_s = ", " + ", ".join(str(x) for x in va) if va else ""
                stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8}, {r9}{extra_s})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn.startswith(("CallStatic", "Call")) and "Method" in jn and not jn.endswith(("V", "A")):
                extra_s = ""
                if isinstance(r8, Handle) and "." in r8.label and "(" in r8.label:
                    msig = r8.label[r8.label.index("("):]
                    va = _extract_varargs(st, msig, 3)
                    extra_s = ", " + ", ".join(str(x) for x in va) if va else ""
                stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8}{extra_s})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn.startswith(("CallStatic", "CallNonvirtual", "Call")) and jn.endswith("MethodA"):
                stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8}, jval={r9})")
                st.regs["rax"] = Sym(f"ret_{call_seq}")
                return
            if jn.startswith(("GetStatic", "SetStatic")) and "Field" in jn:
                if jn.startswith("GetStatic"):
                    stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8})")
                    st.regs["rax"] = Sym(f"ret_{call_seq}")
                else:
                    is_fp = isinstance(r8, Handle) and r8.label.endswith((":F", ":D"))
                    val = st.xmms.get("xmm3_lo", r9) if is_fp else r9
                    stmts.append(f"JNI::{jn}({rdx}, {r8}, {val})")
                return
            if jn.startswith(("Get", "Set")) and "Field" in jn:
                if jn.startswith("Get"):
                    stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8})")
                    st.regs["rax"] = Sym(f"ret_{call_seq}")
                else:
                    is_fp = isinstance(r8, Handle) and r8.label.endswith((":F", ":D"))
                    val = st.xmms.get("xmm3_lo", r9) if is_fp else r9
                    stmts.append(f"JNI::{jn}({rdx}, {r8}, {val})")
                return
            stmts.append(f"r{call_seq} = JNI::{jn}({rdx}, {r8}, {r9})")
            st.regs["rax"] = Sym(f"ret_{call_seq}")
            return
        call_seq += 1
        st.last_call_id = call_seq
        stmts.append(f"r{call_seq} = CALL {tgt}({rcx}, {rdx}, {r8}, {r9})")
        st.regs["rax"] = Sym(f"ret_{call_seq}")

    def _exec_mem_store(st: SymState, addr: Expr, sz: int, val: Expr, stmts: list[str]) -> None:
        if isinstance(addr, StackPtr):
            st.local.write(addr.off, sz, val)
            return
        if isinstance(addr, Const) and lay.data_base <= addr.v < lay.data_base + lay.data_size and sz == 8:
            st.globals_written[addr.v] = val
            lbl = mem.cache_slot_labels.get(addr.v, f"{addr.v:#x}")
            stmts.append(f"global[{lbl}] = {_expr_str(val)}")
            return
        stmts.append(f"mem{sz * 8}[{_expr_str(addr)}] = {_expr_str(val)}")

    register_entry(r13_0, r14_0, init_state)
    while worklist:
        if time.perf_counter() - t0 > max_wall_sec:
            truncated = True
            errors.append("wall_timeout")
            break
        bid = worklist.popleft()
        blk = sem_blocks[bid]
        st = blk["entry_state"].copy()  # type: ignore[union-attr]
        cur_pc = int(str(blk["pc"]), 16)
        cur_r14 = int(str(blk["r14"]), 16)
        stmts: list[str] = []
        succs: list[tuple[str, int]] = []
        path_visits: dict[tuple[int, int], int] = collections.Counter()
        steps = 0

        while steps < max_thread_steps:
            steps += 1
            path_visits[(cur_pc, cur_r14)] += 1
            if path_visits[(cur_pc, cur_r14)] > max_pc_loops:
                stmts.append(f"// LOOP_CUTOFF @ {cur_pc:#x}")
                truncated = True
                break
            try:
                insns = get_vm_block(cur_pc, cur_r14)
            except Exception as exc:
                errors.append(f"decode@{cur_pc:#x}: {exc}")
                stmts.append(f"// DECODE_ERR @ {cur_pc:#x}: {exc}")
                break

            vstack: list[Expr] = []

            def pop1() -> Expr:
                return vstack.pop() if vstack else Sym("stk_underflow")

            next_hop: Optional[tuple[int, int]] = None
            done_block = False

            for ins in insns:
                k = ins.kind
                if k in ("NOP", "RESEED_R14"):
                    continue
                if k == "PUSH_REG64":
                    vstack.append(st.read_reg(str(ins.args[0]), 64))
                elif k == "PUSH_REG32":
                    vstack.append(st.read_reg(str(ins.args[0]), 32))
                elif k == "PUSH_REG16":
                    vstack.append(st.read_reg(str(ins.args[0]), 16))
                elif k == "PUSH_REG8":
                    vstack.append(st.read_reg(str(ins.args[0]), 8))
                elif k == "PUSH_REG8_HI":
                    vstack.append(st.read_reg(str(ins.args[0]), 8, hi=True))
                elif k == "POP_REG64":
                    st.write_reg(str(ins.args[0]), pop1(), 64)
                elif k == "POP_REG32":
                    st.write_reg(str(ins.args[0]), pop1(), 32)
                elif k == "POP_REG16":
                    st.write_reg(str(ins.args[0]), pop1(), 16)
                elif k == "POP_REG8":
                    st.write_reg(str(ins.args[0]), pop1(), 8)
                elif k == "POP_REG8_HI":
                    st.write_reg(str(ins.args[0]), pop1(), 8, hi=True)
                elif k == "PUSH_XMM":
                    vstack.append(_xmm_push(st, str(ins.args[0]), int(ins.args[1])))
                elif k == "POP_XMM":
                    _xmm_pop(st, str(ins.args[0]), int(ins.args[1]), pop1())
                elif k in ("PUSH_IMM8", "PUSH_IMM16", "PUSH_IMM32", "PUSH_IMM64", "PUSH_VA"):
                    vstack.append(Const(int(ins.args[0]) & MASK64))
                elif k == "DUP":
                    vstack.append(vstack[-1] if vstack else ZERO)
                elif k == "SWAP":
                    a, b = pop1(), pop1()
                    vstack.extend([a, b])
                elif k == "DROP":
                    pop1()
                elif k == "ADD64":
                    b, a = pop1(), pop1()
                    vstack.append(mk_bin("add", a, b, 64))
                elif k == "SHL_IMM":
                    a = pop1()
                    vstack.append(mk_bin("shl", a, Const(int(ins.args[0])), 64))
                elif k == "NAND":
                    b, a = pop1(), pop1()
                    vstack.append(mk_un("not", mk_bin("and", a, b, 64), 64))
                elif k == "NOR":
                    b, a = pop1(), pop1()
                    vstack.append(mk_un("not", mk_bin("or", a, b, 64), 64))
                elif k == "CMOVNE":
                    c, d, a = pop1(), pop1(), pop1()
                    if a == d:
                        vstack.append(a)
                    elif isinstance(c, Const):
                        vstack.append(d if c.v != 0 else a)
                    else:
                        vstack.append(Ternary("cmovne", a, d, c, 64))
                elif k.startswith("LOAD"):
                    addr = pop1()
                    sz = {"8": 1, "16": 2, "32": 4, "64": 8}[k[4:6] if k[4:6] in ("16", "32", "64") else k[4:5]]
                    vstack.append(_exec_mem_load(st, addr, sz, k.endswith("S")))
                elif k.startswith("STORE"):
                    val, addr = pop1(), pop1()
                    _exec_mem_store(st, addr, {"8": 1, "16": 2, "32": 4, "64": 8}[k[5:]], val, stmts)
                elif k == "SETCC":
                    vstack.append(_flag_to_expr(st.flags, str(ins.args[0])))
                elif k == "BSWAP_OP":
                    a = pop1()
                    opm = {0: "bswap32", 1: "bswap64", 2: "sext8", 3: "sext16", 4: "sext32", 5: "cdq", 6: "cqo"}.get(int(ins.args[0]), "cwd")
                    vstack.append(mk_un(opm, a, 64))
                elif k == "IMUL_OP":
                    b, a = pop1(), pop1()
                    sub = int(ins.args[0])
                    w = 16 if sub == 2 else (32 if sub == 4 else 64)
                    r = mk_bin("imul", a, b, w)
                    st.flags = compute_flags("imul", a, b, w, r, st.non_null)
                    vstack.append(r if w >= 32 else mk_bin("or", mk_bin("and", a, Const(MASK64 ^ 0xFFFF), 64), r, 64))
                elif k == "ALU_BIN":
                    b, a = pop1(), pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    bw = mk_un(f"zext{w}", b, 64) if w < 64 else b
                    if mn in ("cmp", "test"):
                        st.flags = compute_flags(mn, aw, bw, w, non_null=st.non_null)
                    else:
                        res = mk_bin(mn, aw, bw, w)
                        st.flags = compute_flags(mn, aw, bw, w, res, st.non_null)
                        if w in (8, 16):
                            res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                        vstack.append(res)
                elif k == "ALU_CMP":
                    b, a = pop1(), pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    bw = mk_un("zext8", b, 64)
                    res = mk_bin(mn, aw, bw, w)
                    st.flags = compute_flags(mn, aw, bw, w, res, st.non_null)
                    if w in (8, 16):
                        res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                    vstack.append(res)
                elif k == "ALU_UN":
                    a = pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    res = mk_un(mn, aw, w)
                    st.flags = compute_flags(mn, aw, ZERO, w, res, st.non_null)
                    if w in (8, 16):
                        res = mk_bin("or", mk_bin("and", a, Const(MASK64 ^ WIDTH_MASK[w]), 64), res, 64)
                    vstack.append(res)
                elif k == "ALU_SHIFT_1":
                    b, a = pop1(), pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    aw = mk_un(f"zext{w}", a, 64) if w < 64 else a
                    st.flags = compute_flags(mn, aw, b, w)
                    if mn != "bt":
                        if isinstance(a, Const) and isinstance(b, Const):
                            bit = 1 << (b.v % w)
                            xv = a.v & WIDTH_MASK[w]
                            nv = (xv | bit) if mn == "bts" else ((xv & ~bit) if mn == "btr" else (xv ^ bit))
                            res_e: Expr = Const(nv)
                        else:
                            res_e = Bin(mn, aw, b, w)
                        vstack.append(res_e)
                elif k == "ALU_SHIFT_2":
                    b, a = pop1(), pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    bw = mk_un(f"zext{w}", b, 64) if w < 64 else b
                    res = mk_bin(mn, a, bw, w) if mn != "popcnt" else mk_un("popcnt", bw, w)
                    st.flags = compute_flags(mn, a, bw, w, res)
                    vstack.append(res)
                elif k == "ALU_3ARG":
                    c, b, a = pop1(), pop1(), pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    if isinstance(a, Const) and isinstance(b, Const) and isinstance(c, Const):
                        sh = c.v & (63 if w == 64 else 31)
                        if sh == 0:
                            r_v = a.v & WIDTH_MASK[w]
                        elif mn == "shld":
                            r_v = (((a.v & WIDTH_MASK[w]) << sh) | ((b.v & WIDTH_MASK[w]) >> (w - sh))) & WIDTH_MASK[w]
                        else:
                            r_v = (((a.v & WIDTH_MASK[w]) >> sh) | ((b.v & WIDTH_MASK[w]) << (w - sh))) & WIDTH_MASK[w]
                        vstack.append(Const(r_v))
                    else:
                        vstack.append(Ternary(mn, a, b, c, w))
                elif k == "DIV_MOD":
                    d = pop1()
                    desc = str(ins.args[2])
                    mn = desc.split()[0]
                    w = _width_from_mn(desc)
                    ax = st.read_reg("rax", 64)
                    dx = st.read_reg("rdx", 64)
                    if isinstance(d, Const) and isinstance(ax, Const) and (w == 8 or isinstance(dx, Const)) and (mn in ("mul", "imul") or (d.v & WIDTH_MASK[w]) != 0):
                        m = WIDTH_MASK[w]
                        dv, av = d.v & m, ax.v & m
                        if mn == "mul":
                            prod = av * dv
                            st.write_reg("rax", Const(prod & m), max(w, 16) if w == 8 else w)
                            if w > 8:
                                st.write_reg("rdx", Const((prod >> w) & m), w)
                        elif mn == "imul":
                            prod = _sval(av, w) * _sval(dv, w)
                            st.write_reg("rax", Const(prod & m), max(w, 16) if w == 8 else w)
                            if w > 8:
                                st.write_reg("rdx", Const((prod >> w) & m), w)
                        elif mn == "div":
                            if w == 8:
                                q, r = divmod(ax.v & 0xFFFF, dv)
                                st.write_reg("rax", Const((q & 0xFF) | ((r & 0xFF) << 8)), 16)
                            else:
                                q, r = divmod(((dx.v & m) << w) | av, dv)
                                st.write_reg("rax", Const(q & m), w)
                                st.write_reg("rdx", Const(r & m), w)
                        elif mn == "idiv":
                            if w == 8:
                                num, sdv = _sval(ax.v, 16), _sval(dv, 8)
                                q = int(num / sdv)
                                r = num - q * sdv
                                st.write_reg("rax", Const((q & 0xFF) | ((r & 0xFF) << 8)), 16)
                            else:
                                num, sdv = _sval(((dx.v & m) << w) | av, w * 2), _sval(dv, w)
                                q = int(num / sdv)
                                r = num - q * sdv
                                st.write_reg("rax", Const(q & m), w)
                                st.write_reg("rdx", Const(r & m), w)
                    else:
                        if mn in ("mul", "imul"):
                            st.write_reg("rax", mk_bin(mn, ax, d, w), w)
                            if w > 8:
                                st.write_reg("rdx", Sym(f"{mn}_hi({ax},{d})"), w)
                        else:
                            st.write_reg("rax", Bin(f"{mn}_q", ax, d, w), w)
                            st.write_reg("rdx", Bin(f"{mn}_r", ax, d, w), w)
                    st.flags = FlagsState(sym=(mn, ax, d, w))
                elif k == "SSE_OP":
                    sub = int(ins.args[0])
                    mn = str(ins.args[1]).split()[0]
                    if sub < 12:
                        b, a = pop1(), pop1()
                        vstack.append(Bin(mn, a, b, 64))
                    elif sub < 28:
                        a = pop1()
                        vstack.append(Un(mn, a, 64))
                    else:
                        b, a = pop1(), pop1()
                        st.flags = FlagsState(sym=(mn, a, b, 64))
                elif k == "VM_CALL_STACK":
                    _exec_call(st, pop1(), stmts)
                elif k == "VM_CALL_VA":
                    _exec_call(st, Const(int(ins.args[0])), stmts)
                elif k == "VM_EXEC_THUNK":
                    _exec_call(st, Const(int(ins.args[0])), stmts)
                elif k == "VM_TAIL_JMP":
                    _exec_call(st, pop1(), stmts)
                    stmts.append("TAIL_JMP_RETURN")
                    done_block = True
                    break
                elif k == "TRAP_DECOY":
                    stmts.append("TRAP_DECOY()")
                    done_block = True
                    break
                elif k in ("VM_RET_STACK", "VM_RET_IMM16"):
                    rv = st.xmms.get("xmm0_lo", ZERO) if ret_desc in ("F", "D") else st.regs.get("rax", ZERO)
                    if ret_desc == "V":
                        stmts.append("RETURN")
                        ret_exprs.append("V")
                    else:
                        rs = _expr_str(rv)
                        stmts.append(f"RETURN {rs}")
                        ret_exprs.append(rs)
                    done_block = True
                    break
                elif k == "JMP":
                    next_hop = ins.targets[0]
                    break
                elif k == "JCC":
                    cc = str(ins.args[0])
                    ft, tk = ins.targets
                    ev = st.flags.eval_cc(cc)
                    if ev is True:
                        next_hop = tk
                        break
                    if ev is False:
                        next_hop = ft
                        break
                    cond = _flag_to_expr(st.flags, cc)
                    exc_hit = _is_exc_sym(cond)
                    if exc_hit is not None:
                        exc_sym, exc_is_tk = exc_hit
                        exc_cid = int(exc_sym.name[4:]) if exc_sym.name[4:].isdigit() else -1
                        exc_tgt = tk if exc_is_tk else ft
                        norm_tgt = ft if exc_is_tk else tk
                        exc_st = subst_state(st, exc_sym, ONE)
                        if exc_cid >= 0:
                            exc_st.exc_known[exc_cid] = 1
                        if _probe_exc_is_trivial(exc_tgt[0], exc_tgt[1], exc_st):
                            st = subst_state(st, exc_sym, ZERO)
                            if exc_cid >= 0:
                                st.exc_known[exc_cid] = 0
                            next_hop = norm_tgt
                            break
                        norm_st = subst_state(st, exc_sym, ZERO)
                        if exc_cid >= 0:
                            norm_st.exc_known[exc_cid] = 0
                        tk_st = exc_st if exc_is_tk else norm_st
                        ft_st = norm_st if exc_is_tk else exc_st
                        ft_bid = register_entry(ft[0], ft[1], ft_st)
                        tk_bid = register_entry(tk[0], tk[1], tk_st)
                        stmts.append(f"IF {_expr_str(cond)} GOTO B{tk_bid} ELSE B{ft_bid}")
                        if tk_bid >= 0:
                            succs.append(("true", tk_bid))
                        if ft_bid >= 0:
                            succs.append(("false", ft_bid))
                        done_block = True
                        break
                    cmov = _find_innermost_cmovne(cond)
                    if cmov is not None:
                        ct = subst_expr(cond, cmov, cmov.b, mem)
                        cf = subst_expr(cond, cmov, cmov.a, mem)
                        if ct != cond and cf != cond:
                            st_t = subst_state(st, cmov, cmov.b, mem)
                            st_f = subst_state(st, cmov, cmov.a, mem)
                            tk_bid = register_entry(ins.pc, ins.r14_in, st_t, keep_exact=True)
                            ft_bid = register_entry(ins.pc, ins.r14_in, st_f, keep_exact=True)
                            stmts.append(f"IF {_expr_str(cmov.c)} GOTO B{tk_bid} ELSE B{ft_bid}")
                            if tk_bid >= 0:
                                succs.append(("true", tk_bid))
                            if ft_bid >= 0:
                                succs.append(("false", ft_bid))
                            done_block = True
                            break
                    mflag = _find_innermost_mem_flag(cond)
                    if mflag is not None:
                        ct = subst_expr(cond, mflag, ONE, mem)
                        cf = subst_expr(cond, mflag, ZERO, mem)
                        if ct != cond and cf != cond:
                            st_t = subst_state(st, mflag, ONE, mem)
                            st_f = subst_state(st, mflag, ZERO, mem)
                            tk_bid = register_entry(ins.pc, ins.r14_in, st_t, keep_exact=True)
                            ft_bid = register_entry(ins.pc, ins.r14_in, st_f, keep_exact=True)
                            stmts.append(f"IF {_expr_str(mflag)} GOTO B{tk_bid} ELSE B{ft_bid}")
                            if tk_bid >= 0:
                                succs.append(("true", tk_bid))
                            if ft_bid >= 0:
                                succs.append(("false", ft_bid))
                            done_block = True
                            break
                    tk_st, ft_st = st, st
                    if isinstance(cond, FlagCond) and ((cond.op == "test" and cond.lhs == cond.rhs) or (cond.op == "cmp" and cond.rhs == ZERO)):
                        x = cond.lhs
                        while isinstance(x, Un) and x.op in ("zext8", "zext16", "zext32"):
                            x = x.a
                        if isinstance(x, Sym):
                            if cond.cc == "e":
                                tk_st = subst_state(st, x, ZERO)
                                ft_st = st.copy()
                                ft_st.non_null = st.non_null | {x}
                            elif cond.cc == "ne":
                                tk_st = st.copy()
                                tk_st.non_null = st.non_null | {x}
                                ft_st = subst_state(st, x, ZERO)
                    ft_bid = register_entry(ft[0], ft[1], ft_st)
                    tk_bid = register_entry(tk[0], tk[1], tk_st)
                    stmts.append(f"IF {_expr_str(cond)} GOTO B{tk_bid} ELSE B{ft_bid}")
                    if tk_bid >= 0:
                        succs.append(("true", tk_bid))
                    if ft_bid >= 0:
                        succs.append(("false", ft_bid))
                    done_block = True
                    break

            if done_block or next_hop is None:
                break
            cur_pc, cur_r14 = next_hop
            if (cur_pc, cur_r14) in seen_entries:
                ck = st.concrete_key()
                hit = next((ebid for eck, ebid, _ in seen_entries[(cur_pc, cur_r14)] if eck == ck), None)
                if hit is not None and hit != bid:
                    stmts.append(f"GOTO B{hit}")
                    succs.append(("fall", hit))
                    break

        blk["stmts"] = stmts
        blk["succs"] = succs
        for _, dst in succs:
            sem_blocks[dst]["preds"].append(bid)  # type: ignore[union-attr]

    text_lines: list[str] = []
    for b in sem_blocks:
        s_str = ", ".join(f"{lbl}:B{dst}" for lbl, dst in b["succs"])  # type: ignore[index]
        text_lines.append(f"  B{b['id']} ({b['pc']}) -> [{s_str}]:")
        for s in b["stmts"]:  # type: ignore[index]
            text_lines.append(f"    {s}")

    return {
        "sig": sig,
        "kind": binding["kind"],
        "is_static": is_static,
        "vm_index": int(binding["vm_index"]),
        "sem_blocks": len(sem_blocks),
        "total_stmts": sum(len(b["stmts"]) for b in sem_blocks),  # type: ignore[arg-type]
        "jni_calls": dict(jni_calls.most_common()),
        "helpers_used": sorted(helpers_used),
        "strings": list(dict.fromkeys(strings_found)),
        "class_refs": sorted(class_refs),
        "method_refs": sorted(method_refs),
        "field_refs": sorted(field_refs),
        "ret_exprs": list(dict.fromkeys(ret_exprs))[:10],
        "errors": errors,
        "truncated": truncated,
        "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        "ir_text": "\n".join(text_lines),
    }
