from __future__ import annotations

import collections
import json
import time
from typing import Optional

import capstone

from prismdeobf.runtime.jni import ARRAY_ELEM, parse_jvm_signature

from ..config import DEFAULT_SEKAI_LAYOUT, SekaiImageLayout
from ..stage2_devirt.vm_devirt import MASK64, VmInsn, VmSpec, decode_one_insn
from .model import (
    BOX_CLASS_TO_PRIM,
    BOX_METHODS,
    BoxVal,
    CallSiteHandle,
    ClassLit,
    ExprPoolEncoder,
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
    _CAUGHT_SYM,
    _ENV_SYM,
    _THIS_SYM,
    _encode_leaf,
    _is_expr_leaf,
    _is_known_non_null,
    _normalize_ref_masks_obj,
    compute_flags_j,
    expr_short,
    join_jstates,
    subst_expr_full,
    subst_flags_j,
    subst_jstate,
    uf,
)
from .jni_lowering import (
    JniLoweringContext,
    _encode_bsm_any,
    _encode_bsm_arg,
    _extract_global_slot_cond,
    _extract_jargs,
    _parse_member_label,
)
from .sse_eval import (
    _SSE_SUB_NAMES,
    _cached_disasm_one,
    _decode_cmpxchg_store,
    _decode_thunk_sse_bin,
    _decode_uvt_sse_cmp,
    _eval_sse_bin_const,
    _eval_sse_cmp_pred,
    _eval_sse_ucomi_const,
    _eval_sse_un_const,
    _f32_to_u32,
    _f64_to_u64,
    _find_innermost_mem_bool_idx,
    _u32_to_f32,
    _u64_to_f64,
    _unwrap_zext_all,
)

def extract_method_ir(mem: uf.StaticMemory, cs: capstone.Cs, vm: VmSpec, binding: dict[str, object]) -> dict[str, object]:
    t0 = time.perf_counter()
    lay = mem.layout
    sig = f"{binding['owner']}.{binding['name']}{binding['desc']}"
    is_static = bool(binding["is_static"])
    r13_0 = int(str(binding["r13_init"]), 16)
    r14_0 = int(str(binding["r14_init"]), 16)

    params, ret_desc = parse_jvm_signature(str(binding["desc"]))
    init_regs: dict[str, uf.Expr] = {r: uf.Sym(f"callee_{r}") for r in uf.GPR_NAMES}
    init_regs["rsp"] = uf.StackPtr(0)
    init_regs["rcx"] = _ENV_SYM
    init_regs["rdx"] = ClassLit(str(binding["owner"])) if is_static else _THIS_SYM
    init_xmms: dict[str, uf.Expr] = {}
    init_local = uf.LocalMem()
    init_slot_sizes: dict[int, int] = {}
    for pi, pdesc in enumerate(params):
        slot = 2 + pi
        aname = f"arg{pi}"
        if slot == 2:
            if pdesc in ("F", "D"):
                init_xmms["xmm2_lo"] = uf.Sym(aname)
                init_regs["r8"] = uf.Sym(aname)
            else:
                init_regs["r8"] = uf.Sym(aname)
        elif slot == 3:
            if pdesc in ("F", "D"):
                init_xmms["xmm3_lo"] = uf.Sym(aname)
                init_regs["r9"] = uf.Sym(aname)
            else:
                init_regs["r9"] = uf.Sym(aname)
        else:
            init_local.write(0x28 + (slot - 4) * 8, 8, uf.Sym(aname))
            init_slot_sizes[0x28 + (slot - 4) * 8] = 8

    init_state = JState(init_regs, init_xmms, uf.FlagsState(), init_local, {}, slot_sizes=init_slot_sizes)
    jni_ctx = JniLoweringContext(mem, cs, lay)
    callsite_specs = jni_ctx.callsite_specs
    consumed_arr_cids = jni_ctx.consumed_arr_cids
    unboxed_box_cids = jni_ctx.unboxed_box_cids
    all_indy_ret_types = jni_ctx.all_indy_ret_types
    blk_cache: dict[tuple[int, int], list[VmInsn]] = {}
    rff_cache: dict[tuple[int, int], bool] = {}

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

    def reads_flags_first(pc: int, r14: int) -> bool:
        key = (pc, r14)
        if key in rff_cache:
            return rff_cache[key]
        res = False
        try:
            for ins in get_vm_block(pc, r14):
                k = ins.kind
                if k in ("JCC", "SETCC"):
                    res = True
                    break
                if k in ("ALU_BIN", "ALU_CMP", "ALU_UN", "ALU_SHIFT_1", "ALU_SHIFT_2", "IMUL_OP", "DIV_MOD", "VM_CALL_STACK", "VM_CALL_VA", "VM_RET_STACK", "VM_RET_IMM16"):
                    res = False
                    break
                if k == "SSE_OP" and int(ins.args[0]) >= 28:
                    res = False
                    break
        except Exception:
            res = False
        rff_cache[key] = res
        return res

    callsite_fail_slots: set[int] = set()
    used_indy_slots: list[dict[str, object]] = []

    def load_mem(st: JState, addr: uf.Expr, sz: int, signed: bool) -> uf.Expr:
        if sz == 8:
            if isinstance(addr, uf.MemLoad) and addr.w == 64 and addr.addr == _ENV_SYM:
                return uf.JniFn(0, uf.JNI_NAMES[0])
            if isinstance(addr, uf.Bin) and addr.op == "add" and isinstance(addr.b, uf.Const):
                if isinstance(addr.a, uf.MemLoad) and addr.a.w == 64 and addr.a.addr == _ENV_SYM:
                    off = addr.b.v
                    if off % 8 == 0 and 0 <= off // 8 < len(uf.JNI_NAMES):
                        return uf.JniFn(off // 8, uf.JNI_NAMES[off // 8])
        if isinstance(addr, uf.StackPtr):
            v = st.local.read(addr.off, sz, signed)
            return v if v is not None else uf.Sym(f"stack[{addr.off:+#x}:{sz}]")
        if isinstance(addr, uf.Const):
            if addr.v in st.globals_written and sz == 8:
                return st.globals_written[addr.v]
            cv = mem.read_const_int(addr.v, sz, signed)
            if cv is not None:
                if sz == 8 and cv in mem.handle_desc:
                    return mem.handle_desc[cv]
                return uf.Const(cv)
            if addr.v in callsite_specs and sz == 8:
                return CallSiteHandle(addr.v)
            if lay.data_base <= addr.v < lay.data_base + lay.data_size:
                return uf.Sym(f"global_{addr.v:#x}")
        return uf.MemLoad(addr, sz * 8, signed)

    def _exec_step_insn(st: JState, ins: VmInsn, vstack: list[uf.Expr]) -> Optional[str]:
        def pop1() -> uf.Expr:
            return vstack.pop() if vstack else uf.Sym("stk_underflow")

        k = ins.kind
        if k in ("NOP", "RESEED_R14"):
            return None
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
            vstack.append(st.xmm_push(str(ins.args[0]), int(ins.args[1])))
        elif k == "POP_XMM":
            st.xmm_pop(str(ins.args[0]), int(ins.args[1]), pop1())
        elif k in ("PUSH_IMM8", "PUSH_IMM16", "PUSH_IMM32", "PUSH_IMM64", "PUSH_VA"):
            vstack.append(uf.Const(int(ins.args[0]) & MASK64))
        elif k == "DUP":
            vstack.append(vstack[-1] if vstack else uf.ZERO)
        elif k == "SWAP":
            a, b = pop1(), pop1()
            vstack.extend([a, b])
        elif k == "DROP":
            pop1()
        elif k == "ADD64":
            b, a = pop1(), pop1()
            vstack.append(uf.mk_bin("add", a, b, 64))
        elif k == "SHL_IMM":
            a = pop1()
            vstack.append(uf.mk_bin("shl", a, uf.Const(int(ins.args[0])), 64))
        elif k == "NAND":
            b, a = pop1(), pop1()
            vstack.append(uf.mk_un("not", uf.mk_bin("and", a, b, 64), 64))
        elif k == "NOR":
            b, a = pop1(), pop1()
            vstack.append(uf.mk_un("not", uf.mk_bin("or", a, b, 64), 64))
        elif k == "CMOVNE":
            c, d, a = pop1(), pop1(), pop1()
            if a == d:
                vstack.append(a)
            elif isinstance(c, uf.Const):
                vstack.append(d if c.v != 0 else a)
            else:
                vstack.append(uf.Ternary("cmovne", a, d, c, 64))
        elif k.startswith("LOAD"):
            addr = pop1()
            sz = {"8": 1, "16": 2, "32": 4, "64": 8}[k[4:6] if k[4:6] in ("16", "32", "64") else k[4:5]]
            vstack.append(load_mem(st, addr, sz, k.endswith("S")))
        elif k == "SETCC":
            vstack.append(uf._flag_to_expr(st.flags, str(ins.args[0])))
        elif k == "BSWAP_OP":
            a = pop1()
            opm = {0: "bswap32", 1: "bswap64", 2: "sext8", 3: "sext16", 4: "sext32", 5: "cdq", 6: "cqo"}.get(int(ins.args[0]), "cwd")
            vstack.append(uf.mk_un(opm, a, 64))
        elif k == "IMUL_OP":
            b, a = pop1(), pop1()
            sub = int(ins.args[0])
            w = 16 if sub == 2 else (32 if sub == 4 else 64)
            r = uf.mk_bin("imul", a, b, w)
            st.flags = compute_flags_j("imul", a, b, w, r, st.non_null)
            vstack.append(r if w >= 32 else uf.mk_bin("or", uf.mk_bin("and", a, uf.Const(MASK64 ^ 0xFFFF), 64), r, 64))
        elif k == "ALU_BIN":
            b, a = pop1(), pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            aw = uf.mk_un(f"zext{w}", a, 64) if w < 64 else a
            bw = uf.mk_un(f"zext{w}", b, 64) if w < 64 else b
            if mn in ("cmp", "test"):
                st.flags = compute_flags_j(mn, aw, bw, w, non_null=st.non_null)
            else:
                res = uf.mk_bin(mn, aw, bw, w)
                st.flags = compute_flags_j(mn, aw, bw, w, res, st.non_null)
                if w in (8, 16):
                    res = uf.mk_bin("or", uf.mk_bin("and", a, uf.Const(MASK64 ^ uf.WIDTH_MASK[w]), 64), res, 64)
                vstack.append(res)
        elif k == "ALU_CMP":
            b, a = pop1(), pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            aw = uf.mk_un(f"zext{w}", a, 64) if w < 64 else a
            bw = uf.mk_un("zext8", b, 64)
            res = uf.mk_bin(mn, aw, bw, w)
            st.flags = compute_flags_j(mn, aw, bw, w, res, st.non_null)
            if w in (8, 16):
                res = uf.mk_bin("or", uf.mk_bin("and", a, uf.Const(MASK64 ^ uf.WIDTH_MASK[w]), 64), res, 64)
            vstack.append(res)
        elif k == "ALU_UN":
            a = pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            aw = uf.mk_un(f"zext{w}", a, 64) if w < 64 else a
            res = uf.mk_un(mn, aw, w)
            st.flags = compute_flags_j(mn, aw, uf.ZERO, w, res, st.non_null)
            if w in (8, 16):
                res = uf.mk_bin("or", uf.mk_bin("and", a, uf.Const(MASK64 ^ uf.WIDTH_MASK[w]), 64), res, 64)
            vstack.append(res)
        elif k == "ALU_SHIFT_1":
            b, a = pop1(), pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            aw = uf.mk_un(f"zext{w}", a, 64) if w < 64 else a
            st.flags = compute_flags_j(mn, aw, b, w, non_null=st.non_null)
            if mn != "bt":
                if isinstance(a, uf.Const) and isinstance(b, uf.Const):
                    bit = 1 << (b.v % w)
                    xv = a.v & uf.WIDTH_MASK[w]
                    nv = (xv | bit) if mn == "bts" else ((xv & ~bit) if mn == "btr" else (xv ^ bit))
                    vstack.append(uf.Const(nv))
                else:
                    vstack.append(uf.Bin(mn, aw, b, w))
        elif k == "ALU_SHIFT_2":
            b, a = pop1(), pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            bw = uf.mk_un(f"zext{w}", b, 64) if w < 64 else b
            res = uf.mk_bin(mn, a, bw, w) if mn != "popcnt" else uf.mk_un("popcnt", bw, w)
            st.flags = compute_flags_j(mn, a, bw, w, res, st.non_null)
            vstack.append(res)
        elif k == "ALU_3ARG":
            c, b, a = pop1(), pop1(), pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            if isinstance(a, uf.Const) and isinstance(b, uf.Const) and isinstance(c, uf.Const):
                sh = c.v & (63 if w == 64 else 31)
                if sh == 0:
                    r_v = a.v & uf.WIDTH_MASK[w]
                elif mn == "shld":
                    r_v = (((a.v & uf.WIDTH_MASK[w]) << sh) | ((b.v & uf.WIDTH_MASK[w]) >> (w - sh))) & uf.WIDTH_MASK[w]
                else:
                    r_v = (((a.v & uf.WIDTH_MASK[w]) >> sh) | ((b.v & uf.WIDTH_MASK[w]) << (w - sh))) & uf.WIDTH_MASK[w]
                vstack.append(uf.Const(r_v))
            else:
                vstack.append(uf.Ternary(mn, a, b, c, w))
        elif k == "DIV_MOD":
            d = pop1()
            desc = str(ins.args[2])
            mn = desc.split()[0]
            w = uf._width_from_mn(desc)
            ax = st.read_reg("rax", 64)
            dx = st.read_reg("rdx", 64)
            if isinstance(d, uf.Const) and isinstance(ax, uf.Const) and (w == 8 or isinstance(dx, uf.Const)) and (mn in ("mul", "imul") or (d.v & uf.WIDTH_MASK[w]) != 0):
                m = uf.WIDTH_MASK[w]
                dv, av = d.v & m, ax.v & m
                if mn == "mul":
                    prod = av * dv
                    st.write_reg("rax", uf.Const(prod & m), max(w, 16) if w == 8 else w)
                    if w > 8:
                        st.write_reg("rdx", uf.Const((prod >> w) & m), w)
                elif mn == "imul":
                    prod = uf._sval(av, w) * uf._sval(dv, w)
                    st.write_reg("rax", uf.Const(prod & m), max(w, 16) if w == 8 else w)
                    if w > 8:
                        st.write_reg("rdx", uf.Const((prod >> w) & m), w)
                elif mn == "div":
                    if w == 8:
                        q, r = divmod(ax.v & 0xFFFF, dv)
                        st.write_reg("rax", uf.Const((q & 0xFF) | ((r & 0xFF) << 8)), 16)
                    else:
                        q, r = divmod(((dx.v & m) << w) | av, dv)
                        st.write_reg("rax", uf.Const(q & m), w)
                        st.write_reg("rdx", uf.Const(r & m), w)
                else:
                    if w == 8:
                        num, sdv = uf._sval(ax.v, 16), uf._sval(dv, 8)
                        q = int(num / sdv)
                        r = num - q * sdv
                        st.write_reg("rax", uf.Const((q & 0xFF) | ((r & 0xFF) << 8)), 16)
                    else:
                        num, sdv = uf._sval(((dx.v & m) << w) | av, w * 2), uf._sval(dv, w)
                        q = int(num / sdv)
                        r = num - q * sdv
                        st.write_reg("rax", uf.Const(q & m), w)
                        st.write_reg("rdx", uf.Const(r & m), w)
            else:
                if mn in ("mul", "imul"):
                    st.write_reg("rax", uf.mk_bin(mn, ax, d, w), w)
                    if w > 8:
                        st.write_reg("rdx", uf.Sym(f"{mn}_hi({ax},{d})"), w)
                else:
                    st.write_reg("rax", uf.Bin(f"{mn}_q", ax, d, w), w)
                    st.write_reg("rdx", uf.Bin(f"{mn}_r", ax, d, w), w)
            st.flags = uf.FlagsState(sym=(mn, ax, d, w))
        elif k == "SSE_OP":
            sub = int(ins.args[0])
            spec_pair = _SSE_SUB_NAMES.get(sub)
            mn = spec_pair[0] if spec_pair is not None else str(ins.args[1]).split()[0]
            sw = spec_pair[1] if spec_pair is not None else (32 if mn.endswith("ss") else 64)
            if sub < 12:
                b, a = pop1(), pop1()
                if isinstance(a, uf.Const) and isinstance(b, uf.Const):
                    cv = _eval_sse_bin_const(mn, a.v, b.v)
                    if cv is not None:
                        vstack.append(uf.Const(cv))
                        return None
                vstack.append(uf.Bin(mn, a, b, sw))
            elif sub < 28:
                a = pop1()
                if isinstance(a, uf.Const):
                    cv = _eval_sse_un_const(mn, a.v)
                    if cv is not None:
                        vstack.append(uf.Const(cv))
                        return None
                vstack.append(uf.Un(mn, a, sw))
            else:
                b, a = pop1(), pop1()
                if isinstance(a, uf.Const) and isinstance(b, uf.Const):
                    st.flags = _eval_sse_ucomi_const(mn, a.v, b.v)
                else:
                    st.flags = uf.FlagsState(sym=(mn, a, b, sw))
        else:
            return k
        return None

    def _resolve_exc_entry(pc: int, r14: int, st_in: JState) -> Optional[tuple[int, int, JState]]:
        st_p = st_in.copy()
        cp, cr = pc, r14
        for _ in range(450):
            try:
                insns = get_vm_block(cp, cr)
            except Exception:
                return (cp, cr, st_p)
            st_block_start = st_p.copy()
            vstack: list[uf.Expr] = []
            nxt: Optional[tuple[int, int]] = None
            for ins in insns:
                rem = _exec_step_insn(st_p, ins, vstack)
                if rem is None:
                    continue
                if rem.startswith("STORE"):
                    val = vstack.pop() if vstack else uf.ZERO
                    addr = vstack.pop() if vstack else uf.ZERO
                    sz = {"8": 1, "16": 2, "32": 4, "64": 8}[rem[5:]]
                    if isinstance(addr, uf.StackPtr):
                        st_p.local_write(addr.off, sz, val)
                elif rem == "VM_EXEC_THUNK":
                    if jni_ctx.exec_vm_thunk(st_p, int(ins.args[0]), []):
                        continue
                    return (cp, cr, st_block_start)
                elif rem in ("VM_CALL_STACK", "VM_CALL_VA"):
                    tgt = (vstack.pop() if vstack else uf.ZERO) if rem == "VM_CALL_STACK" else uf.Const(int(ins.args[0]))
                    if isinstance(tgt, uf.Const) and lay.anti_tamper_va and tgt.v == lay.anti_tamper_va:
                        continue
                    jf = uf._check_jni_const(tgt.v, lay.jni_stub_base) if isinstance(tgt, uf.Const) else (tgt if isinstance(tgt, uf.JniFn) else None)
                    if jf is not None and jf.name == "ExceptionCheck":
                        cid = st_p.last_call_id
                        st_p.regs["rax"] = uf.Const(st_p.exc_known.get(cid, 1))
                        continue
                    if jf is not None and jf.name in ("PopLocalFrame", "DeleteLocalRef", "DeleteGlobalRef", "PushLocalFrame", "EnsureLocalCapacity"):
                        st_p.regs["rax"] = uf.ZERO
                        continue
                    return (cp, cr, st_block_start)
                elif rem in ("VM_RET_STACK", "VM_RET_IMM16"):
                    return None
                elif rem == "JMP":
                    nxt = ins.targets[0]
                    break
                elif rem == "JCC":
                    cc = str(ins.args[0])
                    ft, tk = ins.targets
                    ev = st_p.flags.eval_cc(cc)
                    if ev is True:
                        nxt = tk
                        break
                    if ev is False:
                        nxt = ft
                        break
                    return (cp, cr, st_block_start)
            if nxt is None:
                return (cp, cr, st_block_start)
            cp, cr = nxt
        return (cp, cr, st_p)

    def _probe_callsite_init(init_pc: int, init_r14: int, slot_va: int, st_in: JState) -> Optional[dict[str, object]]:
        st_p = subst_jstate(st_in, uf.Sym(f"global_{slot_va:#x}"), uf.ZERO, mem)
        cp, cr = init_pc, init_r14
        pending_cs: Optional[dict[str, object]] = None
        for _step in range(1500):
            try:
                insns = get_vm_block(cp, cr)
            except Exception:
                return None
            vstack: list[uf.Expr] = []
            nxt: Optional[tuple[int, int]] = None
            for ins in insns:
                rem = _exec_step_insn(st_p, ins, vstack)
                if rem is None:
                    continue
                if rem.startswith("STORE"):
                    val = vstack.pop() if vstack else uf.ZERO
                    addr = vstack.pop() if vstack else uf.ZERO
                    sz = {"8": 1, "16": 2, "32": 4, "64": 8}[rem[5:]]
                    if isinstance(addr, uf.StackPtr):
                        st_p.local_write(addr.off, sz, val)
                    elif isinstance(addr, uf.Const) and addr.v == slot_va and sz == 8 and pending_cs is not None:
                        return pending_cs
                elif rem in ("VM_CALL_STACK", "VM_CALL_VA", "VM_EXEC_THUNK"):
                    tgt = (vstack.pop() if vstack else uf.ZERO) if rem == "VM_CALL_STACK" else uf.Const(int(ins.args[0]))
                    if isinstance(tgt, uf.Const) and lay.anti_tamper_va and tgt.v == lay.anti_tamper_va:
                        continue
                    if isinstance(tgt, uf.Const) and (
                        (lay.memcpy_helper_va and tgt.v == lay.memcpy_helper_va)
                        or mem.crt_exports.get(tgt.v, "").lower().endswith("!memcpy")
                    ):
                        rcx, rdx, r8 = st_p.regs.get("rcx", uf.ZERO), st_p.regs.get("rdx", uf.ZERO), st_p.regs.get("r8", uf.ZERO)
                        if isinstance(r8, uf.Const) and isinstance(rcx, uf.StackPtr):
                            raw = mem.read_const_bytes(rdx.v, r8.v) if isinstance(rdx, uf.Const) else (st_p.local.read_bytes_concrete(rdx.off, r8.v) if isinstance(rdx, uf.StackPtr) else None)
                            if raw is not None:
                                for bi, bv in enumerate(raw):
                                    st_p.local.bytes_[rcx.off + bi] = bv
                                    for sk in [sk for sk in st_p.local.syms if uf._overlap(sk[0], sk[1], rcx.off + bi, 1)]:
                                        del st_p.local.syms[sk]
                                st_p.local_clear_range(rcx.off, r8.v)
                        st_p.regs["rax"] = rcx
                        continue
                    if isinstance(tgt, uf.Const):
                        cx = _decode_cmpxchg_store(cs, mem.dump, tgt.v, layout=lay, allow_any_range=(rem == "VM_EXEC_THUNK"))
                        if cx is not None:
                            cslot, _src = cx
                            if cslot == slot_va and pending_cs is not None:
                                return pending_cs
                            st_p.regs["rax"] = uf.ZERO
                            st_p.flags = uf.FlagsState(zf=1)
                            continue
                        if rem == "VM_EXEC_THUNK" and jni_ctx.exec_vm_thunk(st_p, tgt.v, []):
                            continue
                        if hex(tgt.v) in mem.rh:
                            h = uf._helper_handle(mem.rh[hex(tgt.v)])
                            st_p.regs["rax"] = h if h is not None else uf.Sym("h_unk")
                            continue
                    jf = uf._check_jni_const(tgt.v, lay.jni_stub_base) if isinstance(tgt, uf.Const) else (tgt if isinstance(tgt, uf.JniFn) else None)
                    if jf is not None:
                        jn = jf.name
                        rdx = st_p.regs.get("rdx", uf.ZERO)
                        r8 = st_p.regs.get("r8", uf.ZERO)
                        r9 = st_p.regs.get("r9", uf.ZERO)
                        if jn in ("ExceptionCheck", "PushLocalFrame", "PopLocalFrame", "DeleteLocalRef", "DeleteGlobalRef"):
                            st_p.regs["rax"] = uf.ZERO
                        elif jn in ("NewGlobalRef", "NewLocalRef"):
                            st_p.regs["rax"] = rdx
                        elif jn == "FindClass":
                            s = uf._read_mutf8_expr(mem, st_p.local, rdx)
                            st_p.regs["rax"] = uf.Handle("class", s) if s is not None else uf.Sym("cls_p")
                        elif jn == "NewString":
                            s = uf._read_utf16_expr(mem, st_p.local, rdx, r8)
                            st_p.regs["rax"] = StrLit(s) if s is not None else uf.Sym("str_p")
                        elif jn == "NewStringUTF":
                            s = uf._read_mutf8_expr(mem, st_p.local, rdx)
                            st_p.regs["rax"] = StrLit(s) if s is not None else uf.Sym("str_p")
                        elif jn == "NewObjectArray":
                            cid_p = 100000 + _step
                            cls = r8.desc if isinstance(r8, ClassLit) else (r8.label if isinstance(r8, uf.Handle) else str(r8))
                            elem = cls if cls.startswith("[") else f"L{cls};"
                            st_p.arr_elems[cid_p] = {}
                            st_p.regs["rax"] = NewArr(elem, rdx, cid_p)
                        elif jn == "SetObjectArrayElement":
                            if isinstance(rdx, NewArr) and isinstance(r8, uf.Const):
                                st_p.arr_elems.setdefault(rdx.cid, {})[r8.v] = r9
                        elif jn == "GetStaticObjectField" and isinstance(r8, uf.Handle):
                            owner_f, fname_f, fdesc_f = _parse_member_label(r8.label, False)
                            if fname_f == "TYPE" and fdesc_f == "Ljava/lang/Class;" and owner_f in _BOX_TYPE_TO_PRIM:
                                st_p.regs["rax"] = ClassLit(_BOX_TYPE_TO_PRIM[owner_f])
                            else:
                                st_p.regs["rax"] = uf.Sym("cs_tmp")
                        elif jn in ("GetMethodID", "GetStaticMethodID", "GetFieldID", "GetStaticFieldID"):
                            nm = uf._read_mutf8_expr(mem, st_p.local, r8)
                            sg = uf._read_mutf8_expr(mem, st_p.local, r9)
                            if nm is not None and sg is not None and isinstance(rdx, (uf.Handle, ClassLit)):
                                own = rdx.desc if isinstance(rdx, ClassLit) else rdx.label
                                hk = "smethod" if jn == "GetStaticMethodID" else ("method" if jn == "GetMethodID" else ("sfield" if jn == "GetStaticFieldID" else "field"))
                                sep = "" if "Method" in jn else ":"
                                st_p.regs["rax"] = uf.Handle(hk, f"{own}.{nm}{sep}{sg}")
                            else:
                                st_p.regs["rax"] = uf.Sym("mid_p")
                        elif jn.startswith(("CallStaticObjectMethod", "CallObjectMethod")) and not jn.endswith("V"):
                            if isinstance(r8, uf.Handle) and r8.kind in ("smethod", "method"):
                                owner, mname, mdesc = _parse_member_label(r8.label, True)
                                margs = JniLoweringContext.extract_jvalue_args(st_p, mdesc, r9) if jn.endswith("MethodA") else _extract_jargs(st_p, mdesc, 3)
                                if owner == "java/lang/Class" and mname == "getClassLoader":
                                    st_p.regs["rax"] = uf.Handle("classloader", "cl")
                                    continue
                                if (owner, mname, mdesc) in BOX_METHODS:
                                    prim = BOX_METHODS[(owner, mname, mdesc)]
                                    st_p.regs["rax"] = BoxVal(prim, margs[0] if margs else uf.ZERO, -(100000 + _step))
                                    continue
                                if owner == "java/lang/invoke/MethodType" and mname == "fromMethodDescriptorString":
                                    if margs and isinstance(margs[0], StrLit):
                                        st_p.regs["rax"] = MethodTypeVal(margs[0].value)
                                        continue
                                if owner == "java/lang/invoke/MethodHandles$Lookup" and mname in FIND_MH_TAGS:
                                    tag = FIND_MH_TAGS[mname]
                                    if len(margs) >= 3 and isinstance(margs[0], (uf.Handle, ClassLit)) and isinstance(margs[1], StrLit) and isinstance(margs[2], MethodTypeVal):
                                        cls_l = margs[0].desc if isinstance(margs[0], ClassLit) else margs[0].label
                                        st_p.regs["rax"] = MethodHandleVal(tag, cls_l, margs[1].value, margs[2].desc)
                                        continue
                                    if mname == "findConstructor" and len(margs) >= 2 and isinstance(margs[0], (uf.Handle, ClassLit)) and isinstance(margs[1], MethodTypeVal):
                                        cls_l = margs[0].desc if isinstance(margs[0], ClassLit) else margs[0].label
                                        st_p.regs["rax"] = MethodHandleVal(tag, cls_l, "<init>", margs[1].desc)
                                        continue
                                if owner == "java/lang/invoke/MethodHandle" and mname == "invokeWithArguments" and isinstance(rdx, MethodHandleVal):
                                    if margs and isinstance(margs[0], NewArr):
                                        elems = st_p.arr_elems.get(margs[0].cid, {})
                                        indy_name = elems[1].value if 1 in elems and isinstance(elems[1], StrLit) else ""
                                        indy_desc = elems[2].desc if 2 in elems and isinstance(elems[2], MethodTypeVal) else ""
                                        bsm_args = [_encode_bsm_any(elems[ei]) for ei in sorted(elems) if ei >= 3]
                                        pending_cs = {
                                            "slot_va": hex(slot_va),
                                            "bsmOwner": rdx.owner,
                                            "bsmName": rdx.name,
                                            "bsmDesc": rdx.desc,
                                            "name": indy_name,
                                            "desc": indy_desc,
                                            "bsmArgs": bsm_args,
                                        }
                                        st_p.regs["rax"] = CallSiteHandle(slot_va)
                                        continue
                                if mdesc.endswith((
                                    ")Ljava/lang/invoke/CallSite;",
                                    ")Ljava/lang/invoke/ConstantCallSite;",
                                    ")Ljava/lang/invoke/MutableCallSite;",
                                    ")Ljava/lang/invoke/VolatileCallSite;",
                                )):
                                    bparams, _ = parse_jvm_signature(mdesc)
                                    indy_name = margs[1].value if len(margs) > 1 and isinstance(margs[1], StrLit) else ""
                                    indy_desc = margs[2].desc if len(margs) > 2 and isinstance(margs[2], MethodTypeVal) else ""
                                    bsm_args = []
                                    for ai in range(3, min(len(bparams), len(margs))):
                                        bp = bparams[ai]
                                        ma = margs[ai]
                                        if bp == "[Ljava/lang/Object;" and isinstance(ma, NewArr):
                                            elems = st_p.arr_elems.get(ma.cid, {})
                                            for ei in sorted(elems):
                                                bsm_args.append(_encode_bsm_any(elems[ei]))
                                        else:
                                            bsm_args.append(_encode_bsm_arg(bp, ma))
                                    pending_cs = {
                                        "slot_va": hex(slot_va),
                                        "bsmOwner": owner,
                                        "bsmName": mname,
                                        "bsmDesc": mdesc,
                                        "name": indy_name,
                                        "desc": indy_desc,
                                        "bsmArgs": bsm_args,
                                    }
                                    st_p.regs["rax"] = CallSiteHandle(slot_va)
                                    continue
                            st_p.regs["rax"] = uf.Sym("cs_obj")
                        else:
                            st_p.regs["rax"] = uf.Sym("cs_tmp")
                        continue
                    return None
                elif rem in ("VM_RET_STACK", "VM_RET_IMM16"):
                    return pending_cs
                elif rem == "JMP":
                    nxt = ins.targets[0]
                    break
                elif rem == "JCC":
                    cc = str(ins.args[0])
                    ft, tk = ins.targets
                    ev = st_p.flags.eval_cc(cc)
                    if ev is True:
                        nxt = tk
                        break
                    if ev is False:
                        nxt = ft
                        break
                    cond = uf._flag_to_expr(st_p.flags, cc)
                    if isinstance(cond, uf.FlagCond) and ((cond.op == "test" and cond.lhs == cond.rhs) or (cond.op == "cmp" and cond.rhs == uf.ZERO)):
                        nxt = tk if cond.cc == "ne" else ft
                        break
                    cmov = uf._find_innermost_cmovne(cond)
                    if cmov is not None:
                        st_p = subst_jstate(st_p, cmov, cmov.a, mem)
                        nxt = ft
                        break
                    mb = _find_innermost_mem_bool_idx(cond, mem)
                    if mb is not None:
                        st_p = subst_jstate(st_p, mb[0], uf.ZERO, mem)
                        nxt = ft
                        break
                    return None
            if nxt is None:
                return pending_cs
            cp, cr = nxt
        return pending_cs

    sem_blocks: list[dict[str, object]] = []
    seen_entries: dict[tuple[int, int, bool], list[tuple[tuple, int, JState]]] = {}
    worklist: collections.deque[int] = collections.deque()
    errors: list[str] = []
    truncated = False
    jni_counts = jni_ctx.jni_counts
    unknown_jni = jni_ctx.unknown_jni
    try_catch_count = 0
    strings_seen = jni_ctx.strings_seen
    class_refs = jni_ctx.class_refs
    method_refs = jni_ctx.method_refs
    field_refs = jni_ctx.field_refs
    ret_exprs: list[dict[str, object]] = []

    max_sem_blocks = 2000
    max_thread_steps = 12000
    max_pc_loops = 2048
    max_states_per_pc = 3
    max_wall_sec = 45.0

    def register_entry(pc: int, r14: int, st: JState, keep_exact: bool = False, is_catch: bool = False) -> int:
        nonlocal truncated
        key = (pc, r14, is_catch)
        use_exact = keep_exact or ((not is_catch) and reads_flags_first(pc, r14))
        st_in = st.copy()
        st_in.is_catch = False
        if is_catch:
            st_in.flags = uf.FlagsState()
        ck = st_in.concrete_key(include_sym_flags=use_exact)
        lst = seen_entries.setdefault(key, [])
        if is_catch:
            if lst:
                _, bid, existing_st = lst[0]
                joined, changed = join_jstates(existing_st, st_in, pc)
                joined.is_catch = False
                joined.flags = uf.FlagsState()
                if changed:
                    lst[0] = (joined.concrete_key(include_sym_flags=False), bid, joined)
                    sem_blocks[bid]["entry_state"] = joined
                    sem_blocks[bid]["stmts"] = []
                    sem_blocks[bid]["succs"] = []
                    sem_blocks[bid]["exc_edges"] = []
                    sem_blocks[bid]["term"] = None
                    sem_blocks[bid]["exit_state"] = None
                    if bid not in worklist:
                        worklist.append(bid)
                return bid
        else:
            for existing_ck, bid, _est in lst:
                if existing_ck == ck:
                    return bid
            if use_exact:
                same_flag = [(i, bid, est) for i, (_eck, bid, est) in enumerate(lst) if est.flags == st_in.flags]
                if len(same_flag) >= 3:
                    i, bid, existing_st = same_flag[0]
                    joined, changed = join_jstates(existing_st, st_in, pc)
                    joined.flags = st_in.flags
                    if changed:
                        lst[i] = (joined.concrete_key(include_sym_flags=True), bid, joined)
                        sem_blocks[bid]["entry_state"] = joined
                        sem_blocks[bid]["stmts"] = []
                        sem_blocks[bid]["succs"] = []
                        sem_blocks[bid]["exc_edges"] = []
                        sem_blocks[bid]["term"] = None
                        sem_blocks[bid]["exit_state"] = None
                        if bid not in worklist:
                            worklist.append(bid)
                    return bid
            elif len(lst) >= max_states_per_pc:
                _, bid, existing_st = lst[0]
                joined, changed = join_jstates(existing_st, st_in, pc)
                if changed:
                    lst[0] = (joined.concrete_key(include_sym_flags=False), bid, joined)
                    sem_blocks[bid]["entry_state"] = joined
                    sem_blocks[bid]["stmts"] = []
                    sem_blocks[bid]["succs"] = []
                    sem_blocks[bid]["exc_edges"] = []
                    sem_blocks[bid]["term"] = None
                    sem_blocks[bid]["exit_state"] = None
                    if bid not in worklist:
                        worklist.append(bid)
                return bid
        if len(sem_blocks) >= max_sem_blocks:
            truncated = True
            return -1
        bid = len(sem_blocks)
        sem_blocks.append({
            "id": bid, "pc": hex(pc), "r14": hex(r14),
            "is_catch_handler": is_catch, "entry_state": st_in,
            "exit_state": None, "stmts": [], "exc_edges": [],
            "term": None, "succs": [], "preds": [],
        })
        lst.append((ck, bid, st_in))
        worklist.append(bid)
        return bid
    _next_id = jni_ctx.next_id
    _exec_vm_thunk = jni_ctx.exec_vm_thunk
    _exec_call_stmt = jni_ctx.exec_call_stmt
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
        stmts: list[dict[str, object]] = []
        exc_edges: list[dict[str, object]] = []
        succs: list[tuple[str, int]] = []
        term: Optional[dict[str, object]] = None
        path_visits: dict[tuple[int, int], int] = collections.Counter()
        steps = 0

        while steps < max_thread_steps:
            steps += 1
            path_visits[(cur_pc, cur_r14)] += 1
            if path_visits[(cur_pc, cur_r14)] > max_pc_loops:
                stmts.append({"op": "comment", "text": f"LOOP_CUTOFF@{cur_pc:#x}"})
                truncated = True
                break
            try:
                insns = get_vm_block(cur_pc, cur_r14)
            except Exception as exc:
                errors.append(f"decode@{cur_pc:#x}: {exc}")
                break

            vstack: list[uf.Expr] = []
            next_hop: Optional[tuple[int, int]] = None
            done_block = False

            for ins in insns:
                rem = _exec_step_insn(st, ins, vstack)
                if rem is None:
                    continue
                if rem.startswith("STORE"):
                    val = vstack.pop() if vstack else uf.ZERO
                    addr = vstack.pop() if vstack else uf.ZERO
                    sz = {"8": 1, "16": 2, "32": 4, "64": 8}[rem[5:]]
                    if isinstance(addr, uf.StackPtr):
                        st.local_write(addr.off, sz, val)
                    elif isinstance(addr, uf.Const) and lay.data_base <= addr.v < lay.data_base + lay.data_size and sz == 8:
                        st.globals_written[addr.v] = val
                        stmts.append({"op": "global_store", "slot": hex(addr.v), "val": val})
                    else:
                        stmts.append({"op": "mem_store", "w": sz * 8, "addr": addr, "val": val})
                elif rem == "VM_CALL_STACK":
                    _exec_call_stmt(st, vstack.pop() if vstack else uf.ZERO, stmts)
                elif rem == "VM_CALL_VA":
                    _exec_call_stmt(st, uf.Const(int(ins.args[0])), stmts)
                elif rem == "VM_EXEC_THUNK":
                    tva = int(ins.args[0])
                    if not _exec_vm_thunk(st, tva, stmts):
                        _exec_call_stmt(st, uf.Const(tva), stmts)
                elif rem == "VM_TAIL_JMP":
                    tgt = vstack.pop() if vstack else uf.ZERO
                    _exec_call_stmt(st, tgt, stmts)
                    if ret_desc == "V":
                        term = {"op": "return"}
                    else:
                        rv = st.xmms.get("xmm0_lo", uf.ZERO) if ret_desc in ("F", "D") else st.regs.get("rax", uf.ZERO)
                        term = {"op": "return", "val": rv}
                        ret_exprs.append(rv)  # type: ignore[arg-type]
                    done_block = True
                    break
                elif rem == "TRAP_DECOY":
                    stmts.append({"op": "comment", "text": f"TRAP_DECOY@{ins.pc:#x}"})
                    done_block = True
                    break
                elif rem in ("VM_RET_STACK", "VM_RET_IMM16"):
                    rv = st.xmms.get("xmm0_lo", uf.ZERO) if ret_desc in ("F", "D") else st.regs.get("rax", uf.ZERO)
                    if ret_desc == "V":
                        term = {"op": "return"}
                    else:
                        term = {"op": "return", "val": rv}
                        ret_exprs.append(rv)  # type: ignore[arg-type]
                    done_block = True
                    break
                elif rem == "JMP":
                    next_hop = ins.targets[0]
                    break
                elif rem == "JCC":
                    cc = str(ins.args[0])
                    ft, tk = ins.targets
                    ev = st.flags.eval_cc(cc)
                    if ev is True:
                        next_hop = tk
                        break
                    if ev is False:
                        next_hop = ft
                        break
                    cond = uf._flag_to_expr(st.flags, cc)

                    gc = _extract_global_slot_cond(cond, layout=lay)
                    if gc is not None:
                        slot_va, is_eq_zero = gc
                        init_tgt = tk if is_eq_zero else ft
                        use_tgt = ft if is_eq_zero else tk
                        if slot_va in callsite_specs:
                            st = subst_jstate(st, uf.Sym(f"global_{slot_va:#x}"), CallSiteHandle(slot_va), mem)
                            next_hop = use_tgt
                            break
                        if slot_va not in callsite_fail_slots:
                            cs_spec = _probe_callsite_init(init_tgt[0], init_tgt[1], slot_va, st)
                            if cs_spec is not None:
                                callsite_specs[slot_va] = cs_spec
                                used_indy_slots.append(cs_spec)
                                st = subst_jstate(st, uf.Sym(f"global_{slot_va:#x}"), CallSiteHandle(slot_va), mem)
                                next_hop = use_tgt
                                break
                            callsite_fail_slots.add(slot_va)

                    exc_hit = None
                    if isinstance(cond, uf.FlagCond) and ((cond.op == "test" and cond.lhs == cond.rhs) or (cond.op == "cmp" and cond.rhs == uf.ZERO)):
                        inner = cond.lhs
                        while isinstance(inner, uf.Un) and inner.op in ("zext8", "zext16", "zext32"):
                            inner = inner.a
                        if isinstance(inner, uf.Sym) and inner.name.startswith("exc_"):
                            if cond.cc == "ne":
                                exc_hit = (inner, True)
                            elif cond.cc == "e":
                                exc_hit = (inner, False)
                    if exc_hit is not None:
                        exc_sym, exc_is_tk = exc_hit
                        exc_cid = int(exc_sym.name[4:]) if exc_sym.name[4:].isdigit() else -1
                        exc_tgt = tk if exc_is_tk else ft
                        norm_tgt = ft if exc_is_tk else tk
                        exc_st = subst_jstate(st, exc_sym, uf.ONE, mem)
                        if exc_cid >= 0:
                            exc_st.exc_known[exc_cid] = 1
                        resolved = _resolve_exc_entry(exc_tgt[0], exc_tgt[1], exc_st)
                        if resolved is None:
                            st = subst_jstate(st, exc_sym, uf.ZERO, mem)
                            if exc_cid >= 0:
                                st.exc_known[exc_cid] = 0
                            next_hop = norm_tgt
                            break
                        emitted_ids = {int(s["id"]) for s in stmts if "id" in s}
                        if exc_cid in emitted_ids or (exc_cid < 0 and stmts):
                            r_pc, r_r14, r_st = resolved
                            h_bid = register_entry(r_pc, r_r14, r_st, is_catch=True)
                            if h_bid >= 0:
                                try_catch_count += 1
                                exc_edges.append({"stmt_idx": max(len(stmts) - 1, 0), "call_id": exc_cid, "handler": h_bid, "exc_state": r_st.copy()})
                        st = subst_jstate(st, exc_sym, uf.ZERO, mem)
                        if exc_cid >= 0:
                            st.exc_known[exc_cid] = 0
                        next_hop = norm_tgt
                        break

                    cmov = uf._find_innermost_cmovne(cond)
                    if cmov is not None:
                        ct = subst_expr_full(cond, cmov, cmov.b, mem)
                        cf = subst_expr_full(cond, cmov, cmov.a, mem)
                        if ct != cond and cf != cond:
                            st_t = subst_jstate(st, cmov, cmov.b, mem)
                            st_f = subst_jstate(st, cmov, cmov.a, mem)
                            ev_t = st_t.flags.eval_cc(cc)
                            ev_f = st_f.flags.eval_cc(cc)
                            if ev_t is not None and ev_f is not None:
                                dst_t = tk if ev_t else ft
                                dst_f = tk if ev_f else ft
                                tk_bid = register_entry(dst_t[0], dst_t[1], st_t)
                                ft_bid = register_entry(dst_f[0], dst_f[1], st_f)
                            else:
                                tk_bid = register_entry(ins.pc, ins.r14_in, st_t, keep_exact=True)
                                ft_bid = register_entry(ins.pc, ins.r14_in, st_f, keep_exact=True)
                            if tk_bid == ft_bid and tk_bid >= 0:
                                term = {"op": "goto", "target": tk_bid}
                                succs.append(("fall", tk_bid))
                            else:
                                term = {"op": "branch", "cond": cmov.c, "true": tk_bid, "false": ft_bid}
                                if tk_bid >= 0:
                                    succs.append(("true", tk_bid))
                                if ft_bid >= 0:
                                    succs.append(("false", ft_bid))
                            done_block = True
                            break

                    mb = _find_innermost_mem_bool_idx(cond, mem)
                    if mb is not None:
                        idx_node, br_cond = mb
                        ct = subst_expr_full(cond, idx_node, uf.ONE, mem)
                        cf = subst_expr_full(cond, idx_node, uf.ZERO, mem)
                        if ct != cond and cf != cond:
                            st_t = subst_jstate(st, idx_node, uf.ONE, mem)
                            st_f = subst_jstate(st, idx_node, uf.ZERO, mem)
                            ev_t = st_t.flags.eval_cc(cc)
                            ev_f = st_f.flags.eval_cc(cc)
                            if ev_t is not None and ev_f is not None:
                                dst_t = tk if ev_t else ft
                                dst_f = tk if ev_f else ft
                                tk_bid = register_entry(dst_t[0], dst_t[1], st_t)
                                ft_bid = register_entry(dst_f[0], dst_f[1], st_f)
                            else:
                                tk_bid = register_entry(ins.pc, ins.r14_in, st_t, keep_exact=True)
                                ft_bid = register_entry(ins.pc, ins.r14_in, st_f, keep_exact=True)
                            if tk_bid == ft_bid and tk_bid >= 0:
                                term = {"op": "goto", "target": tk_bid}
                                succs.append(("fall", tk_bid))
                            else:
                                term = {"op": "branch", "cond": br_cond, "true": tk_bid, "false": ft_bid}
                                if tk_bid >= 0:
                                    succs.append(("true", tk_bid))
                                if ft_bid >= 0:
                                    succs.append(("false", ft_bid))
                            done_block = True
                            break

                    tk_st, ft_st = st, st
                    if isinstance(cond, uf.FlagCond) and ((cond.op == "test" and cond.lhs == cond.rhs) or (cond.op == "cmp" and cond.rhs == uf.ZERO)):
                        x = cond.lhs
                        while isinstance(x, uf.Un) and x.op in ("zext8", "zext16", "zext32"):
                            x = x.a
                        if isinstance(x, (uf.Sym, ValRef)):
                            if cond.cc == "e":
                                tk_st = subst_jstate(st, x, uf.ZERO, mem)
                                ft_st = st.copy()
                                ft_st.non_null = st.non_null | {x}
                            elif cond.cc == "ne":
                                tk_st = st.copy()
                                tk_st.non_null = st.non_null | {x}
                                ft_st = subst_jstate(st, x, uf.ZERO, mem)
                    ft_bid = register_entry(ft[0], ft[1], ft_st)
                    tk_bid = register_entry(tk[0], tk[1], tk_st)
                    if tk_bid == ft_bid and tk_bid >= 0:
                        term = {"op": "goto", "target": tk_bid}
                        succs.append(("fall", tk_bid))
                    else:
                        term = {"op": "branch", "cond": cond, "true": tk_bid, "false": ft_bid}
                        if tk_bid >= 0:
                            succs.append(("true", tk_bid))
                        if ft_bid >= 0:
                            succs.append(("false", ft_bid))
                    done_block = True
                    break

            if done_block or next_hop is None:
                break
            cur_pc, cur_r14 = next_hop
            hk = (cur_pc, cur_r14, False)
            if hk in seen_entries:
                use_ex = reads_flags_first(cur_pc, cur_r14)
                ck = st.concrete_key(include_sym_flags=use_ex)
                hit = next((ebid for eck, ebid, _ in seen_entries[hk] if eck == ck), None)
                if hit is not None and hit != bid:
                    term = {"op": "goto", "target": hit}
                    succs.append(("fall", hit))
                    break

        blk["stmts"] = stmts
        blk["exc_edges"] = exc_edges
        blk["term"] = term
        blk["succs"] = succs
        blk["exit_state"] = st
        for _, dst in succs:
            if 0 <= dst < len(sem_blocks):
                pl: list[int] = sem_blocks[dst]["preds"]  # type: ignore[assignment]
                if bid not in pl:
                    pl.append(bid)

    edge_moves_raw: dict[str, dict[str, uf.Expr]] = {}
    for b in sem_blocks:
        src_id = int(b["id"])
        src_exit: Optional[JState] = b["exit_state"]  # type: ignore[assignment]
        if src_exit is None:
            continue
        for _lbl, dst_id in b["succs"]:  # type: ignore[index]
            if not (0 <= dst_id < len(sem_blocks)):
                continue
            dst_entry: JState = sem_blocks[dst_id]["entry_state"]  # type: ignore[assignment]
            moves: dict[str, uf.Expr] = {}
            for r, dv in dst_entry.regs.items():
                if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                    sv = src_exit.regs.get(r, uf.ZERO)
                    if sv != dv:
                        moves[dv.name] = sv
            for x, dv in dst_entry.xmms.items():
                if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                    sv = src_exit.xmms.get(x, uf.ZERO)
                    if sv != dv:
                        moves[dv.name] = sv
            for (off, sz), dv in dst_entry.local.syms.items():
                if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                    sv = src_exit.local.read(off, sz, False)
                    if sv is not None and sv != dv:
                        moves[dv.name] = sv
            if moves:
                edge_moves_raw[f"{src_id}->{dst_id}"] = moves

    raw_blocks: list[dict[str, object]] = []
    exc_edge_moves_raw: dict[str, dict[str, uf.Expr]] = {}
    indy_count = 0
    unresolved_bsm_args = 0
    lambda_calls = 0
    for b in sem_blocks:
        src_id = int(b["id"])
        orig_stmts: list[dict[str, object]] = b["stmts"]  # type: ignore[assignment]
        clean_stmts: list[dict[str, object]] = []
        old_to_new: list[Optional[int]] = []
        for s in orig_stmts:
            op = s.get("op")
            el = False
            if op == "invokedynamic":
                indy_count += 1
                if s.get("bsmOwner") == "java/lang/invoke/LambdaMetafactory":
                    lambda_calls += 1
                for ba in s.get("bsmArgs", []):  # type: ignore[union-attr]
                    if ba.get("t") == "UNKNOWN" or "expr" in ba:
                        unresolved_bsm_args += 1
            elif op == "new_array" and s.get("id") in consumed_arr_cids:
                el = True
            elif op == "array_store":
                arr_e = s.get("arr")
                if isinstance(arr_e, NewArr) and arr_e.cid in consumed_arr_cids:
                    el = True
            elif op == "invoke_static" and s.get("is_box") and s.get("id") in unboxed_box_cids:
                el = True
            if el:
                old_to_new.append(None)
            else:
                old_to_new.append(len(clean_stmts))
                clean_stmts.append(s)

        next_kept: list[Optional[int]] = [None] * len(orig_stmts)
        cur_next: Optional[int] = None
        for idx in range(len(orig_stmts) - 1, -1, -1):
            if old_to_new[idx] is not None:
                cur_next = old_to_new[idx]
            next_kept[idx] = cur_next

        by_ni: dict[int, dict[str, object]] = {}
        for ee in b["exc_edges"]:  # type: ignore[index]
            oi = int(ee["stmt_idx"])
            h_bid = int(ee["handler"])
            if not (0 <= oi < len(orig_stmts)) or not (0 <= h_bid < len(sem_blocks)):
                continue
            ni = next_kept[oi]
            if ni is None:
                continue
            exact = int(ee["call_id"]) == int(clean_stmts[ni].get("id", -999))
            prev = by_ni.get(ni)
            if prev is None or (exact and not bool(prev.get("_exact"))):
                by_ni[ni] = {**ee, "_ni": ni, "_exact": exact}

        remapped_exc: list[dict[str, object]] = []
        for ni in sorted(by_ni):
            ee = by_ni[ni]
            h_bid = int(ee["handler"])
            remapped_exc.append({"stmt_idx": ni, "call_id": ee["call_id"], "handler": h_bid})
            exc_st: Optional[JState] = ee.get("exc_state")  # type: ignore[assignment]
            if exc_st is not None:
                dst_entry = sem_blocks[h_bid]["entry_state"]  # type: ignore[assignment]
                emoves: dict[str, uf.Expr] = {}
                for r, dv in dst_entry.regs.items():
                    if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                        sv = exc_st.regs.get(r, uf.ZERO)
                        if sv != dv:
                            emoves[dv.name] = sv
                for x, dv in dst_entry.xmms.items():
                    if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                        sv = exc_st.xmms.get(x, uf.ZERO)
                        if sv != dv:
                            emoves[dv.name] = sv
                for (off, sz), dv in dst_entry.local.syms.items():
                    if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                        sv = exc_st.local.read(off, sz, False)
                        if sv is not None and sv != dv:
                            emoves[dv.name] = sv
                if emoves:
                    exc_edge_moves_raw[f"{src_id}:{ni}->{h_bid}"] = emoves

        raw_blocks.append({
            "id": src_id, "pc": b["pc"], "is_catch": b["is_catch_handler"],
            "stmts": clean_stmts, "exc_edges": remapped_exc,
            "term": b["term"], "succs": b["succs"], "preds": b["preds"],
        })

    raw_by_id: dict[int, dict[str, object]] = {int(b["id"]): b for b in raw_blocks}
    reachable_ids: set[int] = set()
    bfs: collections.deque[int] = collections.deque([0] if 0 in raw_by_id else [])
    while bfs:
        cur = bfs.popleft()
        if cur in reachable_ids or cur not in raw_by_id:
            continue
        reachable_ids.add(cur)
        cb = raw_by_id[cur]
        for _, dst in cb["succs"]:  # type: ignore[index]
            if int(dst) not in reachable_ids:
                bfs.append(int(dst))
        for ee in cb["exc_edges"]:  # type: ignore[index]
            if int(ee["handler"]) not in reachable_ids:
                bfs.append(int(ee["handler"]))

    raw_blocks = [b for b in raw_blocks if int(b["id"]) in reachable_ids]
    for b in raw_blocks:
        b["preds"] = [p for p in b["preds"] if int(p) in reachable_ids]  # type: ignore[index]

    edge_moves_raw = {
        k: v for k, v in edge_moves_raw.items()
        if int(k.split("->")[0]) in reachable_ids and int(k.split("->")[1]) in reachable_ids
    }
    exc_edge_moves_raw = {
        k: v for k, v in exc_edge_moves_raw.items()
        if int(k.split(":")[0]) in reachable_ids and int(k.split("->")[1]) in reachable_ids
    }

    def _collect_phi_names(obj: object, out: set[str]) -> None:
        stack: list[object] = [obj]
        seen_ids: set[int] = set()
        while stack:
            cur = stack.pop()
            if isinstance(cur, uf.Sym):
                if cur.name.startswith("phi_"):
                    out.add(cur.name)
                continue
            if isinstance(cur, uf.Expr):
                oid = id(cur)
                if oid in seen_ids:
                    continue
                seen_ids.add(oid)
                if isinstance(cur, NewArr):
                    stack.append(cur.length)
                elif isinstance(cur, BoxVal):
                    stack.append(cur.val)
                elif isinstance(cur, uf.Un):
                    stack.append(cur.a)
                elif isinstance(cur, uf.Bin):
                    stack.extend((cur.a, cur.b))
                elif isinstance(cur, uf.Ternary):
                    stack.extend((cur.a, cur.b, cur.c))
                elif isinstance(cur, uf.FlagCond):
                    stack.extend((cur.lhs, cur.rhs))
                elif isinstance(cur, uf.MemLoad):
                    stack.append(cur.addr)
            elif isinstance(cur, dict):
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)

    live_phis: set[str] = set()
    for b in raw_blocks:
        _collect_phi_names(b["stmts"], live_phis)
        _collect_phi_names(b["term"], live_phis)
    while True:
        added = 0
        for mv_map in (edge_moves_raw, exc_edge_moves_raw):
            for mvs in mv_map.values():
                for pname, rhs in mvs.items():
                    if pname in live_phis:
                        before = len(live_phis)
                        _collect_phi_names(rhs, live_phis)
                        added += len(live_phis) - before
        if added == 0:
            break
    edge_moves_raw = {k: v for k, v in ((k, {p: v for p, v in mvs.items() if p in live_phis}) for k, mvs in edge_moves_raw.items()) if v}
    exc_edge_moves_raw = {k: v for k, v in ((k, {p: v for p, v in mvs.items() if p in live_phis}) for k, mvs in exc_edge_moves_raw.items()) if v}

    indy_count = sum(1 for b in raw_blocks for s in b["stmts"] if s.get("op") == "invokedynamic")  # type: ignore[union-attr]
    lambda_calls = sum(
        1 for b in raw_blocks for s in b["stmts"]  # type: ignore[union-attr]
        if s.get("op") == "invokedynamic" and s.get("bsmOwner") == "java/lang/invoke/LambdaMetafactory"
    )
    unresolved_bsm_args = sum(
        1 for b in raw_blocks for s in b["stmts"] if s.get("op") == "invokedynamic"  # type: ignore[union-attr]
        for ba in s.get("bsmArgs", []) if ba.get("t") == "UNKNOWN" or "expr" in ba
    )

    ref_arg_names = {f"arg{i}" for i, pd in enumerate(params) if pd.startswith(("L", "["))}
    norm_memo: dict[int, uf.Expr] = {}
    raw_blocks = _normalize_ref_masks_obj(raw_blocks, ref_arg_names, norm_memo)  # type: ignore[assignment]
    edge_moves_raw = _normalize_ref_masks_obj(edge_moves_raw, ref_arg_names, norm_memo)  # type: ignore[assignment]
    exc_edge_moves_raw = _normalize_ref_masks_obj(exc_edge_moves_raw, ref_arg_names, norm_memo)  # type: ignore[assignment]

    enc = ExprPoolEncoder()
    reg_blocks = enc.register_obj(raw_blocks)
    reg_edge_moves = enc.register_obj(edge_moves_raw)
    reg_exc_edge_moves = enc.register_obj(exc_edge_moves_raw)
    reg_cs_specs = enc.register_obj({hex(k): v for k, v in callsite_specs.items()})
    out_blocks = enc.finalize_obj(reg_blocks)
    edge_moves = enc.finalize_obj(reg_edge_moves)
    exc_edge_moves = enc.finalize_obj(reg_exc_edge_moves)
    cs_specs_json = enc.finalize_obj(reg_cs_specs)

    return {
        "sig": sig,
        "owner": binding["owner"],
        "name": binding["name"],
        "desc": binding["desc"],
        "is_static": is_static,
        "kind": binding["kind"],
        "vm_index": int(binding["vm_index"]),
        "sem_blocks": len(out_blocks),
        "indy_count": indy_count,
        "lambda_calls": lambda_calls,
        "unresolved_bsm_args": unresolved_bsm_args,
        "array_region_count": jni_ctx.array_region_count,
        "try_catch_count": try_catch_count,
        "jni_calls": dict(jni_counts.most_common()),
        "unknown_jni": sorted(set(unknown_jni)),
        "strings": list(dict.fromkeys(strings_seen)),
        "class_refs": sorted(class_refs),
        "method_refs": sorted(method_refs),
        "field_refs": sorted(field_refs),
        "errors": errors,
        "truncated": truncated,
        "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        "expr_pool": enc.pool,
        "blocks": out_blocks,
        "edge_moves": edge_moves,
        "exc_edge_moves": exc_edge_moves,
        "callsite_specs": cs_specs_json,
    }


def extract_all_methods_ir(
    mem: uf.StaticMemory,
    specs: dict[int, VmSpec],
    bindings: list[dict[str, object]],
) -> dict[str, object]:
    cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    methods_out: list[dict[str, object]] = []
    native_skipped_methods: list[str] = []
    tot_blk = tot_indy = tot_lam = tot_unres_bsm = tot_err = tot_trunc = tot_reg = tot_tc = 0
    all_unk_jni: set[str] = set()
    arg_slot_cnt = 0
    stk_uf_cnt = 0

    for b in bindings:
        vidx = int(b.get("vm_index", -1))
        if b.get("mode") == "native" or vidx < 0 or vidx not in specs:
            raw_va = b.get("entry_va")
            eva = 0
            if isinstance(raw_va, int):
                eva = raw_va
            elif isinstance(raw_va, str) and raw_va.strip():
                try:
                    eva = int(raw_va.strip(), 16)
                except ValueError:
                    eva = 0
            if eva and mem.layout.image_base <= eva < mem.layout.image_base + len(mem.dump):
                from .native_x64_ir import extract_native_method_ir
                m = extract_native_method_ir(mem, cs, b)
            else:
                native_skipped_methods.append(f"{b['owner']}.{b['name']}{b['desc']}")
                continue
        else:
            m = extract_method_ir(mem, cs, specs[vidx], b)
        methods_out.append(m)
        tot_blk += int(m["sem_blocks"])
        tot_indy += int(m["indy_count"])
        tot_lam += int(m["lambda_calls"])
        tot_unres_bsm += int(m["unresolved_bsm_args"])
        tot_err += len(m["errors"])  # type: ignore[arg-type]
        tot_trunc += int(m["truncated"])
        tot_reg += int(m["array_region_count"])
        tot_tc += int(m["try_catch_count"])
        all_unk_jni.update(m["unknown_jni"])  # type: ignore[arg-type]
        js = json.dumps(m["blocks"], ensure_ascii=False)
        arg_slot_cnt += js.count("arg_slot_")
        stk_uf_cnt += js.count("stk_underflow")

    summary = {
        "method_count": len(methods_out),
        "native_skipped": len(native_skipped_methods),
        "native_skipped_methods": native_skipped_methods,
        "total_sem_blocks": tot_blk,
        "total_indy": tot_indy,
        "total_lambda": tot_lam,
        "total_unresolved_bsm_args": tot_unres_bsm,
        "total_errors": tot_err,
        "total_truncated": tot_trunc,
        "total_array_region_non1": tot_reg,
        "total_try_catch": tot_tc,
        "unknown_jni": sorted(all_unk_jni),
        "arg_slot_count": arg_slot_cnt,
        "stk_underflow_count": stk_uf_cnt,
    }
    return {"summary": summary, "methods": methods_out}


def format_method_report(m: dict[str, object]) -> str:
    lines = [
        f"==================== {m['sig']} (VM#{m['vm_index']}, blk={m['sem_blocks']}, indy={m['indy_count']}, "
        f"lambda={m['lambda_calls']}, try={m['try_catch_count']}, trunc={m['truncated']}, err={len(m['errors'])}) ===================="
    ]
    lines.append(f"  strings ({len(m['strings'])}): {m['strings'][:12]}")
    if m["unknown_jni"]:
        lines.append(f"  unknown_jni: {m['unknown_jni']}")
    for b in m["blocks"]:  # type: ignore[union-attr]
        tag = " [CATCH]" if b["is_catch"] else ""
        lines.append(f"  B{b['id']} ({b['pc']}){tag}:")
        for s in b["stmts"]:
            if s.get("elided"):
                continue
            if s["op"] == "invokedynamic":
                lines.append(f"    v{s['id']} = INDY {s['bsmOwner']}.{s['bsmName']}({s['bsmArgs']}) :: {s['name']}{s['desc']} args={s['args']}")
            else:
                lines.append(f"    {s}")
        if b["exc_edges"]:
            lines.append(f"    EXC_EDGES: {b['exc_edges']}")
        if b["term"]:
            lines.append(f"    TERM: {b['term']}")
    if m["edge_moves"]:
        lines.append(f"  EDGE_MOVES keys: {list(m['edge_moves'].keys())[:10]} (total={len(m['edge_moves'])})")
    return "\n".join(lines) + "\n"
