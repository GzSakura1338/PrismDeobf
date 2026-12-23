from __future__ import annotations

import collections
import time
from typing import Optional

import capstone
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG

from prismdeobf.runtime.jni import parse_jvm_signature

from ..stage2_devirt.vm_devirt import MASK64
from .jni_lowering import JniLoweringContext, _extract_global_slot_cond
from .model import (
    CallSiteHandle,
    ClassLit,
    ExprPoolEncoder,
    JState,
    _ENV_SYM,
    _THIS_SYM,
    _normalize_ref_masks_obj,
    compute_flags_j,
    join_jstates,
    subst_jstate,
    uf,
)
from .sse_eval import (
    _eval_sse_bin_const,
    _eval_sse_cmp_pred,
    _eval_sse_ucomi_const,
    _eval_sse_un_const,
    _f32_to_u32,
    _f64_to_u64,
    _find_innermost_mem_bool_idx,
    _u32_to_f32,
    _u64_to_f64,
)

_REG_INFO: dict[str, tuple[str, int, bool]] = {}
for _r64, _r32, _r16, _r8l, _r8h in (
    ("rax", "eax", "ax", "al", "ah"),
    ("rbx", "ebx", "bx", "bl", "bh"),
    ("rcx", "ecx", "cx", "cl", "ch"),
    ("rdx", "edx", "dx", "dl", "dh"),
    ("rsi", "esi", "si", "sil", ""),
    ("rdi", "edi", "di", "dil", ""),
    ("rbp", "ebp", "bp", "bpl", ""),
    ("rsp", "esp", "sp", "spl", ""),
):
    _REG_INFO[_r64] = (_r64, 64, False)
    _REG_INFO[_r32] = (_r64, 32, False)
    _REG_INFO[_r16] = (_r64, 16, False)
    _REG_INFO[_r8l] = (_r64, 8, False)
    if _r8h:
        _REG_INFO[_r8h] = (_r64, 8, True)
for _ri in range(8, 16):
    _r64 = f"r{_ri}"
    _REG_INFO[_r64] = (_r64, 64, False)
    _REG_INFO[f"{_r64}d"] = (_r64, 32, False)
    _REG_INFO[f"{_r64}w"] = (_r64, 16, False)
    _REG_INFO[f"{_r64}b"] = (_r64, 8, False)

_XMM_NAMES = frozenset(f"xmm{i}" for i in range(16))

_CC_NORM = {
    "z": "e", "nz": "ne",
    "c": "b", "nae": "b", "nc": "ae", "nb": "ae",
    "na": "be", "nbe": "a",
    "ng": "le", "nle": "g", "nl": "ge", "nge": "l",
    "pe": "p", "po": "np",
}

_SSE_BIN_OPS = frozenset({
    "addsd", "subsd", "mulsd", "divsd", "minsd", "maxsd",
    "addss", "subss", "mulss", "divss", "minss", "maxss",
    "xorpd", "andpd", "orpd", "xorps", "andps", "orps",
    "pxor", "pand", "por",
})

_SSE_UN_OPS = frozenset({
    "sqrtsd", "sqrtss", "cvtsd2ss", "cvtss2sd",
    "cvtsi2sd", "cvtsi2ss", "cvttsd2si", "cvttss2si", "cvtsd2si", "cvtss2si",
})

_SSE_MOVE_OPS = frozenset({
    "movq", "movd", "movsd", "movss", "movaps", "movups", "movapd", "movupd", "movdqa", "movdqu",
})

_IGNORE_OPS = frozenset({"nop", "endbr64", "endbr32", "pause", "fnop", "cld", "mfence", "lfence", "sfence"})

_ALU_MAP = {
    "add": "add", "sub": "sub", "xor": "xor", "and": "and", "or": "or",
    "shl": "shl", "sal": "shl", "shr": "shr", "sar": "sar",
    "rol": "rol", "ror": "ror",
    "cmp": "cmp", "test": "test",
}


def _norm_cc(cc: str) -> str:
    return _CC_NORM.get(cc, cc)


def _parse_entry_va(raw: object) -> int:
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return 0
        try:
            return int(s, 16) if s.lower().startswith("0x") else int(s, 0)
        except ValueError:
            try:
                return int(s, 16)
            except ValueError:
                return 0
    return 0


def _read_reg(st: JState, name: str) -> uf.Expr:
    canon, w, hi = _REG_INFO[name]
    return st.read_reg(canon, w, hi=hi)


def _write_reg(st: JState, name: str, val: uf.Expr) -> None:
    canon, w, hi = _REG_INFO[name]
    st.write_reg(canon, val, w, hi=hi)


def _mem_addr_expr(dcs: capstone.Cs, ins: capstone.CsInsn, op: object, st: JState) -> uf.Expr:
    mem_op = op.mem  # type: ignore[attr-defined]
    disp = int(mem_op.disp)
    base_name = dcs.reg_name(mem_op.base) if mem_op.base else ""
    idx_name = dcs.reg_name(mem_op.index) if mem_op.index else ""
    scale = int(mem_op.scale) if mem_op.scale else 1

    if base_name == "rip":
        addr_v = (ins.address + ins.size + disp) & MASK64
        return uf.Const(addr_v)

    parts: list[uf.Expr] = []
    if base_name:
        if base_name in _REG_INFO:
            parts.append(_read_reg(st, base_name))
        else:
            parts.append(uf.Sym(f"seg_{base_name}"))
    if idx_name and idx_name in _REG_INFO:
        idx_e = _read_reg(st, idx_name)
        if scale != 1:
            idx_e = uf.mk_bin("mul", idx_e, uf.Const(scale), 64)
        parts.append(idx_e)

    if not parts:
        return uf.Const(disp & MASK64)
    acc = parts[0]
    for p in parts[1:]:
        acc = uf.mk_bin("add", acc, p, 64)
    if disp != 0:
        acc = uf.mk_bin("add", acc, uf.Const(disp & MASK64), 64)
    return acc


def _follow_detour(mem: uf.StaticMemory, dcs: capstone.Cs, va: int, max_hops: int = 8) -> int:
    base = mem.layout.image_base
    dump = mem.dump
    cur = va
    seen: set[int] = set()
    for _ in range(max_hops):
        if cur in seen or not (base <= cur < base + len(dump)):
            break
        seen.add(cur)
        off = cur - base
        if dump[off] != 0xE9 or off + 5 > len(dump):
            break
        chunk = dump[off:off + 5]
        insns = list(dcs.disasm(chunk, cur, count=1))
        if not insns or insns[0].mnemonic != "jmp" or insns[0].operands[0].type != X86_OP_IMM:
            break
        tgt = int(insns[0].operands[0].imm) & MASK64
        if not (base <= tgt < base + len(dump)):
            break
        cur = tgt
    return cur


def _decode_native_block(
    mem: uf.StaticMemory,
    dcs: capstone.Cs,
    start_va: int,
    max_insns: int = 256,
) -> list[capstone.CsInsn]:
    base = mem.layout.image_base
    dump = mem.dump
    if not (base <= start_va < base + len(dump)):
        return []
    out: list[capstone.CsInsn] = []
    cur = start_va
    for _ in range(max_insns):
        off = cur - base
        if off < 0 or off >= len(dump):
            break
        chunk = dump[off:min(off + 15, len(dump))]
        insns = list(dcs.disasm(chunk, cur, count=1))
        if not insns:
            break
        ins = insns[0]
        out.append(ins)
        mn = ins.mnemonic
        if mn in ("ret", "retn", "jmp", "ud2", "int3", "hlt") or (mn.startswith("j") and mn != "jmp"):
            break
        cur = ins.address + ins.size
    return out


def extract_native_method_ir(
    mem: uf.StaticMemory,
    cs: capstone.Cs,
    binding: dict[str, object],
) -> dict[str, object]:
    """针对原生 x86-64 函数及 Tier-1 MUTATION 变异函数提取与 VM 路径同构的语义 IR。"""
    t0 = time.perf_counter()
    lay = mem.layout
    dcs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    dcs.detail = True
    sig = f"{binding['owner']}.{binding['name']}{binding['desc']}"
    is_static = bool(binding.get("is_static", True))
    raw_entry = _parse_entry_va(binding.get("entry_va"))
    entry_va = _follow_detour(mem, dcs, raw_entry)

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

    def read_op(ins: capstone.CsInsn, op: object, st: JState, signed: bool = False) -> uf.Expr:
        otype = op.type  # type: ignore[attr-defined]
        sz = int(op.size)  # type: ignore[attr-defined]
        if otype == X86_OP_IMM:
            return uf.Const(int(op.imm) & uf.WIDTH_MASK.get(sz * 8, MASK64))  # type: ignore[attr-defined]
        if otype == X86_OP_REG:
            rn = dcs.reg_name(op.reg)  # type: ignore[attr-defined]
            if rn in _XMM_NAMES:
                return st.xmms.get(f"{rn}_lo", uf.ZERO)
            return _read_reg(st, rn)
        if otype == X86_OP_MEM:
            addr = _mem_addr_expr(dcs, ins, op, st)
            return load_mem(st, addr, sz if sz in (1, 2, 4, 8) else 8, signed)
        return uf.ZERO

    def write_op(ins: capstone.CsInsn, op: object, val: uf.Expr, st: JState, stmts: list[dict[str, object]]) -> None:
        otype = op.type  # type: ignore[attr-defined]
        sz = int(op.size)  # type: ignore[attr-defined]
        if otype == X86_OP_REG:
            rn = dcs.reg_name(op.reg)  # type: ignore[attr-defined]
            if rn in _XMM_NAMES:
                st.xmms[f"{rn}_lo"] = val
            else:
                _write_reg(st, rn, val)
            return
        if otype == X86_OP_MEM:
            addr = _mem_addr_expr(dcs, ins, op, st)
            wsz = sz if sz in (1, 2, 4, 8) else 8
            if isinstance(addr, uf.StackPtr):
                st.local_write(addr.off, wsz, val)
            elif isinstance(addr, uf.Const) and lay.data_base <= addr.v < lay.data_base + lay.data_size and wsz == 8:
                st.globals_written[addr.v] = val
                stmts.append({"op": "global_store", "slot": hex(addr.v), "val": val})
            else:
                stmts.append({"op": "mem_store", "w": wsz * 8, "addr": addr, "val": val})

    def _is_direct_tail_target(tgt: uf.Expr) -> bool:
        if isinstance(tgt, uf.JniFn):
            return True
        if isinstance(tgt, uf.Const):
            if tgt.v in mem.crt_exports or tgt.v in mem.method_by_va or hex(tgt.v) in mem.rh:
                return True
            if lay.memcpy_helper_va and tgt.v == lay.memcpy_helper_va:
                return True
            if lay.anti_tamper_va and tgt.v == lay.anti_tamper_va:
                return True
        return False

    blk_cache: dict[int, list[capstone.CsInsn]] = {}
    sem_blocks: list[dict[str, object]] = []
    seen_entries: dict[int, list[tuple[tuple, int, JState]]] = {}
    worklist: collections.deque[int] = collections.deque()
    errors: list[str] = []
    truncated = False
    try_catch_count = 0
    ret_exprs: list[uf.Expr] = []
    flag_stacks: dict[int, dict[int, uf.FlagsState]] = {}

    max_sem_blocks = 1200
    max_thread_steps = 8000
    max_pc_loops = 1024
    max_states_per_pc = 3
    max_wall_sec = 30.0

    def register_entry(va: int, st: JState, keep_exact: bool = False) -> int:
        nonlocal truncated
        st_in = st.copy()
        st_in.is_catch = False
        ck = st_in.concrete_key(include_sym_flags=keep_exact)
        lst = seen_entries.setdefault(va, [])
        for existing_ck, bid, _est in lst:
            if existing_ck == ck:
                return bid
        if len(lst) >= max_states_per_pc:
            _, bid, existing_st = lst[0]
            joined, changed = join_jstates(existing_st, st_in, va)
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
            "id": bid, "pc": hex(va), "r14": "0x0",
            "is_catch_handler": False, "entry_state": st_in,
            "exit_state": None, "stmts": [], "exc_edges": [],
            "term": None, "succs": [], "preds": [],
        })
        lst.append((ck, bid, st_in))
        worklist.append(bid)
        return bid

    if not (lay.image_base <= entry_va < lay.image_base + len(mem.dump)):
        errors.append(f"invalid_entry_va:{entry_va:#x}")
    else:
        register_entry(entry_va, init_state)

    while worklist:
        if time.perf_counter() - t0 > max_wall_sec:
            truncated = True
            errors.append("wall_timeout")
            break
        bid = worklist.popleft()
        blk = sem_blocks[bid]
        st = blk["entry_state"].copy()  # type: ignore[union-attr]
        fstack: dict[int, uf.FlagsState] = dict(flag_stacks.get(bid, {}))
        cur_va = int(str(blk["pc"]), 16)
        stmts: list[dict[str, object]] = []
        succs: list[tuple[str, int]] = []
        term: Optional[dict[str, object]] = None
        path_visits: dict[int, int] = collections.Counter()
        steps = 0

        while steps < max_thread_steps:
            steps += 1
            path_visits[cur_va] += 1
            if path_visits[cur_va] > max_pc_loops:
                stmts.append({"op": "comment", "text": f"LOOP_CUTOFF@{cur_va:#x}"})
                truncated = True
                break
            insns = blk_cache.get(cur_va)
            if insns is None:
                insns = _decode_native_block(mem, dcs, cur_va)
                blk_cache[cur_va] = insns
            if not insns:
                errors.append(f"decode@{cur_va:#x}: empty")
                break

            next_va: Optional[int] = None
            done_block = False

            for ins in insns:
                mn = ins.mnemonic
                ops = ins.operands
                if mn in _IGNORE_OPS:
                    continue
                if mn == "pushfq":
                    rsp = st.regs.get("rsp", uf.ZERO)
                    nrsp = uf.mk_bin("sub", rsp, uf.Const(8), 64)
                    st.regs["rsp"] = nrsp
                    if isinstance(nrsp, uf.StackPtr):
                        fstack[nrsp.off] = st.flags
                    continue
                if mn == "popfq":
                    rsp = st.regs.get("rsp", uf.ZERO)
                    if isinstance(rsp, uf.StackPtr) and rsp.off in fstack:
                        st.flags = fstack.pop(rsp.off)
                    st.regs["rsp"] = uf.mk_bin("add", rsp, uf.Const(8), 64)
                    continue
                if mn == "push":
                    val = read_op(ins, ops[0], st)
                    rsp = st.regs.get("rsp", uf.ZERO)
                    nrsp = uf.mk_bin("sub", rsp, uf.Const(8), 64)
                    st.regs["rsp"] = nrsp
                    if isinstance(nrsp, uf.StackPtr):
                        st.local_write(nrsp.off, 8, val)
                    continue
                if mn == "pop":
                    rsp = st.regs.get("rsp", uf.ZERO)
                    val = load_mem(st, rsp, 8, False)
                    write_op(ins, ops[0], val, st, stmts)
                    st.regs["rsp"] = uf.mk_bin("add", rsp, uf.Const(8), 64)
                    continue
                if mn in ("mov", "movabs"):
                    val = read_op(ins, ops[1], st)
                    write_op(ins, ops[0], val, st, stmts)
                    continue
                if mn == "movzx":
                    src_sz = int(ops[1].size)
                    val = read_op(ins, ops[1], st, signed=False)
                    zop = {1: "zext8", 2: "zext16", 4: "zext32"}.get(src_sz, "zext32")
                    write_op(ins, ops[0], uf.mk_un(zop, val, int(ops[0].size) * 8), st, stmts)
                    continue
                if mn in ("movsx", "movsxd"):
                    src_sz = int(ops[1].size)
                    val = read_op(ins, ops[1], st, signed=True)
                    sop = {1: "sext8", 2: "sext16", 4: "sext32"}.get(src_sz, "sext32")
                    write_op(ins, ops[0], uf.mk_un(sop, val, int(ops[0].size) * 8), st, stmts)
                    continue
                if mn == "lea":
                    addr = _mem_addr_expr(dcs, ins, ops[1], st)
                    write_op(ins, ops[0], addr, st, stmts)
                    continue
                if mn == "xchg":
                    if ops[0].type == X86_OP_REG and ops[1].type == X86_OP_REG and ops[0].reg == ops[1].reg:
                        continue
                    v0 = read_op(ins, ops[0], st)
                    v1 = read_op(ins, ops[1], st)
                    write_op(ins, ops[0], v1, st, stmts)
                    write_op(ins, ops[1], v0, st, stmts)
                    continue
                if mn == "bswap":
                    w = int(ops[0].size) * 8
                    v = read_op(ins, ops[0], st)
                    write_op(ins, ops[0], uf.mk_un("bswap64" if w == 64 else "bswap32", v, w), st, stmts)
                    continue
                if mn in ("cdq", "cqo", "cwd", "cbw", "cwde", "cdqe"):
                    if mn == "cdq":
                        st.write_reg("rdx", uf.mk_un("cdq", st.read_reg("rax", 32), 32), 32)
                    elif mn == "cqo":
                        st.write_reg("rdx", uf.mk_un("cqo", st.read_reg("rax", 64), 64), 64)
                    elif mn == "cwd":
                        st.write_reg("rdx", uf.mk_un("cwd", st.read_reg("rax", 16), 16), 16)
                    elif mn == "cbw":
                        st.write_reg("rax", uf.mk_un("sext8", st.read_reg("rax", 8), 16), 16)
                    elif mn == "cwde":
                        st.write_reg("rax", uf.mk_un("sext16", st.read_reg("rax", 16), 32), 32)
                    elif mn == "cdqe":
                        st.write_reg("rax", uf.mk_un("sext32", st.read_reg("rax", 32), 64), 64)
                    continue
                if mn in ("inc", "dec", "neg", "not"):
                    w = int(ops[0].size) * 8
                    v = read_op(ins, ops[0], st)
                    r = uf.mk_un(mn, v, w)
                    if mn != "not":
                        st.flags = compute_flags_j(mn, v, uf.ZERO, w, r, st.non_null)
                    write_op(ins, ops[0], r, st, stmts)
                    continue
                if mn in _ALU_MAP:
                    aop = _ALU_MAP[mn]
                    w = int(ops[0].size) * 8
                    a = read_op(ins, ops[0], st)
                    b = read_op(ins, ops[1], st)
                    if aop in ("cmp", "test"):
                        st.flags = compute_flags_j(aop, a, b, w, non_null=st.non_null)
                    else:
                        r = uf.mk_bin(aop, a, b, w)
                        st.flags = compute_flags_j(aop, a, b, w, r, st.non_null)
                        write_op(ins, ops[0], r, st, stmts)
                    continue
                if mn == "imul":
                    w = int(ops[0].size) * 8
                    if len(ops) == 3:
                        a = read_op(ins, ops[1], st)
                        b = read_op(ins, ops[2], st)
                        r = uf.mk_bin("imul", a, b, w)
                        st.flags = compute_flags_j("imul", a, b, w, r, st.non_null)
                        write_op(ins, ops[0], r, st, stmts)
                    elif len(ops) == 2:
                        a = read_op(ins, ops[0], st)
                        b = read_op(ins, ops[1], st)
                        r = uf.mk_bin("imul", a, b, w)
                        st.flags = compute_flags_j("imul", a, b, w, r, st.non_null)
                        write_op(ins, ops[0], r, st, stmts)
                    else:
                        a = st.read_reg("rax", w)
                        b = read_op(ins, ops[0], st)
                        r = uf.mk_bin("imul", a, b, w)
                        st.flags = compute_flags_j("imul", a, b, w, r, st.non_null)
                        st.write_reg("rax", r, w)
                    continue
                if mn in ("div", "idiv"):
                    w = int(ops[0].size) * 8
                    d = read_op(ins, ops[0], st)
                    ax = st.read_reg("rax", w)
                    qop = "idiv_q" if mn == "idiv" else "div_q"
                    rop = "idiv_r" if mn == "idiv" else "div_r"
                    st.write_reg("rax", uf.mk_bin(qop, ax, d, w), w)
                    st.write_reg("rdx", uf.mk_bin(rop, ax, d, w), w)
                    continue
                if mn in ("bsf", "bsr", "popcnt"):
                    w = int(ops[0].size) * 8
                    b = read_op(ins, ops[1], st)
                    r = uf.mk_un(mn, b, w)
                    st.flags = compute_flags_j(mn, b, uf.ZERO, w, r, st.non_null)
                    write_op(ins, ops[0], r, st, stmts)
                    continue
                if mn in ("bt", "bts", "btr", "btc"):
                    w = int(ops[0].size) * 8
                    a = read_op(ins, ops[0], st)
                    b = read_op(ins, ops[1], st)
                    st.flags = compute_flags_j(mn, a, b, w, non_null=st.non_null)
                    if mn != "bt":
                        write_op(ins, ops[0], uf.Bin(mn, a, b, w), st, stmts)
                    continue
                if mn.startswith("set"):
                    cc = _norm_cc(mn[3:])
                    write_op(ins, ops[0], uf._flag_to_expr(st.flags, cc), st, stmts)
                    continue
                if mn.startswith("cmov"):
                    cc = _norm_cc(mn[4:])
                    old_v = read_op(ins, ops[0], st)
                    new_v = read_op(ins, ops[1], st)
                    ev = st.flags.eval_cc(cc)
                    if ev is True:
                        write_op(ins, ops[0], new_v, st, stmts)
                    elif ev is False:
                        pass
                    else:
                        cond = uf._flag_to_expr(st.flags, cc)
                        write_op(ins, ops[0], uf.Ternary("cmovne", old_v, new_v, cond, int(ops[0].size) * 8), st, stmts)
                    continue
                if mn in _SSE_MOVE_OPS:
                    val = read_op(ins, ops[1], st)
                    write_op(ins, ops[0], val, st, stmts)
                    continue
                if mn in _SSE_BIN_OPS:
                    dst_v = read_op(ins, ops[0], st)
                    src_v = read_op(ins, ops[1], st)
                    if mn in ("pxor", "xorpd", "xorps") and dst_v == src_v:
                        write_op(ins, ops[0], uf.ZERO, st, stmts)
                        continue
                    norm_op = {"pxor": "xorpd", "pand": "andpd", "por": "orpd"}.get(mn, mn)
                    w = 32 if norm_op.endswith("ss") or norm_op.endswith("ps") else 64
                    if isinstance(dst_v, uf.Const) and isinstance(src_v, uf.Const):
                        cv = _eval_sse_bin_const(norm_op, dst_v.v, src_v.v)
                        if cv is not None:
                            write_op(ins, ops[0], uf.Const(cv), st, stmts)
                            continue
                    write_op(ins, ops[0], uf.mk_bin(norm_op, dst_v, src_v, w), st, stmts)
                    continue
                if mn in _SSE_UN_OPS:
                    src_v = read_op(ins, ops[1], st)
                    uop = mn
                    if mn in ("cvtsi2sd", "cvtsi2ss", "cvttsd2si", "cvttss2si", "cvtsd2si", "cvtss2si"):
                        int_w = int(ops[1].size if mn.startswith("cvtsi") else ops[0].size) * 8
                        uop = f"{mn}{64 if int_w == 64 else 32}"
                    w = 32 if uop.endswith(("ss", "32")) else 64
                    if isinstance(src_v, uf.Const):
                        cv = _eval_sse_un_const(uop, src_v.v)
                        if cv is not None:
                            write_op(ins, ops[0], uf.Const(cv), st, stmts)
                            continue
                    write_op(ins, ops[0], uf.mk_un(uop, src_v, w), st, stmts)
                    continue
                if mn in ("ucomisd", "ucomiss", "comisd", "comiss"):
                    a = read_op(ins, ops[0], st)
                    b = read_op(ins, ops[1], st)
                    is_d = mn.endswith("sd")
                    if isinstance(a, uf.Const) and isinstance(b, uf.Const):
                        st.flags = _eval_sse_ucomi_const(_u64_to_f64(a.v) if is_d else _u32_to_f32(a.v), _u64_to_f64(b.v) if is_d else _u32_to_f32(b.v))
                    else:
                        st.flags = uf.FlagsState(sym=(mn, a, b, 64 if is_d else 32))
                    continue
                if mn == "call":
                    tgt = uf.Const(int(ops[0].imm) & MASK64) if ops[0].type == X86_OP_IMM else read_op(ins, ops[0], st)
                    jni_ctx.exec_call_stmt(st, tgt, stmts)
                    continue
                if mn in ("ret", "retn"):
                    rv = st.xmms.get("xmm0_lo", uf.ZERO) if ret_desc in ("F", "D") else st.regs.get("rax", uf.ZERO)
                    if ret_desc == "V":
                        term = {"op": "return"}
                    else:
                        term = {"op": "return", "val": rv}
                        ret_exprs.append(rv)
                    done_block = True
                    break
                if mn == "jmp":
                    if ops[0].type == X86_OP_IMM:
                        tgt_va = int(ops[0].imm) & MASK64
                        if _is_direct_tail_target(uf.Const(tgt_va)):
                            jni_ctx.exec_call_stmt(st, uf.Const(tgt_va), stmts)
                            if ret_desc == "V":
                                term = {"op": "return"}
                            else:
                                rv = st.xmms.get("xmm0_lo", uf.ZERO) if ret_desc in ("F", "D") else st.regs.get("rax", uf.ZERO)
                                term = {"op": "return", "val": rv}
                                ret_exprs.append(rv)
                            done_block = True
                        else:
                            next_va = tgt_va
                    else:
                        tgt = read_op(ins, ops[0], st)
                        if _is_direct_tail_target(tgt):
                            jni_ctx.exec_call_stmt(st, tgt, stmts)
                            if ret_desc == "V":
                                term = {"op": "return"}
                            else:
                                rv = st.xmms.get("xmm0_lo", uf.ZERO) if ret_desc in ("F", "D") else st.regs.get("rax", uf.ZERO)
                                term = {"op": "return", "val": rv}
                                ret_exprs.append(rv)
                        else:
                            stmts.append({"op": "comment", "text": f"IND_JMP@{ins.address:#x}:{tgt}"})
                            term = {"op": "return"} if ret_desc == "V" else {"op": "return", "val": st.regs.get("rax", uf.ZERO)}
                        done_block = True
                    break
                if mn.startswith("j") and ops[0].type == X86_OP_IMM:
                    cc = _norm_cc(mn[1:])
                    ft_va = ins.address + ins.size
                    tk_va = int(ops[0].imm) & MASK64
                    ev = st.flags.eval_cc(cc)
                    if ev is True:
                        next_va = tk_va
                        break
                    if ev is False:
                        next_va = ft_va
                        break
                    cond = uf._flag_to_expr(st.flags, cc)
                    gc = _extract_global_slot_cond(cond, layout=lay)
                    if gc is not None:
                        slot_va, is_eq_zero = gc
                        use_va = ft_va if is_eq_zero else tk_va
                        if slot_va in callsite_specs:
                            st = subst_jstate(st, uf.Sym(f"global_{slot_va:#x}"), CallSiteHandle(slot_va), mem)
                            next_va = use_va
                            break
                    mb = _find_innermost_mem_bool_idx(cond, mem)
                    if mb is not None and isinstance(cond, uf.FlagCond) and cond.op in ("test", "cmp"):
                        if cond.cc == "ne" and cond.rhs == uf.ZERO:
                            st_t = subst_jstate(st, mb[0], uf.ONE, mem)
                            st_f = subst_jstate(st, mb[0], uf.ZERO, mem)
                        elif cond.cc == "e" and cond.rhs == uf.ZERO:
                            st_t = subst_jstate(st, mb[0], uf.ZERO, mem)
                            st_f = subst_jstate(st, mb[0], uf.ONE, mem)
                        else:
                            st_t = st
                            st_f = st
                    else:
                        st_t = st
                        st_f = st
                    tb = register_entry(tk_va, st_t)
                    fb = register_entry(ft_va, st_f)
                    if tb >= 0 and tb not in flag_stacks and fstack:
                        flag_stacks[tb] = dict(fstack)
                    if fb >= 0 and fb not in flag_stacks and fstack:
                        flag_stacks[fb] = dict(fstack)
                    if tb >= 0:
                        succs.append(("true", tb))
                    if fb >= 0:
                        succs.append(("false", fb))
                    term = {"op": "branch", "cond": cond, "true": tb, "false": fb}
                    done_block = True
                    break
                if mn in ("ud2", "int3", "hlt"):
                    stmts.append({"op": "comment", "text": f"TRAP@{ins.address:#x}:{mn}"})
                    done_block = True
                    break
                stmts.append({"op": "comment", "text": f"UNHANDLED@{ins.address:#x}:{mn} {ins.op_str}"})

            if done_block:
                break
            if next_va is None:
                last_ins = insns[-1]
                next_va = last_ins.address + last_ins.size
            if next_va in seen_entries:
                nb = register_entry(next_va, st)
                if nb >= 0:
                    succs.append(("fall", nb))
                    term = {"op": "jump", "target": nb}
                break
            cur_va = next_va

        blk["stmts"] = stmts
        blk["succs"] = succs
        blk["term"] = term
        blk["exit_state"] = st

    for b in sem_blocks:
        src_id = int(b["id"])
        for _, dst_id in b["succs"]:  # type: ignore[index]
            if 0 <= int(dst_id) < len(sem_blocks):
                preds = sem_blocks[int(dst_id)]["preds"]
                if src_id not in preds:  # type: ignore[operator]
                    preds.append(src_id)  # type: ignore[union-attr]

    edge_moves_raw: dict[str, dict[str, uf.Expr]] = {}
    for b in sem_blocks:
        src_id = int(b["id"])
        exit_st: Optional[JState] = b["exit_state"]  # type: ignore[assignment]
        if exit_st is None:
            continue
        for _, dst_id in b["succs"]:  # type: ignore[index]
            dst_entry: JState = sem_blocks[int(dst_id)]["entry_state"]  # type: ignore[assignment]
            moves: dict[str, uf.Expr] = {}
            for r, dv in dst_entry.regs.items():
                if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                    sv = exit_st.regs.get(r, uf.ZERO)
                    if sv != dv:
                        moves[dv.name] = sv
            for x, dv in dst_entry.xmms.items():
                if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                    sv = exit_st.xmms.get(x, uf.ZERO)
                    if sv != dv:
                        moves[dv.name] = sv
            for (off, sz), dv in dst_entry.local.syms.items():
                if isinstance(dv, uf.Sym) and dv.name.startswith("phi_"):
                    sv = exit_st.local.read(off, sz, False)
                    if sv is not None and sv != dv:
                        moves[dv.name] = sv
            if moves:
                edge_moves_raw[f"{src_id}->{dst_id}"] = moves

    raw_blocks = [
        {
            "id": int(b["id"]), "pc": b["pc"], "is_catch": False,
            "stmts": b["stmts"], "exc_edges": [],
            "term": b["term"], "succs": b["succs"], "preds": b["preds"],
        }
        for b in sem_blocks
    ]
    ref_arg_names = {f"arg{i}" for i, pd in enumerate(params) if pd.startswith(("L", "["))}
    norm_memo: dict[int, uf.Expr] = {}
    raw_blocks = _normalize_ref_masks_obj(raw_blocks, ref_arg_names, norm_memo)  # type: ignore[assignment]
    edge_moves_raw = _normalize_ref_masks_obj(edge_moves_raw, ref_arg_names, norm_memo)  # type: ignore[assignment]

    enc = ExprPoolEncoder()
    reg_blocks = enc.register_obj(raw_blocks)
    reg_edge_moves = enc.register_obj(edge_moves_raw)
    reg_cs_specs = enc.register_obj({hex(k): v for k, v in callsite_specs.items()})
    out_blocks = enc.finalize_obj(reg_blocks)
    edge_moves = enc.finalize_obj(reg_edge_moves)
    cs_specs_json = enc.finalize_obj(reg_cs_specs)

    indy_count = sum(1 for b in raw_blocks for s in b["stmts"] if isinstance(s, dict) and s.get("op") == "invokedynamic")  # type: ignore[union-attr]
    lambda_calls = sum(
        1 for b in raw_blocks for s in b["stmts"]  # type: ignore[union-attr]
        if isinstance(s, dict) and s.get("op") == "invokedynamic" and s.get("bsmOwner") == "java/lang/invoke/LambdaMetafactory"
    )
    unresolved_bsm_args = sum(
        1 for b in raw_blocks for s in b["stmts"] if isinstance(s, dict) and s.get("op") == "invokedynamic"  # type: ignore[union-attr]
        for ba in s.get("bsmArgs", []) if ba.get("t") == "UNKNOWN" or "expr" in ba
    )

    return {
        "sig": sig,
        "owner": binding["owner"],
        "name": binding["name"],
        "desc": binding["desc"],
        "is_static": is_static,
        "kind": binding.get("kind", "native"),
        "vm_index": int(binding.get("vm_index", -1)),
        "mode": "native",
        "sem_blocks": len(out_blocks),
        "indy_count": indy_count,
        "lambda_calls": lambda_calls,
        "unresolved_bsm_args": unresolved_bsm_args,
        "array_region_count": jni_ctx.array_region_count,
        "try_catch_count": try_catch_count,
        "jni_calls": dict(jni_ctx.jni_counts.most_common()),
        "unknown_jni": sorted(set(jni_ctx.unknown_jni)),
        "strings": list(dict.fromkeys(jni_ctx.strings_seen)),
        "class_refs": sorted(jni_ctx.class_refs),
        "method_refs": sorted(jni_ctx.method_refs),
        "field_refs": sorted(jni_ctx.field_refs),
        "errors": errors,
        "truncated": truncated,
        "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        "expr_pool": enc.pool,
        "blocks": out_blocks,
        "edge_moves": edge_moves,
        "exc_edge_moves": {},
        "callsite_specs": cs_specs_json,
    }
