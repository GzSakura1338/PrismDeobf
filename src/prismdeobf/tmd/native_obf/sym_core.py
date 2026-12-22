import re
import struct

from capstone import x86_const as X

from ..jvalue_sym import get_cs_x64

M64 = (1 << 64) - 1

REG64 = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"]
CANON = {}
for i, names in enumerate([("rax", "eax", "ax", "al"), ("rcx", "ecx", "cx", "cl"), ("rdx", "edx", "dx", "dl"),
                           ("rbx", "ebx", "bx", "bl"), ("rsp", "esp", "sp", "spl"), ("rbp", "ebp", "bp", "bpl"),
                           ("rsi", "esi", "si", "sil"), ("rdi", "edi", "di", "dil")]):
    for n, bits in zip(names, (64, 32, 16, 8)):
        CANON[n] = (i, bits)
for r in range(8, 16):
    for suf, bits in (("", 64), ("d", 32), ("w", 16), ("b", 8)):
        CANON["r%d%s" % (r, suf)] = (r, bits)
XMM = {"xmm%d" % i: i for i in range(16)}

JCC = {"je": "e", "jne": "ne", "jz": "e", "jnz": "ne", "jg": "g", "jge": "ge", "jl": "l", "jle": "le", "ja": "a", "jae": "ae",
       "jb": "b", "jbe": "be", "js": "s", "jns": "ns", "jp": "p", "jnp": "np", "jo": "o", "jno": "no", "jnb": "ae", "jnbe": "a",
       "jnae": "b", "jna": "be", "jnl": "ge", "jnle": "g", "jnge": "l", "jng": "le", "jc": "b", "jnc": "ae"}
CMOV = {("cmov" + v): v for v in ("e", "ne", "g", "ge", "l", "le", "a", "ae", "b", "be", "s", "ns", "p", "np", "o", "no", "z", "nz")}
SETCC = {("set" + v): v for v in ("e", "ne", "g", "ge", "l", "le", "a", "ae", "b", "be", "s", "ns", "p", "np", "o", "no", "z", "nz")}
NORM_CC = {"z": "e", "nz": "ne"}

cs = get_cs_x64()


class Insn:
    __slots__ = ("addr", "size", "mn", "ops", "text", "next")

    def __init__(self, ci):
        self.addr = ci.address
        self.size = ci.size
        self.mn = ci.mnemonic
        self.text = ci.mnemonic + " " + ci.op_str
        self.next = ci.address + ci.size
        self.ops = []
        for op in ci.operands:
            if op.type == X.X86_OP_REG:
                name = ci.reg_name(op.reg)
                if name in CANON:
                    r, bits = CANON[name]
                    self.ops.append(("reg", r, bits))
                elif name in XMM:
                    self.ops.append(("xmm", XMM[name], op.size * 8))
                else:
                    self.ops.append(("reg?", name, op.size * 8))
            elif op.type == X.X86_OP_IMM:
                self.ops.append(("imm", op.imm & M64, op.size * 8))
            else:
                m = op.mem
                base = ci.reg_name(m.base) if m.base else None
                index = ci.reg_name(m.index) if m.index else None
                self.ops.append(("mem", base, index, m.scale, m.disp, op.size * 8))


def decode(code, base):
    return [Insn(ci) for ci in cs.disasm(code, base)]


def mask(bits):
    return (1 << bits) - 1


def sx(v, bits):
    v &= mask(bits)
    return v - (1 << bits) if v >> (bits - 1) else v


# --- expressions ---------------------------------------------------------
# ('c', value)            constant (python int, interpreted by consumer width)
# ('slot', off, bits)     frame slot variable [rbp+off]
# ('addr', off)           address of slot
# ('glob', addr, bits)    load from absolute address
# ('ld', expr, disp, bits) pointer load
# ('ret', id)             call result
# ('arg', n)              incoming argument register n
# ('op', name, bits, a, b)
# ('cond', cc, flags)
# ('sel', cond, a, b)
# ('x', e, from_bits, to_bits, signed)
# ('t', e, bits)          truncation

def const(v):
    return ("c", v)


def is_c(e):
    return e[0] == "c"


def width(e):
    k = e[0]
    if k in ("slot", "glob", "out"):
        return e[2]
    if k == "ld":
        return e[3]
    if k == "op":
        return e[2]
    if k == "x":
        return e[3]
    if k == "t":
        return e[2]
    if k == "sel":
        return width(e[2]) or width(e[3])
    if k in ("ret", "in", "addr", "ins", "inx"):
        return 64
    if k == "fop":
        return e[2]
    if k == "fx":
        return e[4]
    return None


def trunc(e, bits):
    if is_c(e):
        return const(e[1] & mask(bits))
    if e[0] == "t":
        return trunc(e[1], min(bits, e[2]))
    if e[0] == "x" and bits <= e[2]:
        return trunc(e[1], bits)
    if e[0] == "ins" and bits <= e[3]:
        return trunc(e[2], bits)
    if width(e) == bits:
        return e
    return ("t", e, bits)


def ext(e, fb, tb, signed):
    if is_c(e):
        v = e[1] & mask(fb)
        return const((sx(v, fb) if signed else v) & mask(tb))
    if fb == tb:
        return e
    if e[0] == "x" and e[3] == fb and e[4] == signed and False:
        return e
    if e[0] == "t" and e[2] == fb and not signed and width(e[1]) == tb:
        return ("op", "and", tb, e[1], const(mask(fb)))
    return ("x", e, fb, tb, signed)


def simp(name, bits, a, b=None):
    """Constant folding for binary/unary operations."""
    if is_c(a) and (b is None or is_c(b)):
        av = a[1] & mask(bits)
        bv = b[1] & mask(bits) if b is not None else 0
        m = mask(bits)
        if name == "add": return const((av + bv) & m)
        if name == "sub": return const((av - bv) & m)
        if name == "and": return const(av & bv)
        if name == "or": return const(av | bv)
        if name == "xor": return const(av ^ bv)
        if name == "shl": return const((av << (bv & (bits - 1))) & m)
        if name == "shr": return const(av >> (bv & (bits - 1)))
        if name == "sar": return const((sx(av, bits) >> (bv & (bits - 1))) & m)
        if name == "mul": return const((av * bv) & m)
        if name == "neg": return const((-av) & m)
        if name == "not": return const((~av) & m)
    if name == "xor" and b is not None and a == b:
        return const(0)
    if name in ("add", "or", "xor", "sub", "shl", "shr", "sar") and b is not None and is_c(b) and (b[1] & mask(bits)) == 0:
        return a
    return ("op", name, bits, a, b)


def eval_cc(cc, flags):
    """flags: ('cmp', bits, a, b) | ('test', bits, a, b) | ('res', bits, e) -> python bool or None"""
    kind = flags[0]
    if kind == "cmp":
        _, bits, a, b = flags
        if not (is_c(a) and is_c(b)):
            return None
        av, bv = a[1] & mask(bits), b[1] & mask(bits)
        sa, sb = sx(av, bits), sx(bv, bits)
        table = {"e": av == bv, "ne": av != bv, "l": sa < sb, "le": sa <= sb, "g": sa > sb, "ge": sa >= sb,
                 "b": av < bv, "be": av <= bv, "a": av > bv, "ae": av >= bv,
                 "s": sx((av - bv) & mask(bits), bits) < 0, "ns": sx((av - bv) & mask(bits), bits) >= 0}
        return table.get(cc)
    if kind == "test":
        _, bits, a, b = flags
        if not (is_c(a) and is_c(b)):
            return None
        r = (a[1] & b[1]) & mask(bits)
        table = {"e": r == 0, "ne": r != 0, "s": sx(r, bits) < 0, "ns": sx(r, bits) >= 0, "g": sx(r, bits) > 0, "le": sx(r, bits) <= 0,
                 "l": sx(r, bits) < 0, "ge": sx(r, bits) >= 0, "a": r != 0, "be": r == 0, "b": False, "ae": True}
        return table.get(cc)
    if kind == "res":
        _, bits, e = flags
        if not is_c(e):
            return None
        r = e[1] & mask(bits)
        table = {"e": r == 0, "ne": r != 0, "s": sx(r, bits) < 0, "ns": sx(r, bits) >= 0}
        return table.get(cc)
    return None


class Block:
    def __init__(self, start):
        self.start = start
        self.insns = []
        self.effects = []
        self.succ = []
        self.term = None


class Lifter:
    """Per-function: split into blocks and symbolically execute each into an effect list."""

    def __init__(self, code, base, call_info=None, rodata_ranges=()):
        self.base = base
        self.insns = decode(code, base)
        self.by_addr = {i.addr: i for i in self.insns}
        self.end = self.insns[-1].next if self.insns else base
        self.call_info = call_info or {}
        self.rodata_ranges = tuple(rodata_ranges)
        self.counter = 0

    def jump_tables(self):
        """{jmp addr: [target, ...]} for `jmp reg` through a rip-relative int32 offset table guarded by `cmp x, N; ja`."""
        if getattr(self, "tables", None) is not None:
            return self.tables
        self.tables = {}
        reader = getattr(self, "static_reader", None)
        if reader is None:
            return self.tables
        for k, i in enumerate(self.insns):
            if i.mn != "jmp" or not i.ops or i.ops[0][0] != "reg":
                continue
            base = count = None
            for j in range(k - 1, max(k - 40, -1), -1):
                p = self.insns[j]
                if base is None and p.mn == "lea" and len(p.ops) == 2 and p.ops[1][0] == "mem" and p.ops[1][1] == "rip":
                    base = p.next + p.ops[1][4]
                if p.mn == "ja" and j > 0 and self.insns[j - 1].mn in ("cmp", "sub") and self.insns[j - 1].ops[1][0] == "imm":
                    count = self.insns[j - 1].ops[1][1] + 1
                    break
            if base is None or count is None or count > 4096:
                continue
            targets = [(base + sx(reader(base + 4 * n, 4), 32)) & 0xFFFFFFFF for n in range(count)]
            if all(self.base <= t < self.end for t in targets):
                self.tables[i.addr] = targets
        return self.tables

    def leaders(self):
        lead = {self.base}
        for targets in self.jump_tables().values():
            lead.update(targets)
        for i in self.insns:
            if i.mn in JCC or i.mn == "jmp":
                if i.ops and i.ops[0][0] == "imm":
                    lead.add(i.ops[0][1])
                lead.add(i.next)
            elif i.mn in ("ret", "int3", "ud2"):
                lead.add(i.next)
        return lead

    def blocks(self):
        lead = self.leaders()
        blocks = {}
        cur = None
        for i in self.insns:
            if i.addr in lead:
                cur = Block(i.addr)
                blocks[i.addr] = cur
            if cur is not None:
                cur.insns.append(i)
        return blocks

    # -- symbolic execution of one block ----------------------------------
    def run_block(self, blk):
        regs = {}
        xregs = {}
        effects = []
        flags = None
        stack_args = {}
        cnt = self.counter

        def getreg(r, bits):
            v = regs.get(r)
            if v is None:
                v = ("in", REG64[r])
            if bits == 64:
                return v
            return trunc(v, bits)

        def setreg(r, bits, v):
            if bits == 64:
                regs[r] = v
            elif bits == 32:
                regs[r] = ext(trunc(v, 32), 32, 64, False)
            else:
                old = regs.get(r, ("in", REG64[r]))
                regs[r] = ("ins", old, trunc(v, bits), bits)

        def addr_of(op):
            _, base, index, scale, disp, size = op
            return base, index, scale, disp, size

        def mem_read(op, bits=None):
            base, index, scale, disp, size = addr_of(op)
            bits = bits or size
            if base == "rbp" and index is None:
                return ("slot", disp, bits)
            if base == "rip":
                return None
            return None

        def read_op(ci, op, bits=None):
            kind = op[0]
            if kind == "reg":
                b = bits or op[2]
                return getreg(op[1], b)
            if kind == "imm":
                b = bits or op[2]
                return const(op[1] & mask(b) if b < 64 else op[1])
            if kind == "xmm":
                return ("xmm", op[1], regs.get(("x", op[1])))
            if kind == "mem":
                _, base, index, scale, disp, size = op
                b = bits or size
                if base == "rbp" and index is None:
                    return ("slot", disp, b)
                if base == "rip" and index is None:
                    return ("glob", ci.next + disp, b)
                if base == "rsp" and index is None:
                    return ("out", disp, b)
                # generic pointer
                bexpr = getreg(CANON[base][0], 64) if base else const(0)
                if index:
                    iexpr = getreg(CANON[index][0], 64)
                    bexpr = simp("add", 64, bexpr, simp("mul", 64, iexpr, const(scale)))
                if is_c(bexpr) and getattr(self, "static_reader", None):
                    caddr = (bexpr[1] + disp) & M64
                    if any(lo <= caddr < hi for lo, hi in self.rodata_ranges):
                        return const(self.static_reader(caddr, b // 8))
                return ("ld", bexpr, disp, b)
            raise ValueError("operand " + str(op))

        def lea_value(ci, op):
            _, base, index, scale, disp, size = op
            if base == "rbp" and index is None:
                return ("addr", disp)
            if base == "rip" and index is None:
                return const((ci.next + disp) & M64)
            bexpr = getreg(CANON[base][0], 64) if base else const(0)
            e = bexpr
            if index:
                e = simp("add", 64, e, simp("mul", 64, getreg(CANON[index][0], 64), const(scale)))
            return simp("add", 64, e, const(disp & M64)) if disp else e

        def mat_hazard(slot_off, new_value=None):
            # registers whose expression reads this slot must be snapshotted before the slot is overwritten
            nonlocal cnt
            for r, v in list(regs.items()):
                if v is new_value or v == new_value:
                    continue
                if uses_slot(v, slot_off):
                    cnt += 1
                    tid = "t%d" % cnt
                    effects.append(("let", tid, v))
                    regs[r] = ("tmp", tid)

        def write_op(ci, op, v):
            kind = op[0]
            if kind == "reg":
                setreg(op[1], op[2], v)
            elif kind == "mem":
                _, base, index, scale, disp, size = op
                if base == "rbp" and index is None:
                    mat_hazard(disp, v)
                    effects.append(("set", ("slot", disp, size), v))
                elif base == "rsp" and index is None:
                    stack_args[disp] = v
                elif base == "rip" and index is None:
                    effects.append(("set", ("glob", ci.next + disp, size), v))
                else:
                    bexpr = getreg(CANON[base][0], 64) if base else const(0)
                    if index:
                        bexpr = simp("add", 64, bexpr, simp("mul", 64, getreg(CANON[index][0], 64), const(scale)))
                    if bexpr == ("in", "rsp") and not index:
                        stack_args[disp] = v
                    else:
                        effects.append(("set", ("ld", bexpr, disp, size), v))
            else:
                raise ValueError("write to " + kind)

        term = None
        for ci in blk.insns:
            mn = ci.mn
            ops = ci.ops
            try:
                if mn == "nop":
                    continue
                if mn in ("mov", "movabs"):
                    dst, src = ops
                    bits = dst[2] if dst[0] == "reg" else dst[5]
                    v = read_op(ci, src, bits)
                    write_op(ci, dst, v)
                elif mn in ("movsx", "movsxd", "movzx"):
                    dst, src = ops
                    sbits = src[2] if src[0] == "reg" else src[5]
                    dbits = dst[2]
                    v = read_op(ci, src, sbits)
                    v = ext(trunc(v, sbits), sbits, dbits, mn != "movzx")
                    write_op(ci, dst, v)
                elif mn == "lea":
                    write_op(ci, ops[0], lea_value(ci, ops[1]))
                elif mn in ("add", "sub", "and", "or", "xor", "imul", "shl", "shr", "sar", "adc", "sbb"):
                    if mn == "imul" and len(ops) == 3:
                        dst, a, b = ops
                        bits = dst[2]
                        v = simp("mul", bits, read_op(ci, a, bits), read_op(ci, b, bits))
                        write_op(ci, dst, v)
                        flags = ("res", bits, v)
                        continue
                    dst, src = ops[0], ops[1]
                    bits = dst[2] if dst[0] == "reg" else dst[5]
                    a = read_op(ci, dst, bits)
                    b = read_op(ci, src, bits if mn not in ("shl", "shr", "sar") else 8) if src[0] != "reg" or mn not in ("shl", "shr", "sar") else getreg(src[1], 8)
                    name = {"imul": "mul"}.get(mn, mn)
                    v = simp(name, bits, a, b)
                    write_op(ci, dst, v)
                    flags = ("cmp", bits, a, b) if mn == "sub" else ("res", bits, v)
                elif mn in ("neg", "not"):
                    dst = ops[0]
                    bits = dst[2] if dst[0] == "reg" else dst[5]
                    v = simp(mn, bits, read_op(ci, dst, bits))
                    write_op(ci, dst, v)
                    if mn == "neg":
                        flags = ("res", bits, v)
                elif mn in ("cmp", "test"):
                    a, b = ops
                    bits = a[2] if a[0] == "reg" else a[5]
                    flags = (mn, bits, read_op(ci, a, bits), read_op(ci, b, bits))
                elif mn in SETCC:
                    cc = NORM_CC.get(SETCC[mn], SETCC[mn])
                    write_op(ci, ops[0], self.cond_value(cc, flags, lambda: 1, lambda: 0))
                elif mn in CMOV:
                    cc = NORM_CC.get(CMOV[mn], CMOV[mn])
                    dst, src = ops
                    bits = dst[2]
                    a = read_op(ci, dst, bits)
                    b = read_op(ci, src, bits)
                    r = eval_cc(cc, flags) if flags else None
                    if r is None:
                        v = ("sel", ("cond", cc, flags), b, a)
                    else:
                        v = b if r else a
                    write_op(ci, dst, v)
                elif mn in ("cdq", "cqo"):
                    bits = 32 if mn == "cdq" else 64
                    setreg(2, bits, simp("sar", bits, getreg(0, bits), const(bits - 1)))
                elif mn == "cdqe":
                    setreg(0, 64, ext(getreg(0, 32), 32, 64, True))
                elif mn == "cwde":
                    setreg(0, 32, ext(getreg(0, 16), 16, 32, True))
                elif mn == "cbw":
                    setreg(0, 16, ext(getreg(0, 8), 8, 16, True))
                elif mn == "idiv":
                    src = ops[0]
                    bits = src[2] if src[0] == "reg" else src[5]
                    a = getreg(0, bits)
                    b = read_op(ci, src, bits)
                    setreg(0, bits, ("op", "sdiv", bits, a, b))
                    setreg(2, bits, ("op", "srem", bits, a, b))
                elif mn == "xchg":
                    pass
                elif mn == "push":
                    effects.append(("push", read_op(ci, ops[0], 64)))
                elif mn == "pop":
                    effects.append(("pop",))
                elif mn == "call":
                    effects.append(self.call_effect(ci, regs, stack_args, getreg, read_op, xregs))
                    cnt += 1
                    ret_id = "r%d" % cnt
                    effects[-1] = effects[-1][:-1] + (ret_id,)
                    effects[-1] = effects[-1][:2] + (effects[-1][2] + tuple(stack_args[k] for k in sorted(stack_args) if k >= 0x20),) + effects[-1][3:]
                    regs[0] = ("ret", ret_id)
                    for r in (1, 2, 8, 9, 10, 11):
                        regs.pop(r, None)
                    xregs.clear()
                    xregs[0] = ("ret", ret_id)
                    stack_args.clear()
                elif mn == "jmp":
                    if ops[0][0] == "imm":
                        term = ("jmp", ops[0][1])
                    else:
                        term = ("ijmp", read_op(ci, ops[0], 64), tuple(self.jump_tables().get(ci.addr, ())))
                elif mn in JCC:
                    cc = NORM_CC.get(JCC[mn], JCC[mn])
                    target = ops[0][1]
                    r = eval_cc(cc, flags) if flags else None
                    if r is True:
                        term = ("jmp", target)
                    elif r is False:
                        term = ("jmp", ci.next)
                    else:
                        term = ("br", ("cond", cc, flags), target, ci.next)
                elif mn == "ret":
                    term = ("ret", getreg(0, 64), xregs.get(0))
                elif mn in ("int3", "ud2"):
                    term = ("trap",)
                elif mn in ("movss", "movsd", "movaps", "movups", "movapd", "movdqa", "movdqu", "movlpd", "movhpd", "movq", "movd",
                            "cvtss2sd", "cvtsd2ss", "cvtsi2sd", "cvtsi2ss", "cvttsd2si", "cvttss2si", "ucomiss", "ucomisd",
                            "addss", "addsd", "subss", "subsd", "mulss", "mulsd", "divss", "divsd", "xorps", "xorpd",
                            "sqrtsd", "sqrtss", "pxor", "comiss", "comisd"):
                    flags = self.xmm_op(ci, ops, regs, xregs, effects, read_op, write_op, getreg, setreg, flags)
                else:
                    effects.append(("unknown", ci.text))
            except Exception as ex:
                effects.append(("error", ci.text, repr(ex)))
        self.counter = cnt
        if term is None:
            term = ("jmp", blk.insns[-1].next) if blk.insns else ("trap",)
        used = set()
        collect_tmps(term, used)
        for ef in effects:
            for part in ef[1:]:
                collect_tmps(part, used)
        effects = [ef for ef in effects if not (ef[0] == "let" and ef[1] not in used)]
        blk.effects = effects
        blk.term = term
        return blk

    def cond_value(self, cc, flags, a, b):
        r = eval_cc(cc, flags) if flags else None
        if r is None:
            return ("sel", ("cond", cc, flags), const(1), const(0))
        return const(1 if r else 0)

    FOP = {"addss": ("add", 32), "addsd": ("add", 64), "subss": ("sub", 32), "subsd": ("sub", 64),
           "mulss": ("mul", 32), "mulsd": ("mul", 64), "divss": ("div", 32), "divsd": ("div", 64),
           "sqrtss": ("sqrt", 32), "sqrtsd": ("sqrt", 64)}

    def xmm_src(self, ci, s, bits, xregs, read_op):
        if s[0] == "xmm":
            return xregs.get(s[1], ("inx", s[1]))
        if s[0] == "mem" and s[1] == "rip" and s[2] is None and getattr(self, "static_reader", None):
            raw = self.static_reader(ci.next + s[4], bits // 8)
            return ("c", raw, "f%d" % bits)
        return read_op(ci, s, bits)

    def xmm_op(self, ci, ops, regs, xregs, effects, read_op, write_op, getreg, setreg, flags):
        mn = ci.mn
        if mn in ("movss", "movsd"):
            bits = 32 if mn == "movss" else 64
            d, s = ops
            if d[0] == "xmm":
                xregs[d[1]] = self.xmm_src(ci, s, bits, xregs, read_op)
            else:
                v = xregs.get(s[1], ("inx", s[1]))
                if v[0] == "c" and len(v) > 2:
                    v = ("c", v[1] & mask(bits), "f%d" % bits)
                write_op(ci, d, v)
            return flags
        if mn in ("movaps", "movups", "movdqa", "movdqu", "movlpd", "movhpd", "movapd"):
            d, s = ops
            if d[0] == "xmm" and s[0] == "xmm":
                xregs[d[1]] = xregs.get(s[1], ("inx", s[1]))
            elif d[0] == "xmm" and mn not in ("movlpd", "movhpd") and s[0] == "mem" and s[1] == "rip" and s[2] is None \
                    and getattr(self, "static_reader", None):
                xregs[d[1]] = ("c", self.static_reader(ci.next + s[4], 8), "f64")
            elif d[0] == "xmm":
                xregs[d[1]] = self.xmm_src(ci, s, 64, xregs, read_op) if mn in ("movlpd", "movhpd") else ("inx", d[1])
            elif mn in ("movlpd", "movhpd"):
                write_op(ci, d, xregs.get(s[1], ("inx", s[1])))
            return flags
        if mn in ("movq", "movd"):
            d, s = ops
            bits = 64 if mn == "movq" else 32
            if d[0] == "xmm":
                xregs[d[1]] = self.xmm_src(ci, s, bits, xregs, read_op) if s[0] != "reg" else getreg(s[1], bits)
            elif d[0] == "reg":
                setreg(d[1], bits, xregs.get(s[1], ("inx", s[1])))
            else:
                write_op(ci, d, xregs.get(s[1], ("inx", s[1])))
            return flags
        if mn in ("xorps", "xorpd", "pxor"):
            d, s = ops
            if d[0] == "xmm" and s[0] == "xmm" and d[1] == s[1]:
                xregs[d[1]] = ("c", 0, "f64")
            else:
                xregs[d[1]] = ("fop", "xor", 128, xregs.get(d[1], ("inx", d[1])), self.xmm_src(ci, s, 128, xregs, read_op))
            return flags
        if mn in self.FOP:
            name, bits = self.FOP[mn]
            d, s = ops
            a = xregs.get(d[1], ("inx", d[1]))
            b = self.xmm_src(ci, s, bits, xregs, read_op)
            xregs[d[1]] = ("fop", name, bits, a, b)
            return flags
        if mn in ("cvtss2sd", "cvtsd2ss"):
            d, s = ops
            fb, tb = (32, 64) if mn == "cvtss2sd" else (64, 32)
            xregs[d[1]] = ("fx", "f2f", self.xmm_src(ci, s, fb, xregs, read_op), fb, tb)
            return flags
        if mn in ("cvtsi2sd", "cvtsi2ss"):
            d, s = ops
            fb = s[2] if s[0] == "reg" else s[5]
            tb = 64 if mn == "cvtsi2sd" else 32
            xregs[d[1]] = ("fx", "i2f", read_op(ci, s, fb), fb, tb)
            return flags
        if mn in ("cvttsd2si", "cvttss2si"):
            d, s = ops
            fb = 64 if mn == "cvttsd2si" else 32
            setreg(d[1], d[2], ("fx", "f2i", self.xmm_src(ci, s, fb, xregs, read_op), fb, d[2]))
            return flags
        if mn in ("ucomiss", "ucomisd", "comiss", "comisd"):
            a, b = ops
            bits = 32 if mn.endswith("ss") else 64
            return ("fcmp", bits, xregs.get(a[1], ("inx", a[1])), self.xmm_src(ci, b, bits, xregs, read_op))
        effects.append(("unknown", ci.text))
        return flags

    def call_effect(self, ci, regs, stack_args, getreg, read_op, xregs=None):
        target = ci.ops[0][1] if ci.ops[0][0] == "imm" else None
        args = []
        for pos, r in enumerate((1, 2, 8, 9)):
            v = regs.get(r)
            if v is None and xregs and pos in xregs:
                v = xregs[pos]
            args.append(v if v is not None else ("in", REG64[r]))
        return ("call", target, tuple(args), None)


def collect_tmps(e, out):
    if isinstance(e, tuple):
        if e and e[0] == "tmp":
            out.add(e[1])
        for x in e:
            if isinstance(x, tuple):
                collect_tmps(x, out)


def uses_slot(e, off):
    if not isinstance(e, tuple) or not e:
        return False
    if e[0] == "slot":
        return e[1] == off
    return any(uses_slot(x, off) for x in e[1:] if isinstance(x, tuple))


def show(e):
    if not isinstance(e, tuple):
        return str(e)
    k = e[0]
    if k == "c":
        v = e[1]
        s = hex(v) if v > 9 else str(v)
        return s + ("." + e[2] if len(e) > 2 else "")
    if k == "fop":
        return "(f%s%d %s %s)" % (e[1], e[2], show(e[3]), show(e[4]))
    if k == "fx":
        return "%s(%s,%d->%d)" % (e[1], show(e[2]), e[3], e[4])
    if k == "inx":
        return "in.xmm%d" % e[1]
    if k == "slot":
        return "S[%s%x]%s" % ("-" if e[1] < 0 else "", abs(e[1]), ":%d" % e[2] if e[2] != 64 else "")
    if k == "addr":
        return "&S[%s%x]" % ("-" if e[1] < 0 else "", abs(e[1]))
    if k == "glob":
        return "G[%x]%s" % (e[1] & 0xffffffff, ":%d" % e[2] if e[2] != 64 else "")
    if k == "ld":
        return "*(%s%s)%s" % (show(e[1]), "+%x" % e[2] if e[2] else "", ":%d" % e[3] if e[3] != 64 else "")
    if k == "out":
        return "OUT[%x]" % e[1]
    if k == "ret":
        return e[1]
    if k == "tmp":
        return e[1]
    if k == "in":
        return "in.%s" % e[1]
    if k == "op":
        return "(%s%s %s %s)" % (e[1], e[2], show(e[3]), show(e[4]) if e[4] is not None else "")
    if k == "x":
        return "%s(%s,%d->%d)" % ("sx" if e[4] else "zx", show(e[1]), e[2], e[3])
    if k == "t":
        return "t%d(%s)" % (e[2], show(e[1]))
    if k == "sel":
        return "(%s ? %s : %s)" % (show(e[1]), show(e[2]), show(e[3]))
    if k == "cond":
        return "cond[%s %s]" % (e[1], show_flags(e[2]))
    if k == "ins":
        return "ins%d(%s,%s)" % (e[3], show(e[1]), show(e[2]))
    return str(e)


def show_flags(f):
    if f is None:
        return "?"
    return "%s%d(%s)" % (f[0], f[1], ",".join(show(x) for x in f[2:]))


def show_effect(ef):
    k = ef[0]
    if k == "set":
        d = ef[1]
        return "%s = %s" % (show(d), show(ef[2]))
    if k == "let":
        return "%s = %s" % (ef[1], show(ef[2]))
    if k == "call":
        return "%s = call %s(%s)" % (ef[3], ("%x" % ef[1]) if ef[1] else "?", ", ".join(show(a) for a in ef[2]))
    return str(ef)
