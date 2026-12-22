from collections import deque
import json
import re
import struct

from prismdeobf.api.spi import LiftError

from . import sym_core as sym
from .sym_core import is_c, width, mask, sx
from .normalize_core import kind_of


def jtype(c):
    return {"Z": "I", "B": "I", "C": "I", "S": "I", "I": "I", "J": "J", "F": "F", "D": "D", "V": "V"}.get(c, "A")


def parse_desc(desc):
    i = 1
    params = []
    while desc[i] != ")":
        j = i
        while desc[j] == "[":
            j += 1
        if desc[j] == "L":
            j = desc.index(";", j)
        params.append(desc[i:j + 1])
        i = j + 1
    return params, desc[i + 1:]


def wid(t):
    return 2 if t in ("J", "D") else 1


class Entry:
    __slots__ = ("t", "op", "amb", "tag")

    def __init__(self, t, op=None, amb=False, tag=None):
        self.t = t
        self.op = op
        self.amb = amb
        self.tag = tag

    @property
    def w(self):
        return wid(self.t)


class Ident:
    def __init__(self, cache):
        self.cache = cache

    def get(self, addr, kind=None):
        r = self.cache.get("%x" % addr)
        if r is None:
            raise LiftError("unresolved cache variable %x" % addr)
        if kind and r["kind"] != kind:
            raise LiftError("cache %x is %s expected %s" % (addr, r["kind"], kind))
        return r


CC_IF = {"e": "IFEQ", "ne": "IFNE", "l": "IFLT", "ge": "IFGE", "g": "IFGT", "le": "IFLE", "s": "IFLT", "ns": "IFGE"}
CC_ICMP = {"e": "IF_ICMPEQ", "ne": "IF_ICMPNE", "l": "IF_ICMPLT", "ge": "IF_ICMPGE", "g": "IF_ICMPGT", "le": "IF_ICMPLE"}


class Stackifier:
    def __init__(self, blocks, entry, frame, method, ident, kinds, trace=False):
        self.blocks = blocks
        self.entry = entry
        self.fr = frame
        self.m = method
        self.ident = ident
        self.kinds = kinds
        self.trace = trace
        self.ops = []
        self.ltypes = {}
        self.exit_stack = {}
        self.deferred = {}
        self.indy = {}
        self.array_marks = []
        self.temp_locals = {}
        self.stubs = 0
        self.call_range = None
        self.call_end = -1
        self.stray_exc = 0
        self.stray_samples = []
        self.macro_done = False
        self.live_in = {}
        self.block_op0 = 0
        self.dispatches = []
        self.extra_order = []
        self.try_table = []
        self.pool_owner = method.get("pool_owner") or method.get("cls", "")
        self.pool_fields = set()
        self.wide_hints = {}
        self.amb_local_ops = {}
        self.amb_load_ops = {}
        self.temp_base = frame.local_index(frame.zmin) + 2 if frame.zmin is not None and frame.local0 is not None else 0
        self.entry_stack = {entry: []}
        params, ret = parse_desc(method["desc"])
        self.ret = jtype(ret[0]) if ret else "V"
        idx = 0
        self.plocals = []
        if not method["static"]:
            self.ltypes[0] = "A"
            idx = 1
        for p in params:
            t = jtype(p[0])
            self.ltypes[idx] = t
            idx += wid(t)
        self.param_ltypes = dict(self.ltypes)
        self.entry_ltypes = {entry: dict(self.ltypes)}

    # ---- low level helpers --------------------------------------------
    def emit(self, *op):
        self.ops.append(list(op))
        return len(self.ops) - 1

    def sp(self):
        return sum(e.w for e in self.stk)

    def pop1(self):
        if not self.stk:
            raise LiftError("pop from empty stack")
        return self.stk.pop()

    def ensure_depth(self, d):
        while self.sp() > d:
            e = self.pop1()
            if self.sp() < d:
                raise LiftError("pop misaligned (depth %d, need %d)" % (self.sp() + e.w, d))
            self.emit("POP2" if e.w == 2 else "POP")
        self.widen_null(d)
        if self.sp() < d:
            raise LiftError("stack gap: sp=%d want push at %d" % (self.sp(), d))


    def widen_null(self, d):
        """A 64-bit zero push is ambiguous (null / long / double): a one-slot gap before depth d means it was a two-slot value."""
        if self.sp() == d - 1 and self.stk:
            top = self.stk[-1]
            if top.amb and top.t == "A" and top.op is not None and self.ops[top.op][:2] == ["LDC", "null"]:
                self.patch(top, "J")
                top.amb = True
                return
            if top.t == "A" and top.op is not None and self.ops[top.op][0] == "ALOAD":
                idx = self.ops[top.op][1]
                if self._upgrade_amb_local(idx, "J"):
                    top.t = "J"

    def entry_end(self, d):
        """End depth of the entry that starts at depth d (None if no entry starts there)."""
        pos = 0
        for e in self.stk:
            if pos == d:
                return d + e.w
            pos += e.w
        return None

    def settle(self, d):
        """Pop silent-POP leftovers above the entry starting at depth d."""
        end = self.entry_end(d)
        if end is None:
            raise LiftError("no stack entry starts at depth %d (stack %s)" % (d, [x.t for x in self.stk]))
        self.ensure_depth(end)

    def slot_kind(self, off):
        fr = self.fr
        if not fr.is_jv(off):
            return None
        if off <= fr.local0:
            return "loc"
        return "cs"

    def read(self, e):
        """Operand read -> ('cs', depth, bits) | ('loc', idx, bits) | ('c', value, bits) | None; strips trivial wrappers."""
        while e[0] == "ins":
            e = e[2]
        while True:
            if e[0] == "t":
                bits = e[2]
                inner = e[1]
                if inner[0] == "slot":
                    return self.read_slot(inner, bits)
                e = inner
                continue
            if e[0] == "x" and e[4] is False and e[1][0] == "slot" and e[2] >= 32:
                return self.read_slot(e[1], e[2])
            break
        if e[0] == "slot":
            return self.read_slot(e, e[2])
        if is_c(e):
            return ("c", e[1], None)
        return None

    def read_slot(self, e, bits):
        k = self.slot_kind(e[1])
        if k == "cs":
            return ("cs", self.fr.depth(e[1]), bits)
        if k == "loc":
            return ("loc", self.fr.local_index(e[1]), bits)
        if e[1] in self.temp_locals:
            return ("loc", self.temp_locals[e[1]], bits)
        return None

    def do_temp_store(self, off, bits, expr):
        """A value kept in a frame temp across blocks (switch key ...) lives in a synthetic JVM local; the stack copy stays."""
        r = self.read(expr)
        if r is not None and r[0] == "c":
            self.push_const(self.sp(), r[1], bits)
            r = ("cs", self.sp() - 1, bits)
        if r is None or r[0] != "cs":
            raise LiftError("write to temp slot %x: %s" % (off, sym.show(expr)))
        self.settle(r[1])
        top = self.stk[-1]
        if self.sp() - top.w != r[1]:
            raise LiftError("temp store not from top (sp=%d, src depth %d)" % (self.sp(), r[1]))
        idx = self.temp_locals.get(off)
        if idx is None:
            idx = self.temp_base + 2 * len(self.temp_locals)
            self.temp_locals[off] = idx
        known = self.ltypes.get(idx)
        if known and top.amb:
            self.patch(top, known)
        self.emit("DUP2" if top.w == 2 else "DUP")
        self.ltypes[idx] = top.t
        self.emit({"I": "ISTORE", "J": "LSTORE", "F": "FSTORE", "D": "DSTORE", "A": "ASTORE"}[top.t], idx)

    def new_stack(self, entry_stack):
        self.stk = list(entry_stack)

    # ---- type patching -------------------------------------------------
    STORE_OPS = {"I": "ISTORE", "J": "LSTORE", "F": "FSTORE", "D": "DSTORE", "A": "ASTORE"}
    LOAD_OPS = {"I": "ILOAD", "J": "LLOAD", "F": "FLOAD", "D": "DLOAD", "A": "ALOAD"}

    def _convert_amb_ldc(self, op, want):
        if op[0] != "LDC":
            return None
        kind, val = op[1], op[2]
        if kind == "int" and want == "F":
            return ["LDC", "float", struct.unpack("<f", struct.pack("<I", val & 0xFFFFFFFF))[0]]
        if kind == "long" and want == "D":
            return ["LDC", "double", struct.unpack("<d", struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF))[0]]
        if kind == "long" and want == "A" and val == 0:
            return ["ACONST_NULL"]
        if kind == "null" and want == "J":
            return ["LDC", "long", 0]
        if kind == "null" and want == "D":
            return ["LDC", "double", 0.0]
        return None

    def _upgrade_amb_local(self, idx, want):
        info = self.amb_local_ops.get(idx)
        if info is None:
            return False
        old_t, entries = info
        if old_t == want:
            return True
        converted = []
        for st_op, const_op in entries:
            new_c = self._convert_amb_ldc(self.ops[const_op], want)
            if new_c is None:
                return False
            converted.append((st_op, const_op, new_c))
        for st_op, const_op, new_c in converted:
            self.ops[const_op][:] = new_c
            self.ops[st_op][0] = self.STORE_OPS[want]
        old_load = self.LOAD_OPS[old_t]
        new_load = self.LOAD_OPS[want]
        upgraded_loads = set()
        for lop in self.amb_load_ops.get(idx, []):
            if self.ops[lop][0] == old_load and self.ops[lop][1] == idx:
                self.ops[lop][0] = new_load
                upgraded_loads.add(lop)
        self.ltypes[idx] = want
        for snap in self.entry_ltypes.values():
            if snap.get(idx) == old_t:
                snap[idx] = want
        for ent in self.stk:
            if ent.op in upgraded_loads:
                ent.t = want
        if old_t == "A" and want == "J":
            self.amb_local_ops[idx] = ("J", entries)
        else:
            self.amb_local_ops.pop(idx, None)
            self.amb_load_ops.pop(idx, None)
        return True

    def _record_or_finalize_amb_local(self, idx, top, st_op):
        t = top.t
        if top.amb and top.op is not None and self.ops[top.op][0] == "LDC":
            info = self.amb_local_ops.get(idx)
            if info is not None and info[0] == t:
                info[1].append((st_op, top.op))
            else:
                self.amb_local_ops[idx] = (t, [(st_op, top.op)])
                self.amb_load_ops[idx] = []
        elif idx in self.amb_local_ops:
            self.amb_local_ops.pop(idx, None)
            self.amb_load_ops.pop(idx, None)

    def patch(self, entry, want):
        """Resolve an ambiguous constant push to the wanted type."""
        if entry.amb and entry.op is not None:
            op = self.ops[entry.op]
            if op[0] != "LDC":
                return
            new_op = self._convert_amb_ldc(op, want)
            if new_op is not None:
                op[:] = new_op
                entry.t = want
            entry.amb = False
        elif entry.t != want and entry.op is not None and self.ops[entry.op][0] in ("ILOAD", "LLOAD", "ALOAD"):
            idx = self.ops[entry.op][1]
            if self._upgrade_amb_local(idx, want):
                entry.t = want

    # ---- pushes --------------------------------------------------------
    def push_const(self, depth, val, bits):
        self.ensure_depth(depth)
        if bits == 32:
            i = self.emit("LDC", "int", sx(val, 32))
            self.stk.append(Entry("I", i, True))
        elif bits in (8, 16):
            i = self.emit("LDC", "int", sx(val, bits))
            self.stk.append(Entry("I", i, False))
        else:
            if val == 0:
                hint = self.wide_hints.get(self._cur_push_key()) if hasattr(self, "_cur_push_key") else None
                if hint in ("J", "D"):
                    if hint == "J":
                        i = self.emit("LDC", "long", 0)
                        self.stk.append(Entry("J", i, False))
                    else:
                        i = self.emit("LDC", "double", 0.0)
                        self.stk.append(Entry("D", i, False))
                else:
                    i = self.emit("LDC", "null", 0)
                    self.stk.append(Entry("A", i, True))
            else:
                i = self.emit("LDC", "long", sx(val, 64))
                self.stk.append(Entry("J", i, True))

    def _cur_push_key(self):
        return (getattr(self, "cur_blk_addr", None), getattr(self, "cur_idx", None))

    def push_load(self, depth, idx, bits):
        self.ensure_depth(depth)
        t = self.ltypes.get(idx)
        if t is None or (bits <= 32) != (t in ("I", "F")):
            t = "I" if bits <= 32 else "A"
        op_i = self.emit(self.LOAD_OPS[t], idx)
        if idx in self.amb_local_ops:
            self.amb_load_ops.setdefault(idx, []).append(op_i)
        self.stk.append(Entry(t, op_i, False))

    # ---- stores --------------------------------------------------------
    def do_store(self, idx, expr, bits):
        if expr[0] == "op" and expr[1] in ("add", "sub") and expr[2] == 32 and expr[4] is not None and is_c(expr[4]):
            lhs = self.read(expr[3])
            if lhs is not None and lhs[0] == "loc" and lhs[1] == idx:
                amount = sx(expr[4][1], 32)
                self.amb_local_ops.pop(idx, None)
                self.amb_load_ops.pop(idx, None)
                self.emit("IINC", idx, amount if expr[1] == "add" else -amount)
                return
        inner = expr
        while inner[0] in ("t", "x"):
            inner = inner[1]
        if inner is not expr and inner[0] == "slot" and self.stk:
            rr = self.read_slot(inner, inner[2])
            if rr is not None and rr[0] == "cs":
                self.settle(rr[1])
                if self.sp() - self.stk[-1].w == rr[1]:
                    self.do_conv(rr[1], expr)
        r = self.read(expr)
        if inner is not expr and (r is None or r[0] != "cs"):
            r = self.read(inner)
        if r is not None and r[0] == "c":
            sbits = 64 if self.ltypes.get(idx) in ("J", "D", "A") or bits == 64 else 32
            self.push_const(self.sp(), r[1], sbits)
            top = self.stk[-1]
            known = self.ltypes.get(idx)
            if known and top.amb:
                self.patch(top, known)
            t = top.t
            self.pop1()
            self.ltypes[idx] = t
            st_op = self.emit(self.STORE_OPS[t], idx)
            self._record_or_finalize_amb_local(idx, top, st_op)
            return
        if r is None or r[0] != "cs":
            raise LiftError("store source not a stack slot: %s" % sym.show(expr))
        d = r[1]
        if not self.stk:
            raise LiftError("store with empty stack")
        self.settle(d)
        top = self.stk[-1]
        if self.sp() - top.w != d:
            raise LiftError("store not from top (sp=%d, src depth %d)" % (self.sp(), d))
        known = self.ltypes.get(idx)
        if known and top.amb:
            self.patch(top, known)
        if r[2] == 32 and top.t == "J":
            self.emit("L2I")
            self.stk[-1] = top = Entry("I")
        t = top.t
        self.pop1()
        self.ltypes[idx] = t
        st_op = self.emit(self.STORE_OPS[t], idx)
        self._record_or_finalize_amb_local(idx, top, st_op)

    # ---- value computations --------------------------------------------
    def need_top(self, depths):
        """Verify operands occupy the top of stack in order; return their entries."""
        ents = []
        self.settle(depths[-1])
        for e in self.stk[len(self.stk) - len(depths):]:
            ents.append(e)
        start = self.sp() - sum(e.w for e in ents)
        cur = start
        for e, dep in zip(ents, depths):
            if cur != dep:
                raise LiftError("operand depth mismatch: have %d want %d (stack %s)" % (cur, dep, [x.t for x in self.stk]))
            cur += e.w
        return ents

    FOPS = {("add", 32): "FADD", ("sub", 32): "FSUB", ("mul", 32): "FMUL", ("div", 32): "FDIV",
            ("add", 64): "DADD", ("sub", 64): "DSUB", ("mul", 64): "DMUL", ("div", 64): "DDIV"}
    FCONV = {("i2f", 32, 32): "I2F", ("i2f", 32, 64): "I2D", ("i2f", 64, 32): "L2F", ("i2f", 64, 64): "L2D",
             ("f2f", 32, 64): "F2D", ("f2f", 64, 32): "D2F", ("f2i", 32, 32): "F2I", ("f2i", 64, 32): "D2I",
             ("f2i", 32, 64): "F2L", ("f2i", 64, 64): "D2L"}

    def push_fconst(self, depth, e):
        self.ensure_depth(depth)
        if e[2] == "f32":
            self.emit("LDC", "float", struct.unpack("<f", struct.pack("<I", e[1] & 0xFFFFFFFF))[0])
            self.stk.append(Entry("F"))
        else:
            self.emit("LDC", "double", struct.unpack("<d", struct.pack("<Q", e[1] & 0xFFFFFFFFFFFFFFFF))[0])
            self.stk.append(Entry("D"))

    def do_fop(self, depth, expr):
        _, name, bits, a, b = expr
        t = "F" if bits == 32 else "D"
        if name == "xor" and b[0] == "c" and len(b) > 2:
            low = b[1] & 0xFFFFFFFFFFFFFFFF
            neg = ("DNEG", "D") if low == 0x8000000000000000 else ("FNEG", "F") if low & 0xFFFFFFFF == 0x80000000 else None
            if neg is None:
                raise LiftError("float xor with mask %x" % b[1])
            ra = self.conv_src(a)
            self.settle(ra[1])
            top = self.stk[-1]
            if ra[1] != depth or self.sp() - top.w != depth:
                raise LiftError("float negate operand depth")
            self.patch(top, neg[1])
            self.emit(neg[0])
            top.t = neg[1]
            return
        if name == "sqrt":
            ra = self.conv_src(b)
            self.settle(ra[1])
            self.emit("INVOKE", "STATIC", "java/lang/Math", "sqrt", "(D)D")
            return
        ra = self.conv_src(a) if a[0] != "c" else None
        if ra is None:
            raise LiftError("float op with constant lhs")
        if b[0] == "c" and len(b) > 2:
            self.settle(ra[1])
            top = self.stk[-1]
            self.patch(top, t)
            self.push_fconst(self.sp(), b)
        else:
            rb = self.conv_src(b)
            for ent in self.need_top([ra[1], rb[1]]):
                self.patch(ent, t)
        op = self.FOPS.get((name, bits))
        if op is None or ra[1] != depth:
            raise LiftError("float op %s%d at depth %d" % (name, bits, depth))
        self.emit(op)
        self.stk.pop()
        self.stk.pop()
        self.stk.append(Entry(t))

    def do_fx(self, depth, expr):
        _, kind, inner, fb, tb = expr
        src = self.conv_src(inner)
        self.settle(src[1])
        if src[1] != depth:
            raise LiftError("float conversion operand depth %d != %d" % (src[1], depth))
        op = self.FCONV.get((kind, fb, tb))
        if op is None:
            raise LiftError("float conversion %s %d->%d" % (kind, fb, tb))
        top = self.stk[-1]
        if op in ("I2F", "I2D") and top.t == "J":
            self.emit("L2I")
        elif op in ("L2F", "L2D") and top.t == "I":
            self.emit("I2L")
        elif op in ("F2I", "F2L", "F2D"):
            self.patch(top, "F")
        elif op in ("D2I", "D2L", "D2F"):
            self.patch(top, "D")
        self.emit(op)
        self.stk.pop()
        self.stk.append(Entry({"I2F": "F", "I2D": "D", "L2F": "F", "L2D": "D", "F2D": "D", "D2F": "F", "F2I": "I", "D2I": "I",
                               "F2L": "J", "D2L": "J"}[op]))

    def strip_promotion(self, a):
        while a[0] == "fx" and a[1] == "f2f" and a[3] == 32 and a[4] == 64:
            a = a[2]
        return a

    def do_fcmp3(self, depth, expr):
        _, variant, bits, a, b = expr
        t = "F" if bits == 32 else "D"
        ra, rb = self.conv_src(a), self.conv_src(b)
        ents = self.need_top([ra[1], rb[1]])
        if ra[1] != depth:
            raise LiftError("float compare result depth %d != lhs depth %d" % (depth, ra[1]))
        self.patch(ents[0], t)
        self.patch(ents[1], t)
        self.emit(("FCMP" if bits == 32 else "DCMP") + variant)
        self.stk.pop()
        self.stk.pop()
        self.stk.append(Entry("I"))

    def do_lcmp(self, depth, expr):
        _, a, b = expr
        ra, rb = self.conv_src(a), self.conv_src(b)
        ents = self.need_top([ra[1], rb[1]])
        if ra[1] != depth:
            raise LiftError("lcmp result depth %d != lhs depth %d" % (depth, ra[1]))
        self.patch(ents[0], "J")
        self.patch(ents[1], "J")
        self.emit("LCMP")
        self.stk.pop()
        self.stk.pop()
        self.stk.append(Entry("I"))

    def _is_global_pool_ld(self, e):
        return (
            isinstance(e, tuple)
            and e[0] == "ld"
            and len(e) >= 4
            and isinstance(e[1], tuple)
            and e[1][0] == "glob"
            and e[2] == 0
            and e[3] == 64
        )

    def _pool_field_name(self, gaddr):
        fname = "pool_%x" % (gaddr & 0xFFFFFFFF)
        self.pool_fields.add(fname)
        return fname

    def do_push_expr(self, depth, expr, bits):
        k = expr[0]
        if k == "lcmp":
            return self.do_lcmp(depth, expr)
        if k == "fcmp3":
            return self.do_fcmp3(depth, expr)
        if k == "fop":
            return self.do_fop(depth, expr)
        if k == "fx":
            return self.do_fx(depth, expr)
        if k == "c" and len(expr) > 2:
            return self.push_fconst(depth, expr)
        if self._is_global_pool_ld(expr):
            self.ensure_depth(depth)
            fname = self._pool_field_name(expr[1][1])
            self.emit("GETSTATIC", self.pool_owner, fname, "Ljava/lang/Object;")
            self.stk.append(Entry("A"))
            return
        if k in ("t", "x"):
            inner = expr
            while inner[0] in ("t", "x"):
                inner = inner[1]
            if inner[0] == "slot":
                rr = self.read_slot(inner, inner[2])
                if rr and rr[0] == "cs" and rr[1] == depth:
                    return self.do_conv(depth, expr)
        rr = expr
        while rr[0] in ("t", "x"):
            rr = rr[1]
        if rr[0] == "ret" and rr[1] in self.deferred:
            self.materialize(rr[1])
            return
        r = self.read(expr)
        if r is not None:
            if r[0] == "c":
                return self.push_const(depth, r[1], bits)
            if r[0] == "loc":
                return self.push_load(depth, r[1], r[2])
            # copy from stack slot
            return self.push_copy(depth, r[1])
        if k == "glob":
            return self.push_glob(depth, expr)
        if k == "op":
            return self.do_op(depth, expr, bits)
        if k == "x":
            return self.do_conv(depth, expr)
        if k == "t":
            return self.do_conv(depth, expr)
        if k == "ret":
            raise LiftError("unconsumed call result %s" % expr[1])
        raise LiftError("cannot push expression %s" % sym.show(expr))

    def push_glob(self, depth, expr):
        if expr[1] in self.indy:
            self.ensure_depth(depth)
            self.emit("INDYCS", expr[1])
            self.stk.append(Entry("A", None, False, "cs"))
            return
        r = self.ident.get(expr[1])
        self.ensure_depth(depth)
        if r["kind"] == "str":
            self.emit("LDC", "str", r["val"])
            self.stk.append(Entry("A"))
        elif r["kind"] == "class":
            self.emit("LDC", "class", r["name"])
            self.stk.append(Entry("A"))
        else:
            raise LiftError("global %x is %s" % (expr[1], r["kind"]))

    def push_copy(self, depth, k):
        # copy of a stack slot into depth
        if k < depth:
            self.ensure_depth(depth)
        if not self.stk:
            raise LiftError("copy with empty stack")
        top = self.stk[-1]
        sp = self.sp()
        if depth == sp and k == sp - top.w:
            self.emit("DUP2" if top.w == 2 else "DUP")
            self.stk.append(Entry(top.t))
            if top.w == 2:
                self.skip_next = (depth + 1, k + 1)
            return
        raise LiftError("unsupported stack copy %d -> %d (sp=%d types=%s)" % (k, depth, sp, [e.t for e in self.stk]))

    def conv_src(self, e):
        r = self.read(e)
        if r is None or r[0] != "cs":
            raise LiftError("operand not a stack slot: %s" % sym.show(e))
        return r

    def do_conv(self, depth, expr):
        # in-place conversions: sx(S[d]:32 -> 64)=I2L, t32(S[d])=L2I, sx(t8)=I2B ...
        inner = expr
        steps = []
        while inner[0] in ("x", "t"):
            steps.append(inner)
            inner = inner[1]
        src = self.conv_src(inner)
        self.settle(src[1])
        top = self.stk[-1] if self.stk else None
        if top is None or self.sp() - top.w != src[1] or src[1] != depth:
            raise LiftError("conversion operand not at top/dst: %s" % sym.show(expr))
        ops = []
        t = top.t
        for st in reversed(steps):
            if st[0] == "x":
                _, e, fb, tb, sg = st
                if fb == 32 and tb == 64 and sg:
                    ops.append("I2L"); t = "J"
                elif fb == 32 and tb == 64 and not sg:
                    pass
                elif fb == 8 and sg:
                    if t == "J":
                        ops.append("L2I"); t = "I"
                    ops.append("I2B")
                elif fb == 16 and sg:
                    if t == "J":
                        ops.append("L2I"); t = "I"
                    ops.append("I2S")
                elif fb == 16 and not sg:
                    if t == "J":
                        ops.append("L2I"); t = "I"
                    ops.append("I2C")
                else:
                    raise LiftError("unsupported extension %s" % (st,))
            else:
                bits = st[2]
                if bits == 32 and t == "J":
                    ops.append("L2I"); t = "I"
                elif bits == 8:
                    if t == "J":
                        ops.append("L2I"); t = "I"
                    ops.append("I2B")
                elif bits == 16:
                    if t == "J":
                        ops.append("L2I"); t = "I"
                    ops.append("I2S")
        for o in ops:
            self.emit(o)
        if not ops and t == top.t:
            return
        self.stk.pop()
        self.stk.append(Entry(t))

    BIN32 = {"add": "IADD", "sub": "ISUB", "and": "IAND", "or": "IOR", "xor": "IXOR", "mul": "IMUL", "sdiv": "IDIV", "srem": "IREM"}
    BIN64 = {"add": "LADD", "sub": "LSUB", "and": "LAND", "or": "LOR", "xor": "LXOR", "mul": "LMUL", "sdiv": "LDIV", "srem": "LREM"}

    def do_op(self, depth, expr, bits):
        _, name, obits, a, b = expr
        if name in ("shl", "shr", "sar"):
            return self.do_shift(depth, expr)
        if b is not None and is_c(b) and name in self.BIN32:
            ra = self.conv_src(a)
            self.settle(ra[1])
            top = self.stk[-1]
            if ra[1] != depth or self.sp() - top.w != depth:
                raise LiftError("binary constant operand depth")
            sign = (b[1] & mask(obits)) == 1 << (obits - 1)
            if name == "xor" and sign and top.t == ("D" if obits == 64 else "F"):
                self.emit("DNEG" if obits == 64 else "FNEG")
                return
            self.push_const(self.sp(), b[1], obits)
            self.emit((self.BIN64 if obits == 64 else self.BIN32)[name])
            self.stk.pop()
            self.stk.pop()
            self.stk.append(Entry("J" if obits == 64 else "I"))
            return
        if name == "sub" and a is not None and is_c(a) and a[1] == 0:
            rb = self.conv_src(b)
            self.settle(rb[1])
            self.emit("LNEG" if obits == 64 else "INEG")
            return
        if name in ("neg", "not") or b is None:
            ra = self.conv_src(a)
            if name == "neg":
                self.emit("LNEG" if obits == 64 else "INEG")
            else:
                # not x  == x ^ -1
                self.emit("LDC", "long", -1) if obits == 64 else self.emit("LDC", "int", -1)
                self.emit("LXOR" if obits == 64 else "IXOR")
            return
        ra, rb = self.conv_src(a), self.conv_src(b)
        ents = self.need_top([ra[1], rb[1]])
        if ra[1] != depth:
            raise LiftError("binary result depth %d != lhs depth %d" % (depth, ra[1]))
        t = ents[0].t
        self.patch(ents[1], t)
        table = self.BIN64 if obits == 64 else self.BIN32
        if name not in table:
            raise LiftError("binary op %s" % name)
        self.emit(table[name])
        self.stk.pop()
        self.stk.pop()
        self.stk.append(Entry("J" if obits == 64 else "I"))

    def do_shift(self, depth, expr):
        _, name, obits, a, b = expr
        # count: t8(and32(S[x]:32, mask)) or t8(and64(sx(S[x]:32,..), mask))
        cnt = b
        while cnt[0] in ("t", "x"):
            cnt = cnt[1]
        if cnt[0] == "op" and cnt[1] == "and" and is_c(cnt[4]) and cnt[4][1] == obits - 1:
            cnt = cnt[3]
        while cnt[0] in ("t", "x"):
            cnt = cnt[1]
        ra = self.conv_src(a)
        cnt_read = self.read(cnt)
        if cnt_read is not None and cnt_read[0] == "cs":
            rb = cnt_read
        else:
            # count came from a register that was loaded earlier (compiler reused cl): it is the int on top of the stack
            top = self.stk[-1] if self.stk else None
            if top is None or top.t != "I" or len(self.stk) < 2 or self.sp() - top.w != ra[1] + self.stk[-2].w:
                raise LiftError("shift count not on the stack: %s" % sym.show(b))
            rb = ("cs", self.sp() - 1, 32)
        ents = self.need_top([ra[1], rb[1]])
        if ra[1] != depth:
            raise LiftError("shift result depth mismatch")
        op = {("shl", 64): "LSHL", ("shr", 64): "LUSHR", ("sar", 64): "LSHR", ("shl", 32): "ISHL", ("shr", 32): "IUSHR", ("sar", 32): "ISHR"}[(name, obits)]
        self.emit(op)
        self.stk.pop()
        self.stk.pop()
        self.stk.append(Entry("J" if obits == 64 else "I"))


    # ---- stack permutation runs (DUP*, SWAP) -----------------------------
    def copy_step(self, ef):
        """('c', dst_depth, src_depth) for a cs<-cs copy, ('s', a, b) for the swap helper, else None."""
        if ef[0] == "set" and ef[1][0] == "slot" and self.slot_kind(ef[1][1]) == "cs":
            e = ef[2]
            if e[0] == "slot" and self.slot_kind(e[1]) == "cs":
                return ("c", self.fr.depth(ef[1][1]), self.fr.depth(e[1]))
        if ef[0] == "call":
            k = self.kinds.get(ef[1])
            if k and k[0] == "swap" and ef[2][0][0] == "addr" and ef[2][1][0] == "addr":
                a, b = ef[2][0][1], ef[2][1][1]
                if self.slot_kind(a) == "cs" and self.slot_kind(b) == "cs":
                    return ("s", self.fr.depth(a), self.fr.depth(b))
        return None

    @staticmethod
    def dup_candidates(ents):
        """Yield (name, new_entry_order_top_down_indices_pattern) as functions over entries list (bottom..top)."""
        n = len(ents)
        w = [e.w for e in ents]
        out = []
        if n >= 1 and w[-1] == 1:
            out.append(("DUP", lambda E: E + [E[-1]]))
            if n >= 2 and w[-2] == 1:
                out.append(("DUP_X1", lambda E: E[:-2] + [E[-1], E[-2], E[-1]]))
            if n >= 3 and w[-2] == 1 and w[-3] == 1:
                out.append(("DUP_X2", lambda E: E[:-3] + [E[-1], E[-3], E[-2], E[-1]]))
            if n >= 2 and w[-2] == 2:
                out.append(("DUP_X2", lambda E: E[:-2] + [E[-1], E[-2], E[-1]]))
        if n >= 1 and w[-1] == 2:
            out.append(("DUP2", lambda E: E + [E[-1]]))
            if n >= 2 and w[-2] == 1:
                out.append(("DUP2_X1", lambda E: E[:-2] + [E[-1], E[-2], E[-1]]))
            if n >= 2 and w[-2] == 2:
                out.append(("DUP2_X2", lambda E: E[:-2] + [E[-1], E[-2], E[-1]]))
            if n >= 3 and w[-2] == 1 and w[-3] == 1:
                out.append(("DUP2_X2", lambda E: E[:-3] + [E[-1], E[-3], E[-2], E[-1]]))
        if n >= 2 and w[-1] == 1 and w[-2] == 1:
            out.append(("DUP2", lambda E: E + [E[-2], E[-1]]))
            out.append(("SWAP", lambda E: E[:-2] + [E[-1], E[-2]]))
            if n >= 3 and w[-3] == 1:
                out.append(("DUP2_X1", lambda E: E[:-3] + [E[-2], E[-1], E[-3], E[-2], E[-1]]))
                out.append((("DUP2_X1", "POP2"), lambda E: E[:-3] + [E[-2], E[-1], E[-3]]))
                out.append((("DUP_X2", "POP"), lambda E: E[:-3] + [E[-1], E[-3], E[-2]]))
            if n >= 4 and w[-3] == 1 and w[-4] == 1:
                out.append(("DUP2_X2", lambda E: E[:-4] + [E[-2], E[-1], E[-4], E[-3], E[-2], E[-1]]))
            if n >= 3 and w[-3] == 2:
                out.append(("DUP2_X2", lambda E: E[:-3] + [E[-2], E[-1], E[-3], E[-2], E[-1]]))
        return out

    def solve_seg(self, steps, stk):
        """Explain one segment of copy steps as a single JVM stack op over stack `stk` (list of Entry)."""
        maxd = max(max(s[1], s[2]) for s in steps) + 2
        for npop in range(0, len(stk) + 1):
            cur = stk[:len(stk) - npop]
            sp = sum(e.w for e in cur)
            slots = {d: ("o", d) for d in range(0, max(maxd, sp) + 2)}
            for st in steps:
                if st[0] == "c":
                    slots[st[1]] = slots[st[2]]
                else:
                    slots[st[1]], slots[st[2]] = slots[st[2]], slots[st[1]]
            pos = []
            d = 0
            for e in cur:
                pos.append(d)
                d += e.w
            labelled = [(e, pos[i]) for i, e in enumerate(cur)]
            for name, fn in self.dup_candidates(cur):
                new = fn(labelled)
                d = 0
                ok = True
                for (e, orig) in new:
                    if slots.get(d) != ("o", orig):
                        ok = False
                        break
                    d += e.w
                if ok:
                    # all slots below the new extent that were touched must be consistent (already checked); require
                    # that swaps/copies did not write below the extent with foreign data
                    return npop, name, [e for (e, o) in new]
        return None

    def explain_run(self, steps, idx=0, stk=None, memo=None):
        """Segment a run of copy steps into JVM stack ops. Returns list of (npop, name, newentries) or None."""
        if stk is None:
            stk = list(self.stk)
        if idx >= len(steps):
            return []
        if memo is None:
            memo = {}
        key = (idx, tuple(e.t for e in stk))
        if key in memo:
            return memo[key]
        res = None
        for k in range(1, min(8, len(steps) - idx) + 1):
            seg = steps[idx:idx + k]
            sol = self.solve_seg(seg, stk)
            if sol is None:
                continue
            npop, name, newents = sol
            rest_stk = stk[:len(stk) - npop]
            n_keep = 0
            for a, b in zip(rest_stk, newents):
                if a.t == b.t:
                    n_keep += 1
                else:
                    break
            new_stk = rest_stk[:n_keep] + newents[n_keep:]
            tail = self.explain_run(steps, idx + k, new_stk, memo)
            if tail is not None:
                res = [(npop, name, newents)] + tail
                break
        memo[key] = res
        return res

    def rebuild_stack(self, npop, newents):
        # keep ambiguous-constant patch info for untouched bottom entries
        base = list(self.stk)
        n_keep = 0
        # entries that survive unchanged are the common prefix by identity of type/width
        for a, b in zip(base, newents):
            if a.t == b.t:
                n_keep += 1
            else:
                break
        return base[:n_keep] + newents[n_keep:]
    # ---- calls ----------------------------------------------------------
    def do_call(self, ef, effects, i):
        _, target, args, rid = ef
        k = self.kinds.get(target)
        if not k:
            raise LiftError("call to unclassified %x" % (target or 0))
        kind = k[0]
        if kind == "swap":
            a, b = args[0], args[1]
            if a[0] == "addr" and b[0] == "addr":
                da, db = self.fr.depth(a[1]), self.fr.depth(b[1])
                if abs(da - db) == 1 and self.sp() >= 2:
                    self.emit("SWAP")
                    self.stk[-1], self.stk[-2] = self.stk[-2], self.stk[-1]
                    return 0
            raise LiftError("unsupported swap")
        if kind != "jni":
            raise LiftError("unsupported call kind %s (%x)" % (kind, target))
        name = k[1]
        n0 = len(self.ops)
        self.macro_done = False
        consumed = getattr(self, "j_" + self.kind_group(name), self.j_unsupported)(name, args, rid, effects, i)
        n1 = len(self.ops)
        if self.macro_done:
            start = max(0, n1 - 1)
        else:
            start = n0 if n1 > n0 else max(0, n1 - 1)
        self.call_range = (start, n1, self.ops[start] if start < n1 else None)
        return consumed

    @staticmethod
    def kind_group(name):
        if name.startswith("CallStatic"):
            return "static_invoke"
        if name.startswith("CallNonvirtual"):
            return "special_invoke"
        if name.startswith("Call"):
            return "invoke"
        if name.startswith("GetStatic"):
            return "getstatic"
        if name.startswith("SetStatic"):
            return "putstatic"
        if name.startswith("Get") and name.endswith("ArrayRegion"):
            return "array_get"
        if name.startswith("Set") and name.endswith("ArrayRegion"):
            return "array_set"
        if name.startswith("New") and name.endswith("Array") and name != "NewObjectArray":
            return "new_array"
        if name.startswith("Get") and name.endswith("Field"):
            return "getfield"
        if name.startswith("Set") and name.endswith("Field"):
            return "putfield"
        return name

    def j_unsupported(self, name, args, rid, effects, i):
        raise LiftError("unsupported JNI op %s" % name)

    ROTATE_DROP = {(1, 1): ["SWAP", "POP"], (1, 2): ["DUP2_X1", "POP2", "POP"], (2, 1): ["DUP_X2", "POP", "POP2"],
                   (2, 2): ["DUP2_X2", "POP2", "POP2"]}

    def place_result(self, depth, rtype):
        """The call result is already on the JVM stack; dead entries between it and `depth` are dropped from beneath it."""
        self.widen_null(depth)
        if self.sp() < depth:
            raise LiftError("stack gap: sp=%d want push at %d" % (self.sp(), depth))
        wr = wid(rtype)
        while self.sp() > depth:
            below = self.stk[-1]
            if self.sp() - below.w < depth:
                raise LiftError("pop misaligned (depth %d, need %d)" % (self.sp(), depth))
            for o in self.ROTATE_DROP[(below.w, wr)]:
                self.emit(o)
            self.stk.pop()
        self.stk.append(Entry(rtype))

    def consume_result(self, rid, rtype, effects, i):
        """Look at the next effect: if it stores the call result in a stack slot push it, else pop."""
        if rtype == "V":
            return 0
        nxt = effects[i + 1] if i + 1 < len(effects) else None
        if nxt and nxt[0] == "set" and self.slot_kind(nxt[1][1]) == "cs":
            v = nxt[2]
            while v[0] in ("t", "x"):
                v = v[1]
            if v[0] == "ret" and v[1] == rid:
                self.place_result(self.fr.depth(nxt[1][1]), rtype)
                return 1
        if nxt and nxt[0] == "set" and nxt[1][0] == "slot" and nxt[1][1] == self.fr.ret_off:
            v = nxt[2]
            while v[0] in ("t", "x"):
                v = v[1]
            if v[0] == "ret" and v[1] == rid:
                self.stk.append(Entry(rtype))
                self.pending_ret = rid
                return 0
        self.emit("POP2" if wid(rtype) == 2 else "POP")
        return 0

    def pop_operands(self, nrecv, params, args):
        types = ["A"] * nrecv + [jtype(p[0]) for p in params]
        reads = []
        for a in args:
            r = self.read(self.strip_promotion(a))
            if r is None or r[0] != "cs":
                raise LiftError("call operand is not a stack slot: %s" % sym.show(a))
            reads.append(r)
        if len(reads) != len(types):
            raise LiftError("operand count %d != %d" % (len(reads), len(types)))
        if types:
            self.settle(reads[-1][1])
        ents = self.stk[len(self.stk) - len(types):] if types else []
        if len(ents) != len(types):
            raise LiftError("stack underflow for call")
        cur = self.sp() - sum(e.w for e in ents)
        for e, t, r in zip(ents, types, reads):
            if r[1] != cur:
                raise LiftError("call operand depth %d != %d (stack %s)" % (r[1], cur, [x.t for x in self.stk]))
            self.patch(e, t)
            cur += e.w
        if ents and ents[-1].t == "J" and types[-1] == "I" and not ents[-1].amb:
            self.emit("L2I")
            ents[-1].t = "I"
        for _ in types:
            self.stk.pop()

    UNBOX = {("java/lang/Integer", "intValue"), ("java/lang/Long", "longValue"), ("java/lang/Boolean", "booleanValue"),
             ("java/lang/Byte", "byteValue"), ("java/lang/Short", "shortValue"), ("java/lang/Character", "charValue"),
             ("java/lang/Float", "floatValue"), ("java/lang/Double", "doubleValue")}

    def j_invoke(self, name, args, rid, effects, i):
        mid = self.ident.get(args[2][1], "mid") if args[2][0] == "glob" else None
        if mid is None:
            raise LiftError("invoke without cached method id")
        params, ret = parse_desc(mid["sig"])
        recv_entry = self.stk[-1] if self.stk else None
        if mid["cls"] == "java/lang/invoke/MethodHandle" and mid["name"] == "invokeWithArguments":
            return self.indy_macro(args, rid, effects, i, mid, params, ret)
        if recv_entry is not None and recv_entry.tag == "macro" and (mid["cls"], mid["name"]) in self.UNBOX:
            self.pop_operands(1, params, list(args[1:2]) + list(args[3:3 + len(params)]))
            return self.consume_result(rid, jtype(ret[0]), effects, i)
        self.pop_operands(1, params, list(args[1:2]) + list(args[3:3 + len(params)]))
        self.emit("INVOKE", "VIRTUAL?", mid["cls"], mid["name"], mid["sig"])
        return self.consume_result(rid, jtype(ret[0]), effects, i)

    def indy_macro(self, args, rid, effects, i, mid, params, ret):
        idx = None
        for k in range(len(self.ops) - 1, self.block_op0 - 1, -1):
            if self.ops[k][0] == "INDYCS":
                idx = k
                break
        if idx is None:
            raise LiftError("invokeWithArguments without call-site marker")
        site = self.indy.get(self.ops[idx][1])
        if site is None:
            raise LiftError("unknown indy site %x" % self.ops[idx][1])
        sparams, sret = parse_desc(site["desc"])
        mark = None
        for m in reversed(self.array_marks):
            if m["len_op"] is not None and self.block_op0 <= m["len_op"] < idx and m["n"] == len(sparams):
                mark = m
                break
        if mark is None:
            raise LiftError("no argument array for indy %s %s" % (site["name"], site["desc"]))
        del self.ops[mark["len_op"]:]
        self.array_marks = [m for m in self.array_marks if m["len_op"] is not None and m["len_op"] < mark["len_op"]]
        self.stk = list(mark["stack"])
        types = [jtype(p[0]) for p in sparams]
        need = len(types)
        total = sum(wid(t) for t in types)
        w = 0
        k = len(self.stk)
        while w < total and k > 0:
            k -= 1
            w += self.stk[k].w
        if w != total or len(self.stk) - k != need:
            raise LiftError("indy argument layout mismatch for %s (stack %s)" % (site["desc"], [e.t for e in self.stk]))
        for e, t in zip(self.stk[k:], types):
            self.patch(e, t)
        del self.stk[k:]
        bsm = site["bsm"]
        self.emit("INVOKEDYNAMIC", site["name"], site["desc"], bsm[0], bsm[1], bsm[2], site.get("bsm_args", []))
        rtype = jtype(sret[0])
        if rtype == "V":
            nxt = effects[i + 1] if i + 1 < len(effects) else None
            if nxt and nxt[0] == "set" and self.slot_kind(nxt[1][1]) == "cs":
                v = nxt[2]
                while v[0] in ("t", "x"):
                    v = v[1]
                if v[0] == "ret" and v[1] == rid:
                    return 1
            return 0
        res = self.consume_result(rid, rtype, effects, i)
        self.macro_done = True
        if res and self.stk:
            self.stk[-1].tag = "macro"
        return res

    def j_static_invoke(self, name, args, rid, effects, i):
        mid = self.ident.get(args[2][1], "mid")
        params, ret = parse_desc(mid["sig"])
        self.pop_operands(0, params, list(args[3:3 + len(params)]))
        self.emit("INVOKE", "STATIC", mid["cls"], mid["name"], mid["sig"])
        return self.consume_result(rid, jtype(ret[0]), effects, i)

    def j_special_invoke(self, name, args, rid, effects, i):
        mid = self.ident.get(args[3][1], "mid")
        params, ret = parse_desc(mid["sig"])
        self.pop_operands(1, params, list(args[1:2]) + list(args[4:4 + len(params)]))
        self.emit("INVOKE", "SPECIAL", mid["cls"], mid["name"], mid["sig"])
        return self.consume_result(rid, jtype(ret[0]), effects, i)

    def j_AllocObject(self, name, args, rid, effects, i):
        cls = args[1]
        c = self.ident.get(cls[1], "class") if cls[0] == "glob" else None
        if c is None:
            raise LiftError("AllocObject without class")
        nxt = effects[i + 1] if i + 1 < len(effects) else None
        if nxt and nxt[0] == "set" and self.slot_kind(nxt[1][1]) == "cs":
            self.ensure_depth(self.fr.depth(nxt[1][1]))
            self.emit("NEW", c["name"])
            self.stk.append(Entry("A"))
            return 1
        # 允许 NewObject 结果先暂存于 temp slot，随后再在后几条指令内写入 cs 槽
        for j in range(i + 1, min(len(effects), i + 5)):
            ef_j = effects[j]
            if ef_j[0] == "set" and ef_j[1][0] == "slot" and self.slot_kind(ef_j[1][1]) == "cs":
                v = ef_j[2]
                while isinstance(v, tuple) and v[0] in ("t", "x"):
                    v = v[1]
                if v[0] == "ret" and v[1] == rid:
                    self.ensure_depth(self.fr.depth(ef_j[1][1]))
                    self.emit("NEW", c["name"])
                    self.stk.append(Entry("A"))
                    return 0
        # 兜底：若下一条未直接写 cs，则压入当前栈顶并标记 deferred，待后续读取 slot_copy
        self.emit("NEW", c["name"])
        self.stk.append(Entry("A"))
        self.pending_new = rid
        return 0

    def j_getfield(self, name, args, rid, effects, i):
        fid = self.ident.get(args[2][1], "fid")
        self.pop_operands(1, [], args[1:2])
        self.emit("GETFIELD", fid["cls"], fid["name"], fid["sig"])
        return self.consume_result(rid, jtype(fid["sig"][0]), effects, i)

    def j_putfield(self, name, args, rid, effects, i):
        fid = self.ident.get(args[2][1], "fid")
        self.pop_operands(1, [fid["sig"]], [args[1], args[3]])
        self.emit("PUTFIELD", fid["cls"], fid["name"], fid["sig"])
        return 0

    def j_getstatic(self, name, args, rid, effects, i):
        fid = self.ident.get(args[2][1], "fid")
        self.emit("GETSTATIC", fid["cls"], fid["name"], fid["sig"])
        return self.consume_result(rid, jtype(fid["sig"][0]), effects, i)

    def j_putstatic(self, name, args, rid, effects, i):
        fid = self.ident.get(args[2][1], "fid")
        self.pop_operands(0, [fid["sig"]], [args[3]])
        self.emit("PUTSTATIC", fid["cls"], fid["name"], fid["sig"])
        return 0

    ARR = {"Boolean": ("B", "I", 4), "Byte": ("B", "I", 8), "Char": ("C", "I", 5), "Short": ("S", "I", 9), "Int": ("I", "I", 10),
           "Long": ("L", "J", 11), "Float": ("F", "F", 6), "Double": ("D", "D", 7)}

    def j_array_get(self, name, args, rid, effects, i):
        tn = name[3:-11]
        code, vt, _ = self.ARR[tn]
        buf = args[4]
        if buf[0] != "addr":
            raise LiftError("array region buffer is not a stack slot")
        ra, ri = self.read(args[1]), self.read(args[2])
        if ra is None or ri is None or ra[0] != "cs" or ri[0] != "cs":
            raise LiftError("array load operands not on the stack")
        self.need_top([ra[1], ri[1]])
        self.stk.pop()
        self.stk.pop()
        self.emit(code + "ALOAD")
        self.stk.append(Entry(vt))
        return 0

    def j_array_set(self, name, args, rid, effects, i):
        tn = name[3:-11]
        code, vt, _ = self.ARR[tn]
        buf = args[4]
        if buf[0] != "addr":
            raise LiftError("array region buffer is not a stack slot")
        ra, ri = self.read(args[1]), self.read(args[2])
        if ra is None or ri is None or ra[0] != "cs" or ri[0] != "cs":
            raise LiftError("array store operands not on the stack")
        if self.slot_kind(buf[1]) == "cs":
            dv = self.fr.depth(buf[1])
            ents = self.need_top([ra[1], ri[1], dv])
            self.patch(ents[2], vt)
            for _ in range(3):
                self.stk.pop()
            self.emit(code + "ASTORE")
            return 0
        # Clang 可能把 char/byte/int 元素先写入未对齐的栈临时槽 S[a6]:16，再传入 &S[a6]
        src_expr = None
        for k_idx in range(i - 1, -1, -1):
            ef_p = effects[k_idx]
            if ef_p[0] == "set" and ef_p[1][0] == "slot" and ef_p[1][1] == buf[1]:
                src_expr = ef_p[2]
                break
        if src_expr is not None:
            sr = self.read(src_expr)
            if sr is not None and sr[0] == "cs":
                ents = self.need_top([ra[1], ri[1], sr[1]])
                self.patch(ents[2], vt)
                for _ in range(3):
                    self.stk.pop()
                self.emit(code + "ASTORE")
                return 0
            if sr is not None and sr[0] == "c":
                self.need_top([ra[1], ri[1]])
                self.push_const(self.sp(), sr[1], 64 if vt == "J" else 32)
                self.patch(self.stk[-1], vt)
                for _ in range(3):
                    self.stk.pop()
                self.emit(code + "ASTORE")
                return 0
        raise LiftError("array store operands not on the stack")

    def j_BAStore(self, name, args, rid, effects, i):
        self.pop_operands(1, ["I", "I"], [args[1], args[2], args[3]])
        self.emit("BASTORE")
        return 0

    def j_BALoad(self, name, args, rid, effects, i):
        self.pop_operands(1, ["I"], [args[1], args[2]])
        self.emit("BALOAD")
        return self.consume_result(rid, "I", effects, i)

    def j_new_array(self, name, args, rid, effects, i):
        tn = name[3:-5]
        _, _, tcode = self.ARR[tn]
        self.pop_operands(1, [], [args[1]])
        self.stk.append(Entry("I"))
        self.stk.pop()
        self.emit("NEWARRAY", tcode)
        return self.consume_result(rid, "A", effects, i)

    def j_Throw(self, name, args, rid, effects, i):
        r = self.read(self.strip_promotion(args[1]))
        if r is not None and r[0] == "loc":
            self.emit("ALOAD", r[1])
            self.emit("ATHROW")
            self.block_returned = True
            return 0
        self.pop_operands(1, [], [args[1]])
        self.emit("ATHROW")
        self.block_returned = True
        return 0

    def j_MonitorEnter(self, name, args, rid, effects, i):
        self.pop_operands(1, [], [args[1]])
        self.emit("MONITORENTER")
        return 0

    def j_MonitorExit(self, name, args, rid, effects, i):
        self.pop_operands(1, [], [args[1]])
        self.emit("MONITOREXIT")
        return 0

    def j_CurrentTimeMillis(self, name, args, rid, effects, i):
        self.emit("INVOKE", "STATIC", "java/lang/System", "currentTimeMillis", "()J")
        return self.consume_result(rid, "J", effects, i)

    def j_DRem(self, name, args, rid, effects, i):
        self.pop_operands(0, ["D", "D"], list(args[:2]))
        self.emit("DREM")
        return self.consume_result(rid, "D", effects, i)

    def j_FRem(self, name, args, rid, effects, i):
        self.pop_operands(0, ["F", "F"], list(args[:2]))
        self.emit("FREM")
        return self.consume_result(rid, "F", effects, i)

    def j_SetObjectArrayElement(self, name, args, rid, effects, i):
        self.pop_operands(3, [], [args[1], args[2], args[3]])
        self.emit("AASTORE")
        return 0

    def j_GetObjectArrayElement(self, name, args, rid, effects, i):
        self.pop_operands(2, [], [args[1], args[2]])
        self.emit("AALOAD")
        return self.consume_result(rid, "A", effects, i)

    def j_GetArrayLength(self, name, args, rid, effects, i):
        self.pop_operands(1, [], [args[1]])
        self.emit("ARRAYLENGTH")
        return self.consume_result(rid, "I", effects, i)

    def j_NewObjectArray(self, name, args, rid, effects, i):
        c = self.ident.get(args[2][1], "class") if args[2][0] == "glob" else None
        if c is None:
            raise LiftError("NewObjectArray without class")
        lenent = self.stk[-1] if self.stk else None
        n = None
        if lenent is not None and lenent.op is not None and self.ops[lenent.op][:2] == ["LDC", "int"]:
            n = self.ops[lenent.op][2]
        len_op = lenent.op if lenent is not None else None
        self.pop_operands(1, [], [args[1]])
        if n is not None and c["name"] == "java/lang/Object":
            self.array_marks.append({"len_op": len_op, "n": n, "stack": list(self.stk)})
        self.emit("ANEWARRAY", c["name"])
        return self.consume_result(rid, "A", effects, i)

    @staticmethod
    def _expr_has_ret(obj, rid):
        if isinstance(obj, tuple):
            if len(obj) >= 2 and obj[0] == "ret" and obj[1] == rid:
                return True
            return any(Stackifier._expr_has_ret(x, rid) for x in obj)
        if isinstance(obj, list):
            return any(Stackifier._expr_has_ret(x, rid) for x in obj)
        return False

    def rid_used_later(self, rid, effects, i, blk=None):
        for ef in effects[i + 1:]:
            if self._expr_has_ret(ef, rid):
                return True
        t = self.cur_term
        return t is not None and self._expr_has_ret(t, rid)

    def j_IsInstanceOf(self, name, args, rid, effects, i):
        cls = self.ident.get(args[2][1], "class") if args[2][0] == "glob" else None
        if cls is None:
            raise LiftError("IsInstanceOf without class constant")
        r = self.read(args[1])
        if r is None or r[0] != "cs":
            raise LiftError("IsInstanceOf operand not on stack")
        if not self.rid_used_later(rid, effects, i):
            self.settle(r[1])
            if self.stk and self.stk[-1].tag == "macro":
                return 0
            self.emit("CHECKCAST", cls["name"])
            return 0
        self.deferred[rid] = ("instanceof", cls["name"], r[1])
        return 0

    def j_IsSameObject(self, name, args, rid, effects, i):
        ra, rb = self.read(args[1]), self.read(args[2])
        if ra is None or ra[0] != "cs":
            raise LiftError("IsSameObject operand a not on stack")
        if rb is None or not (rb[0] == "cs" or (rb[0] == "c" and rb[1] == 0)):
            raise LiftError("IsSameObject operand b unsupported")
        self.deferred[rid] = ("same", ra[1], rb)
        return 0

    def materialize(self, rid):
        """Emit the deferred boolean producer, leaving an int on the stack."""
        d = self.deferred.pop(rid)
        if d[0] == "instanceof":
            self.settle(d[2])
            e = self.pop1()
            self.emit("INSTANCEOF", d[1])
            self.stk.append(Entry("I"))
        else:
            raise LiftError("cannot materialize %s as a value" % d[0])

    # ---- terminators ----------------------------------------------------
    def do_branch(self, term):
        _, cond, tt, ft = term
        _, cc, fl = cond
        kind, bits, a, b = fl[0], fl[1], fl[2], fl[3] if len(fl) > 3 else None
        aa = a
        while aa[0] in ("t", "x"):
            aa = aa[1]
        if aa[0] == "ret" and aa[1] in self.deferred and (b is None or (is_c(b) and b[1] == 0) or a == b):
            d = self.deferred[aa[1]]
            if cc not in ("e", "ne"):
                raise LiftError("deferred compare cc %s" % cc)
            if d[0] == "instanceof":
                self.materialize(aa[1])
                return "IFEQ" if cc == "e" else "IFNE"
            # same-object
            self.deferred.pop(aa[1])
            _, da, db = d
            if db[0] == "c":
                self.settle(da)
                self.pop1()
                return ("IFNONNULL" if cc == "e" else "IFNULL")
            ents = self.need_top([da, db[1]])
            self.stk.pop()
            self.stk.pop()
            return ("IF_ACMPNE" if cc == "e" else "IF_ACMPEQ")
        ra = self.read(a)
        rb = self.read(b) if b is not None else ("c", 0, None)
        if kind == "test" and a == b:
            rb = ("c", 0, None)
        if ra is None or ra[0] not in ("cs", "loc"):
            raise LiftError("branch operand not on stack: %s" % sym.show(a))
        if ra[0] == "loc":
            self.push_load(self.sp(), ra[1], bits)
            ra = ("cs", self.sp() - self.stk[-1].w, bits)
        if rb[0] == "c" and rb[1] == 0:
            self.settle(ra[1])
            top = self.stk[-1]
            if self.sp() - top.w != ra[1]:
                raise LiftError("branch operand not at top")
            if bits == 64:
                if top.t == "J":
                    self.emit("LCONST_0")
                    self.emit("LCMP")
                    self.pop1()
                    return CC_IF[cc]
                op = {"e": "IFNULL", "ne": "IFNONNULL"}.get(cc)
                if op is None:
                    raise LiftError("64-bit compare cc %s" % cc)
            else:
                op = CC_IF[cc]
            self.pop1()
            return op
        if bits != 64 and rb[0] in ("c", "loc"):
            self.settle(ra[1])
            if self.sp() - self.stk[-1].w != ra[1]:
                raise LiftError("branch operand not at top")
            if rb[0] == "c":
                self.push_const(self.sp(), rb[1], bits)
            else:
                self.push_load(self.sp(), rb[1], bits)
            rb = ("cs", self.sp() - 1, bits)
        if bits == 64 and rb[0] == "c":
            self.settle(ra[1])
            top = self.stk[-1]
            if self.sp() - top.w != ra[1]:
                raise LiftError("branch operand not at top")
            if top.t == "J":
                self.push_const(self.sp(), rb[1], 64)
                self.emit("LCMP")
                self.stk.pop()
                self.stk.pop()
                return CC_IF[cc]
        if rb[0] == "cs":
            ents = self.need_top([ra[1], rb[1]])
            if bits == 64:
                if ents[0].t == "J" or ents[1].t == "J":
                    self.patch(ents[0], "J")
                    self.patch(ents[1], "J")
                    self.emit("LCMP")
                    self.stk.pop()
                    self.stk.pop()
                    return CC_IF[cc]
                op = {"e": "IF_ACMPEQ", "ne": "IF_ACMPNE"}.get(cc)
                if op is None:
                    raise LiftError("64-bit compare cc %s" % cc)
            else:
                op = CC_ICMP[cc]
            self.stk.pop()
            self.stk.pop()
            return op
        raise LiftError("branch shape %s %s" % (sym.show(a), sym.show(b) if b else ""))

    # ---- stack liveness: what a successor really reads from the stack -----
    def cs_reads(self, e, out):
        if not isinstance(e, tuple) or not e:
            return
        if e[0] in ("slot", "addr"):
            if self.slot_kind(e[1]) == "cs":
                out.add(e[1])
            return
        for x in e[1:]:
            if isinstance(x, tuple):
                self.cs_reads(x, out)
            elif isinstance(x, list):
                for y in x:
                    self.cs_reads(y, out)

    def block_live_in(self, blk, live_out):
        """Backward scan: a store into a dead stack slot does not make its sources live (scratch copies of DUP/SWAP)."""
        live = set(live_out)
        t = blk.term
        if t[0] in ("br", "ret"):
            self.cs_reads(t[1], live)
        for ef in reversed(blk.effects):
            if ef[0] == "set":
                dst = ef[1]
                if dst[0] == "slot" and self.slot_kind(dst[1]) == "cs":
                    if dst[1] not in live:
                        continue
                    live.discard(dst[1])
                self.cs_reads(ef[2], live)
            elif ef[0] == "call":
                k = self.kinds.get(ef[1])
                if k and k[0] == "swap" and ef[2][0][0] == "addr" and ef[2][1][0] == "addr":
                    a, b = ef[2][0][1], ef[2][1][1]
                    if a in live or b in live:
                        live.add(a)
                        live.add(b)
                    continue
                for arg in ef[2]:
                    self.cs_reads(arg, live)
        return live

    def compute_live(self):
        succ = {}
        for a, blk in self.blocks.items():
            t = blk.term
            succ[a] = [t[1]] if t[0] == "jmp" else [t[2], t[3]] if t[0] == "br" else []
        live = {a: set() for a in self.blocks}
        changed = True
        while changed:
            changed = False
            for a, blk in self.blocks.items():
                out = set()
                for s in succ[a]:
                    out |= live.get(s, set())
                new = self.block_live_in(blk, out)
                if new != live[a]:
                    live[a] = new
                    changed = True
        self.live_in = live

    def need_units(self, s):
        offs = self.live_in.get(s)
        if not offs:
            return 0
        return max(self.fr.depth(o) for o in offs) + 1

    def trim_stack(self, s):
        need = self.need_units(s)
        stk = list(self.stk)
        pos = self.sp()
        while stk and pos - stk[-1].w >= need:
            pos -= stk.pop().w
        return stk

    def edge_pops(self, s):
        need = self.need_units(s)
        pops = []
        pos = self.sp()
        for e in reversed(self.stk):
            if pos - e.w < need:
                break
            pos -= e.w
            pops.append("POP2" if e.w == 2 else "POP")
        return pops

    def new_stub(self):
        self.stubs += 1
        return (1 << 41) + self.stubs

    # ---- driver ---------------------------------------------------------
    def run(self):
        self.compute_live()
        order = deque([self.entry])
        done = set()
        errors = []
        while order:
            a = order.popleft()
            if a in done or a not in self.blocks:
                continue
            done.add(a)
            blk = self.blocks[a]
            self.new_stack(self.entry_stack.get(a, []))
            self.ltypes = dict(self.entry_ltypes.get(a, self.param_ltypes))
            self.emit("LABEL", a)
            self.block_op0 = len(self.ops)
            self.call_range = None
            self.call_end = -1
            self.block_returned = False
            self.cur_blk_addr = a
            try:
                self.run_block(blk)
            except LiftError as ex:
                errors.append((a, str(ex) + " || " + " ; ".join(getattr(ex, "ctx", None) or [])))
                self.emit("ERROR", a, str(ex))
                order.extend(self.extra_order)
                self.extra_order = []
                continue
            self.exit_stack[a] = list(self.stk)
            order.extend(self.extra_order)
            self.extra_order = []
            if self.block_returned:
                continue
            t = blk.term
            succs = [t[1]] if t[0] == "jmp" else [t[2], t[3]] if t[0] == "br" else []
            for s in succs:
                trimmed = self.trim_stack(s)
                self.entry_ltypes.setdefault(s, dict(self.ltypes))
                if s not in self.entry_stack:
                    self.entry_stack[s] = trimmed
                elif [e.w for e in self.entry_stack[s]] != [e.w for e in trimmed]:
                    have = self.entry_stack[s]
                    resolved_amb = False
                    if len(have) == len(trimmed):
                        resolved_amb = True
                        need_rerun = False
                        for h, tr in zip(have, trimmed):
                            if h.w == tr.w:
                                continue
                            if tr.amb and tr.t == "A" and tr.w == 1 and tr.w != h.w and h.t in ("J", "D"):
                                self.patch(tr, h.t)
                                if tr.op is not None and s == t[1]:
                                    pass
                            elif h.amb and h.t == "A" and h.w == 1 and tr.t in ("J", "D"):
                                self.patch(h, tr.t)
                                if s in done:
                                    need_rerun = True
                            else:
                                resolved_amb = False
                                break
                        if resolved_amb and need_rerun and not getattr(self, "_reran_wide", False):
                            # 记录提示后整体重跑一次（仅触发于极少数 0/0L 跨边合流函数）
                            self._need_wide_rerun = True
                    if not resolved_amb:
                        errors.append((a, "stack shape mismatch entering %x: have %s, edge brings %s" % (
                            s, [(e.t, e.w) for e in have], [(e.t, e.w) for e in trimmed])))
                order.append(s)
        self.build_try_table()
        return self.ops, errors

    @staticmethod
    def fill_gaps(spans, ops):
        """The original try range is contiguous: join two call ranges of the same handler across straight-line code
        (implicit exceptions such as NPE on the instructions in between must reach the same handler)."""
        flow = ("LABEL", "GOTO", "ATHROW", "RETURN", "IRETURN", "LRETURN", "FRETURN", "DRETURN", "ARETURN")
        out = []
        for sp in spans:
            if out and out[-1][2] == sp[2] and sp[0] >= out[-1][1]:
                gap = ops[out[-1][1]:sp[0]]
                inner = [x for x in spans if x is not sp and x[2] != sp[2] and x[0] < sp[0] and x[1] > out[-1][1]]
                if not inner and all(op[0] not in flow and not op[0].startswith("IF") for op in gap):
                    out[-1] = [out[-1][0], sp[1], sp[2]]
                    continue
            out.append(list(sp))
        return out

    def build_try_table(self):
        """Replace EXC markers by [start, end, handler label, class] entries over op indices."""
        ops = []
        spans = []
        kept_before = []
        for old, op in enumerate(self.ops):
            kept_before.append(len(ops))
            if op[0] == "EXC":
                s, e, obj = op[2], op[3], op[4]
                if not (s < e <= old and s < len(self.ops) and self.ops[s] is obj):
                    s, e = max(0, old - 1), old
                start, end = kept_before[s], kept_before[e]
                if end > start:
                    if spans and spans[-1][1] == start and spans[-1][2] == op[1]:
                        spans[-1][1] = end
                    else:
                        spans.append([start, end, op[1]])
            else:
                ops.append(op)
        self.ops = ops
        spans = self.fill_gaps(spans, ops)
        for start, end, d in spans:
            for cls, handler in self.dispatches[d]:
                self.try_table.append([start, end, handler, cls])

    def run_block(self, blk):
        try:
            self._run_block(blk)
        except LiftError as ex:
            ex.ctx = getattr(self, "cur_ctx", None)
            raise

    def _run_block(self, blk):
        self.cur_term = blk.term
        effects = blk.effects
        i = 0
        returned = False
        self.skip_next = None
        while i < len(effects):
            ef = effects[i]
            k = ef[0]
            self.cur_ctx = [sym.show_effect(x) if x[0] in ("set", "call", "let") else str(x) for x in effects[max(0, i - 4):i + 4]]
            self.cur_idx = i
            if self.skip_next is not None:
                sd, sk = self.skip_next
                self.skip_next = None
                if k == "set" and ef[1][0] == "slot" and self.slot_kind(ef[1][1]) == "cs" and self.fr.depth(ef[1][1]) == sd:
                    r = self.read(ef[2])
                    if r and r[0] == "cs" and r[1] == sk:
                        i += 1
                        continue
            cs_step = self.copy_step(ef)
            if cs_step is not None:
                j = i
                steps = []
                while j < len(effects):
                    st = self.copy_step(effects[j])
                    if st is None:
                        break
                    steps.append(st)
                    j += 1
                sol = self.explain_run(steps)
                if sol is None:
                    for cand_idx in range(len(self.stk) - 1, -1, -1):
                        cand = self.stk[cand_idx]
                        if cand.amb and cand.t == "A" and cand.op is not None and self.ops[cand.op][:2] == ["LDC", "null"]:
                            trial_stk = list(self.stk)
                            trial_stk[cand_idx] = Entry("J", cand.op, True)
                            if self.explain_run(steps, stk=trial_stk) is not None:
                                self.patch(cand, "J")
                                cand.amb = True
                                sol = self.explain_run(steps)
                                break
                if sol is None:
                    raise LiftError("stack permutation not recognised: %s stack %s at %s" % (
                        steps, [(e.t, e.w) for e in self.stk], [sym.show_effect(x) for x in effects[i:j]]))
                for npop, name, newents in sol:
                    for _ in range(npop):
                        e = self.pop1()
                        self.emit("POP2" if e.w == 2 else "POP")
                    if isinstance(name, tuple):
                        for sub_op in name:
                            self.emit(sub_op)
                    else:
                        self.emit(name)
                    self.stk = self.rebuild_stack(npop, newents)
                i = j
                continue
            if k == "set":
                dst, expr = ef[1], ef[2]
                if self._is_global_pool_ld(dst):
                    fname = self._pool_field_name(dst[1][1])
                    r = self.read(expr)
                    if r is not None and r[0] == "cs":
                        self.settle(r[1])
                        self.pop1()
                    elif r is not None and r[0] == "loc":
                        self.push_load(self.sp(), r[1], 64)
                        self.pop1()
                    elif r is not None and r[0] == "c" and r[1] == 0:
                        self.emit("ACONST_NULL")
                    else:
                        raise LiftError("pool store source not a stack slot: %s" % sym.show(expr))
                    self.emit("PUTSTATIC", self.pool_owner, fname, "Ljava/lang/Object;")
                    i += 1
                    continue
                if dst[0] != "slot":
                    raise LiftError("store to %s" % dst[0])
                off, bits = dst[1], dst[2]
                if off == self.fr.ret_off:
                    self.do_return(expr)
                    returned = True
                    break
                sk = self.slot_kind(off)
                if sk == "loc":
                    self.do_store(self.fr.local_index(off), expr, bits)
                elif sk == "cs":
                    self.do_push_expr(self.fr.depth(off), expr, bits)
                else:
                    if expr[0] == "lcmp":
                        # 临时槽接收 LCMP 结果时先压栈执行 LCMP，再存入合成局部变量
                        ra, rb = self.conv_src(expr[1]), self.conv_src(expr[2])
                        ents = self.need_top([ra[1], rb[1]])
                        self.patch(ents[0], "J")
                        self.patch(ents[1], "J")
                        self.emit("LCMP")
                        self.stk.pop()
                        self.stk.pop()
                        self.stk.append(Entry("I"))
                        idx = self.temp_locals.get(off)
                        if idx is None:
                            idx = self.temp_base + 2 * len(self.temp_locals)
                            self.temp_locals[off] = idx
                        self.ltypes[idx] = "I"
                        self.emit("ISTORE", idx)
                        self.stk.pop()
                        i += 1
                        continue
                    self.do_temp_store(off, bits, expr)
                i += 1
            elif k == "call":
                consumed = self.do_call(ef, effects, i)
                i += 1 + consumed
                self.call_end = i
                if self.block_returned:
                    while i < len(effects) and effects[i][0] == "exc":
                        ex_ef = effects[i]
                        gap = effects[self.call_end:i]
                        if 0 <= i - self.call_end <= 3 and self.call_range is not None and not any(
                                x[0] == "set" and x[1][0] == "slot" and self.slot_kind(x[1][1]) == "loc" for x in gap):
                            rng = self.call_range
                            self.emit("EXC", ex_ef[1], rng[0], rng[1], rng[2])
                            for _, h in self.dispatches[ex_ef[1]]:
                                if h not in self.entry_stack:
                                    self.entry_stack[h] = [Entry("A")]
                                    self.entry_ltypes.setdefault(h, dict(self.ltypes))
                                    self.extra_order.append(h)
                        i += 1
                    returned = True
                    break
            elif k == "exc":
                gap = effects[self.call_end:i] if self.call_end >= 0 else []
                if 0 <= i - self.call_end <= 3 and self.call_range is not None and not any(
                        x[0] == "set" and x[1][0] == "slot" and self.slot_kind(x[1][1]) == "loc" for x in gap):
                    rng = self.call_range
                    self.emit("EXC", ef[1], rng[0], rng[1], rng[2])
                    for _, h in self.dispatches[ef[1]]:
                        if h not in self.entry_stack:
                            self.entry_stack[h] = [Entry("A")]
                            self.entry_ltypes.setdefault(h, dict(self.ltypes))
                            self.extra_order.append(h)
                else:
                    self.stray_exc += 1
                    if len(self.stray_samples) < 400:
                        self.stray_samples.append([sym.show_effect(x) if x[0] in ("set", "call") else str(x)
                                                   for x in effects[max(0, i - 3):i + 2]])
                i += 1
            elif k in ("let",):
                i += 1
            else:
                raise LiftError("effect %s" % (ef,))
        t = blk.term
        if returned:
            self.block_returned = True
            return
        if t[0] == "jmp":
            for p in self.edge_pops(t[1]):
                self.emit(p)
            self.emit("GOTO", t[1])
        elif t[0] == "br":
            op = self.do_branch(t)
            pops_t, pops_f = self.edge_pops(t[2]), self.edge_pops(t[3])
            stub = self.new_stub() if pops_t else t[2]
            self.emit(op, stub)
            for p in pops_f:
                self.emit(p)
            self.emit("GOTO", t[3])
            if pops_t:
                self.emit("LABEL", stub)
                for p in pops_t:
                    self.emit(p)
                self.emit("GOTO", t[2])
        elif t[0] == "ret":
            if self.ret == "V":
                self.emit("RETURN")
            else:
                raise LiftError("epilogue reached without return value")
        else:
            raise LiftError("terminator %s" % t[0])

    def do_return(self, expr):
        if self.ret == "V":
            self.emit("RETURN")
            return
        rr = expr
        while rr[0] in ("t", "x"):
            rr = rr[1]
        if rr[0] == "ret" and getattr(self, "pending_ret", None) == rr[1]:
            top = self.stk[-1]
            self.patch(top, self.ret)
            self.emit({"I": "IRETURN", "J": "LRETURN", "F": "FRETURN", "D": "DRETURN", "A": "ARETURN"}[self.ret])
            self.stk.pop()
            self.pending_ret = None
            return
        r = self.read(expr)
        if r is not None and r[0] == "c":
            bits = 64 if self.ret in ("J", "D", "A") else 32
            self.push_const(self.sp(), r[1], bits)
            top = self.stk[-1]
            self.patch(top, self.ret)
            self.emit({"I": "IRETURN", "J": "LRETURN", "F": "FRETURN", "D": "DRETURN", "A": "ARETURN"}[self.ret])
            self.stk.pop()
            return
        if r is not None and r[0] == "loc":
            self.push_load(self.sp(), r[1], 64 if self.ret in ("J", "D", "A") else 32)
            self.patch(self.stk[-1], self.ret)
            self.emit({"I": "IRETURN", "J": "LRETURN", "F": "FRETURN", "D": "DRETURN", "A": "ARETURN"}[self.ret])
            self.stk.pop()
            return
        if r is None or r[0] != "cs":
            raise LiftError("return value not a stack slot: %s" % sym.show(expr))
        self.settle(r[1])
        top = self.stk[-1]
        if self.sp() - top.w != r[1]:
            raise LiftError("return value not at top")
        self.patch(top, self.ret)
        self.emit({"I": "IRETURN", "J": "LRETURN", "F": "FRETURN", "D": "DRETURN", "A": "ARETURN"}[self.ret])
        self.stk.pop()
