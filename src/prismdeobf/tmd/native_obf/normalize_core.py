from . import sym_core as sym
from .sym_core import is_c, const, simp, trunc, ext, eval_cc, width, mask, sx

PLUMB_KINDS = {"plumb", "excheck", "exoccur", "exclear", "exit", "lazy_class", "lazy_method", "lazy_smethod", "lazy_field",
               "lazy_sfield", "unknown_lazy"}
ASSUME_ZERO_KINDS = {"plumb", "excheck", "exoccur", "exclear", "lazy_class", "lazy_method", "lazy_smethod", "lazy_field",
                     "lazy_sfield"}


def kind_of(kinds, target):
    k = kinds.get(target)
    return k[0] if k else "?"


class Frame:
    def __init__(self):
        self.ret_off = 0x18
        self.zmin = None
        self.zmax = None
        self.local0 = None
        self.params = {}   # local slot offset -> arg source slot offset

    def is_jv(self, off):
        return self.zmin is not None and self.zmin <= off <= self.zmax and off % 8 == 0

    def depth(self, off):
        return (self.zmax - off) // 8

    def local_index(self, off):
        return (self.local0 - off) // 8

    @property
    def nstack(self):
        return (self.zmax - self.local0) // 8 if self.local0 is not None else None


def detect_frame(blocks, entry, nparams=None, void=False):
    """Frame layout: zero-initialised jvalue region and the arg->local copies."""
    fr = Frame()
    if void:
        fr.ret_off = None
    zs = []
    todo = [entry]
    seen = set()
    order = []
    while todo:
        a = todo.pop(0)
        if a in seen or a not in blocks:
            continue
        seen.add(a)
        order.append(a)
        t = blocks[a].term
        if t[0] == "jmp":
            todo.append(t[1])
        elif t[0] == "br":
            todo.extend([t[3], t[2]])
    for a in order:
        run = [ef for ef in blocks[a].effects if ef[0] == "set" and ef[1][0] == "slot" and ef[1][2] == 64 and sym.is_c(ef[2]) and ef[2][1] == 0 and ef[1][1] >= 0x20]
        if len(run) >= 4:
            zs = sorted(ef[1][1] for ef in run)
            break
    slot_copies = {}
    for b in blocks.values():
        for ef in b.effects:
            if ef[0] == "set" and ef[1][0] == "slot" and ef[2][0] == "slot" and ef[1][2] == ef[2][2]:
                slot_copies.setdefault(ef[1][1], set()).add(ef[2][1])
    for b in blocks.values():
        t = b.term
        if t[0] == "ret" and not void:
            rv = t[1]
            while rv[0] in ("ins", "x", "t"):
                rv = rv[2] if rv[0] == "ins" else rv[1]
            if rv[0] == "slot":
                src = slot_copies.get(rv[1])
                if src and len(src) == 1:
                    fr.ret_off = next(iter(src))
    if not zs:
        return fr
    fr.zmin, fr.zmax = zs[0], zs[-1]
    copies = []
    stop = False
    for a in order:
        for ef in blocks[a].effects:
            if ef[0] != "set" or ef[1][0] != "slot" or not fr.is_jv(ef[1][1]):
                continue
            src = ef[2]
            if sym.is_c(src) and src[1] == 0:
                continue
            while src[0] in ("t", "x"):
                src = src[1]
            if src[0] == "slot" and not fr.is_jv(src[1]):
                copies.append((ef[1][1], src[1]))
            else:
                stop = True
                break
        if stop:
            break
    if nparams is not None:
        copies = copies[:nparams]
    if copies:
        fr.local0 = max(d for d, s in copies)
        fr.params = {d: s for d, s in copies}
    else:
        fr.local0 = lowest_cstack_slot(blocks, fr, run) - 8
    return fr


def lowest_cstack_slot(blocks, fr, zero_run):
    """Parameterless method: locals only ever receive copies, so the lowest directly computed jvalue slot ends the stack area."""
    skip = {id(ef) for ef in zero_run}
    best = fr.zmax
    for b in blocks.values():
        for ef in b.effects:
            if id(ef) in skip or ef[0] != "set" or ef[1][0] != "slot" or not fr.is_jv(ef[1][1]):
                continue
            src = ef[2]
            if (src[0] == "slot" and fr.is_jv(src[1])) or sym.uses_slot(src, ef[1][1]):
                continue
            best = min(best, ef[1][1])
    return best


def subst(e, fn):
    """Rebuild expression applying fn to leaves; fn(e) returns replacement or None."""
    r = fn(e)
    if r is not None:
        return r
    if not isinstance(e, tuple) or not e:
        return e
    k = e[0]
    if k == "op":
        return simp(e[1], e[2], subst(e[3], fn), subst(e[4], fn) if e[4] is not None else None)
    if k == "t":
        return trunc(subst(e[1], fn), e[2])
    if k == "x":
        return ext(subst(e[1], fn), e[2], e[3], e[4])
    if k == "sel":
        c = subst(e[1], fn)
        a, b = subst(e[2], fn), subst(e[3], fn)
        if c[0] == "c":
            return a if c[1] else b
        return ("sel", c, a, b)
    if k == "cond":
        fl = e[2]
        if fl is None:
            return e
        nf = (fl[0], fl[1]) + tuple(subst(x, fn) for x in fl[2:])
        r = eval_cc(e[1], nf)
        if r is not None:
            return const(1 if r else 0)
        return ("cond", e[1], nf)
    if k == "ld":
        return ("ld", subst(e[1], fn), e[2], e[3])
    if k == "ins":
        return ("ins", subst(e[1], fn), subst(e[2], fn), e[3])
    if k == "fop":
        return ("fop", e[1], e[2], subst(e[3], fn), subst(e[4], fn))
    if k == "fx":
        return ("fx", e[1], subst(e[2], fn), e[3], e[4])
    return e


def leaves(e, out):
    if not isinstance(e, tuple) or not e:
        return
    k = e[0]
    if k in ("ret", "glob", "slot", "tmp", "in", "addr", "out"):
        out.append(e)
        return
    if k == "cond":
        fl = e[2]
        if fl:
            for x in fl[2:]:
                leaves(x, out)
        return
    for x in e[1:]:
        if isinstance(x, tuple):
            leaves(x, out)


BOOT_SIG = "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/CallSite;"


class Normalizer:
    def __init__(self, L, blocks, entry, kinds, frame, cache=None):
        self.cache = cache or {}
        self.assume_cached = False
        self.indy = {}
        self.rid_args = {}
        self.L = L
        self.entry = entry
        self.blocks = blocks
        self.labels = 1 << 40
        self.dispatches = []
        self.dispatch_keys = {}
        self.dispatch_ids = {}
        self.lower_switches()
        self.merge_chains(keep_all=True)
        blocks = self.blocks
        self.blocks = blocks
        self.entry = entry
        self.kinds = kinds
        self.fr = frame
        self.rid_kind = {}
        for b in blocks.values():
            env = {}
            for ef in b.effects:
                if ef[0] == "set" and ef[1][0] == "slot":
                    v = ef[2]
                    if v[0] in ("glob", "c", "ret"):
                        env[ef[1][1]] = v
                    else:
                        env.pop(ef[1][1], None)
                elif ef[0] == "call":
                    self.rid_kind[ef[3]] = (kind_of(kinds, ef[1]), ef[1])
                    self.rid_args[ef[3]] = tuple(env.get(a[1], a) if a[0] == "slot" else a for a in ef[2])
        self.defs = {}
        self.build_defs()

    def switch_key(self, e):
        """(lo, key slot) of a jump-table guard operand zx(S[k]:32) [+/- c]."""
        lo = 0
        if e[0] == "op" and e[1] in ("add", "sub") and e[2] == 64 and is_c(e[4]):
            lo = -e[4][1] if e[1] == "add" else e[4][1]
            e = e[3]
        if e[0] == "x" and e[1][0] == "slot" and e[2] == 32 and e[3] == 64 and not e[4]:
            return lo, e[1]
        return None

    def lower_switches(self):
        """Jump-table switches become compare chains: the first compare consumes the stack key, the rest read a temp copy."""
        for a, b in list(self.blocks.items()):
            t = b.term
            if t[0] != "ijmp" or len(t) < 3 or not t[2]:
                continue
            targets = t[2]
            pred = [p for p, pb in self.blocks.items() if pb.term[0] == "br" and pb.term[3] == a]
            if len(pred) != 1:
                continue
            p = self.blocks[pred[0]]
            cond = p.term[1]
            fl = cond[2]
            if cond[1] != "a" or fl is None or fl[0] != "cmp" or not is_c(fl[3]) or (fl[3][1] & mask(fl[1])) + 1 != len(targets):
                continue
            key = self.switch_key(fl[2])
            ls = []
            leaves(t[1], ls)
            tmps = {x[1] for x in ls if x[0] == "slot"}
            if key is None or len(tmps) != 1:
                continue
            lo, key_slot = key
            tmp = ("slot", next(iter(tmps)), 32)
            default = p.term[2]
            labels = []
            for _ in targets:
                self.labels += 1
                labels.append(self.labels)
            for i, tgt in enumerate(targets):
                nxt = labels[i + 1] if i + 1 < len(targets) else default
                if i == 0:
                    c = ("cond", "e", ("cmp", 32, key_slot, const(lo & 0xFFFFFFFF)))
                else:
                    c = ("cond", "e", ("cmp", 32, tmp, const(i)))
                blk = sym.Block(labels[i])
                blk.term = ("br", c, tgt, nxt)
                self.blocks[labels[i]] = blk
            p.term = ("jmp", labels[0])
            del self.blocks[a]

    def cache_of(self, addr):
        return self.cache.get("%x" % addr)

    def step_env(self, ef, env):
        """Transfer function of the slot -> {glob, const, call-result} dataflow."""
        if ef[0] == "set" and ef[1][0] == "slot":
            off, v = ef[1][1], ef[2]
            if v[0] == "slot" and v[1] in env and v[2] == 64:
                v = env[v[1]]
            if v[0] in ("glob", "c", "ret") and ef[1][2] == 64:
                env[off] = v
            else:
                env.pop(off, None)
        elif ef[0] == "call":
            k = self.kinds.get(ef[1])
            if k and k[0] == "swap" and ef[2][0][0] == "addr" and ef[2][1][0] == "addr":
                a, b = ef[2][0][1], ef[2][1][1]
                va, vb = env.pop(a, None), env.pop(b, None)
                if vb is not None:
                    env[a] = vb
                if va is not None:
                    env[b] = va

    def flow_args(self):
        """Resolved call arguments for every call, using a forward dataflow over the (current) CFG."""
        blocks = self.blocks
        preds = {}
        for a, b in blocks.items():
            t = b.term
            for s in ([t[1]] if t[0] == "jmp" else [t[2], t[3]] if t[0] == "br" else []):
                preds.setdefault(s, []).append(a)
        order = []
        seen = set()
        stack = [(self.entry, iter(self.walk_succ(self.entry)))]
        seen.add(self.entry)
        while stack:
            a, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                order.append(a)
                stack.pop()
            elif nxt in blocks and nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, iter(self.walk_succ(nxt))))
        order.reverse()
        out = {}
        env_in = {}
        for it_no in range(40):
            changed = False
            for a in order:
                ins = [out[p] for p in preds.get(a, []) if p in out]
                if a == self.entry or not ins:
                    env = {}
                else:
                    env = dict(ins[0])
                    for e2 in ins[1:]:
                        for k in list(env):
                            if e2.get(k) != env[k]:
                                del env[k]
                env_in[a] = dict(env)
                for ef in blocks[a].effects:
                    self.step_env(ef, env)
                if out.get(a) != env:
                    out[a] = env
                    changed = True
            if not changed:
                break
        args = {}
        self.glob_stores = []
        for a in order:
            env = dict(env_in[a])
            for ef in blocks[a].effects:
                if ef[0] == "call":
                    args[ef[3]] = tuple(env.get(x[1], x) if x[0] == "slot" and x[2] == 64 else x for x in ef[2])
                elif ef[0] == "set" and ef[1][0] == "glob":
                    v = ef[2]
                    if v[0] == "slot" and v[1] in env:
                        v = env[v[1]]
                    self.glob_stores.append((ef[1][1], v))
                self.step_env(ef, env)
        return args

    def succ_list(self, a):
        b = self.blocks.get(a)
        if b is None:
            return []
        t = b.term
        return [t[1]] if t[0] == "jmp" else [t[2], t[3]] if t[0] == "br" else []

    def walk_succ(self, a):
        """Control successors plus catch handlers (reachability only: handler entry carries no dataflow facts)."""
        out = self.succ_list(a)
        b = self.blocks.get(a)
        if b is not None:
            for ef in b.effects:
                if ef[0] == "exc":
                    out = out + [h for _, h in self.dispatches[ef[1]]]
        return out

    def extract_indy(self):
        """Find invokedynamic call-site initialisation paths: bootstrap call + name/desc strings + cache global."""
        args_of = self.flow_args()
        self.rid_args.update(args_of)
        for a, b in self.blocks.items():
            for ef in b.effects:
                if ef[0] != "call":
                    continue
                k = self.kinds.get(ef[1])
                if not (k and k[0] == "jni" and k[1] == "CallStaticObjectMethodV"):
                    continue
                args = args_of.get(ef[3])
                if args is None or len(args) < 6 or args[2][0] != "glob":
                    continue
                mid = self.cache_of(args[2][1])
                if not mid or mid.get("kind") != "mid":
                    continue
                lam = mid["cls"] == "java/lang/invoke/LambdaMetafactory" and mid["name"] == "metafactory" and len(args) >= 9
                concat = mid["cls"] == "java/lang/invoke/StringConcatFactory" and mid["name"] == "makeConcatWithConstants" and len(args) >= 8
                if mid["sig"] != BOOT_SIG and not lam and not concat:
                    continue
                name = self.str_of(args[4])
                desc = self.mt_desc(args[5], args_of)
                if name is None or desc is None:
                    continue
                bsm_args = []
                if lam:
                    sam = self.mt_desc(args[6], args_of)
                    impl = self.mh_const(args[7], args_of)
                    inst = self.mt_desc(args[8], args_of)
                    if sam is None or impl is None or inst is None:
                        continue
                    bsm_args = [["mt", sam], impl, ["mt", inst]]
                if concat:
                    recipe = self.str_of(args[6])
                    if recipe is None or self.array_has_elements(args_of, args[7]):
                        continue
                    bsm_args = [["str", recipe]]
                site = self.find_cache_store(a, ef[3])
                if site is not None:
                    self.indy[site] = {"name": name, "desc": desc, "bsm": (mid["cls"], mid["name"], mid["sig"]), "bsm_args": bsm_args}

    def array_has_elements(self, args_of, arr):
        """True when SetObjectArrayElement calls fill the given Object[] (constant arrays of concat recipes)."""
        if arr[0] != "ret":
            return True
        for rid, ca in args_of.items():
            t = self.rid_kind.get(rid, ("?", None))[1]
            k = self.kinds.get(t)
            if k and k[0] == "jni" and k[1] == "SetObjectArrayElement" and len(ca) > 1 and ca[1] == arr:
                return True
        return False

    def mt_desc(self, v, args_of):
        """Descriptor string of a MethodType value produced by MethodType.fromMethodDescriptorString(desc, loader)."""
        if v[0] != "ret" or v[1] not in args_of:
            return None
        ca = args_of[v[1]]
        t = self.rid_kind.get(v[1], ("?", None))[1]
        k = self.kinds.get(t)
        if not (k and k[0] == "jni" and k[1] == "CallStaticObjectMethodV") or len(ca) < 4:
            return None
        mid = self.cache_of(ca[2][1]) if ca[2][0] == "glob" else None
        if not mid or mid.get("name") != "fromMethodDescriptorString":
            return None
        return self.str_of(ca[3])

    FIND_KIND = {"findStatic": "H_INVOKESTATIC", "findVirtual": "H_INVOKEVIRTUAL", "findSpecial": "H_INVOKESPECIAL",
                 "findConstructor": "H_NEWINVOKESPECIAL"}

    def mh_const(self, v, args_of):
        """MethodHandle constant from Lookup.findXxx(refc, name, type)."""
        if v[0] != "ret" or v[1] not in args_of:
            return None
        ca = args_of[v[1]]
        t = self.rid_kind.get(v[1], ("?", None))[1]
        k = self.kinds.get(t)
        if not (k and k[0] == "jni" and k[1] == "CallObjectMethodV") or len(ca) < 6 or ca[2][0] != "glob":
            return None
        mid = self.cache_of(ca[2][1])
        if not mid or mid.get("name") not in self.FIND_KIND:
            return None
        owner = self.cache_of(ca[3][1]) if ca[3][0] == "glob" else None
        mname = self.str_of(ca[4])
        mdesc = self.mt_desc(ca[5], args_of)
        if owner is None or owner.get("kind") != "class" or mname is None or mdesc is None:
            return None
        return ["mh", self.FIND_KIND[mid["name"]], owner["name"], mname, mdesc]

    def resolve_env(self, e, env):
        if e[0] == "slot" and e[1] in env:
            return env[e[1]]
        return e

    def str_of(self, e):
        if e[0] == "glob":
            r = self.cache_of(e[1])
            if r and r.get("kind") == "str":
                return r["val"]
        return None

    def find_cache_store(self, start, boot_rid=None):
        if boot_rid is not None:
            for addr, v in self.glob_stores:
                steps = 0
                while v[0] == "ret" and steps < 6:
                    if v[1] == boot_rid:
                        return addr
                    args = self.rid_args.get(v[1])
                    if not args or len(args) < 2:
                        break
                    v = args[1]
                    steps += 1
        seen = {start}
        todo = [(start, 0)]
        while todo:
            a, d = todo.pop(0)
            b = self.blocks.get(a)
            if b is None:
                continue
            for ef in b.effects:
                if ef[0] == "set" and ef[1][0] == "glob":
                    return ef[1][1]
            if d >= 4:
                continue
            t = b.term
            nxt = [t[1]] if t[0] == "jmp" else [t[2], t[3]] if t[0] == "br" else []
            for n in nxt:
                if n not in seen:
                    seen.add(n)
                    todo.append((n, d + 1))
        return None

    def is_temp(self, off):
        return not self.fr.is_jv(off) and off != self.fr.ret_off

    def build_defs(self):
        cnt = {}
        last = {}
        for b in self.blocks.values():
            for ef in b.effects:
                if ef[0] == "set" and ef[1][0] == "slot" and self.is_temp(ef[1][1]):
                    cnt[ef[1][1]] = cnt.get(ef[1][1], 0) + 1
                    last[ef[1][1]] = ef
        self.defs = {off: ef for off, ef in last.items() if cnt[off] == 1}
        self.multi = {off for off, c in cnt.items() if c > 1}

    def expand(self, e, depth=0):
        """Replace reads of single-def temp slots by their defining expression."""
        def fn(x):
            if x[0] == "slot" and x[1] in self.defs and depth < 12:
                d = self.defs[x[1]][2]
                v = self.expand(d, depth + 1)
                bits = x[2]
                w = width(v)
                if w is not None and w != bits and bits < 64:
                    v = trunc(v, bits)
                return v
            return None
        return subst(e, fn)

    def plumb_value(self, x):
        """Assumed value for plumbing roots, None if not plumbing."""
        if x[0] == "ret":
            k = self.rid_kind.get(x[1], ("?",))[0]
            if k in ASSUME_ZERO_KINDS:
                return const(0)
            if k == "jni" and self.nonnull_jni(x[1]):
                return const(1)
            if k == "jni" and self.assume_cached and self.cached_null_check(x[1]):
                return const(0)
            return None
        if x[0] == "glob":
            return const(1)
        return None

    NONNULL_JNI = {"AllocObject", "NewObjectArray", "NewByteArray", "NewIntArray", "NewCharArray", "NewFloatArray",
                   "NewDoubleArray", "NewLongArray", "NewShortArray", "NewBooleanArray", "NewStringUTF", "NewObject"}

    def cached_null_check(self, rid):
        """IsSameObject(G[cache], NULL): the call-site / constant cache is assumed initialised -> not the same."""
        t, args = self.rid_kind.get(rid, ("?", None))[1], self.rid_args.get(rid)
        k = self.kinds.get(t)
        if not (k and k[0] == "jni" and k[1] == "IsSameObject" and args):
            return False
        a = self.expand(args[1])
        return a[0] == "glob" and is_c(args[2]) and args[2][1] == 0

    def nonnull_jni(self, rid):
        t = self.rid_kind.get(rid, ("?", None))[1]
        k = self.kinds.get(t)
        return bool(k and k[0] == "jni" and k[1] in self.NONNULL_JNI)

    def decide(self, cond):
        """Evaluate branch condition under 'no exception / caches initialised' assumptions. Returns True/False/None."""
        e = self.expand(cond)
        e = subst(e, self.plumb_value)
        if e[0] == "c":
            return bool(e[1])
        return None

    def exit_blocks(self):
        out = set()
        for a, b in self.blocks.items():
            for ef in b.effects:
                if ef[0] == "call" and kind_of(self.kinds, ef[1]) == "exit":
                    out.add(a)
        return out

    def prune(self):
        """Resolve branches that are exception / initialisation plumbing."""
        exits = self.exit_blocks()
        changed = True
        while changed:
            changed = False
            for a, b in self.blocks.items():
                t = b.term
                if t[0] != "br":
                    continue
                r = self.decide(t[1])
                if r is None:
                    # one arm is an exit block (npe / fatal) -> take the other arm
                    ta, fa = t[2], t[3]
                    if self.leads_to_exit(ta, exits) and not self.leads_to_exit(fa, exits):
                        b.term = ("jmp", fa)
                        changed = True
                    elif self.leads_to_exit(fa, exits) and not self.leads_to_exit(ta, exits):
                        b.term = ("jmp", ta)
                        changed = True
                    continue
                if self.is_exception_cond(t[1]):
                    d = self.dispatch_of(t[3] if r else t[2])
                    if d is not None:
                        b.effects.append(("exc", d))
                b.term = ("jmp", t[2] if r else t[3])
                changed = True

    def is_exception_cond(self, cond):
        ls = []
        leaves(self.expand(cond), ls)
        return any(x[0] == "ret" and self.rid_kind.get(x[1], ("?",))[0] in ("excheck", "exoccur") for x in ls)

    def skip_empty(self, a):
        for _ in range(8):
            b = self.blocks.get(a)
            if b is None or b.effects or b.term[0] != "jmp":
                break
            a = b.term[1]
        return a

    def is_catch_test(self, b):
        """Block starting with IsInstanceOf(exception on cstack0, G[class]) followed by the match branch."""
        if not b.effects or b.effects[0][0] != "call" or b.term[0] != "br":
            return False
        k = self.kinds.get(b.effects[0][1])
        args = b.effects[0][2]
        return bool(k and k[0] == "jni" and k[1] == "IsInstanceOf" and args[1][0] == "slot" and args[1][1] == self.fr.zmax)

    def real_effects(self, b):
        """Effects that are Java-level work (not exception plumbing): non-plumbing calls, stores of computed values."""
        for ef in b.effects:
            if ef[0] == "call":
                if kind_of(self.kinds, ef[1]) not in PLUMB_KINDS:
                    return True
            elif ef[0] == "set":
                dst, src = ef[1], ef[2]
                if dst[0] != "slot" or not self.fr.is_jv(dst[1]):
                    continue
                if dst[1] == self.fr.zmax and src[0] == "slot" and not self.fr.is_jv(src[1]):
                    continue
                return True
        return False

    def resolve(self, a):
        """Follow plumbing-only blocks and cache-decided branches (lazy catch-class resolution).
        Returns (label, 'test' | 'rethrow' | 'handler') or (None, None)."""
        for _ in range(24):
            a = self.skip_empty(a)
            b = self.blocks.get(a)
            if b is None:
                return None, None
            if self.is_catch_test(b):
                return a, "test"
            if b.effects and b.effects[0][0] == "call" and kind_of(self.kinds, b.effects[0][1]) == "jni" \
                    and self.kinds[b.effects[0][1]][1] == "Throw":
                return a, "rethrow"
            if self.real_effects(b):
                return a, "handler"
            if b.term[0] == "jmp":
                a = b.term[1]
            elif b.term[0] == "br":
                old = self.assume_cached
                self.assume_cached = True
                r = self.decide(b.term[1])
                self.assume_cached = old
                if r is None:
                    return None, None
                a = b.term[2] if r else b.term[3]
            else:
                return None, None
        return None, None

    def dispatch_of(self, a):
        """Exception edge target -> index of its catch dispatch (list of (class, handler label)) or None."""
        label, kind = self.resolve(a)
        if kind == "test":
            return self.parse_dispatch(label)
        if kind == "handler":
            return self.register_dispatch(label, [("java/lang/Throwable", label)])
        return None

    def register_dispatch(self, d, handlers):
        key = tuple(handlers)
        idx = self.dispatch_keys.get(key)
        if idx is None:
            idx = len(self.dispatches)
            self.dispatches.append(handlers)
            self.dispatch_keys[key] = idx
        self.dispatch_ids[d] = idx
        return idx

    def parse_dispatch(self, d):
        if d in self.dispatch_ids:
            return self.dispatch_ids[d]
        handlers = []
        cur = d
        seen = set()
        ok = False
        while cur not in seen and len(handlers) < 32:
            seen.add(cur)
            b = self.blocks.get(cur)
            if b is None or not self.is_catch_test(b):
                break
            cls = b.effects[0][2][2]
            rec = self.cache_of(cls[1]) if cls[0] == "glob" else None
            cond = b.term[1]
            fl = cond[2]
            if rec is None or rec.get("kind") != "class" or fl is None or fl[0] != "cmp" or not is_c(fl[3]) or fl[3][1] != 0 \
                    or cond[1] not in ("e", "ne"):
                break
            match, nomatch = (b.term[3], b.term[2]) if cond[1] == "e" else (b.term[2], b.term[3])
            handlers.append((rec["name"], self.skip_empty(match)))
            nxt, kind = self.resolve(nomatch)
            if kind == "rethrow":
                ok = True
                break
            if kind == "handler":
                handlers.append(("java/lang/Throwable", nxt))
                ok = True
                break
            if kind != "test":
                break
            cur = nxt
        if not ok:
            self.dispatch_ids[d] = None
            return None
        return self.register_dispatch(d, handlers)

    def leads_to_exit(self, a, exits, depth=0):
        """Block (following empty / plumbing-only blocks) ends up calling an exit helper."""
        while depth < 6:
            if a in exits:
                return True
            b = self.blocks.get(a)
            if b is None:
                return False
            if any(ef[0] == "set" and self.fr.is_jv(ef[1][1]) for ef in b.effects):
                return False
            if any(ef[0] == "call" and kind_of(self.kinds, ef[1]) not in PLUMB_KINDS for ef in b.effects):
                return False
            if b.term[0] != "jmp":
                return False
            a = b.term[1]
            depth += 1
        return False

    def is_cast_block(self, a):
        b = self.blocks.get(a)
        if b is None or b.term[0] != "jmp" or len(b.effects) != 1:
            return False
        ef = b.effects[0]
        if ef[0] != "call":
            return False
        k = self.kinds.get(ef[1])
        return bool(k and k[0] == "jni" and k[1] == "IsInstanceOf")

    # --- dcmpl / dcmpg / fcmpl / fcmpg folding --------------------------------
    @staticmethod
    def fcmp_flags(outcome, flipped):
        """(CF, ZF, PF) of ucomis(A, B); outcome is the relation of T1 to T2: gt, lt, eq or nan."""
        if outcome == "nan":
            return 1, 1, 1
        if flipped:
            outcome = {"gt": "lt", "lt": "gt", "eq": "eq"}[outcome]
        return {"gt": (0, 0, 0), "lt": (1, 0, 0), "eq": (0, 1, 0)}[outcome]

    def fcmp_cond(self, cond, outcome, t1, t2):
        _, cc, fl = cond
        if fl is None:
            if cc not in ("p", "np"):
                return None
            cf = zf = 0
            pf = 1 if outcome == "nan" else 0
        else:
            if fl[0] != "fcmp":
                return None
            _, bits, a, b = fl
            if not (a[0] == "slot" and b[0] == "slot"):
                return None
            if (a[1], b[1]) == (t1, t2):
                flipped = False
            elif (a[1], b[1]) == (t2, t1):
                flipped = True
            else:
                return None
            cf, zf, pf = self.fcmp_flags(outcome, flipped)
        table = {"a": cf == 0 and zf == 0, "ae": cf == 0, "b": cf == 1, "be": cf == 1 or zf == 1, "e": zf == 1, "ne": zf == 0,
                 "p": pf == 1, "np": pf == 0}
        return table.get(cc)

    def fcmp_eval(self, e, env, outcome, t1, t2):
        k = e[0]
        if k == "c":
            return e[1]
        if k == "slot":
            return env.get(e[1])
        if k in ("t", "x"):
            v = self.fcmp_eval(e[1], env, outcome, t1, t2)
            if v is None:
                return None
            return v & mask(e[2]) if k == "t" else v
        if k == "sel":
            c = self.fcmp_cond(e[1], outcome, t1, t2)
            if c is None:
                return None
            return self.fcmp_eval(e[2] if c else e[3], env, outcome, t1, t2)
        return None

    def fold_float_compares(self):
        for a0, b0 in list(self.blocks.items()):
            t = b0.term
            if t[0] != "br" or t[1][2] is None or t[1][2][0] != "fcmp":
                continue
            _, bits, fa, fb = t[1][2]
            if fa[0] != "slot" or fb[0] != "slot":
                continue
            t1, t2 = fa[1], fb[1]
            if self.fr.is_jv(t1) or self.fr.is_jv(t2):
                continue
            spills = {}
            for ef in b0.effects:
                if ef[0] == "set" and ef[1][0] == "slot" and ef[1][1] in (t1, t2) and ef[2][0] == "slot" and self.fr.is_jv(ef[2][1]):
                    spills[ef[1][1]] = ef[2]
            if len(spills) != 2:
                continue
            results = {}
            exits = set()
            visited = set()
            for outcome in ("gt", "lt", "eq", "nan"):
                w = self.walk_fcmp(a0, t1, t2, outcome)
                if w is None:
                    results = None
                    break
                value, exit_label, seen = w
                exits.add(exit_label)
                visited |= seen
                results[outcome] = sx(value, 32)
            if not results or len(exits) != 1:
                continue
            tup = (results["gt"], results["eq"], results["lt"], results["nan"])
            variant = {(1, 0, -1, -1): "L", (1, 0, -1, 1): "G"}.get(tup)
            if variant is None:
                continue
            exit_label = next(iter(exits))
            preds = {a for a, b in self.blocks.items() if exit_label in self.succ_list(a)}
            if not preds <= visited:
                continue
            eblk = self.blocks[exit_label]
            kept = [ef for ef in b0.effects if not (ef[0] == "set" and ef[1][0] == "slot" and ef[1][1] in (t1, t2))]
            kept.append(("set", eblk.effects[0][1], ("fcmp3", variant, bits, spills[t1], spills[t2])))
            b0.effects = kept
            b0.term = ("jmp", exit_label)
            eblk.effects = eblk.effects[1:]

    def walk_fcmp(self, a0, t1, t2, outcome):
        """Follow the compare diamond for one outcome; (value, exit block, visited blocks) or None."""
        env = {}
        seen = set()
        first = self.blocks[a0].term
        c = self.fcmp_cond(first[1], outcome, t1, t2)
        if c is None:
            return None
        cur = first[2] if c else first[3]
        for _ in range(24):
            blk = self.blocks.get(cur)
            if blk is None or cur in seen:
                return None
            seen.add(cur)
            for k, ef in enumerate(blk.effects):
                if ef[0] != "set" or ef[1][0] != "slot":
                    return None
                if not self.fr.is_jv(ef[1][1]):
                    v = self.fcmp_eval(ef[2], env, outcome, t1, t2)
                    if v is None:
                        return None
                    env[ef[1][1]] = v
                elif k == 0 and ef[2][0] == "slot" and ef[2][2] == 32 and ef[2][1] in env:
                    return env[ef[2][1]], cur, seen
                else:
                    return None
            tt = blk.term
            if tt[0] == "jmp":
                cur = tt[1]
            elif tt[0] == "br":
                c = self.fcmp_cond(tt[1], outcome, t1, t2)
                if c is None:
                    return None
                cur = tt[2] if c else tt[3]
            else:
                return None
        return None

    def simplify_guarded_instanceof(self):
        """br (x == null): [T = 0] / [r = instanceof(x); T = r]  ->  jump straight to the instanceof arm (INSTANCEOF accepts null)."""
        for a, b in list(self.blocks.items()):
            t = b.term
            if t[0] != "br":
                continue
            cond = t[1]
            fl = cond[2]
            if fl is None or fl[0] != "cmp" or fl[1] != 64 or not (is_c(fl[3]) and fl[3][1] == 0) or cond[1] not in ("e", "ne"):
                continue
            pa, qa = t[2], t[3]
            bp, bq = self.blocks.get(pa), self.blocks.get(qa)
            if bp is None or bq is None or bp.term[0] != "jmp" or bq.term[0] != "jmp" or bp.term[1] != bq.term[1]:
                continue
            for zblk, iblk, ilabel in ((bp, bq, qa), (bq, bp, pa)):
                ze, ie = zblk.effects, iblk.effects
                if len(ze) != 1 or ze[0][0] != "set" or ze[0][1][0] != "slot" or not is_c(ze[0][2]) or ze[0][2][1] != 0:
                    continue
                if len(ie) != 2 or ie[0][0] != "call" or ie[1][0] != "set" or ie[1][1] != ze[0][1]:
                    continue
                k = self.kinds.get(ie[0][1])
                if k and k[0] == "jni" and k[1] == "IsInstanceOf":
                    b.term = ("jmp", ilabel)
                    break

    def simplify_guarded_casts(self):
        """Null-guarded cast: br (x == null) ? J : [instanceof-only block -> J]  becomes a jump through the cast block."""
        for a, b in self.blocks.items():
            t = b.term
            if t[0] != "br":
                continue
            cond = t[1]
            fl = cond[2]
            if fl is None or fl[0] != "cmp" or fl[1] != 64 or not (is_c(fl[3]) and fl[3][1] == 0) or cond[1] not in ("e", "ne"):
                continue
            for arm, other in ((t[2], t[3]), (t[3], t[2])):
                if self.is_cast_block(arm) and self.blocks[arm].term[1] == other:
                    b.term = ("jmp", arm)
                    break

    def handler_labels(self):
        out = set()
        for b in self.blocks.values():
            for ef in b.effects:
                if ef[0] == "exc":
                    out.update(h for _, h in self.dispatches[ef[1]])
        return out

    def reachable(self):
        seen = set()
        todo = [self.entry]
        while todo:
            a = todo.pop()
            if a in seen or a not in self.blocks:
                continue
            seen.add(a)
            for ef in self.blocks[a].effects:
                if ef[0] == "exc":
                    todo.extend(h for _, h in self.dispatches[ef[1]])
            t = self.blocks[a].term
            if t[0] == "jmp":
                todo.append(t[1])
            elif t[0] == "br":
                todo.extend([t[2], t[3]])
        return seen

    def run(self):
        self.fold_float_compares()
        self.prune()
        self.merge_chains()
        self.extract_indy()
        self.assume_cached = True
        self.prune()
        live = self.reachable()
        self.blocks = {a: b for a, b in self.blocks.items() if a in live}
        # drop plumbing calls
        for b in self.blocks.values():
            b.effects = [ef for ef in b.effects if not (ef[0] == "call" and kind_of(self.kinds, ef[1]) in PLUMB_KINDS)
                         and ef[0] not in ("push", "pop", "unknown_prologue")]
        self.drop_prologue()
        for _ in range(6):
            self.propagate_local()
            self.build_defs()
            self.inline_temps()
            self.dead_elim()
        self.simplify_guarded_instanceof()
        live = self.reachable()
        self.blocks = {a: b for a, b in self.blocks.items() if a in live}
        for _ in range(3):
            self.propagate_local()
            self.build_defs()
            self.inline_temps()
            self.dead_elim()
        self.simplify_guarded_casts()
        self.merge_chains()
        self.hoist_exc_markers()
        return self.blocks

    def propagate_local(self):
        """Block-local forward substitution of temp slots that hold slot-free values (covers multi-def temps)."""
        simple = {"ret", "c", "glob", "addr", "tmp", "in"}

        def is_simple(e):
            ls = []
            leaves(e, ls)
            return all(x[0] in simple for x in ls)

        for b in self.blocks.values():
            env = {}

            def fn(x):
                if x[0] == "slot" and x[1] in env:
                    v, dbits = env[x[1]]
                    if x[2] > dbits:
                        return None
                    if width(v) is not None and width(v) != x[2] and x[2] < 64:
                        v = trunc(v, x[2])
                    return v
                return None

            new = []
            for ef in b.effects:
                if ef[0] == "set":
                    val = subst(ef[2], fn)
                    dst = ef[1]
                    if dst[0] == "slot" and self.is_temp(dst[1]):
                        if is_simple(val):
                            env[dst[1]] = (val, dst[2])
                        else:
                            env.pop(dst[1], None)
                    new.append(("set", dst, val))
                elif ef[0] == "call":
                    args = tuple(subst(a, fn) for a in ef[2])
                    for a in ef[2]:
                        if a[0] == "addr":
                            for off in [o for o in env if a[1] <= o < a[1] + 8]:
                                env.pop(off)
                    new.append(("call", ef[1], args, ef[3]))
                else:
                    new.append(ef)
            b.effects = new
            t = b.term
            if t[0] == "br":
                b.term = ("br", subst(t[1], fn), t[2], t[3])
            elif t[0] == "ret":
                b.term = ("ret", subst(t[1], fn))

    def ends_with_call(self, blk):
        """Block whose tail is a real JNI call followed only by a few result stores."""
        tail = 0
        for ef in reversed(blk.effects):
            if ef[0] == "call":
                k = self.kinds.get(ef[1])
                return bool(k and k[0] == "jni")
            if ef[0] != "set" or tail >= 3:
                return False
            tail += 1
        return False

    def hoist_exc_markers(self):
        """An exception check duplicated at the head of both branch arms belongs to the call ending the predecessor."""
        changed = True
        while changed:
            changed = False
            preds = {}
            for a in self.blocks:
                for s in self.succ_list(a):
                    preds.setdefault(s, []).append(a)
            for a, b in self.blocks.items():
                n = 0
                while n < len(b.effects) and b.effects[n][0] == "exc":
                    n += 1
                ps = preds.get(a, [])
                if n == 0 or a == self.entry or not ps or any(p not in self.blocks or not self.ends_with_call(self.blocks[p]) for p in ps):
                    continue
                for p in ps:
                    pb = self.blocks[p]
                    for ef in b.effects[:n]:
                        if not (pb.effects and pb.effects[-1] == ef):
                            pb.effects.append(ef)
                b.effects = b.effects[n:]
                changed = True

    def inline_temps(self):
        simple = {"ret", "c", "glob", "addr", "tmp", "in"}

        def is_simple(e):
            ls = []
            leaves(e, ls)
            return all(x[0] in simple for x in ls) and not any(x[0] == "slot" for x in ls)

        inl = {off: ef[2] for off, ef in self.defs.items() if is_simple(ef[2])}

        def fn(x):
            if x[0] == "slot" and x[1] in inl:
                v = inl[x[1]]
                if width(v) is not None and width(v) != x[2] and x[2] < 64:
                    v = trunc(v, x[2])
                return v
            return None

        for b in self.blocks.values():
            new = []
            for ef in b.effects:
                if ef[0] == "set":
                    new.append(("set", ef[1], subst(ef[2], fn)))
                elif ef[0] == "call":
                    new.append(("call", ef[1], tuple(subst(a, fn) for a in ef[2]), ef[3]))
                else:
                    new.append(ef)
            b.effects = new
            t = b.term
            if t[0] == "br":
                b.term = ("br", subst(t[1], fn), t[2], t[3])
            elif t[0] == "ret":
                b.term = ("ret", subst(t[1], fn))

    def drop_prologue(self):
        """Remove the jvalue zero-initialisation run, the arg -> local copies and the arg spills (entry chain only)."""
        fr = self.fr
        if fr.zmin is None:
            return
        seen = set()
        a = self.entry
        chain = []
        while a in self.blocks and a not in seen:
            seen.add(a)
            chain.append(a)
            t = self.blocks[a].term
            if t[0] != "jmp":
                break
            a = t[1]
        zero_done = False
        for a in chain:
            b = self.blocks[a]
            effs = b.effects
            out = []
            i = 0
            while i < len(effs):
                ef = effs[i]
                if not zero_done and self.is_zero_set(ef, fr.zmax):
                    j, off = i, fr.zmax
                    while j < len(effs) and self.is_zero_set(effs[j], off) and off >= fr.zmin:
                        j += 1
                        off -= 8
                    if off < fr.zmin:
                        i = j
                        zero_done = True
                        continue
                if ef[0] == "set" and ef[1][0] == "slot":
                    off, v = ef[1][1], ef[2]
                    s = v
                    while s[0] in ("t", "x"):
                        s = s[1]
                    if fr.is_jv(off) and off in fr.params and s[0] == "slot" and s[1] == fr.params[off]:
                        i += 1
                        continue
                    if not fr.is_jv(off) and off != fr.ret_off and s[0] == "in":
                        i += 1
                        continue
                out.append(ef)
                i += 1
            b.effects = out

    @staticmethod
    def is_zero_set(ef, off):
        return (ef[0] == "set" and ef[1][0] == "slot" and ef[1][1] == off and ef[1][2] == 64 and sym.is_c(ef[2]) and ef[2][1] == 0)

    def used_slots(self):
        used = set()
        for b in self.blocks.values():
            for ef in b.effects:
                parts = ef[2:] if ef[0] in ("set", "let") else ef[2:3] if ef[0] == "call" else ()
                for p in parts:
                    self.collect_slot_reads(p, used)
            t = b.term
            if t[0] == "br":
                self.collect_slot_reads(t[1], used)
            elif t[0] == "ret":
                self.collect_slot_reads(t[1], used)
        return used

    def collect_slot_reads(self, e, used):
        if isinstance(e, tuple) and e:
            if e[0] == "slot":
                used.add(e[1])
            elif e[0] == "addr":
                used.add(e[1])
            for x in e[1:]:
                if isinstance(x, tuple):
                    self.collect_slot_reads(x, used)
                elif isinstance(x, (list,)):
                    for y in x:
                        self.collect_slot_reads(y, used)

    def dead_elim(self):
        for _ in range(8):
            used = self.used_slots()
            n = 0
            for b in self.blocks.values():
                keep = []
                for ef in b.effects:
                    if ef[0] == "set" and ef[1][0] == "slot" and self.is_temp(ef[1][1]) and ef[1][1] not in used:
                        n += 1
                        continue
                    keep.append(ef)
                b.effects = keep
            if not n:
                break

    def merge_chains(self, keep_all=False):
        if not keep_all:
            live0 = self.reachable()
            self.blocks = {a: b for a, b in self.blocks.items() if a in live0}
        preds = {}
        for a, b in self.blocks.items():
            t = b.term
            succs = [t[1]] if t[0] == "jmp" else [t[2], t[3]] if t[0] == "br" else []
            for s in succs:
                preds.setdefault(s, []).append(a)
        for h in self.handler_labels():
            preds.setdefault(h, []).append(None)
        changed = True
        while changed:
            changed = False
            for a in list(self.blocks):
                b = self.blocks.get(a)
                if b is None:
                    continue
                t = b.term
                if t[0] == "jmp" and t[1] in self.blocks and t[1] != a and len(preds.get(t[1], [])) == 1 and t[1] != self.entry:
                    n = self.blocks[t[1]]
                    b.effects = b.effects + n.effects
                    b.term = n.term
                    del self.blocks[t[1]]
                    for s in ([n.term[1]] if n.term[0] == "jmp" else [n.term[2], n.term[3]] if n.term[0] == "br" else []):
                        preds[s] = [a if p == t[1] else p for p in preds.get(s, [])]
                    changed = True
        # thread empty jump blocks
        for _ in range(4):
            empties = {a: b.term[1] for a, b in self.blocks.items() if not b.effects and b.term[0] == "jmp" and a != self.entry}
            def resolve(x):
                n = 0
                while x in empties and n < 20:
                    x = empties[x]
                    n += 1
                return x
            for b in self.blocks.values():
                t = b.term
                if t[0] == "jmp":
                    b.term = ("jmp", resolve(t[1]))
                elif t[0] == "br":
                    b.term = ("br", t[1], resolve(t[2]), resolve(t[3]))
                    if b.term[2] == b.term[3]:
                        b.term = ("jmp", b.term[2])
            if not keep_all:
                live = self.reachable()
                self.blocks = {a: b for a, b in self.blocks.items() if a in live}
