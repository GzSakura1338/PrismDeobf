from __future__ import annotations

from collections import OrderedDict
import json
import re
import struct
from typing import Callable, Mapping, NamedTuple, Optional, Sequence

import capstone

from prismdeobf.runtime.jni import jni_function_names

from . import sym_core as sym

_JNI_NAMES: tuple[str, ...] = tuple(jni_function_names())
_SLOT_RE = re.compile(r"qword ptr \[(r\w+) \+ (0x[0-9a-f]+)\]")
_CALL_RE = re.compile(r"^0x([0-9a-f]+)$")
_LITE_CS = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)


class _LiteInsn(NamedTuple):
    address: int
    size: int
    mnemonic: str
    op_str: str


class NativeImageView:
    """封装目标镜像内存、.pdata 函数边界、导出名与只读数据节区间（零硬编码样本偏移）。"""

    def __init__(
        self,
        data_reader: Callable[[int, int], bytes],
        funcs: Mapping[int, int],
        *,
        image_base: int = 0,
        exports: Optional[Mapping[int, str]] = None,
        rodata_ranges: Sequence[tuple[int, int]] = (),
    ) -> None:
        self._reader = data_reader
        self.funcs: dict[int, int] = dict(funcs)
        self.image_base = image_base
        self.exports: dict[int, str] = dict(exports or {})
        self.rodata_ranges: tuple[tuple[int, int], ...] = tuple(rodata_ranges)
        self._disasm_cache: OrderedDict[int, tuple[_LiteInsn, ...]] = OrderedDict()
        self._disasm_cache_max = 128
        self._code_cache: dict[int, bytes] = {}

    @classmethod
    def from_session(cls, session) -> NativeImageView:
        img = session.image
        mem = session.emulator.memory
        base = img.image_base
        funcs: dict[int, int] = {}

        # 优先从实时内存读取 DataDirectory[3]（兼容加壳时解压到内存的异常表）
        if mem.is_mapped(base, 0x400):
            hdr = mem.read(base, 0x400)
            lfanew = struct.unpack_from("<I", hdr, 0x3C)[0]
            dd3 = lfanew + 24 + 112 + 3 * 8
            if dd3 + 8 <= len(hdr):
                exc_rva, exc_sz = struct.unpack_from("<II", hdr, dd3)
                if exc_rva and exc_sz >= 12 and mem.is_mapped(base + exc_rva, min(exc_sz, 12)):
                    raw_pd = mem.read_mapped_chunk(base + exc_rva, exc_sz)
                    for off in range(0, (len(raw_pd) // 12) * 12, 12):
                        b, e, _u = struct.unpack_from("<III", raw_pd, off)
                        if b == 0:
                            break
                        if b < e:
                            funcs[b] = e
        if not funcs:
            for rf in img.runtime_functions():
                funcs[rf.begin_rva] = rf.end_rva

        exports = {exp.rva: exp.name for exp in img.exports()}
        rodata: list[tuple[int, int]] = []
        for sec in img.sections():
            s_rva = sec.va - base
            s_end = s_rva + max(sec.vsize, sec.raw_size)
            if sec.readable and not sec.writable and not sec.executable:
                rodata.append((s_rva, s_end))
            # 某些 MinGW native-obfuscator 链接器会把部分 .rdata 混入非执行数据节
            elif sec.name.strip().lower() in (".rdata",):
                rodata.append((s_rva, s_end))

        def _read_rva(rva: int, size: int) -> bytes:
            if size <= 0:
                return b""
            va = base + rva
            if not mem.is_mapped(va, 1):
                return b""
            return mem.read_mapped_chunk(va, size)

        return cls(_read_rva, funcs, image_base=base, exports=exports, rodata_ranges=rodata)

    def read(self, rva: int, size: int) -> bytes:
        return self._reader(rva, size)

    def code(self, rva: int) -> bytes:
        cached = self._code_cache.get(rva)
        if cached is not None:
            return cached
        end = self.funcs.get(rva)
        if end is None or end <= rva:
            return b""
        data = self._reader(rva, end - rva)
        if len(data) <= 0x40000:
            self._code_cache[rva] = data
        return data

    def disasm_func(self, rva: int) -> tuple[_LiteInsn, ...]:
        cached = self._disasm_cache.get(rva)
        if cached is not None:
            self._disasm_cache.move_to_end(rva)
            return cached
        raw = self.code(rva)
        if not raw:
            return ()
        insns = tuple(_LiteInsn(addr, sz, mn, op) for addr, sz, mn, op in _LITE_CS.disasm_lite(raw, rva))
        if len(raw) <= 0x10000:
            self._disasm_cache[rva] = insns
            if len(self._disasm_cache) > self._disasm_cache_max:
                self._disasm_cache.popitem(last=False)
        return insns


def jni_slots(img: NativeImageView, rva: int) -> list[str]:
    if rva not in img.funcs:
        return []
    out: list[str] = []
    for ins in img.disasm_func(rva):
        if ins.mnemonic in ("mov", "call", "jmp"):
            m = _SLOT_RE.search(ins.op_str)
            if m and m.group(1) == "rax":
                off = int(m.group(2), 16)
                if off % 8 == 0 and 0x20 <= off < len(_JNI_NAMES) * 8:
                    out.append(_JNI_NAMES[off // 8])
    return out


def callees(img: NativeImageView, rva: int) -> list[int]:
    if rva not in img.funcs:
        return []
    out: list[int] = []
    for ins in img.disasm_func(rva):
        if ins.mnemonic == "call":
            m = _CALL_RE.match(ins.op_str)
            if m:
                out.append(int(m.group(1), 16))
    return out


def _is_deref_helper(img: NativeImageView, rva: int) -> bool:
    """识别纯指针解引用辅助函数：mov rax, [arg0]; ret（如 jvalue 读取包装）。"""
    code = img.code(rva)
    if not (4 <= len(code) <= 32):
        return False
    insns = img.disasm_func(rva)
    if not insns or insns[-1].mnemonic != "ret":
        return False
    deref_rcx = False
    stores_rcx_slot = None
    for ins in insns:
        ops = ins.op_str
        if ins.mnemonic == "mov":
            if ops.startswith("qword ptr [rbp") and ops.endswith(", rcx"):
                stores_rcx_slot = ops.split(",", 1)[0].strip()
            elif ops == "rax, qword ptr [rcx]":
                deref_rcx = True
            elif stores_rcx_slot and ops == f"rax, {stores_rcx_slot}":
                stores_rcx_slot = "rax"
            elif stores_rcx_slot == "rax" and ops == "rax, qword ptr [rax]":
                deref_rcx = True
        elif ins.mnemonic in ("call", "jmp"):
            return False
    return deref_rcx


def _is_swap_helper(img: NativeImageView, rva: int) -> bool:
    code = img.code(rva)
    if not (24 <= len(code) <= 220):
        return False
    insns = img.disasm_func(rva)
    indirect_loads = 0
    indirect_stores = 0
    uses_rcx = False
    uses_rdx = False
    for ins in insns:
        ops = ins.op_str
        if ins.mnemonic == "mov":
            if ", rcx" in ops:
                uses_rcx = True
            if ", rdx" in ops:
                uses_rdx = True
            if "qword ptr [" in ops:
                lhs, rhs = (p.strip() for p in ops.split(",", 1))
                if rhs.startswith("qword ptr [r") and "rip" not in rhs and "rbp" not in rhs and "rsp" not in rhs:
                    indirect_loads += 1
                if lhs.startswith("qword ptr [r") and "rip" not in lhs and "rbp" not in lhs and "rsp" not in lhs:
                    indirect_stores += 1
    return uses_rcx and uses_rdx and indirect_loads >= 2 and indirect_stores >= 2


def _reaches_jni_slot(
    img: NativeImageView,
    start_rva: int,
    slot_cache: dict[int, list[str]],
    callee_cache: dict[int, list[int]],
    max_depth: int = 2,
) -> set[str]:
    found: set[str] = set()
    visited: set[int] = set()
    stack: list[tuple[int, int]] = [(start_rva, 0)]
    while stack:
        cur, d = stack.pop()
        if cur in visited or cur not in img.funcs:
            continue
        visited.add(cur)
        sl = slot_cache.get(cur)
        if sl is None:
            sl = jni_slots(img, cur)
            slot_cache[cur] = sl
        found.update(sl)
        if d < max_depth:
            cs = callee_cache.get(cur)
            if cs is None:
                cs = callees(img, cur)
                callee_cache[cur] = cs
            for nxt in cs:
                if nxt not in visited:
                    stack.append((nxt, d + 1))
    return found


def classify_helpers_structural(img: NativeImageView, target_rvas: Sequence[int]) -> dict[int, list[str]]:
    """纯结构化零硬编码分类 native-obfuscator 全部 helper 函数。"""
    unique_targets = sorted(set(target_rvas))
    slot_cache: dict[int, list[str]] = {}
    callee_cache: dict[int, list[int]] = {}
    stackchecks: set[int] = set()

    def _slots(rva: int) -> list[str]:
        if rva not in slot_cache:
            slot_cache[rva] = jni_slots(img, rva)
        return slot_cache[rva]

    def _callees(rva: int) -> list[int]:
        if rva not in callee_cache:
            callee_cache[rva] = callees(img, rva)
        return callee_cache[rva]

    # 先识别 4-8 字节的栈检查/空壳探针
    all_seen = set(unique_targets)
    for t in unique_targets:
        if t in img.funcs:
            all_seen.update(_callees(t))
    for rva in all_seen:
        if rva in img.funcs:
            sz = img.funcs[rva] - rva
            if 0 < sz <= 8 and not _slots(rva) and not _callees(rva):
                stackchecks.add(rva)

    kinds: dict[int, list[str]] = {}
    lazy_map = {
        "GetMethodID": "lazy_method",
        "GetStaticMethodID": "lazy_smethod",
        "GetFieldID": "lazy_field",
        "GetStaticFieldID": "lazy_sfield",
    }
    for rva in unique_targets:
        if rva not in img.funcs:
            kinds[rva] = ["plumb"]
            continue
        sz = img.funcs[rva] - rva
        exp_name = img.exports.get(rva, "")
        if sz == 0:
            kinds[rva] = ["plumb"]
            continue
        if exp_name == "_Unwind_Resume":
            kinds[rva] = ["exit", "unwind"]
            continue
        if rva in stackchecks:
            kinds[rva] = ["exit", "stackcheck"]
            continue

        slots = _slots(rva)
        cals = [c for c in _callees(rva) if c not in stackchecks]
        uniq_cals = sorted(set(cals))

        if len(slots) == 1:
            sn = slots[0]
            # 过滤掉纯单槽 wrapper（允许空 callee 或仅指向单槽/辅助）
            sub_has_other = False
            for c in uniq_cals:
                csl = _slots(c)
                if csl and csl != [sn]:
                    sub_has_other = True
                    break
            if not sub_has_other and (not uniq_cals or len(uniq_cals) <= 1):
                if sn == "ExceptionCheck":
                    kinds[rva] = ["excheck"]
                elif sn == "ExceptionOccurred":
                    kinds[rva] = ["exoccur"]
                elif sn == "ExceptionClear":
                    kinds[rva] = ["exclear"]
                elif sn == "FatalError":
                    kinds[rva] = ["exit", "fatal"]
                elif sn in ("DeleteLocalRef", "DeleteGlobalRef", "DeleteWeakGlobalRef", "NewLocalRef", "NewWeakGlobalRef"):
                    kinds[rva] = ["plumb"]
                elif sn == "NewGlobalRef":
                    kinds[rva] = ["newgref"]
                else:
                    kinds[rva] = ["jni", sn]
                continue

        if not slots:
            cal_slot_sets: list[str] = []
            for c in uniq_cals:
                csl = _slots(c)
                if csl:
                    cal_slot_sets.extend(csl)
            cset = set(cal_slot_sets)

            # BAStore / BALoad
            if {"IsInstanceOf", "SetBooleanArrayRegion", "SetByteArrayRegion"} <= cset:
                kinds[rva] = ["jni", "BAStore"]
                continue
            if {"IsInstanceOf", "GetBooleanArrayRegion", "GetByteArrayRegion"} <= cset:
                kinds[rva] = ["jni", "BALoad"]
                continue

            # lazy_method / lazy_smethod / lazy_field / lazy_sfield
            if len(uniq_cals) == 1 and len(cal_slot_sets) == 1 and cal_slot_sets[0] in lazy_map:
                kinds[rva] = [lazy_map[cal_slot_sets[0]]]
                continue

            # lazy_class：包含 NewGlobalRef + DeleteLocalRef 以及无 JNI 守卫/锁调用，且能到达 FindClass + CallObjectMethodV + ExceptionCheck
            if {"NewGlobalRef", "DeleteLocalRef"} <= cset and len(uniq_cals) >= 5 and any(not _slots(c) for c in uniq_cals):
                deep = _reaches_jni_slot(img, rva, slot_cache, callee_cache, max_depth=3)
                if "FindClass" in deep or ("CallObjectMethodV" in deep and "ExceptionCheck" in deep):
                    kinds[rva] = ["lazy_class"]
                    continue

            # swap / deref 辅助
            if not uniq_cals and _is_swap_helper(img, rva):
                kinds[rva] = ["swap"]
                continue
            if not uniq_cals and _is_deref_helper(img, rva):
                kinds[rva] = ["deref"]
                continue

            # std::chrono::system_clock::now() / duration_cast<milliseconds>
            if not cset:
                code_b = img.code(rva)
                if b"\x00\x80\xc1\x2a\x21\x4e\x62\xfe" in code_b:
                    kinds[rva] = ["chrono_now"]
                    continue
                if len(uniq_cals) == 1 and uniq_cals[0] in img.funcs and not _slots(uniq_cals[0]):
                    sub_insns = img.disasm_func(uniq_cals[0])
                    has_idiv = any(i.mnemonic == "idiv" for i in sub_insns)
                    has_1000 = any(i.mnemonic == "mov" and i.op_str.endswith(", 0x3e8") for i in sub_insns)
                    if has_idiv and has_1000:
                        kinds[rva] = ["jni", "CurrentTimeMillis"]
                        continue
                # fmod / fmodf
                if not uniq_cals and 120 <= sz <= 600:
                    fn_insns = img.disasm_func(rva)
                    mns = {i.mnemonic for i in fn_insns}
                    ops_all = [i.op_str for i in fn_insns]
                    if "ucomisd" in mns and any("0x7ff" in o for o in ops_all):
                        kinds[rva] = ["jni", "DRem"]
                        continue
                    if "ucomiss" in mns and any("0xff" in o for o in ops_all):
                        kinds[rva] = ["jni", "FRem"]
                        continue

            # NPE / throw exit 辅助（含 FindClass + ExceptionCheck 但无 NewGlobalRef 缓存）
            if "NewGlobalRef" not in cset and "FindClass" in cset and "ExceptionCheck" in cset:
                kinds[rva] = ["exit", "npe"]
                continue

            # __cxa_guard_abort：紧跟释放守卫，无 JNI，将 [rsi+1] 置 0
            if sz <= 200 and not cset:
                insns = img.disasm_func(rva)
                if any(ins.mnemonic == "mov" and re.match(r"byte ptr \[r\w+ \+ 1\], 0$", ins.op_str) for ins in insns):
                    kinds[rva] = ["exit", "guard_abort"]
                    continue

            # 其余纯 CRT / 锁 / 守卫 / 簿记
            kinds[rva] = ["plumb"]
            continue

        kinds[rva] = ["plumb"]

    return kinds


def collect_lazy_call_sites(
    img: NativeImageView,
    func_rvas: Sequence[int],
    kinds: Mapping[int, Sequence[str]],
) -> list[dict[str, object]]:
    """静态符号收集全部 lazy_* 唯一调用点参数（供 Unicorn 阶段重放填充全局 cache_map）。"""

    def _arg_repr(a) -> dict[str, object]:
        if sym.is_c(a):
            return {"c": a[1]}
        if a[0] == "glob":
            return {"g": a[1]}
        if a[0] == "in" and a[1] == "rcx":
            return {"env": 1}
        if a[0] == "slot" and a[1] == 0x10:
            return {"env": 1}
        return {"x": sym.show(a)}

    seen: dict[tuple[int, str], tuple[int, str, list[dict[str, object]]]] = {}
    for rva in sorted(set(func_rvas)):
        if rva not in img.funcs:
            continue
        lifter = sym.Lifter(img.code(rva), rva, rodata_ranges=img.rodata_ranges)
        lifter.static_reader = lambda a, n: int.from_bytes(img.read(a, n), "little")
        blocks = lifter.blocks()
        for blk in blocks.values():
            lifter.run_block(blk)
        for blk in blocks.values():
            for ef in blk.effects:
                if ef[0] != "call" or ef[1] is None:
                    continue
                k = kinds.get(ef[1])
                if not k or not k[0].startswith("lazy_"):
                    continue
                args = [_arg_repr(a) for a in ef[2][:5]]
                if k[0] == "lazy_class" and len(args) >= 3 and "c" not in args[1]:
                    key = (ef[1], json.dumps(args[2:], sort_keys=True))
                else:
                    key = (ef[1], json.dumps(args[1:], sort_keys=True))
                seen[key] = (ef[1], k[0], args)
    order = {"lazy_class": 0, "lazy_method": 1, "lazy_smethod": 1, "lazy_field": 1, "lazy_sfield": 1}
    out = [{"fn": a, "kind": kd, "args": ar} for (a, kd, ar) in seen.values()]
    out.sort(key=lambda e: (order.get(str(e["kind"]), 9), int(e["fn"])))  # type: ignore[arg-type]
    return out
