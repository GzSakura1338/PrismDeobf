from __future__ import annotations

import math as _math
import re as _re
import struct
from typing import Optional

import capstone

from ..config import DEFAULT_SEKAI_LAYOUT, SekaiImageLayout
from ..stage2_devirt.vm_devirt import MASK64
from .model import (
    CallSiteHandle,
    ClassLit,
    MethodHandleVal,
    MethodTypeVal,
    MhHandle,
    NewObj,
    StrLit,
    ValRef,
    uf,
)

def _u64_to_f64(v: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", v & MASK64))[0]


def _f64_to_u64(v: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", v))[0]


def _u32_to_f32(v: int) -> float:
    return struct.unpack("<f", struct.pack("<I", v & 0xFFFFFFFF))[0]


def _f32_to_u32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _eval_sse_cmp_pred(pred: str, x: float, y: float) -> bool:
    nan = _math.isnan(x) or _math.isnan(y)
    if pred == "eq":
        return (not nan) and (x == y)
    if pred == "lt":
        return (not nan) and (x < y)
    if pred == "le":
        return (not nan) and (x <= y)
    if pred == "unord":
        return nan
    if pred == "neq":
        return nan or (x != y)
    if pred == "nlt":
        return nan or (not (x < y))
    if pred == "nle":
        return nan or (not (x <= y))
    if pred == "ord":
        return not nan
    raise ValueError(pred)


def math_div_zero(x: float) -> float:
    if _math.isnan(x) or x == 0.0:
        return float("nan")
    return float("inf") if x > 0.0 else float("-inf")


def _eval_sse_bin_const(mn: str, av: int, bv: int) -> Optional[int]:
    if mn == "addsd":
        return _f64_to_u64(_u64_to_f64(av) + _u64_to_f64(bv))
    if mn == "subsd":
        return _f64_to_u64(_u64_to_f64(av) - _u64_to_f64(bv))
    if mn == "mulsd":
        return _f64_to_u64(_u64_to_f64(av) * _u64_to_f64(bv))
    if mn == "divsd":
        x, y = _u64_to_f64(av), _u64_to_f64(bv)
        return _f64_to_u64(math_div_zero(x) if y == 0.0 else x / y)
    if mn == "maxsd":
        x, y = _u64_to_f64(av), _u64_to_f64(bv)
        return _f64_to_u64(x if (not _math.isnan(x) and not _math.isnan(y) and x > y) else y)
    if mn == "minsd":
        x, y = _u64_to_f64(av), _u64_to_f64(bv)
        return _f64_to_u64(x if (not _math.isnan(x) and not _math.isnan(y) and x < y) else y)
    if mn == "maxss":
        x, y = _u32_to_f32(av), _u32_to_f32(bv)
        return _f32_to_u32(x if (not _math.isnan(x) and not _math.isnan(y) and x > y) else y)
    if mn == "minss":
        x, y = _u32_to_f32(av), _u32_to_f32(bv)
        return _f32_to_u32(x if (not _math.isnan(x) and not _math.isnan(y) and x < y) else y)
    if mn == "addss":
        return _f32_to_u32(_u32_to_f32(av) + _u32_to_f32(bv))
    if mn == "subss":
        return _f32_to_u32(_u32_to_f32(av) - _u32_to_f32(bv))
    if mn == "mulss":
        return _f32_to_u32(_u32_to_f32(av) * _u32_to_f32(bv))
    if mn == "divss":
        x, y = _u32_to_f32(av), _u32_to_f32(bv)
        return _f32_to_u32(math_div_zero(x) if y == 0.0 else x / y)
    if mn == "xorpd":
        return (av ^ bv) & MASK64
    if mn == "andpd":
        return (av & bv) & MASK64
    if mn == "orpd":
        return (av | bv) & MASK64
    if mn == "xorps":
        return (av ^ bv) & 0xFFFFFFFF
    if mn == "andps":
        return (av & bv) & 0xFFFFFFFF
    if mn == "orps":
        return (av | bv) & 0xFFFFFFFF
    return None


def _eval_sse_un_const(mn: str, av: int) -> Optional[int]:
    if mn == "sqrtsd":
        x = _u64_to_f64(av)
        return _f64_to_u64(float("nan") if x < 0.0 else _math.sqrt(x))
    if mn == "sqrtss":
        x = _u32_to_f32(av)
        return _f32_to_u32(float("nan") if x < 0.0 else _math.sqrt(x))
    if mn == "floor_d":
        x = _u64_to_f64(av)
        return _f64_to_u64(x if (_math.isnan(x) or _math.isinf(x)) else _math.floor(x))
    if mn == "ceil_d":
        x = _u64_to_f64(av)
        return _f64_to_u64(x if (_math.isnan(x) or _math.isinf(x)) else _math.ceil(x))
    if mn in ("cvtsi2sd", "cvtsi2sd32"):
        return _f64_to_u64(float(uf._sval(av, 32)))
    if mn == "cvtsi2sd64":
        return _f64_to_u64(float(uf._sval(av, 64)))
    if mn in ("cvtsi2ss", "cvtsi2ss32"):
        return _f32_to_u32(float(uf._sval(av, 32)))
    if mn == "cvtsi2ss64":
        return _f32_to_u32(float(uf._sval(av, 64)))
    if mn == "cvtsd2ss":
        return _f32_to_u32(_u64_to_f64(av))
    if mn == "cvtss2sd":
        return _f64_to_u64(_u32_to_f32(av))
    if mn in ("cvttsd2si", "cvttsd2si32"):
        x = _u64_to_f64(av)
        return 0x80000000 if (_math.isnan(x) or _math.isinf(x)) else (int(x) & 0xFFFFFFFF)
    if mn == "cvttsd2si64":
        x = _u64_to_f64(av)
        return (1 << 63) if (_math.isnan(x) or _math.isinf(x)) else (int(x) & MASK64)
    if mn in ("cvttss2si", "cvttss2si32"):
        x = _u32_to_f32(av)
        return 0x80000000 if (_math.isnan(x) or _math.isinf(x)) else (int(x) & 0xFFFFFFFF)
    if mn == "cvttss2si64":
        x = _u32_to_f32(av)
        return (1 << 63) if (_math.isnan(x) or _math.isinf(x)) else (int(x) & MASK64)
    if mn in ("cvtsd2si", "cvtsd2si32"):
        x = _u64_to_f64(av)
        return 0x80000000 if (_math.isnan(x) or _math.isinf(x)) else (round(x) & 0xFFFFFFFF)
    if mn == "cvtsd2si64":
        x = _u64_to_f64(av)
        return (1 << 63) if (_math.isnan(x) or _math.isinf(x)) else (round(x) & MASK64)
    if mn in ("cvtss2si", "cvtss2si32"):
        x = _u32_to_f32(av)
        return 0x80000000 if (_math.isnan(x) or _math.isinf(x)) else (round(x) & 0xFFFFFFFF)
    if mn == "cvtss2si64":
        x = _u32_to_f32(av)
        return (1 << 63) if (_math.isnan(x) or _math.isinf(x)) else (round(x) & MASK64)
    return None


_SSE_SUB_NAMES = {
    0: ("addsd", 64), 1: ("subsd", 64), 2: ("mulsd", 64), 3: ("divsd", 64),
    4: ("minsd", 64), 5: ("maxsd", 64),
    6: ("addss", 32), 7: ("subss", 32), 8: ("mulss", 32), 9: ("divss", 32),
    10: ("minss", 32), 11: ("maxss", 32),
    12: ("sqrtsd", 64), 13: ("sqrtss", 32), 14: ("cvtsd2ss", 32), 15: ("cvtss2sd", 64),
    16: ("cvtsi2sd32", 64), 17: ("cvtsi2sd64", 64), 18: ("cvtsi2ss32", 32), 19: ("cvtsi2ss64", 32),
    20: ("cvttsd2si32", 32), 21: ("cvttsd2si64", 64), 22: ("cvttss2si32", 32), 23: ("cvttss2si64", 64),
    24: ("cvtsd2si32", 32), 25: ("cvtsd2si64", 64), 26: ("cvtss2si32", 32), 27: ("cvtss2si64", 64),
    28: ("ucomisd", 64), 29: ("ucomiss", 32), 30: ("comisd", 64), 31: ("comiss", 32),
}


def _eval_sse_ucomi_const(_mn: str, av: int, bv: int) -> uf.FlagsState:
    if _mn.endswith("ss"):
        x, y = _u32_to_f32(av), _u32_to_f32(bv)
    else:
        x, y = _u64_to_f64(av), _u64_to_f64(bv)
    if _math.isnan(x) or _math.isnan(y):
        return uf.FlagsState(cf=1, pf=1, zf=1, sf=0, of=0)
    if x < y:
        return uf.FlagsState(cf=1, pf=0, zf=0, sf=0, of=0)
    if x == y:
        return uf.FlagsState(cf=0, pf=0, zf=1, sf=0, of=0)
    return uf.FlagsState(cf=0, pf=0, zf=0, sf=0, of=0)


_SSE_CMP_RE = _re.compile(r"^cmp(eq|lt|le|unord|neq|nlt|nle|ord)(sd|ss)$")
_RIP_DISP_RE = _re.compile(r"\[rip ([+-]) (0x[0-9a-fA-F]+|[0-9]+)\]")


_ONE_INSN_CACHE: dict[tuple[int, bytes], object] = {}


def _cached_disasm_one(cs: capstone.Cs, dump: bytes, va: int, image_base: int) -> object:
    off = va - image_base
    if not (0 <= off < len(dump) - 15):
        return None
    raw = dump[off : off + 15]
    key = (va, raw)
    if key in _ONE_INSN_CACHE:
        return _ONE_INSN_CACHE[key]
    if len(_ONE_INSN_CACHE) > 8192:
        _ONE_INSN_CACHE.clear()
    ins = next(cs.disasm(raw, va), None)
    _ONE_INSN_CACHE[key] = ins
    return ins


def _decode_uvt_sse_cmp(
    cs: capstone.Cs,
    dump: bytes,
    va: int,
    *,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
    allow_any_range: bool = False,
) -> Optional[tuple[str, str, str, str, str]]:
    if not allow_any_range:
        lo, hi = layout.uvt_trampoline_range
        if not (lo <= va < hi):
            return None
    ins = _cached_disasm_one(cs, dump, va, layout.image_base)
    if ins is None:
        return None
    m = _SSE_CMP_RE.match(ins.mnemonic)
    if not m:
        return None
    parts = [p.strip() for p in ins.op_str.split(",")]
    if len(parts) == 2 and parts[0].startswith("xmm") and parts[1].startswith("xmm"):
        return (ins.mnemonic, m.group(1), m.group(2), parts[0], parts[1])
    return None


def _decode_thunk_sse_bin(
    cs: capstone.Cs,
    dump: bytes,
    va: int,
    *,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
) -> Optional[tuple[str, str, str]]:
    ins = _cached_disasm_one(cs, dump, va, layout.image_base)
    if ins is None:
        return None
    mn = ins.mnemonic
    if mn not in ("xorps", "xorpd", "andps", "andpd", "orps", "orpd", "movaps", "movups", "movdqa", "movdqu", "movsd", "movss"):
        return None
    parts = [p.strip() for p in ins.op_str.split(",")]
    if len(parts) == 2 and parts[0].startswith("xmm") and parts[1].startswith("xmm"):
        return (mn, parts[0], parts[1])
    return None


def _unwrap_zext_all(e: uf.Expr) -> uf.Expr:
    while isinstance(e, uf.Un) and e.op in ("zext8", "zext16", "zext32"):
        e = e.a
    return e


def _find_innermost_mem_bool_idx(e: uf.Expr, mem: uf.StaticMemory) -> Optional[tuple[uf.Expr, uf.Expr]]:
    if isinstance(e, (uf.Const, uf.Sym, uf.Handle, uf.JniFn, uf.StackPtr, ValRef, StrLit, ClassLit, NewObj, MethodTypeVal, MethodHandleVal, CallSiteHandle, MhHandle)):
        return None
    if isinstance(e, uf.Un):
        return _find_innermost_mem_bool_idx(e.a, mem)
    if isinstance(e, uf.Bin):
        return _find_innermost_mem_bool_idx(e.a, mem) or _find_innermost_mem_bool_idx(e.b, mem)
    if isinstance(e, uf.Ternary):
        return _find_innermost_mem_bool_idx(e.c, mem) or _find_innermost_mem_bool_idx(e.a, mem) or _find_innermost_mem_bool_idx(e.b, mem)
    if isinstance(e, uf.FlagCond):
        return _find_innermost_mem_bool_idx(e.lhs, mem) or _find_innermost_mem_bool_idx(e.rhs, mem)
    if isinstance(e, uf.MemLoad):
        inner_hit = _find_innermost_mem_bool_idx(e.addr, mem)
        if inner_hit is not None:
            return inner_hit
        if e.w in (32, 64) and not e.signed and isinstance(e.addr, uf.Bin) and e.addr.op == "add":
            shift_want = 2 if e.w == 32 else 3
            esz = e.w // 8
            for scaled, base_e in ((e.addr.a, e.addr.b), (e.addr.b, e.addr.a)):
                if not isinstance(base_e, uf.Const):
                    continue
                if mem.read_const_int(base_e.v, esz, False) is None or mem.read_const_int(base_e.v + esz, esz, False) is None:
                    continue
                if isinstance(scaled, uf.Bin) and scaled.op == "shl" and isinstance(scaled.b, uf.Const) and scaled.b.v == shift_want:
                    idx_node = _unwrap_zext_all(scaled.a)
                    if isinstance(idx_node, uf.FlagCond):
                        return (idx_node, idx_node)
                    if isinstance(idx_node, uf.Bin) and idx_node.op == "shr" and isinstance(idx_node.b, uf.Const):
                        sh = idx_node.b.v & (63 if idx_node.w == 64 else 31)
                        if idx_node.w == 32 and sh == 31:
                            inner_v = _unwrap_zext_all(idx_node.a)
                            if isinstance(inner_v, uf.Bin) and inner_v.op == "sar" and inner_v.w == 32 and isinstance(inner_v.b, uf.Const) and (inner_v.b.v & 31) == 31:
                                inner_v = _unwrap_zext_all(inner_v.a)
                            return (idx_node, uf.FlagCond("l", "cmp", inner_v, uf.ZERO, 32))
                        if idx_node.w == 64 and sh == 63:
                            inner_v = _unwrap_zext_all(idx_node.a)
                            return (idx_node, uf.FlagCond("l", "cmp", inner_v, uf.ZERO, 64))
                    if isinstance(idx_node, uf.Bin) and idx_node.op == "and" and isinstance(idx_node.b, uf.Const) and idx_node.b.v == 1:
                        return (idx_node, uf.FlagCond("ne", "test", idx_node.a, uf.ONE, idx_node.w))
    return None


def _decode_cmpxchg_store(
    cs: capstone.Cs,
    dump: bytes,
    va: int,
    *,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
    allow_any_range: bool = False,
) -> Optional[tuple[int, str]]:
    if not allow_any_range:
        lo, hi = layout.uvt_trampoline_range
        if not (lo <= va < hi):
            return None
    ins = _cached_disasm_one(cs, dump, va, layout.image_base)
    if ins is None or ins.mnemonic != "lock cmpxchg":
        return None
    parts = ins.op_str.split(",")
    if len(parts) != 2:
        return None
    src_reg = parts[1].strip()
    m = _RIP_DISP_RE.search(parts[0])
    if not m:
        return None
    disp = int(m.group(2), 0)
    slot_va = ins.address + ins.size + (disp if m.group(1) == "+" else -disp)
    return (slot_va, src_reg)


