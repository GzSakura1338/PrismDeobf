from __future__ import annotations

import struct
from typing import Mapping, Optional, Sequence

from .helpers import NativeImageView, callees, classify_helpers_structural, collect_lazy_call_sites
from .normalize_core import Normalizer, detect_frame
from .stackify_core import Ident, Stackifier, parse_desc
from . import sym_core as sym

_COMMON_INTERFACES: frozenset[str] = frozenset({
    "java/util/List", "java/util/Map", "java/util/Set", "java/util/Collection",
    "java/util/Iterator", "java/util/Iterable", "java/util/Queue", "java/util/Deque",
    "java/util/Map$Entry", "java/util/function/Function", "java/util/function/Consumer",
    "java/util/function/Predicate", "java/util/function/Supplier", "java/util/stream/Stream",
    "java/lang/CharSequence", "java/lang/Comparable", "java/lang/Runnable",
    "java/lang/AutoCloseable", "java/io/Closeable", "java/nio/file/Path",
})


def _convert_ldc(op: Sequence[object]) -> dict[str, object]:
    kind = str(op[1])
    val = op[2]
    if kind == "null":
        return {"op": "ACONST_NULL"}
    if kind == "int":
        iv = int(val)  # type: ignore[arg-type]
        if iv == 0:
            return {"op": "ICONST_0"}
        if iv == 1:
            return {"op": "ICONST_1"}
        return {"op": "LDC_I", "value": iv}
    if kind == "long":
        lv = int(val)  # type: ignore[arg-type]
        if lv == 0:
            return {"op": "LCONST_0"}
        if lv == 1:
            return {"op": "LCONST_1"}
        return {"op": "LDC_J", "value": lv}
    if kind == "float":
        if isinstance(val, int):
            bits = val & 0xFFFFFFFF
        else:
            bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]  # type: ignore[arg-type]
        sbits = bits - (1 << 32) if bits & (1 << 31) else bits
        return {"op": "LDC_F_BITS", "value": sbits}
    if kind == "double":
        if isinstance(val, int):
            bits = val & 0xFFFFFFFFFFFFFFFF
        else:
            bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]  # type: ignore[arg-type]
        sbits = bits - (1 << 64) if bits & (1 << 63) else bits
        return {"op": "LDC_D_BITS", "value": sbits}
    if kind == "str":
        return {"op": "LDC_S", "value": str(val)}
    if kind == "class":
        return {"op": "LDC_CLASS", "desc": str(val)}
    return {"op": "NOP"}


def ops_to_prism_v1(
    ops: Sequence[Sequence[object]],
    try_table: Sequence[Sequence[object]],
    entry_rva: int,
    *,
    is_interface_fn=None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """将 stackify_core 扁平指令列表与索引化 try_table 无损转换为 prism.lift.v1 blocks/tryCatches。"""
    # 记录 try_table 边界 op_index -> 显式标签
    boundary_labels: dict[int, list[str]] = {}
    try_specs: list[dict[str, object]] = []
    for tidx, entry in enumerate(try_table):
        s_idx, e_idx, h_va, catch_type = int(entry[0]), int(entry[1]), int(entry[2]), entry[3]  # type: ignore[arg-type]
        if s_idx >= e_idx:
            continue
        s_lbl = f"T_{tidx}_s"
        e_lbl = f"T_{tidx}_e"
        boundary_labels.setdefault(s_idx, []).append(s_lbl)
        boundary_labels.setdefault(e_idx, []).append(e_lbl)
        try_specs.append({
            "start": s_lbl,
            "end": e_lbl,
            "handler": f"L_{h_va:x}",
            "type": str(catch_type) if catch_type is not None else None,
        })

    blocks: list[dict[str, object]] = []
    cur_label = f"L_{entry_rva:x}"
    cur_insns: list[dict[str, object]] = []

    def _flush(new_label: str) -> None:
        nonlocal cur_label, cur_insns
        blocks.append({"label": cur_label, "insns": cur_insns})
        cur_label = new_label
        cur_insns = []

    def _is_itf(owner: str) -> bool:
        if is_interface_fn is not None:
            ans = is_interface_fn(owner)
            if ans is not None:
                return bool(ans)
        return owner in _COMMON_INTERFACES

    n = len(ops)
    for idx in range(n):
        if idx in boundary_labels:
            for bl in boundary_labels[idx]:
                if cur_insns or cur_label != bl:
                    _flush(bl)
        op = ops[idx]
        mn = str(op[0])
        if mn == "LABEL":
            lbl = f"L_{int(op[1]):x}"  # type: ignore[arg-type]
            if cur_insns or idx > 0:
                _flush(lbl)
            else:
                cur_label = lbl
            continue
        if mn == "LDC":
            cur_insns.append(_convert_ldc(op))
        elif mn in ("ILOAD", "LLOAD", "FLOAD", "DLOAD", "ALOAD", "ISTORE", "LSTORE", "FSTORE", "DSTORE", "ASTORE"):
            cur_insns.append({"op": mn, "var": int(op[1])})  # type: ignore[arg-type]
        elif mn == "IINC":
            cur_insns.append({"op": "IINC", "var": int(op[1]), "incr": int(op[2])})  # type: ignore[arg-type]
        elif mn in ("NEW",):
            cur_insns.append({"op": "NEW", "owner": str(op[1])})
        elif mn in ("CHECKCAST", "INSTANCEOF", "ANEWARRAY"):
            cur_insns.append({"op": mn, "desc": str(op[1])})
        elif mn == "NEWARRAY":
            cur_insns.append({"op": "NEWARRAY", "atype": int(op[1])})  # type: ignore[arg-type]
        elif mn in ("GETSTATIC", "PUTSTATIC", "GETFIELD", "PUTFIELD"):
            cur_insns.append({"op": mn, "owner": str(op[1]), "name": str(op[2]), "desc": str(op[3])})
        elif mn == "INVOKE":
            kind = str(op[1])
            owner = str(op[2])
            name = str(op[3])
            desc = str(op[4])
            if kind == "STATIC":
                cur_insns.append({"op": "INVOKESTATIC", "owner": owner, "name": name, "desc": desc, "itf": _is_itf(owner)})
            elif kind == "SPECIAL":
                cur_insns.append({"op": "INVOKESPECIAL", "owner": owner, "name": name, "desc": desc, "itf": _is_itf(owner)})
            elif kind == "INTERFACE":
                cur_insns.append({"op": "INVOKEINTERFACE", "owner": owner, "name": name, "desc": desc, "itf": True})
            elif kind == "VIRTUAL?":
                if _is_itf(owner):
                    cur_insns.append({"op": "INVOKEINTERFACE", "owner": owner, "name": name, "desc": desc, "itf": True})
                else:
                    cur_insns.append({"op": "INVOKEVIRTUAL", "owner": owner, "name": name, "desc": desc, "itf": False})
            else:
                cur_insns.append({"op": "INVOKEVIRTUAL", "owner": owner, "name": name, "desc": desc, "itf": False})
        elif mn == "INVOKEDYNAMIC":
            cur_insns.append({
                "op": "INVOKEDYNAMIC",
                "name": str(op[1]),
                "desc": str(op[2]),
                "bsmOwner": str(op[3]),
                "bsmName": str(op[4]),
                "bsmDesc": str(op[5]),
                "bsmArgs": list(op[6]) if len(op) > 6 and isinstance(op[6], (list, tuple)) else [],
            })
        elif mn in ("GOTO", "IFEQ", "IFNE", "IFLT", "IFLE", "IFGT", "IFGE", "IFNULL", "IFNONNULL",
                    "IF_ICMPEQ", "IF_ICMPNE", "IF_ICMPLT", "IF_ICMPLE", "IF_ICMPGT", "IF_ICMPGE",
                    "IF_ACMPEQ", "IF_ACMPNE"):
            cur_insns.append({"op": mn, "target": f"L_{int(op[1]):x}"})  # type: ignore[arg-type]
        elif mn == "ERROR":
            cur_insns.append({"op": "NOP"})
        else:
            cur_insns.append({"op": mn})

    if n in boundary_labels:
        for bl in boundary_labels[n]:
            _flush(bl)
    blocks.append({"label": cur_label, "insns": cur_insns})
    return blocks, try_specs


def lift_native_obf_method(
    img: NativeImageView,
    kinds: Mapping[int, Sequence[str]],
    cache_map: Mapping[str, dict[str, object]],
    *,
    cls_name: str,
    method_name: str,
    desc: str,
    is_static: bool,
    rva: int,
    is_interface_fn=None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[tuple[int, str]], dict[str, object]]:
    """使用泛化的 native-obfuscator 三段流水线（sym -> normalize -> stackify）提升单个方法。"""
    method_dict = {"cls": cls_name, "name": method_name, "desc": desc, "static": is_static, "rva": rva}
    ident = Ident(dict(cache_map))
    np_ = len(parse_desc(desc)[0]) + (0 if is_static else 1)
    is_void = desc.endswith(")V")
    best = None
    for shift in range(0, 13):
        lifter = sym.Lifter(img.code(rva), rva, rodata_ranges=img.rodata_ranges)
        lifter.static_reader = lambda a, n: int.from_bytes(img.read(a, n), "little")
        blocks = lifter.blocks()
        for blk in blocks.values():
            lifter.run_block(blk)
        fr = detect_frame(blocks, rva, np_, is_void)
        if shift and not fr.params and fr.local0 is not None:
            fr.local0 -= 8 * shift
        norm = Normalizer(lifter, blocks, rva, kinds, fr, ident.cache)
        nb = norm.run()
        st = Stackifier(nb, rva, fr, method_dict, ident, kinds, False)
        st.indy = norm.indy
        st.dispatches = norm.dispatches
        ops, errors = st.run()
        res = (ops, errors, fr, st)
        if best is None or len(errors) < len(best[1]):
            best = res
        if not errors or fr.params or fr.local0 is None:
            break
    assert best is not None
    ops, errors, fr, st = best
    prism_blocks, prism_tries = ops_to_prism_v1(ops, st.try_table, rva, is_interface_fn=is_interface_fn)
    meta = {
        "frameSize": 0,
        "zmin": fr.zmin or 0,
        "zmax": fr.zmax or 0,
        "nlocals": 0,
        "nstack": fr.nstack or 0,
        "retDesc": parse_desc(desc)[1],
        "errorCount": len(errors),
        "strayExc": st.stray_exc,
    }
    return prism_blocks, prism_tries, list(errors), meta


__all__ = [
    "NativeImageView",
    "callees",
    "classify_helpers_structural",
    "collect_lazy_call_sites",
    "lift_native_obf_method",
    "ops_to_prism_v1",
]
