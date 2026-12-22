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


def _is_themida_vm_target(img: NativeImageView, rva: int, depth: int = 0) -> Optional[int]:
    """检测函数是否直接跳出代码段进入加壳 VM 段（如 .themida）。返回跳转目标 RVA 或 None。"""
    if rva not in img.funcs or depth > 1:
        return None
    end = img.funcs[rva]
    insns = img.disasm_func(rva)
    if not insns:
        return None
    limit_addr = (rva + 256) if depth > 0 else end
    for ins in insns:
        if ins.address >= limit_addr:
            break
        if ins.mnemonic == "jmp" and ins.op_str.startswith("0x"):
            tgt = int(ins.op_str, 16)
            if tgt > end + 0x100000 and tgt not in img.funcs:
                return tgt
        elif ins.mnemonic == "call" and ins.op_str.startswith("0x") and depth == 0:
            ctgt = int(ins.op_str, 16)
            if ctgt in img.funcs and (img.funcs[ctgt] - ctgt) > 0x1000:
                vm_t = _is_themida_vm_target(img, ctgt, depth + 1)
                if vm_t is not None:
                    return vm_t
    return None


def _clone_blocks(blocks: Mapping[int, sym.Block]) -> dict[int, sym.Block]:
    cloned: dict[int, sym.Block] = {}
    for addr, blk in blocks.items():
        nb = sym.Block(blk.start)
        nb.insns = blk.insns
        nb.effects = list(blk.effects)
        nb.succ = list(blk.succ)
        nb.term = blk.term
        cloned[addr] = nb
    return cloned


def _has_internal_non_jni_callee(img: NativeImageView, rva: int, kinds: Mapping[int, Sequence[str]]) -> bool:
    for ctgt in callees(img, rva):
        if ctgt in img.funcs and ctgt not in img.exports:
            k = kinds.get(ctgt)
            if k is None or k[0] == "plumb":
                return True
    return False


def _build_vm_stub(rva: int, vm_tgt: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    msg = f"Themida-virtualized native method (rva=0x{rva:x}, vm=0x{vm_tgt:x})"
    blocks = [{
        "label": f"L_{rva:x}",
        "insns": [
            {"op": "NEW", "owner": "java/lang/UnsupportedOperationException"},
            {"op": "DUP"},
            {"op": "LDC_S", "value": msg},
            {"op": "INVOKESPECIAL", "owner": "java/lang/UnsupportedOperationException", "name": "<init>", "desc": "(Ljava/lang/String;)V", "itf": False},
            {"op": "ATHROW"},
        ],
    }]
    return blocks, []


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
    pool_owner: Optional[str] = None,
    internal_helper_prefixes: Sequence[str] = (),
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[tuple[int, str]], dict[str, object]]:
    """使用泛化的 native-obfuscator 三段流水线（sym -> normalize -> stackify）提升单个方法。"""
    vm_tgt = _is_themida_vm_target(img, rva)
    if vm_tgt is not None:
        blocks_vm, tries_vm = _build_vm_stub(rva, vm_tgt)
        return blocks_vm, tries_vm, [], {
            "frameSize": 0,
            "zmin": 0,
            "zmax": 0,
            "nlocals": 0,
            "nstack": 0,
            "retDesc": parse_desc(desc)[1],
            "errorCount": 0,
            "strayExc": 0,
            "themidaVm": True,
            "themidaVmTarget": f"0x{vm_tgt:x}",
        }
    method_dict = {
        "cls": cls_name,
        "name": method_name,
        "desc": desc,
        "static": is_static,
        "rva": rva,
        "pool_owner": pool_owner,
    }
    ident = Ident(dict(cache_map))
    np_ = len(parse_desc(desc)[0]) + (0 if is_static else 1)
    is_void = desc.endswith(")V")
    # 反汇编与符号执行与 shift 无关，提取到循环外仅执行一次
    lifter = sym.Lifter(img.code(rva), rva, rodata_ranges=img.rodata_ranges)
    lifter.static_reader = lambda a, n: int.from_bytes(img.read(a, n), "little")
    base_blocks = lifter.blocks()
    for blk in base_blocks.values():
        lifter.run_block(blk)
    best = None
    for shift in range(0, 13):
        blocks = _clone_blocks(base_blocks)
        fr = detect_frame(blocks, rva, np_, is_void, lifter=lifter)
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
    if errors and any("unconsumed call result" in em for _, em in errors):
        matched_prefix = any(cls_name.startswith(p) for p in internal_helper_prefixes)
        if matched_prefix or _has_internal_non_jni_callee(img, rva, kinds):
            blocks_stub, tries_stub = _build_vm_stub(rva, 0)
            blocks_stub[0]["insns"][2]["value"] = f"Internal non-exported native helper call (rva=0x{rva:x})"
            return blocks_stub, tries_stub, [], {
                "frameSize": 0,
                "zmin": 0,
                "zmax": 0,
                "nlocals": 0,
                "nstack": 0,
                "retDesc": parse_desc(desc)[1],
                "errorCount": 0,
                "strayExc": 0,
                "themidaVm": True,
                "themidaVmTarget": f"internal_helper@{rva:#x}",
            }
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


def _batch_lift_worker(payload: tuple) -> list[tuple]:
    funcs, exports, rodata_ranges, code_map, data_chunks, kinds, cache_map, items, pool_owner, helper_prefixes = payload
    def _reader(rva: int, sz: int) -> bytes:
        c = code_map.get(rva)
        if c is not None and sz == len(c):
            return c
        for lo, blob in data_chunks:
            if lo <= rva and rva + sz <= lo + len(blob):
                return blob[rva - lo:rva - lo + sz]
        return b"\x00" * sz
    img = NativeImageView(_reader, funcs, exports=exports, rodata_ranges=rodata_ranges)
    out = []
    for item in items:
        res = lift_native_obf_method(
            img,
            kinds,
            cache_map,
            cls_name=item["cls_name"],
            method_name=item["method_name"],
            desc=item["desc"],
            is_static=item["is_static"],
            rva=item["rva"],
            pool_owner=pool_owner,
            internal_helper_prefixes=helper_prefixes,
        )
        out.append((item["rva"], res))
    return out


def lift_native_obf_batch(
    img: NativeImageView,
    kinds: Mapping[int, Sequence[str]],
    cache_map: Mapping[str, dict[str, object]],
    items: Sequence[dict[str, object]],
    *,
    is_interface_fn=None,
    pool_owner: Optional[str] = None,
    internal_helper_prefixes: Sequence[str] = (),
    max_workers: int = 1,
) -> dict[int, tuple[list[dict[str, object]], list[dict[str, object]], list[tuple[int, str]], dict[str, object]]]:
    """批量提升多个方法；max_workers > 1 且无外部回调时可多进程分片并行。"""
    if max_workers <= 1 or len(items) < 16 or is_interface_fn is not None:
        return {
            int(it["rva"]): lift_native_obf_method(  # type: ignore[arg-type]
                img,
                kinds,
                cache_map,
                cls_name=str(it["cls_name"]),
                method_name=str(it["method_name"]),
                desc=str(it["desc"]),
                is_static=bool(it["is_static"]),
                rva=int(it["rva"]),  # type: ignore[arg-type]
                is_interface_fn=is_interface_fn,
                pool_owner=pool_owner,
                internal_helper_prefixes=internal_helper_prefixes,
            )
            for it in items
        }
    from concurrent.futures import ProcessPoolExecutor

    code_map = {int(it["rva"]): img.code(int(it["rva"])) for it in items}  # type: ignore[arg-type]
    data_chunks = [(lo, img.read(lo, hi - lo)) for lo, hi in img.rodata_ranges if hi > lo]
    n_workers = min(max_workers, len(items))
    chunk_size = (len(items) + n_workers - 1) // n_workers
    payloads = [
        (
            img.funcs,
            img.exports,
            img.rodata_ranges,
            code_map,
            data_chunks,
            dict(kinds),
            dict(cache_map),
            list(items[i:i + chunk_size]),
            pool_owner,
            tuple(internal_helper_prefixes),
        )
        for i in range(0, len(items), chunk_size)
    ]
    results: dict[int, tuple[list[dict[str, object]], list[dict[str, object]], list[tuple[int, str]], dict[str, object]]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for batch_out in pool.map(_batch_lift_worker, payloads):
            for rva, val in batch_out:
                results[rva] = val
    return results


__all__ = [
    "NativeImageView",
    "callees",
    "classify_helpers_structural",
    "collect_lazy_call_sites",
    "lift_native_obf_batch",
    "lift_native_obf_method",
    "ops_to_prism_v1",
]
