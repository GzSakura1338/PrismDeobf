from __future__ import annotations

import collections
from pathlib import Path
import struct
import time
from typing import Optional

import capstone

from prismdeobf.api import ExecBudget, HostMode, MemProt, StopReason
from prismdeobf.api.sandbox import NetPolicyMode, ResourceQuota, SandboxPolicy
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.engine import PeBinaryImage
from prismdeobf.runtime import JarMetadataIndex, JniHostAbi, UnicornCpuBackend, jni_function_names
from prismdeobf.runtime.jni import _JMember, _JObj
from prismdeobf.runtime.os import Win64PeOsEnv
from prismdeobf.sandbox import HostEgressGuard, OfflineSandboxServiceImpl

from .config import DEFAULT_SEKAI_LAYOUT, SekaiImageLayout
from .vm_devirt import MASK64, parse_rip_target

DEFAULT_CRT_DLLS = (
    "api-ms-win-crt-heap-l1-1-0.dll",
    "api-ms-win-crt-runtime-l1-1-0.dll",
    "api-ms-win-crt-stdio-l1-1-0.dll",
    "api-ms-win-crt-string-l1-1-0.dll",
)


def mangle_jni_class(cls_name: str) -> str:
    return "Java_" + cls_name.replace("_", "_1").replace("/", "_")


def which_vm(va: int, *, layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT) -> int:
    bases = layout.vm_region_bases
    for i in range(len(bases) - 1, -1, -1):
        if va >= bases[i]:
            return i
    return -1


class DisasmCache:
    """按地址缓存单条 Capstone 反汇编结果，避免热循环重复切片与创建生成器。"""

    def __init__(self, cs: capstone.Cs, dump: bytes, image_base: int) -> None:
        self._cs = cs
        self._dump = dump
        self._image_base = image_base
        self._cache: dict[int, object] = {}

    def one(self, va: int, window: int = 15):
        if va in self._cache:
            return self._cache[va]
        off = va - self._image_base
        if not (0 <= off < len(self._dump)):
            self._cache[va] = None
            return None
        ins = next(self._cs.disasm(self._dump[off : off + window], va), None)
        self._cache[va] = ins
        return ins


def trace_stub_insns(
    cs: capstone.Cs,
    dump: bytes,
    stub_va: int,
    *,
    image_base: int = DEFAULT_SEKAI_LAYOUT.image_base,
    limit: int = 260,
    disasm_cache: Optional[DisasmCache] = None,
) -> list:
    cache = disasm_cache if disasm_cache is not None else DisasmCache(cs, dump, image_base)
    out = []
    cur = stub_va
    prev_mn = ""
    for _ in range(limit):
        off = cur - image_base
        if not (0 <= off < len(dump) - 15):
            break
        ins = cache.one(cur, 15)
        if ins is None or ins.mnemonic == "int3":
            break
        out.append(ins)
        if ins.mnemonic == "jmp" and ins.op_str.startswith("0x"):
            tgt = int(ins.op_str, 0)
            if abs(tgt - ins.address) > 0x1000:
                break
            if tgt > ins.address:
                cur = tgt
                prev_mn = ins.mnemonic
                continue
        if prev_mn == "xor" and ins.mnemonic in ("je", "jz") and ins.op_str.startswith("0x"):
            cur = int(ins.op_str, 0)
            prev_mn = ins.mnemonic
            continue
        prev_mn = ins.mnemonic
        cur += ins.size
    return out


def parse_stub_info(
    cs: capstone.Cs,
    dump: bytes,
    entry_va: int,
    *,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
) -> dict[str, object]:
    ib = layout.image_base
    info: dict[str, object] = {"entry_va": hex(entry_va)}
    cache = DisasmCache(cs, dump, ib)
    first = cache.one(entry_va, 16)
    assert first is not None and first.mnemonic == "jmp" and first.op_str.startswith("0x"), (hex(entry_va), first)
    stub_va = int(first.op_str, 0)
    info["stub_va"] = hex(stub_va)
    insns = trace_stub_insns(cs, dump, stub_va, image_base=ib, disasm_cache=cache)

    for idx in range(len(insns) - 3):
        if (
            insns[idx].mnemonic == "mov"
            and insns[idx].op_str.startswith("rax, qword ptr [rip ")
            and insns[idx + 1].mnemonic == "movabs"
            and insns[idx + 1].op_str.startswith("rcx, ")
            and insns[idx + 2].mnemonic == "xor"
        ):
            tgt = parse_rip_target(insns[idx])
            if tgt is not None:
                info["fnv_cache_va"] = hex(tgt)
            break

    for idx, ins in enumerate(insns):
        if ins.mnemonic == "mov" and ins.op_str == "r12, rdx":
            tail = insns[idx : idx + 35]
            r14_val = 0
            r14_c1 = None
            r14_c2 = None
            r14_key_va = None
            for ti, t in enumerate(tail):
                if t.mnemonic == "mov" and t.op_str.startswith("eax, ") and ti + 1 < len(tail) and tail[ti + 1].mnemonic == "xor":
                    a = int(t.op_str.split(", ")[1], 0)
                    b = int(tail[ti + 1].op_str.split(", ")[1], 0)
                    info["r13_init"] = hex(ib + (a ^ b))
                elif t.mnemonic == "movabs" and t.op_str.startswith("r14, "):
                    r14_c1 = int(t.op_str.split(", ")[1], 0)
                    r14_val = r14_c1
                elif t.mnemonic == "mov" and t.op_str.startswith("r10, qword ptr [rip "):
                    kv = parse_rip_target(t)
                    if kv is not None:
                        r14_key_va = kv
                        kval = struct.unpack_from("<Q", dump, kv - ib)[0]
                        r14_val ^= kval
                elif t.mnemonic == "movabs" and t.op_str.startswith("rax, "):
                    r14_c2 = int(t.op_str.split(", ")[1], 0)
                    r14_val ^= r14_c2
                elif t.mnemonic == "jmp" and t.op_str.startswith("0x"):
                    disp = int(t.op_str, 0)
                    info["vm_dispatch"] = hex(disp)
                    info["vm_index"] = which_vm(disp, layout=layout)
                    break
            assert r14_c1 is not None and r14_c2 is not None, f"stub {stub_va:#x} 缺少 r14 常量"
            info["r14_c1"] = hex(r14_c1)
            info["r14_c2"] = hex(r14_c2)
            info["r14_key_va"] = hex(r14_key_va) if r14_key_va is not None else None
            info["r14_init"] = hex(r14_val & MASK64)
            break
    assert "vm_index" in info and "r13_init" in info and "r14_init" in info, f"stub 解析失败: {info}"
    return info


def create_seeded_env(
    dll_bytes: bytes,
    dump_bytes: bytes,
    heap_bytes: bytes,
    jar_bytes: bytes,
    *,
    manifest_path: Optional[Path | str] = None,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
    crt_dlls: tuple[str, ...] = DEFAULT_CRT_DLLS,
    default_object_placeholders: bool = True,
):
    img = PeBinaryImage(dll_bytes)
    emu = UnicornCpuBackend().create_emulator(X86_64ArchSpec())
    sb = OfflineSandboxServiceImpl(
        SandboxPolicy(
            offline_strict=True,
            net_mode=NetPolicyMode.DROP_ALL,
            resources=ResourceQuota(max_guest_memory_mb=512, max_process_memory_mb=1536, max_cpu_percent=80),
        )
    )
    os_env = Win64PeOsEnv(
        probe_host_ntdll=False,
        export_manifest=str(manifest_path) if manifest_path is not None else None,
        keep_rwx_on_protect=True,
        stop_on_hard_error=True,
    )
    os_env.attach_sandbox(sb)
    os_env.initialize(emu, img)
    emu.set_resource_limiter(sb.resources)
    emu.memory.set_memory_limit(512 * 1024 * 1024)

    emu.memory.write(layout.image_base, dump_bytes)
    heap_span = (len(heap_bytes) + 0xFFFF) & ~0xFFFF
    if heap_span > 0:
        emu.memory.map(layout.heap_base, heap_span, MemProt.RW, label="seeded_heap")
        emu.memory.write(layout.heap_base, heap_bytes)

    mapped_crt: dict[str, int] = {}
    for dll_name in crt_dlls:
        mapped_crt[dll_name] = os_env._ensure_module_loaded(emu, dll_name, allow_unknown=False)

    jar_idx = JarMetadataIndex.from_jar_bytes(jar_bytes)
    jni = JniHostAbi(jar_index=jar_idx, sandbox=sb)
    jni.default_object_placeholders = default_object_placeholders
    jni.install(emu, HostMode.CONCRETE)

    current_owner = [""]
    jni.register_java_stub(
        "java/lang/invoke/MethodHandles$Lookup",
        "lookupClass",
        "()Ljava/lang/Class;",
        lambda _a: _JObj("java/lang/Class", current_owner[0]),
    )
    eg = HostEgressGuard(offline_strict=True)
    return emu, os_env, sb, eg, jni, current_owner, mapped_crt


def describe_jni_handle(jni: JniHostAbi, val: int) -> Optional[dict[str, object]]:
    if not val:
        return None
    if val in jni._sym_handles:
        s = jni._sym_handles[val]
        return {"kind": s.kind, "owner": s.owner, "name": s.name, "desc": s.desc, "static": s.is_static}
    if val in jni._h2o:
        o = jni._h2o[val]
        if isinstance(o, _JObj):
            return {"kind": "jobject", "cls": o.cls, "value": repr(o.value) if o.value is not None else None}
        return {"kind": "handle", "repr": repr(o)}
    m = getattr(jni, "_members", None)
    if isinstance(m, dict) and val in m:
        jm = m[val]
        if isinstance(jm, _JMember):
            return {"kind": "jmember", "cls": jm.cls, "name": jm.name, "sig": jm.sig, "static": jm.static}
    h2m = getattr(jni, "_h2m", None)
    if isinstance(h2m, dict) and val in h2m:
        jm = h2m[val]
        if isinstance(jm, _JMember):
            return {"kind": "jmember", "cls": jm.cls, "name": jm.name, "sig": jm.sig, "static": jm.static}
    return None


def classify_helper(
    va: int,
    events: list[dict[str, object]],
    ret_desc: Optional[dict[str, object]],
    ok: bool,
    *,
    anti_tamper_va: int = DEFAULT_SEKAI_LAYOUT.anti_tamper_va,
) -> str:
    if va == anti_tamper_va:
        return "anti_tamper"
    if not ok:
        return "failed"
    ops = [str(e["op"]) for e in events]
    if ret_desc and ret_desc.get("kind") in ("jmember", "method", "field"):
        for op_name, tag in (
            ("GetStaticMethodID", "get_static_method_id"),
            ("GetMethodID", "get_method_id"),
            ("GetStaticFieldID", "get_static_field_id"),
            ("GetFieldID", "get_field_id"),
        ):
            if op_name in ops:
                return tag
    for op_name, tag in (
        ("GetStaticMethodID", "get_static_method_id"),
        ("GetMethodID", "get_method_id"),
        ("GetStaticFieldID", "get_static_field_id"),
        ("GetFieldID", "get_field_id"),
        ("FindClass", "find_class"),
    ):
        if op_name in ops:
            return tag
    if "NewString" in ops or "NewStringUTF" in ops:
        return "new_string"
    if "ThrowNew" in ops or "Throw" in ops:
        return "throw"
    if ret_desc and ret_desc.get("kind") == "jobject":
        return "return_object"
    if not ops:
        return "pure_or_cached"
    return "other"


def _fmt_event(ev) -> dict[str, object]:
    return {
        "op": getattr(ev, "kind", getattr(ev, "op", "")),
        "target": str(getattr(ev, "target", "")),
        "args": [repr(a) for a in getattr(ev, "args", ())],
        "result": repr(getattr(ev, "result", None)),
    }


def _match_loader_exports(exports: list[dict[str, object]], native_classes: dict[str, list[dict[str, object]]]) -> tuple[list[dict[str, object]], dict[str, str]]:
    loader_exports = [e for e in exports if "sekaiLoader" in str(e["name"])]
    export_to_cls: dict[str, str] = {}
    for cls in native_classes:
        prefix = mangle_jni_class(cls) + "__00024sekaiLoader__"
        matches = [str(e["name"]) for e in loader_exports if str(e["name"]).startswith(prefix)]
        if matches:
            export_to_cls[matches[0]] = cls
    return loader_exports, export_to_cls


def capture_sekai_bindings(
    dll_bytes: bytes,
    dump_bytes: bytes,
    heap_bytes: bytes,
    jar_bytes: bytes,
    exports: list[dict[str, object]],
    native_classes: dict[str, list[dict[str, object]]],
    *,
    manifest_path: Optional[Path | str] = None,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
    iat_range: Optional[tuple[int, int]] = None,
) -> dict[str, object]:
    cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    loader_exports, export_to_cls = _match_loader_exports(exports, native_classes)
    expected_methods: set[tuple[str, str, str]] = set()
    for cls, ms in native_classes.items():
        for m in ms:
            if m["name"] in ("$sekaiSeed", "$sekaiLoader"):
                continue
            expected_methods.add((cls, str(m["name"]), str(m["desc"])))

    emu, _os_env, sb, eg, jni, current_owner, mapped_crt = create_seeded_env(
        dll_bytes, dump_bytes, heap_bytes, jar_bytes, manifest_path=manifest_path, layout=layout
    )
    iat_unmapped: list[tuple[str, str]] = []
    if iat_range is not None:
        for va in range(iat_range[0], iat_range[1], 8):
            ptr = struct.unpack_from("<Q", dump_bytes, va - layout.image_base)[0]
            if ptr and not emu.memory.is_mapped(ptr, 4):
                iat_unmapped.append((hex(va), hex(ptr)))

    loader_results: list[dict[str, object]] = []
    with sb.resources, eg:
        for i, exp in enumerate(loader_exports):
            ename = str(exp["name"])
            if ename not in export_to_cls:
                continue
            cls = export_to_cls[ename]
            va = int(str(exp["va"]), 16)
            current_owner[0] = cls
            cls_h = jni._find_class_handle(cls)
            lk_h = jni._alloc_handle(_JObj("java/lang/invoke/MethodHandles$Lookup", cls))
            before_n = len(jni.discovered_bindings())
            t1 = time.perf_counter()
            st = emu.call(
                va,
                (jni.env_ptr, cls_h, lk_h),
                abi="win64",
                budget=ExecBudget(max_instructions=50_000_000, max_wall_seconds=10.0, slice_insns=5_000_000),
            )
            after_n = len(jni.discovered_bindings())
            assert st.reason == StopReason.RETURNED and jni._pending_exception is None, (
                f"loader {cls} 异常: {st} exc={jni._pending_exception}"
            )
            loader_results.append({
                "index": i,
                "class": cls,
                "export": ename,
                "va": hex(va),
                "reason": st.reason.name,
                "return_value": hex(st.return_value),
                "registered_count": after_n - before_n,
                "wall_seconds": round(time.perf_counter() - t1, 3),
            })

    bindings_out: list[dict[str, object]] = []
    got_methods: set[tuple[str, str, str]] = set()
    for b in jni.discovered_bindings():
        si = parse_stub_info(cs, dump_bytes, b.native_addr, layout=layout)
        got_methods.add((b.java_owner, b.java_name, b.java_desc))
        kind = "init" if b.java_name.startswith("$sekaiInit") else "biz"
        bindings_out.append({
            "owner": b.java_owner,
            "name": b.java_name,
            "desc": b.java_desc,
            "is_static": b.is_static,
            "kind": kind,
            "source": b.source,
            **si,
        })

    return {
        "crt_modules": {k: hex(v) for k, v in mapped_crt.items()},
        "iat_unmapped": iat_unmapped,
        "loader_count": len(loader_results),
        "binding_count": len(bindings_out),
        "missing": [list(x) for x in sorted(expected_methods - got_methods)],
        "extra": [list(x) for x in sorted(got_methods - expected_methods)],
        "loaders": loader_results,
        "bindings": bindings_out,
    }


def resolve_sekai_helpers(
    dll_bytes: bytes,
    dump_bytes: bytes,
    heap_bytes: bytes,
    seeded_data: bytes,
    jar_bytes: bytes,
    exports: list[dict[str, object]],
    native_classes: dict[str, list[dict[str, object]]],
    bindings: list[dict[str, object]],
    devirt_summary: Optional[dict[str, object]] = None,
    *,
    manifest_path: Optional[Path | str] = None,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
    exclude_extra_vas: tuple[int, ...] = (),
) -> tuple[dict[str, object], dict[str, object], bytes]:
    cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    loader_exports, export_to_cls = _match_loader_exports(exports, native_classes)
    emu, _os_env, sb, eg, jni, current_owner, _crt = create_seeded_env(
        dll_bytes, dump_bytes, heap_bytes, jar_bytes, manifest_path=manifest_path, layout=layout
    )

    method_entry_vas = {int(str(b["entry_va"]), 16) for b in bindings}
    export_vas = {int(str(e["va"]), 16) for e in exports}
    exclude_vas = method_entry_vas | export_vas | set(exclude_extra_vas)

    helper_freq: collections.Counter[int] = collections.Counter()
    if devirt_summary is not None:
        for m in devirt_summary.get("methods", []):  # type: ignore[union-attr]
            for h in m.get("helpers", []):
                if "<" in h:
                    continue
                va = int(h, 16)
                if va < layout.text_helper_va_limit and va not in exclude_vas:
                    helper_freq[va] += 1

    scanned_stubs: set[int] = set()
    scan_lo, scan_hi = layout.text_helper_scan_range
    tgt_lo, tgt_hi = layout.text_helper_target_range
    for off in range(scan_lo, min(scan_hi, len(dump_bytes) - 5), 16):
        if dump_bytes[off] == 0xE9:
            rel = struct.unpack_from("<i", dump_bytes, off + 1)[0]
            va = layout.image_base + off
            tgt = va + 5 + rel
            if tgt_lo <= tgt < tgt_hi and va not in exclude_vas:
                scanned_stubs.add(va)

    helper_vas = sorted(set(helper_freq.keys()) | scanned_stubs | {layout.anti_tamper_va, layout.memcpy_helper_va})

    with sb.resources, eg:
        for exp in loader_exports:
            ename = str(exp["name"])
            if ename not in export_to_cls:
                continue
            cls = export_to_cls[ename]
            va = int(str(exp["va"]), 16)
            current_owner[0] = cls
            cls_h = jni._find_class_handle(cls)
            lk_h = jni._alloc_handle(_JObj("java/lang/invoke/MethodHandles$Lookup", cls))
            st = emu.call(
                va,
                (jni.env_ptr, cls_h, lk_h),
                abi="win64",
                budget=ExecBudget(max_instructions=50_000_000, max_wall_seconds=10.0, slice_insns=5_000_000),
            )
            assert st.reason == StopReason.RETURNED and jni._pending_exception is None, (cls, st, jni._pending_exception)

        post_data = bytes(emu.memory.read(layout.data_base, layout.data_size))
        scanned = jni.scan_global_cache(emu, layout.data_base, layout.data_base + layout.data_size)
        modified_qwords: list[dict[str, object]] = []
        for off in range(0, min(len(seeded_data), len(post_data)), 8):
            old_q = struct.unpack_from("<Q", seeded_data, off)[0]
            new_q = struct.unpack_from("<Q", post_data, off)[0]
            if old_q != new_q:
                slot_va = layout.data_base + off
                desc = describe_jni_handle(jni, new_q)
                if desc is None and slot_va in scanned:
                    desc = scanned[slot_va]
                modified_qwords.append({
                    "slot_va": hex(slot_va),
                    "old": hex(old_q),
                    "new": hex(new_q),
                    "desc": desc,
                })

        jni_names = jni_function_names()
        jni_slots: dict[str, dict[str, object]] = {}
        diffs: set[int] = set()
        prev_key: Optional[int] = None
        for idx, name in enumerate(jni_names):
            slot_va = layout.jni_table_base + idx * 8
            off = slot_va - layout.data_base
            if not (0 <= off <= len(post_data) - 8):
                continue
            raw_q = struct.unpack_from("<Q", post_data, off)[0]
            if raw_q == 0:
                continue
            exp_ptr = jni._stub_base + idx * 16
            key = raw_q ^ exp_ptr
            if prev_key is not None and idx > 4:
                diffs.add((key - prev_key) & MASK64)
            prev_key = key
            jni_slots[hex(slot_va)] = {
                "index": idx,
                "name": name,
                "raw": hex(raw_q),
                "expected_ptr": hex(exp_ptr),
                "xor_key": hex(key),
            }

        global_slots_obj: dict[str, object] = {
            "data_base": hex(layout.data_base),
            "data_size": layout.data_size,
            "jni_table_base": hex(layout.jni_table_base),
            "jni_slot_count": len(jni_slots),
            "jni_key_deltas": [hex(d) for d in sorted(diffs)],
            "jni_slots": jni_slots,
            "constants": {},
            "modified_after_loaders_count": len(modified_qwords),
            "modified_after_loaders": modified_qwords,
            "scanned_global_cache": {hex(k): v for k, v in sorted(scanned.items())},
        }

        resolved: dict[str, dict[str, object]] = {}
        cat_counts: collections.Counter[str] = collections.Counter()
        for va in helper_vas:
            va_hex = hex(va)
            if va == layout.memcpy_helper_va:
                cat_counts["memcpy"] += 1
                resolved[va_hex] = {
                    "va": va_hex, "kind": "memcpy", "freq": helper_freq[va], "ok": True,
                    "events": [], "written_slots": [], "return_value": None, "return_desc": None,
                }
                continue
            if va == layout.anti_tamper_va:
                cat_counts["anti_tamper"] += 1
                resolved[va_hex] = {
                    "va": va_hex, "kind": "anti_tamper", "freq": helper_freq[va], "ok": True,
                    "events": [], "written_slots": [], "return_value": None, "return_desc": None,
                }
                continue
            stub_info: Optional[dict[str, object]]
            try:
                stub_info = parse_stub_info(cs, dump_bytes, va, layout=layout)
            except Exception as exc:
                stub_info = {"parse_error": str(exc)}

            jni._events.clear()
            jni._pending_exception = None
            before_data = bytes(emu.memory.read(layout.data_base, layout.data_size))
            st = None
            err_msg = None
            try:
                st = emu.call(
                    va,
                    (jni.env_ptr,),
                    abi="win64",
                    budget=ExecBudget(max_instructions=20_000_000, max_wall_seconds=3.0, slice_insns=2_000_000),
                )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"

            after_data = bytes(emu.memory.read(layout.data_base, layout.data_size))
            written_slots: list[dict[str, object]] = []
            for off in range(0, layout.data_size, 8):
                bq = struct.unpack_from("<Q", before_data, off)[0]
                aq = struct.unpack_from("<Q", after_data, off)[0]
                if bq != aq:
                    written_slots.append({
                        "slot_va": hex(layout.data_base + off),
                        "old": hex(bq),
                        "new": hex(aq),
                        "desc": describe_jni_handle(jni, aq),
                    })

            evs = [_fmt_event(e) for e in jni._events]
            exc_after = jni._pending_exception
            jni._pending_exception = None
            ok = st is not None and st.reason == StopReason.RETURNED and err_msg is None
            ret_val = st.return_value if st is not None else 0
            ret_desc = describe_jni_handle(jni, ret_val) if ok else None
            kind = classify_helper(va, evs, ret_desc, ok, anti_tamper_va=layout.anti_tamper_va)
            cat_counts[kind] += 1

            semantic: dict[str, object] = {}
            for e in evs:
                if e["op"] in ("FindClass", "GetMethodID", "GetStaticMethodID", "GetFieldID", "GetStaticFieldID", "NewStringUTF", "NewString", "ThrowNew"):
                    semantic[str(e["op"])] = e["target"]
            if not semantic and ret_desc and (ret_desc.get("kind") == "jclass" or ret_desc.get("owner")):
                semantic["return"] = ret_desc

            resolved[va_hex] = {
                "va": va_hex,
                "kind": kind,
                "freq": helper_freq[va],
                "ok": ok,
                "stop_reason": st.reason.name if st is not None else None,
                "error": err_msg,
                "pending_exception": exc_after,
                "return_value": hex(ret_val) if ok else None,
                "return_desc": ret_desc,
                "semantic": semantic,
                "events": evs,
                "written_slots": written_slots,
                "stub_info": stub_info,
            }

        helpers_obj: dict[str, object] = {
            "total_helpers": len(helper_vas),
            "category_counts": dict(cat_counts.most_common()),
            "resolved_ok": sum(1 for v in resolved.values() if v["ok"]),
            "failed_count": sum(1 for v in resolved.values() if not v["ok"]),
            "helpers": resolved,
        }
        return global_slots_obj, helpers_obj, post_data
