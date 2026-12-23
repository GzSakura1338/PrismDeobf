from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
import time
from typing import Optional

import capstone
import pefile

from prismdeobf.api import ExecBudget, HostMode, MemProt, StopReason
from prismdeobf.api.sandbox import NetPolicyMode, ResourceQuota, SandboxPolicy
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.engine import PeBinaryImage
from prismdeobf.runtime import JarMetadataIndex, JniHostAbi, UnicornCpuBackend, jni_function_names
from prismdeobf.runtime.jni import _JObj
from prismdeobf.runtime.os import Win64PeOsEnv
from prismdeobf.sandbox import HostEgressGuard, OfflineSandboxServiceImpl

from ..config import SekaiImageLayout
from ..stage2_devirt.state import StaticMemory
from ..stage2_devirt.vm_devirt import devirtualize_cfg, extract_vm_specs
from .crypto import _chacha20_block, _chacha20_stream, _rotl32, _rotl64
from .helpers import (
    DEFAULT_CRT_DLLS,
    MASK64,
    _fmt_event,
    classify_helper,
    describe_jni_handle,
    mangle_jni_class,
    parse_rip_target,
    parse_stub_info,
)
from .loader import SekaiLoaderArtifacts
from .pe_unpack import ExecutorInfo, SekaiUnpackResult, ViatEntry, _BSS_FNV_CACHE_OFF, _detect_sekai_vtbl_base

_FETCH_U8_SIG = bytes.fromhex(
    "410fb64d0049ffc54c89f04c89f248c1ea134831d04831c825ff0000004931ce49c1c60d"
)



@dataclass
class SekaiWorkspace:
    artifacts: SekaiLoaderArtifacts
    unpack_result: SekaiUnpackResult
    layout: SekaiImageLayout
    executors: tuple[ExecutorInfo, ...]
    static_memory: StaticMemory
    bindings: list[dict[str, object]]
    exports: list[dict[str, object]]
    global_slots: dict[str, object]
    resolved_helpers: dict[str, object]
    all_bindings: dict[str, object]
    fnv_cache_patched: int = 0
    zero_const_slots: tuple[int, ...] = ()
    warnings: list[str] = field(default_factory=list)



def _scan_cmpxchg64_data_slots(
    img_bytes: bytes,
    image_base: int,
    vmp0_range: tuple[int, int],
    data_base: int,
    data_size: int,
) -> set[int]:
    slots: set[int] = set()
    if vmp0_range == (0, 0) or not data_base or not data_size:
        return slots
    lo = max(0, vmp0_range[0] - image_base)
    hi = min(len(img_bytes), vmp0_range[1] - image_base)
    data_end = data_base + data_size
    pos = lo
    while pos < hi:
        idx = img_bytes.find(b"\xF0", pos, hi)
        if idx < 0:
            break
        if (
            idx + 9 <= hi
            and img_bytes[idx + 1] in (0x48, 0x4C)
            and img_bytes[idx + 2 : idx + 4] == b"\x0F\xB1"
            and (img_bytes[idx + 4] & 0xC7) == 0x05
        ):
            disp = struct.unpack_from("<i", img_bytes, idx + 5)[0]
            slot_va = image_base + idx + 9 + disp
            if data_base <= slot_va < data_end:
                slots.add(slot_va & ~7)
        pos = idx + 1
    return slots


def _run_sekai_seed_with_fast_chacha20(
    emu,
    os_env: Win64PeOsEnv,
    cs: capstone.Cs,
    unpacked_image: bytes,
    layout: SekaiImageLayout,
    executors: list[ExecutorInfo],
    seed_va: int,
    env_ptr: int,
    cls_h: int,
    buf_h: int,
    seed_bytes: bytes,
):
    from unicorn import UC_HOOK_CODE
    from unicorn.x86_const import (
        UC_X86_REG_R12,
        UC_X86_REG_R13,
        UC_X86_REG_R14,
        UC_X86_REG_RSP,
    )
    # 复用顶部导入的 devirtualize_cfg 与 extract_vm_specs

    si = parse_stub_info(cs, unpacked_image, seed_va, layout=layout)
    vm_idx = int(si.get("vm_index", -1))
    loop_candidates: dict[int, tuple[int, tuple[int, int]]] = {}
    vm_spec = None
    if si.get("mode") == "vm" and 0 <= vm_idx < len(executors):
        vm_ex = executors[vm_idx]
        lay_s = SekaiImageLayout(
            **{
                **layout.__dict__,
                "vm_bases": (vm_ex.base_va,),
                "vm_region_bases": (vm_ex.base_va,),
            }
        )
        specs_s = extract_vm_specs(
            unpacked_image,
            [dict(si, vm_index=0)],
            layout=lay_s,
            executors=[vm_ex],
        )
        vm_spec = specs_s.get(0)
        if vm_spec is not None:
            cfg = devirtualize_cfg(
                unpacked_image,
                vm_spec,
                int(str(si["r13_init"]), 16),
                int(str(si["r14_init"]), 16),
            )
            blocks = cfg["blocks"]
            edges = cfg["edges"]
            for bid, insns in blocks.items():  # type: ignore[union-attr]
                if not insns or insns[-1].kind != "JCC":
                    continue
                imms = [int(i.args[0]) for i in insns if i.kind == "PUSH_IMM32" and int(i.args[0]) >= 256]
                if not imms:
                    continue
                exit_tgt: Optional[tuple[int, int]] = None
                for tgt in edges.get(bid, []):  # type: ignore[union-attr]
                    seen: set[tuple[int, int]] = set()
                    q = [tgt]
                    returns_to_head = False
                    while q:
                        cur = q.pop()
                        if cur == bid:
                            returns_to_head = True
                            break
                        if cur in seen:
                            continue
                        seen.add(cur)
                        q.extend(edges.get(cur, []))  # type: ignore[union-attr]
                    if not returns_to_head:
                        exit_tgt = tgt
                        break
                if exit_tgt is not None:
                    for imm in imms:
                        loop_candidates[imm] = (bid[0], exit_tgt)

    if vm_spec is not None and loop_candidates and len(seed_bytes) >= 44:
        allocs_before = set(os_env._heap_sizes.keys())
        nonce = seed_bytes[32:44]
        state: dict[str, object] = {
            "done": False,
            "hits": 0,
            "buf_va": 0,
            "stream_sz": 0,
            "loop_head": 0,
            "exit_tgt": None,
        }
        uc = emu._uc
        disp_lo = vm_spec.disp_va
        disp_hi = vm_spec.disp_hi
        rsp_off = vm_spec.rsp_off

        def _on_fetch(uc_inst, _addr: int, _size: int, _ud: object) -> None:
            if state["done"]:
                return
            if not state["loop_head"] and len(os_env._heap_sizes) > len(allocs_before):
                new_allocs = [(a, os_env._heap_sizes[a]) for a in os_env._heap_sizes if a not in allocs_before]
                bva, bsz = max(new_allocs, key=lambda x: x[1])
                if bsz in loop_candidates:
                    lhead, etgt = loop_candidates[bsz]
                    state["buf_va"] = bva
                    state["stream_sz"] = bsz
                    state["loop_head"] = lhead
                    state["exit_tgt"] = etgt
            lhead = int(state["loop_head"])  # type: ignore[arg-type]
            if lhead and uc_inst.reg_read(UC_X86_REG_R13) == lhead:
                ret_rip = struct.unpack("<Q", uc_inst.mem_read(uc_inst.reg_read(UC_X86_REG_RSP), 8))[0]
                if disp_lo <= ret_rip <= disp_hi:
                    hits = int(state["hits"]) + 1  # type: ignore[arg-type]
                    state["hits"] = hits
                    if hits == 65:
                        cur_r12 = uc_inst.reg_read(UC_X86_REG_R12)
                        vm_rsp = struct.unpack("<Q", uc_inst.mem_read(cur_r12 + rsp_off, 8))[0]
                        lo = vm_rsp - 0x400
                        hi = vm_rsp + 0x4000
                        while hi > lo and not emu.memory.is_mapped(lo, hi - lo):
                            hi -= 0x100
                        if hi > lo:
                            smem = bytes(uc_inst.mem_read(lo, hi - lo))
                            n_idx = smem.find(nonce)
                            if n_idx >= 52:
                                st16 = struct.unpack_from("<16I", smem, n_idx - 52)
                                bva = int(state["buf_va"])  # type: ignore[arg-type]
                                bsz = int(state["stream_sz"])  # type: ignore[arg-type]
                                b0 = _chacha20_stream(st16[0:4], st16[4:12], st16[13:16], 0, 64)
                                if b0 == bytes(uc_inst.mem_read(bva, 64)):
                                    full_ks = _chacha20_stream(st16[0:4], st16[4:12], st16[13:16], 0, bsz)
                                    uc_inst.mem_write(bva, full_ks)
                                    etgt = state["exit_tgt"]
                                    uc_inst.reg_write(UC_X86_REG_R13, etgt[0])  # type: ignore[index]
                                    uc_inst.reg_write(UC_X86_REG_R14, etgt[1])  # type: ignore[index]
                                    state["done"] = True

        hid = uc.hook_add(UC_HOOK_CODE, _on_fetch, begin=vm_spec.base_va, end=vm_spec.base_va)
        try:
            st_sd = emu.call(
                seed_va,
                (env_ptr, cls_h, buf_h),
                abi="win64",
                budget=ExecBudget(max_instructions=80_000_000, max_wall_seconds=30.0, slice_insns=5_000_000),
            )
        finally:
            uc.hook_del(hid)
        if state["done"] or st_sd.reason not in (StopReason.BUDGET_INSNS, StopReason.BUDGET_TIME):
            return st_sd

    return emu.call(
        seed_va,
        (env_ptr, cls_h, buf_h),
        abi="win64",
        budget=ExecBudget(max_instructions=3_000_000_000, max_wall_seconds=180.0, slice_insns=10_000_000),
    )


def _patch_fnv_caches(
    emu,
    img_bytes: bytes,
    image_base: int,
    vmp0_range: tuple[int, int],
) -> int:
    # 扫描 VmpLifter 发射的 FNV-1a64 缓存校验序列：
    # 49 B8 <expected:u64> 48 8B 05 <cache_disp:i32> 48 B9 <salt:u64> 4C/48 31 C1 48 39 C8
    if vmp0_range == (0, 0):
        return 0
    lo = max(0, vmp0_range[0] - image_base)
    hi = min(len(img_bytes) - 33, vmp0_range[1] - image_base)
    patched: dict[int, int] = {}
    pos = lo
    while pos < hi:
        idx = img_bytes.find(b"\x49\xB8", pos, hi)
        if idx < 0:
            break
        if (
            idx + 33 <= len(img_bytes)
            and img_bytes[idx + 10:idx + 13] == b"\x48\x8B\x05"
            and img_bytes[idx + 17:idx + 19] == b"\x48\xB9"
            and img_bytes[idx + 27:idx + 30] in (b"\x4C\x31\xC1", b"\x48\x31\xC1")
            and img_bytes[idx + 30:idx + 33] == b"\x48\x39\xC8"
        ):
            expected_fnv = struct.unpack_from("<Q", img_bytes, idx + 2)[0]
            disp = struct.unpack_from("<i", img_bytes, idx + 13)[0]
            salt = struct.unpack_from("<Q", img_bytes, idx + 19)[0]
            slot_va = image_base + idx + 17 + disp
            token = (expected_fnv ^ salt) & MASK64
            if slot_va not in patched and emu.memory.is_mapped(slot_va, 8):
                emu.memory.write_u64(slot_va, token)
                patched[slot_va] = token
        pos = idx + 2
    return len(patched)


def _match_export_for_loader(
    exports: list[dict[str, object]],
    cls: str,
    loader_method: str,
) -> Optional[dict[str, object]]:
    mangled_cls = mangle_jni_class(cls)
    mangled_m = loader_method.replace("_", "_1").replace("$", "_00024")
    prefix = f"{mangled_cls}_{mangled_m}__"
    for exp in exports:
        ename = str(exp["name"])
        if ename.startswith(prefix):
            return exp
    # Fallback: match class + MethodHandles$Lookup signature
    for exp in exports:
        ename = str(exp["name"])
        if ename.startswith(f"{mangled_cls}_") and "MethodHandles_00024Lookup" in ename:
            return exp
    return None


def _read_pe_exports(raw_pe: bytes, image_base: int) -> list[dict[str, object]]:
    pe = pefile.PE(data=raw_pe, fast_load=True)
    try:
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
        out: list[dict[str, object]] = []
        if hasattr(pe, "DIRECTORY_ENTRY_EXPORT") and pe.DIRECTORY_ENTRY_EXPORT:
            for sym in pe.DIRECTORY_ENTRY_EXPORT.symbols:
                if sym.name:
                    nm = sym.name.decode("ascii", errors="ignore")
                    out.append({"name": nm, "rva": int(sym.address), "va": hex(image_base + int(sym.address))})
        return out
    finally:
        pe.close()


def _wire_pe_imports_and_viat(
    emu,
    os_env: Win64PeOsEnv,
    img_obj: PeBinaryImage,
    unpack_res: SekaiUnpackResult,
) -> dict[int, str]:
    crt_exports: dict[int, str] = {}
    ib = unpack_res.image_base

    # 1. 标准/引导 PE 导入表
    for imp in img_obj.imports():
        if not imp.iat_va:
            continue
        target_va = 0
        if imp.name and not imp.name.startswith("ord_"):
            target_va = os_env._resolve_export_or_register(emu, imp.dll, imp.name)
            if target_va:
                crt_exports[target_va] = f"{imp.dll.lower()}!{imp.name}"
        elif imp.ordinal is not None:
            base = os_env._ensure_module_loaded(emu, imp.dll, allow_unknown=True)
            for mod_name, mbase in os_env._module_bases.items():
                if mbase == base:
                    target_va = os_env._module_ordinals.get(mod_name, {}).get(imp.ordinal, 0)
                    if target_va:
                        crt_exports[target_va] = f"{imp.dll.lower()}!#{imp.ordinal}"
                    break
        if target_va and emu.memory.is_mapped(imp.iat_va, 8):
            emu.memory.write_u64(imp.iat_va, target_va)
            crt_exports[imp.iat_va] = crt_exports.get(target_va, f"{imp.dll.lower()}!{imp.name}")

    # 2. VIAT 虚拟导入表（写入 BSS_VIAT_SLOTS 与 orig_iat_slot -> thunk_va）
    if unpack_res.viat_entries and unpack_res.viat_bss_rva:
        bss_va = ib + unpack_res.viat_bss_rva
        xkey = unpack_res.viat_xor_key
        for idx, ent in enumerate(unpack_res.viat_entries):
            fn_va = 0
            label = f"{ent.dll_name.lower()}!{ent.api_name if not ent.by_ordinal else f'#{ent.ordinal}'}"
            if not ent.by_ordinal and ent.api_name:
                fn_va = os_env._resolve_export_or_register(emu, ent.dll_name, ent.api_name)
            elif ent.by_ordinal:
                base = os_env._ensure_module_loaded(emu, ent.dll_name, allow_unknown=True)
                for mod_name, mbase in os_env._module_bases.items():
                    if mbase == base:
                        fn_va = os_env._module_ordinals.get(mod_name, {}).get(ent.ordinal, 0)
                        break
            if not fn_va:
                continue
            crt_exports[fn_va] = label
            slot_va = bss_va + idx * 8
            if emu.memory.is_mapped(slot_va, 8):
                emu.memory.write_u64(slot_va, (fn_va ^ xkey) & MASK64)
            if ent.orig_iat_slot_rva:
                orig_slot_va = ib + ent.orig_iat_slot_rva
                crt_exports[orig_slot_va] = label
                if ent.thunk_rva:
                    thunk_va = ib + ent.thunk_rva
                    crt_exports[thunk_va] = label
                    if emu.memory.is_mapped(orig_slot_va, 8):
                        emu.memory.write_u64(orig_slot_va, thunk_va)
                elif emu.memory.is_mapped(orig_slot_va, 8):
                    emu.memory.write_u64(orig_slot_va, fn_va)

    # 3. 标记所有已加载伪导出桩（兜底识别任何动态 GetProcAddress 解析）
    for stub_va, (mod_n, sym_n) in os_env.all_stub_targets().items():
        crt_exports.setdefault(stub_va, f"{mod_n}!{sym_n}")
    return crt_exports


def bootstrap_sekai_session(
    artifacts: SekaiLoaderArtifacts,
    unpack_res: SekaiUnpackResult,
    layout: SekaiImageLayout,
    executors: list[ExecutorInfo],
    jar_bytes: bytes,
    *,
    work_dir: Optional[Path | str] = None,
) -> SekaiWorkspace:
    warnings: list[str] = list(unpack_res.warnings)
    ib = unpack_res.image_base
    img_obj = PeBinaryImage(artifacts.raw_dll_bytes)
    exports = _read_pe_exports(artifacts.raw_dll_bytes, ib)
    exp_map = {str(e["name"]): int(str(e["va"]), 16) for e in exports}

    emu = UnicornCpuBackend().create_emulator(X86_64ArchSpec())
    sb = OfflineSandboxServiceImpl(
        SandboxPolicy(
            offline_strict=True,
            net_mode=NetPolicyMode.DROP_ALL,
            resources=ResourceQuota(max_guest_memory_mb=512, max_process_memory_mb=2048, max_cpu_percent=80),
        )
    )
    os_env = Win64PeOsEnv(
        probe_host_ntdll=False,
        keep_rwx_on_protect=True,
        stop_on_hard_error=True,
    )
    os_env.attach_sandbox(sb)
    os_env.initialize(emu, img_obj)
    emu.set_resource_limiter(sb.resources)
    emu.memory.set_memory_limit(512 * 1024 * 1024)

    # 覆盖写入已静态解密的内存镜像
    emu.memory.write(ib, unpack_res.unpacked_image)
    for dll_name in DEFAULT_CRT_DLLS:
        os_env._ensure_module_loaded(emu, dll_name, allow_unknown=False)

    crt_exports = _wire_pe_imports_and_viat(emu, os_env, img_obj, unpack_res)
    fnv_patched = _patch_fnv_caches(emu, unpack_res.unpacked_image, ib, layout.uvt_trampoline_range)

    # 标记 boot_done = 1，防止原始入口点二次执行壳引导
    if unpack_res.vmp2_rva_base:
        boot_done_va = ib + unpack_res.vmp2_rva_base + 0x300
        if emu.memory.is_mapped(boot_done_va, 4):
            emu.memory.write_u32(boot_done_va, 1)

    jar_idx = JarMetadataIndex.from_jar_bytes(jar_bytes)
    jni = JniHostAbi(jar_index=jar_idx, sandbox=sb)
    jni.default_object_placeholders = True
    jni.install(emu, HostMode.CONCRETE)

    current_owner = [""]
    jni.register_java_stub(
        "java/lang/invoke/MethodHandles$Lookup",
        "lookupClass",
        "()Ljava/lang/Class;",
        lambda _a: _JObj("java/lang/Class", current_owner[0]),
    )
    eg = HostEgressGuard(offline_strict=True)
    cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)

    with sb.resources, eg:
        # 1. 执行原始 DllMain（若存在且不同于当前被替换的 EP）
        if unpack_res.orig_entry_rva and unpack_res.orig_entry_rva != (img_obj.entry_point - ib):
            orig_ep_va = ib + unpack_res.orig_entry_rva
            if emu.memory.is_mapped(orig_ep_va, 4):
                st_dm = emu.call(
                    orig_ep_va,
                    (ib, 1, 0),
                    abi="win64",
                    budget=ExecBudget(max_instructions=30_000_000, max_wall_seconds=15.0, slice_insns=5_000_000),
                )
                if st_dm.reason != StopReason.RETURNED:
                    warnings.append(f"orig DllMain 停止异常: {st_dm.reason.name} {st_dm.message}")

        # 2. 记录 .data 快照并调用 JNI_OnLoad
        pre_onload_data = bytes(emu.memory.read(layout.data_base, layout.data_size)) if layout.data_base and layout.data_size else b""
        jni_onload_va = exp_map.get("JNI_OnLoad", 0)
        if not jni_onload_va:
            raise RuntimeError("原生库缺少导出符号 JNI_OnLoad")

        st_ol = emu.call(
            jni_onload_va,
            (jni.vm_ptr, 0),
            abi="win64",
            budget=ExecBudget(max_instructions=200_000_000, max_wall_seconds=45.0, slice_insns=10_000_000),
        )
        if st_ol.reason != StopReason.RETURNED:
            raise RuntimeError(f"JNI_OnLoad 执行失败: reason={st_ol.reason.name} msg={st_ol.message} exc={jni._pending_exception}")
        if st_ol.return_value == 0xFFFFFFFF or (st_ol.return_value & 0xFFFFFFFF) == 0xFFFFFFFF:
            raise RuntimeError(f"JNI_OnLoad 返回 JNI_ERR (-1): hard_errors={os_env.hard_errors} exc={jni._pending_exception}")

        post_onload_data = bytes(emu.memory.read(layout.data_base, layout.data_size)) if layout.data_base and layout.data_size else b""
        jni_table_base = _detect_sekai_vtbl_base(post_onload_data, layout.data_base, jni._stub_base)

        # 3. 定位并调用 $sekaiSeed(env, loader_cls, DirectByteBuffer(64))
        seed_va = 0
        for b in jni.discovered_bindings():
            if b.java_owner == artifacts.loader_class and b.java_name == artifacts.seed_method_name:
                seed_va = b.native_addr
                break
        if not seed_va:
            for b in jni.discovered_bindings():
                if b.java_desc == "(Ljava/nio/ByteBuffer;)V":
                    seed_va = b.native_addr
                    break
        if not seed_va:
            raise RuntimeError(f"JNI_OnLoad 未注册种子入口 {artifacts.loader_class}.{artifacts.seed_method_name}")

        seed_guest_va = os_env.alloc_guest_memory(emu, len(artifacts.seed_buffer), align=16, zero=False)
        emu.memory.write(seed_guest_va, artifacts.seed_buffer)
        loader_cls_h = jni._find_class_handle(artifacts.loader_class)
        buf_h = jni._alloc_handle(_JObj("java/nio/DirectByteBuffer", (seed_guest_va, len(artifacts.seed_buffer))))
        jni._pending_exception = None
        st_sd = _run_sekai_seed_with_fast_chacha20(
            emu,
            os_env,
            cs,
            unpack_res.unpacked_image,
            layout,
            executors,
            seed_va,
            jni.env_ptr,
            loader_cls_h,
            buf_h,
            artifacts.seed_buffer,
        )
        if st_sd.reason != StopReason.RETURNED or jni._pending_exception is not None:
            raise RuntimeError(f"{artifacts.seed_method_name} 执行失败: reason={st_sd.reason.name} msg={st_sd.message} exc={jni._pending_exception}")

        # 4. 保存 seeded 状态快照（含已解锁的 sekai_vmp_rt_keys 与已解密的 sekai_buf 堆）
        seeded_dump = bytes(emu.memory.read(ib, unpack_res.size_of_image))
        heap_end = os_env._heap_ptr
        heap_size = max(0, heap_end - layout.heap_base)
        seeded_heap = bytes(emu.memory.read(layout.heap_base, heap_size)) if heap_size > 0 else b""
        seeded_data = bytes(emu.memory.read(layout.data_base, layout.data_size)) if layout.data_base and layout.data_size else b""

        # 更新 layout 的 jni_table_base
        eff_layout = SekaiImageLayout(
            **{
                **layout.__dict__,
                "jni_table_base": jni_table_base,
            }
        )

        # 5. 逐类驱动 $sekaiLoader 捕获全部业务 native 方法绑定
        loader_results: list[dict[str, object]] = []
        before_bind_ids = {id(b) for b in jni.discovered_bindings()}
        for cls, lmethod in sorted(artifacts.class_loader_methods.items()):
            exp = _match_export_for_loader(exports, cls, lmethod)
            if exp is None:
                warnings.append(f"未找到类 {cls} 的导出加载函数 {lmethod}")
                continue
            va = int(str(exp["va"]), 16)
            current_owner[0] = cls
            cls_h = jni._find_class_handle(cls)
            lk_h = jni._alloc_handle(_JObj("java/lang/invoke/MethodHandles$Lookup", cls))
            jni._pending_exception = None
            t1 = time.perf_counter()
            b_n = len(jni.discovered_bindings())
            st_ld = emu.call(
                va,
                (jni.env_ptr, cls_h, lk_h),
                abi="win64",
                budget=ExecBudget(max_instructions=150_000_000, max_wall_seconds=30.0, slice_insns=10_000_000),
            )
            a_n = len(jni.discovered_bindings())
            if st_ld.reason != StopReason.RETURNED or jni._pending_exception is not None:
                warnings.append(f"loader {cls}.{lmethod} 异常: {st_ld.reason.name} exc={jni._pending_exception}")
            loader_results.append({
                "class": cls,
                "method": lmethod,
                "export": exp["name"],
                "va": hex(va),
                "reason": st_ld.reason.name,
                "registered_count": a_n - b_n,
                "wall_seconds": round(time.perf_counter() - t1, 3),
            })

        post_loaders_data = bytes(emu.memory.read(layout.data_base, layout.data_size)) if layout.data_base and layout.data_size else b""
        scanned = jni.scan_global_cache(emu, layout.data_base, layout.data_base + layout.data_size) if layout.data_base and layout.data_size else {}

        modified_qwords: list[dict[str, object]] = []
        if seeded_data and post_loaders_data:
            for off in range(0, max(0, min(len(seeded_data), len(post_loaders_data)) - 7), 8):
                old_q = struct.unpack_from("<Q", seeded_data, off)[0]
                new_q = struct.unpack_from("<Q", post_loaders_data, off)[0]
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

        # 解析绑定函数 stub 信息（自动区分 VM / native / mutation）
        bindings_out: list[dict[str, object]] = []
        for b in jni.discovered_bindings():
            if id(b) in before_bind_ids and b.java_owner == artifacts.loader_class:
                continue
            if b.java_name == artifacts.seed_method_name and b.java_owner == artifacts.loader_class:
                continue
            si = parse_stub_info(cs, seeded_dump, b.native_addr, layout=eff_layout)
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

        # 构建 JNI 加密槽映射表
        jni_names = jni_function_names()
        jni_slots: dict[str, dict[str, object]] = {}
        if jni_table_base:
            for idx, name in enumerate(jni_names):
                slot_va = jni_table_base + idx * 8
                off = slot_va - layout.data_base
                if 0 <= off <= len(post_loaders_data) - 8:
                    raw_q = struct.unpack_from("<Q", post_loaders_data, off)[0]
                    if raw_q:
                        exp_ptr = jni._stub_base + idx * 16
                        jni_slots[hex(slot_va)] = {
                            "index": idx,
                            "name": name,
                            "raw": hex(raw_q),
                            "expected_ptr": hex(exp_ptr),
                            "xor_key": hex(raw_q ^ exp_ptr),
                        }

        # 探测 .text 中的缓存辅助函数跳转桩（不污染已保存的 post_loaders_data 快照）
        resolved_map: dict[str, dict[str, object]] = {}
        method_entry_vas = {int(str(b["entry_va"]), 16) for b in bindings_out if b.get("entry_va")}
        export_vas = {int(str(e["va"]), 16) for e in exports}
        exclude_vas = method_entry_vas | export_vas | {seed_va}
        helper_vas: list[int] = []
        scan_lo, scan_hi = layout.text_helper_scan_range
        tgt_lo, tgt_hi = layout.uvt_trampoline_range
        if tgt_lo and tgt_hi and scan_hi > scan_lo:
            for off in range(scan_lo, min(scan_hi, len(seeded_dump) - 5), 16):
                if seeded_dump[off] == 0xE9:
                    rel = struct.unpack_from("<i", seeded_dump, off + 1)[0]
                    va = ib + off
                    tgt = va + 5 + rel
                    if tgt_lo <= tgt < tgt_hi and va not in exclude_vas:
                        helper_vas.append(va)

        if helper_vas and layout.data_base and layout.data_size:
            saved_data_for_probe = post_loaders_data
            for hva in helper_vas:
                va_hex = hex(hva)
                try:
                    stub_info: Optional[dict[str, object]] = parse_stub_info(cs, seeded_dump, hva, layout=eff_layout)
                except Exception as exc:
                    stub_info = {"parse_error": str(exc)}
                jni._events.clear()
                jni._pending_exception = None
                before_data = bytes(emu.memory.read(layout.data_base, layout.data_size))
                st_h = None
                err_msg: Optional[str] = None
                try:
                    st_h = emu.call(
                        hva,
                        (jni.env_ptr,),
                        abi="win64",
                        budget=ExecBudget(max_instructions=2_000_000, max_wall_seconds=0.2, slice_insns=500_000),
                    )
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                after_data = bytes(emu.memory.read(layout.data_base, layout.data_size))
                written_slots: list[dict[str, object]] = []
                for off in range(0, max(0, min(len(before_data), len(after_data)) - 7), 8):
                    bq = struct.unpack_from("<Q", before_data, off)[0]
                    aq = struct.unpack_from("<Q", after_data, off)[0]
                    if bq != aq:
                        written_slots.append({
                            "slot_va": hex(layout.data_base + off),
                            "old": hex(bq),
                            "new": hex(aq),
                            "desc": describe_jni_handle(jni, aq),
                        })
                evs = [_fmt_event(ev) for ev in jni._events]
                exc_after = jni._pending_exception
                jni._pending_exception = None
                ok = st_h is not None and st_h.reason == StopReason.RETURNED and err_msg is None
                ret_val = st_h.return_value if st_h is not None else 0
                ret_desc = describe_jni_handle(jni, ret_val) if ok else None
                kind_h = classify_helper(hva, evs, ret_desc, ok, anti_tamper_va=layout.anti_tamper_va)
                resolved_map[va_hex] = {
                    "va": va_hex,
                    "kind": kind_h,
                    "ok": ok,
                    "stop_reason": st_h.reason.name if st_h is not None else None,
                    "error": err_msg,
                    "pending_exception": exc_after,
                    "return_value": hex(ret_val) if ok else None,
                    "return_desc": ret_desc,
                    "events": evs,
                    "written_slots": written_slots,
                    "stub_info": stub_info,
                }
                if before_data != after_data:
                    emu.memory.write(layout.data_base, before_data)
            emu.memory.write(layout.data_base, saved_data_for_probe)

        # 精确计算只读常量 .data 槽（排除 64 位 lock cmpxchg 动态 CallSite 槽与 helper 懒加载缓存槽）
        cmpxchg64_slots = _scan_cmpxchg64_data_slots(
            seeded_dump, ib, layout.uvt_trampoline_range, layout.data_base, layout.data_size
        )
        helper_written_slots = {
            int(str(ws["slot_va"]), 16)
            for hv in resolved_map.values()
            for ws in hv["written_slots"]  # type: ignore[union-attr]
        }
        const_slots: list[int] = []
        if pre_onload_data and seeded_data and post_loaders_data:
            for off in range(0, max(0, min(len(pre_onload_data), len(seeded_data), len(post_loaders_data)) - 7), 8):
                slot_va = layout.data_base + off
                if jni_table_base and jni_table_base <= slot_va < jni_table_base + 232 * 8:
                    continue
                q_pre = struct.unpack_from("<Q", pre_onload_data, off)[0]
                q_seeded = struct.unpack_from("<Q", seeded_data, off)[0]
                q_post = struct.unpack_from("<Q", post_loaders_data, off)[0]
                if q_pre != q_seeded and q_seeded == q_post:
                    const_slots.append(slot_va)
                elif q_pre == q_seeded == q_post and slot_va not in cmpxchg64_slots and slot_va not in helper_written_slots:
                    const_slots.append(slot_va)

        global_slots: dict[str, object] = {
            "data_base": hex(layout.data_base),
            "data_size": layout.data_size,
            "jni_table_base": hex(jni_table_base),
            "jni_slot_count": len(jni_slots),
            "jni_slots": jni_slots,
            "constants": {},
            "modified_after_loaders_count": len(modified_qwords),
            "modified_after_loaders": modified_qwords,
            "scanned_global_cache": {hex(k): v for k, v in sorted(scanned.items())},
            "const_data_extra_slots": [hex(v) for v in const_slots],
        }
        all_bindings: dict[str, object] = {
            "loader_class": artifacts.loader_class,
            "seed_method": artifacts.seed_method_name,
            "strip_prefix": artifacts.strip_prefix,
            "loader_count": len(loader_results),
            "binding_count": len(bindings_out),
            "loaders": loader_results,
            "bindings": bindings_out,
        }
        resolved_helpers: dict[str, object] = {
            "total_helpers": len(resolved_map),
            "resolved_ok": sum(1 for v in resolved_map.values() if v["ok"]),
            "failed_count": sum(1 for v in resolved_map.values() if not v["ok"]),
            "helpers": resolved_map,
        }

        final_layout = SekaiImageLayout(
            **{
                **eff_layout.__dict__,
                "const_data_extra_slots": tuple(const_slots),
            }
        )

        # 补充 crt_exports 中的当前伪系统导出地址（如运行时动态 GetProcAddress 解析到的）
        for stub_va, (mod_n, sym_n) in os_env.all_stub_targets().items():
            crt_exports.setdefault(stub_va, f"{mod_n}!{sym_n}")

        # 也把 .rdata/.data 中可能已被写入的 sekai_vtbl_state/rt_keys 纳入已知状态
        mem = StaticMemory(
            dump=seeded_dump,
            heap=seeded_heap,
            post_data=post_loaders_data,
            global_slots=global_slots,
            resolved_helpers=resolved_helpers,
            bindings=all_bindings,
            crt_exports=crt_exports,
            layout=final_layout,
        )

        # 可选保存调试工作区快照
        if work_dir is not None:
            wd = Path(work_dir)
            wd.mkdir(parents=True, exist_ok=True)
            (wd / "raw_unpacked.dll").write_bytes(artifacts.raw_dll_bytes)
            (wd / "seeded_dump.bin").write_bytes(seeded_dump)
            (wd / "seeded_heap.bin").write_bytes(seeded_heap)
            (wd / "post_loaders_data.bin").write_bytes(post_loaders_data)
            (wd / "global_slots.json").write_text(json.dumps(global_slots, indent=2, ensure_ascii=False), encoding="utf-8")
            (wd / "all_bindings.json").write_text(json.dumps(all_bindings, indent=2, ensure_ascii=False), encoding="utf-8")
            (wd / "resolved_helpers.json").write_text(json.dumps(resolved_helpers, indent=2, ensure_ascii=False), encoding="utf-8")

        return SekaiWorkspace(
            artifacts=artifacts,
            unpack_result=unpack_res,
            layout=final_layout,
            executors=tuple(executors),
            static_memory=mem,
            bindings=bindings_out,
            exports=exports,
            global_slots=global_slots,
            resolved_helpers=resolved_helpers,
            all_bindings=all_bindings,
            fnv_cache_patched=fnv_patched,
            zero_const_slots=tuple(const_slots),
            warnings=warnings,
        )
