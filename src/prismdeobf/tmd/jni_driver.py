from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Mapping, Optional, Sequence

from prismdeobf.api import (
    ContextKey,
    ExecutionTrace,
    FunctionUnit,
    HostMode,
    NativeSession,
    NativeTag,
    PassConfig,
    PassMetadata,
    PassResult,
    PipelinePhase,
    StopReason,
)
from prismdeobf.api.emu import ExecBudget
from prismdeobf.runtime.jni import JniHostAbi

from .jvalue_sym import CallResult, Cast, Cmp, Const, SymExpr, SymExprLifter, build_x64_cfg
from .native_obf import NativeImageView, callees, classify_helpers_structural, collect_lazy_call_sites
from .unpack_pass import TMD_UNPACK_KEY

TMD_CACHE_MAP_KEY = ContextKey("tmd.jni.cache_map", dict)
TMD_JNI_DRIVER_KEY = ContextKey("tmd.jni.driver_report", dict)
TMD_HELPER_KINDS_KEY = ContextKey("tmd.native_obf.helper_kinds", dict)
TMD_NATIVE_OBF_CACHE_KEY = ContextKey("tmd.native_obf.cache_map", dict)
TMD_IMAGE_VIEW_KEY = ContextKey("tmd.native_obf.image_view", object)


def _eval_site_mode(mode: str) -> object:
    low = mode.lower()
    if low == "zero":
        return 0
    if low == "one":
        return 1
    if low == "neg1":
        return -1
    if low == "null":
        return None
    if low == "str":
        return ""
    if low == "obj":
        return 0
    return 0


class SiteMockController:
    """按调用点返回地址切换返回值、按脚本重放并支持两级异常注入的 JNI 控制器。"""

    def __init__(
        self,
        *,
        site_scripts: Optional[Mapping[int, Sequence[object]]] = None,
        global_script: Optional[Sequence[object]] = None,
        site_modes: Optional[Mapping[int, str]] = None,
        inject_at: Optional[int] = None,
        inject_at2: Optional[int] = None,
        inject_exc_class: str = "java/lang/RuntimeException",
    ) -> None:
        self._init_site_scripts = {k: list(v) for k, v in (site_scripts or {}).items()}
        self._init_global_script = list(global_script or ())
        self.site_modes: dict[int, str] = dict(site_modes or {})
        self.inject_at = inject_at
        self.inject_at2 = inject_at2
        self.inject_exc_class = inject_exc_class
        self.call_log: list[dict[str, object]] = []
        self._site_cursors: dict[int, int] = {}
        self._global_cursor = 0
        self._seq = 0

    def reset(self) -> None:
        self.call_log.clear()
        self._site_cursors.clear()
        self._global_cursor = 0
        self._seq = 0

    def before_jni_call(
        self,
        op: str,
        caller_ret: int,
        target: str,
        args: tuple[object, ...],
        jni: JniHostAbi,
    ) -> Optional[tuple[bool, object]]:
        self._seq += 1
        seq = self._seq
        injected = False
        if seq in (self.inject_at, self.inject_at2) and op != "ExceptionClear":
            jni.set_pending_exception(f"{self.inject_exc_class}: injected#{seq}")
            injected = True
            self.call_log.append({
                "seq": seq,
                "caller_ret": caller_ret,
                "op": op,
                "target": target,
                "args": list(args),
                "result": None,
                "injected": True,
            })
            if op == "ExceptionCheck":
                return True, 1
            return True, 0

        if caller_ret in self._init_site_scripts:
            script = self._init_site_scripts[caller_ret]
            idx = self._site_cursors.get(caller_ret, 0)
            if idx < len(script):
                val = script[idx]
                self._site_cursors[caller_ret] = idx + 1
                self.call_log.append({
                    "seq": seq, "caller_ret": caller_ret, "op": op, "target": target,
                    "args": list(args), "result": val, "injected": injected,
                })
                return True, val

        if caller_ret in self.site_modes:
            val = _eval_site_mode(self.site_modes[caller_ret])
            self.call_log.append({
                "seq": seq, "caller_ret": caller_ret, "op": op, "target": target,
                "args": list(args), "result": val, "injected": injected,
            })
            return True, val

        if self._global_cursor < len(self._init_global_script) and (op.startswith(("Call", "GetStatic", "Get")) and "ID" not in op):
            val = self._init_global_script[self._global_cursor]
            self._global_cursor += 1
            self.call_log.append({
                "seq": seq, "caller_ret": caller_ret, "op": op, "target": target,
                "args": list(args), "result": val, "injected": injected,
            })
            return True, val

        self.call_log.append({
            "seq": seq, "caller_ret": caller_ret, "op": op, "target": target,
            "args": list(args), "result": "<pass>", "injected": injected,
        })
        return None


@dataclass(frozen=True)
class ProbeResult:
    trace: ExecutionTrace
    visited_addrs: frozenset[int]
    call_log: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class DirectedExploreReport:
    covered_addrs: frozenset[int]
    rounds: int
    generated_scripts: tuple[dict[str, object], ...]
    probes: tuple[ProbeResult, ...]


class TmdJniPhaseDriver:
    """驱动脱壳后 JNI_OnLoad -> registerNativesForClass -> clinit/cache_map -> 探测/异常注入。"""

    def _require_jni(self, session: NativeSession) -> JniHostAbi:
        host = session.emulator.host_abi
        if isinstance(host, JniHostAbi):
            return host
        jni = JniHostAbi(sandbox=session.sandbox)
        jni.install(session.emulator, HostMode.CONCRETE)
        return jni

    def run_jni_onload(
        self,
        session: NativeSession,
        onload_va: Optional[int] = None,
        *,
        budget: Optional[ExecBudget] = None,
    ) -> int:
        jni = self._require_jni(session)
        target = onload_va
        if target is None:
            for exp in session.image.exports():
                if exp.name == "JNI_OnLoad":
                    target = exp.va
                    break
        if target is None:
            return 0
        res = session.emulator.call(
            target,
            (jni.vm_ptr, 0),
            budget=budget or ExecBudget(max_instructions=2_000_000, max_wall_seconds=15.0),
        )
        for b in jni.discovered_bindings():
            fn = session.find_function(b.native_addr)
            if fn is None:
                fn = session.register_function(FunctionUnit(b.native_addr, b.java_name, session.arch, binding=b))
            else:
                fn.binding = b
            fn.tags.add(NativeTag.JNI_REGISTERED)
        return res.return_value

    def run_register_natives_for_class(
        self,
        session: NativeSession,
        fn_va: int,
        class_indices: Sequence[int],
        *,
        cls_name: str = "java/lang/Object",
        budget: Optional[ExecBudget] = None,
    ) -> list[object]:
        jni = self._require_jni(session)
        cls_h = jni._find_class_handle(cls_name)
        b = budget or ExecBudget(max_instructions=1_000_000, max_wall_seconds=10.0)
        for idx in class_indices:
            session.emulator.call(fn_va, (jni.env_ptr, cls_h, idx), budget=b)
        bindings = list(jni.discovered_bindings())
        for bd in bindings:
            fn = session.find_function(bd.native_addr)
            if fn is None:
                fn = session.register_function(FunctionUnit(bd.native_addr, bd.java_name, session.arch, binding=bd))
            else:
                fn.binding = bd
            fn.tags.add(NativeTag.JNI_REGISTERED)
        return bindings

    def run_clinit_and_scan_cache(
        self,
        session: NativeSession,
        clinit_vas: Sequence[int],
        *,
        data_ranges: Optional[Sequence[tuple[int, int]]] = None,
        cls_name: str = "java/lang/Object",
        budget: Optional[ExecBudget] = None,
    ) -> dict[int, dict[str, object]]:
        jni = self._require_jni(session)
        cls_h = jni._find_class_handle(cls_name)
        b = budget or ExecBudget(max_instructions=1_000_000, max_wall_seconds=10.0)
        for va in clinit_vas:
            session.emulator.call(va, (jni.env_ptr, cls_h), budget=b)
        ranges = list(data_ranges or ())
        if not ranges:
            for sec in session.image.sections():
                if sec.name.lower() in (".data", ".bss", ".rdata"):
                    ranges.append((sec.va, sec.va + max(sec.vsize, sec.raw_size)))
        merged: dict[int, dict[str, object]] = {}
        for lo, hi in ranges:
            merged.update(jni.scan_global_cache(session.emulator, lo, hi))
        existing = session.get_ext(TMD_CACHE_MAP_KEY)
        if existing:
            combined = dict(existing)
            combined.update(merged)
            merged = combined
        session.put_ext(TMD_CACHE_MAP_KEY, merged)
        return merged

    def run_native_probe(
        self,
        session: NativeSession,
        fn: FunctionUnit,
        args: Sequence[object],
        *,
        controller: Optional[SiteMockController] = None,
        snapshot_name: Optional[str] = None,
        trace_blocks: bool = True,
    ) -> ProbeResult:
        if snapshot_name is not None and session.get_snapshot(snapshot_name) is not None:
            session.restore_snapshot(snapshot_name)
        jni = self._require_jni(session)
        if controller is not None:
            controller.reset()
            jni.attach_site_controller(controller)
        visited: set[int] = set()
        hook_h = None
        if trace_blocks:
            hook_h = session.emulator.add_block_hook(lambda _e, addr, _sz: visited.add(addr))
        try:
            trace = jni.call_function(session.emulator, fn, args)
        finally:
            if hook_h is not None:
                session.emulator.remove_hook(hook_h)
            if controller is not None:
                jni.detach_site_controller()
        log_tuple = tuple(controller.call_log) if controller is not None else ()
        return ProbeResult(trace=trace, visited_addrs=frozenset(visited), call_log=log_tuple)

    def run_exception_sweep(
        self,
        session: NativeSession,
        fn: FunctionUnit,
        args: Sequence[object],
        *,
        snapshot_name: Optional[str] = None,
        max_calls: int = 32,
        second_level: bool = False,
    ) -> dict[str, object]:
        base_ctrl = SiteMockController()
        base_res = self.run_native_probe(session, fn, args, controller=base_ctrl, snapshot_name=snapshot_name)
        total_calls = min(len(base_res.call_log), max_calls)
        covered: set[int] = set(base_res.visited_addrs)
        sweeps: list[dict[str, object]] = []

        for idx in range(1, total_calls + 1):
            ctrl = SiteMockController(inject_at=idx)
            res = self.run_native_probe(session, fn, args, controller=ctrl, snapshot_name=snapshot_name)
            new_addrs = set(res.visited_addrs) - covered
            covered.update(res.visited_addrs)
            sweeps.append({
                "inject_at": idx,
                "inject_at2": None,
                "return_value": res.trace.return_value,
                "exception": res.trace.exception,
                "new_addrs": len(new_addrs),
            })
            if second_level and idx < total_calls:
                for idx2 in range(idx + 1, total_calls + 1):
                    ctrl2 = SiteMockController(inject_at=idx, inject_at2=idx2)
                    res2 = self.run_native_probe(session, fn, args, controller=ctrl2, snapshot_name=snapshot_name)
                    new2 = set(res2.visited_addrs) - covered
                    covered.update(res2.visited_addrs)
                    if new2:
                        sweeps.append({
                            "inject_at": idx,
                            "inject_at2": idx2,
                            "return_value": res2.trace.return_value,
                            "exception": res2.trace.exception,
                            "new_addrs": len(new2),
                        })
        return {
            "baseline_calls": len(base_res.call_log),
            "covered_addrs": covered,
            "sweeps": sweeps,
        }


def _unwrap_cast(expr: SymExpr) -> SymExpr:
    cur = expr
    while isinstance(cur, Cast) and cur.kind in ("trunc", "zext", "sext"):
        cur = cur.operand
    return cur


def _solve_branch_witness(cond: SymExpr, want_true: bool) -> Optional[tuple[str, int]]:
    if not isinstance(cond, Cmp):
        return None
    cc = cond.cc
    if not want_true:
        inv = {"e": "ne", "ne": "e", "l": "ge", "ge": "l", "le": "g", "g": "le", "b": "ae", "ae": "b", "be": "a", "a": "be"}
        cc = inv.get(cc, cc)
    lhs = _unwrap_cast(cond.lhs)
    rhs = _unwrap_cast(cond.rhs)
    if isinstance(lhs, CallResult) and isinstance(rhs, Const):
        c = rhs.value
        if cc == "e":
            return ("val", c)
        if cc == "ne":
            return ("val", c + 1 if c == 0 else 0)
        if cc == "l":
            return ("val", c - 1)
        if cc == "le":
            return ("val", c)
        if cc == "g":
            return ("val", c + 1)
        if cc == "ge":
            return ("val", c)
    return None


class DirectedScriptGenerator:
    """基于 CFG + SymExprLifter 自动为未覆盖条件分支生成定向 SiteMockController 脚本。"""

    def generate_scripts(
        self,
        session: NativeSession,
        fn: FunctionUnit,
        covered_addrs: frozenset[int],
        call_log: Sequence[Mapping[str, object]],
    ) -> list[dict[str, object]]:
        mem = session.emulator.memory

        def _reader(va: int, sz: int) -> bytes:
            return mem.read_mapped_chunk(va, sz)

        cfg = build_x64_cfg(_reader, fn.entry_addr)
        lifter = SymExprLifter()
        ret_addrs = [int(entry["caller_ret"]) for entry in call_log if int(entry.get("caller_ret", 0)) > 0]  # type: ignore[arg-type]
        scripts: list[dict[str, object]] = []
        seen_keys: set[tuple[int, object]] = set()

        for blk in cfg.values():
            if blk.branch_target is None or blk.fallthrough is None or blk.branch_cc is None:
                continue
            if blk.start_va not in covered_addrs:
                continue
            t_cov = blk.branch_target in covered_addrs
            f_cov = blk.fallthrough in covered_addrs
            if t_cov == f_cov:
                continue
            want_true = not t_cov
            st = lifter.lift_block(blk)
            if st.branch_cond is None:
                continue
            witness = _solve_branch_witness(st.branch_cond, want_true)
            if witness is None:
                continue
            _kind, val = witness
            # 将该分支关联到最近一次出现在该块之前的返回地址
            prior_rets = [r for r in ret_addrs if blk.start_va >= r - 0x200]
            target_ret = prior_rets[-1] if prior_rets else (ret_addrs[0] if ret_addrs else 0)
            if target_ret and (target_ret, val) not in seen_keys:
                seen_keys.add((target_ret, val))
                scripts.append({"site_scripts": {target_ret: [val]}, "global_script": [val], "branch_va": blk.start_va, "want_true": want_true})
            elif (0, val) not in seen_keys:
                seen_keys.add((0, val))
                scripts.append({"site_scripts": {}, "global_script": [val], "branch_va": blk.start_va, "want_true": want_true})
        return scripts

    def explore(
        self,
        session: NativeSession,
        fn: FunctionUnit,
        base_args: Sequence[object],
        *,
        snapshot_name: Optional[str] = None,
        max_rounds: int = 4,
    ) -> DirectedExploreReport:
        driver = TmdJniPhaseDriver()
        base_ctrl = SiteMockController()
        probes: list[ProbeResult] = []
        base_probe = driver.run_native_probe(session, fn, base_args, controller=base_ctrl, snapshot_name=snapshot_name)
        probes.append(base_probe)
        covered: set[int] = set(base_probe.visited_addrs)
        all_scripts: list[dict[str, object]] = []
        tried: set[tuple[tuple[tuple[int, tuple[object, ...]], ...], tuple[object, ...]]] = set()

        for _ in range(max_rounds):
            candidates = self.generate_scripts(session, fn, frozenset(covered), base_probe.call_log)
            progressed = False
            for spec in candidates:
                ss = {int(k): list(v) for k, v in spec["site_scripts"].items()}  # type: ignore[attr-defined]
                gs = list(spec["global_script"])  # type: ignore[arg-type]
                key = (tuple(sorted((k, tuple(v)) for k, v in ss.items())), tuple(gs))
                if key in tried:
                    continue
                tried.add(key)
                ctrl = SiteMockController(site_scripts=ss, global_script=gs)
                res = driver.run_native_probe(session, fn, base_args, controller=ctrl, snapshot_name=snapshot_name)
                probes.append(res)
                all_scripts.append(spec)
                if set(res.visited_addrs) - covered:
                    covered.update(res.visited_addrs)
                    progressed = True
            if not progressed:
                break

        return DirectedExploreReport(
            covered_addrs=frozenset(covered),
            rounds=len(probes),
            generated_scripts=tuple(all_scripts),
            probes=tuple(probes),
        )


class TmdJniPhasePass:
    def __init__(self, config: PassConfig) -> None:
        self._onload_va = int(str(config.get("onload_va")), 0) if config.get("onload_va") is not None else None
        self._onload_rva = int(str(config.get("onload_rva")), 0) if config.get("onload_rva") is not None else None
        self._clinit_vas = [int(str(x), 0) for x in config.get("clinit_vas", ())]
        self._cls_name = str(config.get("cls_name", "java/lang/Object"))
        self._finish_dll_main = bool(config.get("finish_dll_main", False))
        self._auto_register = bool(config.get("auto_register_from_jar", False))
        self._native_classes_json = str(config["native_classes_json"]) if config.get("native_classes_json") else None
        self._replay_lazy = bool(config.get("replay_lazy_resolvers", False))
        self._default_placeholders = bool(config.get("default_object_placeholders", False))
        self._target_prefixes = tuple(str(p) for p in config.get("target_class_prefixes", ()))
        self._include_hidden = bool(config.get("include_hidden_clinits", False))
        self._max_clinit_id = int(config["max_clinit_id"]) if config.get("max_clinit_id") is not None else None
        self._dll_main_budget = int(config.get("dll_main_budget", 6_000_000_000))
        self._call_budget = int(config.get("budget_per_call", 200_000_000))
        self._slice_insns = int(config.get("slice_insns", 10_000_000))
        self._progress_log = bool(config.get("progress_log", False))
        self._packer_sections = {str(s).lower() for s in config.get("packer_sections", (".themida", ".boot", ".reloc", ".vmp0", ".vmp1"))}
        self._skip_existing_exports = bool(config.get("skip_existing_exports", False))
        self._max_classes = int(config["max_classes"]) if config.get("max_classes") is not None else None

    def _data_va_ranges(self, session: NativeSession) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        for idx, sec in enumerate(session.image.sections()):
            low = sec.name.strip().lower()
            if low in self._packer_sections or idx == 0:
                continue
            if low in (".edata", ".idata", ".tls"):
                continue
            if sec.readable and not sec.executable:
                ranges.append((sec.va, sec.va + max(sec.vsize, sec.raw_size)))
        return ranges

    def _load_native_classes(self, jni: JniHostAbi) -> tuple[Optional[tuple[str, str, str]], dict[str, dict[str, object]]]:
        if self._native_classes_json and Path(self._native_classes_json).is_file():
            raw = json.loads(Path(self._native_classes_json).read_text(encoding="utf-8"))
            return None, raw
        jar_idx = getattr(jni, "_jar_index", None)
        if jar_idx is not None and hasattr(jar_idx, "scan_native_obf_classes"):
            return jar_idx.scan_native_obf_classes()
        return None, {}

    def execute(self, session: NativeSession) -> PassResult:
        t0 = time.monotonic()
        emu = session.emulator
        base = session.image.image_base
        driver = TmdJniPhaseDriver()
        jni = driver._require_jni(session)
        if self._default_placeholders:
            jni.default_object_placeholders = True

        # 可选跳过已由导出表自动登记的非业务函数（避免尝试提升 _Unwind_*）
        if self._skip_existing_exports:
            for ef in session.functions():
                ef.metadata["skip_lift"] = True

        dllmain_status = "skipped"
        if self._finish_dll_main:
            unpack = session.get_ext(TMD_UNPACK_KEY)
            oep_va = unpack.oep_va if unpack is not None else 0
            if oep_va:
                if emu.os_env is not None and hasattr(emu.os_env, "refresh_exception_table"):
                    emu.os_env.refresh_exception_table(emu)  # type: ignore[attr-defined]
                if self._progress_log:
                    print(f"[tmd.jni-phase] 继续完成 DllMain: oep={oep_va:#x}", flush=True)
                d_res = emu.call(
                    oep_va,
                    (base, 1, 0),
                    budget=ExecBudget(max_instructions=self._dll_main_budget, max_wall_seconds=180.0, slice_insns=self._slice_insns),
                )
                dllmain_status = f"{d_res.reason.name}:{d_res.return_value:#x}"
                if self._progress_log:
                    print(f"[tmd.jni-phase] DllMain 结束: {dllmain_status} insns={d_res.instructions_run} elapsed={d_res.elapsed_seconds:.1f}s", flush=True)
                if d_res.reason != StopReason.RETURNED:
                    return PassResult.failed(f"DllMain 收尾未正常返回: {dllmain_status}")

        onload_va = self._onload_va
        if onload_va is None and self._onload_rva is not None:
            onload_va = base + self._onload_rva
        ret = driver.run_jni_onload(
            session,
            onload_va,
            budget=ExecBudget(max_instructions=self._call_budget, max_wall_seconds=60.0, slice_insns=self._slice_insns),
        )
        if self._progress_log:
            print(f"[tmd.jni-phase] JNI_OnLoad 返回={ret:#x}, 初始注册={len(jni.discovered_bindings())}", flush=True)

        class_map: dict[str, dict[str, object]] = {}
        loader_triple: Optional[tuple[str, str, str]] = None
        hidden_owners: set[str] = set()
        pending_clinits: list[tuple[str, str, int]] = []
        loader_prefix: Optional[str] = None
        if self._auto_register or self._native_classes_json:
            loader_triple, class_map = self._load_native_classes(jni)
            # 从已注册绑定里找到加载器入口 (ILjava/lang/Class;)V
            loader_binding = None
            for b in jni.discovered_bindings():
                if b.java_desc == "(ILjava/lang/Class;)V":
                    if loader_triple is None or (b.java_owner == loader_triple[0] and b.java_name == loader_triple[1]):
                        loader_binding = b
                        break
            if loader_binding is not None:
                if "/" in loader_binding.java_owner:
                    loader_prefix = loader_binding.java_owner.rsplit("/", 1)[0] + "/"
            if loader_binding is not None and class_map:
                loader_cls_h = jni._find_class_handle(loader_binding.java_owner)
                call_b = ExecBudget(max_instructions=self._call_budget, max_wall_seconds=60.0, slice_insns=self._slice_insns)
                ordered = sorted(class_map.items(), key=lambda kv: int(kv[1].get("id", -1)))  # type: ignore[arg-type]
                if self._max_classes is not None:
                    ordered = ordered[:self._max_classes]
                reg_count = 0
                clinit_count = 0
                for cls_name, info in ordered:
                    cid = int(info.get("id", -1))  # type: ignore[arg-type]
                    if cid < 0:
                        continue
                    ch = jni._find_class_handle(cls_name)
                    jni._pending_exception = None
                    emu.call(loader_binding.native_addr, (jni.env_ptr, loader_cls_h, cid, ch), budget=call_b)
                    reg_count += 1
                    hm = str(info.get("hidden_method", ""))
                    ho = str(info.get("hidden_owner", ""))
                    if ho:
                        hidden_owners.add(ho)
                    if hm:
                        if self._replay_lazy:
                            pending_clinits.append((hm, ho, ch))
                        else:
                            fn_bd = next((b for b in jni.discovered_bindings() if b.java_name == hm), None)
                            if fn_bd is not None:
                                hc = jni._find_class_handle(ho or fn_bd.java_owner)
                                jni._pending_exception = None
                                emu.call(fn_bd.native_addr, (jni.env_ptr, hc, ch), budget=call_b)
                                clinit_count += 1
                if self._progress_log:
                    print(f"[tmd.jni-phase] 自动注册类={reg_count}, 执行隐藏clinit={clinit_count}, 累计绑定={len(jni.discovered_bindings())}", flush=True)

            # 同步全部 RegisterNatives 绑定进 session 并标记提升筛选
            unique_pool_owner = next(iter(hidden_owners)) if len(hidden_owners) == 1 else None
            native_acc_map: dict[tuple[str, str, str], int] = {}
            for cls_name, info in class_map.items():
                for nat in info.get("natives", ()):  # type: ignore[attr-defined]
                    native_acc_map[(cls_name, str(nat["name"]), str(nat["desc"]))] = int(nat.get("acc", 0))
            for bd in jni.discovered_bindings():
                acc = native_acc_map.get((bd.java_owner, bd.java_name, bd.java_desc))
                is_static = bool(acc & 8) if acc is not None else bd.is_static
                fixed_bd = type(bd)(bd.native_addr, bd.java_owner, bd.java_name, bd.java_desc, is_static, bd.source)
                fn = session.find_function(bd.native_addr)
                if fn is None:
                    fn = session.register_function(FunctionUnit(bd.native_addr, bd.java_name, session.arch, binding=fixed_bd))
                else:
                    fn.binding = fixed_bd
                fn.tags.add(NativeTag.JNI_REGISTERED)

                should_lift = True
                if self._target_prefixes or self._include_hidden:
                    in_biz = any(bd.java_owner.startswith(p) for p in self._target_prefixes) if self._target_prefixes else False
                    in_hid = self._include_hidden and (bd.java_owner in hidden_owners)
                    if in_hid and self._max_clinit_id is not None:
                        m = re.match(r"^___(\d+)_", bd.java_name)
                        if not m or int(m.group(1)) >= self._max_clinit_id:
                            in_hid = False
                    should_lift = in_biz or in_hid
                if should_lift:
                    fn.metadata["native_obf"] = True
                    fn.metadata.pop("skip_lift", None)
                    if unique_pool_owner and not fn.metadata.get("pool_owner"):
                        fn.metadata["pool_owner"] = unique_pool_owner
                    if loader_prefix and not fn.metadata.get("internal_helper_prefixes"):
                        fn.metadata["internal_helper_prefixes"] = (loader_prefix,)
                else:
                    fn.metadata["skip_lift"] = True

        data_ranges = self._data_va_ranges(session)
        cache_map: dict[int, dict[str, object]] = {}
        obf_cache: dict[str, dict[str, object]] = {}
        helper_kinds: dict[int, list[str]] = {}
        lazy_total = 0
        lazy_ok = 0
        if self._replay_lazy or self._auto_register:
            # 若显式传入了自定义 clinit 列表，仅执行调用而推迟统一缓存扫描至懒解析之后
            if self._clinit_vas:
                driver.run_clinit_and_scan_cache(session, self._clinit_vas, data_ranges=(), cls_name=self._cls_name)
            img_view = NativeImageView.from_session(session)
            session.put_ext(TMD_IMAGE_VIEW_KEY, img_view)
            func_rvas = sorted({
                f.entry_addr - base
                for f in session.functions()
                if not f.metadata.get("skip_lift") and (f.entry_addr - base) in img_view.funcs
            })
            if not func_rvas:
                func_rvas = sorted({
                    b.native_addr - base
                    for b in jni.discovered_bindings()
                    if (b.native_addr - base) in img_view.funcs
                })
            # 收集被调 helper 并纯结构化分类
            tgt_rvas: set[int] = set()
            for rva in func_rvas:
                tgt_rvas.update(callees(img_view, rva))
            helper_kinds = classify_helpers_structural(img_view, sorted(tgt_rvas))
            session.put_ext(TMD_HELPER_KINDS_KEY, helper_kinds)
            if self._progress_log:
                print(f"[tmd.jni-phase] 目标函数={len(func_rvas)}, 自动分类 helper={len(helper_kinds)}, .pdata={len(img_view.funcs)}", flush=True)

            if self._replay_lazy and func_rvas:
                lazy_sites = collect_lazy_call_sites(img_view, func_rvas, helper_kinds)
                # 优先重放 lazy_class 填充类句柄，再重放依赖类句柄的 method/field 解析器
                lazy_sites.sort(key=lambda e: (0 if e["kind"] == "lazy_class" else 1, int(e["fn"])))  # type: ignore[arg-type]
                lazy_total = len(lazy_sites)
                dummy_loader = jni._find_class_handle("java/lang/ClassLoader")
                lazy_b = ExecBudget(max_instructions=50_000_000, max_wall_seconds=10.0, slice_insns=min(self._slice_insns, 5_000_000))
                for ent in lazy_sites:
                    jni._pending_exception = None
                    call_args = [jni.env_ptr]
                    for a_ in ent["args"][1:]:  # type: ignore[index]
                        if "c" in a_:
                            call_args.append(int(a_["c"]) & 0xFFFFFFFFFFFFFFFF)
                        elif "g" in a_:
                            g_va = base + int(a_["g"])
                            v_ = emu.memory.read_u64(g_va) if emu.memory.is_mapped(g_va, 8) else 0
                            if v_ == 0 and emu.memory.is_mapped(g_va, 8):
                                v_ = dummy_loader
                                emu.memory.write_u64(g_va, v_)
                            call_args.append(v_)
                        else:
                            call_args.append(0)
                    l_res = emu.call(base + int(ent["fn"]), tuple(call_args), budget=lazy_b)  # type: ignore[arg-type]
                    if l_res.reason == StopReason.RETURNED:
                        lazy_ok += 1
                if self._progress_log:
                    print(f"[tmd.jni-phase] 懒解析重放: {lazy_ok}/{lazy_total} ok", flush=True)

            if self._replay_lazy and pending_clinits:
                bd_by_name = {b.java_name: b for b in jni.discovered_bindings()}
                call_b = ExecBudget(max_instructions=self._call_budget, max_wall_seconds=60.0, slice_insns=self._slice_insns)
                for hm, ho, ch in pending_clinits:
                    fn_bd = bd_by_name.get(hm)
                    if fn_bd is not None:
                        hc = jni._find_class_handle(ho or fn_bd.java_owner)
                        jni._pending_exception = None
                        emu.call(fn_bd.native_addr, (jni.env_ptr, hc, ch), budget=call_b)

            # 仅扫描一遍 data_ranges，同时填充 int VA 与 hex RVA 两套缓存视图
            for lo, hi in data_ranges:
                raw_found = jni.scan_cached_handles(emu, lo, hi)
                for va_hex, info in raw_found.items():
                    va_int = int(va_hex, 16)
                    rva_int = va_int - base
                    obf_cache[f"{rva_int:x}"] = info
                    cache_map[va_int] = info
            session.put_ext(TMD_NATIVE_OBF_CACHE_KEY, obf_cache)
            existing_cache = session.get_ext(TMD_CACHE_MAP_KEY)
            if isinstance(existing_cache, dict):
                existing_cache.update(cache_map)
            else:
                session.put_ext(TMD_CACHE_MAP_KEY, cache_map)
            if self._progress_log:
                print(f"[tmd.jni-phase] 全局句柄缓存扫描完成: {len(obf_cache)} 项, 总耗时={time.monotonic() - t0:.1f}s", flush=True)
        else:
            cache_map = driver.run_clinit_and_scan_cache(session, self._clinit_vas, data_ranges=data_ranges, cls_name=self._cls_name)

        report = {
            "dllmain": dllmain_status,
            "jni_onload_ret": ret,
            "cache_count": max(len(cache_map), len(obf_cache)),
            "bindings": len(jni.discovered_bindings()),
            "helper_count": len(helper_kinds),
            "lazy_total": lazy_total,
            "lazy_ok": lazy_ok,
        }
        session.put_ext(TMD_JNI_DRIVER_KEY, report)
        return PassResult.changed(
            int(report["bindings"]) + int(report["cache_count"]),
            f"JNI 阶段驱动完成: ret={ret:#x}, bindings={report['bindings']}, cache={report['cache_count']}, helpers={len(helper_kinds)}, lazy={lazy_ok}/{lazy_total}",
            **report,
        )


class TmdJniPhasePassFactory:
    def metadata(self) -> PassMetadata:
        return PassMetadata(
            pass_id="tmd.jni-phase",
            phase=PipelinePhase.NATIVE_DEOBF,
            supports_fixed_point=False,
            description="驱动 JNI_OnLoad、registerNatives、clinit 与 .data 全局句柄缓存扫描",
        )

    def create(self, config: PassConfig) -> TmdJniPhasePass:
        return TmdJniPhasePass(config)
