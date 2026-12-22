from __future__ import annotations

from typing import Mapping, Optional

from prismdeobf.api.arch import ArchKind
from prismdeobf.api.spi import ExecutionTrace
from prismdeobf.api.model import NativeSession
from prismdeobf.api.spi import GateFinding, GateReport, GateStatus
from prismdeobf.ir import IrInterpreter


def _to_signed_for_type(raw: int, bits: int) -> int:
    m = (1 << bits) - 1
    v = raw & m
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


class ReplayVerifier:
    gate_id = "verify.replay-golden-traces"

    def evaluate(self, session: NativeSession, config: Optional[Mapping[str, object]] = None) -> GateReport:
        cfg = config or {}
        snap_name = str(cfg.get("snapshot", "")) if cfg.get("snapshot") else ""
        strict_effects = bool(cfg.get("strict_side_effects", True))
        seed_samples = cfg.get("samples")
        interp = IrInterpreter()

        findings: list[GateFinding] = []
        total_checks = 0
        passed_checks = 0

        for fn in session.functions():
            if fn.ir_module is None:
                findings.append(GateFinding("NOT_LIFTED", f"函数未提升至 IR: {fn.name}", fn.name, GateStatus.WARN))
                continue
            n_params = len(fn.ir_module.params)
            if isinstance(seed_samples, list) and seed_samples:
                inputs = [tuple(int(x) for x in s[:n_params]) for s in seed_samples]
            else:
                inputs = [tuple(i + k for k in range(n_params)) for i in (0, 1, 5, 10, 20)]
                if n_params == 2:
                    inputs.extend([(8, 6), (2, 3), (15, 4), (0, 0), (100, 7)])

            fn.golden_traces.clear()
            for inp in inputs:
                total_checks += 1
                if snap_name and session.get_snapshot(snap_name) is not None:
                    session.restore_snapshot(snap_name)
                if session.emulator.host_abi is not None and fn.binding is not None:
                    trace = session.emulator.host_abi.call_function(session.emulator, fn, inp)
                    native_ret = trace.return_value
                    native_exc = trace.exception
                    native_events = trace.events
                else:
                    if session.arch.kind == ArchKind.X86_64:
                        call_abi = "win64"
                    elif session.arch.kind == ArchKind.X86_32:
                        call_abi = "cdecl"
                    else:
                        call_abi = "aapcs64"
                    stop = session.emulator.call(fn.entry_addr, inp, abi=call_abi)
                    raw_ret = stop.return_value
                    if session.arch.kind == ArchKind.X86_32 and fn.ir_module.return_type.bit_width == 64:
                        raw_ret = ((session.emulator.read_reg("edx") & 0xFFFFFFFF) << 32) | (raw_ret & 0xFFFFFFFF)
                    native_ret = _to_signed_for_type(raw_ret, fn.ir_module.return_type.bit_width or 32)
                    native_exc = None if stop.reason.name == "RETURNED" else stop.reason.name
                    native_events = ()
                    trace = ExecutionTrace(args=inp, return_value=native_ret, exception=native_exc, events=native_events, instructions_run=stop.instructions_run, stop_reason=stop.reason.name)

                fn.golden_traces.append(trace)
                lifted_jvm = fn.metadata.get("lifted_jvm")
                if isinstance(lifted_jvm, Mapping) and "blocks" in lifted_jvm:
                    from prismdeobf.tmd.jvalue_stackifier import MiniJvmReplayVerifier

                    desc = fn.binding.java_desc if fn.binding is not None else str(fn.metadata.get("java_desc", "()I"))
                    is_static = fn.binding.is_static if fn.binding is not None else True
                    jvm_stubs = cfg.get("java_stubs")
                    mv = MiniJvmReplayVerifier(jvm_stubs if isinstance(jvm_stubs, Mapping) else None)
                    actual_ret, actual_exc = mv.execute(
                        lifted_jvm["blocks"],  # type: ignore[arg-type]
                        lifted_jvm.get("tryCatches", ()),  # type: ignore[arg-type]
                        inp,
                        is_static=is_static,
                        desc=desc,
                    )
                    ok_ret = actual_ret == native_ret
                    ok_exc = (actual_exc is None) == (native_exc is None)
                    ok_eff = True
                    ir_ret_repr, ir_exc_repr = actual_ret, actual_exc
                else:
                    ir_res = interp.execute(fn.ir_module, inp)
                    ok_ret = ir_res.return_value == native_ret
                    ok_exc = ir_res.exception == native_exc
                    ok_eff = (not strict_effects) or (len(ir_res.events) == len(native_events) and all(a.target == b.target for a, b in zip(ir_res.events, native_events)))
                    ir_ret_repr, ir_exc_repr = ir_res.return_value, ir_res.exception
                if ok_ret and ok_exc and ok_eff:
                    passed_checks += 1
                else:
                    findings.append(
                        GateFinding(
                            "REPLAY_MISMATCH",
                            f"{fn.name}{inp}: native={native_ret}/{native_exc} vs ir={ir_ret_repr}/{ir_exc_repr}",
                            fn.name,
                            GateStatus.FAIL,
                        )
                    )

        has_fail = any(f.severity == GateStatus.FAIL for f in findings)
        has_warn = any(f.severity == GateStatus.WARN for f in findings)
        status = GateStatus.FAIL if has_fail else (GateStatus.WARN if has_warn or total_checks == 0 else GateStatus.PASS)
        return GateReport(
            gate_id=self.gate_id,
            status=status,
            summary=f"双向重放验证: {passed_checks}/{total_checks} 通过",
            findings=tuple(findings),
            metrics={"passed": passed_checks, "total": total_checks},
        )


class UnresolvedApiAuditGate:
    gate_id = "verify.unresolved-api-audit"

    def evaluate(self, session: NativeSession, config: Optional[Mapping[str, object]] = None) -> GateReport:
        unresolved = session.emulator.os_env.unresolved_api_calls() if session.emulator.os_env is not None else {}
        if not unresolved:
            return GateReport(self.gate_id, GateStatus.PASS, "全部系统 API 均已覆盖", metrics={"unresolved_count": 0})
        findings = tuple(
            GateFinding("UNRESOLVED_API", f"未模拟 API {name} 被调用 {cnt} 次", name, GateStatus.WARN)
            for name, cnt in sorted(unresolved.items())
        )
        return GateReport(
            gate_id=self.gate_id,
            status=GateStatus.WARN,
            summary=f"存在 {len(unresolved)} 个未模拟 API（已安全返回默认值并记录）",
            findings=findings,
            metrics={"unresolved_count": len(unresolved), "calls": dict(sorted(unresolved.items()))},
        )
