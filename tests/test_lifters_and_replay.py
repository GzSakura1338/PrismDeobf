from __future__ import annotations

import unittest

from prismdeobf.analysis import AnalysisCacheImpl
from prismdeobf.api import FunctionUnit, MemProt, NativeTag, PhiNode
from prismdeobf.api.spi import LiftOutcome
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.runtime import EmuContextImpl
from prismdeobf.engine import NativeSessionImpl, RawBinaryImage
from prismdeobf.ir import IrConstAndKnownBitsFoldPass, IrInterpreter, IrPeepholePass, IrTransactionManagerImpl
from prismdeobf.lifters import (
    AdaptiveLifterRouter,
    ConcolicDeriveLifter,
    RegWebUnrollLifter,
    SsaSymLifter,
    StackFrameJValueLifter,
)
from prismdeobf.runtime.os import Win64PeOsEnv
from prismdeobf.fixtures import assemble_x64


class LiftersAndReplayTest(unittest.TestCase):
    def _make_session(self, code: bytes, base: int = 0x180001000) -> NativeSessionImpl:
        arch = X86_64ArchSpec()
        emu = EmuContextImpl(arch)
        Win64PeOsEnv(probe_host_ntdll=False).initialize(emu)
        emu.memory.map(base, 0x2000, MemProt.RWX)
        emu.memory.write(base, code)
        s = NativeSessionImpl(RawBinaryImage(code, image_base=base), emu, arch, AnalysisCacheImpl(), IrTransactionManagerImpl())
        s.save_snapshot("ready")
        return s

    def test_stackframe_and_ssa_sym_match_unicorn(self) -> None:
        base = 0x180001000
        code = assemble_x64(
            """
            push rbp
            mov rbp, rsp
            sub rsp, 16
            mov dword ptr [rbp - 4], ecx
            mov eax, dword ptr [rbp - 4]
            shl eax, 1
            add eax, edx
            cmp eax, 20
            jg L_BIG
            xor eax, 0x33
            add rsp, 16
            pop rbp
            ret
        L_BIG:
            sub eax, 7
            add rsp, 16
            pop rbp
            ret
            """,
            base,
        )
        s = self._make_session(code, base)
        fn = s.register_function(FunctionUnit(base, "branch_fn", s.arch))
        samples = [(1, 2), (8, 6), (10, 0), (15, 3), (0, 20), (5, 5)]

        for lifter in (StackFrameJValueLifter(), SsaSymLifter(), RegWebUnrollLifter()):
            out = lifter.lift(s, fn, {})
            self.assertTrue(out.succeeded, msg=f"{lifter.strategy_id}: {out.reason}")
            assert out.ir_function is not None
            IrConstAndKnownBitsFoldPass().transform_ir(s, out.ir_function)
            IrPeepholePass().transform_ir(s, out.ir_function)
            interp = IrInterpreter()
            for a, b in samples:
                s.restore_snapshot("ready")
                native_ret = s.emulator.call(base, (a, b)).return_value & 0xFFFFFFFF
                native_s32 = native_ret - (1 << 32) if native_ret & (1 << 31) else native_ret
                ir_ret = interp.execute(out.ir_function, [a, b]).return_value
                self.assertEqual(ir_ret, native_s32, msg=f"{lifter.strategy_id} mismatch on ({a},{b})")

    def test_concolic_derive_and_adaptive_router(self) -> None:
        base = 0x180001000
        code = assemble_x64(
            """
            mov eax, ecx
            imul eax, 3
            add eax, edx
            cmp eax, 15
            jg L_HI
            xor eax, 0x1F
            ret
        L_HI:
            sub eax, 5
            ret
            """,
            base,
        )
        s = self._make_session(code, base)
        fn = s.register_function(FunctionUnit(base, "concolic_fn", s.arch))
        concolic = ConcolicDeriveLifter()
        out = concolic.lift(s, fn, {"snapshot": "ready", "seed_inputs": [(2, 3), (6, 4)]})
        self.assertTrue(out.succeeded, msg=out.reason)
        self.assertEqual(out.self_check_failed, 0)
        assert out.ir_function is not None
        interp = IrInterpreter()
        for a, b in [(2, 3), (6, 4), (1, 1), (10, 0), (5, 0)]:
            s.restore_snapshot("ready")
            nr = s.emulator.call(base, (a, b)).return_value & 0xFFFFFFFF
            ns = nr - (1 << 32) if nr & (1 << 31) else nr
            self.assertEqual(interp.execute(out.ir_function, [a, b]).return_value, ns)

        router = AdaptiveLifterRouter([StackFrameJValueLifter(), SsaSymLifter(), RegWebUnrollLifter(), concolic])
        routed = router.lift_function(s, fn, config={"snapshot": "ready", "seed_inputs": [(2, 3), (6, 4)]})
        self.assertTrue(routed.succeeded)
        self.assertIsNotNone(fn.ir_module)
        self.assertEqual(len(router.history), 1)

    def test_loop_with_phi_lifting_matches_unicorn(self) -> None:
        base = 0x180001000
        code = assemble_x64(
            """
            xor eax, eax
            mov r8d, 0
        L_LOOP:
            cmp r8d, ecx
            jge L_EXIT
            add eax, edx
            xor eax, r8d
            add r8d, 1
            jmp L_LOOP
        L_EXIT:
            ret
            """,
            base,
        )
        s = self._make_session(code, base)
        fn = s.register_function(FunctionUnit(base, "loop_fn", s.arch))
        out = SsaSymLifter().lift(s, fn, {})
        self.assertTrue(out.succeeded, msg=out.reason)
        assert out.ir_function is not None
        has_phi = any(isinstance(v, PhiNode) for v in out.ir_function.values.values())
        self.assertTrue(has_phi, msg="循环汇合块应生成 PhiNode")

        interp = IrInterpreter()
        for n, delta in [(0, 5), (1, 3), (3, 7), (5, 11), (8, 2), (12, 9)]:
            s.restore_snapshot("ready")
            nr = s.emulator.call(base, (n, delta)).return_value & 0xFFFFFFFF
            ns = nr - (1 << 32) if nr & (1 << 31) else nr
            self.assertEqual(interp.execute(out.ir_function, [n, delta]).return_value, ns, msg=f"loop mismatch on ({n},{delta})")

    def test_cff_dispatcher_detection_and_lift(self) -> None:
        base = 0x180001000
        code = assemble_x64(
            """
            mov eax, ecx
            mov ebx, 1
        L_DISP:
            cmp ebx, 1
            je L_S1
            cmp ebx, 2
            je L_S2
            ret
        L_S1:
            add eax, edx
            mov ebx, 2
            jmp L_DISP
        L_S2:
            xor eax, 0x55
            mov ebx, 0
            jmp L_DISP
            """,
            base,
        )
        s = self._make_session(code, base)
        fn = s.register_function(FunctionUnit(base, "cff_fn", s.arch))
        rw = RegWebUnrollLifter()
        ss = SsaSymLifter()
        self.assertGreater(rw.score_suitability(s, fn), ss.score_suitability(s, fn))

        out = rw.lift(s, fn, {})
        self.assertTrue(out.succeeded, msg=out.reason)
        self.assertIn(NativeTag.OBFUSCATED_CFF, fn.tags)
        assert out.ir_function is not None
        self.assertIn("cff_dispatcher_addr", out.ir_function.metadata)
        self.assertGreater(out.ir_function.metadata.get("cff_rewired_edges", 0), 0)

        interp = IrInterpreter()
        for a, b in [(0, 0), (3, 4), (10, 20), (100, 7)]:
            s.restore_snapshot("ready")
            nr = s.emulator.call(base, (a, b)).return_value & 0xFFFFFFFF
            ns = nr - (1 << 32) if nr & (1 << 31) else nr
            self.assertEqual(interp.execute(out.ir_function, [a, b]).return_value, ns)

    def test_router_fallback_to_concolic(self) -> None:
        base = 0x180001000
        code = assemble_x64("mov eax, ecx; add eax, edx; ret", base)
        s = self._make_session(code, base)
        fn = s.register_function(FunctionUnit(base, "fallback_fn", s.arch))

        class _AlwaysFailStatic:
            strategy_id = "mock-static-fail"
            def score_suitability(self, _s, _f) -> float:
                return 0.99
            def lift(self, _s, _f, _c):
                return LiftOutcome(False, self.strategy_id, reason="模拟静态提升不支持")

        concolic = ConcolicDeriveLifter()
        router = AdaptiveLifterRouter([_AlwaysFailStatic(), concolic])
        out = router.lift_function(s, fn, config={"snapshot": "ready", "seed_inputs": [(2, 3)]})
        self.assertTrue(out.succeeded, msg=out.reason)
        self.assertEqual(out.strategy_id, "concolic-derive")
        rec = router.history[-1]
        self.assertEqual(rec.selected_strategy, "concolic-derive")
        self.assertEqual(len(rec.attempts), 2)
        self.assertFalse(rec.attempts[0][1])
        self.assertTrue(rec.attempts[1][1])

    def test_ssa_sym_folds_and_router_skips_shared_cfg_failures(self) -> None:
        base = 0x180001000
        fold_code = assemble_x64(
            """
            mov eax, 10
            add eax, 32
            xor eax, 0
            ret
            """,
            base,
        )
        s = self._make_session(fold_code, base)
        fn = s.register_function(FunctionUnit(base, "fold_fn", s.arch))
        out = SsaSymLifter().lift(s, fn, {})
        self.assertTrue(out.succeeded, msg=out.reason)
        assert out.ir_function is not None
        self.assertIn("ssa_sym_folded", out.ir_function.metadata)
        self.assertTrue(out.ir_function.metadata["ssa_sym_folded"])
        self.assertEqual(IrInterpreter().execute(out.ir_function, []).return_value, 42)

        # 含不支持 call 指令的函数：首个共享 CFG 策略失败后，后续共享策略应被跳过且不重复调用 lift()
        call_addr = base + 0x100
        call_code = assemble_x64("call 0x180001200; ret", call_addr)
        s.emulator.memory.write(call_addr, call_code)
        fn_call = s.register_function(FunctionUnit(call_addr, "call_fail_fn", s.arch))

        calls: list[str] = []

        class _CountingWrapper:
            def __init__(self, inner) -> None:
                self._inner = inner
                self.strategy_id = inner.strategy_id

            def score_suitability(self, sess, f) -> float:
                return 0.9 if self.strategy_id == "stackframe-jvalue" else 0.8

            def lift(self, sess, f, cfg):
                calls.append(self.strategy_id)
                return self._inner.lift(sess, f, cfg)

        router = AdaptiveLifterRouter([
            _CountingWrapper(StackFrameJValueLifter()),
            _CountingWrapper(SsaSymLifter()),
            _CountingWrapper(RegWebUnrollLifter()),
        ])
        res = router.lift_function(s, fn_call, config={})
        self.assertFalse(res.succeeded)
        self.assertEqual(calls, ["stackframe-jvalue"])
        rec = router.history[-1]
        self.assertEqual(len(rec.attempts), 3)
        self.assertIn("跳过重复失败的共享 CFG 提升引擎", rec.attempts[1][2])
        self.assertIn("跳过重复失败的共享 CFG 提升引擎", rec.attempts[2][2])


if __name__ == "__main__":
    unittest.main()
