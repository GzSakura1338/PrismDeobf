from __future__ import annotations

import unittest

from prismdeobf.analysis import (
    AnalysisCacheImpl,
    ConcolicEngine,
    IrMatch,
    KnownBitsDomain,
    NativeCfgBuilder,
    NativeMatch,
    ReverseSlicer,
    eval_sym,
)
from prismdeobf.api import AnalysisKey, ConstValue, ExecBudget, FunctionUnit, I32, MemProt, ParamValue, PureOp, IrFunction
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.runtime import EmuContextImpl
from prismdeobf.runtime.os import Win64PeOsEnv
from prismdeobf.fixtures import assemble_x64


class AnalysisAndMatchTest(unittest.TestCase):
    def test_known_bits_domain_proves_opaque_predicate(self) -> None:
        dom = KnownBitsDomain()
        x = dom.top(32)
        shifted = dom.binary("shl", x, dom.constant(2, 32))
        masked = dom.binary("and", shifted, dom.constant(3, 32))
        self.assertEqual(dom.as_constant(masked), 0)
        self.assertTrue(dom.compare("e", masked, dom.constant(0, 32)))
        self.assertFalse(dom.compare("ne", masked, dom.constant(0, 32)))

        low = dom.binary("and", x, dom.constant(0xFF, 32))
        self.assertTrue(dom.compare("b", low, dom.constant(0x100, 32)))

    def test_cfg_dominators_and_native_match(self) -> None:
        arch = X86_64ArchSpec()
        code = assemble_x64(
            """
            mov eax, ecx
            cmp eax, 10
            je L_EQ
            add eax, 1
            ret
        L_EQ:
            xor eax, 0x5A
            ret
            """,
            0x1000,
        )
        cfg = NativeCfgBuilder().build(arch, lambda a, n: code[a - 0x1000:a - 0x1000 + n] if 0x1000 <= a < 0x1000 + len(code) else None, 0x1000)
        self.assertGreaterEqual(len(cfg.blocks), 3)
        for blk in cfg.blocks:
            self.assertIn(0x1000, cfg.dominators[blk])

        insns = arch.decode_linear(code, 0x1000)
        pat = NativeMatch.seq(
            NativeMatch.insn("mov").dst_reg("r"),
            NativeMatch.insn("cmp").dst_reg("r").op_imm(10, capture="imm"),
        )
        hits = pat.find_all(insns)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].const("imm"), 10)

    def test_ir_match_and_reverse_slicer(self) -> None:
        fn_ir = IrFunction("f", [ParamValue(1, I32, 0, "x")], I32, "L0")
        fn_ir.values[1] = ParamValue(1, I32, 0, "x")
        fn_ir.values[2] = ConstValue(2, I32, 0x55)
        fn_ir.values[3] = PureOp(3, I32, "xor", (1, 2))
        fn_ir.values[4] = PureOp(4, I32, "xor", (3, 2))

        dbl = IrMatch.op(
            "xor",
            left=IrMatch.op("xor", left=IrMatch.any().capture("x"), right=IrMatch.const().capture("k1")),
            right=IrMatch.const().capture("k2"),
        ).where(lambda h: h.const("k1") == h.const("k2"))
        hits = dbl.find_all(fn_ir)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].node_id, 4)

        arch = X86_64ArchSpec()
        seq = arch.decode_linear(assemble_x64("mov ebx, 99; mov eax, ecx; add eax, 5; ret", 0x2000), 0x2000)
        trace = [(ins, None, None) for ins in seq]
        eax = arch.resolve_reg("eax")
        assert eax is not None
        sliced = ReverseSlicer().slice_registers(trace, 2, frozenset({eax.parent_id}))
        mns = [s.insn.mnemonic for s in sliced]
        self.assertNotIn("mov ebx", [s.insn.text if hasattr(s.insn, "text") else f"{s.insn.mnemonic} {s.insn.op_str}" for s in sliced])
        self.assertEqual(mns, ["mov", "add"])

    def test_concolic_engine_self_check_and_analysis_cache(self) -> None:
        arch = X86_64ArchSpec()
        emu = EmuContextImpl(arch)
        Win64PeOsEnv(probe_host_ntdll=False).initialize(emu)
        base = 0x180005000
        emu.memory.map(base, 0x1000, MemProt.RWX)
        code = assemble_x64(
            """
            mov eax, ecx
            shl eax, 1
            add eax, edx
            cmp eax, 20
            jg L_BIG
            xor eax, 0x33
            ret
        L_BIG:
            sub eax, 7
            ret
            """,
            base,
        )
        emu.memory.write(base, code)
        engine = ConcolicEngine(arch)
        res = engine.run_trace(emu, base, (8, 6))  # 8*2 + 6 = 22 > 20 -> 15
        self.assertEqual(res.return_value, 15)
        self.assertEqual(res.self_check_failed, 0)
        self.assertGreaterEqual(res.self_check_passed, 4)
        self.assertEqual(eval_sym(res.return_expr, {0: 8, 1: 6}), 15)
        self.assertEqual(len(res.decisions), 1)
        self.assertTrue(res.decisions[0].taken)

        cache = AnalysisCacheImpl()
        fn = FunctionUnit(base, "demo", arch)
        calls = 0
        key = AnalysisKey("test_k")
        def _comp():
            nonlocal calls
            calls += 1
            return 42
        self.assertEqual(cache.get(fn, key, _comp), 42)
        self.assertEqual(cache.get(fn, key, _comp), 42)
        self.assertEqual(calls, 1)
        fn.bump_revision()
        self.assertEqual(cache.get(fn, key, _comp), 42)
        self.assertEqual(calls, 2)

    def test_concolic_branch_budget_explicit_truncation(self) -> None:
        arch = X86_64ArchSpec()
        emu = EmuContextImpl(arch)
        Win64PeOsEnv(probe_host_ntdll=False).initialize(emu)
        base = 0x180006000
        emu.memory.map(base, 0x1000, MemProt.RWX)
        code = assemble_x64(
            """
            xor eax, eax
        L_LOOP:
            cmp ecx, 0
            jle L_DONE
            add eax, ecx
            dec ecx
            jmp L_LOOP
        L_DONE:
            ret
            """,
            base,
        )
        emu.memory.write(base, code)
        engine = ConcolicEngine(arch)
        res = engine.run_trace(
            emu,
            base,
            (10,),
            budget=ExecBudget(max_instructions=50_000, max_wall_seconds=5.0, max_branch_decisions=3),
        )
        self.assertTrue(res.truncated)
        self.assertTrue(bool(res.error))


if __name__ == "__main__":
    unittest.main()
