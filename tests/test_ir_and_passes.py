from __future__ import annotations

import unittest

from prismdeobf.analysis import AnalysisCacheImpl
from prismdeobf.api import FunctionUnit, I1, I32, IrTransactionOptions, Return
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.runtime import EmuContextImpl
from prismdeobf.engine import NativeSessionImpl, RawBinaryImage
from prismdeobf.ir import (
    IrBuilder,
    IrConstAndKnownBitsFoldPass,
    IrHostNormalizePass,
    IrInterpreter,
    IrLivenessColoringPass,
    IrOpSplitPass,
    IrPeepholePass,
    IrStackForwardingPass,
    IrTransactionManagerImpl,
    IrVerifier,
)


class IrAndPassesTest(unittest.TestCase):
    def _make_session(self) -> NativeSessionImpl:
        arch = X86_64ArchSpec()
        return NativeSessionImpl(RawBinaryImage(b"\xC3"), EmuContextImpl(arch), arch, AnalysisCacheImpl(), IrTransactionManagerImpl())

    def test_transaction_rollback_on_invalid_ir(self) -> None:
        b = IrBuilder("bad", [("x", I32)], I32)
        b.ret("entry", b.param(0))
        fn = b.build()
        tx = IrTransactionManagerImpl()
        outcome = tx.mutate_ir(fn, IrTransactionOptions("test.bad", True), lambda ir: setattr(ir.blocks["entry"], "terminator", Return(9999)))
        self.assertFalse(outcome.committed)
        self.assertEqual(fn.blocks["entry"].terminator, Return(1))

    def test_fold_peephole_forwarding_coloring_and_split(self) -> None:
        # 构造含不透明谓词 ((x << 2) & 3) == 0、对称异或 (x ^ 0x5A) ^ 0x5A、死分支的 IR
        b = IrBuilder("calc", [("x", I32)], I32)
        x = b.param(0)
        c2 = b.const(2, I32)
        c3 = b.const(3, I32)
        c0 = b.const(0, I32)
        ck = b.const(0x5A, I32)
        c7 = b.const(7, I32)
        b.effect("entry", "host_resolve", "dead_lookup", (), I32)
        sh = b.op("shl", I32, x, c2)
        msk = b.op("and", I32, sh, c3)
        cond = b.op("cmp_e", I1, msk, c0)
        b.branch("entry", cond, "live", "dead")

        t1 = b.op("xor", I32, x, ck)
        t2 = b.op("xor", I32, t1, ck)
        b.jump("live", "empty_hop")
        b.jump("empty_hop", "done")
        res = b.op("add", I32, t2, c7)
        b.ret("done", res)

        dead_val = b.const(9999, I32)
        b.ret("dead", dead_val)

        fn = b.build()
        self.assertEqual(IrVerifier().verify(fn), [])

        interp = IrInterpreter()
        before = [interp.execute(fn, [v]).return_value for v in (0, 5, 42, -3)]

        s = self._make_session()
        self.assertTrue(IrConstAndKnownBitsFoldPass().transform_ir(s, fn))
        self.assertNotIn("dead", fn.blocks)
        self.assertTrue(IrHostNormalizePass().transform_ir(s, fn))
        self.assertEqual(fn.blocks["entry"].effects, [])
        self.assertTrue(IrPeepholePass().transform_ir(s, fn))
        self.assertNotIn("empty_hop", fn.blocks)
        IrStackForwardingPass().transform_ir(s, fn)
        IrLivenessColoringPass().transform_ir(s, fn)
        self.assertIn("slot_allocation", fn.metadata)

        after = [interp.execute(fn, [v]).return_value for v in (0, 5, 42, -3)]
        self.assertEqual(before, after)
        self.assertEqual(after, [7, 12, 49, 4])

        # 测试小阈值触发 64KB 拆分规划并验证拆分后解释执行 100% 等价
        self.assertTrue(IrOpSplitPass(max_code_bytes=10, blocks_per_part=1).transform_ir(s, fn))
        self.assertIn("split_plan", fn.metadata)
        self.assertGreaterEqual(len(fn.metadata["split_plan"]["part_order"]), 2)
        split_out = [interp.execute(fn, [v]).return_value for v in (0, 5, 42, -3)]
        self.assertEqual(split_out, before)


if __name__ == "__main__":
    unittest.main()
