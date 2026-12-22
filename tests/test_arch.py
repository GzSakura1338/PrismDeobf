from __future__ import annotations

import unittest

import pefile

from prismdeobf.api import ArchKind, OperandKind
from prismdeobf.arch import Arm64ArchSpec, LruDisasmCache, X86_64ArchSpec
from prismdeobf.fixtures import (
    ClassSpec,
    assemble_arm64,
    assemble_x64,
    build_minimal_jar,
    build_minimal_pe64,
    build_xor_packed_pe64,
)


class ArchAndSdkTest(unittest.TestCase):
    def test_x86_64_register_slices_and_cc(self) -> None:
        arch = X86_64ArchSpec(cache_max_entries=16)
        self.assertEqual(arch.kind, ArchKind.X86_64)
        rax = arch.resolve_reg("rax")
        eax = arch.resolve_reg("eax")
        ah = arch.resolve_reg("ah")
        assert rax and eax and ah
        self.assertEqual(rax.parent_id, eax.parent_id)
        self.assertEqual(rax.parent_id, ah.parent_id)
        self.assertEqual(ah.bit_offset, 8)
        self.assertEqual(ah.bit_width, 8)
        self.assertEqual(arch.normalize_cc("z"), "e")
        self.assertEqual(arch.normalize_cc("nbe"), "a")
        self.assertEqual(arch.calling_convention("win64").int_arg_regs, ("rcx", "rdx", "r8", "r9"))
        self.assertEqual(arch.calling_convention("sysv64").int_arg_regs, ("rdi", "rsi", "rdx", "rcx", "r8", "r9"))

    def test_x86_64_decode_and_lru_eviction(self) -> None:
        arch = X86_64ArchSpec(cache_max_entries=2)
        code = assemble_x64("mov eax, ecx; xor eax, 0x5A; ret", 0x1000)
        insns = arch.decode_linear(code, 0x1000)
        self.assertEqual([i.mnemonic for i in insns], ["mov", "xor", "ret"])
        self.assertEqual(insns[1].operands[1], (OperandKind.IMM, 0x5A))
        self.assertTrue(insns[2].is_ret)
        stats = arch.cache.stats()
        self.assertEqual(stats.size, 2)
        self.assertEqual(stats.evictions, 1)

        arch.decode_one(code[2:], 0x1002)
        self.assertEqual(arch.cache.stats().hits, 1)

    def test_arm64_decode(self) -> None:
        arch = Arm64ArchSpec(cache_max_entries=8)
        code = assemble_arm64("add w0, w0, w1; ret", 0x4000)
        insns = arch.decode_linear(code, 0x4000)
        self.assertEqual([i.mnemonic for i in insns], ["add", "ret"])
        self.assertEqual(arch.resolve_reg("w0").parent_id, arch.resolve_reg("x0").parent_id)

    def test_sdk_pe64_and_jar_builders(self) -> None:
        oep = assemble_x64("mov eax, ecx; add eax, edx; ret", 0x180001000)
        packed = build_xor_packed_pe64(oep, xor_key=0x33)
        pe = pefile.PE(data=packed.data)
        self.assertEqual(pe.OPTIONAL_HEADER.AddressOfEntryPoint, 0x2000)
        names = [s.Name.rstrip(b"\x00").decode() for s in pe.sections]
        self.assertIn(".text", names)
        self.assertIn(".pack", names)
        exp_names = [e.name.decode() for e in pe.DIRECTORY_ENTRY_EXPORT.symbols]
        self.assertEqual(exp_names, ["ExportedTarget"])

        jar_bytes = build_minimal_jar([ClassSpec("com/demo/Auth", fields=[("key", "I", 0x18)], methods=[("check", "(I)Z", 0x109)])])
        self.assertTrue(jar_bytes.startswith(b"PK"))

    def test_lru_invalid_capacity(self) -> None:
        with self.assertRaises(ValueError):
            LruDisasmCache(0)


if __name__ == "__main__":
    unittest.main()
