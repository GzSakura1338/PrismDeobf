from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from prismdeobf.api import ContextKey, PassMetadata, PassResult, PipelinePhase, PluginDescriptor
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.runtime import EmuContextImpl
from prismdeobf.engine import (
    NativeSessionImpl,
    PeBinaryImage,
    PipelineConfig,
    PipelineRunner,
    PluginRegistry,
    RawBinaryImage,
    VersionRangeError,
    version_satisfies,
)
from prismdeobf.engine.pipeline import PassInvocation
from prismdeobf.fixtures import assemble_x64, build_minimal_pe64


class _DummyAnalysis:
    def get(self, fn, key, compute):
        return compute()
    def invalidate(self, fn):
        pass
    def clear(self):
        pass


class _DummyTx:
    def mutate_ir(self, fn_ir, options, mutator):
        raise RuntimeError("unused")


class _PassFactory:
    def __init__(self, pid: str, phase: PipelinePhase, after=(), fn=None):
        self._meta = PassMetadata(pass_id=pid, phase=phase, run_after=frozenset(after))
        self._fn = fn

    def metadata(self):
        return self._meta

    def create(self, config):
        fn = self._fn
        class _P:
            def execute(self, session):
                return fn(session, config)
        return _P()


class EnginePipelineTest(unittest.TestCase):
    def test_version_range_and_registry(self) -> None:
        self.assertTrue(version_satisfies("1.0.0", ">=1.0,<2.0"))
        self.assertFalse(version_satisfies("2.0.0", ">=1.0,<2.0"))
        reg = PluginRegistry("1.0.0")

        class _BadPlugin:
            def descriptor(self):
                return PluginDescriptor("bad", "1.0", ">=2.0", "incompatible")
            def register(self, registrar):
                pass

        with self.assertRaises(VersionRangeError):
            reg.register_plugin(_BadPlugin())

    def test_pe_binary_image_and_toposort_fixed_point(self) -> None:
        pe_res = build_minimal_pe64(assemble_x64("mov eax, 1; ret"), exports={"Foo": 0x1000})
        img = PeBinaryImage(pe_res.data)
        self.assertEqual(img.exports()[0].name, "Foo")
        self.assertIsNotNone(img.section(".text"))

        arch = X86_64ArchSpec()
        session = NativeSessionImpl(img, EmuContextImpl(arch), arch, _DummyAnalysis(), _DummyTx())
        counter_key = ContextKey("counter", list)
        session.put_ext(counter_key, [])

        reg = PluginRegistry()

        def step_a(s, _cfg):
            log = s.get_ext(counter_key)
            log.append("A")
            return PassResult.changed(1 if len(log) <= 2 else 0, "A ran")

        def step_b(s, _cfg):
            log = s.get_ext(counter_key)
            log.append("B")
            return PassResult.no_op("B ran")

        reg.register_native_pass(_PassFactory("p.a", PipelinePhase.NATIVE_DEOBF, fn=step_a))
        reg.register_native_pass(_PassFactory("p.b", PipelinePhase.NATIVE_DEOBF, after=("p.a",), fn=step_b))

        runner = PipelineRunner(reg)
        report = runner.run(session, PipelineConfig(native_deobf=(PassInvocation("p.b"), PassInvocation("p.a"))))
        self.assertTrue(report.succeeded)
        self.assertEqual(session.get_ext(counter_key), ["A", "B", "A", "B"])
        self.assertEqual(report.phase_reports[0].rounds, 2)

    def test_cycle_detection_and_dir_plugin_load(self) -> None:
        reg = PluginRegistry()
        reg.register_native_pass(_PassFactory("c1", PipelinePhase.NATIVE_DEOBF, after=("c2",), fn=lambda s, c: PassResult.no_op()))
        reg.register_native_pass(_PassFactory("c2", PipelinePhase.NATIVE_DEOBF, after=("c1",), fn=lambda s, c: PassResult.no_op()))
        arch = X86_64ArchSpec()
        session = NativeSessionImpl(RawBinaryImage(b"\xC3"), EmuContextImpl(arch), arch, _DummyAnalysis(), _DummyTx())
        with self.assertRaises(ValueError):
            PipelineRunner(reg).run(session, PipelineConfig(native_deobf=(PassInvocation("c1"), PassInvocation("c2"))))

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "hello_plugin.py").write_text(
                "from prismdeobf.api import PluginDescriptor\n"
                "class HelloPlugin:\n"
                "    def descriptor(self): return PluginDescriptor('demo.hello', '1.0', '>=1.0,<2.0', 'ok')\n"
                "    def register(self, r): pass\n",
                encoding="utf-8",
            )
            self.assertEqual(reg.load_from_directory(pdir), 1)
            self.assertIn("demo.hello", reg.plugins)


if __name__ == "__main__":
    unittest.main()
