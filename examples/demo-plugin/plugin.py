from __future__ import annotations

from prismdeobf.api import (
    ExecBudget,
    MemProt,
    PassConfig,
    PassMetadata,
    PassResult,
    PipelinePhase,
    PluginDescriptor,
    StopReason,
)


def _fake_is_debugger_present(_emu, _args) -> int:
    return 0


class _XorUnpackPass:
    def execute(self, session) -> PassResult:
        if session.emulator.os_env is not None:
            session.emulator.os_env.register_api_handler(
                "kernel32.dll", "IsDebuggerPresent", _fake_is_debugger_present
            )
        text_sec = session.image.section(".text")
        if text_sec is None:
            return PassResult.failed("找不到 .text 节")
        session.memory.protect(text_sec.va, text_sec.vsize, read=True, write=True, execute=False)
        stop = session.emulator.call(session.image.entry_point, budget=ExecBudget(max_instructions=100_000))
        if stop.reason == StopReason.HIT_NX and stop.hit_nx_section == ".text":
            session.memory.protect(text_sec.va, text_sec.vsize, MemProt.RX)
            from prismdeobf.api import ContextKey
            session.put_ext(ContextKey("unpack.oep_va", int), stop.rip)
            session.save_snapshot("oep_ready")
            return PassResult.changed(1, f"Demo 插件命中 OEP: {stop.rip:#x}")
        return PassResult.failed(f"未命中预期 OEP: {stop.reason}")


class _XorUnpackPassFactory:
    def metadata(self) -> PassMetadata:
        return PassMetadata("demo.xor-unpack", PipelinePhase.UNPACK, description="示例 XOR 壳脱壳 Pass")

    def create(self, _config: PassConfig):
        return _XorUnpackPass()


class DemoProtectorPlugin:
    def descriptor(self) -> PluginDescriptor:
        return PluginDescriptor(
            plugin_id="community.demo-protector",
            version="0.1.0",
            api_range=">=1.0,<2.0",
            description="独立演示插件：注册自定义 XOR 脱壳 Pass 与反调试 API 钩子",
        )

    def register(self, registrar) -> None:
        registrar.register_unpack_pass(_XorUnpackPassFactory())


def create_plugin() -> DemoProtectorPlugin:
    return DemoProtectorPlugin()
