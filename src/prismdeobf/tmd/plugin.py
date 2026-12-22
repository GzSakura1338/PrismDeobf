from __future__ import annotations

from prismdeobf.api import ExtensionRegistrar, PluginDescriptor

from .jni_driver import TmdJniPhasePassFactory
from .jvalue_stackifier import NativeObfJValueLifter
from .opaque_fold import TmdOpaqueFoldPassFactory
from .pe_rebuilder import TmdCleanPeEmitter
from .unpack_pass import TmdUnpackPassFactory


class TmdNativeObfPlugin:
    def descriptor(self) -> PluginDescriptor:
        return PluginDescriptor(
            plugin_id="prism.tmd-native-obf",
            version="1.0.0",
            api_range=">=1.0,<2.0",
            description="Themida/TMD 脱壳、不透明谓词折叠、干净 PE64 重建、JNI 驱动与 native-obfuscator jvalue 提升器",
        )

    def register(self, registrar: ExtensionRegistrar) -> None:
        registrar.register_unpack_pass(TmdUnpackPassFactory())
        registrar.register_native_pass(TmdOpaqueFoldPassFactory())
        registrar.register_native_pass(TmdJniPhasePassFactory())
        registrar.register_lifter(NativeObfJValueLifter())
        registrar.register_emitter(TmdCleanPeEmitter())
