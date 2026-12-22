from __future__ import annotations

from .jar_meta import JarMetadataIndex
from .jni import JniHostAbi, jni_function_names, parse_jvm_signature
from .memory import MemoryRegion, PAGE_SIZE, VirtualMemoryImpl, align_down, align_up
from .mini_jvm import JArr, JObj, JavaThrow, MiniJvm, UnsupportedOpcodeError, decode_bytecode, parse_annotations, parse_class
from .unicorn import EmuContextImpl, UnicornCpuBackend, UnicornCpuBackendFactory

__all__ = [
    "EmuContextImpl",
    "JArr",
    "JObj",
    "JarMetadataIndex",
    "JavaThrow",
    "JniHostAbi",
    "MemoryRegion",
    "MiniJvm",
    "PAGE_SIZE",
    "UnicornCpuBackend",
    "UnicornCpuBackendFactory",
    "UnsupportedOpcodeError",
    "VirtualMemoryImpl",
    "align_down",
    "align_up",
    "decode_bytecode",
    "jni_function_names",
    "parse_annotations",
    "parse_class",
    "parse_jvm_signature",
]
