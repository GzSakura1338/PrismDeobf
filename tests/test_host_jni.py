from __future__ import annotations

import struct
import unittest

from prismdeobf.api import FunctionUnit, HostMode, JniBinding, MemProt
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.runtime import EmuContextImpl
from prismdeobf.runtime import JarMetadataIndex, JniHostAbi, jni_function_names, parse_jvm_signature
from prismdeobf.runtime.os import Win64PeOsEnv
from prismdeobf.fixtures import ClassSpec, assemble_x64, build_minimal_jar


class HostJniTest(unittest.TestCase):
    def test_signature_and_vtable_count(self) -> None:
        self.assertEqual(len(jni_function_names()), 235)
        params, ret = parse_jvm_signature("(I[JLjava/lang/String;)Z")
        self.assertEqual(params, ["I", "[J", "Ljava/lang/String;"])
        self.assertEqual(ret, "Z")

    def test_jar_metadata_readonly_index(self) -> None:
        jar_bytes = build_minimal_jar([
            ClassSpec(
                "com/demo/Auth",
                fields=[("secret", "I", 0x001A)],
                methods=[("verify", "(Ljava/lang/String;I)Z", 0x0109)],
            )
        ])
        idx = JarMetadataIndex.from_jar_bytes(jar_bytes)
        self.assertEqual(idx.all_classes(), ("com/demo/Auth",))
        self.assertTrue(idx.has_method("com/demo/Auth", "verify", "(Ljava/lang/String;I)Z"))
        self.assertTrue(idx.has_field("com/demo/Auth", "secret", "I"))
        self.assertFalse(idx.has_method("com/demo/Auth", "missing", "()V"))

    def test_jni_register_natives_and_call_static_method(self) -> None:
        jar_bytes = build_minimal_jar([
            ClassSpec("com/demo/Auth", methods=[("verify", "(I)I", 0x0109), ("helper", "(I)I", 0x0009)])
        ])
        idx = JarMetadataIndex.from_jar_bytes(jar_bytes)
        arch = X86_64ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu)
        jni = JniHostAbi(jar_index=idx)
        jni.install(emu, HostMode.CONCRETE)
        jni.register_java_stub("com/demo/Auth", "helper", "(I)I", lambda a: int(a[0]) * 3 + 1)

        code_va = 0x180001000
        data_va = 0x180002000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        emu.memory.map(data_va, 0x1000, MemProt.RW)
        emu.memory.write_cstr(data_va + 0x00, "com/demo/Auth")
        emu.memory.write_cstr(data_va + 0x20, "verify")
        emu.memory.write_cstr(data_va + 0x40, "(I)I")
        emu.memory.write_cstr(data_va + 0x60, "helper")
        # JNINativeMethod 结构体：name, sig, fnPtr
        emu.memory.write_u64(data_va + 0x100, data_va + 0x20)
        emu.memory.write_u64(data_va + 0x108, data_va + 0x40)
        emu.memory.write_u64(data_va + 0x110, code_va + 0x200)

        off_find = jni.vtable_offset("FindClass")
        off_reg = jni.vtable_offset("RegisterNatives")
        off_gmid = jni.vtable_offset("GetStaticMethodID")
        off_call = jni.vtable_offset("CallStaticIntMethod")

        onload_asm = f"""
            push rbx
            push r12
            sub rsp, 0x28
            mov rbx, rcx
            mov rax, [rbx]
            lea rdx, [rip]
            mov rdx, {data_va + 0x00}
            call [rax + {off_find}]
            mov r12, rax
            mov rcx, rbx
            mov rdx, r12
            mov r8, {data_va + 0x100}
            mov r9d, 1
            mov rax, [rbx]
            call [rax + {off_reg}]
            add rsp, 0x28
            pop r12
            pop rbx
            mov eax, 0x10008
            ret
        """
        emu.memory.write(code_va, assemble_x64(onload_asm, code_va))

        native_asm = f"""
            push rbx
            push r12
            push r13
            sub rsp, 0x20
            mov rbx, rcx
            mov r13d, r8d
            mov rcx, rbx
            mov rdx, {data_va + 0x00}
            mov rax, [rbx]
            call [rax + {off_find}]
            mov r12, rax
            mov rcx, rbx
            mov rdx, r12
            mov r8, {data_va + 0x60}
            mov r9, {data_va + 0x40}
            mov rax, [rbx]
            call [rax + {off_gmid}]
            mov r8, rax
            mov rcx, rbx
            mov rdx, r12
            mov r9d, r13d
            mov rax, [rbx]
            call [rax + {off_call}]
            add eax, 10
            add rsp, 0x20
            pop r13
            pop r12
            pop rbx
            ret
        """
        emu.memory.write(code_va + 0x200, assemble_x64(native_asm, code_va + 0x200))

        emu.call(code_va, (jni.env_ptr, 0))
        bindings = jni.discovered_bindings()
        self.assertEqual(len(bindings), 1)
        self.assertEqual(bindings[0], JniBinding(code_va + 0x200, "com/demo/Auth", "verify", "(I)I", True, "RegisterNatives"))

        fn = FunctionUnit(code_va + 0x200, "verify", arch, binding=bindings[0])
        trace = jni.call_function(emu, fn, [7])
        self.assertEqual(trace.return_value, 32)  # 7 * 3 + 1 + 10 = 32
        self.assertTrue(any(e.kind == "host_call" and "helper" in e.target for e in trace.events))

    def test_direct_byte_buffer_handlers(self) -> None:
        arch = X86_64ArchSpec()
        emu = EmuContextImpl(arch)
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu)
        jni = JniHostAbi()
        jni.install(emu, HostMode.CONCRETE)

        payload = b"sekai-seed-12345"
        buf_handle = jni.new_direct_byte_buffer(emu, payload)
        code_va = 0x180003000
        emu.memory.map(code_va, 0x1000, MemProt.RWX)
        off_addr = jni.vtable_offset("GetDirectBufferAddress")
        off_cap = jni.vtable_offset("GetDirectBufferCapacity")
        off_new = jni.vtable_offset("NewDirectByteBuffer")

        probe_asm = f"""
            push rbx
            push r12
            sub rsp, 0x28
            mov rbx, rcx
            mov r12, rdx
            mov rax, [rbx]
            call [rax + {off_addr}]
            mov rcx, rbx
            mov rdx, r12
            mov r12, rax
            mov rax, [rbx]
            call [rax + {off_cap}]
            mov rcx, rbx
            mov rdx, r12
            mov r8, rax
            mov rax, [rbx]
            call [rax + {off_new}]
            mov rdx, rax
            mov rcx, rbx
            mov rax, [rbx]
            call [rax + {off_addr}]
            add rsp, 0x28
            pop r12
            pop rbx
            ret
        """
        emu.memory.write(code_va, assemble_x64(probe_asm, code_va))
        stop = emu.call(code_va, (jni.env_ptr, buf_handle))
        self.assertEqual(emu.memory.read(stop.return_value, len(payload)), payload)

        # 非 DirectByteBuffer 句柄返回 0 / -1
        bad_addr_asm = f"""
            sub rsp, 0x28
            mov rax, [rcx]
            call [rax + {off_addr}]
            add rsp, 0x28
            ret
        """
        bad_cap_asm = f"""
            sub rsp, 0x28
            mov rax, [rcx]
            call [rax + {off_cap}]
            add rsp, 0x28
            ret
        """
        emu.memory.write(code_va + 0x100, assemble_x64(bad_addr_asm, code_va + 0x100))
        emu.memory.write(code_va + 0x200, assemble_x64(bad_cap_asm, code_va + 0x200))
        self.assertEqual(emu.call(code_va + 0x100, (jni.env_ptr, 0)).return_value, 0)
        self.assertEqual(emu.call(code_va + 0x200, (jni.env_ptr, 0)).return_value & 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF)


if __name__ == "__main__":
    unittest.main()
