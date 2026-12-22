from __future__ import annotations

import pathlib
import subprocess
import tempfile
import unittest
import zipfile

from prismdeobf.api import FunctionUnit, HostMode, MemProt, JniBinding
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.engine import RawBinaryImage
from prismdeobf.fixtures import assemble_x64
from prismdeobf.runtime import (
    JarMetadataIndex,
    JavaThrow,
    JniHostAbi,
    JObj,
    MiniJvm,
    UnicornCpuBackend,
    UnsupportedOpcodeError,
    jni_function_names,
    parse_annotations,
)
from prismdeobf.runtime.os import Win64PeOsEnv

_JAVA_SRC = r"""
package demo.minijvm;

import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;

@Retention(RetentionPolicy.RUNTIME)
@interface DemoAnn {
    String tag();
    int[] codes();
    int ver();
}

class Base {
    int baseVal;
    Base(int v) { this.baseVal = v; }
    int compute(int x) { return this.baseVal + x; }
}

class Child extends Base {
    Child(int v) { super(v); }
    @Override
    int compute(int x) { return this.baseVal + x * 2; }
}

@DemoAnn(tag = "prism", codes = {3, 7, 11}, ver = 2)
public class Sample {
    static int SEED = 10;
    static {
        SEED = SEED + 5;
    }

    public static int arithAndSwitch(int a, int b) {
        int v = (a + b) * 3 - (a ^ b);
        switch (a) {
            case 0: v += 100; break;
            case 1: v += 200; break;
            case 2: v += 300; break;
            default: v += 7; break;
        }
        switch (b) {
            case 10: v += 1; break;
            case 100: v += 2; break;
            case 1000: v += 3; break;
            default: v += 4; break;
        }
        return v + SEED;
    }

    public static long longOps(long x, int s) {
        return ((x << s) ^ (x >>> 1)) + 42L;
    }

    public static double floatDoubleOps(int x) {
        double d = Double.longBitsToDouble(Double.doubleToRawLongBits(x + 0.5));
        float f = Float.intBitsToFloat(Float.floatToRawIntBits(2.5f));
        return Math.sqrt(d * d) + f;
    }

    public static int arrayAndOob(int idx) {
        int[] arr = new int[3];
        arr[0] = 4;
        arr[1] = 8;
        arr[2] = 12;
        byte[] bs = new byte[1];
        bs[0] = (byte) 200;
        try {
            return arr[idx] + arr.length + bs[0];
        } catch (ArrayIndexOutOfBoundsException e) {
            return -999;
        }
    }

    public static int polyDispatch(int base, int x) {
        Base obj = new Child(base);
        return obj.compute(x);
    }

    public static String stringWork(String input) {
        StringBuilder sb = new StringBuilder("hi:");
        sb.append(input.substring(0, 2));
        sb.append('-');
        sb.append(input.length());
        String built = sb.toString();
        String[] parts = built.split(":");
        return parts[0] + "|" + parts[1] + "|" + input.equals("abcd") + "|" + input.hashCode();
    }

    public static int tryCatchDivide(int a, int b) {
        try {
            return a / b;
        } catch (ArithmeticException e) {
            return -1;
        }
    }

    public static String explicitThrowCatch() {
        try {
            throw new IllegalArgumentException("bad-arg");
        } catch (IllegalArgumentException e) {
            return e.getMessage();
        }
    }

    public static int uncaughtThrow() {
        throw new IllegalStateException("boom");
    }

    public static int loopForever() {
        int x = 0;
        while (x >= 0) {
            x = x & 1;
        }
        return x;
    }

    public static int readAnnTagLen() {
        DemoAnn ann = Sample.class.getAnnotation(DemoAnn.class);
        if (ann == null) return -1;
        return ann.tag().length() + ann.codes()[1] + ann.ver();
    }

    public static int callbackAdd(int a, int b) {
        return a * 10 + b + SEED;
    }

    public static int callStaticCustom(int x) {
        return CustomHost.mul(x, 7);
    }
}

class CustomHost {
    static native int mul(int a, int b);
}
"""


def _build_demo_jar(tdir: pathlib.Path) -> pathlib.Path:
    src_dir = tdir / "src" / "demo" / "minijvm"
    cls_dir = tdir / "classes"
    src_dir.mkdir(parents=True)
    cls_dir.mkdir(parents=True)
    src_file = src_dir / "Sample.java"
    src_file.write_text(_JAVA_SRC, encoding="utf-8")
    res = subprocess.run(
        ["javac", "-encoding", "UTF-8", "-d", str(cls_dir), str(src_file)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise AssertionError(f"javac 失败:\n{res.stderr}\n{res.stdout}")
    jar_path = tdir / "demo_minijvm.jar"
    with zipfile.ZipFile(jar_path, "w") as zf:
        for p in sorted(cls_dir.rglob("*.class")):
            zf.write(p, p.relative_to(cls_dir).as_posix())
    return jar_path


class MiniJvmTest(unittest.TestCase):
    def test_bytecode_interpreter_core_features(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jar_path = _build_demo_jar(pathlib.Path(td))
            with MiniJvm.from_jar_path(jar_path, max_steps=200_000) as vm:
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "arithAndSwitch", "(II)I", [1, 100]), 419)
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "arithAndSwitch", "(II)I", [9, 5]), 56)
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "longOps", "(JI)J", [12, 3]), ((12 << 3) ^ (12 >> 1)) + 42)
                self.assertAlmostEqual(float(vm.invoke("demo/minijvm/Sample", "floatDoubleOps", "(I)D", [4])), 7.0, places=5)
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "arrayAndOob", "(I)I", [1]), 8 + 3 - 56)
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "arrayAndOob", "(I)I", [9]), -999)
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "polyDispatch", "(II)I", [10, 6]), 22)
                self.assertEqual(
                    vm.invoke("demo/minijvm/Sample", "stringWork", "(Ljava/lang/String;)Ljava/lang/String;", ["abcd"]),
                    "hi|ab-4|true|2987074",
                )
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "tryCatchDivide", "(II)I", [12, 0]), -1)
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "tryCatchDivide", "(II)I", [12, 3]), 4)
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "explicitThrowCatch", "()Ljava/lang/String;", []), "bad-arg")
                with self.assertRaises(JavaThrow) as ctx:
                    vm.invoke("demo/minijvm/Sample", "uncaughtThrow", "()I", [])
                self.assertEqual(ctx.exception.cls, "java/lang/IllegalStateException")
                self.assertEqual(ctx.exception.message, "boom")

                anns = parse_annotations(vm._read_class_bytes("demo/minijvm/Sample") or b"")
                self.assertEqual(anns["demo/minijvm/DemoAnn"]["tag"], "prism")
                self.assertEqual(anns["demo/minijvm/DemoAnn"]["codes"], [3, 7, 11])
                self.assertEqual(anns["demo/minijvm/DemoAnn"]["ver"], 2)
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "readAnnTagLen", "()I", []), 5 + 7 + 2)

                vm.register_static_handler("demo/minijvm/CustomHost", "mul", "(II)I", lambda _vm, _r, a: int(a[0]) * int(a[1]))
                self.assertEqual(vm.invoke("demo/minijvm/Sample", "callStaticCustom", "(I)I", [6]), 42)

            with MiniJvm.from_jar_path(jar_path, max_steps=500) as vm_small:
                with self.assertRaises(UnsupportedOpcodeError):
                    vm_small.invoke("demo/minijvm/Sample", "loopForever", "()I", [])

    def test_jni_host_abi_with_optional_mini_jvm(self) -> None:
        jni_names = jni_function_names()
        off_find = jni_names.index("FindClass") * 8
        off_gmid = jni_names.index("GetStaticMethodID") * 8
        off_call = jni_names.index("CallStaticIntMethod") * 8
        base = 0x180001000
        str_area = base + 0x200
        code = assemble_x64(
            f"""
            push rbx
            push rsi
            push rdi
            sub rsp, 0x28
            mov rbx, rcx
            mov esi, r8d
            mov edi, r9d

            mov rax, qword ptr [rbx]
            mov rcx, rbx
            mov rdx, {str_area}
            call qword ptr [rax + {off_find}]
            mov r12, rax

            mov rax, qword ptr [rbx]
            mov rcx, rbx
            mov rdx, r12
            mov r8, {str_area + 0x40}
            mov r9, {str_area + 0x80}
            call qword ptr [rax + {off_gmid}]

            mov qword ptr [rsp + 0x20], rdi
            mov rcx, rbx
            mov rdx, r12
            mov r8, rax
            mov r9d, esi
            mov rax, qword ptr [rbx]
            call qword ptr [rax + {off_call}]

            add rsp, 0x28
            pop rdi
            pop rsi
            pop rbx
            ret
            """,
            base,
        )
        blob = bytearray(0x300)
        blob[:len(code)] = code
        blob[0x200:0x200 + len(b"demo/minijvm/Sample\x00")] = b"demo/minijvm/Sample\x00"
        blob[0x240:0x240 + len(b"callbackAdd\x00")] = b"callbackAdd\x00"
        blob[0x280:0x280 + len(b"(II)I\x00")] = b"(II)I\x00"

        with tempfile.TemporaryDirectory() as td:
            jar_path = _build_demo_jar(pathlib.Path(td))
            jar_bytes = jar_path.read_bytes()
            jar_idx = JarMetadataIndex.from_jar_bytes(jar_bytes)

            def _run(attach_vm: bool) -> int:
                emu = UnicornCpuBackend().create_emulator(X86_64ArchSpec())
                img = RawBinaryImage(bytes(blob), image_base=base, arch_kind="x86_64")
                os_env = Win64PeOsEnv(probe_host_ntdll=False)
                os_env.initialize(emu, img)
                emu.memory.map(base, 0x1000, MemProt.RWX, label="test_code")
                emu.memory.write(base, bytes(blob))
                jni = JniHostAbi(jar_index=jar_idx)
                jni.install(emu, HostMode.CONCRETE)
                fn = FunctionUnit(
                    base,
                    "callbackAdd",
                    X86_64ArchSpec(),
                    binding=JniBinding(base, "demo/minijvm/Sample", "callNative", "(II)I", True, "test"),
                )
                if attach_vm:
                    with MiniJvm.from_jar_bytes(jar_bytes) as vm:
                        jni.attach_mini_jvm(vm)
                        trace = jni.call_function(emu, fn, [4, 7])
                        jni.detach_mini_jvm()
                else:
                    trace = jni.call_function(emu, fn, [4, 7])
                return int(trace.return_value)

            # 未挂载时保持原有默认返回 0 行为
            self.assertEqual(_run(False), 0)
            # 挂载后通过 MiniJvm 回调解释执行 (4 * 10 + 7 + SEED=15) == 62
            self.assertEqual(_run(True), 62)


if __name__ == "__main__":
    unittest.main()
