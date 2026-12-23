from __future__ import annotations

import io
import math
import pathlib
import struct
import subprocess
import tempfile
import unittest
import zipfile
import zlib

from prismdeobf.api import HostMode, MemProt
from prismdeobf.arch import X86_64ArchSpec
from prismdeobf.engine import PeBinaryImage
from prismdeobf.fixtures import assemble_x64, build_xor_packed_pe64
from prismdeobf.runtime import JarMetadataIndex, JniHostAbi, MiniJvm, UnicornCpuBackend
from prismdeobf.runtime.jni import _JMember, _JObj
from prismdeobf.runtime.mini_jvm import _des_cbc_decrypt, _des_cbc_encrypt
from prismdeobf.runtime.os import Win64PeOsEnv
from prismdeobf.sekai import (
    Bin,
    Const,
    StaticMemory,
    Sym,
    Un,
    build_crc32_slicing4_tables,
    crc32_slicing4,
    dec_viat_ascii,
    feistel_crypt_inplace,
    fnv1a64,
    lift_ir_bundle,
    mk_bin,
    mk_un,
    patch_jar_with_bundle,
    verify_jar_bytecode,
)
from prismdeobf.sekai.config import SekaiImageLayout
from prismdeobf.sekai.ir_extractor import (
    BoxVal,
    ClassLit,
    MethodHandleVal,
    MethodTypeVal,
    StrLit,
    _encode_bsm_any,
    _encode_bsm_arg,
    extract_method_ir,
)
from prismdeobf.sekai.unpacker import (
    _chacha20_stream,
    _patch_fnv_caches,
    _scan_cmpxchg64_data_slots,
)
from prismdeobf.sekai.vm_devirt import VmInsn, VmSpec, extract_vm_specs


class _DummyArgs:
    def __init__(self, vals: list[object]) -> None:
        self._vals = vals

    def u64(self, index: int) -> int:
        return int(self._vals[index]) & 0xFFFFFFFFFFFFFFFF

    def i64(self, index: int) -> int:
        v = self.u64(index)
        return v - (1 << 64) if v & (1 << 63) else v

    def u32(self, index: int) -> int:
        return int(self._vals[index]) & 0xFFFFFFFF

    def i32(self, index: int) -> int:
        v = self.u32(index)
        return v - (1 << 32) if v & (1 << 31) else v

    def f64(self, index: int) -> float:
        return float(self._vals[index])

    def f32(self, index: int) -> float:
        return float(self._vals[index])

    def cstr(self, index: int, max_len: int = 4096) -> str:
        return str(self._vals[index])[:max_len]


def _encode_viat_ascii(text: str, key32: int) -> bytes:
    st = key32 & 0xFFFFFFFF
    out = bytearray()
    for b in text.encode("ascii") + b"\x00":
        ks = (st ^ (st >> 13)) & 0xFF
        out.append(b ^ ks)
        rot = ((st << 7) | (st >> 25)) & 0xFFFFFFFF
        st = (((rot * 0x45D9F3B) & 0xFFFFFFFF) + 0x9E3779B9) & 0xFFFFFFFF
    return bytes(out)


def _build_class_jar(sources: dict[str, str], extra_resources: dict[str, bytes] | None = None) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        src_dir = tdir / "src"
        cls_dir = tdir / "cls"
        cls_dir.mkdir()
        java_files: list[str] = []
        for rel, code in sources.items():
            p = src_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(code, encoding="utf-8")
            java_files.append(str(p))
        res = subprocess.run(["javac", "-encoding", "UTF-8", "-d", str(cls_dir), *java_files], capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"javac 失败:\n{res.stderr}\n{res.stdout}")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for p in sorted(cls_dir.rglob("*.class")):
                zf.write(p, p.relative_to(cls_dir).as_posix())
            if extra_resources:
                for name, data in extra_resources.items():
                    zf.writestr(name, data)
        return buf.getvalue()


class SekaiAdversarialTest(unittest.TestCase):
    def test_win64_mbi_and_crt_fp(self) -> None:
        pe_res = build_xor_packed_pe64(assemble_x64("mov eax, 1\nret", 0x180001000), xor_key=0x33)
        emu = UnicornCpuBackend().create_emulator(X86_64ArchSpec())
        os_env = Win64PeOsEnv(probe_host_ntdll=False, keep_rwx_on_protect=True)
        os_env.initialize(emu, PeBinaryImage(pe_res.data))

        target_va = 0x0000021000000000
        emu.memory.map(target_va, 0x3000, MemProt.RW, label="mbi_test")
        mbi_buf = 0x0000021000010000
        emu.memory.map(mbi_buf, 0x1000, MemProt.RW, label="mbi_buf")
        written = os_env._fill_mbi(emu, target_va + 0x123, mbi_buf, 48)
        self.assertEqual(written, 48)
        raw_mbi = emu.memory.read(mbi_buf, 48)
        base_addr, alloc_base, alloc_prot, _p1, reg_size, state, prot, mtype, _p2 = struct.unpack("<QQIIQIIII", raw_mbi)
        self.assertEqual(base_addr, target_va)
        self.assertEqual(alloc_base, target_va)
        self.assertEqual(reg_size, 0x3000)
        self.assertEqual(state, 0x1000)
        self.assertEqual(prot, 0x04)
        self.assertEqual(alloc_prot, 0x04)
        self.assertEqual(mtype, 0x20000)

        fmod_bits = os_env._api_fmod(emu, _DummyArgs([7.5, 2.0]))
        self.assertAlmostEqual(struct.unpack("<d", struct.pack("<Q", fmod_bits))[0], 1.5)
        self.assertAlmostEqual(struct.unpack("<d", struct.pack("<Q", emu.read_xmm_u128(0) & 0xFFFFFFFFFFFFFFFF))[0], 1.5)

        fmodf_bits = os_env._api_fmodf(emu, _DummyArgs([7.5, 2.0]))
        self.assertAlmostEqual(struct.unpack("<f", struct.pack("<I", fmodf_bits & 0xFFFFFFFF))[0], 1.5)

        sqrt_bits = os_env._api_sqrt(emu, _DummyArgs([9.0]))
        self.assertAlmostEqual(struct.unpack("<d", struct.pack("<Q", sqrt_bits))[0], 3.0)
        nan_bits = os_env._api_sqrt(emu, _DummyArgs([-1.0]))
        self.assertTrue(math.isnan(struct.unpack("<d", struct.pack("<Q", nan_bits))[0]))

    def test_jni_regions_nonvirtual_hierarchy_and_mxbean(self) -> None:
        jar_bytes = _build_class_jar({
            "p/Base.java": "package p; public class Base {}",
            "p/Sub.java": "package p; public class Sub extends Base {}",
            "p/Unrel.java": "package p; public class Unrel {}",
        })
        emu = UnicornCpuBackend().create_emulator(X86_64ArchSpec())
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        os_env.initialize(emu, PeBinaryImage(build_xor_packed_pe64(assemble_x64("ret", 0x180001000), xor_key=0x11).data))
        jni = JniHostAbi(jar_index=JarMetadataIndex.from_jar_bytes(jar_bytes))
        jni.install(emu, HostMode.CONCRETE)

        h_base = jni._find_class_handle("p/Base")
        h_sub = jni._find_class_handle("p/Sub")
        h_unrel = jni._find_class_handle("p/Unrel")
        h_sub_obj = jni._alloc_handle(_JObj("p/Sub", None))

        self.assertEqual(jni._make_jni_handler("IsAssignableFrom")(emu, _DummyArgs([jni.env_ptr, h_sub, h_base])), 1)
        self.assertEqual(jni._make_jni_handler("IsAssignableFrom")(emu, _DummyArgs([jni.env_ptr, h_base, h_sub])), 0)
        self.assertEqual(jni._make_jni_handler("IsAssignableFrom")(emu, _DummyArgs([jni.env_ptr, h_sub, h_unrel])), 0)
        self.assertEqual(jni._make_jni_handler("IsInstanceOf")(emu, _DummyArgs([jni.env_ptr, h_sub_obj, h_base])), 1)
        self.assertEqual(jni._make_jni_handler("IsInstanceOf")(emu, _DummyArgs([jni.env_ptr, h_sub_obj, h_unrel])), 0)

        h_str = jni._alloc_handle(_JObj("java/lang/String", "Prism你好"))
        out_va = os_env.alloc_guest_memory(emu, 128, align=16, zero=True)
        jni._make_jni_handler("GetStringRegion")(emu, _DummyArgs([jni.env_ptr, h_str, 0, 7, out_va]))
        self.assertEqual(emu.memory.read(out_va, 14).decode("utf-16-le"), "Prism你好")
        out_utf = out_va + 64
        jni._make_jni_handler("GetStringUTFRegion")(emu, _DummyArgs([jni.env_ptr, h_str, 0, 7, out_utf]))
        self.assertEqual(emu.memory.read_cstr(out_utf), "Prism你好")

        captured_args: list[object] = []
        jni.register_java_stub("p/Base", "calc", "(II)I", lambda a: (captured_args.extend(a), int(a[0]) * 10 + int(a[1]))[1])
        mid = jni._alloc_handle(_JMember("p/Base", "calc", "(II)I", False))
        nv_res = jni._make_jni_handler("CallNonvirtualIntMethod")(emu, _DummyArgs([jni.env_ptr, h_sub_obj, h_base, mid, 3, 7]))
        self.assertEqual(nv_res, 37)
        self.assertEqual(captured_args, [3, 7])

        h_mf = jni._find_class_handle("java/lang/management/ManagementFactory")
        h_get_mx = jni._alloc_handle(_JMember("java/lang/management/ManagementFactory", "getRuntimeMXBean", "()Ljava/lang/management/RuntimeMXBean;", True))
        h_mx = jni._make_jni_handler("CallStaticObjectMethod")(emu, _DummyArgs([jni.env_ptr, h_mf, h_get_mx]))
        h_get_args = jni._alloc_handle(_JMember("java/lang/management/RuntimeMXBean", "getInputArguments", "()Ljava/util/List;", False))
        h_list = jni._make_jni_handler("CallObjectMethod")(emu, _DummyArgs([jni.env_ptr, h_mx, h_get_args]))
        h_size = jni._alloc_handle(_JMember("java/util/List", "size", "()I", False))
        self.assertEqual(jni._make_jni_handler("CallIntMethod")(emu, _DummyArgs([jni.env_ptr, h_list, h_size])), 0)

    def test_mini_jvm_des_bytebuffer_inflater_vfs_and_load(self) -> None:
        key8 = b"12345678"
        iv8 = b"87654321"
        plain = b"MZ\x90\x00hello-sekai-payload!"
        enc = _des_cbc_encrypt(key8, iv8, plain)
        self.assertEqual(_des_cbc_decrypt(key8, iv8, enc), plain)
        compressed = zlib.compress(enc)

        src = r"""
package t;
import java.io.*;
import java.nio.*;
import java.util.zip.*;
import javax.crypto.*;
import javax.crypto.spec.*;

public class LoaderTest {
    public static int runAll() throws Exception {
        InputStream in = LoaderTest.class.getResourceAsStream("/data.bin");
        InflaterInputStream iis = new InflaterInputStream(in);
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        byte[] buf = new byte[16];
        int n;
        while ((n = iis.read(buf)) != -1) {
            baos.write(buf, 0, n);
        }
        Cipher c = Cipher.getInstance("DES/CBC/PKCS5Padding");
        c.init(Cipher.DECRYPT_MODE,
               SecretKeyFactory.getInstance("DES").generateSecret(new DESKeySpec("12345678".getBytes())),
               new IvParameterSpec("87654321".getBytes()));
        byte[] dec = c.doFinal(baos.toByteArray());
        ByteBuffer bb = ByteBuffer.allocateDirect(8).order(ByteOrder.LITTLE_ENDIAN);
        bb.putInt(0x11223344);
        bb.putInt(dec.length);
        File tmp = File.createTempFile("sekai_", ".dll");
        FileOutputStream fos = new FileOutputStream(tmp);
        fos.write(dec);
        fos.close();
        System.load(tmp.getAbsolutePath());
        return bb.getInt(4);
    }
}
"""
        jar_bytes = _build_class_jar({"t/LoaderTest.java": src}, extra_resources={"data.bin": compressed})
        with MiniJvm.from_jar_bytes(jar_bytes) as vm:
            res = vm.call("t/LoaderTest", "runAll", "()I", [])
            self.assertEqual(int(res), len(plain))
            self.assertEqual(len(vm.loaded_libs), 1)
            self.assertEqual(vm.loaded_libs[0][1], plain)

    def test_unpacker_crypto_primitives(self) -> None:
        tables = build_crc32_slicing4_tables()
        sample = b"SekaiVmp27.0.0-slicing4-crc32-check-0123456789abcdef"
        self.assertEqual(crc32_slicing4(sample, 0, len(sample), tables), zlib.crc32(sample) & 0xFFFFFFFF)
        self.assertEqual(crc32_slicing4(sample, 5, 19, tables), zlib.crc32(sample[5:24]) & 0xFFFFFFFF)

        orig = bytearray(b"Feistel16RoundPayloadBytes!!")
        buf = bytearray(orig)
        feistel_crypt_inplace(buf, 2, 23, 0x0123456789ABCDEF, 0xFEDCBA9876543210, 0xCAFEBABE12345678)
        self.assertNotEqual(buf, orig)
        feistel_crypt_inplace(buf, 2, 23, 0x0123456789ABCDEF, 0xFEDCBA9876543210, 0xCAFEBABE12345678)
        self.assertEqual(buf, orig)

        enc_s = _encode_viat_ascii("kernel32.dll", 0xA55A1234)
        self.assertEqual(dec_viat_ascii(enc_s, 0, 0xA55A1234), "kernel32.dll")
        self.assertEqual(fnv1a64(b"", 0, 0), 0xCBF29CE484222325)
        self.assertNotEqual(fnv1a64(b"abc", 0, 3), 0xCBF29CE484222325)

    def test_expr_all_8_mixed_mba_identities(self) -> None:
        a = Sym("a")
        b = Sym("b")
        for w in (32, 64):
            # add (1): (a ^ b) + ((a & b) << 1)
            add1 = mk_bin("add", mk_bin("xor", a, b, w), mk_bin("shl", mk_bin("and", a, b, w), Const(1), w), w)
            self.assertEqual(add1, Bin("add", a, b, w))
            # add (2): (a | b) + (a & b)
            add2 = mk_bin("add", mk_bin("or", a, b, w), mk_bin("and", a, b, w), w)
            self.assertEqual(add2, Bin("add", a, b, w))
            # sub (1): (a ^ b) - ((~a & b) << 1)
            sub1 = mk_bin("sub", mk_bin("xor", a, b, w), mk_bin("shl", mk_bin("and", mk_un("not", a, w), b, w), Const(1), w), w)
            self.assertEqual(sub1, Bin("sub", a, b, w))
            # sub (2): (a & ~b) - (~a & b)
            sub2 = mk_bin("sub", mk_bin("and", a, mk_un("not", b, w), w), mk_bin("and", mk_un("not", a, w), b, w), w)
            self.assertEqual(sub2, Bin("sub", a, b, w))
            # neg: (~a) + 1
            neg1 = mk_bin("add", mk_un("not", a, w), Const(1), w)
            self.assertEqual(neg1, Un("neg", a, w))
            # and: (a + b) - (a | b)
            and1 = mk_bin("sub", mk_bin("add", a, b, w), mk_bin("or", a, b, w), w)
            self.assertEqual(and1, Bin("and", a, b, w))
            # or: (a ^ b) + (a & b)
            or1 = mk_bin("add", mk_bin("xor", a, b, w), mk_bin("and", a, b, w), w)
            self.assertEqual(or1, Bin("or", a, b, w))
            # xor: (a | b) - (a & b)
            xor1 = mk_bin("sub", mk_bin("or", a, b, w), mk_bin("and", a, b, w), w)
            self.assertEqual(xor1, Bin("xor", a, b, w))

    def test_lifter_and_patcher_fp_nan_arraylen_monitor_and_clinit(self) -> None:
        loader_src = r"""
package x.obf.loader;
public final class CustomLoader {
    public static void boot() {}
}
"""
        target_src = r"""
package com.adv;
import java.lang.invoke.MethodHandles;
import x.obf.loader.CustomLoader;

public class Ops {
    public static int sideEffect;
    static {
        sideEffect = 99;
        CustomLoader.boot();
        $customReg(MethodHandles.lookup());
    }
    private static native void $customReg(MethodHandles.Lookup lk);
    public static native int arrLen(int[] xs);
    public static native int iDivRem(int a, int b);
    public static native long uDivRem(long a, long b);
    public static native double dRem(double a, double b);
    public static native float fRem(float a, float b);
    public static native int cmpDoubleNaN(double a, double b);
    public static native int cmpFloatEqNaN(float a, float b);
    public static native int syncCheck(Object lock);
}
"""
        driver_src = r"""
import com.adv.Ops;
public class Driver {
    public static void main(String[] args) {
        if (Ops.sideEffect != 99) throw new AssertionError("clinit stripped too much: " + Ops.sideEffect);
        if (Ops.arrLen(new int[]{1, 2, 3, 4}) != 4) throw new AssertionError("arrLen");
        if (Ops.iDivRem(23, 5) != (4 * 10 + 3)) throw new AssertionError("iDivRem");
        if (Ops.uDivRem(-2L, 3L) != (Long.divideUnsigned(-2L, 3L) ^ Long.remainderUnsigned(-2L, 3L))) throw new AssertionError("uDivRem");
        if (Math.abs(Ops.dRem(7.5, 2.0) - 1.5) > 1e-9) throw new AssertionError("dRem");
        if (Math.abs(Ops.fRem(7.5f, 2.0f) - 1.5f) > 1e-5f) throw new AssertionError("fRem");
        if (Ops.cmpDoubleNaN(Double.NaN, 1.0) != 1) throw new AssertionError("cmpDoubleNaN(NaN,1)");
        if (Ops.cmpDoubleNaN(2.0, 1.0) != 0) throw new AssertionError("cmpDoubleNaN(2,1)");
        if (Ops.cmpDoubleNaN(1.0, 2.0) != 1) throw new AssertionError("cmpDoubleNaN(1,2)");
        if (Ops.cmpFloatEqNaN(Float.NaN, 1.0f) != 1) throw new AssertionError("cmpFloatEqNaN(NaN,1)");
        if (Ops.cmpFloatEqNaN(1.0f, 1.0f) != 1) throw new AssertionError("cmpFloatEqNaN(1,1)");
        if (Ops.cmpFloatEqNaN(1.0f, 2.0f) != 0) throw new AssertionError("cmpFloatEqNaN(1,2)");
        if (Ops.syncCheck(new Object()) != 42) throw new AssertionError("syncCheck");
        System.out.println("ADV_OK");
    }
}
"""
        methods_ir = [
            {
                "sig": "com/adv/Ops.arrLen([I)I",
                "owner": "com/adv/Ops", "name": "arrLen", "desc": "([I)I", "is_static": True, "expr_pool": [],
                "blocks": [{
                    "id": 0, "pc": "0x0", "is_catch": False,
                    "stmts": [{"op": "array_len", "id": 1, "arr": {"k": "sym", "n": "arg0"}}],
                    "exc_edges": [], "term": {"op": "return", "val": {"k": "ref", "id": 1, "t": "I"}},
                    "succs": [], "preds": [],
                }],
                "edge_moves": {}, "exc_edge_moves": {},
            },
            {
                "sig": "com/adv/Ops.iDivRem(II)I",
                "owner": "com/adv/Ops", "name": "iDivRem", "desc": "(II)I", "is_static": True, "expr_pool": [],
                "blocks": [{
                    "id": 0, "pc": "0x0", "is_catch": False, "stmts": [], "exc_edges": [],
                    "term": {"op": "return", "val": {
                        "k": "bin", "op": "add", "w": 32,
                        "a": {"k": "bin", "op": "imul", "w": 32, "a": {"k": "bin", "op": "idiv_q", "w": 32, "a": {"k": "sym", "n": "arg0"}, "b": {"k": "sym", "n": "arg1"}}, "b": {"k": "const", "v": 10}},
                        "b": {"k": "bin", "op": "idiv_r", "w": 32, "a": {"k": "sym", "n": "arg0"}, "b": {"k": "sym", "n": "arg1"}},
                    }},
                    "succs": [], "preds": [],
                }],
                "edge_moves": {}, "exc_edge_moves": {},
            },
            {
                "sig": "com/adv/Ops.uDivRem(JJ)J",
                "owner": "com/adv/Ops", "name": "uDivRem", "desc": "(JJ)J", "is_static": True, "expr_pool": [],
                "blocks": [{
                    "id": 0, "pc": "0x0", "is_catch": False, "stmts": [], "exc_edges": [],
                    "term": {"op": "return", "val": {
                        "k": "bin", "op": "xor", "w": 64,
                        "a": {"k": "bin", "op": "div_q", "w": 64, "a": {"k": "sym", "n": "arg0"}, "b": {"k": "sym", "n": "arg1"}},
                        "b": {"k": "bin", "op": "div_r", "w": 64, "a": {"k": "sym", "n": "arg0"}, "b": {"k": "sym", "n": "arg1"}},
                    }},
                    "succs": [], "preds": [],
                }],
                "edge_moves": {}, "exc_edge_moves": {},
            },
            {
                "sig": "com/adv/Ops.dRem(DD)D",
                "owner": "com/adv/Ops", "name": "dRem", "desc": "(DD)D", "is_static": True, "expr_pool": [],
                "blocks": [{
                    "id": 0, "pc": "0x0", "is_catch": False, "stmts": [], "exc_edges": [],
                    "term": {"op": "return", "val": {"k": "bin", "op": "drem", "w": 64, "a": {"k": "sym", "n": "arg0"}, "b": {"k": "sym", "n": "arg1"}}},
                    "succs": [], "preds": [],
                }],
                "edge_moves": {}, "exc_edge_moves": {},
            },
            {
                "sig": "com/adv/Ops.fRem(FF)F",
                "owner": "com/adv/Ops", "name": "fRem", "desc": "(FF)F", "is_static": True, "expr_pool": [],
                "blocks": [{
                    "id": 0, "pc": "0x0", "is_catch": False, "stmts": [], "exc_edges": [],
                    "term": {"op": "return", "val": {"k": "bin", "op": "frem", "w": 32, "a": {"k": "sym", "n": "arg0"}, "b": {"k": "sym", "n": "arg1"}}},
                    "succs": [], "preds": [],
                }],
                "edge_moves": {}, "exc_edge_moves": {},
            },
            {
                "sig": "com/adv/Ops.cmpDoubleNaN(DD)I",
                "owner": "com/adv/Ops", "name": "cmpDoubleNaN", "desc": "(DD)I", "is_static": True, "expr_pool": [],
                "blocks": [
                    {
                        "id": 0, "pc": "0x0", "is_catch": False, "stmts": [], "exc_edges": [],
                        "term": {"op": "branch", "cond": {"k": "flag", "cc": "b", "op": "ucomisd", "w": 64, "l": {"k": "sym", "n": "arg0"}, "r": {"k": "sym", "n": "arg1"}}, "true": 1, "false": 2},
                        "succs": [["true", 1], ["false", 2]], "preds": [],
                    },
                    {"id": 1, "pc": "0x1", "is_catch": False, "stmts": [], "exc_edges": [], "term": {"op": "return", "val": {"k": "const", "v": 1}}, "succs": [], "preds": [0]},
                    {"id": 2, "pc": "0x2", "is_catch": False, "stmts": [], "exc_edges": [], "term": {"op": "return", "val": {"k": "const", "v": 0}}, "succs": [], "preds": [0]},
                ],
                "edge_moves": {}, "exc_edge_moves": {},
            },
            {
                "sig": "com/adv/Ops.cmpFloatEqNaN(FF)I",
                "owner": "com/adv/Ops", "name": "cmpFloatEqNaN", "desc": "(FF)I", "is_static": True, "expr_pool": [],
                "blocks": [
                    {
                        "id": 0, "pc": "0x0", "is_catch": False, "stmts": [], "exc_edges": [],
                        "term": {"op": "branch", "cond": {"k": "flag", "cc": "e", "op": "ucomiss", "w": 32, "l": {"k": "sym", "n": "arg0"}, "r": {"k": "sym", "n": "arg1"}}, "true": 1, "false": 2},
                        "succs": [["true", 1], ["false", 2]], "preds": [],
                    },
                    {"id": 1, "pc": "0x1", "is_catch": False, "stmts": [], "exc_edges": [], "term": {"op": "return", "val": {"k": "const", "v": 1}}, "succs": [], "preds": [0]},
                    {"id": 2, "pc": "0x2", "is_catch": False, "stmts": [], "exc_edges": [], "term": {"op": "return", "val": {"k": "const", "v": 0}}, "succs": [], "preds": [0]},
                ],
                "edge_moves": {}, "exc_edge_moves": {},
            },
            {
                "sig": "com/adv/Ops.syncCheck(Ljava/lang/Object;)I",
                "owner": "com/adv/Ops", "name": "syncCheck", "desc": "(Ljava/lang/Object;)I", "is_static": True, "expr_pool": [],
                "blocks": [{
                    "id": 0, "pc": "0x0", "is_catch": False,
                    "stmts": [
                        {"op": "monitor_enter", "id": 1, "obj": {"k": "sym", "n": "arg0"}},
                        {"op": "monitor_exit", "id": 2, "obj": {"k": "sym", "n": "arg0"}},
                    ],
                    "exc_edges": [], "term": {"op": "return", "val": {"k": "const", "v": 42}},
                    "succs": [], "preds": [],
                }],
                "edge_moves": {}, "exc_edge_moves": {},
            },
        ]

        jar_bytes = _build_class_jar({
            "x/obf/loader/CustomLoader.java": loader_src,
            "com/adv/Ops.java": target_src,
        })
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            src_jar = tdir / "src.jar"
            out_jar = tdir / "out.jar"
            bundle = tdir / "bundle.jsonl"
            src_jar.write_bytes(jar_bytes)

            lift_res = lift_ir_bundle(methods_ir, mem=StaticMemory.empty(), out_bundle_path=bundle)
            arr_len_rec = next(r for r in lift_res["records"] if r["name"] == "arrLen")
            self.assertFalse(any(i.get("opcode") == "CHECKCAST" for i in arr_len_rec["insns"]))

            pr = patch_jar_with_bundle(
                src_jar, bundle, out_jar,
                strip_prefix="x/obf/",
                loader_class="x/obf/loader/CustomLoader",
            )
            self.assertTrue(pr.succeeded, msg=pr.stdout + pr.stderr)
            ok, vout = verify_jar_bytecode(out_jar)
            self.assertTrue(ok, msg=vout)

            drv = tdir / "Driver.java"
            drv.write_text(driver_src, encoding="utf-8")
            c_drv = subprocess.run(["javac", "-encoding", "UTF-8", "-cp", str(out_jar), "-d", str(tdir), str(drv)], capture_output=True, text=True)
            self.assertEqual(c_drv.returncode, 0, msg=c_drv.stderr + c_drv.stdout)
            r_drv = subprocess.run(["java", "-Xverify:all", "-cp", f"{out_jar};{tdir}", "Driver"], capture_output=True, text=True)
            self.assertEqual(r_drv.returncode, 0, msg=r_drv.stderr + r_drv.stdout)
            self.assertIn("ADV_OK", r_drv.stdout)

    def test_mini_jvm_custom_map_keys_and_object_clone(self) -> None:
        src = r"""
package t;
import java.util.HashMap;
import java.util.concurrent.ConcurrentHashMap;

public class MapKeyTest {
    static final class Key implements Cloneable {
        final long v;
        Key(long v) { this.v = v; }
        @Override public int hashCode() { return (int)(v ^ (v >>> 32)); }
        @Override public boolean equals(Object o) {
            return (o instanceof Key) && ((Key) o).v == this.v;
        }
        public Key dup() throws CloneNotSupportedException {
            return (Key) super.clone();
        }
    }
    public static int check() throws Exception {
        Key k1 = new Key(0x123456789ABCDEF0L);
        Key k2 = new Key(0x123456789ABCDEF0L);
        Key k3 = new Key(42L);
        Key kc = k1.dup();
        ConcurrentHashMap<Key, String> chm = new ConcurrentHashMap<>();
        chm.put(k1, "hit");
        if (!"hit".equals(chm.get(k2))) return 1;
        if (!"hit".equals(chm.get(kc))) return 2;
        if (chm.get(k3) != null) return 3;
        chm.put(k2, "updated");
        if (!"updated".equals(chm.get(k1))) return 4;
        if (chm.containsKey(k3)) return 5;
        if (!chm.containsKey(k2)) return 6;
        HashMap<Key, Integer> hm = new HashMap<>();
        hm.put(k1, 10);
        if (hm.get(k2) != 10) return 7;
        hm.putIfAbsent(k2, 99);
        if (hm.get(k1) != 10) return 8;
        if (hm.remove(k2) != 10) return 9;
        if (hm.get(k1) != null) return 10;
        return 0;
    }
}
"""
        jar_bytes = _build_class_jar({"t/MapKeyTest.java": src})
        with MiniJvm.from_jar_bytes(jar_bytes) as vm:
            self.assertEqual(int(vm.call("t/MapKeyTest", "check", "()I", [])), 0)

    def test_patch_fnv_caches_rex_4c_and_48(self) -> None:
        ib = 0x180000000
        vmp_rva = 0x1000
        data_rva = 0x2000
        img = bytearray(0x4000)

        exp1, salt1 = 0x1122334455667788, 0xA55A5AA5C33C3CC3
        off1 = vmp_rva + 0x10
        disp1 = (data_rva + 0x10) - (off1 + 17)
        img[off1 : off1 + 33] = (
            b"\x49\xB8" + struct.pack("<Q", exp1)
            + b"\x48\x8B\x05" + struct.pack("<i", disp1)
            + b"\x48\xB9" + struct.pack("<Q", salt1)
            + b"\x4C\x31\xC1"
            + b"\x48\x39\xC8"
        )

        exp2, salt2 = 0x8877665544332211, 0x0F0E0D0C0B0A0908
        off2 = vmp_rva + 0x80
        disp2 = (data_rva + 0x18) - (off2 + 17)
        img[off2 : off2 + 33] = (
            b"\x49\xB8" + struct.pack("<Q", exp2)
            + b"\x48\x8B\x05" + struct.pack("<i", disp2)
            + b"\x48\xB9" + struct.pack("<Q", salt2)
            + b"\x48\x31\xC1"
            + b"\x48\x39\xC8"
        )

        emu = UnicornCpuBackend().create_emulator(X86_64ArchSpec())
        emu.memory.map(ib, len(img), MemProt.RW, label="fnv_img")
        emu.memory.write(ib, bytes(img))
        patched = _patch_fnv_caches(emu, bytes(img), ib, (ib + vmp_rva, ib + vmp_rva + 0x200))
        self.assertEqual(patched, 2)
        self.assertEqual(emu.memory.read_u64(ib + data_rva + 0x10), exp1 ^ salt1)
        self.assertEqual(emu.memory.read_u64(ib + data_rva + 0x18), exp2 ^ salt2)

    def test_chacha20_stream_rfc8439_vector(self) -> None:
        sigma = struct.unpack("<4I", b"expand 32-byte k")
        key = struct.unpack("<8I", bytes(range(32)))
        nonce = struct.unpack("<3I", bytes.fromhex("000000090000004a00000000"))
        out = _chacha20_stream(sigma, key, nonce, 1, 64)
        self.assertEqual(
            out[:16],
            bytes.fromhex("10f1e7e4d13b5915500fdd1fa32071c4"),
        )

    def test_scan_cmpxchg64_excludes_32bit_vtbl_state(self) -> None:
        ib = 0x180000000
        vmp_rva = 0x1000
        data_rva = 0x2000
        img = bytearray(0x3000)

        # 64-bit lock cmpxchg qword ptr [rip+disp], rbx -> slot data_rva + 0x40
        p64 = vmp_rva + 0x20
        d64 = (data_rva + 0x40) - (p64 + 9)
        img[p64 : p64 + 9] = b"\xF0\x48\x0F\xB1\x1D" + struct.pack("<i", d64)

        # 64-bit with REX.R (r10): 4C 0F B1 15 -> slot data_rva + 0x48
        p64r = vmp_rva + 0x40
        d64r = (data_rva + 0x48) - (p64r + 9)
        img[p64r : p64r + 9] = b"\xF0\x4C\x0F\xB1\x15" + struct.pack("<i", d64r)

        # 32-bit lock cmpxchg dword ptr [rip+disp], ecx (sekai_vtbl_state) -> slot data_rva + 0x10
        p32 = vmp_rva + 0x60
        d32 = (data_rva + 0x10) - (p32 + 8)
        img[p32 : p32 + 8] = b"\xF0\x0F\xB1\x0D" + struct.pack("<i", d32)

        slots = _scan_cmpxchg64_data_slots(
            bytes(img), ib, (ib + vmp_rva, ib + vmp_rva + 0x100), ib + data_rva, 0x100
        )
        self.assertEqual(slots, {ib + data_rva + 0x40, ib + data_rva + 0x48})

    def test_vm_devirt_lock_xadd_skips_decoy_and_spinloop(self) -> None:
        from types import SimpleNamespace

        ib = 0x180000000
        vmp_rva = 0x1000
        exec_va = ib + vmp_rva + 0x800
        stub_rva = vmp_rva + 0x100
        stub_va = ib + stub_rva
        img = bytearray(0x2000)

        # Preceding decoy: CC 9C (should NOT be chosen as stub start)
        img[stub_rva - 0x20 : stub_rva - 0x1E] = b"\xCC\x9C"

        # Assemble minimal valid stub starting at lock xadd dword ptr [rip+0], eax
        code = bytearray()
        code += b"\xF0\x0F\xC1\x05" + struct.pack("<i", 0x400)  # lock xadd [rip+0x400], eax
        # Spinloop internal back-edge jmp (must NOT prematurely terminate scan)
        code += b"\xEB\x00"  # jmp $+2 (self-skip)
        # Store 16 GPRs (including rsp at 0x20)
        gpr_regs = [
            (0x00, b"\x48\x89\x42\x00"),  # rax
            (0x08, b"\x48\x89\x5A\x08"),  # rbx
            (0x10, b"\x48\x89\x4A\x10"),  # rcx
            (0x18, b"\x48\x89\x52\x18"),  # rdx
            (0x20, b"\x48\x89\x62\x20"),  # rsp
            (0x28, b"\x48\x89\x6A\x28"),  # rbp
            (0x30, b"\x48\x89\x72\x30"),  # rsi
            (0x38, b"\x48\x89\x7A\x38"),  # rdi
            (0x40, b"\x4C\x89\x42\x40"),  # r8
            (0x48, b"\x4C\x89\x4A\x48"),  # r9
            (0x50, b"\x4C\x89\x52\x50"),  # r10
            (0x58, b"\x4C\x89\x5A\x58"),  # r11
            (0x60, b"\x4C\x89\x62\x60"),  # r12
            (0x68, b"\x4C\x89\x6A\x68"),  # r13
            (0x70, b"\x4C\x89\x72\x70"),  # r14
            (0x78, b"\x4C\x89\x7A\x78"),  # r15
        ]
        for _, enc in gpr_regs:
            code += enc
        # Store 16 XMMs at [rdx + 0x80 + i*16]
        for xi in range(16):
            off = 0x80 + xi * 16
            rex = b"\x44" if xi >= 8 else b""
            modrm = 0x82 | ((xi & 7) << 3)
            code += rex + b"\x0F\x11" + bytes([modrm]) + struct.pack("<i", off)
        code += b"\x49\x89\xD4"  # mov r12, rdx
        cur_va = stub_va + len(code)
        code += b"\xE9" + struct.pack("<i", exec_va - (cur_va + 5))  # jmp executor
        img[stub_rva : stub_rva + len(code)] = code

        fake_exec = SimpleNamespace(
            base_va=exec_va,
            u8_mul=1,
            u8_add=0,
            u16_va=0,
            u32_va=0,
            u64_va=0,
            disp_va=exec_va + 0x40,
            disp_hi=exec_va + 0x100,
            tbl_va=ib + 0x100,
            key_va=0,
            rol_c=0,
            sub_c=0,
            ror_c=0,
            mul_c=1,
            xor_c=0,
            runtime_locked=False,
        )
        # Fill dummy handler table with NOP/ret stubs inside image
        lay = SekaiImageLayout(
            image_base=ib,
            vm_bases=(exec_va,),
            vm_region_bases=(exec_va,),
            stub_scan_range=(vmp_rva, vmp_rva + 0x500),
            uvt_trampoline_range=(ib + vmp_rva, ib + 0x2000),
        )
        specs = extract_vm_specs(bytes(img), [], layout=lay, executors=[fake_exec])
        self.assertIn(0, specs)
        self.assertEqual(len(specs[0].gpr_map), 16)
        self.assertEqual(len(specs[0].xmm_map), 16)
        self.assertEqual(specs[0].rsp_off, 0x20)

    def test_bsm_any_encoding_and_zero_arg_indy_extraction(self) -> None:
        from unittest.mock import patch

        from prismdeobf.sekai.expr import Handle as ExprHandle

        self.assertEqual(_encode_bsm_any(BoxVal("I", Const(42), -1)), {"t": "I", "v": 42})
        self.assertEqual(_encode_bsm_any(ClassLit("I")), {"t": "T", "v": "I"})
        self.assertEqual(_encode_bsm_any(ExprHandle("class", "java/lang/String")), {"t": "T", "v": "java/lang/String"})
        self.assertEqual(_encode_bsm_arg("Ljava/lang/Class;", ClassLit("J")), {"t": "T", "v": "J"})
        self.assertEqual(_encode_bsm_arg("Ljava/lang/Object;", StrLit("hi")), {"t": "S", "v": "hi"})
        self.assertEqual(
            _encode_bsm_arg("Ljava/lang/Object;", MethodTypeVal("()V")),
            {"t": "MT", "v": "()V"},
        )
        self.assertEqual(
            _encode_bsm_arg("Ljava/lang/Object;", MethodHandleVal(6, "A", "b", "()V")),
            {"t": "MH", "tag": 6, "owner": "A", "name": "b", "desc": "()V"},
        )

        # Synthetic image with a 64-bit lock cmpxchg thunk targeting slot data_rva+0x80
        ib = 0x180000000
        data_rva = 0x2000
        slot_va = ib + data_rva + 0x80
        thunk_va = ib + 0x1050
        img = bytearray(0x3000)
        d64 = slot_va - (thunk_va + 9)
        img[0x1050 : 0x1059] = b"\xF0\x48\x0F\xB1\x1D" + struct.pack("<i", d64)

        def _put_cstr(rva: int, s: str) -> int:
            raw = s.encode("utf-8") + b"\x00"
            img[rva : rva + len(raw)] = raw
            return ib + rva

        s_bsm_cls = _put_cstr(0x1100, "p/Bsm")
        s_bsm_nm = _put_cstr(0x1120, "boot")
        s_bsm_desc = _put_cstr(0x1140, "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;[Ljava/lang/Object;)Ljava/lang/invoke/CallSite;")
        s_lk_cls = _put_cstr(0x1200, "java/lang/invoke/MethodHandles$Lookup")
        s_fs = _put_cstr(0x1240, "findStatic")
        s_fs_desc = _put_cstr(0x1260, "(Ljava/lang/Class;Ljava/lang/String;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/MethodHandle;")
        s_mt_cls = _put_cstr(0x1300, "java/lang/invoke/MethodType")
        s_mt_nm = _put_cstr(0x1330, "fromMethodDescriptorString")
        s_mt_desc = _put_cstr(0x1360, "(Ljava/lang/String;Ljava/lang/ClassLoader;)Ljava/lang/invoke/MethodType;")
        s_mh_cls = _put_cstr(0x1400, "java/lang/invoke/MethodHandle")
        s_iwa = _put_cstr(0x1430, "invokeWithArguments")
        s_iwa_desc = _put_cstr(0x1450, "([Ljava/lang/Object;)Ljava/lang/Object;")
        s_obj_cls = _put_cstr(0x1490, "java/lang/Object")
        s_cs_cls = _put_cstr(0x14B0, "java/lang/invoke/CallSite")
        s_gt = _put_cstr(0x14D0, "getTarget")
        s_gt_desc = _put_cstr(0x14E0, "()Ljava/lang/invoke/MethodHandle;")
        s_int_cls = _put_cstr(0x1500, "java/lang/Integer")
        s_vof = _put_cstr(0x1520, "valueOf")
        s_vof_desc = _put_cstr(0x1530, "(I)Ljava/lang/Integer;")
        s_type_nm = _put_cstr(0x1550, "TYPE")
        s_cls_desc = _put_cstr(0x1560, "Ljava/lang/Class;")
        s_indy_nm = _put_cstr(0x1580, "zero")
        s_indy_desc = _put_cstr(0x1590, "()Ljava/lang/Object;")

        from prismdeobf.runtime import jni_function_names
        jnames = jni_function_names()
        jstub = 0xCA00004000
        def jva(name: str) -> int:
            return jstub + jnames.index(name) * 16

        # Build synthetic VM instruction stream by PC
        def push_const(v: int) -> VmInsn:
            return VmInsn(0, 0, 0, 0, 0, "PUSH_IMM64", (v,))
        def pop_reg(r: str) -> VmInsn:
            return VmInsn(0, 0, 0, 0, 0, "POP_REG64", (r,))
        def call_jni(name: str) -> list[VmInsn]:
            return [push_const(jva(name)), VmInsn(0, 0, 0, 0, 0, "VM_CALL_STACK")]
        def mov_rcx_env() -> list[VmInsn]:
            return [VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rdi",)), pop_reg("rcx")]
        def set_r(reg: str, val: int) -> list[VmInsn]:
            return [push_const(val), pop_reg(reg)]
        def mv_r(dst: str, src: str) -> list[VmInsn]:
            return [VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", (src,)), pop_reg(dst)]
        def save_rax(reg: str) -> list[VmInsn]:
            return mv_r(reg, "rax")

        # pc=0x10000: branch on global_slot == 0 -> init (0x20000), else use (0x30000)
        b_entry = [
            *mv_r("rdi", "rcx"),
            push_const(slot_va),
            VmInsn(0, 0, 0, 0, 0, "LOAD64"),
            push_const(0),
            VmInsn(0, 0, 0, 0, 0, "ALU_BIN", (0, 0, "cmp rax, rdx")),
            VmInsn(0, 0, 0, 0, 0, "JCC", ("e", 0x20000, 0), targets=((0x30000, 0), (0x20000, 0))),
        ]
        # pc=0x20000: indirect BSM init via MethodHandle.invokeWithArguments + BoxVal + ClassLit + VM_EXEC_THUNK(cmpxchg)
        b_init = [
            # r12 = FindClass("p/Bsm")
            *mov_rcx_env(), *set_r("rdx", s_bsm_cls), *call_jni("FindClass"), *save_rax("r12"),
            # r13 = FindClass("java/lang/invoke/MethodHandles$Lookup")
            *mov_rcx_env(), *set_r("rdx", s_lk_cls), *call_jni("FindClass"), *save_rax("r13"),
            # r14 = GetMethodID(r13, "findStatic", ...)
            *mov_rcx_env(), *mv_r("rdx", "r13"), *set_r("r8", s_fs), *set_r("r9", s_fs_desc), *call_jni("GetMethodID"), *save_rax("r14"),
            # r15 = FindClass("java/lang/invoke/MethodType")
            *mov_rcx_env(), *set_r("rdx", s_mt_cls), *call_jni("FindClass"), *save_rax("r15"),
            # rsi = GetStaticMethodID(r15, "fromMethodDescriptorString", ...)
            *mov_rcx_env(), *mv_r("rdx", "r15"), *set_r("r8", s_mt_nm), *set_r("r9", s_mt_desc), *call_jni("GetStaticMethodID"), *save_rax("rsi"),
            # rbx = NewStringUTF(s_bsm_desc)
            *mov_rcx_env(), *set_r("rdx", s_bsm_desc), *call_jni("NewStringUTF"), *save_rax("rbx"),
            # Store bsm MethodType in [rsp+0x10]
            *mov_rcx_env(), *mv_r("rdx", "r15"), *mv_r("r8", "rsi"), *mv_r("r9", "rbx"),
            *call_jni("CallStaticObjectMethod"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x10), VmInsn(0, 0, 0, 0, 0, "ADD64"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rax",)), VmInsn(0, 0, 0, 0, 0, "STORE64"),
            # Store indy MethodType in [rsp+0x18]
            *mov_rcx_env(), *set_r("rdx", s_indy_desc), *call_jni("NewStringUTF"), *save_rax("rbx"),
            *mov_rcx_env(), *mv_r("rdx", "r15"), *mv_r("r8", "rsi"), *mv_r("r9", "rbx"),
            *call_jni("CallStaticObjectMethod"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x18), VmInsn(0, 0, 0, 0, 0, "ADD64"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rax",)), VmInsn(0, 0, 0, 0, 0, "STORE64"),
            # Store bsmName "boot" in [rsp+0x20]
            *mov_rcx_env(), *set_r("rdx", s_bsm_nm), *call_jni("NewStringUTF"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x20), VmInsn(0, 0, 0, 0, 0, "ADD64"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rax",)), VmInsn(0, 0, 0, 0, 0, "STORE64"),
            # Store bsm_mh = CallObjectMethod(lk, findStatic, bsmCls, "boot", bsmMt) in [rsp+0x28]
            # Use jva("CallObjectMethodA") with jvalue array on stack at rsp+0x40
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x40), VmInsn(0, 0, 0, 0, 0, "ADD64"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("r12",)), VmInsn(0, 0, 0, 0, 0, "STORE64"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x48), VmInsn(0, 0, 0, 0, 0, "ADD64"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x20), VmInsn(0, 0, 0, 0, 0, "ADD64"), VmInsn(0, 0, 0, 0, 0, "LOAD64"), VmInsn(0, 0, 0, 0, 0, "STORE64"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x50), VmInsn(0, 0, 0, 0, 0, "ADD64"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x10), VmInsn(0, 0, 0, 0, 0, "ADD64"), VmInsn(0, 0, 0, 0, 0, "LOAD64"), VmInsn(0, 0, 0, 0, 0, "STORE64"),
            *mov_rcx_env(), *set_r("rdx", 0), *mv_r("r8", "r14"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x40), VmInsn(0, 0, 0, 0, 0, "ADD64"), pop_reg("r9"),
            *call_jni("CallObjectMethodA"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x28), VmInsn(0, 0, 0, 0, 0, "ADD64"),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rax",)), VmInsn(0, 0, 0, 0, 0, "STORE64"),
            # Build bsm_arr = Object[5]: [lk, "zero", indyMt, Integer.valueOf(7), Integer.TYPE]
            *mov_rcx_env(), *set_r("rdx", s_obj_cls), *call_jni("FindClass"), *save_rax("r13"),
            *mov_rcx_env(), *set_r("rdx", 5), *mv_r("r8", "r13"), *call_jni("NewObjectArray"), *save_rax("r13"),
            # [1] = "zero"
            *mov_rcx_env(), *set_r("rdx", s_indy_nm), *call_jni("NewStringUTF"), *save_rax("rbx"),
            *mov_rcx_env(), *mv_r("rdx", "r13"), *set_r("r8", 1), *mv_r("r9", "rbx"), *call_jni("SetObjectArrayElement"),
            # [2] = indyMt
            *mov_rcx_env(), *mv_r("rdx", "r13"), *set_r("r8", 2),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x18), VmInsn(0, 0, 0, 0, 0, "ADD64"), VmInsn(0, 0, 0, 0, 0, "LOAD64"), pop_reg("r9"),
            *call_jni("SetObjectArrayElement"),
            # [3] = Integer.valueOf(7)
            *mov_rcx_env(), *set_r("rdx", s_int_cls), *call_jni("FindClass"), *save_rax("r14"),
            *mov_rcx_env(), *mv_r("rdx", "r14"), *set_r("r8", s_vof), *set_r("r9", s_vof_desc), *call_jni("GetStaticMethodID"), *save_rax("r15"),
            *mov_rcx_env(), *mv_r("rdx", "r14"), *mv_r("r8", "r15"), *set_r("r9", 7), *call_jni("CallStaticObjectMethod"), *save_rax("rbx"),
            *mov_rcx_env(), *mv_r("rdx", "r13"), *set_r("r8", 3), *mv_r("r9", "rbx"), *call_jni("SetObjectArrayElement"),
            # [4] = Integer.TYPE
            *mov_rcx_env(), *mv_r("rdx", "r14"), *set_r("r8", s_type_nm), *set_r("r9", s_cls_desc), *call_jni("GetStaticFieldID"), *save_rax("r15"),
            *mov_rcx_env(), *mv_r("rdx", "r14"), *mv_r("r8", "r15"), *call_jni("GetStaticObjectField"), *save_rax("rbx"),
            *mov_rcx_env(), *mv_r("rdx", "r13"), *set_r("r8", 4), *mv_r("r9", "rbx"), *call_jni("SetObjectArrayElement"),
            # Call bsm_mh.invokeWithArguments(bsm_arr)
            *mov_rcx_env(), *set_r("rdx", s_mh_cls), *call_jni("FindClass"), *save_rax("r14"),
            *mov_rcx_env(), *mv_r("rdx", "r14"), *set_r("r8", s_iwa), *set_r("r9", s_iwa_desc), *call_jni("GetMethodID"), *save_rax("r15"),
            *mov_rcx_env(),
            VmInsn(0, 0, 0, 0, 0, "PUSH_REG64", ("rsp",)), push_const(0x28), VmInsn(0, 0, 0, 0, 0, "ADD64"), VmInsn(0, 0, 0, 0, 0, "LOAD64"), pop_reg("rdx"),
            *mv_r("r8", "r15"), *mv_r("r9", "r13"), *call_jni("CallObjectMethod"), *save_rax("rbx"),
            VmInsn(0, 0, 0, 0, 0, "VM_EXEC_THUNK", (thunk_va,)),
            VmInsn(0, 0, 0, 0, 0, "VM_RET_IMM16", (0,)),
        ]
        # pc=0x30000: use CallSiteHandle -> getTarget -> invokeWithArguments(NULL) for 0-arg ()Ljava/lang/Object;
        b_use = [
            *mov_rcx_env(), *set_r("rdx", s_cs_cls), *call_jni("FindClass"), *save_rax("r12"),
            *mov_rcx_env(), *mv_r("rdx", "r12"), *set_r("r8", s_gt), *set_r("r9", s_gt_desc), *call_jni("GetMethodID"), *save_rax("r13"),
            *mov_rcx_env(),
            push_const(slot_va), VmInsn(0, 0, 0, 0, 0, "LOAD64"), pop_reg("rdx"),
            *mv_r("r8", "r13"), *call_jni("CallObjectMethod"), *save_rax("r14"),
            *mov_rcx_env(), *set_r("rdx", s_mh_cls), *call_jni("FindClass"), *save_rax("r12"),
            *mov_rcx_env(), *mv_r("rdx", "r12"), *set_r("r8", s_iwa), *set_r("r9", s_iwa_desc), *call_jni("GetMethodID"), *save_rax("r15"),
            *mov_rcx_env(), *mv_r("rdx", "r14"), *mv_r("r8", "r15"), *set_r("r9", 0), *call_jni("CallObjectMethod"),
            VmInsn(0, 0, 0, 0, 0, "VM_RET_IMM16", (0,)),
        ]

        pc_streams = {0x10000: b_entry, 0x20000: b_init, 0x30000: b_use}
        ins_map: dict[int, VmInsn] = {}
        for base_pc, lst in pc_streams.items():
            for idx_i, ins in enumerate(lst):
                cur_pc = base_pc + idx_i
                ins_map[cur_pc] = VmInsn(
                    cur_pc,
                    cur_pc + 1,
                    ins.r14_in,
                    ins.r14_out,
                    ins.op,
                    ins.kind,
                    ins.args,
                    ins.text,
                    ins.targets,
                )

        lay = SekaiImageLayout(
            image_base=ib,
            data_base=ib + data_rva,
            data_size=0x1000,
            jni_stub_base=jstub,
            const_ro_ranges=((ib + 0x1100, ib + 0x1700),),
            uvt_trampoline_range=(ib + 0x1000, ib + 0x1800),
            callsite_slot_range=(ib + data_rva, ib + data_rva + 0x100),
        )
        mem = StaticMemory(dump=bytes(img), post_data=bytes(img[data_rva : data_rva + 0x1000]), layout=lay)
        vm = VmSpec(0, ib + 0x1000, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, {}, {}, 0, 0, image_base=ib, runtime_locked=False)
        cs = __import__("capstone").Cs(__import__("capstone").CS_ARCH_X86, __import__("capstone").CS_MODE_64)
        binding = {
            "owner": "p/Test",
            "name": "fn",
            "desc": "()Ljava/lang/Object;",
            "is_static": True,
            "kind": "biz",
            "vm_index": 0,
            "r13_init": hex(0x10000),
            "r14_init": "0x0",
            "entry_va": hex(ib + 0x1000),
        }
        with patch("prismdeobf.sekai.stage3_ir.vm_ir.decode_one_insn", side_effect=lambda _d, _v, pc, _r: ins_map[pc]):
            ir = extract_method_ir(mem, cs, vm, binding)
        self.assertEqual(ir["indy_count"], 1, msg=str(ir["errors"]))
        self.assertEqual(ir["unresolved_bsm_args"], 0)
        indy = next(s for b in ir["blocks"] for s in b["stmts"] if s.get("op") == "invokedynamic")
        self.assertEqual(indy["bsmOwner"], "p/Bsm")
        self.assertEqual(indy["bsmName"], "boot")
        self.assertEqual(indy["name"], "zero")
        self.assertEqual(indy["desc"], "()Ljava/lang/Object;")
        self.assertEqual(indy["args"], [])
        self.assertEqual(indy["bsmArgs"], [{"t": "I", "v": 7}, {"t": "T", "v": "I"}])

    def test_lifter_ignores_cmpxchg_and_global_store(self) -> None:
        ir = [{
            "sig": "p/Noop.run()V",
            "owner": "p/Noop",
            "name": "run",
            "desc": "()V",
            "is_static": True,
            "expr_pool": [],
            "blocks": [{
                "id": 0,
                "pc": "0x0",
                "is_catch": False,
                "stmts": [
                    {"op": "cmpxchg_store", "id": 1, "slot": "0x1805cb418", "val": {"k": "const", "v": 0}},
                    {"op": "global_store", "id": 2, "slot": "0x1805cb420", "val": {"k": "const", "v": 1}},
                ],
                "exc_edges": [],
                "term": {"op": "return"},
                "succs": [],
                "preds": [],
            }],
            "edge_moves": {},
            "exc_edge_moves": {},
        }]
        res = lift_ir_bundle(ir, mem=StaticMemory.empty())
        self.assertEqual(res["method_count"], 1)
        self.assertEqual(res["conflicts"], {})
        self.assertEqual(res["records"][0]["insns"][-1], {"op": "INSN", "opcode": "RETURN"})

    def test_strip_ref_high_mask_and_zext32_ref_no_box_checkcast(self) -> None:
        from prismdeobf.sekai.stage3_ir.model import ValRef, strip_ref_high_mask

        s_ref = ValRef(1, "Ljava/lang/String;")
        caught = Sym("caught_exc")
        arg_ref = Sym("arg0")
        ref_args = {"arg0"}
        for obj in (s_ref, caught, arg_ref):
            self.assertEqual(strip_ref_high_mask(mk_bin("and", obj, Const(0xFFFFFFFF00000000), 64), ref_args), Const(0))
            self.assertEqual(strip_ref_high_mask(mk_bin("shr", obj, Const(32), 64), ref_args), Const(0))
            self.assertEqual(strip_ref_high_mask(mk_bin("sar", obj, Const(32), 64), ref_args), Const(0))
            self.assertEqual(strip_ref_high_mask(mk_un("zext32", obj, 64), ref_args), obj)

        # 非引用 long 的右移与掩码不应被错误归约
        num = Sym("arg1")
        self.assertNotEqual(strip_ref_high_mask(mk_bin("shr", num, Const(32), 64), ref_args), Const(0))
        self.assertNotEqual(strip_ref_high_mask(mk_bin("and", num, Const(0xFFFFFFFF00000000), 64), ref_args), Const(0))

        ir = [{
            "sig": "p/MaskRef.run(Ljava/lang/String;)J",
            "owner": "p/MaskRef",
            "name": "run",
            "desc": "(Ljava/lang/String;)J",
            "is_static": True,
            "expr_pool": [],
            "blocks": [
                {
                    "id": 0,
                    "pc": "0x0",
                    "is_catch": False,
                    "stmts": [
                        {"op": "invoke_static", "id": 1, "owner": "p/Sink", "name": "str", "desc": "()Ljava/lang/String;", "args": []},
                        {"op": "invoke_static", "id": 2, "owner": "p/Sink", "name": "obj", "desc": "(Ljava/lang/Object;)V", "args": [
                            {"k": "un", "op": "zext32", "w": 64, "a": {"k": "ref", "id": 1, "t": "Ljava/lang/String;"}},
                        ]},
                    ],
                    "exc_edges": [{"stmt_idx": 0, "handler": 1, "catch_type": None}],
                    "term": {"op": "return", "val": {"k": "bin", "op": "shr", "w": 64, "a": {"k": "ref", "id": 1, "t": "Ljava/lang/String;"}, "b": {"k": "const", "v": 32}}},
                    "succs": [],
                    "preds": [],
                },
                {
                    "id": 1,
                    "pc": "0x10",
                    "is_catch": True,
                    "stmts": [
                        {"op": "invoke_static", "id": 3, "owner": "p/Sink", "name": "obj", "desc": "(Ljava/lang/Object;)V", "args": [
                            {"k": "un", "op": "zext32", "w": 64, "a": {"k": "sym", "n": "caught_exc"}},
                        ]},
                    ],
                    "exc_edges": [],
                    "term": {"op": "return", "val": {"k": "const", "v": 0}},
                    "succs": [],
                    "preds": [],
                },
            ],
            "edge_moves": {},
            "exc_edge_moves": {},
        }]
        res = lift_ir_bundle(ir, mem=StaticMemory.empty())
        self.assertEqual(res["conflicts"], {})
        prim_boxes = {"java/lang/Long", "java/lang/Integer", "java/lang/Float", "java/lang/Double"}
        bad_cc = [
            ins for ins in res["records"][0]["insns"]
            if ins.get("op") == "TYPE" and ins.get("opcode") == "CHECKCAST" and ins.get("desc") in prim_boxes
        ]
        self.assertEqual(bad_cc, [])
        self.assertIn({"op": "INSN", "opcode": "LCONST_0"}, res["records"][0]["insns"])

    def test_dual_shadow_phi_new_init_and_prim_reuse(self) -> None:
        ir = [{
            "sig": "p/DualPhi.run(I)Ljava/lang/Object;",
            "owner": "p/DualPhi",
            "name": "run",
            "desc": "(I)Ljava/lang/Object;",
            "is_static": True,
            "expr_pool": [],
            "blocks": [
                {
                    "id": 0,
                    "pc": "0x0",
                    "is_catch": False,
                    "stmts": [],
                    "exc_edges": [],
                    "term": {"op": "branch", "cond": {"k": "sym", "n": "arg0"}, "true": 1, "false": 2},
                    "succs": [["true", 1], ["false", 2]],
                    "preds": [],
                },
                {
                    "id": 1,
                    "pc": "0x10",
                    "is_catch": False,
                    "stmts": [{"op": "new_obj", "id": 10, "cls": "java/lang/StringBuilder"}],
                    "exc_edges": [],
                    "term": {"op": "goto", "target": 3},
                    "succs": [["goto", 3]],
                    "preds": [0],
                },
                {
                    "id": 2,
                    "pc": "0x20",
                    "is_catch": False,
                    "stmts": [],
                    "exc_edges": [],
                    "term": {"op": "goto", "target": 3},
                    "succs": [["goto", 3]],
                    "preds": [0],
                },
                {
                    "id": 3,
                    "pc": "0x30",
                    "is_catch": False,
                    "stmts": [
                        {"op": "invoke_special", "id": 11, "owner": "java/lang/StringBuilder", "name": "<init>", "desc": "()V", "obj": {"k": "sym", "n": "phi_0x30_rax"}, "args": []},
                        {"op": "invoke_static", "id": 12, "owner": "p/Sink", "name": "takeInt", "desc": "(I)V", "args": [{"k": "sym", "n": "phi_0x30_rax"}]},
                    ],
                    "exc_edges": [],
                    "term": {"op": "return", "val": {"k": "sym", "n": "phi_0x30_rax"}},
                    "succs": [],
                    "preds": [1, 2],
                },
            ],
            "edge_moves": {
                "1->3": {"phi_0x30_rax": {"k": "newobj", "cls": "java/lang/StringBuilder", "id": 10}},
                "2->3": {"phi_0x30_rax": {"k": "const", "v": 42}},
            },
            "exc_edge_moves": {},
        }]
        res = lift_ir_bundle(ir, mem=StaticMemory.empty())
        self.assertEqual(res["conflicts"], {})
        self.assertEqual(res["unknown_syms"], {})
        insns = res["records"][0]["insns"]
        prim_boxes = {"java/lang/Long", "java/lang/Integer", "java/lang/Float", "java/lang/Double"}
        self.assertEqual(
            [i for i in insns if i.get("op") == "TYPE" and i.get("opcode") == "CHECKCAST" and i.get("desc") in prim_boxes],
            [],
        )
        ops = {(i.get("op"), i.get("opcode")) for i in insns}
        self.assertIn(("TYPE", "NEW"), ops)
        self.assertIn(("INSN", "DUP"), ops)
        self.assertIn(("METHOD", "INVOKESPECIAL"), ops)
        self.assertIn(("VAR", "ASTORE"), ops)

    def test_native_x64_and_mutator_ir_extract_and_lift(self) -> None:
        import capstone
        from prismdeobf.sekai.stage3_ir import extract_all_methods_ir, extract_native_method_ir

        ib = 0x180000000
        img = bytearray(0x4000)
        # 入口 jmp rel32 到 detour 0x1100
        struct.pack_into("<Bi", img, 0x1000, 0xE9, 0x1100 - 0x1005)
        body = bytearray()
        body += b"\x9C"  # pushfq
        body += assemble_x64("xor eax, eax", ib + 0x1100 + len(body))
        body += b"\x74\x05"  # je +5 跳过假 0xE8 诱饵
        body += b"\xE8\xDE\xAD\xBE\xEF"
        body += b"\x9D"  # popfq
        body += assemble_x64("movabs rax, 0x0102030405060708\nbswap rax\nlea rax, [rax + 0x10]\nret", ib + 0x1100 + len(body))
        img[0x1100:0x1100 + len(body)] = body

        lay = SekaiImageLayout(
            image_base=ib,
            data_base=ib + 0x2000,
            data_size=0x1000,
            const_ro_ranges=(),
            uvt_trampoline_range=(ib + 0x1000, ib + 0x2000),
            callsite_slot_range=(ib + 0x2000, ib + 0x2100),
        )
        mem = StaticMemory(dump=bytes(img), post_data=bytes(img[0x2000:0x3000]), layout=lay)
        cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
        binding = {
            "owner": "p/NativeMut",
            "name": "calc",
            "desc": "()J",
            "is_static": True,
            "kind": "biz",
            "mode": "native",
            "vm_index": -1,
            "entry_va": hex(ib + 0x1000),
        }
        ir_one = extract_native_method_ir(mem, cs, binding)
        self.assertEqual(ir_one["errors"], [])
        self.assertEqual(ir_one["mode"], "native")

        all_res = extract_all_methods_ir(mem, {}, [binding])
        self.assertEqual(all_res["summary"]["method_count"], 1)
        self.assertEqual(all_res["summary"]["native_skipped"], 0)

        lifted = lift_ir_bundle(all_res["methods"], mem=mem)
        self.assertEqual(lifted["conflicts"], {})
        self.assertEqual(lifted["unknown_syms"], {})
        insns = lifted["records"][0]["insns"]
        expected = 0x0807060504030201 + 0x10
        self.assertIn({"op": "LDC", "t": "J", "v": expected}, insns)
        self.assertEqual(insns[-1], {"op": "INSN", "opcode": "LRETURN"})

    def test_antivm_cpuid_clean_hypervisor_bits(self) -> None:
        emu = UnicornCpuBackend().create_emulator(X86_64ArchSpec())
        os_env = Win64PeOsEnv(probe_host_ntdll=False)
        code = assemble_x64(
            "mov eax, 1\ncpuid\nmov r8d, ecx\nmov eax, 0x40000000\ncpuid\nret",
            0x180001000,
        )
        os_env.initialize(emu, PeBinaryImage(build_xor_packed_pe64(code, xor_key=0x33).data))
        code_va = 0x180100000
        emu.memory.map(code_va, 0x2000, MemProt.RWX)
        emu.memory.write(code_va, code)
        stop = emu.call(code_va)
        self.assertEqual(stop.reason.name, "RETURNED")
        regs = emu.dump_regs()
        self.assertEqual(regs["r8"] & (1 << 31), 0)
        self.assertEqual(regs["rax"] & 0xFFFFFFFF, 0)
        self.assertEqual(regs["rbx"] & 0xFFFFFFFF, 0)
        self.assertEqual(regs["rcx"] & 0xFFFFFFFF, 0)
        self.assertEqual(regs["rdx"] & 0xFFFFFFFF, 0)

    def test_lzma2_raw_discovery_fast_reader_and_elf64_error(self) -> None:
        import lzma
        from unittest.mock import patch
        from prismdeobf.runtime.mini_jvm import JArr, JObj
        from prismdeobf.sekai.stage1_unpack.loader import (
            _find_lzma2_stream_class,
            _register_fast_lzma2_reader,
            extract_sekai_loader_artifacts,
        )

        payload = b"hello-sekai-lzma2!" * 8
        comp = lzma.compress(
            payload,
            format=lzma.FORMAT_RAW,
            filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 4096}],
        )
        first_byte = payload[0]
        jar_bytes = _build_class_jar({
            "pkg/loader/FakeLoader.java": (
                "package pkg.loader;"
                "import java.nio.ByteBuffer;"
                "public class FakeLoader {"
                "  public static native void seed(ByteBuffer bb);"
                "}"
            ),
            "pkg/LZMA2In.java": (
                "package pkg;"
                "import java.io.DataInputStream;"
                "import java.io.IOException;"
                "import java.io.InputStream;"
                "public class LZMA2In extends InputStream {"
                "  private final DataInputStream in;"
                "  private final int dict;"
                "  public LZMA2In(InputStream s, int d) { this.in = new DataInputStream(s); this.dict = d; }"
                "  public int read() throws IOException { return " + str(first_byte) + "; }"
                "  public int read(byte[] b, int off, int len) throws IOException {"
                "    if (len <= 0) return 0;"
                "    b[off] = (byte) " + str(first_byte) + ";"
                "    return 1;"
                "  }"
                "}"
            ),
        })
        with MiniJvm.from_jar_bytes(jar_bytes) as vm:
            self.assertEqual(vm.classes, {})
            found = _find_lzma2_stream_class(vm, "pkg/")
            self.assertEqual(found, "pkg/LZMA2In")
            _register_fast_lzma2_reader(vm, found)
            src_stream = JObj("java/io/ByteArrayInputStream")
            src_stream.fields["data"] = comp
            src_stream.fields["pos"] = 0
            lz_obj = JObj("pkg/LZMA2In")
            vm.invoke("pkg/LZMA2In", "<init>", "(Ljava/io/InputStream;I)V", [src_stream, 4096], recv=lz_obj)
            out_buf = bytearray()
            tmp = JArr("B", 32)
            while True:
                n = int(vm.invoke("pkg/LZMA2In", "read", "([BII)I", [tmp, 0, 32], recv=lz_obj))
                if n <= 0:
                    break
                out_buf.extend((b & 0xFF) for b in tmp.data[:n])
            self.assertEqual(bytes(out_buf), payload)

        def _fake_ensure_init(self_vm: MiniJvm, _cls: str) -> None:
            self_vm.loaded_libs.append(("libsekai.so", b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 56))
            self_vm._static_handlers[("pkg/loader/FakeLoader", "seed", "(Ljava/nio/ByteBuffer;)V")](
                self_vm, None, [type("_B", (), {"fields": {"buf": b"\x01" * 64}})()],
            )

        with patch.object(MiniJvm, "ensure_init", _fake_ensure_init):
            with self.assertRaises(RuntimeError) as ctx:
                extract_sekai_loader_artifacts(jar_bytes)
        self.assertIn("ELF64", str(ctx.exception))

    def test_jni_boundary_and_lifter_switch_patch_verify(self) -> None:
        import capstone
        from prismdeobf.sekai.stage2_devirt.expr_ast import JniFn, StackPtr
        from prismdeobf.sekai.stage2_devirt.state import FlagsState, LocalMem
        from prismdeobf.sekai.stage3_ir.jni_lowering import JniLoweringContext
        from prismdeobf.sekai.stage3_ir.model import JState, ValRef

        lay = SekaiImageLayout(
            image_base=0x180000000,
            data_base=0x180002000,
            data_size=0x1000,
            const_ro_ranges=(),
            uvt_trampoline_range=(0x180001000, 0x180002000),
            callsite_slot_range=(0x180002000, 0x180002100),
            memcpy_helper_va=0x180001500,
        )
        mem = StaticMemory(dump=b"\x00" * 0x4000, post_data=b"\x00" * 0x1000, layout=lay)
        cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
        jctx = JniLoweringContext(mem, cs, lay)
        loc = LocalMem()
        loc.write(0x40, 8, Sym("src_sym_0"))
        loc.write(0x48, 8, Sym("src_sym_1"))
        st = JState(
            regs={"rcx": StackPtr(0x80), "rdx": StackPtr(0x40), "r8": Const(0), "r9": Const(4), "rsp": StackPtr(0x100)},
            xmms={},
            flags=FlagsState(),
            local=loc,
            globals_written={},
        )
        stmts: list[dict[str, object]] = []
        # memcpy 符号栈槽平移复制
        st.regs["r8"] = Const(16)
        jctx.exec_call_stmt(st, Const(0x180001500), stmts)
        self.assertEqual(st.local.read(0x80, 8, False), Sym("src_sym_0"))
        self.assertEqual(st.local.read(0x88, 8, False), Sym("src_sym_1"))
        self.assertEqual(stmts, [])

        # GetIntArrayRegion len=4 展开
        st.local_write(0x120, 8, StackPtr(0x200))
        st.regs["rdx"] = ValRef(1, "[I")
        st.regs["r8"] = Const(0)
        st.regs["r9"] = Const(4)
        stmts_get: list[dict[str, object]] = []
        jctx.exec_call_stmt(st, JniFn(0, "GetIntArrayRegion"), stmts_get)
        self.assertEqual([s["op"] for s in stmts_get], ["array_load"] * 4)

        # SetIntArrayRegion len=4 展开
        stmts_set: list[dict[str, object]] = []
        jctx.exec_call_stmt(st, JniFn(0, "SetIntArrayRegion"), stmts_set)
        self.assertEqual([s["op"] for s in stmts_set], ["array_store"] * 4)

        # GetStringChars 返回 [C
        stmts_sc: list[dict[str, object]] = []
        st.regs["rdx"] = ValRef(2, "Ljava/lang/String;")
        jctx.exec_call_stmt(st, JniFn(0, "GetStringChars"), stmts_sc)
        self.assertIsInstance(st.regs["rax"], ValRef)
        self.assertEqual(st.regs["rax"].jvm_type, "[C")

        # MethodLifter 边界 IR 与 switch 提升
        ir_methods = [
            {
                "sig": "p/Boundary.dense(I)I",
                "owner": "p/Boundary",
                "name": "dense",
                "desc": "(I)I",
                "is_static": True,
                "expr_pool": [],
                "blocks": [
                    {
                        "id": 0, "pc": "0x0", "is_catch": False,
                        "stmts": [
                            {"op": "multi_new_array", "id": 1, "desc": "[[I", "dims": [{"k": "const", "v": 2}, {"k": "const", "v": 3}]},
                            {"op": "new_string_utf", "id": 2, "val": "ab"},
                            {"op": "get_string_chars", "id": 3, "str": {"k": "ref", "id": 2, "t": "Ljava/lang/String;"}},
                            {"op": "find_class", "id": 4, "cls": "java/lang/String"},
                            {"op": "array_region_get", "id": 5, "elem": "C", "arr": {"k": "ref", "id": 3, "t": "[C"}, "start": {"k": "const", "v": 0}, "len": {"k": "const", "v": 2}},
                            {"op": "array_region_set", "id": 6, "elem": "C", "arr": {"k": "ref", "id": 3, "t": "[C"}, "start": {"k": "const", "v": 0}, "len": {"k": "const", "v": 2}, "buf": {"k": "ref", "id": 5, "t": "[C"}},
                            {"op": "memcpy", "id": 7, "dst": {"k": "ref", "id": 3, "t": "[C"}, "src": {"k": "ref", "id": 5, "t": "[C"}, "n": {"k": "const", "v": 2}},
                        ],
                        "exc_edges": [],
                        "term": {"op": "switch", "key": {"k": "sym", "n": "arg0"}, "default": 3, "cases": [[0, 1], [1, 2]]},
                        "succs": [["case", 1], ["case", 2], ["default", 3]],
                        "preds": [],
                    },
                    {"id": 1, "pc": "0x10", "is_catch": False, "stmts": [], "exc_edges": [], "term": {"op": "goto", "target": 4}, "succs": [["goto", 4]], "preds": [0]},
                    {"id": 2, "pc": "0x20", "is_catch": False, "stmts": [], "exc_edges": [], "term": {"op": "goto", "target": 4}, "succs": [["goto", 4]], "preds": [0]},
                    {"id": 3, "pc": "0x30", "is_catch": False, "stmts": [], "exc_edges": [], "term": {"op": "return", "val": {"k": "const", "v": -1}}, "succs": [], "preds": [0]},
                    {"id": 4, "pc": "0x40", "is_catch": False, "stmts": [], "exc_edges": [], "term": {"op": "return", "val": {"k": "sym", "n": "phi_0x40_rax"}}, "succs": [], "preds": [1, 2]},
                ],
                "edge_moves": {"1->4": {"phi_0x40_rax": {"k": "const", "v": 10}}, "2->4": {"phi_0x40_rax": {"k": "const", "v": 20}}},
                "exc_edge_moves": {},
            },
            {
                "sig": "p/Boundary.sparse(I)I",
                "owner": "p/Boundary",
                "name": "sparse",
                "desc": "(I)I",
                "is_static": True,
                "expr_pool": [],
                "blocks": [
                    {
                        "id": 0, "pc": "0x0", "is_catch": False, "stmts": [], "exc_edges": [],
                        "term": {"op": "switch", "key": {"k": "sym", "n": "arg0"}, "default": 2, "cases": [[10, 1], [10000, 1]]},
                        "succs": [["case", 1], ["default", 2]],
                        "preds": [],
                    },
                    {"id": 1, "pc": "0x10", "is_catch": False, "stmts": [], "exc_edges": [], "term": {"op": "return", "val": {"k": "sym", "n": "phi_0x10_rax"}}, "succs": [], "preds": [0]},
                    {"id": 2, "pc": "0x20", "is_catch": False, "stmts": [], "exc_edges": [], "term": {"op": "return", "val": {"k": "const", "v": 9}}, "succs": [], "preds": [0]},
                ],
                "edge_moves": {"0->1": {"phi_0x10_rax": {"k": "const", "v": 7}}},
                "exc_edge_moves": {},
            },
        ]
        lifted = lift_ir_bundle(ir_methods, mem=StaticMemory.empty())
        self.assertEqual(lifted["conflicts"], {})
        dense_insns = lifted["records"][0]["insns"]
        sparse_insns = lifted["records"][1]["insns"]
        self.assertTrue(any(i.get("op") == "MULTIANEWARRAY" for i in dense_insns))
        self.assertTrue(any(i.get("op") == "METHOD" and i.get("name") == "toCharArray" for i in dense_insns))
        self.assertGreaterEqual(sum(1 for i in dense_insns if i.get("op") == "METHOD" and i.get("name") == "arraycopy"), 2)
        self.assertTrue(any(i.get("op") == "TABLESWITCH" for i in dense_insns))
        self.assertTrue(any(i.get("op") == "LOOKUPSWITCH" for i in sparse_insns))
        self.assertTrue(any(i.get("op") == "LABEL" and str(i.get("name", "")).startswith("L_sw_") for i in sparse_insns))

        # 真实经 SekaiJarPatcher + java -Xverify:all 校验
        base_jar = _build_class_jar({
            "p/Boundary.java": (
                "package p;"
                "public class Boundary {"
                "  public static int dense(int x) { return x; }"
                "  public static int sparse(int x) { return x; }"
                "}"
            ),
        })
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            src_j = tdir / "src.jar"
            out_j = tdir / "out.jar"
            bnd = tdir / "bnd.jsonl"
            src_j.write_bytes(base_jar)
            lift_ir_bundle(ir_methods, mem=StaticMemory.empty(), out_bundle_path=bnd)
            pr = patch_jar_with_bundle(src_j, bnd, out_j)
            self.assertEqual(pr.returncode, 0, msg=pr.stderr + pr.stdout)
            ok, vout = verify_jar_bytecode(out_j)
            self.assertTrue(ok, msg=vout)

    def test_four_stage_shim_compatibility_and_compile_bytecode(self) -> None:
        from prismdeobf.runtime.classfile import compile_bytecode
        from prismdeobf.sekai import expr, helpers, ir_extractor, jvm_lifter, unpacker, vm_devirt
        from prismdeobf.sekai import stage1_unpack, stage2_devirt, stage3_ir, stage4_lift

        self.assertIs(unpacker.static_unpack_sekai_pe64, stage1_unpack.static_unpack_sekai_pe64)
        self.assertIs(unpacker.fnv1a64, stage1_unpack.fnv1a64)
        self.assertIs(helpers.mangle_jni_class, stage1_unpack.mangle_jni_class)
        self.assertIs(expr.mk_bin, stage2_devirt.mk_bin)
        self.assertIs(vm_devirt.extract_vm_specs, stage2_devirt.extract_vm_specs)
        self.assertIs(ir_extractor.extract_method_ir, stage3_ir.extract_method_ir)
        self.assertIs(ir_extractor.extract_native_method_ir, stage3_ir.extract_native_method_ir)
        self.assertIs(jvm_lifter.lift_ir_bundle, stage4_lift.lift_ir_bundle)

        jar_bytes = _build_class_jar({
            "p/Sw.java": (
                "package p;"
                "public class Sw {"
                "  public static int run(int x) {"
                "    int acc = 0;"
                "    for (int i = 0; i < 4; i++) acc += i * 3;"
                "    try {"
                "      switch (x) {"
                "        case 0: return acc + 1;"
                "        case 1: return acc + 2;"
                "        case 2: return 10 / (x - 2);"
                "        default: return denseSparse(x) + acc;"
                "      }"
                "    } catch (ArithmeticException e) {"
                "      return -acc;"
                "    }"
                "  }"
                "  static int denseSparse(int x) {"
                "    switch (x) {"
                "      case 10: return 100;"
                "      case 10000: return 200;"
                "      default: return -1;"
                "    }"
                "  }"
                "}"
            ),
        })
        with MiniJvm.from_jar_bytes(jar_bytes) as vm:
            c = vm.cls("p/Sw")
            assert c is not None
            m_run = c.methods[("run", "(I)I")]
            insns, exc = compile_bytecode(bytes(m_run["code"]), m_run["exc"])  # type: ignore[arg-type]
            self.assertGreater(len(insns), 10)
            self.assertEqual(len(exc), len(m_run["exc"]))  # type: ignore[arg-type]
            self.assertGreaterEqual(len(exc), 1)
            self.assertEqual(vm.invoke("p/Sw", "run", "(I)I", [0]), 19)
            self.assertEqual(vm.invoke("p/Sw", "run", "(I)I", [1]), 20)
            self.assertEqual(vm.invoke("p/Sw", "run", "(I)I", [2]), -18)
            self.assertEqual(vm.invoke("p/Sw", "run", "(I)I", [10]), 118)
            self.assertEqual(vm.invoke("p/Sw", "run", "(I)I", [10000]), 218)
            self.assertEqual(vm.invoke("p/Sw", "run", "(I)I", [99]), 17)


if __name__ == "__main__":
    unittest.main()
