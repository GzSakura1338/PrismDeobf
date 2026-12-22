from __future__ import annotations

import json
import pathlib
import struct
import subprocess
import tempfile
import unittest
import zipfile

from prismdeobf.cli.dsl import build_default_registry
from prismdeobf.fixtures import assemble_x64, build_xor_packed_pe64
from prismdeobf.sekai import (
    Bin,
    Const,
    DEFAULT_SEKAI_LAYOUT,
    ExprPoolEncoder,
    FlagCond,
    LocalMem,
    MemLoad,
    SekaiImageLayout,
    StaticMemory,
    Sym,
    Un,
    compute_flags,
    lift_ir_bundle,
    load_jar_method_static_flags,
    mk_bin,
    mk_un,
    patch_jar_with_bundle,
    verify_jar_bytecode,
)
from prismdeobf.sekai.ir_extractor import _encode_bsm_arg, _find_innermost_mem_bool_idx, StrLit


class SekaiVmpTest(unittest.TestCase):
    def test_layout_and_plugin_registry(self) -> None:
        self.assertEqual(DEFAULT_SEKAI_LAYOUT.image_base, 0x180000000)
        pe_res = build_xor_packed_pe64(assemble_x64("mov eax, 1\nret", 0x180001000), xor_key=0x22)
        lay = SekaiImageLayout.from_pe(pe_res.data)
        self.assertEqual(lay.image_base, 0x180000000)
        self.assertGreater(len(lay.const_ro_ranges), 0)

        reg = build_default_registry()
        self.assertIn("prism.sekai-vmp", reg.plugins)
        self.assertIn("sekai.devirt", reg.native_passes)
        self.assertIn("emitter.sekai-jvm-bundle", reg.emitters)

    def test_expr_simplification_and_local_mem(self) -> None:
        x = Sym("x")
        y = Sym("y")
        # 2 变量真值表化简与 NAND-XOR 折叠
        nab = mk_un("not", mk_bin("and", x, y, 32), 32)
        nand_xor = mk_un("not", mk_bin("and", mk_un("not", mk_bin("and", x, nab, 32), 32), mk_un("not", mk_bin("and", y, nab, 32), 32), 32), 32)
        self.assertEqual(nand_xor, Bin("xor", x, y, 32))

        # MBA 恒等式折叠
        mba_add1 = mk_bin("add", mk_bin("xor", x, y, 32), mk_bin("shl", mk_bin("and", x, y, 32), Const(1), 32), 32)
        self.assertEqual(mba_add1, Bin("add", x, y, 32))
        mba_add2 = mk_bin("add", mk_bin("or", x, y, 32), mk_bin("and", x, y, 32), 32)
        self.assertEqual(mba_add2, Bin("add", x, y, 32))
        mba_xor = mk_bin("sub", mk_bin("or", x, y, 32), mk_bin("and", x, y, 32), 32)
        self.assertEqual(mba_xor, Bin("xor", x, y, 32))
        mba_add3 = mk_bin("sub", mk_bin("shl", mk_bin("or", x, y, 32), Const(1), 32), mk_bin("xor", x, y, 32), 32)
        self.assertEqual(mba_add3, Bin("add", x, y, 32))
        mba_sub = mk_bin("sub", mk_bin("xor", x, y, 32), mk_bin("shl", mk_bin("and", mk_un("not", x, 32), y, 32), Const(1), 32), 32)
        self.assertEqual(mba_sub, Bin("sub", x, y, 32))

        # 移位掩码规范化
        self.assertEqual(mk_bin("shr", x, Const(64), 64), x)
        self.assertEqual(mk_bin("shr", mk_bin("shl", x, Const(32), 64), Const(32), 64), Un("zext32", x, 64))

        # FlagsState 计算与 LocalMem 重叠写入
        fl = compute_flags("cmp", Const(5), Const(5), 32)
        self.assertTrue(fl.eval_cc("e"))
        self.assertFalse(fl.eval_cc("ne"))

        lm = LocalMem()
        lm.write(0, 4, Const(0x11223344))
        self.assertEqual(lm.read(0, 2, False), Const(0x3344))
        lm.write(2, 4, x)
        self.assertIsNone(lm.read(0, 4, False))
        self.assertEqual(lm.read(2, 4, False), Un("zext32", x, 64))

    def test_ir_encoder_and_table_match(self) -> None:
        # 构造 120 层深 DAG，验证零截断与池化共享
        cur: object = Sym("arg0")
        for i in range(120):
            cur = Bin("add", cur, cur, 32) if i % 2 == 0 else Bin("xor", cur, Const(i + 1), 32)
        enc = ExprPoolEncoder(pool_depth_threshold=4)
        reg = enc.register_obj({"expr": cur})
        out = enc.finalize_obj(reg)
        self.assertGreater(len(enc.pool), 10)
        self.assertNotIn('"trunc"', json.dumps({"pool": enc.pool, "out": out}))

        self.assertEqual(_encode_bsm_arg("I", Const(42)), {"t": "I", "v": 42})
        self.assertEqual(_encode_bsm_arg("Ljava/lang/String;", StrLit("hi")), {"t": "S", "v": "hi"})

        heap = struct.pack("<II", 0x1111, 0x2222)
        mem = StaticMemory(heap=heap, layout=DEFAULT_SEKAI_LAYOUT)
        fc = FlagCond("l", "cmp", Sym("arg0"), Const(0), 32)
        tbl_load = MemLoad(Bin("add", Bin("shl", fc, Const(2), 64), Const(DEFAULT_SEKAI_LAYOUT.heap_base), 64), 32, False)
        hit = _find_innermost_mem_bool_idx(tbl_load, mem)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit[0], fc)
        self.assertEqual(hit[1], fc)

    def test_lift_and_patch_jar_end_to_end(self) -> None:
        loader_src = r"""
package moe.nikaidoushinku.OO0OOoO00o.loader;
public final class SekaiProtectionLoader {
    public static void init() {}
}
"""
        target_src = r"""
package com.demo.sekai;
import java.lang.invoke.MethodHandles;
import java.util.List;
import moe.nikaidoushinku.OO0OOoO00o.loader.SekaiProtectionLoader;

public class Target {
    static {
        SekaiProtectionLoader.init();
        $sekaiLoader(MethodHandles.lookup());
    }
    private static void $sekaiLoader(MethodHandles.Lookup lk) {}
    public static native int compute(int a, int b);
    public static native int safeDiv(int a, int b);
    public static native int listSize(List<String> items);
    public static native String buildLabel(int code, String name);
}
"""
        driver_src = r"""
import com.demo.sekai.Target;
import java.util.List;
public class Driver {
    public static void main(String[] args) {
        int c1 = Target.compute(5, 3);
        int c2 = Target.compute(2, 10);
        int d1 = Target.safeDiv(20, 4);
        int d2 = Target.safeDiv(20, 0);
        int sz = Target.listSize(List.of("a", "b", "c"));
        String lbl = Target.buildLabel(7, "prism");
        if (c1 != 16 || c2 != 8 || d1 != 5 || d2 != -1 || sz != 3 || !"id=7:prism!".equals(lbl)) {
            throw new AssertionError("Mismatch: " + c1 + "," + c2 + "," + d1 + "," + d2 + "," + sz + "," + lbl);
        }
        System.out.println("SEKAI_E2E_OK");
    }
}
"""
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            src_root = tdir / "src"
            cls_dir = tdir / "cls"
            drv_dir = tdir / "drv"
            cls_dir.mkdir()
            drv_dir.mkdir()
            f_loader = src_root / "moe" / "nikaidoushinku" / "OO0OOoO00o" / "loader" / "SekaiProtectionLoader.java"
            f_target = src_root / "com" / "demo" / "sekai" / "Target.java"
            f_loader.parent.mkdir(parents=True)
            f_target.parent.mkdir(parents=True)
            f_loader.write_text(loader_src, encoding="utf-8")
            f_target.write_text(target_src, encoding="utf-8")

            c1 = subprocess.run(["javac", "-encoding", "UTF-8", "-d", str(cls_dir), str(f_loader), str(f_target)], capture_output=True, text=True)
            self.assertEqual(c1.returncode, 0, msg=c1.stderr + c1.stdout)

            src_jar = tdir / "src.jar"
            with zipfile.ZipFile(src_jar, "w") as zf:
                for p in sorted(cls_dir.rglob("*.class")):
                    zf.write(p, p.relative_to(cls_dir).as_posix())

            # 构造合成 IR：分支 + try/catch 除零 + 接口调用升级 + StringBuilder + indy 显式类型 bsmArgs
            methods_ir = [
                {
                    "sig": "com/demo/sekai/Target.compute(II)I",
                    "owner": "com/demo/sekai/Target",
                    "name": "compute",
                    "desc": "(II)I",
                    "is_static": True,
                    "expr_pool": [],
                    "blocks": [
                        {
                            "id": 0, "pc": "0x0", "is_catch": False, "stmts": [], "exc_edges": [],
                            "term": {"op": "branch", "cond": {"k": "flag", "cc": "g", "op": "cmp", "w": 32, "l": {"k": "sym", "n": "arg0"}, "r": {"k": "sym", "n": "arg1"}}, "true": 1, "false": 2},
                            "succs": [["true", 1], ["false", 2]], "preds": [],
                        },
                        {
                            "id": 1, "pc": "0x1", "is_catch": False, "stmts": [], "exc_edges": [],
                            "term": {"op": "return", "val": {"k": "bin", "op": "imul", "w": 32, "a": {"k": "bin", "op": "add", "w": 32, "a": {"k": "sym", "n": "arg0"}, "b": {"k": "sym", "n": "arg1"}}, "b": {"k": "const", "v": 2}}},
                            "succs": [], "preds": [0],
                        },
                        {
                            "id": 2, "pc": "0x2", "is_catch": False, "stmts": [], "exc_edges": [],
                            "term": {"op": "return", "val": {"k": "bin", "op": "sub", "w": 32, "a": {"k": "sym", "n": "arg1"}, "b": {"k": "sym", "n": "arg0"}}},
                            "succs": [], "preds": [0],
                        },
                    ],
                    "edge_moves": {},
                    "exc_edge_moves": {},
                },
                {
                    "sig": "com/demo/sekai/Target.safeDiv(II)I",
                    "owner": "com/demo/sekai/Target",
                    "name": "safeDiv",
                    "desc": "(II)I",
                    "is_static": True,
                    "expr_pool": [],
                    "blocks": [
                        {
                            "id": 0, "pc": "0x0", "is_catch": False,
                            "stmts": [{"op": "invoke_static", "id": 1, "owner": "java/lang/Math", "name": "floorDiv", "desc": "(II)I", "args": [{"k": "sym", "n": "arg0"}, {"k": "sym", "n": "arg1"}]}],
                            "exc_edges": [{"stmt_idx": 0, "call_id": 1, "handler": 1}],
                            "term": {"op": "return", "val": {"k": "ref", "id": 1, "t": "I"}},
                            "succs": [], "preds": [],
                        },
                        {
                            "id": 1, "pc": "0x1", "is_catch": True, "stmts": [], "exc_edges": [],
                            "term": {"op": "return", "val": {"k": "const", "v": 0xFFFFFFFF}},
                            "succs": [], "preds": [],
                        },
                    ],
                    "edge_moves": {},
                    "exc_edge_moves": {},
                },
                {
                    "sig": "com/demo/sekai/Target.listSize(Ljava/util/List;)I",
                    "owner": "com/demo/sekai/Target",
                    "name": "listSize",
                    "desc": "(Ljava/util/List;)I",
                    "is_static": True,
                    "expr_pool": [],
                    "blocks": [
                        {
                            "id": 0, "pc": "0x0", "is_catch": False,
                            "stmts": [{"op": "invoke_virtual", "id": 1, "owner": "java/util/List", "name": "size", "desc": "()I", "obj": {"k": "sym", "n": "arg0"}, "args": []}],
                            "exc_edges": [],
                            "term": {"op": "return", "val": {"k": "ref", "id": 1, "t": "I"}},
                            "succs": [], "preds": [],
                        },
                    ],
                    "edge_moves": {},
                    "exc_edge_moves": {},
                },
                {
                    "sig": "com/demo/sekai/Target.buildLabel(ILjava/lang/String;)Ljava/lang/String;",
                    "owner": "com/demo/sekai/Target",
                    "name": "buildLabel",
                    "desc": "(ILjava/lang/String;)Ljava/lang/String;",
                    "is_static": True,
                    "expr_pool": [],
                    "blocks": [
                        {
                            "id": 0, "pc": "0x0", "is_catch": False,
                            "stmts": [
                                {"op": "new_obj", "id": 1, "cls": "java/lang/StringBuilder"},
                                {"op": "invoke_special", "id": 2, "owner": "java/lang/StringBuilder", "name": "<init>", "desc": "()V", "obj": {"k": "newobj", "cls": "java/lang/StringBuilder", "id": 1}, "args": []},
                                {
                                    "op": "invokedynamic", "id": 3,
                                    "bsmOwner": "java/lang/invoke/StringConcatFactory",
                                    "bsmName": "makeConcatWithConstants",
                                    "bsmDesc": "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;Ljava/lang/String;[Ljava/lang/Object;)Ljava/lang/invoke/CallSite;",
                                    "bsmArgs": [{"t": "S", "v": "id=\u0001:\u0001"}],
                                    "name": "makeConcatWithConstants",
                                    "desc": "(ILjava/lang/String;)Ljava/lang/String;",
                                    "args": [{"k": "sym", "n": "arg0"}, {"k": "sym", "n": "arg1"}],
                                },
                                {"op": "invoke_virtual", "id": 4, "owner": "java/lang/StringBuilder", "name": "append", "desc": "(Ljava/lang/String;)Ljava/lang/StringBuilder;", "obj": {"k": "newobj", "cls": "java/lang/StringBuilder", "id": 1}, "args": [{"k": "ref", "id": 3, "t": "Ljava/lang/String;"}]},
                                {"op": "invoke_virtual", "id": 5, "owner": "java/lang/StringBuilder", "name": "append", "desc": "(Ljava/lang/String;)Ljava/lang/StringBuilder;", "obj": {"k": "ref", "id": 4, "t": "Ljava/lang/StringBuilder;"}, "args": [{"k": "str", "v": "!"}]},
                                {"op": "invoke_virtual", "id": 6, "owner": "java/lang/StringBuilder", "name": "toString", "desc": "()Ljava/lang/String;", "obj": {"k": "ref", "id": 5, "t": "Ljava/lang/StringBuilder;"}, "args": []},
                            ],
                            "exc_edges": [],
                            "term": {"op": "return", "val": {"k": "ref", "id": 6, "t": "Ljava/lang/String;"}},
                            "succs": [], "preds": [],
                        },
                    ],
                    "edge_moves": {},
                    "exc_edge_moves": {},
                },
            ]

            bundle_path = tdir / "sekai_bundle.jsonl"
            lift_info = lift_ir_bundle(methods_ir, static_flags=load_jar_method_static_flags(src_jar), out_bundle_path=bundle_path)
            self.assertEqual(lift_info["method_count"], 4)
            self.assertEqual(lift_info["unknown_syms"], {})

            out_jar = tdir / "out.jar"
            pr = patch_jar_with_bundle(src_jar, bundle_path, out_jar, strip_prefix="moe/nikaidoushinku/OO0OOoO00o/")
            self.assertTrue(pr.succeeded, msg=pr.stdout + "\n" + pr.stderr)
            self.assertIn("移除Sekai条目=", pr.stdout)
            self.assertIn("移除$sekaiLoader=1", pr.stdout)
            self.assertIn("清理<clinit>=1", pr.stdout)
            self.assertIn("剩余native=0", pr.stdout)

            with zipfile.ZipFile(out_jar, "r") as zf:
                names = zf.namelist()
                self.assertFalse(any(n.startswith("moe/nikaidoushinku/OO0OOoO00o/") for n in names))

            ok, vout = verify_jar_bytecode(out_jar)
            self.assertTrue(ok, msg=vout)

            f_drv = drv_dir / "Driver.java"
            f_drv.write_text(driver_src, encoding="utf-8")
            c2 = subprocess.run(["javac", "-encoding", "UTF-8", "-cp", str(out_jar), "-d", str(drv_dir), str(f_drv)], capture_output=True, text=True)
            self.assertEqual(c2.returncode, 0, msg=c2.stderr + c2.stdout)
            r_res = subprocess.run(["java", "-Xverify:all", "-cp", f"{out_jar};{drv_dir}", "Driver"], capture_output=True, text=True)
            self.assertEqual(r_res.returncode, 0, msg=r_res.stderr + r_res.stdout)
            self.assertIn("SEKAI_E2E_OK", r_res.stdout)


if __name__ == "__main__":
    unittest.main()
