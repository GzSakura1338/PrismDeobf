from __future__ import annotations

import collections
import io
import math
from pathlib import Path
import re
import struct
from typing import Optional, Sequence
import zipfile
import zlib

from .classfile import (
    Cls,
    D,
    DEFAULT_PRIMITIVES,
    F,
    JArr,
    JObj,
    JavaThrow,
    L,
    MethodHandler,
    ParsedClass,
    Unsupported,
    UnsupportedOpcodeError,
    _SIGNED_BYTE_LUT,
    _as_py_str,
    _des_block,
    _des_cbc_decrypt,
    _des_cbc_encrypt,
    _des_permute,
    _des_subkeys,
    _norm_map_key,
    _parse_runtime_visible_annotations,
    _read_element_value,
    arg_types,
    compile_bytecode,
    d2i,
    d2l,
    decode,
    decode_bytecode,
    f32,
    fdiv,
    i32,
    i64,
    idiv,
    irem,
    mutf8_decode,
    parse_annotations,
    parse_class,
)

__all__ = [
    "Cls",
    "D",
    "DEFAULT_PRIMITIVES",
    "F",
    "JArr",
    "JObj",
    "JavaThrow",
    "L",
    "MethodHandler",
    "MiniJvm",
    "ParsedClass",
    "Unsupported",
    "UnsupportedOpcodeError",
    "VM",
    "_SIGNED_BYTE_LUT",
    "_as_py_str",
    "_des_block",
    "_des_cbc_decrypt",
    "_des_cbc_encrypt",
    "_des_permute",
    "_des_subkeys",
    "_norm_map_key",
    "_parse_runtime_visible_annotations",
    "_read_element_value",
    "arg_types",
    "compile_bytecode",
    "d2i",
    "d2l",
    "decode",
    "decode_bytecode",
    "f32",
    "fdiv",
    "i32",
    "i64",
    "idiv",
    "irem",
    "mutf8_decode",
    "parse_annotations",
    "parse_class",
]

_MISSING = object()
_MASK32 = 0xFFFFFFFF
_SIGN32 = 0x80000000
_OFF32 = 0x100000000
_MASK64 = 0xFFFFFFFFFFFFFFFF
_SIGN64 = 0x8000000000000000
_OFF64 = 0x10000000000000000
_NEWARR_TYPES = {4: "Z", 5: "C", 6: "F", 7: "D", 8: "B", 9: "S", 10: "I", 11: "J"}


class MiniJvm:
    """轻量纯 Python JVM 字节码解释器，用于在零宿主机类加载前提下静态解释 JAR 方法。"""

    def __init__(
        self,
        jar_path: Optional[Path | str] = None,
        *,
        jar_bytes: Optional[bytes] = None,
        class_map: Optional[dict[str, bytes]] = None,
        max_steps: int = 50_000_000,
    ) -> None:
        self._zf: Optional[zipfile.ZipFile] = None
        self._class_bytes: dict[str, bytes] = {}
        self.raw: dict[str, str] = {}
        if jar_path is not None:
            self._zf = zipfile.ZipFile(jar_path, "r")
            self.raw = {i.filename[:-6]: i.filename for i in self._zf.infolist() if i.filename.endswith(".class")}
        elif jar_bytes is not None:
            self._zf = zipfile.ZipFile(io.BytesIO(jar_bytes), "r")
            self.raw = {i.filename[:-6]: i.filename for i in self._zf.infolist() if i.filename.endswith(".class")}
        if class_map is not None:
            for k, v in class_map.items():
                norm = k[:-6] if k.endswith(".class") else k.replace(".", "/")
                self._class_bytes[norm] = bytes(v)
                self.raw.setdefault(norm, f"{norm}.class")
        self.classes: dict[str, ParsedClass] = {}
        self.statics: dict[tuple[str, str], object] = {}
        self.init_state: dict[str, str] = {}
        self.errors: dict[str, str] = {}
        self.decoded: dict[tuple[str, str, str], dict[int, tuple[int, tuple[object, ...], int]]] = {}
        self._compiled: dict[
            tuple[str, str, str],
            tuple[tuple[tuple[int, object, int, int], ...], tuple[tuple[int, int, int, int], ...]],
        ] = {}
        self._member_cache: dict[tuple[str, int], tuple[str, str, str, int, str]] = {}
        self._ldc_cache: dict[tuple[str, int], object] = {}
        self._cp_cls_cache: dict[tuple[str, int], str] = {}
        self._indy_desc_cache: dict[tuple[str, int], tuple[list[str], str]] = {}
        self.max_steps = max_steps
        self.steps = 0
        self.intern: dict[str, str] = {}
        self._static_handlers: dict[tuple[str, str, str], MethodHandler] = {}
        self._virtual_handlers: dict[tuple[str, str, str], MethodHandler] = {}
        self.sys_props: dict[str, str] = {
            "os.name": "Windows 10",
            "os.arch": "amd64",
            "user.home": "/vfs/home",
            "java.io.tmpdir": "/vfs/tmp",
        }
        self.env_vars: dict[str, str] = {}
        self.vfs_files: dict[str, bytearray] = {}
        self.loaded_libs: list[tuple[str, bytes]] = []
        self._vfs_tmp_seq: int = 0
        self._call_stack_classes: list[str] = []

    def read_resource(self, path: str) -> Optional[bytes]:
        if self._zf is None:
            return None
        norm = path.lstrip("/")
        try:
            return self._zf.read(norm)
        except KeyError:
            return None

    @classmethod
    def from_jar_path(cls, jar_path: Path | str, *, max_steps: int = 50_000_000) -> MiniJvm:
        return cls(jar_path=jar_path, max_steps=max_steps)

    @classmethod
    def from_jar_bytes(cls, data: bytes, *, max_steps: int = 50_000_000) -> MiniJvm:
        return cls(jar_bytes=data, max_steps=max_steps)

    @classmethod
    def from_class_map(cls, class_map: dict[str, bytes], *, max_steps: int = 50_000_000) -> MiniJvm:
        return cls(class_map=class_map, max_steps=max_steps)

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    def __enter__(self) -> MiniJvm:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def register_static_handler(self, owner: str, name: str, desc: str, fn: MethodHandler) -> None:
        self._static_handlers[(owner.replace(".", "/"), name, desc)] = fn

    def register_virtual_handler(self, owner: str, name: str, desc: str, fn: MethodHandler) -> None:
        self._virtual_handlers[(owner.replace(".", "/"), name, desc)] = fn

    def _read_class_bytes(self, name: str) -> Optional[bytes]:
        if name in self._class_bytes:
            return self._class_bytes[name]
        if self._zf is not None and name in self.raw:
            return self._zf.read(self.raw[name])
        return None

    def cls(self, name: str) -> Optional[ParsedClass]:
        norm = name.replace(".", "/")
        c = self.classes.get(norm)
        if c is None:
            raw = self._read_class_bytes(norm)
            if raw is not None:
                c = parse_class(raw)
                self.classes[norm] = c
        return c

    def annotations(self, cname: str) -> dict[str, dict[str, object]]:
        c = self.cls(cname)
        return dict(c.annotations) if c is not None else {}

    def find_method(self, cname: Optional[str], name: str, desc: str) -> tuple[Optional[ParsedClass], Optional[dict[str, object]]]:
        cur = cname
        while cur:
            c = self.cls(cur)
            if not c:
                return None, None
            m = c.methods.get((name, desc))
            if m:
                return c, m
            for iface in c.ifaces:
                r = self.find_method(iface, name, desc)
                if r[1]:
                    return r
            cur = c.super
        return None, None

    def has_method(self, cname: str, name: str, desc: str) -> bool:
        norm = cname.replace(".", "/")
        if (norm, name, desc) in self._static_handlers or (norm, name, desc) in self._virtual_handlers:
            return True
        _c, m = self.find_method(norm, name, desc)
        return bool(m and m.get("code"))

    def is_assignable(self, target_cls: str, sub_cls: str) -> bool:
        target = target_cls.replace(".", "/")
        sub = sub_cls.replace(".", "/")
        if target == sub or target == "java/lang/Object":
            return True
        if target == "java/lang/Throwable" and sub.endswith(("Exception", "Error", "Throwable")):
            return True
        if target == "java/lang/Exception" and sub.endswith("Exception"):
            return True
        if target == "java/lang/RuntimeException" and sub in (
            "java/lang/NullPointerException",
            "java/lang/ArithmeticException",
            "java/lang/ArrayIndexOutOfBoundsException",
            "java/lang/NegativeArraySizeException",
            "java/lang/NumberFormatException",
            "java/lang/IllegalArgumentException",
            "java/lang/IllegalStateException",
            "java/lang/ClassCastException",
            "java/lang/IndexOutOfBoundsException",
            "java/lang/UnsupportedOperationException",
        ):
            return True
        seen: set[str] = set()
        queue = collections.deque([sub])
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            if cur == target:
                return True
            c = self.cls(cur)
            if c is None:
                continue
            if c.super:
                queue.append(c.super)
            queue.extend(c.ifaces)
        return False

    def ensure_init(self, cname: str) -> None:
        norm = cname.replace(".", "/")
        if norm in self.init_state:
            return
        c = self.cls(norm)
        self.init_state[norm] = "busy"
        if not c:
            return
        if c.super:
            self.ensure_init(c.super)
        for f in c.fields:
            if int(f["acc"]) & 8:
                v: object = DEFAULT_PRIMITIVES.get(str(f["desc"]), None)
                if f["cv"] is not None:
                    e = c.cp[int(f["cv"])]  # type: ignore[arg-type]
                    v = e[1] if e[0] != 8 else c.cp[e[1]][1]  # type: ignore[index]
                self.statics[(norm, str(f["name"]))] = v
        m = c.methods.get(("<clinit>", "()V"))
        if m and m["code"]:
            try:
                self.run(c, m, [])
            except (UnsupportedOpcodeError, JavaThrow, RecursionError) as exc:
                self.errors[norm] = f"{type(exc).__name__}: {getattr(exc, 'cls', exc)}"
        self.init_state[norm] = "done"

    def get_static(self, cname: str, fname: str) -> object:
        norm = cname.replace(".", "/")
        if norm == "java/nio/ByteOrder":
            if fname == "LITTLE_ENDIAN":
                o = JObj("java/nio/ByteOrder")
                o.fields["order"] = "<"
                return o
            if fname == "BIG_ENDIAN":
                o = JObj("java/nio/ByteOrder")
                o.fields["order"] = ">"
                return o
        if norm == "java/nio/charset/StandardCharsets":
            cmap = {"UTF_8": "utf-8", "ISO_8859_1": "latin-1", "US_ASCII": "ascii", "UTF_16LE": "utf-16-le", "UTF_16BE": "utf-16-be"}
            if fname in cmap:
                o = JObj("java/nio/charset/Charset")
                o.fields["name"] = cmap[fname]
                return o
        if norm == "java/util/Locale" and fname == "ROOT":
            return JObj("java/util/Locale")
        k: Optional[str] = norm
        while k:
            self.ensure_init(k)
            if (k, fname) in self.statics:
                return self.statics[(k, fname)]
            c = self.cls(k)
            if not c:
                break
            k = c.super
        return None

    def set_static(self, cname: str, fname: str, v: object) -> None:
        k: Optional[str] = cname.replace(".", "/")
        while k:
            if (k, fname) in self.statics:
                self.statics[(k, fname)] = v
                return
            c = self.cls(k)
            if not c:
                break
            k = c.super
        self.statics[(cname.replace(".", "/"), fname)] = v

    def memberref(self, c: ParsedClass, idx: int) -> tuple[str, str, str]:
        e = c.cp[idx]  # type: ignore[index]
        owner = str(c.cp[c.cp[e[1]][1]][1])  # type: ignore[index]
        nt = c.cp[e[2]]  # type: ignore[index]
        return owner, str(c.cp[nt[1]][1]), str(c.cp[nt[2]][1])  # type: ignore[index]

    def _member_info(self, c: ParsedClass, idx: int) -> tuple[str, str, str, int, str]:
        key = (c.name, idx)
        info = self._member_cache.get(key)
        if info is None:
            ow, nm, ds = self.memberref(c, idx)
            if ds.startswith("("):
                ats, ret = arg_types(ds)
                n_args = len(ats)
            else:
                n_args = 0
                ret = ds
            info = (ow, nm, ds, n_args, ret)
            self._member_cache[key] = info
        return info

    def ldc(self, c: ParsedClass, idx: int) -> object:
        key = (c.name, idx)
        cached = self._ldc_cache.get(key, _MISSING)
        if cached is not _MISSING:
            return cached
        e = c.cp[idx]  # type: ignore[index]
        tag = e[0]
        res: object
        if tag in (3, 4, 5, 6):
            res = e[1]
        elif tag == 8:
            res = c.cp[e[1]][1]  # type: ignore[index]
        elif tag == 7:
            o = JObj("java/lang/Class")
            o.fields["name"] = str(c.cp[e[1]][1])  # type: ignore[index]
            res = o
        elif tag == 16:
            o = JObj("java/lang/invoke/MethodType")
            o.fields["desc"] = str(c.cp[e[1]][1])  # type: ignore[index]
            res = o
        elif tag == 15:
            ref_kind = int(e[1])
            ref_owner, ref_name, ref_desc = self.memberref(c, int(e[2]))
            mh = JObj("java/lang/invoke/MethodHandle")
            mh.fields.update(
                mh_tag=ref_kind,
                mh_kind="static" if ref_kind == 6 else "virtual",
                mh_owner=ref_owner,
                mh_name=ref_name,
                mh_desc=ref_desc,
            )
            res = mh
        else:
            raise UnsupportedOpcodeError(f"ldc tag {tag}")
        self._ldc_cache[key] = res
        return res

    @staticmethod
    def _coerce_arg(desc_t: str, val: object) -> object:
        if val is None:
            return None
        if desc_t == "J" and not isinstance(val, L):
            return L(int(val))
        if desc_t == "D" and not isinstance(val, D):
            return D(float(val))
        if desc_t == "F" and not isinstance(val, F):
            return F(float(val))
        return val

    def invoke(
        self,
        cname: str,
        name: str,
        desc: str,
        args: Sequence[object] = (),
        recv: Optional[object] = None,
    ) -> object:
        owner = cname.replace(".", "/")
        atypes, _ = arg_types(desc)
        arg_list = [
            self._coerce_arg(atypes[i], v) if i < len(atypes) else v
            for i, v in enumerate(args)
        ]
        if recv is None:
            handler = self._static_handlers.get((owner, name, desc))
            if handler is not None:
                return handler(self, None, arg_list)
            self.ensure_init(owner)
            return self.call(owner, name, desc, arg_list)
        target = recv.cls if isinstance(recv, JObj) else owner
        v_handler = self._virtual_handlers.get((target, name, desc)) or self._virtual_handlers.get((owner, name, desc))
        if v_handler is not None:
            return v_handler(self, recv, arg_list)
        c, m = self.find_method(target, name, desc)
        if c is not None and m is not None and m["code"]:
            return self.run(c, m, [recv] + arg_list)
        return self.jdk_method(recv, owner, name, desc, arg_list)

    def invoke_static_builtin(self, owner: str, name: str, desc: str, args: list[object]) -> object:
        handler = self._static_handlers.get((owner, name, desc))
        if handler is not None:
            return handler(self, None, args)
        if owner == "java/lang/Class" and name == "forName":
            o = JObj("java/lang/Class")
            o.fields["name"] = str(args[0]).replace(".", "/")
            return o
        if owner == "java/lang/invoke/MethodType" and name == "fromMethodDescriptorString":
            o = JObj("java/lang/invoke/MethodType")
            o.fields["desc"] = str(args[0])
            return o
        if owner == "java/lang/Integer" and name == "parseInt":
            try:
                radix = int(args[1]) if len(args) > 1 else 10
                return i32(int(str(args[0]), radix))
            except ValueError:
                raise JavaThrow("java/lang/NumberFormatException", message=str(args[0]))
        if owner == "java/lang/Long" and name == "parseLong":
            try:
                radix = int(args[1]) if len(args) > 1 else 10
                return i64(int(str(args[0]), radix))
            except ValueError:
                raise JavaThrow("java/lang/NumberFormatException", message=str(args[0]))
        if owner == "java/lang/Double":
            if name == "longBitsToDouble":
                return D(struct.unpack("<d", struct.pack("<q", int(args[0])))[0])
            if name in ("doubleToRawLongBits", "doubleToLongBits"):
                return L(struct.unpack("<q", struct.pack("<d", float(args[0])))[0])
            if name == "valueOf":
                return D(float(args[0]))
        if owner == "java/lang/Float":
            if name == "intBitsToFloat":
                return F(struct.unpack("<f", struct.pack("<i", int(args[0])))[0])
            if name in ("floatToRawIntBits", "floatToIntBits"):
                return struct.unpack("<i", struct.pack("<f", float(args[0])))[0]
            if name == "valueOf":
                return F(float(args[0]))
        if owner == "java/lang/Math":
            fn = {
                "abs": abs,
                "sqrt": math.sqrt,
                "floor": math.floor,
                "ceil": math.ceil,
                "sin": math.sin,
                "cos": math.cos,
            }.get(name)
            if name in ("max", "min"):
                v = (max if name == "max" else min)(args[0], args[1])  # type: ignore[arg-type]
                if desc.endswith("J"):
                    return L(v)
                return type(args[0])(v)
            if fn is not None:
                v = fn(args[0])  # type: ignore[arg-type]
                return D(v) if desc.endswith("D") else type(args[0])(v)
        if owner == "java/lang/String" and name == "valueOf":
            v0 = args[0]
            if desc.startswith("(C)"):
                return chr(int(v0))
            if desc.startswith("(Z)"):
                return "true" if v0 else "false"
            if v0 is None:
                return "null"
            return str(v0)
        if owner in ("java/lang/Integer", "java/lang/Long", "java/lang/Short", "java/lang/Byte", "java/lang/Character", "java/lang/Boolean") and name == "valueOf":
            return args[0]
        if owner == "java/lang/Long":
            if name == "rotateLeft":
                x = int(args[0]) & _MASK64
                d = int(args[1]) & 63
                return i64(((x << d) | (x >> (64 - d))) if d else x)
            if name == "rotateRight":
                x = int(args[0]) & _MASK64
                d = int(args[1]) & 63
                return i64(((x >> d) | (x << (64 - d))) if d else x)
        if owner == "java/lang/Integer":
            if name == "rotateLeft":
                x = int(args[0]) & _MASK32
                d = int(args[1]) & 31
                return i32(((x << d) | (x >> (32 - d))) if d else x)
            if name == "rotateRight":
                x = int(args[0]) & _MASK32
                d = int(args[1]) & 31
                return i32(((x >> d) | (x << (32 - d))) if d else x)
        if owner == "java/nio/ByteBuffer" and name == "allocateDirect":
            n = max(int(args[0]), 0)
            bb = JObj("java/nio/ByteBuffer")
            bb.fields["buf"] = bytearray(n)
            bb.fields["pos"] = 0
            bb.fields["order"] = ">"
            return bb
        if owner == "java/lang/System":
            if name == "getProperty":
                key = _as_py_str(args[0])
                default_val = _as_py_str(args[1]) if len(args) > 1 and args[1] is not None else None
                return self.sys_props.get(key, default_val)
            if name == "getenv":
                return self.env_vars.get(_as_py_str(args[0]))
            if name == "load":
                p = _as_py_str(args[0])
                blob = bytes(self.vfs_files.get(p, b""))
                self.loaded_libs.append((p, blob))
                return None
            if name == "arraycopy":
                src, spos, dst, dpos, length = args[0], int(args[1]), args[2], int(args[3]), int(args[4])
                if isinstance(src, JArr) and isinstance(dst, JArr) and length > 0:
                    dst.data[dpos:dpos + length] = src.data[spos:spos + length]
                return None
            if name == "identityHashCode":
                return i32(id(args[0]))
        if owner == "java/lang/Thread" and name == "currentThread":
            return JObj("java/lang/Thread")
        if owner == "java/lang/invoke/MethodHandles" and name == "lookup":
            lk = JObj("java/lang/invoke/MethodHandles$Lookup")
            lk.fields["lookup_cls"] = self._call_stack_classes[-1] if self._call_stack_classes else ""
            return lk
        if owner == "java/io/File" and name == "createTempFile":
            prefix = _as_py_str(args[0])
            suffix = _as_py_str(args[1]) if args[1] is not None else ".tmp"
            base_dir = "/vfs/tmp"
            if len(args) >= 3 and isinstance(args[2], JObj):
                base_dir = str(args[2].fields.get("path", base_dir)).rstrip("/\\")
            self._vfs_tmp_seq += 1
            path = f"{base_dir}/{prefix}{self._vfs_tmp_seq}{suffix}"
            self.vfs_files.setdefault(path, bytearray())
            fo = JObj("java/io/File")
            fo.fields["path"] = path
            return fo
        if owner == "javax/crypto/SecretKeyFactory" and name == "getInstance":
            o = JObj("javax/crypto/SecretKeyFactory")
            o.fields["alg"] = _as_py_str(args[0])
            return o
        if owner == "javax/crypto/Cipher" and name == "getInstance":
            o = JObj("javax/crypto/Cipher")
            o.fields["alg"] = _as_py_str(args[0])
            return o
        raise UnsupportedOpcodeError(f"static {owner}.{name}{desc}")

    def call(self, c_owner: str, name: str, desc: str, args: list[object], virtual_recv: Optional[object] = None) -> object:
        handler = self._static_handlers.get((c_owner, name, desc))
        if handler is not None:
            return handler(self, virtual_recv, args)
        c, m = self.find_method(c_owner, name, desc)
        if not m or not m["code"] or c is None:
            return self.invoke_static_builtin(c_owner, name, desc, args)
        return self.run(c, m, args)

    def run(self, c: ParsedClass, m: dict[str, object], args: list[object]) -> object:
        cname = c.name
        key = (cname, str(m["name"]), str(m["desc"]))
        comp = self._compiled.get(key)
        if comp is None:
            code = m["code"]
            assert isinstance(code, (bytes, bytearray))
            comp = compile_bytecode(bytes(code), m["exc"])  # type: ignore[arg-type]
            self._compiled[key] = comp
        insns, exc_table = comp
        loc: list[object] = [None] * (int(m["maxl"]) + 2)
        i = 0
        for arg in args:
            loc[i] = arg
            i += 2 if isinstance(arg, (L, D)) else 1
        stack: list[object] = []
        push = stack.append
        pop = stack.pop
        cp = c.cp
        ip = 0
        steps = self.steps
        max_steps = self.max_steps
        ldc_cache = self._ldc_cache
        member_cache = self._member_cache
        cp_cls_cache = self._cp_cls_cache
        indy_desc_cache = self._indy_desc_cache
        init_state = self.init_state
        vhandlers = self._virtual_handlers
        _L = L
        _D = D
        _F = F
        _MISSING_ = _MISSING
        _M32 = _MASK32
        _S32 = _SIGN32
        _O32 = _OFF32
        _M64 = _MASK64
        _S64 = _SIGN64
        _O64 = _OFF64
        _def_prims = DEFAULT_PRIMITIVES
        _newarr_t = _NEWARR_TYPES
        _i32 = i32
        _i64 = i64
        _f32 = f32
        _d2i = d2i
        _d2l = d2l
        _idiv = idiv
        _irem = irem
        _fdiv = fdiv
        _fmod = math.fmod
        _nan = math.nan
        _JObj = JObj
        _JArr = JArr
        _JavaThrow = JavaThrow
        _isinst = isinstance

        self._call_stack_classes.append(cname)
        try:
            while True:
                try:
                    while True:
                        steps += 1
                        if steps > max_steps:
                            self.steps = steps
                            raise UnsupportedOpcodeError("step budget")
                        if ip < 0:
                            self.steps = steps
                            raise UnsupportedOpcodeError(f"bad ip {ip}")
                        op, a0, a1, npc = insns[ip]

                        if op < 0x57:
                            if op < 0x2E:
                                if op >= 0x1A:
                                    push(loc[(op - 0x1A) & 3])
                                elif op >= 0x15:
                                    push(loc[a0])  # type: ignore[index]
                                elif op >= 0x12:
                                    ck = (cname, a0)
                                    cv = ldc_cache.get(ck, _MISSING_)  # type: ignore[arg-type]
                                    if cv is _MISSING_:
                                        cv = self.ldc(c, a0)  # type: ignore[arg-type]
                                    push(cv)
                                elif op >= 0x10:
                                    push(a0)
                                elif op >= 0x02:
                                    if op <= 0x08:
                                        push(op - 3)
                                    elif op <= 0x0A:
                                        push(_L(op - 9))
                                    elif op <= 0x0D:
                                        push(_F(float(op - 0x0B)))
                                    else:
                                        push(_D(float(op - 0x0E)))
                                elif op == 0x01:
                                    push(None)
                            elif op < 0x36:
                                idx = int(pop())
                                arr = pop()
                                if arr is None:
                                    raise _JavaThrow("java/lang/NullPointerException")
                                if not _isinst(arr, _JArr) or not (0 <= idx < len(arr.data)):
                                    raise _JavaThrow("java/lang/ArrayIndexOutOfBoundsException")
                                push(arr.data[idx])
                            elif op < 0x3B:
                                loc[a0] = pop()  # type: ignore[index]
                            elif op < 0x4F:
                                loc[(op - 0x3B) & 3] = pop()
                            else:
                                v = pop()
                                idx = int(pop())
                                arr = pop()
                                if arr is None:
                                    raise _JavaThrow("java/lang/NullPointerException")
                                if not _isinst(arr, _JArr) or not (0 <= idx < len(arr.data)):
                                    raise _JavaThrow("java/lang/ArrayIndexOutOfBoundsException")
                                if op == 0x54:
                                    v = ((int(v) + 128) & 0xFF) - 128
                                elif op == 0x55:
                                    v = int(v) & 0xFFFF
                                elif op == 0x56:
                                    v = ((int(v) + 32768) & 0xFFFF) - 32768
                                arr.data[idx] = v
                        elif op < 0x85:
                            if op < 0x60:
                                if op == 0x59:
                                    push(stack[-1])
                                elif op == 0x57:
                                    pop()
                                elif op == 0x58:
                                    v = pop()
                                    if not _isinst(v, (_L, _D)):
                                        pop()
                                elif op == 0x5F:
                                    v1 = pop(); v2 = pop(); push(v1); push(v2)
                                elif op == 0x5A:
                                    v1 = pop(); v2 = pop(); push(v1); push(v2); push(v1)
                                elif op == 0x5B:
                                    v1 = pop(); v2 = pop()
                                    if _isinst(v2, (_L, _D)):
                                        push(v1); push(v2); push(v1)
                                    else:
                                        v3 = pop(); push(v1); push(v3); push(v2); push(v1)
                                elif op == 0x5C:
                                    v1 = stack[-1]
                                    if _isinst(v1, (_L, _D)):
                                        push(v1)
                                    else:
                                        push(stack[-2]); push(v1)
                                elif op == 0x5D:
                                    v1 = pop()
                                    if _isinst(v1, (_L, _D)):
                                        v2 = pop(); push(v1); push(v2); push(v1)
                                    else:
                                        v2 = pop(); v3 = pop(); push(v2); push(v1); push(v3); push(v2); push(v1)
                                else:
                                    v1 = pop()
                                    if _isinst(v1, (_L, _D)):
                                        v2 = pop()
                                        if _isinst(v2, (_L, _D)):
                                            push(v1); push(v2); push(v1)
                                        else:
                                            v3 = pop(); push(v1); push(v3); push(v2); push(v1)
                                    else:
                                        v2 = pop(); v3 = pop()
                                        if _isinst(v3, (_L, _D)):
                                            push(v2); push(v1); push(v3); push(v2); push(v1)
                                        else:
                                            v4 = pop(); push(v2); push(v1); push(v4); push(v3); push(v2); push(v1)
                            elif op == 0x84:
                                r = (loc[a0] + a1) & _M32  # type: ignore[index,operator]
                                loc[a0] = r - _O32 if r & _S32 else r  # type: ignore[index]
                            elif op < 0x74:
                                b = pop(); x = pop()
                                if op == 0x60:
                                    r = (x + b) & _M32; push(r - _O32 if r & _S32 else r)  # type: ignore[operator]
                                elif op == 0x61:
                                    r = (x + b) & _M64; push(_L(r - _O64 if r & _S64 else r))  # type: ignore[operator]
                                elif op == 0x64:
                                    r = (x - b) & _M32; push(r - _O32 if r & _S32 else r)  # type: ignore[operator]
                                elif op == 0x65:
                                    r = (x - b) & _M64; push(_L(r - _O64 if r & _S64 else r))  # type: ignore[operator]
                                elif op == 0x68:
                                    r = (x * b) & _M32; push(r - _O32 if r & _S32 else r)  # type: ignore[operator]
                                elif op == 0x69:
                                    r = (x * b) & _M64; push(_L(r - _O64 if r & _S64 else r))  # type: ignore[operator]
                                elif op == 0x62:
                                    push(_f32(float(x) + float(b)))
                                elif op == 0x63:
                                    push(_D(float(x) + float(b)))
                                elif op == 0x66:
                                    push(_f32(float(x) - float(b)))
                                elif op == 0x67:
                                    push(_D(float(x) - float(b)))
                                elif op == 0x6A:
                                    push(_f32(float(x) * float(b)))
                                elif op == 0x6B:
                                    push(_D(float(x) * float(b)))
                                elif op == 0x6C:
                                    push(_i32(_idiv(int(x), int(b))))
                                elif op == 0x6D:
                                    push(_i64(_idiv(int(x), int(b))))
                                elif op == 0x6E:
                                    push(_f32(_fdiv(float(x), float(b))))
                                elif op == 0x6F:
                                    push(_D(_fdiv(float(x), float(b))))
                                elif op == 0x70:
                                    push(_i32(_irem(int(x), int(b))))
                                elif op == 0x71:
                                    push(_i64(_irem(int(x), int(b))))
                                else:
                                    fb = float(b)
                                    push((_F if op == 0x72 else _D)(_fmod(float(x), fb) if fb else _nan))
                            elif op < 0x78:
                                v = pop()
                                if op == 0x74:
                                    r = (-v) & _M32; push(r - _O32 if r & _S32 else r)  # type: ignore[operator]
                                elif op == 0x75:
                                    r = (-v) & _M64; push(_L(r - _O64 if r & _S64 else r))  # type: ignore[operator]
                                elif op == 0x76:
                                    push(_F(-float(v)))
                                else:
                                    push(_D(-float(v)))
                            else:
                                b = pop(); x = pop()
                                if op == 0x7E:
                                    r = (x & b) & _M32; push(r - _O32 if r & _S32 else r)  # type: ignore[operator]
                                elif op == 0x7F:
                                    r = (x & b) & _M64; push(_L(r - _O64 if r & _S64 else r))  # type: ignore[operator]
                                elif op == 0x80:
                                    r = (x | b) & _M32; push(r - _O32 if r & _S32 else r)  # type: ignore[operator]
                                elif op == 0x81:
                                    r = (x | b) & _M64; push(_L(r - _O64 if r & _S64 else r))  # type: ignore[operator]
                                elif op == 0x82:
                                    r = (x ^ b) & _M32; push(r - _O32 if r & _S32 else r)  # type: ignore[operator]
                                elif op == 0x83:
                                    r = (x ^ b) & _M64; push(_L(r - _O64 if r & _S64 else r))  # type: ignore[operator]
                                elif op == 0x78:
                                    r = (x << (b & 31)) & _M32; push(r - _O32 if r & _S32 else r)  # type: ignore[operator]
                                elif op == 0x79:
                                    r = (x << (b & 63)) & _M64; push(_L(r - _O64 if r & _S64 else r))  # type: ignore[operator]
                                elif op == 0x7A:
                                    r = (x >> (b & 31)) & _M32; push(r - _O32 if r & _S32 else r)  # type: ignore[operator]
                                elif op == 0x7B:
                                    r = (x >> (b & 63)) & _M64; push(_L(r - _O64 if r & _S64 else r))  # type: ignore[operator]
                                elif op == 0x7C:
                                    r = ((x & _M32) >> (b & 31)) & _M32; push(r - _O32 if r & _S32 else r)  # type: ignore[operator]
                                else:
                                    r = ((x & _M64) >> (b & 63)) & _M64; push(_L(r - _O64 if r & _S64 else r))  # type: ignore[operator]
                        elif op < 0xAC:
                            if op < 0x99:
                                if op < 0x94:
                                    v = pop()
                                    if op == 0x85:
                                        push(_L(int(v)))
                                    elif op == 0x88:
                                        push(_i32(int(v)))
                                    elif op == 0x91:
                                        push(((int(v) + 128) & 0xFF) - 128)
                                    elif op == 0x92:
                                        push(int(v) & 0xFFFF)
                                    elif op == 0x93:
                                        push(((int(v) + 32768) & 0xFFFF) - 32768)
                                    elif op in (0x86, 0x89, 0x90):
                                        push(_f32(float(v)))
                                    elif op in (0x87, 0x8A, 0x8D):
                                        push(_D(float(v)))
                                    elif op in (0x8B, 0x8E):
                                        push(_d2i(float(v)))
                                    else:
                                        push(_d2l(float(v)))
                                elif op == 0x94:
                                    b = pop(); x = pop(); push((x > b) - (x < b))  # type: ignore[operator]
                                else:
                                    b = float(pop()); x = float(pop())
                                    if x != x or b != b:
                                        push(-1 if op in (0x95, 0x97) else 1)
                                    else:
                                        push((x > b) - (x < b))
                            elif op < 0x9F:
                                v = pop()
                                if (
                                    (op == 0x99 and v == 0)
                                    or (op == 0x9A and v != 0)
                                    or (op == 0x9B and v < 0)  # type: ignore[operator]
                                    or (op == 0x9C and v >= 0)  # type: ignore[operator]
                                    or (op == 0x9D and v > 0)  # type: ignore[operator]
                                    or (op == 0x9E and v <= 0)  # type: ignore[operator]
                                ):
                                    npc = a0  # type: ignore[assignment]
                            elif op < 0xA5:
                                b = pop(); x = pop()
                                if (
                                    (op == 0x9F and x == b)
                                    or (op == 0xA0 and x != b)
                                    or (op == 0xA1 and x < b)  # type: ignore[operator]
                                    or (op == 0xA2 and x >= b)  # type: ignore[operator]
                                    or (op == 0xA3 and x > b)  # type: ignore[operator]
                                    or (op == 0xA4 and x <= b)  # type: ignore[operator]
                                ):
                                    npc = a0  # type: ignore[assignment]
                            elif op == 0xA7:
                                npc = a0  # type: ignore[assignment]
                            elif op in (0xA5, 0xA6):
                                b = pop(); x = pop()
                                if (x is b) == (op == 0xA5):
                                    npc = a0  # type: ignore[assignment]
                            elif op == 0xAA:
                                v = int(pop())
                                dflt_ip, lo, offs_ips = a0  # type: ignore[misc]
                                npc = offs_ips[v - lo] if lo <= v < a1 else dflt_ip
                            elif op == 0xAB:
                                v = int(pop())
                                dflt_ip, pairs_ips = a0  # type: ignore[misc]
                                npc = pairs_ips.get(v, dflt_ip)
                            else:
                                self.steps = steps
                                raise UnsupportedOpcodeError(f"opcode 0x{op:x}")
                        else:
                            if op <= 0xB0:
                                self.steps = steps
                                return pop()
                            if op == 0xB1:
                                self.steps = steps
                                return None
                            if op <= 0xB9:
                                mk = (cname, a0)
                                info = member_cache.get(mk)  # type: ignore[arg-type]
                                if info is None:
                                    info = self._member_info(c, a0)  # type: ignore[arg-type]
                                ow, nm, ds, n_args, ret = info
                                if op == 0xB2:
                                    self.steps = steps
                                    push(self.get_static(ow, nm))
                                    steps = self.steps
                                elif op == 0xB3:
                                    v = pop()
                                    self.steps = steps
                                    if ow not in init_state:
                                        self.ensure_init(ow)
                                    self.set_static(ow, nm, v)
                                    steps = self.steps
                                elif op == 0xB4:
                                    o = pop()
                                    if o is None:
                                        raise _JavaThrow("java/lang/NullPointerException")
                                    push(o.fields.get(nm, _def_prims.get(ds, None)))
                                elif op == 0xB5:
                                    v = pop(); o = pop()
                                    if o is None:
                                        raise _JavaThrow("java/lang/NullPointerException")
                                    o.fields[nm] = v
                                elif op == 0xB8:
                                    if n_args:
                                        args_ = stack[-n_args:]
                                        del stack[-n_args:]
                                    else:
                                        args_ = []
                                    self.steps = steps
                                    if ow not in init_state:
                                        self.ensure_init(ow)
                                    r = self.call(ow, nm, ds, args_)
                                    steps = self.steps
                                    if ret != "V":
                                        push(r)
                                else:
                                    if n_args:
                                        args_ = stack[-n_args:]
                                        del stack[-n_args:]
                                    else:
                                        args_ = []
                                    recv = pop()
                                    if recv is None:
                                        raise _JavaThrow("java/lang/NullPointerException")
                                    if _isinst(recv, _JArr) and nm == "clone":
                                        cloned = _JArr(recv.et, len(recv.data))
                                        cloned.data = list(recv.data)
                                        r = cloned
                                    else:
                                        target = recv.cls if _isinst(recv, _JObj) and op != 0xB7 else ow
                                        vh = vhandlers.get((target, nm, ds)) or vhandlers.get((ow, nm, ds))
                                        self.steps = steps
                                        if vh is not None:
                                            r = vh(self, recv, args_)
                                        else:
                                            cc, mm = self.find_method(target, nm, ds)
                                            if cc is not None and mm is not None and mm["code"]:
                                                r = self.run(cc, mm, [recv] + args_)
                                            else:
                                                r = self.jdk_method(recv, ow, nm, ds, args_)
                                        steps = self.steps
                                        if op == 0xB7 and ow == "java/lang/String" and nm == "<init>" and _isinst(recv, _JObj) and "str_val" in recv.fields:
                                            sval = str(recv.fields["str_val"])
                                            for si in range(len(stack)):
                                                if stack[si] is recv:
                                                    stack[si] = sval
                                            for li in range(len(loc)):
                                                if loc[li] is recv:
                                                    loc[li] = sval
                                    if ret != "V":
                                        push(r)
                            elif op == 0xBA:
                                idk = (cname, a0)
                                idesc = indy_desc_cache.get(idk)  # type: ignore[arg-type]
                                if idesc is None:
                                    idesc = arg_types(str(cp[cp[cp[a0][2]][2]][1]))  # type: ignore[index]
                                    indy_desc_cache[idk] = idesc  # type: ignore[arg-type]
                                ats, ret = idesc
                                n_args = len(ats)
                                if n_args:
                                    args_ = stack[-n_args:]
                                    del stack[-n_args:]
                                else:
                                    args_ = []
                                concat_res = self._try_string_concat_indy(c, a0, args_, ats)  # type: ignore[arg-type]
                                if concat_res is not None:
                                    push(concat_res)
                                else:
                                    self.steps = steps
                                    kind_, owner_, name_, desc_ = self.link_indy(c, a0)  # type: ignore[arg-type]
                                    if kind_ == "virtual":
                                        recv_ = args_[0]
                                        if recv_ is None:
                                            raise _JavaThrow("java/lang/NullPointerException")
                                        tgt_ = recv_.cls if _isinst(recv_, _JObj) else owner_
                                        vh_ = vhandlers.get((tgt_, name_, desc_)) or vhandlers.get((owner_, name_, desc_))
                                        if vh_ is not None:
                                            r = vh_(self, recv_, args_[1:])
                                        else:
                                            cc_, mm_ = self.find_method(tgt_, name_, desc_)
                                            if cc_ is not None and mm_ is not None and mm_["code"]:
                                                r = self.run(cc_, mm_, [recv_] + args_[1:])
                                            else:
                                                r = self.jdk_method(recv_, owner_, name_, desc_, args_[1:])
                                    else:
                                        if owner_ not in init_state:
                                            self.ensure_init(owner_)
                                        r = self.call(owner_, name_, desc_, args_)
                                    steps = self.steps
                                    if ret != "V":
                                        push(r)
                            elif op == 0xBB:
                                ck = (cname, a0)
                                name = cp_cls_cache.get(ck)  # type: ignore[arg-type]
                                if name is None:
                                    name = str(cp[cp[a0][1]][1])  # type: ignore[index]
                                    cp_cls_cache[ck] = name  # type: ignore[arg-type]
                                if name not in init_state:
                                    self.steps = steps
                                    self.ensure_init(name)
                                    steps = self.steps
                                push(_JObj(name))
                            elif op == 0xBC:
                                n = int(pop())
                                if n < 0:
                                    raise _JavaThrow("java/lang/NegativeArraySizeException")
                                push(_JArr(_newarr_t[a0], n))  # type: ignore[index]
                            elif op == 0xBD:
                                n = int(pop())
                                if n < 0:
                                    raise _JavaThrow("java/lang/NegativeArraySizeException")
                                push(_JArr("L", n))
                            elif op == 0xBE:
                                arr = pop()
                                if arr is None:
                                    raise _JavaThrow("java/lang/NullPointerException")
                                push(len(arr.data))
                            elif op == 0xBF:
                                ex = pop()
                                if _isinst(ex, _JObj):
                                    msg = str(ex.fields.get("detailMessage", "")) if ex.fields.get("detailMessage") is not None else ""
                                    raise _JavaThrow(ex.cls, obj=ex, message=msg)
                                raise _JavaThrow("java/lang/Throwable")
                            elif op == 0xC0:
                                pass
                            elif op == 0xC1:
                                ck = (cname, a0)
                                tname = cp_cls_cache.get(ck)  # type: ignore[arg-type]
                                if tname is None:
                                    tname = str(cp[cp[a0][1]][1])  # type: ignore[index]
                                    cp_cls_cache[ck] = tname  # type: ignore[arg-type]
                                v = pop()
                                if v is None:
                                    push(0)
                                elif _isinst(v, _JObj):
                                    push(1 if self.is_assignable(tname, v.cls) else 0)
                                elif _isinst(v, str):
                                    push(1 if tname in ("java/lang/String", "java/lang/Object", "java/lang/CharSequence") else 0)
                                elif _isinst(v, _JArr):
                                    push(1 if tname in ("java/lang/Object", f"[{v.et}") else 0)
                                else:
                                    push(1)
                            elif op in (0xC2, 0xC3):
                                pop()
                            elif op == 0xC6:
                                if pop() is None:
                                    npc = a0  # type: ignore[assignment]
                            elif op == 0xC7:
                                if pop() is not None:
                                    npc = a0  # type: ignore[assignment]
                            elif op == 0xC8:
                                npc = a0  # type: ignore[assignment]
                            elif op == 0xC5:
                                self.steps = steps
                                raise UnsupportedOpcodeError("multianewarray")
                            else:
                                self.steps = steps
                                raise UnsupportedOpcodeError(f"opcode 0x{op:x}")

                        ip = npc
                except _JavaThrow as jt:
                    self.steps = steps
                    handler_ip = -1
                    for s_ip, e_ip, h_ip, t in exc_table:
                        if s_ip <= ip < e_ip:
                            if t == 0:
                                handler_ip = h_ip
                                break
                            catch_cls = str(cp[cp[t][1]][1])  # type: ignore[index]
                            if self.is_assignable(catch_cls, jt.cls):
                                handler_ip = h_ip
                                break
                    if handler_ip < 0:
                        raise
                    stack.clear()
                    exc_obj = jt.obj if jt.obj is not None else _JObj(jt.cls)
                    if jt.message and "detailMessage" not in exc_obj.fields:
                        exc_obj.fields["detailMessage"] = jt.message
                    push(exc_obj)
                    ip = handler_ip
                    steps = self.steps
        finally:
            self.steps = steps
            self._call_stack_classes.pop()

    def _try_string_concat_indy(
        self,
        c: ParsedClass,
        idx: int,
        args: list[object],
        ats: list[str],
    ) -> Optional[str]:
        e = c.cp[idx]  # type: ignore[index]
        mref, bargs = c.bsm[int(e[1])]
        ref = c.cp[c.cp[mref][2]]  # type: ignore[index]
        owner = str(c.cp[c.cp[ref[1]][1]][1])  # type: ignore[index]
        mname = str(c.cp[c.cp[ref[2]][1]][1])  # type: ignore[index]
        if owner != "java/lang/invoke/StringConcatFactory" or mname != "makeConcatWithConstants":
            return None
        recipe = str(self.ldc(c, int(bargs[0])))
        consts = [self.ldc(c, int(x)) for x in bargs[1:]]
        parts: list[str] = []
        ai = 0
        ci = 0
        for ch in recipe:
            if ch == "\x01":
                val = args[ai]
                dt = ats[ai] if ai < len(ats) else "L"
                ai += 1
                if val is None:
                    parts.append("null")
                elif dt == "Z":
                    parts.append("true" if val else "false")
                elif dt == "C":
                    parts.append(chr(int(val)))
                else:
                    parts.append(str(val))
            elif ch == "\x02":
                cv = consts[ci]
                ci += 1
                parts.append("null" if cv is None else str(cv))
            else:
                parts.append(ch)
        return "".join(parts)

    def link_indy(self, c: ParsedClass, idx: int) -> tuple[str, str, str, str]:
        if idx in c.indy_cache:
            return c.indy_cache[idx]
        e = c.cp[idx]  # type: ignore[index]
        bi = int(e[1])
        nt = c.cp[e[2]]  # type: ignore[index]
        cs_name = str(c.cp[nt[1]][1])  # type: ignore[index]
        cs_desc = str(c.cp[nt[2]][1])  # type: ignore[index]
        mref, bargs = c.bsm[bi]
        ref = c.cp[c.cp[mref][2]]  # type: ignore[index]
        owner = str(c.cp[c.cp[ref[1]][1]][1])  # type: ignore[index]
        mname = str(c.cp[c.cp[ref[2]][1]][1])  # type: ignore[index]
        mdesc = str(c.cp[c.cp[ref[2]][2]][1])  # type: ignore[index]
        if owner.startswith("java/"):
            raise UnsupportedOpcodeError(f"indy via {owner}.{mname}")
        sargs: list[object] = []
        for x in bargs:
            ce = c.cp[x]  # type: ignore[index]
            tag = ce[0]
            if tag in (3, 4, 5, 6):
                sargs.append(ce[1])
            elif tag == 8:
                sargs.append(c.cp[ce[1]][1])  # type: ignore[index]
            elif tag == 7:
                o = JObj("java/lang/Class")
                o.fields["name"] = str(c.cp[ce[1]][1])  # type: ignore[index]
                sargs.append(o)
            elif tag == 16:
                o = JObj("java/lang/invoke/MethodType")
                o.fields["desc"] = str(c.cp[ce[1]][1])  # type: ignore[index]
                sargs.append(o)
            elif tag == 15:
                ref_kind = int(ce[1])
                ref_owner, ref_name, ref_desc = self.memberref(c, int(ce[2]))
                mh = JObj("java/lang/invoke/MethodHandle")
                mh.fields.update(
                    mh_tag=ref_kind,
                    mh_kind="static" if ref_kind == 6 else "virtual",
                    mh_owner=ref_owner,
                    mh_name=ref_name,
                    mh_desc=ref_desc,
                )
                sargs.append(mh)
            else:
                raise UnsupportedOpcodeError(f"bootstrap static arg tag {tag}")
        lookup = JObj("java/lang/invoke/MethodHandles$Lookup")
        mt = JObj("java/lang/invoke/MethodType")
        mt.fields["desc"] = cs_desc
        bc, bm = self.find_method(owner, mname, mdesc)
        if bc is None or bm is None or not bm["code"]:
            raise UnsupportedOpcodeError(f"bootstrap method {owner}.{mname} not found")
        cs = self.run(bc, bm, [lookup, cs_name, mt] + sargs)
        if not isinstance(cs, JObj) or not cs.items or not isinstance(cs.items[0], JObj) or "mh_kind" not in cs.items[0].fields:
            raise UnsupportedOpcodeError("bootstrap did not return a ConstantCallSite")
        mh = cs.items[0]
        res = (str(mh.fields["mh_kind"]), str(mh.fields["mh_owner"]), str(mh.fields["mh_name"]), str(mh.fields["mh_desc"]))
        c.indy_cache[idx] = res
        return res

    def _java_hash(self, obj: object) -> int:
        if obj is None:
            return 0
        if isinstance(obj, str):
            h = 0
            for ch in obj:
                h = (31 * h + ord(ch)) & _MASK32
            return i32(h)
        if isinstance(obj, L):
            u = int(obj) & _MASK64
            return i32(u ^ (u >> 32))
        if isinstance(obj, int):
            return i32(int(obj))
        if isinstance(obj, JObj):
            cc, mm = self.find_method(obj.cls, "hashCode", "()I")
            if cc is not None and mm is not None and mm["code"]:
                return i32(int(self.run(cc, mm, [obj])))
            return i32(id(obj))
        return i32(hash(obj))

    def _java_equals(self, a: object, b: object) -> bool:
        if a is b:
            return True
        if a is None or b is None:
            return False
        if isinstance(a, int) and isinstance(b, int):
            if isinstance(a, L) != isinstance(b, L):
                return False
            return int(a) == int(b)
        if isinstance(a, JObj):
            cc, mm = self.find_method(a.cls, "equals", "(Ljava/lang/Object;)Z")
            if cc is not None and mm is not None and mm["code"]:
                return bool(self.run(cc, mm, [a, b]))
        return a == b

    def jdk_method(self, recv: object, owner: str, name: str, desc: str, args: list[object]) -> object:
        vh = self._virtual_handlers.get((owner, name, desc))
        if vh is not None:
            return vh(self, recv, args)
        if isinstance(recv, JArr) and name == "clone":
            cloned = JArr(recv.et, len(recv.data))
            cloned.data = list(recv.data)
            return cloned
        if isinstance(recv, int) and name in ("intValue", "longValue", "shortValue", "byteValue", "booleanValue", "charValue"):
            return recv
        if isinstance(recv, float) and name in ("floatValue", "doubleValue"):
            return recv
        if isinstance(recv, JObj):
            rc = recv.cls
            if rc == "java/lang/Class":
                cls_name = str(recv.fields.get("name", ""))
                if name == "getClassLoader":
                    return JObj("java/lang/ClassLoader")
                if name == "getName":
                    return cls_name.replace("/", ".")
                if name == "getResourceAsStream":
                    res_path = _as_py_str(args[0])
                    if not res_path.startswith("/") and "/" in cls_name:
                        res_path = cls_name.rsplit("/", 1)[0] + "/" + res_path
                    raw = self.read_resource(res_path)
                    if raw is None:
                        return None
                    bis = JObj("java/io/ByteArrayInputStream")
                    bis.fields["data"] = raw
                    bis.fields["pos"] = 0
                    return bis
                if name == "getAnnotation":
                    if args and isinstance(args[0], JObj):
                        ann_name = str(args[0].fields.get("name", "")).replace(".", "/")
                        anns = self.annotations(cls_name)
                        if ann_name in anns:
                            o = JObj(ann_name)
                            o.fields.update(anns[ann_name])
                            return o
                    return None
            elif rc == "java/lang/invoke/MethodHandles$Lookup":
                if name == "lookupClass":
                    co = JObj("java/lang/Class")
                    co.fields["name"] = str(recv.fields.get("lookup_cls", ""))
                    return co
                if name in ("findVirtual", "findStatic"):
                    mh = JObj("java/lang/invoke/MethodHandle")
                    mh.fields.update(
                        mh_kind="virtual" if name == "findVirtual" else "static",
                        mh_owner=args[0].fields["name"],  # type: ignore[attr-defined]
                        mh_name=args[1],
                        mh_desc=args[2].fields["desc"],  # type: ignore[attr-defined]
                    )
                    return mh
            elif rc == "java/lang/invoke/MethodHandle" and name == "asType":
                return recv
            elif rc == "java/nio/ByteBuffer":
                if name == "order":
                    if args and isinstance(args[0], JObj):
                        recv.fields["order"] = str(args[0].fields.get("order", ">"))
                    return recv
                if name == "clear":
                    recv.fields["pos"] = 0
                    return recv
                if name == "putInt":
                    buf: bytearray = recv.fields["buf"]  # type: ignore[assignment]
                    pos = int(recv.fields["pos"])
                    ord_c = str(recv.fields.get("order", ">"))
                    struct.pack_into(f"{ord_c}i", buf, pos, i32(int(args[0])))
                    recv.fields["pos"] = pos + 4
                    return recv
                if name == "getInt":
                    buf = recv.fields["buf"]  # type: ignore[assignment]
                    pos = int(args[0]) if args else int(recv.fields["pos"])
                    ord_c = str(recv.fields.get("order", ">"))
                    val = struct.unpack_from(f"{ord_c}i", buf, pos)[0]
                    if not args:
                        recv.fields["pos"] = pos + 4
                    return val
                if name == "position":
                    if args:
                        recv.fields["pos"] = int(args[0])
                        return recv
                    return int(recv.fields["pos"])
            elif rc == "java/io/ByteArrayInputStream":
                raw_data: bytes = recv.fields.get("data", b"")  # type: ignore[assignment]
                pos = int(recv.fields.get("pos", 0))
                if name == "read":
                    if not args:
                        if pos >= len(raw_data):
                            return -1
                        recv.fields["pos"] = pos + 1
                        return raw_data[pos]
                    b_arr = args[0]
                    if len(args) >= 3:
                        off, length = int(args[1]), int(args[2])
                    else:
                        off, length = 0, len(b_arr.data) if isinstance(b_arr, JArr) else 0
                    if length <= 0:
                        return 0
                    if pos >= len(raw_data):
                        return -1
                    chunk = raw_data[pos:pos + length]
                    recv.fields["pos"] = pos + len(chunk)
                    if isinstance(b_arr, JArr):
                        lut = _SIGNED_BYTE_LUT
                        b_arr.data[off:off + len(chunk)] = [lut[bv] for bv in chunk]
                    return len(chunk)
                if name == "close":
                    return None
            elif rc == "java/io/ByteArrayOutputStream":
                if name == "<init>":
                    recv.fields["buf"] = bytearray()
                    return None
                if name == "write":
                    buf_out: bytearray = recv.fields.setdefault("buf", bytearray())  # type: ignore[assignment]
                    if desc == "(I)V":
                        buf_out.append(int(args[0]) & 0xFF)
                    elif isinstance(args[0], JArr):
                        off = int(args[1]) if len(args) > 1 else 0
                        ln = int(args[2]) if len(args) > 2 else len(args[0].data) - off
                        buf_out.extend((int(args[0].data[off + k]) & 0xFF) for k in range(max(0, ln)))
                    return None
                if name == "toByteArray":
                    buf_out = recv.fields.get("buf", bytearray())
                    assert isinstance(buf_out, (bytes, bytearray))
                    out = JArr("B", len(buf_out))
                    out.data = [((b + 128) & 0xFF) - 128 for b in buf_out]
                    return out
                if name == "size":
                    buf_out = recv.fields.get("buf", bytearray())
                    return len(buf_out) if isinstance(buf_out, (bytes, bytearray)) else 0
                if name == "reset":
                    recv.fields["buf"] = bytearray()
                    return None
                if name in ("close", "flush"):
                    return None
            elif rc == "java/util/zip/Inflater":
                if name == "<init>":
                    nowrap = bool(args[0]) if args else False
                    recv.fields["dec"] = zlib.decompressobj(-zlib.MAX_WBITS if nowrap else zlib.MAX_WBITS)
                    return None
                if name == "end":
                    return None
            elif rc == "java/util/zip/InflaterInputStream":
                if name == "<init>":
                    recv.fields["src"] = args[0]
                    if len(args) > 1:
                        recv.fields["inf"] = args[1]
                    else:
                        default_inf = JObj("java/util/zip/Inflater")
                        default_inf.fields["dec"] = zlib.decompressobj(zlib.MAX_WBITS)
                        recv.fields["inf"] = default_inf
                    recv.fields["buf_sz"] = int(args[2]) if len(args) > 2 else 512
                    recv.fields["pending"] = bytearray()
                    recv.fields["eof"] = False
                    return None
                if name == "read":
                    pending: bytearray = recv.fields["pending"]  # type: ignore[assignment]
                    src_stream = recv.fields["src"]
                    inf_obj: JObj = recv.fields["inf"]  # type: ignore[assignment]
                    dec = inf_obj.fields["dec"]
                    buf_sz = max(int(recv.fields.get("buf_sz", 4096)), 65536)
                    while len(pending) == 0 and not recv.fields["eof"]:
                        if getattr(dec, "eof", False):
                            recv.fields["eof"] = True
                            break
                        fast_read = src_stream.fields.get("_fast_read_bytes") if isinstance(src_stream, JObj) else None
                        if callable(fast_read):
                            enc_bytes = fast_read(buf_sz)
                            if not enc_bytes:
                                tail = dec.flush()  # type: ignore[attr-defined]
                                if tail:
                                    pending.extend(tail)
                                recv.fields["eof"] = True
                                break
                            out_chunk = dec.decompress(enc_bytes)  # type: ignore[attr-defined]
                            if out_chunk:
                                pending.extend(out_chunk)
                            continue
                        tmp_arr = JArr("B", buf_sz)
                        src_cls = src_stream.cls if isinstance(src_stream, JObj) else "java/io/InputStream"
                        vh_r = self._virtual_handlers.get((src_cls, "read", "([BII)I"))
                        if vh_r is not None:
                            n_read = int(vh_r(self, src_stream, [tmp_arr, 0, buf_sz]))
                        else:
                            cc_r, mm_r = self.find_method(src_cls, "read", "([BII)I")
                            if cc_r is not None and mm_r is not None and mm_r["code"]:
                                n_read = int(self.run(cc_r, mm_r, [src_stream, tmp_arr, 0, buf_sz]))
                            else:
                                n_read = int(self.jdk_method(src_stream, src_cls, "read", "([BII)I", [tmp_arr, 0, buf_sz]))
                        if n_read <= 0:
                            tail = dec.flush()  # type: ignore[attr-defined]
                            if tail:
                                pending.extend(tail)
                            recv.fields["eof"] = True
                            break
                        enc_bytes = bytes((int(b) & 0xFF) for b in tmp_arr.data[:n_read])
                        out_chunk = dec.decompress(enc_bytes)  # type: ignore[attr-defined]
                        if out_chunk:
                            pending.extend(out_chunk)
                    if not args:
                        if not pending:
                            return -1
                        b0 = pending[0]
                        del pending[0]
                        return b0
                    b_arr = args[0]
                    if len(args) >= 3:
                        off, length = int(args[1]), int(args[2])
                    else:
                        off, length = 0, len(b_arr.data) if isinstance(b_arr, JArr) else 0
                    if length <= 0:
                        return 0
                    if not pending:
                        return -1
                    take = min(length, len(pending))
                    chunk = bytes(pending[:take])
                    del pending[:take]
                    if isinstance(b_arr, JArr):
                        lut = _SIGNED_BYTE_LUT
                        b_arr.data[off:off + take] = [lut[bv] for bv in chunk]
                    return take
                if name == "close":
                    src_stream = recv.fields.get("src")
                    if isinstance(src_stream, JObj):
                        self.invoke(src_stream.cls, "close", "()V", [], recv=src_stream)
                    return None
            elif rc == "java/io/File":
                if name == "<init>":
                    if len(args) == 1:
                        recv.fields["path"] = _as_py_str(args[0])
                    elif len(args) == 2:
                        p = args[0].fields.get("path", "") if isinstance(args[0], JObj) else _as_py_str(args[0])
                        recv.fields["path"] = f"{str(p).rstrip('/\\')}/{_as_py_str(args[1])}"
                    return None
                if name == "getAbsolutePath":
                    return str(recv.fields.get("path", ""))
                if name == "mkdirs":
                    return 1
                if name == "deleteOnExit":
                    return None
                if name == "delete":
                    self.vfs_files.pop(str(recv.fields.get("path", "")), None)
                    return 1
            elif rc == "java/io/FileOutputStream":
                if name == "<init>":
                    fobj = args[0]
                    path = str(fobj.fields.get("path", "")) if isinstance(fobj, JObj) else _as_py_str(fobj)
                    recv.fields["path"] = path
                    self.vfs_files[path] = bytearray()
                    return None
                if name == "write":
                    path = str(recv.fields.get("path", ""))
                    dst_buf = self.vfs_files.setdefault(path, bytearray())
                    if desc == "(I)V":
                        dst_buf.append(int(args[0]) & 0xFF)
                    elif isinstance(args[0], JArr):
                        off = int(args[1]) if len(args) > 1 else 0
                        length = int(args[2]) if len(args) > 2 else (len(args[0].data) - off)
                        if length > 0:
                            dst_buf.extend((bv & 0xFF) for bv in args[0].data[off:off + length])
                    return None
                if name == "close":
                    return None
            elif rc == "java/io/InputStream" and name in ("<init>", "close"):
                return None
            elif rc in ("java/util/HashMap", "java/util/concurrent/ConcurrentHashMap"):
                if name == "<init>":
                    recv.fields.setdefault("buckets", {})
                    return None
                buckets: dict[int, list[tuple[object, object]]] = recv.fields.setdefault("buckets", {})  # type: ignore[assignment]
                if name == "get":
                    key = args[0]
                    h = self._java_hash(key)
                    for ek, ev in buckets.get(h, ()):
                        if self._java_equals(ek, key):
                            return ev
                    return None
                if name == "containsKey":
                    key = args[0]
                    h = self._java_hash(key)
                    for ek, _ev in buckets.get(h, ()):
                        if self._java_equals(ek, key):
                            return 1
                    return 0
                if name == "put":
                    key, val = args[0], args[1]
                    h = self._java_hash(key)
                    bkt = buckets.setdefault(h, [])
                    for idx, (ek, ev) in enumerate(bkt):
                        if self._java_equals(ek, key):
                            bkt[idx] = (ek, val)
                            return ev
                    bkt.append((key, val))
                    return None
                if name == "putIfAbsent":
                    key, val = args[0], args[1]
                    h = self._java_hash(key)
                    bkt = buckets.setdefault(h, [])
                    for ek, ev in bkt:
                        if self._java_equals(ek, key):
                            return ev
                    bkt.append((key, val))
                    return None
                if name == "remove":
                    key = args[0]
                    h = self._java_hash(key)
                    bkt = buckets.get(h)
                    if bkt is not None:
                        for idx, (ek, ev) in enumerate(bkt):
                            if self._java_equals(ek, key):
                                del bkt[idx]
                                if not bkt:
                                    del buckets[h]
                                return ev
                    return None
            elif rc == "javax/crypto/spec/DESKeySpec" and name == "<init>":
                arr = args[0]
                recv.fields["key"] = bytes((int(b) & 0xFF) for b in arr.data[:8]) if isinstance(arr, JArr) else b"\x00" * 8
                return None
            elif rc == "javax/crypto/spec/IvParameterSpec" and name == "<init>":
                arr = args[0]
                recv.fields["iv"] = bytes((int(b) & 0xFF) for b in arr.data[:8]) if isinstance(arr, JArr) else b"\x00" * 8
                return None
            elif rc == "javax/crypto/SecretKeyFactory" and name == "generateSecret":
                spec = args[0]
                ko = JObj("javax/crypto/SecretKey")
                ko.fields["key"] = spec.fields.get("key", b"\x00" * 8) if isinstance(spec, JObj) else b"\x00" * 8
                return ko
            elif rc == "javax/crypto/Cipher":
                if name == "init":
                    recv.fields["mode"] = int(args[0])
                    recv.fields["key"] = args[1].fields.get("key", b"\x00" * 8) if isinstance(args[1], JObj) else b"\x00" * 8
                    recv.fields["iv"] = args[2].fields.get("iv", b"\x00" * 8) if (len(args) > 2 and isinstance(args[2], JObj)) else b"\x00" * 8
                    return None
                if name == "doFinal":
                    arr = args[0]
                    raw_in = bytes((int(b) & 0xFF) for b in arr.data) if isinstance(arr, JArr) else b""
                    key8: bytes = recv.fields.get("key", b"\x00" * 8)  # type: ignore[assignment]
                    iv8: bytes = recv.fields.get("iv", b"\x00" * 8)  # type: ignore[assignment]
                    mode = int(recv.fields.get("mode", 2))
                    res_b = _des_cbc_encrypt(key8, iv8, raw_in) if mode == 1 else _des_cbc_decrypt(key8, iv8, raw_in)
                    out_arr = JArr("B", len(res_b))
                    out_arr.data = [((bv + 128) & 0xFF) - 128 for bv in res_b]
                    return out_arr
            elif rc == "java/lang/Thread" and name == "getId":
                return L(1)
            elif rc == "java/lang/String" and name == "<init>":
                if desc == "([BLjava/nio/charset/Charset;)V":
                    b_arr = args[0]
                    cs_name = str(args[1].fields.get("name", "utf-8")) if isinstance(args[1], JObj) else "utf-8"
                    raw_b = bytes((int(b) & 0xFF) for b in b_arr.data) if isinstance(b_arr, JArr) else b""
                    recv.fields["str_val"] = raw_b.decode(cs_name, errors="replace")
                    return None
                if desc == "([C)V":
                    c_arr = args[0]
                    recv.fields["str_val"] = "".join(chr(int(c) & 0xFFFF) for c in c_arr.data) if isinstance(c_arr, JArr) else ""
                    return None
                if desc == "(Ljava/lang/String;)V":
                    recv.fields["str_val"] = _as_py_str(args[0])
                    return None
                if desc == "([B)V":
                    b_arr = args[0]
                    raw_b = bytes((int(b) & 0xFF) for b in b_arr.data) if isinstance(b_arr, JArr) else b""
                    recv.fields["str_val"] = raw_b.decode("utf-8", errors="replace")
                    return None
            elif self.is_assignable("java/lang/Throwable", rc):
                if name == "getMessage":
                    return recv.fields.get("detailMessage")
                if name == "initCause":
                    recv.fields["cause"] = args[0] if args else None
                    return recv
                if name == "addSuppressed":
                    return None
            elif rc in self.classes and rc in self.raw:
                anns = self.cls(rc)
                if anns is not None and (name in recv.fields):
                    v = recv.fields[name]
                    if isinstance(v, list):
                        arr = JArr("L", len(v))
                        arr.data = list(v)
                        return arr
                    return v
        if isinstance(recv, str) and name == "split":
            parts = re.split(str(args[0]), recv)
            while parts and parts[-1] == "":
                parts.pop()
            arr = JArr("L", len(parts))
            arr.data = parts
            return arr
        if isinstance(recv, str) or owner in ("java/lang/String", "java/lang/CharSequence"):
            s = _as_py_str(recv)
            if name == "length":
                return len(s)
            if name == "charAt":
                return ord(s[int(args[0])])
            if name == "toString":
                return s
            if name == "isEmpty":
                return 1 if not s else 0
            if name == "equals":
                return 1 if (args[0] is not None and isinstance(args[0], (str, JObj)) and s == _as_py_str(args[0])) else 0
            if name == "hashCode":
                h = 0
                for ch in s:
                    h = (31 * h + ord(ch)) & _MASK32
                return i32(h)
            if name == "substring":
                return s[int(args[0]):int(args[1])] if len(args) > 1 else s[int(args[0]):]
            if name == "concat":
                return s + _as_py_str(args[0])
            if name == "intern":
                return self.intern.setdefault(s, s)
            if name == "contains":
                return 1 if _as_py_str(args[0]) in s else 0
            if name == "startsWith":
                return 1 if s.startswith(_as_py_str(args[0])) else 0
            if name == "trim":
                return s.strip()
            if name == "toLowerCase":
                return s.lower()
            if name == "toCharArray":
                carr = JArr("C", len(s))
                carr.data = [ord(ch) for ch in s]
                return carr
            if name == "getBytes":
                enc = _as_py_str(args[0]) if args else "utf-8"
                enc_map = {"UTF-8": "utf-8", "ISO-8859-1": "latin-1", "US-ASCII": "ascii"}
                raw_b = s.encode(enc_map.get(enc.upper(), enc), errors="replace")
                barr = JArr("B", len(raw_b))
                barr.data = [((bv + 128) & 0xFF) - 128 for bv in raw_b]
                return barr
        if owner == "java/lang/StringBuilder" and isinstance(recv, JObj):
            if name == "append":
                v = args[0]
                if desc.startswith("(C)"):
                    recv.items.append(chr(int(v)))
                elif desc.startswith("(Z)"):
                    recv.items.append("true" if v else "false")
                else:
                    recv.items.append("null" if v is None else _as_py_str(v))
                return recv
            if name == "toString":
                return "".join(str(x) for x in recv.items)
            if name == "length":
                return len("".join(str(x) for x in recv.items))
        if name == "<init>":
            if isinstance(recv, JObj):
                if owner == "java/lang/StringBuilder":
                    recv.items = [ch for ch in _as_py_str(args[0])] if (args and args[0] is not None) else []
                elif self.is_assignable("java/lang/Throwable", owner):
                    if args and args[0] is not None:
                        recv.fields["detailMessage"] = _as_py_str(args[0])
                    if len(args) > 1:
                        recv.fields["cause"] = args[1]
                elif owner in ("java/util/ArrayList", "java/util/Vector"):
                    if args and isinstance(args[0], JObj):
                        recv.items = list(args[0].items)
                    else:
                        recv.items = []
                elif owner == "java/lang/Object":
                    pass
                else:
                    recv.items = list(args)
            return None
        if owner in ("java/util/Set", "java/util/HashSet", "java/util/List", "java/util/ArrayList", "java/util/Vector", "java/util/Collection") and isinstance(recv, JObj):
            if name == "add":
                recv.items.append(args[0])
                return 1
            if name == "size":
                return len(recv.items)
            if name == "get":
                idx = int(args[0])
                if not (0 <= idx < len(recv.items)):
                    raise JavaThrow("java/lang/IndexOutOfBoundsException")
                return recv.items[idx]
            if name == "set":
                idx = int(args[0])
                if not (0 <= idx < len(recv.items)):
                    raise JavaThrow("java/lang/IndexOutOfBoundsException")
                prev = recv.items[idx]
                recv.items[idx] = args[1]
                return prev
        if owner == "java/lang/Object":
            if name == "equals":
                return 1 if recv is args[0] else 0
            if name == "hashCode":
                return i32(id(recv))
            if name == "toString":
                return f"{recv.cls}@{id(recv):x}" if isinstance(recv, JObj) else str(recv)
            if name == "clone" and isinstance(recv, JObj):
                cloned_obj = JObj(recv.cls)
                cloned_obj.fields = dict(recv.fields)
                cloned_obj.items = list(recv.items)
                return cloned_obj
        if name == "ordinal":
            return 0
        raise UnsupportedOpcodeError(f"virtual {owner}.{name}{desc}")


VM = MiniJvm
