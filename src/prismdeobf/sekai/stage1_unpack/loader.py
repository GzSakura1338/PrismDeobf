from __future__ import annotations

from dataclasses import dataclass
import io
import lzma
from typing import Optional
import zipfile

from prismdeobf.runtime import MiniJvm
from prismdeobf.runtime.mini_jvm import JArr, JObj, _SIGNED_BYTE_LUT, i64, parse_class

from .helpers import MASK64

@dataclass(frozen=True)
class SekaiLoaderArtifacts:
    loader_class: str
    seed_method_name: str
    strip_prefix: str
    raw_dll_bytes: bytes
    seed_buffer: bytes
    native_classes: dict[str, list[dict[str, object]]]
    class_loader_methods: dict[str, str]
    loaded_lib_path: str = ""





def _infer_strip_prefix(loader_class: str) -> str:
    parts = loader_class.split("/")
    if len(parts) >= 3 and parts[-2].lower() == "loader":
        return "/".join(parts[:-2]) + "/"
    if len(parts) >= 2:
        return "/".join(parts[:-1]) + "/"
    return ""


def _find_lzma2_stream_class(vm: MiniJvm, strip_prefix: str) -> Optional[str]:
    """探测由 RuntimeLoaderGenerator（replaceJnicShell=false）重映射的 LZMA2InputStream 类。"""
    candidates = sorted(set(getattr(vm, "classes", {})) | set(getattr(vm, "raw", {})))
    for cname in candidates:
        if strip_prefix and not cname.startswith(strip_prefix):
            continue
        cls_obj = vm.cls(cname)
        if cls_obj is None:
            continue
        if getattr(cls_obj, "super", "") != "java/io/InputStream":
            continue
        methods = getattr(cls_obj, "methods", {})
        if ("<init>", "(Ljava/io/InputStream;I)V") in methods and ("read", "([BII)I") in methods:
            if any(f["desc"] == "Ljava/io/DataInputStream;" for f in getattr(cls_obj, "fields", [])):
                return cname
    return None


def _register_fast_lzma2_reader(vm: MiniJvm, lzma_cls_name: str) -> None:
    lzma_cls_obj = vm.cls(lzma_cls_name)
    if lzma_cls_obj is None or ("read", "([BII)I") not in lzma_cls_obj.methods:
        return
    init_m = lzma_cls_obj.methods.get(("<init>", "(Ljava/io/InputStream;I)V"))
    read_m = lzma_cls_obj.methods[("read", "([BII)I")]
    if init_m is None:
        return
    in_fields = [
        str(f["name"]) for f in lzma_cls_obj.fields
        if not (int(f["acc"]) & 0x0008) and f["desc"] in ("Ljava/io/DataInputStream;", "Ljava/io/InputStream;")
    ]
    if not in_fields:
        return
    lut = _SIGNED_BYTE_LUT

    def _read_raw_stream_bytes(stream_obj: object) -> Optional[bytes]:
        cur = stream_obj
        for _ in range(4):
            if not isinstance(cur, JObj):
                return None
            if "data" in cur.fields and isinstance(cur.fields["data"], (bytes, bytearray)):
                pos = int(cur.fields.get("pos", 0))
                return bytes(cur.fields["data"][pos:])
            nxt = None
            for fv in cur.fields.values():
                if isinstance(fv, JObj) and fv is not cur:
                    nxt = fv
                    break
            cur = nxt
        return None

    def _fast_lzma2_init(mvm: MiniJvm, recv: object, args: list[object]) -> object:
        res = mvm.run(lzma_cls_obj, init_m, [recv, *args])
        if isinstance(recv, JObj) and len(args) >= 2:
            try:
                dict_size = max(4096, int(args[1]))
                raw_in = _read_raw_stream_bytes(args[0])
                if raw_in is not None:
                    recv.fields["_fast_lzma_dec"] = lzma.LZMADecompressor(
                        format=lzma.FORMAT_RAW,
                        filters=[{"id": lzma.FILTER_LZMA2, "dict_size": dict_size}],
                    )
                    recv.fields["_fast_lzma_src"] = raw_in
                    recv.fields["_fast_lzma_buf"] = b""
                    recv.fields["_fast_lzma_mode"] = "untested"
            except Exception:
                pass
        return res

    def _fast_lzma2_read(mvm: MiniJvm, recv: object, args: list[object]) -> object:
        if not isinstance(recv, JObj):
            return mvm.run(lzma_cls_obj, read_m, [recv, *args])
        mode = recv.fields.get("_fast_lzma_mode")
        if mode not in ("untested", "ok"):
            return mvm.run(lzma_cls_obj, read_m, [recv, *args])
        b_arr, off, length = args[0], int(args[1]), int(args[2])
        if length <= 0 or not isinstance(b_arr, JArr):
            return 0
        dec = recv.fields.get("_fast_lzma_dec")
        if dec is None:
            return mvm.run(lzma_cls_obj, read_m, [recv, b_arr, off, length])
        if mode == "untested":
            # 与真实字节码解出的首字节进行校验，100% 匹配后再切换为原生 LZMA2 流
            raw_in = recv.fields.get("_fast_lzma_src")
            if not isinstance(raw_in, (bytes, bytearray)):
                recv.fields["_fast_lzma_mode"] = "disabled"
                return mvm.run(lzma_cls_obj, read_m, [recv, b_arr, off, length])
            try:
                plain_all = dec.decompress(bytes(raw_in))
            except Exception:
                recv.fields["_fast_lzma_mode"] = "disabled"
                return mvm.run(lzma_cls_obj, read_m, [recv, b_arr, off, length])
            got_n = int(mvm.run(lzma_cls_obj, read_m, [recv, b_arr, off, 1]))
            if got_n != 1 or not plain_all or (int(b_arr.data[off]) & 0xFF) != plain_all[0]:
                recv.fields["_fast_lzma_mode"] = "disabled"
                return got_n
            recv.fields["_fast_lzma_mode"] = "ok"
            recv.fields["_fast_lzma_buf"] = plain_all
            recv.fields["_fast_lzma_pos"] = 1
            if length > 1:
                take = min(length - 1, len(plain_all) - 1)
                if take > 0:
                    chunk = plain_all[1:1 + take]
                    b_arr.data[off + 1:off + 1 + take] = [lut[bv] for bv in chunk]
                    recv.fields["_fast_lzma_pos"] = 1 + take
                    return 1 + take
            return 1
        plain_all = recv.fields.get("_fast_lzma_buf", b"")
        pos = int(recv.fields.get("_fast_lzma_pos", 0))
        if pos >= len(plain_all):
            return -1
        take = min(length, len(plain_all) - pos)
        chunk = plain_all[pos:pos + take]
        b_arr.data[off:off + take] = [lut[bv] for bv in chunk]
        recv.fields["_fast_lzma_pos"] = pos + take
        return take

    vm.register_virtual_handler(lzma_cls_name, "<init>", "(Ljava/io/InputStream;I)V", _fast_lzma2_init)
    vm.register_virtual_handler(lzma_cls_name, "read", "([BII)I", _fast_lzma2_read)


def scan_sekai_jar_metadata(jar_bytes: bytes) -> tuple[str, str, str, dict[str, list[dict[str, object]]], dict[str, str]]:
    loader_class = ""
    seed_method_name = ""
    native_classes: dict[str, list[dict[str, object]]] = {}
    class_loader_methods: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(jar_bytes), "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".class"):
                continue
            cf = parse_class(zf.read(name))
            biz_natives: list[dict[str, object]] = []
            cls_loader = ""
            for (mname, mdesc), m in cf.methods.items():
                acc = int(m["acc"])
                if not (acc & 0x0100):
                    continue
                if mdesc == "(Ljava/nio/ByteBuffer;)V" and (acc & 0x0008):
                    if not loader_class or "loader" in cf.name.lower() or "sekai" in mname.lower():
                        loader_class = cf.name
                        seed_method_name = mname
                    continue
                if mdesc == "(Ljava/lang/invoke/MethodHandles$Lookup;)V" and (acc & 0x0008):
                    cls_loader = mname
                    continue
                biz_natives.append({"name": mname, "desc": mdesc, "acc": acc, "is_static": bool(acc & 0x0008)})
            if cls_loader:
                class_loader_methods[cf.name] = cls_loader
            if biz_natives:
                native_classes[cf.name] = biz_natives
    if not loader_class or not seed_method_name:
        raise RuntimeError("未在 JAR 中找到 Sekai 加载器或 $sekaiSeed((Ljava/nio/ByteBuffer;)V) 方法")
    strip_prefix = _infer_strip_prefix(loader_class)
    return loader_class, seed_method_name, strip_prefix, native_classes, class_loader_methods


def extract_sekai_loader_artifacts(
    jar_bytes: bytes,
    *,
    os_name: str = "Windows 10",
    os_arch: str = "amd64",
    max_steps: int = 500_000_000,
) -> SekaiLoaderArtifacts:
    loader_class, seed_method_name, strip_prefix, native_classes, class_loader_methods = scan_sekai_jar_metadata(jar_bytes)
    captured_seed: list[bytes] = []

    def _on_seed(_vm: MiniJvm, _recv: object, args: list[object]) -> object:
        if args and hasattr(args[0], "fields"):
            buf = args[0].fields.get("buf")  # type: ignore[attr-defined]
            if isinstance(buf, (bytes, bytearray)):
                captured_seed.append(bytes(buf))
        return None

    with MiniJvm.from_jar_bytes(jar_bytes, max_steps=max_steps) as vm:
        vm.sys_props["os.name"] = os_name
        vm.sys_props["os.arch"] = os_arch
        vm.register_static_handler(loader_class, seed_method_name, "(Ljava/nio/ByteBuffer;)V", _on_seed)

        # 动态识别 ARX 滚动解密流字段，经 1 字节真实字节码自检 100% 匹配后启用批处理加速
        loader_cls_obj = vm.cls(loader_class)
        if loader_cls_obj is not None and ("read", "([BII)I") in loader_cls_obj.methods:
            is_fields = [
                str(f["name"]) for f in loader_cls_obj.fields
                if not (int(f["acc"]) & 0x0008) and f["desc"] == "Ljava/io/InputStream;"
            ]
            j_fields = [
                str(f["name"]) for f in loader_cls_obj.fields
                if not (int(f["acc"]) & 0x0008) and f["desc"] == "J"
            ]
            if len(is_fields) == 1 and len(j_fields) == 1:
                src_field = is_fields[0]
                st_field = j_fields[0]
                read_m = loader_cls_obj.methods[("read", "([BII)I")]
                arx_mul = 0x9E3779B97F4A7C15
                arx_add = 0xBF58476D1CE4E5B9
                mask64 = MASK64
                lut = _SIGNED_BYTE_LUT
                probe_state = {"mode": "untested"}

                def _make_fast_reader(recv_obj: JObj):
                    def _fast_read_bytes(max_len: int) -> bytes:
                        src = recv_obj.fields.get(src_field)
                        if not isinstance(src, JObj) or max_len <= 0:
                            return b""
                        raw_data = src.fields.get("data")
                        if not isinstance(raw_data, (bytes, bytearray)):
                            return b""
                        pos = int(src.fields.get("pos", 0))
                        avail = len(raw_data) - pos
                        if avail <= 0:
                            return b""
                        n = avail if avail < max_len else max_len
                        enc_slice = raw_data[pos:pos + n]
                        src.fields["pos"] = pos + n
                        s = int(recv_obj.fields.get(st_field, 0)) & mask64
                        out = bytearray(n)
                        mul_c = arx_mul
                        add_c = arx_add
                        m64 = mask64
                        for idx, enc in enumerate(enc_slice):
                            ks = (s ^ (s >> 21) ^ (s >> 43)) & 0xFF
                            out[idx] = enc ^ ks
                            x = s ^ enc
                            s = ((((x << 13) | (x >> 51)) & m64) * mul_c + add_c) & m64
                        recv_obj.fields[st_field] = i64(s)
                        return bytes(out)
                    return _fast_read_bytes

                def _fast_arx_read(mvm: MiniJvm, recv: object, args: list[object]) -> object:
                    if not isinstance(recv, JObj):
                        return mvm.run(loader_cls_obj, read_m, [recv, *args])
                    b_arr, off, length = args[0], int(args[1]), int(args[2])
                    if length <= 0:
                        return 0
                    mode = probe_state["mode"]
                    if mode == "disabled":
                        return mvm.run(loader_cls_obj, read_m, [recv, b_arr, off, length])
                    if mode == "untested":
                        src = recv.fields.get(src_field)
                        raw_data = src.fields.get("data") if isinstance(src, JObj) else None
                        pos = int(src.fields.get("pos", 0)) if isinstance(src, JObj) else 0
                        if not isinstance(src, JObj) or not isinstance(raw_data, (bytes, bytearray)) or pos >= len(raw_data):
                            probe_state["mode"] = "disabled"
                            return mvm.run(loader_cls_obj, read_m, [recv, b_arr, off, length])
                        st_before = int(recv.fields.get(st_field, 0)) & mask64
                        enc0 = raw_data[pos]
                        got_n = int(mvm.run(loader_cls_obj, read_m, [recv, b_arr, off, 1]))
                        if got_n != 1 or not isinstance(b_arr, JArr):
                            probe_state["mode"] = "disabled"
                            return got_n
                        got_plain = int(b_arr.data[off]) & 0xFF
                        exp_plain = enc0 ^ ((st_before ^ (st_before >> 21) ^ (st_before >> 43)) & 0xFF)
                        x0 = st_before ^ enc0
                        exp_st = i64(((((x0 << 13) | (x0 >> 51)) & mask64) * arx_mul + arx_add) & mask64)
                        st_after = i64(int(recv.fields.get(st_field, 0)))
                        if got_plain == exp_plain and int(st_after) == int(exp_st):
                            probe_state["mode"] = "ok"
                            fast_fn = _make_fast_reader(recv)
                            recv.fields["_fast_read_bytes"] = fast_fn
                            if length > 1:
                                rest = fast_fn(length - 1)
                                if rest:
                                    b_arr.data[off + 1:off + 1 + len(rest)] = [lut[bv] for bv in rest]
                                return 1 + len(rest)
                            return 1
                        probe_state["mode"] = "disabled"
                        return got_n
                    fast_fn = recv.fields.get("_fast_read_bytes")
                    if not callable(fast_fn):
                        fast_fn = _make_fast_reader(recv)
                        recv.fields["_fast_read_bytes"] = fast_fn
                    chunk = fast_fn(length)
                    if not chunk:
                        return -1
                    if isinstance(b_arr, JArr):
                        b_arr.data[off:off + len(chunk)] = [lut[bv] for bv in chunk]
                    return len(chunk)

                vm.register_virtual_handler(loader_class, "read", "([BII)I", _fast_arx_read)
        lzma_cls = _find_lzma2_stream_class(vm, strip_prefix)
        if lzma_cls is not None:
            _register_fast_lzma2_reader(vm, lzma_cls)

        vm.ensure_init(loader_class)
        if not vm.loaded_libs:
            err_detail = vm.errors.get(loader_class, str(vm.errors))
            raise RuntimeError(f"MiniJvm 未拦截到 System.load 释放原生库 ({loader_class}): {err_detail}")
        if not captured_seed:
            err_detail = vm.errors.get(loader_class, str(vm.errors))
            raise RuntimeError(f"MiniJvm 未捕获到 {loader_class}.{seed_method_name} 握手缓冲区: {err_detail}")
        lib_path, raw_dll = vm.loaded_libs[-1]
        if raw_dll[:4] == b"\x7fELF":
            raise RuntimeError(
                f"拦截到的原生库为 ELF64 ({lib_path})：ZKM-Edit 对 ELF64 未施加 PE32+ VMP 壳，"
                "请直接使用 PrismDeobf ELF 引擎进行分析与还原"
            )
        if not raw_dll or raw_dll[:2] != b"MZ":
            raise RuntimeError(f"拦截到的原生库并非有效 PE 文件: path={lib_path}, len={len(raw_dll)}")
        return SekaiLoaderArtifacts(
            loader_class=loader_class,
            seed_method_name=seed_method_name,
            strip_prefix=strip_prefix,
            raw_dll_bytes=raw_dll,
            seed_buffer=captured_seed[-1],
            native_classes=native_classes,
            class_loader_methods=class_loader_methods,
            loaded_lib_path=lib_path,
        )

