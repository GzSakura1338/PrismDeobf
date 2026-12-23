from __future__ import annotations

from dataclasses import dataclass, field
import struct
from typing import Callable, Optional, Sequence

from prismdeobf.api.arch import ArchKind
from prismdeobf.api.emu import AbiArgs, EmuContext, ExecBudget, MemProt
from prismdeobf.api.spi import ExecutionTrace, HostEvent, HostMode, SymbolicHostObject
from prismdeobf.api.model import FunctionUnit, JniBinding
from prismdeobf.api.sandbox import NetRequest, SandboxService

from .jar_meta import JarMetadataIndex
from .mini_jvm import D as _MiniD, F as _MiniF, JArr as _MiniJArr, JObj as _MiniJObj, JavaThrow as _MiniJavaThrow, L as _MiniL, MiniJvm

MASK64 = (1 << 64) - 1
MASK32 = 0xFFFFFFFF

CALL_TYPES = ("Object", "Boolean", "Byte", "Char", "Short", "Int", "Long", "Float", "Double", "Void")
FIELD_TYPES = ("Object", "Boolean", "Byte", "Char", "Short", "Int", "Long", "Float", "Double")
ARRAY_TYPES = ("Boolean", "Byte", "Char", "Short", "Int", "Long", "Float", "Double")
ARRAY_ELEM = {
    "Boolean": ("Z", 1, "B"),
    "Byte": ("B", 1, "b"),
    "Char": ("C", 2, "H"),
    "Short": ("S", 2, "h"),
    "Int": ("I", 4, "i"),
    "Long": ("J", 8, "q"),
    "Float": ("F", 4, "f"),
    "Double": ("D", 8, "d"),
}

VM_FUNCTION_NAMES = (
    "reserved0", "reserved1", "reserved2", "DestroyJavaVM",
    "AttachCurrentThread", "DetachCurrentThread", "GetEnv", "AttachCurrentThreadAsDaemon",
)


def jni_function_names() -> list[str]:
    names = [
        "reserved0", "reserved1", "reserved2", "reserved3",
        "GetVersion", "DefineClass", "FindClass", "FromReflectedMethod", "FromReflectedField",
        "ToReflectedMethod", "GetSuperclass", "IsAssignableFrom", "ToReflectedField", "Throw", "ThrowNew",
        "ExceptionOccurred", "ExceptionDescribe", "ExceptionClear", "FatalError", "PushLocalFrame",
        "PopLocalFrame", "NewGlobalRef", "DeleteGlobalRef", "DeleteLocalRef", "IsSameObject", "NewLocalRef",
        "EnsureLocalCapacity", "AllocObject", "NewObject", "NewObjectV", "NewObjectA", "GetObjectClass",
        "IsInstanceOf", "GetMethodID",
    ]
    for t in CALL_TYPES:
        names += [f"Call{t}Method", f"Call{t}MethodV", f"Call{t}MethodA"]
    for t in CALL_TYPES:
        names += [f"CallNonvirtual{t}Method", f"CallNonvirtual{t}MethodV", f"CallNonvirtual{t}MethodA"]
    names.append("GetFieldID")
    names += [f"Get{t}Field" for t in FIELD_TYPES]
    names += [f"Set{t}Field" for t in FIELD_TYPES]
    names.append("GetStaticMethodID")
    for t in CALL_TYPES:
        names += [f"CallStatic{t}Method", f"CallStatic{t}MethodV", f"CallStatic{t}MethodA"]
    names.append("GetStaticFieldID")
    names += [f"GetStatic{t}Field" for t in FIELD_TYPES]
    names += [f"SetStatic{t}Field" for t in FIELD_TYPES]
    names += [
        "NewString", "GetStringLength", "GetStringChars", "ReleaseStringChars", "NewStringUTF",
        "GetStringUTFLength", "GetStringUTFChars", "ReleaseStringUTFChars", "GetArrayLength",
        "NewObjectArray", "GetObjectArrayElement", "SetObjectArrayElement",
    ]
    names += [f"New{t}Array" for t in ARRAY_TYPES]
    names += [f"Get{t}ArrayElements" for t in ARRAY_TYPES]
    names += [f"Release{t}ArrayElements" for t in ARRAY_TYPES]
    names += [f"Get{t}ArrayRegion" for t in ARRAY_TYPES]
    names += [f"Set{t}ArrayRegion" for t in ARRAY_TYPES]
    names += [
        "RegisterNatives", "UnregisterNatives", "MonitorEnter", "MonitorExit", "GetJavaVM", "GetStringRegion",
        "GetStringUTFRegion", "GetPrimitiveArrayCritical", "ReleasePrimitiveArrayCritical",
        "GetStringCritical", "ReleaseStringCritical", "NewWeakGlobalRef", "DeleteWeakGlobalRef",
        "ExceptionCheck", "NewDirectByteBuffer", "GetDirectBufferAddress", "GetDirectBufferCapacity",
        "GetObjectRefType", "GetModule", "IsVirtualThread",
    ]
    assert len(names) == 235, len(names)
    return names


def parse_jvm_signature(sig: str) -> tuple[list[str], str]:
    params: list[str] = []
    i = 1
    while sig[i] != ")":
        start = i
        while sig[i] == "[":
            i += 1
        i = sig.index(";", i) + 1 if sig[i] == "L" else i + 1
        params.append(sig[start:i])
    return params, sig[i + 1:]


@dataclass(slots=True)
class _JObj:
    cls: str
    value: object = None
    fields: dict[tuple[str, str], object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _JMember:
    cls: str
    name: str
    sig: str
    static: bool


JavaMethodStub = Callable[[list[object]], object]


def _encode_arm64_svc_stub(stub_id: int) -> bytes:
    lo = stub_id & 0xFFFF
    hi = (stub_id >> 16) & 0xFFFF
    movz_x8 = 0xD2800008 | (lo << 5)
    movk_x8 = 0xF2A00008 | (hi << 5)
    svc_0 = 0xD4000001
    ret = 0xD65F03C0
    return struct.pack("<IIII", movz_x8, movk_x8, svc_0, ret)


def _stdcall_cleanup_for_jni(name: str) -> int:
    # 32 位 JNIEnv 函数默认按 stdcall，变参 Call*Method / NewObject 按 cdecl (0)
    fixed_4arg = {"GetMethodID": 16, "GetStaticMethodID": 16, "GetFieldID": 16, "GetStaticFieldID": 16, "RegisterNatives": 16}
    if name in fixed_4arg:
        return fixed_4arg[name]
    if name in ("FindClass", "NewStringUTF", "GetStringUTFLength", "DeleteLocalRef", "DeleteGlobalRef", "NewGlobalRef", "NewLocalRef", "GetArrayLength"):
        return 8
    if name in ("GetStringUTFChars", "ReleaseStringUTFChars", "ThrowNew", "GetJavaVM"):
        return 12
    if name in ("GetVersion", "ExceptionCheck", "ExceptionClear", "ExceptionOccurred"):
        return 4
    if name.startswith("CallStatic") and name.endswith("MethodA"):
        return 16
    if name.startswith("Call") and name.endswith("MethodA"):
        return 16
    if name.startswith("GetStatic") and name.endswith("Field"):
        return 12
    if name.startswith("SetStatic") and name.endswith("Field"):
        return 16
    if name.startswith("CallStatic") and name.endswith("Method") and not name.endswith("MethodV"):
        return 0
    return 0


def _read_mutf8(emu: EmuContext, addr: int, max_len: int = 1 << 20) -> str:
    if not addr:
        return ""
    chunks = bytearray()
    cur = addr
    chunk_max = 4096
    while len(chunks) < max_len:
        rem = max_len - len(chunks)
        raw = emu.memory.read_mapped_chunk(cur, chunk_max if rem > chunk_max else rem)
        if not raw:
            break
        nul = raw.find(b"\x00")
        if nul != -1:
            chunks.extend(raw[:nul])
            break
        chunks.extend(raw)
        cur += len(raw)
    return bytes(chunks).replace(b"\xc0\x80", b"\x00").decode("utf-8", errors="replace")


def _encode_mutf8(text: str) -> bytes:
    return text.encode("utf-8", errors="replace").replace(b"\x00", b"\xc0\x80")


def _placeholder_obj_for_desc(ret_desc: str) -> _JObj:
    if ret_desc.startswith("Ljava/lang/String;"):
        return _JObj("java/lang/String", "")
    if ret_desc.startswith("["):
        elem = ret_desc[1]
        if elem in ("Z", "B", "C", "S", "I", "J", "F", "D"):
            return _JObj(f"[{elem}", [0] * 16)
        return _JObj(ret_desc, [])
    if ret_desc.startswith("L") and ret_desc.endswith(";"):
        return _JObj(ret_desc[1:-1], None)
    return _JObj("java/lang/Object", None)


class JniHostAbi:
    host_id = "jni"

    def __init__(
        self,
        jar_index: Optional[JarMetadataIndex] = None,
        sandbox: Optional[SandboxService] = None,
        mini_jvm: Optional[MiniJvm] = None,
    ) -> None:
        self._jar_index = jar_index
        self.sandbox = sandbox
        self._mini_jvm = mini_jvm
        self._mode = HostMode.CONCRETE
        self._arch_kind = ArchKind.X86_64
        self._ptr_size = 8
        self._call_abi = "win64"

        self._env_ptr = 0x000000CA00000000
        self._vm_ptr = 0x000000CA00000100
        self._env_table_ptr = 0x000000CA00001000
        self._vm_table_ptr = 0x000000CA00002000
        self._stub_base = 0x000000CA00004000
        self._next_handle = 0x000000CB00001000
        self._jni_heap_ptr = 0x000000CC00000000

        self._jni_names = jni_function_names()
        self._name_to_index = {n: i for i, n in enumerate(self._jni_names)}
        self._h2o: dict[int, object] = {}
        self._sym_handles: dict[int, SymbolicHostObject] = {}
        self._classes: dict[str, int] = {}
        self._statics: dict[tuple[str, str, str], object] = {}
        self._bindings: list[JniBinding] = []
        self._events: list[HostEvent] = []
        self._pending_exception: Optional[str] = None
        self._java_stubs: dict[tuple[str, str, str], JavaMethodStub] = {}
        self._site_controller: Optional[object] = None
        self._emu: Optional[EmuContext] = None
        self.default_object_placeholders = False
        self.captured_strings: list[str] = []
        self.defined_classes: dict[str, bytes] = {}
        self._install_sandbox_java_stubs()
        self._install_builtin_java_stubs()

    def _install_builtin_java_stubs(self) -> None:
        self.register_java_stub(
            "java/lang/management/ManagementFactory",
            "getRuntimeMXBean",
            "()Ljava/lang/management/RuntimeMXBean;",
            lambda _a: _JObj("java/lang/management/RuntimeMXBean"),
        )
        self.register_java_stub(
            "java/lang/management/RuntimeMXBean",
            "getInputArguments",
            "()Ljava/util/List;",
            lambda _a: _JObj("java/util/ArrayList", []),
        )
        self.register_java_stub("java/util/List", "size", "()I", lambda _a: 0)
        self.register_java_stub("java/util/ArrayList", "size", "()I", lambda _a: 0)

    def _is_subclass(self, sub_cls: str, target_cls: str) -> bool:
        sub = sub_cls.replace(".", "/")
        target = target_cls.replace(".", "/")
        if not target:
            return False
        if sub == target or target == "java/lang/Object":
            return True
        if self._jar_index is None:
            return False
        visited: set[str] = set()
        queue = [sub]
        while queue:
            cur = queue.pop(0)
            if cur in visited:
                continue
            visited.add(cur)
            if cur == target:
                return True
            meta = self._jar_index.get_class(cur)
            if meta is None:
                continue
            if meta.super_name:
                queue.append(meta.super_name)
            queue.extend(meta.interfaces)
        return False

    def _install_sandbox_java_stubs(self) -> None:
        if self.sandbox is None:
            return
        sb = self.sandbox
        self.register_java_stub("java/lang/System", "currentTimeMillis", "()J", lambda _a: sb.clock.now_epoch_ns() // 1_000_000)
        self.register_java_stub("java/lang/System", "nanoTime", "()J", lambda _a: sb.clock.now_epoch_ns())
        self.register_java_stub(
            "java/lang/System",
            "getenv",
            "(Ljava/lang/String;)Ljava/lang/String;",
            lambda a: sb.venv.get(str(a[0].value if isinstance(a[0], _JObj) else a[0])) if hasattr(sb, "venv") else None,
        )
        self.register_java_stub(
            "java/io/File",
            "exists",
            "(Ljava/lang/String;)Z",
            lambda a: sb.vfs.exists(str(a[0].value if isinstance(a[0], _JObj) else a[0])),
        )
        self.register_java_stub(
            "java/net/HttpClient",
            "get",
            "(Ljava/lang/String;ILjava/lang/String;)Ljava/lang/String;",
            lambda a: sb.net.handle_request(
                NetRequest(
                    layer="jni",
                    protocol="https" if int(a[1]) == 443 else "http",
                    host=str(a[0].value if isinstance(a[0], _JObj) else a[0]),
                    port=int(a[1]),
                    method="GET",
                    path=str(a[2].value if isinstance(a[2], _JObj) else a[2]),
                )
            ).body.decode("utf-8", errors="replace"),
        )

    def _configure_layout(self, arch_kind: ArchKind) -> tuple[int, int, int, int]:
        self._arch_kind = arch_kind
        if arch_kind == ArchKind.X86_32:
            self._ptr_size = 4
            self._call_abi = "stdcall"
            jni_area, jni_size, jni_heap, heap_size = 0x60000000, 0x10000, 0x62000000, 0x10000
            self._next_handle = 0x61001000
        elif arch_kind == ArchKind.ARM64:
            self._ptr_size = 8
            self._call_abi = "aapcs64"
            jni_area, jni_size, jni_heap, heap_size = 0x0000006800000000, 0x10000, 0x0000006A00000000, 0x10000
            self._next_handle = 0x0000006900001000
        else:
            self._ptr_size = 8
            self._call_abi = "win64"
            jni_area, jni_size, jni_heap, heap_size = 0x000000CA00000000, 0x10000, 0x000000CC00000000, 0x10000
            self._next_handle = 0x000000CB00001000
        self._env_ptr = jni_area
        self._vm_ptr = jni_area + 0x100
        self._env_table_ptr = jni_area + 0x1000
        self._vm_table_ptr = jni_area + 0x2000
        self._stub_base = jni_area + 0x4000
        self._jni_heap_ptr = jni_heap
        return jni_area, jni_size, jni_heap, heap_size

    def _write_ptr(self, emu: EmuContext, addr: int, val: int) -> None:
        if self._ptr_size == 4:
            emu.memory.write_u32(addr, val & MASK32)
        else:
            emu.memory.write_u64(addr, val & MASK64)

    def _read_ptr(self, emu: EmuContext, addr: int) -> int:
        return emu.memory.read_u32(addr) if self._ptr_size == 4 else emu.memory.read_u64(addr)

    @property
    def env_ptr(self) -> int:
        return self._env_ptr

    @property
    def vm_ptr(self) -> int:
        return self._vm_ptr

    def vtable_offset(self, name: str) -> int:
        return self._name_to_index[name] * self._ptr_size

    def register_java_stub(self, owner: str, name: str, desc: str, fn: JavaMethodStub) -> None:
        self._java_stubs[(owner, name, desc)] = fn

    def attach_site_controller(self, controller: object) -> None:
        self._site_controller = controller

    def detach_site_controller(self) -> None:
        self._site_controller = None

    def attach_mini_jvm(self, vm: MiniJvm) -> None:
        self._mini_jvm = vm

    def detach_mini_jvm(self) -> None:
        self._mini_jvm = None

    def _to_mini_jvm_value(self, val: object, desc: Optional[str] = None) -> object:
        if desc == "J" and isinstance(val, int):
            return _MiniL(val)
        if desc == "F" and isinstance(val, (int, float)):
            return _MiniF(float(val))
        if desc == "D" and isinstance(val, (int, float)):
            return _MiniD(float(val))
        if isinstance(val, _JObj):
            if val.cls == "java/lang/String" and isinstance(val.value, str):
                return val.value
            if val.cls.startswith("[") and isinstance(val.value, list):
                elem_t = val.cls[1] if len(val.cls) == 2 else "L"
                arr = _MiniJArr(elem_t, len(val.value))
                arr.data = [self._to_mini_jvm_value(x) for x in val.value]
                return arr
            mobj = _MiniJObj(val.cls)
            for (fname, _fsig), fval in val.fields.items():
                mobj.fields[fname] = self._to_mini_jvm_value(fval)
            return mobj
        return val

    def _from_mini_jvm_value(self, val: object, ret_type: str) -> object:
        if ret_type == "Void" or val is None:
            return None
        if isinstance(val, _MiniJArr):
            return _JObj(f"[{val.et}", [self._from_mini_jvm_value(x, "Object") for x in val.data])
        if isinstance(val, _MiniJObj):
            if val.cls == "java/lang/String" and isinstance(val.fields.get("value"), str):
                return _JObj("java/lang/String", val.fields["value"])
            obj = _JObj(val.cls, val.fields.get("name") or val.fields.get("detailMessage"))
            for fname, fval in val.fields.items():
                obj.fields[(fname, "")] = self._from_mini_jvm_value(fval, "Object")
            return obj
        if isinstance(val, (_MiniL, int)) and not isinstance(val, bool):
            return int(val)
        if isinstance(val, (_MiniF, _MiniD, float)):
            return float(val)
        return val

    def set_pending_exception(self, exc: Optional[str]) -> None:
        self._pending_exception = exc

    def events(self) -> tuple[HostEvent, ...]:
        return tuple(self._events)

    def _caller_ret_addr(self, emu: EmuContext) -> int:
        if self._arch_kind == ArchKind.ARM64:
            return emu.read_reg("lr")
        sp_reg = "esp" if self._arch_kind == ArchKind.X86_32 else "rsp"
        sp = emu.read_reg(sp_reg)
        return self._read_ptr(emu, sp) if emu.memory.is_mapped(sp, self._ptr_size) else 0

    def _consult_controller(
        self,
        emu: EmuContext,
        op: str,
        target: str,
        call_args: Sequence[object],
        ret_type: str,
    ) -> tuple[bool, int]:
        ctrl = self._site_controller
        if ctrl is None or not hasattr(ctrl, "before_jni_call"):
            return False, 0
        caller_ret = self._caller_ret_addr(emu)
        decision = ctrl.before_jni_call(op, caller_ret, target, tuple(call_args), self)  # type: ignore[attr-defined]
        if decision is None:
            return False, 0
        if isinstance(decision, tuple) and len(decision) == 2:
            handled, value = decision
            if handled:
                self._record(f"site_mock:{op}", target, tuple(call_args), value)
                boxed = self._box_return(ret_type, value)
                if self._arch_kind == ArchKind.X86_32 and ret_type == "Long":
                    emu.write_reg("edx", (boxed >> 32) & MASK32)
                return True, boxed
        return False, 0

    def scan_global_cache(self, emu: EmuContext, va_start: int, va_end: int) -> dict[int, dict[str, object]]:
        found: dict[int, dict[str, object]] = {}
        stride = self._ptr_size
        fmt = "Q" if stride == 8 else "I"
        cur = (va_start + stride - 1) & ~(stride - 1)
        chunk_max = 0x10000
        sym_handles = self._sym_handles
        h2o = self._h2o
        while cur + stride <= va_end:
            rem = va_end - cur
            chunk = emu.memory.read_mapped_chunk(cur, chunk_max if rem > chunk_max else rem)
            if not chunk:
                cur = ((cur + 0x1000) & ~0xFFF)
                continue
            usable = (len(chunk) // stride) * stride
            if usable >= stride:
                words = memoryview(chunk)[:usable].cast(fmt)
                for i, val in enumerate(words):
                    if not val:
                        continue
                    slot_va = cur + i * stride
                    sym = sym_handles.get(val)
                    if sym is not None:
                        found[slot_va] = {
                            "handle": val,
                            "kind": sym.kind,
                            "owner": sym.owner,
                            "name": sym.name,
                            "desc": sym.desc,
                            "static": sym.is_static,
                        }
                    else:
                        obj = h2o.get(val)
                        if isinstance(obj, _JObj):
                            found[slot_va] = {
                                "handle": val,
                                "kind": "string" if obj.cls == "java/lang/String" else ("class" if obj.cls == "java/lang/Class" else "object"),
                                "owner": obj.cls,
                                "name": obj.value if isinstance(obj.value, str) else "",
                                "desc": "",
                                "static": False,
                            }
            cur += max(len(chunk), stride)
            cur = (cur + stride - 1) & ~(stride - 1)
        return found

    def _alloc_handle(self, obj: object, sym: Optional[SymbolicHostObject] = None) -> int:
        h = self._next_handle
        self._next_handle += 8
        self._h2o[h] = obj
        if sym is not None:
            self._sym_handles[h] = sym
        return h

    def scan_cached_handles(self, emu: EmuContext, va_start: int, va_end: int) -> dict[str, dict[str, object]]:
        """扫描指定地址范围，返回兼容 native-obfuscator cache_map 的 RVA->句柄元信息。"""
        found: dict[str, dict[str, object]] = {}
        stride = self._ptr_size
        fmt = "Q" if stride == 8 else "I"
        cur = (va_start + stride - 1) & ~(stride - 1)
        chunk_max = 0x10000
        h2o = self._h2o
        while cur + stride <= va_end:
            rem = va_end - cur
            chunk = emu.memory.read_mapped_chunk(cur, chunk_max if rem > chunk_max else rem)
            if not chunk:
                cur = (cur + 0x1000) & ~0xFFF
                continue
            usable = (len(chunk) // stride) * stride
            if usable >= stride:
                words = memoryview(chunk)[:usable].cast(fmt)
                for i, val in enumerate(words):
                    if not val:
                        continue
                    obj = h2o.get(val)
                    if obj is None:
                        continue
                    slot_va = cur + i * stride
                    if isinstance(obj, _JMember):
                        found[f"{slot_va:x}"] = {
                            "kind": "mid" if "(" in obj.sig else "fid",
                            "cls": obj.cls,
                            "name": obj.name,
                            "sig": obj.sig,
                            "static": obj.static,
                        }
                    elif isinstance(obj, _JObj):
                        if obj.cls == "java/lang/Class" and isinstance(obj.value, str):
                            found[f"{slot_va:x}"] = {"kind": "class", "name": obj.value}
                        elif obj.cls == "java/lang/String" and isinstance(obj.value, str):
                            found[f"{slot_va:x}"] = {"kind": "str", "val": obj.value}
                        else:
                            found[f"{slot_va:x}"] = {"kind": "obj", "cls": obj.cls}
            cur += max(len(chunk), stride)
            cur = (cur + stride - 1) & ~(stride - 1)
        return found

    def _alloc_heap(self, data: bytes) -> int:
        addr = self._jni_heap_ptr
        span = (max(len(data), 1) + 15) & ~15
        assert self._emu is not None
        if not self._emu.memory.is_mapped(addr, span):
            base = addr & ~0xFFF
            end = (addr + span + 0xFFFF) & ~0xFFFF
            self._emu.memory.map(base, end - base, MemProt.RW, label="jni_heap_grow")
        self._jni_heap_ptr += span
        self._emu.memory.write(addr, data)
        return addr

    def new_direct_byte_buffer(self, emu: EmuContext, data: bytes) -> int:
        prev = self._emu
        self._emu = emu
        try:
            addr = self._alloc_heap(data)
        finally:
            self._emu = prev
        return self._alloc_handle(_JObj("java/nio/DirectByteBuffer", (addr, len(data))))

    def _record(self, kind: str, target: str, args: tuple[object, ...], result: object = None) -> None:
        self._events.append(HostEvent(kind=kind, target=target, args=args, result=result))

    def _find_class_handle(self, cls_name: str) -> int:
        norm = cls_name.replace(".", "/")
        if norm in self._classes:
            return self._classes[norm]
        h = self._alloc_handle(_JObj("java/lang/Class", norm), SymbolicHostObject(self._next_handle, "class", norm))
        self._classes[norm] = h
        return h

    def _write_stub(self, emu: EmuContext, va: int, sid: int, cleanup: int = 0) -> None:
        if self._arch_kind == ArchKind.ARM64:
            emu.memory.write(va, _encode_arm64_svc_stub(sid))
        elif self._arch_kind == ArchKind.X86_32:
            if cleanup > 0:
                emu.memory.write(va, b"\xB8" + struct.pack("<I", sid) + b"\xCD\x81\xC2" + struct.pack("<H", cleanup))
            else:
                emu.memory.write(va, b"\xB8" + struct.pack("<I", sid) + b"\xCD\x81\xC3")
        else:
            emu.memory.write(va, b"\xB8" + struct.pack("<I", sid) + b"\x0F\x05\xC3")

    def install(self, emu: EmuContext, mode: HostMode = HostMode.CONCRETE) -> None:
        self._emu = emu
        self._mode = mode
        emu.host_abi = self
        jni_area, jni_size, jni_heap, heap_size = self._configure_layout(emu.arch.kind)
        emu.memory.map(jni_area, jni_size, MemProt.RWX, label="jni_tables")
        emu.memory.map(jni_heap, heap_size, MemProt.RW, label="jni_heap")

        self._write_ptr(emu, self._env_ptr, self._env_table_ptr)
        self._write_ptr(emu, self._vm_ptr, self._vm_table_ptr)

        assert emu.os_env is not None, "安装 JniHostAbi 前需先初始化 OsEnvPlugin"
        for i, name in enumerate(self._jni_names):
            sid = 0x30000 + i
            stub_va = self._stub_base + i * 16
            self._write_stub(emu, stub_va, sid, _stdcall_cleanup_for_jni(name) if self._arch_kind == ArchKind.X86_32 else 0)
            self._write_ptr(emu, self._env_table_ptr + i * self._ptr_size, stub_va)
            emu.os_env.register_syscall_handler(sid, self._make_jni_handler(name))

        for i, name in enumerate(VM_FUNCTION_NAMES):
            sid = 0x31000 + i
            stub_va = self._stub_base + 0x2000 + i * 16
            cleanup = 0
            if self._arch_kind == ArchKind.X86_32:
                cleanup = 12 if name in ("GetEnv", "AttachCurrentThread", "AttachCurrentThreadAsDaemon") else 4
            self._write_stub(emu, stub_va, sid, cleanup)
            self._write_ptr(emu, self._vm_table_ptr + i * self._ptr_size, stub_va)
            emu.os_env.register_syscall_handler(sid, self._make_vm_handler(name))

    def set_mode(self, mode: HostMode) -> None:
        self._mode = mode

    def mode(self) -> HostMode:
        return self._mode

    def discovered_bindings(self) -> Sequence[JniBinding]:
        return tuple(self._bindings)

    def resolve_handle(self, handle: int) -> Optional[SymbolicHostObject]:
        return self._sym_handles.get(handle)

    def _make_vm_handler(self, name: str) -> Callable[[EmuContext, AbiArgs], int]:
        def _handler(emu: EmuContext, args: AbiArgs) -> int:
            if name in ("GetEnv", "AttachCurrentThread", "AttachCurrentThreadAsDaemon"):
                out_ptr = args.u64(1)
                if out_ptr:
                    self._write_ptr(emu, out_ptr, self._env_ptr)
                return 0
            return 0
        return _handler

    def _read_call_args(
        self,
        emu: EmuContext,
        args: AbiArgs,
        sig: str,
        is_array_form: bool,
        is_va_form: bool = False,
        first_arg_idx: int = 3,
    ) -> list[object]:
        params, _ret = parse_jvm_signature(sig)
        out: list[object] = []
        if is_array_form or (is_va_form and self._arch_kind == ArchKind.X86_64):
            arr_ptr = args.u64(first_arg_idx)
            if not arr_ptr or not emu.memory.is_mapped(arr_ptr, max(len(params), 1) * 8):
                return []
            for idx, desc in enumerate(params):
                slot_va = arr_ptr + idx * 8
                if desc in ("Z", "B", "C", "S", "I"):
                    raw = emu.memory.read_u32(slot_va)
                    out.append(raw - (1 << 32) if desc in ("B", "S", "I") and (raw & (1 << 31)) else raw)
                elif desc == "J":
                    raw = emu.memory.read_u64(slot_va)
                    out.append(raw - (1 << 64) if raw & (1 << 63) else raw)
                elif desc == "F":
                    out.append(struct.unpack("<f", emu.memory.read(slot_va, 4))[0])
                elif desc == "D":
                    out.append(struct.unpack("<d", emu.memory.read(slot_va, 8))[0])
                else:
                    h = self._read_ptr(emu, slot_va)
                    out.append(self._h2o.get(h))
        else:
            ai = first_arg_idx
            for desc in params:
                if desc in ("Z", "B", "C", "S", "I"):
                    out.append(args.i32(ai) if desc in ("B", "S", "I") else args.u32(ai))
                    ai += 1
                elif desc == "J":
                    if self._arch_kind == ArchKind.X86_32:
                        lo = args.u32(ai)
                        hi = args.u32(ai + 1)
                        val = (hi << 32) | lo
                        out.append(val - (1 << 64) if val & (1 << 63) else val)
                        ai += 2
                    else:
                        out.append(args.i64(ai))
                        ai += 1
                elif desc == "F":
                    out.append(args.f32(ai))
                    ai += 1
                elif desc == "D":
                    out.append(args.f64(ai))
                    ai += 2 if self._arch_kind == ArchKind.X86_32 else 1
                else:
                    out.append(self._h2o.get(args.u64(ai)))
                    ai += 1
        return out

    def _box_return(self, ret_type: str, val: object) -> int:
        if val is None or ret_type == "Void":
            return 0
        if ret_type == "Object":
            if isinstance(val, str):
                return self._alloc_handle(_JObj("java/lang/String", val))
            if isinstance(val, _JObj):
                return self._alloc_handle(val)
            return int(val) if isinstance(val, int) else 0
        if ret_type == "Boolean":
            return 1 if bool(val) else 0
        if ret_type in ("Byte", "Char", "Short", "Int"):
            return int(val) & MASK32
        if ret_type == "Long":
            return int(val) & MASK64
        if ret_type == "Float":
            bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
            if self._emu is not None and self._arch_kind in (ArchKind.X86_64, ArchKind.X86_32):
                self._emu.write_xmm_u128(0, bits)
            return bits
        if ret_type == "Double":
            bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
            if self._emu is not None and self._arch_kind in (ArchKind.X86_64, ArchKind.X86_32):
                self._emu.write_xmm_u128(0, bits)
            return bits
        return 0

    def _jni_lookup_op(self, emu: EmuContext, args: AbiArgs, name: str) -> Optional[int]:
        if name == "GetVersion":
            return 0x00010008
        if name == "GetJavaVM":
            out_ptr = args.u64(1)
            if out_ptr:
                self._write_ptr(emu, out_ptr, self._vm_ptr)
            return 0
        if name == "DefineClass":
            cls_name = _read_mutf8(emu, args.u64(1))
            buf_ptr = args.u64(3)
            buf_len = args.i32(4)
            if buf_ptr and 0 < buf_len < 0x400000:
                self.defined_classes[cls_name] = emu.memory.read(buf_ptr, buf_len)
            h = self._find_class_handle(cls_name)
            self._record("DefineClass", cls_name, (buf_len,), h)
            return h
        if name == "FindClass":
            cls_name = _read_mutf8(emu, args.u64(1))
            handled, mocked = self._consult_controller(emu, name, cls_name, (), "Object")
            if handled:
                return mocked
            h = self._find_class_handle(cls_name)
            self._record("FindClass", cls_name, (), h)
            return h
        if name in ("GetMethodID", "GetStaticMethodID"):
            cls_obj = self._h2o.get(args.u64(1))
            mname = _read_mutf8(emu, args.u64(2))
            msig = _read_mutf8(emu, args.u64(3))
            owner = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else "unknown"
            is_static = name == "GetStaticMethodID"
            if self._jar_index is not None and not self._jar_index.has_method(owner, mname, msig):
                self._record("MetadataMiss", f"{owner}.{mname}{msig}", ())
            mid = self._alloc_handle(
                _JMember(owner, mname, msig, is_static),
                SymbolicHostObject(self._next_handle, "method", owner, mname, msig, is_static),
            )
            self._record(name, f"{owner}.{mname}{msig}", (), mid)
            return mid
        if name in ("GetFieldID", "GetStaticFieldID"):
            cls_obj = self._h2o.get(args.u64(1))
            fname = _read_mutf8(emu, args.u64(2))
            fsig = _read_mutf8(emu, args.u64(3))
            owner = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else "unknown"
            is_static = name == "GetStaticFieldID"
            fid = self._alloc_handle(
                _JMember(owner, fname, fsig, is_static),
                SymbolicHostObject(self._next_handle, "field", owner, fname, fsig, is_static),
            )
            self._record(name, f"{owner}.{fname}:{fsig}", (), fid)
            return fid
        if name == "RegisterNatives":
            cls_obj = self._h2o.get(args.u64(1))
            owner = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else "unknown"
            methods_ptr = args.u64(2)
            count = args.i32(3)
            stride = self._ptr_size * 3
            for idx in range(max(count, 0)):
                base = methods_ptr + idx * stride
                n_ptr = self._read_ptr(emu, base)
                s_ptr = self._read_ptr(emu, base + self._ptr_size)
                f_ptr = self._read_ptr(emu, base + self._ptr_size * 2)
                mname = _read_mutf8(emu, n_ptr)
                msig = _read_mutf8(emu, s_ptr)
                is_static = False
                if self._jar_index is not None:
                    cm = self._jar_index.get_class(owner)
                    if cm and (mname, msig) in cm.methods:
                        is_static = bool(cm.methods[(mname, msig)] & 0x0008)
                binding = JniBinding(f_ptr, owner, mname, msig, is_static, "RegisterNatives")
                self._bindings.append(binding)
                self._record("RegisterNatives", f"{owner}.{mname}{msig}", (f_ptr,), 0)
            return 0
        return None

    def _jni_string_buffer_op(self, emu: EmuContext, args: AbiArgs, name: str) -> Optional[int]:
        if name == "NewStringUTF":
            text = _read_mutf8(emu, args.u64(1))
            handled, mocked = self._consult_controller(emu, name, text, (), "Object")
            if handled:
                return mocked
            self.captured_strings.append(text)
            h = self._alloc_handle(_JObj("java/lang/String", text), SymbolicHostObject(self._next_handle, "string", "java/lang/String", text))
            self._record("NewStringUTF", text, (), h)
            return h
        if name == "NewString":
            ptr, length = args.u64(1), max(args.i32(2), 0)
            text = emu.memory.read(ptr, length * 2).decode("utf-16le", errors="replace") if ptr and length > 0 else ""
            h = self._alloc_handle(_JObj("java/lang/String", text), SymbolicHostObject(self._next_handle, "string", "java/lang/String", text))
            self._record("NewString", text, (), h)
            return h
        if name == "GetStringLength":
            s_obj = self._h2o.get(args.u64(1))
            text = s_obj.value if isinstance(s_obj, _JObj) and isinstance(s_obj.value, str) else ""
            return len(text)
        if name == "GetStringChars":
            s_obj = self._h2o.get(args.u64(1))
            text = s_obj.value if isinstance(s_obj, _JObj) and isinstance(s_obj.value, str) else ""
            buf = self._alloc_heap(text.encode("utf-16le") + b"\x00\x00")
            if args.u64(2):
                emu.memory.write_u8(args.u64(2), 0)
            return buf
        if name == "GetStringUTFChars":
            s_obj = self._h2o.get(args.u64(1))
            text = s_obj.value if isinstance(s_obj, _JObj) and isinstance(s_obj.value, str) else ""
            buf = self._alloc_heap(_encode_mutf8(text) + b"\x00")
            is_copy = args.u64(2)
            if is_copy:
                emu.memory.write_u8(is_copy, 0)
            return buf
        if name == "GetStringUTFLength":
            s_obj = self._h2o.get(args.u64(1))
            text = s_obj.value if isinstance(s_obj, _JObj) and isinstance(s_obj.value, str) else ""
            return len(_encode_mutf8(text))
        if name == "NewDirectByteBuffer":
            addr = args.u64(1)
            cap = args.i64(2)
            if not addr or cap < 0:
                return 0
            h = self._alloc_handle(_JObj("java/nio/DirectByteBuffer", (addr, cap)))
            self._record("NewDirectByteBuffer", f"{addr:#x}", (cap,), h)
            return h
        if name == "GetDirectBufferAddress":
            h = args.u64(1)
            obj = self._h2o.get(h)
            addr = int(obj.value[0]) if isinstance(obj, _JObj) and isinstance(obj.value, tuple) and len(obj.value) == 2 else 0
            self._record("GetDirectBufferAddress", f"{h:#x}", (), addr)
            return addr
        if name == "GetDirectBufferCapacity":
            h = args.u64(1)
            obj = self._h2o.get(h)
            cap = int(obj.value[1]) if isinstance(obj, _JObj) and isinstance(obj.value, tuple) and len(obj.value) == 2 else -1
            self._record("GetDirectBufferCapacity", f"{h:#x}", (), cap)
            return cap
        return None

    def _jni_ref_exc_obj_op(self, emu: EmuContext, args: AbiArgs, name: str) -> Optional[int]:
        if name in (
            "ReleaseStringChars", "EnsureLocalCapacity", "PushLocalFrame",
            "ReleaseStringUTFChars", "DeleteLocalRef", "DeleteGlobalRef", "DeleteWeakGlobalRef", "MonitorEnter", "MonitorExit",
        ):
            return 0
        if name == "GetStringRegion":
            obj = self._h2o.get(args.u64(1))
            start, length, buf = args.i32(2), args.i32(3), args.u64(4)
            text = obj.value if isinstance(obj, _JObj) and isinstance(obj.value, str) else ""
            if buf and start >= 0 and length > 0:
                sub = text[start:start + length]
                emu.memory.write(buf, sub.encode("utf-16le"))
            return 0
        if name == "GetStringUTFRegion":
            obj = self._h2o.get(args.u64(1))
            start, length, buf = args.i32(2), args.i32(3), args.u64(4)
            text = obj.value if isinstance(obj, _JObj) and isinstance(obj.value, str) else ""
            if buf and start >= 0 and length >= 0:
                sub = text[start:start + length]
                emu.memory.write(buf, _encode_mutf8(sub) + b"\x00")
            return 0
        if name in ("PopLocalFrame", "NewGlobalRef", "NewLocalRef", "NewWeakGlobalRef"):
            return args.u64(1)
        if name == "GetSuperclass":
            cls_obj = self._h2o.get(args.u64(1))
            cls_name = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else ""
            meta = self._jar_index.get_class(cls_name) if (self._jar_index is not None and cls_name) else None
            return self._find_class_handle(meta.super_name if (meta is not None and meta.super_name) else "java/lang/Object")
        if name == "IsAssignableFrom":
            sub_obj = self._h2o.get(args.u64(1))
            sup_obj = self._h2o.get(args.u64(2))
            sub_name = sub_obj.value if isinstance(sub_obj, _JObj) and isinstance(sub_obj.value, str) else ""
            sup_name = sup_obj.value if isinstance(sup_obj, _JObj) and isinstance(sup_obj.value, str) else ""
            if sub_name and sup_name and self._jar_index is not None:
                if self._jar_index.get_class(sub_name) is not None and self._jar_index.get_class(sup_name) is not None:
                    return 1 if self._is_subclass(sub_name, sup_name) else 0
            return 1
        if name == "GetObjectRefType":
            return 1
        if name in ("FromReflectedMethod", "FromReflectedField", "ToReflectedMethod", "ToReflectedField", "GetModule"):
            return self._alloc_handle(_JObj("reflect"))
        if name == "Throw":
            t_obj = self._h2o.get(args.u64(1))
            owner = t_obj.cls if isinstance(t_obj, _JObj) else "java/lang/Throwable"
            self._pending_exception = f"{owner}: thrown"
            self._record("Throw", owner, (), 0)
            return 0
        if name == "ThrowNew":
            cls_obj = self._h2o.get(args.u64(1))
            owner = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else "java/lang/Exception"
            msg = _read_mutf8(emu, args.u64(2))
            self._pending_exception = f"{owner}: {msg}"
            self._record("ThrowNew", owner, (msg,), 0)
            return 0
        if name == "ExceptionCheck":
            handled, mocked = self._consult_controller(emu, name, "ExceptionCheck", (), "Boolean")
            return mocked if handled else (1 if self._pending_exception is not None else 0)
        if name == "ExceptionClear":
            self._consult_controller(emu, name, "ExceptionClear", (), "Void")
            self._pending_exception = None
            return 0
        if name == "ExceptionOccurred":
            handled, mocked = self._consult_controller(emu, name, "ExceptionOccurred", (), "Object")
            if handled:
                return mocked
            if self._pending_exception is None:
                return 0
            return self._alloc_handle(_JObj("java/lang/Throwable", self._pending_exception))
        if name == "AllocObject":
            cls_obj = self._h2o.get(args.u64(1))
            owner = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else "java/lang/Object"
            h = self._alloc_handle(_JObj(owner))
            self._record("AllocObject", owner, (), h)
            return h
        if name in ("NewObject", "NewObjectA", "NewObjectV"):
            cls_obj = self._h2o.get(args.u64(1))
            mid_obj = self._h2o.get(args.u64(2))
            owner = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else "java/lang/Object"
            sig = mid_obj.sig if isinstance(mid_obj, _JMember) else "()V"
            call_args = [] if name == "NewObjectV" else self._read_call_args(emu, args, sig, name == "NewObjectA")
            handled, mocked = self._consult_controller(emu, name, f"{owner}.<init>{sig}", call_args, "Object")
            if handled:
                return mocked
            h = self._alloc_handle(_JObj(owner, None))
            self._record(name, f"{owner}.<init>{sig}", tuple(call_args), h)
            return h
        if name == "GetObjectClass":
            obj = self._h2o.get(args.u64(1))
            owner = obj.cls if isinstance(obj, _JObj) else "java/lang/Object"
            return self._find_class_handle(owner)
        if name == "IsInstanceOf":
            obj = self._h2o.get(args.u64(1))
            cls_obj = self._h2o.get(args.u64(2))
            target_cls = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else ""
            if isinstance(obj, _JObj):
                return 1 if self._is_subclass(obj.cls, target_cls) else 0
            return 0
        if name == "IsSameObject":
            return 1 if args.u64(1) == args.u64(2) else 0
        return None

    def _jni_array_op(self, emu: EmuContext, args: AbiArgs, name: str) -> Optional[int]:
        if name == "NewObjectArray":
            length = max(args.i32(1), 0)
            init_obj = self._h2o.get(args.u64(3)) if args.u64(3) else None
            cls_obj = self._h2o.get(args.u64(2))
            elem_cls = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else "java/lang/Object"
            return self._alloc_handle(_JObj(f"[L{elem_cls};", [init_obj] * length))
        if name == "GetObjectArrayElement":
            arr = self._h2o.get(args.u64(1))
            idx = args.i32(2)
            if isinstance(arr, _JObj) and isinstance(arr.value, list) and 0 <= idx < len(arr.value):
                return self._box_return("Object", arr.value[idx])
            return 0
        if name == "SetObjectArrayElement":
            arr = self._h2o.get(args.u64(1))
            idx = args.i32(2)
            if isinstance(arr, _JObj) and isinstance(arr.value, list) and 0 <= idx < len(arr.value):
                arr.value[idx] = self._h2o.get(args.u64(3))
            return 0
        if (name.startswith("Get") and name.endswith("ArrayElements")) or name == "GetPrimitiveArrayCritical":
            kind = name[3:-13] if name.endswith("ArrayElements") else ""
            arr = self._h2o.get(args.u64(1))
            if args.u64(2):
                emu.memory.write_u8(args.u64(2), 0)
            if isinstance(arr, _JObj) and isinstance(arr.value, list):
                if not kind:
                    rev = {"Z": "Boolean", "B": "Byte", "C": "Char", "S": "Short", "I": "Int", "J": "Long", "F": "Float", "D": "Double"}
                    kind = rev.get(arr.cls[1:2], "")
                if kind in ARRAY_ELEM:
                    _, _, fmt = ARRAY_ELEM[kind]
                    return self._alloc_heap(struct.pack(f"<{len(arr.value)}{fmt}", *arr.value))
            return 0
        if (name.startswith("Release") and name.endswith("ArrayElements")) or name == "ReleasePrimitiveArrayCritical":
            return 0
        if name == "GetArrayLength":
            arr = self._h2o.get(args.u64(1))
            return len(arr.value) if isinstance(arr, _JObj) and isinstance(arr.value, list) else 0
        if name.startswith("New") and name.endswith("Array") and name != "NewObjectArray":
            kind = name[3:-5]
            length = max(args.i32(1), 0)
            return self._alloc_handle(_JObj(f"[{ARRAY_ELEM[kind][0]}", [0] * length))
        if name.startswith("Set") and name.endswith("ArrayRegion"):
            kind = name[3:-11]
            arr = self._h2o.get(args.u64(1))
            start, length, buf = args.i32(2), args.i32(3), args.u64(4)
            _, esize, fmt = ARRAY_ELEM[kind]
            if isinstance(arr, _JObj) and isinstance(arr.value, list) and 0 < length < 0x100000 and buf:
                vals = struct.unpack(f"<{length}{fmt}", emu.memory.read(buf, length * esize))
                for k, v in enumerate(vals):
                    if 0 <= start + k < len(arr.value):
                        arr.value[start + k] = v
            return 0
        if name.startswith("Get") and name.endswith("ArrayRegion"):
            kind = name[3:-11]
            arr = self._h2o.get(args.u64(1))
            start, length, buf = args.i32(2), args.i32(3), args.u64(4)
            _, esize, fmt = ARRAY_ELEM[kind]
            if isinstance(arr, _JObj) and isinstance(arr.value, list) and 0 < length < 0x100000 and buf:
                slice_vals = arr.value[max(start, 0):max(start, 0) + length]
                if slice_vals:
                    emu.memory.write(buf, struct.pack(f"<{len(slice_vals)}{fmt}", *slice_vals))
            return 0
        return None

    def _jni_field_op(self, emu: EmuContext, args: AbiArgs, name: str) -> Optional[int]:
        if name.startswith("GetStatic") and name.endswith("Field"):
            fobj = self._h2o.get(args.u64(2))
            if isinstance(fobj, _JMember):
                rtype = name[9:-5]
                tgt = f"{fobj.cls}.{fobj.name}:{fobj.sig}"
                handled, mocked = self._consult_controller(emu, name, tgt, (), rtype)
                if handled:
                    return mocked
                skey = (fobj.cls, fobj.name, fobj.sig)
                if skey not in self._statics and self.default_object_placeholders and rtype == "Object":
                    val: object = _placeholder_obj_for_desc(fobj.sig)
                    self._statics[skey] = val
                else:
                    val = self._statics.get(skey, 0)
                self._record(name, tgt, (), val)
                boxed = self._box_return(rtype, val)
                if self._arch_kind == ArchKind.X86_32 and rtype == "Long":
                    emu.write_reg("edx", (boxed >> 32) & MASK32)
                return boxed
            return 0
        if name.startswith("SetStatic") and name.endswith("Field"):
            fobj = self._h2o.get(args.u64(2))
            if isinstance(fobj, _JMember):
                ftype = name[9:-5]
                val = args.i64(3) if ftype == "Long" else (args.f32(3) if ftype == "Float" else (args.f64(3) if ftype == "Double" else (args.i32(3) if ftype != "Object" else self._h2o.get(args.u64(3)))))
                tgt = f"{fobj.cls}.{fobj.name}:{fobj.sig}"
                self._consult_controller(emu, name, tgt, (val,), "Void")
                self._statics[(fobj.cls, fobj.name, fobj.sig)] = val
                self._record(name, tgt, (val,), None)
            return 0
        if name.startswith("Get") and name.endswith("Field") and name != "GetFieldID":
            obj = self._h2o.get(args.u64(1))
            fobj = self._h2o.get(args.u64(2))
            if isinstance(fobj, _JMember):
                rtype = name[3:-5]
                tgt = f"{fobj.cls}.{fobj.name}:{fobj.sig}"
                handled, mocked = self._consult_controller(emu, name, tgt, (obj,), rtype)
                if handled:
                    return mocked
                val = obj.fields.get((fobj.name, fobj.sig), 0) if isinstance(obj, _JObj) else 0
                self._record(name, tgt, (), val)
                return self._box_return(rtype, val)
            return 0
        if name.startswith("Set") and name.endswith("Field"):
            obj = self._h2o.get(args.u64(1))
            fobj = self._h2o.get(args.u64(2))
            if isinstance(fobj, _JMember):
                ftype = name[3:-5]
                val = args.i64(3) if ftype == "Long" else (args.f32(3) if ftype == "Float" else (args.f64(3) if ftype == "Double" else (args.i32(3) if ftype != "Object" else self._h2o.get(args.u64(3)))))
                tgt = f"{fobj.cls}.{fobj.name}:{fobj.sig}"
                self._consult_controller(emu, name, tgt, (val,), "Void")
                if isinstance(obj, _JObj):
                    obj.fields[(fobj.name, fobj.sig)] = val
                self._record(name, tgt, (val,), None)
            return 0
        return None

    def _jni_call_op(self, emu: EmuContext, args: AbiArgs, name: str) -> int:
        is_static = name.startswith("CallStatic")
        is_nonvirtual = name.startswith("CallNonvirtual")
        prefix_len = 10 if is_static else (14 if is_nonvirtual else 4)
        is_arr_form = name.endswith("A")
        is_va_form = name.endswith("V")
        tail = name[prefix_len:]
        if is_arr_form or is_va_form:
            tail = tail[:-1]
        ret_type = tail[:-6]
        mid_idx = 3 if is_nonvirtual else 2
        mid_obj = self._h2o.get(args.u64(mid_idx))
        if not isinstance(mid_obj, _JMember):
            return 0
        call_args = self._read_call_args(
            emu,
            args,
            mid_obj.sig,
            is_arr_form,
            is_va_form,
            first_arg_idx=4 if is_nonvirtual else 3,
        )
        key = (mid_obj.cls, mid_obj.name, mid_obj.sig)
        tgt = f"{mid_obj.cls}.{mid_obj.name}{mid_obj.sig}"
        handled, mocked = self._consult_controller(emu, name, tgt, call_args, ret_type)
        if handled:
            return mocked
        if self._mode == HostMode.SYMBOLIC:
            self._record(name, tgt, tuple(call_args), "symbolic")
            return self._alloc_handle(_JObj("symbolic/Result", key), SymbolicHostObject(self._next_handle, "call_result", mid_obj.cls, mid_obj.name, mid_obj.sig, is_static))
        stub = self._java_stubs.get(key)
        if stub is not None:
            result = stub(call_args)
        elif self._mini_jvm is not None and self._mini_jvm.has_method(mid_obj.cls, mid_obj.name, mid_obj.sig):
            params_sig, _ret_desc = parse_jvm_signature(mid_obj.sig)
            conv_args = [
                self._to_mini_jvm_value(arg, params_sig[i] if i < len(params_sig) else None)
                for i, arg in enumerate(call_args)
            ]
            recv_raw = None if is_static else self._h2o.get(args.u64(1))
            recv_vm = None if is_static else self._to_mini_jvm_value(recv_raw)
            try:
                raw_res = self._mini_jvm.invoke(mid_obj.cls, mid_obj.name, mid_obj.sig, conv_args, recv=recv_vm)
            except _MiniJavaThrow as jt:
                self._pending_exception = f"{jt.cls}: {jt.message}"
                self._record("mini_jvm_throw", tgt, tuple(call_args), self._pending_exception)
                return 0
            if not is_static and isinstance(recv_raw, _JObj) and isinstance(recv_vm, _MiniJObj):
                for fname, fval in recv_vm.fields.items():
                    matched_key = next((k for k in recv_raw.fields if k[0] == fname), (fname, ""))
                    recv_raw.fields[matched_key] = self._from_mini_jvm_value(fval, "Object")
            result = self._from_mini_jvm_value(raw_res, ret_type)
        elif self.default_object_placeholders:
            if mid_obj.name == "loadClass" and call_args and isinstance(call_args[0], _JObj) and isinstance(call_args[0].value, str):
                return self._find_class_handle(call_args[0].value.replace(".", "/"))
            if mid_obj.name == "intern" and not is_static:
                return args.u64(1)
            if mid_obj.name in ("readLine", "getenv", "getProperty", "getResource", "getResourceAsStream", "getAnnotation", "read", "readAllBytes"):
                result = -1 if mid_obj.name == "read" and ret_type == "Int" else 0
            elif ret_type == "Object":
                _, rdesc = parse_jvm_signature(mid_obj.sig)
                result = _placeholder_obj_for_desc(rdesc)
            else:
                result = 0
        else:
            result = 0
        self._record("host_call", tgt, tuple(call_args), result)
        boxed = self._box_return(ret_type, result)
        if self._arch_kind == ArchKind.X86_32 and ret_type == "Long":
            emu.write_reg("edx", (boxed >> 32) & MASK32)
        return boxed

    def _make_jni_handler(self, name: str) -> Callable[[EmuContext, AbiArgs], int]:
        def _handler(emu: EmuContext, args: AbiArgs) -> int:
            for dispatcher in (
                self._jni_lookup_op,
                self._jni_string_buffer_op,
                self._jni_ref_exc_obj_op,
                self._jni_array_op,
                self._jni_field_op,
            ):
                res = dispatcher(emu, args, name)
                if res is not None:
                    return res
            if (name.startswith("CallStatic") or name.startswith("CallNonvirtual") or name.startswith("Call")) and ("Method" in name):
                return self._jni_call_op(emu, args, name)
            return 0
        return _handler

    def call_function(self, emu: EmuContext, fn: FunctionUnit, args: Sequence[object]) -> ExecutionTrace:
        self._events.clear()
        self._pending_exception = None
        raw_args: list[int] = [self._env_ptr, 0]
        if fn.binding is not None:
            raw_args[1] = self._find_class_handle(fn.binding.java_owner)
        for a in args:
            if isinstance(a, str):
                raw_args.append(self._alloc_handle(_JObj("java/lang/String", a)))
            elif isinstance(a, bool):
                raw_args.append(1 if a else 0)
            elif isinstance(a, int):
                raw_args.append(a & (MASK32 if self._arch_kind == ArchKind.X86_32 else MASK64))
            else:
                raw_args.append(0)
        stop = emu.call(fn.entry_addr, tuple(raw_args), abi=self._call_abi, budget=ExecBudget(max_instructions=2_000_000, max_wall_seconds=10.0))
        ret_val = stop.return_value
        if fn.binding is not None:
            _, rdesc = parse_jvm_signature(fn.binding.java_desc)
            if rdesc in ("I", "B", "S"):
                v = ret_val & MASK32
                ret_val = v - (1 << 32) if v & (1 << 31) else v
            elif rdesc == "Z":
                ret_val = bool(ret_val & 1)
            elif rdesc == "J":
                if self._arch_kind == ArchKind.X86_32:
                    v = ((emu.read_reg("edx") & MASK32) << 32) | (ret_val & MASK32)
                else:
                    v = ret_val & MASK64
                ret_val = v - (1 << 64) if v & (1 << 63) else v
            elif rdesc == "V":
                ret_val = None
        return ExecutionTrace(
            args=tuple(args),
            return_value=ret_val,
            exception=self._pending_exception,
            events=tuple(self._events),
            instructions_run=stop.instructions_run,
            stop_reason=stop.reason.name,
        )
