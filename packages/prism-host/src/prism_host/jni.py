from __future__ import annotations

from dataclasses import dataclass, field
import struct
from typing import Callable, Optional, Sequence

from prism_api.arch import ArchKind
from prism_api.emu import AbiArgs, EmuContext, ExecBudget, MemProt
from prism_api.host_abi import ExecutionTrace, HostEvent, HostMode, SymbolicHostObject
from prism_api.model import FunctionUnit, JniBinding
from prism_api.sandbox import NetRequest, SandboxService

from .jar_meta import JarMetadataIndex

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


@dataclass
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


class JniHostAbi:
    host_id = "jni"

    def __init__(
        self,
        jar_index: Optional[JarMetadataIndex] = None,
        sandbox: Optional[SandboxService] = None,
    ) -> None:
        self._jar_index = jar_index
        self.sandbox = sandbox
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
        self._emu: Optional[EmuContext] = None
        self._install_sandbox_java_stubs()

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
            jni_area, jni_size, jni_heap, heap_size = 0x60000000, 0x100000, 0x62000000, 0x200000
            self._next_handle = 0x61001000
        elif arch_kind == ArchKind.ARM64:
            self._ptr_size = 8
            self._call_abi = "aapcs64"
            jni_area, jni_size, jni_heap, heap_size = 0x0000006800000000, 0x100000, 0x0000006A00000000, 0x200000
            self._next_handle = 0x0000006900001000
        else:
            self._ptr_size = 8
            self._call_abi = "win64"
            jni_area, jni_size, jni_heap, heap_size = 0x000000CA00000000, 0x100000, 0x000000CC00000000, 0x200000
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

    def _alloc_handle(self, obj: object, sym: Optional[SymbolicHostObject] = None) -> int:
        h = self._next_handle
        self._next_handle += 8
        self._h2o[h] = obj
        if sym is not None:
            self._sym_handles[h] = sym
        return h

    def _alloc_heap(self, data: bytes) -> int:
        addr = self._jni_heap_ptr
        self._jni_heap_ptr += (max(len(data), 1) + 15) & ~15
        assert self._emu is not None
        self._emu.memory.write(addr, data)
        return addr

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

    def _read_call_args(self, emu: EmuContext, args: AbiArgs, sig: str, is_array_form: bool) -> list[object]:
        params, _ret = parse_jvm_signature(sig)
        out: list[object] = []
        if is_array_form:
            arr_ptr = args.u64(3)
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
            ai = 3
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
        return 0

    def _make_jni_handler(self, name: str) -> Callable[[EmuContext, AbiArgs], int]:
        def _handler(emu: EmuContext, args: AbiArgs) -> int:
            if name == "GetVersion":
                return 0x00010008
            if name == "GetJavaVM":
                out_ptr = args.u64(1)
                if out_ptr:
                    self._write_ptr(emu, out_ptr, self._vm_ptr)
                return 0
            if name == "FindClass":
                cls_name = args.cstr(1)
                h = self._find_class_handle(cls_name)
                self._record("FindClass", cls_name, (), h)
                return h
            if name in ("GetMethodID", "GetStaticMethodID"):
                cls_obj = self._h2o.get(args.u64(1))
                mname = args.cstr(2)
                msig = args.cstr(3)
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
                fname = args.cstr(2)
                fsig = args.cstr(3)
                owner = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else "unknown"
                is_static = name == "GetStaticFieldID"
                fid = self._alloc_handle(
                    _JMember(owner, fname, fsig, is_static),
                    SymbolicHostObject(self._next_handle, "field", owner, fname, fsig, is_static),
                )
                self._record(name, f"{owner}.{fname}:{fsig}", (), fid)
                return fid
            if name == "NewStringUTF":
                text = args.cstr(1)
                h = self._alloc_handle(_JObj("java/lang/String", text), SymbolicHostObject(self._next_handle, "string", "java/lang/String", text))
                self._record("NewStringUTF", text, (), h)
                return h
            if name == "GetStringUTFChars":
                s_obj = self._h2o.get(args.u64(1))
                text = s_obj.value if isinstance(s_obj, _JObj) and isinstance(s_obj.value, str) else ""
                buf = self._alloc_heap(text.encode("utf-8") + b"\x00")
                is_copy = args.u64(2)
                if is_copy:
                    emu.memory.write_u8(is_copy, 0)
                return buf
            if name == "GetStringUTFLength":
                s_obj = self._h2o.get(args.u64(1))
                text = s_obj.value if isinstance(s_obj, _JObj) and isinstance(s_obj.value, str) else ""
                return len(text.encode("utf-8"))
            if name in ("ReleaseStringUTFChars", "DeleteLocalRef", "DeleteGlobalRef", "DeleteWeakGlobalRef", "MonitorEnter", "MonitorExit"):
                return 0
            if name in ("NewGlobalRef", "NewLocalRef", "NewWeakGlobalRef"):
                return args.u64(1)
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
                    mname = emu.memory.read_cstr(n_ptr)
                    msig = emu.memory.read_cstr(s_ptr)
                    is_static = False
                    if self._jar_index is not None:
                        cm = self._jar_index.get_class(owner)
                        if cm and (mname, msig) in cm.methods:
                            is_static = bool(cm.methods[(mname, msig)] & 0x0008)
                    binding = JniBinding(f_ptr, owner, mname, msig, is_static, "RegisterNatives")
                    self._bindings.append(binding)
                    self._record("RegisterNatives", f"{owner}.{mname}{msig}", (f_ptr,), 0)
                return 0
            if name == "ThrowNew":
                cls_obj = self._h2o.get(args.u64(1))
                owner = cls_obj.value if isinstance(cls_obj, _JObj) and isinstance(cls_obj.value, str) else "java/lang/Exception"
                msg = args.cstr(2)
                self._pending_exception = f"{owner}: {msg}"
                self._record("ThrowNew", owner, (msg,), 0)
                return 0
            if name == "ExceptionCheck":
                return 1 if self._pending_exception is not None else 0
            if name == "ExceptionClear":
                self._pending_exception = None
                return 0
            if name == "ExceptionOccurred":
                if self._pending_exception is None:
                    return 0
                return self._alloc_handle(_JObj("java/lang/Throwable", self._pending_exception))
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
                if isinstance(arr, _JObj) and isinstance(arr.value, list) and length > 0:
                    vals = struct.unpack(f"<{length}{fmt}", emu.memory.read(buf, length * esize))
                    for k, v in enumerate(vals):
                        if start + k < len(arr.value):
                            arr.value[start + k] = v
                return 0
            if name.startswith("Get") and name.endswith("ArrayRegion"):
                kind = name[3:-11]
                arr = self._h2o.get(args.u64(1))
                start, length, buf = args.i32(2), args.i32(3), args.u64(4)
                _, esize, fmt = ARRAY_ELEM[kind]
                if isinstance(arr, _JObj) and isinstance(arr.value, list) and length > 0:
                    slice_vals = arr.value[start:start + length]
                    emu.memory.write(buf, struct.pack(f"<{len(slice_vals)}{fmt}", *slice_vals))
                return 0
            if name.startswith("GetStatic") and name.endswith("Field"):
                fobj = self._h2o.get(args.u64(2))
                if isinstance(fobj, _JMember):
                    val = self._statics.get((fobj.cls, fobj.name, fobj.sig), 0)
                    rtype = name[9:-5]
                    self._record(name, f"{fobj.cls}.{fobj.name}:{fobj.sig}", (), val)
                    boxed = self._box_return(rtype, val)
                    if self._arch_kind == ArchKind.X86_32 and rtype == "Long":
                        emu.write_reg("edx", (boxed >> 32) & MASK32)
                    return boxed
                return 0
            if name.startswith("SetStatic") and name.endswith("Field"):
                fobj = self._h2o.get(args.u64(2))
                if isinstance(fobj, _JMember):
                    ftype = name[9:-5]
                    val: object = args.i64(3) if ftype == "Long" else (args.i32(3) if ftype != "Object" else self._h2o.get(args.u64(3)))
                    self._statics[(fobj.cls, fobj.name, fobj.sig)] = val
                    self._record(name, f"{fobj.cls}.{fobj.name}:{fobj.sig}", (val,), None)
                return 0
            if (name.startswith("CallStatic") or name.startswith("Call")) and ("Method" in name):
                is_static = name.startswith("CallStatic")
                prefix_len = 10 if is_static else 4
                is_arr_form = name.endswith("A")
                is_va_form = name.endswith("V")
                tail = name[prefix_len:]
                if is_arr_form or is_va_form:
                    tail = tail[:-1]
                ret_type = tail[:-6]
                mid_obj = self._h2o.get(args.u64(2))
                if isinstance(mid_obj, _JMember):
                    call_args = [] if is_va_form else self._read_call_args(emu, args, mid_obj.sig, is_arr_form)
                    key = (mid_obj.cls, mid_obj.name, mid_obj.sig)
                    if self._mode == HostMode.SYMBOLIC:
                        self._record(name, f"{mid_obj.cls}.{mid_obj.name}{mid_obj.sig}", tuple(call_args), "symbolic")
                        return self._alloc_handle(_JObj("symbolic/Result", key), SymbolicHostObject(self._next_handle, "call_result", mid_obj.cls, mid_obj.name, mid_obj.sig, is_static))
                    stub = self._java_stubs.get(key)
                    result = stub(call_args) if stub is not None else 0
                    self._record("host_call", f"{mid_obj.cls}.{mid_obj.name}{mid_obj.sig}", tuple(call_args), result)
                    boxed = self._box_return(ret_type, result)
                    if self._arch_kind == ArchKind.X86_32 and ret_type == "Long":
                        emu.write_reg("edx", (boxed >> 32) & MASK32)
                    return boxed
                return 0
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
