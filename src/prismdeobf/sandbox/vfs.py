from __future__ import annotations

from dataclasses import dataclass
import hashlib
import posixpath
from typing import Callable, Optional, Sequence

from prismdeobf.api.sandbox import SandboxPersona


@dataclass(slots=True)
class VirtualFileHandle:
    handle: int
    path: str
    offset: int = 0
    writable: bool = False
    is_dir: bool = False


class OverlayVfsImpl:
    def __init__(
        self,
        *,
        platform: str = "windows",
        persona: Optional[SandboxPersona] = None,
        synthetic_proc: bool = True,
        on_event: Optional[Callable[[str, str, str, str], None]] = None,
    ) -> None:
        self.platform = platform.lower()
        self._is_win = self.platform.startswith("win")
        self._persona = persona or SandboxPersona()
        self._on_event = on_event
        self._write_layer: dict[str, Optional[bytes]] = {}
        self._ro_mounts: dict[str, bytes] = {}
        self._synthetic: dict[str, bytes] = {}
        self._dynamic: dict[str, Callable[[], bytes]] = {}
        self._handles: dict[int, VirtualFileHandle] = {}
        self._next_handle = 0xF000 if self._is_win else 16
        self._rng_counter = 0
        self.wow64_redirect = self._is_win
        self._init_synthetic(synthetic_proc)

    def _emit(self, category: str, source: str, target: str, detail: str) -> None:
        if self._on_event is not None:
            self._on_event(category, source, target, detail)

    def _init_synthetic(self, synthetic_proc: bool) -> None:
        if self._is_win:
            self._synthetic[self.normalize_path(r"C:\Windows\System32\drivers\etc\hosts")] = (
                b"127.0.0.1 localhost\r\n"
            )
            self._synthetic[self.normalize_path(rf"C:\Users\{self._persona.username}\AppData\Roaming\.keep")] = b""
            self._synthetic[self.normalize_path(r"C:\Temp\.keep")] = b""
            self._synthetic[self.normalize_path(r"C:\Windows\SysWOW64\.keep")] = b""
        else:
            self._synthetic["/etc/hosts"] = b"127.0.0.1 localhost\n"
            self._synthetic["/etc/resolv.conf"] = b"nameserver 10.255.0.1\n"
            self._synthetic["/tmp/.keep"] = b""
            if synthetic_proc:
                self._dynamic["/proc/self/status"] = self._synth_proc_status
                self._dynamic["/proc/self/cmdline"] = lambda: b"java\x00"
                self._dynamic["/proc/self/cpuinfo"] = self._synth_cpuinfo
                self._dynamic["/proc/cpuinfo"] = self._synth_cpuinfo
                self._dynamic["/proc/self/maps"] = lambda: b"5500000000-5500004000 r-xp 00000000 00:00 0 /app/libtarget.so\n"
                self._dynamic["/dev/urandom"] = self._synth_urandom

    def _synth_proc_status(self) -> bytes:
        text = (
            "Name:\tjava\n"
            "State:\tR (running)\n"
            "Tgid:\t1000\n"
            "Pid:\t1000\n"
            "PPid:\t1\n"
            "TracerPid:\t0\n"
            "Uid:\t1000\t1000\t1000\t1000\n"
        )
        return text.encode("utf-8")

    def _synth_cpuinfo(self) -> bytes:
        text = (
            "processor\t: 0\n"
            "BogoMIPS\t: 48.00\n"
            "Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32\n"
            "CPU implementer\t: 0x41\n"
            "CPU architecture: 8\n"
            f"model name\t: {self._persona.cpu_brand}\n"
        )
        return text.encode("utf-8")

    def _synth_urandom(self) -> bytes:
        self._rng_counter += 1
        return hashlib.sha256(f"{self._persona.seed}:urandom:{self._rng_counter}".encode()).digest()

    def register_dynamic(self, virtual_path: str, provider: Callable[[], bytes]) -> None:
        self._dynamic[self.normalize_path(virtual_path)] = provider

    def normalize_path(self, raw_path: str) -> str:
        p = raw_path.strip()
        for prefix in ("\\??\\", "\\\\?\\", "\\\\.\\"):
            if p.startswith(prefix):
                p = p[len(prefix):]
        p = p.replace("\\", "/")
        if self._is_win:
            drive = ""
            if len(p) >= 2 and p[1] == ":" and p[0].isalpha():
                drive = p[0].lower() + ":"
                p = p[2:]
            norm = posixpath.normpath("/" + p.lstrip("/"))
            if norm.startswith("/.."):
                norm = "/"
            return (drive + norm).lower() if drive else norm.lower()
        norm = posixpath.normpath("/" + p.lstrip("/"))
        return norm

    def _candidate_keys(self, norm: str) -> list[str]:
        keys = [norm]
        if self._is_win and self.wow64_redirect and ":/windows/system32/" in norm:
            keys.insert(0, norm.replace(":/windows/system32/", ":/windows/syswow64/", 1))
        return keys

    def mount_readonly(self, virtual_path: str, data: bytes) -> None:
        self._ro_mounts[self.normalize_path(virtual_path)] = bytes(data)

    def _lookup_raw(self, norm: str) -> tuple[bool, Optional[bytes]]:
        for key in self._candidate_keys(norm):
            if key in self._write_layer:
                val = self._write_layer[key]
                return (val is not None, val)
            if key in self._ro_mounts:
                return (True, self._ro_mounts[key])
            if key in self._dynamic:
                return (True, self._dynamic[key]())
            if key in self._synthetic:
                return (True, self._synthetic[key])
        return (False, None)

    def exists(self, raw_path: str) -> bool:
        norm = self.normalize_path(raw_path)
        found, _ = self._lookup_raw(norm)
        return found

    def read_file(self, raw_path: str, *, source: str = "os") -> Optional[bytes]:
        if ".." in raw_path.replace("\\", "/").split("/"):
            self._emit("fs_denied", source, raw_path, "path_traversal_blocked")
            return None
        norm = self.normalize_path(raw_path)
        found, data = self._lookup_raw(norm)
        if not found or data is None:
            self._emit("fs_denied", source, raw_path, "not_mounted")
            return None
        self._emit("fs_read", source, norm, f"bytes={len(data)}")
        return data

    def write_file(self, raw_path: str, data: bytes, *, source: str = "os") -> None:
        if ".." in raw_path.replace("\\", "/").split("/"):
            self._emit("fs_denied", source, raw_path, "write_traversal_blocked")
            return
        norm = self.normalize_path(raw_path)
        self._write_layer[norm] = bytes(data)
        self._emit("fs_write", source, norm, f"bytes={len(data)}")

    def delete_file(self, raw_path: str, *, source: str = "os") -> bool:
        norm = self.normalize_path(raw_path)
        found, _ = self._lookup_raw(norm)
        if not found:
            return False
        self._write_layer[norm] = None
        self._emit("fs_write", source, norm, "deleted_tombstone")
        return True

    def list_dir(self, raw_path: str) -> Sequence[str]:
        norm = self.normalize_path(raw_path).rstrip("/") + "/"
        all_keys: set[str] = set()
        all_keys.update(self._ro_mounts.keys())
        all_keys.update(self._synthetic.keys())
        all_keys.update(self._dynamic.keys())
        for k, v in self._write_layer.items():
            if v is None:
                all_keys.discard(k)
            else:
                all_keys.add(k)
        children: set[str] = set()
        for k in all_keys:
            if k.startswith(norm):
                rest = k[len(norm):]
                if rest:
                    children.add(rest.split("/", 1)[0])
        return tuple(sorted(children))

    def open_handle(self, raw_path: str, *, writable: bool = False, source: str = "os") -> int:
        if ".." in raw_path.replace("\\", "/").split("/"):
            self._emit("fs_denied", source, raw_path, "open_traversal_blocked")
            return -1
        norm = self.normalize_path(raw_path)
        found, _ = self._lookup_raw(norm)
        if not found and not writable:
            self._emit("fs_denied", source, raw_path, "open_missing")
            return -1
        if not found and writable:
            self._write_layer[norm] = b""
        h = self._next_handle
        self._next_handle += 1
        self._handles[h] = VirtualFileHandle(handle=h, path=norm, offset=0, writable=writable)
        return h

    def read_handle(self, handle: int, size: int, *, source: str = "os") -> bytes:
        fh = self._handles.get(handle)
        if fh is None:
            return b""
        found, data = self._lookup_raw(fh.path)
        if not found or data is None:
            return b""
        chunk = data[fh.offset:fh.offset + max(size, 0)]
        fh.offset += len(chunk)
        self._emit("fs_read", source, fh.path, f"handle={handle} bytes={len(chunk)}")
        return chunk

    def write_handle(self, handle: int, data: bytes, *, source: str = "os") -> int:
        fh = self._handles.get(handle)
        if fh is None or not fh.writable:
            return 0
        _, cur = self._lookup_raw(fh.path)
        buf = bytearray(cur or b"")
        end = fh.offset + len(data)
        if end > len(buf):
            buf.extend(b"\x00" * (end - len(buf)))
        buf[fh.offset:end] = data
        fh.offset = end
        self._write_layer[fh.path] = bytes(buf)
        self._emit("fs_write", source, fh.path, f"handle={handle} bytes={len(data)}")
        return len(data)

    def seek_handle(self, handle: int, offset: int, whence: int = 0) -> int:
        fh = self._handles.get(handle)
        if fh is None:
            return -1
        _, cur = self._lookup_raw(fh.path)
        length = len(cur or b"")
        if whence == 0:
            fh.offset = max(offset, 0)
        elif whence == 1:
            fh.offset = max(fh.offset + offset, 0)
        elif whence == 2:
            fh.offset = max(length + offset, 0)
        return fh.offset

    def close_handle(self, handle: int) -> bool:
        return self._handles.pop(handle, None) is not None

    def get_handle(self, handle: int) -> Optional[VirtualFileHandle]:
        return self._handles.get(handle)

    def export_state(self) -> tuple[dict[str, Optional[bytes]], dict[int, dict[str, object]]]:
        wl = {k: (None if v is None else bytes(v)) for k, v in self._write_layer.items()}
        hs = {
            h: {"path": fh.path, "offset": fh.offset, "writable": fh.writable, "is_dir": fh.is_dir}
            for h, fh in self._handles.items()
        }
        return wl, hs

    def restore_state(self, write_layer: dict[str, Optional[bytes]], handles: dict[int, dict[str, object]]) -> None:
        self._write_layer = {k: (None if v is None else bytes(v)) for k, v in write_layer.items()}
        self._handles = {
            int(h): VirtualFileHandle(
                handle=int(h),
                path=str(info["path"]),
                offset=int(info["offset"]),
                writable=bool(info["writable"]),
                is_dir=bool(info.get("is_dir", False)),
            )
            for h, info in handles.items()
        }
