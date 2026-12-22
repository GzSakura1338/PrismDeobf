from __future__ import annotations

import struct
from typing import Callable, Optional, Sequence

from prismdeobf.api.sandbox import SandboxPersona

REG_SZ = 1
REG_DWORD = 4


def _norm_key(key_path: str) -> str:
    k = key_path.strip().replace("/", "\\").strip("\\").upper()
    aliases = {
        "HKEY_LOCAL_MACHINE": "HKLM",
        "HKEY_CURRENT_USER": "HKCU",
        "HKEY_CLASSES_ROOT": "HKCR",
    }
    for full, short in aliases.items():
        if k == full or k.startswith(full + "\\"):
            k = short + k[len(full):]
            break
    return k


class VirtualRegistryImpl:
    def __init__(
        self,
        persona: Optional[SandboxPersona] = None,
        *,
        wow64_view: bool = False,
        on_event: Optional[Callable[[str, str, str, str], None]] = None,
    ) -> None:
        self._persona = persona or SandboxPersona()
        self._wow64_view = wow64_view
        self._on_event = on_event
        self._values: dict[tuple[str, str], tuple[int, bytes]] = {}
        self._missing: list[tuple[str, str]] = []
        self._seed_defaults()

    def _seed_defaults(self) -> None:
        p = self._persona
        self.set_value(r"HKLM\SOFTWARE\Microsoft\Cryptography", "MachineGuid", REG_SZ, (p.machine_guid + "\x00").encode("utf-8"))
        self.set_value(r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion", "ProductName", REG_SZ, b"Windows 10 Pro\x00")
        self.set_value(r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion", "CurrentBuildNumber", REG_SZ, (p.os_build + "\x00").encode("utf-8"))
        self.set_value(r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString", REG_SZ, (p.cpu_brand + "\x00").encode("utf-8"))
        self.set_value(r"HKCU\Environment", "TEMP", REG_SZ, b"C:\\Temp\x00")
        self.set_value(r"HKCU\Environment", "USERNAME", REG_SZ, (p.username + "\x00").encode("utf-8"))
        self.set_value(r"HKLM\SYSTEM\CurrentControlSet\Control\ComputerName\ComputerName", "ComputerName", REG_SZ, (p.hostname + "\x00").encode("utf-8"))
        self.set_value(r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion", "ProgramFilesDir", REG_SZ, b"C:\\Program Files\x00")
        self.set_value(r"HKLM\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion", "ProgramFilesDir", REG_SZ, b"C:\\Program Files (x86)\x00")
        self.set_value(r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion", "InstallDate", REG_DWORD, struct.pack("<I", p.base_epoch_seconds))

    def _emit(self, category: str, target: str, detail: str) -> None:
        if self._on_event is not None:
            self._on_event(category, "vreg", target, detail)

    def _lookup_candidates(self, key_norm: str) -> list[str]:
        cands = [key_norm]
        if self._wow64_view:
            if key_norm.startswith("HKLM\\SOFTWARE\\") and not key_norm.startswith("HKLM\\SOFTWARE\\WOW6432NODE\\"):
                cands.insert(0, key_norm.replace("HKLM\\SOFTWARE\\", "HKLM\\SOFTWARE\\WOW6432NODE\\", 1))
        elif key_norm.startswith("HKLM\\SOFTWARE\\WOW6432NODE\\"):
            cands.append(key_norm.replace("HKLM\\SOFTWARE\\WOW6432NODE\\", "HKLM\\SOFTWARE\\", 1))
        return cands

    def query_value(self, key_path: str, value_name: str) -> Optional[tuple[int, bytes]]:
        kn = _norm_key(key_path)
        vn = value_name.lower()
        for cand in self._lookup_candidates(kn):
            item = self._values.get((cand, vn))
            if item is not None:
                self._emit("reg_query", f"{kn}!{value_name}", f"type={item[0]} bytes={len(item[1])}")
                return item
        self._missing.append((kn, value_name))
        self._emit("reg_query", f"{kn}!{value_name}", "missing")
        return None

    def set_value(self, key_path: str, value_name: str, reg_type: int, data: bytes) -> None:
        kn = _norm_key(key_path)
        self._values[(kn, value_name.lower())] = (reg_type, bytes(data))

    def queried_missing_keys(self) -> Sequence[tuple[str, str]]:
        return tuple(self._missing)

    def export_state(self) -> tuple[dict[tuple[str, str], tuple[int, bytes]], tuple[tuple[str, str], ...]]:
        return ({k: (v[0], bytes(v[1])) for k, v in self._values.items()}, tuple(self._missing))

    def restore_state(self, values: dict[tuple[str, str], tuple[int, bytes]], missing: tuple[tuple[str, str], ...]) -> None:
        self._values = {k: (v[0], bytes(v[1])) for k, v in values.items()}
        self._missing = list(missing)


class VirtualEnvImpl:
    def __init__(self, persona: Optional[SandboxPersona] = None, *, platform: str = "windows") -> None:
        p = persona or SandboxPersona()
        if platform.lower().startswith("win"):
            self._env = {
                "COMPUTERNAME": p.hostname,
                "USERNAME": p.username,
                "USERPROFILE": f"C:\\Users\\{p.username}",
                "TEMP": "C:\\Temp",
                "TMP": "C:\\Temp",
                "SystemRoot": "C:\\Windows",
                "PATH": "C:\\Windows\\System32;C:\\Windows",
            }
        else:
            self._env = {
                "HOSTNAME": p.hostname,
                "USER": p.username,
                "HOME": f"/home/{p.username}",
                "TMPDIR": "/tmp",
                "PATH": "/usr/local/bin:/usr/bin:/bin",
            }

    def get(self, name: str) -> Optional[str]:
        if name in self._env:
            return self._env[name]
        for k, v in self._env.items():
            if k.lower() == name.lower():
                return v
        return None

    def set(self, name: str, value: str) -> None:
        self._env[name] = value

    def as_dict(self) -> dict[str, str]:
        return dict(self._env)
