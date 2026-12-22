from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct

import pefile

DEFAULT_DLLS = (
    "ntdll.dll",
    "kernel32.dll",
    "kernelbase.dll",
    "ucrtbase.dll",
    "msvcrt.dll",
    "user32.dll",
    "advapi32.dll",
    "shell32.dll",
    "shlwapi.dll",
    "gdi32.dll",
    "ole32.dll",
    "winhttp.dll",
    "ws2_32.dll",
)


def extract_manifest(system32_dir: str, dlls: tuple[str, ...] = DEFAULT_DLLS) -> dict[str, object]:
    exports: dict[str, list[list[str | None]]] = {}
    syscalls: dict[str, int] = {}
    for dll in dlls:
        path = Path(system32_dir) / dll
        if not path.is_file():
            continue
        pe = pefile.PE(str(path), fast_load=True)
        try:
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
            if not hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
                continue
            rows: list[list[str | None]] = []
            for sym in pe.DIRECTORY_ENTRY_EXPORT.symbols:
                if not sym.name:
                    continue
                name = sym.name.decode("ascii", errors="ignore")
                fw = sym.forwarder.decode("ascii", errors="ignore") if sym.forwarder else None
                rows.append([name, fw])
                if dll.lower() == "ntdll.dll" and (name.startswith("Nt") or name.startswith("Zw")):
                    raw = pe.get_data(sym.address, 8)
                    if len(raw) == 8 and raw[:4] == b"\x4C\x8B\xD1\xB8":
                        syscalls[name] = struct.unpack_from("<I", raw, 4)[0]
            rows.sort(key=lambda r: r[0] or "")
            exports[dll.lower()] = rows
        finally:
            pe.close()
    return {
        "schema": "prism.win64-exports.v1",
        "source": system32_dir,
        "exports": exports,
        "syscalls": syscalls,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="静态导出 Windows System32 DLL 导出表与 ntdll SSN 清单供跨平台离线脱壳使用")
    parser.add_argument("--system32", default=os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32"))
    parser.add_argument("--out", default="work/win64_sys32_exports.json")
    args = parser.parse_args()

    manifest = extract_manifest(args.system32)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    ex_map = manifest["exports"]
    total = sum(len(v) for v in ex_map.values())  # type: ignore[union-attr]
    print(f"已导出 {len(ex_map)} 个 DLL，共 {total} 项符号、{len(manifest['syscalls'])} 个 SSN -> {out_path}")  # type: ignore[arg-type]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
