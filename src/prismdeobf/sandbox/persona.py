from __future__ import annotations

import hashlib

from prismdeobf.api.sandbox import SandboxPersona


def make_persona(seed: int = 20250601, **overrides: object) -> SandboxPersona:
    h = hashlib.sha256(f"prism-persona:{seed}".encode("utf-8")).digest()
    host_suffix = h[:4].hex().upper()[:7]
    guid = (
        f"{h[0:4].hex()}-{h[4:6].hex()}-4{h[6:8].hex()[1:]}-"
        f"{(0x80 | (h[8] & 0x3F)):02x}{h[9]:02x}-{h[10:16].hex()}"
    )
    vol_serial = int.from_bytes(h[16:20], "little")
    mac = ":".join(f"{b:02X}" for b in (0x00, 0x1B, 0x44, h[20], h[21], h[22]))
    last_octet = 10 + (h[23] % 200)
    defaults: dict[str, object] = {
        "seed": seed,
        "hostname": f"DESKTOP-{host_suffix}",
        "username": "PrismUser",
        "os_build": "19045",
        "machine_guid": guid,
        "volume_serial": vol_serial,
        "mac_address": mac,
        "local_ip": f"192.168.1.{last_octet}",
        "cpu_brand": "Intel(R) Core(TM) i7-4770 CPU @ 3.40GHz",
        "processes": ("System", "smss.exe", "svchost.exe", "explorer.exe", "javaw.exe"),
        "base_epoch_seconds": 1748736000,
    }
    defaults.update(overrides)
    return SandboxPersona(**defaults)  # type: ignore[arg-type]
