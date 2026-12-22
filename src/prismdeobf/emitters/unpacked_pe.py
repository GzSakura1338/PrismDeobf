from __future__ import annotations

from pathlib import Path
import struct
from typing import Sequence

from prismdeobf.api.spi import EmitArtifact
from prismdeobf.api.model import FunctionUnit, NativeSession


class UnpackedBinaryEmitter:
    emitter_id = "emitter.unpacked-pe"

    def emit(self, session: NativeSession, functions: Sequence[FunctionUnit], out_dir: Path) -> EmitArtifact:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "unpacked.dll"
        img = session.image
        if img.format_name != "pe64":
            out_path = out_dir / "unpacked.bin"
            raw = session.memory.read(img.image_base, img.size_of_image) if session.memory.is_mapped(img.image_base, 1) else img.raw_bytes
            out_path.write_bytes(raw)
            return EmitArtifact(self.emitter_id, out_dir, (out_path,), summary=f"导出原始内存镜像 ({len(raw)} 字节)")

        buf = bytearray(img.raw_bytes)
        for sec in img.sections():
            if sec.raw_size > 0 and session.memory.is_mapped(sec.va, 1):
                take = min(sec.raw_size, sec.vsize)
                try:
                    mem_data = session.memory.read(sec.va, take)
                    buf[sec.raw_offset:sec.raw_offset + take] = mem_data
                except Exception:
                    pass
        oep_va = session.get_ext_value("oep_va") if hasattr(session, "get_ext_value") else None
        if oep_va is None:
            from prismdeobf.api.model import ContextKey
            oep_va = session.get_ext(ContextKey("unpack.oep_va", int))
        if isinstance(oep_va, int) and oep_va >= img.image_base:
            pe_off = struct.unpack_from("<I", buf, 0x3C)[0]
            struct.pack_into("<I", buf, pe_off + 24 + 16, oep_va - img.image_base)
        out_path.write_bytes(bytes(buf))
        return EmitArtifact(self.emitter_id, out_dir, (out_path,), summary=f"导出脱壳 PE64 镜像 ({len(buf)} 字节)")
