from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from prismdeobf.api.spi import EmitArtifact
from prismdeobf.api.model import FunctionUnit, NativeSession


class IdaGhidraSyncEmitter:
    emitter_id = "emitter.ida-sync"

    def emit(self, session: NativeSession, functions: Sequence[FunctionUnit], out_dir: Path) -> EmitArtifact:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "ida_sync.json"
        script_path = out_dir / "apply_ida.py"

        payload = {
            "schema": "prism.ida_sync.v1",
            "imageBase": f"{session.image.image_base:#x}",
            "functions": [
                {
                    "address": f"{fn.entry_addr:#x}",
                    "name": f"{fn.binding.java_owner.replace('/', '_')}_{fn.binding.java_name}" if fn.binding else fn.name,
                    "comment": f"PrismDeobf strategy={fn.lifted_strategy} conf={fn.confidence:.2f}",
                    "jni": (
                        {"owner": fn.binding.java_owner, "name": fn.binding.java_name, "desc": fn.binding.java_desc}
                        if fn.binding else None
                    ),
                }
                for fn in sorted(functions, key=lambda f: f.entry_addr)
            ],
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        apply_script = (
            "import json, pathlib\n"
            "import idc, ida_name\n"
            "data = json.loads((pathlib.Path(__file__).parent / 'ida_sync.json').read_text(encoding='utf-8'))\n"
            "for fn in data['functions']:\n"
            "    ea = int(fn['address'], 16)\n"
            "    ida_name.set_name(ea, fn['name'], ida_name.SN_NOWARN)\n"
            "    idc.set_func_cmt(ea, fn['comment'], 0)\n"
        )
        script_path.write_text(apply_script, encoding="utf-8")
        return EmitArtifact(self.emitter_id, out_dir, (json_path, script_path), summary=f"导出 {len(payload['functions'])} 个 IDA 同步符号")
