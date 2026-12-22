from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from prism_api.emitter import EmitArtifact
from prism_api.model import FunctionUnit, NativeSession

from .jvm_lowering import lower_ir_to_jvm_record


class JvmLiftBundleEmitter:
    emitter_id = "emitter.jvm-lift-bundle"

    def emit(self, session: NativeSession, functions: Sequence[FunctionUnit], out_dir: Path) -> EmitArtifact:
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = out_dir / "lift_bundle.jsonl"
        manifest_path = out_dir / "manifest.json"
        traces_path = out_dir / "golden_traces.jsonl"

        sorted_fns = sorted(
            (f for f in functions if f.ir_module is not None),
            key=lambda f: (f.binding.java_owner if f.binding else "", f.name, f.entry_addr),
        )
        records = [lower_ir_to_jvm_record(f, f.ir_module) for f in sorted_fns if f.ir_module is not None]

        bundle_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records),
            encoding="utf-8",
        )
        trace_lines: list[str] = []
        for r in records:
            for tr in r["goldenTraces"]:  # type: ignore[index]
                trace_lines.append(
                    json.dumps(
                        {"owner": r["owner"], "name": r["name"], "desc": r["desc"], **tr},
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
        traces_path.write_text("".join(trace_lines), encoding="utf-8")

        manifest = {
            "schema": "prism.lift.v1",
            "imageFormat": session.image.format_name,
            "arch": session.arch.kind.value,
            "functionCount": len(records),
            "traceCount": len(trace_lines),
            "files": ["lift_bundle.jsonl", "golden_traces.jsonl"],
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        return EmitArtifact(
            emitter_id=self.emitter_id,
            out_dir=out_dir,
            files=(bundle_path, traces_path, manifest_path),
            summary=f"导出 {len(records)} 个 prism.lift.v1 函数与 {len(trace_lines)} 条黄金 Trace",
            metadata={"function_count": len(records), "trace_count": len(trace_lines)},
        )
