from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

from prismdeobf.api.spi import EmitArtifact
from prismdeobf.api.model import FunctionUnit, NativeSession

from .jvm_lowering import lower_ir_to_jvm_record


def _direct_jvm_record(fn: FunctionUnit, lifted: Mapping[str, object]) -> dict[str, object]:
    if fn.binding is not None:
        owner = fn.binding.java_owner
        mname = fn.binding.java_name
        desc = fn.binding.java_desc
        access = 0x0009 if fn.binding.is_static else 0x0001
    else:
        owner = str(fn.metadata.get("java_owner", "com/prism/lifted/LiftedNative"))
        mname = fn.name
        desc = str(fn.metadata.get("java_desc", "()I"))
        access = 0x0009

    return {
        "schema": "prism.lift.v1",
        "owner": owner,
        "name": mname,
        "desc": desc,
        "access": access,
        "entryAddr": f"{fn.entry_addr:#x}",
        "strategy": str(lifted.get("strategy", fn.lifted_strategy or "tmd-jvalue-stackify")),
        "confidence": round(fn.confidence, 4),
        "selfCheckPassed": fn.self_check_passed,
        "selfCheckFailed": fn.self_check_failed,
        "blocks": list(lifted.get("blocks", ())),  # type: ignore[arg-type]
        "tryCatches": list(lifted.get("tryCatches", ())),  # type: ignore[arg-type]
        "goldenTraces": [
            {
                "args": list(tr.args),
                "returnValue": tr.return_value,
                "exception": tr.exception,
                "events": [{"kind": e.kind, "target": e.target, "args": list(e.args), "result": e.result} for e in tr.events],
            }
            for tr in fn.golden_traces
        ],
    }


class JvmLiftBundleEmitter:
    emitter_id = "emitter.jvm-lift-bundle"

    def emit(self, session: NativeSession, functions: Sequence[FunctionUnit], out_dir: Path) -> EmitArtifact:
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = out_dir / "lift_bundle.jsonl"
        manifest_path = out_dir / "manifest.json"
        traces_path = out_dir / "golden_traces.jsonl"

        sorted_fns = sorted(
            (f for f in functions if f.ir_module is not None or isinstance(f.metadata.get("lifted_jvm"), Mapping)),
            key=lambda f: (f.binding.java_owner if f.binding else "", f.name, f.entry_addr),
        )
        records: list[dict[str, object]] = []
        for f in sorted_fns:
            lifted_direct = f.metadata.get("lifted_jvm")
            if isinstance(lifted_direct, Mapping):
                records.append(_direct_jvm_record(f, lifted_direct))
            elif f.ir_module is not None:
                records.append(lower_ir_to_jvm_record(f, f.ir_module))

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
