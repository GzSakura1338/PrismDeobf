from __future__ import annotations

import json
from pathlib import Path

from .dsl import RunSummary


def write_reports(summary: RunSummary, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"

    if summary.session is not None:
        fn_rows = [
            {
                "name": fn.name,
                "entryAddr": f"{fn.entry_addr:#x}",
                "lifted": fn.ir_module is not None,
                "strategy": fn.lifted_strategy,
                "confidence": round(fn.confidence, 4),
                "selfCheckPassed": fn.self_check_passed,
                "selfCheckFailed": fn.self_check_failed,
                "goldenTraces": len(fn.golden_traces),
            }
            for fn in summary.session.functions()
        ]
    else:
        fn_rows = [dict(row) for row in summary.function_summaries]

    payload = {
        "succeeded": summary.succeeded,
        "phases": [
            {
                "phase": pr.phase.value,
                "rounds": pr.rounds,
                "totalChanges": pr.total_changes,
                "succeeded": pr.succeeded,
            }
            for pr in summary.pipeline_report.phase_reports
        ],
        "functions": fn_rows,
        "gates": [
            {
                "gateId": g.gate_id,
                "status": g.status.value,
                "summary": g.summary,
                "metrics": g.metrics,
                "findings": [
                    {"code": f.code, "subject": f.subject, "message": f.message, "severity": f.severity.value}
                    for f in g.findings
                ],
            }
            for g in summary.gate_reports
        ],
        "artifacts": [
            {"emitterId": a.emitter_id, "summary": a.summary, "files": [str(p.name) for p in a.files]}
            for a in summary.artifacts
        ],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        "# PrismDeobf Native 反混淆与提升报告",
        "",
        f"- **总体状态**：{'通过' if summary.succeeded else '失败'}",
        f"- **处理函数数**：{len(fn_rows)}",
        "",
        "## 函数提升明细",
        "| 函数 | 地址 | 策略 | 置信度 | 自检(通过/失败) | 黄金 Trace |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for fn in fn_rows:
        lines.append(
            f"| `{fn['name']}` | `{fn['entryAddr']}` | `{fn['strategy'] or '-'}` | {float(fn['confidence']):.2f} | {fn['selfCheckPassed']}/{fn['selfCheckFailed']} | {fn['goldenTraces']} |"
        )
    lines.extend(["", "## 验证门禁", "| 门禁 | 状态 | 摘要 |", "| :--- | :--- | :--- |"])
    for g in summary.gate_reports:
        lines.append(f"| `{g.gate_id}` | **{g.status.value}** | {g.summary} |")
    lines.extend(["", "## 产出工件"])
    for a in summary.artifacts:
        lines.append(f"- `{a.emitter_id}`：{a.summary}（{', '.join(p.name for p in a.files)}）")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
