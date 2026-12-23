from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import tempfile
import time
from typing import Optional

from .stage1_unpack import (
    bootstrap_sekai_session,
    discover_sekai_layout,
    extract_sekai_loader_artifacts,
    static_unpack_sekai_pe64,
)
from .stage2_devirt import extract_vm_specs
from .stage3_ir import extract_all_methods_ir
from .stage4_lift import lift_ir_bundle, load_jar_method_static_flags
from .patcher import PatchResult, patch_jar_with_bundle, verify_jar_bytecode


@dataclass
class SekaiRestoreReport:
    succeeded: bool
    src_jar: Path
    out_jar: Path
    loader_class: str
    strip_prefix: str
    vm_count: int
    binding_count: int
    native_skipped: int
    fnv_cache_patched: int
    zero_const_slots_count: int
    ir_summary: dict[str, object]
    lift_summary: dict[str, object]
    patch_result: PatchResult
    verify_ok: Optional[bool]
    verify_output: str
    wall_seconds: float
    warnings: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "succeeded": self.succeeded,
            "src_jar": str(self.src_jar),
            "out_jar": str(self.out_jar),
            "loader_class": self.loader_class,
            "strip_prefix": self.strip_prefix,
            "vm_count": self.vm_count,
            "binding_count": self.binding_count,
            "native_skipped": self.native_skipped,
            "fnv_cache_patched": self.fnv_cache_patched,
            "zero_const_slots_count": self.zero_const_slots_count,
            "ir_summary": self.ir_summary,
            "lift_summary": self.lift_summary,
            "patch_returncode": self.patch_result.returncode,
            "patch_stdout": self.patch_result.stdout,
            "patch_stderr": self.patch_result.stderr,
            "verify_ok": self.verify_ok,
            "verify_output": self.verify_output,
            "wall_seconds": round(self.wall_seconds, 3),
            "warnings": list(self.warnings),
        }


def restore_sekai_jar(
    src_jar: Path | str,
    out_jar: Path | str,
    *,
    work_dir: Optional[Path | str] = None,
    strip_prefix: Optional[str] = None,
    keep_loader: bool = False,
    allow_remaining_native: bool = False,
    verify: bool = True,
    os_name: str = "Windows 10",
    os_arch: str = "amd64",
    bridge_dir: Optional[Path | str] = None,
    asm_jars: Optional[list[Path | str]] = None,
) -> SekaiRestoreReport:
    t0 = time.perf_counter()
    src = Path(src_jar)
    out = Path(out_jar)
    jar_bytes = src.read_bytes()

    artifacts = extract_sekai_loader_artifacts(jar_bytes, os_name=os_name, os_arch=os_arch)
    if work_dir is not None:
        wd_pre = Path(work_dir)
        wd_pre.mkdir(parents=True, exist_ok=True)
        (wd_pre / "raw_unpacked.dll").write_bytes(artifacts.raw_dll_bytes)
        (wd_pre / "seed_buffer.bin").write_bytes(artifacts.seed_buffer)
    unpack_res = static_unpack_sekai_pe64(artifacts.raw_dll_bytes)
    layout, executors = discover_sekai_layout(artifacts.raw_dll_bytes, unpack_res.unpacked_image, unpack_res)
    ws = bootstrap_sekai_session(
        artifacts,
        unpack_res,
        layout,
        executors,
        jar_bytes,
        work_dir=work_dir,
    )

    eff_strip = artifacts.strip_prefix if strip_prefix is None else strip_prefix
    specs = extract_vm_specs(
        ws.static_memory.dump,
        ws.bindings,
        layout=ws.layout,
        executors=list(ws.executors),
    )
    ir_result = extract_all_methods_ir(ws.static_memory, specs, ws.bindings)
    static_flags = load_jar_method_static_flags(jar_bytes)

    def _run_lift_and_patch(bundle_dir: Path) -> tuple[dict[str, object], PatchResult]:
        bundle_path = bundle_dir / "sekai_lift_bundle.jsonl"
        lift_res = lift_ir_bundle(
            ir_result["methods"],  # type: ignore[arg-type]
            mem=ws.static_memory,
            static_flags=static_flags,
            out_bundle_path=bundle_path,
        )
        lift_meta = {
            "method_count": lift_res["method_count"],
            "total_insns": lift_res["total_insns"],
            "total_try_catches": lift_res["total_try_catches"],
            "unknown_syms": lift_res["unknown_syms"],
            "conflicts": lift_res["conflicts"],
        }
        if work_dir is not None:
            (bundle_dir / "sekai_ir_summary.json").write_text(
                json.dumps(ir_result["summary"], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            (bundle_dir / "sekai_lift_summary.json").write_text(
                json.dumps(lift_meta, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        pr = patch_jar_with_bundle(
            src,
            bundle_path,
            out,
            bridge_dir=bridge_dir,
            asm_jars=asm_jars,
            strip_prefix=eff_strip,
            loader_class=artifacts.loader_class,
            keep_loader=keep_loader,
            allow_remaining_native=allow_remaining_native,
        )
        return lift_meta, pr

    if work_dir is not None:
        wd = Path(work_dir)
        wd.mkdir(parents=True, exist_ok=True)
        lift_meta, patch_res = _run_lift_and_patch(wd)
    else:
        with tempfile.TemporaryDirectory(prefix="prism_sekai_restore_") as td:
            lift_meta, patch_res = _run_lift_and_patch(Path(td))

    verify_ok: Optional[bool] = None
    verify_out = ""
    if verify and patch_res.succeeded and out.is_file():
        verify_ok, verify_out = verify_jar_bytecode(out)

    native_skipped = int(ir_result["summary"].get("native_skipped", 0))  # type: ignore[union-attr]
    succeeded = patch_res.succeeded and (verify_ok is not False)
    return SekaiRestoreReport(
        succeeded=succeeded,
        src_jar=src,
        out_jar=out,
        loader_class=artifacts.loader_class,
        strip_prefix=eff_strip,
        vm_count=len(specs),
        binding_count=len(ws.bindings),
        native_skipped=native_skipped,
        fnv_cache_patched=ws.fnv_cache_patched,
        zero_const_slots_count=len(ws.zero_const_slots),
        ir_summary=ir_result["summary"],  # type: ignore[arg-type]
        lift_summary=lift_meta,
        patch_result=patch_res,
        verify_ok=verify_ok,
        verify_output=verify_out,
        wall_seconds=time.perf_counter() - t0,
        warnings=list(ws.warnings),
    )
