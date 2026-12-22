from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from prism_engine import ElfBinaryImage, PeBinaryImage

from .dsl import PrismPipelineBuilder, build_default_registry
from .report import write_reports


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="prismdeobf", description="PrismDeobf Native 层反混淆与字节码提升 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="按 YAML 配置文件执行完整流水线")
    p_run.add_argument("--config", required=True, help="YAML 配置文件路径")
    p_run.add_argument("--offline-strict", action="store_true", help="强制启用离线严格沙盒阻断宿主外呼")

    p_plugins = sub.add_parser("plugins", help="查看已注册插件与扩展点")
    p_plugins.add_argument("--plugins-dir", action="append", default=[], help="额外插件目录")

    p_inspect = sub.add_parser("inspect", help="静态检查 PE32 / PE64 / ELF64 镜像节表与导出表")
    p_inspect.add_argument("binary", help="目标二进制文件路径")

    p_verify = sub.add_parser("verify-bundle", help="校验 prism.lift.v1 LiftBundle 目录完整性")
    p_verify.add_argument("bundle_dir", help="LiftBundle 输出目录")

    args = parser.parse_args(argv)

    if args.cmd == "run":
        builder = PrismPipelineBuilder.from_yaml(args.config)
        if args.offline_strict:
            builder.offline_strict(True)
        summary = builder.run()
        if builder._out_dir is not None:
            write_reports(summary, builder._out_dir)
        print(json.dumps({"succeeded": summary.succeeded, "artifacts": len(summary.artifacts)}, ensure_ascii=False))
        return 0 if summary.succeeded else 1

    if args.cmd == "plugins":
        reg = build_default_registry(args.plugins_dir)
        info = {
            "plugins": sorted(reg.plugins),
            "os_envs": sorted(reg.os_envs),
            "host_abis": sorted(reg.host_abis),
            "lifters": sorted(reg.lifters),
            "emitters": sorted(reg.emitters),
            "verifiers": sorted(reg.verifiers),
            "ir_passes": sorted(reg.ir_passes),
            "native_passes": sorted(reg.native_passes),
            "unpack_passes": sorted(reg.unpack_passes),
        }
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "inspect":
        bpath = Path(args.binary)
        magic = bpath.read_bytes()[:4]
        img = ElfBinaryImage.from_path(bpath) if magic == b"\x7fELF" else PeBinaryImage.from_path(bpath)
        info = {
            "format": img.format_name,
            "arch": img.arch_kind,
            "imageBase": f"{img.image_base:#x}",
            "entryPoint": f"{img.entry_point:#x}",
            "sections": [s.name for s in img.sections()],
            "exports": [e.name for e in img.exports()],
            "runtimeFunctions": len(img.runtime_functions()),
        }
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "verify-bundle":
        bdir = Path(args.bundle_dir)
        manifest_path = bdir / "manifest.json"
        bundle_path = bdir / "lift_bundle.jsonl"
        if not manifest_path.is_file() or not bundle_path.is_file():
            print(json.dumps({"ok": False, "error": "缺少 manifest.json 或 lift_bundle.jsonl"}, ensure_ascii=False))
            return 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        lines = [ln for ln in bundle_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ok = manifest.get("schema") == "prism.lift.v1" and len(lines) == manifest.get("functionCount")
        print(json.dumps({"ok": ok, "schema": manifest.get("schema"), "functions": len(lines)}, ensure_ascii=False))
        return 0 if ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
