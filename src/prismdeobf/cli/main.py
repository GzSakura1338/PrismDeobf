from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Optional, Sequence

from prismdeobf.api.sandbox import IsolationLevel, ResourceQuota
from prismdeobf.engine import ElfBinaryImage, PeBinaryImage

from .dsl import PrismPipelineBuilder, build_default_registry
from .report import write_reports


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="prismdeobf", description="PrismDeobf Native 层反混淆与字节码提升 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="按 JSON/YAML 配置文件执行完整流水线")
    p_run.add_argument("--config", required=True, help="JSON 或 YAML 配置文件路径")
    p_run.add_argument("--offline-strict", action="store_true", help="强制启用离线严格沙盒阻断宿主外呼")
    p_run.add_argument("--isolated", action="store_true", help="在受限隔离 Worker 子进程中执行流水线")
    p_run.add_argument("--worker-timeout", type=float, default=None, help="隔离 Worker 超时时间（秒）")
    p_run.add_argument("--max-mem-mb", type=int, default=None, help="进程 RSS 内存上限（MB）")
    p_run.add_argument("--max-guest-mem-mb", type=int, default=None, help="Guest 模拟内存映射上限（MB）")
    p_run.add_argument("--max-cpu-pct", type=int, default=None, help="CPU 占用上限百分比（1..100）")
    p_run.add_argument("--max-cpu-cores", type=int, default=None, help="最大可用 CPU 核心数（亲和性限制）")
    p_run.add_argument("--max-cpu-sec", type=float, default=None, help="累计 CPU 时间上限（秒）")
    p_run.add_argument("--low-priority", action="store_true", help="以降级后台优先级运行")

    p_plugins = sub.add_parser("plugins", help="查看已注册插件与扩展点")
    p_plugins.add_argument("--plugins-dir", action="append", default=[], help="额外插件目录")

    p_inspect = sub.add_parser("inspect", help="静态检查 PE32 / PE64 / ELF64 镜像节表与导出表")
    p_inspect.add_argument("binary", help="目标二进制文件路径")

    p_verify = sub.add_parser("verify-bundle", help="校验 prism.lift.v1 LiftBundle 目录完整性")
    p_verify.add_argument("bundle_dir", help="LiftBundle 输出目录")

    p_sekai = sub.add_parser("sekai-restore", help="一键对 ZKM-Edit / Sekai Native+VMP JAR 执行脱壳、反虚拟化与字节码合回")
    p_sekai.add_argument("input_jar", help="目标受保护 JAR 路径")
    p_sekai.add_argument("-o", "--output", required=True, help="还原输出 JAR 路径")
    p_sekai.add_argument("--work-dir", default=None, help="可选调试快照目录（默认纯内存临时目录）")
    p_sekai.add_argument("--strip-prefix", default=None, help="覆盖自动识别的 Sekai 加载器包前缀")
    p_sekai.add_argument("--keep-loader", action="store_true", help="保留加载器类与注册钩子")
    p_sekai.add_argument("--allow-remaining-native", action="store_true", help="允许存在尚未还原的 native 方法")
    p_sekai.add_argument("--no-verify", action="store_true", help="跳过输出 JAR 的 JVM 字节码校验")

    args = parser.parse_args(argv)

    if args.cmd == "run":
        builder = PrismPipelineBuilder.from_config(args.config)
        if args.offline_strict:
            builder.offline_strict(True)
        if args.isolated:
            builder.isolation(IsolationLevel.ISOLATED_WORKER)
        if args.worker_timeout is not None:
            builder.worker_timeout(args.worker_timeout)
        q_updates: dict[str, object] = {}
        if args.max_mem_mb is not None:
            q_updates["max_process_memory_mb"] = args.max_mem_mb
        if args.max_guest_mem_mb is not None:
            q_updates["max_guest_memory_mb"] = args.max_guest_mem_mb
        if args.max_cpu_pct is not None:
            q_updates["max_cpu_percent"] = args.max_cpu_pct
        if args.max_cpu_cores is not None:
            q_updates["max_cpu_cores"] = args.max_cpu_cores
        if args.max_cpu_sec is not None:
            q_updates["max_cpu_seconds"] = args.max_cpu_sec
        if args.low_priority:
            q_updates["low_priority"] = True
        if q_updates:
            base_q = builder._resource_quota or (builder._sandbox_policy.resources if builder._sandbox_policy is not None else ResourceQuota())
            builder.resource_limits(replace(base_q, **q_updates))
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

    if args.cmd == "sekai-restore":
        from prismdeobf.sekai.pipeline import restore_sekai_jar

        report = restore_sekai_jar(
            args.input_jar,
            args.output,
            work_dir=args.work_dir,
            strip_prefix=args.strip_prefix,
            keep_loader=args.keep_loader,
            allow_remaining_native=args.allow_remaining_native,
            verify=not args.no_verify,
        )
        print(json.dumps(report.to_summary_dict(), ensure_ascii=False, indent=2))
        return 0 if report.succeeded else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
