from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

from prismdeobf.api import ContextKey, ExtensionRegistrar, FunctionUnit, NativeSession, PassConfig, PassMetadata, PassResult, PipelinePhase, PluginDescriptor
from prismdeobf.api.spi import EmitArtifact

from .config import DEFAULT_SEKAI_LAYOUT, SekaiImageLayout
from .patcher import patch_jar_with_bundle
from .stage1_unpack import bootstrap_sekai_session, discover_sekai_layout, extract_sekai_loader_artifacts, static_unpack_sekai_pe64
from .stage2_devirt import StaticMemory, extract_vm_specs
from .stage3_ir import extract_all_methods_ir
from .stage4_lift import lift_ir_bundle, load_jar_method_static_flags

SEKAI_IR_KEY = "sekai.java_ir"
SEKAI_MEM_KEY = "sekai.static_memory"
SEKAI_VMS_KEY = "sekai.vm_specs"
SEKAI_STATIC_FLAGS_KEY = "sekai.static_flags"

SEKAI_IR_CTX = ContextKey(SEKAI_IR_KEY, dict)
SEKAI_MEM_CTX = ContextKey(SEKAI_MEM_KEY, object)
SEKAI_VMS_CTX = ContextKey(SEKAI_VMS_KEY, object)
SEKAI_STATIC_FLAGS_CTX = ContextKey(SEKAI_STATIC_FLAGS_KEY, dict)


class SekaiDevirtPass:
    def __init__(self, config: PassConfig) -> None:
        self._config = config

    def execute(self, session: NativeSession) -> PassResult:
        work_dir = self._config.get("work_dir")
        manifest_path = self._config.get("manifest_path")
        layout = self._config.get("layout")
        eff_layout = layout if isinstance(layout, SekaiImageLayout) else DEFAULT_SEKAI_LAYOUT

        src_jar = self._config.get("src_jar")
        executors = None
        strip_prefix = str(self._config.get("strip_prefix") or "")
        loader_class = str(self._config.get("loader_class") or "")

        mem_obj = self._config.get("static_memory")
        if isinstance(mem_obj, StaticMemory):
            mem = mem_obj
        elif work_dir is not None:
            mem = StaticMemory.from_workspace(work_dir, manifest_path=manifest_path, layout=layout if isinstance(layout, SekaiImageLayout) else None)
        elif src_jar is not None:
            jar_bytes = Path(src_jar).read_bytes()
            artifacts = extract_sekai_loader_artifacts(jar_bytes)
            unpack_res = static_unpack_sekai_pe64(artifacts.raw_dll_bytes)
            dyn_layout, dyn_execs = discover_sekai_layout(artifacts.raw_dll_bytes, unpack_res.unpacked_image, unpack_res)
            ws = bootstrap_sekai_session(artifacts, unpack_res, dyn_layout, dyn_execs, jar_bytes)
            mem = ws.static_memory
            executors = list(ws.executors)
            if not strip_prefix:
                strip_prefix = artifacts.strip_prefix
            if not loader_class:
                loader_class = artifacts.loader_class
        else:
            return PassResult.no_op("未提供 Sekai static_memory、work_dir 或 src_jar，跳过 VMP 反虚拟化")

        bindings = self._config.get("bindings")
        if bindings is None:
            bindings = mem.all_b.get("bindings", [])
        if not bindings:
            return PassResult.no_op("未发现 Sekai 方法绑定")

        specs = extract_vm_specs(
            mem.dump,
            list(bindings),
            layout=mem.layout if mem.layout else eff_layout,
            executors=executors,
        )
        ir_result = extract_all_methods_ir(mem, specs, list(bindings))
        summary = ir_result["summary"]
        session.put_ext(SEKAI_MEM_CTX, mem)
        session.put_ext(SEKAI_VMS_CTX, specs)
        session.put_ext(SEKAI_IR_CTX, ir_result)
        session.attributes[SEKAI_MEM_KEY] = mem
        session.attributes[SEKAI_VMS_KEY] = specs
        session.attributes[SEKAI_IR_KEY] = ir_result
        if strip_prefix:
            session.attributes["sekai.strip_prefix"] = strip_prefix
        if loader_class:
            session.attributes["sekai.loader_class"] = loader_class
        if src_jar is not None:
            flags = load_jar_method_static_flags(src_jar)
            session.put_ext(SEKAI_STATIC_FLAGS_CTX, flags)
            session.attributes[SEKAI_STATIC_FLAGS_KEY] = flags
            session.attributes["sekai.src_jar"] = str(src_jar)
        patch_out_jar = self._config.get("patch_out_jar")
        if patch_out_jar is not None:
            session.attributes["sekai.patch_out_jar"] = str(patch_out_jar)
        return PassResult.changed(
            int(summary["method_count"]),  # type: ignore[index]
            f"Sekai VMP 反虚拟化完成: {summary['method_count']} 个方法, {summary['total_sem_blocks']} 个语义块",  # type: ignore[index]
            summary=summary,
        )


class SekaiDevirtPassFactory:
    def metadata(self) -> PassMetadata:
        return PassMetadata(
            pass_id="sekai.devirt",
            phase=PipelinePhase.NATIVE_DEOBF,
            supports_fixed_point=False,
            max_iterations=1,
            description="Sekai 8-VM 反虚拟化、符号去平坦化与结构化 Java IR 提取",
        )

    def create(self, config: PassConfig) -> SekaiDevirtPass:
        return SekaiDevirtPass(config)


class SekaiJvmBundleEmitter:
    emitter_id = "emitter.sekai-jvm-bundle"

    def emit(self, session: NativeSession, _functions: Sequence[FunctionUnit], out_dir: Path) -> EmitArtifact:
        out_dir.mkdir(parents=True, exist_ok=True)
        ir_result = session.get_ext(SEKAI_IR_CTX) or session.attributes.get(SEKAI_IR_KEY)
        if not isinstance(ir_result, dict):
            return EmitArtifact(self.emitter_id, out_dir, (), "无 Sekai IR 数据可发射")
        mem = session.get_ext(SEKAI_MEM_CTX) or session.attributes.get(SEKAI_MEM_KEY)
        static_flags = session.get_ext(SEKAI_STATIC_FLAGS_CTX) or session.attributes.get(SEKAI_STATIC_FLAGS_KEY)
        bundle_path = out_dir / "sekai_lift_bundle.jsonl"
        lift_summary = lift_ir_bundle(
            ir_result["methods"],
            mem=mem if isinstance(mem, StaticMemory) else None,
            static_flags=static_flags if isinstance(static_flags, dict) else None,
            out_bundle_path=bundle_path,
        )
        manifest_path = out_dir / "sekai_manifest.json"
        manifest = {
            "schema": "prism.sekai.lift.v1",
            "ir_summary": ir_result["summary"],
            "lift_summary": {
                "method_count": lift_summary["method_count"],
                "total_insns": lift_summary["total_insns"],
                "total_try_catches": lift_summary["total_try_catches"],
                "unknown_syms": lift_summary["unknown_syms"],
                "conflicts": lift_summary["conflicts"],
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        files: list[Path] = [bundle_path, manifest_path]
        src_jar: Optional[str] = session.attributes.get("sekai.src_jar")  # type: ignore[assignment]
        patch_out_jar: Optional[str] = session.attributes.get("sekai.patch_out_jar")  # type: ignore[assignment]
        if src_jar and patch_out_jar:
            pr = patch_jar_with_bundle(
                src_jar,
                bundle_path,
                patch_out_jar,
                strip_prefix=str(session.attributes.get("sekai.strip_prefix") or ""),
                loader_class=str(session.attributes.get("sekai.loader_class") or ""),
            )
            if not pr.succeeded:
                raise RuntimeError(f"SekaiJarPatcher 合回失败:\n{pr.stdout}\n{pr.stderr}")
            files.append(Path(patch_out_jar))
        return EmitArtifact(
            self.emitter_id,
            out_dir,
            tuple(files),
            f"已输出 {lift_summary['method_count']} 个方法指令束 ({lift_summary['total_insns']} 条指令节点)",
            metadata=manifest,
        )


class SekaiVmpPlugin:
    def descriptor(self) -> PluginDescriptor:
        return PluginDescriptor(
            plugin_id="prism.sekai-vmp",
            version="1.0.0",
            api_range=">=1.0,<2.0",
            description="Sekai Native VMP 8-VM 反虚拟化、Java IR 提取、JVM 字节码提升与 ASM JAR 合回插件",
        )

    def register(self, registrar: ExtensionRegistrar) -> None:
        registrar.register_native_pass(SekaiDevirtPassFactory())
        registrar.register_emitter(SekaiJvmBundleEmitter())
