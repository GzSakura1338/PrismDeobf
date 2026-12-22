<div align="center">

# PrismDeobf

> *把 Native 混淆代码离线脱壳、提升并验证为可运行的 JVM 字节码*

![Python](https://img.shields.io/badge/Python-3.11+-3776AB)
![Arch](https://img.shields.io/badge/Arch-x86%20%7C%20x64%20%7C%20ARM64-2D9CDB)
![Sandbox](https://img.shields.io/badge/Sandbox-Offline%20Strict-CC0000)
![Schema](https://img.shields.io/badge/Schema-prism.lift.v1-8B5CF6)
![Tests](https://img.shields.io/badge/Tests-47%20passing-3DA639)

[离线沙盒设计](docs/内置离线沙盒环境设计文档.md) · [多平台适配设计](docs/Windows-x86与Linux-ARM64多平台适配设计文档.md) · [示例插件](examples/prism-plugin-demo/plugin.py)

<br>

<img src="docs/prismdeobf.svg" width="820" alt="PrismDeobf 将 PE32、PE64、ELF64 目标送入 Unicorn 与离线沙盒核心，经 SSA IR 提升与黄金 Trace 重放校验后输出 prism.lift.v1 与字节码">

</div>

PrismDeobf 是面向 **Native 层**的微内核反混淆基座，与专注 Java 层的 `Deobfuscator-master` 双层互补：支持 Windows x64（`win64-pe`）、Windows x86（`win32-pe`）、Linux x64（`linux-x64`）与 Linux ARM64（`linux-arm64`）。内置默认零联网的离线沙盒，在 Unicorn 软件 CPU 中完成脱壳、分析与提升，经黄金 Trace 双向重放校验后导出 `prism.lift.v1`（JSONL）、脱壳镜像、IDA/Ghidra 同步脚本与伪 C。

## 运行

需要 **Python 3.11+** 与 `unicorn`、`capstone`、`keystone`、`pefile`、`PyYAML`（ELF64 解析为纯 Python 实现，无需 `lief`）；Java/ASM 桥接校验可选 JDK + OW2 ASM 9.10.1。Windows 下请使用真实 Python 解释器而非 `WindowsApps\python.exe`：

```powershell
# 运行全部 13 个测试模块（47 项测试）
& 'C:\Users\13366\AppData\Local\Python\bin\python.exe' scripts\run_tests.py

# 查看已注册插件、OS 环境、提升器、发射器与门禁
python -m prism_cli.main plugins --plugins-dir examples\prism-plugin-demo

# 检查 PE32 / PE64 / ELF64 节表与导出表
python -m prism_cli.main inspect path\to\target.dll

# 按 YAML 执行流水线并强制开启离线严格拦截
python -m prism_cli.main run --config pipeline.yaml --offline-strict

# 校验 LiftBundle 输出完整性
python -m prism_cli.main verify-bundle out
```

## 使用

用一份 YAML 声明目标、沙盒策略与流水线即可跑通全链路：

```yaml
input:
  binary: target.dll
  companion_jar: companion.jar
runtime:
  host_abi: jni
sandbox:
  offline_strict: true
  net:
    mode: mock_router
    dns_hosts: { auth.prism.local: "10.0.0.9" }
    routes: [{ id: auth_ok, host: auth.prism.local, path: /v1/check, body: "OK" }]
pipeline:
  lift:
    router: adaptive
    order: [stackframe-jvalue, ssa-sym, regweb-unroll, concolic-derive]
    ir_passes: [{ id: ir.const-and-knownbits-fold }, { id: ir.peephole }, { id: ir.stack-forwarding }, { id: ir.liveness-coloring }]
  verify:
    gates: [{ id: verify.replay-golden-traces }, { id: verify.sandbox-containment }]
  emit:
    out_dir: out
    targets: [{ id: emitter.jvm-lift-bundle }, { id: emitter.unpacked-pe }]
```

`input_binary` 与 `inspect` 会按文件魔数（`\x7fELF` / `MZ`）自动识别 PE32、PE64 与 ELF64，并自动推断默认架构与 `os_env`；沙盒的虚拟网络（`mock_router` / `record_replay` / `drop_all`）、CoW 文件系统（含 Linux `/proc/self/*` 与 WoW64 重定向）、虚拟注册表和 `Sleep`/`nanosleep` 时间快进都会随会话快照联合回滚。生成 `out/lift_bundle.jsonl` 后，可用 `bridges/deobfuscator-master-bridge` 的 `DeobfuscatorMasterBridgeCli --bundle out/lift_bundle.jsonl --out-classes out_classes --verify-exec` 完成 `java -Xverify:all` 字节码校验与实跑对照。

## 扩展

仓库由 `packages/` 下 13 个职责解耦的包构成：稳定契约在 `prism-api`，核心能力分布在 `prism-arch`、`prism-emu`、`prism-os`、`prism-host`、`prism-sandbox`、`prism-engine`、`prism-analysis`、`prism-ir`、`prism-lifters`、`prism-emitters`、`prism-cli` 与 `prism-sdk`。外部插件通过 `PluginRegistry`（目录或 `prismdeobf.plugins` entry point）实现零 Fork 注册，支持扩展 CPU 后端、OS 环境、宿主 ABI、三阶段 Pass、提升策略、抽象域、发射器、校验门禁与离线网络路由；完整示例见 [examples/prism-plugin-demo/plugin.py](examples/prism-plugin-demo/plugin.py)。

## 安全与文档

所有目标原生二进制仅在 Unicorn 软件 CPU 与隔离地址空间中模拟，绝不在宿主机直接加载执行；伴随 JAR 仅静态读取 `.class` 常量池与结构头，不触发类加载或 `<clinit>`；默认启用离线外呼守卫且不在宿主机使用 Docker。详细设计见 [内置离线沙盒环境设计文档.md](docs/内置离线沙盒环境设计文档.md) 与 [Windows-x86与Linux-ARM64多平台适配设计文档.md](docs/Windows-x86与Linux-ARM64多平台适配设计文档.md)。
