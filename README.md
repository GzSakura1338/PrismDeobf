<div align="center">

# PrismDeobf

> *把 Native 混淆代码离线脱壳、提升并验证为可运行的 JVM 字节码*

![Python](https://img.shields.io/badge/Python-3.11+-3776AB)
![Arch](https://img.shields.io/badge/Arch-x86%20%7C%20x64%20%7C%20ARM64-2D9CDB)
![Sandbox](https://img.shields.io/badge/Sandbox-Offline%20Strict-CC0000)
![Schema](https://img.shields.io/badge/Schema-prism.lift.v1-8B5CF6)
![Tests](https://img.shields.io/badge/Tests-85%20passing-3DA639)

[示例插件](examples/demo-plugin/plugin.py)

<br>

<img src="docs/prismdeobf.svg" width="820" alt="PrismDeobf 架构图">

</div>

<br>

> [!WARNING]
> 本项目由 **Gemini 4 Neon** 基于 Claude 多个反编译工程梳理、总结并合并重构而来。

PrismDeobf 是面向 **Native 层**的反混淆微内核，支持 `win64-pe`、`win32-pe`、`linux-x64`、`linux-arm64`，涵盖脱壳、不透明谓词折叠、JNI 驱动、Themida/Sekai VMP 还原与 `jvalue` / SSA IR 提升，导出 `prism.lift.v1`、干净 PE、IDA 脚本与伪 C。所有二进制仅在 Unicorn 离线沙盒内模拟，伴随 JAR 仅静态读取，不使用宿主机 Docker。

## 运行

核心依赖：**Python 3.11+**、`unicorn`、`capstone`、`pefile`；可选：`pip install -e ".[yaml,dev]"`（`PyYAML`、`keystone-engine`）及 JDK + OW2 ASM（`PRISM_ASM_DIR` 或 `GRADLE_USER_HOME`）。

```powershell
python scripts\run_tests.py
python scripts\bench.py
$env:PYTHONPATH='src'; python -m prismdeobf inspect path\to\target.dll
$env:PYTHONPATH='src'; python -m prismdeobf run --config pipeline.yaml --offline-strict
$env:PYTHONPATH='src'; python -m prismdeobf verify-bundle out
```

## 结构

```text
src/prismdeobf/
  api/        核心契约与 SPI
  arch/       x86 / x64 / ARM64 指令视图与缓存
  runtime/    Unicorn 引擎、CoW 内存、JNI 与四平台 OS
  sandbox/    离线网络/VFS/注册表/时钟与资源配额
  engine/     PE/ELF 解析与三阶段流水线
  analysis/   CFG、KnownBits、逆向切片与 concolic
  ir/         SSA IR 构建、校验与优化 Pass
  lifters/    stackframe / ssa-sym / regweb / concolic 提升与路由
  tmd/        Themida 脱壳、不透明谓词折叠与 native_obf 流水线
  sekai/      Sekai VMP 反虚拟化与 JAR 合回
  emitters/   prism.lift.v1、Java Bridge 编译包装、PE/IDA/伪 C 导出
  cli/        JSON/YAML 流水线与 CLI
  fixtures/   测试夹具构造工具（依赖 keystone-engine）
bridge/       Java/ASM 公共校验与 NativeObf/Sekai 回填器
examples/     独立示例插件
scripts/      测试与基准脚本
tests/        19 个测试模块
```

## 使用

```yaml
input:
  binary: target.dll
  companion_jar: companion.jar
runtime:
  host_abi: jni
sandbox:
  offline_strict: true
pipeline:
  unpack: [{ id: tmd.unpack, config: { require_write_before_exec: true } }]
  native_deobf: { passes: [{ id: tmd.opaque-fold }, { id: tmd.jni-phase }] }
  lift:
    router: adaptive
    order: [tmd-jvalue-stackify, stackframe-jvalue, ssa-sym, regweb-unroll, concolic-derive]
  verify: { gates: [{ id: verify.replay-golden-traces }, { id: verify.sandbox-containment }] }
  emit:
    out_dir: out
    targets: [{ id: emitter.jvm-lift-bundle }, { id: emitter.tmd-clean-pe }]
```

可用 `io.prismdeobf.bridge.DeobfuscatorMasterBridgeCli --bundle out/lift_bundle.jsonl --out-classes out_classes --verify-exec` 完成字节码校验与对照执行；外部插件注册示例见 [plugin.py](examples/demo-plugin/plugin.py)。
