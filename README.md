<div align="center">

# PrismDeobf

> *把 Native 混淆代码离线脱壳、提升并验证为可运行的 JVM 字节码*

![Python](https://img.shields.io/badge/Python-3.11+-3776AB)
![Arch](https://img.shields.io/badge/Arch-x86%20%7C%20x64%20%7C%20ARM64-2D9CDB)
![Sandbox](https://img.shields.io/badge/Sandbox-Offline%20Strict-CC0000)
![Tests](https://img.shields.io/badge/Tests-108%20passing-3DA639)

<br>

<img src="docs/prismdeobf.svg" width="820" alt="PrismDeobf 架构图">

</div>

<br>

> [!WARNING]
> 本项目由 **Gemini 4 Neon** 基于 Claude 多个反编译工程梳理、总结并合并重构而来。

面向 Native 层的离线反混淆与字节码提升基座，支持 Windows x86/x64 与 Linux x64/ARM64。全程在 Unicorn 零联网沙盒中模拟执行，输出 `prism.lift.v1`、干净 PE 与回填 JAR。

## 运行

需要 **Python 3.11+**（`pip install -e .`，可选 `.[yaml,dev]`；JAR 回填需 JDK + OW2 ASM）。

```powershell
python scripts\run_tests.py
python -m prismdeobf run --config pipeline.yaml --offline-strict
```

## 使用

```yaml
input: { binary: target.dll, companion_jar: companion.jar }
runtime: { host_abi: jni }
sandbox: { offline_strict: true }
pipeline:
  unpack: [{ id: tmd.unpack }]
  native_deobf: { passes: [{ id: tmd.opaque-fold }, { id: tmd.jni-phase }] }
  lift: { router: adaptive }
  verify: { gates: [{ id: verify.replay-golden-traces }] }
  emit: { out_dir: out, targets: [{ id: emitter.jvm-lift-bundle }] }
```

外部插件示例见 [plugin.py](examples/demo-plugin/plugin.py)。
