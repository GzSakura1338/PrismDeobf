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

<img src="docs/prismdeobf.svg" width="820" alt="PrismDeobf 将 PE32、PE64、ELF64 目标送入 Unicorn 与离线沙盒核心，经脱壳、不透明谓词折叠、jvalue/SSA IR 提升与黄金 Trace 重放校验后输出 prism.lift.v1 与字节码">

</div>

PrismDeobf 是面向 **Native 层**的微内核反混淆基座，与专注 Java 层的 `Deobfuscator-master` 双层互补：支持 Windows x64（`win64-pe`）、Windows x86（`win32-pe`）、Linux x64（`linux-x64`）与 Linux ARM64（`linux-arm64`）。内置默认零联网的离线沙盒、Themida/TMD 脱壳与干净 PE64 重建、不透明谓词表推断与折叠、JNI 阶段驱动与定向异常注入探索，以及 `native-obfuscator` `jvalue` 栈帧提升器；经黄金 Trace 双向重放校验后导出 `prism.lift.v1`（含 `tryCatches` 与完整 JVM 操作码）、干净 PE、IDA/Ghidra 同步脚本与伪 C。

## 运行

需要 **Python 3.11+** 与 `unicorn`、`capstone`、`pefile`（ELF64 解析为纯 Python 实现，无需 `lief`）；YAML 配置与测试夹具汇编支持为可选依赖（`pip install -e ".[yaml,dev]"`，包含 `PyYAML` 与 `keystone-engine`）；Java/ASM 桥接校验可选 JDK + OW2 ASM（可通过 `PRISM_ASM_DIR` 或 `GRADLE_USER_HOME` 指定）：

```powershell
# 运行全部 19 个测试模块
python scripts\run_tests.py

# 运行性能与内存基准
python scripts\bench.py

# 以单包模式直接启动 CLI（可先 pip install -e .）
$env:PYTHONPATH='src'; python -m prismdeobf plugins --plugins-dir examples\demo-plugin
$env:PYTHONPATH='src'; python -m prismdeobf inspect path\to\target.dll
$env:PYTHONPATH='src'; python -m prismdeobf run --config pipeline.yaml --offline-strict --max-mem-mb 1024 --max-cpu-pct 80
$env:PYTHONPATH='src'; python -m prismdeobf verify-bundle out
```

## 结构

```text
src/prismdeobf/
  api/        稳定契约与 SPI（arch, emu, ir, model, sandbox, spi）
  arch/       x86 / x64 / ARM64 指令视图与 LRU 解码缓存
  runtime/    Unicorn 引擎、CoW 内存、JNI ABI 与四平台 OS（win64/win32/linux64/linux_arm64）
  sandbox/    离线网络/VFS/注册表/时钟、外呼守卫与 Job Object/RLIMIT 资源配额
  engine/     PE/ELF 解析、会话快照与三阶段流水线
  analysis/   CFG/支配树、KnownBits 域、逆向切片与 concolic 引擎
  ir/         SSA IR 构建、校验、单克隆事务与优化 Pass
  lifters/    stackframe / ssa-sym / regweb / concolic 提升与自适应路由
  tmd/        Themida 脱壳、不透明谓词折叠、干净 PE 重建、JNI 驱动与 native_obf 三段提升流水线（sym/normalize/stackify）
  sekai/      Sekai VMP 反虚拟化、符号去平坦化、Java IR 提取、JVM 提升与 JAR 合回插件
  emitters/   prism.lift.v1、脱壳镜像、Java Bridge 缓存编译包装器、IDA 同步脚本、伪 C 与重放门禁
  cli/        JSON/YAML DSL 流水线与命令行入口
  fixtures/   测试用 PE/ELF/JAR 与汇编构造工具（需可选 dev 依赖 keystone-engine）
bridge/       Java/ASM 公共层次校验器（ClassHierarchy）、MiniJson、LiftEmitter 及 NativeObf/Sekai JAR 回填器
examples/     独立示例插件 demo-plugin/plugin.py
scripts/      run_tests.py 与 bench.py
tests/        19 个单元与端到端测试模块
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
  resources: { max_guest_memory_mb: 256, max_process_memory_mb: 1024, max_cpu_percent: 80, max_cpu_cores: 4, low_priority: true }
  net:
    mode: mock_router
    dns_hosts: { auth.prism.local: "10.0.0.9" }
    routes: [{ id: auth_ok, host: auth.prism.local, path: /v1/check, body: "OK" }]
pipeline:
  unpack: [{ id: tmd.unpack, config: { require_write_before_exec: true } }]
  native_deobf: { passes: [{ id: tmd.opaque-fold }, { id: tmd.jni-phase }] }
  lift:
    router: adaptive
    order: [tmd-jvalue-stackify, stackframe-jvalue, ssa-sym, regweb-unroll, concolic-derive]
    ir_passes: [{ id: ir.const-and-knownbits-fold }, { id: ir.peephole }, { id: ir.stack-forwarding }, { id: ir.liveness-coloring }]
  verify: { gates: [{ id: verify.replay-golden-traces }, { id: verify.sandbox-containment }] }
  emit:
    out_dir: out
    targets: [{ id: emitter.jvm-lift-bundle }, { id: emitter.tmd-clean-pe }]
```

生成 `out/lift_bundle.jsonl` 后，可用 `bridge/io/prismdeobf/bridge/DeobfuscatorMasterBridgeCli --bundle out/lift_bundle.jsonl --out-classes out_classes --verify-exec` 完成 `java -Xverify:all` 字节码校验与实跑对照。外部插件通过 `PluginRegistry`（目录或 `prismdeobf.plugins` entry point）零 Fork 注册，示例见 [plugin.py](examples/demo-plugin/plugin.py)。

## 安全说明

所有目标原生二进制仅在 Unicorn 软件 CPU 与隔离地址空间中模拟，绝不在宿主机直接加载执行；伴随 JAR 仅静态读取 `.class` 常量池与结构头，不触发类加载或 `<clinit>`；默认启用离线外呼守卫且不在宿主机使用 Docker。
