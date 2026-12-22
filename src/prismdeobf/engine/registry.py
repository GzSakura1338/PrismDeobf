from __future__ import annotations

import importlib.metadata
import importlib.util
from pathlib import Path
import re
import sys
from typing import Optional

from prismdeobf.api import API_VERSION
from prismdeobf.api.spi import AbstractDomain
from prismdeobf.api.emu import CpuBackendFactory
from prismdeobf.api.spi import TargetEmitter
from prismdeobf.api.spi import HostAbiPlugin
from prismdeobf.api.spi import LifterStrategy
from prismdeobf.api.spi import OsEnvPlugin
from prismdeobf.api.spi import PassFactory
from prismdeobf.api.spi import PluginDescriptor, PrismPlugin
from prismdeobf.api.sandbox import NetRouteRule
from prismdeobf.api.spi import VerificationGate

_SPEC_RE = re.compile(r"^(>=|<=|==|!=|>|<)\s*(\d+(?:\.\d+){0,2})$")


class VersionRangeError(ValueError):
    pass


def _parse_ver(text: str) -> tuple[int, int, int]:
    parts = [int(p) for p in text.strip().split(".")]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def version_satisfies(current: str, spec: str) -> bool:
    cur = _parse_ver(current)
    for clause in spec.split(","):
        clause = clause.strip()
        if not clause:
            continue
        m = _SPEC_RE.match(clause)
        if m is None:
            raise VersionRangeError(f"无法解析版本约束: {clause}")
        op, raw_target = m.group(1), m.group(2)
        target = _parse_ver(raw_target)
        ok = {
            ">=": cur >= target,
            "<=": cur <= target,
            ">": cur > target,
            "<": cur < target,
            "==": cur == target,
            "!=": cur != target,
        }[op]
        if not ok:
            return False
    return True


class PluginRegistry:
    def __init__(self, api_version: str = API_VERSION) -> None:
        self.api_version = api_version
        self.plugins: dict[str, PluginDescriptor] = {}
        self.cpu_backends: dict[str, CpuBackendFactory] = {}
        self.os_envs: dict[str, OsEnvPlugin] = {}
        self.host_abis: dict[str, HostAbiPlugin] = {}
        self.unpack_passes: dict[str, PassFactory] = {}
        self.native_passes: dict[str, PassFactory] = {}
        self.ir_passes: dict[str, PassFactory] = {}
        self.lifters: dict[str, LifterStrategy] = {}
        self.abstract_domains: dict[str, AbstractDomain[object]] = {}
        self.emitters: dict[str, TargetEmitter] = {}
        self.verifiers: dict[str, VerificationGate] = {}
        self.net_routes: list[NetRouteRule] = []

    def register_plugin(self, plugin: PrismPlugin) -> None:
        desc = plugin.descriptor()
        if not version_satisfies(self.api_version, desc.api_range):
            raise VersionRangeError(
                f"插件 {desc.plugin_id} 要求 API {desc.api_range}，当前为 {self.api_version}"
            )
        missing = [dep for dep in desc.dependencies if dep not in self.plugins]
        if missing:
            raise RuntimeError(f"插件 {desc.plugin_id} 缺少依赖插件: {missing}")
        self.plugins[desc.plugin_id] = desc
        plugin.register(self)

    def register_cpu_backend(self, backend: CpuBackendFactory) -> None:
        self.cpu_backends[backend.backend_id] = backend

    def register_os_env(self, env: OsEnvPlugin) -> None:
        self.os_envs[env.env_id] = env

    def register_host_abi(self, host: HostAbiPlugin) -> None:
        self.host_abis[host.host_id] = host

    def register_unpack_pass(self, factory: PassFactory) -> None:
        self.unpack_passes[factory.metadata().pass_id] = factory

    def register_native_pass(self, factory: PassFactory) -> None:
        self.native_passes[factory.metadata().pass_id] = factory

    def register_lifter(self, strategy: LifterStrategy) -> None:
        self.lifters[strategy.strategy_id] = strategy

    def register_ir_pass(self, factory: PassFactory) -> None:
        self.ir_passes[factory.metadata().pass_id] = factory

    def register_abstract_domain(self, domain: AbstractDomain[object]) -> None:
        self.abstract_domains[domain.domain_id] = domain

    def register_emitter(self, emitter: TargetEmitter) -> None:
        self.emitters[emitter.emitter_id] = emitter

    def register_verifier(self, verifier: VerificationGate) -> None:
        self.verifiers[verifier.gate_id] = verifier

    def register_net_route(self, rule: NetRouteRule) -> None:
        self.net_routes.append(rule)

    def find_pass_factory(self, pass_id: str) -> Optional[PassFactory]:
        for table in (self.unpack_passes, self.native_passes, self.ir_passes):
            if pass_id in table:
                return table[pass_id]
        return None

    def load_entry_points(self, group: str = "prismdeobf.plugins") -> int:
        loaded = 0
        for ep in importlib.metadata.entry_points(group=group):
            obj = ep.load()
            plugin = obj() if callable(obj) else obj
            self.register_plugin(plugin)
            loaded += 1
        return loaded

    def load_from_directory(self, directory: Path | str) -> int:
        base = Path(directory)
        if not base.is_dir():
            return 0
        loaded = 0
        for candidate in sorted(base.iterdir()):
            plugin_file: Optional[Path] = None
            if candidate.is_file() and candidate.suffix == ".py" and not candidate.name.startswith("_"):
                plugin_file = candidate
            elif candidate.is_dir():
                for probe in (candidate / "plugin.py", candidate / "__init__.py"):
                    if probe.is_file():
                        plugin_file = probe
                        break
            if plugin_file is None:
                continue
            mod_name = f"prism_ext_{candidate.stem}_{abs(hash(str(plugin_file))) & 0xFFFF:x}"
            if str(candidate) not in sys.path and candidate.is_dir():
                sys.path.insert(0, str(candidate))
            spec = importlib.util.spec_from_file_location(mod_name, plugin_file)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            factory = getattr(module, "create_plugin", None)
            if callable(factory):
                self.register_plugin(factory())
                loaded += 1
                continue
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if isinstance(attr, type) and attr.__module__ == module.__name__ and hasattr(attr, "descriptor") and hasattr(attr, "register"):
                    self.register_plugin(attr())
                    loaded += 1
                    break
        return loaded
