from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Optional, Sequence

_BASE_ASM_MODULES = ("asm", "asm-tree", "asm-analysis", "asm-util")
_ALL_ASM_MODULES = ("asm", "asm-tree", "asm-analysis", "asm-util", "asm-commons")


@dataclass(frozen=True, slots=True)
class BridgePatchResult:
    succeeded: bool
    out_jar: Path
    stdout: str
    stderr: str
    returncode: int


def default_bridge_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "bridge"


def _search_asm_in_root(root: Path, version: str, modules: Sequence[str]) -> Optional[list[Path]]:
    if not root.is_dir():
        return None
    flat = [root / f"{mod}-{version}.jar" for mod in modules]
    if all(p.is_file() for p in flat):
        return flat
    found: list[Path] = []
    for mod in modules:
        m2 = root / mod / version / f"{mod}-{version}.jar"
        if m2.is_file():
            found.append(m2)
            continue
        gradle_ver_dir = root / mod / version
        if gradle_ver_dir.is_dir():
            hits = sorted(gradle_ver_dir.rglob(f"{mod}-{version}.jar"))
            if hits:
                found.append(hits[0])
                continue
        return None
    return found


def find_asm_jars(
    preferred_versions: Sequence[str] = ("9.9", "9.10.1", "9.10", "9.8", "9.7", "9.11"),
    extra_roots: Sequence[Path | str] = (),
    *,
    include_commons: bool = False,
) -> list[Path]:
    modules = _ALL_ASM_MODULES if include_commons else _BASE_ASM_MODULES
    roots: list[Path] = []
    env_dir = os.environ.get("PRISM_ASM_DIR")
    if env_dir:
        roots.append(Path(env_dir))
    for r in extra_roots:
        roots.append(Path(r))
    gradle_home = os.environ.get("GRADLE_USER_HOME")
    if gradle_home:
        roots.append(Path(gradle_home) / "caches" / "modules-2" / "files-2.1" / "org.ow2.asm")
    roots.extend([
        Path.home() / ".gradle" / "caches" / "modules-2" / "files-2.1" / "org.ow2.asm",
        Path.home() / ".m2" / "repository" / "org" / "ow2" / "asm",
    ])
    for ver in preferred_versions:
        for root in roots:
            hit = _search_asm_in_root(root, ver, modules)
            if hit is not None:
                return hit
    raise FileNotFoundError(
        f"未能定位 ASM 依赖 JAR ({', '.join(modules)})，可通过 PRISM_ASM_DIR 或 GRADLE_USER_HOME 指定，已搜索: {[str(r) for r in roots]}"
    )


def compile_bridge_classes(
    *,
    bridge_dir: Optional[Path | str] = None,
    asm_jars: Optional[Sequence[Path | str]] = None,
    out_classes_dir: Optional[Path | str] = None,
    timeout: float = 60.0,
) -> tuple[Path, list[Path]]:
    """带源码 mtime 指纹缓存的 Java Bridge 编译器，未修改源码时跳过重复 javac。"""
    bdir = Path(bridge_dir) if bridge_dir is not None else default_bridge_dir()
    java_files = sorted((bdir / "io" / "prismdeobf" / "bridge").glob("*.java"))
    if not java_files:
        raise FileNotFoundError(f"未找到桥接 Java 源码: {bdir}")
    jars = [Path(j) for j in asm_jars] if asm_jars is not None else find_asm_jars()

    hasher = hashlib.sha256()
    for jf in java_files:
        st = jf.stat()
        hasher.update(f"{jf.name}:{st.st_mtime_ns}:{st.st_size}\n".encode("utf-8"))
    for j in jars:
        st = j.stat()
        hasher.update(f"{j.name}:{st.st_size}\n".encode("utf-8"))
    stamp = hasher.hexdigest()[:16]

    if out_classes_dir is not None:
        cls_dir = Path(out_classes_dir)
    else:
        cls_dir = Path(tempfile.gettempdir()) / "prismdeobf_bridge_cache" / stamp
    marker = cls_dir / ".build_stamp"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == stamp:
        return cls_dir, jars

    cls_dir.mkdir(parents=True, exist_ok=True)
    cp = os.pathsep.join(str(j) for j in jars)
    res = subprocess.run(
        ["javac", "-encoding", "UTF-8", "-cp", cp, "-d", str(cls_dir), *(str(p) for p in java_files)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(f"编译 Java Bridge 失败:\n{res.stderr}\n{res.stdout}")
    marker.write_text(stamp, encoding="utf-8")
    return cls_dir, jars


def patch_native_obf_jar(
    src_jar: Path | str,
    bundle_path: Path | str,
    out_jar: Path | str,
    *,
    loader_class: str = "",
    hidden_class: str = "",
    remove_entries: Sequence[str] = (),
    allow_remaining_native: bool = False,
    bridge_dir: Optional[Path | str] = None,
    asm_jars: Optional[Sequence[Path | str]] = None,
    timeout: float = 180.0,
) -> BridgePatchResult:
    src = Path(src_jar)
    bnd = Path(bundle_path)
    out = Path(out_jar)
    out.parent.mkdir(parents=True, exist_ok=True)
    cls_dir, jars = compile_bridge_classes(bridge_dir=bridge_dir, asm_jars=asm_jars)
    cp = os.pathsep.join([str(cls_dir), *(str(j) for j in jars)])
    cmd = [
        "java",
        "-Dfile.encoding=UTF-8",
        "-Dstdout.encoding=UTF-8",
        "-Dstderr.encoding=UTF-8",
        "-cp",
        cp,
        "io.prismdeobf.bridge.NativeObfJarPatcher",
        "--src-jar",
        str(src),
        "--bundle",
        str(bnd),
        "--out-jar",
        str(out),
    ]
    if loader_class:
        cmd.extend(["--loader-class", loader_class])
    if hidden_class:
        cmd.extend(["--hidden-class", hidden_class])
    if remove_entries:
        cmd.extend(["--remove-entries", ",".join(remove_entries)])
    if allow_remaining_native:
        cmd.append("--allow-remaining-native")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return BridgePatchResult(
        succeeded=res.returncode == 0,
        out_jar=out,
        stdout=res.stdout,
        stderr=res.stderr,
        returncode=res.returncode,
    )
