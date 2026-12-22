from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Optional, Sequence

_ASM_MODULES = ("asm", "asm-tree", "asm-analysis", "asm-util")


@dataclass(frozen=True, slots=True)
class PatchResult:
    succeeded: bool
    out_jar: Path
    stdout: str
    stderr: str
    returncode: int


def _search_asm_in_root(root: Path, version: str) -> Optional[list[Path]]:
    if not root.is_dir():
        return None
    flat = [root / f"{mod}-{version}.jar" for mod in _ASM_MODULES]
    if all(p.is_file() for p in flat):
        return flat
    found: list[Path] = []
    for mod in _ASM_MODULES:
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
) -> list[Path]:
    roots: list[Path] = []
    env_dir = os.environ.get("PRISM_ASM_DIR")
    if env_dir:
        roots.append(Path(env_dir))
    for r in extra_roots:
        roots.append(Path(r))
    roots.extend([
        Path(r"D:\Dev\gradle\caches\modules-2\files-2.1\org.ow2.asm"),
        Path.home() / ".gradle" / "caches" / "modules-2" / "files-2.1" / "org.ow2.asm",
        Path.home() / ".m2" / "repository" / "org" / "ow2" / "asm",
    ])
    for ver in preferred_versions:
        for root in roots:
            hit = _search_asm_in_root(root, ver)
            if hit is not None:
                return hit
    raise FileNotFoundError(f"未能定位 ASM 依赖 JAR ({', '.join(_ASM_MODULES)})，已搜索: {[str(r) for r in roots]}")


def default_bridge_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "bridge"


def compile_sekai_patcher(
    out_classes_dir: Path | str,
    *,
    bridge_dir: Optional[Path | str] = None,
    asm_jars: Optional[Sequence[Path | str]] = None,
    timeout: float = 60.0,
) -> Path:
    bdir = Path(bridge_dir) if bridge_dir is not None else default_bridge_dir()
    out_dir = Path(out_classes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jars = [Path(j) for j in asm_jars] if asm_jars is not None else find_asm_jars()
    java_file = bdir / "io" / "prismdeobf" / "bridge" / "SekaiJarPatcher.java"
    if not java_file.is_file():
        raise FileNotFoundError(f"未找到 SekaiJarPatcher.java: {java_file}")
    cp = os.pathsep.join(str(j) for j in jars)
    res = subprocess.run(
        ["javac", "-encoding", "UTF-8", "-cp", cp, "-d", str(out_dir), str(java_file)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(f"编译 SekaiJarPatcher.java 失败:\n{res.stderr}\n{res.stdout}")
    return out_dir


def patch_jar_with_bundle(
    src_jar: Path | str,
    bundle_path: Path | str,
    out_jar: Path | str,
    *,
    bridge_dir: Optional[Path | str] = None,
    asm_jars: Optional[Sequence[Path | str]] = None,
    strip_prefix: str = "moe/nikaidoushinku/OO0OOoO00o/",
    keep_loader: bool = False,
    allow_remaining_native: bool = False,
    timeout: float = 180.0,
) -> PatchResult:
    src = Path(src_jar)
    bnd = Path(bundle_path)
    out = Path(out_jar)
    out.parent.mkdir(parents=True, exist_ok=True)
    jars = [Path(j) for j in asm_jars] if asm_jars is not None else find_asm_jars()
    with tempfile.TemporaryDirectory(prefix="prism_sekai_patch_") as td:
        cls_dir = compile_sekai_patcher(Path(td) / "classes", bridge_dir=bridge_dir, asm_jars=jars)
        cp = os.pathsep.join([str(cls_dir), *(str(j) for j in jars)])
        cmd = [
            "java",
            "-Dfile.encoding=UTF-8",
            "-Dstdout.encoding=UTF-8",
            "-Dstderr.encoding=UTF-8",
            "-cp",
            cp,
            "io.prismdeobf.bridge.SekaiJarPatcher",
            "--src-jar",
            str(src),
            "--bundle",
            str(bnd),
            "--out-jar",
            str(out),
            "--strip-prefix",
            strip_prefix,
        ]
        if keep_loader:
            cmd.append("--keep-loader")
        if allow_remaining_native:
            cmd.append("--allow-remaining-native")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return PatchResult(
            succeeded=res.returncode == 0,
            out_jar=out,
            stdout=res.stdout,
            stderr=res.stderr,
            returncode=res.returncode,
        )


_VERIFIER_JAVA = r"""
import java.lang.reflect.Modifier;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Path;
import java.util.Enumeration;
import java.util.jar.JarEntry;
import java.util.jar.JarFile;

public final class _PrismJarVerify {
    public static void main(String[] args) throws Exception {
        Path jarPath = Path.of(args[0]);
        int classes = 0, methods = 0, ctors = 0, natives = 0, errs = 0;
        try (JarFile jf = new JarFile(jarPath.toFile());
             URLClassLoader cl = new URLClassLoader(new URL[]{jarPath.toUri().toURL()}, null)) {
            Enumeration<JarEntry> en = jf.entries();
            while (en.hasMoreElements()) {
                JarEntry je = en.nextElement();
                String name = je.getName();
                if (!name.endsWith(".class")) continue;
                String clsName = name.substring(0, name.length() - 6).replace('/', '.');
                try {
                    Class<?> c = Class.forName(clsName, false, cl);
                    classes++;
                    var ms = c.getDeclaredMethods();
                    methods += ms.length;
                    for (var m : ms) {
                        if (Modifier.isNative(m.getModifiers())) {
                            natives++;
                            System.out.println("NATIVE: " + clsName + "." + m.getName());
                        }
                    }
                    ctors += c.getDeclaredConstructors().length;
                } catch (Throwable t) {
                    errs++;
                    System.out.println("VERIFY_ERR " + clsName + ": " + t);
                }
            }
        }
        System.out.printf("JAR_VERIFY_OK classes=%d methods=%d ctors=%d natives=%d errs=%d%n", classes, methods, ctors, natives, errs);
        if (errs > 0 || natives > 0) System.exit(2);
    }
}
"""


def verify_jar_bytecode(jar_path: Path | str, *, timeout: float = 60.0) -> tuple[bool, str]:
    target = Path(jar_path)
    with tempfile.TemporaryDirectory(prefix="prism_jar_verify_") as td:
        tdir = Path(td)
        src = tdir / "_PrismJarVerify.java"
        src.write_text(_VERIFIER_JAVA, encoding="utf-8")
        c_res = subprocess.run(["javac", "-encoding", "UTF-8", "-d", str(tdir), str(src)], capture_output=True, text=True, timeout=timeout)
        if c_res.returncode != 0:
            return False, f"编译校验器失败:\n{c_res.stderr}\n{c_res.stdout}"
        r_res = subprocess.run(
            ["java", "-Xverify:all", "-Dfile.encoding=UTF-8", "-Dstdout.encoding=UTF-8", "-Dstderr.encoding=UTF-8", "-cp", str(tdir), "_PrismJarVerify", str(target)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        out = (r_res.stdout + r_res.stderr).strip()
        return r_res.returncode == 0, out
