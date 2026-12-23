from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Optional, Sequence

from prismdeobf.emitters.java_bridge import compile_bridge_classes, default_bridge_dir, find_asm_jars


@dataclass(frozen=True, slots=True)
class PatchResult:
    succeeded: bool
    out_jar: Path
    stdout: str
    stderr: str
    returncode: int


def compile_sekai_patcher(
    out_classes_dir: Optional[Path | str] = None,
    *,
    bridge_dir: Optional[Path | str] = None,
    asm_jars: Optional[Sequence[Path | str]] = None,
    timeout: float = 60.0,
) -> Path:
    cls_dir, _ = compile_bridge_classes(
        bridge_dir=bridge_dir,
        asm_jars=asm_jars,
        out_classes_dir=out_classes_dir,
        timeout=timeout,
    )
    return cls_dir


def patch_jar_with_bundle(
    src_jar: Path | str,
    bundle_path: Path | str,
    out_jar: Path | str,
    *,
    bridge_dir: Optional[Path | str] = None,
    asm_jars: Optional[Sequence[Path | str]] = None,
    strip_prefix: str = "",
    loader_class: str = "",
    keep_loader: bool = False,
    allow_remaining_native: bool = False,
    timeout: float = 180.0,
) -> PatchResult:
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
        "io.prismdeobf.bridge.SekaiJarPatcher",
        "--src-jar",
        str(src),
        "--bundle",
        str(bnd),
        "--out-jar",
        str(out),
    ]
    if strip_prefix:
        cmd.extend(["--strip-prefix", strip_prefix])
    if loader_class:
        cmd.extend(["--loader-class", loader_class])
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
