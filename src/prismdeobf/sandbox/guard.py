from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import sys
import threading
from typing import Callable, Optional

from prismdeobf.api.sandbox import SandboxEgressBlockedError

_NET_AUDIT_EVENTS = frozenset({
    "socket.connect",
    "socket.connect_ex",
    "socket.sendto",
    "socket.sendmsg",
    "socket.send",
    "socket.sendfile",
    "socket.bind",
    "socket.getaddrinfo",
    "socket.getnameinfo",
    "socket.gethostbyname",
    "socket.gethostbyaddr",
    "urllib.Request",
    "http.client.connect",
    "ftplib.connect",
    "smtplib.connect",
})

_FS_MUTATION_EVENTS = frozenset({
    "os.remove",
    "os.unlink",
    "os.rename",
    "os.mkdir",
    "os.rmdir",
    "os.chmod",
    "os.truncate",
})

_PROC_AUDIT_EVENTS = frozenset({
    "os.system",
    "subprocess.Popen",
    "os.spawn",
    "os.exec",
    "os.popen",
    "os.startfile",
    "os.fork",
})

_OS_WRITE_FLAGS = (
    os.O_WRONLY
    | os.O_RDWR
    | getattr(os, "O_CREAT", 0)
    | getattr(os, "O_TRUNC", 0)
    | getattr(os, "O_APPEND", 0)
)


@dataclass(frozen=True, slots=True)
class _GuardPolicy:
    offline_strict: bool
    allowed_write_dirs: tuple[Path, ...]
    allowed_subprocesses: frozenset[str]
    deny_all_writes_when_empty: bool = False
    on_block: Optional[Callable[[str, str], None]] = None


_LOCK = threading.Lock()
_HOOK_INSTALLED = False
_STACK: tuple[tuple[object, _GuardPolicy], ...] = ()


def _block(policy: _GuardPolicy, event: str, detail: str, label: str) -> None:
    if policy.on_block is not None:
        policy.on_block(event, detail)
    raise SandboxEgressBlockedError(f"离线沙盒已阻断{label}: {detail}")


def _is_within(path_obj: object, allowed_dirs: tuple[Path, ...]) -> bool:
    if not allowed_dirs:
        return False
    if not isinstance(path_obj, (str, bytes, os.PathLike)):
        return False
    raw = path_obj.decode("utf-8", errors="replace") if isinstance(path_obj, bytes) else os.fspath(path_obj)
    try:
        target = Path(raw).resolve()
    except (OSError, ValueError):
        return False
    for base in allowed_dirs:
        try:
            target.relative_to(base)
            return True
        except ValueError:
            continue
    return False


def _extract_proc_token(event: str, args: tuple[object, ...]) -> str:
    if event == "os.spawn":
        raw = args[1] if len(args) > 1 else ""
    elif event == "subprocess.Popen":
        raw = args[0] if args else ""
        if not raw and len(args) > 1:
            raw = args[1]
    else:
        raw = args[0] if args else ""

    if isinstance(raw, (list, tuple)) and raw:
        return os.fspath(raw[0]) if isinstance(raw[0], os.PathLike) else str(raw[0])
    if isinstance(raw, os.PathLike):
        return os.fspath(raw)
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    cmd = str(raw).strip()
    if not cmd:
        return ""
    if event in ("os.exec", "os.spawn", "os.startfile"):
        return cmd
    try:
        parts = shlex.split(cmd, posix=(sys.platform != "win32"))
        if parts:
            return parts[0].strip('"')
    except ValueError:
        pass
    return cmd.split(" ")[0].strip('"')


def _is_command_allowed(exe_token: str, allowed_subprocesses: frozenset[str]) -> bool:
    if not exe_token or not allowed_subprocesses:
        return False
    exe_name = Path(exe_token).name.lower()
    resolved_exe: Optional[str] = None
    try:
        resolved_exe = str(Path(exe_token).resolve()).lower()
    except (OSError, ValueError):
        resolved_exe = None
    for entry in allowed_subprocesses:
        if "/" in entry or "\\" in entry:
            if resolved_exe is not None:
                try:
                    if resolved_exe == str(Path(entry).resolve()).lower():
                        return True
                except (OSError, ValueError):
                    pass
        elif exe_name == entry:
            return True
    return False


def _audit_hook(event: str, args: tuple[object, ...]) -> None:
    stack = _STACK
    if not stack:
        return
    policy = stack[-1][1]
    if not policy.offline_strict:
        return

    if event in _NET_AUDIT_EVENTS:
        _block(policy, event, f"{event} args={args!r}", "宿主网络外呼")

    if event == "ctypes.dlopen":
        _block(policy, event, f"ctypes.dlopen args={args!r}", "宿主动态库加载")

    if event in _PROC_AUDIT_EVENTS:
        if event == "os.fork":
            _block(policy, event, "os.fork()", "未授权子进程派生")
        exe_token = _extract_proc_token(event, args)
        if not _is_command_allowed(exe_token, policy.allowed_subprocesses):
            cmd_display = str(args[1] if event == "subprocess.Popen" and len(args) > 1 and args[1] else (args[0] if args else ""))
            _block(policy, event, f"{event} cmd={cmd_display}", "未授权外部进程")
        return

    strict_fs = bool(policy.allowed_write_dirs) or policy.deny_all_writes_when_empty
    if not strict_fs:
        return

    if event == "open" and len(args) >= 2:
        mode = str(args[1] or "")
        if any(ch in mode for ch in ("w", "a", "x", "+")):
            fname = args[0]
            if isinstance(fname, int):
                if fname not in (0, 1, 2) and not policy.allowed_write_dirs:
                    _block(policy, event, f"open(fd={fname}, {mode!r})", "未授权描述符写盘")
            elif not _is_within(fname, policy.allowed_write_dirs):
                _block(policy, event, f"open({fname!r}, {mode!r})", "未授权宿主写盘")
        return

    if event == "os.open" and len(args) >= 2:
        flags = int(args[1]) if isinstance(args[1], int) else 0
        if flags & _OS_WRITE_FLAGS:
            if not _is_within(args[0], policy.allowed_write_dirs):
                _block(policy, event, f"os.open({args[0]!r}, flags={flags:#x})", "未授权宿主写盘")
        return

    if event in _FS_MUTATION_EVENTS and args:
        paths = args[:2] if event == "os.rename" else args[:1]
        for target in paths:
            if isinstance(target, int):
                if not policy.allowed_write_dirs:
                    _block(policy, event, f"{event}(fd={target})", "未授权文件系统修改")
            elif not _is_within(target, policy.allowed_write_dirs):
                _block(policy, event, f"{event}({target!r})", "未授权文件系统修改")


def _ensure_installed() -> None:
    global _HOOK_INSTALLED
    with _LOCK:
        if not _HOOK_INSTALLED:
            sys.addaudithook(_audit_hook)
            _HOOK_INSTALLED = True


class HostEgressGuard:
    def __init__(
        self,
        *,
        offline_strict: bool = True,
        allowed_write_dirs: tuple[Path, ...] = (),
        allowed_subprocesses: tuple[str, ...] = (),
        deny_all_writes_when_empty: bool = False,
        on_block: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self._policy = _GuardPolicy(
            offline_strict=offline_strict,
            allowed_write_dirs=tuple(Path(p).resolve() for p in allowed_write_dirs),
            allowed_subprocesses=frozenset(s.lower() for s in allowed_subprocesses),
            deny_all_writes_when_empty=deny_all_writes_when_empty,
            on_block=on_block,
        )
        self._token: Optional[object] = None

    def __enter__(self) -> HostEgressGuard:
        global _STACK
        _ensure_installed()
        token = object()
        with _LOCK:
            _STACK = _STACK + ((token, self._policy),)
            self._token = token
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        global _STACK
        token = self._token
        self._token = None
        if token is None:
            return
        with _LOCK:
            _STACK = tuple(item for item in _STACK if item[0] is not token)
