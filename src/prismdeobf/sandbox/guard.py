from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import threading
from typing import Callable, Optional

from prismdeobf.api.sandbox import SandboxEgressBlockedError

_NET_AUDIT_EVENTS = frozenset({
    "socket.connect",
    "socket.connect_ex",
    "socket.sendto",
    "socket.sendmsg",
    "socket.getaddrinfo",
    "socket.getnameinfo",
    "urllib.Request",
    "http.client.connect",
})


@dataclass(frozen=True, slots=True)
class _GuardPolicy:
    offline_strict: bool
    allowed_write_dirs: tuple[Path, ...]
    allowed_subprocesses: frozenset[str]
    on_block: Optional[Callable[[str, str], None]] = None


_LOCK = threading.Lock()
_HOOK_INSTALLED = False
_STACK: list[tuple[object, _GuardPolicy]] = []


def _is_within(path_str: str, allowed_dirs: tuple[Path, ...]) -> bool:
    if not allowed_dirs:
        return True
    try:
        target = Path(path_str).resolve()
    except Exception:
        return False
    for base in allowed_dirs:
        try:
            target.relative_to(base)
            return True
        except ValueError:
            continue
    return False


def _audit_hook(event: str, args: tuple[object, ...]) -> None:
    if not _STACK:
        return
    policy = _STACK[-1][1]
    if not policy.offline_strict:
        return

    if event in _NET_AUDIT_EVENTS:
        detail = f"{event} args={args!r}"
        if policy.on_block is not None:
            policy.on_block(event, detail)
        raise SandboxEgressBlockedError(f"离线沙盒已阻断宿主网络外呼: {detail}")

    if event == "ctypes.dlopen":
        detail = f"ctypes.dlopen args={args!r}"
        if policy.on_block is not None:
            policy.on_block(event, detail)
        raise SandboxEgressBlockedError(f"离线沙盒已阻断宿主动态库加载: {detail}")

    if event in ("os.system", "subprocess.Popen"):
        raw = args[0] if args else ""
        if not raw and len(args) > 1:
            raw = args[1]
        if isinstance(raw, (list, tuple)) and raw:
            exe_token = str(raw[0])
        elif isinstance(raw, Path):
            exe_token = str(raw)
        else:
            cmd = str(raw)
            exe_token = cmd.split(" ")[0].strip('"') if cmd else ""
        exe_name = Path(exe_token).name.lower() if exe_token else ""
        cmd_display = str(args[1] if len(args) > 1 and args[1] else raw)
        if exe_name not in policy.allowed_subprocesses:
            detail = f"{event} cmd={cmd_display}"
            if policy.on_block is not None:
                policy.on_block(event, detail)
            raise SandboxEgressBlockedError(f"离线沙盒已阻断未授权外部进程: {detail}")

    if event == "open" and len(args) >= 2 and policy.allowed_write_dirs:
        mode = str(args[1] or "")
        if any(ch in mode for ch in ("w", "a", "x", "+")):
            fname = args[0]
            if isinstance(fname, (str, Path)) and not _is_within(str(fname), policy.allowed_write_dirs):
                detail = f"open({fname!r}, {mode!r})"
                if policy.on_block is not None:
                    policy.on_block(event, detail)
                raise SandboxEgressBlockedError(f"离线沙盒已阻断未授权宿主写盘: {detail}")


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
        on_block: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self._policy = _GuardPolicy(
            offline_strict=offline_strict,
            allowed_write_dirs=tuple(p.resolve() for p in allowed_write_dirs),
            allowed_subprocesses=frozenset(s.lower() for s in allowed_subprocesses),
            on_block=on_block,
        )
        self._token: Optional[object] = None

    def __enter__(self) -> HostEgressGuard:
        _ensure_installed()
        token = object()
        with _LOCK:
            _STACK.append((token, self._policy))
            self._token = token
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        token = self._token
        self._token = None
        if token is None:
            return
        with _LOCK:
            for idx in range(len(_STACK) - 1, -1, -1):
                if _STACK[idx][0] is token:
                    _STACK.pop(idx)
                    break
