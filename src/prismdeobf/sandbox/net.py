from __future__ import annotations

import copy
from dataclasses import dataclass, field
import fnmatch
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

from prismdeobf.api.sandbox import (
    NetPolicyMode,
    NetRequest,
    NetResponse,
    NetRouteRule,
    SandboxService,
)


@dataclass
class VirtualSocket:
    fd: int
    domain: int
    sock_type: int
    host: str = ""
    port: int = 0
    connected: bool = False
    tx_buf: bytearray = field(default_factory=bytearray)
    rx_buf: bytearray = field(default_factory=bytearray)


class VirtualNetPlaneImpl:
    def __init__(
        self,
        *,
        mode: NetPolicyMode = NetPolicyMode.MOCK_ROUTER,
        unmatched_http_status: int = 404,
        dns_hosts: Optional[Mapping[str, str]] = None,
        replay_bundle_path: Optional[Path] = None,
        owner_service: Optional[SandboxService] = None,
        on_event: Optional[Callable[[str, str, str, str, dict[str, object]], None]] = None,
    ) -> None:
        self.mode = mode
        self.unmatched_http_status = unmatched_http_status
        self.state: dict[str, object] = {}
        self._owner = owner_service
        self._on_event = on_event
        self._routes: list[NetRouteRule] = []
        self._dns_to_ip: dict[str, str] = {k.lower(): v for k, v in (dns_hosts or {}).items()}
        self._ip_to_dns: dict[str, str] = {v: k.lower() for k, v in self._dns_to_ip.items()}
        self._captured: list[tuple[NetRequest, NetResponse]] = []
        self._replay_map: dict[tuple[str, str, str, str], NetResponse] = {}
        self._sockets: dict[int, VirtualSocket] = {}
        self._next_fd = 100
        if replay_bundle_path is not None and replay_bundle_path.is_file():
            self.load_replay_bundle(replay_bundle_path)

    def bind_service(self, service: SandboxService) -> None:
        self._owner = service

    def _emit(self, category: str, source: str, target: str, detail: str, **meta: object) -> None:
        if self._on_event is not None:
            self._on_event(category, source, target, detail, meta)

    def load_replay_bundle(self, path: Path) -> int:
        count = 0
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else raw.get("entries", [])
        for item in entries:
            method = str(item.get("method", "GET")).upper()
            host = str(item.get("host", "")).lower()
            rpath = str(item.get("path", "/"))
            body_bytes = str(item.get("requestBody", "")).encode("utf-8")
            body_hash = hashlib.sha256(body_bytes).hexdigest()
            resp = NetResponse(
                status_code=int(item.get("status", 200)),
                headers=dict(item.get("headers", {})),
                body=str(item.get("responseBody", "")).encode("utf-8"),
            )
            self._replay_map[(method, host, rpath, body_hash)] = resp
            self._replay_map[(method, host, rpath, "*")] = resp
            count += 1
        return count

    def resolve_dns(self, host: str, *, source: str = "dns", caller_rip: int = 0) -> str:
        norm = host.strip().lower().rstrip(".")
        if norm in self._dns_to_ip:
            ip = self._dns_to_ip[norm]
        elif all(part.isdigit() for part in norm.split(".")) and len(norm.split(".")) == 4:
            ip = norm
        else:
            digest = hashlib.sha256(f"prism-dns:{norm}".encode("utf-8")).digest()
            ip = f"10.255.{digest[0]}.{1 + (digest[1] % 253)}"
            self._dns_to_ip[norm] = ip
            self._ip_to_dns[ip] = norm
        self._emit("net_dns", source, norm, f"resolved={ip}", caller_rip=caller_rip)
        return ip

    def host_for_ip(self, ip: str) -> Optional[str]:
        return self._ip_to_dns.get(ip)

    def add_route(self, rule: NetRouteRule) -> None:
        self._routes.append(rule)

    def handle_request(self, req: NetRequest) -> NetResponse:
        resolved_host = self.host_for_ip(req.host) or req.host.lower()
        norm_req = NetRequest(
            layer=req.layer,
            protocol=req.protocol,
            host=resolved_host,
            port=req.port,
            method=req.method.upper() if req.method else "",
            path=req.path or "/",
            headers=dict(req.headers),
            body=bytes(req.body),
            caller_rip=req.caller_rip,
        )
        target_desc = f"{norm_req.protocol}://{norm_req.host}:{norm_req.port}{norm_req.path}"

        if self.mode == NetPolicyMode.DROP_ALL:
            resp = NetResponse(status_code=0, body=b"", drop_error="CONNREFUSED")
            self._captured.append((norm_req, resp))
            self._emit("net_drop", norm_req.layer, target_desc, "DROP_ALL", method=norm_req.method)
            return resp

        if self.mode == NetPolicyMode.RECORD_REPLAY:
            bhash = hashlib.sha256(norm_req.body).hexdigest()
            resp = (
                self._replay_map.get((norm_req.method, norm_req.host, norm_req.path, bhash))
                or self._replay_map.get((norm_req.method, norm_req.host, norm_req.path, "*"))
            )
            if resp is None:
                resp = NetResponse(status_code=self.unmatched_http_status, body=b"", drop_error="REPLAY_MISS")
            self._captured.append((norm_req, resp))
            self._emit("net_http", norm_req.layer, target_desc, f"replay status={resp.status_code}", method=norm_req.method)
            return resp

        # MOCK_ROUTER
        for rule in self._routes:
            if not fnmatch.fnmatchcase(norm_req.host, rule.host_pattern.lower()):
                continue
            if rule.port is not None and norm_req.port != rule.port:
                continue
            if rule.method != "*" and norm_req.method != rule.method.upper():
                continue
            if not fnmatch.fnmatchcase(norm_req.path, rule.path_pattern):
                continue
            if rule.handler is not None:
                assert self._owner is not None
                resp = rule.handler(norm_req, self._owner)
            elif rule.static_response is not None:
                resp = rule.static_response
            else:
                resp = NetResponse(status_code=200, body=b"")
            self._captured.append((norm_req, resp))
            self._emit("net_http", norm_req.layer, target_desc, f"rule={rule.rule_id} status={resp.status_code}", method=norm_req.method)
            return resp

        resp = NetResponse(status_code=self.unmatched_http_status, body=b"")
        self._captured.append((norm_req, resp))
        self._emit("net_http", norm_req.layer, target_desc, f"unmatched status={resp.status_code}", method=norm_req.method)
        return resp

    def create_socket(self, domain: int, sock_type: int) -> int:
        fd = self._next_fd
        self._next_fd += 1
        self._sockets[fd] = VirtualSocket(fd=fd, domain=domain, sock_type=sock_type)
        return fd

    def connect_socket(self, fd: int, ip: str, port: int, *, layer: str = "socket") -> int:
        sock = self._sockets.get(fd)
        if sock is None:
            return -1
        host = self.host_for_ip(ip) or ip
        sock.host = host
        sock.port = port
        if self.mode == NetPolicyMode.DROP_ALL:
            self.handle_request(NetRequest(layer=layer, protocol="tcp", host=host, port=port, method="CONNECT"))
            return -111  # ECONNREFUSED
        sock.connected = True
        self._emit("net_http", layer, f"tcp://{host}:{port}", f"connected fd={fd}")
        return 0

    def send_socket(self, fd: int, data: bytes, *, layer: str = "socket") -> int:
        sock = self._sockets.get(fd)
        if sock is None or not sock.connected:
            return -1
        sock.tx_buf.extend(data)
        resp = self.handle_request(
            NetRequest(layer=layer, protocol="tcp", host=sock.host, port=sock.port, method="SEND", path="/", body=data)
        )
        if resp.body:
            sock.rx_buf.extend(resp.body)
        return len(data)

    def recv_socket(self, fd: int, size: int) -> bytes:
        sock = self._sockets.get(fd)
        if sock is None:
            return b""
        take = bytes(sock.rx_buf[:max(size, 0)])
        del sock.rx_buf[:len(take)]
        return take

    def close_socket(self, fd: int) -> bool:
        return self._sockets.pop(fd, None) is not None

    def captured_requests(self) -> Sequence[tuple[NetRequest, NetResponse]]:
        return tuple(self._captured)

    def export_jsonl(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for req, resp in self._captured:
            lines.append(
                json.dumps(
                    {
                        "layer": req.layer,
                        "protocol": req.protocol,
                        "host": req.host,
                        "port": req.port,
                        "method": req.method,
                        "path": req.path,
                        "requestBodySize": len(req.body),
                        "status": resp.status_code,
                        "responseBodySize": len(resp.body),
                        "dropError": resp.drop_error,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return out_path

    def export_state(self) -> tuple[dict[str, object], dict[str, str]]:
        return (copy.deepcopy(self.state), dict(self._dns_to_ip))

    def restore_state(self, state: dict[str, object], dns_map: dict[str, str]) -> None:
        self.state = copy.deepcopy(state)
        self._dns_to_ip = dict(dns_map)
        self._ip_to_dns = {v: k for k, v in dns_map.items()}
