# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for stdlib HTTP SlzbOsResetStrategy backed by wirespec.slzb (v3, v2, and v1)."""

from __future__ import annotations

import base64
import contextlib
import http.server
import json
import socket
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from flashio import (
    BootloaderEntryError,
    MemoryTransport,
    ResetStrategy,
    SlzbOsApiVersion,
    SlzbOsResetStrategy,
    TransportError,
)


@dataclass
class _RecordedRequest:
    method: str
    path: str
    authorization: str | None
    ui_header: str | None


@dataclass
class _MockSlzbServer:
    host: str
    port: int
    requests: list[_RecordedRequest] = field(default_factory=list)
    release_event: threading.Event = field(default_factory=threading.Event)


ResponseHandler = Callable[[str, str, str | None, str | None], tuple[int, bytes]]


@contextlib.contextmanager
def _run_http_server(handler_fn: ResponseHandler) -> Iterator[_MockSlzbServer]:
    recorded: list[_RecordedRequest] = []
    release_event = threading.Event()
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _handle(self, method: str) -> None:
            auth = self.headers.get("Authorization")
            ui_hdr = self.headers.get("X-SLZB-UI")
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            with lock:
                recorded.append(_RecordedRequest(method=method, path=self.path, authorization=auth, ui_header=ui_hdr))
            status, body = handler_fn(method, self.path, auth, ui_hdr)
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:
            return None

    class _Server(http.server.ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    server = _Server(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    mock = _MockSlzbServer(host="127.0.0.1", port=port, requests=recorded, release_event=release_event)
    try:
        yield mock
    finally:
        release_event.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _basic_auth_header(username: str, password: str) -> str:
    token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
    return f"Basic {token}"


def test_protocol_conformance_properties_and_repr() -> None:
    strategy = SlzbOsResetStrategy(
        "127.0.0.1",
        port=8080,
        chip_index=1,
        api_version=SlzbOsApiVersion.V3,
        username="admin",
        password="super-secret-password",
    )
    assert isinstance(strategy, ResetStrategy)
    assert strategy.name == "slzb_os"
    assert strategy.host == "127.0.0.1"
    assert strategy.port == 8080
    assert strategy.chip_index == 1
    assert strategy.api_version is SlzbOsApiVersion.V3
    rendered = repr(strategy)
    assert "127.0.0.1" in rendered
    assert "super-secret-password" not in rendered

    ipv6_plain = SlzbOsResetStrategy("::1")
    assert ipv6_plain.host == "::1"
    assert "[::1]" in repr(ipv6_plain)

    ipv6_bracketed = SlzbOsResetStrategy("[::1]")
    assert ipv6_bracketed.host == "::1"
    assert "[::1]" in repr(ipv6_bracketed)


async def test_v3_rest_enter_bootloader_restart_and_multi_radio() -> None:
    def handler(method: str, path: str, _auth: str | None, ui_hdr: str | None) -> tuple[int, bytes]:
        if method == "POST":
            if ui_hdr != "1":
                return 403, b'{"error":{"code":"cross_site"}}'
            if path in (
                "/api/v3/radios/1/bootloader",
                "/api/v3/radios/1/restart",
                "/api/v3/radios/2/bootloader",
                "/api/v3/radios/2/restart",
            ):
                return 200, b'{"ok":true,"needReboot":false}'
        return 404, b'{"error":{"code":"not_found"}}'

    with _run_http_server(handler) as srv:
        # chip_index=0 -> /api/v3/radios/1/...
        s0 = SlzbOsResetStrategy(srv.host, port=srv.port, api_version=SlzbOsApiVersion.V3, settle_s=0.0)
        async with MemoryTransport() as tx:
            tx.feed_rx(b"stale-bytes")
            await s0.invoke(tx)
            with pytest.raises(TimeoutError):
                await tx.read(1, timeout=0.01)
            await s0.reset_to_app(tx)

        # chip_index=1 -> /api/v3/radios/2/...
        s1 = SlzbOsResetStrategy(srv.host, port=srv.port, chip_index=1, api_version=SlzbOsApiVersion.V3, settle_s=0.0)
        async with MemoryTransport() as tx:
            await s1.enter_bootloader(tx)
            await s1.reset_to_app(tx)

        assert [(r.method, r.path, r.ui_header) for r in srv.requests] == [
            ("POST", "/api/v3/radios/1/bootloader", "1"),
            ("POST", "/api/v3/radios/1/restart", "1"),
            ("POST", "/api/v3/radios/2/bootloader", "1"),
            ("POST", "/api/v3/radios/2/restart", "1"),
        ]


async def test_v2_api2_and_v1_legacy_explicit() -> None:
    def handler(method: str, path: str, _auth: str | None, _ui: str | None) -> tuple[int, bytes]:
        if method == "GET" and path in (
            "/api2?action=4&cmd=2",
            "/api2?action=4&cmd=2&idx=1",
            "/api2?action=4&cmd=1&idx=1",
            "/api?action=4&cmd=2",
            "/api?action=4&cmd=1",
        ):
            return 200, b"ok"
        return 404, b"not found"

    with _run_http_server(handler) as srv:
        s_v2 = SlzbOsResetStrategy(srv.host, port=srv.port, chip_index=1, api_version=SlzbOsApiVersion.V2, settle_s=0.0)
        s_v1 = SlzbOsResetStrategy(srv.host, port=srv.port, api_version=SlzbOsApiVersion.V1, settle_s=0.0)
        async with MemoryTransport() as tx:
            await s_v2.enter_bootloader(tx)
            await s_v2.reset_to_app(tx)
            await s_v1.enter_bootloader(tx)
            await s_v1.reset_to_app(tx)

        assert [(r.method, r.path) for r in srv.requests] == [
            ("GET", "/api2?action=4&cmd=2&idx=1"),
            ("GET", "/api2?action=4&cmd=1&idx=1"),
            ("GET", "/api?action=4&cmd=2"),
            ("GET", "/api?action=4&cmd=1"),
        ]


async def test_auto_detect_v3_v2_and_v1_caching() -> None:
    # 1. V3 (3.5.0+): /api/v3/health succeeds immediately and caches V3.
    def v3_handler(method: str, path: str, _auth: str | None, ui_hdr: str | None) -> tuple[int, bytes]:
        if method == "GET" and path == "/api/v3/health":
            return 200, json.dumps({"ok": True, "fw": "v3.5.0"}).encode()
        if method == "POST" and path == "/api/v3/radios/2/bootloader" and ui_hdr == "1":
            return 200, b'{"ok":true,"needReboot":false}'
        if method == "POST" and path == "/api/v3/radios/2/restart" and ui_hdr == "1":
            return 200, b'{"ok":true,"needReboot":false}'
        return 404, b'{"error":{"code":"not_found"}}'

    with _run_http_server(v3_handler) as srv:
        strategy = SlzbOsResetStrategy(srv.host, port=srv.port, chip_index=1, settle_s=0.0)
        async with MemoryTransport() as tx:
            await strategy.enter_bootloader(tx)
            await strategy.reset_to_app(tx)
        assert strategy.api_version is SlzbOsApiVersion.V3
        assert [(r.method, r.path) for r in srv.requests] == [
            ("GET", "/api/v3/health"),
            ("POST", "/api/v3/radios/2/bootloader"),
            ("POST", "/api/v3/radios/2/restart"),
        ]

    # 2. V2 (3.4.x): /api/v3/health -> 404, /ha_info -> 200, uses /api2 and caches V2.
    def v2_handler(method: str, path: str, _auth: str | None, _ui: str | None) -> tuple[int, bytes]:
        if method == "GET" and path == "/api/v3/health":
            return 404, b"URL NOT FOUND"
        if method == "GET" and path == "/ha_info":
            return 200, json.dumps({"Info": {"model": "SLZB-06M", "sw_version": "v3.4.8"}}).encode()
        if method == "GET" and path == "/api2?action=4&cmd=2&idx=1":
            return 200, b"ok"
        return 404, b"not found"

    with _run_http_server(v2_handler) as srv:
        strategy = SlzbOsResetStrategy(srv.host, port=srv.port, chip_index=1, settle_s=0.0)
        async with MemoryTransport() as tx:
            await strategy.enter_bootloader(tx)
        assert strategy.api_version is SlzbOsApiVersion.V2
        assert [r.path for r in srv.requests] == [
            "/api/v3/health",
            "/ha_info",
            "/api2?action=4&cmd=2&idx=1",
        ]

    # 3. V1 (legacy): /api/v3/health -> 404, /ha_info -> "URL NOT FOUND", /api?action=0&page=0 -> 200.
    def v1_handler(method: str, path: str, _auth: str | None, _ui: str | None) -> tuple[int, bytes]:
        if method == "GET" and path == "/api/v3/health":
            return 404, b"not found"
        if method == "GET" and path == "/ha_info":
            return 200, b"URL NOT FOUND"
        if method == "GET" and path == "/api?action=0&page=0":
            return 200, json.dumps({"hostname": "slzb-06", "fw_ver": "v2.3.6"}).encode()
        if method == "GET" and path == "/api?action=4&cmd=2":
            return 200, b"ok"
        return 404, b"not found"

    with _run_http_server(v1_handler) as srv:
        strategy = SlzbOsResetStrategy(srv.host, port=srv.port, settle_s=0.0)
        async with MemoryTransport() as tx:
            await strategy.enter_bootloader(tx)
        assert strategy.api_version is SlzbOsApiVersion.V1
        assert [r.path for r in srv.requests] == [
            "/api/v3/health",
            "/ha_info",
            "/api?action=0&page=0",
            "/api?action=4&cmd=2",
        ]

        # V1 with chip_index=1 rejected cleanly after detection.
        s_bad_idx = SlzbOsResetStrategy(srv.host, port=srv.port, chip_index=1, settle_s=0.0)
        with pytest.raises(BootloaderEntryError, match="single-radio"):
            await s_bad_idx.detect_api_version()


async def test_basic_auth_and_fail_fast_on_401_403_500() -> None:
    expected_auth = _basic_auth_header("admin", "secret")

    def auth_v3_handler(method: str, path: str, auth: str | None, ui_hdr: str | None) -> tuple[int, bytes]:
        if method == "GET" and path == "/api/v3/health":
            return 200, b'{"ok":true,"fw":"v3.5.0"}'
        if auth != expected_auth:
            return 401, b'{"error":{"code":"auth_required"}}'
        if method == "POST" and path == "/api/v3/radios/1/bootloader" and ui_hdr == "1":
            return 200, b'{"ok":true}'
        return 404, b'{"error":{"code":"not_found"}}'

    with _run_http_server(auth_v3_handler) as srv:
        ok_strategy = SlzbOsResetStrategy(srv.host, port=srv.port, username="admin", password="secret", settle_s=0.0)
        async with MemoryTransport() as tx:
            await ok_strategy.enter_bootloader(tx)

        bad_strategy = SlzbOsResetStrategy(srv.host, port=srv.port, username="admin", password="wrong", settle_s=0.0)
        async with MemoryTransport() as tx:
            with pytest.raises(BootloaderEntryError, match="auth_required"):
                await bad_strategy.enter_bootloader(tx)

    # 401 on /ha_info does NOT fall back to /api.
    def v2_401_handler(_m: str, path: str, _auth: str | None, _ui: str | None) -> tuple[int, bytes]:
        if path == "/api/v3/health":
            return 404, b"not found"
        if path == "/ha_info":
            return 401, b"Unauthorized"
        return 200, b"{}"

    with _run_http_server(v2_401_handler) as srv:
        strategy = SlzbOsResetStrategy(srv.host, port=srv.port, settle_s=0.0)
        with pytest.raises(BootloaderEntryError, match="authentication failed"):
            await strategy.detect_api_version()
        assert [r.path for r in srv.requests] == ["/api/v3/health", "/ha_info"]

    # 500 on /api/v3/health fails fast without falling back to /ha_info or /api.
    def v3_500_handler(_m: str, _path: str, _auth: str | None, _ui: str | None) -> tuple[int, bytes]:
        return 500, b'{"error":{"code":"internal"}}'

    with _run_http_server(v3_500_handler) as srv:
        strategy = SlzbOsResetStrategy(srv.host, port=srv.port, settle_s=0.0)
        with pytest.raises(BootloaderEntryError, match="server error"):
            await strategy.detect_api_version()
        assert [r.path for r in srv.requests] == ["/api/v3/health"]


async def test_errors_timeout_oversized_and_validation() -> None:
    # Oversized response (> 64 KiB) rejected cleanly.
    with _run_http_server(lambda *_args: (200, b"x" * 70000)) as srv:
        strategy = SlzbOsResetStrategy(srv.host, port=srv.port, api_version=SlzbOsApiVersion.V3, settle_s=0.0)
        async with MemoryTransport() as tx:
            with pytest.raises(BootloaderEntryError, match="exceeded 65536 bytes"):
                await strategy.enter_bootloader(tx)

    # Timeout maps to BootloaderEntryError.
    release = threading.Event()

    def slow_handler(*_args: Any) -> tuple[int, bytes]:
        release.wait(timeout=2.0)
        return 200, b'{"ok":true}'

    with _run_http_server(slow_handler) as srv:
        try:
            strategy = SlzbOsResetStrategy(
                srv.host, port=srv.port, api_version=SlzbOsApiVersion.V3, timeout=0.05, settle_s=0.0
            )
            async with MemoryTransport() as tx:
                with pytest.raises(BootloaderEntryError, match="HTTP request"):
                    await strategy.enter_bootloader(tx)
        finally:
            release.set()

    # Connection refused maps to BootloaderEntryError.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = int(sock.getsockname()[1])
    strategy = SlzbOsResetStrategy("127.0.0.1", port=closed_port, api_version=SlzbOsApiVersion.V3, settle_s=0.0)
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="HTTP request"):
            await strategy.enter_bootloader(tx)

    # clear_rx failure maps to BootloaderEntryError.
    class _BrokenClearRx(MemoryTransport):
        async def clear_rx(self) -> None:
            raise TransportError("rx boom")

    with _run_http_server(lambda *_args: (200, b'{"ok":true}')) as srv:
        s = SlzbOsResetStrategy(srv.host, port=srv.port, api_version=SlzbOsApiVersion.V3, settle_s=0.0)
        async with _BrokenClearRx() as tx:
            with pytest.raises(BootloaderEntryError, match="rx boom"):
                await s.enter_bootloader(tx)

    # Constructor validation.
    with pytest.raises(ValueError, match="non-empty"):
        SlzbOsResetStrategy("")
    with pytest.raises(ValueError, match="scheme or path"):
        SlzbOsResetStrategy("http://127.0.0.1")
    with pytest.raises(ValueError, match="1 and 65535"):
        SlzbOsResetStrategy("127.0.0.1", port=70000)
    with pytest.raises(ValueError, match="single-radio"):
        SlzbOsResetStrategy("127.0.0.1", chip_index=1, api_version=SlzbOsApiVersion.V1)
    with pytest.raises(ValueError, match="0\\.\\.2"):
        SlzbOsResetStrategy("127.0.0.1", chip_index=3, api_version=SlzbOsApiVersion.V3)
    with pytest.raises(ValueError, match="password cannot be provided without username"):
        SlzbOsResetStrategy("127.0.0.1", password="secret")
