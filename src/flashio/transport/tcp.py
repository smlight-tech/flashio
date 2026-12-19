# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Native stdlib asyncio TCP transport for ``socket://host:port`` and ``tcp://host:port`` bridges."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import sys
from collections.abc import Buffer
from types import TracebackType
from typing import Any, Self
from urllib.parse import urlparse

from flashio._validation import require_non_negative_float, require_positive_float, require_positive_int
from flashio.errors import TransportError
from flashio.transport.base import ByteTransport, RxBuffer

__all__ = [
    "TcpTransport",
    "unwrap_tcp_transport",
]

_SUPPORTED_SCHEMES = frozenset({"socket", "tcp"})
_CLOSE_TIMEOUT = 1.0
_DEFAULT_CONNECT_RETRIES = 3
_DEFAULT_RETRY_DELAY_S = 0.08
_KEEPALIVE_IDLE_S = 10
_KEEPALIVE_INTERVAL_S = 3
_KEEPALIVE_COUNT = 3


def _configure_keepalive_timers(sock: Any) -> None:
    """Apply platform-specific TCP keepalive timers on a best-effort basis."""
    if sys.platform == "win32":
        sio = getattr(socket, "SIO_KEEPALIVE_VALS", None)
        ioctl = getattr(sock, "ioctl", None)
        if sio is not None and callable(ioctl):
            with contextlib.suppress(OSError):
                ioctl(sio, (1, _KEEPALIVE_IDLE_S * 1000, _KEEPALIVE_INTERVAL_S * 1000))
    else:
        idle_opt = getattr(socket, "TCP_KEEPIDLE", None)
        if idle_opt is None:
            idle_opt = getattr(socket, "TCP_KEEPALIVE", None)
        if idle_opt is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, idle_opt, _KEEPALIVE_IDLE_S)
        intvl_opt = getattr(socket, "TCP_KEEPINTVL", None)
        if intvl_opt is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, intvl_opt, _KEEPALIVE_INTERVAL_S)
        cnt_opt = getattr(socket, "TCP_KEEPCNT", None)
        if cnt_opt is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, cnt_opt, _KEEPALIVE_COUNT)


class _TcpProtocol(asyncio.Protocol):
    def __init__(self, rx: RxBuffer) -> None:
        self._rx = rx
        self.can_write = asyncio.Event()
        self.can_write.set()
        self.closed = asyncio.Event()
        self.connection_error: BaseException | None = None

    def data_received(self, data: bytes) -> None:
        self._rx.feed_data(data)

    def eof_received(self) -> bool:
        self._rx.feed_eof()
        return False

    def connection_lost(self, exc: BaseException | None) -> None:
        self.connection_error = exc
        self._rx.feed_eof()
        self.closed.set()
        self.can_write.set()

    def pause_writing(self) -> None:
        self.can_write.clear()

    def resume_writing(self) -> None:
        self.can_write.set()


class TcpTransport:
    """Async TCP :class:`~flashio.transport.base.ByteTransport` using ``loop.create_connection()``."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        connect_timeout: float = 5.0,
        nodelay: bool = True,
        keepalive: bool = True,
        connect_retries: int = _DEFAULT_CONNECT_RETRIES,
        retry_delay: float = _DEFAULT_RETRY_DELAY_S,
    ) -> None:
        if not host:
            raise ValueError("host must be non-empty")
        if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
            raise ValueError(f"port must be an integer in 1..65535, got {port!r}")
        self.host = host
        self.port = port
        self._connect_timeout = require_positive_float(connect_timeout, "connect_timeout")
        self._nodelay = nodelay
        self._keepalive = keepalive
        self._connect_retries = require_positive_int(connect_retries, "connect_retries")
        self._retry_delay = require_non_negative_float(retry_delay, "retry_delay")
        self._rx = RxBuffer()
        self._transport: asyncio.Transport | None = None
        self._protocol: _TcpProtocol | None = None

    @classmethod
    def from_uri(
        cls,
        uri: str,
        *,
        connect_timeout: float = 5.0,
        nodelay: bool = True,
        keepalive: bool = True,
        connect_retries: int = _DEFAULT_CONNECT_RETRIES,
        retry_delay: float = _DEFAULT_RETRY_DELAY_S,
    ) -> Self:
        """Construct a :class:`TcpTransport` from a ``socket://host:port`` or ``tcp://host:port`` URI."""
        if not isinstance(uri, str) or uri != uri.strip():
            raise ValueError(f"TCP URI must not contain leading or trailing whitespace: {uri!r}")
        parsed = urlparse(uri)
        if parsed.scheme not in _SUPPORTED_SCHEMES:
            raise ValueError(f"Unsupported TCP URI scheme {parsed.scheme!r} (expected 'socket://' or 'tcp://')")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError(f"Unexpected userinfo in TCP URI: {uri!r}")
        if parsed.path not in ("", "/") or parsed.params or parsed.query or parsed.fragment:
            raise ValueError(f"Unexpected path/params/query/fragment in TCP URI: {uri!r}")
        if not parsed.hostname:
            raise ValueError(f"Missing host in TCP URI: {uri!r}")
        try:
            port = parsed.port
        except ValueError as err:
            raise ValueError(f"Invalid port in TCP URI {uri!r}: {err}") from err
        if port is None:
            raise ValueError(f"Missing port in TCP URI: {uri!r}")
        return cls(
            parsed.hostname,
            port,
            connect_timeout=connect_timeout,
            nodelay=nodelay,
            keepalive=keepalive,
            connect_retries=connect_retries,
            retry_delay=retry_delay,
        )

    def _require_open(self) -> tuple[asyncio.Transport, _TcpProtocol]:
        transport = self._transport
        protocol = self._protocol
        if transport is None or protocol is None:
            raise TransportError("TcpTransport is not open")
        return transport, protocol

    def _require_writable(self) -> tuple[asyncio.Transport, _TcpProtocol]:
        transport, protocol = self._require_open()
        if transport.is_closing() or protocol.closed.is_set():
            err = protocol.connection_error
            if err is not None:
                raise TransportError(f"TCP connection closed on {self.host}:{self.port}: {err}") from err
            raise TransportError(f"TCP connection closed on {self.host}:{self.port}")
        return transport, protocol

    async def open(self) -> None:
        if self._transport is not None and not self._transport.is_closing():
            raise TransportError("TcpTransport is already open")

        loop = asyncio.get_running_loop()
        rx = RxBuffer()
        protocol = _TcpProtocol(rx)
        deadline = loop.time() + self._connect_timeout
        transport: asyncio.Transport | None = None

        for attempt in range(self._connect_retries):
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TransportError(f"Timed out connecting to {self.host}:{self.port}")
            try:
                transport, _ = await asyncio.wait_for(
                    loop.create_connection(lambda: protocol, self.host, self.port),
                    timeout=remaining,
                )
                break
            except TimeoutError as err:
                raise TransportError(f"Timed out connecting to {self.host}:{self.port}") from err
            except ConnectionRefusedError as err:
                if attempt + 1 >= self._connect_retries:
                    raise TransportError(f"Failed to connect to {self.host}:{self.port}: {err}") from err
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TransportError(f"Failed to connect to {self.host}:{self.port}: {err}") from err
                sleep_s = min(self._retry_delay, remaining)
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
            except OSError as err:
                raise TransportError(f"Failed to connect to {self.host}:{self.port}: {err}") from err

        assert transport is not None
        sock = transport.get_extra_info("socket")
        if sock is not None and hasattr(sock, "setsockopt"):
            try:
                if self._nodelay:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                if self._keepalive:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    _configure_keepalive_timers(sock)
            except OSError as err:
                transport.close()
                raise TransportError(f"Failed to configure TCP socket on {self.host}:{self.port}: {err}") from err

        self._rx = rx
        self._transport = transport
        self._protocol = protocol

    @property
    def is_connected(self) -> bool:
        """Return ``True`` while the underlying TCP socket is open and has not hit EOF."""
        return (
            self._transport is not None
            and not self._transport.is_closing()
            and self._protocol is not None
            and not self._protocol.closed.is_set()
            and not self._rx.is_eof
        )

    async def reconnect(self) -> None:
        """Close any existing TCP socket and establish a fresh connection to ``host:port``."""
        await self.close()
        await self.open()

    async def close(self, *, clear_lines: bool = True) -> None:
        del clear_lines
        transport = self._transport
        protocol = self._protocol
        self._transport = None
        self._protocol = None
        self._rx.feed_eof()

        if transport is not None:
            sock = transport.get_extra_info("socket")
            if sock is not None and hasattr(sock, "shutdown"):
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
            transport.close()
            if protocol is not None and not protocol.closed.is_set():
                try:
                    async with asyncio.timeout(_CLOSE_TIMEOUT):
                        await protocol.closed.wait()
                except TimeoutError:
                    transport.abort()

    async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
        self._require_open()
        return await self._rx.read(n, timeout=timeout)

    async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        _, protocol = self._require_open()
        try:
            return await self._rx.read_exact(n, timeout=timeout)
        except TransportError as err:
            if protocol.connection_error is not None:
                raise TransportError(f"{err} ({protocol.connection_error})") from protocol.connection_error
            raise

    async def write(self, data: Buffer) -> None:
        _, protocol = self._require_writable()
        await protocol.can_write.wait()
        transport, _ = self._require_writable()
        try:
            transport.write(bytes(memoryview(data).cast("B")))
        except OSError as err:
            raise TransportError(f"TCP write failed on {self.host}:{self.port}: {err}") from err

    async def drain(self) -> None:
        _, protocol = self._require_writable()
        await protocol.can_write.wait()
        self._require_writable()

    async def clear_rx(self) -> None:
        self._require_open()
        self._rx.clear()

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()


def unwrap_tcp_transport(transport: ByteTransport) -> TcpTransport | None:
    """Return the underlying :class:`TcpTransport` if *transport* is one or wraps one via ``.inner``."""
    seen: set[int] = set()
    cur: object = transport
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, TcpTransport):
            return cur
        cur = getattr(cur, "inner", None)
    return None
