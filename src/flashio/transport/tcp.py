# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Native stdlib asyncio TCP transport for ``socket://host:port`` and ``tcp://host:port`` bridges."""

from __future__ import annotations

import asyncio
import socket
from collections.abc import Buffer
from types import TracebackType
from typing import Self
from urllib.parse import urlparse

from flashio._validation import require_positive_float
from flashio.errors import TransportError
from flashio.transport.base import ByteTransport, RxBuffer

__all__ = [
    "TcpTransport",
    "unwrap_tcp_transport",
]

_SUPPORTED_SCHEMES = frozenset({"socket", "tcp"})
_CLOSE_TIMEOUT = 1.0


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
    ) -> Self:
        """Construct a :class:`TcpTransport` from a ``socket://host:port`` or ``tcp://host:port`` URI."""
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
        try:
            transport, _ = await asyncio.wait_for(
                loop.create_connection(lambda: protocol, self.host, self.port),
                timeout=self._connect_timeout,
            )
        except TimeoutError as err:
            raise TransportError(f"Timed out connecting to {self.host}:{self.port}") from err
        except OSError as err:
            raise TransportError(f"Failed to connect to {self.host}:{self.port}: {err}") from err

        sock = transport.get_extra_info("socket")
        if sock is not None and hasattr(sock, "setsockopt"):
            try:
                if self._nodelay:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                if self._keepalive:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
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
