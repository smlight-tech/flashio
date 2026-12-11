# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Native stdlib asyncio TCP transport for ``socket://host:port`` bridges."""

from __future__ import annotations

import asyncio
import socket
from collections.abc import Buffer
from types import TracebackType
from typing import Self

from flashio.errors import TransportError
from flashio.transport.base import RxBuffer

__all__ = [
    "TcpTransport",
]


class _RxProtocol(asyncio.Protocol):
    def __init__(self, rx: RxBuffer) -> None:
        self._rx = rx

    def data_received(self, data: bytes) -> None:
        self._rx.feed_data(data)

    def eof_received(self) -> bool:
        self._rx.feed_eof()
        return False

    def connection_lost(self, exc: BaseException | None) -> None:
        self._rx.feed_eof()


class TcpTransport:
    """Async TCP :class:`~flashio.transport.base.ByteTransport` using stdlib ``asyncio``."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        nodelay: bool = True,
        keepalive: bool = True,
        connect_timeout: float = 5.0,
    ) -> None:
        self.host = host
        self.port = port
        self._nodelay = nodelay
        self._keepalive = keepalive
        self._connect_timeout = connect_timeout
        self._rx = RxBuffer()
        self._transport: asyncio.Transport | None = None

    def _require_open(self) -> asyncio.Transport:
        if self._transport is None or self._transport.is_closing():
            raise TransportError("TcpTransport is not open")
        return self._transport

    async def open(self) -> None:
        loop = asyncio.get_running_loop()
        self._rx = RxBuffer()
        try:
            async with asyncio.timeout(self._connect_timeout):
                transport, _ = await loop.create_connection(
                    lambda: _RxProtocol(self._rx),
                    self.host,
                    self.port,
                )
        except OSError as err:
            raise TransportError(f"Failed to connect to {self.host}:{self.port}: {err}") from err

        sock = transport.get_extra_info("socket")
        if isinstance(sock, socket.socket):
            if self._nodelay:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if self._keepalive:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)

        self._transport = transport

    async def close(self, *, clear_lines: bool = True) -> None:
        del clear_lines
        transport = self._transport
        self._transport = None
        self._rx.feed_eof()
        if transport is not None:
            transport.close()

    async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
        self._require_open()
        return await self._rx.read(n, timeout=timeout)

    async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        self._require_open()
        return await self._rx.read_exact(n, timeout=timeout)

    async def write(self, data: Buffer) -> None:
        transport = self._require_open()
        transport.write(bytes(memoryview(data).cast("B")))

    async def drain(self) -> None:
        transport = self._require_open()
        while transport.get_write_buffer_size() > 0:
            await asyncio.sleep(0.005)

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
