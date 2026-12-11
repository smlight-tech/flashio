# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Async transport capability protocols and push-in/pull-out RX buffer."""

from __future__ import annotations

import asyncio
from collections.abc import Buffer
from types import TracebackType
from typing import Protocol, Self, runtime_checkable

from flashio.errors import TransportError

__all__ = [
    "ByteTransport",
    "RxBuffer",
    "SerialControl",
    "Transport",
]


class RxBuffer:
    """Push-in / pull-out async byte buffer with race-free ``clear()`` and immediate EOF wakeup."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._event = asyncio.Event()
        self._eof = False

    def feed_data(self, data: Buffer) -> None:
        raw = bytes(memoryview(data).cast("B"))
        if raw:
            self._buf.extend(raw)
            self._event.set()

    def feed_eof(self) -> None:
        self._eof = True
        self._event.set()

    def clear(self) -> int:
        dropped = len(self._buf)
        self._buf.clear()
        if not self._eof:
            self._event.clear()
        return dropped

    def __len__(self) -> int:
        return len(self._buf)

    async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
        if n == 0:
            return b""
        async with asyncio.timeout(timeout):
            while not self._buf and not self._eof:
                self._event.clear()
                await self._event.wait()

        if not self._buf:
            return b""

        count = len(self._buf) if n < 0 else min(n, len(self._buf))
        chunk = bytes(self._buf[:count])
        del self._buf[:count]
        if not self._buf and not self._eof:
            self._event.clear()
        return chunk

    async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        if n == 0:
            return b""

        out = bytearray()
        async with asyncio.timeout(timeout):
            while len(out) < n:
                chunk = await self.read(n - len(out))
                if not chunk:
                    raise TransportError(f"Unexpected EOF: expected {n} bytes, got {len(out)}")
                out.extend(chunk)
        return bytes(out)


@runtime_checkable
class ByteTransport(Protocol):
    """Async byte-stream transport implemented by Serial, TCP, WebSerial, and Memory transports."""

    async def open(self) -> None:
        """Open the underlying transport connection."""

    async def close(self, *, clear_lines: bool = True) -> None:
        """Close the transport connection cleanly."""

    async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
        """Read up to ``n`` bytes (or any available chunk when ``n < 0``). Returns ``b""`` on EOF."""

    async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        """Read exactly ``n`` bytes, raising :class:`~flashio.errors.TransportError` on EOF."""

    async def write(self, data: Buffer) -> None:
        """Write ``data`` to the transport."""

    async def drain(self) -> None:
        """Wait until buffered outbound bytes have been flushed."""

    async def clear_rx(self) -> None:
        """Discard any stale unread bytes in the receive buffer."""

    async def __aenter__(self) -> Self: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...


@runtime_checkable
class SerialControl(ByteTransport, Protocol):
    """Optional serial line-control capability for UART and WebSerial transports."""

    async def set_baudrate(self, baudrate: int) -> None:
        """Change the UART baudrate."""

    async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
        """Drive the DTR and/or RTS control lines (``None`` leaves a line unchanged)."""


Transport = ByteTransport
