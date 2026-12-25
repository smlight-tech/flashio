# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Async transport capability protocols and push-in/pull-out RX buffer."""

from __future__ import annotations

import asyncio
from collections.abc import Buffer
from types import TracebackType
from typing import Protocol, Self, runtime_checkable

from flashio._validation import require_positive_int
from flashio.errors import TransportError

__all__ = [
    "DEFAULT_RX_BUFFER_MAX_BYTES",
    "ByteTransport",
    "RxBuffer",
    "SerialControl",
    "Transport",
]

DEFAULT_RX_BUFFER_MAX_BYTES = 1024 * 1024
_COMPACT_THRESHOLD = 4096


class RxBuffer:
    """Bounded push-in / pull-out async byte buffer with O(1) cursor reads and immediate EOF wakeup."""

    def __init__(self, *, max_bytes: int = DEFAULT_RX_BUFFER_MAX_BYTES) -> None:
        self._max_bytes = require_positive_int(max_bytes, "max_bytes")
        self._buf = bytearray()
        self._pos = 0
        self._event = asyncio.Event()
        self._eof = False

    def feed_data(self, data: Buffer) -> None:
        raw = bytes(memoryview(data).cast("B"))
        if not raw:
            return
        if len(raw) >= self._max_bytes:
            self._buf = bytearray(raw[-self._max_bytes :])
            self._pos = 0
        else:
            unread = len(self._buf) - self._pos
            overflow = unread + len(raw) - self._max_bytes
            if overflow > 0:
                self._pos += overflow
            self._buf.extend(raw)
            self._maybe_compact()
        self._event.set()

    def _maybe_compact(self) -> None:
        if self._pos >= len(self._buf):
            self._buf.clear()
            self._pos = 0
        elif self._pos >= _COMPACT_THRESHOLD and self._pos * 2 >= len(self._buf):
            del self._buf[: self._pos]
            self._pos = 0

    def feed_eof(self) -> None:
        self._eof = True
        self._event.set()

    @property
    def is_eof(self) -> bool:
        """Return ``True`` once EOF has been signalled on this buffer."""
        return self._eof

    def clear(self) -> int:
        dropped = len(self._buf) - self._pos
        self._buf.clear()
        self._pos = 0
        if not self._eof:
            self._event.clear()
        return dropped

    def __len__(self) -> int:
        return len(self._buf) - self._pos

    async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
        if n == 0:
            return b""
        async with asyncio.timeout(timeout):
            while self._pos >= len(self._buf) and not self._eof:
                self._event.clear()
                await self._event.wait()

        unread = len(self._buf) - self._pos
        if unread <= 0:
            return b""

        count = unread if n < 0 else min(n, unread)
        end = self._pos + count
        chunk = bytes(self._buf[self._pos : end])
        self._pos = end
        self._maybe_compact()
        if self._pos >= len(self._buf) and not self._eof:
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
        """Read up to ``n`` bytes, or all available bytes when ``n < 0``.

        Returns:
            The received bytes, or ``b""`` on EOF.
        """

    async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        """Read exactly ``n`` bytes.

        Raises:
            TransportError: EOF is reached before ``n`` bytes are received.
        """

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

    @property
    def baudrate(self) -> int | None:
        """Current UART baudrate if known, else ``None``."""

    async def set_baudrate(self, baudrate: int) -> None:
        """Change the UART baudrate."""

    async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
        """Drive the DTR and/or RTS control lines (``None`` leaves a line unchanged)."""


Transport = ByteTransport
