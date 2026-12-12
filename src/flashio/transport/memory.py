# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Deterministic in-memory duplex transport for hardware-free testing."""

from __future__ import annotations

import asyncio
from collections.abc import Buffer, Callable
from types import TracebackType
from typing import Self

from flashio.errors import TransportError
from flashio.transport.base import RxBuffer

__all__ = [
    "MemoryTransport",
]


class MemoryTransport:
    """In-memory full-duplex :class:`~flashio.transport.base.SerialControl` implementation."""

    def __init__(
        self,
        *,
        baudrate: int = 115200,
        dtr: bool = False,
        rts: bool = False,
        on_write: Callable[[bytes], bytes | None] | None = None,
    ) -> None:
        self._rx = RxBuffer()
        self._tx_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._on_write = on_write

        self.tx_history: list[bytes] = []
        self.baudrate = baudrate
        self.baudrate_history: list[int] = []
        self.dtr = dtr
        self.dtr_history: list[bool] = []
        self.rts = rts
        self.rts_history: list[bool] = []
        self.is_open = False
        self.closed = False
        self.drain_count = 0

    def _require_open(self) -> None:
        if self.closed:
            raise TransportError("MemoryTransport is closed")
        if not self.is_open:
            raise TransportError("MemoryTransport is not open")

    def feed_rx(self, data: Buffer) -> None:
        """Enqueue bytes as if received from the remote target."""
        self._rx.feed_data(data)

    def feed_eof(self) -> None:
        """Signal remote EOF to any pending or future readers."""
        self._rx.feed_eof()

    def tx_bytes(self) -> bytes:
        """Return all bytes written to this transport concatenated in order."""
        return b"".join(self.tx_history)

    async def read_tx(self, *, timeout: float | None = None) -> bytes:
        """Pop the next written chunk from the TX queue."""
        async with asyncio.timeout(timeout):
            return await self._tx_queue.get()

    async def open(self) -> None:
        if self.closed:
            raise TransportError("Cannot reopen a closed MemoryTransport")
        self.is_open = True

    async def close(self, *, clear_lines: bool = True) -> None:
        if clear_lines and self.is_open:
            await self.set_lines(dtr=False, rts=False)
        self.is_open = False
        self.closed = True
        self._rx.feed_eof()

    async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
        self._require_open()
        return await self._rx.read(n, timeout=timeout)

    async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        self._require_open()
        return await self._rx.read_exact(n, timeout=timeout)

    async def write(self, data: Buffer) -> None:
        self._require_open()
        raw = bytes(memoryview(data).cast("B"))
        self.tx_history.append(raw)
        self._tx_queue.put_nowait(raw)
        if self._on_write is not None:
            reply = self._on_write(raw)
            if reply:
                self.feed_rx(reply)

    async def drain(self) -> None:
        self._require_open()
        self.drain_count += 1

    async def clear_rx(self) -> None:
        self._require_open()
        self._rx.clear()

    async def set_baudrate(self, baudrate: int) -> None:
        self._require_open()
        if isinstance(baudrate, bool) or baudrate <= 0:
            raise ValueError(f"baudrate must be a positive int, got {baudrate!r}")
        self.baudrate = baudrate
        self.baudrate_history.append(baudrate)
        await self.clear_rx()

    async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
        self._require_open()
        if dtr is not None:
            self.dtr = bool(dtr)
            self.dtr_history.append(self.dtr)
        if rts is not None:
            self.rts = bool(rts)
            self.rts_history.append(self.rts)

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
