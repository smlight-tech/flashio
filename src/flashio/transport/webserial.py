# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Browser / Pyodide WebSerial transport adapter (zero external Python dependencies)."""

from __future__ import annotations

from collections.abc import Awaitable, Buffer, Callable
from types import TracebackType
from typing import Self

from flashio.errors import TransportError
from flashio.transport.base import RxBuffer

__all__ = [
    "WebSerialTransport",
]


class WebSerialTransport:
    """Adapter bridging browser WebSerial JS callbacks to :class:`~flashio.transport.base.SerialControl`.

    The host JS/Pyodide layer pushes incoming ``ReadableStream`` chunks via :meth:`feed_rx`
    and supplies async callbacks for outbound writes and optional baudrate/signal control.
    """

    def __init__(
        self,
        *,
        write_cb: Callable[[bytes], Awaitable[None]],
        open_cb: Callable[[], Awaitable[None]] | None = None,
        close_cb: Callable[[], Awaitable[None]] | None = None,
        set_baudrate_cb: Callable[[int], Awaitable[None]] | None = None,
        set_lines_cb: Callable[[bool | None, bool | None], Awaitable[None]] | None = None,
    ) -> None:
        self._write_cb = write_cb
        self._open_cb = open_cb
        self._close_cb = close_cb
        self._set_baudrate_cb = set_baudrate_cb
        self._set_lines_cb = set_lines_cb
        self._rx = RxBuffer()
        self._open = False

    def _require_open(self) -> None:
        if not self._open:
            raise TransportError("WebSerialTransport is not open")

    def feed_rx(self, data: Buffer) -> None:
        """Push incoming bytes received from the WebSerial ``ReadableStream``."""
        self._rx.feed_data(data)

    def feed_eof(self) -> None:
        """Signal WebSerial stream EOF / port disconnect."""
        self._rx.feed_eof()

    async def open(self) -> None:
        self._rx = RxBuffer()
        if self._open_cb is not None:
            await self._open_cb()
        self._open = True

    async def close(self, *, clear_lines: bool = True) -> None:
        if clear_lines and self._open and self._set_lines_cb is not None:
            await self._set_lines_cb(False, False)
        self._open = False
        self._rx.feed_eof()
        if self._close_cb is not None:
            await self._close_cb()

    async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
        self._require_open()
        return await self._rx.read(n, timeout=timeout)

    async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        self._require_open()
        return await self._rx.read_exact(n, timeout=timeout)

    async def write(self, data: Buffer) -> None:
        self._require_open()
        await self._write_cb(bytes(memoryview(data).cast("B")))

    async def drain(self) -> None:
        self._require_open()

    async def clear_rx(self) -> None:
        self._require_open()
        self._rx.clear()

    async def set_baudrate(self, baudrate: int) -> None:
        self._require_open()
        if isinstance(baudrate, bool) or baudrate <= 0:
            raise ValueError(f"baudrate must be a positive int, got {baudrate!r}")
        if self._set_baudrate_cb is None:
            raise TransportError("WebSerialTransport was not configured with a baudrate callback")
        await self._set_baudrate_cb(baudrate)

    async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
        self._require_open()
        if self._set_lines_cb is None:
            raise TransportError("WebSerialTransport was not configured with a line-control callback")
        await self._set_lines_cb(dtr, rts)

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
