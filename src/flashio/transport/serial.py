# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Async UART transport backed by ``pyserial-asyncio-fast`` (lazy-imported for Pyodide safety)."""

from __future__ import annotations

import asyncio
from collections.abc import Buffer
from types import TracebackType
from typing import Any, Self

from flashio.errors import TransportError
from flashio.transport.base import RxBuffer

__all__ = [
    "SerialTransport",
]


class _SerialRxProtocol(asyncio.Protocol):
    def __init__(self, rx: RxBuffer) -> None:
        self._rx = rx

    def data_received(self, data: bytes) -> None:
        self._rx.feed_data(data)

    def connection_lost(self, exc: BaseException | None) -> None:
        self._rx.feed_eof()


class SerialTransport:
    """Async UART :class:`~flashio.transport.base.SerialControl` using ``pyserial-asyncio-fast``.

    ``initial_dtr`` and ``initial_rts`` follow a tri-state policy: ``None`` leaves OS/driver
    defaults untouched (safe for native USB-CDC), while ``True``/``False`` is applied explicitly.
    """

    def __init__(
        self,
        url: str,
        *,
        baudrate: int = 115200,
        initial_dtr: bool | None = None,
        initial_rts: bool | None = None,
    ) -> None:
        self.url = url
        self.baudrate = baudrate
        self._initial_dtr = initial_dtr
        self._initial_rts = initial_rts
        self._rx = RxBuffer()
        self._transport: Any = None

    def _require_open(self) -> Any:
        if self._transport is None:
            raise TransportError("SerialTransport is not open")
        return self._transport

    def _serial_device(self) -> Any:
        transport = self._require_open()
        serial_dev = getattr(transport, "serial", None)
        if serial_dev is None:
            raise TransportError("Underlying transport does not expose a serial device")
        return serial_dev

    async def open(self) -> None:
        try:
            import serial_asyncio_fast
        except ModuleNotFoundError as err:
            raise TransportError(
                "pyserial-asyncio-fast is required for SerialTransport (unavailable on emscripten)"
            ) from err

        loop = asyncio.get_running_loop()
        self._rx = RxBuffer()
        try:
            transport, _ = await serial_asyncio_fast.create_serial_connection(
                loop,
                lambda: _SerialRxProtocol(self._rx),
                self.url,
                baudrate=self.baudrate,
            )
        except OSError as err:
            raise TransportError(f"Failed to open serial port {self.url}: {err}") from err

        self._transport = transport
        if self._initial_dtr is not None or self._initial_rts is not None:
            await self.set_lines(dtr=self._initial_dtr, rts=self._initial_rts)

    async def close(self, *, clear_lines: bool = True) -> None:
        transport = self._transport
        self._transport = None
        self._rx.feed_eof()
        if transport is None:
            return
        if clear_lines:
            serial_dev = getattr(transport, "serial", None)
            if serial_dev is not None:
                try:
                    serial_dev.dtr = False
                    serial_dev.rts = False
                except OSError:
                    pass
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
        serial_dev = self._serial_device()
        self._rx.clear()
        reset_input = getattr(serial_dev, "reset_input_buffer", None)
        if callable(reset_input):
            reset_input()

    async def set_baudrate(self, baudrate: int) -> None:
        if isinstance(baudrate, bool) or baudrate <= 0:
            raise ValueError(f"baudrate must be a positive int, got {baudrate!r}")
        await self.drain()
        serial_dev = self._serial_device()
        serial_dev.baudrate = baudrate
        self.baudrate = baudrate
        await self.clear_rx()

    async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
        serial_dev = self._serial_device()
        if dtr is not None:
            serial_dev.dtr = bool(dtr)
        if rts is not None:
            serial_dev.rts = bool(rts)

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
