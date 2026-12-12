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

_CLOSE_TIMEOUT = 1.0
_FLUSH_TIMEOUT = 5.0


class _SerialRxProtocol(asyncio.Protocol):
    def __init__(self, rx: RxBuffer) -> None:
        self._rx = rx
        self.can_write = asyncio.Event()
        self.can_write.set()
        self.closed = asyncio.Event()
        self.connection_error: BaseException | None = None

    def data_received(self, data: bytes) -> None:
        self._rx.feed_data(data)

    def connection_lost(self, exc: BaseException | None) -> None:
        self.connection_error = exc
        self._rx.feed_eof()
        self.closed.set()
        self.can_write.set()

    def pause_writing(self) -> None:
        self.can_write.clear()

    def resume_writing(self) -> None:
        self.can_write.set()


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
        rtscts: bool = False,
        xonxoff: bool = False,
        initial_dtr: bool | None = None,
        initial_rts: bool | None = None,
    ) -> None:
        if not isinstance(url, str) or not url:
            raise ValueError("url must be a non-empty string")
        if isinstance(baudrate, bool) or not isinstance(baudrate, int) or baudrate <= 0:
            raise ValueError(f"baudrate must be a positive int, got {baudrate!r}")
        self.url = url
        self.baudrate = baudrate
        self.rtscts = rtscts
        self.xonxoff = xonxoff
        self._initial_dtr = initial_dtr
        self._initial_rts = initial_rts
        self._rx = RxBuffer()
        self._transport: Any = None
        self._protocol: _SerialRxProtocol | None = None

    def _require_open(self) -> tuple[Any, _SerialRxProtocol]:
        transport = self._transport
        protocol = self._protocol
        if transport is None or protocol is None:
            raise TransportError("SerialTransport is not open")
        return transport, protocol

    def _require_writable(self) -> tuple[Any, _SerialRxProtocol]:
        transport, protocol = self._require_open()
        if transport.is_closing() or protocol.closed.is_set():
            err = protocol.connection_error
            if err is not None:
                raise TransportError(f"Serial connection closed on {self.url}: {err}") from err
            raise TransportError(f"Serial connection closed on {self.url}")
        return transport, protocol

    def _serial_device(self) -> Any:
        transport, _ = self._require_open()
        serial_dev = getattr(transport, "serial", None)
        if serial_dev is None:
            raise TransportError("Underlying transport does not expose a serial device")
        return serial_dev

    async def open(self) -> None:
        if self._transport is not None and not self._transport.is_closing():
            raise TransportError("SerialTransport is already open")

        try:
            import serial_asyncio_fast
        except ModuleNotFoundError as err:
            raise TransportError(
                "pyserial-asyncio-fast is required for SerialTransport (unavailable on emscripten)"
            ) from err

        loop = asyncio.get_running_loop()
        rx = RxBuffer()
        protocol = _SerialRxProtocol(rx)
        try:
            transport, _ = await serial_asyncio_fast.create_serial_connection(
                loop,
                lambda: protocol,
                self.url,
                baudrate=self.baudrate,
                rtscts=self.rtscts,
                xonxoff=self.xonxoff,
            )
        except OSError as err:
            raise TransportError(f"Failed to open serial port {self.url}: {err}") from err

        self._rx = rx
        self._transport = transport
        self._protocol = protocol
        if self._initial_dtr is not None or self._initial_rts is not None:
            try:
                await self.set_lines(dtr=self._initial_dtr, rts=self._initial_rts)
            except Exception:
                await self.close(clear_lines=False)
                raise

    async def close(self, *, clear_lines: bool = True) -> None:
        transport = self._transport
        protocol = self._protocol
        self._transport = None
        self._protocol = None
        self._rx.feed_eof()

        if transport is None:
            return
        if clear_lines:
            serial_dev = getattr(transport, "serial", None)
            if serial_dev is not None:
                try:
                    serial_dev.dtr = False
                    if not self.rtscts:
                        serial_dev.rts = False
                except OSError:
                    pass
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
            raise TransportError(f"Serial write failed on {self.url}: {err}") from err

    async def drain(self) -> None:
        _, protocol = self._require_writable()
        await protocol.can_write.wait()
        self._require_writable()

    async def clear_rx(self) -> None:
        serial_dev = self._serial_device()
        self._rx.clear()
        reset_input = getattr(serial_dev, "reset_input_buffer", None)
        if callable(reset_input):
            try:
                reset_input()
            except OSError as err:
                raise TransportError(f"Failed to clear serial RX buffer on {self.url}: {err}") from err

    async def set_baudrate(self, baudrate: int) -> None:
        if isinstance(baudrate, bool) or not isinstance(baudrate, int) or baudrate <= 0:
            raise ValueError(f"baudrate must be a positive int, got {baudrate!r}")
        await self.drain()
        transport, _ = self._require_writable()
        get_buf_size = getattr(transport, "get_write_buffer_size", None)
        if callable(get_buf_size):
            try:
                async with asyncio.timeout(_FLUSH_TIMEOUT):
                    while get_buf_size() > 0:
                        self._require_writable()
                        await asyncio.sleep(0.005)
            except TimeoutError as err:
                raise TransportError(f"Timed out flushing TX buffer before baudrate change on {self.url}") from err
        serial_dev = self._serial_device()
        flush = getattr(serial_dev, "flush", None)
        if callable(flush):
            try:
                async with asyncio.timeout(_FLUSH_TIMEOUT):
                    await asyncio.to_thread(flush)
            except TimeoutError as err:
                raise TransportError(f"Timed out draining serial TX buffer on {self.url}") from err
            except OSError as err:
                raise TransportError(f"Failed to flush serial TX buffer on {self.url}: {err}") from err
        try:
            serial_dev.baudrate = baudrate
        except OSError as err:
            raise TransportError(f"Failed to set baudrate {baudrate} on {self.url}: {err}") from err
        self.baudrate = baudrate
        await self.clear_rx()

    async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
        serial_dev = self._serial_device()
        try:
            if dtr is not None:
                serial_dev.dtr = bool(dtr)
            if rts is not None:
                serial_dev.rts = bool(rts)
        except OSError as err:
            raise TransportError(f"Failed to set serial control lines on {self.url}: {err}") from err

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
