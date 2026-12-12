# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Browser / Pyodide WebSerial transport adapter (zero external Python dependencies)."""

from __future__ import annotations

from collections.abc import Awaitable, Buffer, Callable
from types import TracebackType
from typing import Protocol, Self, cast

from flashio._validation import require_positive_int
from flashio.errors import TransportError
from flashio.transport.base import RxBuffer

__all__ = [
    "SerialWebSerialTransport",
    "WebSerialTransport",
]


class _JsBuffer(Protocol):
    def to_bytes(self) -> bytes: ...


class WebSerialTransport:
    """Adapter bridging browser WebSerial JS callbacks to :class:`~flashio.transport.base.ByteTransport`.

    The host JS/Pyodide layer pushes incoming ``ReadableStream`` chunks via :meth:`feed_rx`
    and supplies async callbacks for outbound writes. Use :class:`SerialWebSerialTransport`
    when baudrate and DTR/RTS signal callbacks are available.
    """

    def __init__(
        self,
        *,
        write_cb: Callable[[bytes], Awaitable[None]],
        open_cb: Callable[[], Awaitable[None]] | None = None,
        close_cb: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._write_cb = write_cb
        self._open_cb = open_cb
        self._close_cb = close_cb
        self._rx = RxBuffer()
        self._open = False

    def _require_open(self) -> None:
        if not self._open:
            raise TransportError("WebSerialTransport is not open")

    def feed_rx(self, data: Buffer | _JsBuffer) -> None:
        """Push incoming bytes received from the WebSerial ``ReadableStream``.

        Accepts any Python :class:`~collections.abc.Buffer` as well as a Pyodide
        ``JsBuffer`` (e.g. a JS ``Uint8Array`` exposing ``to_bytes()``).
        """
        if isinstance(data, (bytes, bytearray, memoryview)):
            self._rx.feed_data(data)
            return
        to_bytes = getattr(data, "to_bytes", None)
        if callable(to_bytes):
            self._rx.feed_data(to_bytes())
            return
        self._rx.feed_data(cast(Buffer, data))

    def feed_eof(self) -> None:
        """Signal WebSerial stream EOF / port disconnect."""
        self._rx.feed_eof()

    async def open(self) -> None:
        if self._open:
            raise TransportError("WebSerialTransport is already open")
        self._rx = RxBuffer()
        if self._open_cb is not None:
            try:
                await self._open_cb()
            except TransportError:
                raise
            except Exception as err:
                raise TransportError(f"WebSerial open callback failed: {err}") from err
        self._open = True

    async def close(self, *, clear_lines: bool = True) -> None:
        del clear_lines
        if not self._open:
            self._rx.feed_eof()
            return
        self._open = False
        self._rx.feed_eof()
        if self._close_cb is not None:
            try:
                await self._close_cb()
            except TransportError:
                raise
            except Exception as err:
                raise TransportError(f"WebSerial close callback failed: {err}") from err

    async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
        self._require_open()
        return await self._rx.read(n, timeout=timeout)

    async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        self._require_open()
        return await self._rx.read_exact(n, timeout=timeout)

    async def write(self, data: Buffer) -> None:
        self._require_open()
        try:
            await self._write_cb(bytes(memoryview(data).cast("B")))
        except TransportError:
            raise
        except Exception as err:
            raise TransportError(f"WebSerial write callback failed: {err}") from err

    async def drain(self) -> None:
        self._require_open()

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


class SerialWebSerialTransport(WebSerialTransport):
    """WebSerial transport with :class:`~flashio.transport.base.SerialControl` baudrate and line callbacks."""

    def __init__(
        self,
        *,
        write_cb: Callable[[bytes], Awaitable[None]],
        set_baudrate_cb: Callable[[int], Awaitable[None]],
        set_lines_cb: Callable[[bool | None, bool | None], Awaitable[None]],
        open_cb: Callable[[], Awaitable[None]] | None = None,
        close_cb: Callable[[], Awaitable[None]] | None = None,
        baudrate: int | None = None,
    ) -> None:
        super().__init__(write_cb=write_cb, open_cb=open_cb, close_cb=close_cb)
        self._set_baudrate_cb = set_baudrate_cb
        self._set_lines_cb = set_lines_cb
        self._baudrate: int | None = None if baudrate is None else require_positive_int(baudrate, "baudrate")

    @property
    def baudrate(self) -> int | None:
        return self._baudrate

    async def close(self, *, clear_lines: bool = True) -> None:
        if not self._open:
            self._rx.feed_eof()
            return
        self._open = False
        lines_err: tuple[TransportError, Exception | None] | None = None
        close_err: tuple[TransportError, Exception | None] | None = None
        try:
            if clear_lines:
                try:
                    await self._set_lines_cb(False, False)
                except TransportError as err:
                    lines_err = (err, None)
                except Exception as err:
                    lines_err = (TransportError(f"WebSerial set_lines callback failed: {err}"), err)
        finally:
            self._rx.feed_eof()
            if self._close_cb is not None:
                try:
                    await self._close_cb()
                except TransportError as err:
                    close_err = (err, None)
                except Exception as err:
                    close_err = (TransportError(f"WebSerial close callback failed: {err}"), err)
        if lines_err is not None:
            exc, cause = lines_err
            if cause is not None:
                raise exc from cause
            raise exc
        if close_err is not None:
            exc, cause = close_err
            if cause is not None:
                raise exc from cause
            raise exc

    async def set_baudrate(self, baudrate: int) -> None:
        self._require_open()
        baudrate = require_positive_int(baudrate, "baudrate")
        try:
            await self._set_baudrate_cb(baudrate)
        except TransportError:
            raise
        except Exception as err:
            raise TransportError(f"WebSerial set_baudrate callback failed: {err}") from err
        self._baudrate = baudrate
        self._rx.clear()

    async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
        self._require_open()
        try:
            await self._set_lines_cb(dtr, rts)
        except TransportError:
            raise
        except Exception as err:
            raise TransportError(f"WebSerial set_lines callback failed: {err}") from err
