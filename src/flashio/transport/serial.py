# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Async UART transport backed by ``pyserial-asyncio-fast`` (lazy-imported for Pyodide safety)."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import re
import sys
import time
from collections.abc import Buffer, Iterator
from contextlib import contextmanager
from types import TracebackType
from typing import Any, Self

from flashio._validation import require_non_negative_float, require_positive_int
from flashio.errors import TransportError
from flashio.transport.base import RxBuffer

__all__ = [
    "SerialTransport",
    "high_resolution_timer",
]

_LOGGER = logging.getLogger("flashio.transport.serial")

_CLOSE_TIMEOUT = 1.0
_FLUSH_TIMEOUT = 5.0
_DEFAULT_RELEASE_PULSE_S = 0.1
_WIN_HIGH_COM_RE = re.compile(r"^COM([1-9]\d+)$", re.IGNORECASE)


def _normalize_serial_url(url: str) -> str:
    """Prefix Windows COM10+ names with ``\\\\.\\`` so CreateFileW opens them reliably."""
    if sys.platform == "win32" and _WIN_HIGH_COM_RE.match(url):
        return f"\\\\.\\{url.upper()}"
    return url


@contextmanager
def high_resolution_timer(period_ms: int = 1) -> Iterator[None]:
    """Request high-resolution OS timer ticks on Windows (no-op on other platforms)."""
    require_positive_int(period_ms, "period_ms")
    if sys.platform == "win32":
        import ctypes

        windll: Any = getattr(ctypes, "windll", None)
        mm: Any = getattr(windll, "winmm", None) if windll is not None else None
        started = False
        if mm is not None:
            with contextlib.suppress(OSError):
                started = mm.timeBeginPeriod(period_ms) == 0
        try:
            yield
        finally:
            if started and mm is not None:
                with contextlib.suppress(OSError):
                    mm.timeEndPeriod(period_ms)
    else:
        yield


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
        if url != url.strip():
            raise TransportError(f"Serial transport URL must not contain leading or trailing whitespace: {url!r}")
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
        self._timer_stack: contextlib.ExitStack | None = None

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

    def _open_serial_instance(self) -> Any:
        try:
            import serial
        except ModuleNotFoundError as err:
            raise TransportError("pyserial is required for SerialTransport (unavailable on emscripten)") from err

        target_url = _normalize_serial_url(self.url)
        if "://" in target_url:
            serial_dev = serial.serial_for_url(
                target_url,
                baudrate=self.baudrate,
                rtscts=self.rtscts,
                xonxoff=self.xonxoff,
                do_not_open=True,
            )
        else:
            serial_dev = serial.Serial()
            serial_dev.port = target_url
            serial_dev.baudrate = self.baudrate
            serial_dev.rtscts = self.rtscts
            serial_dev.xonxoff = self.xonxoff
            serial_dev.timeout = 0

        if sys.platform == "win32":
            # Apply DTR/RTS before open() so Windows CP2102 (silabser.sys) never glitches reset lines.
            if self._initial_dtr is not None:
                serial_dev.dtr = bool(self._initial_dtr)
            if self._initial_rts is not None:
                serial_dev.rts = bool(self._initial_rts)
            serial_dev.open()
        else:
            # On POSIX, open() raises both lines in the kernel; pyserial's pre-open
            # _reconfigure_port() applies DTR before RTS, which transits through
            # (DTR=0, RTS=1) and resets NPN auto-reset circuits. Open first, then
            # apply RTS before DTR.
            serial_dev.open()
            try:
                if self._initial_rts is not None:
                    try:
                        serial_dev.rts = bool(self._initial_rts)
                    except OSError as err:
                        if err.errno not in (errno.EINVAL, errno.ENOTTY):
                            raise
                if self._initial_dtr is not None:
                    try:
                        serial_dev.dtr = bool(self._initial_dtr)
                    except OSError as err:
                        if err.errno not in (errno.EINVAL, errno.ENOTTY):
                            raise
            except BaseException:
                serial_dev.close()
                raise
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
            serial_instance = await loop.run_in_executor(None, self._open_serial_instance)
        except OSError as err:
            raise TransportError(f"Failed to open serial port {self.url}: {err}") from err

        try:
            transport, _ = await serial_asyncio_fast.connection_for_serial(
                loop,
                lambda: protocol,
                serial_instance,
            )
        except OSError as err:
            with contextlib.suppress(OSError):
                serial_instance.close()
            raise TransportError(f"Failed to attach serial transport {self.url}: {err}") from err
        except BaseException:
            with contextlib.suppress(OSError):
                serial_instance.close()
            raise

        old_timer_stack = self._timer_stack
        self._timer_stack = None
        if old_timer_stack is not None:
            old_timer_stack.close()

        self._rx = rx
        self._transport = transport
        self._protocol = protocol
        stack = contextlib.ExitStack()
        stack.enter_context(high_resolution_timer(1))
        self._timer_stack = stack

    async def close(self, *, clear_lines: bool = True) -> None:
        transport = self._transport
        protocol = self._protocol
        timer_stack = self._timer_stack
        self._transport = None
        self._protocol = None
        self._timer_stack = None
        self._rx.feed_eof()

        clear_error: OSError | None = None
        try:
            if transport is None:
                return
            if clear_lines:
                serial_dev = getattr(transport, "serial", None)
                if serial_dev is not None:
                    if not self.rtscts:
                        try:
                            serial_dev.rts = False
                        except OSError as err:
                            if err.errno not in (errno.EINVAL, errno.ENOTTY):
                                clear_error = err
                    try:
                        serial_dev.dtr = False
                    except OSError as err:
                        if err.errno not in (errno.EINVAL, errno.ENOTTY) and clear_error is None:
                            clear_error = err
            transport.close()
            if protocol is not None and not protocol.closed.is_set():
                try:
                    async with asyncio.timeout(_CLOSE_TIMEOUT):
                        await protocol.closed.wait()
                except TimeoutError:
                    transport.abort()
        finally:
            if timer_stack is not None:
                timer_stack.close()

        if clear_error is not None:
            raise TransportError(
                f"Failed to clear serial control lines while closing {self.url}: {clear_error}"
            ) from clear_error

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

    async def release_pulse(self, duration_s: float = _DEFAULT_RELEASE_PULSE_S) -> None:
        """Release DTR/RTS and pulse each line so targets exit ROM bootloader cleanly on Windows."""
        pulse_s = require_non_negative_float(duration_s, "duration_s")
        if self._transport is not None and not self._transport.is_closing():
            lines_released = False
            try:
                await self.set_lines(dtr=False, rts=False)
                await self.set_lines(dtr=True)
                if pulse_s > 0:
                    await asyncio.sleep(pulse_s)
                await self.set_lines(dtr=False)
                if pulse_s > 0:
                    await asyncio.sleep(pulse_s)
                await self.set_lines(rts=True)
                if pulse_s > 0:
                    await asyncio.sleep(pulse_s)
                await self.set_lines(rts=False)
                lines_released = True
            finally:
                if not lines_released:
                    with contextlib.suppress(TransportError, OSError):
                        await self.set_lines(dtr=False, rts=False)
            return

        await asyncio.to_thread(self._release_pulse_closed, pulse_s)

    def _release_pulse_closed(self, pulse_s: float) -> None:
        try:
            import serial
        except ModuleNotFoundError as err:
            raise TransportError("pyserial is required for SerialTransport.release_pulse()") from err

        try:
            line = serial.Serial()
            line.port = _normalize_serial_url(self.url)
            line.dtr = False
            line.rts = False
            line.open()
            try:
                line.dtr = True
                if pulse_s > 0:
                    time.sleep(pulse_s)
                line.dtr = False
                if pulse_s > 0:
                    time.sleep(pulse_s)
                line.rts = True
                if pulse_s > 0:
                    time.sleep(pulse_s)
                line.rts = False
            finally:
                line.close()
        except OSError as err:
            raise TransportError(f"Serial release pulse failed on {self.url}: {err}") from err

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is not None:
            try:
                await self.close()
            except TransportError as close_err:
                _LOGGER.debug(
                    "Ignoring close error on %s while propagating %s: %s",
                    self.url,
                    exc_type.__name__,
                    close_err,
                )
            return
        await self.close()
