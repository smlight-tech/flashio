# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Composable TX/RX wire-tap decorator for any :class:`~flashio.transport.base.ByteTransport`."""

from __future__ import annotations

from collections.abc import Buffer, Callable
from types import TracebackType
from typing import Self, overload

from flashio.transport.base import ByteTransport, SerialControl

__all__ = [
    "SerialWireTapTransport",
    "WireTapTransport",
    "wire_tap",
]


class WireTapTransport:
    """Wrap any :class:`ByteTransport` to observe TX and RX byte chunks without altering framing."""

    def __init__(
        self,
        inner: ByteTransport,
        *,
        on_tx: Callable[[bytes], None] | None = None,
        on_rx: Callable[[bytes], None] | None = None,
    ) -> None:
        self.inner = inner
        self._on_tx = on_tx
        self._on_rx = on_rx

    async def open(self) -> None:
        await self.inner.open()

    async def close(self, *, clear_lines: bool = True) -> None:
        await self.inner.close(clear_lines=clear_lines)

    async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
        chunk = await self.inner.read(n, timeout=timeout)
        if chunk and self._on_rx is not None:
            self._on_rx(chunk)
        return chunk

    async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        chunk = await self.inner.read_exact(n, timeout=timeout)
        if chunk and self._on_rx is not None:
            self._on_rx(chunk)
        return chunk

    async def write(self, data: Buffer) -> None:
        raw = bytes(memoryview(data).cast("B"))
        await self.inner.write(raw)
        if raw and self._on_tx is not None:
            self._on_tx(raw)

    async def drain(self) -> None:
        await self.inner.drain()

    async def clear_rx(self) -> None:
        await self.inner.clear_rx()

    @property
    def is_connected(self) -> bool:
        """Delegate connection-liveness checks to the wrapped transport when supported."""
        return bool(getattr(self.inner, "is_connected", True))

    async def reconnect(self) -> None:
        """Delegate ``reconnect()`` to the wrapped transport when supported, else close and reopen."""
        inner_reconnect = getattr(self.inner, "reconnect", None)
        if callable(inner_reconnect):
            await inner_reconnect()
            return
        await self.close()
        await self.open()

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


class SerialWireTapTransport(WireTapTransport):
    """Wrap a :class:`SerialControl` transport to observe TX/RX bytes while preserving serial control."""

    def __init__(
        self,
        inner: SerialControl,
        *,
        on_tx: Callable[[bytes], None] | None = None,
        on_rx: Callable[[bytes], None] | None = None,
    ) -> None:
        if not isinstance(inner, SerialControl):
            raise TypeError("SerialWireTapTransport requires a SerialControl-capable transport")
        super().__init__(inner, on_tx=on_tx, on_rx=on_rx)
        self._serial_inner: SerialControl = inner

    @property
    def baudrate(self) -> int | None:
        return self._serial_inner.baudrate

    async def set_baudrate(self, baudrate: int) -> None:
        await self._serial_inner.set_baudrate(baudrate)

    async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
        await self._serial_inner.set_lines(dtr=dtr, rts=rts)


@overload
def wire_tap(
    inner: SerialControl,
    *,
    on_tx: Callable[[bytes], None] | None = None,
    on_rx: Callable[[bytes], None] | None = None,
) -> SerialWireTapTransport: ...


@overload
def wire_tap(
    inner: ByteTransport,
    *,
    on_tx: Callable[[bytes], None] | None = None,
    on_rx: Callable[[bytes], None] | None = None,
) -> WireTapTransport: ...


def wire_tap(
    inner: ByteTransport,
    *,
    on_tx: Callable[[bytes], None] | None = None,
    on_rx: Callable[[bytes], None] | None = None,
) -> WireTapTransport:
    """Wrap *inner* in :class:`SerialWireTapTransport` when it supports :class:`SerialControl`."""
    if isinstance(inner, SerialControl):
        return SerialWireTapTransport(inner, on_tx=on_tx, on_rx=on_rx)
    return WireTapTransport(inner, on_tx=on_tx, on_rx=on_rx)
