# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Composable TX/RX wire-tap decorator for any :class:`~flashio.transport.base.ByteTransport`."""

from __future__ import annotations

from collections.abc import Buffer, Callable
from types import TracebackType
from typing import Self

from flashio.errors import TransportError
from flashio.transport.base import ByteTransport, SerialControl

__all__ = [
    "WireTapTransport",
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
        if raw and self._on_tx is not None:
            self._on_tx(raw)
        await self.inner.write(raw)

    async def drain(self) -> None:
        await self.inner.drain()

    async def clear_rx(self) -> None:
        await self.inner.clear_rx()

    async def set_baudrate(self, baudrate: int) -> None:
        if not isinstance(self.inner, SerialControl):
            raise TransportError("Wrapped transport does not support SerialControl")
        await self.inner.set_baudrate(baudrate)

    async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
        if not isinstance(self.inner, SerialControl):
            raise TransportError("Wrapped transport does not support SerialControl")
        await self.inner.set_lines(dtr=dtr, rts=rts)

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
