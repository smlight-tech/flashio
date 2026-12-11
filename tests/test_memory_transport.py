# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for MemoryTransport, WireTapTransport, WebSerialTransport, and RxBuffer."""

from __future__ import annotations

import pytest

from flashio.errors import TransportError
from flashio.transport import (
    ByteTransport,
    MemoryTransport,
    SerialControl,
    Transport,
    WebSerialTransport,
    WireTapTransport,
)


async def test_memory_transport_duplex_and_scripted_reply() -> None:
    def responder(tx: bytes) -> bytes | None:
        if tx == b"\x55\x55":
            return b"\x00\xcc"
        return None

    async with MemoryTransport(on_write=responder) as transport:
        assert isinstance(transport, ByteTransport)
        assert isinstance(transport, Transport)
        assert isinstance(transport, SerialControl)

        await transport.write(b"\x55\x55")
        await transport.drain()
        assert transport.drain_count == 1
        assert await transport.read_tx(timeout=0.5) == b"\x55\x55"
        assert transport.tx_bytes() == b"\x55\x55"
        assert await transport.read_exact(2, timeout=0.5) == b"\x00\xcc"

        transport.feed_rx(b"stale")
        await transport.clear_rx()
        transport.feed_rx(b"hello world")
        assert await transport.read(5, timeout=0.5) == b"hello"
        assert await transport.read(-1, timeout=0.5) == b" world"


async def test_memory_transport_serial_control_recording() -> None:
    async with MemoryTransport(baudrate=115200) as transport:
        await transport.set_baudrate(500000)
        await transport.set_baudrate(921600)
        await transport.set_lines(dtr=True)
        await transport.set_lines(dtr=False, rts=True)

        assert transport.baudrate == 921600
        assert transport.baudrate_history == [500000, 921600]
        assert transport.dtr is False
        assert transport.dtr_history == [True, False]
        assert transport.rts is True
        assert transport.rts_history == [True]

        with pytest.raises(ValueError, match="baudrate"):
            await transport.set_baudrate(0)
        with pytest.raises(ValueError, match="baudrate"):
            await transport.set_baudrate(True)

    # Default close(clear_lines=True) clears DTR and RTS
    assert transport.dtr is False
    assert transport.rts is False


async def test_memory_transport_eof_timeout_and_close() -> None:
    transport = MemoryTransport()
    with pytest.raises(TransportError, match="not open"):
        await transport.write(b"\x01")

    await transport.open()
    with pytest.raises(TimeoutError):
        await transport.read(1, timeout=0.01)

    transport.feed_rx(b"\xaa")
    transport.feed_eof()
    assert await transport.read(1, timeout=0.5) == b"\xaa"
    assert await transport.read(1, timeout=0.5) == b""

    transport.feed_rx(b"\xbb")
    with pytest.raises(TransportError, match="Unexpected EOF"):
        await transport.read_exact(4, timeout=0.5)

    await transport.close(clear_lines=False)
    assert transport.closed is True

    with pytest.raises(TransportError, match="closed"):
        await transport.write(b"\x01")
    with pytest.raises(TransportError, match="reopen"):
        await transport.open()


async def test_wire_tap_and_webserial_transports() -> None:
    tx_log: list[bytes] = []
    rx_log: list[bytes] = []

    async with WireTapTransport(
        MemoryTransport(on_write=lambda tx: b"\x00\xcc" if tx == b"\x55\x55" else None),
        on_tx=tx_log.append,
        on_rx=rx_log.append,
    ) as tapped:
        await tapped.write(b"\x55\x55")
        assert await tapped.read_exact(2, timeout=0.5) == b"\x00\xcc"

    assert tx_log == [b"\x55\x55"]
    assert rx_log == [b"\x00\xcc"]

    written: list[bytes] = []
    bauds: list[int] = []
    signals: list[tuple[bool | None, bool | None]] = []

    async def write_cb(data: bytes) -> None:
        written.append(data)

    async def baud_cb(baud: int) -> None:
        bauds.append(baud)

    async def lines_cb(dtr: bool | None, rts: bool | None) -> None:
        signals.append((dtr, rts))

    async with WebSerialTransport(
        write_cb=write_cb,
        set_baudrate_cb=baud_cb,
        set_lines_cb=lines_cb,
    ) as web:
        assert isinstance(web, SerialControl)
        await web.set_baudrate(460800)
        await web.set_lines(dtr=True, rts=False)
        await web.write(b"AT\r\n")
        web.feed_rx(b"OK\r\n")
        assert await web.read_exact(4, timeout=0.5) == b"OK\r\n"

    assert written == [b"AT\r\n"]
    assert bauds == [460800]
    assert signals == [(True, False), (False, False)]
