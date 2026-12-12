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
    SerialWebSerialTransport,
    SerialWireTapTransport,
    Transport,
    WebSerialTransport,
    WireTapTransport,
    wire_tap,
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
        transport.feed_rx(b"stale-pre-baud-bytes")
        await transport.set_baudrate(500000)
        with pytest.raises(TimeoutError):
            await transport.read(1, timeout=0.01)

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

    mem = MemoryTransport(on_write=lambda tx: b"\x00\xcc" if tx == b"\x55\x55" else None)
    raw_tap = WireTapTransport(mem, on_tx=tx_log.append, on_rx=rx_log.append)
    assert isinstance(raw_tap, ByteTransport)
    assert not isinstance(raw_tap, SerialControl)

    async with raw_tap:
        await raw_tap.write(b"\x55\x55")
        assert await raw_tap.read_exact(2, timeout=0.5) == b"\x00\xcc"

    assert tx_log == [b"\x55\x55"]
    assert rx_log == [b"\x00\xcc"]

    # on_tx is not invoked when the inner write fails.
    tx_log.clear()
    closed_mem = MemoryTransport()
    failing_tap = wire_tap(closed_mem, on_tx=tx_log.append)
    assert isinstance(failing_tap, SerialWireTapTransport)
    assert isinstance(failing_tap, SerialControl)
    with pytest.raises(TransportError, match="not open"):
        await failing_tap.write(b"\xaa")
    assert tx_log == []

    # Plain WebSerialTransport is ByteTransport-only (not SerialControl).
    plain_written: list[bytes] = []

    async def plain_write_cb(data: bytes) -> None:
        plain_written.append(data)

    async with WebSerialTransport(write_cb=plain_write_cb) as plain_web:
        assert isinstance(plain_web, ByteTransport)
        assert not isinstance(plain_web, SerialControl)
        await plain_web.write(b"PING")
        plain_web.feed_rx(b"PONG")
        assert await plain_web.read_exact(4, timeout=0.5) == b"PONG"
    assert plain_written == [b"PING"]

    # SerialWebSerialTransport implements SerialControl.
    written: list[bytes] = []
    bauds: list[int] = []
    signals: list[tuple[bool | None, bool | None]] = []

    async def write_cb(data: bytes) -> None:
        written.append(data)

    async def baud_cb(baud: int) -> None:
        bauds.append(baud)

    async def lines_cb(dtr: bool | None, rts: bool | None) -> None:
        signals.append((dtr, rts))

    async with SerialWebSerialTransport(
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


async def test_webserial_double_open_idempotent_close_and_error_mapping() -> None:
    close_calls = 0
    lines_calls = 0

    async def ok_write(_data: bytes) -> None:
        pass

    async def fail_open() -> None:
        raise RuntimeError("port busy")

    async def fail_write(_data: bytes) -> None:
        raise RuntimeError("usb detached")

    async def fail_baud(_baud: int) -> None:
        raise RuntimeError("unsupported baud")

    async def fail_lines(_dtr: bool | None, _rts: bool | None) -> None:
        nonlocal lines_calls
        lines_calls += 1
        raise RuntimeError("setSignals failed")

    async def track_close() -> None:
        nonlocal close_calls
        close_calls += 1

    # open_cb error maps to TransportError and leaves transport closed.
    bad_open = WebSerialTransport(write_cb=ok_write, open_cb=fail_open)
    with pytest.raises(TransportError, match="open callback failed"):
        await bad_open.open()
    with pytest.raises(TransportError, match="not open"):
        await bad_open.write(b"x")

    # Double open raises TransportError; raw callback errors map to TransportError.
    serial_web = SerialWebSerialTransport(
        write_cb=fail_write,
        set_baudrate_cb=fail_baud,
        set_lines_cb=fail_lines,
        close_cb=track_close,
    )
    await serial_web.open()
    with pytest.raises(TransportError, match="already open"):
        await serial_web.open()
    with pytest.raises(TransportError, match="write callback failed"):
        await serial_web.write(b"x")
    with pytest.raises(TransportError, match="set_baudrate callback failed"):
        await serial_web.set_baudrate(115200)
    with pytest.raises(TransportError, match="set_lines callback failed"):
        await serial_web.set_lines(dtr=True)

    # close() runs close_cb and feeds EOF even when set_lines_cb(False, False) raises.
    lines_calls = 0
    with pytest.raises(TransportError, match="set_lines callback failed"):
        await serial_web.close()
    assert lines_calls == 1
    assert close_calls == 1

    # Second close() is idempotent (neither callback runs again).
    await serial_web.close()
    assert lines_calls == 1
    assert close_calls == 1

    # SerialWebSerialTransport rejects invalid initial baudrate values.
    for bad_baud in (0, -115200, True):
        with pytest.raises(ValueError, match="baudrate"):
            SerialWebSerialTransport(
                write_cb=ok_write,
                set_baudrate_cb=fail_baud,
                set_lines_cb=fail_lines,
                baudrate=bad_baud,
            )

    # WebSerialTransport EOF on read_exact and close_cb error mapping.
    async def fail_close() -> None:
        raise RuntimeError("port stuck")

    ws_eof = WebSerialTransport(write_cb=ok_write, close_cb=fail_close)
    await ws_eof.open()
    ws_eof.feed_eof()
    with pytest.raises(TransportError, match="Unexpected EOF"):
        await ws_eof.read_exact(4, timeout=0.1)
    with pytest.raises(TransportError, match="close callback failed"):
        await ws_eof.close()
