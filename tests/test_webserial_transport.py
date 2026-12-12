# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for WebSerialTransport and SerialWebSerialTransport."""

from __future__ import annotations

import array
import asyncio

import pytest

from flashio import (
    DtrRtsReset,
    SblBackend,
    SerialWebSerialTransport,
    TransportError,
    WebSerialTransport,
)


async def test_webserial_read_drain_clear_rx_and_idempotent_close() -> None:
    written: list[bytes] = []
    close_calls = 0

    async def write_cb(data: bytes) -> None:
        written.append(data)

    async def close_cb() -> None:
        nonlocal close_calls
        close_calls += 1

    ws = WebSerialTransport(write_cb=write_cb, close_cb=close_cb)

    # Closing before open is a no-op and does not invoke close_cb.
    await ws.close()
    assert close_calls == 0

    async with ws:
        await ws.write(memoryview(b"HELLO"))
        await ws.drain()

        ws.feed_rx(memoryview(b"stale"))
        await ws.clear_rx()
        with pytest.raises(TimeoutError):
            await ws.read(1, timeout=0.01)

        ws.feed_rx(memoryview(b"ABCD"))
        assert await ws.read(2, timeout=0.5) == b"AB"
        assert await ws.read(timeout=0.5) == b"CD"

        # Pyodide JsBuffer (e.g. JS Uint8Array exposing to_bytes(), without C buffer protocol)
        class _FakeJsBuffer:
            def to_bytes(self) -> bytes:
                return b"JS"

        ws.feed_rx(_FakeJsBuffer())
        ws.feed_rx(array.array("B", b"AR"))
        assert await ws.read_exact(4, timeout=0.5) == b"JSAR"

        ws.feed_eof()
        assert await ws.read(1, timeout=0.5) == b""

    assert written == [b"HELLO"]
    assert close_calls == 1

    # Second close after exit is idempotent.
    await ws.close()
    assert close_calls == 1


async def test_webserial_passthrough_transport_errors() -> None:
    async def ok_write(_data: bytes) -> None:
        pass

    async def err_open() -> None:
        raise TransportError("open err")

    async def err_close() -> None:
        raise TransportError("close err")

    async def err_write(_data: bytes) -> None:
        raise TransportError("write err")

    async def err_baud(_baud: int) -> None:
        raise TransportError("baud err")

    async def err_lines(_dtr: bool | None, _rts: bool | None) -> None:
        raise TransportError("lines err")

    # WebSerialTransport passes TransportError through without double-wrapping.
    ws_open = WebSerialTransport(write_cb=ok_write, open_cb=err_open)
    with pytest.raises(TransportError, match=r"^open err$") as open_ei:
        await ws_open.open()
    assert open_ei.value.__cause__ is None

    ws_io = WebSerialTransport(write_cb=err_write, close_cb=err_close)
    await ws_io.open()
    with pytest.raises(TransportError, match=r"^write err$") as write_ei:
        await ws_io.write(b"x")
    assert write_ei.value.__cause__ is None
    with pytest.raises(TransportError, match=r"^close err$") as close_ei:
        await ws_io.close()
    assert close_ei.value.__cause__ is None

    # SerialWebSerialTransport passes TransportError through on baud/lines/close.
    sws = SerialWebSerialTransport(
        write_cb=ok_write,
        set_baudrate_cb=err_baud,
        set_lines_cb=err_lines,
        close_cb=err_close,
    )
    await sws.open()
    with pytest.raises(TransportError, match=r"^baud err$") as baud_ei:
        await sws.set_baudrate(115200)
    assert baud_ei.value.__cause__ is None
    with pytest.raises(TransportError, match=r"^lines err$") as lines_ei:
        await sws.set_lines(dtr=True, rts=False)
    assert lines_ei.value.__cause__ is None
    with pytest.raises(TransportError, match=r"^lines err$") as close_lines_ei:
        await sws.close()
    assert close_lines_ei.value.__cause__ is None


async def test_serial_webserial_baudrate_clear_rx_and_close_variants() -> None:
    signals: list[tuple[bool | None, bool | None]] = []
    close_calls = 0

    async def ok_write(_data: bytes) -> None:
        pass

    async def ok_baud(_baud: int) -> None:
        pass

    async def track_lines(dtr: bool | None, rts: bool | None) -> None:
        signals.append((dtr, rts))

    async def track_close() -> None:
        nonlocal close_calls
        close_calls += 1

    # 1. baudrate property updates, set_baudrate clears stale RX, close(clear_lines=False) skips set_lines_cb.
    sws = SerialWebSerialTransport(
        write_cb=ok_write,
        set_baudrate_cb=ok_baud,
        set_lines_cb=track_lines,
        close_cb=track_close,
        baudrate=115200,
    )
    assert sws.baudrate == 115200
    await sws.open()
    sws.feed_rx(b"stale-at-115200")
    await sws.set_baudrate(460800)
    assert sws.baudrate == 460800
    with pytest.raises(TimeoutError):
        await sws.read(1, timeout=0.01)

    await sws.close(clear_lines=False)
    assert signals == []
    assert close_calls == 1

    # 2. close_cb raising TransportError passes through cleanly.
    async def te_close() -> None:
        raise TransportError("usb gone")

    sws_te = SerialWebSerialTransport(
        write_cb=ok_write,
        set_baudrate_cb=ok_baud,
        set_lines_cb=track_lines,
        close_cb=te_close,
    )
    await sws_te.open()
    with pytest.raises(TransportError, match=r"^usb gone$") as te_ei:
        await sws_te.close()
    assert te_ei.value.__cause__ is None

    # 3. close_cb raising generic Exception maps to TransportError with __cause__.
    async def err_close() -> None:
        raise RuntimeError("reader locked")

    sws_err = SerialWebSerialTransport(
        write_cb=ok_write,
        set_baudrate_cb=ok_baud,
        set_lines_cb=track_lines,
        close_cb=err_close,
    )
    await sws_err.open()
    with pytest.raises(TransportError, match="close callback failed") as err_ei:
        await sws_err.close()
    assert isinstance(err_ei.value.__cause__, RuntimeError)


async def test_serial_webserial_end_to_end_sbl_sync_and_wakeup_on_close() -> None:
    signals: list[tuple[bool | None, bool | None]] = []
    ws_holder: list[SerialWebSerialTransport] = []

    async def write_cb(data: bytes) -> None:
        ws = ws_holder[0]
        if data == b"\x55\x55":
            ws.feed_rx(b"\x00\xcc")
        elif data == bytes.fromhex("03 28 28"):
            ws.feed_rx(bytes.fromhex("00 cc 06 33 31 02 00 00"))
        elif data == bytes.fromhex("03 23 23"):
            ws.feed_rx(bytes.fromhex("00 cc 03 40 40"))

    async def noop_baud(_baud: int) -> None:
        pass

    async def record_lines(dtr: bool | None, rts: bool | None) -> None:
        signals.append((dtr, rts))

    ws = SerialWebSerialTransport(
        write_cb=write_cb,
        set_baudrate_cb=noop_baud,
        set_lines_cb=record_lines,
        baudrate=115200,
    )
    ws_holder.append(ws)

    async with ws:
        await DtrRtsReset(reset_delay_s=0.0, settle_delay_s=0.0).invoke(ws)
        backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5)
        await backend.connect(ws)
        assert await backend.get_chip_id(ws) == 0x31020000

        # Blocked reader wakes with EOF b"" when close() runs concurrently.
        read_task = asyncio.create_task(ws.read(1, timeout=5.0))
        await asyncio.sleep(0)
        await ws.close()
        assert await read_task == b""

    assert signals == [(True, True), (None, False), (False, None), (False, False)]
