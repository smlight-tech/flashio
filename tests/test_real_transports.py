# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Real OS-level transport tests (TCP loopback sockets and POSIX PTYs)."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import os
import socket
import sys
import types
from typing import Any

import pytest
from conftest import pty_pair, tcp_server

from flashio import (
    ByteTransport,
    SerialControl,
    SerialTransport,
    TcpTransport,
    TransportError,
    WireTapTransport,
    high_resolution_timer,
)
from flashio.transport import SerialWireTapTransport, wire_tap
from flashio.transport.serial import _SerialRxProtocol


def _unused_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def test_tcp_duplex_chunked_read_exact_clear_rx_and_timeout() -> None:
    server_received = bytearray()
    send_next = asyncio.Event()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            # Echo first request back in fragmented chunks
            first = await reader.readexactly(6)
            server_received.extend(first)
            for chunk in (b"AB", b"CD", b"EF"):
                writer.write(chunk)
                await writer.drain()
                await asyncio.sleep(0.01)

            # Send stale bytes to be cleared, then wait for signal before final payload
            writer.write(b"STALE!")
            await writer.drain()
            await send_next.wait()

            second = await reader.readexactly(4)
            server_received.extend(second)
            writer.write(b"DONE")
            await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async with tcp_server(handle) as port:
        transport = TcpTransport("127.0.0.1", port)
        assert isinstance(transport, ByteTransport)
        assert not isinstance(transport, SerialControl)

        async with transport:
            assert transport._transport is not None
            sock = transport._transport.get_extra_info("socket")
            assert sock is not None
            assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0

            await transport.write(b"123456")
            assert await transport.read_exact(6, timeout=1.0) == b"ABCDEF"

            # Wait until stale bytes arrive in RxBuffer, then clear them
            async with asyncio.timeout(1.0):
                while len(transport._rx) < 6:
                    await asyncio.sleep(0.005)
            await transport.clear_rx()

            # Read timeout must not corrupt subsequent reads
            with pytest.raises(TimeoutError):
                await transport.read(4, timeout=0.02)

            send_next.set()
            await transport.write(b"PING")
            assert await transport.read_exact(4, timeout=1.0) == b"DONE"

        # close() is idempotent
        await transport.close()

    assert bytes(server_received) == b"123456PING"


async def test_tcp_peer_disconnect_wakes_blocked_reader() -> None:
    peer_connected = asyncio.Event()
    drop_peer = asyncio.Event()

    async def handle(_reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer_connected.set()
        await drop_peer.wait()
        writer.close()
        with contextlib.suppress(OSError):
            await writer.wait_closed()

    async with tcp_server(handle) as port, TcpTransport("127.0.0.1", port) as transport:
        await asyncio.wait_for(peer_connected.wait(), timeout=1.0)
        read_task = asyncio.create_task(transport.read(16, timeout=2.0))
        await asyncio.sleep(0.01)
        drop_peer.set()
        assert await read_task == b""
        with pytest.raises(TransportError, match="Unexpected EOF"):
            await transport.read_exact(1, timeout=0.5)


async def test_tcp_wire_tap_from_uri_and_refused() -> None:
    async def echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            data = await reader.readexactly(5)
            writer.write(data[::-1])
            await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    tx_log: list[bytes] = []
    rx_log: list[bytes] = []

    async with tcp_server(echo) as port:
        for scheme in ("socket", "tcp"):
            tx_log.clear()
            rx_log.clear()
            uri = f"{scheme}://127.0.0.1:{port}"
            async with WireTapTransport(
                TcpTransport.from_uri(uri),
                on_tx=tx_log.append,
                on_rx=rx_log.append,
            ) as tapped:
                await tapped.write(b"HELLO")
                assert await tapped.read_exact(5, timeout=1.0) == b"OLLEH"
            assert tx_log == [b"HELLO"]
            assert rx_log == [b"OLLEH"]

    for bad_uri in (
        "http://127.0.0.1:6638",
        "socket://127.0.0.1",
        "socket://:6638",
        "socket://127.0.0.1:99999",
        "socket://127.0.0.1:6638/extra",
        "socket://alice:secret@127.0.0.1:6638",
        "socket://127.0.0.1:6638/;foo=bar",
    ):
        with pytest.raises(ValueError):
            TcpTransport.from_uri(bad_uri)

    closed_port = _unused_tcp_port()
    with pytest.raises(TransportError, match="Failed to connect"):
        async with TcpTransport("127.0.0.1", closed_port, connect_timeout=5.0, connect_retries=1):
            pass


@pytest.mark.skipif(sys.platform == "win32", reason="PTY tests require POSIX")
async def test_serial_transport_real_pty_duplex_tap_and_eof() -> None:
    tx_log: list[bytes] = []
    rx_log: list[bytes] = []
    loop = asyncio.get_running_loop()

    with pty_pair() as (master_fd, slave_path):
        os.set_blocking(master_fd, False)

        async def read_master(expected: int, timeout: float = 1.0) -> bytes:
            buf = bytearray()
            async with asyncio.timeout(timeout):
                while len(buf) < expected:
                    try:
                        chunk = os.read(master_fd, expected - len(buf))
                    except BlockingIOError:
                        await asyncio.sleep(0.005)
                        continue
                    if not chunk:
                        break
                    buf.extend(chunk)
            return bytes(buf)

        serial_transport = SerialTransport(
            slave_path,
            baudrate=115200,
            initial_dtr=None,
            initial_rts=None,
        )
        assert isinstance(serial_transport, SerialControl)

        async with WireTapTransport(
            serial_transport,
            on_tx=tx_log.append,
            on_rx=rx_log.append,
        ) as tapped:
            # Bidirectional transfer + WireTap capture
            await tapped.write(b"\x55\x55")
            await tapped.drain()
            assert await read_master(2) == b"\x55\x55"

            os.write(master_fd, b"\x00\xcc")
            assert await tapped.read_exact(2, timeout=1.0) == b"\x00\xcc"

            # clear_rx discards stale bytes
            os.write(master_fd, b"JUNK")
            async with asyncio.timeout(1.0):
                while len(serial_transport._rx) < 4:
                    await asyncio.sleep(0.005)
            await tapped.clear_rx()

            # Read timeout raises TimeoutError cleanly
            with pytest.raises(TimeoutError):
                await tapped.read(1, timeout=0.02)

            # Subsequent read still works after timeout
            os.write(master_fd, b"OK")
            assert await tapped.read_exact(2, timeout=1.0) == b"OK"

            if sys.platform == "linux":
                # Closing master PTY fd raises EIO on Linux (matching USB-UART unplug) and wakes read with EOF.
                # On macOS (kqueue), closing master PTY returns 0-byte reads which pyserial-asyncio-fast ignores.
                pending_read = asyncio.create_task(tapped.read(8, timeout=2.0))
                await asyncio.sleep(0.01)
                os.close(master_fd)
                assert await pending_read == b""

        assert tx_log == [b"\x55\x55"]
        assert b"".join(rx_log) == b"\x00\xccOK"
        # Ensure no leaked background tasks remain
        other_tasks = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task(loop) and not t.done()]
        assert other_tasks == []


@pytest.mark.skipif(sys.platform == "win32", reason="PTY tests require POSIX")
async def test_serial_transport_close_awaits_connection_lost_without_leaked_tasks() -> None:
    loop = asyncio.get_running_loop()

    with pty_pair() as (master_fd, slave_path):
        os.set_blocking(master_fd, False)
        transport = SerialTransport(slave_path, baudrate=115200, initial_dtr=None, initial_rts=None)
        async with transport:
            await transport.write(b"\xfe\x00\x21\x01\x20")
            await transport.drain()
            with contextlib.suppress(BlockingIOError, OSError):
                os.read(master_fd, 64)

        # Closing while the remote end is still open must await connection_lost with zero pending tasks
        pending = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task(loop) and not t.done()]
        assert pending == []

        # close() is idempotent
        await transport.close()


@pytest.mark.skipif(sys.platform == "win32", reason="PTY tests require POSIX")
async def test_serial_transport_baud_lines_initial_state_and_open_error() -> None:
    # Opening a nonexistent device maps OSError -> TransportError.
    missing = SerialTransport("/dev/flashio_nonexistent_tty_0", baudrate=115200)
    with pytest.raises(TransportError, match="Failed to open serial port"):
        await missing.open()

    loop = asyncio.get_running_loop()
    with pty_pair() as (_master_fd, slave_path):
        # Deferred open sets DTR/RTS before open(), which succeeds on a PTY without leaking tasks.
        with_lines = SerialTransport(slave_path, baudrate=115200, initial_dtr=False, initial_rts=False)
        await with_lines.open()
        await with_lines.close(clear_lines=False)
        assert [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task(loop) and not t.done()] == []

        transport = SerialTransport(slave_path, baudrate=115200, initial_dtr=None, initial_rts=None)
        async with transport:
            await transport.set_baudrate(230400)
            assert transport.baudrate == 230400
            with pytest.raises(TransportError, match="Failed to set serial control lines"):
                await transport.set_lines(dtr=True, rts=False)

        hw_flow = SerialTransport(
            slave_path,
            baudrate=115200,
            rtscts=True,
            xonxoff=False,
            initial_dtr=None,
            initial_rts=None,
        )
        async with hw_flow:
            assert hw_flow.rtscts is True
            assert hw_flow.xonxoff is False


async def test_tcp_double_open_write_after_disconnect_and_wire_tap_capabilities() -> None:
    from flashio import MemoryTransport

    async def close_immediately(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        del reader
        writer.close()
        await writer.wait_closed()

    async with tcp_server(close_immediately) as port:
        tcp = TcpTransport("127.0.0.1", port)
        async with tcp:
            # Double open must raise TransportError.
            with pytest.raises(TransportError, match="already open"):
                await tcp.open()

            # Wait for peer EOF so connection_lost transitions transport to disconnected.
            assert await tcp.read(16, timeout=1.0) == b""
            with pytest.raises(TransportError, match=r"closed|disconnected|not open"):
                await tcp.write(b"after-eof")

            # WireTapTransport and wire_tap() over non-SerialControl TcpTransport are ByteTransport-only.
            tapped_tcp = WireTapTransport(tcp)
            assert isinstance(tapped_tcp, ByteTransport)
            assert not isinstance(tapped_tcp, SerialControl)
            auto_tcp = wire_tap(tcp)
            assert type(auto_tcp) is WireTapTransport
            assert not isinstance(auto_tcp, SerialControl)

            non_serial: Any = tcp
            with pytest.raises(TypeError, match="SerialControl"):
                SerialWireTapTransport(non_serial)

    # wire_tap() over SerialControl MemoryTransport returns SerialWireTapTransport and forwards control calls.
    async with MemoryTransport() as mem:
        tapped_mem = wire_tap(mem)
        assert isinstance(tapped_mem, SerialWireTapTransport)
        assert isinstance(tapped_mem, SerialControl)
        await tapped_mem.set_baudrate(460800)
        await tapped_mem.set_lines(dtr=True, rts=False)
        assert mem.baudrate == 460800
        assert mem.dtr is True
        assert mem.rts is False


async def test_serial_validation_clear_rx_error_flush_and_chained_connection_errors() -> None:
    with pytest.raises(ValueError, match="url"):
        SerialTransport("")
    with pytest.raises(ValueError, match="baudrate"):
        SerialTransport("/dev/ttyUSB0", baudrate=0)
    with pytest.raises(ValueError, match="baudrate"):
        SerialTransport("/dev/ttyUSB0", baudrate=-115200)
    with pytest.raises(ValueError, match="baudrate"):
        SerialTransport("/dev/ttyUSB0", baudrate=True)

    # Fake serial transport verifying set_baudrate flushes TX before applying baudrate
    # and clear_rx wraps OSError in TransportError.
    order: list[str] = []
    buf_sizes = [32, 0]

    class _FakeSerialDev:
        def __init__(self) -> None:
            self._baudrate = 115200
            self.fail_reset_input = False

        @property
        def baudrate(self) -> int:
            return self._baudrate

        @baudrate.setter
        def baudrate(self, value: int) -> None:
            order.append(f"baud:{value}")
            self._baudrate = value

        def flush(self) -> None:
            order.append("flush")

        def reset_input_buffer(self) -> None:
            if self.fail_reset_input:
                raise OSError("EIO on TCFLSH")
            order.append("reset_input")

    class _FakeAsyncTransport:
        def __init__(self) -> None:
            self.serial = _FakeSerialDev()
            self._closing = False

        def is_closing(self) -> bool:
            return self._closing

        def get_write_buffer_size(self) -> int:
            size = buf_sizes.pop(0) if buf_sizes else 0
            order.append(f"buf:{size}")
            return size

    from flashio.transport.serial import _SerialRxProtocol
    from flashio.transport.tcp import _TcpProtocol

    st = SerialTransport("/dev/fake0", baudrate=115200)
    fake_tr = _FakeAsyncTransport()
    proto = _SerialRxProtocol(st._rx)
    st._transport = fake_tr
    st._protocol = proto

    await st.set_baudrate(921600)
    assert st.baudrate == 921600
    assert order == ["buf:32", "buf:0", "flush", "baud:921600", "reset_input"]

    fake_tr.serial.fail_reset_input = True
    with pytest.raises(TransportError, match="Failed to clear serial RX buffer"):
        await st.clear_rx()

    # Chained connection_error on SerialTransport read_exact EOF and write/drain.
    serial_err = OSError("USB serial disconnected")
    proto.connection_lost(serial_err)
    with pytest.raises(TransportError, match="USB serial disconnected") as serial_eof_exc:
        await st.read_exact(1, timeout=0.5)
    assert serial_eof_exc.value.__cause__ is serial_err
    with pytest.raises(TransportError, match="USB serial disconnected") as serial_wr_exc:
        await st.write(b"x")
    assert serial_wr_exc.value.__cause__ is serial_err

    # Chained connection_error on TcpTransport read_exact EOF and write/drain.
    tcp = TcpTransport("127.0.0.1", 6638)
    tcp_proto = _TcpProtocol(tcp._rx)
    tcp_transport: Any = _FakeAsyncTransport()
    tcp._transport = tcp_transport
    tcp._protocol = tcp_proto
    tcp_err = ConnectionResetError("peer reset")
    tcp_proto.connection_lost(tcp_err)
    with pytest.raises(TransportError, match="peer reset") as tcp_eof_exc:
        await tcp.read_exact(1, timeout=0.5)
    assert tcp_eof_exc.value.__cause__ is tcp_err
    with pytest.raises(TransportError, match="peer reset") as tcp_wr_exc:
        await tcp.write(b"x")
    assert tcp_wr_exc.value.__cause__ is tcp_err


def test_high_resolution_timer_win32_calls_winmm(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int]] = []

    class _FakeWinmm:
        def timeBeginPeriod(self, period: int) -> int:
            calls.append(("begin", period))
            return 0

        def timeEndPeriod(self, period: int) -> int:
            calls.append(("end", period))
            return 0

    fake_windll = types.SimpleNamespace(winmm=_FakeWinmm())
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)

    with high_resolution_timer(1):
        assert calls == [("begin", 1)]
    assert calls == [("begin", 1), ("end", 1)]

    calls.clear()
    with pytest.raises(RuntimeError), high_resolution_timer(2):
        raise RuntimeError("boom")
    assert calls == [("begin", 2), ("end", 2)]


def test_high_resolution_timer_win32_skips_end_on_nonzero_begin(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int]] = []

    class _FakeWinmm:
        def timeBeginPeriod(self, period: int) -> int:
            calls.append(("begin", period))
            return 97  # TIMERR_NOCANDO

        def timeEndPeriod(self, period: int) -> int:
            calls.append(("end", period))
            return 0

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(winmm=_FakeWinmm()), raising=False)

    with high_resolution_timer(1):
        pass
    assert calls == [("begin", 1)]


def test_high_resolution_timer_noop_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    with high_resolution_timer(1):
        pass
    with pytest.raises(ValueError, match="period_ms"), high_resolution_timer(0):
        pass


async def test_serial_transport_release_pulse_when_open(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, Any]] = []

    class _FakeSerialDev:
        @property
        def dtr(self) -> bool:
            return False

        @dtr.setter
        def dtr(self, val: bool) -> None:
            events.append(("dtr", val))

        @property
        def rts(self) -> bool:
            return False

        @rts.setter
        def rts(self, val: bool) -> None:
            events.append(("rts", val))

    class _FakeAsyncTransport:
        serial = _FakeSerialDev()

        def is_closing(self) -> bool:
            return False

    async def _fake_sleep(delay: float) -> None:
        events.append(("sleep", delay))

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)
    tx = SerialTransport("/dev/ttyFake")
    tx._transport = _FakeAsyncTransport()
    tx._protocol = _SerialRxProtocol(tx._rx)

    await tx.release_pulse(0.05)
    assert events == [
        ("dtr", False),
        ("rts", False),
        ("dtr", True),
        ("sleep", 0.05),
        ("dtr", False),
        ("sleep", 0.05),
        ("rts", True),
        ("sleep", 0.05),
        ("rts", False),
    ]


async def test_serial_transport_release_pulse_when_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, Any]] = []

    class _FakePySerial:
        def __init__(self) -> None:
            self._port = ""

        @property
        def port(self) -> str:
            return self._port

        @port.setter
        def port(self, value: str) -> None:
            self._port = value
            events.append(("port", value))

        @property
        def dtr(self) -> bool:
            return False

        @dtr.setter
        def dtr(self, value: bool) -> None:
            events.append(("dtr", value))

        @property
        def rts(self) -> bool:
            return False

        @rts.setter
        def rts(self, value: bool) -> None:
            events.append(("rts", value))

        def open(self) -> None:
            events.append(("open", self._port))

        def close(self) -> None:
            events.append(("close", self._port))

    fake_serial_mod = types.SimpleNamespace(Serial=_FakePySerial)
    monkeypatch.setitem(sys.modules, "serial", fake_serial_mod)

    tx = SerialTransport("COM7")
    await tx.release_pulse(0.0)
    assert events == [
        ("port", "COM7"),
        ("dtr", False),
        ("rts", False),
        ("open", "COM7"),
        ("dtr", True),
        ("dtr", False),
        ("rts", True),
        ("rts", False),
        ("close", "COM7"),
    ]


async def test_serial_transport_release_pulse_closed_error_raises_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingPySerial:
        port: str = ""
        dtr: bool = False
        rts: bool = False

        def open(self) -> None:
            raise OSError("access denied")

    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=_FailingPySerial))
    tx = SerialTransport("COM9")
    with pytest.raises(TransportError, match="Serial release pulse failed on COM9"):
        await tx.release_pulse(0.0)


async def test_serial_transport_deferred_open_sets_dtr_rts_before_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, Any]] = []

    class _FakeSerial:
        def __init__(self) -> None:
            self._port: str | None = None
            self._baudrate = 9600
            self._dtr = True
            self._rts = True
            self.rtscts = False
            self.xonxoff = False
            self.timeout: float | None = None
            events.append(("init", None))

        @property
        def port(self) -> str | None:
            return self._port

        @port.setter
        def port(self, value: str | None) -> None:
            self._port = value
            events.append(("port", value))

        @property
        def baudrate(self) -> int:
            return self._baudrate

        @baudrate.setter
        def baudrate(self, value: int) -> None:
            self._baudrate = value
            events.append(("baudrate", value))

        @property
        def dtr(self) -> bool:
            return self._dtr

        @dtr.setter
        def dtr(self, value: bool) -> None:
            self._dtr = value
            events.append(("dtr", value))

        @property
        def rts(self) -> bool:
            return self._rts

        @rts.setter
        def rts(self, value: bool) -> None:
            self._rts = value
            events.append(("rts", value))

        def open(self) -> None:
            events.append(("open", self._port))

        def close(self) -> None:
            events.append(("close", self._port))

    class _FakeAsyncTransport:
        def __init__(self, serial_dev: _FakeSerial, protocol: asyncio.Protocol) -> None:
            self.serial = serial_dev
            self._protocol = protocol
            self._closing = False

        def is_closing(self) -> bool:
            return self._closing

        def close(self) -> None:
            self._closing = True
            self.serial.close()
            self._protocol.connection_lost(None)

        def abort(self) -> None:
            self.close()

    async def _fake_connection_for_serial(
        loop: asyncio.AbstractEventLoop,
        protocol_factory: Any,
        serial_instance: _FakeSerial,
    ) -> tuple[_FakeAsyncTransport, asyncio.Protocol]:
        del loop
        proto: asyncio.Protocol = protocol_factory()
        return _FakeAsyncTransport(serial_instance, proto), proto

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=_FakeSerial))
    monkeypatch.setitem(
        sys.modules,
        "serial_asyncio_fast",
        types.SimpleNamespace(connection_for_serial=_fake_connection_for_serial),
    )

    tx = SerialTransport("COM12", baudrate=460800, initial_dtr=False, initial_rts=False)
    await tx.open()
    await tx.close(clear_lines=False)

    assert events == [
        ("init", None),
        ("port", r"\\.\COM12"),
        ("baudrate", 460800),
        ("dtr", False),
        ("rts", False),
        ("open", r"\\.\COM12"),
        ("close", r"\\.\COM12"),
    ]


async def test_serial_transport_permission_denied_and_hot_unplug(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DeniedSerial:
        port: str | None = None
        baudrate: int = 115200
        rtscts: bool = False
        xonxoff: bool = False
        timeout: float | None = None
        dtr: bool = False
        rts: bool = False

        def open(self) -> None:
            raise PermissionError(13, "Access is denied")

    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=_DeniedSerial))
    monkeypatch.setitem(
        sys.modules,
        "serial_asyncio_fast",
        types.SimpleNamespace(connection_for_serial=lambda *_a, **_kw: None),
    )

    tx = SerialTransport("COM5", initial_dtr=False, initial_rts=False)
    with pytest.raises(TransportError, match="Failed to open serial port COM5"):
        await tx.open()

    # Hot-unplug mid-I/O wakes read() with EOF and raises TransportError on read_exact()/write().
    from flashio.transport.serial import _SerialRxProtocol

    unplug_tx = SerialTransport("COM5")
    proto = _SerialRxProtocol(unplug_tx._rx)
    unplug_tx._transport = types.SimpleNamespace(is_closing=lambda: False)
    unplug_tx._protocol = proto
    proto.connection_lost(OSError("ClearCommError failed (device disconnected)"))
    assert await unplug_tx.read(16, timeout=0.1) == b""
    with pytest.raises(TransportError, match="ClearCommError failed"):
        await unplug_tx.read_exact(16, timeout=0.1)
    with pytest.raises(TransportError, match="ClearCommError failed"):
        await unplug_tx.write(b"x")


async def test_tcp_transport_nodelay_retry_and_clean_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sock_opts: list[tuple[int, int, int]] = []
    shutdown_calls: list[int] = []
    closed_flag = False
    attempts = 0

    class _FakeSock:
        def setsockopt(self, level: int, optname: int, value: int) -> None:
            sock_opts.append((level, optname, value))

        def shutdown(self, how: int) -> None:
            shutdown_calls.append(how)

    class _FakeTransport:
        def __init__(self, protocol: asyncio.Protocol) -> None:
            self._sock = _FakeSock()
            self._protocol = protocol
            self._closing = False

        def get_extra_info(self, name: str, default: Any = None) -> Any:
            return self._sock if name == "socket" else default

        def is_closing(self) -> bool:
            return self._closing

        def close(self) -> None:
            nonlocal closed_flag
            self._closing = True
            closed_flag = True
            self._protocol.connection_lost(None)

        def abort(self) -> None:
            self.close()

    loop = asyncio.get_running_loop()

    async def _flaky_create_connection(
        protocol_factory: Any,
        host: str,
        port: int,
    ) -> tuple[Any, asyncio.Protocol]:
        nonlocal attempts
        del host, port
        attempts += 1
        if attempts < 3:
            raise ConnectionRefusedError("W5500 bridge busy")
        proto: asyncio.Protocol = protocol_factory()
        return _FakeTransport(proto), proto

    monkeypatch.setattr(loop, "create_connection", _flaky_create_connection)

    tcp = TcpTransport("127.0.0.1", 6638, connect_retries=3, retry_delay=0.005)
    await tcp.open()
    assert attempts == 3
    assert (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1) in sock_opts
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in sock_opts

    await tcp.close()
    assert shutdown_calls == [socket.SHUT_RDWR]
    assert closed_flag is True


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX ioctl line-ordering test requires POSIX")
async def test_serial_transport_posix_open_deasserts_rts_before_dtr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if sys.platform != "win32":
        import fcntl as real_fcntl
        import termios

        import serial.serialposix as sp

        state = {"dtr": True, "rts": True}  # Kernel raises both on tty open()
        transitions: list[tuple[bool, bool]] = []

        class _FcntlProxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(real_fcntl, name)

            def ioctl(self, fd: int, req: int, arg: Any = 0, *rest: Any) -> Any:
                if req in (termios.TIOCMBIS, termios.TIOCMBIC):
                    bits = int.from_bytes(arg, "little") if isinstance(arg, (bytes, bytearray)) else int(arg)
                    val = req == termios.TIOCMBIS
                    if bits & termios.TIOCM_DTR:
                        state["dtr"] = val
                    if bits & termios.TIOCM_RTS:
                        state["rts"] = val
                    transitions.append((state["dtr"], state["rts"]))
                    return arg
                return real_fcntl.ioctl(fd, req, arg, *rest)

        monkeypatch.setattr(sp, "fcntl", _FcntlProxy())

        with pty_pair() as (_master_fd, slave_path):
            tx = SerialTransport(slave_path, baudrate=115200, initial_dtr=False, initial_rts=False)
            await tx.open()
            await tx.close(clear_lines=False)

        assert (False, True) not in transitions
        assert (True, False) in transitions
        assert transitions[-1] == (False, False)


async def test_serial_transport_close_clears_dtr_after_rts_eio_and_surfaces_error() -> None:
    import errno

    class _EioRtsDev:
        def __init__(self) -> None:
            self.dtr = True

        @property
        def rts(self) -> bool:
            return True

        @rts.setter
        def rts(self, _value: bool) -> None:
            raise OSError(errno.EIO, "Input/output error")

    class _FakeAsyncTransport:
        def __init__(self, proto: _SerialRxProtocol) -> None:
            self.serial = _EioRtsDev()
            self._proto = proto
            self.closed = False

        def is_closing(self) -> bool:
            return self.closed

        def close(self) -> None:
            self.closed = True
            self._proto.connection_lost(None)

    tx = SerialTransport("/dev/ttyFAKE")
    proto = _SerialRxProtocol(tx._rx)
    fake_transport = _FakeAsyncTransport(proto)
    tx._protocol = proto
    tx._transport = fake_transport

    with pytest.raises(TransportError, match="Failed to clear serial control lines"):
        await tx.close(clear_lines=True)

    assert fake_transport.serial.dtr is False
    assert fake_transport.closed is True


@pytest.mark.parametrize("bad_url", [" socket://127.0.0.1:6638", "tcp://127.0.0.1:6638 ", " /dev/ttyUSB0"])
def test_transport_url_leading_whitespace_raises_transport_error(bad_url: str) -> None:
    from flashio.transport import transport_from_url

    with pytest.raises(TransportError, match="whitespace"):
        transport_from_url(bad_url)

    with pytest.raises(TransportError, match="whitespace"):
        SerialTransport(bad_url)


def test_tcp_from_uri_rejects_control_whitespace() -> None:
    with pytest.raises(ValueError, match="whitespace"):
        TcpTransport.from_uri("\tsocket://127.0.0.1:6638\n")


async def test_tcp_open_retries_with_zero_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    loop = asyncio.get_running_loop()
    attempts = 0

    class _FakeSock:
        def setsockopt(self, *_args: object) -> None:
            return None

    class _FakeTcpTransport:
        def __init__(self, proto: Any) -> None:
            self._proto = proto

        def is_closing(self) -> bool:
            return False

        def get_extra_info(self, name: str) -> Any:
            return _FakeSock() if name == "socket" else None

        def close(self) -> None:
            self._proto.connection_lost(None)

    async def _flaky_connect(protocol_factory: Any, host: str, port: int) -> tuple[Any, Any]:
        nonlocal attempts
        _ = (host, port)
        attempts += 1
        if attempts < 3:
            raise ConnectionRefusedError("refused")
        proto = protocol_factory()
        return _FakeTcpTransport(proto), proto

    monkeypatch.setattr(loop, "create_connection", _flaky_connect)
    tx = TcpTransport("127.0.0.1", 6638, connect_retries=3, retry_delay=0.0, connect_timeout=1.0)
    await tx.open()
    assert attempts == 3
    await tx.close()


async def test_serial_open_closes_instance_on_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = False

    class _FakeSerial:
        def close(self) -> None:
            nonlocal closed
            closed = True

    async def _cancel_attach(*_args: object, **_kwargs: object) -> Any:
        raise asyncio.CancelledError

    fake_saf = types.SimpleNamespace(connection_for_serial=_cancel_attach)
    monkeypatch.setitem(sys.modules, "serial_asyncio_fast", fake_saf)

    tx = SerialTransport("/dev/ttyFAKE")
    monkeypatch.setattr(tx, "_open_serial_instance", _FakeSerial)

    with pytest.raises(asyncio.CancelledError):
        await tx.open()
    assert closed is True


async def test_serial_aexit_preserves_primary_exception_on_close_error(monkeypatch: pytest.MonkeyPatch) -> None:
    tx = SerialTransport("/dev/ttyFAKE")

    async def _noop_open() -> None:
        return None

    async def _failing_close(*, clear_lines: bool = True) -> None:
        _ = clear_lines
        raise TransportError("Failed to clear serial control lines")

    monkeypatch.setattr(tx, "open", _noop_open)
    monkeypatch.setattr(tx, "close", _failing_close)

    with pytest.raises(RuntimeError, match="primary failure"):
        async with tx:
            raise RuntimeError("primary failure")


async def test_serial_open_close_and_release_pulse_error_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import errno
    import socket

    from flashio.transport.tcp import _configure_keepalive_timers

    for fail_pin in ("rts", "dtr"):
        closed_flag = False

        class _FailPinSerial:
            def __init__(self, _pin: str = fail_pin) -> None:
                self._pin = _pin
                self.port = ""
                self.baudrate = 115200
                self.rtscts = False
                self.xonxoff = False
                self.timeout = 0

            def open(self) -> None:
                return None

            def close(self) -> None:
                nonlocal closed_flag
                closed_flag = True

            @property
            def rts(self) -> bool:
                return False

            @rts.setter
            def rts(self, _val: bool) -> None:
                if self._pin == "rts":
                    raise OSError(errno.EIO, "rts ioctl failed")

            @property
            def dtr(self) -> bool:
                return False

            @dtr.setter
            def dtr(self, _val: bool) -> None:
                if self._pin == "dtr":
                    raise OSError(errno.EIO, "dtr ioctl failed")

        monkeypatch.setattr(sys, "platform", "linux")
        fake_serial = types.SimpleNamespace(Serial=_FailPinSerial)
        monkeypatch.setitem(sys.modules, "serial", fake_serial)
        tx = SerialTransport("/dev/ttyFAKE", initial_rts=False, initial_dtr=False)
        with pytest.raises(TransportError, match="Failed to open serial port"):
            await tx.open()
        assert closed_flag is True

    attach_closed = False

    class _OkSerial:
        def close(self) -> None:
            nonlocal attach_closed
            attach_closed = True

    async def _oserr_attach(*_a: object, **_kw: object) -> Any:
        raise OSError("attach boom")

    monkeypatch.setitem(sys.modules, "serial_asyncio_fast", types.SimpleNamespace(connection_for_serial=_oserr_attach))
    tx_attach = SerialTransport("/dev/ttyFAKE")
    monkeypatch.setattr(tx_attach, "_open_serial_instance", _OkSerial)
    with pytest.raises(TransportError, match="Failed to attach serial transport"):
        await tx_attach.open()
    assert attach_closed is True

    prior_closed = False

    class _DummyTransport:
        def __init__(self, proto: Any = None) -> None:
            self._proto = proto

        def is_closing(self) -> bool:
            return True

        def close(self) -> None:
            if self._proto is not None:
                self._proto.connection_lost(None)

    async def _ok_attach(_loop: Any, proto_factory: Any, _ser: Any) -> Any:
        proto = proto_factory()
        return _DummyTransport(proto), proto

    monkeypatch.setitem(sys.modules, "serial_asyncio_fast", types.SimpleNamespace(connection_for_serial=_ok_attach))
    tx_reopen = SerialTransport("/dev/ttyFAKE")
    monkeypatch.setattr(tx_reopen, "_open_serial_instance", _OkSerial)
    old_stack = contextlib.ExitStack()

    def _mark_closed() -> None:
        nonlocal prior_closed
        prior_closed = True

    old_stack.callback(_mark_closed)
    tx_reopen._timer_stack = old_stack
    tx_reopen._transport = _DummyTransport()
    await tx_reopen.open()
    assert prior_closed is True
    await tx_reopen.close(clear_lines=False)

    aborted = False

    class _EioDtrDev:
        rts = True

        @property
        def dtr(self) -> bool:
            return True

        @dtr.setter
        def dtr(self, _v: bool) -> None:
            raise OSError(errno.EIO, "dtr failed")

    class _HangingTransport:
        def __init__(self) -> None:
            self.serial = _EioDtrDev()

        def is_closing(self) -> bool:
            return False

        def close(self) -> None:
            return None

        def abort(self) -> None:
            nonlocal aborted
            aborted = True

    import flashio.transport.serial as serial_mod

    monkeypatch.setattr(serial_mod, "_CLOSE_TIMEOUT", 0.01)
    tx_hang = SerialTransport("/dev/ttyFAKE")
    tx_hang._protocol = _SerialRxProtocol(tx_hang._rx)
    tx_hang._transport = _HangingTransport()
    with pytest.raises(TransportError, match="Failed to clear serial control lines"):
        await tx_hang.close(clear_lines=True)
    assert aborted is True

    line_ops: list[tuple[bool | None, bool | None]] = []

    class _OpenPulseTransport(SerialTransport):
        def __init__(self) -> None:
            super().__init__("/dev/ttyFAKE")
            self._transport = types.SimpleNamespace(is_closing=lambda: False)

        async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
            line_ops.append((dtr, rts))

    tx_pulse = _OpenPulseTransport()
    task = asyncio.create_task(tx_pulse.release_pulse(5.0))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert line_ops[-1] == (False, False)

    closed_ops: list[str] = []

    class _PulseSerial:
        port = ""
        dtr = False
        rts = False

        def open(self) -> None:
            closed_ops.append("open")

        def close(self) -> None:
            closed_ops.append("close")

    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=_PulseSerial))
    await SerialTransport("/dev/ttyFAKE").release_pulse(0.001)
    assert closed_ops == ["open", "close"]

    win_ioctls: list[tuple[int, Any]] = []

    class _WinSock:
        def ioctl(self, code: int, val: Any) -> None:
            win_ioctls.append((code, val))

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(socket, "SIO_KEEPALIVE_VALS", 0x98000004, raising=False)
    _configure_keepalive_timers(_WinSock())
    assert len(win_ioctls) == 1

    mac_opts: list[tuple[int, int, int]] = []

    class _MacSock:
        def setsockopt(self, level: int, opt: int, val: int) -> None:
            mac_opts.append((level, opt, val))

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delattr(socket, "TCP_KEEPIDLE", raising=False)
    monkeypatch.setattr(socket, "TCP_KEEPALIVE", 0x10, raising=False)
    _configure_keepalive_timers(_MacSock())
    assert any(opt == 0x10 for _, opt, _ in mac_opts)


async def test_tcp_open_timeout_and_oserror_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    loop = asyncio.get_running_loop()

    async def _slow_connect(*_a: object, **_kw: object) -> Any:
        await asyncio.sleep(1.0)

    monkeypatch.setattr(loop, "create_connection", _slow_connect)
    tx_timeout = TcpTransport("127.0.0.1", 6638, connect_retries=1, connect_timeout=0.02)
    with pytest.raises(TransportError, match="Timed out connecting"):
        await tx_timeout.open()

    async def _unreach_connect(*_a: object, **_kw: object) -> Any:
        raise OSError("network unreachable")

    monkeypatch.setattr(loop, "create_connection", _unreach_connect)
    tx_err = TcpTransport("127.0.0.1", 6638, connect_retries=2, connect_timeout=0.5)
    with pytest.raises(TransportError, match="Failed to connect"):
        await tx_err.open()

    times = iter([0.0, 0.0, 0.05])
    monkeypatch.setattr(loop, "time", lambda: next(times, 1.0))

    async def _refused_immediately(*_a: object, **_kw: object) -> Any:
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(loop, "create_connection", _refused_immediately)
    tx_ref = TcpTransport("127.0.0.1", 6638, connect_retries=3, retry_delay=0.1, connect_timeout=0.02)
    with pytest.raises(TransportError, match="Failed to connect"):
        await tx_ref.open()
