# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Real OS-level transport tests (TCP loopback sockets and POSIX PTYs)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import sys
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
)
from flashio.transport import SerialWireTapTransport, wire_tap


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
        async with TcpTransport("127.0.0.1", closed_port, connect_timeout=5.0):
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
        # Explicit initial_dtr/initial_rts on a PTY hits ENOTTY -> maps to TransportError and closes cleanly.
        with_lines = SerialTransport(slave_path, baudrate=115200, initial_dtr=False, initial_rts=False)
        with pytest.raises(TransportError, match="Failed to set serial control lines"):
            await with_lines.open()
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
