# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for erase modes, TCP reconnect, URL factory, sync facade, ELF guard, and reset presets."""

from __future__ import annotations

import asyncio
import os
import struct
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from sparsehex import SparseHex
from wirespec import FirmwareFormat
from wirespec.esp import CHIP_DETECT_MAGIC_REG_ADDR, EspCommand, SlipDeframer, slip_encode
from wirespec.sbl import SBL_ACK, decode_packet, encode_packet
from wirespec.sbl_f2 import CC2652P7, CC2674P10, SblCommand, SblStatus
from wirespec.slzb import SlzbHttpRequest, SlzbOsApiVersion
from wirespec.xmodem import GECKO_MENU_UPLOAD_GBL, XMODEM_ACK, XMODEM_EOT, XMODEM_PACKET_SIZE, decode_xmodem_packet

from flashio import (
    SLZB07_RESET_PATTERN,
    AppInfo,
    BackendRegistry,
    BootloaderEntryError,
    Cp210xReset,
    EraseMode,
    EspBackend,
    FirmwareImage,
    FlashSession,
    GeckoBackend,
    ImageError,
    MemoryTransport,
    ProbeRegistry,
    SblBackend,
    SerialTransport,
    SlzbOsReset,
    Stage,
    SyncSession,
    TargetInfo,
    TcpTransport,
    TransportError,
    WireTapTransport,
    flash_sync,
    transport_from_url,
)
from flashio.backends.base import WriteProgressCallback
from flashio.errors import FlashWriteError
from flashio.events import ProgressEvent
from flashio.transport.base import ByteTransport


def _sbl_ack_and_status(status: SblStatus = SblStatus.SUCCESS) -> bytes:
    return SBL_ACK + encode_packet(int(status))


def _make_ihex_image(segments: list[tuple[int, bytes]]) -> FirmwareImage:
    sparse = SparseHex()
    for addr, data in segments:
        sparse.put_bytes(addr, data)
    return FirmwareImage.from_bytes(sparse.to_bytes(), format=FirmwareFormat.IHEX)


class _RecordingBackend:
    name: str = "rec"

    def __init__(self, *, fail_write: bool = False) -> None:
        self.erase_modes: list[EraseMode] = []
        self.connect_calls = 0
        self._fail_write = fail_write

    async def connect(self, transport: ByteTransport) -> None:
        self.connect_calls += 1
        await transport.write(b"SYNC")
        reply = await transport.read_exact(2, timeout=1.0)
        assert reply == b"OK"

    async def identify(self, transport: ByteTransport) -> TargetInfo:
        del transport
        return TargetInfo(backend=self.name, chip_name="TEST", flash_size=0x10000)

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
        del target, image, force

    async def erase(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        mode: EraseMode = "full",
    ) -> None:
        del transport, target, image
        self.erase_modes.append(mode)

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> None:
        del transport, target
        if self._fail_write:
            raise FlashWriteError("injected write failure")
        if on_progress is not None:
            on_progress(image.size, image.size)

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        del transport, target, image

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
        del transport, target


def _decode_tx_sbl_commands(tx: bytes) -> list[tuple[SblCommand, bytes]]:
    """Decode all host->target SBL packets (skipping 2-byte ACK frames) from raw TX bytes."""
    out: list[tuple[SblCommand, bytes]] = []
    pos = 0
    while pos < len(tx):
        if tx[pos : pos + 2] == SBL_ACK:
            pos += 2
            continue
        size = tx[pos]
        payload, consumed = decode_packet(tx[pos : pos + size])
        out.append((SblCommand(payload[0]), payload[1:]))
        pos += consumed
    return out


async def test_sbl_erase_image_mode_erases_only_touched_sectors() -> None:
    """mode='image' issues SECTOR_ERASE strictly for sectors covered by image segments."""
    # CC2652P7 has 8 KiB (0x2000) pages. Two disjoint segments:
    #   seg1: 0x00000000..0x00002400 -> sectors 0x00000000, 0x00002000
    #   seg2: 0x000AE000..0x000AE010 -> sector  0x000AE000
    # Unmapped NVM sectors (e.g. 0x000A8000, 0x000AA000, 0x000AC000) must NOT be erased.
    image = _make_ihex_image(
        [
            (0x00000000, b"\xaa" * 0x2400),
            (0x000AE000, b"\x55" * 0x10),
        ]
    )
    target = TargetInfo(backend="sbl", chip_name=CC2652P7.name, flash_size=CC2652P7.flash_size, profile=CC2652P7)
    transport = MemoryTransport()
    # 3 sector erases -> each needs ACK (for SECTOR_ERASE) + ACK + status packet (for GET_STATUS)
    for _ in range(3):
        transport.feed_rx(SBL_ACK + _sbl_ack_and_status(SblStatus.SUCCESS))

    backend = SblBackend()
    async with transport:
        await backend.erase(transport, target, image, mode="image")

    cmds = _decode_tx_sbl_commands(transport.tx_bytes())
    erased_addrs = [struct.unpack(">I", payload)[0] for cmd, payload in cmds if cmd == SblCommand.SECTOR_ERASE]
    assert erased_addrs == [0x00000000, 0x00002000, 0x000AE000]
    assert all(cmd != SblCommand.BANK_ERASE for cmd, _ in cmds)


async def test_sbl_erase_full_mode_uses_bank_erase_plus_m33_ccfg() -> None:
    image = _make_ihex_image([(0x00000000, b"\x11" * 16)])
    target = TargetInfo(backend="sbl", chip_name=CC2674P10.name, flash_size=CC2674P10.flash_size, profile=CC2674P10)
    transport = MemoryTransport()
    # BANK_ERASE + GET_STATUS, then SECTOR_ERASE(CCFG) + GET_STATUS
    transport.feed_rx(SBL_ACK + _sbl_ack_and_status() + SBL_ACK + _sbl_ack_and_status())

    backend = SblBackend()
    async with transport:
        await backend.erase(transport, target, image, mode="full")

    cmds = _decode_tx_sbl_commands(transport.tx_bytes())
    opcodes = [cmd for cmd, _ in cmds]
    assert SblCommand.BANK_ERASE in opcodes
    sector_addrs = [struct.unpack(">I", p)[0] for cmd, p in cmds if cmd == SblCommand.SECTOR_ERASE]
    assert sector_addrs == [CC2674P10.ccfg_base]


async def test_sbl_erase_rejects_unsupported_modes() -> None:
    image = _make_ihex_image([(0x00000000, b"\x22" * 16)])
    target = TargetInfo(backend="sbl", chip_name=CC2652P7.name, flash_size=CC2652P7.flash_size, profile=CC2652P7)
    transport = MemoryTransport()
    backend = SblBackend()
    async with transport:
        erase_fn: Callable[..., Awaitable[None]] = backend.erase
        for bad_mode in ("none", "bogus"):
            with pytest.raises(ValueError, match="Unsupported erase mode"):
                await erase_fn(transport, target, image, mode=bad_mode)
        assert transport.tx_bytes() == b""


async def test_flash_session_erase_mode_forwarding_and_invalid_rejected() -> None:
    image = FirmwareImage.from_bytes(b"\x01\x02\x03\x04", format=FirmwareFormat.RAW_BIN)
    reg = BackendRegistry()
    rec = _RecordingBackend()
    reg.register(rec)

    transport_img = MemoryTransport()
    transport_img.feed_rx(b"OK")
    stages_img: list[Stage] = []
    async with transport_img:
        session = FlashSession(transport_img, backends=reg)
        await session.flash(
            image,
            backend="rec",
            entry_mode="bootloader_only",
            erase="image",
            on_progress=lambda ev: stages_img.append(ev.stage),
        )
    assert rec.erase_modes == ["image"]
    assert Stage.ERASE in stages_img

    transport_bad = MemoryTransport()
    async with transport_bad:
        session = FlashSession(transport_bad, backends=reg)
        flash_fn: Callable[..., Awaitable[object]] = session.flash
        with pytest.raises(ValueError, match="Unsupported erase mode"):
            await flash_fn(image, backend="rec", entry_mode="bootloader_only", erase="none")


async def test_slzb_os_reset_reconnects_tcp_transport_after_server_drop() -> None:
    """When SLZB-OS drops the raw TCP socket during ZB_BSL, TcpTransport transparently reconnects."""
    conn_count = 0
    first_writer: asyncio.StreamWriter | None = None
    first_connected = asyncio.Event()
    second_received = bytearray()

    async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal conn_count, first_writer
        conn_count += 1
        if conn_count == 1:
            first_writer = writer
            first_connected.set()
            # Keep first connection open until HTTP ZB_BSL triggers a drop.
            await reader.read(16)
            return
        data = await reader.readexactly(4)
        second_received.extend(data)
        writer.write(b"OK")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(_handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    class _DroppingSlzbOsReset(SlzbOsReset):
        async def _send_request(self, request: SlzbHttpRequest) -> tuple[int, bytes]:
            del request
            # Simulate SLZB-OS dropping the raw :6638 TCP connection during ZB_BSL.
            async with asyncio.timeout(2.0):
                await first_connected.wait()
            if first_writer is not None:
                first_writer.close()
                await first_writer.wait_closed()
            return 200, b'{"ok":true}'

    reset = _DroppingSlzbOsReset(
        "127.0.0.1",
        api_version=SlzbOsApiVersion.V3,
        settle_s=0.05,
    )
    reg = BackendRegistry()
    rec = _RecordingBackend()
    reg.register(rec)
    image = FirmwareImage.from_bytes(b"\xde\xad\xbe\xef", format=FirmwareFormat.RAW_BIN)

    try:
        async with TcpTransport("127.0.0.1", port) as tcp:
            assert tcp.is_connected is True
            session = FlashSession(tcp, reset=reset, backends=reg)
            result = await session.flash(image, backend="rec", entry_mode="hardware_only")
            assert result.bytes_written == 4
    finally:
        server.close()
        await server.wait_closed()

    assert conn_count == 2
    assert bytes(second_received) == b"SYNC"
    assert rec.connect_calls == 1


def test_transport_from_url_dispatch() -> None:
    tcp_sock = transport_from_url("socket://192.0.2.10:6638", connect_timeout=3.0)
    assert isinstance(tcp_sock, TcpTransport)
    assert (tcp_sock.host, tcp_sock.port) == ("192.0.2.10", 6638)

    tcp_uri = transport_from_url("tcp://127.0.0.1:6638")
    assert isinstance(tcp_uri, TcpTransport)
    assert (tcp_uri.host, tcp_uri.port) == ("127.0.0.1", 6638)

    ser_dev = transport_from_url("/dev/serial/by-id/usb-SMLIGHT_SLZB-07", baudrate=460800, rtscts=True)
    assert isinstance(ser_dev, SerialTransport)
    assert (ser_dev.url, ser_dev.baudrate, ser_dev.rtscts) == (
        "/dev/serial/by-id/usb-SMLIGHT_SLZB-07",
        460800,
        True,
    )

    ser_path = transport_from_url(Path("/dev/ttyUSB0"))
    assert isinstance(ser_path, SerialTransport)
    assert ser_path.url == os.fspath(Path("/dev/ttyUSB0"))

    ser_com = transport_from_url("COM7", baudrate=115200)
    assert isinstance(ser_com, SerialTransport)
    assert ser_com.url == "COM7"

    with pytest.raises(ValueError, match="non-empty"):
        transport_from_url("   ")


def test_flash_sync_succeeds_and_closes_transport_on_error(tmp_path: Path) -> None:
    fw_path = tmp_path / "app.bin"
    fw_path.write_bytes(b"\xaa\xbb\xcc\xdd")

    reg = BackendRegistry()
    reg.register(_RecordingBackend())
    transport = MemoryTransport()
    transport.feed_rx(b"OK")
    events: list[ProgressEvent] = []

    res = flash_sync(
        transport,
        fw_path,
        backend="rec",
        backends=reg,
        entry_mode="bootloader_only",
        erase="image",
        on_progress=events.append,
    )
    assert res.bytes_written == 4
    assert transport.is_open is False
    assert any(ev.stage is Stage.ERASE for ev in events)

    # Transport must still be closed on failure.
    reg_fail = BackendRegistry()
    reg_fail.register(_RecordingBackend(fail_write=True))
    transport_fail = MemoryTransport()
    transport_fail.feed_rx(b"OK")
    with pytest.raises(FlashWriteError, match="injected write failure"):
        flash_sync(
            transport_fail,
            fw_path,
            backend="rec",
            backends=reg_fail,
            entry_mode="bootloader_only",
        )
    assert transport_fail.is_open is False


async def test_flash_sync_rejects_active_event_loop_and_works_in_thread() -> None:
    reg = BackendRegistry()
    reg.register(_RecordingBackend())
    image = FirmwareImage.from_bytes(b"\x01\x02\x03\x04", format=FirmwareFormat.RAW_BIN)
    transport = MemoryTransport()
    transport.feed_rx(b"OK")

    with pytest.raises(RuntimeError, match=r"active asyncio event loop.*asyncio\.to_thread"):
        flash_sync(transport, image, backend="rec", backends=reg, entry_mode="bootloader_only")

    res = await asyncio.to_thread(
        flash_sync,
        transport,
        image,
        backend="rec",
        backends=reg,
        entry_mode="bootloader_only",
    )
    assert res.bytes_written == 4


def test_sync_session_lifecycle_multi_step_and_cross_thread(tmp_path: Path) -> None:
    import concurrent.futures

    fw_path = tmp_path / "app.bin"
    fw_path.write_bytes(b"\xde\xad\xbe\xef")

    reg = BackendRegistry()
    reg.register(_RecordingBackend())
    transport = MemoryTransport()
    transport.feed_rx(b"OK")

    url_sess = SyncSession("socket://192.0.2.1:6638")
    assert isinstance(url_sess.transport, TcpTransport)
    assert url_sess.is_open is False
    url_sess.close()
    url_sess.close()  # idempotent when never opened

    with SyncSession(transport, backends=reg, probes=ProbeRegistry()) as sess:
        assert sess.is_open
        assert sess.open() is sess  # idempotent while open
        assert transport.is_open

        # Multi-step operations on the same background event loop, including from another thread.
        assert sess.probe_application(timeout=0.01) is None

        async def _get_loop() -> asyncio.AbstractEventLoop:
            return asyncio.get_running_loop()

        loop_a = sess.run(_get_loop())
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            loop_b = pool.submit(sess.run, _get_loop()).result()
        assert loop_a is loop_b

        res = sess.flash(fw_path, backend="rec", entry_mode="bootloader_only")
        assert res.bytes_written == 4

        # Spawn a lingering task on the loop to verify close() cancels pending tasks cleanly.
        async def _spawn_sleeper() -> asyncio.Task[None]:
            return asyncio.create_task(asyncio.sleep(60))

        sleeper = sess.run(_spawn_sleeper())

    assert sleeper.cancelled()
    assert (sess.is_open, transport.is_open) == (False, False)
    with pytest.raises(TransportError, match="closed"):
        sess.open()
    with pytest.raises(TransportError, match="not open"):
        sess.run(asyncio.sleep(0))


def test_sync_session_close_from_loop_thread() -> None:
    transport = MemoryTransport()
    sess = SyncSession(transport)
    sess.open()
    thread = sess._thread
    assert thread is not None

    async def _close_from_loop() -> None:
        with pytest.raises(RuntimeError, match="own event-loop thread"):
            sess.run(asyncio.sleep(0))
        sess.close()
        assert sess._close_task is not None
        await asyncio.sleep(0)

    sess.run(_close_from_loop())
    thread.join(timeout=1.0)
    assert thread.is_alive() is False
    assert transport.is_open is False
    assert sess._close_task is None

    # Failing transport.close() when invoked from the loop thread still stops the loop cleanly.
    class _FailingLoopCloseTransport(MemoryTransport):
        async def close(self, *, clear_lines: bool = False) -> None:
            del clear_lines
            raise TransportError("loop close failed")

    fail_sess = SyncSession(_FailingLoopCloseTransport())
    fail_sess.open()
    fail_thread = fail_sess._thread
    assert fail_thread is not None

    async def _fail_close_from_loop() -> None:
        fail_sess.close()
        await asyncio.sleep(0)

    fail_sess.run(_fail_close_from_loop())
    fail_thread.join(timeout=1.0)
    assert fail_thread.is_alive() is False
    assert fail_sess._close_task is None


def test_sync_session_open_serialization_hides_unopened_transport() -> None:
    import threading

    entered_open = threading.Event()
    release_open = threading.Event()

    class _SlowOpenTransport(MemoryTransport):
        async def open(self) -> None:
            entered_open.set()
            await asyncio.to_thread(release_open.wait, 2.0)
            await super().open()

    sess = SyncSession(_SlowOpenTransport())
    open_errors: list[BaseException] = []

    def _opener() -> None:
        try:
            sess.open()
        except BaseException as err:
            open_errors.append(err)

    t1 = threading.Thread(target=_opener)
    t1.start()
    assert entered_open.wait(timeout=1.0)

    # While transport.open() is still pending, is_open is False and run() rejects callers.
    assert bool(sess.is_open) is False
    with pytest.raises(TransportError, match="not open"):
        sess.run(asyncio.sleep(0))

    # A second concurrent open() waits for the first open() rather than returning prematurely.
    second_done = threading.Event()

    def _second_opener() -> None:
        sess.open()
        second_done.set()

    t2 = threading.Thread(target=_second_opener)
    t2.start()
    assert second_done.wait(timeout=0.05) is False

    release_open.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert not open_errors
    assert second_done.is_set()
    assert bool(sess.is_open) is True
    sess.close()

    # Closing while transport.open() completes makes open() fail with TransportError.
    class _CloseDuringOpenTransport(MemoryTransport):
        async def open(self) -> None:
            await super().open()
            race_sess.close()

    race_sess = SyncSession(_CloseDuringOpenTransport())
    with pytest.raises(TransportError, match="closed"):
        race_sess.open()
    assert bool(race_sess.is_open) is False


def test_sync_session_error_paths_and_close_cleanup() -> None:
    class _FailingTransport(MemoryTransport):
        def __init__(self, *, fail_open: bool = False, fail_close: bool = False) -> None:
            super().__init__()
            self._fail_open = fail_open
            self._fail_close = fail_close

        async def open(self) -> None:
            if self._fail_open:
                raise TransportError("open failed")
            await super().open()

        async def close(self, *, clear_lines: bool = False) -> None:
            if self._fail_close:
                raise TransportError("close failed")
            await super().close(clear_lines=clear_lines)

    unopened = SyncSession(MemoryTransport())
    with pytest.raises(TransportError, match="not open"):
        unopened.run(asyncio.sleep(0))

    fail_open = SyncSession(_FailingTransport(fail_open=True))
    with pytest.raises(TransportError, match="open failed"):
        fail_open.open()
    assert fail_open.is_open is False

    fail_close = SyncSession(_FailingTransport(fail_close=True))
    fail_close.open()
    assert fail_close.is_open is True
    fail_close.close()
    assert fail_close.is_open is False


def test_firmware_image_segments_rejects_elf() -> None:
    elf_bytes = b"\x7fELF" + b"\x00" * 60
    img = FirmwareImage.from_bytes(elf_bytes)
    assert img.format is FirmwareFormat.ELF
    with pytest.raises(ImageError, match="ELF container"):
        img.segments()


def test_slzb07_reset_pattern_pulses_nrst_with_nboot_high() -> None:
    assert len(SLZB07_RESET_PATTERN) == 3
    assert dict(SLZB07_RESET_PATTERN[0].pins) == {4: True, 5: True}
    assert SLZB07_RESET_PATTERN[0].delay_s == 0.05
    assert dict(SLZB07_RESET_PATTERN[1].pins) == {4: False, 5: True}
    assert SLZB07_RESET_PATTERN[1].delay_s == 0.1
    assert dict(SLZB07_RESET_PATTERN[2].pins) == {4: True, 5: True}
    assert SLZB07_RESET_PATTERN[2].delay_s == 0.0

    strategy = Cp210xReset(chip="/dev/gpiochip0", steps=SLZB07_RESET_PATTERN)
    assert strategy.name == "cp210x_gpio"


async def test_wire_tap_wrapped_tcp_transport_reconnects_on_slzb_os_reset() -> None:
    """TCP reconnect works transparently when TcpTransport is wrapped in WireTapTransport."""
    conn_count = 0
    first_writer: asyncio.StreamWriter | None = None
    first_connected = asyncio.Event()

    async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal conn_count, first_writer
        conn_count += 1
        if conn_count == 1:
            first_writer = writer
            first_connected.set()
            await reader.read(16)
            return
        data = await reader.readexactly(4)
        assert data == b"SYNC"
        writer.write(b"OK")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(_handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    class _DroppingSlzbOsReset(SlzbOsReset):
        async def _send_request(self, request: SlzbHttpRequest) -> tuple[int, bytes]:
            del request
            async with asyncio.timeout(2.0):
                await first_connected.wait()
            if first_writer is not None:
                first_writer.close()
                await first_writer.wait_closed()
            return 200, b'{"ok":true}'

    reset = _DroppingSlzbOsReset("127.0.0.1", api_version=SlzbOsApiVersion.V3, settle_s=0.05)
    reg = BackendRegistry()
    rec = _RecordingBackend()
    reg.register(rec)
    image = FirmwareImage.from_bytes(b"\xde\xad\xbe\xef", format=FirmwareFormat.RAW_BIN)
    tx_log = bytearray()
    rx_log = bytearray()

    try:
        async with WireTapTransport(
            TcpTransport("127.0.0.1", port),
            on_tx=tx_log.extend,
            on_rx=rx_log.extend,
        ) as tapped:
            assert tapped.is_connected is True
            session = FlashSession(tapped, reset=reset, backends=reg)
            result = await session.flash(image, backend="rec", entry_mode="hardware_only")
            assert result.bytes_written == 4
    finally:
        server.close()
        await server.wait_closed()

    assert conn_count == 2
    assert bytes(tx_log) == b"SYNC"
    assert bytes(rx_log) == b"OK"
    assert rec.connect_calls == 1


async def test_flash_session_auto_fallback_after_tcp_reconnect() -> None:
    """TCP drop during connect() -> reconnect -> target in app mode -> app-probe fallback succeeds."""
    conn_count = 0
    in_bootloader = False

    async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal conn_count, in_bootloader
        conn_count += 1
        if conn_count == 1:
            # Drop immediately on first byte to simulate mid-connect TCP drop.
            await reader.read(4)
            writer.close()
            await writer.wait_closed()
            return
        # Connection 2: start in application mode, then switch to bootloader on b"BOOT".
        while True:
            cmd = await reader.read(4)
            if not cmd:
                break
            if cmd == b"SYNC":
                writer.write(b"OK" if in_bootloader else b"NO")
            elif cmd == b"PROB":
                writer.write(b"AP")
            elif cmd == b"BOOT":
                in_bootloader = True
                writer.write(b"BL")
            await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(_handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    class _AppAwareBackend(_RecordingBackend):
        async def connect(self, transport: ByteTransport) -> None:
            self.connect_calls += 1
            await transport.write(b"SYNC")
            reply = await transport.read_exact(2, timeout=1.0)
            if reply != b"OK":
                raise BootloaderEntryError(f"Expected bootloader OK, got {reply!r}")

    class _FakeAppProbe:
        name: str = "fake_app"
        default_baudrates: tuple[int, ...] = (115200,)

        async def probe(self, transport: ByteTransport, *, timeout: float = 1.0) -> AppInfo | None:
            await transport.write(b"PROB")
            reply = await transport.read_exact(2, timeout=timeout)
            if reply == b"AP":
                return AppInfo(protocol="fake_app", bootloader_backend="rec")
            return None

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            await transport.write(b"BOOT")
            reply = await transport.read_exact(2, timeout=1.0)
            assert reply == b"BL"
            return None

    backends = BackendRegistry()
    backend = _AppAwareBackend()
    backends.register(backend)
    probes = ProbeRegistry()
    probes.register(_FakeAppProbe())
    image = FirmwareImage.from_bytes(b"\x01\x02\x03\x04", format=FirmwareFormat.RAW_BIN)

    try:
        async with TcpTransport("127.0.0.1", port) as tcp:
            session = FlashSession(tcp, backends=backends, probes=probes)
            result = await session.flash(image, backend="rec", entry_mode="auto")
            assert result.bytes_written == 4
            assert result.probe is not None
            assert result.probe.entered_bootloader is True
    finally:
        server.close()
        await server.wait_closed()

    assert conn_count == 2
    assert in_bootloader is True
    # 1: initial connect (dropped), 2: post-reconnect connect (app mode -> BootloaderEntryError),
    # 3: post-app-probe connect (bootloader mode -> OK).
    assert backend.connect_calls == 3


class ChunkedMemoryTransport(MemoryTransport):
    """MemoryTransport whose read() yields at most *chunk* bytes per event-loop turn."""

    def __init__(
        self,
        *,
        chunk: int = 1,
        baudrate: int = 115200,
        dtr: bool = False,
        rts: bool = False,
        on_write: Callable[[bytes], bytes | None] | None = None,
    ) -> None:
        super().__init__(baudrate=baudrate, dtr=dtr, rts=rts, on_write=on_write)
        if chunk <= 0:
            raise ValueError(f"chunk must be positive, got {chunk!r}")
        self._chunk = chunk
        self.read_calls = 0

    async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
        self._require_open()
        await asyncio.sleep(0)
        self.read_calls += 1
        limit = self._chunk if n < 0 else min(n, self._chunk)
        return await self._rx.read(limit, timeout=timeout)

    async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        self._require_open()
        buf = bytearray()
        async with asyncio.timeout(timeout):
            while len(buf) < n:
                part = await self.read(n - len(buf))
                if not part:
                    raise TransportError(f"Unexpected EOF: expected {n} bytes, got {len(buf)}")
                buf.extend(part)
        return bytes(buf)


async def test_chunked_1byte_reads_smoke_sbl_gecko_esp() -> None:
    """SBL, Gecko, and ESP backends all handle 1-byte fragmented reads cleanly."""
    # 1. SBL: connect + get_chip_id
    sbl_buf = bytearray()

    def _sbl_responder(tx: bytes) -> bytes | None:
        sbl_buf.extend(tx)
        out = bytearray()
        while sbl_buf:
            if sbl_buf[:2] == b"\x55\x55":
                del sbl_buf[:2]
                out.extend(SBL_ACK)
            elif sbl_buf[:2] == SBL_ACK:
                del sbl_buf[:2]
            else:
                size = sbl_buf[0]
                if len(sbl_buf) < size:
                    break
                payload, consumed = decode_packet(bytes(sbl_buf[:size]))
                del sbl_buf[:consumed]
                if payload[0] == int(SblCommand.GET_CHIP_ID):
                    chip_id_raw = struct.pack(">I", 0x3202F000)
                    out.extend(SBL_ACK + encode_packet(chip_id_raw[0], chip_id_raw[1:]))
                elif payload[0] == int(SblCommand.GET_STATUS):
                    out.extend(_sbl_ack_and_status(SblStatus.SUCCESS))
        return bytes(out) if out else None

    async with ChunkedMemoryTransport(chunk=1, on_write=_sbl_responder) as sbl_tx:
        sbl = SblBackend(sync_timeout=1.0, ack_timeout=1.0, response_timeout=1.0)
        await sbl.connect(sbl_tx)
        chip_id = await sbl.get_chip_id(sbl_tx)
        assert chip_id == 0x3202F000
        assert sbl_tx.read_calls >= 10

    # 2. Gecko: connect + write (2 XMODEM blocks)
    gecko_state = "menu"
    gecko_pkt_buf = bytearray()
    gecko_received = bytearray()

    def _gecko_responder(tx: bytes) -> bytes | None:
        nonlocal gecko_state
        if gecko_state == "menu":
            if tx == b"\n":
                return b"\r\nGecko Bootloader v2.0.0\r\n1. upload gbl\r\n2. run\r\nBL > "
            if tx == GECKO_MENU_UPLOAD_GBL:
                gecko_state = "xmodem"
                gecko_pkt_buf.clear()
                return b"\r\nbegin upload\r\nC"
            return None
        if tx == bytes([XMODEM_EOT]) and not gecko_pkt_buf:
            gecko_state = "menu"
            return bytes([XMODEM_ACK]) + b"\r\nSerial upload complete\r\nBL > "
        gecko_pkt_buf.extend(tx)
        if len(gecko_pkt_buf) < XMODEM_PACKET_SIZE:
            return None
        raw_pkt = bytes(gecko_pkt_buf[:XMODEM_PACKET_SIZE])
        del gecko_pkt_buf[:XMODEM_PACKET_SIZE]
        pkt = decode_xmodem_packet(raw_pkt)
        gecko_received.extend(pkt.data)
        return bytes([XMODEM_ACK])

    gbl_payload = bytes((i * 19 + 7) & 0xFF for i in range(160))
    gecko_image = FirmwareImage.from_bytes(gbl_payload, format=FirmwareFormat.RAW_BIN)
    gecko_target = TargetInfo(backend="gecko", chip_name="EFR32MG24", flash_size=0x180000)
    async with ChunkedMemoryTransport(chunk=1, on_write=_gecko_responder) as gecko_tx:
        gecko = GeckoBackend()
        await gecko.connect(gecko_tx)
        await gecko.write(gecko_tx, gecko_target, gecko_image)
        assert gecko_received[: len(gbl_payload)] == gbl_payload
        assert gecko_tx.read_calls >= 50

    # 3. ESP: connect + identify (ESP32-S3 + 4 MiB SPI flash)
    esp_deframer = SlipDeframer()
    esp_regs: dict[int, int] = {}

    def _esp_reply(cmd: int, *, value: int = 0, status: int = 0, error: int = 0) -> bytes:
        body = bytes((status, error, 0, 0))
        return slip_encode(struct.pack("<BBHI", 0x01, cmd, len(body), value) + body)

    def _esp_responder(tx: bytes) -> bytes | None:
        out = bytearray()
        for frame in esp_deframer.feed(tx):
            if len(frame) < 8:
                continue
            _direction, cmd, size, _csum = struct.unpack_from("<BBHI", frame, 0)
            payload = frame[8 : 8 + size]
            if cmd == int(EspCommand.SYNC):
                out.extend(_esp_reply(cmd))
            elif cmd == int(EspCommand.READ_REG):
                (addr,) = struct.unpack("<I", payload)
                val = 0x00000009 if addr == CHIP_DETECT_MAGIC_REG_ADDR else esp_regs.get(addr, 0)
                out.extend(_esp_reply(cmd, value=val))
            elif cmd == int(EspCommand.GET_SECURITY_INFO):
                out.extend(_esp_reply(cmd, status=1, error=0x05))
            elif cmd == int(EspCommand.WRITE_REG):
                addr, value, _mask, _delay = struct.unpack("<IIII", payload)
                esp_regs[addr] = value
                if addr == 0x60002000 and (value & (1 << 18)):
                    if (esp_regs.get(0x60002020, 0) & 0xFF) == 0x9F:
                        esp_regs[0x60002058] = 0x1640EF
                    esp_regs[addr] = 0
                out.extend(_esp_reply(cmd))
            elif cmd in (int(EspCommand.SPI_ATTACH), int(EspCommand.SPI_SET_PARAMS)):
                out.extend(_esp_reply(cmd))
        return bytes(out) if out else None

    async with ChunkedMemoryTransport(chunk=1, on_write=_esp_responder) as esp_tx:
        esp = EspBackend(sync_timeout=1.0, command_timeout=1.0, allow_default_stub=False)
        await esp.connect(esp_tx)
        target = await esp.identify(esp_tx)
        assert target.chip_name == "ESP32-S3"
        assert target.flash_size == 4 * 1024 * 1024
        assert esp_tx.read_calls >= 50
