# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for GeckoBackend over MemoryTransport."""

from __future__ import annotations

import asyncio
import struct
import zlib

import pytest
from conftest import FailingMemoryTransport
from sparsehex import SparseHex
from wirespec import FirmwareFormat
from wirespec.efr32 import EFR32MG21, EFR32MG24, Gbl3TagId
from wirespec.xmodem import (
    GECKO_MENU_RUN,
    GECKO_MENU_UPLOAD_GBL,
    XMODEM_ACK,
    XMODEM_CAN,
    XMODEM_EOT,
    XMODEM_NAK,
    XMODEM_PACKET_SIZE,
    decode_xmodem_packet,
)

from flashio import (
    GECKO_CRASH_MARKER,
    BackendRegistry,
    BootloaderBackend,
    BootloaderEntryError,
    FirmwareImage,
    FlashSession,
    FlashWriteError,
    ImageValidationError,
    MemoryTransport,
    ProgressEvent,
    Stage,
    TargetInfo,
    detect_crash_loop,
)
from flashio.backends.gecko import GeckoBackend
from flashio.probes import GeckoBootloaderProbe

_GECKO_MENU = b"\r\nGecko Bootloader v2.0.0\r\n1. upload gbl\r\n2. run\r\n3. ebl info\r\nBL > "


def _build_valid_gbl3(
    *,
    address: int = EFR32MG24.app_start,
    payload_size: int = 300,
) -> bytes:
    """Build a minimal valid GBLv3 image accepted by both wirespec and pygbl."""
    header_payload = struct.pack("<II", 0x03000000, 0x00000000)
    app_data = bytes((idx * 37 + 13) & 0xFF for idx in range(payload_size))
    prog_payload = struct.pack("<I", address) + app_data
    body = (
        struct.pack("<II", Gbl3TagId.HEADER, len(header_payload))
        + header_payload
        + struct.pack("<II", Gbl3TagId.PROG, len(prog_payload))
        + prog_payload
        + struct.pack("<II", Gbl3TagId.END, 4)
    )
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


class _FakeGeckoBootloader:
    """Deterministic in-memory Silicon Labs Gecko Bootloader UART responder."""

    def __init__(
        self,
        *,
        cold_banner: bool = True,
        banner_on_second_prompt: bool = True,
        nak_blocks: dict[int, int] | None = None,
        can_on_block: int | None = None,
        nak_eot_count: int = 0,
        upload_status_reply: bytes = b"\r\nSerial upload complete\r\nBL > ",
    ) -> None:
        self._cold_banner = cold_banner
        self._banner_on_second_prompt = banner_on_second_prompt
        self._nak_remaining: dict[int, int] = dict(nak_blocks or {})
        self._can_on_block = can_on_block
        self._nak_eot_remaining = nak_eot_count
        self._upload_status_reply = upload_status_reply

        self._state = "menu"
        self._prompt_count = 0
        self._expected_block = 1
        self._packet_buf = bytearray()

        self.received_blocks: list[int] = []
        self.received_data = bytearray()
        self.upload_started = False
        self.run_called = False
        self.can_received = False

    def handle_tx(self, data: bytes) -> bytes | None:
        if self._state == "menu":
            if data == b"\n":
                self._prompt_count += 1
                if self._prompt_count == 1 and self._cold_banner:
                    return _GECKO_MENU
                if self._prompt_count >= 2 and self._banner_on_second_prompt:
                    return _GECKO_MENU
                return b"\r\nBL > "
            if data == GECKO_MENU_UPLOAD_GBL:
                self.upload_started = True
                self._state = "xmodem"
                self._expected_block = 1
                self._packet_buf.clear()
                return b"\r\nbegin upload\r\nC"
            if data == GECKO_MENU_RUN:
                self.run_called = True
                self._state = "running"
                return b"\r\n"
            return None

        if self._state == "xmodem":
            if data == bytes([XMODEM_CAN, XMODEM_CAN]):
                self.can_received = True
                self._state = "menu"
                return b"\r\nSerial upload aborted\r\nBL > "

            if data == bytes([XMODEM_EOT]) and not self._packet_buf:
                if self._nak_eot_remaining > 0:
                    self._nak_eot_remaining -= 1
                    return bytes([XMODEM_NAK])
                self._state = "menu"
                return bytes([XMODEM_ACK]) + self._upload_status_reply

            self._packet_buf.extend(data)
            if len(self._packet_buf) < XMODEM_PACKET_SIZE:
                return None

            raw_pkt = bytes(self._packet_buf[:XMODEM_PACKET_SIZE])
            del self._packet_buf[:XMODEM_PACKET_SIZE]
            pkt = decode_xmodem_packet(raw_pkt)

            if self._can_on_block is not None and len(self.received_blocks) + 1 == self._can_on_block:
                self._state = "menu"
                return bytes([XMODEM_CAN])

            if pkt.block_num != self._expected_block:
                return bytes([XMODEM_NAK])

            block_index = len(self.received_blocks) + 1
            if self._nak_remaining.get(block_index, 0) > 0:
                self._nak_remaining[block_index] -= 1
                return bytes([XMODEM_NAK])

            self.received_blocks.append(pkt.block_num)
            self.received_data.extend(pkt.data)
            self._expected_block = (self._expected_block + 1) & 0xFF
            return bytes([XMODEM_ACK])

        return None


def _session_with_gecko(
    transport: MemoryTransport,
    backend: GeckoBackend | None = None,
) -> FlashSession:
    registry = BackendRegistry()
    registry.register(GeckoBackend() if backend is None else backend)
    return FlashSession(transport, backends=registry)


def test_constructor_validation_and_protocol() -> None:
    backend = GeckoBackend()
    assert isinstance(backend, BootloaderBackend)
    assert backend.name == "gecko"

    for bad_timeout in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="prompt_timeout"):
            GeckoBackend(prompt_timeout=bad_timeout)
        with pytest.raises(ValueError, match="xmodem_timeout"):
            GeckoBackend(xmodem_timeout=bad_timeout)
        with pytest.raises(ValueError, match="upload_timeout"):
            GeckoBackend(upload_timeout=bad_timeout)

    with pytest.raises(ValueError, match="prompt_timeout"):
        GeckoBackend(prompt_timeout=True)
    with pytest.raises(ValueError, match="max_retries"):
        GeckoBackend(max_retries=0)
    with pytest.raises(ValueError, match="max_retries"):
        GeckoBackend(max_retries=-3)
    with pytest.raises(ValueError, match="max_retries"):
        GeckoBackend(max_retries=True)


async def test_connect_and_identify_cold_banner() -> None:
    target_sim = _FakeGeckoBootloader(cold_banner=True)
    backend = GeckoBackend(prompt_timeout=0.5)

    async with MemoryTransport(on_write=target_sim.handle_tx) as transport:
        await backend.connect(transport)
        info = await backend.identify(transport)

    assert info == TargetInfo(
        backend="gecko",
        chip_name="EFR32",
        flash_size=0,
        profile=None,
        bootloader_version="2.0.0",
        metadata={"banner": "Gecko Bootloader v2.0.0"},
    )
    assert transport.tx_history == [b"\n"]


async def test_connect_and_identify_already_at_prompt() -> None:
    target_sim = _FakeGeckoBootloader(cold_banner=False, banner_on_second_prompt=True)
    backend = GeckoBackend(prompt_timeout=0.5)

    async with MemoryTransport(on_write=target_sim.handle_tx) as transport:
        await backend.connect(transport)
        info = await backend.identify(transport)

    assert info.bootloader_version == "2.0.0"
    assert info.metadata == {"banner": "Gecko Bootloader v2.0.0"}
    assert transport.tx_history == [b"\n", b"\n"]


async def test_identify_without_banner_returns_none_version() -> None:
    target_sim = _FakeGeckoBootloader(cold_banner=False, banner_on_second_prompt=False)
    backend = GeckoBackend(prompt_timeout=0.5)

    async with MemoryTransport(on_write=target_sim.handle_tx) as transport:
        await backend.connect(transport)
        info = await backend.identify(transport)

    assert info.bootloader_version is None
    assert info.metadata == {}


async def test_connect_timeout_and_eof_raise_bootloader_entry_error() -> None:
    backend = GeckoBackend(prompt_timeout=0.05)

    async with MemoryTransport() as transport:
        with pytest.raises(BootloaderEntryError, match="Timeout"):
            await backend.connect(transport)

    async with MemoryTransport() as transport:
        transport.feed_eof()
        with pytest.raises(BootloaderEntryError, match="closed"):
            await backend.connect(transport)


async def test_validate_rejects_non_gbl_and_truncated_gbl_before_upload() -> None:
    target_sim = _FakeGeckoBootloader(cold_banner=True)
    backend = GeckoBackend(prompt_timeout=0.5)

    raw_bin = FirmwareImage.from_bytes(b"\xde\xad\xbe\xef" * 32)
    assert raw_bin.format == FirmwareFormat.RAW_BIN

    sh = SparseHex()
    sh.put_bytes(0x0000, b"\x11\x22\x33\x44")
    ihex_img = FirmwareImage.from_bytes(sh.to_bytes())
    assert ihex_img.format == FirmwareFormat.IHEX

    valid_gbl = _build_valid_gbl3(payload_size=64)
    truncated_gbl = FirmwareImage.from_bytes(valid_gbl[:-10])
    empty_img = FirmwareImage.from_bytes(b"")

    for bad_img in (empty_img, raw_bin, ihex_img, truncated_gbl):
        async with MemoryTransport(on_write=target_sim.handle_tx) as transport:
            session = _session_with_gecko(transport, backend)
            with pytest.raises(ImageValidationError):
                await session.flash(bad_img, backend="gecko", entry_mode="bootloader_only")

    assert not target_sim.upload_started
    assert not target_sim.run_called


def test_validate_gbl3_against_efr32_profile_and_force_override() -> None:
    backend = GeckoBackend()
    profile_target = TargetInfo(
        backend="gecko",
        chip_name=EFR32MG24.name,
        flash_size=EFR32MG24.flash_size,
        profile=EFR32MG24,
    )

    good_img = FirmwareImage.from_bytes(_build_valid_gbl3(address=EFR32MG24.app_start, payload_size=64))
    backend.validate(profile_target, good_img)

    # Address inside bootloader region violates EFR32MG24 app_start bound.
    bad_addr_img = FirmwareImage.from_bytes(_build_valid_gbl3(address=EFR32MG24.flash_base, payload_size=64))
    with pytest.raises(ImageValidationError, match="outside app region"):
        backend.validate(profile_target, bad_addr_img, force=False)

    # force=True bypasses chip-bound validation while still validating GBL container structure.
    backend.validate(profile_target, bad_addr_img, force=True)


async def test_full_flash_session_multi_block_wraparound_nak_retry_and_progress() -> None:
    # > 256 XMODEM blocks (> 32,768 bytes) to exercise 255 -> 0 -> 1 block number wrap-around.
    gbl_bytes = _build_valid_gbl3(payload_size=33_100)
    image = FirmwareImage.from_bytes(gbl_bytes)
    assert image.format == FirmwareFormat.GBL3

    target_sim = _FakeGeckoBootloader(
        cold_banner=True,
        nak_blocks={1: 1, 256: 2},
        nak_eot_count=1,
    )
    backend = GeckoBackend(prompt_timeout=1.0, xmodem_timeout=1.0, upload_timeout=2.0, max_retries=5)
    events: list[ProgressEvent] = []

    async with MemoryTransport(on_write=target_sim.handle_tx) as transport:
        session = _session_with_gecko(transport, backend)
        result = await session.flash(
            image,
            backend="gecko",
            entry_mode="bootloader_only",
            on_progress=events.append,
        )

    assert result.target.backend == "gecko"
    assert result.target.bootloader_version == "2.0.0"
    assert result.bytes_written == len(gbl_bytes)
    assert result.verified is True
    assert target_sim.upload_started is True
    assert target_sim.run_called is True

    # Verify block wrap-around (1..255, 0, 1, ...) and exact image bytes received.
    assert len(target_sim.received_blocks) > 257
    assert target_sim.received_blocks[0] == 1
    assert target_sim.received_blocks[254] == 255
    assert target_sim.received_blocks[255] == 0
    assert target_sim.received_blocks[256] == 1
    assert bytes(target_sim.received_data[: len(gbl_bytes)]) == gbl_bytes

    stages_seen = {ev.stage for ev in events}
    assert stages_seen == {
        Stage.ENTRY,
        Stage.CONNECT,
        Stage.IDENTIFY,
        Stage.VALIDATE,
        Stage.ERASE,
        Stage.WRITE,
        Stage.VERIFY,
        Stage.RESET,
    }
    write_events = [ev for ev in events if ev.stage == Stage.WRITE]
    assert write_events[0] == ProgressEvent(Stage.WRITE, 0, len(gbl_bytes))
    assert write_events[-1] == ProgressEvent(Stage.WRITE, len(gbl_bytes), len(gbl_bytes))
    assert all(write_events[idx].current <= write_events[idx + 1].current for idx in range(len(write_events) - 1))


async def test_xmodem_can_abort_raises_flash_write_error() -> None:
    image = FirmwareImage.from_bytes(_build_valid_gbl3(payload_size=512))
    target_sim = _FakeGeckoBootloader(cold_banner=True, can_on_block=2)
    backend = GeckoBackend(prompt_timeout=0.5, xmodem_timeout=0.5, upload_timeout=0.5)

    async with MemoryTransport(on_write=target_sim.handle_tx) as transport:
        session = _session_with_gecko(transport, backend)
        with pytest.raises(FlashWriteError, match="CAN"):
            await session.flash(image, backend="gecko", entry_mode="bootloader_only")

    assert not target_sim.run_called


async def test_xmodem_max_retries_exceeded_sends_can_can() -> None:
    image = FirmwareImage.from_bytes(_build_valid_gbl3(payload_size=256))
    target_sim = _FakeGeckoBootloader(cold_banner=True, nak_blocks={1: 10})
    backend = GeckoBackend(prompt_timeout=0.5, xmodem_timeout=0.5, upload_timeout=0.5, max_retries=2)

    async with MemoryTransport(on_write=target_sim.handle_tx) as transport:
        session = _session_with_gecko(transport, backend)
        with pytest.raises(FlashWriteError, match="failed after 2 retries"):
            await session.flash(image, backend="gecko", entry_mode="bootloader_only")

    assert target_sim.can_received is True
    assert not target_sim.run_called


async def test_serial_upload_aborted_with_error_code_raises_flash_write_error() -> None:
    image = FirmwareImage.from_bytes(_build_valid_gbl3(payload_size=256))
    target_sim = _FakeGeckoBootloader(
        cold_banner=True,
        upload_status_reply=b"\r\nSerial upload aborted\r\nError 0x1002\r\nBL > ",
    )
    backend = GeckoBackend(prompt_timeout=0.5, xmodem_timeout=0.5, upload_timeout=0.5)

    async with MemoryTransport(on_write=target_sim.handle_tx) as transport:
        session = _session_with_gecko(transport, backend)
        with pytest.raises(FlashWriteError, match="0x1002"):
            await session.flash(image, backend="gecko", entry_mode="bootloader_only")

    assert not target_sim.run_called


async def test_write_timeout_waiting_for_c_raises_flash_write_error() -> None:
    image = FirmwareImage.from_bytes(_build_valid_gbl3(payload_size=128))
    backend = GeckoBackend(prompt_timeout=0.05, xmodem_timeout=0.05, upload_timeout=0.05)
    target = TargetInfo(backend="gecko", chip_name="EFR32", flash_size=0)

    async with MemoryTransport() as transport:
        with pytest.raises(FlashWriteError, match="'C'"):
            await backend.write(transport, target, image)


async def test_gecko_backend_maps_transport_and_os_errors_and_guards_can_abort() -> None:
    from flashio import TransportError

    image = FirmwareImage.from_bytes(_build_valid_gbl3(payload_size=128))
    backend = GeckoBackend(prompt_timeout=0.1, xmodem_timeout=0.1, upload_timeout=0.1, max_retries=1)
    target = TargetInfo(backend="gecko", chip_name="EFR32", flash_size=0)

    # connect(), identify(), write(), reset() map OSError / TransportError to typed errors.
    for exc in (BrokenPipeError("broken pipe"), TransportError("link down")):
        async with FailingMemoryTransport(exc) as tx:
            with pytest.raises(BootloaderEntryError, match="connect failed"):
                await backend.connect(tx)
            with pytest.raises(BootloaderEntryError, match="identify failed"):
                await backend.identify(tx)
            with pytest.raises(FlashWriteError, match="upload I/O failed"):
                await backend.write(tx, target, image)

    async with FailingMemoryTransport(BrokenPipeError("broken pipe")) as tx:
        with pytest.raises(TransportError, match="reset write failed"):
            await backend.reset(tx, target)

    # Broken pipe during best-effort CAN CAN abort must not mask retry-exhaustion FlashWriteError.
    target_sim = _FakeGeckoBootloader(cold_banner=True, nak_blocks={1: 10})
    async with FailingMemoryTransport(
        BrokenPipeError("pipe closed before CAN"),
        predicate=lambda raw: raw == bytes([XMODEM_CAN, XMODEM_CAN]),
        on_write=target_sim.handle_tx,
    ) as tx:
        with pytest.raises(FlashWriteError, match="failed after 1 retries"):
            await backend.write(tx, target, image)


async def test_gecko_upload_status_waits_for_bl_prompt_before_returning() -> None:
    backend = GeckoBackend(prompt_timeout=0.5, xmodem_timeout=0.5, upload_timeout=0.5)
    async with MemoryTransport() as transport:
        transport.feed_rx(b"\r\nSerial upload complete\r\n")

        async def _send_late_menu() -> None:
            await asyncio.sleep(0)
            transport.feed_rx(b"\r\nGecko Bootloader v2.05.02\r\n1. upload gbl\r\n2. run\r\nBL > ")

        task = asyncio.create_task(_send_late_menu())
        status = await backend._read_upload_status(transport)
        await task
        assert status.complete is True
        # Ensure the trailing prompt was already consumed rather than left behind for reset()
        assert len(transport._rx) == 0


async def test_gecko_upload_status_chunked_error_code_does_not_truncate() -> None:
    backend = GeckoBackend(prompt_timeout=0.5, xmodem_timeout=0.5, upload_timeout=0.5)
    async with MemoryTransport() as transport:
        transport.feed_rx(b"\r\nSerial upload aborted\r\nError 0x10")

        async def _send_remainder() -> None:
            await asyncio.sleep(0)
            transport.feed_rx(b"02\r\nBL > ")

        task = asyncio.create_task(_send_remainder())
        status = await backend._read_upload_status(transport)
        await task
        assert status.aborted is True
        assert status.error_code == 0x1002
        assert len(transport._rx) == 0


async def test_gecko_backend_banner_isolation_across_transports() -> None:
    from collections.abc import Callable

    def _make_responder(version: str) -> Callable[[bytes], bytes | None]:
        sim = _FakeGeckoBootloader(cold_banner=True)

        def _wrapped(data: bytes) -> bytes | None:
            reply = sim.handle_tx(data)
            if reply is not None:
                return reply.replace(b"v2.0.0", f"v{version}".encode("ascii"))
            return None

        return _wrapped

    backend = GeckoBackend(prompt_timeout=0.5)
    sim_c = _FakeGeckoBootloader(cold_banner=False, banner_on_second_prompt=False)

    async with (
        MemoryTransport(on_write=_make_responder("2.0.0")) as tx_a,
        MemoryTransport(on_write=_make_responder("2.4.1")) as tx_b,
        MemoryTransport(on_write=sim_c.handle_tx) as tx_c,
    ):
        await backend.connect(tx_a)
        await backend.connect(tx_b)

        info_a = await backend.identify(tx_a)
        info_b = await backend.identify(tx_b)
        info_c = await backend.identify(tx_c)

    assert info_a.bootloader_version == "2.0.0"
    assert info_b.bootloader_version == "2.4.1"
    assert info_c.bootloader_version is None


def test_gecko_validate_enforces_forbidden_tags_without_profile_and_expected_profile() -> None:
    def _build_gbl_with_tag(tag_id: Gbl3TagId) -> FirmwareImage:
        header_payload = struct.pack("<II", 0x03000000, 0x00000000)
        tag_payload = struct.pack("<II", 0x00000001, EFR32MG24.flash_base) + b"\xaa" * 16
        body = (
            struct.pack("<II", Gbl3TagId.HEADER, len(header_payload))
            + header_payload
            + struct.pack("<II", tag_id, len(tag_payload))
            + tag_payload
            + struct.pack("<II", Gbl3TagId.END, 4)
        )
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return FirmwareImage.from_bytes(body + struct.pack("<I", crc))

    no_profile_target = TargetInfo(backend="gecko", chip_name="EFR32", flash_size=0, profile=None)
    backend = GeckoBackend()

    for forbidden_tag in (Gbl3TagId.BOOTLOADER, Gbl3TagId.SE_UPGRADE):
        img = _build_gbl_with_tag(forbidden_tag)
        with pytest.raises(ImageValidationError, match="forbidden tag"):
            backend.validate(no_profile_target, img, force=False)
        backend.validate(no_profile_target, img, force=True)

    # expected_profile enforces chip flash bounds even when target.profile is None.
    scoped_backend = GeckoBackend(expected_profile=EFR32MG24)
    bad_addr_img = FirmwareImage.from_bytes(_build_valid_gbl3(address=EFR32MG24.flash_base, payload_size=64))
    with pytest.raises(ImageValidationError, match="outside app region"):
        scoped_backend.validate(no_profile_target, bad_addr_img)

    # Mismatch between target.profile and expected_profile is rejected.
    mg21_target = TargetInfo(
        backend="gecko",
        chip_name=EFR32MG21.name,
        flash_size=EFR32MG21.flash_size,
        profile=EFR32MG21,
    )
    good_mg24_img = FirmwareImage.from_bytes(_build_valid_gbl3(address=EFR32MG24.app_start, payload_size=64))
    with pytest.raises(ImageValidationError, match="does not match expected profile"):
        scoped_backend.validate(mg21_target, good_mg24_img)


async def test_gecko_write_progress_isolation_and_eot_exhaustion_can_can() -> None:
    image = FirmwareImage.from_bytes(_build_valid_gbl3(payload_size=256))
    target = TargetInfo(backend="gecko", chip_name="EFR32", flash_size=0)

    # 1. Caller progress callback OSError propagates directly rather than being wrapped as FlashWriteError.
    sim_ok = _FakeGeckoBootloader(cold_banner=True)
    backend = GeckoBackend(prompt_timeout=0.5, xmodem_timeout=0.5, upload_timeout=0.5)

    def _broken_progress(_cur: int, _tot: int) -> None:
        raise BrokenPipeError("stdout closed")

    async with MemoryTransport(on_write=sim_ok.handle_tx) as transport:
        with pytest.raises(BrokenPipeError, match="stdout closed"):
            await backend.write(transport, target, image, on_progress=_broken_progress)

    # 2. Aborted upload never emits final 100% progress.
    sim_abort = _FakeGeckoBootloader(
        cold_banner=True,
        upload_status_reply=b"\r\nSerial upload aborted\r\nError 0x1002\r\nBL > ",
    )
    seen: list[tuple[int, int]] = []
    async with MemoryTransport(on_write=sim_abort.handle_tx) as transport:
        with pytest.raises(FlashWriteError, match="0x1002"):
            await backend.write(transport, target, image, on_progress=lambda c, t: seen.append((c, t)))
    assert seen
    assert seen[-1][0] < seen[-1][1]

    # 3. EOT retry exhaustion sends best-effort CAN CAN.
    sim_eot = _FakeGeckoBootloader(cold_banner=True, nak_eot_count=10)
    async with MemoryTransport(on_write=sim_eot.handle_tx) as transport:
        with pytest.raises(FlashWriteError, match="EOT"):
            await backend.write(transport, target, image)
    assert sim_eot.can_received is True


async def test_gecko_bootloader_probe_detects_prompt_and_enters_noop() -> None:
    probe = GeckoBootloaderProbe(timeout=0.2)
    sim = _FakeGeckoBootloader(cold_banner=True)

    async with MemoryTransport(on_write=sim.handle_tx) as transport:
        app = await probe.probe(transport)
        assert app is not None
        assert app.protocol == "gecko_bootloader"
        assert app.bootloader_backend == "gecko"
        assert app.version == "2.0.0"
        assert app.metadata["banner"] == "Gecko Bootloader v2.0.0"
        assert await probe.enter_bootloader(transport) is None

    async with MemoryTransport() as silent:
        assert await probe.probe(silent) is None


async def test_gecko_bootloader_probe_maps_oserror_to_transport_error() -> None:
    from flashio import TransportError

    probe = GeckoBootloaderProbe(timeout=0.2)

    async with FailingMemoryTransport(BrokenPipeError("write broken")) as tx_write_err:
        with pytest.raises(TransportError, match="probing for Gecko Bootloader prompt"):
            await probe.probe(tx_write_err)

    class _FailingReadTransport(MemoryTransport):
        async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
            del n, timeout
            raise OSError("read EIO")

    async with _FailingReadTransport() as tx_read_err:
        with pytest.raises(TransportError, match="reading Gecko Bootloader prompt"):
            await probe.probe(tx_read_err)


async def test_gecko_xmodem_timeout_retransmit_noise_before_ack_and_exact_padding() -> None:
    # 300-byte GBL3 (40 B container overhead + 260 B app payload) -> 3 XMODEM blocks (384 B)
    # with exactly 84 trailing 0x1A padding bytes.
    gbl_300 = _build_valid_gbl3(payload_size=260)
    assert len(gbl_300) == 300
    image = FirmwareImage.from_bytes(gbl_300)
    target = TargetInfo(backend="gecko", chip_name="EFR32", flash_size=0)

    # 1. Block-reply timeout -> retransmit: drop ACK for block 1 once, then ACK.
    dropped_block1_once = False
    sim_timeout = _FakeGeckoBootloader(cold_banner=True)

    def _drop_first_block_ack(tx: bytes) -> bytes | None:
        nonlocal dropped_block1_once
        reply = sim_timeout.handle_tx(tx)
        if not dropped_block1_once and len(sim_timeout.received_blocks) == 1 and reply == bytes([XMODEM_ACK]):
            dropped_block1_once = True
            # Roll back simulator state so the retransmitted block 1 is accepted cleanly.
            sim_timeout.received_blocks.pop()
            del sim_timeout.received_data[-128:]
            sim_timeout._expected_block = 1
            return None
        return reply

    backend = GeckoBackend(prompt_timeout=0.5, xmodem_timeout=0.05, upload_timeout=0.5, max_retries=3)
    async with MemoryTransport(on_write=_drop_first_block_ack) as transport:
        await backend.write(transport, target, image)
        pkt1 = next(tx for tx in transport.tx_history if len(tx) == 133)
        assert transport.tx_history.count(pkt1) == 2

    # Assert exact 0x1A padding on the 300-byte GBL -> 384 bytes total (do NOT slice padding off).
    assert len(sim_timeout.received_data) == 384
    assert bytes(sim_timeout.received_data[:300]) == gbl_300
    assert bytes(sim_timeout.received_data[300:384]) == b"\x1a" * 84

    # 2. Noise bytes before ACK: responder replies 43 43 06 (C C ACK) for each block -> succeeds.
    sim_noise = _FakeGeckoBootloader(cold_banner=True)

    def _noise_before_ack(tx: bytes) -> bytes | None:
        reply = sim_noise.handle_tx(tx)
        if reply == bytes([XMODEM_ACK]):
            return bytes.fromhex("434306")
        return reply

    async with MemoryTransport(on_write=_noise_before_ack) as transport:
        await backend.write(transport, target, image)

    assert len(sim_noise.received_data) == 384
    assert bytes(sim_noise.received_data[:300]) == gbl_300
    assert bytes(sim_noise.received_data[300:384]) == b"\x1a" * 84


async def test_gecko_xmodem_can_before_c_can_at_eot_and_timeout_at_eot() -> None:
    image = FirmwareImage.from_bytes(_build_valid_gbl3(payload_size=128))
    target = TargetInfo(backend="gecko", chip_name="EFR32", flash_size=0)
    backend = GeckoBackend(prompt_timeout=0.2, xmodem_timeout=0.03, upload_timeout=0.2, max_retries=2)

    # 1. CAN (0x18) before 'C' -> FlashWriteError matching "before start".
    def _can_before_c(tx: bytes) -> bytes | None:
        if tx == GECKO_MENU_UPLOAD_GBL:
            return b"\r\nbegin upload\r\n\x18"
        return None

    async with MemoryTransport(on_write=_can_before_c) as transport:
        with pytest.raises(FlashWriteError, match="before start"):
            await backend.write(transport, target, image)

    # 2. CAN (0x18) at EOT -> FlashWriteError matching r"at EOT \(CAN\)".
    sim_can_eot = _FakeGeckoBootloader(cold_banner=True)

    def _can_at_eot(tx: bytes) -> bytes | None:
        if tx == bytes([XMODEM_EOT]):
            return bytes([XMODEM_CAN])
        return sim_can_eot.handle_tx(tx)

    async with MemoryTransport(on_write=_can_at_eot) as transport:
        with pytest.raises(FlashWriteError, match=r"at EOT \(CAN\)"):
            await backend.write(transport, target, image)

    # 3. Timeout at EOT -> FlashWriteError and best-effort CAN CAN.
    sim_timeout_eot = _FakeGeckoBootloader(cold_banner=True)

    def _silent_at_eot(tx: bytes) -> bytes | None:
        if tx == bytes([XMODEM_EOT]):
            return None
        return sim_timeout_eot.handle_tx(tx)

    async with MemoryTransport(on_write=_silent_at_eot) as transport:
        with pytest.raises(FlashWriteError, match="did not ACK XMODEM EOT"):
            await backend.write(transport, target, image)

    assert sim_timeout_eot.can_received is True


async def test_gecko_xmodem_independent_crc16_golden_wire_vector() -> None:
    def _crc16_xmodem(data: bytes) -> int:
        crc = 0x0000
        for byte in data:
            crc ^= byte << 8
            for _ in range(8):
                crc = (((crc << 1) ^ 0x1021) if (crc & 0x8000) else (crc << 1)) & 0xFFFF
        return crc

    # Standard CRC-16/XMODEM check value for "123456789".
    assert _crc16_xmodem(b"123456789") == 0x31C3

    payload = b"123456789"
    padded = payload + b"\x1a" * (128 - len(payload))
    assert _crc16_xmodem(padded) == 0xE447

    expected_block1 = bytes.fromhex("0101FE313233343536373839" + ("1A" * 119) + "E447")
    assert len(expected_block1) == 133

    def _raw_xmodem_responder(tx: bytes) -> bytes | None:
        if tx == b"1":
            return b"\r\nbegin upload\r\nC"
        if tx == bytes([0x04]):
            return b"\x06\r\nSerial upload complete\r\nBL > "
        if len(tx) == 133:
            return b"\x06"
        return None

    image = FirmwareImage.from_bytes(payload)
    target = TargetInfo(backend="gecko", chip_name="EFR32", flash_size=0)
    backend = GeckoBackend(prompt_timeout=0.5, xmodem_timeout=0.5, upload_timeout=0.5)

    async with MemoryTransport(on_write=_raw_xmodem_responder) as transport:
        await backend.write(transport, target, image)
        assert transport.tx_history[0] == b"1"
        assert transport.tx_history[1] == expected_block1
        assert transport.tx_history[2] == bytes([0x04])


async def test_gecko_write_cancellation_mid_transfer_closes_transport() -> None:
    # 552-byte GBL3 -> 5 XMODEM blocks; responder goes silent on block 3.
    image = FirmwareImage.from_bytes(_build_valid_gbl3(payload_size=512))
    target = TargetInfo(backend="gecko", chip_name="EFR32", flash_size=0)
    backend = GeckoBackend(prompt_timeout=0.5, xmodem_timeout=5.0, upload_timeout=5.0)

    sim = _FakeGeckoBootloader(cold_banner=True)
    block3_sent = asyncio.Event()
    blocks_seen = 0

    def _silent_on_block3(tx: bytes) -> bytes | None:
        nonlocal blocks_seen
        if len(tx) == XMODEM_PACKET_SIZE:
            blocks_seen += 1
            if blocks_seen == 3:
                block3_sent.set()
                return None
        return sim.handle_tx(tx)

    transport = MemoryTransport(on_write=_silent_on_block3)

    async def _run_write() -> None:
        async with transport:
            await backend.write(transport, target, image)

    task = asyncio.create_task(_run_write())
    await asyncio.wait_for(block3_sent.wait(), timeout=1.0)
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert blocks_seen == 3
    assert transport.closed is True


async def test_detect_crash_loop_matches_repeated_asserts() -> None:
    assert GECKO_CRASH_MARKER == b"[ASSERT:"
    async with MemoryTransport() as tx:
        tx.feed_rx(b"booting...\r\n[ASS")
        tx.feed_rx(b"ERT:rail_util.c:42]\r\nreboot\r\n[ASSERT:rail_util.c:42]\r\n")
        found = await detect_crash_loop(tx, timeout_s=0.5)
    assert found == "[ASSERT:rail_util.c:42]"


async def test_detect_crash_loop_clean_none_on_silence_single_or_eof() -> None:
    async with MemoryTransport() as tx:
        assert await detect_crash_loop(tx, timeout_s=0.05) is None

    async with MemoryTransport() as tx:
        tx.feed_rx(b"[ASSERT:once.c:1]\r\n")
        assert await detect_crash_loop(tx, timeout_s=0.05) is None

    async with MemoryTransport() as tx:
        tx.feed_eof()
        assert await detect_crash_loop(tx, timeout_s=0.2) is None


async def test_detect_crash_loop_survives_large_log_gap_and_chunked_single_match() -> None:
    # 1. >8 KB of boot noise between assertions must not evict the first occurrence.
    async with MemoryTransport() as tx:
        tx.feed_rx(b"[ASSERT:a.c:1]\r\n" + b"X" * 9000 + b"[ASSERT:a.c:1]\r\n")
        found = await detect_crash_loop(tx, timeout_s=0.2)
    assert found == "[ASSERT:a.c:1]"

    # 2. min_occurrences=1 with a line split across chunks waits for line termination.
    loop = asyncio.get_running_loop()
    async with MemoryTransport() as tx:
        tx.feed_rx(b"[ASSERT:rail_")
        loop.call_later(0.02, tx.feed_rx, b"util.c:42]\r\n")
        found_single = await detect_crash_loop(tx, timeout_s=0.5, min_occurrences=1)
    assert found_single == "[ASSERT:rail_util.c:42]"

    # 3. OSError during read wraps as TransportError; invalid args fail fast.
    class _ErrTransport(MemoryTransport):
        async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
            _ = (n, timeout)
            raise OSError("serial gone")

    from flashio.errors import TransportError

    async with _ErrTransport() as err_tx:
        with pytest.raises(TransportError, match="Gecko crash loop"):
            await detect_crash_loop(err_tx, timeout_s=0.1)

    async with MemoryTransport() as tx:
        with pytest.raises(ValueError, match="marker"):
            await detect_crash_loop(tx, marker=b"")
