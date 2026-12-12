# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for SblBackend over MemoryTransport and real TcpTransport loopback."""

from __future__ import annotations

import asyncio
import binascii
import struct

import pytest
from conftest import tcp_server
from sparsehex import SparseHex
from wirespec import FirmwareFormat
from wirespec.sbl import SBL_ACK, SBL_NACK, SBL_SYNC, decode_packet, sbl_checksum
from wirespec.sbl_f2 import (
    BL_ENABLE_VALUE,
    CC1354P10,
    CC2652P,
    CPU_SCB_CPUID_ADDR,
    SBL_CRC32_MIN_BYTES,
    SBL_CRC32_SHORT_SENTINEL,
    SblCommand,
    SblStatus,
    TiChipSpec,
)

from flashio import (
    BackendRegistry,
    BootloaderEntryError,
    FirmwareImage,
    FlashSession,
    FlashWriteError,
    ImageValidationError,
    MemoryTransport,
    ProbeRegistry,
    ProgressEvent,
    SblBackend,
    Stage,
    TcpTransport,
    VerificationError,
)


def _encode_sbl_response(payload: bytes) -> bytes:
    return bytes([len(payload) + 2, sbl_checksum(payload)]) + payload


def _build_valid_image(spec: TiChipSpec, *, bl_enable: int = BL_ENABLE_VALUE) -> FirmwareImage:
    sh = SparseHex()
    # Program code at 0x0000 with an all-0xFF block in the middle to exercise skip + resume.
    sh.put_bytes(0x0000, b"\x11\x22\x33\x44" * 63 + b"\xff" * 252 + b"\xaa\xbb\xcc\xdd" * 8)

    # Valid CCFG words at spec addresses.
    bl_config = (bl_enable << 24) | (0 << 16) | (15 << 8) | bl_enable
    sh.put_bytes(spec.bl_config_addr, struct.pack("<I", bl_config))
    sh.put_bytes(spec.erase_conf_addr, struct.pack("<I", 0xFFFFFFFF))
    if spec.erase_conf_1_addr is not None:
        sh.put_bytes(spec.erase_conf_1_addr, struct.pack("<I", 0xFFFFFFFF))
    sh.put_bytes(spec.image_valid_conf_addr, struct.pack("<I", 0x00000000))
    for addr in spec.write_protect_addrs:
        sh.put_bytes(addr, struct.pack("<I", 0xFFFFFFFF))

    return FirmwareImage.from_bytes(sh.to_bytes())


class _FakeSblTarget:
    """Deterministic in-memory TI SimpleLink F2 ROM SBL responder."""

    def __init__(
        self,
        spec: TiChipSpec,
        *,
        cc13: bool | None = None,
        cpuid_word: int | None = None,
        primary_ieee: int = 0x00124B0012345678,
        secondary_ieee: int | None = 0x00124B00AABBCCDD,
        short_crc_sentinel: bool = True,
        corrupt_crc: bool = False,
        nack_sync: bool = False,
    ) -> None:
        self.spec = spec
        self.cc13 = spec.name.startswith("CC13") if cc13 is None else cc13
        self.cpuid_word = (0x410FD210 if spec.m33 else 0x410FC241) if cpuid_word is None else cpuid_word
        self.short_crc_sentinel = short_crc_sentinel
        self.corrupt_crc = corrupt_crc
        self.nack_sync = nack_sync

        self.read_addrs: list[int] = []
        self.erased_bank = False
        self.erased_sectors: list[int] = []
        self.download_calls: list[tuple[int, int]] = []
        self.reset_called = False

        self._last_status = int(SblStatus.SUCCESS)
        self._dl_addr = 0
        self._dl_remaining = 0
        self._flash: dict[int, int] = {}
        self._mmio: dict[int, bytes] = {}
        self._rx_buf = bytearray()

        self._populate_mmio(primary_ieee, secondary_ieee)

    def _populate_mmio(self, primary_ieee: int, secondary_ieee: int | None) -> None:
        spec = self.spec
        self._set_word(CPU_SCB_CPUID_ADDR, self.cpuid_word)

        icepick = (0x2 << 28) | ((spec.wafer_id & 0xFFFF) << 12) | 0x02F
        self._set_word(spec.icepick_device_id_addr, icepick)

        user_id = (2 << 16) | (0x5 << 12) | ((1 if self.cc13 else 0) << 23)
        self._set_word(spec.user_id_addr, user_id)
        self._set_word(spec.misc_conf_1_addr, 0x00000001)

        if spec.m33:
            flash_size_word = ((spec.flash_size // (256 * 1024)) & 0x7) << 7
        else:
            flash_size_word = (spec.flash_size // spec.page_size) & 0xFF
        self._set_word(spec.flash_size_reg_addr, flash_size_word)

        self._set_bytes(spec.primary_ieee_addr, struct.pack("<Q", primary_ieee))
        sec_val = 0xFFFFFFFFFFFFFFFF if secondary_ieee is None else secondary_ieee
        self._set_bytes(spec.ieee_mac_mmio_addr, struct.pack("<Q", sec_val))

    def _set_word(self, addr: int, word: int) -> None:
        self._set_bytes(addr, struct.pack("<I", word))

    def _set_bytes(self, addr: int, data: bytes) -> None:
        for i, byte in enumerate(data):
            self._mmio[addr + i] = bytes([byte])

    def _read_mem(self, addr: int, count: int) -> bytes:
        out = bytearray()
        for offset in range(count):
            cur = addr + offset
            if cur in self._mmio:
                out.extend(self._mmio[cur])
            else:
                out.append(self._flash.get(cur, 0xFF))
        return bytes(out)

    def feed(self, tx: bytes) -> bytes:
        self._rx_buf.extend(tx)
        out = bytearray()

        while self._rx_buf:
            if bytes(self._rx_buf[:2]) == SBL_SYNC:
                del self._rx_buf[:2]
                out.extend(SBL_NACK if self.nack_sync else SBL_ACK)
                continue
            if bytes(self._rx_buf[:2]) in (SBL_ACK, SBL_NACK):
                del self._rx_buf[:2]
                continue
            if self._rx_buf[0] == 0x00 and len(self._rx_buf) == 1:
                break
            if len(self._rx_buf) < 3 or len(self._rx_buf) < self._rx_buf[0]:
                break

            payload, consumed = decode_packet(self._rx_buf)
            del self._rx_buf[:consumed]
            out.extend(self._handle_command(payload[0], payload[1:]))

        return bytes(out)

    def _handle_command(self, opcode: int, body: bytes) -> bytes:
        cmd = SblCommand(opcode)
        if cmd == SblCommand.GET_STATUS:
            return SBL_ACK + _encode_sbl_response(bytes([self._last_status]))

        if cmd == SblCommand.PING:
            self._last_status = int(SblStatus.SUCCESS)
            return SBL_ACK

        if cmd == SblCommand.RESET:
            self.reset_called = True
            self._last_status = int(SblStatus.SUCCESS)
            return SBL_ACK

        if cmd == SblCommand.GET_CHIP_ID:
            self._last_status = int(SblStatus.SUCCESS)
            return SBL_ACK + _encode_sbl_response(struct.pack(">I", 0x31020000))

        if cmd == SblCommand.MEMORY_READ:
            addr, width, count = struct.unpack(">IBB", body)
            self.read_addrs.append(addr)
            nbytes = count * 4 if width == 1 else count
            self._last_status = int(SblStatus.SUCCESS)
            return SBL_ACK + _encode_sbl_response(self._read_mem(addr, nbytes))

        if cmd == SblCommand.BANK_ERASE:
            self.erased_bank = True
            self._flash.clear()
            self._last_status = int(SblStatus.SUCCESS)
            return SBL_ACK

        if cmd == SblCommand.SECTOR_ERASE:
            (addr,) = struct.unpack(">I", body)
            self.erased_sectors.append(addr)
            self._last_status = int(SblStatus.SUCCESS)
            return SBL_ACK

        if cmd == SblCommand.DOWNLOAD:
            assert self._dl_remaining == 0, (
                f"COMMAND_DOWNLOAD received while previous download still expects {self._dl_remaining} bytes"
            )
            addr, size = struct.unpack(">II", body)
            self.download_calls.append((addr, size))
            self._dl_addr = addr
            self._dl_remaining = size
            self._last_status = int(SblStatus.SUCCESS)
            return SBL_ACK

        if cmd == SblCommand.SEND_DATA:
            if len(body) > self._dl_remaining:
                self._last_status = int(SblStatus.INVALID_CMD)
                return SBL_ACK
            for i, byte in enumerate(body):
                self._flash[self._dl_addr + i] = byte
            self._dl_addr += len(body)
            self._dl_remaining -= len(body)
            self._last_status = int(SblStatus.SUCCESS)
            return SBL_ACK

        if cmd == SblCommand.CRC32:
            addr, size, _repeat = struct.unpack(">III", body)
            if self.short_crc_sentinel and size < SBL_CRC32_MIN_BYTES:
                crc = SBL_CRC32_SHORT_SENTINEL
            else:
                crc = binascii.crc32(self._read_mem(addr, size)) & 0xFFFFFFFF
                if self.corrupt_crc:
                    crc ^= 0x00000001
            self._last_status = int(SblStatus.SUCCESS)
            return SBL_ACK + _encode_sbl_response(struct.pack(">I", crc))

        self._last_status = int(SblStatus.UNKNOWN_CMD)
        return SBL_ACK


async def test_sbl_backend_m4f_and_m33_flash_session_end_to_end() -> None:
    for spec in (CC2652P, CC1354P10):
        target = _FakeSblTarget(spec)
        image = _build_valid_image(spec)
        backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5, erase_timeout=0.5)
        backends = BackendRegistry()
        backends.register(backend)
        progress: list[ProgressEvent] = []

        async with MemoryTransport(on_write=target.feed) as transport:
            session = FlashSession(transport, probes=ProbeRegistry(), backends=backends)
            result = await session.flash(
                image,
                backend="sbl",
                entry_mode="bootloader_only",
                on_progress=progress.append,
            )

        assert result.target.backend == "sbl"
        assert result.target.chip_name == spec.name
        assert result.target.profile == spec
        assert result.target.flash_size == spec.flash_size
        assert result.target.primary_ieee == 0x00124B0012345678
        assert result.target.secondary_ieee == 0x00124B00AABBCCDD
        assert result.verified is True

        # CPU_SCB:CPUID MUST be the very first memory read before any FCFG1/FLASH read.
        assert target.read_addrs[0] == CPU_SCB_CPUID_ADDR
        assert target.erased_bank is True
        if spec.m33:
            assert target.erased_sectors == [spec.ccfg_base]
        else:
            assert target.erased_sectors == []

        # Skipping the all-0xFF block in the 536 B segment must issue exact per-run DOWNLOAD lengths.
        assert target.download_calls[:2] == [(0x0000, 252), (504, 32)]
        assert target._dl_remaining == 0
        assert target.reset_called is True

        write_events = [ev for ev in progress if ev.stage == Stage.WRITE]
        assert write_events[0].current == 0
        assert write_events[-1].current == write_events[-1].total > 0


async def test_sbl_backend_validation_rejects_bad_ccfg_and_oob_before_erase() -> None:
    target_sim = _FakeSblTarget(CC2652P)
    backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5)

    async with MemoryTransport(on_write=target_sim.feed) as transport:
        await backend.connect(transport)
        target_info = await backend.identify(transport)

    # Disabled bootloader in CCFG -> rejected unless force=True.
    bad_ccfg = _build_valid_image(CC2652P, bl_enable=0x00)
    with pytest.raises(ImageValidationError, match="BL_CONFIG"):
        backend.validate(target_info, bad_ccfg)
    backend.validate(target_info, bad_ccfg, force=True)

    # Out-of-bounds segment -> always rejected even with force=True.
    oob = FirmwareImage.from_bytes(b"\x01\x02\x03\x04", format=FirmwareFormat.RAW_BIN, base_address=CC2652P.flash_size)
    with pytest.raises(ImageValidationError, match="exceeds"):
        backend.validate(target_info, oob, force=True)

    # Unaligned segment size -> rejected before erase.
    unaligned_size = FirmwareImage.from_bytes(b"\x01\x02\x03", format=FirmwareFormat.RAW_BIN)
    with pytest.raises(ImageValidationError, match="4-byte aligned"):
        backend.validate(target_info, unaligned_size, force=True)

    # Unaligned segment address -> rejected before erase.
    unaligned_addr = FirmwareImage.from_bytes(b"\x01\x02\x03\x04", format=FirmwareFormat.RAW_BIN, base_address=0x0002)
    with pytest.raises(ImageValidationError, match="4-byte aligned"):
        backend.validate(target_info, unaligned_addr, force=True)

    assert target_sim.erased_bank is False


async def test_sbl_backend_short_segment_readback_verify_and_read_memory() -> None:
    target_sim = _FakeSblTarget(CC2652P, short_crc_sentinel=True)
    backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5)
    short_image = FirmwareImage.from_bytes(b"\xde\xad\xbe\xef", format=FirmwareFormat.RAW_BIN, base_address=0x0000)

    async with MemoryTransport(on_write=target_sim.feed) as transport:
        await backend.connect(transport)
        target_info = await backend.identify(transport)
        await backend.write(transport, target_info, short_image)
        # 4-byte segment returns 0xFFFFFFFF CRC32 sentinel and falls back to read_memory.
        await backend.verify(transport, target_info, short_image)

        # Unaligned read_memory exercises 8-bit head + 32-bit word + 8-bit tail.
        await backend.write_memory(transport, 0x0100, bytes(range(12)))
        assert await backend.read_memory(transport, 0x0101, 10) == bytes(range(1, 11))

        # Corrupt flash byte -> read-back verification must raise VerificationError.
        target_sim._flash[0x0000] = 0x00
        with pytest.raises(VerificationError, match="Read-back verification failed"):
            await backend.verify(transport, target_info, short_image)


async def test_sbl_backend_error_paths_sync_cpuid_and_crc_mismatch() -> None:
    # Sync timeout -> BootloaderEntryError.
    backend = SblBackend(sync_timeout=0.05, ack_timeout=0.1, response_timeout=0.1)
    async with MemoryTransport() as silent:
        with pytest.raises(BootloaderEntryError, match="Timeout waiting for SBL autobaud ACK"):
            await backend.connect(silent)

    # Sync NACK -> BootloaderEntryError.
    nack_target = _FakeSblTarget(CC2652P, nack_sync=True)
    async with MemoryTransport(on_write=nack_target.feed) as transport:
        with pytest.raises(BootloaderEntryError, match="NACKed SBL autobaud sync"):
            await backend.connect(transport)

    # CPUID / wafer_id mismatch -> BootloaderEntryError (strict match on ICEPICK read failure at M4F base).
    m33_as_m4_target = _FakeSblTarget(CC1354P10, cpuid_word=0x410FC241)
    async with MemoryTransport(on_write=m33_as_m4_target.feed) as transport:
        await backend.connect(transport)
        with pytest.raises(BootloaderEntryError, match="Unexpected ICEPICK manufacturer_id"):
            await backend.identify(transport)

    # Explicit CPUID/wafer_id mismatch when M33 wafer_id is served at M4F FCFG1 base.
    m4_with_m33_wafer = _FakeSblTarget(CC2652P)
    m4_with_m33_wafer._set_word(CC2652P.icepick_device_id_addr, (0xBB78 << 12) | 0x02F)
    async with MemoryTransport(on_write=m4_with_m33_wafer.feed) as transport:
        await backend.connect(transport)
        with pytest.raises(BootloaderEntryError, match="CPUID/wafer_id mismatch"):
            await backend.identify(transport)

    # CRC32 mismatch on >= 9B segment -> VerificationError.
    corrupt_target = _FakeSblTarget(CC2652P, corrupt_crc=True)
    image = FirmwareImage.from_bytes(b"\x11\x22\x33\x44" * 4, format=FirmwareFormat.RAW_BIN)
    async with MemoryTransport(on_write=corrupt_target.feed) as transport:
        await backend.connect(transport)
        target_info = await backend.identify(transport)
        await backend.write(transport, target_info, image)
        with pytest.raises(VerificationError, match="CRC32 mismatch"):
            await backend.verify(transport, target_info, image)

    # Non-multiple-of-4 DOWNLOAD size or address rejected cleanly.
    async with MemoryTransport(on_write=corrupt_target.feed) as transport:
        with pytest.raises(FlashWriteError, match="multiple of 4"):
            await backend.download(transport, 0x0000, 5)
        with pytest.raises(FlashWriteError, match="4-byte aligned"):
            await backend.download(transport, 0x0002, 4)


async def test_sbl_backend_end_to_end_over_real_tcp_loopback() -> None:
    """Verify SblBackend works over ByteTransport-only TcpTransport (fixed-baud SLZB bridge)."""
    target_sim = _FakeSblTarget(CC2652P)
    image = _build_valid_image(CC2652P)

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(5.0):
                while True:
                    chunk = await reader.read(512)
                    if not chunk:
                        break
                    reply = target_sim.feed(chunk)
                    if reply:
                        writer.write(reply)
                        await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async with tcp_server(handle_client) as port:
        backend = SblBackend(sync_timeout=1.0, ack_timeout=1.0, response_timeout=1.0, erase_timeout=1.0)
        backends = BackendRegistry()
        backends.register(backend)

        async with TcpTransport.from_uri(f"socket://127.0.0.1:{port}") as transport:
            session = FlashSession(transport, probes=ProbeRegistry(), backends=backends)
            result = await session.flash(image, backend="sbl", entry_mode="bootloader_only")

        assert result.target.chip_name == "CC2652P"
        assert result.verified is True
        assert target_sim.erased_bank is True
        assert target_sim.reset_called is True


async def test_sbl_backend_bad_checksum_nack_and_status_errors() -> None:
    backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5)

    # Bad response checksum on GET_CHIP_ID -> SblBackend must send SBL_NACK and raise BootloaderEntryError.
    def bad_checksum_responder(tx: bytes) -> bytes | None:
        if tx == SBL_SYNC:
            return SBL_ACK
        if tx in (SBL_ACK, SBL_NACK):
            return None
        payload, _ = decode_packet(tx)
        if payload[0] == int(SblCommand.GET_CHIP_ID):
            bad_pkt = bytes([6, 0x00, 0x31, 0x02, 0x00, 0x00])  # wrong checksum (should be 0x33)
            return SBL_ACK + bad_pkt
        return SBL_ACK

    async with MemoryTransport(on_write=bad_checksum_responder) as transport:
        await backend.connect(transport)
        with pytest.raises(BootloaderEntryError, match="decode error"):
            await backend.get_chip_id(transport)
        assert transport.tx_history[-1] == SBL_NACK

    # Command NACK on PING -> BootloaderEntryError (plus golden raw-hex PING wire frame 03 20 20).
    def nack_ping_responder(tx: bytes) -> bytes | None:
        if tx == SBL_SYNC:
            return SBL_ACK
        payload, _ = decode_packet(tx)
        if payload[0] == int(SblCommand.PING):
            return SBL_NACK
        return SBL_ACK

    async with MemoryTransport(on_write=nack_ping_responder) as transport:
        await backend.connect(transport)
        with pytest.raises(BootloaderEntryError, match="NACKed PING"):
            await backend.ping(transport)
        assert transport.tx_history[0] == bytes.fromhex("5555")
        assert transport.tx_history[1] == bytes.fromhex("032020")

    # Non-SUCCESS GET_STATUS (FLASH_FAIL and INVALID_ADR) -> FlashWriteError with decoded status name.
    for status_code, expected_name in (
        (SblStatus.FLASH_FAIL, "FLASH_FAIL"),
        (SblStatus.INVALID_ADR, "INVALID_ADR"),
    ):

        def status_err_responder(tx: bytes, *, code: SblStatus = status_code) -> bytes | None:
            if tx == SBL_SYNC:
                return SBL_ACK
            if tx in (SBL_ACK, SBL_NACK):
                return None
            payload, _ = decode_packet(tx)
            if payload[0] == int(SblCommand.GET_STATUS):
                return SBL_ACK + _encode_sbl_response(bytes([int(code)]))
            return SBL_ACK

        async with MemoryTransport(on_write=status_err_responder) as transport:
            await backend.connect(transport)
            with pytest.raises(FlashWriteError, match=expected_name):
                await backend.bank_erase(transport)


async def test_sbl_backend_write_secondary_ieee_and_raw_bin_missing_ccfg() -> None:
    backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5)
    for spec in (CC2652P, CC1354P10):
        target_sim = _FakeSblTarget(spec, secondary_ieee=None)
        ieee_val = 0x00124B00CAFEBABE

        async with MemoryTransport(on_write=target_sim.feed) as transport:
            await backend.connect(transport)
            target_info = await backend.identify(transport)
            assert target_info.secondary_ieee is None

            # Raw binary image missing CCFG must be rejected before erase().
            raw_no_ccfg = FirmwareImage.from_bytes(b"\x11\x22\x33\x44" * 8, format=FirmwareFormat.RAW_BIN)
            with pytest.raises(ImageValidationError, match="BL_CONFIG"):
                backend.validate(target_info, raw_no_ccfg)
            assert target_sim.erased_bank is False

            # write_secondary_ieee() issues DOWNLOAD(ieee_mac_flash_addr, 8) + little-endian 8B payload.
            await backend.write_secondary_ieee(transport, target_info, ieee_val)

        assert target_sim.download_calls == [(spec.ieee_mac_flash_addr, 8)]
        written = bytes(target_sim._flash[spec.ieee_mac_flash_addr + i] for i in range(8))
        assert written == struct.pack("<Q", ieee_val)


async def test_sbl_backend_legacy_cc26x0_and_cc13x0_identification() -> None:
    backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5)
    for wafer_id, expected_name in ((0xB99A, "CC26x0"), (0xB9BE, "CC13x0")):
        legacy_spec = TiChipSpec(
            name=expected_name,
            wafer_id=wafer_id,
            m33=False,
            flash_size=128 * 1024,
            page_size=4096,
            fcfg1_base=CC2652P.fcfg1_base,
            ccfg_base=CC2652P.ccfg_base,
            ccfg_size=CC2652P.ccfg_size,
            ccfg_offset=CC2652P.ccfg_offset,
            ccfg_start=CC2652P.ccfg_start,
            flash_regs_base=CC2652P.flash_regs_base,
        )
        target_sim = _FakeSblTarget(legacy_spec, cpuid_word=0x412FC231)
        async with MemoryTransport(on_write=target_sim.feed) as transport:
            await backend.connect(transport)
            info = await backend.identify(transport)

        assert info.chip_name == expected_name
        assert info.profile is None
        assert info.flash_size == 128 * 1024
        assert info.metadata["wafer_id"] == f"0x{wafer_id:04X}"

        # Legacy targets (profile=None) still enforce target.flash_size upper bound even with force=True.
        in_bounds = FirmwareImage.from_bytes(b"\x11\x22\x33\x44", format=FirmwareFormat.RAW_BIN, base_address=0x0000)
        backend.validate(info, in_bounds)

        oob_legacy = FirmwareImage.from_bytes(
            b"\x11\x22\x33\x44",
            format=FirmwareFormat.RAW_BIN,
            base_address=info.flash_size,
        )
        with pytest.raises(ImageValidationError, match="flash size"):
            backend.validate(info, oob_legacy, force=True)


async def test_sbl_backend_rejects_gbl_and_enforces_expected_bl_pin_and_level() -> None:
    target_sim = _FakeSblTarget(CC2652P)
    backend = SblBackend(
        sync_timeout=0.5,
        ack_timeout=0.5,
        response_timeout=0.5,
        expected_bl_pin=15,
        expected_bl_level=0,
    )

    async with MemoryTransport(on_write=target_sim.feed) as transport:
        await backend.connect(transport)
        info = await backend.identify(transport)

    # Rejects GBL3 / ELF images with ImageValidationError.
    gbl_img = FirmwareImage.from_bytes(b"\xeb\x17\xa6\x03" + b"\x00" * 16, format=FirmwareFormat.GBL3)
    with pytest.raises(ImageValidationError, match="Intel HEX or raw binary"):
        backend.validate(info, gbl_img)

    # Valid image has BL pin=15, level=0 -> passes expected_bl_pin=15, expected_bl_level=0.
    valid_img = _build_valid_image(CC2652P)
    backend.validate(info, valid_img)

    # Mismatched expected_bl_pin or expected_bl_level -> rejected with ImageValidationError.
    wrong_pin_backend = SblBackend(expected_bl_pin=12)
    with pytest.raises(ImageValidationError, match="BL_PIN_NUMBER"):
        wrong_pin_backend.validate(info, valid_img)

    wrong_level_backend = SblBackend(expected_bl_level=1)
    with pytest.raises(ImageValidationError, match="BL_LEVEL"):
        wrong_level_backend.validate(info, valid_img)


async def test_sbl_multi_chunk_send_data_cc26_disambiguation_progress_dedup_and_stage_errors() -> None:
    from wirespec.sbl_f2 import CC2652P7, CC2674P10

    from flashio import TransportError

    # 1. cc13=False disambiguation for CC2652P7 (0xBB77) and CC2674P10 (0xBB78)
    for chip in (CC2652P7, CC2674P10):
        sim = _FakeSblTarget(chip)
        backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5)
        async with MemoryTransport(on_write=sim.feed) as tx:
            await backend.connect(tx)
            identified = await backend.identify(tx)
        assert identified.chip_name == chip.name
        assert identified.profile == chip

    # 2. >252B multi-chunk SEND_DATA (600 bytes -> 252 + 252 + 96) + deduplicated 100% progress
    sim_big = _FakeSblTarget(CC2652P)
    backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5)
    payload_600 = bytes((i * 7 + 3) & 0xFF for i in range(600))
    img_600 = FirmwareImage.from_bytes(payload_600, format=FirmwareFormat.RAW_BIN)
    progress_calls: list[tuple[int, int]] = []

    async with MemoryTransport(on_write=sim_big.feed) as tx:
        await backend.connect(tx)
        info = await backend.identify(tx)
        await backend.write(tx, info, img_600, on_progress=lambda cur, tot: progress_calls.append((cur, tot)))
        await backend.verify(tx, info, img_600)

    assert sim_big.download_calls == [(0x0000, 600)]
    assert bytes(sim_big._flash[i] for i in range(600)) == payload_600
    assert progress_calls == [(0, 600), (252, 600), (504, 600), (600, 600)]

    # 3. Stage-specific errors: crc32 NACK -> VerificationError; reset NACK -> TransportError
    def _nack_crc_and_reset(tx: bytes) -> bytes | None:
        if tx == SBL_SYNC:
            return SBL_ACK
        pkt, _ = decode_packet(tx)
        if pkt[0] in (int(SblCommand.CRC32), int(SblCommand.RESET)):
            return SBL_NACK
        return SBL_ACK

    async with MemoryTransport(on_write=_nack_crc_and_reset) as tx:
        await backend.connect(tx)
        with pytest.raises(VerificationError, match="NACKed CRC32"):
            await backend.crc32(tx, 0x0000, 16)
        with pytest.raises(TransportError, match="NACKed RESET"):
            await backend.reset(tx, info)


async def test_sbl_noisy_sync_and_one_byte_dripped_response() -> None:
    backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5)

    # 1. Noisy sync: responder replies FF 00 00 CC to 55 55 -> connect() succeeds.
    def _noisy_sync_responder(tx: bytes) -> bytes | None:
        if tx == bytes.fromhex("5555"):
            return bytes.fromhex("FF0000CC")
        return None

    async with MemoryTransport(on_write=_noisy_sync_responder) as transport:
        await backend.connect(transport)
        assert transport.tx_history == [bytes.fromhex("5555")]

    # 2. 1-byte dripped response: feed 00 CC 06 33 31 02 00 00 and status 00 CC 03 40 40
    #    1 byte per `await asyncio.sleep(0)` tick -> get_chip_id() returns 0x31020000.
    async with MemoryTransport() as transport:

        async def _drip_responder() -> None:
            cmd = await transport.read_tx(timeout=1.0)
            assert cmd == bytes.fromhex("032828")
            for byte in bytes.fromhex("00CC063331020000"):
                await asyncio.sleep(0)
                transport.feed_rx(bytes([byte]))

            host_ack = await transport.read_tx(timeout=1.0)
            assert host_ack == bytes.fromhex("00CC")
            status_cmd = await transport.read_tx(timeout=1.0)
            assert status_cmd == bytes.fromhex("032323")
            for byte in bytes.fromhex("00CC034040"):
                await asyncio.sleep(0)
                transport.feed_rx(bytes([byte]))

            final_ack = await transport.read_tx(timeout=1.0)
            assert final_ack == bytes.fromhex("00CC")

        feeder = asyncio.create_task(_drip_responder())
        chip_id = await backend.get_chip_id(transport)
        await feeder

    assert chip_id == 0x31020000


async def test_sbl_malformed_packets_get_status_nack_and_second_send_data_nack() -> None:
    backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5, erase_timeout=0.5)

    # 1. 2-byte GET_STATUS payload error: reply 00 CC 04 41 40 01 to GET_STATUS -> FlashWriteError.
    def _two_byte_status_responder(tx: bytes) -> bytes | None:
        if tx in (bytes.fromhex("00CC"), bytes.fromhex("0033")):
            return None
        if tx == bytes.fromhex("032323"):
            return bytes.fromhex("00CC04414001")
        return bytes.fromhex("00CC")

    async with MemoryTransport(on_write=_two_byte_status_responder) as transport:
        with pytest.raises(FlashWriteError, match="payload length: 2"):
            await backend.bank_erase(transport)

    # 2. size=2 packet error: reply 00 CC 02 00 after GET_CHIP_ID -> BootloaderEntryError.
    def _size_two_responder(tx: bytes) -> bytes | None:
        if tx == bytes.fromhex("032828"):
            return bytes.fromhex("00CC0200")
        return None

    async with MemoryTransport(on_write=_size_two_responder) as transport:
        with pytest.raises(BootloaderEntryError, match="packet size: 2"):
            await backend.get_chip_id(transport)

    # 3. NACK (00 33) on GET_STATUS -> FlashWriteError matching NACKed COMMAND_GET_STATUS.
    def _nack_get_status_responder(tx: bytes) -> bytes | None:
        if tx == bytes.fromhex("032323"):
            return bytes.fromhex("0033")
        return bytes.fromhex("00CC")

    async with MemoryTransport(on_write=_nack_get_status_responder) as transport:
        with pytest.raises(FlashWriteError, match="NACKed COMMAND_GET_STATUS"):
            await backend.bank_erase(transport)

    # 4. NACK (00 33) on second SEND_DATA -> FlashWriteError matching NACKed SEND_DATA
    #    and no further SEND_DATA reaches the wire.
    send_data_count = 0

    def _nack_second_send_data(tx: bytes) -> bytes | None:
        nonlocal send_data_count
        if tx in (bytes.fromhex("00CC"), bytes.fromhex("0033")):
            return None
        if tx == bytes.fromhex("032323"):
            return bytes.fromhex("00CC034040")
        if len(tx) >= 3 and tx[2] == int(SblCommand.SEND_DATA):
            send_data_count += 1
            if send_data_count == 2:
                return bytes.fromhex("0033")
        return bytes.fromhex("00CC")

    payload_3_chunks = bytes((i * 5 + 1) & 0xFF for i in range(252 * 3))
    async with MemoryTransport(on_write=_nack_second_send_data) as transport:
        with pytest.raises(FlashWriteError, match="NACKed SEND_DATA"):
            await backend.write_memory(transport, 0x0000, payload_3_chunks)

    assert send_data_count == 2


async def test_sbl_independent_golden_wire_vectors() -> None:
    backend = SblBackend(sync_timeout=0.5, ack_timeout=0.5, response_timeout=0.5)

    # 1. download(0, 252) sends exact hard-coded wire frame (additive sum 0x1D, not XOR 0xDD).
    def _download_responder(tx: bytes) -> bytes | None:
        if tx == bytes.fromhex("00CC"):
            return None
        if tx == bytes.fromhex("032323"):
            return bytes.fromhex("00CC034040")
        return bytes.fromhex("00CC")

    async with MemoryTransport(on_write=_download_responder) as transport:
        await backend.download(transport, 0, 252)
        assert transport.tx_history[0] == bytes.fromhex("0B1D2100000000000000FC")

    # 2. read_memory_words(0xE000ED00, 1) decodes hard-coded RX 00 CC 06 53 41 C2 0F 41
    #    (additive sum 0x53) + status 00 CC 03 40 40 -> 41 C2 0F 41.
    def _read_words_golden_responder(tx: bytes) -> bytes | None:
        if tx == bytes.fromhex("00CC"):
            return None
        if tx == bytes.fromhex("09F92AE000ED000101"):
            return bytes.fromhex("00CC065341C20F41")
        if tx == bytes.fromhex("032323"):
            return bytes.fromhex("00CC034040")
        return None

    async with MemoryTransport(on_write=_read_words_golden_responder) as transport:
        data = await backend.read_memory_words(transport, 0xE000ED00, 1)
        assert data == bytes.fromhex("41C20F41")

    # 3. XOR checksum RX 00 CC 06 CD 41 C2 0F 41 raises FlashWriteError and host transmits 00 33 (NACK).
    def _read_words_xor_checksum_responder(tx: bytes) -> bytes | None:
        if tx == bytes.fromhex("09F92AE000ED000101"):
            return bytes.fromhex("00CC06CD41C20F41")
        return None

    async with MemoryTransport(on_write=_read_words_xor_checksum_responder) as transport:
        with pytest.raises(FlashWriteError, match="decode error"):
            await backend.read_memory_words(transport, 0xE000ED00, 1)
        assert transport.tx_history[-1] == bytes.fromhex("0033")
