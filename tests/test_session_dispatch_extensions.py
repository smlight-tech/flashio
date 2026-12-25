# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RuntimeSession.export_backup, FlashSession.connect_bootloader, and validate_firmware."""

from __future__ import annotations

import hashlib
import struct
import zlib
from typing import cast

import pytest
from sparsehex import SparseHex
from wirespec import FirmwareFormat
from wirespec.backup import (
    BACKUP_EXPORT_DONE,
    BackupCountersRecord,
    BackupHeaderRecord,
    BackupNibRecord,
    BackupNwkKeyRecord,
    BackupWireError,
    encode_backup_record,
)
from wirespec.efr32 import EFR32MG24_1024K, Gbl3TagId
from wirespec.esp import (
    ESP32,
    ESP32_S3,
    ESP_IMAGE_CHECKSUM_SEED,
    ESP_IMAGE_MAGIC,
)
from wirespec.mt import MtDeframer, MtStatus, MtSubsystem, MtSysCommand, MtType, encode_mt_frame, mt_cmd0
from wirespec.sbl_f2 import CC2652P7

from flashio import (
    BackendRegistry,
    BootloaderBackend,
    DtrRtsReset,
    EntryMode,
    EraseMode,
    EspAutoReset,
    EspBackend,
    EspClassicReset,
    EspUsbJtagReset,
    FirmwareImage,
    FlashSession,
    FlashWriteError,
    GeckoBackend,
    ImageError,
    ImageValidationError,
    MemoryTransport,
    NoopReset,
    ReadableBackend,
    RuntimeSession,
    SblBackend,
    TargetInfo,
    get_backend_entry,
    reset_from_name,
    validate_firmware,
)
from flashio.backends.base import WriteProgressCallback
from flashio.transport.base import ByteTransport


def _sample_backup_stream() -> bytes:
    records = (
        BackupHeaderRecord(capacity=64, count=0, ieee=0x0102030405060708, revision=1),
        BackupNibRecord(
            pan_id=0x1A62,
            extended_pan_id=0x1122334455667788,
            channel=15,
            nwk_update_id=1,
            nwk_addr=0x0000,
            security_level=5,
            channel_mask=1 << 15,
        ),
        BackupNwkKeyRecord(sequence_number=0, key=bytes(range(16))),
        BackupCountersRecord(nwk_frame_counter=100, aps_tx_counter=5),
    )
    return b"".join(encode_backup_record(rec) for rec in records)


def _encode_export_srsp(*, status: int, generation: int, next_cursor: int, chunk: bytes) -> bytes:
    payload = struct.pack("<BHH", status, generation, next_cursor) + chunk
    return encode_mt_frame(mt_cmd0(MtType.SRSP, MtSubsystem.SYS), int(MtSysCommand.ZS_BACKUP_EXPORT), payload)


async def test_runtime_session_export_backup_multi_chunk_and_error_guards() -> None:
    stream = _sample_backup_stream()
    assert len(stream) > 24
    chunk_size = 20

    def _ok_responder(tx: bytes) -> bytes | None:
        deframer = MtDeframer(host_side=False)
        for frame in deframer.feed(tx):
            if frame.cmd1 == int(MtSysCommand.ZS_BACKUP_EXPORT):
                cursor, _gen = struct.unpack_from("<HH", frame.payload, 0)
                part = stream[cursor : cursor + chunk_size]
                nxt = BACKUP_EXPORT_DONE if cursor + len(part) >= len(stream) else cursor + len(part)
                return _encode_export_srsp(
                    status=int(MtStatus.SUCCESS),
                    generation=7,
                    next_cursor=nxt,
                    chunk=part,
                )
        return None

    async with MemoryTransport(on_write=_ok_responder) as tx:
        result = await RuntimeSession(tx, timeout=0.5).export_backup()
    assert result.pan_id == 0x1A62
    assert result.channel == 15
    assert result.frame_counter == 100

    # Invalid bounds rejected up front.
    async with MemoryTransport() as tx:
        rs = RuntimeSession(tx, timeout=0.5)
        with pytest.raises(ValueError, match="max_chunks"):
            await rs.export_backup(max_chunks=0)
        with pytest.raises(ValueError, match="max_bytes"):
            await rs.export_backup(max_bytes=0)

    # Generation drift between chunks raises BackupWireError.
    gen_calls = 0

    def _drift_responder(tx: bytes) -> bytes | None:
        nonlocal gen_calls
        deframer = MtDeframer(host_side=False)
        for frame in deframer.feed(tx):
            if frame.cmd1 == int(MtSysCommand.ZS_BACKUP_EXPORT):
                gen_calls += 1
                cursor, _ = struct.unpack_from("<HH", frame.payload, 0)
                return _encode_export_srsp(
                    status=int(MtStatus.SUCCESS),
                    generation=gen_calls,
                    next_cursor=cursor + 4,
                    chunk=b"\x01\x02\x03\x04",
                )
        return None

    async with MemoryTransport(on_write=_drift_responder) as tx:
        with pytest.raises(BackupWireError, match="generation changed"):
            await RuntimeSession(tx, timeout=0.5).export_backup()

    # Byte-limit cap raises BackupWireError.
    async with MemoryTransport(on_write=_ok_responder) as tx:
        with pytest.raises(BackupWireError, match="exceeded 10 bytes"):
            await RuntimeSession(tx, timeout=0.5).export_backup(max_bytes=10)

    # Chunk-limit cap raises BackupWireError.
    async with MemoryTransport(on_write=_ok_responder) as tx:
        with pytest.raises(BackupWireError, match="exceeded 1 chunks"):
            await RuntimeSession(tx, timeout=0.5).export_backup(max_chunks=1)

    # Stalled cursor raises BackupWireError.
    def _stall_responder(tx: bytes) -> bytes | None:
        deframer = MtDeframer(host_side=False)
        for frame in deframer.feed(tx):
            if frame.cmd1 == int(MtSysCommand.ZS_BACKUP_EXPORT):
                cursor, _ = struct.unpack_from("<HH", frame.payload, 0)
                return _encode_export_srsp(
                    status=int(MtStatus.SUCCESS),
                    generation=1,
                    next_cursor=cursor,
                    chunk=b"\x01\x02",
                )
        return None

    async with MemoryTransport(on_write=_stall_responder) as tx:
        with pytest.raises(BackupWireError, match="cursor did not advance"):
            await RuntimeSession(tx, timeout=0.5).export_backup()


async def test_flash_session_connect_bootloader_and_readable_backend() -> None:
    assert isinstance(SblBackend(), ReadableBackend)
    assert isinstance(EspBackend(), ReadableBackend)
    assert not isinstance(GeckoBackend(), ReadableBackend)

    class _DummyReadableBackend:
        name = "dummy"

        def __init__(self, target: TargetInfo) -> None:
            self._target = target

        async def connect(self, transport: ByteTransport) -> None:
            _ = transport

        async def identify(self, transport: ByteTransport) -> TargetInfo:
            _ = transport
            return self._target

        def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
            _ = (target, image, force)

        async def erase(
            self,
            transport: ByteTransport,
            target: TargetInfo,
            image: FirmwareImage,
            *,
            mode: EraseMode = "full",
        ) -> None:
            _ = (transport, target, image, mode)

        async def write(
            self,
            transport: ByteTransport,
            target: TargetInfo,
            image: FirmwareImage,
            *,
            on_progress: WriteProgressCallback | None = None,
        ) -> None:
            _ = (transport, target, image, on_progress)

        async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
            _ = (transport, target, image)

        async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
            _ = (transport, target)

        async def read_memory(
            self,
            transport: ByteTransport,
            address: int,
            size: int,
            *,
            on_progress: WriteProgressCallback | None = None,
        ) -> bytes:
            _ = (transport, address, on_progress)
            return b"\xaa" * size

    dummy_target = TargetInfo(backend="dummy", chip_name="CC2652P7", flash_size=CC2652P7.flash_size, profile=None)
    dummy_driver: BootloaderBackend = _DummyReadableBackend(dummy_target)
    reg = BackendRegistry()
    reg.register(dummy_driver)

    async with MemoryTransport() as tx:
        sess = FlashSession(tx, backends=reg)
        driver, target = await sess.connect_bootloader(
            backend="dummy",
            entry_mode="bootloader_only",
            profile=CC2652P7,
        )
        assert isinstance(driver, ReadableBackend)
        assert target.profile == CC2652P7
        assert await driver.read_memory(tx, 0, 4) == b"\xaa\xaa\xaa\xaa"

        with pytest.raises(ValueError, match="Unsupported entry_mode"):
            await sess.connect_bootloader(backend="dummy", entry_mode=cast(EntryMode, "bogus"))
        with pytest.raises(FlashWriteError, match="Unknown"):
            await sess.connect_bootloader(backend="missing", entry_mode="bootloader_only")
        with pytest.raises(ImageValidationError, match="Unknown"):
            await sess.connect_bootloader(backend="dummy", entry_mode="bootloader_only", profile="no_such_profile")

    # Profile mismatch raises ImageValidationError.
    typed_target = TargetInfo(backend="dummy", chip_name="CC2652P7", flash_size=CC2652P7.flash_size, profile=CC2652P7)
    reg2 = BackendRegistry()
    reg2.register(_DummyReadableBackend(typed_target))
    async with MemoryTransport() as tx:
        sess2 = FlashSession(tx, backends=reg2)
        with pytest.raises(ImageValidationError, match="does not match requested profile"):
            await sess2.connect_bootloader(backend="dummy", entry_mode="bootloader_only", profile=EFR32MG24_1024K)


def _make_valid_gbl3(app_addr: int) -> bytes:
    body = bytearray()
    for tag_id, payload in (
        (Gbl3TagId.HEADER, struct.pack("<II", 0x03000000, 0)),
        (Gbl3TagId.PROG, struct.pack("<I", app_addr) + b"\x11\x22\x33\x44"),
    ):
        body.extend(struct.pack("<II", int(tag_id), len(payload)))
        body.extend(payload)
    body.extend(struct.pack("<II", int(Gbl3TagId.END), 4))
    crc = zlib.crc32(body) & 0xFFFFFFFF
    body.extend(struct.pack("<I", crc))
    return bytes(body)


def _make_valid_esp_app(payload: bytes, *, chip_id: int) -> bytes:
    header = struct.pack(
        "<BBBBIB3sHBHH4sB",
        ESP_IMAGE_MAGIC,
        1,
        0x02,
        0x20,
        0x40378000,
        0xEE,
        b"\x00\x00\x00",
        chip_id,
        0,
        0,
        0,
        b"\x00\x00\x00\x00",
        1,
    )
    body = bytearray(header)
    body.extend(struct.pack("<II", 0x3FC88000, len(payload)))
    body.extend(payload)
    checksum = ESP_IMAGE_CHECKSUM_SEED
    for byte in payload:
        checksum ^= byte
    end_after_checksum = ((len(body) // 16) + 1) * 16
    body.extend(b"\x00" * (end_after_checksum - 1 - len(body)))
    body.append(checksum)
    body.extend(hashlib.sha256(body).digest())
    return bytes(body)


def test_validate_firmware_across_backends_and_formats() -> None:
    # 1. Gecko GBL3 happy path & wrong format rejection.
    gbl = _make_valid_gbl3(0x08006000)
    gbl_img = validate_firmware(gbl, backend="gecko", profile=EFR32MG24_1024K, expected_profile=EFR32MG24_1024K)
    assert gbl_img.format is FirmwareFormat.GBL3

    with pytest.raises(ImageError, match="Unsupported firmware format"):
        validate_firmware(b"\x00\x01\x02\x03", backend="gecko", profile=EFR32MG24_1024K)

    # 2. SBL IHEX happy path (with automatic 4-byte alignment) & empty/raw rejection.
    ccfg_page = bytearray(b"\xff" * 0x2000)
    ccfg_page[0x1FD8:0x1FDC] = struct.pack("<I", 0xC5FE0FC5)  # BL_CONFIG
    ccfg_page[0x1FEC:0x1FF0] = struct.pack("<I", 0x00000000)  # IMAGE_VALID_CONF
    sparse = SparseHex()
    sparse.put_bytes(0x00000000, b"\x01\x02\x03")  # intentionally unaligned 3 bytes
    sparse.put_bytes(CC2652P7.flash_size - 0x2000, bytes(ccfg_page))
    ihex_bytes = sparse.to_bytes()

    sbl_img = validate_firmware(ihex_bytes, backend="sbl", profile=CC2652P7, coalesce_gap=0)
    assert sbl_img.segments()[0].size == 4
    assert sbl_img.segments()[0].data == b"\x01\x02\x03\xff"

    # Pre-built FirmwareImage enforces accepted_formats and segment alignment too.
    assert validate_firmware(sbl_img, backend="sbl", profile=CC2652P7, coalesce_gap=0) is sbl_img
    unaligned_ihex_img = FirmwareImage.from_bytes(ihex_bytes, format=FirmwareFormat.IHEX)
    aligned_from_img = validate_firmware(unaligned_ihex_img, backend="sbl", profile=CC2652P7, coalesce_gap=0)
    assert aligned_from_img.segments()[0].size == 4
    raw_bin_img = FirmwareImage.from_bytes(b"\xff" * 16, format=FirmwareFormat.RAW_BIN)
    with pytest.raises(ImageError, match="Unsupported firmware format"):
        validate_firmware(raw_bin_img, backend="sbl", profile=CC2652P7)
    assert (
        validate_firmware(raw_bin_img, backend="sbl", profile=CC2652P7, allow_raw=True, force=True, coalesce_gap=0)
        is raw_bin_img
    )

    # ESP application images are checked against the selected ESP chip profile.
    esp_app = _make_valid_esp_app(b"\x11\x22\x33\x44", chip_id=ESP32_S3.image_chip_id)
    esp_img = validate_firmware(esp_app, backend="esp", profile=ESP32_S3)
    assert esp_img.format is FirmwareFormat.ESP_APP
    wrong_esp_app = _make_valid_esp_app(b"\x11\x22\x33\x44", chip_id=ESP32.image_chip_id)
    with pytest.raises(ImageValidationError, match="does not match target"):
        validate_firmware(wrong_esp_app, backend="esp", profile=ESP32_S3)
    with pytest.raises(ImageValidationError, match="Unsupported ESP profile"):
        validate_firmware(esp_app, backend="esp", profile=CC2652P7)

    # Empty IHEX (EOF only) rejected with ImageError for both raw bytes and pre-built FirmwareImage.
    with pytest.raises(ImageError, match="no data records"):
        validate_firmware(b":00000001FF\n", backend="sbl", profile=CC2652P7)
    empty_ihex_img = FirmwareImage.from_bytes(b":00000001FF\n", format=FirmwareFormat.IHEX)
    with pytest.raises(ImageError, match="no data records"):
        validate_firmware(empty_ihex_img, backend="sbl", profile=CC2652P7)

    # Raw .bin rejected unless allow_raw=True.
    raw_bin = b"\xff" * 16
    with pytest.raises(ImageError, match="Unsupported firmware format"):
        validate_firmware(raw_bin, backend="sbl", profile=CC2652P7)
    raw_img = validate_firmware(raw_bin, backend="sbl", profile=CC2652P7, allow_raw=True, force=True, coalesce_gap=0)
    assert raw_img.format is FirmwareFormat.RAW_BIN

    # Out-of-range GBL flash address raises ImageValidationError.
    bad_gbl = _make_valid_gbl3(0x00004000)
    with pytest.raises(ImageValidationError):
        validate_firmware(bad_gbl, backend="gecko", profile=EFR32MG24_1024K, expected_profile=EFR32MG24_1024K)


def test_builtin_backend_capabilities() -> None:
    sbl = get_backend_entry("sbl")
    assert sbl.supports_read_memory is True
    assert sbl.default_entry_mode == "hardware_only"
    assert sbl.supports_crash_loop_detection is False
    assert sbl.supports_secondary_ieee is True

    gecko = get_backend_entry("gecko")
    assert gecko.supports_read_memory is False
    assert gecko.default_entry_mode == "app_only"
    assert gecko.supports_crash_loop_detection is True
    assert gecko.supports_secondary_ieee is False

    esp = get_backend_entry("esp")
    assert esp.supports_read_memory is True
    assert esp.default_entry_mode == "hardware_only"
    assert esp.supports_crash_loop_detection is False
    assert esp.supports_secondary_ieee is False


def test_reset_from_name() -> None:
    assert isinstance(reset_from_name("none"), NoopReset)
    dtr = reset_from_name("dtr_rts")
    assert isinstance(dtr, DtrRtsReset) and dtr.inverted is False
    dtr_inv = reset_from_name("dtr_rts_inverted")
    assert isinstance(dtr_inv, DtrRtsReset) and dtr_inv.inverted is True
    assert isinstance(reset_from_name("esp_classic"), EspClassicReset)
    assert isinstance(reset_from_name("esp_usb_jtag"), EspUsbJtagReset)
    esp_auto = reset_from_name("esp_auto", port="/dev/ttyACM0")
    assert isinstance(esp_auto, EspAutoReset)

    with pytest.raises(ValueError, match="Unsupported reset strategy"):
        reset_from_name("bogus")
    with pytest.raises(ValueError, match="Unsupported reset strategy"):
        reset_from_name("generic")
    with pytest.raises(ValueError, match="Unsupported reset strategy"):
        reset_from_name("generic2")
