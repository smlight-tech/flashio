# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Deterministic unit tests for EspBackend, StubImage, and EspClassicReset."""

from __future__ import annotations

import asyncio
import hashlib
import struct
import zlib
from typing import cast

import pytest
from conftest import FailingMemoryTransport
from wirespec import FirmwareFormat
from wirespec.esp import (
    CHIP_DETECT_MAGIC_REG_ADDR,
    ESP32,
    ESP32_S3,
    ESP_IMAGE_CHECKSUM_SEED,
    ESP_IMAGE_MAGIC,
    EspCommand,
    SlipDeframer,
    esp_checksum,
    slip_encode,
)

from flashio import (
    BackendRegistry,
    BootloaderBackend,
    BootloaderEntryError,
    EspBackend,
    EspClassicReset,
    FirmwareImage,
    FlashSession,
    FlashWriteError,
    ImageValidationError,
    MemoryTransport,
    ProbeRegistry,
    ProgressEvent,
    Stage,
    StubImage,
    TargetInfo,
    TcpTransport,
    VerificationError,
)


def _build_esp_app_image(
    payload: bytes,
    *,
    chip_id: int = ESP32_S3.image_chip_id,
    hash_appended: bool = True,
) -> bytes:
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
        1 if hash_appended else 0,
    )
    body = bytearray(header)
    body.extend(struct.pack("<II", 0x3FC88000, len(payload)))
    body.extend(payload)
    checksum = ESP_IMAGE_CHECKSUM_SEED
    for b in payload:
        checksum ^= b
    end_after_checksum = ((len(body) // 16) + 1) * 16
    body.extend(b"\x00" * (end_after_checksum - 1 - len(body)))
    body.append(checksum)
    if hash_appended:
        body.extend(hashlib.sha256(body).digest())
    return bytes(body)


def _esp_resp(
    cmd: int, *, value: int = 0, data: bytes = b"", status: int = 0, error: int = 0, stub: bool = False
) -> bytes:
    trailer = bytes((status, error)) if stub else bytes((status, error, 0, 0))
    body = data + trailer
    header = struct.pack("<BBHI", 0x01, cmd, len(body), value)
    return slip_encode(header + body)


class _FakeEspTarget:
    """In-memory ESP32/ESP32-S3 ROM + opt-in RAM stub responder."""

    def __init__(
        self,
        *,
        magic: int = 0x00000009,
        jedec_id: int = 0x1640EF,  # 4 MiB Winbond (capacity byte 0x16)
        extra_sync_replies: int = 2,
        corrupt_md5: bool = False,
        fail_cmd: int | None = None,
        fail_status: int = 1,
        fail_error: int = 0x05,
        corrupt_read_md5: bool = False,
        drop_reset: bool = False,
        security_info_payload: bytes | None = None,
    ) -> None:
        self.magic = magic
        self.jedec_id = jedec_id
        self.extra_sync_replies = extra_sync_replies
        self.corrupt_md5 = corrupt_md5
        self.fail_cmd = fail_cmd
        self.fail_status = fail_status
        self.fail_error = fail_error
        self.corrupt_read_md5 = corrupt_read_md5
        self.drop_reset = drop_reset
        self.security_info_payload = security_info_payload

        self.deframer = SlipDeframer()
        self.stub_active = False
        self.flash = bytearray(b"\xff" * (256 * 1024))
        self.commands_seen: list[int] = []
        self.baudrate_changes: list[tuple[int, int]] = []
        self.erased_regions: list[tuple[int, int]] = []
        self.erased_all = False
        self.mem_uploads: dict[int, bytearray] = {}
        self.stub_entry: int | None = None
        self.reset_called = False
        self.max_defl_block_seen = 0
        self.spi_set_flash_size: int | None = None

        self._regs: dict[int, int] = {}
        self._blocks = 0
        self._bs = 0
        self._expect_seq = 0
        self._defl_offset = 0
        self._defl_buf = bytearray()
        self._raw_active = False
        self._raw_offset = 0
        self._raw_size = 0
        self._raw_buf = bytearray()
        self._mem_active = False
        self._mem_offset = 0
        self._mem_buf = bytearray()
        self._read_queue: list[bytes] = []
        self._read_sent = 0

    def feed(self, tx: bytes) -> bytes | None:
        out = bytearray()
        for frame in self.deframer.feed(tx):
            # Stub READ_FLASH 4-byte LE ACK
            if self._read_queue and len(frame) == 4:
                (acked,) = struct.unpack("<I", frame)
                assert acked == self._read_sent, f"READ_FLASH ACK {acked} != cumulative sent {self._read_sent}"
                nxt = self._read_queue.pop(0)
                if self._read_queue:
                    self._read_sent += len(nxt)
                out.extend(slip_encode(nxt))
                continue

            if len(frame) < 8:
                continue
            direction, cmd, size, csum = struct.unpack_from("<BBHI", frame, 0)
            assert direction == 0x00
            assert len(frame) == 8 + size
            payload = frame[8 : 8 + size]
            self.commands_seen.append(cmd)

            if self.fail_cmd == cmd:
                out.extend(_esp_resp(cmd, status=self.fail_status, error=self.fail_error, stub=self.stub_active))
                continue

            if cmd == int(EspCommand.SYNC):
                for _ in range(1 + self.extra_sync_replies):
                    out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.READ_REG):
                (addr,) = struct.unpack("<I", payload)
                val = self.magic if addr == CHIP_DETECT_MAGIC_REG_ADDR else self._regs.get(addr, 0)
                out.extend(_esp_resp(cmd, value=val, stub=self.stub_active))
            elif cmd == int(EspCommand.GET_SECURITY_INFO):
                if self.security_info_payload is None:
                    out.extend(_esp_resp(cmd, status=1, error=0x05, stub=self.stub_active))
                else:
                    out.extend(_esp_resp(cmd, data=self.security_info_payload, stub=self.stub_active))
            elif cmd == int(EspCommand.WRITE_REG):
                addr, value, _mask, _delay = struct.unpack("<IIII", payload)
                self._regs[addr] = value
                # Simulate SPI1 CMD.USR (bit 18) executing RDID (0x9F) into W0
                if addr == 0x3FF42000 and (value & (1 << 18)):
                    if (self._regs.get(0x3FF42024, 0) & 0xFF) == 0x9F:
                        self._regs[0x3FF42080] = self.jedec_id
                    self._regs[addr] = 0
                elif addr == 0x60002000 and (value & (1 << 18)):
                    if (self._regs.get(0x60002020, 0) & 0xFF) == 0x9F:
                        self._regs[0x60002058] = self.jedec_id
                    self._regs[addr] = 0
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.SPI_ATTACH):
                if not self.stub_active:
                    assert payload == b"\x00" * 8
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.SPI_SET_PARAMS):
                _fid, total_sz, _bs, _ss, _ps, _sm = struct.unpack("<IIIIII", payload)
                self.spi_set_flash_size = total_sz
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.CHANGE_BAUDRATE):
                new_b, old_b = struct.unpack("<II", payload)
                self.baudrate_changes.append((new_b, old_b))
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.FLASH_DEFL_BEGIN):
                _uncomp_sz, blocks, bs, offset = struct.unpack("<IIII", payload)
                assert blocks > 0 and bs > 0
                self._blocks = blocks
                self._bs = bs
                self._expect_seq = 0
                self._defl_offset = offset
                self._defl_buf = bytearray()
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.FLASH_DEFL_DATA):
                data_len, seq, z0, z1 = struct.unpack_from("<IIII", payload, 0)
                assert seq == self._expect_seq
                assert seq < self._blocks
                assert z0 == 0 and z1 == 0
                assert len(payload) == 16 + data_len
                assert data_len <= self._bs
                self._expect_seq += 1
                block = payload[16 : 16 + data_len]
                assert csum == esp_checksum(block)
                if not self.stub_active:
                    assert len(block) <= 0x0400, f"ROM bootloader rejects >1 KiB FLASH_DEFL_DATA ({len(block)} B)"
                self.max_defl_block_seen = max(self.max_defl_block_seen, len(block))
                self._defl_buf.extend(block)
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.FLASH_DEFL_END):
                assert payload == b"\x01\x00\x00\x00"
                assert self._expect_seq == self._blocks
                raw = zlib.decompress(bytes(self._defl_buf))
                self.flash[self._defl_offset : self._defl_offset + len(raw)] = raw
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.FLASH_BEGIN):
                sz, blocks, bs, offset = struct.unpack("<IIII", payload)
                assert blocks > 0 and bs > 0
                self._blocks = blocks
                self._bs = bs
                self._expect_seq = 0
                self._raw_active = True
                self._raw_offset = offset
                self._raw_size = sz
                self._raw_buf = bytearray()
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.FLASH_DATA):
                data_len, seq, z0, z1 = struct.unpack_from("<IIII", payload, 0)
                assert seq == self._expect_seq
                assert seq < self._blocks
                assert z0 == 0 and z1 == 0
                assert len(payload) == 16 + data_len
                assert data_len <= self._bs
                self._expect_seq += 1
                block = payload[16 : 16 + data_len]
                assert csum == esp_checksum(block)
                self._raw_buf.extend(block)
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.FLASH_END):
                (stay,) = struct.unpack("<I", payload)
                if self._raw_active:
                    assert self._expect_seq == self._blocks
                    self._raw_active = False
                if self._raw_buf:
                    raw = bytes(self._raw_buf[: self._raw_size])
                    self.flash[self._raw_offset : self._raw_offset + len(raw)] = raw
                    self._raw_buf.clear()
                if stay == 0:
                    self.reset_called = True
                    if self.drop_reset:
                        return None
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.SPI_FLASH_MD5):
                offset, sz, _, _ = struct.unpack("<IIII", payload)
                digest = hashlib.md5(self.flash[offset : offset + sz]).digest()
                if self.corrupt_md5:
                    digest = bytes([digest[0] ^ 0xFF]) + digest[1:]
                md5_data = digest if self.stub_active else digest.hex().encode("ascii")
                out.extend(_esp_resp(cmd, data=md5_data, stub=self.stub_active))
            elif cmd == int(EspCommand.MEM_BEGIN):
                _sz, blocks, bs, offset = struct.unpack("<IIII", payload)
                if self._mem_active:
                    assert self._expect_seq == self._blocks
                assert blocks > 0 and bs > 0
                self._blocks = blocks
                self._bs = bs
                self._expect_seq = 0
                self._mem_active = True
                self._mem_offset = offset
                self._mem_buf = bytearray()
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.MEM_DATA):
                data_len, seq, z0, z1 = struct.unpack_from("<IIII", payload, 0)
                assert seq == self._expect_seq
                assert seq < self._blocks
                assert z0 == 0 and z1 == 0
                assert len(payload) == 16 + data_len
                assert data_len <= self._bs
                self._expect_seq += 1
                block = payload[16 : 16 + data_len]
                assert csum == esp_checksum(block)
                self._mem_buf.extend(block)
                out.extend(_esp_resp(cmd, stub=self.stub_active))
                self.mem_uploads[self._mem_offset] = bytearray(self._mem_buf)
            elif cmd == int(EspCommand.MEM_END):
                assert payload[:4] == b"\x00\x00\x00\x00"
                assert self._expect_seq == self._blocks
                self._mem_active = False
                _no_entry, entry = struct.unpack("<II", payload)
                self.stub_entry = entry
                out.extend(_esp_resp(cmd, stub=self.stub_active))
                self.stub_active = True
                out.extend(slip_encode(b"OHAI"))
            elif cmd == int(EspCommand.ERASE_FLASH):
                self.erased_all = True
                self.flash[:] = b"\xff" * len(self.flash)
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.ERASE_REGION):
                offset, sz = struct.unpack("<II", payload)
                self.erased_regions.append((offset, sz))
                self.flash[offset : offset + sz] = b"\xff" * sz
                out.extend(_esp_resp(cmd, stub=self.stub_active))
            elif cmd == int(EspCommand.READ_FLASH):
                offset, sz, bs, _inflight = struct.unpack("<IIII", payload)
                region = bytes(self.flash[offset : offset + sz])
                chunks = [region[i : i + bs] for i in range(0, len(region), bs)]
                digest = hashlib.md5(region).digest()
                if self.corrupt_read_md5:
                    digest = bytes([digest[0] ^ 0x01]) + digest[1:]
                self._read_queue = [*chunks, digest]
                first = self._read_queue.pop(0)
                self._read_sent = len(first)
                out.extend(_esp_resp(cmd, stub=self.stub_active))
                out.extend(slip_encode(first))
            elif cmd == int(EspCommand.RUN_USER_CODE):
                # Real esp-flasher-stub jumps directly to user code without replying.
                self.reset_called = True
                self.stub_active = False

        return bytes(out) if out else None


async def test_esp_classic_reset_ordering_and_cancellation() -> None:
    events: list[tuple[str, object]] = []

    class _RecordingTransport(MemoryTransport):
        async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
            events.append(("lines", (dtr, rts)))
            await super().set_lines(dtr=dtr, rts=rts)

        async def clear_rx(self) -> None:
            events.append(("clear_rx", None))
            await super().clear_rx()

    strategy = EspClassicReset(reset_delay_s=0.0, hold_delay_s=0.0, settle_delay_s=0.0)
    async with _RecordingTransport() as tx:
        await strategy.invoke(tx)
        assert events == [
            ("lines", (False, True)),
            ("lines", (True, False)),
            ("lines", (False, None)),
            ("clear_rx", None),
        ]

    # Rejects non-SerialControl transport
    tcp = TcpTransport("127.0.0.1", 6638)
    with pytest.raises(BootloaderEntryError, match="SerialControl"):
        await strategy.invoke(tcp)

    # Releases lines in finally on mid-sequence cancellation
    cancel_events: list[tuple[bool | None, bool | None]] = []

    class _SlowTransport(MemoryTransport):
        async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
            cancel_events.append((dtr, rts))
            await super().set_lines(dtr=dtr, rts=rts)

    slow_strat = EspClassicReset(reset_delay_s=5.0, hold_delay_s=0.0, settle_delay_s=0.0)
    async with _SlowTransport() as slow_tx:
        task = asyncio.create_task(slow_strat.invoke(slow_tx))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cancel_events[-1] == (False, False)


async def test_esp_backend_rom_compressed_flash_and_verify_esp32_and_s3() -> None:
    assert isinstance(EspBackend(), BootloaderBackend)
    assert "esp" in BackendRegistry.with_defaults(load_plugins=False)

    for magic, chip in ((0x00F01D83, ESP32), (0x00000009, ESP32_S3)):
        target_sim = _FakeEspTarget(magic=magic)
        app_bytes = _build_esp_app_image(bytes((i * 13 + 5) & 0xFF for i in range(4096)), chip_id=chip.image_chip_id)
        image = FirmwareImage.from_bytes(app_bytes, format=FirmwareFormat.ESP_APP, base_address=0x10000)

        backend = EspBackend(
            sync_timeout=0.2,
            command_timeout=0.5,
            erase_timeout=0.5,
            flash_baudrate=921600,
            block_size=1024,
            flash_size=256 * 1024,
        )
        backends = BackendRegistry()
        backends.register(backend)
        progress: list[ProgressEvent] = []

        async with MemoryTransport(baudrate=115200, on_write=target_sim.feed) as tx:
            session = FlashSession(tx, probes=ProbeRegistry(), backends=backends)
            result = await session.flash(
                image,
                backend="esp",
                entry_mode="bootloader_only",
                on_progress=progress.append,
            )
            assert tx.baudrate == 921600

        assert result.target.chip_name == chip.name
        assert result.verified is True
        assert target_sim.baudrate_changes == [(921600, 0)]
        assert target_sim.reset_called is True
        assert bytes(target_sim.flash[0x10000 : 0x10000 + len(app_bytes)]) == app_bytes

        write_events = [(e.current, e.total) for e in progress if e.stage == Stage.WRITE]
        assert write_events[0] == (0, len(app_bytes))
        assert write_events[-1] == (len(app_bytes), len(app_bytes))
        assert write_events.count((len(app_bytes), len(app_bytes))) == 1


async def test_esp_backend_uncompressed_write_and_md5_mismatch() -> None:
    target_sim = _FakeEspTarget(magic=0x00000009)
    raw_data = bytes(range(256)) * 6
    image = FirmwareImage.from_bytes(raw_data, format=FirmwareFormat.RAW_BIN, base_address=0x20000)
    backend = EspBackend(sync_timeout=0.2, command_timeout=0.5, compressed=False, flash_size=256 * 1024)

    async with MemoryTransport(on_write=target_sim.feed) as tx:
        await backend.connect(tx)
        info = await backend.identify(tx)
        backend.validate(info, image)
        await backend.write(tx, info, image)
        await backend.verify(tx, info, image)
    assert bytes(target_sim.flash[0x20000 : 0x20000 + len(raw_data)]) == raw_data

    # Corrupt MD5 response -> VerificationError
    bad_md5_sim = _FakeEspTarget(magic=0x00000009, corrupt_md5=True)
    async with MemoryTransport(on_write=bad_md5_sim.feed) as tx:
        await backend.connect(tx)
        info = await backend.identify(tx)
        await backend.write(tx, info, image)
        with pytest.raises(VerificationError, match="MD5 mismatch"):
            await backend.verify(tx, info, image)


async def test_esp_backend_ram_stub_read_memory_and_erase_region() -> None:
    stub = StubImage(
        text=b"\xaa" * 512, text_start=0x40378000, data=b"\xbb" * 64, data_start=0x3FC88000, entry=0x40378004
    )
    target_sim = _FakeEspTarget(magic=0x00000009)
    sample = bytes((i * 17 + 3) & 0xFF for i in range(8192))
    target_sim.flash[0x10000 : 0x10000 + len(sample)] = sample

    backend = EspBackend(sync_timeout=0.2, command_timeout=0.5, erase_timeout=0.5, stub=stub, flash_size=256 * 1024)
    read_progress: list[tuple[int, int]] = []

    async with MemoryTransport(on_write=target_sim.feed) as tx:
        await backend.connect(tx)
        info = await backend.identify(tx)
        assert info.metadata["stub"] == "true"
        assert target_sim.stub_entry == 0x40378004
        assert target_sim.mem_uploads == {
            0x40378000: bytearray(b"\xaa" * 512),
            0x3FC88000: bytearray(b"\xbb" * 64),
        }
        assert bytes.fromhex("c0 00 06 08 00 00 00 00 00 00 00 00 00 04 80 37 40 c0") in tx.tx_bytes()

        got = await backend.read_memory(
            tx,
            0x10000,
            len(sample),
            block_size=4096,
            on_progress=lambda cur, tot: read_progress.append((cur, tot)),
        )
        assert got == sample
        assert read_progress == [(0, 8192), (4096, 8192), (8192, 8192)]

        await backend.erase_region(tx, 0x10000, 8192)
        assert target_sim.erased_regions == [(0x10000, 8192)]
        assert bytes(target_sim.flash[0x10000 : 0x10000 + 8192]) == b"\xff" * 8192

        with pytest.raises(ValueError, match="4096-byte aligned"):
            await backend.erase_region(tx, 0x10001, 4096)

        await backend.reset(tx, info)
        assert target_sim.reset_called is True

    # Calling read_memory / erase_region without stub active when allow_default_stub=False raises FlashWriteError
    rom_backend = EspBackend(sync_timeout=0.2, command_timeout=0.5, allow_default_stub=False)
    rom_sim = _FakeEspTarget(magic=0x00000009)
    async with MemoryTransport(on_write=rom_sim.feed) as tx:
        await rom_backend.connect(tx)
        with pytest.raises(FlashWriteError, match="active ESP RAM stub"):
            await rom_backend.read_memory(tx, 0, 16)
        with pytest.raises(FlashWriteError, match="active ESP RAM stub"):
            await rom_backend.erase_region(tx, 0, 4096)

    # Corrupt READ_FLASH MD5 trailer -> VerificationError
    bad_read_sim = _FakeEspTarget(magic=0x00000009, corrupt_read_md5=True)
    async with MemoryTransport(on_write=bad_read_sim.feed) as tx:
        await backend.connect(tx)
        with pytest.raises(VerificationError, match="READ_FLASH MD5 mismatch"):
            await backend.read_memory(tx, 0x10000, 4096)


async def test_esp_backend_validation_error_paths_and_reset_fallback() -> None:
    backend = EspBackend(sync_timeout=0.02, sync_attempts=2, command_timeout=0.05)

    # Validation guards
    target = TargetInfo(backend="esp", chip_name="ESP32-S3", flash_size=65536, metadata={"chip_id": "0x0009"})
    with pytest.raises(ImageValidationError, match="ESP image or raw binary"):
        backend.validate(
            target, FirmwareImage.from_bytes(b"\xeb\x17\xa6\x03" + b"\x00" * 16, format=FirmwareFormat.GBL3)
        )
    with pytest.raises(ImageValidationError, match="empty"):
        backend.validate(target, FirmwareImage.from_bytes(b"", format=FirmwareFormat.RAW_BIN))
    with pytest.raises(ImageValidationError, match="exceeds flash size"):
        backend.validate(
            target, FirmwareImage.from_bytes(b"\x01" * 16, format=FirmwareFormat.RAW_BIN, base_address=65536)
        )

    wrong_chip_img = FirmwareImage.from_bytes(
        _build_esp_app_image(b"\x11\x22\x33\x44", chip_id=ESP32.image_chip_id),
        format=FirmwareFormat.ESP_APP,
    )
    with pytest.raises(ImageValidationError, match="does not match target"):
        backend.validate(target, wrong_chip_img)
    backend.validate(target, wrong_chip_img, force=True)

    corrupt_img = bytearray(_build_esp_app_image(b"\x11\x22\x33\x44", chip_id=ESP32_S3.image_chip_id))
    corrupt_img[-1] ^= 0xFF
    with pytest.raises(ImageValidationError, match="Invalid ESP application image"):
        backend.validate(target, FirmwareImage.from_bytes(bytes(corrupt_img), format=FirmwareFormat.ESP_APP))

    # Sync timeout -> BootloaderEntryError
    async with MemoryTransport() as silent:
        with pytest.raises(BootloaderEntryError, match="failed to answer SYNC"):
            await backend.connect(silent)

    # Unknown chip magic -> BootloaderEntryError (must not probe GET_SECURITY_INFO for non-zero magic)
    unknown_sim = _FakeEspTarget(magic=0xDEADBEEF)
    async with MemoryTransport(on_write=unknown_sim.feed) as tx:
        await backend.connect(tx)
        with pytest.raises(BootloaderEntryError, match="Unknown ESP chip detect magic"):
            await backend.identify(tx)
    assert int(EspCommand.GET_SECURITY_INFO) not in unknown_sim.commands_seen

    # Non-zero status on SPI_SET_PARAMS -> BootloaderEntryError
    fail_sim = _FakeEspTarget(magic=0x00000009, fail_cmd=int(EspCommand.SPI_SET_PARAMS))
    async with MemoryTransport(on_write=fail_sim.feed) as tx:
        await backend.connect(tx)
        with pytest.raises(BootloaderEntryError, match="failed"):
            await backend.identify(tx)

    # OSError on write -> TransportError
    async with FailingMemoryTransport(BrokenPipeError("usb unplugged")) as broken:
        with pytest.raises(BootloaderEntryError, match="failed to answer SYNC"):
            await backend.connect(broken)

    # Soft reset timeout falls back to RTS pulse on SerialControl
    drop_sim = _FakeEspTarget(magic=0x00000009, drop_reset=True)
    async with MemoryTransport(on_write=drop_sim.feed) as tx:
        await backend.connect(tx)
        await backend.reset(tx, target)
        assert tx.rts_history == [True, False]
        assert tx.dtr_history == [False, False]

    # StubImage validation
    with pytest.raises(ValueError, match="non-empty"):
        StubImage(text=b"", text_start=0, entry=0)
    with pytest.raises(ValueError, match="positive"):
        EspBackend(sync_attempts=cast(int, True))


async def test_bundled_esp_stubs_and_on_demand_autoload() -> None:
    from flashio import default_esp_stub

    esp32_stub = default_esp_stub("ESP32")
    assert len(esp32_stub.text) > 1000
    assert esp32_stub.text_start == 0x400A8000
    assert esp32_stub.entry == 0x400A8CF0
    assert esp32_stub.text_start % 4 == 0
    assert esp32_stub.data_start % 4 == 0
    assert esp32_stub.entry % 4 == 0

    s3_stub = default_esp_stub("ESP32-S3")
    assert s3_stub == default_esp_stub("esp32s3")
    assert len(s3_stub.text) > 1000
    assert s3_stub.text_start == 0x40378000
    assert s3_stub.entry == 0x40379290
    assert s3_stub.text_start % 4 == 0
    assert s3_stub.data_start % 4 == 0
    assert s3_stub.entry % 4 == 0

    with pytest.raises(BootloaderEntryError, match="No bundled ESP RAM stub"):
        default_esp_stub("ESP99")

    # On-demand auto-load during read_memory() and erase_region() without caller-supplied stub
    target_sim = _FakeEspTarget(magic=0x00000009)
    sample = bytes((i * 11 + 7) & 0xFF for i in range(4096))
    target_sim.flash[0x10000 : 0x10000 + len(sample)] = sample

    backend = EspBackend(sync_timeout=0.2, command_timeout=0.5, erase_timeout=0.5, flash_size=256 * 1024)
    async with MemoryTransport(on_write=target_sim.feed) as tx:
        await backend.connect(tx)
        assert int(EspCommand.MEM_END) not in target_sim.commands_seen

        got = await backend.read_memory(tx, 0x10000, len(sample))
        assert got == sample
        assert target_sim.stub_active is True
        assert target_sim.stub_entry == s3_stub.entry

        await backend.erase_region(tx, 0x10000, 4096)
        assert target_sim.erased_regions == [(0x10000, 4096)]

    # Explicit load_stub(tx) with stub=None also loads bundled ESP32 stub
    esp32_sim = _FakeEspTarget(magic=0x00F01D83)
    async with MemoryTransport(on_write=esp32_sim.feed) as tx:
        await backend.connect(tx)
        await backend.load_stub(tx)
        assert esp32_sim.stub_active is True
        assert esp32_sim.stub_entry == esp32_stub.entry


async def test_esp_jedec_flash_size_detection_rom_block_cap_and_erase_flash() -> None:
    # 1. JEDEC RDID capacity detection: 4 MiB (0x16), 8 MiB (0x17), 16 MiB (0x18) on ESP32 & ESP32-S3
    for magic, jedec_id, expected_size in (
        (0x00F01D83, 0x1640EF, 4 * 1024 * 1024),
        (0x00000009, 0x1740EF, 8 * 1024 * 1024),
        (0x00000009, 0x1840EF, 16 * 1024 * 1024),
    ):
        sim = _FakeEspTarget(magic=magic, jedec_id=jedec_id)
        backend = EspBackend(sync_timeout=0.2, command_timeout=0.5)
        async with MemoryTransport(on_write=sim.feed) as tx:
            await backend.connect(tx)
            info = await backend.identify(tx)
        assert info.flash_size == expected_size
        assert sim.spi_set_flash_size == expected_size
        assert info.metadata["jedec_id"] == f"0x{jedec_id:06X}"

    # Invalid JEDEC IDs (0x000000, 0xFFFFFF, out-of-range 0x10) rejected cleanly
    for bad_id in (0x000000, 0xFFFFFF, 0x1040EF):
        bad_sim = _FakeEspTarget(magic=0x00000009, jedec_id=bad_id)
        backend = EspBackend(sync_timeout=0.2, command_timeout=0.5)
        async with MemoryTransport(on_write=bad_sim.feed) as tx:
            await backend.connect(tx)
            with pytest.raises(BootloaderEntryError, match="Invalid SPI flash JEDEC ID"):
                await backend.identify(tx)

    # 2. Compressed write with allow_default_stub=False clamps blocks to <= 1 KiB for ROM bootloader
    incompressible = bytes((i * 197 + (i >> 3) * 31) & 0xFF for i in range(4096))
    img = FirmwareImage.from_bytes(incompressible, format=FirmwareFormat.RAW_BIN, base_address=0x10000)

    rom_sim = _FakeEspTarget(magic=0x00000009)
    rom_only = EspBackend(
        sync_timeout=0.2,
        command_timeout=0.5,
        block_size=0x4000,
        compressed=True,
        allow_default_stub=False,
    )
    async with MemoryTransport(on_write=rom_sim.feed) as tx:
        await rom_only.connect(tx)
        info = await rom_only.identify(tx)
        await rom_only.write(tx, info, img)
        assert rom_sim.stub_active is False
        assert 0 < rom_sim.max_defl_block_seen <= 0x0400

    # With allow_default_stub=True (default), compressed write auto-loads stub and uses >1 KiB blocks
    stub_sim = _FakeEspTarget(magic=0x00000009)
    stub_auto = EspBackend(sync_timeout=0.2, command_timeout=0.5, block_size=0x4000, compressed=True)
    async with MemoryTransport(on_write=stub_sim.feed) as tx:
        await stub_auto.connect(tx)
        info = await stub_auto.identify(tx)
        await stub_auto.write(tx, info, img)
        assert stub_sim.stub_active is True
        assert stub_sim.max_defl_block_seen > 0x0400

    # 3. Full-chip erase_flash() (0xD0) auto-loads stub; fails when allow_default_stub=False
    erase_sim = _FakeEspTarget(magic=0x00000009)
    erase_sim.flash[0:16] = b"\xaa" * 16
    async with MemoryTransport(on_write=erase_sim.feed) as tx:
        await stub_auto.connect(tx)
        await stub_auto.erase_flash(tx, timeout=1.0)
        assert erase_sim.stub_active is True
        assert erase_sim.erased_all is True
        assert bytes(erase_sim.flash[0:16]) == b"\xff" * 16

    no_stub_sim = _FakeEspTarget(magic=0x00000009)
    async with MemoryTransport(on_write=no_stub_sim.feed) as tx:
        await rom_only.connect(tx)
        with pytest.raises(FlashWriteError, match="active ESP RAM stub"):
            await rom_only.erase_flash(tx, timeout=1.0)


async def test_esp_get_security_info_chip_id_fallback() -> None:
    # 1. magic=0x00000000 falls back to GET_SECURITY_INFO (0x14) and resolves ESP32-S3 (chip_id=9).
    s3_sec = struct.pack("<IB7BII", 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0)
    sim_s3 = _FakeEspTarget(magic=0x00000000, jedec_id=0x1840EF, security_info_payload=s3_sec)
    backend = EspBackend(sync_timeout=0.2, command_timeout=0.5)
    async with MemoryTransport(on_write=sim_s3.feed) as tx:
        await backend.connect(tx)
        info = await backend.identify(tx)
        assert info.chip_name == "ESP32-S3"
        assert info.flash_size == 16 * 1024 * 1024
        assert info.metadata["chip_id"] == "0x0009"

    # 2. Newer/unsupported chip_id (e.g. 0x0020) reports a clear Unsupported ESP chip_id error.
    unk_sec = bytes.fromhex("0000000000000000000014142000000000000000")
    sim_unk = _FakeEspTarget(magic=0x00000000, security_info_payload=unk_sec)
    async with MemoryTransport(on_write=sim_unk.feed) as tx:
        await backend.connect(tx)
        with pytest.raises(BootloaderEntryError, match="Unsupported ESP chip_id 0x0020"):
            await backend.identify(tx)

    # 3. magic=0x00000000 with failed GET_SECURITY_INFO raises clear BootloaderEntryError.
    sim_fail = _FakeEspTarget(magic=0x00000000, security_info_payload=None)
    async with MemoryTransport(on_write=sim_fail.feed) as tx:
        await backend.connect(tx)
        with pytest.raises(BootloaderEntryError, match="GET_SECURITY_INFO failed"):
            await backend.identify(tx)


async def test_esp_stub_change_baudrate_passes_old_baud() -> None:
    stub = StubImage(
        text=b"\xaa" * 512,
        text_start=0x40378000,
        data=b"\xbb" * 64,
        data_start=0x3FC88000,
        entry=0x40378004,
    )
    sim = _FakeEspTarget(magic=0x00000009)
    backend = EspBackend(
        sync_timeout=0.2,
        command_timeout=0.5,
        stub=stub,
        flash_baudrate=921600,
    )

    async with MemoryTransport(baudrate=115200, on_write=sim.feed) as tx:
        await backend.connect(tx)
        assert sim.stub_active is True
        assert tx.baudrate == 921600
        assert sim.baudrate_changes == [(921600, 115200)]

        await backend.change_baudrate(tx, 460800)
        assert tx.baudrate == 460800
        assert sim.baudrate_changes == [(921600, 115200), (460800, 921600)]


@pytest.mark.parametrize(
    ("sec_payload", "expected_chip", "error_match"),
    [
        pytest.param(
            b"\x00" * 12,
            None,
            "GET_SECURITY_INFO omitted chip_id",
            id="12b-omitted-chip-id",
        ),
        pytest.param(
            b"\x00" * 12 + struct.pack("<I", 9),
            "ESP32-S3",
            None,
            id="16b-esp32-s3",
        ),
        pytest.param(
            b"\x00" * 12 + struct.pack("<II", 0xFFFFFFFF, 0),
            None,
            "Unsupported ESP chip_id 0xFFFFFFFF",
            id="20b-unsupported-chip-id",
        ),
        pytest.param(
            b"\x00" * 12 + struct.pack("<II", 5, 3),
            None,
            "SPI flash JEDEC RDID register map not defined for 'ESP32-C3'",
            id="20b-esp32-c3-no-spi1-map",
        ),
        pytest.param(
            b"\x00" * 8,
            None,
            "GET_SECURITY_INFO failed:.*payload too short",
            id="8b-payload-too-short",
        ),
    ],
)
async def test_esp_get_security_info_payload_variants(
    sec_payload: bytes,
    expected_chip: str | None,
    error_match: str | None,
) -> None:
    sim = _FakeEspTarget(magic=0x00000000, jedec_id=0x1840EF, security_info_payload=sec_payload)
    backend = EspBackend(sync_timeout=0.2, command_timeout=0.5)
    async with MemoryTransport(on_write=sim.feed) as tx:
        await backend.connect(tx)
        if error_match is not None:
            with pytest.raises(BootloaderEntryError, match=error_match):
                await backend.identify(tx)
        else:
            info = await backend.identify(tx)
            assert info.chip_name == expected_chip
            assert info.flash_size == 16 * 1024 * 1024
            assert info.metadata["chip_id"] == "0x0009"


async def test_esp_slip_independent_golden_wire_vectors() -> None:
    # Hard-coded independent SLIP TX/RX vectors (no slip_encode or esp_checksum calls).
    # SYNC (0x08): dir=00 cmd=08 size=0x0024 csum=0x00000000 + 07 07 12 20 + 0x55 * 32
    expected_sync_tx = bytes.fromhex("c0 00 08 24 00 00 00 00 00 07 07 12 20" + " 55" * 32 + " c0")
    rom_sync_rx = bytes.fromhex("c0 01 08 04 00 00 00 00 00 00 00 00 00 c0")

    # READ_REG (0x0A) for 0x40001000 -> ROM response with value=0x00000009 (ESP32-S3 magic)
    expected_read_reg_tx = bytes.fromhex("c0 00 0a 04 00 00 00 00 00 00 10 00 40 c0")
    rom_read_reg_rx = bytes.fromhex("c0 01 0a 04 00 09 00 00 00 00 00 00 00 c0")

    # Uncompressed FLASH_BEGIN (0x02) / FLASH_DATA (0x03) / FLASH_END (0x04) for 4-byte block 11 22 33 44.
    # Hand-computed checksum with literal seed 0xEF:
    #   0xEF ^ 0x11 = 0xFE; 0xFE ^ 0x22 = 0xDC; 0xDC ^ 0x33 = 0xEF; 0xEF ^ 0x44 = 0xAB
    # Header checksum field on wire (uint32 LE): ab 00 00 00.
    expected_flash_begin_tx = bytes.fromhex(
        "c0 00 02 10 00 00 00 00 00 04 00 00 00 01 00 00 00 04 00 00 00 00 00 01 00 c0"
    )
    rom_flash_begin_rx = bytes.fromhex("c0 01 02 04 00 00 00 00 00 00 00 00 00 c0")

    expected_flash_data_tx = bytes.fromhex(
        "c0 00 03 14 00 ab 00 00 00 04 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 11 22 33 44 c0"
    )
    rom_flash_data_rx = bytes.fromhex("c0 01 03 04 00 00 00 00 00 00 00 00 00 c0")

    expected_flash_end_tx = bytes.fromhex("c0 00 04 04 00 00 00 00 00 01 00 00 00 c0")
    rom_flash_end_rx = bytes.fromhex("c0 01 04 04 00 00 00 00 00 00 00 00 00 c0")

    script = [
        (expected_sync_tx, rom_sync_rx),
        (expected_read_reg_tx, rom_read_reg_rx),
        (expected_flash_begin_tx, rom_flash_begin_rx),
        (expected_flash_data_tx, rom_flash_data_rx),
        (expected_flash_end_tx, rom_flash_end_rx),
    ]
    step = 0

    def _on_write(data: bytes) -> bytes:
        nonlocal step
        assert step < len(script), f"Unexpected extra TX frame at step {step}: {data.hex()}"
        exp_tx, reply = script[step]
        assert data == exp_tx, f"Step {step} TX mismatch:\n  got: {data.hex()}\n  exp: {exp_tx.hex()}"
        step += 1
        return reply

    backend = EspBackend(
        sync_timeout=0.2,
        command_timeout=0.5,
        erase_timeout=0.5,
        compressed=False,
        block_size=4,
        allow_default_stub=False,
    )
    target = TargetInfo(backend="esp", chip_name="ESP32-S3", flash_size=256 * 1024, metadata={"chip_id": "0x0009"})
    image = FirmwareImage.from_bytes(bytes.fromhex("11 22 33 44"), format=FirmwareFormat.RAW_BIN, base_address=0x10000)

    async with MemoryTransport(on_write=_on_write) as tx:
        await backend.connect(tx)
        reg_val = await backend.read_reg(tx, 0x40001000)
        assert reg_val == 0x00000009
        await backend.write(tx, target, image)

    assert step == len(script)


async def test_esp_stub_run_user_code_succeeds_without_reply_on_byte_only_transport() -> None:
    from collections.abc import Buffer
    from types import TracebackType
    from typing import Self

    from flashio.transport.base import SerialControl

    class _ByteOnlyTransport:
        def __init__(self, inner: MemoryTransport) -> None:
            self._inner = inner

        async def open(self) -> None:
            await self._inner.open()

        async def close(self, *, clear_lines: bool = True) -> None:
            await self._inner.close(clear_lines=clear_lines)

        async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
            return await self._inner.read(n, timeout=timeout)

        async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
            return await self._inner.read_exact(n, timeout=timeout)

        async def write(self, data: Buffer) -> None:
            await self._inner.write(data)

        async def drain(self) -> None:
            await self._inner.drain()

        async def clear_rx(self) -> None:
            await self._inner.clear_rx()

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

    sim = _FakeEspTarget(magic=0x00000009)
    stub = StubImage(text=b"\x00" * 64, text_start=0x40380000, entry=0x40380000)
    backend = EspBackend(sync_timeout=0.1, command_timeout=0.2, stub=stub)
    reg = BackendRegistry()
    reg.register(backend)
    transport = _ByteOnlyTransport(MemoryTransport(on_write=sim.feed))
    assert not isinstance(transport, SerialControl)

    img = FirmwareImage.from_bytes(bytes(range(256)) * 4, format=FirmwareFormat.RAW_BIN, base_address=0x10000)
    async with transport:
        result = await FlashSession(transport, probes=ProbeRegistry(), backends=reg).flash(
            img,
            backend="esp",
            entry_mode="bootloader_only",
            force=True,
        )

    assert result.verified is True
    assert sim.reset_called is True
    assert sim.commands_seen[-1] == int(EspCommand.RUN_USER_CODE)


async def test_esp_read_flash_id_surfaces_spi1_restore_failure() -> None:
    sim = _FakeEspTarget(magic=0x00000009)
    write_reg_count = 0
    deframer = SlipDeframer()

    def _fail_restore_feed(tx: bytes) -> bytes | None:
        nonlocal write_reg_count
        for frame in deframer.feed(tx):
            if len(frame) > 1 and frame[1] == int(EspCommand.WRITE_REG):
                write_reg_count += 1
                if write_reg_count >= 6:
                    sim.commands_seen.append(int(EspCommand.WRITE_REG))
                    return _esp_resp(int(EspCommand.WRITE_REG), status=1, error=0x05)
        return sim.feed(tx)

    backend = EspBackend(sync_timeout=0.1, command_timeout=0.2)
    async with MemoryTransport(on_write=_fail_restore_feed) as transport:
        await backend.connect(transport)
        with pytest.raises(BootloaderEntryError, match="WRITE_REG"):
            await backend.identify(transport)
    # 5 RDID setup writes + both USER and USER2 restore writes must have been attempted.
    assert write_reg_count == 7


async def test_esp_read_flash_id_preserves_primary_error_and_stub_reset_oserror() -> None:
    sim = _FakeEspTarget(magic=0x00000009)
    write_reg_count = 0
    deframer = SlipDeframer()

    def _fail_rdid_and_restore(tx: bytes) -> bytes | None:
        nonlocal write_reg_count
        for frame in deframer.feed(tx):
            if len(frame) > 1 and frame[1] == int(EspCommand.WRITE_REG):
                write_reg_count += 1
                if write_reg_count >= 5:
                    return _esp_resp(int(EspCommand.WRITE_REG), status=1, error=0x05)
        return sim.feed(tx)

    backend = EspBackend(sync_timeout=0.1, command_timeout=0.2)
    async with MemoryTransport(on_write=_fail_rdid_and_restore) as tx:
        await backend.connect(tx)
        with pytest.raises(BootloaderEntryError, match="WRITE_REG"):
            await backend.identify(tx)
    assert write_reg_count == 7

    from collections.abc import Buffer

    from flashio.errors import TransportError

    class _WriteOsErrTransport(MemoryTransport):
        async def write(self, data: Buffer) -> None:
            del data
            raise OSError("serial disconnected")

    backend_stub = EspBackend(sync_timeout=0.1, command_timeout=0.2)
    async with _WriteOsErrTransport() as err_tx:
        backend_stub._state(err_tx).stub_active = True
        with pytest.raises(TransportError, match="RUN_USER_CODE"):
            await backend_stub.reset(err_tx, TargetInfo(backend="esp", chip_name="ESP32-S3", flash_size=0x400000))
