# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Native zero-GPL Espressif ESP32/ESP32-S3 ROM & RAM-stub bootloader backend."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import hashlib
import importlib.resources
import json
import logging
import struct
import zlib
from collections.abc import Buffer
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

from wirespec import FirmwareFormat
from wirespec.esp import (
    CHIP_DETECT_MAGIC_REG_ADDR,
    ESP_CHIP_BY_MAGIC,
    SECTOR_SIZE,
    EspBootloaderError,
    EspChipSpec,
    EspCommand,
    EspResponse,
    EspSpecError,
    SlipDeframer,
    SlipFrameError,
    decode_esp_response,
    decode_security_info,
    decode_spi_flash_md5,
    encode_change_baudrate_payload,
    encode_erase_region_payload,
    encode_esp_command,
    encode_flash_begin_payload,
    encode_flash_data_payload,
    encode_flash_defl_begin_payload,
    encode_flash_defl_data_payload,
    encode_flash_defl_end_payload,
    encode_flash_end_payload,
    encode_mem_begin_payload,
    encode_mem_data_payload,
    encode_mem_end_payload,
    encode_read_flash_payload,
    encode_read_reg_payload,
    encode_spi_attach_payload,
    encode_spi_flash_md5_payload,
    encode_spi_set_params_payload,
    encode_sync_payload,
    encode_write_reg_payload,
    esp_chip_by_id,
    inspect_esp_full_image,
    slip_encode,
    verify_esp_image,
)

from flashio._validation import require_non_negative_int, require_positive_float, require_positive_int
from flashio.backends.base import EraseMode, WriteProgressCallback
from flashio.errors import (
    BootloaderEntryError,
    FlasherError,
    FlashWriteError,
    ImageValidationError,
    TransportError,
    VerificationError,
)
from flashio.events import TargetInfo
from flashio.firmware import FirmwareImage
from flashio.transport.base import ByteTransport, SerialControl

__all__ = [
    "ESP_DEFAULT_BLOCK_SIZE",
    "ESP_DEFAULT_FLASH_SIZE",
    "ESP_MEM_BLOCK_SIZE",
    "ESP_ROM_BLOCK_SIZE",
    "EspBackend",
    "StubImage",
    "default_esp_stub",
]

ESP_DEFAULT_BLOCK_SIZE = 0x4000
ESP_ROM_BLOCK_SIZE = 0x0400
ESP_MEM_BLOCK_SIZE = 0x1800
ESP_DEFAULT_FLASH_SIZE = 4 * 1024 * 1024
_READ_CHUNK_SIZE = 4096
_STUB_BANNER = b"OHAI"
_BUNDLED_STUB_FILES: dict[str, str] = {
    "ESP32": "esp32.json",
    "ESP32-S3": "esp32s3.json",
    "ESP32S3": "esp32s3.json",
}
_JEDEC_RDID_CMD = 0x9F
_JEDEC_MIN_SIZE_ID = 0x12  # 256 KiB
_JEDEC_MAX_SIZE_ID = 0x1A  # 64 MiB
_SPI_CMD_USR = 1 << 18  # esp32.SPI1.CMD.USR / esp32s3.SPI1.CMD.USR [18:18]
_SPI_USER_COMMAND = 1 << 31  # esp32.SPI1.USER.USR_COMMAND / esp32s3.SPI1.USER.USR_COMMAND [31:31]
_SPI_USER_MISO = 1 << 28  # esp32.SPI1.USER.USR_MISO / esp32s3.SPI1.USER.USR_MISO [28:28]
_SPI_RDID_POLL_LIMIT = 32


@dataclass(frozen=True)
class _Spi1Regs:
    """Verified SPI1 controller register addresses (from svd-mcp esp32.SPI1 / esp32s3.SPI1)."""

    cmd: int
    user: int
    user2: int
    miso_dlen: int
    w0: int


_SPI1_REGS_BY_CHIP: dict[str, _Spi1Regs] = {
    # svd-mcp: esp32.SPI1 (base 0x3FF42000)
    "ESP32": _Spi1Regs(
        cmd=0x3FF42000,
        user=0x3FF4201C,
        user2=0x3FF42024,
        miso_dlen=0x3FF4202C,
        w0=0x3FF42080,
    ),
    # svd-mcp: esp32s3.SPI1 (base 0x60002000)
    "ESP32-S3": _Spi1Regs(
        cmd=0x60002000,
        user=0x60002018,
        user2=0x60002020,
        miso_dlen=0x60002028,
        w0=0x60002058,
    ),
}
_VALID_IMAGE_FORMATS: frozenset[FirmwareFormat] = frozenset(
    {FirmwareFormat.ESP_APP, FirmwareFormat.ESP_FULL, FirmwareFormat.RAW_BIN}
)
_LOGGER = logging.getLogger("flashio.backends.esp")


@dataclass(frozen=True)
class StubImage:
    """Permissive (MIT/Apache-2.0) ESP RAM flasher stub loaded on demand via ``MEM_*``."""

    text: bytes
    text_start: int
    entry: int
    data: bytes = b""
    data_start: int = 0

    def __post_init__(self) -> None:
        if not self.text:
            raise ValueError("StubImage.text must be non-empty")
        require_non_negative_int(self.text_start, "text_start")
        require_non_negative_int(self.entry, "entry")
        require_non_negative_int(self.data_start, "data_start")


@functools.lru_cache(maxsize=8)
def default_esp_stub(chip_name: str) -> StubImage:
    """Return the bundled Apache-2.0 ``esp-flasher-stub`` :class:`StubImage` for ``chip_name``."""
    key = chip_name.strip().upper()
    filename = _BUNDLED_STUB_FILES.get(key)
    if filename is None:
        supported = ", ".join(sorted({"ESP32", "ESP32-S3"}))
        raise BootloaderEntryError(f"No bundled ESP RAM stub for chip {chip_name!r} (supported: {supported})")

    raw_text = importlib.resources.files("flashio.backends._esp_stubs").joinpath(filename).read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    text_bytes = base64.b64decode(payload["text"])
    data_b64 = payload.get("data", "")
    data_bytes = base64.b64decode(data_b64) if data_b64 else b""
    return StubImage(
        text=text_bytes,
        text_start=int(payload["text_start"]),
        data=data_bytes,
        data_start=int(payload.get("data_start", 0)),
        entry=int(payload["entry"]),
    )


@dataclass
class _EspLinkState:
    deframer: SlipDeframer = field(default_factory=SlipDeframer)
    pending_frames: list[bytes] = field(default_factory=list)
    stub_active: bool = False
    chip: EspChipSpec | None = None
    flash_size: int = ESP_DEFAULT_FLASH_SIZE


class EspBackend:
    """Async Espressif ESP32/ESP32-S3 ROM & stub bootloader backend over :class:`ByteTransport`."""

    name: str = "esp"

    def __init__(
        self,
        *,
        sync_timeout: float = 0.5,
        sync_attempts: int = 7,
        command_timeout: float = 3.0,
        erase_timeout: float = 30.0,
        flash_baudrate: int | None = None,
        block_size: int = ESP_DEFAULT_BLOCK_SIZE,
        compressed: bool = True,
        flash_size: int | None = None,
        stub: StubImage | None = None,
        allow_default_stub: bool = True,
    ) -> None:
        self._sync_timeout = require_positive_float(sync_timeout, "sync_timeout")
        self._sync_attempts = require_positive_int(sync_attempts, "sync_attempts")
        self._command_timeout = require_positive_float(command_timeout, "command_timeout")
        self._erase_timeout = require_positive_float(erase_timeout, "erase_timeout")
        self._flash_baudrate = (
            None if flash_baudrate is None else require_positive_int(flash_baudrate, "flash_baudrate")
        )
        self._block_size = require_positive_int(block_size, "block_size")
        self._compressed = compressed
        self._flash_size = None if flash_size is None else require_positive_int(flash_size, "flash_size")
        self._stub = stub
        self._allow_default_stub = allow_default_stub
        self._states: WeakKeyDictionary[ByteTransport, _EspLinkState] = WeakKeyDictionary()

    def _state(self, transport: ByteTransport) -> _EspLinkState:
        state = self._states.get(transport)
        if state is None:
            state = _EspLinkState(flash_size=self._flash_size or 0)
            self._states[transport] = state
        return state

    async def _read_slip_frame(
        self,
        transport: ByteTransport,
        state: _EspLinkState,
        *,
        timeout: float,
        error_cls: type[FlasherError],
    ) -> bytes:
        if state.pending_frames:
            return state.pending_frames.pop(0)

        try:
            async with asyncio.timeout(timeout):
                while True:
                    chunk = await transport.read(_READ_CHUNK_SIZE, timeout=timeout)
                    if not chunk:
                        raise TransportError("Transport closed while waiting for ESP SLIP frame")
                    try:
                        frames = state.deframer.feed(chunk)
                    except SlipFrameError as err:
                        raise error_cls(f"Malformed ESP SLIP frame: {err}") from err
                    if frames:
                        state.pending_frames.extend(frames[1:])
                        return frames[0]
        except TimeoutError as err:
            raise TransportError("Timeout waiting for ESP SLIP frame") from err
        except OSError as err:
            raise TransportError(f"I/O error reading ESP SLIP frame: {err}") from err

    async def _command(
        self,
        transport: ByteTransport,
        cmd: EspCommand,
        payload: Buffer = b"",
        *,
        checksum: int = 0,
        timeout: float | None = None,
        error_cls: type[FlasherError] = FlashWriteError,
    ) -> EspResponse:
        state = self._state(transport)
        effective_timeout = self._command_timeout if timeout is None else timeout
        frame = encode_esp_command(cmd, payload, checksum=checksum)
        try:
            await transport.write(frame)
            await transport.drain()
        except OSError as err:
            raise TransportError(f"I/O error sending ESP {cmd.name} (0x{cmd:02X}): {err}") from err

        try:
            async with asyncio.timeout(effective_timeout):
                while True:
                    raw = await self._read_slip_frame(
                        transport,
                        state,
                        timeout=effective_timeout,
                        error_cls=error_cls,
                    )
                    try:
                        resp = decode_esp_response(raw, stub=state.stub_active)
                    except EspBootloaderError as err:
                        raise error_cls(f"Invalid ESP {cmd.name} response: {err}") from err
                    if resp.cmd != int(cmd):
                        _LOGGER.debug(
                            "Skipping unsolicited ESP response cmd=0x%02X while awaiting 0x%02X", resp.cmd, cmd
                        )
                        continue
                    if resp.status != 0:
                        raise error_cls(
                            f"ESP {cmd.name} (0x{cmd:02X}) failed "
                            f"(status=0x{resp.status:02X}, error=0x{resp.error:02X})"
                        )
                    return resp
        except TimeoutError as err:
            raise TransportError(f"Timeout waiting for ESP {cmd.name} (0x{cmd:02X}) response") from err

    async def _sync_once(self, transport: ByteTransport) -> None:
        await self._command(
            transport,
            EspCommand.SYNC,
            encode_sync_payload(),
            timeout=self._sync_timeout,
            error_cls=BootloaderEntryError,
        )

    async def _drain_extra_sync_replies(self, transport: ByteTransport, state: _EspLinkState) -> None:
        # ESP ROM bootloader sends up to 7 trailing SYNC responses after the first.
        for _ in range(7):
            try:
                raw = await self._read_slip_frame(
                    transport,
                    state,
                    timeout=0.05,
                    error_cls=BootloaderEntryError,
                )
            except TransportError:
                break
            with contextlib.suppress(EspBootloaderError):
                resp = decode_esp_response(raw, stub=state.stub_active)
                if resp.cmd != int(EspCommand.SYNC):
                    state.pending_frames.insert(0, raw)
                    break

    async def read_reg(self, transport: ByteTransport, address: int) -> int:
        """Read a 32-bit target register via ``READ_REG`` (``0x0A``)."""
        resp = await self._command(
            transport,
            EspCommand.READ_REG,
            encode_read_reg_payload(address),
            error_cls=BootloaderEntryError,
        )
        return resp.value

    async def write_reg(
        self,
        transport: ByteTransport,
        address: int,
        value: int,
        *,
        mask: int = 0xFFFFFFFF,
        delay_us: int = 0,
    ) -> None:
        """Write a 32-bit target register via ``WRITE_REG`` (``0x09``)."""
        await self._command(
            transport,
            EspCommand.WRITE_REG,
            encode_write_reg_payload(address, value, mask=mask, delay_us=delay_us),
            error_cls=BootloaderEntryError,
        )

    async def read_flash_id(self, transport: ByteTransport) -> int:
        """Execute SPI JEDEC ``RDID`` (``0x9F``) via SPI1 user-command registers and return 24-bit ID."""
        state = self._state(transport)
        chip = state.chip
        if chip is None:
            chip, _ = await self._detect_chip(transport, state)
        regs = _SPI1_REGS_BY_CHIP.get(chip.name)
        if regs is None:
            raise BootloaderEntryError(
                f"SPI flash JEDEC RDID register map not defined for {chip.name!r}; pass flash_size explicitly"
            )

        old_user = await self.read_reg(transport, regs.user)
        old_user2 = await self.read_reg(transport, regs.user2)
        primary_exc: BaseException | None = None
        try:
            await self.write_reg(transport, regs.miso_dlen, 23)
            await self.write_reg(transport, regs.user, _SPI_USER_COMMAND | _SPI_USER_MISO)
            await self.write_reg(transport, regs.user2, (7 << 28) | _JEDEC_RDID_CMD)
            await self.write_reg(transport, regs.w0, 0)
            await self.write_reg(transport, regs.cmd, _SPI_CMD_USR)
            for _ in range(_SPI_RDID_POLL_LIMIT):
                if (await self.read_reg(transport, regs.cmd) & _SPI_CMD_USR) == 0:
                    break
            else:
                raise BootloaderEntryError(f"SPI1 RDID timed out on {chip.name}")
            jedec_id = (await self.read_reg(transport, regs.w0)) & 0xFFFFFF
        except BaseException as err:
            primary_exc = err
            raise
        finally:
            restore_err: Exception | None = None
            for reg_addr, reg_val in ((regs.user, old_user), (regs.user2, old_user2)):
                try:
                    await self.write_reg(transport, reg_addr, reg_val)
                except (FlasherError, OSError) as err:
                    if restore_err is None:
                        restore_err = err
            if restore_err is not None and primary_exc is None:
                raise restore_err
        return jedec_id

    async def change_baudrate(self, transport: ByteTransport, new_baudrate: int) -> None:
        """Negotiate a new UART baudrate via ``CHANGE_BAUDRATE`` (``0x0F``)."""
        target_baud = require_positive_int(new_baudrate, "new_baudrate")
        if not isinstance(transport, SerialControl):
            raise TransportError("CHANGE_BAUDRATE requires a SerialControl-capable transport")

        state = self._state(transport)
        old_baud = transport.baudrate
        wire_old_baud = (old_baud or 0) if state.stub_active else 0
        _LOGGER.debug("Changing ESP baudrate to %d (old=%s, stub=%s)", target_baud, old_baud, state.stub_active)
        await self._command(
            transport,
            EspCommand.CHANGE_BAUDRATE,
            encode_change_baudrate_payload(target_baud, wire_old_baud),
            error_cls=BootloaderEntryError,
        )
        try:
            await transport.set_baudrate(target_baud)
            await transport.clear_rx()
            state.deframer.reset()
            state.pending_frames.clear()
        except (TransportError, OSError) as err:
            if old_baud is not None:
                with contextlib.suppress(TransportError, OSError):
                    await transport.set_baudrate(old_baud)
            raise BootloaderEntryError(f"Failed to switch host baudrate to {target_baud}: {err}") from err

    async def _detect_chip(self, transport: ByteTransport, state: _EspLinkState) -> tuple[EspChipSpec, int]:
        magic = await self.read_reg(transport, CHIP_DETECT_MAGIC_REG_ADDR)
        chip = ESP_CHIP_BY_MAGIC.get(magic)
        if chip is None and magic == 0:
            # Newer Espressif ROMs return 0x00000000 for CHIP_DETECT_MAGIC_REG_ADDR
            # and expose the canonical chip_id via GET_SECURITY_INFO (0x14).
            try:
                sec_resp = await self._command(
                    transport,
                    EspCommand.GET_SECURITY_INFO,
                    b"",
                    error_cls=BootloaderEntryError,
                )
                sec_info = decode_security_info(sec_resp)
            except (BootloaderEntryError, EspBootloaderError) as err:
                raise BootloaderEntryError(
                    f"Unknown ESP chip detect magic 0x{magic:08X} and GET_SECURITY_INFO failed: {err}"
                ) from err
            if sec_info.chip_id is None:
                raise BootloaderEntryError(
                    f"Unknown ESP chip detect magic 0x{magic:08X} and GET_SECURITY_INFO omitted chip_id"
                )
            try:
                chip = esp_chip_by_id(sec_info.chip_id)
            except (KeyError, EspSpecError) as err:
                raise BootloaderEntryError(
                    f"Unsupported ESP chip_id 0x{sec_info.chip_id:04X} from GET_SECURITY_INFO (magic=0x{magic:08X})"
                ) from err
        if chip is None:
            raise BootloaderEntryError(f"Unknown ESP chip detect magic 0x{magic:08X}")
        state.chip = chip
        return chip, magic

    async def _ensure_stub(self, transport: ByteTransport, operation: str) -> None:
        state = self._state(transport)
        if state.stub_active:
            return
        if self._stub is not None:
            await self.load_stub(transport, self._stub)
            return
        if not self._allow_default_stub:
            raise FlashWriteError(f"{operation} requires an active ESP RAM stub")
        chip = state.chip
        if chip is None:
            chip, _ = await self._detect_chip(transport, state)
        await self.load_stub(transport, default_esp_stub(chip.name))

    async def load_stub(self, transport: ByteTransport, stub: StubImage | None = None) -> None:
        """Upload and start an opt-in or bundled RAM stub via ``MEM_BEGIN`` / ``MEM_DATA`` / ``MEM_END``."""
        state = self._state(transport)
        if stub is None:
            if self._stub is not None:
                stub = self._stub
            else:
                chip = state.chip
                if chip is None:
                    chip, _ = await self._detect_chip(transport, state)
                stub = default_esp_stub(chip.name)
        _LOGGER.debug(
            "Uploading ESP RAM stub (text=%d B @ 0x%08X, data=%d B @ 0x%08X, entry=0x%08X)",
            len(stub.text),
            stub.text_start,
            len(stub.data),
            stub.data_start,
            stub.entry,
        )
        for seg_data, seg_addr in ((stub.text, stub.text_start), (stub.data, stub.data_start)):
            if not seg_data:
                continue
            num_blocks = (len(seg_data) + ESP_MEM_BLOCK_SIZE - 1) // ESP_MEM_BLOCK_SIZE
            await self._command(
                transport,
                EspCommand.MEM_BEGIN,
                encode_mem_begin_payload(len(seg_data), num_blocks, ESP_MEM_BLOCK_SIZE, seg_addr),
                error_cls=BootloaderEntryError,
            )
            for seq in range(num_blocks):
                chunk = seg_data[seq * ESP_MEM_BLOCK_SIZE : (seq + 1) * ESP_MEM_BLOCK_SIZE]
                payload, csum = encode_mem_data_payload(chunk, seq)
                await self._command(
                    transport,
                    EspCommand.MEM_DATA,
                    payload,
                    checksum=csum,
                    error_cls=BootloaderEntryError,
                )

        await self._command(
            transport,
            EspCommand.MEM_END,
            encode_mem_end_payload(no_entry=False, entry_addr=stub.entry),
            error_cls=BootloaderEntryError,
        )

        # Wait for the stub's SLIP-framed "OHAI" readiness banner.
        try:
            async with asyncio.timeout(self._command_timeout):
                while True:
                    banner = await self._read_slip_frame(
                        transport,
                        state,
                        timeout=self._command_timeout,
                        error_cls=BootloaderEntryError,
                    )
                    if banner == _STUB_BANNER:
                        state.stub_active = True
                        _LOGGER.debug("ESP RAM stub active (OHAI received)")
                        return
        except TimeoutError as err:
            raise BootloaderEntryError("Timeout waiting for ESP RAM stub OHAI banner") from err

    async def connect(self, transport: ByteTransport) -> None:
        """Synchronize with the ESP ROM bootloader via SLIP ``SYNC`` retries."""
        state = _EspLinkState(flash_size=self._flash_size or 0)
        self._states[transport] = state
        await transport.clear_rx()

        last_err: Exception | None = None
        for attempt in range(1, self._sync_attempts + 1):
            _LOGGER.debug("ESP SYNC attempt %d/%d", attempt, self._sync_attempts)
            try:
                await self._sync_once(transport)
                await self._drain_extra_sync_replies(transport, state)
                last_err = None
                break
            except (BootloaderEntryError, TransportError) as err:
                last_err = err
                state.deframer.reset()
                state.pending_frames.clear()

        if last_err is not None:
            raise BootloaderEntryError(
                f"ESP ROM bootloader failed to answer SYNC after {self._sync_attempts} attempts: {last_err}"
            ) from last_err

        if self._stub is not None:
            await self.load_stub(transport, self._stub)

        if self._flash_baudrate is not None and isinstance(transport, SerialControl):
            await self.change_baudrate(transport, self._flash_baudrate)

    async def identify(self, transport: ByteTransport) -> TargetInfo:
        """Identify ESP silicon via ``CHIP_DETECT_MAGIC_REG_ADDR`` and attach SPI flash."""
        state = self._state(transport)
        chip, magic = await self._detect_chip(transport, state)

        if not state.stub_active:
            await self._command(
                transport,
                EspCommand.SPI_ATTACH,
                encode_spi_attach_payload(0, stub=False),
                error_cls=BootloaderEntryError,
            )

        metadata: dict[str, str] = {
            "magic": f"0x{magic:08X}",
            "chip_id": f"0x{chip.image_chip_id:04X}",
            "bootloader_offset": f"0x{chip.bootloader_offset:X}",
            "stub": "true" if state.stub_active else "false",
        }
        if self._flash_size is not None:
            flash_size = self._flash_size
        else:
            jedec_id = await self.read_flash_id(transport)
            size_id = (jedec_id >> 16) & 0xFF
            if jedec_id in (0x000000, 0xFFFFFF) or not (_JEDEC_MIN_SIZE_ID <= size_id <= _JEDEC_MAX_SIZE_ID):
                raise BootloaderEntryError(
                    f"Invalid SPI flash JEDEC ID 0x{jedec_id:06X} on {chip.name} "
                    f"(capacity byte 0x{size_id:02X} outside 0x{_JEDEC_MIN_SIZE_ID:02X}..0x{_JEDEC_MAX_SIZE_ID:02X})"
                )
            flash_size = 1 << size_id
            metadata["jedec_id"] = f"0x{jedec_id:06X}"
        state.flash_size = flash_size

        await self._command(
            transport,
            EspCommand.SPI_SET_PARAMS,
            encode_spi_set_params_payload(0, flash_size, 64 * 1024, SECTOR_SIZE, 256, 0xFFFF),
            error_cls=BootloaderEntryError,
        )
        _LOGGER.debug("Identified ESP target %s (magic=0x%08X, flash=%d B)", chip.name, magic, flash_size)

        return TargetInfo(
            backend=self.name,
            chip_name=chip.name,
            flash_size=flash_size,
            metadata=metadata,
        )

    def validate_image(self, image: FirmwareImage) -> None:
        """Pre-entry check that ``image`` is non-empty and uses an ESP-compatible format."""
        if image.format not in _VALID_IMAGE_FORMATS:
            raise ImageValidationError(f"ESP backend requires an ESP image or raw binary, got {image.format.value!r}")
        if image.size == 0:
            raise ImageValidationError("Firmware image is empty")

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
        """Validate ESP image header/checksums/SHA-256 and target flash bounds before writing."""
        self.validate_image(image)
        segments = image.segments()
        if not segments:
            raise ImageValidationError("Firmware image is empty")

        if target.flash_size > 0:
            for seg in segments:
                if seg.end > target.flash_size:
                    raise ImageValidationError(
                        f"{target.chip_name}: segment 0x{seg.address:08X}..0x{seg.end:08X} "
                        f"exceeds flash size 0x{target.flash_size:X}"
                    )

        if force:
            return

        expected_chip_id = int(target.metadata["chip_id"], 16) if "chip_id" in target.metadata else None
        if image.format == FirmwareFormat.ESP_APP:
            try:
                info = verify_esp_image(image.raw)
            except EspSpecError as err:
                raise ImageValidationError(f"Invalid ESP application image: {err}") from err
            if expected_chip_id is not None and info.chip_id != expected_chip_id:
                raise ImageValidationError(
                    f"ESP image chip_id 0x{info.chip_id:04X} does not match target 0x{expected_chip_id:04X}"
                )
        elif image.format == FirmwareFormat.ESP_FULL:
            expected_chip = None
            if expected_chip_id is not None:
                for spec in ESP_CHIP_BY_MAGIC.values():
                    if spec.image_chip_id == expected_chip_id:
                        expected_chip = spec
                        break
            try:
                inspect_esp_full_image(image.raw, chip=expected_chip)
            except EspSpecError as err:
                raise ImageValidationError(f"Invalid ESP full-flash image: {err}") from err

    async def erase(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        mode: EraseMode = "full",
    ) -> None:
        """No-op for both ``"full"`` and ``"image"``: ESP32 always defers sector erasure to
        ``FLASH_BEGIN`` / ``FLASH_DEFL_BEGIN`` so app-only flashes never wipe the bootloader or
        partition table. Call :meth:`erase_flash` explicitly for a full-chip erase.
        """
        if mode not in ("full", "image"):
            raise ValueError(f"Unsupported erase mode: {mode!r}")
        del transport, image
        _LOGGER.debug("ESP erase deferred to FLASH_BEGIN / FLASH_DEFL_BEGIN on %s", target.chip_name)

    async def erase_region(self, transport: ByteTransport, offset: int, length: int) -> None:
        """Erase a sector-aligned flash region via stub ``ERASE_REGION`` (``0xD1``)."""
        require_non_negative_int(offset, "offset")
        require_positive_int(length, "length")
        if (offset % SECTOR_SIZE) != 0 or (length % SECTOR_SIZE) != 0:
            raise ValueError(
                f"ERASE_REGION offset (0x{offset:X}) and length (0x{length:X}) must be {SECTOR_SIZE}-byte aligned"
            )
        await self._ensure_stub(transport, "erase_region")
        _LOGGER.debug("ESP stub ERASE_REGION offset=0x%08X length=0x%X", offset, length)
        await self._command(
            transport,
            EspCommand.ERASE_REGION,
            encode_erase_region_payload(offset, length),
            timeout=self._erase_timeout,
            error_cls=FlashWriteError,
        )

    async def erase_flash(self, transport: ByteTransport, *, timeout: float = 90.0) -> None:
        """Erase the entire SPI flash chip via stub ``ERASE_FLASH`` (``0xD0``)."""
        effective_timeout = require_positive_float(timeout, "timeout")
        await self._ensure_stub(transport, "erase_flash")
        _LOGGER.debug("ESP stub ERASE_FLASH (timeout=%.1fs)", effective_timeout)
        await self._command(
            transport,
            EspCommand.ERASE_FLASH,
            timeout=effective_timeout,
            error_cls=FlashWriteError,
        )

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> None:
        """Program all image segments via compressed ``FLASH_DEFL_*`` or uncompressed ``FLASH_*``."""
        del target
        segments = image.segments()
        if not segments:
            raise ImageValidationError("Firmware image is empty")

        total_bytes = sum(seg.size for seg in segments)
        last_reported = -1

        def _report(current: int, total: int) -> None:
            nonlocal last_reported
            if on_progress is not None and current != last_reported:
                last_reported = current
                on_progress(current, total)

        _report(0, total_bytes)
        written_base = 0
        state = self._state(transport)

        if self._compressed and not state.stub_active and (self._allow_default_stub or self._stub is not None):
            await self._ensure_stub(transport, "compressed write")

        for seg in segments:
            if self._compressed:
                compressed = zlib.compress(seg.data, 9)
                bs = self._block_size if state.stub_active else min(self._block_size, ESP_ROM_BLOCK_SIZE)
                num_blocks = (len(compressed) + bs - 1) // bs
                await self._command(
                    transport,
                    EspCommand.FLASH_DEFL_BEGIN,
                    encode_flash_defl_begin_payload(seg.size, num_blocks, bs, seg.address),
                    timeout=self._erase_timeout,
                    error_cls=FlashWriteError,
                )
                for seq in range(num_blocks):
                    chunk = compressed[seq * bs : (seq + 1) * bs]
                    payload, csum = encode_flash_defl_data_payload(chunk, seq)
                    await self._command(
                        transport,
                        EspCommand.FLASH_DEFL_DATA,
                        payload,
                        checksum=csum,
                        error_cls=FlashWriteError,
                    )
                    prog = written_base + min(seg.size, ((seq + 1) * seg.size) // num_blocks)
                    _report(prog, total_bytes)
                await self._command(
                    transport,
                    EspCommand.FLASH_DEFL_END,
                    encode_flash_defl_end_payload(reboot=False),
                    error_cls=FlashWriteError,
                )
            else:
                bs = min(self._block_size, ESP_ROM_BLOCK_SIZE)
                num_blocks = (seg.size + bs - 1) // bs
                await self._command(
                    transport,
                    EspCommand.FLASH_BEGIN,
                    encode_flash_begin_payload(seg.size, num_blocks, bs, seg.address),
                    timeout=self._erase_timeout,
                    error_cls=FlashWriteError,
                )
                for seq in range(num_blocks):
                    raw_chunk = seg.data[seq * bs : (seq + 1) * bs]
                    padded = raw_chunk + b"\xff" * (bs - len(raw_chunk))
                    payload, csum = encode_flash_data_payload(padded, seq)
                    await self._command(
                        transport,
                        EspCommand.FLASH_DATA,
                        payload,
                        checksum=csum,
                        error_cls=FlashWriteError,
                    )
                    prog = written_base + min(seg.size, (seq + 1) * bs)
                    _report(prog, total_bytes)
                await self._command(
                    transport,
                    EspCommand.FLASH_END,
                    encode_flash_end_payload(reboot=False),
                    error_cls=FlashWriteError,
                )
            written_base += seg.size

        _report(total_bytes, total_bytes)

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        """Verify each written segment via ``SPI_FLASH_MD5`` (``0x13``)."""
        del target
        segments = image.segments()
        if not segments:
            raise ImageValidationError("Firmware image is empty")

        for idx, seg in enumerate(segments):
            resp = await self._command(
                transport,
                EspCommand.SPI_FLASH_MD5,
                encode_spi_flash_md5_payload(seg.address, seg.size),
                error_cls=VerificationError,
            )
            try:
                target_md5 = decode_spi_flash_md5(resp)
            except EspBootloaderError as err:
                raise VerificationError(f"Invalid SPI_FLASH_MD5 response for segment {idx}: {err}") from err
            expected_md5 = hashlib.md5(seg.data).digest()
            if target_md5 != expected_md5:
                raise VerificationError(
                    f"MD5 mismatch for segment {idx} at 0x{seg.address:08X}: "
                    f"expected {expected_md5.hex()}, got {target_md5.hex()}"
                )

    async def read_memory(
        self,
        transport: ByteTransport,
        offset: int,
        length: int,
        *,
        block_size: int = 0x1000,
        max_in_flight: int = 1,
        on_progress: WriteProgressCallback | None = None,
    ) -> bytes:
        """Read target flash via stub ``READ_FLASH`` (``0xD2``) with flow-control ACKs and MD5 verify."""
        require_non_negative_int(offset, "offset")
        require_non_negative_int(length, "length")
        require_positive_int(block_size, "block_size")
        require_positive_int(max_in_flight, "max_in_flight")
        await self._ensure_stub(transport, "read_memory")
        state = self._state(transport)
        if length == 0:
            return b""

        await self._command(
            transport,
            EspCommand.READ_FLASH,
            encode_read_flash_payload(offset, length, block_size, max_in_flight),
            error_cls=FlashWriteError,
        )

        out = bytearray()
        if on_progress is not None:
            on_progress(0, length)

        while len(out) < length:
            chunk = await self._read_slip_frame(
                transport,
                state,
                timeout=self._command_timeout,
                error_cls=FlashWriteError,
            )
            out.extend(chunk)
            ack = slip_encode(struct.pack("<I", len(out)))
            try:
                await transport.write(ack)
                await transport.drain()
            except OSError as err:
                raise TransportError(f"I/O error sending READ_FLASH ACK: {err}") from err
            if on_progress is not None:
                on_progress(min(len(out), length), length)

        if len(out) != length:
            raise FlashWriteError(f"READ_FLASH returned {len(out)} bytes, expected {length}")

        md5_frame = await self._read_slip_frame(
            transport,
            state,
            timeout=self._command_timeout,
            error_cls=VerificationError,
        )
        if len(md5_frame) != 16:
            raise VerificationError(f"READ_FLASH MD5 trailer must be 16 bytes, got {len(md5_frame)}")
        expected_md5 = hashlib.md5(out).digest()
        if md5_frame != expected_md5:
            raise VerificationError(
                f"READ_FLASH MD5 mismatch at 0x{offset:08X}: expected {expected_md5.hex()}, got {md5_frame.hex()}"
            )
        return bytes(out)

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
        """Boot the application via ``RUN_USER_CODE`` / ``FLASH_END(reboot=True)`` (or RTS pulse fallback)."""
        del target
        state = self._state(transport)
        if state.stub_active:
            # Match esptool: stub RUN_USER_CODE jumps immediately to user code without
            # sending a reply frame (awaiting a response would time out on TCP bridges).
            frame = encode_esp_command(EspCommand.RUN_USER_CODE, b"", checksum=0)
            try:
                await transport.write(frame)
                await transport.drain()
            except OSError as err:
                raise TransportError(
                    f"I/O error sending ESP RUN_USER_CODE (0x{EspCommand.RUN_USER_CODE:02X}): {err}"
                ) from err
            state.stub_active = False
            return

        payload = encode_flash_end_payload(reboot=True)
        try:
            await self._command(transport, EspCommand.FLASH_END, payload, error_cls=TransportError)
        except TransportError:
            if not isinstance(transport, SerialControl):
                raise
            _LOGGER.debug("ESP soft reset failed; issuing hard RTS reset pulse")
            await transport.set_lines(dtr=False, rts=True)
            await asyncio.sleep(0.05)
            await transport.set_lines(dtr=False, rts=False)
