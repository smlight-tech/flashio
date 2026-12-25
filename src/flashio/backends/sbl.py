# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""TI SimpleLink F2 ROM Serial Bootloader backend."""

from __future__ import annotations

import asyncio
import binascii
import logging
from collections.abc import Buffer, Sequence

from wirespec import FirmwareFormat
from wirespec.sbl import (
    SBL_ACK,
    SBL_MAX_DATA_BYTES,
    SBL_NACK,
    SblPacketError,
    contains_range,
    decode_packet,
    encode_packet,
    encode_sync,
)
from wirespec.sbl_f2 import (
    ARM_CPUID_PARTNO_CM3,
    ARM_CPUID_PARTNO_CM4,
    ARM_CPUID_PARTNO_CM33,
    CC2652P7,
    CC2674P10,
    CPU_SCB_CPUID_ADDR,
    FCFG1_ICEPICK_DEVICE_ID_OFFSET,
    FCFG1_MISC_CONF_1_OFFSET,
    FCFG1_USER_ID_OFFSET,
    IEEE_ERASED,
    LEGACY_CC13X0_WAFER_ID,
    LEGACY_CC26X0_WAFER_ID,
    SBL_COMMANDS_WITH_DATA,
    SBL_CRC32_MIN_BYTES,
    SBL_CRC32_SHORT_SENTINEL,
    SBL_MAX_READ_WORDS,
    TI_MANUFACTURER_ID,
    CcfgValidationError,
    CpuId,
    SblCommand,
    SblStatus,
    TiChipSpec,
    TiSpecError,
    decode_chip_id,
    decode_cpuid,
    decode_crc32_response,
    decode_flash_size,
    decode_icepick_device_id,
    decode_package_name,
    decode_user_id,
    encode_crc32_payload,
    encode_download_payload,
    encode_memory_read_payload,
    encode_secondary_ieee,
    encode_sector_erase_payload,
    format_pg_rev,
    format_sbl_status,
    resolve_chip_spec,
    validate_ccfg,
)

from flashio._validation import require_non_negative_int, require_positive_float
from flashio.backends.base import EraseMode, WriteProgressCallback
from flashio.errors import (
    BootloaderEntryError,
    FlasherError,
    FlashWriteError,
    ImageValidationError,
    TransportError,
    UnsupportedTargetError,
    VerificationError,
)
from flashio.events import TargetInfo
from flashio.firmware import FirmwareImage, ImageSegment
from flashio.transport.base import ByteTransport

__all__ = [
    "DEFAULT_COALESCE_GAP",
    "SblBackend",
]

DEFAULT_COALESCE_GAP = 2047
_LOGGER = logging.getLogger("flashio.backends.sbl")


class SblBackend:
    """Async TI SimpleLink F2 ROM Serial Bootloader backend over :class:`ByteTransport`."""

    name: str = "sbl"
    cpuid_addr: int = CPU_SCB_CPUID_ADDR

    def __init__(
        self,
        *,
        sync_timeout: float = 1.0,
        ack_timeout: float = 2.0,
        response_timeout: float = 5.0,
        erase_timeout: float = 10.0,
        coalesce_gap: int = DEFAULT_COALESCE_GAP,
        expected_bl_pin: int | None = None,
        expected_bl_level: int | None = None,
        preserve_secondary_ieee: bool = False,
        preserve_ranges: Sequence[tuple[int, int]] = (),
        skip_unchanged_ccfg_sector: bool = False,
    ) -> None:
        self._sync_timeout = require_positive_float(sync_timeout, "sync_timeout")
        self._ack_timeout = require_positive_float(ack_timeout, "ack_timeout")
        self._response_timeout = require_positive_float(response_timeout, "response_timeout")
        self._erase_timeout = require_positive_float(erase_timeout, "erase_timeout")
        self._coalesce_gap = require_non_negative_int(coalesce_gap, "coalesce_gap")

        if isinstance(expected_bl_pin, bool):
            raise ValueError(f"expected_bl_pin must be an integer or None, got {expected_bl_pin!r}")
        if isinstance(expected_bl_level, bool):
            raise ValueError(f"expected_bl_level must be an integer or None, got {expected_bl_level!r}")
        self._expected_bl_pin = expected_bl_pin
        self._expected_bl_level = expected_bl_level

        if not isinstance(preserve_secondary_ieee, bool):
            raise ValueError(f"preserve_secondary_ieee must be a bool, got {preserve_secondary_ieee!r}")
        if not isinstance(skip_unchanged_ccfg_sector, bool):
            raise ValueError(f"skip_unchanged_ccfg_sector must be a bool, got {skip_unchanged_ccfg_sector!r}")
        self._preserve_secondary_ieee = preserve_secondary_ieee
        self._skip_unchanged_ccfg_sector = skip_unchanged_ccfg_sector

        validated_ranges: list[tuple[int, int]] = []
        for start, end in preserve_ranges:
            require_non_negative_int(start, "preserve_ranges start")
            require_non_negative_int(end, "preserve_ranges end")
            if start >= end:
                raise ValueError(f"preserve_ranges entry must satisfy start < end, got (0x{start:X}, 0x{end:X})")
            validated_ranges.append((start, end))
        self._preserve_ranges: tuple[tuple[int, int], ...] = tuple(sorted(validated_ranges))

        self._skipped_ccfg_range: tuple[int, int] | None = None

    @staticmethod
    def decode_target_cpuid(raw: Buffer | int) -> CpuId:
        """Decode ``CPU_SCB:CPUID`` (``0xE000ED00``) to select M4F vs M33 F2 register bases."""
        return decode_cpuid(raw)

    async def _wait_ack(self, transport: ByteTransport, cmd: SblCommand, *, timeout: float) -> bool:
        prev: int | None = None
        try:
            async with asyncio.timeout(timeout):
                while True:
                    chunk = await transport.read(1, timeout=timeout)
                    if not chunk:
                        raise TransportError(f"Transport closed while waiting for ACK after {cmd.name}")
                    curr = chunk[0]
                    if prev == SBL_ACK[0]:
                        if curr == SBL_ACK[1]:
                            return True
                        if curr == SBL_NACK[1]:
                            return False
                    prev = curr
        except TimeoutError as err:
            if cmd == SblCommand.SYNCH:
                raise BootloaderEntryError("Timeout waiting for SBL autobaud ACK (0x00 0xCC)") from err
            raise TransportError(f"Timeout waiting for ACK/NACK after {cmd.name} (0x{cmd:02X})") from err

    async def _receive_packet(
        self,
        transport: ByteTransport,
        *,
        timeout: float,
        error_cls: type[FlasherError] = FlashWriteError,
    ) -> bytes:
        try:
            async with asyncio.timeout(timeout):
                while True:
                    first = await transport.read_exact(1, timeout=timeout)
                    if first != b"\x00":
                        break
                size = first[0]
                if size < 3:
                    raise error_cls(f"Invalid SBL response packet size: {size}")
                rest = await transport.read_exact(size - 1, timeout=timeout)
        except TimeoutError as err:
            raise TransportError("Timeout waiting for SBL response packet") from err
        except OSError as err:
            raise TransportError(f"I/O error reading SBL response packet: {err}") from err

        try:
            payload, _ = decode_packet(first + rest)
        except SblPacketError as err:
            await transport.write(SBL_NACK)
            await transport.drain()
            raise error_cls(f"SBL response packet decode error: {err}") from err

        await transport.write(SBL_ACK)
        await transport.drain()
        return payload

    async def _get_status(
        self,
        transport: ByteTransport,
        *,
        error_cls: type[FlasherError] = FlashWriteError,
    ) -> int:
        packet = encode_packet(SblCommand.GET_STATUS)
        await transport.write(packet)
        await transport.drain()
        if not await self._wait_ack(transport, SblCommand.GET_STATUS, timeout=self._ack_timeout):
            raise error_cls("Target NACKed COMMAND_GET_STATUS (0x23)")
        payload = await self._receive_packet(transport, timeout=self._response_timeout, error_cls=error_cls)
        if len(payload) != 1:
            raise error_cls(f"Unexpected GET_STATUS payload length: {len(payload)}")
        return payload[0]

    async def _command(
        self,
        transport: ByteTransport,
        cmd: SblCommand,
        payload: bytes = b"",
        *,
        ack_timeout: float | None = None,
        response_timeout: float | None = None,
        error_cls: type[FlasherError] = FlashWriteError,
    ) -> bytes | None:
        packet = encode_packet(cmd, payload)
        try:
            await transport.write(packet)
            await transport.drain()
        except OSError as err:
            raise TransportError(f"I/O error sending {cmd.name} (0x{cmd:02X}): {err}") from err

        effective_ack_timeout = self._ack_timeout if ack_timeout is None else ack_timeout
        effective_resp_timeout = self._response_timeout if response_timeout is None else response_timeout

        if not await self._wait_ack(transport, cmd, timeout=effective_ack_timeout):
            raise error_cls(f"Target NACKed {cmd.name} (0x{cmd:02X})")

        if cmd == SblCommand.RESET:
            return None

        ret_data: bytes | None = None
        if cmd in SBL_COMMANDS_WITH_DATA:
            ret_data = await self._receive_packet(transport, timeout=effective_resp_timeout, error_cls=error_cls)
            if cmd == SblCommand.GET_STATUS:
                return ret_data

        status = await self._get_status(transport, error_cls=error_cls)
        if status != SblStatus.SUCCESS:
            raise error_cls(f"{cmd.name} (0x{cmd:02X}) failed with status {format_sbl_status(status)}")

        return ret_data

    async def ping(self, transport: ByteTransport) -> None:
        """Send ``COMMAND_PING`` (``0x20``) and verify ``SUCCESS``."""
        await self._command(transport, SblCommand.PING, error_cls=BootloaderEntryError)

    async def get_chip_id(self, transport: ByteTransport) -> int:
        """Send ``COMMAND_GET_CHIP_ID`` (``0x28``) and return the 32-bit big-endian chip ID."""
        raw = await self._command(transport, SblCommand.GET_CHIP_ID, error_cls=BootloaderEntryError)
        if raw is None:
            raise BootloaderEntryError("Invalid GET_CHIP_ID response: None")
        try:
            return decode_chip_id(raw)
        except TiSpecError as err:
            raise BootloaderEntryError(f"Invalid GET_CHIP_ID response: {err}") from err

    async def read_memory_words(
        self,
        transport: ByteTransport,
        address: int,
        words: int,
        *,
        error_cls: type[FlasherError] = FlashWriteError,
    ) -> bytes:
        """Read ``1..63`` 32-bit words via ``COMMAND_MEMORY_READ`` (``0x2A``)."""
        try:
            payload = encode_memory_read_payload(address, words, access_width=1)
        except TiSpecError as err:
            raise ValueError(str(err)) from err
        data = await self._command(transport, SblCommand.MEMORY_READ, payload, error_cls=error_cls)
        expected = words * 4
        if data is None or len(data) != expected:
            raise error_cls(
                f"32-bit MEMORY_READ at 0x{address:08X} returned {len(data) if data is not None else 0} bytes "
                f"(expected {expected})"
            )
        return data

    async def read_memory_8bit(
        self,
        transport: ByteTransport,
        address: int,
        count: int,
        *,
        error_cls: type[FlasherError] = FlashWriteError,
    ) -> bytes:
        """Read ``1..253`` bytes via 8-bit ``COMMAND_MEMORY_READ`` (``0x2A``)."""
        try:
            payload = encode_memory_read_payload(address, count, access_width=0)
        except TiSpecError as err:
            raise ValueError(str(err)) from err
        data = await self._command(transport, SblCommand.MEMORY_READ, payload, error_cls=error_cls)
        if data is None or len(data) != count:
            raise error_cls(
                f"8-bit MEMORY_READ at 0x{address:08X} returned {len(data) if data is not None else 0} bytes "
                f"(expected {count})"
            )
        return data

    async def read_memory(
        self,
        transport: ByteTransport,
        address: int,
        size: int,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> bytes:
        """Read an arbitrary byte range using aligned 32-bit word transfers with 8-bit head/tail."""
        if isinstance(address, bool) or address < 0:
            raise ValueError(f"address must be non-negative, got {address!r}")
        if isinstance(size, bool) or size < 0:
            raise ValueError(f"size must be non-negative, got {size!r}")
        if size == 0:
            return b""

        out = bytearray()
        cur = address
        remaining = size
        if on_progress is not None:
            on_progress(0, size)

        head_misaligned = cur % 4
        if head_misaligned:
            head_len = min(remaining, 4 - head_misaligned)
            out.extend(await self.read_memory_8bit(transport, cur, head_len))
            cur += head_len
            remaining -= head_len
            if on_progress is not None:
                on_progress(len(out), size)

        total_words = remaining // 4
        while total_words > 0:
            words = min(total_words, SBL_MAX_READ_WORDS)
            out.extend(await self.read_memory_words(transport, cur, words))
            byte_len = words * 4
            cur += byte_len
            remaining -= byte_len
            total_words -= words
            if on_progress is not None:
                on_progress(len(out), size)

        if remaining > 0:
            out.extend(await self.read_memory_8bit(transport, cur, remaining))
            if on_progress is not None:
                on_progress(len(out), size)

        return bytes(out)

    async def crc32(self, transport: ByteTransport, address: int, size: int) -> int:
        """Compute target flash CRC32 via ``COMMAND_CRC32`` (``0x27``)."""
        try:
            payload = encode_crc32_payload(address, size)
        except TiSpecError as err:
            raise ValueError(str(err)) from err
        data = await self._command(transport, SblCommand.CRC32, payload, error_cls=VerificationError)
        if data is None:
            raise VerificationError(f"Invalid CRC32 response at 0x{address:08X}: None")
        try:
            return decode_crc32_response(data)
        except TiSpecError as err:
            raise VerificationError(f"Invalid CRC32 response at 0x{address:08X}: {err}") from err

    async def bank_erase(self, transport: ByteTransport) -> None:
        """Erase the main flash bank via ``COMMAND_BANK_ERASE`` (``0x2C``)."""
        await self._command(transport, SblCommand.BANK_ERASE, ack_timeout=self._erase_timeout)

    async def sector_erase(self, transport: ByteTransport, address: int) -> None:
        """Erase one flash sector via ``COMMAND_SECTOR_ERASE`` (``0x26``)."""
        try:
            payload = encode_sector_erase_payload(address)
        except TiSpecError as err:
            raise FlashWriteError(str(err)) from err
        await self._command(
            transport,
            SblCommand.SECTOR_ERASE,
            payload,
            ack_timeout=self._erase_timeout,
        )

    async def download(self, transport: ByteTransport, address: int, size: int) -> None:
        """Prepare a flash write transfer via ``COMMAND_DOWNLOAD`` (``0x21``)."""
        try:
            payload = encode_download_payload(address, size)
        except TiSpecError as err:
            raise FlashWriteError(str(err)) from err
        await self._command(transport, SblCommand.DOWNLOAD, payload)

    async def send_data(self, transport: ByteTransport, data: Buffer) -> None:
        """Transfer up to 252 bytes via ``COMMAND_SEND_DATA`` (``0x24``)."""
        raw = bytes(memoryview(data).cast("B"))
        if not 1 <= len(raw) <= SBL_MAX_DATA_BYTES:
            raise FlashWriteError(f"COMMAND_SEND_DATA length must be 1..{SBL_MAX_DATA_BYTES}, got {len(raw)}")
        await self._command(transport, SblCommand.SEND_DATA, raw)

    async def write_memory(
        self,
        transport: ByteTransport,
        address: int,
        data: Buffer,
        *,
        on_progress: WriteProgressCallback | None = None,
        progress_offset: int = 0,
        progress_total: int | None = None,
    ) -> None:
        """Write ``data`` to flash starting at ``address``, skipping all-``0xFF`` chunks."""
        raw = bytes(memoryview(data).cast("B"))
        length = len(raw)
        if length == 0:
            return
        if address < 0 or (address % 4) != 0:
            raise FlashWriteError(f"Flash write address must be non-negative and 4-byte aligned, got 0x{address:08X}")
        if (length % 4) != 0:
            raise FlashWriteError(f"Flash write length must be a multiple of 4, got {length}")

        total = length if progress_total is None else progress_total
        empty_block = b"\xff" * SBL_MAX_DATA_BYTES
        runs: list[tuple[int, list[bytes]]] = []
        current_start: int | None = None
        current_chunks: list[bytes] = []

        for offset in range(0, length, SBL_MAX_DATA_BYTES):
            chunk = raw[offset : offset + SBL_MAX_DATA_BYTES]
            if chunk != empty_block[: len(chunk)]:
                if current_start is None:
                    current_start = offset
                    current_chunks = [chunk]
                else:
                    current_chunks.append(chunk)
            elif current_start is not None:
                runs.append((current_start, current_chunks))
                current_start = None
                current_chunks = []

        if current_start is not None:
            runs.append((current_start, current_chunks))

        for run_start, chunks in runs:
            run_len = sum(len(chunk) for chunk in chunks)
            await self.download(transport, address + run_start, run_len)
            sent = 0
            for chunk in chunks:
                await self.send_data(transport, chunk)
                sent += len(chunk)
                if on_progress is not None:
                    on_progress(progress_offset + run_start + sent, total)

    async def write_secondary_ieee(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        ieee_address: int,
    ) -> None:
        """Program a 64-bit secondary IEEE address into CCFG flash."""
        if not isinstance(target.profile, TiChipSpec):
            raise FlashWriteError(f"Secondary IEEE write requires a TiChipSpec profile (target={target.chip_name!r})")
        try:
            payload = encode_secondary_ieee(ieee_address)
        except TiSpecError as err:
            raise ValueError(str(err)) from err
        await self.write_memory(transport, target.profile.ieee_mac_flash_addr, payload)

    async def connect(self, transport: ByteTransport) -> None:
        """Synchronize with the ROM bootloader via ``0x55 0x55`` over any :class:`ByteTransport`."""
        _LOGGER.debug("Sending SBL autobaud sync (0x55 0x55)")
        await transport.clear_rx()
        try:
            await transport.write(encode_sync())
            await transport.drain()
        except OSError as err:
            raise TransportError(f"I/O error sending SBL autobaud sync: {err}") from err
        acked = await self._wait_ack(transport, SblCommand.SYNCH, timeout=self._sync_timeout)
        if not acked:
            raise BootloaderEntryError("Target NACKed SBL autobaud sync (0x55 0x55)")
        _LOGGER.debug("SBL autobaud sync acknowledged")

    async def identify(self, transport: ByteTransport) -> TargetInfo:
        """Identify target silicon following the CPUID-first F2 register probe sequence."""
        chip_id_raw = await self.get_chip_id(transport)

        cpuid_raw = await self.read_memory_words(transport, CPU_SCB_CPUID_ADDR, 1, error_cls=BootloaderEntryError)
        try:
            cpuid = decode_cpuid(cpuid_raw)
        except TiSpecError as err:
            raise BootloaderEntryError(f"Unsupported or invalid CPU_SCB:CPUID: {err}") from err

        if cpuid.partno == ARM_CPUID_PARTNO_CM33:
            probe_base = CC2674P10
            detected_m33 = True
        elif cpuid.partno == ARM_CPUID_PARTNO_CM4:
            probe_base = CC2652P7
            detected_m33 = False
        elif cpuid.partno == ARM_CPUID_PARTNO_CM3:
            raise UnsupportedTargetError(
                f"Unsupported legacy TI Cortex-M3 target (CPU_SCB:CPUID partno 0x{cpuid.partno:03X}); "
                "minimum supported TI SBL baseline is CC13x2/CC26x2"
            )
        else:
            raise UnsupportedTargetError(f"Unsupported CPU_SCB:CPUID partno 0x{cpuid.partno:03X}")

        fcfg1_base = probe_base.fcfg1_base
        icepick_raw = await self.read_memory_words(
            transport, fcfg1_base + FCFG1_ICEPICK_DEVICE_ID_OFFSET, 1, error_cls=BootloaderEntryError
        )
        icepick = decode_icepick_device_id(icepick_raw)
        if icepick.manufacturer_id != TI_MANUFACTURER_ID:
            raise BootloaderEntryError(
                f"Unexpected ICEPICK manufacturer_id 0x{icepick.manufacturer_id:03X} "
                f"(expected 0x{TI_MANUFACTURER_ID:03X})"
            )

        user_id_raw = await self.read_memory_words(
            transport, fcfg1_base + FCFG1_USER_ID_OFFSET, 1, error_cls=BootloaderEntryError
        )
        user_id = decode_user_id(user_id_raw)
        wafer_id = icepick.wafer_id

        if wafer_id in (LEGACY_CC26X0_WAFER_ID, LEGACY_CC13X0_WAFER_ID):
            legacy_name = "CC26x0" if wafer_id == LEGACY_CC26X0_WAFER_ID else "CC13x0"
            raise UnsupportedTargetError(
                f"Unsupported legacy TI target {legacy_name} (wafer_id=0x{wafer_id:04X}); "
                "minimum supported TI SBL baseline is CC13x2/CC26x2"
            )

        spec = resolve_chip_spec(wafer_id, cc13=user_id.cc13)
        if spec is None:
            raise UnsupportedTargetError(f"Unsupported or unrecognized TI wafer_id 0x{wafer_id:04X}")
        if spec.m33 != detected_m33:
            raise BootloaderEntryError(
                f"CPUID/wafer_id mismatch: CPUID detected m33={detected_m33}, "
                f"but {spec.name} (0x{wafer_id:04X}) requires m33={spec.m33}"
            )
        chip_base_name = spec.name
        page_size = spec.page_size
        flash_size_addr = spec.flash_size_reg_addr
        primary_ieee_addr = spec.primary_ieee_addr
        secondary_ieee_addr = spec.ieee_mac_mmio_addr

        misc_conf_raw = await self.read_memory_words(
            transport, fcfg1_base + FCFG1_MISC_CONF_1_OFFSET, 1, error_cls=BootloaderEntryError
        )
        pg_label = format_pg_rev(spec, wafer_id, icepick.pg_rev, misc_conf_raw[0])

        flash_size_raw = await self.read_memory_words(transport, flash_size_addr, 1, error_cls=BootloaderEntryError)
        flash_size = decode_flash_size(flash_size_raw, m33=detected_m33, page_size=page_size)

        primary_ieee_raw = await self.read_memory_words(transport, primary_ieee_addr, 2, error_cls=BootloaderEntryError)
        primary_ieee = int.from_bytes(primary_ieee_raw, "little")

        secondary_ieee_raw = await self.read_memory_words(
            transport, secondary_ieee_addr, 2, error_cls=BootloaderEntryError
        )
        secondary_ieee_val = int.from_bytes(secondary_ieee_raw, "little")
        secondary_ieee = None if secondary_ieee_val == IEEE_ERASED else secondary_ieee_val

        _LOGGER.debug(
            "Identified SBL target %s (wafer_id=0x%04X, flash_size=%d)",
            chip_base_name,
            wafer_id,
            flash_size,
        )
        return TargetInfo(
            backend=self.name,
            chip_name=chip_base_name,
            flash_size=flash_size,
            profile=spec,
            primary_ieee=primary_ieee,
            secondary_ieee=secondary_ieee,
            metadata={
                "chip_id_raw": f"0x{chip_id_raw:08X}",
                "cpuid_partno": f"0x{cpuid.partno:03X}",
                "wafer_id": f"0x{wafer_id:04X}",
                "pg_rev": pg_label,
                "package": decode_package_name(user_id.package),
            },
        )

    def validate_image(self, image: FirmwareImage) -> None:
        """Pre-entry validation of firmware format, non-emptiness, and 4-byte SBL alignment."""
        if image.format not in (FirmwareFormat.IHEX, FirmwareFormat.RAW_BIN):
            raise ImageValidationError(
                f"SblBackend requires an Intel HEX or raw binary image, got {image.format.value}"
            )
        segments = image.segments(max_gap=self._coalesce_gap, fill=0xFF)
        if not segments:
            raise ImageValidationError("Firmware image is empty")

        for seg in segments:
            if (seg.address % 4) != 0:
                raise ImageValidationError(f"Segment address 0x{seg.address:08X} is not 4-byte aligned for SBL")
            if (seg.size % 4) != 0:
                raise ImageValidationError(
                    f"Segment at 0x{seg.address:08X} has length {seg.size}, which is not 4-byte aligned for SBL"
                )

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
        """Validate format, segment alignment, silicon bounds, and CCFG safety before any erase."""
        self.validate_image(image)
        segments = image.segments(max_gap=self._coalesce_gap, fill=0xFF)

        if target.profile is None:
            raise UnsupportedTargetError(
                f"SblBackend requires a supported CC13x2/CC26x2 or CC13x4/CC26x4 TiChipSpec profile "
                f"(target {target.chip_name!r} has profile=None)"
            )

        for seg in segments:
            if not contains_range(target.profile, seg.address, seg.size):
                raise ImageValidationError(
                    f"Segment 0x{seg.address:08X}..0x{seg.end:08X} exceeds {target.profile.name} memory regions"
                )

        if not isinstance(target.profile, TiChipSpec):
            raise UnsupportedTargetError(
                f"SblBackend requires a TiChipSpec profile for CCFG validation, got {type(target.profile).__name__}"
            )

        self._validated_preserve_ranges(target.profile)

        if force:
            return

        spec = target.profile

        def _require_word(addr: int, field_name: str) -> bytes:
            word = image.read_word(addr)
            if word is None:
                raise ImageValidationError(
                    f"{spec.name}: CCFG {field_name} at 0x{addr:08X} is not present in firmware image"
                )
            return word

        bl_config = _require_word(spec.bl_config_addr, "BL_CONFIG")
        erase_conf = _require_word(spec.erase_conf_addr, "ERASE_CONF")
        erase_conf_1 = (
            _require_word(spec.erase_conf_1_addr, "ERASE_CONF_1") if spec.erase_conf_1_addr is not None else None
        )
        image_valid_conf = _require_word(spec.image_valid_conf_addr, "IMAGE_VALID_CONF")
        write_protect_words = [
            _require_word(addr, f"WRITE_PROTECT[{idx}]") for idx, addr in enumerate(spec.write_protect_addrs)
        ]

        try:
            validate_ccfg(
                spec,
                bl_config=bl_config,
                erase_conf=erase_conf,
                erase_conf_1=erase_conf_1,
                image_valid_conf=image_valid_conf,
                write_protect_words=write_protect_words,
                expected_bl_pin=self._expected_bl_pin,
                expected_bl_level=self._expected_bl_level,
            )
        except CcfgValidationError as err:
            raise ImageValidationError(str(err)) from err

    def _validated_preserve_ranges(self, spec: TiChipSpec) -> tuple[tuple[int, int], ...]:
        page_size = spec.page_size
        for start, end in self._preserve_ranges:
            if (start % page_size) != 0 or (end % page_size) != 0:
                raise ValueError(
                    f"preserve_ranges (0x{start:X}, 0x{end:X}) must be aligned to {spec.name} page_size 0x{page_size:X}"
                )
        return self._preserve_ranges

    @staticmethod
    def _subtract_ranges(
        segments: Sequence[ImageSegment],
        ranges: Sequence[tuple[int, int]],
    ) -> tuple[ImageSegment, ...]:
        out: list[ImageSegment] = []
        for seg in segments:
            cursor = seg.address
            seg_end = seg.end

            for r_start, r_end in ranges:
                if r_end <= cursor:
                    continue
                if r_start >= seg_end:
                    break
                if r_start > cursor:
                    out.append(ImageSegment(cursor, seg.data[cursor - seg.address : r_start - seg.address]))
                cursor = max(cursor, min(seg_end, r_end))

            if cursor < seg_end:
                out.append(ImageSegment(cursor, seg.data[cursor - seg.address : seg_end - seg.address]))

        return tuple(out)

    def _effective_segments(self, image: FirmwareImage, target: TargetInfo) -> tuple[ImageSegment, ...]:
        segments = image.segments(max_gap=self._coalesce_gap, fill=0xFF)
        if not self._preserve_ranges:
            return segments

        if not isinstance(target.profile, TiChipSpec):
            raise UnsupportedTargetError(
                f"SblBackend preserve_ranges requires a TiChipSpec profile (target={target.chip_name!r})"
            )

        ranges = self._validated_preserve_ranges(target.profile)
        return self._subtract_ranges(segments, ranges)

    @staticmethod
    def _ccfg_sector_range(spec: TiChipSpec) -> tuple[int, int]:
        if spec.m33:
            return spec.ccfg_base, spec.ccfg_base + spec.ccfg_size
        return spec.flash_size - spec.page_size, spec.flash_size

    @staticmethod
    def _build_sector_image(
        segments: Sequence[ImageSegment],
        sector_start: int,
        sector_end: int,
        preserved: tuple[int, bytes] | None,
    ) -> bytes:
        buf = bytearray(b"\xff" * (sector_end - sector_start))

        for seg in segments:
            ov_start = max(seg.address, sector_start)
            ov_end = min(seg.end, sector_end)
            if ov_start < ov_end:
                buf[ov_start - sector_start : ov_end - sector_start] = seg.data[
                    ov_start - seg.address : ov_end - seg.address
                ]

        if preserved is not None:
            ieee_addr, ieee_bytes = preserved
            ov_start = max(ieee_addr, sector_start)
            ov_end = min(ieee_addr + len(ieee_bytes), sector_end)
            if ov_start < ov_end:
                buf[ov_start - sector_start : ov_end - sector_start] = ieee_bytes[
                    ov_start - ieee_addr : ov_end - ieee_addr
                ]

        return bytes(buf)

    async def erase(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        mode: EraseMode = "full",
    ) -> None:
        """Erase target flash according to ``mode`` (``full`` or ``image``).

        - ``"full"``: erases the main flash bank (plus the separate CCFG sector on Cortex-M33).
        - ``"image"``: erases only the flash sectors touched by ``image`` segments (preserving NVM/NVS).
        """
        self._skipped_ccfg_range = None
        if mode not in ("full", "image"):
            raise ValueError(f"Unsupported erase mode: {mode!r}")
        if mode == "full":
            if self._preserve_ranges:
                raise ValueError("preserve_ranges requires erase='image' (incompatible with erase='full')")
            _LOGGER.debug("Erasing main flash bank on %s", target.chip_name)
            await self.bank_erase(transport)
            if isinstance(target.profile, TiChipSpec) and target.profile.m33:
                _LOGGER.debug("Erasing separate CCFG sector at 0x%08X", target.profile.ccfg_base)
                await self.sector_erase(transport, target.profile.ccfg_base)
            return

        if not isinstance(target.profile, TiChipSpec):
            raise UnsupportedTargetError(
                f"SblBackend image erase requires a TiChipSpec profile (target={target.chip_name!r})"
            )
        segments = self._effective_segments(image, target)
        if not segments:
            raise ImageValidationError("Firmware image is empty")
        page_size = target.profile.page_size
        sectors: set[int] = set()
        for seg in segments:
            first_sector = (seg.address // page_size) * page_size
            last_sector = ((seg.end - 1) // page_size) * page_size
            addr = first_sector
            while addr <= last_sector:
                sectors.add(addr)
                addr += page_size

        if self._skip_unchanged_ccfg_sector:
            ccfg_start, ccfg_end = self._ccfg_sector_range(target.profile)
            if ccfg_start in sectors:
                expected_sector = self._build_sector_image(
                    segments, ccfg_start, ccfg_end, self._preserved_secondary_ieee(target)
                )
                expected_crc = binascii.crc32(expected_sector) & 0xFFFFFFFF
                target_crc = await self.crc32(transport, ccfg_start, ccfg_end - ccfg_start)
                if target_crc == expected_crc:
                    _LOGGER.debug("Skipping unchanged CCFG/FLASH_LAST sector at 0x%08X", ccfg_start)
                    sectors.discard(ccfg_start)
                    self._skipped_ccfg_range = (ccfg_start, ccfg_end)

        sorted_sectors = sorted(sectors)
        _LOGGER.debug(
            "Erasing %d image sector(s) on %s (page_size=%d)",
            len(sorted_sectors),
            target.chip_name,
            page_size,
        )
        for sector_addr in sorted_sectors:
            await self.sector_erase(transport, sector_addr)

    def _preserved_secondary_ieee(self, target: TargetInfo) -> tuple[int, bytes] | None:
        """Return ``(flash_addr, encoded_le8)`` when secondary IEEE preservation applies."""
        if not self._preserve_secondary_ieee:
            return None
        secondary = target.secondary_ieee
        if secondary is None or secondary == IEEE_ERASED:
            return None
        if not isinstance(target.profile, TiChipSpec):
            return None
        return (target.profile.ieee_mac_flash_addr, encode_secondary_ieee(secondary))

    @staticmethod
    def _patch_secondary_ieee_segment(
        seg: ImageSegment,
        preserved: tuple[int, bytes] | None,
    ) -> tuple[bytes, int]:
        """Overlay *preserved* secondary IEEE bytes onto *seg* and return ``(data, overlap_len)``."""
        if preserved is None:
            return seg.data, 0
        ieee_addr, ieee_bytes = preserved
        overlap_start = max(seg.address, ieee_addr)
        overlap_end = min(seg.end, ieee_addr + len(ieee_bytes))
        if overlap_start >= overlap_end:
            return seg.data, 0
        patched = bytearray(seg.data)
        dst_off = overlap_start - seg.address
        src_off = overlap_start - ieee_addr
        overlap_len = overlap_end - overlap_start
        patched[dst_off : dst_off + overlap_len] = ieee_bytes[src_off : src_off + overlap_len]
        return bytes(patched), overlap_len

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> None:
        """Program all coalesced segments into target flash."""
        skipped = self._skipped_ccfg_range
        self._skipped_ccfg_range = None
        segments = self._effective_segments(image, target)
        if not segments:
            raise ImageValidationError("Firmware image is empty")

        write_segments = self._subtract_ranges(segments, (skipped,)) if skipped is not None else segments
        preserved = self._preserved_secondary_ieee(target)
        total_bytes = sum(seg.size for seg in write_segments)
        last_reported = -1

        def _report(current: int, total: int) -> None:
            nonlocal last_reported
            if on_progress is not None and current != last_reported:
                last_reported = current
                on_progress(current, total)

        _report(0, total_bytes)

        written_offset = 0
        ieee_covered_bytes = 0
        for seg in write_segments:
            seg_data, overlap_len = self._patch_secondary_ieee_segment(seg, preserved)
            ieee_covered_bytes += overlap_len
            await self.write_memory(
                transport,
                seg.address,
                seg_data,
                on_progress=_report if on_progress is not None else None,
                progress_offset=written_offset,
                progress_total=total_bytes,
            )
            written_offset += seg.size

        if preserved is not None:
            ieee_addr, expected_ieee = preserved
            assert target.secondary_ieee is not None
            if skipped is not None and skipped[0] <= ieee_addr and ieee_addr + len(expected_ieee) <= skipped[1]:
                ieee_covered_bytes = len(expected_ieee)
            if ieee_covered_bytes < len(expected_ieee):
                current_ieee = await self.read_memory(transport, ieee_addr, len(expected_ieee))
                if current_ieee != expected_ieee:
                    _LOGGER.debug(
                        "Restoring secondary IEEE address 0x%016X to 0x%08X",
                        target.secondary_ieee,
                        ieee_addr,
                    )
                    await self.write_secondary_ieee(transport, target, target.secondary_ieee)
            actual_ieee = await self.read_memory(transport, ieee_addr, len(expected_ieee))
            if actual_ieee != expected_ieee:
                raise VerificationError(
                    f"Secondary IEEE read-back mismatch at 0x{ieee_addr:08X}: "
                    f"expected {expected_ieee.hex()}, got {actual_ieee.hex()}"
                )

        _report(total_bytes, total_bytes)

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        """Verify each coalesced segment via ``COMMAND_CRC32`` with short-segment read-back fallback."""
        segments = self._effective_segments(image, target)
        if not segments:
            raise ImageValidationError("Firmware image is empty")

        preserved = self._preserved_secondary_ieee(target)

        for idx, seg in enumerate(segments):
            expected_data, _ = self._patch_secondary_ieee_segment(seg, preserved)
            expected_crc = binascii.crc32(expected_data) & 0xFFFFFFFF if expected_data is not seg.data else seg.crc32

            target_crc = await self.crc32(transport, seg.address, seg.size)
            if target_crc == expected_crc:
                continue
            if seg.size < SBL_CRC32_MIN_BYTES and target_crc == SBL_CRC32_SHORT_SENTINEL:
                actual = await self.read_memory(transport, seg.address, seg.size)
                if actual == expected_data:
                    continue
                raise VerificationError(f"Read-back verification failed for segment {idx} at 0x{seg.address:08X}")
            raise VerificationError(
                f"CRC32 mismatch for segment {idx} at 0x{seg.address:08X}: "
                f"local=0x{expected_crc:08X}, target=0x{target_crc:08X}"
            )

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
        """Reset the target out of ROM SBL via ``COMMAND_RESET`` (``0x25``)."""
        del target
        await self._command(transport, SblCommand.RESET, error_cls=TransportError)
