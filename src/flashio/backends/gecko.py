# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Silicon Labs Gecko Bootloader (UART XMODEM-CRC / GBL) backend."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from weakref import WeakKeyDictionary

from wirespec import FirmwareFormat
from wirespec.efr32 import (
    FORBIDDEN_APP_TAG_IDS,
    Efr32ChipSpec,
    GblValidationError,
    parse_gbl3_tags,
    validate_gbl3_for_chip,
)
from wirespec.xmodem import (
    GECKO_MENU_RUN,
    GECKO_MENU_UPLOAD_GBL,
    XMODEM_ACK,
    XMODEM_BLOCK_SIZE,
    XMODEM_C,
    XMODEM_CAN,
    XMODEM_EOT,
    XMODEM_NAK,
    GeckoBanner,
    GeckoUploadStatus,
    has_gecko_prompt,
    iter_xmodem_packets,
    parse_gecko_banner,
    parse_gecko_upload_status,
)

from flashio._validation import require_positive_float, require_positive_int
from flashio.backends.base import EraseMode, WriteProgressCallback
from flashio.errors import BootloaderEntryError, FlashWriteError, ImageError, ImageValidationError, TransportError
from flashio.events import TargetInfo
from flashio.firmware import FirmwareImage
from flashio.transport.base import ByteTransport

__all__ = [
    "GeckoBackend",
]

_EOT_MAX_RETRIES = 3
_READ_CHUNK_SIZE = 256
_MAX_TEXT_BUF_BYTES = 8192
_LOGGER = logging.getLogger("flashio.backends.gecko")


def _validate_positive_timeout(name: str, value: float) -> float:
    return require_positive_float(value, name)


class GeckoBackend:
    """Async Silicon Labs Gecko Bootloader (XMODEM-CRC / GBL) backend over :class:`ByteTransport`."""

    name: str = "gecko"

    def __init__(
        self,
        *,
        prompt_timeout: float = 2.0,
        xmodem_timeout: float = 2.0,
        upload_timeout: float = 10.0,
        max_retries: int = 10,
        expected_profile: Efr32ChipSpec | None = None,
    ) -> None:
        self._prompt_timeout = _validate_positive_timeout("prompt_timeout", prompt_timeout)
        self._xmodem_timeout = _validate_positive_timeout("xmodem_timeout", xmodem_timeout)
        self._upload_timeout = _validate_positive_timeout("upload_timeout", upload_timeout)
        self._max_retries = require_positive_int(max_retries, "max_retries")
        self._expected_profile = expected_profile
        self._banners: WeakKeyDictionary[ByteTransport, GeckoBanner | None] = WeakKeyDictionary()

    async def _read_until_prompt(self, transport: ByteTransport, *, timeout: float) -> bytes:
        buf = bytearray()
        try:
            async with asyncio.timeout(timeout):
                while not has_gecko_prompt(buf):
                    chunk = await transport.read(_READ_CHUNK_SIZE, timeout=timeout)
                    if not chunk:
                        raise BootloaderEntryError("Transport closed while waiting for Gecko Bootloader 'BL >' prompt")
                    buf.extend(chunk)
                    if len(buf) > _MAX_TEXT_BUF_BYTES:
                        del buf[:-_MAX_TEXT_BUF_BYTES]
        except TimeoutError as err:
            raise BootloaderEntryError("Timeout waiting for Gecko Bootloader 'BL >' prompt") from err
        return bytes(buf)

    async def _wait_for_xmodem_c(self, transport: ByteTransport) -> None:
        try:
            async with asyncio.timeout(self._prompt_timeout):
                while True:
                    chunk = await transport.read(1, timeout=self._prompt_timeout)
                    if not chunk:
                        raise FlashWriteError("Transport closed while waiting for XMODEM-CRC 'C' readiness byte")
                    byte = chunk[0]
                    if byte == XMODEM_C:
                        return
                    if byte == XMODEM_CAN:
                        raise FlashWriteError("Target cancelled XMODEM upload before start (CAN)")
        except TimeoutError as err:
            raise FlashWriteError("Timeout waiting for XMODEM-CRC 'C' readiness byte") from err

    async def _read_xmodem_reply(self, transport: ByteTransport, *, timeout: float) -> int:
        async with asyncio.timeout(timeout):
            while True:
                chunk = await transport.read(1, timeout=timeout)
                if not chunk:
                    raise FlashWriteError("Transport closed during XMODEM-CRC transfer")
                reply = chunk[0]
                if reply in (XMODEM_ACK, XMODEM_NAK, XMODEM_CAN):
                    return reply

    async def _read_upload_status(self, transport: ByteTransport) -> GeckoUploadStatus:
        buf = bytearray()
        last_status: GeckoUploadStatus | None = None
        try:
            async with asyncio.timeout(self._upload_timeout):
                while True:
                    chunk = await transport.read(_READ_CHUNK_SIZE, timeout=self._upload_timeout)
                    if not chunk:
                        if last_status is not None:
                            return last_status
                        raise FlashWriteError("Transport closed while waiting for Gecko Bootloader upload status")
                    buf.extend(chunk)
                    if len(buf) > _MAX_TEXT_BUF_BYTES:
                        del buf[:-_MAX_TEXT_BUF_BYTES]
                    status = parse_gecko_upload_status(buf)
                    if status is None:
                        continue
                    last_status = status
                    if (status.complete or status.aborted) and has_gecko_prompt(buf):
                        return status
        except TimeoutError as err:
            if last_status is not None:
                return last_status
            raise FlashWriteError("Timeout waiting for Gecko Bootloader upload status") from err

    async def connect(self, transport: ByteTransport) -> None:
        """Synchronize with the Gecko Bootloader UART menu prompt (``BL >``)."""
        _LOGGER.debug("Synchronizing with Gecko Bootloader prompt")
        self._banners[transport] = None
        try:
            await transport.write(b"\n")
            await transport.drain()
            raw = await self._read_until_prompt(transport, timeout=self._prompt_timeout)
        except (TransportError, OSError) as err:
            raise BootloaderEntryError(f"Gecko Bootloader connect failed: {err}") from err
        self._banners[transport] = parse_gecko_banner(raw)

    async def identify(self, transport: ByteTransport) -> TargetInfo:
        """Return target identification captured from the Gecko Bootloader banner."""
        banner = self._banners.get(transport)
        if banner is None:
            try:
                await transport.write(b"\n")
                await transport.drain()
                raw = await self._read_until_prompt(transport, timeout=self._prompt_timeout)
            except (TransportError, OSError) as err:
                raise BootloaderEntryError(f"Gecko Bootloader identify failed: {err}") from err
            banner = parse_gecko_banner(raw)
            self._banners[transport] = banner

        metadata: dict[str, str] = {}
        if banner is not None:
            metadata["banner"] = banner.raw

        _LOGGER.debug(
            "Identified Gecko Bootloader (version=%s)",
            banner.version if banner is not None else "unknown",
        )
        return TargetInfo(
            backend=self.name,
            chip_name="EFR32",
            flash_size=0,
            profile=None,
            bootloader_version=banner.version if banner is not None else None,
            metadata=metadata,
        )

    def validate_image(self, image: FirmwareImage) -> None:
        """Pre-entry validation of GBL container format and non-emptiness."""
        if image.size == 0 or not image.raw:
            raise ImageValidationError("Firmware image is empty")

        try:
            image.parse_gbl()
        except ImageError as err:
            raise ImageValidationError(str(err)) from err

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
        """Validate GBL container structure, forbidden tags, and optional EFR32 chip flash bounds."""
        self.validate_image(image)

        if image.format != FirmwareFormat.GBL3 or force:
            return

        profile: Efr32ChipSpec | None
        if target.profile is not None:
            if not isinstance(target.profile, Efr32ChipSpec):
                raise ImageValidationError(
                    f"GeckoBackend requires an Efr32ChipSpec profile, got {target.profile.name!r}"
                )
            if self._expected_profile is not None and target.profile != self._expected_profile:
                raise ImageValidationError(
                    f"Target profile {target.profile.name!r} does not match "
                    f"expected profile {self._expected_profile.name!r}"
                )
            profile = target.profile
        else:
            profile = self._expected_profile

        if profile is not None:
            try:
                validate_gbl3_for_chip(image.raw, profile)
            except GblValidationError as err:
                raise ImageValidationError(str(err)) from err
            return

        try:
            tags = parse_gbl3_tags(image.raw)
        except GblValidationError as err:
            raise ImageValidationError(str(err)) from err

        for tag in tags:
            if tag.tag_id in FORBIDDEN_APP_TAG_IDS:
                raise ImageValidationError(
                    f"GBL image contains forbidden tag 0x{int(tag.tag_id):08X}, rejected for app updates"
                )

    async def erase(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        mode: EraseMode = "full",
    ) -> None:
        """No-op: Gecko Bootloader erases flash pages on-the-fly during XMODEM upload."""
        if mode not in ("full", "image"):
            raise ValueError(f"Unsupported erase mode: {mode!r}")
        del transport, target, image
        _LOGGER.debug("Gecko Bootloader erases pages on-the-fly during XMODEM upload; skipping explicit erase")

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> None:
        """Upload a GBL image over Gecko Bootloader UART XMODEM-CRC (menu option ``1``)."""
        del target
        if image.size == 0 or not image.raw:
            raise ImageValidationError("Firmware image is empty")

        total = len(image.raw)
        try:
            await transport.clear_rx()
            await transport.write(GECKO_MENU_UPLOAD_GBL)
            await transport.drain()
            await self._wait_for_xmodem_c(transport)
        except (TransportError, OSError) as err:
            raise FlashWriteError(f"Gecko Bootloader upload I/O failed: {err}") from err

        sent_bytes = 0
        if on_progress is not None:
            on_progress(0, total)

        for block_num, packet in iter_xmodem_packets(image.raw):
            acked = False
            try:
                for attempt in range(self._max_retries + 1):
                    await transport.write(packet)
                    await transport.drain()
                    try:
                        reply = await self._read_xmodem_reply(transport, timeout=self._xmodem_timeout)
                    except TimeoutError:
                        _LOGGER.debug(
                            "XMODEM block %d reply timed out (attempt %d/%d)",
                            block_num,
                            attempt + 1,
                            self._max_retries + 1,
                        )
                        continue
                    if reply == XMODEM_ACK:
                        acked = True
                        break
                    if reply == XMODEM_CAN:
                        raise FlashWriteError("Target cancelled XMODEM upload (CAN)")
                    _LOGGER.debug(
                        "XMODEM block %d NAKed (attempt %d/%d)",
                        block_num,
                        attempt + 1,
                        self._max_retries + 1,
                    )

                if not acked:
                    with contextlib.suppress(TransportError, OSError):
                        await transport.write(bytes([XMODEM_CAN, XMODEM_CAN]))
                        await transport.drain()
                    raise FlashWriteError(f"XMODEM block {block_num} failed after {self._max_retries} retries")
            except (TransportError, OSError) as err:
                raise FlashWriteError(f"Gecko Bootloader upload I/O failed: {err}") from err

            sent_bytes = min(sent_bytes + XMODEM_BLOCK_SIZE, total)
            if on_progress is not None and sent_bytes < total:
                on_progress(sent_bytes, total)

        try:
            eot_acked = False
            for attempt in range(_EOT_MAX_RETRIES + 1):
                await transport.write(bytes([XMODEM_EOT]))
                await transport.drain()
                try:
                    reply = await self._read_xmodem_reply(transport, timeout=self._xmodem_timeout)
                except TimeoutError:
                    _LOGGER.debug("XMODEM EOT reply timed out (attempt %d/%d)", attempt + 1, _EOT_MAX_RETRIES + 1)
                    continue
                if reply == XMODEM_ACK:
                    eot_acked = True
                    break
                if reply == XMODEM_CAN:
                    raise FlashWriteError("Target cancelled XMODEM upload at EOT (CAN)")
                _LOGGER.debug("XMODEM EOT NAKed (attempt %d/%d)", attempt + 1, _EOT_MAX_RETRIES + 1)

            if not eot_acked:
                with contextlib.suppress(TransportError, OSError):
                    await transport.write(bytes([XMODEM_CAN, XMODEM_CAN]))
                    await transport.drain()
                raise FlashWriteError("Target did not ACK XMODEM EOT")

            status = await self._read_upload_status(transport)
        except (TransportError, OSError) as err:
            raise FlashWriteError(f"Gecko Bootloader upload I/O failed: {err}") from err

        if status.complete:
            if on_progress is not None:
                on_progress(total, total)
            return

        if status.error_code is not None:
            raise FlashWriteError(f"Gecko Bootloader aborted upload with error 0x{status.error_code:04X}: {status.raw}")
        raise FlashWriteError(f"Gecko Bootloader aborted upload: {status.raw}")

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        """No-op: Gecko Bootloader verifies GBL CRC32 and signatures during upload."""
        del transport, target, image

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
        """Boot the programmed application via Gecko Bootloader menu option ``2`` (run)."""
        del target
        try:
            await transport.write(GECKO_MENU_RUN)
            await transport.drain()
        except OSError as err:
            raise TransportError(f"Gecko Bootloader reset write failed: {err}") from err
