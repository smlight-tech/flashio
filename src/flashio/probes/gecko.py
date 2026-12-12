# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Silicon Labs Gecko Bootloader UART prompt probe."""

from __future__ import annotations

import asyncio

from wirespec.xmodem import has_gecko_prompt, parse_gecko_banner

from flashio._validation import require_positive_float
from flashio.errors import TransportError
from flashio.events import AppInfo
from flashio.transport.base import ByteTransport

__all__ = [
    "GeckoBootloaderProbe",
]

_DEFAULT_TIMEOUT = 0.5
_READ_CHUNK_SIZE = 256
_MAX_TEXT_BUF_BYTES = 8192


def _validate_timeout(timeout: float) -> float:
    return require_positive_float(timeout, "timeout")


class GeckoBootloaderProbe:
    """Detect targets already seated at the Silicon Labs Gecko Bootloader ``BL >`` prompt."""

    name: str = "gecko_bootloader"
    default_baudrates: tuple[int, ...] = (115200,)

    def __init__(self, *, timeout: float = _DEFAULT_TIMEOUT) -> None:
        self.timeout = _validate_timeout(timeout)

    async def probe(self, transport: ByteTransport) -> AppInfo | None:
        """Send a newline and check for the Gecko Bootloader ``BL >`` prompt."""
        try:
            await transport.write(b"\n")
            await transport.drain()
        except OSError as err:
            raise TransportError(f"I/O error probing for Gecko Bootloader prompt: {err}") from err

        buf = bytearray()
        try:
            async with asyncio.timeout(self.timeout):
                while not has_gecko_prompt(buf):
                    chunk = await transport.read(_READ_CHUNK_SIZE, timeout=self.timeout)
                    if not chunk:
                        raise TransportError("Unexpected EOF while probing for Gecko Bootloader prompt")
                    buf.extend(chunk)
                    if len(buf) > _MAX_TEXT_BUF_BYTES:
                        del buf[:-_MAX_TEXT_BUF_BYTES]
        except TimeoutError:
            return None
        except OSError as err:
            raise TransportError(f"I/O error reading Gecko Bootloader prompt: {err}") from err

        banner = parse_gecko_banner(buf)
        metadata: dict[str, str] = {}
        if banner is not None:
            metadata["banner"] = banner.raw

        return AppInfo(
            protocol=self.name,
            version=banner.version if banner is not None else None,
            bootloader_backend="gecko",
            metadata=metadata,
        )

    async def enter_bootloader(self, transport: ByteTransport) -> int | None:
        """No-op: target is already running in Gecko Bootloader mode."""
        del transport
        return None
