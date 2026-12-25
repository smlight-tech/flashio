# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Silicon Labs Gecko Bootloader UART prompt probe."""

from __future__ import annotations

import asyncio
import time

from wirespec.xmodem import has_gecko_prompt, parse_gecko_banner

from flashio._validation import require_positive_float, require_positive_int
from flashio.errors import TransportError
from flashio.events import AppInfo
from flashio.transport.base import ByteTransport

__all__ = [
    "GECKO_CRASH_MARKER",
    "GeckoBootloaderProbe",
    "detect_crash_loop",
]

GECKO_CRASH_MARKER: bytes = b"[ASSERT:"
_DEFAULT_TIMEOUT = 0.5
_DEFAULT_CRASH_TIMEOUT = 2.5
_CRASH_POLL_SLICE_S = 0.1
_READ_CHUNK_SIZE = 256
_MAX_TEXT_BUF_BYTES = 8192


class GeckoBootloaderProbe:
    """Detect targets already seated at the Silicon Labs Gecko Bootloader ``BL >`` prompt."""

    name: str = "gecko_bootloader"
    default_baudrates: tuple[int, ...] = (115200,)

    def __init__(self, *, timeout: float = _DEFAULT_TIMEOUT) -> None:
        self.timeout = require_positive_float(timeout, "timeout")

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


async def detect_crash_loop(
    transport: ByteTransport,
    *,
    timeout_s: float = _DEFAULT_CRASH_TIMEOUT,
    min_occurrences: int = 2,
    marker: bytes = GECKO_CRASH_MARKER,
) -> str | None:
    """Listen passively for repeated Simplicity SDK ``[ASSERT:`` crash markers.

    Returns:
        The first matched assertion line when ``marker`` appears at least
        ``min_occurrences`` times within ``timeout_s``, or ``None`` on silence or EOF.
    """
    duration = require_positive_float(timeout_s, "timeout_s")
    threshold = require_positive_int(min_occurrences, "min_occurrences")
    if not isinstance(marker, bytes) or not marker:
        raise ValueError("marker must be non-empty bytes")

    buf = bytearray()
    overlap = len(marker) - 1
    seen_count = 0
    first_line_buf: bytearray | None = None
    first_line_done = False
    deadline = time.monotonic() + duration

    while seen_count < threshold or not first_line_done:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            chunk = await transport.read(_READ_CHUNK_SIZE, timeout=min(_CRASH_POLL_SLICE_S, remaining))
        except TimeoutError:
            continue
        except OSError as err:
            raise TransportError(f"I/O error listening for Gecko crash loop: {err}") from err
        if not chunk:
            break

        if first_line_buf is not None and not first_line_done:
            first_line_buf.extend(chunk)

        buf.extend(chunk)
        scan_pos = 0
        while True:
            idx = buf.find(marker, scan_pos)
            if idx == -1:
                break
            seen_count += 1
            if first_line_buf is None:
                first_line_buf = bytearray(buf[idx:])
            scan_pos = idx + len(marker)

        if first_line_buf is not None and not first_line_done:
            line_end = len(first_line_buf)
            for sep in (b"\r", b"\n"):
                pos = first_line_buf.find(sep)
                if pos != -1 and pos < line_end:
                    line_end = pos
            if line_end < len(first_line_buf):
                del first_line_buf[line_end:]
                first_line_done = True
            elif len(first_line_buf) >= _MAX_TEXT_BUF_BYTES:
                del first_line_buf[_MAX_TEXT_BUF_BYTES:]
                first_line_done = True

        tail_start = max(scan_pos, len(buf) - overlap)
        del buf[:tail_start]

    if seen_count < threshold or first_line_buf is None:
        return None

    return bytes(first_line_buf).decode("utf-8", errors="replace").strip()
