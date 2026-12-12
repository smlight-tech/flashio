# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""OpenThread Spinel (HDLC-Lite) application probe."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from wirespec.spinel import (
    HdlcDeframer,
    SpinelCommand,
    SpinelError,
    SpinelFrame,
    SpinelProperty,
    SpinelResetType,
    SpinelStatus,
    decode_last_status,
    decode_ncp_version,
    decode_protocol_version,
    decode_spinel_frame,
    encode_prop_get,
    encode_reset,
)

from flashio._validation import require_positive_float
from flashio.errors import BootloaderEntryError, ProbeError, TransportError
from flashio.events import AppInfo
from flashio.transport.base import ByteTransport

__all__ = [
    "SpinelProbe",
    "SpinelProbeResult",
    "spinel_request",
]

_DEFAULT_TIMEOUT = 1.0
_BOOTLOADER_BAUDRATE = 115200


@dataclass(frozen=True)
class SpinelProbeResult:
    """Decoded result of a Spinel ``PROTOCOL_VERSION`` (+ optional ``NCP_VERSION``) probe."""

    protocol_version: tuple[int, int]
    ncp_version: str | None = None


def _format_spinel_status(status: int) -> str:
    try:
        return f"{SpinelStatus(status).name} ({status})"
    except ValueError:
        return str(status)


async def spinel_request(
    transport: ByteTransport,
    request: bytes,
    *,
    tid: int,
    expected_prop: int,
    timeout: float = _DEFAULT_TIMEOUT,
) -> SpinelFrame:
    """Send an HDLC-Lite Spinel frame and wait for the matching TID response.

    Skips asynchronous notifications or frames with non-matching TIDs until a
    ``PROP_VALUE_IS`` frame for ``expected_prop`` or ``LAST_STATUS`` arrives.
    """
    deframer = HdlcDeframer()
    await transport.write(request)
    await transport.drain()

    try:
        async with asyncio.timeout(timeout):
            while True:
                chunk = await transport.read(512)
                if not chunk:
                    raise TransportError("Unexpected EOF while waiting for Spinel response")
                for raw_payload in deframer.feed(chunk):
                    try:
                        frame = decode_spinel_frame(raw_payload)
                    except SpinelError:
                        continue
                    if frame.tid != tid:
                        continue
                    if frame.command != SpinelCommand.PROP_VALUE_IS:
                        continue
                    if frame.prop in (expected_prop, int(SpinelProperty.LAST_STATUS)):
                        return frame
    except TimeoutError as err:
        raise ProbeError(f"Timed out waiting for Spinel response (tid={tid}, prop=0x{expected_prop:X})") from err


class SpinelProbe:
    """OpenThread Spinel / HDLC-Lite application probe operating over any :class:`ByteTransport`."""

    name: str = "spinel"
    default_baudrates: tuple[int, ...] = (460800, 115200)

    def __init__(self, *, timeout: float = _DEFAULT_TIMEOUT, fetch_ncp_version: bool = True) -> None:
        self.timeout = require_positive_float(timeout, "timeout")
        self._fetch_ncp_version = fetch_ncp_version

    async def query(
        self,
        transport: ByteTransport,
        *,
        timeout: float | None = None,
        fetch_ncp_version: bool | None = None,
    ) -> SpinelProbeResult:
        """Query Spinel ``PROTOCOL_VERSION`` and optionally ``NCP_VERSION``."""
        effective_timeout = self.timeout if timeout is None else timeout
        want_ncp = self._fetch_ncp_version if fetch_ncp_version is None else fetch_ncp_version

        frame = await spinel_request(
            transport,
            encode_prop_get(SpinelProperty.PROTOCOL_VERSION, tid=1),
            tid=1,
            expected_prop=int(SpinelProperty.PROTOCOL_VERSION),
            timeout=effective_timeout,
        )
        if frame.prop == int(SpinelProperty.LAST_STATUS):
            try:
                status = decode_last_status(frame)
            except SpinelError as err:
                raise ProbeError(f"Invalid Spinel LAST_STATUS payload: {err}") from err
            raise ProbeError(f"Spinel PROTOCOL_VERSION failed with status {_format_spinel_status(status)}")

        try:
            proto_ver = decode_protocol_version(frame)
        except SpinelError as err:
            raise ProbeError(f"Invalid Spinel PROTOCOL_VERSION payload: {err}") from err

        ncp_version: str | None = None
        if want_ncp:
            try:
                ncp_frame = await spinel_request(
                    transport,
                    encode_prop_get(SpinelProperty.NCP_VERSION, tid=2),
                    tid=2,
                    expected_prop=int(SpinelProperty.NCP_VERSION),
                    timeout=effective_timeout,
                )
            except ProbeError:
                ncp_frame = None

            if ncp_frame is not None and ncp_frame.prop == int(SpinelProperty.NCP_VERSION):
                try:
                    ncp_version = decode_ncp_version(ncp_frame)
                except SpinelError:
                    ncp_version = None

        return SpinelProbeResult(protocol_version=proto_ver, ncp_version=ncp_version)

    async def probe(self, transport: ByteTransport) -> AppInfo | None:
        """Probe ``transport`` for a Spinel RCP/NCP; returns ``None`` on timeout or rejection."""
        try:
            result = await self.query(transport)
        except ProbeError:
            return None
        major, minor = result.protocol_version
        return AppInfo(
            protocol=self.name,
            version=result.ncp_version or f"{major}.{minor}",
            metadata={"protocol_version": f"{major}.{minor}"},
        )

    async def enter_bootloader(self, transport: ByteTransport) -> int | None:
        """Command the running Spinel RCP/NCP into bootloader mode via ``CMD_RESET(BOOTLOADER)``."""
        try:
            await transport.write(encode_reset(SpinelResetType.BOOTLOADER))
            await transport.drain()
        except (TransportError, OSError) as err:
            raise BootloaderEntryError(f"Spinel bootloader entry failed: {err}") from err
        return _BOOTLOADER_BAUDRATE
