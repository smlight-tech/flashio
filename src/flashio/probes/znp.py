# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""TI Z-Stack Monitor and Test (MT / ZNP) application probe."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from wirespec.mt import (
    MtCap,
    MtDeframer,
    MtError,
    MtFrame,
    MtSubsystem,
    MtSysCommand,
    MtType,
    decode_rpc_error,
    decode_sys_ping_srsp,
    encode_sys_ping,
    mt_cmd0,
)
from wirespec.runtime import supports_zs_caps

from flashio._validation import require_positive_float
from flashio.errors import BootloaderEntryError, ProbeError, TransportError
from flashio.events import AppInfo
from flashio.transport.base import ByteTransport

__all__ = [
    "ZnpProbe",
    "ZnpProbeResult",
    "mt_sreq",
]

_DEFAULT_TIMEOUT = 1.0


@dataclass(frozen=True)
class ZnpProbeResult:
    """Decoded result of a ``SYS_PING`` MT probe."""

    capabilities: int
    mt_caps: MtCap
    supports_zs_caps: bool


async def mt_sreq(
    transport: ByteTransport,
    request: bytes,
    *,
    expected_cmd0: int,
    expected_cmd1: int,
    timeout: float = _DEFAULT_TIMEOUT,
) -> MtFrame:
    """Send an MT SREQ frame and wait for its matching SRSP, skipping unsolicited AREQs.

    Raises :class:`~flashio.errors.ProbeError` on timeout, MT RPC error (``0x60 0x00``),
    or malformed response, and :class:`~flashio.errors.TransportError` on unexpected EOF.
    """
    deframer = MtDeframer(host_side=True)
    await transport.write(request)
    await transport.drain()

    try:
        async with asyncio.timeout(timeout):
            while True:
                chunk = await transport.read(256)
                if not chunk:
                    raise TransportError("Unexpected EOF while waiting for MT SRSP")
                for frame in deframer.feed(chunk):
                    if frame.is_rpc_error:
                        rpc_err = decode_rpc_error(frame)
                        raise ProbeError(
                            f"MT RPC error 0x{rpc_err.error_code:02X} for "
                            f"cmd 0x{rpc_err.req_cmd0:02X} 0x{rpc_err.req_cmd1:02X}"
                        )
                    if frame.frame_type == MtType.AREQ:
                        continue
                    if frame.cmd0 == expected_cmd0 and frame.cmd1 == expected_cmd1:
                        return frame
    except TimeoutError as err:
        raise ProbeError(f"Timed out waiting for MT SRSP (0x{expected_cmd0:02X} 0x{expected_cmd1:02X})") from err
    except MtError as err:
        raise ProbeError(f"Malformed MT response: {err}") from err


class ZnpProbe:
    """TI Z-Stack MT / ZNP application probe operating over any :class:`ByteTransport`."""

    name: str = "znp"
    default_baudrates: tuple[int, ...] = (115200, 460800, 500000)

    def __init__(self, *, timeout: float = _DEFAULT_TIMEOUT) -> None:
        self.timeout = require_positive_float(timeout, "timeout")

    async def ping(
        self,
        transport: ByteTransport,
        *,
        timeout: float | None = None,
    ) -> ZnpProbeResult:
        """Send ``SYS_PING`` and return the decoded :class:`ZnpProbeResult`."""
        effective_timeout = self.timeout if timeout is None else timeout
        frame = await mt_sreq(
            transport,
            encode_sys_ping(),
            expected_cmd0=mt_cmd0(MtType.SRSP, MtSubsystem.SYS),
            expected_cmd1=int(MtSysCommand.PING),
            timeout=effective_timeout,
        )
        try:
            caps = decode_sys_ping_srsp(frame)
        except MtError as err:
            raise ProbeError(f"Invalid SYS_PING SRSP: {err}") from err
        return ZnpProbeResult(
            capabilities=caps,
            mt_caps=MtCap(caps),
            supports_zs_caps=supports_zs_caps(caps),
        )

    async def probe(self, transport: ByteTransport) -> AppInfo | None:
        """Probe ``transport`` for a Z-Stack MT responder; returns ``None`` on timeout."""
        try:
            result = await self.ping(transport)
        except ProbeError:
            return None
        return AppInfo(
            protocol=self.name,
            bootloader_backend="sbl",
            metadata={
                "capabilities": f"0x{result.capabilities:04X}",
                "supports_zs_caps": "true" if result.supports_zs_caps else "false",
            },
        )

    async def enter_bootloader(self, transport: ByteTransport) -> int | None:
        del transport
        raise BootloaderEntryError("ZNP does not support software bootloader entry; use a hardware reset strategy")
