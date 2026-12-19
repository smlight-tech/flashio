# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""ZeroStack runtime probe composing :class:`ZnpProbe` and :class:`SpinelProbe`."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from wirespec.mt import MtCap, MtError, MtStatus, MtSubsystem, MtSysCommand, MtType, mt_cmd0
from wirespec.runtime import (
    AUTOBAUD_RATES,
    RuntimeCap,
    RuntimeHeader,
    RuntimeMode,
    RuntimeWireError,
    ZsCapsInfo,
    decode_mt_runtime_select_srsp,
    decode_mt_zs_caps_srsp,
    decode_spinel_runtime_caps,
    decode_spinel_runtime_header,
    encode_mt_runtime_query,
    encode_mt_zs_caps_req,
    encode_spinel_runtime_caps_get,
    encode_spinel_runtime_query,
)
from wirespec.spinel import SpinelError, SpinelProperty, SpinelStatus

from flashio._validation import require_positive_float
from flashio.errors import BootloaderEntryError, ProbeError
from flashio.events import AppInfo
from flashio.probes.spinel import SpinelProbe, SpinelProbeResult, spinel_request
from flashio.probes.znp import ZnpProbe, ZnpProbeResult, mt_sreq
from flashio.transport.base import ByteTransport

__all__ = [
    "ZeroStackProbe",
    "ZeroStackRuntimeInfo",
]

_DEFAULT_TIMEOUT = 1.0
_LOGGER = logging.getLogger("flashio.probes.zerostack")


@dataclass(frozen=True)
class ZeroStackRuntimeInfo:
    """Active wire protocol, runtime header, and compiled capabilities of a ZeroStack target."""

    wire_protocol: Literal["mt", "spinel"]
    header: RuntimeHeader
    compiled_runtimes: RuntimeCap
    zs_caps: ZsCapsInfo | None = None
    znp_probe: ZnpProbeResult | None = None
    spinel_probe: SpinelProbeResult | None = None
    model_name: str | None = None


def _mode_label(mode: RuntimeMode | int) -> str:
    return mode.name if isinstance(mode, RuntimeMode) else f"0x{mode:02X}"


class ZeroStackProbe:
    """ZeroStack runtime probe composing :class:`ZnpProbe` (MT) and :class:`SpinelProbe` (Spinel).

    The initial MT (``SYS_PING``) and Spinel (``PROTOCOL_VERSION``) requests perform one
    auto-baud retry on timeout, splitting ``timeout`` in half (``timeout / 2`` per attempt)
    so total worst-case latency on unresponsive ports remains bounded.
    """

    name: str = "zerostack"
    default_baudrates: tuple[int, ...] = AUTOBAUD_RATES

    def __init__(
        self,
        *,
        znp: ZnpProbe | None = None,
        spinel: SpinelProbe | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> None:
        self.timeout = require_positive_float(timeout, "timeout")
        self.znp = ZnpProbe(timeout=self.timeout) if znp is None else znp
        self.spinel = SpinelProbe(timeout=self.timeout, fetch_ncp_version=False) if spinel is None else spinel

    async def _query_mt_after_ping(
        self,
        transport: ByteTransport,
        znp_res: ZnpProbeResult,
        *,
        timeout: float,
    ) -> ZeroStackRuntimeInfo:
        sys_srsp_cmd0 = mt_cmd0(MtType.SRSP, MtSubsystem.SYS)
        zs_caps: ZsCapsInfo | None = None
        compiled_runtimes = RuntimeCap.NONE
        if znp_res.supports_zs_caps:
            caps_frame = await mt_sreq(
                transport,
                encode_mt_zs_caps_req(),
                expected_cmd0=sys_srsp_cmd0,
                expected_cmd1=int(MtSysCommand.ZS_CAPS),
                timeout=timeout,
            )
            try:
                zs_caps = decode_mt_zs_caps_srsp(caps_frame)
            except (MtError, RuntimeWireError) as err:
                raise ProbeError(f"Invalid SYS_ZS_CAPS SRSP: {err}") from err
            if zs_caps.status != int(MtStatus.SUCCESS):
                raise ProbeError(f"SYS_ZS_CAPS failed with MT status 0x{zs_caps.status:02X}")
            compiled_runtimes = zs_caps.compiled_runtimes
        elif znp_res.capabilities != int(MtCap.SYS):
            raise ProbeError(f"Target answered MT SYS_PING (0x{znp_res.capabilities:04X}) without MT_CAP_ZS (0x2000)")

        rt_frame = await mt_sreq(
            transport,
            encode_mt_runtime_query(),
            expected_cmd0=sys_srsp_cmd0,
            expected_cmd1=int(MtSysCommand.RUNTIME_SELECT),
            timeout=timeout,
        )
        try:
            rt_resp = decode_mt_runtime_select_srsp(rt_frame)
        except (MtError, RuntimeWireError) as err:
            raise ProbeError(f"Invalid SYS_RUNTIME_SELECT query SRSP: {err}") from err
        if rt_resp.status != int(MtStatus.SUCCESS):
            raise ProbeError(f"SYS_RUNTIME_SELECT query failed with MT status 0x{rt_resp.status:02X}")

        model_name: str | None = None
        if znp_res.supports_zs_caps:
            try:
                model_name = await self.znp.query_model_name(transport, timeout=timeout)
            except ProbeError as err:
                _LOGGER.debug("Ignoring SYS_MODEL_NAME failure after ZeroStack MT match: %s", err)
                model_name = None

        return ZeroStackRuntimeInfo(
            wire_protocol="mt",
            header=rt_resp.header,
            compiled_runtimes=compiled_runtimes,
            zs_caps=zs_caps,
            znp_probe=znp_res,
            model_name=model_name,
        )

    async def _ping_with_autobaud_retry(
        self,
        transport: ByteTransport,
        *,
        timeout: float,
    ) -> ZnpProbeResult:
        attempt_timeout = timeout / 2.0
        try:
            return await self.znp.ping(transport, timeout=attempt_timeout)
        except ProbeError as err:
            if not isinstance(err.__cause__, TimeoutError):
                raise
            await transport.clear_rx()
            return await self.znp.ping(transport, timeout=attempt_timeout)

    async def _spinel_query_with_autobaud_retry(
        self,
        transport: ByteTransport,
        *,
        timeout: float,
    ) -> SpinelProbeResult:
        attempt_timeout = timeout / 2.0
        try:
            return await self.spinel.query(
                transport,
                timeout=attempt_timeout,
                fetch_ncp_version=False,
            )
        except ProbeError as err:
            if not isinstance(err.__cause__, TimeoutError):
                raise
            await transport.clear_rx()
            return await self.spinel.query(
                transport,
                timeout=attempt_timeout,
                fetch_ncp_version=False,
            )

    async def query_mt(
        self,
        transport: ByteTransport,
        *,
        timeout: float | None = None,
    ) -> ZeroStackRuntimeInfo:
        """Query ZeroStack capabilities and active runtime over MT."""
        effective_timeout = self.timeout if timeout is None else timeout
        znp_res = await self._ping_with_autobaud_retry(transport, timeout=effective_timeout)
        return await self._query_mt_after_ping(transport, znp_res, timeout=effective_timeout)

    async def query_spinel(
        self,
        transport: ByteTransport,
        *,
        timeout: float | None = None,
    ) -> ZeroStackRuntimeInfo:
        """Query ZeroStack capabilities and active runtime over Spinel."""
        effective_timeout = self.timeout if timeout is None else timeout
        spinel_res = await self._spinel_query_with_autobaud_retry(transport, timeout=effective_timeout)

        caps_frame = await spinel_request(
            transport,
            encode_spinel_runtime_caps_get(tid=2),
            tid=2,
            expected_prop=int(SpinelProperty.VENDOR_RUNTIME_CAPS),
            timeout=effective_timeout,
        )
        try:
            compiled = decode_spinel_runtime_caps(caps_frame)
        except RuntimeWireError as err:
            if err.spinel_status == int(SpinelStatus.PROP_NOT_FOUND):
                compiled = RuntimeCap.NONE
            else:
                raise ProbeError(f"Invalid Spinel runtime caps response: {err}") from err
        except SpinelError as err:
            raise ProbeError(f"Invalid Spinel runtime caps response: {err}") from err

        rt_frame = await spinel_request(
            transport,
            encode_spinel_runtime_query(tid=3),
            tid=3,
            expected_prop=int(SpinelProperty.VENDOR_RUNTIME_SELECT),
            timeout=effective_timeout,
        )
        try:
            header = decode_spinel_runtime_header(rt_frame)
        except (SpinelError, RuntimeWireError) as err:
            raise ProbeError(f"Invalid Spinel runtime query response: {err}") from err

        return ZeroStackRuntimeInfo(
            wire_protocol="spinel",
            header=header,
            compiled_runtimes=compiled,
            spinel_probe=spinel_res,
        )

    async def query(
        self,
        transport: ByteTransport,
        *,
        timeout: float | None = None,
    ) -> ZeroStackRuntimeInfo:
        """Auto-detect MT or Spinel wire mode and query ZeroStack runtime state."""
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            znp_res = await self._ping_with_autobaud_retry(transport, timeout=effective_timeout)
        except ProbeError as err:
            if not isinstance(err.__cause__, TimeoutError):
                raise
            await transport.clear_rx()
            return await self.query_spinel(transport, timeout=effective_timeout)

        return await self._query_mt_after_ping(transport, znp_res, timeout=effective_timeout)

    async def probe(self, transport: ByteTransport) -> AppInfo | None:
        """Probe ``transport`` for a ZeroStack runtime; returns ``None`` on timeout."""
        try:
            info = await self.query(transport)
        except ProbeError:
            return None
        metadata: dict[str, str] = {
            "wire_protocol": info.wire_protocol,
            "active_runtime": _mode_label(info.header.active),
            "compiled_runtimes": str(int(info.compiled_runtimes)),
            "epoch": str(info.header.epoch),
        }
        if info.model_name is not None:
            metadata["model"] = info.model_name
        return AppInfo(
            protocol=self.name,
            target_hint=info.model_name,
            metadata=metadata,
        )

    async def enter_bootloader(self, transport: ByteTransport) -> int | None:
        del transport
        raise BootloaderEntryError(
            "ZeroStack does not support software bootloader entry; use a hardware reset strategy"
        )
