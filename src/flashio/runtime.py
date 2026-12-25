# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Async ZeroStack runtime query and mode-switching session."""

from __future__ import annotations

from collections.abc import Buffer, Sequence
from dataclasses import dataclass
from typing import SupportsInt

from wirespec.backup import (
    BackupWireError,
    CoordinatorBackup,
    decode_backup_export_srsp,
    decode_backup_records,
    encode_backup_export_req,
    records_to_backup,
)
from wirespec.mt import MtError, MtStatus, MtSubsystem, MtSysCommand, MtType, mt_cmd0
from wirespec.runtime import (
    RuntimeHeader,
    RuntimeMode,
    RuntimeWireError,
    decode_mt_runtime_select_srsp,
    decode_spinel_runtime_header,
    encode_mt_runtime_select,
    encode_spinel_runtime_select,
    parse_runtime_mode,
)
from wirespec.spinel import SpinelError, SpinelProperty

from flashio._validation import require_positive_float, require_positive_int
from flashio.errors import ProbeError
from flashio.events import AppInfo
from flashio.probes._sweep import probe_with_sweep
from flashio.probes.base import ProbeRegistry
from flashio.probes.spinel import SpinelProbe, spinel_request
from flashio.probes.zerostack import ZeroStackProbe, ZeroStackRuntimeInfo
from flashio.probes.znp import ZnpProbe, mt_sreq
from flashio.transport.base import ByteTransport

__all__ = [
    "DEFAULT_MAX_BACKUP_BYTES",
    "DEFAULT_MAX_BACKUP_CHUNKS",
    "RuntimeSession",
    "RuntimeSwitchResult",
]

_DEFAULT_TIMEOUT = 1.0
DEFAULT_MAX_BACKUP_CHUNKS = 256
DEFAULT_MAX_BACKUP_BYTES = 256 * 1024


@dataclass(frozen=True)
class RuntimeSwitchResult:
    """Outcome of a ZeroStack runtime mode switch."""

    previous: ZeroStackRuntimeInfo
    target_mode: RuntimeMode
    header: RuntimeHeader


class RuntimeSession:
    """Async orchestrator for probing and switching ZeroStack runtimes over MT or Spinel."""

    def __init__(
        self,
        transport: ByteTransport,
        *,
        probes: ProbeRegistry | None = None,
        zerostack: ZeroStackProbe | None = None,
        znp: ZnpProbe | None = None,
        spinel: SpinelProbe | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> None:
        self.transport = transport
        self.probes = ProbeRegistry.with_defaults() if probes is None else probes
        self.timeout = require_positive_float(timeout, "timeout")
        self.zerostack = (
            ZeroStackProbe(znp=znp, spinel=spinel, timeout=self.timeout) if zerostack is None else zerostack
        )

    async def probe(
        self,
        *,
        probe_names: Sequence[str] | None = None,
        timeout: float | None = None,
    ) -> AppInfo | None:
        """Probe the running application using registered :class:`~flashio.probes.base.AppProbe`s."""
        matched = await probe_with_sweep(
            self.transport,
            self.probes,
            probe_names=probe_names,
            timeout=timeout,
        )
        return None if matched is None else matched[1]

    async def query(self, *, timeout: float | None = None) -> ZeroStackRuntimeInfo:
        """Detect active wire mode (MT or Spinel) and query ZeroStack runtime state and caps."""
        effective_timeout = self.timeout if timeout is None else timeout
        return await self.zerostack.query(self.transport, timeout=effective_timeout)

    async def select_runtime(
        self,
        target: RuntimeMode | str | SupportsInt,
        *,
        reset: bool = True,
        sku: Buffer | str = b"",
        timeout: float | None = None,
    ) -> RuntimeSwitchResult:
        """Switch a ZeroStack device between ``ZNP``, ``OT_RCP``, and ``ZR`` over MT or Spinel."""
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            mode = parse_runtime_mode(target)
        except RuntimeWireError as err:
            raise ProbeError(str(err)) from err

        previous = await self.query(timeout=effective_timeout)

        if previous.wire_protocol == "mt":
            try:
                req = encode_mt_runtime_select(mode, reset=reset, sku=sku)
            except (MtError, RuntimeWireError) as err:
                raise ProbeError(f"Failed to encode MT runtime select: {err}") from err

            frame = await mt_sreq(
                self.transport,
                req,
                expected_cmd0=mt_cmd0(MtType.SRSP, MtSubsystem.SYS),
                expected_cmd1=int(MtSysCommand.RUNTIME_SELECT),
                timeout=effective_timeout,
            )
            try:
                resp = decode_mt_runtime_select_srsp(frame)
            except (MtError, RuntimeWireError) as err:
                raise ProbeError(f"Invalid MT runtime select SRSP: {err}") from err
            if resp.status != int(MtStatus.SUCCESS):
                raise ProbeError(f"MT SYS_RUNTIME_SELECT rejected with status 0x{resp.status:02X}")
            return RuntimeSwitchResult(previous=previous, target_mode=mode, header=resp.header)

        if not reset:
            raise ProbeError("Spinel runtime selection always resets the target; reset=False is only supported over MT")

        try:
            req = encode_spinel_runtime_select(mode, sku=sku, tid=4)
        except (SpinelError, RuntimeWireError) as err:
            raise ProbeError(f"Failed to encode Spinel runtime select: {err}") from err

        sp_frame = await spinel_request(
            self.transport,
            req,
            tid=4,
            expected_prop=int(SpinelProperty.VENDOR_RUNTIME_SELECT),
            timeout=effective_timeout,
        )
        try:
            header = decode_spinel_runtime_header(sp_frame)
        except (SpinelError, RuntimeWireError) as err:
            raise ProbeError(f"Spinel runtime select failed: {err}") from err

        return RuntimeSwitchResult(previous=previous, target_mode=mode, header=header)

    async def select_mode(
        self,
        mode: RuntimeMode | str | SupportsInt,
        *,
        reset: bool = True,
        sku: Buffer | str = b"",
        timeout: float | None = None,
    ) -> RuntimeSwitchResult:
        """Alias for :meth:`select_runtime`."""
        return await self.select_runtime(mode, reset=reset, sku=sku, timeout=timeout)

    async def export_backup(
        self,
        *,
        timeout: float | None = None,
        max_chunks: int = DEFAULT_MAX_BACKUP_CHUNKS,
        max_bytes: int = DEFAULT_MAX_BACKUP_BYTES,
    ) -> CoordinatorBackup:
        """Export a ZeroStack MT coordinator backup via ``SYS_ZS_BACKUP_EXPORT`` (0x21 0x70).

        Streams cursor-paginated chunks while enforcing generation stability, cursor progress,
        chunk-count, and payload-size bounds, then decodes and returns a
        :class:`~wirespec.backup.CoordinatorBackup`.
        """
        effective_timeout = self.timeout if timeout is None else require_positive_float(timeout, "timeout")
        chunk_limit = require_positive_int(max_chunks, "max_chunks")
        byte_limit = require_positive_int(max_bytes, "max_bytes")

        payload = bytearray()
        cursor = 0
        generation: int | None = None
        expected_cmd0 = mt_cmd0(MtType.SRSP, MtSubsystem.SYS)
        expected_cmd1 = int(MtSysCommand.ZS_BACKUP_EXPORT)

        for _ in range(chunk_limit):
            request_generation = 0 if generation is None else generation
            frame = await mt_sreq(
                self.transport,
                encode_backup_export_req(cursor, request_generation),
                expected_cmd0=expected_cmd0,
                expected_cmd1=expected_cmd1,
                timeout=effective_timeout,
            )
            chunk = decode_backup_export_srsp(frame, cursor=cursor)

            if generation is None:
                generation = chunk.generation
            elif chunk.generation != generation:
                raise BackupWireError(
                    f"Coordinator backup generation changed during export: {generation} -> {chunk.generation}"
                )

            if len(payload) + len(chunk.payload) > byte_limit:
                raise BackupWireError(f"Coordinator backup payload exceeded {byte_limit} bytes")
            payload.extend(chunk.payload)

            if chunk.is_done:
                break
            if not chunk.payload or chunk.next_cursor <= cursor:
                raise BackupWireError(f"Coordinator backup cursor did not advance: {cursor} -> {chunk.next_cursor}")
            cursor = chunk.next_cursor
        else:
            raise BackupWireError(f"Coordinator backup exceeded {chunk_limit} chunks")

        records = decode_backup_records(payload)
        return records_to_backup(records)
