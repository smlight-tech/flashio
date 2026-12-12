# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Silicon Labs ASHv2 / EZSP application probe and bootloader entry."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Buffer
from dataclasses import dataclass
from typing import Literal

from wirespec.ash import (
    ASH_VERSION,
    AshDeframer,
    AshFrameType,
    AshResetCode,
    encode_ack,
    encode_data,
    encode_rst,
)
from wirespec.ezsp import (
    EZSP_FC_CALLBACK_TYPE_MASK,
    EZSP_SL_STATUS_PROTOCOL_VERSION,
    EzspBootloaderMode,
    EzspCommandId,
    EzspError,
    EzspFrame,
    EzspMfgTokenId,
    EzspNv3KeyId,
    EzspStatus,
    EzspVersionInfo,
    decode_ezsp_frame,
    decode_get_eui64_response,
    decode_get_mfg_token_response,
    decode_get_token_data_response,
    decode_launch_standalone_bootloader_response,
    decode_set_mfg_token_response,
    decode_set_token_data_response,
    decode_version_response,
    encode_get_eui64,
    encode_get_mfg_token,
    encode_get_token_data,
    encode_launch_standalone_bootloader,
    encode_set_mfg_token,
    encode_set_token_data,
    encode_version,
)

from flashio._validation import require_positive_float
from flashio.errors import BootloaderEntryError, FlashWriteError, ProbeError, TransportError
from flashio.events import AppInfo
from flashio.transport.base import ByteTransport, SerialControl

__all__ = [
    "EzspProbe",
    "EzspProbeResult",
    "write_eui64",
]

_DEFAULT_TIMEOUT = 3.0
_DEFAULT_DESIRED_VERSION = 4
_EZSP_EXTENDED_MIN_VERSION = 8
_GECKO_BOOTLOADER_BAUDRATE = 115200
_MAX_RAW_RX_BYTES = 8192


@dataclass(frozen=True)
class EzspProbeResult:
    """Decoded result of an ASHv2 / EZSP ``version`` (+ optional ``getEui64``) probe."""

    protocol_version: int
    stack_type: int
    stack_version: int
    eui64: bytes | None = None
    ash_version: int = ASH_VERSION
    reset_code: int = 0


def _validate_timeout(timeout: float) -> float:
    return require_positive_float(timeout, "timeout")


_LOGGER = logging.getLogger("flashio.probes.ezsp")


def _format_ash_code(code: int) -> str:
    try:
        return f"{AshResetCode(code).name} (0x{code:02X})"
    except ValueError:
        return f"0x{code:02X}"


def _format_ezsp_status(status: int) -> str:
    try:
        return f"{EzspStatus(status).name} (0x{status:02X})"
    except ValueError:
        return f"0x{status:02X}"


def _format_status(status: int, *, protocol_version: int) -> str:
    if protocol_version >= EZSP_SL_STATUS_PROTOCOL_VERSION:
        return f"0x{status:08X}"
    return _format_ezsp_status(status)


class _AshSession:
    """Minimal ASHv2 host session over a :class:`ByteTransport` for probing and bootloader entry."""

    def __init__(self, transport: ByteTransport) -> None:
        self._transport = transport
        self._deframer = AshDeframer()
        self._tx_frm_num = 0
        self._rx_ack_num = 0
        self._ezsp_seq = 0

    def next_seq(self) -> int:
        seq = self._ezsp_seq
        self._ezsp_seq = (self._ezsp_seq + 1) & 0xFF
        return seq

    async def reset(self, *, timeout: float) -> tuple[int, int]:
        """Send ASH ``RST`` and wait for ``RSTACK``, returning ``(ash_version, reset_code)``."""
        self._deframer.reset()
        await self._transport.clear_rx()
        await self._transport.write(encode_rst())
        await self._transport.drain()

        first_rstack: tuple[int, int] | None = None
        last_error: tuple[int, int] | None = None
        retried_after_error = False
        try:
            async with asyncio.timeout(timeout):
                while True:
                    read_timeout = min(0.25, timeout) if first_rstack is not None else timeout
                    try:
                        chunk = await self._transport.read(256, timeout=read_timeout)
                    except TimeoutError:
                        if first_rstack is not None:
                            self._tx_frm_num = 0
                            self._rx_ack_num = 0
                            self._ezsp_seq = 0
                            return first_rstack
                        raise
                    if not chunk:
                        raise TransportError("Unexpected EOF while waiting for ASH RSTACK")
                    for frame in self._deframer.feed(chunk):
                        if frame.frame_type == AshFrameType.ERROR:
                            # UG101 §4.3 / §5.1: an ERROR frame before RSTACK can arrive from
                            # a prior FAILED state; re-issue RST once and keep waiting for RSTACK.
                            last_error = (frame.data[0], frame.data[1])
                            if not retried_after_error:
                                retried_after_error = True
                                await self._transport.write(encode_rst())
                                await self._transport.drain()
                            continue
                        if frame.frame_type == AshFrameType.RSTACK:
                            ash_version, reset_code = frame.data[0], frame.data[1]
                            if ash_version != ASH_VERSION:
                                raise ProbeError(
                                    f"Unsupported ASH version {ash_version} in RSTACK (expected {ASH_VERSION})"
                                )
                            if reset_code == int(AshResetCode.SOFTWARE) or first_rstack is not None:
                                self._tx_frm_num = 0
                                self._rx_ack_num = 0
                                self._ezsp_seq = 0
                                return ash_version, reset_code
                            # A non-SOFTWARE RSTACK (e.g. EXTERNAL/POWER_ON) can be a stale
                            # cold-boot frame buffered before our RST took effect; drain briefly
                            # for the SOFTWARE RSTACK triggered by our RST.
                            first_rstack = (ash_version, reset_code)
        except TimeoutError as err:
            if first_rstack is not None:
                self._tx_frm_num = 0
                self._rx_ack_num = 0
                self._ezsp_seq = 0
                return first_rstack
            if last_error is not None:
                err_ver, err_code = last_error
                raise ProbeError(
                    f"ASH ERROR frame received during reset (version={err_ver}, code={_format_ash_code(err_code)})"
                ) from err
            dropped = self._deframer.dropped_frames
            detail = f" (dropped {dropped} malformed ASH frames)" if dropped else ""
            raise ProbeError(f"Timed out waiting for ASH RSTACK{detail}") from err

    async def send_ezsp(
        self,
        ezsp_payload: bytes,
        *,
        expected_cmd: EzspCommandId,
        expected_seq: int,
        extended: bool,
        timeout: float,
        allow_ack_only_reboot: bool = False,
    ) -> EzspFrame | None:
        """Send an EZSP command wrapped in ASH ``DATA`` and await its matching response.

        When ``allow_ack_only_reboot`` is ``True`` (used for ``launchStandaloneBootloader``),
        returns ``None`` if the NCP acknowledges the ASH ``DATA`` frame and then immediately
        reboots (EOF or timeout) without sending an EZSP response frame.
        """
        frm_num = self._tx_frm_num
        expected_ack_num = (frm_num + 1) & 0x07
        self._tx_frm_num = expected_ack_num

        wire_frame = encode_data(ezsp_payload, frm_num=frm_num, ack_num=self._rx_ack_num)
        await self._transport.write(wire_frame)
        await self._transport.drain()

        got_ack = False
        resynced_rstack = False
        nak_retries = 0
        raw_rx = bytearray()
        try:
            async with asyncio.timeout(timeout):
                while True:
                    chunk = await self._transport.read(256)
                    if not chunk:
                        if allow_ack_only_reboot and got_ack:
                            return None
                        raise TransportError(
                            f"Unexpected EOF while waiting for EZSP response 0x{int(expected_cmd):04X}"
                        )
                    if allow_ack_only_reboot:
                        raw_rx.extend(chunk)
                        if len(raw_rx) > _MAX_RAW_RX_BYTES:
                            del raw_rx[:-_MAX_RAW_RX_BYTES]
                        if b"Gecko Bootloader" in raw_rx or b"BL >" in raw_rx:
                            return None
                    for frame in self._deframer.feed(chunk):
                        if frame.frame_type == AshFrameType.ERROR:
                            err_ver, err_code = frame.data[0], frame.data[1]
                            raise ProbeError(
                                f"ASH ERROR frame received (version={err_ver}, code={_format_ash_code(err_code)})"
                            )
                        if frame.frame_type == AshFrameType.RSTACK:
                            if frm_num == 0 and not resynced_rstack and frame.data[0] == ASH_VERSION:
                                # A late RSTACK from our RST arrived right after an unsolicited
                                # boot RSTACK; re-sync ASH counters and retransmit the first frame once.
                                resynced_rstack = True
                                self._rx_ack_num = 0
                                self._tx_frm_num = 1
                                expected_ack_num = 1
                                wire_frame = encode_data(ezsp_payload, frm_num=0, ack_num=0)
                                await self._transport.write(wire_frame)
                                await self._transport.drain()
                                continue
                            raise ProbeError(
                                f"Unexpected ASH RSTACK during EZSP exchange (code={_format_ash_code(frame.data[1])})"
                            )
                        if frame.frame_type == AshFrameType.NAK:
                            if frame.ack_num == frm_num and nak_retries < 3:
                                nak_retries += 1
                                _LOGGER.debug(
                                    "ASH NAK (ack_num=%d); retransmitting (attempt %d/3)", frame.ack_num, nak_retries
                                )
                                re_wire = encode_data(
                                    ezsp_payload,
                                    frm_num=frm_num,
                                    ack_num=self._rx_ack_num,
                                    re_tx=True,
                                )
                                await self._transport.write(re_wire)
                                await self._transport.drain()
                                continue
                            raise ProbeError(f"ASH NAK received (ack_num={frame.ack_num})")
                        if frame.frame_type == AshFrameType.ACK:
                            if frame.ack_num == expected_ack_num:
                                got_ack = True
                            continue
                        if frame.frame_type != AshFrameType.DATA:
                            continue

                        if frame.frm_num is None:
                            raise ProbeError("ASH DATA frame missing frm_num")
                        if frame.ack_num == expected_ack_num:
                            got_ack = True

                        self._rx_ack_num = (frame.frm_num + 1) & 0x07
                        await self._transport.write(encode_ack(self._rx_ack_num))
                        await self._transport.drain()

                        try:
                            ezsp_frame = decode_ezsp_frame(frame.data, extended=extended)
                        except EzspError as err:
                            raise ProbeError(f"Malformed EZSP frame: {err}") from err

                        if not ezsp_frame.is_response:
                            continue
                        if (ezsp_frame.frame_control_lo & EZSP_FC_CALLBACK_TYPE_MASK) != 0:
                            continue
                        if ezsp_frame.seq != expected_seq:
                            continue
                        if ezsp_frame.frame_id in (int(expected_cmd), int(EzspCommandId.INVALID_COMMAND)):
                            return ezsp_frame
                        raise ProbeError(
                            f"Unexpected EZSP response frame_id 0x{ezsp_frame.frame_id:04X} "
                            f"(expected 0x{int(expected_cmd):04X})"
                        )
        except TimeoutError as err:
            if allow_ack_only_reboot and got_ack:
                return None
            dropped = self._deframer.dropped_frames
            detail = f" (dropped {dropped} malformed ASH frames)" if dropped else ""
            raise ProbeError(f"Timed out waiting for EZSP response 0x{int(expected_cmd):04X}{detail}") from err

    async def negotiate_version(
        self,
        *,
        desired_version: int,
        timeout: float,
    ) -> tuple[EzspVersionInfo, bool]:
        """Run EZSP ``version`` negotiation (legacy 3-byte header, then v8+ extended confirmation)."""
        seq0 = self.next_seq()
        rsp0 = await self.send_ezsp(
            encode_version(desired_version, seq=seq0, extended=False),
            expected_cmd=EzspCommandId.VERSION,
            expected_seq=seq0,
            extended=False,
            timeout=timeout,
        )
        if rsp0 is None:
            raise ProbeError("Missing EZSP version response")
        if rsp0.frame_id == int(EzspCommandId.INVALID_COMMAND):
            raise ProbeError("EZSP version command rejected with INVALID_COMMAND")
        try:
            ver = decode_version_response(rsp0)
        except EzspError as err:
            raise ProbeError(f"Invalid EZSP version response: {err}") from err

        if ver.protocol_version < _EZSP_EXTENDED_MIN_VERSION:
            return ver, False

        seq1 = self.next_seq()
        rsp1 = await self.send_ezsp(
            encode_version(ver.protocol_version, seq=seq1, extended=True),
            expected_cmd=EzspCommandId.VERSION,
            expected_seq=seq1,
            extended=True,
            timeout=timeout,
        )
        if rsp1 is None:
            raise ProbeError("Missing extended EZSP version response")
        if rsp1.frame_id == int(EzspCommandId.INVALID_COMMAND):
            raise ProbeError("Extended EZSP version command rejected with INVALID_COMMAND")
        try:
            confirmed = decode_version_response(rsp1)
        except EzspError as err:
            raise ProbeError(f"Invalid extended EZSP version response: {err}") from err
        return confirmed, True


class EzspProbe:
    """Silicon Labs ASHv2 / EZSP application probe operating over any :class:`ByteTransport`."""

    name: str = "ezsp"
    default_baudrates: tuple[int, ...] = (115200, 460800)

    def __init__(
        self,
        *,
        timeout: float = _DEFAULT_TIMEOUT,
        desired_version: int = _DEFAULT_DESIRED_VERSION,
    ) -> None:
        self.timeout = _validate_timeout(timeout)
        if isinstance(desired_version, bool) or not 4 <= desired_version <= 0xFF:
            raise ValueError(f"desired_version must be an integer in 4..255, got {desired_version!r}")
        self.desired_version = desired_version

    async def query(
        self,
        transport: ByteTransport,
        *,
        timeout: float | None = None,
    ) -> EzspProbeResult:
        """Run ASH ``RST`` -> ``RSTACK`` -> EZSP ``version`` (+ optional ``getEui64``) handshake."""
        effective_timeout = self.timeout if timeout is None else _validate_timeout(timeout)
        session = _AshSession(transport)
        ash_version, reset_code = await session.reset(timeout=effective_timeout)
        ver, extended = await session.negotiate_version(
            desired_version=self.desired_version,
            timeout=effective_timeout,
        )

        eui64: bytes | None = None
        seq = session.next_seq()
        eui_rsp = await session.send_ezsp(
            encode_get_eui64(seq=seq, extended=extended),
            expected_cmd=EzspCommandId.GET_EUI64,
            expected_seq=seq,
            extended=extended,
            timeout=effective_timeout,
        )

        if eui_rsp is not None and eui_rsp.frame_id == int(EzspCommandId.GET_EUI64):
            try:
                eui64 = decode_get_eui64_response(eui_rsp)
            except EzspError:
                eui64 = None

        return EzspProbeResult(
            protocol_version=ver.protocol_version,
            stack_type=ver.stack_type,
            stack_version=ver.stack_version,
            eui64=eui64,
            ash_version=ash_version,
            reset_code=reset_code,
        )

    async def probe(self, transport: ByteTransport) -> AppInfo | None:
        """Probe ``transport`` for an ASHv2 / EZSP NCP; returns ``None`` on probe failure."""
        try:
            res = await self.query(transport)
        except ProbeError:
            return None

        metadata: dict[str, str] = {
            "protocol_version": str(res.protocol_version),
            "stack_type": f"0x{res.stack_type:02X}",
            "stack_version": f"0x{res.stack_version:04X}",
            "ash_version": str(res.ash_version),
            "reset_code": f"0x{res.reset_code:02X}",
        }
        if res.eui64 is not None:
            metadata["eui64"] = res.eui64.hex()

        return AppInfo(
            protocol=self.name,
            version=f"v{res.protocol_version} (stack 0x{res.stack_version:04X})",
            bootloader_backend="gecko",
            metadata=metadata,
        )

    async def enter_bootloader(
        self,
        transport: ByteTransport,
        *,
        timeout: float | None = None,
    ) -> int | None:
        """Command the running EZSP NCP into Gecko Standalone Bootloader recovery mode."""
        effective_timeout = self.timeout if timeout is None else _validate_timeout(timeout)
        session = _AshSession(transport)
        try:
            await session.reset(timeout=effective_timeout)
            ver, extended = await session.negotiate_version(
                desired_version=self.desired_version,
                timeout=effective_timeout,
            )
            seq = session.next_seq()
            rsp = await session.send_ezsp(
                encode_launch_standalone_bootloader(
                    EzspBootloaderMode.STANDALONE_BOOTLOADER_RECOVERY_MODE,
                    seq=seq,
                    extended=extended,
                ),
                expected_cmd=EzspCommandId.LAUNCH_STANDALONE_BOOTLOADER,
                expected_seq=seq,
                extended=extended,
                timeout=min(1.0, effective_timeout),
                allow_ack_only_reboot=True,
            )
        except (ProbeError, TransportError, OSError) as err:
            raise BootloaderEntryError(f"EZSP bootloader entry failed: {err}") from err

        if rsp is None:
            return _GECKO_BOOTLOADER_BAUDRATE

        if rsp.frame_id == int(EzspCommandId.INVALID_COMMAND):
            raise BootloaderEntryError("EZSP launchStandaloneBootloader rejected with INVALID_COMMAND")

        try:
            status = decode_launch_standalone_bootloader_response(
                rsp,
                protocol_version=ver.protocol_version,
            )
        except EzspError as err:
            raise BootloaderEntryError(f"Invalid EZSP launchStandaloneBootloader response: {err}") from err

        if status != int(EzspStatus.SUCCESS):
            status_desc = _format_status(status, protocol_version=ver.protocol_version)
            raise BootloaderEntryError(f"EZSP launchStandaloneBootloader failed with status {status_desc}")

        return _GECKO_BOOTLOADER_BAUDRATE

    async def write_eui64(
        self,
        transport: ByteTransport,
        eui64: Buffer,
        *,
        force: bool = False,
        timeout: float | None = None,
    ) -> Literal["unchanged", "nv3", "mfg"]:
        """Write an 8-byte IEEE EUI-64 to an EZSP NCP via NV3 token or ``MFG_CUSTOM_EUI_64``."""
        raw = bytes(memoryview(eui64).cast("B"))
        if len(raw) != 8:
            raise ValueError(f"eui64 must be exactly 8 bytes, got {len(raw)}")
        effective_timeout = self.timeout if timeout is None else _validate_timeout(timeout)

        try:
            if isinstance(transport, SerialControl) and transport.baudrate != 115200:
                await transport.set_baudrate(115200)

            session = _AshSession(transport)
            await session.reset(timeout=effective_timeout)
            ver, extended = await session.negotiate_version(
                desired_version=self.desired_version,
                timeout=effective_timeout,
            )

            seq = session.next_seq()
            eui_rsp = await session.send_ezsp(
                encode_get_eui64(seq=seq, extended=extended),
                expected_cmd=EzspCommandId.GET_EUI64,
                expected_seq=seq,
                extended=extended,
                timeout=effective_timeout,
            )
            if eui_rsp is not None and eui_rsp.frame_id == int(EzspCommandId.GET_EUI64):
                current_eui64 = decode_get_eui64_response(eui_rsp)
                if current_eui64 == raw:
                    return "unchanged"

            nv3_key: EzspNv3KeyId | None = None
            if extended:
                for candidate in (
                    EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64,
                    EzspNv3KeyId.NVM3KEY_STACK_RESTORED_EUI64,
                ):
                    seq = session.next_seq()
                    tok_rsp = await session.send_ezsp(
                        encode_get_token_data(candidate, 0, seq=seq, extended=extended),
                        expected_cmd=EzspCommandId.GET_TOKEN_DATA,
                        expected_seq=seq,
                        extended=extended,
                        timeout=effective_timeout,
                    )
                    if tok_rsp is None or tok_rsp.frame_id == int(EzspCommandId.INVALID_COMMAND):
                        nv3_key = None
                        break
                    tok_status, _ = decode_get_token_data_response(
                        tok_rsp,
                        protocol_version=ver.protocol_version,
                    )
                    if tok_status == 0:
                        nv3_key = candidate
                        break

            if nv3_key is not None:
                seq = session.next_seq()
                set_tok_rsp = await session.send_ezsp(
                    encode_set_token_data(nv3_key, 0, raw, seq=seq, extended=extended),
                    expected_cmd=EzspCommandId.SET_TOKEN_DATA,
                    expected_seq=seq,
                    extended=extended,
                    timeout=effective_timeout,
                )
                if set_tok_rsp is None:
                    raise FlashWriteError("Missing EZSP setTokenData response")
                if set_tok_rsp.frame_id == int(EzspCommandId.INVALID_COMMAND):
                    raise FlashWriteError("EZSP setTokenData rejected with INVALID_COMMAND")
                set_status = decode_set_token_data_response(
                    set_tok_rsp,
                    protocol_version=ver.protocol_version,
                )
                if set_status != 0:
                    status_desc = _format_status(set_status, protocol_version=ver.protocol_version)
                    raise FlashWriteError(f"EZSP setTokenData failed with status {status_desc}")
                return "nv3"

            seq = session.next_seq()
            mfg_rsp = await session.send_ezsp(
                encode_get_mfg_token(EzspMfgTokenId.MFG_CUSTOM_EUI_64, seq=seq, extended=extended),
                expected_cmd=EzspCommandId.GET_MFG_TOKEN,
                expected_seq=seq,
                extended=extended,
                timeout=effective_timeout,
            )
            if mfg_rsp is None or mfg_rsp.frame_id == int(EzspCommandId.INVALID_COMMAND):
                raise FlashWriteError("Firmware does not support NV3 or MFG_CUSTOM_EUI_64 token")
            mfg_data = decode_get_mfg_token_response(mfg_rsp)
            if len(mfg_data) != 8:
                raise FlashWriteError("Firmware does not support NV3 or MFG_CUSTOM_EUI_64 token")
            if mfg_data != b"\xff" * 8 and not force:
                raise FlashWriteError(
                    f"MFG_CUSTOM_EUI_64 is already programmed ({mfg_data.hex()}); pass force=True to override"
                )

            seq = session.next_seq()
            set_mfg_rsp = await session.send_ezsp(
                encode_set_mfg_token(EzspMfgTokenId.MFG_CUSTOM_EUI_64, raw, seq=seq, extended=extended),
                expected_cmd=EzspCommandId.SET_MFG_TOKEN,
                expected_seq=seq,
                extended=extended,
                timeout=effective_timeout,
            )
            if set_mfg_rsp is None:
                raise FlashWriteError("Missing EZSP setMfgToken response")
            if set_mfg_rsp.frame_id == int(EzspCommandId.INVALID_COMMAND):
                raise FlashWriteError("EZSP setMfgToken rejected with INVALID_COMMAND")
            mfg_status = decode_set_mfg_token_response(
                set_mfg_rsp,
                protocol_version=ver.protocol_version,
            )
            if mfg_status != 0:
                status_desc = _format_status(mfg_status, protocol_version=ver.protocol_version)
                raise FlashWriteError(f"EZSP setMfgToken failed with status {status_desc}")
            return "mfg"
        except (ProbeError, EzspError, TransportError, OSError) as err:
            raise FlashWriteError(f"EZSP EUI64 write failed: {err}") from err


async def write_eui64(
    transport: ByteTransport,
    eui64: Buffer,
    *,
    force: bool = False,
    timeout: float = 1.5,
    desired_version: int = 13,
) -> Literal["unchanged", "nv3", "mfg"]:
    """Write an 8-byte IEEE EUI-64 to an EZSP NCP over ``transport``."""
    return await EzspProbe(timeout=timeout, desired_version=desired_version).write_eui64(
        transport,
        eui64,
        force=force,
    )
