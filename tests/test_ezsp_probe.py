# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Deterministic unit tests for EzspProbe over MemoryTransport."""

from __future__ import annotations

import struct

import pytest
from conftest import FailingMemoryTransport
from wirespec.ash import (
    ASH_FLAG,
    ASH_VERSION,
    AshDeframer,
    AshFrameType,
    AshResetCode,
    encode_ack,
    encode_data,
    encode_error,
    encode_nak,
    encode_rst,
    encode_rstack,
)
from wirespec.ezsp import (
    EZSP_FC_HI_FORMAT_V1,
    EZSP_FC_RESPONSE,
    EzspBootloaderMode,
    EzspCommandId,
    EzspMfgTokenId,
    EzspNv3KeyId,
    EzspStatus,
    decode_ezsp_frame,
)

from flashio.errors import BootloaderEntryError, FlashWriteError, ProbeError
from flashio.probes import write_eui64 as probes_write_eui64
from flashio.probes.base import AppProbe
from flashio.probes.ezsp import EzspProbe, EzspProbeResult, write_eui64
from flashio.transport.memory import MemoryTransport


def _ezsp_response(
    frame_id: int,
    payload: bytes,
    *,
    seq: int,
    extended: bool,
    fc_lo: int = EZSP_FC_RESPONSE,
) -> bytes:
    if extended:
        header = bytes((seq, fc_lo, EZSP_FC_HI_FORMAT_V1, frame_id & 0xFF, (frame_id >> 8) & 0xFF))
    else:
        header = bytes((seq, fc_lo, frame_id & 0xFF))
    return header + payload


class _FakeEzspNcp:
    """In-memory ASHv2 / EZSP NCP responder for deterministic testing."""

    def __init__(
        self,
        *,
        protocol_version: int = 13,
        stack_type: int = 0x02,
        stack_version: int = 0x7410,
        eui64: bytes = b"\x01\x02\x03\x04\x05\x06\x07\x08",
        reset_code: int = AshResetCode.SOFTWARE,
        reject_eui64: bool = False,
        bootloader_status: int = EzspStatus.SUCCESS,
        bootloader_status_len: int | None = None,
        bootloader_ack_only: bool = False,
        bootloader_silent: bool = False,
        bootloader_invalid_cmd: bool = False,
        interleave_ack_and_callback: bool = False,
        nv3_tokens: dict[int, bytes] | None = None,
        nv3_invalid_cmd: bool = False,
        set_token_data_status: int = EzspStatus.SUCCESS,
        set_token_data_invalid_cmd: bool = False,
        mfg_tokens: dict[int, bytes] | None = None,
        mfg_invalid_cmd: bool = False,
        set_mfg_token_status: int = EzspStatus.SUCCESS,
        set_mfg_token_invalid_cmd: bool = False,
    ) -> None:
        self.protocol_version = protocol_version
        self.stack_type = stack_type
        self.stack_version = stack_version
        self.eui64 = eui64
        self.reset_code = reset_code
        self.reject_eui64 = reject_eui64
        self.bootloader_status = bootloader_status
        self.bootloader_status_len = bootloader_status_len
        self.bootloader_ack_only = bootloader_ack_only
        self.bootloader_silent = bootloader_silent
        self.bootloader_invalid_cmd = bootloader_invalid_cmd
        self.interleave_ack_and_callback = interleave_ack_and_callback
        self.nv3_tokens: dict[int, bytes] = dict(nv3_tokens) if nv3_tokens is not None else {}
        self.nv3_invalid_cmd = nv3_invalid_cmd
        self.set_token_data_status = set_token_data_status
        self.set_token_data_invalid_cmd = set_token_data_invalid_cmd
        self.mfg_tokens: dict[int, bytes] = dict(mfg_tokens) if mfg_tokens is not None else {}
        self.mfg_invalid_cmd = mfg_invalid_cmd
        self.set_mfg_token_status = set_mfg_token_status
        self.set_mfg_token_invalid_cmd = set_mfg_token_invalid_cmd

        self._deframer = AshDeframer()
        self._ncp_frm_num = 0
        self._ncp_ack_num = 0
        self._extended_active = False

        self.reset_count = 0
        self.version_requests: list[tuple[int, bool, int]] = []
        self.received_acks: list[int] = []
        self.bootloader_modes: list[int] = []
        self.get_token_data_calls: list[tuple[int, int]] = []
        self.set_token_data_calls: list[tuple[int, int, bytes]] = []
        self.get_mfg_token_calls: list[int] = []
        self.set_mfg_token_calls: list[tuple[int, bytes]] = []
        self.raw_ezsp_commands: list[bytes] = []

    def _pack_status(self, status: int) -> bytes:
        if self.protocol_version >= 14:
            return struct.pack("<I", status)
        return bytes((status,))

    def _emit_data(self, ezsp_payload: bytes) -> bytes:
        wire = encode_data(ezsp_payload, frm_num=self._ncp_frm_num, ack_num=self._ncp_ack_num)
        self._ncp_frm_num = (self._ncp_frm_num + 1) & 0x07
        return wire

    def feed(self, tx: bytes) -> bytes | None:
        out = bytearray()
        for frame in self._deframer.feed(tx):
            if frame.frame_type == AshFrameType.RST:
                self.reset_count += 1
                self._ncp_frm_num = 0
                self._ncp_ack_num = 0
                self._extended_active = False
                out.extend(encode_rstack(ASH_VERSION, self.reset_code))
                continue

            if frame.frame_type == AshFrameType.ACK:
                assert frame.ack_num is not None
                self.received_acks.append(frame.ack_num)
                continue

            if frame.frame_type != AshFrameType.DATA:
                continue

            assert frame.frm_num is not None
            self._ncp_ack_num = (frame.frm_num + 1) & 0x07

            self.raw_ezsp_commands.append(frame.data)
            ezsp = decode_ezsp_frame(frame.data, extended=self._extended_active)
            if self.interleave_ack_and_callback:
                out.extend(encode_ack(self._ncp_ack_num))
                # Async callback frame (callback_type = 0x08 in fc_lo) that host must skip
                cb_payload = _ezsp_response(
                    0x0019,
                    b"\x00",
                    seq=0xFE,
                    extended=self._extended_active,
                    fc_lo=EZSP_FC_RESPONSE | 0x08,
                )
                out.extend(self._emit_data(cb_payload))

            if ezsp.frame_id == int(EzspCommandId.VERSION):
                desired = ezsp.payload[0]
                self.version_requests.append((desired, self._extended_active, ezsp.seq))
                rsp_payload = struct.pack("<BBH", self.protocol_version, self.stack_type, self.stack_version)
                rsp = _ezsp_response(
                    EzspCommandId.VERSION,
                    rsp_payload,
                    seq=ezsp.seq,
                    extended=self._extended_active,
                )
                out.extend(self._emit_data(rsp))
                if not self._extended_active and self.protocol_version >= 8:
                    self._extended_active = True
            elif ezsp.frame_id == int(EzspCommandId.GET_EUI64):
                if self.reject_eui64:
                    rsp = _ezsp_response(
                        EzspCommandId.INVALID_COMMAND,
                        bytes((int(EzspStatus.ERROR_INVALID_FRAME_ID),)),
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                else:
                    rsp = _ezsp_response(
                        EzspCommandId.GET_EUI64,
                        self.eui64,
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                out.extend(self._emit_data(rsp))
            elif ezsp.frame_id == int(EzspCommandId.LAUNCH_STANDALONE_BOOTLOADER):
                self.bootloader_modes.append(ezsp.payload[0])
                if self.bootloader_silent:
                    continue
                if self.bootloader_ack_only:
                    out.extend(encode_ack(self._ncp_ack_num))
                elif self.bootloader_invalid_cmd:
                    rsp = _ezsp_response(
                        EzspCommandId.INVALID_COMMAND,
                        bytes((int(EzspStatus.ERROR_INVALID_FRAME_ID),)),
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                    out.extend(self._emit_data(rsp))
                else:
                    out.extend(encode_ack(self._ncp_ack_num))
                    status_len = (
                        (4 if self.protocol_version >= 14 else 1)
                        if self.bootloader_status_len is None
                        else self.bootloader_status_len
                    )
                    status_bytes = (
                        struct.pack("<I", self.bootloader_status)
                        if status_len == 4
                        else bytes((self.bootloader_status,))
                    )
                    rsp = _ezsp_response(
                        EzspCommandId.LAUNCH_STANDALONE_BOOTLOADER,
                        status_bytes,
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                    out.extend(self._emit_data(rsp))
            elif ezsp.frame_id == int(EzspCommandId.GET_TOKEN_DATA):
                token, index = struct.unpack("<II", ezsp.payload)
                self.get_token_data_calls.append((token, index))
                if self.nv3_invalid_cmd:
                    rsp = _ezsp_response(
                        EzspCommandId.INVALID_COMMAND,
                        bytes((int(EzspStatus.ERROR_INVALID_FRAME_ID),)),
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                elif token in self.nv3_tokens:
                    data = self.nv3_tokens[token]
                    rsp_payload = self._pack_status(0) + struct.pack("<I", len(data)) + data
                    rsp = _ezsp_response(
                        EzspCommandId.GET_TOKEN_DATA,
                        rsp_payload,
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                else:
                    not_found = 0x0000_0024 if self.protocol_version >= 14 else 0x01
                    rsp = _ezsp_response(
                        EzspCommandId.GET_TOKEN_DATA,
                        self._pack_status(not_found),
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                out.extend(self._emit_data(rsp))
            elif ezsp.frame_id == int(EzspCommandId.SET_TOKEN_DATA):
                token, index, length = struct.unpack_from("<III", ezsp.payload, 0)
                data = ezsp.payload[12 : 12 + length]
                self.set_token_data_calls.append((token, index, data))
                if self.set_token_data_invalid_cmd:
                    rsp = _ezsp_response(
                        EzspCommandId.INVALID_COMMAND,
                        bytes((int(EzspStatus.ERROR_INVALID_FRAME_ID),)),
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                else:
                    if self.set_token_data_status == 0:
                        self.nv3_tokens[token] = data
                    rsp = _ezsp_response(
                        EzspCommandId.SET_TOKEN_DATA,
                        self._pack_status(self.set_token_data_status),
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                out.extend(self._emit_data(rsp))
            elif ezsp.frame_id == int(EzspCommandId.GET_MFG_TOKEN):
                token_id = ezsp.payload[0]
                self.get_mfg_token_calls.append(token_id)
                if self.mfg_invalid_cmd:
                    rsp = _ezsp_response(
                        EzspCommandId.INVALID_COMMAND,
                        bytes((int(EzspStatus.ERROR_INVALID_FRAME_ID),)),
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                else:
                    data = self.mfg_tokens.get(token_id, b"")
                    rsp = _ezsp_response(
                        EzspCommandId.GET_MFG_TOKEN,
                        bytes((len(data),)) + data,
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                out.extend(self._emit_data(rsp))
            elif ezsp.frame_id == int(EzspCommandId.SET_MFG_TOKEN):
                token_id = ezsp.payload[0]
                length = ezsp.payload[1]
                data = ezsp.payload[2 : 2 + length]
                self.set_mfg_token_calls.append((token_id, data))
                if self.set_mfg_token_invalid_cmd:
                    rsp = _ezsp_response(
                        EzspCommandId.INVALID_COMMAND,
                        bytes((int(EzspStatus.ERROR_INVALID_FRAME_ID),)),
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                else:
                    if self.set_mfg_token_status == 0:
                        self.mfg_tokens[token_id] = data
                    rsp = _ezsp_response(
                        EzspCommandId.SET_MFG_TOKEN,
                        self._pack_status(self.set_mfg_token_status),
                        seq=ezsp.seq,
                        extended=self._extended_active,
                    )
                out.extend(self._emit_data(rsp))

        return bytes(out) if out else None


def test_ezsp_probe_protocol_conformance_and_validation() -> None:
    probe = EzspProbe()
    assert isinstance(probe, AppProbe)
    assert probe.name == "ezsp"
    assert probe.default_baudrates == (115200, 460800)

    for bad_timeout in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="timeout"):
            EzspProbe(timeout=bad_timeout)

    for bad_ver in (0, 3, 256, True):
        with pytest.raises(ValueError, match="desired_version"):
            EzspProbe(desired_version=bad_ver)


async def test_ezsp_v4_legacy_handshake_and_eui64() -> None:
    eui = bytes.fromhex("a1b2c3d4e5f60708")
    ncp = _FakeEzspNcp(
        protocol_version=4,
        stack_type=0x02,
        stack_version=0x5810,
        eui64=eui,
        reset_code=AshResetCode.POWER_ON,
    )
    probe = EzspProbe(timeout=0.5)

    async with MemoryTransport(on_write=ncp.feed) as transport:
        result = await probe.query(transport)

    assert result == EzspProbeResult(
        protocol_version=4,
        stack_type=0x02,
        stack_version=0x5810,
        eui64=eui,
        ash_version=2,
        reset_code=int(AshResetCode.POWER_ON),
    )
    assert ncp.reset_count == 1
    assert ncp.version_requests == [(4, False, 0)]
    assert ncp.received_acks == [1, 2]
    assert transport.tx_history[0] == encode_rst()


async def test_ezsp_v13_extended_handshake_and_probe_app_info() -> None:
    eui = bytes.fromhex("1122334455667788")
    ncp = _FakeEzspNcp(
        protocol_version=13,
        stack_type=0x02,
        stack_version=0x7410,
        eui64=eui,
        interleave_ack_and_callback=True,
    )
    probe = EzspProbe(timeout=0.5)

    async with MemoryTransport(on_write=ncp.feed) as transport:
        result = await probe.query(transport)
        assert result == EzspProbeResult(
            protocol_version=13,
            stack_type=0x02,
            stack_version=0x7410,
            eui64=eui,
            ash_version=2,
            reset_code=int(AshResetCode.SOFTWARE),
        )
        # Initial legacy version(4, seq=0), then extended version(13, seq=1)
        assert ncp.version_requests == [(4, False, 0), (13, True, 1)]

        app = await probe.probe(transport)
        assert app is not None
        assert app.protocol == "ezsp"
        assert app.version == "v13 (stack 0x7410)"
        assert app.bootloader_backend == "gecko"
        assert app.metadata["protocol_version"] == "13"
        assert app.metadata["stack_type"] == "0x02"
        assert app.metadata["stack_version"] == "0x7410"
        assert app.metadata["ash_version"] == "2"
        assert app.metadata["reset_code"] == "0x0B"
        assert app.metadata["eui64"] == eui.hex()


async def test_ezsp_v8_handshake_and_optional_eui64_invalid_command() -> None:
    ncp = _FakeEzspNcp(
        protocol_version=8,
        stack_type=0x02,
        stack_version=0x6700,
        reject_eui64=True,
    )
    probe = EzspProbe(timeout=0.5)

    async with MemoryTransport(on_write=ncp.feed) as transport:
        result = await probe.query(transport)
        assert result.protocol_version == 8
        assert result.stack_version == 0x6700
        assert result.eui64 is None
        assert ncp.version_requests == [(4, False, 0), (8, True, 1)]

        app = await probe.probe(transport)
        assert app is not None
        assert app.version == "v8 (stack 0x6700)"
        assert "eui64" not in app.metadata


async def test_ezsp_enter_bootloader_success_and_ack_only_reboot() -> None:
    # (a) Target returns EZSP launchStandaloneBootloader SUCCESS before rebooting
    ncp_rsp = _FakeEzspNcp(protocol_version=13, bootloader_status=EzspStatus.SUCCESS)
    probe = EzspProbe(timeout=0.1)

    async with MemoryTransport(on_write=ncp_rsp.feed) as transport:
        baud = await probe.enter_bootloader(transport)
        assert baud == 115200
        assert ncp_rsp.bootloader_modes == [int(EzspBootloaderMode.STANDALONE_BOOTLOADER_RECOVERY_MODE)]

    # (b) Target sends ASH ACK and immediately reboots without EZSP response
    ncp_ack_only = _FakeEzspNcp(protocol_version=13, bootloader_ack_only=True)
    async with MemoryTransport(on_write=ncp_ack_only.feed) as transport:
        baud = await probe.enter_bootloader(transport, timeout=0.03)
        assert baud == 115200
        assert ncp_ack_only.bootloader_modes == [int(EzspBootloaderMode.STANDALONE_BOOTLOADER_RECOVERY_MODE)]

    # (c) Target sends ASH ACK and closes transport (EOF) immediately on reboot
    ncp_eof = _FakeEzspNcp(protocol_version=4, bootloader_ack_only=True)
    transport_ref: list[MemoryTransport] = []

    def feed_and_eof(tx: bytes) -> bytes | None:
        reply = ncp_eof.feed(tx)
        if ncp_eof.bootloader_modes:
            if reply:
                transport_ref[0].feed_rx(reply)
            transport_ref[0].feed_eof()
            return None
        return reply

    transport_eof = MemoryTransport(on_write=feed_and_eof)
    transport_ref.append(transport_eof)
    async with transport_eof:
        baud = await probe.enter_bootloader(transport_eof, timeout=0.5)
        assert baud == 115200


async def test_ezsp_enter_bootloader_failures() -> None:
    probe = EzspProbe(timeout=0.05)

    # Non-SUCCESS EZSP status raises BootloaderEntryError
    ncp_fail = _FakeEzspNcp(protocol_version=13, bootloader_status=EzspStatus.ERROR_INVALID_CALL)
    async with MemoryTransport(on_write=ncp_fail.feed) as transport:
        with pytest.raises(BootloaderEntryError, match="ERROR_INVALID_CALL"):
            await probe.enter_bootloader(transport)

    # INVALID_COMMAND raises BootloaderEntryError
    ncp_invalid = _FakeEzspNcp(protocol_version=13, bootloader_invalid_cmd=True)
    async with MemoryTransport(on_write=ncp_invalid.feed) as transport:
        with pytest.raises(BootloaderEntryError, match="INVALID_COMMAND"):
            await probe.enter_bootloader(transport)

    # Silent transport (timeout) raises BootloaderEntryError
    async with MemoryTransport() as silent:
        with pytest.raises(BootloaderEntryError, match="Timed out"):
            await probe.enter_bootloader(silent, timeout=0.02)

    # Unexpected EOF before RSTACK raises BootloaderEntryError
    async with MemoryTransport() as eof_transport:
        eof_transport.feed_eof()
        with pytest.raises(BootloaderEntryError, match="Unexpected EOF"):
            await probe.enter_bootloader(eof_transport)


async def test_ezsp_enter_bootloader_silent_launch_raises() -> None:
    """NCP that answers RST+version but drops launchStandaloneBootloader (no ACK, no reply) must fail."""
    probe = EzspProbe(timeout=0.05)
    ncp_silent_launch = _FakeEzspNcp(protocol_version=13, bootloader_silent=True)
    async with MemoryTransport(on_write=ncp_silent_launch.feed) as transport:
        with pytest.raises(BootloaderEntryError, match="Timed out waiting for EZSP response"):
            await probe.enter_bootloader(transport, timeout=0.03)
    assert ncp_silent_launch.bootloader_modes == [int(EzspBootloaderMode.STANDALONE_BOOTLOADER_RECOVERY_MODE)]


async def test_ezsp_probe_rejects_garbage_bad_crc_ash_error_and_timeout() -> None:
    probe = EzspProbe(timeout=0.03)

    # 1. Non-ASH / garbage bytes
    async with MemoryTransport(on_write=lambda _tx: b"Gecko Bootloader v2.01\r\nBL > ") as garbage:
        with pytest.raises(ProbeError, match="Timed out waiting for ASH RSTACK"):
            await probe.query(garbage)
        assert await probe.probe(garbage) is None

    # 2. Bad ASH CRC
    good_rstack = bytearray(encode_rstack(ASH_VERSION, AshResetCode.SOFTWARE))
    assert good_rstack[-1] == ASH_FLAG
    good_rstack[-2] ^= 0xFF  # corrupt CRC low byte
    bad_crc_bytes = bytes(good_rstack)

    async with MemoryTransport(on_write=lambda _tx: bad_crc_bytes) as bad_crc:
        with pytest.raises(ProbeError, match="dropped 1 malformed ASH frames"):
            await probe.query(bad_crc)
        assert await probe.probe(bad_crc) is None

    # 3. ASH ERROR frame
    err_frame = encode_error(ASH_VERSION, AshResetCode.EXCEEDED_MAX_ACK_TIMEOUT)
    async with MemoryTransport(on_write=lambda _tx: err_frame) as ash_err:
        with pytest.raises(ProbeError, match="ASH ERROR frame"):
            await probe.query(ash_err)
        assert await probe.probe(ash_err) is None

    # 4. Silent timeout
    async with MemoryTransport() as silent:
        with pytest.raises(ProbeError, match="Timed out waiting for ASH RSTACK"):
            await probe.query(silent, timeout=0.02)
        assert await probe.probe(silent) is None

    # 5. Non-EZSP / unexpected command ID response after RSTACK
    def wrong_ezsp_responder(tx: bytes) -> bytes | None:
        deframer = AshDeframer()
        out = bytearray()
        for frame in deframer.feed(tx):
            if frame.frame_type == AshFrameType.RST:
                out.extend(encode_rstack(ASH_VERSION, AshResetCode.SOFTWARE))
            elif frame.frame_type == AshFrameType.DATA:
                assert frame.frm_num is not None
                bad_rsp = _ezsp_response(0x99, b"\x00\x00", seq=0, extended=False)
                out.extend(encode_data(bad_rsp, frm_num=0, ack_num=(frame.frm_num + 1) & 0x07))
        return bytes(out) if out else None

    async with MemoryTransport(on_write=wrong_ezsp_responder) as wrong_cmd:
        with pytest.raises(ProbeError, match="Unexpected EZSP response frame_id 0x0099"):
            await probe.query(wrong_cmd)
        assert await probe.probe(wrong_cmd) is None


async def test_ezsp_enter_bootloader_maps_oserror_to_bootloader_entry_error() -> None:
    probe = EzspProbe(timeout=0.1)
    async with FailingMemoryTransport(BrokenPipeError("peer reset")) as transport:
        with pytest.raises(BootloaderEntryError, match="EZSP bootloader entry failed"):
            await probe.enter_bootloader(transport)


async def test_ezsp_v14_enter_bootloader_sl_status() -> None:
    probe = EzspProbe(timeout=0.1)

    # 4-byte LE sl_status_t (UG100 §13)
    ncp_ok = _FakeEzspNcp(protocol_version=14, bootloader_status=0x00000000, bootloader_status_len=4)
    async with MemoryTransport(on_write=ncp_ok.feed) as transport:
        assert await probe.enter_bootloader(transport) == 115200

    ncp_err = _FakeEzspNcp(protocol_version=14, bootloader_status=0x00000001, bootloader_status_len=4)
    async with MemoryTransport(on_write=ncp_err.feed) as transport:
        with pytest.raises(BootloaderEntryError, match="0x00000001"):
            await probe.enter_bootloader(transport)

    # 1-byte EmberStatus (EmberZNet v14-v19 silicon behavior)
    ncp_ok_1b = _FakeEzspNcp(protocol_version=14, bootloader_status=0x00, bootloader_status_len=1)
    async with MemoryTransport(on_write=ncp_ok_1b.feed) as transport:
        assert await probe.enter_bootloader(transport) == 115200

    ncp_err_1b = _FakeEzspNcp(protocol_version=14, bootloader_status=0x01, bootloader_status_len=1)
    async with MemoryTransport(on_write=ncp_err_1b.feed) as transport:
        with pytest.raises(BootloaderEntryError, match="0x00000001"):
            await probe.enter_bootloader(transport)


async def test_ezsp_silicon_recovery_error_before_rstack_nak_retransmit_and_banner_reboot() -> None:
    """Cover real-silicon ASH ERROR retry, NAK re_tx retry, and immediate Gecko banner reboot."""
    base_ncp = _FakeEzspNcp(protocol_version=19, stack_version=0x9120)
    deframer = AshDeframer()
    rst_seen = 0
    nak_injected = False
    re_tx_seen = False

    def _flaky_handler(chunk: bytes) -> bytes | None:
        nonlocal rst_seen, nak_injected, re_tx_seen
        out = bytearray()
        for frame in deframer.feed(chunk):
            if frame.frame_type == AshFrameType.RST:
                rst_seen += 1
                if rst_seen == 1:
                    out.extend(encode_error(ASH_VERSION, 0x00))
                    continue
                reply = base_ncp.feed(encode_rst())
                if reply:
                    out.extend(reply)
                continue
            if frame.frame_type == AshFrameType.DATA and not nak_injected:
                assert frame.frm_num is not None
                nak_injected = True
                out.extend(encode_nak(frame.frm_num))
                continue
            if frame.frame_type == AshFrameType.DATA and frame.re_tx:
                re_tx_seen = True
            reply = base_ncp.feed(chunk)
            if reply:
                out.extend(reply)
        return bytes(out) if out else None

    probe = EzspProbe(timeout=0.5)
    async with MemoryTransport(on_write=_flaky_handler) as transport:
        result = await probe.query(transport)
        assert result.protocol_version == 19
        assert rst_seen == 2
        assert nak_injected is True
        assert re_tx_seen is True

    # Immediate jump into Gecko Bootloader banner on launchStandaloneBootloader (no ASH ACK/DATA)
    ncp_banner = _FakeEzspNcp(protocol_version=19, stack_version=0x9120)
    banner_deframer = AshDeframer()

    def _banner_on_bootloader(chunk: bytes) -> bytes | None:
        for frame in banner_deframer.feed(chunk):
            if frame.frame_type == AshFrameType.DATA:
                ezsp = decode_ezsp_frame(frame.data, extended=len(frame.data) >= 5 and frame.data[2] == 0xFF)
                if ezsp.frame_id == int(EzspCommandId.LAUNCH_STANDALONE_BOOTLOADER):
                    return b"\r\nGecko Bootloader v2.05.02\r\n1. upload gbl\r\n2. run\r\nBL > "
        return ncp_banner.feed(chunk)

    async with MemoryTransport(on_write=_banner_on_bootloader) as transport:
        assert await probe.enter_bootloader(transport) == 115200


async def test_ezsp_late_rstack_resync_nak_exhaustion_eui64_error_and_golden_rst() -> None:
    # 1. Golden raw-hex ASH RST wire vector + late RSTACK resync on frm_num == 0
    base_ncp = _FakeEzspNcp(protocol_version=19, stack_version=0x9120)
    deframer = AshDeframer()
    injected_late_rstack = False

    def _late_rstack_handler(chunk: bytes) -> bytes | None:
        nonlocal injected_late_rstack
        out = bytearray()
        for frame in deframer.feed(chunk):
            if frame.frame_type == AshFrameType.DATA and frame.frm_num == 0 and not injected_late_rstack:
                injected_late_rstack = True
                out.extend(encode_rstack(ASH_VERSION, AshResetCode.SOFTWARE))
                continue
            reply = base_ncp.feed(chunk)
            if reply:
                out.extend(reply)
        return bytes(out) if out else None

    probe = EzspProbe(timeout=0.5)
    async with MemoryTransport(on_write=_late_rstack_handler) as transport:
        result = await probe.query(transport)
        assert result.protocol_version == 19
        assert injected_late_rstack is True
        # Golden UG101 ASH RST wire bytes: 1A C0 38 BC 7E
        assert transport.tx_history[0] == bytes.fromhex("1ac038bc7e")

    # 2. Fatal ASH ERROR during GET_EUI64 must propagate as ProbeError (not be swallowed)
    eui_ncp = _FakeEzspNcp(protocol_version=13, stack_version=0x7410)
    eui_deframer = AshDeframer()

    def _error_on_eui64(chunk: bytes) -> bytes | None:
        for frame in eui_deframer.feed(chunk):
            if frame.frame_type == AshFrameType.DATA:
                ezsp = decode_ezsp_frame(frame.data, extended=eui_ncp._extended_active)
                if ezsp.frame_id == int(EzspCommandId.GET_EUI64):
                    return encode_error(ASH_VERSION, 0x51)
        return eui_ncp.feed(chunk)

    async with MemoryTransport(on_write=_error_on_eui64) as transport:
        with pytest.raises(ProbeError, match="ASH ERROR"):
            await probe.query(transport)

    # 3. Exhausting 3 ASH NAK retries raises ProbeError
    nak_deframer = AshDeframer()

    def _always_nak(chunk: bytes) -> bytes | None:
        out = bytearray()
        for frame in nak_deframer.feed(chunk):
            if frame.frame_type == AshFrameType.RST:
                out.extend(encode_rstack(ASH_VERSION, AshResetCode.SOFTWARE))
            elif frame.frame_type == AshFrameType.DATA:
                assert frame.frm_num is not None
                out.extend(encode_nak(frame.frm_num))
        return bytes(out) if out else None

    async with MemoryTransport(on_write=_always_nak) as transport:
        with pytest.raises(ProbeError, match="ASH NAK"):
            await probe.query(transport)


async def test_ezsp_write_eui64_nv3_creator_nvm3key_and_v14_sl_status() -> None:
    target_eui = bytes.fromhex("aabbccddeeff1122")

    # (a) EZSP v13 with CREATOR_STACK_RESTORED_EUI64 present (1-byte status)
    ncp_creator = _FakeEzspNcp(
        protocol_version=13,
        nv3_tokens={int(EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64): b"\xff" * 8},
    )
    async with MemoryTransport(on_write=ncp_creator.feed) as transport:
        mode = await write_eui64(transport, target_eui, timeout=0.5)
    assert mode == "nv3"
    assert probes_write_eui64 is write_eui64
    assert ncp_creator.get_token_data_calls == [(int(EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64), 0)]
    assert ncp_creator.set_token_data_calls == [(int(EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64), 0, target_eui)]
    assert ncp_creator.get_mfg_token_calls == []
    assert ncp_creator.set_mfg_token_calls == []

    # (b) EZSP v13 falling back from CREATOR_STACK_RESTORED_EUI64 to NVM3KEY_STACK_RESTORED_EUI64
    ncp_nvm3 = _FakeEzspNcp(
        protocol_version=13,
        nv3_tokens={int(EzspNv3KeyId.NVM3KEY_STACK_RESTORED_EUI64): b"\xff" * 8},
    )
    async with MemoryTransport(on_write=ncp_nvm3.feed) as transport:
        mode = await EzspProbe(timeout=0.5, desired_version=13).write_eui64(transport, bytearray(target_eui))
    assert mode == "nv3"
    assert ncp_nvm3.get_token_data_calls == [
        (int(EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64), 0),
        (int(EzspNv3KeyId.NVM3KEY_STACK_RESTORED_EUI64), 0),
    ]
    assert ncp_nvm3.set_token_data_calls == [(int(EzspNv3KeyId.NVM3KEY_STACK_RESTORED_EUI64), 0, target_eui)]

    # (c) EZSP v14 with 4-byte LE sl_status_t
    ncp_v14 = _FakeEzspNcp(
        protocol_version=14,
        nv3_tokens={int(EzspNv3KeyId.NVM3KEY_STACK_RESTORED_EUI64): b"\xff" * 8},
    )
    async with MemoryTransport(on_write=ncp_v14.feed) as transport:
        mode = await write_eui64(transport, target_eui, timeout=0.5, desired_version=14)
    assert mode == "nv3"
    assert ncp_v14.set_token_data_calls == [(int(EzspNv3KeyId.NVM3KEY_STACK_RESTORED_EUI64), 0, target_eui)]


async def test_ezsp_write_eui64_unchanged_skips_writes() -> None:
    existing_eui = bytes.fromhex("0102030405060708")
    ncp = _FakeEzspNcp(
        protocol_version=13,
        eui64=existing_eui,
        nv3_tokens={int(EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64): existing_eui},
    )
    async with MemoryTransport(on_write=ncp.feed) as transport:
        mode = await write_eui64(transport, existing_eui, timeout=0.5)
    assert mode == "unchanged"
    assert ncp.get_token_data_calls == []
    assert ncp.set_token_data_calls == []
    assert ncp.get_mfg_token_calls == []
    assert ncp.set_mfg_token_calls == []


async def test_ezsp_write_eui64_mfg_fallback_and_force_behavior() -> None:
    target_eui = bytes.fromhex("aabbccddeeff1122")

    # (a) NV3 returns INVALID_COMMAND, MFG_CUSTOM_EUI_64 is FF*8 -> writes MFG_CUSTOM_EUI_64
    ncp_blank_mfg = _FakeEzspNcp(
        protocol_version=13,
        nv3_invalid_cmd=True,
        mfg_tokens={int(EzspMfgTokenId.MFG_CUSTOM_EUI_64): b"\xff" * 8},
    )
    async with MemoryTransport(on_write=ncp_blank_mfg.feed) as transport:
        mode = await write_eui64(transport, target_eui, timeout=0.5)
    assert mode == "mfg"
    assert ncp_blank_mfg.get_token_data_calls == [(int(EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64), 0)]
    assert ncp_blank_mfg.get_mfg_token_calls == [int(EzspMfgTokenId.MFG_CUSTOM_EUI_64)]
    assert ncp_blank_mfg.set_mfg_token_calls == [(int(EzspMfgTokenId.MFG_CUSTOM_EUI_64), target_eui)]

    # (b) Existing non-FF MFG_CUSTOM_EUI_64 raises FlashWriteError when force=False
    programmed = bytes.fromhex("1020304050607080")
    ncp_programmed = _FakeEzspNcp(
        protocol_version=13,
        nv3_invalid_cmd=True,
        mfg_tokens={int(EzspMfgTokenId.MFG_CUSTOM_EUI_64): programmed},
    )
    async with MemoryTransport(on_write=ncp_programmed.feed) as transport:
        with pytest.raises(FlashWriteError, match=f"already programmed \\({programmed.hex()}\\)"):
            await write_eui64(transport, target_eui, force=False, timeout=0.5)
    assert ncp_programmed.set_mfg_token_calls == []

    # (c) Existing non-FF MFG_CUSTOM_EUI_64 attempts setMfgToken when force=True
    async with MemoryTransport(on_write=ncp_programmed.feed) as transport:
        mode = await write_eui64(transport, target_eui, force=True, timeout=0.5)
    assert mode == "mfg"
    assert ncp_programmed.set_mfg_token_calls == [(int(EzspMfgTokenId.MFG_CUSTOM_EUI_64), target_eui)]

    # (d) Legacy v4 skips NV3 (not extended) and uses MFG_CUSTOM_EUI_64 directly
    ncp_v4 = _FakeEzspNcp(
        protocol_version=4,
        mfg_tokens={int(EzspMfgTokenId.MFG_CUSTOM_EUI_64): b"\xff" * 8},
    )
    async with MemoryTransport(on_write=ncp_v4.feed) as transport:
        mode = await write_eui64(transport, target_eui, timeout=0.5, desired_version=4)
    assert mode == "mfg"
    assert ncp_v4.get_token_data_calls == []
    assert ncp_v4.set_mfg_token_calls == [(int(EzspMfgTokenId.MFG_CUSTOM_EUI_64), target_eui)]


async def test_ezsp_write_eui64_serial_baudrate_adjustment() -> None:
    target_eui = bytes.fromhex("aabbccddeeff1122")
    ncp = _FakeEzspNcp(
        protocol_version=13,
        nv3_tokens={int(EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64): b"\xff" * 8},
    )
    async with MemoryTransport(on_write=ncp.feed, baudrate=460800) as transport:
        mode = await write_eui64(transport, target_eui, timeout=0.5)
        assert mode == "nv3"
        assert transport.baudrate == 115200
        assert transport.baudrate_history == [115200]


async def test_ezsp_write_eui64_error_propagation() -> None:
    target_eui = bytes.fromhex("aabbccddeeff1122")

    # 1. Invalid EUI64 length raises ValueError before touching transport
    async with MemoryTransport() as transport:
        with pytest.raises(ValueError, match="exactly 8 bytes"):
            await write_eui64(transport, b"\x01\x02\x03", timeout=0.5)
        assert transport.tx_history == []

    # 2. Empty RCP getMfgToken raises FlashWriteError
    ncp_rcp = _FakeEzspNcp(
        protocol_version=13,
        nv3_invalid_cmd=True,
        mfg_tokens={int(EzspMfgTokenId.MFG_CUSTOM_EUI_64): b""},
    )
    async with MemoryTransport(on_write=ncp_rcp.feed) as transport:
        with pytest.raises(FlashWriteError, match="does not support NV3 or MFG_CUSTOM_EUI_64"):
            await write_eui64(transport, target_eui, timeout=0.5)

    # 3. Non-zero status on setTokenData raises FlashWriteError (v13 1-byte and v14 4-byte)
    ncp_nv3_err = _FakeEzspNcp(
        protocol_version=13,
        nv3_tokens={int(EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64): b"\xff" * 8},
        set_token_data_status=EzspStatus.ERROR_INVALID_CALL,
    )
    async with MemoryTransport(on_write=ncp_nv3_err.feed) as transport:
        with pytest.raises(FlashWriteError, match=r"setTokenData failed.*ERROR_INVALID_CALL"):
            await write_eui64(transport, target_eui, timeout=0.5)

    ncp_nv3_err_v14 = _FakeEzspNcp(
        protocol_version=14,
        nv3_tokens={int(EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64): b"\xff" * 8},
        set_token_data_status=0x0000_000F,
    )
    async with MemoryTransport(on_write=ncp_nv3_err_v14.feed) as transport:
        with pytest.raises(FlashWriteError, match=r"setTokenData failed.*0x0000000F"):
            await write_eui64(transport, target_eui, timeout=0.5, desired_version=14)

    # 4. Non-zero status on setMfgToken raises FlashWriteError
    ncp_mfg_err = _FakeEzspNcp(
        protocol_version=13,
        nv3_invalid_cmd=True,
        mfg_tokens={int(EzspMfgTokenId.MFG_CUSTOM_EUI_64): b"\xff" * 8},
        set_mfg_token_status=EzspStatus.ERROR_INVALID_CALL,
    )
    async with MemoryTransport(on_write=ncp_mfg_err.feed) as transport:
        with pytest.raises(FlashWriteError, match=r"setMfgToken failed.*ERROR_INVALID_CALL"):
            await write_eui64(transport, target_eui, timeout=0.5)

    # 5. Transport timeout raises FlashWriteError
    async with MemoryTransport() as silent:
        with pytest.raises(FlashWriteError, match="Timed out"):
            await write_eui64(silent, target_eui, timeout=0.02)

    # 6. Transport OSError raises FlashWriteError
    async with FailingMemoryTransport(BrokenPipeError("peer reset")) as failing:
        with pytest.raises(FlashWriteError, match="EZSP EUI64 write failed"):
            await write_eui64(failing, target_eui, timeout=0.1)


async def test_ezsp_write_eui64_independent_golden_wire_payloads() -> None:
    """Hard-coded hex golden vectors for setTokenData and setMfgToken inside ASH DATA frames."""
    target_eui = bytes.fromhex("aabbccddeeff1122")

    # 1. Extended EZSP v13 setTokenData (seq=4, fc_lo=0x00, fc_hi=0x01, id=0x0103 LE,
    #    token=0x0000E12A LE, index=0 LE, len=8 LE, data=aabbccddeeff1122)
    expected_set_token_data_ezsp = bytes.fromhex("04000103012ae100000000000008000000aabbccddeeff1122")
    ncp_nv3 = _FakeEzspNcp(
        protocol_version=13,
        nv3_tokens={int(EzspNv3KeyId.CREATOR_STACK_RESTORED_EUI64): b"\xff" * 8},
    )
    async with MemoryTransport(on_write=ncp_nv3.feed) as transport:
        assert await write_eui64(transport, target_eui, timeout=0.5) == "nv3"
    assert ncp_nv3.raw_ezsp_commands[-1] == expected_set_token_data_ezsp

    # 2. Extended EZSP v13 setMfgToken (seq=5, fc_lo=0x00, fc_hi=0x01, id=0x000C LE,
    #    token_id=0x0C, len=8, data=aabbccddeeff1122)
    expected_set_mfg_token_ezsp = bytes.fromhex("0500010c000c08aabbccddeeff1122")
    ncp_mfg = _FakeEzspNcp(
        protocol_version=13,
        nv3_invalid_cmd=True,
        mfg_tokens={int(EzspMfgTokenId.MFG_CUSTOM_EUI_64): b"\xff" * 8},
    )
    async with MemoryTransport(on_write=ncp_mfg.feed) as transport:
        assert await write_eui64(transport, target_eui, timeout=0.5) == "mfg"
    assert ncp_mfg.raw_ezsp_commands[-1] == expected_set_mfg_token_ezsp


async def test_ezsp_independent_golden_ash_tx_rx_vectors() -> None:
    """Independent hard-coded UG101 ASHv2 TX/RX wire vectors (no ASH/EZSP encoder helpers)."""
    # Hard-coded NCP RX frames:
    # 1. RSTACK(v2, SOFTWARE=0x0B): CAN(1A) C1 02 0B CRC(0A 52) FLAG(7E)
    rstack_rx = bytes.fromhex("1ac1020b0a527e")
    # 2. DATA(frm=0, ack=1) carrying LFSR-randomized EZSP v4 version rsp
    #    (seq=0, fc=0x80, id=0x00, proto=4, stack_type=0x02, stack_ver=0x5810)
    version_rsp_rx = bytes.fromhex("0142a1a8502805eabeee7e")
    # 3. DATA(frm=1, ack=2) carrying LFSR-randomized EZSP v4 getEui64 rsp
    #    (seq=1, fc=0x80, id=0x26, eui64=0102030405060708)
    eui64_rsp_rx = bytes.fromhex("1243a18e552816b65c924d2d5f857e")

    expected_tx_rst = bytes.fromhex("1ac038bc7e")
    expected_tx_ver = bytes.fromhex("004221a850ed2c7e")
    expected_tx_ack1 = bytes.fromhex("8160597e")
    # ctrl=0x11 (frm=1, ack=1) is XON so byte-stuffed as 7D 31
    expected_tx_eui = bytes.fromhex("7d3143218ee8bf7e")
    expected_tx_ack2 = bytes.fromhex("82503a7e")

    def _golden_ncp(tx: bytes) -> bytes | None:
        if tx == expected_tx_rst:
            return rstack_rx
        if tx == expected_tx_ver:
            return version_rsp_rx
        if tx == expected_tx_eui:
            return eui64_rsp_rx
        return None

    probe = EzspProbe(timeout=0.5)
    async with MemoryTransport(on_write=_golden_ncp) as transport:
        result = await probe.query(transport)
        assert transport.tx_history == [
            expected_tx_rst,
            expected_tx_ver,
            expected_tx_ack1,
            expected_tx_eui,
            expected_tx_ack2,
        ]

    assert result == EzspProbeResult(
        protocol_version=4,
        stack_type=0x02,
        stack_version=0x5810,
        eui64=bytes.fromhex("0102030405060708"),
        ash_version=2,
        reset_code=0x0B,
    )
