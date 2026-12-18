# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Unit and TCP loopback tests for ZnpProbe, SpinelProbe, ZeroStackProbe, and RuntimeSession."""

from __future__ import annotations

import asyncio
import contextlib
import struct
from collections.abc import AsyncIterator

import pytest
from conftest import tcp_server
from wirespec.mt import (
    MtCap,
    MtDeframer,
    MtFrame,
    MtRpcErrorCode,
    MtStatus,
    MtSubsystem,
    MtSysCommand,
    MtType,
    encode_mt_frame,
    mt_cmd0,
)
from wirespec.runtime import (
    MT_ZS_CAPS_RUNTIME_SHIFT,
    MT_ZS_CAPS_VERSION,
    RuntimeCap,
    RuntimeMode,
)
from wirespec.spinel import (
    HdlcDeframer,
    SpinelCommand,
    SpinelFrame,
    SpinelProperty,
    SpinelStatus,
    decode_spinel_frame,
    encode_spinel_hdlc,
    encode_spinel_uint,
)

from flashio import (
    FlasherError,
    MemoryTransport,
    ProbeError,
    RuntimeSession,
    SpinelProbe,
    TcpTransport,
    ZeroStackProbe,
    ZnpProbe,
)


def _mt_sys_srsp(cmd1: MtSysCommand, payload: bytes) -> bytes:
    return encode_mt_frame(mt_cmd0(MtType.SRSP, MtSubsystem.SYS), cmd1, payload)


def _mt_rpc_error(code: MtRpcErrorCode, req_cmd0: int, req_cmd1: int) -> bytes:
    return encode_mt_frame(
        mt_cmd0(MtType.SRSP, MtSubsystem.RES0),
        0x00,
        bytes((int(code), req_cmd0, req_cmd1)),
    )


def _mt_zs_caps_payload(compiled: RuntimeCap, *, status: int = int(MtStatus.SUCCESS)) -> bytes:
    features = int(compiled) << MT_ZS_CAPS_RUNTIME_SHIFT
    return struct.pack("<BBBHHI", status, MT_ZS_CAPS_VERSION, 0, 256, 32, features)


def _mt_runtime_select_payload(
    active: RuntimeMode,
    pending: RuntimeMode,
    epoch: int,
    *,
    status: int = int(MtStatus.SUCCESS),
) -> bytes:
    return struct.pack("<BBBI", status, int(active), int(pending), epoch)


def _spinel_prop_is(prop: SpinelProperty, value: bytes, *, tid: int) -> bytes:
    return encode_spinel_hdlc(SpinelCommand.PROP_VALUE_IS, tid=tid, prop=prop, value=value)


def _spinel_last_status(status: SpinelStatus, *, tid: int) -> bytes:
    return _spinel_prop_is(SpinelProperty.LAST_STATUS, encode_spinel_uint(status), tid=tid)


def _spinel_runtime_header(active: RuntimeMode, pending: RuntimeMode, epoch: int) -> bytes:
    return struct.pack("<BBI", int(active), int(pending), epoch)


class _MockDevice:
    """In-memory MT / Spinel dual-mode device responder for deterministic tests."""

    def __init__(
        self,
        *,
        active: RuntimeMode,
        compiled: RuntimeCap = RuntimeCap.ZNP | RuntimeCap.OT_RCP,
        epoch: int = 1,
        interleave_areq: bool = False,
        interleave_spinel_async: bool = False,
        fail_mt_select: bool = False,
        fail_spinel_select: bool = False,
        spinel_caps_status: SpinelStatus | None = None,
    ) -> None:
        self.active = active
        self.pending = RuntimeMode.NONE
        self.compiled = compiled
        self.epoch = epoch
        self._interleave_areq = interleave_areq
        self._interleave_spinel_async = interleave_spinel_async
        self._fail_mt_select = fail_mt_select
        self._fail_spinel_select = fail_spinel_select
        self._spinel_caps_status = spinel_caps_status
        self._mt_deframer = MtDeframer(host_side=False)
        self._hdlc_deframer = HdlcDeframer()

    def current_mode(self) -> RuntimeMode:
        return self.active

    def _handle_mt(self, frame: MtFrame) -> bytes:
        out = bytearray()
        if frame.cmd0 == mt_cmd0(MtType.SREQ, MtSubsystem.SYS):
            if frame.cmd1 == int(MtSysCommand.PING):
                if self._interleave_areq:
                    out.extend(
                        encode_mt_frame(
                            mt_cmd0(MtType.AREQ, MtSubsystem.SYS),
                            MtSysCommand.RESET_IND,
                            b"\x00\x02\x01\x02\x07\x01",
                        )
                    )
                caps = int(MtCap.SYS | MtCap.ZDO | MtCap.ZS)
                out.extend(_mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", caps)))
            elif frame.cmd1 == int(MtSysCommand.ZS_CAPS):
                out.extend(_mt_sys_srsp(MtSysCommand.ZS_CAPS, _mt_zs_caps_payload(self.compiled)))
            elif frame.cmd1 == int(MtSysCommand.RUNTIME_SELECT):
                if not frame.payload:
                    out.extend(
                        _mt_sys_srsp(
                            MtSysCommand.RUNTIME_SELECT,
                            _mt_runtime_select_payload(self.active, self.pending, self.epoch),
                        )
                    )
                elif self._fail_mt_select:
                    out.extend(_mt_rpc_error(MtRpcErrorCode.PARAMETER, frame.cmd0, frame.cmd1))
                else:
                    target = RuntimeMode(frame.payload[0])
                    self.pending = target
                    self.epoch += 1
                    out.extend(
                        _mt_sys_srsp(
                            MtSysCommand.RUNTIME_SELECT,
                            _mt_runtime_select_payload(self.active, self.pending, self.epoch),
                        )
                    )
                    if frame.payload[1]:
                        self.active = target
                        self.pending = RuntimeMode.NONE
        return bytes(out)

    def _handle_spinel(self, frame: SpinelFrame) -> bytes:
        out = bytearray()
        if self._interleave_spinel_async:
            out.extend(_spinel_last_status(SpinelStatus.RESET_POWER_ON, tid=0))
            out.extend(_spinel_prop_is(SpinelProperty.PROTOCOL_VERSION, b"\x09\x09", tid=9))

        if frame.command == SpinelCommand.PROP_VALUE_GET:
            if frame.prop == int(SpinelProperty.PROTOCOL_VERSION):
                out.extend(
                    _spinel_prop_is(
                        SpinelProperty.PROTOCOL_VERSION,
                        encode_spinel_uint(4) + encode_spinel_uint(3),
                        tid=frame.tid,
                    )
                )
            elif frame.prop == int(SpinelProperty.NCP_VERSION):
                out.extend(
                    _spinel_prop_is(
                        SpinelProperty.NCP_VERSION,
                        b"OPENTHREAD/1.4\x00",
                        tid=frame.tid,
                    )
                )
            elif frame.prop == int(SpinelProperty.VENDOR_RUNTIME_CAPS):
                if self._spinel_caps_status is not None:
                    out.extend(_spinel_last_status(self._spinel_caps_status, tid=frame.tid))
                else:
                    out.extend(
                        _spinel_prop_is(
                            SpinelProperty.VENDOR_RUNTIME_CAPS,
                            bytes((int(self.compiled),)),
                            tid=frame.tid,
                        )
                    )
            elif frame.prop == int(SpinelProperty.VENDOR_RUNTIME_SELECT):
                out.extend(
                    _spinel_prop_is(
                        SpinelProperty.VENDOR_RUNTIME_SELECT,
                        _spinel_runtime_header(self.active, self.pending, self.epoch),
                        tid=frame.tid,
                    )
                )
        elif frame.command == SpinelCommand.PROP_VALUE_SET and frame.prop == int(SpinelProperty.VENDOR_RUNTIME_SELECT):
            if self._fail_spinel_select:
                out.extend(_spinel_last_status(SpinelStatus.NOT_CAPABLE, tid=frame.tid))
            else:
                target = RuntimeMode(frame.value[0])
                self.pending = target
                self.epoch += 1
                out.extend(
                    _spinel_prop_is(
                        SpinelProperty.VENDOR_RUNTIME_SELECT,
                        _spinel_runtime_header(self.active, self.pending, self.epoch),
                        tid=frame.tid,
                    )
                )
                self.active = target
                self.pending = RuntimeMode.NONE
        return bytes(out)

    def feed(self, tx: bytes) -> bytes | None:
        out = bytearray()
        if self.active in (RuntimeMode.ZNP, RuntimeMode.ZR):
            for mt_frame in self._mt_deframer.feed(tx):
                out.extend(self._handle_mt(mt_frame))
        elif self.active == RuntimeMode.OT_RCP:
            for raw_payload in self._hdlc_deframer.feed(tx):
                out.extend(self._handle_spinel(decode_spinel_frame(raw_payload)))
        return bytes(out) if out else None


@contextlib.asynccontextmanager
async def _tcp_mock_server(device: _MockDevice) -> AsyncIterator[int]:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(5.0):
                while True:
                    chunk = await reader.read(512)
                    if not chunk:
                        break
                    reply = device.feed(chunk)
                    if reply:
                        writer.write(reply)
                        await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async with tcp_server(handle) as port:
        yield port


async def test_znp_probe_ping_interleaved_areq_and_timeout() -> None:
    dev = _MockDevice(active=RuntimeMode.ZNP, interleave_areq=True)
    probe = ZnpProbe(timeout=0.5)

    async with MemoryTransport(on_write=dev.feed) as transport:
        res = await probe.ping(transport)
        assert res.supports_zs_caps is True
        assert MtCap.ZS in res.mt_caps
        assert MtCap.SYS in res.mt_caps

        app = await probe.probe(transport)
        assert app is not None
        assert app.protocol == "znp"
        assert app.metadata["supports_zs_caps"] == "true"

    async with MemoryTransport() as silent:
        with pytest.raises(ProbeError, match="Timed out"):
            await probe.ping(silent, timeout=0.02)
        assert await probe.probe(silent) is None


async def test_spinel_probe_version_interleaved_async_error_and_timeout() -> None:
    dev = _MockDevice(active=RuntimeMode.OT_RCP, interleave_spinel_async=True)
    probe = SpinelProbe(timeout=0.5)

    async with MemoryTransport(on_write=dev.feed) as transport:
        res = await probe.query(transport)
        assert res.protocol_version == (4, 3)
        assert res.ncp_version == "OPENTHREAD/1.4"

        app = await probe.probe(transport)
        assert app is not None
        assert app.protocol == "spinel"
        assert app.version == "OPENTHREAD/1.4"

    # PROP_LAST_STATUS error propagates as ProbeError
    def reject_proto(tx: bytes) -> bytes | None:
        deframer = HdlcDeframer()
        for payload in deframer.feed(tx):
            frame = decode_spinel_frame(payload)
            return _spinel_last_status(SpinelStatus.PROP_NOT_FOUND, tid=frame.tid)
        return None

    async with MemoryTransport(on_write=reject_proto) as err_transport:
        with pytest.raises(ProbeError, match="PROP_NOT_FOUND"):
            await probe.query(err_transport)

    # Malformed empty LAST_STATUS payload maps to ProbeError (and probe() returns None)
    def malformed_last_status(tx: bytes) -> bytes | None:
        deframer = HdlcDeframer()
        for payload in deframer.feed(tx):
            frame = decode_spinel_frame(payload)
            return encode_spinel_hdlc(
                SpinelCommand.PROP_VALUE_IS,
                tid=frame.tid,
                prop=SpinelProperty.LAST_STATUS,
                value=b"",
            )
        return None

    async with MemoryTransport(on_write=malformed_last_status) as bad_status_transport:
        with pytest.raises(ProbeError, match="Invalid Spinel LAST_STATUS payload"):
            await probe.query(bad_status_transport)
        assert await probe.probe(bad_status_transport) is None

    async with MemoryTransport() as silent:
        with pytest.raises(ProbeError, match="Timed out"):
            await probe.query(silent, timeout=0.02)
        assert await probe.probe(silent) is None


async def test_zerostack_probe_and_runtime_session_switch_both_directions() -> None:
    dev = _MockDevice(active=RuntimeMode.ZNP, compiled=RuntimeCap.ZNP | RuntimeCap.OT_RCP, epoch=5)

    async with MemoryTransport(on_write=dev.feed) as transport:
        session = RuntimeSession(transport, timeout=0.05)

        # Detect ZNP over MT and query caps
        info = await session.query()
        assert info.wire_protocol == "mt"
        assert info.header.active == RuntimeMode.ZNP
        assert info.compiled_runtimes == (RuntimeCap.ZNP | RuntimeCap.OT_RCP)

        # Switch ZNP -> OT_RCP over MT
        sw1 = await session.select_runtime(RuntimeMode.OT_RCP)
        assert sw1.previous.wire_protocol == "mt"
        assert sw1.target_mode == RuntimeMode.OT_RCP
        assert sw1.header.pending == RuntimeMode.OT_RCP
        assert sw1.header.epoch == 6
        assert dev.current_mode() == RuntimeMode.OT_RCP

        # Now board is booted in OT_RCP (Spinel): auto-detects Spinel and switches back to ZNP
        info2 = await session.query()
        assert info2.wire_protocol == "spinel"
        assert info2.header.active == RuntimeMode.OT_RCP
        assert info2.compiled_runtimes == (RuntimeCap.ZNP | RuntimeCap.OT_RCP)

        sw2 = await session.select_runtime("znp")
        assert sw2.previous.wire_protocol == "spinel"
        assert sw2.target_mode == RuntimeMode.ZNP
        assert sw2.header.pending == RuntimeMode.ZNP
        assert sw2.header.epoch == 7
        assert dev.current_mode() == RuntimeMode.ZNP


async def test_runtime_session_mt_rpc_error_and_spinel_last_status_failures() -> None:
    mt_err_dev = _MockDevice(active=RuntimeMode.ZNP, fail_mt_select=True)
    async with MemoryTransport(on_write=mt_err_dev.feed) as transport:
        session = RuntimeSession(transport, timeout=0.05)
        with pytest.raises(FlasherError, match="MT RPC error"):
            await session.select_runtime(RuntimeMode.OT_RCP)

    sp_err_dev = _MockDevice(active=RuntimeMode.OT_RCP, fail_spinel_select=True)
    async with MemoryTransport(on_write=sp_err_dev.feed) as transport:
        session = RuntimeSession(transport, timeout=0.05)
        with pytest.raises(FlasherError, match="NOT_CAPABLE"):
            await session.select_runtime(RuntimeMode.ZNP)

    # Spinel targets reject reset=False without rebooting or sending PROP_VALUE_SET.
    sp_no_reset_dev = _MockDevice(active=RuntimeMode.OT_RCP, epoch=4)
    async with MemoryTransport(on_write=sp_no_reset_dev.feed) as transport:
        session = RuntimeSession(transport, timeout=0.05)
        with pytest.raises(ProbeError, match="reset=False"):
            await session.select_runtime(RuntimeMode.ZNP, reset=False)
        assert sp_no_reset_dev.current_mode() == RuntimeMode.OT_RCP
        assert sp_no_reset_dev.epoch == 4

    # MT targets still honor reset=False (sets pending without rebooting).
    mt_no_reset_dev = _MockDevice(active=RuntimeMode.ZNP, epoch=4)
    async with MemoryTransport(on_write=mt_no_reset_dev.feed) as transport:
        session = RuntimeSession(transport, timeout=0.05)
        sw = await session.select_runtime(RuntimeMode.OT_RCP, reset=False)
        assert sw.header.active == RuntimeMode.ZNP
        assert sw.header.pending == RuntimeMode.OT_RCP
        assert mt_no_reset_dev.current_mode() == RuntimeMode.ZNP


async def test_probes_and_runtime_session_over_real_tcp_loopback() -> None:
    dev = _MockDevice(
        active=RuntimeMode.ZNP,
        compiled=RuntimeCap.ZNP | RuntimeCap.OT_RCP,
        interleave_areq=True,
        interleave_spinel_async=True,
    )

    async with _tcp_mock_server(dev) as port, TcpTransport("127.0.0.1", port) as transport:
        znp = ZnpProbe(timeout=0.5)
        znp_res = await znp.ping(transport)
        assert znp_res.supports_zs_caps is True

        zs_probe = ZeroStackProbe(timeout=0.05)
        mt_info = await zs_probe.query(transport)
        assert mt_info.wire_protocol == "mt"
        assert mt_info.header.active == RuntimeMode.ZNP

        session = RuntimeSession(transport, zerostack=zs_probe, timeout=0.05)
        sw = await session.select_runtime(RuntimeMode.OT_RCP)
        assert sw.target_mode == RuntimeMode.OT_RCP
        assert dev.current_mode() == RuntimeMode.OT_RCP

        spinel = SpinelProbe(timeout=0.5)
        sp_res = await spinel.query(transport)
        assert sp_res.protocol_version == (4, 3)
        assert sp_res.ncp_version == "OPENTHREAD/1.4"

        sw_back = await session.select_runtime(RuntimeMode.ZNP)
        assert sw_back.previous.wire_protocol == "spinel"
        assert sw_back.target_mode == RuntimeMode.ZNP
        assert dev.current_mode() == RuntimeMode.ZNP


async def test_zerostack_probe_rejects_stock_znp_without_spinel_fallback_and_mt_errors() -> None:
    # 1. Stock Z-Stack answers SYS_PING without MT_CAP_ZS (0x2000): must raise ProbeError
    # immediately and NOT fall back to Spinel.
    def stock_znp_responder(tx: bytes) -> bytes | None:
        deframer = MtDeframer(host_side=False)
        for frame in deframer.feed(tx):
            if frame.cmd1 == int(MtSysCommand.PING):
                caps = int(MtCap.SYS | MtCap.ZDO | MtCap.AF)
                return _mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", caps))
        return None

    probe = ZeroStackProbe(timeout=0.05)
    async with MemoryTransport(on_write=stock_znp_responder) as transport:
        with pytest.raises(ProbeError, match="without MT_CAP_ZS"):
            await probe.query(transport)
        # Only the single MT SYS_PING was sent; no Spinel HDLC fallback occurred.
        assert len(transport.tx_history) == 1
        assert b"\x7e" not in transport.tx_bytes()
        assert await probe.probe(transport) is None

    # 2. ZeroStackProbe.probe() returns populated AppInfo on both MT and Spinel targets.
    mt_dev = _MockDevice(active=RuntimeMode.ZNP, compiled=RuntimeCap.ZNP | RuntimeCap.OT_RCP, epoch=3)
    async with MemoryTransport(on_write=mt_dev.feed) as transport:
        app = await probe.probe(transport)
        assert app is not None
        assert app.protocol == "zerostack"
        assert app.metadata["wire_protocol"] == "mt"
        assert app.metadata["active_runtime"] == "ZNP"
        assert app.metadata["epoch"] == "3"

    # 3. Non-SUCCESS MT status on SYS_ZS_CAPS and SYS_RUNTIME_SELECT query SRSPs.
    def fail_caps_status(tx: bytes) -> bytes | None:
        deframer = MtDeframer(host_side=False)
        for frame in deframer.feed(tx):
            if frame.cmd1 == int(MtSysCommand.PING):
                return _mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", int(MtCap.SYS | MtCap.ZS)))
            if frame.cmd1 == int(MtSysCommand.ZS_CAPS):
                return _mt_sys_srsp(MtSysCommand.ZS_CAPS, _mt_zs_caps_payload(RuntimeCap.ZNP, status=0x01))
        return None

    async with MemoryTransport(on_write=fail_caps_status) as transport:
        with pytest.raises(ProbeError, match="SYS_ZS_CAPS failed with MT status 0x01"):
            await probe.query(transport)

    def fail_runtime_query_status(tx: bytes) -> bytes | None:
        deframer = MtDeframer(host_side=False)
        for frame in deframer.feed(tx):
            if frame.cmd1 == int(MtSysCommand.PING):
                return _mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", int(MtCap.SYS | MtCap.ZS)))
            if frame.cmd1 == int(MtSysCommand.ZS_CAPS):
                return _mt_sys_srsp(MtSysCommand.ZS_CAPS, _mt_zs_caps_payload(RuntimeCap.ZNP))
            if frame.cmd1 == int(MtSysCommand.RUNTIME_SELECT):
                return _mt_sys_srsp(
                    MtSysCommand.RUNTIME_SELECT,
                    _mt_runtime_select_payload(RuntimeMode.ZNP, RuntimeMode.ZNP, 0, status=0x02),
                )
        return None

    async with MemoryTransport(on_write=fail_runtime_query_status) as transport:
        with pytest.raises(ProbeError, match="SYS_RUNTIME_SELECT query failed with MT status 0x02"):
            await probe.query(transport)


async def test_spinel_enter_bootloader_and_znp_zerostack_entry_errors() -> None:
    from wirespec.spinel import SpinelResetType

    from flashio import BootloaderEntryError

    spinel = SpinelProbe(timeout=0.5)
    async with MemoryTransport() as transport:
        baud = await spinel.enter_bootloader(transport)
        assert baud == 115200
        tx = transport.tx_bytes()

    deframer = HdlcDeframer()
    frames = [decode_spinel_frame(raw) for raw in deframer.feed(tx)]
    assert len(frames) == 1
    assert frames[0].command == SpinelCommand.RESET
    assert frames[0].value == bytes((int(SpinelResetType.BOOTLOADER),))

    znp = ZnpProbe(timeout=0.5)
    zs = ZeroStackProbe(timeout=0.5)
    async with MemoryTransport() as transport:
        with pytest.raises(BootloaderEntryError, match="ZNP"):
            await znp.enter_bootloader(transport)
        with pytest.raises(BootloaderEntryError, match="ZeroStack"):
            await zs.enter_bootloader(transport)


async def test_zerostack_probe_does_not_fallback_to_spinel_when_zs_caps_times_out() -> None:
    def ping_only_responder(tx: bytes) -> bytes | None:
        deframer = MtDeframer(host_side=False)
        for frame in deframer.feed(tx):
            if frame.cmd1 == int(MtSysCommand.PING):
                return _mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", int(MtCap.SYS | MtCap.ZS)))
        return None

    probe = ZeroStackProbe(timeout=0.05)
    async with MemoryTransport(on_write=ping_only_responder) as transport:
        with pytest.raises(ProbeError, match="Timed out waiting for MT SRSP"):
            await probe.query(transport)
        # SYS_PING succeeded, so Spinel HDLC fallback MUST NOT be attempted.
        assert b"\x7e" not in transport.tx_bytes()


async def test_spinel_skips_malformed_unsolicited_frames_and_golden_wire_tx() -> None:
    from wirespec.spinel import encode_hdlc_frame

    probe = SpinelProbe(timeout=0.2, fetch_ncp_version=False)

    def _responder(_chunk: bytes) -> bytes | None:
        # Prefix a valid HDLC frame carrying an invalid Spinel header (0x00) before the real response.
        bad_spinel_hdlc = encode_hdlc_frame(b"\x00\x01")
        good_rsp = encode_spinel_hdlc(
            SpinelCommand.PROP_VALUE_IS,
            tid=1,
            prop=SpinelProperty.PROTOCOL_VERSION,
            value=b"\x04\x03",
        )
        return bad_spinel_hdlc + good_rsp

    async with MemoryTransport(on_write=_responder) as transport:
        res = await probe.query(transport)
        assert res.protocol_version == (4, 3)

    # Golden raw-hex TX wire assertions for ZNP SYS_PING and Spinel RESET(BOOTLOADER)
    async with MemoryTransport() as silent:
        await ZnpProbe(timeout=0.01).probe(silent)
        assert silent.tx_history[0] == bytes.fromhex("fe00210120")

    async with MemoryTransport() as tx:
        assert await SpinelProbe(timeout=0.1).enter_bootloader(tx) == 115200
        # Full HDLC-Lite frame: FLAG(7E) HDR(80) CMD_RESET(01) BOOTLOADER(03) CRC16-X.25(63 E1) FLAG(7E)
        assert tx.tx_history[0] == bytes.fromhex("7e80010363e17e")


async def test_mt_and_spinel_golden_rx_vectors() -> None:
    """Independent raw-hex RX golden vectors (no encoder helpers or capability constants)."""
    # 1. ZeroStack SYS_PING SRSP: SOF=FE LEN=02 CMD0=61(SRSP|SYS) CMD1=01(PING) CAPS=0x2001(LE: 01 20) FCS=43
    zs_ping_rx = bytes.fromhex("fe026101012043")
    async with MemoryTransport(on_write=lambda _tx: zs_ping_rx) as transport:
        zs_res = await ZnpProbe(timeout=0.5).ping(transport)
        assert transport.tx_history == [bytes.fromhex("fe00210120")]
        assert zs_res.capabilities == 0x2001
        assert zs_res.supports_zs_caps is True

    # 2. Stock ZNP SYS_PING SRSP: SOF=FE LEN=02 CMD0=61 CMD1=01 CAPS=0x0001(LE: 01 00) FCS=63
    stock_ping_rx = bytes.fromhex("fe026101010063")
    async with MemoryTransport(on_write=lambda _tx: stock_ping_rx) as transport:
        stock_res = await ZnpProbe(timeout=0.5).ping(transport)
        assert transport.tx_history == [bytes.fromhex("fe00210120")]
        assert stock_res.capabilities == 0x0001
        assert stock_res.supports_zs_caps is False

    # 3. Spinel PROP_VALUE_IS hard-coded HDLC frames (CRC-16/X.25 independently computed):
    #   - tid=1 PROTOCOL_VERSION (4, 3): 7E 81 06 01 04 03 DB 0A 7E
    #   - tid=2 NCP_VERSION "OPENTHREAD/1.4\0": 7E 82 06 02 4F50454E5448524541442F312E3400 9A D6 7E
    spinel_replies = iter(
        (
            bytes.fromhex("7e8106010403db0a7e"),
            bytes.fromhex("7e8206024f50454e5448524541442f312e34009ad67e"),
        )
    )
    async with MemoryTransport(on_write=lambda _tx: next(spinel_replies, None)) as transport:
        sp_res = await SpinelProbe(timeout=0.5).query(transport)
        assert transport.tx_history == [
            bytes.fromhex("7e810201c5b27e"),
            bytes.fromhex("7e8202023a6f7e"),
        ]
        assert sp_res.protocol_version == (4, 3)
        assert sp_res.ncp_version == "OPENTHREAD/1.4"


async def test_zerostack_spinel_prop_not_found_on_caps_maps_to_none_only() -> None:
    from flashio import auto_probe

    # ZeroStack 1.0.3/1.0.4 OT-RCP returns PROP_NOT_FOUND (13) for VENDOR_RUNTIME_CAPS
    # while still answering VENDOR_RUNTIME_SELECT.
    dev_not_found = _MockDevice(
        active=RuntimeMode.OT_RCP,
        compiled=RuntimeCap.NONE,
        epoch=3,
        spinel_caps_status=SpinelStatus.PROP_NOT_FOUND,
    )
    async with MemoryTransport(baudrate=460800, on_write=dev_not_found.feed) as transport:
        info = await ZeroStackProbe(timeout=0.05).query_spinel(transport)
        assert info.wire_protocol == "spinel"
        assert info.header.active == RuntimeMode.OT_RCP
        assert info.header.epoch == 3
        assert info.compiled_runtimes == RuntimeCap.NONE

        hit = await auto_probe(transport, bauds=(460800,), passive_timeout_s=0.0, probe_timeout_s=0.05)
        assert hit is not None
        assert hit.probe == "zerostack"
        assert hit.backend is None
        assert hit.info.metadata["wire_protocol"] == "spinel"
        assert hit.info.metadata["active_runtime"] == "OT_RCP"
        assert hit.info.metadata["compiled_runtimes"] == "0"

    # Non-PROP_NOT_FOUND Spinel errors on VENDOR_RUNTIME_CAPS must still propagate as ProbeError.
    dev_err = _MockDevice(
        active=RuntimeMode.OT_RCP,
        spinel_caps_status=SpinelStatus.INTERNAL_ERROR,
    )
    async with MemoryTransport(baudrate=460800, on_write=dev_err.feed) as transport:
        with pytest.raises(ProbeError, match="INTERNAL_ERROR"):
            await ZeroStackProbe(timeout=0.05).query_spinel(transport)


async def test_zerostack_zr_mode_0x0001_detection_switch_and_non_zs_fallthrough() -> None:
    from flashio import auto_probe

    # 1. ZeroStack ZR mode: SYS_PING returns 0x0001 (MT_CAP_SYS only, no MT_CAP_ZS),
    #    SYS_ZS_CAPS is not implemented, and SYS_RUNTIME_SELECT answers with ZR and switches back to ZNP.
    zr_active = RuntimeMode.ZR
    zr_epoch = 3
    zr_saw_zs_caps = False
    zr_deframer = MtDeframer(host_side=False)

    def _zr_feed(tx: bytes) -> bytes:
        nonlocal zr_active, zr_epoch, zr_saw_zs_caps
        out = bytearray()
        for frame in zr_deframer.feed(tx):
            if frame.cmd0 == mt_cmd0(MtType.SREQ, MtSubsystem.SYS):
                if frame.cmd1 == int(MtSysCommand.PING):
                    caps = 0x0001 if zr_active == RuntimeMode.ZR else 0x2459
                    out.extend(_mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", caps)))
                elif frame.cmd1 == int(MtSysCommand.ZS_CAPS):
                    zr_saw_zs_caps = True
                    if zr_active != RuntimeMode.ZR:
                        out.extend(_mt_sys_srsp(MtSysCommand.ZS_CAPS, _mt_zs_caps_payload(RuntimeCap.NONE)))
                elif frame.cmd1 == int(MtSysCommand.RUNTIME_SELECT):
                    if not frame.payload:
                        out.extend(
                            _mt_sys_srsp(
                                MtSysCommand.RUNTIME_SELECT,
                                _mt_runtime_select_payload(zr_active, zr_active, zr_epoch),
                            )
                        )
                    else:
                        target = RuntimeMode(frame.payload[0])
                        out.extend(
                            _mt_sys_srsp(
                                MtSysCommand.RUNTIME_SELECT,
                                _mt_runtime_select_payload(zr_active, target, zr_epoch),
                            )
                        )
                        if frame.payload[1]:
                            zr_active = target
                            zr_epoch += 1
        return bytes(out)

    async with MemoryTransport(baudrate=460800, on_write=_zr_feed) as transport:
        hit_zr = await auto_probe(transport, bauds=(460800,), passive_timeout_s=0.0, probe_timeout_s=0.05)
        assert hit_zr is not None
        assert hit_zr.probe == "zerostack"
        assert hit_zr.backend is None
        assert hit_zr.info.metadata["wire_protocol"] == "mt"
        assert hit_zr.info.metadata["active_runtime"] == "ZR"
        assert hit_zr.info.metadata["compiled_runtimes"] == "0"
        assert zr_saw_zs_caps is False

        # RuntimeSession can switch cleanly out of ZR back to ZNP.
        sw = await RuntimeSession(transport, timeout=0.05).select_runtime(RuntimeMode.ZNP, reset=True)
        assert sw.previous.header.active == RuntimeMode.ZR
        assert sw.previous.compiled_runtimes == RuntimeCap.NONE
        assert sw.previous.zs_caps is None
        assert sw.target_mode == RuntimeMode.ZNP
        assert zr_active == RuntimeMode.ZNP

    # 2. Non-ZeroStack 0x0001 target returning MT RPC error on SYS_RUNTIME_SELECT falls through to znp.
    stock_deframer = MtDeframer(host_side=False)

    def _stock_0001_feed(tx: bytes) -> bytes:
        out = bytearray()
        for frame in stock_deframer.feed(tx):
            if frame.cmd0 == mt_cmd0(MtType.SREQ, MtSubsystem.SYS):
                if frame.cmd1 == int(MtSysCommand.PING):
                    out.extend(_mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", 0x0001)))
                elif frame.cmd1 == int(MtSysCommand.RUNTIME_SELECT):
                    out.extend(_mt_rpc_error(MtRpcErrorCode.COMMAND_ID, frame.cmd0, frame.cmd1))
        return bytes(out)

    async with MemoryTransport(baudrate=460800, on_write=_stock_0001_feed) as transport:
        with pytest.raises(ProbeError, match="MT RPC error"):
            await ZeroStackProbe(timeout=0.05).query(transport)

        hit_znp = await auto_probe(transport, bauds=(460800,), passive_timeout_s=0.0, probe_timeout_s=0.05)
        assert hit_znp is not None
        assert hit_znp.probe == "znp"
        assert hit_znp.backend == "sbl"
        assert hit_znp.info.metadata["capabilities"] == "0x0001"
        assert hit_znp.info.metadata["supports_zs_caps"] == "false"


async def test_sys_model_name_znp_zerostack_and_rpc_error_handling() -> None:
    from wirespec.mt import encode_sys_model_name

    from flashio import auto_probe

    # Golden wire frame: SOF=FE LEN=00 CMD0=21 CMD1=2F FCS=21^2F=0E.
    assert encode_sys_model_name() == bytes.fromhex("fe00212f0e")

    # 1. ZeroStack ZNP answering SYS_MODEL_NAME -> populates target_hint and metadata["model"].
    zs_deframer = MtDeframer(host_side=False)

    def _zs_with_model(tx: bytes) -> bytes:
        out = bytearray()
        for frame in zs_deframer.feed(tx):
            if frame.cmd0 == mt_cmd0(MtType.SREQ, MtSubsystem.SYS):
                if frame.cmd1 == int(MtSysCommand.PING):
                    out.extend(_mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", 0x2459)))
                elif frame.cmd1 == int(MtSysCommand.ZS_CAPS):
                    out.extend(_mt_sys_srsp(MtSysCommand.ZS_CAPS, _mt_zs_caps_payload(RuntimeCap.ZNP)))
                elif frame.cmd1 == int(MtSysCommand.RUNTIME_SELECT):
                    out.extend(
                        _mt_sys_srsp(
                            MtSysCommand.RUNTIME_SELECT,
                            _mt_runtime_select_payload(RuntimeMode.ZNP, RuntimeMode.ZNP, 2),
                        )
                    )
                elif frame.cmd1 == int(MtSysCommand.MODEL_NAME):
                    out.extend(_mt_sys_srsp(MtSysCommand.MODEL_NAME, b"SMLIGHT SLZB-07Mg24"))
        return bytes(out)

    async with MemoryTransport(baudrate=460800, on_write=_zs_with_model) as transport:
        rt_info = await ZeroStackProbe(timeout=0.05).query(transport)
        assert rt_info.model_name == "SMLIGHT SLZB-07Mg24"

        hit_zs = await auto_probe(transport, bauds=(460800,), passive_timeout_s=0.0, probe_timeout_s=0.05)
        assert hit_zs is not None
        assert hit_zs.probe == "zerostack"
        assert hit_zs.info.target_hint == "SMLIGHT SLZB-07Mg24"
        assert hit_zs.info.metadata["model"] == "SMLIGHT SLZB-07Mg24"

    # 2. Stock ZNP answering SYS_MODEL_NAME (SMLIGHT Z-Stack) vs ERR_COMMAND_ID (plain TI Z-Stack).
    znp_deframer = MtDeframer(host_side=False)
    model_reply: bytes | MtRpcErrorCode = b"SMLIGHT SLZB-06P7U"

    def _znp_feed(tx: bytes) -> bytes:
        out = bytearray()
        for frame in znp_deframer.feed(tx):
            if frame.cmd0 == mt_cmd0(MtType.SREQ, MtSubsystem.SYS):
                if frame.cmd1 == int(MtSysCommand.PING):
                    out.extend(_mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", 0x0019)))
                elif frame.cmd1 == int(MtSysCommand.MODEL_NAME):
                    if isinstance(model_reply, bytes):
                        out.extend(_mt_sys_srsp(MtSysCommand.MODEL_NAME, model_reply))
                    else:
                        out.extend(_mt_rpc_error(model_reply, frame.cmd0, frame.cmd1))
        return bytes(out)

    async with MemoryTransport(baudrate=115200, on_write=_znp_feed) as transport:
        hit_znp = await auto_probe(
            transport,
            probes=("znp",),
            bauds=(115200,),
            passive_timeout_s=0.0,
            probe_timeout_s=0.05,
        )
        assert hit_znp is not None
        assert hit_znp.probe == "znp"
        assert hit_znp.info.target_hint == "SMLIGHT SLZB-06P7U"
        assert hit_znp.info.metadata["model"] == "SMLIGHT SLZB-06P7U"

        # ERR_COMMAND_ID (0x02) -> cleanly returns None without failing ZnpProbe.
        model_reply = MtRpcErrorCode.COMMAND_ID
        hit_plain = await auto_probe(
            transport, probes=("znp",), bauds=(115200,), passive_timeout_s=0.0, probe_timeout_s=0.05
        )
        assert hit_plain is not None
        assert hit_plain.probe == "znp"
        assert hit_plain.info.target_hint is None
        assert "model" not in hit_plain.info.metadata

        # Non-COMMAND_ID RPC error (e.g. NOMEM) must still propagate from query_model_name().
        model_reply = MtRpcErrorCode.NOMEM
        with pytest.raises(ProbeError, match="MT RPC error 0x06"):
            await ZnpProbe(timeout=0.05).query_model_name(transport)


@pytest.mark.parametrize(
    "bad_reply",
    [
        pytest.param(MtRpcErrorCode.PARAMETER, id="rpc-err-0x03"),
        pytest.param(b"\xff\xfe", id="invalid-utf8"),
    ],
)
async def test_bad_model_name_reply_does_not_abort_znp_or_zerostack_probe(
    bad_reply: bytes | MtRpcErrorCode,
) -> None:
    from flashio import auto_probe

    # 1. ZnpProbe keeps the SYS_PING match with model=None.
    znp_deframer = MtDeframer(host_side=False)

    def _znp_bad_model(tx: bytes) -> bytes:
        out = bytearray()
        for frame in znp_deframer.feed(tx):
            if frame.cmd0 == mt_cmd0(MtType.SREQ, MtSubsystem.SYS):
                if frame.cmd1 == int(MtSysCommand.PING):
                    out.extend(_mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", 0x0019)))
                elif frame.cmd1 == int(MtSysCommand.MODEL_NAME):
                    if isinstance(bad_reply, bytes):
                        out.extend(_mt_sys_srsp(MtSysCommand.MODEL_NAME, bad_reply))
                    else:
                        out.extend(_mt_rpc_error(bad_reply, frame.cmd0, frame.cmd1))
        return bytes(out)

    async with MemoryTransport(baudrate=115200, on_write=_znp_bad_model) as transport:
        hit_znp = await auto_probe(
            transport,
            probes=("znp",),
            bauds=(115200,),
            passive_timeout_s=0.0,
            probe_timeout_s=0.05,
        )
    assert hit_znp is not None
    assert hit_znp.probe == "znp"
    assert hit_znp.info.target_hint is None
    assert "model" not in hit_znp.info.metadata

    # 2. ZeroStackProbe keeps the MT match with model=None.
    zs_deframer = MtDeframer(host_side=False)

    def _zs_bad_model(tx: bytes) -> bytes:
        out = bytearray()
        for frame in zs_deframer.feed(tx):
            if frame.cmd0 == mt_cmd0(MtType.SREQ, MtSubsystem.SYS):
                if frame.cmd1 == int(MtSysCommand.PING):
                    out.extend(_mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", 0x2459)))
                elif frame.cmd1 == int(MtSysCommand.ZS_CAPS):
                    out.extend(_mt_sys_srsp(MtSysCommand.ZS_CAPS, _mt_zs_caps_payload(RuntimeCap.ZNP)))
                elif frame.cmd1 == int(MtSysCommand.RUNTIME_SELECT):
                    out.extend(
                        _mt_sys_srsp(
                            MtSysCommand.RUNTIME_SELECT,
                            _mt_runtime_select_payload(RuntimeMode.ZNP, RuntimeMode.ZNP, 1),
                        )
                    )
                elif frame.cmd1 == int(MtSysCommand.MODEL_NAME):
                    if isinstance(bad_reply, bytes):
                        out.extend(_mt_sys_srsp(MtSysCommand.MODEL_NAME, bad_reply))
                    else:
                        out.extend(_mt_rpc_error(bad_reply, frame.cmd0, frame.cmd1))
        return bytes(out)

    async with MemoryTransport(baudrate=460800, on_write=_zs_bad_model) as transport:
        hit_zs = await auto_probe(transport, bauds=(460800,), passive_timeout_s=0.0, probe_timeout_s=0.05)
    assert hit_zs is not None
    assert hit_zs.probe == "zerostack"
    assert hit_zs.info.target_hint is None
    assert "model" not in hit_zs.info.metadata


async def test_znp_query_model_name_timeout_returns_none_and_probe_succeeds() -> None:
    deframer = MtDeframer(host_side=False)

    def _ping_only(tx: bytes) -> bytes:
        out = bytearray()
        for frame in deframer.feed(tx):
            if frame.cmd0 == mt_cmd0(MtType.SREQ, MtSubsystem.SYS) and frame.cmd1 == int(MtSysCommand.PING):
                out.extend(_mt_sys_srsp(MtSysCommand.PING, struct.pack("<H", 0x0019)))
        return bytes(out)

    async with MemoryTransport(baudrate=115200, on_write=_ping_only) as transport:
        probe = ZnpProbe(timeout=0.03)
        assert await probe.query_model_name(transport) is None
        info = await probe.probe(transport)
    assert info is not None
    assert info.protocol == "znp"
    assert info.target_hint is None
    assert "model" not in info.metadata


async def test_stock_ot_rcp_prop_not_found_falls_through_to_spinel_in_auto_probe() -> None:
    from flashio import auto_probe

    def _stock_ot_rcp(tx: bytes) -> bytes:
        hdlc = HdlcDeframer()
        out = bytearray()
        for payload in hdlc.feed(tx):
            frame = decode_spinel_frame(payload)
            if frame.command == SpinelCommand.PROP_VALUE_GET:
                if frame.prop == int(SpinelProperty.PROTOCOL_VERSION):
                    out.extend(
                        _spinel_prop_is(
                            SpinelProperty.PROTOCOL_VERSION,
                            encode_spinel_uint(4) + encode_spinel_uint(3),
                            tid=frame.tid,
                        )
                    )
                else:
                    out.extend(_spinel_last_status(SpinelStatus.PROP_NOT_FOUND, tid=frame.tid))
        return bytes(out)

    async with MemoryTransport(baudrate=460800, on_write=_stock_ot_rcp) as transport:
        hit = await auto_probe(transport, bauds=(460800,), passive_timeout_s=0.0, probe_timeout_s=0.05)
    assert hit is not None
    assert hit.probe == "spinel"
    assert hit.info.protocol == "spinel"
